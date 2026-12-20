#!/usr/bin/env python3
"""Updated Hugging Face Hub Throughput Suite: LitData v2 optimize_hf vs Parquet (hf://) vs HF Streaming.

Reproduces and updates the README 'Hub throughput comparison' table on the exact
15 mixed-modality Hugging Face Hub splits (text, nested JSON, images, audio),
benchmarking:
  - LitData v2 (`optimize_hf(..., format="v2")`)
  - LitData direct Parquet (`StreamingDataset("hf://...")`)
  - Hugging Face `datasets` streaming (`load_dataset(..., streaming=True)`)

Works with or without HF_TOKEN (sets token automatically when present).

Usage:
    python benchmarks/suites/bench_hf_hub.py --rows 50000 --out-json /tmp/hf_hub_v2.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

# Exact 15 Hub splits from README.md "Hub throughput comparison"
DATASETS: list[tuple[str, str, str | None, str | None, str]] = [
    (
        "HuggingFaceH4/ultrachat_200k",
        "train_sft",
        None,
        "hf://datasets/HuggingFaceH4/ultrachat_200k/data/train_sft-*.parquet",
        "nested_text",
    ),
    (
        "open-thoughts/OpenThoughts-114k",
        "train",
        None,
        "hf://datasets/open-thoughts/OpenThoughts-114k/data/train-*.parquet",
        "nested_text",
    ),
    ("abisee/cnn_dailymail", "train", "3.0.0", None, "long_text"),
    ("teknium/OpenHermes-2.5", "train", None, None, "instruct_text"),
    ("roneneldan/TinyStories", "train", None, None, "text"),
    ("fancyzhx/amazon_polarity", "train", None, None, "text"),
    ("Yelp/yelp_review_full", "train", None, None, "text"),
    ("EdinburghNLP/xsum", "train", None, None, "text"),
    ("Anthropic/hh-rlhf", "train", None, None, "dialogue_text"),
    ("JeanKaddour/minipile", "train", None, None, "text"),
    ("ethz/food101", "train", None, None, "image"),
    ("zh-plus/tiny-imagenet", "train", None, None, "image"),
    ("uoft-cs/cifar10", "train", None, None, "image"),
    ("uoft-cs/cifar100", "train", None, None, "image"),
    ("s3prl/superb", "train", "ks", None, "audio"),
]


def _consume(it: Any, limit: int) -> tuple[int, float, float]:
    ttfb = 0.0
    n = 0
    t0 = time.perf_counter()
    for _ in it:
        if n == 0:
            ttfb = time.perf_counter() - t0
        n += 1
        if n >= limit:
            break
    return n, ttfb, time.perf_counter() - t0


def _list_for_url(fs: Any, url: str) -> list[dict[str, Any]]:
    from litdata.utilities.hf_fs import list_hf_parquet_files

    base = os.path.basename(url)
    if base.endswith(".parquet") and any(ch in base for ch in "*?["):
        parent = url.rsplit("/", 1)[0]
        files = list_hf_parquet_files(fs, parent)
        return [f for f in files if fnmatch(os.path.basename(f.get("name", "")), base)]
    return list_hf_parquet_files(fs, url)


def _resolve_hf_url(repo: str, split: str, config: str | None, explicit: str | None) -> str | None:
    from litdata.utilities.hf_fs import get_hf_filesystem

    fs = get_hf_filesystem()
    configs = [c for c in (config, "default", "plain_text") if c]
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    for cfg in configs:
        candidates.append(f"hf://datasets/{repo}@refs/convert/parquet/{cfg}/{split}")
    candidates.extend(
        [
            f"hf://datasets/{repo}/data/{split}-*.parquet",
            f"hf://datasets/{repo}/data/{split}*.parquet",
            f"hf://datasets/{repo}/{split}-*.parquet",
        ]
    )
    seen: set[str] = set()
    for url in candidates:
        if url in seen:
            continue
        seen.add(url)
        try:
            files = _list_for_url(fs, url)
            if files:
                return url
        except Exception:
            continue
    return None


def _bench_split(
    repo: str,
    split: str,
    config: str | None,
    explicit: str | None,
    modality: str,
    work_root: Path,
    max_rows: int,
    warmup: int,
) -> dict[str, Any]:
    import datasets

    import litdata as ld
    from litdata.streaming.item_loader import ParquetLoader

    slug = f"{repo.replace('/', '--')}-{split}-{config or 'default'}"
    rec: dict[str, Any] = {"repo": repo, "split": split, "config": config, "modality": modality, "error": None}
    url = _resolve_hf_url(repo, split, config, explicit)
    if not url:
        rec["error"] = "no parquet url resolved"
        return rec
    rec["url"] = url

    ds_work = work_root / slug
    if ds_work.exists():
        shutil.rmtree(ds_work)
    ds_work.mkdir(parents=True)

    try:
        # 1. LitData Parquet direct (hf://)
        pq_cache = ds_work / "pq_cache"
        pq_cache.mkdir()
        ds_pq = ld.StreamingDataset(url, cache_dir=str(pq_cache), item_loader=ParquetLoader(), max_pre_download=4)
        cap = min(max_rows, len(ds_pq))
        rec["cap_rows"] = cap
        _consume(ds_pq, min(warmup, cap))
        n_pq, ttfb_pq, dt_pq = _consume(ds_pq, cap)
        rec["parquet_rows_s"] = round(n_pq / dt_pq, 1) if dt_pq > 0 else 0.0
        rec["parquet_ttfb_s"] = round(ttfb_pq, 3)

        # 2. LitData v2 optimize_hf (format="v2")
        opt_dir = ds_work / "opt_v2"
        opt_cache = ds_work / "opt_v2_cache"
        opt_cache.mkdir()
        t_opt = time.perf_counter()
        ld.optimize_hf(
            url,
            output_dir=str(opt_dir),
            chunk_bytes="64MB",
            cache_dir=str(ds_work / "hf_cache"),
            format="v2",
            num_workers=min(8, os.cpu_count() or 4),
        )
        rec["optimize_v2_s"] = round(time.perf_counter() - t_opt, 2)
        ds_v2 = ld.StreamingDataset(str(opt_dir), cache_dir=str(opt_cache), shuffle=False)
        cap_v2 = min(cap, len(ds_v2))
        _consume(ds_v2, min(warmup, cap_v2))
        n_v2, ttfb_v2, dt_v2 = _consume(ds_v2, cap_v2)
        rec["ldv2_rows_s"] = round(n_v2 / dt_v2, 1) if dt_v2 > 0 else 0.0
        rec["ldv2_ttfb_s"] = round(ttfb_v2, 3)

        # 3. HF datasets streaming
        load_kw: dict[str, Any] = {"split": split, "streaming": True}
        if config:
            load_kw["name"] = config
        ds_hf = datasets.load_dataset(repo, **load_kw)
        _consume(ds_hf, min(warmup, cap))
        ds_hf2 = datasets.load_dataset(repo, **load_kw)
        n_hf, ttfb_hf, dt_hf = _consume(ds_hf2, cap)
        rec["hf_rows_s"] = round(n_hf / dt_hf, 1) if dt_hf > 0 else 0.0
        rec["hf_ttfb_s"] = round(ttfb_hf, 3)

        rec["v2_vs_pq"] = round(rec["ldv2_rows_s"] / max(1e-6, rec["parquet_rows_s"]), 2)
        rec["v2_vs_hf"] = round(rec["ldv2_rows_s"] / max(1e-6, rec["hf_rows_s"]), 2)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
    finally:
        shutil.rmtree(ds_work, ignore_errors=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark LitData v2 optimize_hf vs Parquet (hf://) vs HF Streaming")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--work-dir", type=str, default="/tmp/bench-hf-hub-v2")
    ap.add_argument("--out-json", type=str, default="/tmp/hf_hub_v2.json")
    ap.add_argument("--repos", nargs="*", default=None, help="Optional subset of repo ids to run")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)

    picked = [d for d in DATASETS if not args.repos or d[0] in set(args.repos)]
    results: list[dict[str, Any]] = []
    print(f"{'Dataset':<44} {'LDV2 r/s':>10} {'Pq hf://':>10} {'HF stream':>10} {'v2/pq':>7} {'v2/hf':>7}", flush=True)
    for repo, split, config, explicit, modality in picked:
        label = f"{repo}/{split}" + (f"/{config}" if config else "")
        rec = _bench_split(repo, split, config, explicit, modality, work, args.rows, args.warmup)
        results.append(rec)
        if rec.get("error"):
            print(f"{label:<44} ERROR: {rec['error']}", flush=True)
        else:
            print(
                f"{label:<44} {rec['ldv2_rows_s']:10,.0f} {rec['parquet_rows_s']:10,.0f} "
                f"{rec['hf_rows_s']:10,.0f} {rec['v2_vs_pq']:6.2f}x {rec['v2_vs_hf']:6.1f}x",
                flush=True,
            )
        out.write_text(json.dumps({"rows_cap": args.rows, "warmup": args.warmup, "datasets": results}, indent=2))

    shutil.rmtree(work, ignore_errors=True)
    print(f"\nSaved HF Hub v2 benchmark results to {out}", flush=True)


if __name__ == "__main__":
    main()
