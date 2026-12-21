#!/usr/bin/env python3
"""Head-to-head benchmark of DatologyAI Zephon (0.3.0) vs LitData v2 / v1 on 8xH200-2.

Uses the exact same workloads as Suite 3:
  1. LLM Tokens: 100,000 x uint16[2048] (390.6 MiB raw) across Parquet, Vortex, Lance, LitData v1 shards
  2. VLM JPEGs:   20,000 x 256x256 JPEG + caption + label (827.5 MiB raw) across Parquet, Vortex, Lance, LitData v1
  3. Elastic Checkpointing: save latency (ms), checkpoint size (bytes), resume latency (ms)
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _make_jpeg_pool(n: int = 32, size: int = 256) -> list[bytes]:
    from io import BytesIO

    from PIL import Image

    rng = np.random.default_rng(123)
    out = []
    for _ in range(n):
        arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        buf = BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=85)
        out.append(buf.getvalue())
    return out


def _bench_zephon_pipeline(
    label: str,
    shard_dir: Path,
    n_samples: int,
    raw_mib: float,
    fmt: str | None,
    runner: str | None,
    max_workers: int | None,
    batch_size: int = 64,
) -> dict[str, Any]:
    from zephon import Dataset, MixtureSpec, Pipeline, StaticMixtureWorkSource

    ds = Dataset.from_path("bench", str(shard_dir), fmt=fmt)
    chunk_sz = min(16384, n_samples)
    ws = StaticMixtureWorkSource(
        datasets=[ds],
        mixture=MixtureSpec({"bench": 1.0}),
        seed=42,
        chunk_size=chunk_sz,
        exhausted_policy="redistribute",
        stop_after_passes=None,
    )
    opt_kwargs: dict[str, Any] = {}
    if runner is not None:
        opt_kwargs["runner"] = runner
    if max_workers is not None:
        opt_kwargs["max_workers"] = max_workers
    pipe = Pipeline(ws)
    if max_workers is not None and max_workers > 1:
        pipe = pipe.fetch_parallelism(max_workers)
    pipe = pipe.batch(microbatch_size=batch_size)
    if opt_kwargs:
        pipe = pipe.options(**opt_kwargs)

    t0 = time.perf_counter()
    ttfb_ms = None
    seen = 0
    for b in pipe:
        if ttfb_ms is None:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        seen += len(b)
    dt = time.perf_counter() - t0
    res = {
        "samples": seen,
        "time_s": round(dt, 4),
        "samples_s": round(seen / max(dt, 1e-9), 1),
        "mib_s": round((raw_mib * (seen / max(n_samples, 1))) / max(dt, 1e-9), 1),
        "ttfb_ms": round(ttfb_ms or 0.0, 2),
    }
    print(
        f"  {label:38s} | {res['samples_s']:10.1f} samp/s ({res['mib_s']:7.1f} MiB/s) "
        f"| TTFB={res['ttfb_ms']:6.1f} ms | n={seen}",
        flush=True,
    )
    return res


def _bench_zephon_checkpoint(shard_dir: Path, n_samples: int, fmt: str | None) -> dict[str, Any]:
    from zephon import Dataset, MixtureSpec, Pipeline, StaticMixtureWorkSource

    ds = Dataset.from_path("ckpt", str(shard_dir), fmt=fmt)
    ws = StaticMixtureWorkSource(
        datasets=[ds],
        mixture=MixtureSpec({"ckpt": 1.0}),
        seed=42,
        chunk_size=min(16384, n_samples),
    )
    pipe = Pipeline(ws).batch(microbatch_size=64)
    it = iter(pipe)
    for _ in range(100):
        next(it)
    t_save0 = time.perf_counter()
    state = pipe.checkpoint()
    save_ms = (time.perf_counter() - t_save0) * 1000.0
    state_bytes = len(pickle.dumps(state))
    pipe.close()

    # Resume from checkpoint and measure time to first resumed batch
    ds2 = Dataset.from_path("ckpt", str(shard_dir), fmt=fmt)
    ws2 = StaticMixtureWorkSource(
        datasets=[ds2],
        mixture=MixtureSpec({"ckpt": 1.0}),
        seed=42,
        chunk_size=min(16384, n_samples),
    )
    pipe2 = Pipeline(ws2).batch(microbatch_size=64)
    t_res0 = time.perf_counter()
    pipe2.restore(state)
    it2 = iter(pipe2)
    _ = next(it2)
    resume_ms = (time.perf_counter() - t_res0) * 1000.0
    pipe2.close()
    out = {
        "save_ms": round(save_ms, 3),
        "resume_ms": round(resume_ms, 3),
        "state_bytes": state_bytes,
    }
    print(f"  Zephon checkpoint ({fmt or 'auto'}): {out}", flush=True)
    return out


def main() -> None:
    import lance
    import vortex.io as vio

    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/zephon-bench")
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/zephon_bench.json")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.environ["ZEPHON_CATALOG_DIR"] = str(work / "catalog")
    (work / "catalog").mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {"zephon_version": None, "llm_tokens": {}, "vlm_jpeg": {}, "checkpointing": {}}
    import zephon

    results["zephon_version"] = getattr(zephon, "__version__", "unknown")

    # =========================================================================
    # 1. LLM Tokens: 100,000 x uint16[2048] (390.6 MiB raw), 10 shards of 10k
    # =========================================================================
    print("=== ZEPHON BENCH 1: LLM TOKENS (100k x u16[2048] = 390.6 MiB, 10 shards) ===", flush=True)
    n_tok = 100_000
    seq_len = 2048
    tok_shard = 10_000
    raw_tok_mib = (n_tok * seq_len * 2) / (1024 * 1024)
    rng = np.random.default_rng(42)
    base_tok = rng.integers(0, 50257, size=(tok_shard, seq_len), dtype=np.uint16)

    pq_tok_dir = work / "tok_parquet"
    vx_tok_dir = work / "tok_vortex"
    la_tok_dir = work / "tok_lance"
    v1_tok_dir = work / "tok_litdata_v1"
    for d in (pq_tok_dir, vx_tok_dir, v1_tok_dir):
        d.mkdir(parents=True)

    tbl_shard = pa.table({"tokens": pa.FixedSizeListArray.from_arrays(pa.array(base_tok.reshape(-1)), seq_len)})
    for s in range(n_tok // tok_shard):
        pq.write_table(tbl_shard, str(pq_tok_dir / f"shard_{s:03d}.parquet"), compression="none")
        vio.VortexWriteOptions.default().write(tbl_shard, str(vx_tok_dir / f"shard_{s:03d}.vortex"))
    lance.write_dataset(
        pa.concat_tables([tbl_shard] * (n_tok // tok_shard)),
        str(la_tok_dir),
        max_rows_per_file=tok_shard,
    )
    # LitData v1 shards (so we can test Zephon's built-in LitData reader too!)
    from litdata.streaming.writer import BinaryWriter

    bw = BinaryWriter(str(v1_tok_dir), chunk_bytes="64MB")
    for s in range(n_tok // tok_shard):
        for i in range(tok_shard):
            bw[s * tok_shard + i] = {"tokens": base_tok[i]}
    bw.done()

    configs = [
        ("parquet_default", pq_tok_dir, "parquet", None, None),
        ("parquet_thread_w4", pq_tok_dir, "parquet", "threads", 4),
        ("parquet_thread_w8", pq_tok_dir, "parquet", "threads", 8),
        ("parquet_process_w4", pq_tok_dir, "parquet", "process", 4),
        ("vortex_default", vx_tok_dir, "vortex", None, None),
        ("vortex_thread_w4", vx_tok_dir, "vortex", "threads", 4),
        ("vortex_thread_w8", vx_tok_dir, "vortex", "threads", 8),
        ("vortex_process_w4", vx_tok_dir, "vortex", "process", 4),
        ("lance_default", la_tok_dir, "lance", None, None),
        ("lance_thread_w4", la_tok_dir, "lance", "threads", 4),
        ("litdata_v1_default", v1_tok_dir, "litdata", None, None),
        ("litdata_v1_thread_w4", v1_tok_dir, "litdata", "threads", 4),
    ]
    for name, sdir, fmt, runner, mw in configs:
        try:
            results["llm_tokens"][name] = _bench_zephon_pipeline(
                f"Zephon [{name}]", sdir, n_tok, raw_tok_mib, fmt, runner, mw
            )
        except Exception as e:
            print(f"  [ERR] Zephon [{name}]: {type(e).__name__}: {e}", flush=True)
            results["llm_tokens"][name] = {"error": f"{type(e).__name__}: {e}"}

    # Checkpointing benchmark on Parquet & Vortex shards
    print("\n=== ZEPHON BENCH 2: ELASTIC CHECKPOINT SAVE & RESUME ===", flush=True)
    for cname, sdir, fmt in [("parquet", pq_tok_dir, "parquet"), ("vortex", vx_tok_dir, "vortex")]:
        try:
            results["checkpointing"][cname] = _bench_zephon_checkpoint(sdir, n_tok, fmt)
        except Exception as e:
            print(f"  [ERR] ckpt {cname}: {e}", flush=True)
            results["checkpointing"][cname] = {"error": str(e)}

    # =========================================================================
    # 3. VLM JPEGs: 20,000 x 256x256 JPEG + caption + label (827.5 MiB raw)
    # =========================================================================
    print("\n=== ZEPHON BENCH 3: VLM JPEGS (20k x 256x256 JPEG + caption + label) ===", flush=True)
    n_vlm = 20_000
    vlm_shard = 2_000
    pool = _make_jpeg_pool(32, 256)
    imgs = [pool[i % len(pool)] for i in range(vlm_shard)]
    caps = [f"A detailed benchmark caption for image sample {i} with tokens" for i in range(vlm_shard)]
    lbls = np.arange(vlm_shard, dtype=np.int64)
    raw_vlm_mib = ((n_vlm // vlm_shard) * (sum(len(b) for b in imgs) + sum(len(c) for c in caps) + lbls.nbytes)) / (
        1024 * 1024
    )

    pq_vlm_dir = work / "vlm_parquet"
    vx_vlm_dir = work / "vlm_vortex"
    v1_vlm_dir = work / "vlm_litdata_v1"
    for d in (pq_vlm_dir, vx_vlm_dir, v1_vlm_dir):
        d.mkdir(parents=True)

    vlm_tbl = pa.table({"image": pa.array(imgs, type=pa.binary()), "caption": pa.array(caps), "label": pa.array(lbls)})
    for s in range(n_vlm // vlm_shard):
        pq.write_table(vlm_tbl, str(pq_vlm_dir / f"shard_{s:03d}.parquet"), compression="none")
        vio.VortexWriteOptions.default().write(vlm_tbl, str(vx_vlm_dir / f"shard_{s:03d}.vortex"))
    bw2 = BinaryWriter(str(v1_vlm_dir), chunk_bytes="128MB")
    for s in range(n_vlm // vlm_shard):
        for i in range(vlm_shard):
            bw2[s * vlm_shard + i] = {"image": imgs[i], "caption": caps[i], "label": int(lbls[i])}
    bw2.done()

    vlm_configs = [
        ("parquet_default", pq_vlm_dir, "parquet", None, None),
        ("parquet_thread_w4", pq_vlm_dir, "parquet", "threads", 4),
        ("parquet_thread_w8", pq_vlm_dir, "parquet", "threads", 8),
        ("vortex_default", vx_vlm_dir, "vortex", None, None),
        ("vortex_thread_w4", vx_vlm_dir, "vortex", "threads", 4),
        ("vortex_thread_w8", vx_vlm_dir, "vortex", "threads", 8),
        ("vortex_process_w4", vx_vlm_dir, "vortex", "process", 4),
        ("litdata_v1_default", v1_vlm_dir, "litdata", None, None),
        ("litdata_v1_thread_w4", v1_vlm_dir, "litdata", "threads", 4),
    ]
    for name, sdir, fmt, runner, mw in vlm_configs:
        try:
            results["vlm_jpeg"][name] = _bench_zephon_pipeline(
                f"Zephon VLM [{name}]", sdir, n_vlm, raw_vlm_mib, fmt, runner, mw
            )
        except Exception as e:
            print(f"  [ERR] Zephon VLM [{name}]: {type(e).__name__}: {e}", flush=True)
            results["vlm_jpeg"][name] = {"error": f"{type(e).__name__}: {e}"}

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved Zephon benchmark JSON to {out_json}", flush=True)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
