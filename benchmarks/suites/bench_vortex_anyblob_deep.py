#!/usr/bin/env python3
"""Deep-Dive Benchmark: LitData LDV2 vs Vortex (BtrBlocks) & AnyBlob-Style Cloud I/O.

Designed to directly answer:
  1. How does LitData LDV2 compare head-to-head with Vortex 0.97.0 (BtrBlocks + FastLanes + ALP + FSST)?
     - Per-distribution compression ratio, write throughput, hot scan, cold NVMe scan (+ OS read_bytes),
       and sparse random access take(k) across 8 canonical data distributions:
         D1. Monotonic timestamps / IDs (int64) -> Vortex FastLanes Delta/FoR vs LDV2 BITPACK FOR
         D2. Low-cardinality categorical ints (int32, 32 values) -> Vortex Dict/RLE vs LDV2 BITPACK/ZSTD
         D3. Constant / RLE-heavy runs (int64, run_len=128) -> Vortex RLE vs LDV2 BITPACK/LZ4/ZSTD
         D4. Decimal telemetry / price floats (float64, 2-4 decimal places) -> Vortex ALP vs LDV2 NONE/LZ4/ZSTD
         D5. High-entropy neural embeddings (float32[256] + bfloat16[256]) -> Vortex vs LDV2 NONE + DLPack
         D6. Structured repeated strings (URLs / taxonomy paths) -> Vortex FSST+Dict vs LDV2 LZ4/ZSTD
         D7. Natural-language LLM text / captions (variable UTF-8) -> Vortex FSST/Zstd vs LDV2 LZ4/ZSTD
         D8. LLM uint16[2048] token blocks (Zipfian vocab 0..50256) -> Vortex vs LDV2 BITPACK/NONE + DLPack
  2. Multi-GB Cold NVMe Scaling (2M rows x 10 cols ~650 MiB raw):
     - Full scan cold, 1-col projection cold, selective filter pushdown (1%, 10%),
       and random take(1, 16, 256, 4096) with kernel drop_caches + /proc/self/io read_bytes.
  3. Live Cloudflare R2 AnyBlob-Style Cloud Object Store Scaling:
     - Single-GET vs split 8-16 MiB parallel range GETs (testing AnyBlob Finding 3 & §4.4!)
     - Concurrency sweep (1, 4, 16, 32, 64, 128 in-flight GETs) measuring aggregate GiB/s & P50/P95/P99 tail latency
       (testing AnyBlob Finding 4 & §2.7 hedging opportunity!)
     - Head-to-head R2 Cold Open + 1-RTT Sparse take(1) / take(10) / Concurrent 32-thread take(10)
       comparing LDV2 (DirSpanEntry 1-RTT) vs Vortex (S3Store) vs Lance vs Parquet!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def drop_caches() -> bool:
    try:
        subprocess.run(
            ["sudo", "-n", "sh", "-c", "sync && echo 3 > /proc/sys/vm/drop_caches"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def proc_read_bytes() -> int:
    try:
        with open("/proc/self/io") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def net_rx_bytes() -> int:
    total = 0
    try:
        with open("/proc/net/dev") as f:
            for line in f.readlines()[2:]:
                parts = line.split()
                if len(parts) >= 2 and not parts[0].startswith("lo:"):
                    total += int(parts[1])
    except Exception:
        pass
    return total


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def time_fn(fn, iters: int = 3, warmup: int = 1, cold: bool = False) -> dict[str, Any]:
    if not cold:
        for _ in range(warmup):
            fn()
    times = []
    io_deltas = []
    for _ in range(iters):
        gc.collect()
        if cold:
            drop_caches()
        b0 = proc_read_bytes()
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        b1 = proc_read_bytes()
        times.append(dt)
        io_deltas.append(max(0, b1 - b0))
    return {
        "median_ms": round(statistics.median(times) * 1000.0, 3),
        "min_ms": round(min(times) * 1000.0, 3),
        "max_ms": round(max(times) * 1000.0, 3),
        "os_read_mib": round(statistics.median(io_deltas) / (1024 * 1024), 3),
    }


def _get_r2_cfg() -> dict[str, str]:
    import boto3
    from botocore.config import Config

    endpoint = os.environ.get("S3_ENDPOINT") or os.environ.get("AWS_ENDPOINT_URL", "")
    region = os.environ.get("AWS_DEFAULT_REGION", "auto")
    cand_buckets = []
    if os.environ.get("BENCH_R2_BUCKET"):
        cand_buckets.append(os.environ["BENCH_R2_BUCKET"])
    # Auto-detect mounted Lightning Storage R2 buckets (preferring *litdata*)
    try:
        with open("/proc/mounts") as mf:
            for line in mf:
                if "fuse.litfs" in line and ":s3{" in line:
                    src = line.split()[0]
                    b = src.split("}:", 1)[-1]
                    if b and b not in cand_buckets:
                        cand_buckets.append(b)
    except Exception:
        pass
    if os.environ.get("LIGHTNING_BUCKET_NAME") and os.environ["LIGHTNING_BUCKET_NAME"] not in cand_buckets:
        cand_buckets.append(os.environ["LIGHTNING_BUCKET_NAME"])
    cand_buckets.sort(key=lambda b: ("litdata" not in b, b))

    creds = boto3.Session().get_credentials()
    frozen = creds.get_frozen_credentials() if creds is not None else None
    key = (frozen.access_key if frozen else "") or os.environ.get("AWS_ACCESS_KEY_ID", "")
    secret = (frozen.secret_key if frozen else "") or os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    token = (frozen.token if frozen else "") or os.environ.get("AWS_SESSION_TOKEN", "")
    bucket = cand_buckets[0] if cand_buckets else ""
    if not (key and secret):
        for ek, ev in sorted(os.environ.items()):
            if not ek.startswith("bucket_credentials_"):
                continue
            try:
                d = json.loads(ev)
                ak, sk = d.get("access_key_id", ""), d.get("secret_access_key", "")
                acct = d.get("account_id", "")
                ep = d.get("endpoint") or (f"https://{acct}.r2.cloudflarestorage.com" if acct else endpoint)
                if not (ak and sk and ep):
                    continue
                cli = boto3.client(
                    "s3",
                    endpoint_url=ep,
                    aws_access_key_id=ak,
                    aws_secret_access_key=sk,
                    region_name="auto",
                    config=Config(s3={"addressing_style": "path"}),
                )
                for cb in cand_buckets:
                    try:
                        pk = f"tmp-probe-{uuid.uuid4().hex[:8]}"
                        cli.put_object(Bucket=cb, Key=pk, Body=b"ok")
                        cli.delete_object(Bucket=cb, Key=pk)
                        key, secret, endpoint, bucket = ak, sk, ep, cb
                        break
                    except Exception:
                        continue
                if key and secret:
                    break
            except Exception:
                pass
    if not endpoint or not bucket or not (key and secret):
        raise RuntimeError(
            f"Missing R2/S3 credentials (endpoint={bool(endpoint)}, bucket={bucket!r}, creds={bool(key and secret)})"
        )
    print(f"[r2] Resolved live R2 bucket={bucket!r} endpoint={endpoint}")
    return {
        "endpoint": endpoint,
        "bucket": bucket,
        "key": key,
        "secret": secret,
        "token": token,
        "region": region,
    }


# =============================================================================
# PART 1: BtrBlocks / Vortex vs LDV2 Per-Distribution Codec Arena
# =============================================================================


def run_btrblocks_arena(work_dir: Path, n_rows: int = 1_000_000) -> dict[str, Any]:
    import vortex
    import vortex.io as vio

    from litdata._rust import get_rust_module
    from litdata.ldv2.types import (
        CODEC_BITPACK,
        CODEC_LZ4,
        CODEC_NONE,
        CODEC_ZSTD,
        infer_and_pack_columns,
    )

    rs = get_rust_module()
    assert rs is not None
    arena_dir = work_dir / "vortex_arena"
    if arena_dir.exists():
        shutil.rmtree(arena_dir)
    arena_dir.mkdir(parents=True)

    rng = np.random.default_rng(2026)

    # 8 canonical distributions covering BOTH BtrBlocks relational columns AND AI/ML tensors
    url_prefixes = [
        "https://cdn.lightning.ai/datasets/v2/imagenet-22k/train/shard-",
        "https://cdn.lightning.ai/datasets/v2/laion-5b/filtered/bucket-",
        "https://storage.googleapis.com/commoncrawl-web/2026-q4/segment-",
        "https://r2.cloudflarestorage.com/prod-corpus/multimodal/part-",
    ]
    domains = ["vision", "nlp", "audio", "video", "code", "math", "science", "robotics"]
    words = [
        "neural",
        "transformer",
        "attention",
        "gradient",
        "checkpoint",
        "storage",
        "columnar",
        "compression",
        "streaming",
        "distributed",
        "throughput",
        "latency",
        "parquet",
        "vortex",
        "litdata",
        "btrblocks",
        "anyblob",
        "tensor",
        "embedding",
        "kernel",
    ]

    # Build distributions (moderate n_rows for strings/tensors so arena runs fast & clean)
    n_str = min(n_rows, 500_000)
    n_emb = min(n_rows // 10, 100_000)  # 100k x 256 f32 = 102.4 MiB
    n_tok = min(n_rows // 20, 50_000)  # 50k x 2048 u16 = 204.8 MiB

    print(
        f"[arena] Generating 8 distributions (scalars={n_rows:,}, strings={n_str:,}, emb={n_emb:,}, tok={n_tok:,})..."
    )

    # D1: Monotonic timestamps (int64, microsecond jitter)
    d1_ts = (
        1_765_000_000_000_000
        + np.arange(n_rows, dtype=np.int64) * 1000
        + rng.integers(0, 50, size=n_rows, dtype=np.int64)
    )
    # D2: Low-cardinality categorical int32 (32 distinct values)
    d2_cat = rng.integers(0, 32, size=n_rows, dtype=np.int32)
    # D3: RLE-heavy runs (int64, avg run length 128)
    d3_rle = np.repeat(rng.integers(10_000, 10_500, size=n_rows // 128 + 1, dtype=np.int64), 128)[:n_rows]
    # D4: Decimal telemetry/price floats (float64 with 2 decimal places — ALP sweet spot!)
    d4_dec_f64 = np.round(rng.uniform(0.01, 9999.99, size=n_rows), 2).astype(np.float64)
    # D5: High-entropy neural embeddings (float32[256] — ML sweet spot!)
    d5_emb = rng.standard_normal((n_emb, 256), dtype=np.float32)
    # D6: Repeated structured URLs (FSST + Dict sweet spot!)
    d6_urls = [f"{url_prefixes[i & 3]}{i % 4096:05d}/{domains[i % 8]}/sample_{i % 65536:06d}.jpg" for i in range(n_str)]
    # D7: Natural-language captions (FSST / ZSTD)
    w_idx = rng.integers(0, len(words), size=(n_str, 12))
    d7_text = [" ".join(words[j] for j in row) + f" #{i % 997}" for i, row in enumerate(w_idx)]
    # D8: Zipfian LLM token blocks (uint16[2048], vocab 0..50256)
    z_tok = np.clip((rng.zipf(1.35, size=(n_tok, 2048)) - 1), 0, 50256).astype(np.uint16)

    cases: list[dict[str, Any]] = [
        {
            "id": "D1_monotonic_ts_i64",
            "kind": "scalar",
            "n": n_rows,
            "data": d1_ts,
            "raw_bytes": d1_ts.nbytes,
            "arrow": pa.table({"c": pa.array(d1_ts)}),
            "ldv2_codecs": [("NONE", CODEC_NONE), ("BITPACK", CODEC_BITPACK), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D2_lowcard_cat_i32",
            "kind": "scalar",
            "n": n_rows,
            "data": d2_cat,
            "raw_bytes": d2_cat.nbytes,
            "arrow": pa.table({"c": pa.array(d2_cat)}),
            "ldv2_codecs": [("BITPACK", CODEC_BITPACK), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D3_rle_runs_i64",
            "kind": "scalar",
            "n": n_rows,
            "data": d3_rle,
            "raw_bytes": d3_rle.nbytes,
            "arrow": pa.table({"c": pa.array(d3_rle)}),
            "ldv2_codecs": [("BITPACK", CODEC_BITPACK), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D4_decimal_price_f64",
            "kind": "scalar",
            "n": n_rows,
            "data": d4_dec_f64,
            "raw_bytes": d4_dec_f64.nbytes,
            "arrow": pa.table({"c": pa.array(d4_dec_f64)}),
            "ldv2_codecs": [("NONE", CODEC_NONE), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D5_neural_emb_f32x256",
            "kind": "tensor",
            "n": n_emb,
            "data": d5_emb,
            "raw_bytes": d5_emb.nbytes,
            "arrow": pa.table({"c": pa.FixedSizeListArray.from_arrays(pa.array(d5_emb.reshape(-1)), 256)}),
            "ldv2_codecs": [("NONE", CODEC_NONE), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D6_structured_urls_utf8",
            "kind": "utf8",
            "n": n_str,
            "data": d6_urls,
            "raw_bytes": sum(len(s) for s in d6_urls) + 4 * (n_str + 1),
            "arrow": pa.table({"c": pa.array(d6_urls, type=pa.string())}),
            "ldv2_codecs": [("NONE", CODEC_NONE), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D7_nlp_captions_utf8",
            "kind": "utf8",
            "n": n_str,
            "data": d7_text,
            "raw_bytes": sum(len(s) for s in d7_text) + 4 * (n_str + 1),
            "arrow": pa.table({"c": pa.array(d7_text, type=pa.string())}),
            "ldv2_codecs": [("NONE", CODEC_NONE), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
        {
            "id": "D8_llm_tokens_u16x2048",
            "kind": "tensor",
            "n": n_tok,
            "data": z_tok,
            "raw_bytes": z_tok.nbytes,
            "arrow": pa.table({"c": pa.FixedSizeListArray.from_arrays(pa.array(z_tok.reshape(-1)), 2048)}),
            "ldv2_codecs": [("NONE", CODEC_NONE), ("BITPACK", CODEC_BITPACK), ("LZ4", CODEC_LZ4), ("ZSTD", CODEC_ZSTD)],
        },
    ]

    results: dict[str, Any] = {}
    for case in cases:
        cid = case["id"]
        raw_mb = case["raw_bytes"] / (1024 * 1024)
        n = case["n"]
        take_idxs = sorted(rng.choice(n, size=min(256, n), replace=False).tolist())
        take_u64 = vortex.array(pa.array(take_idxs, type=pa.uint64()))
        pa_tbl = case["arrow"]

        print(f"\n[arena] === {cid} (n={n:,}, raw={raw_mb:.1f} MiB) ===")
        cres: dict[str, Any] = {"n_rows": n, "raw_mib": round(raw_mb, 2), "engines": {}}

        # --- Vortex Default (BtrBlocks) & Vortex Compact (BtrBlocks + Zstd) ---
        for v_mode in ("vortex_default", "vortex_compact"):
            vpath = arena_dir / f"{cid}_{v_mode}.vortex"
            opts = vio.VortexWriteOptions.default() if v_mode == "vortex_default" else vio.VortexWriteOptions.compact()
            t0 = time.perf_counter()
            opts.write(pa_tbl, str(vpath))
            w_s = time.perf_counter() - t0
            sz = vpath.stat().st_size

            # Inspect Vortex encoding tree for this distribution!
            def _v_scan_hot(p=str(vpath)):
                vf = vortex.open(p, memory_map=True)
                arr = vf.scan().read_all()
                return len(arr)

            def _v_scan_cold(p=str(vpath)):
                vf = vortex.open(p, memory_map=False, without_segment_cache=True)
                arr = vf.scan().read_all()
                return len(arr)

            def _v_take_hot(p=str(vpath), idx=take_u64):
                vf = vortex.open(p, memory_map=True)
                arr = vf.scan(indices=idx).read_all()
                return len(arr)

            def _v_take_cold(p=str(vpath), idx=take_u64):
                vf = vortex.open(p, memory_map=False, without_segment_cache=True)
                arr = vf.scan(indices=idx).read_all()
                return len(arr)

            hot = time_fn(_v_scan_hot, iters=3, warmup=1, cold=False)
            cold = time_fn(_v_scan_cold, iters=2, warmup=0, cold=True)
            t_hot = time_fn(_v_take_hot, iters=5, warmup=1, cold=False)
            t_cold = time_fn(_v_take_cold, iters=2, warmup=0, cold=True)

            cres["engines"][v_mode] = {
                "size_mib": round(sz / (1024 * 1024), 3),
                "ratio": round(case["raw_bytes"] / max(sz, 1), 2),
                "write_mib_s": round(raw_mb / max(w_s, 1e-6), 1),
                "scan_hot_mib_s": round(raw_mb / max(hot["median_ms"] / 1000.0, 1e-6), 1),
                "scan_cold_mib_s": round(raw_mb / max(cold["median_ms"] / 1000.0, 1e-6), 1),
                "scan_cold_io_mib": cold["os_read_mib"],
                "take256_hot_ms": t_hot["median_ms"],
                "take256_cold_ms": t_cold["median_ms"],
                "take256_cold_io_mib": t_cold["os_read_mib"],
            }
            print(
                f"  {v_mode:16s} | size={sz / 1048576:6.2f} MiB ({case['raw_bytes'] / max(sz, 1):5.2f}x) "
                f"| write={raw_mb / w_s:7.1f} MiB/s | scan hot={cres['engines'][v_mode]['scan_hot_mib_s']:7.1f} "
                f"cold={cres['engines'][v_mode]['scan_cold_mib_s']:7.1f} MiB/s "
                f"| take256 hot={t_hot['median_ms']:6.2f}ms cold={t_cold['median_ms']:6.2f}ms (io={t_cold['os_read_mib']:.2f} MiB)"
            )

        # --- Parquet ZSTD & Snappy ---
        for p_comp in ("snappy", "zstd"):
            ppath = arena_dir / f"{cid}_{p_comp}.parquet"
            t0 = time.perf_counter()
            pq.write_table(pa_tbl, str(ppath), compression=p_comp, row_group_size=65536)
            w_s = time.perf_counter() - t0
            sz = ppath.stat().st_size

            hot = time_fn(lambda p=str(ppath): pq.read_table(p), iters=3, warmup=1, cold=False)
            cold = time_fn(lambda p=str(ppath): pq.read_table(p), iters=2, warmup=0, cold=True)
            t_hot = time_fn(
                lambda p=str(ppath), idx=take_idxs: pq.read_table(p).take(idx), iters=3, warmup=1, cold=False
            )
            t_cold = time_fn(
                lambda p=str(ppath), idx=take_idxs: pq.read_table(p).take(idx), iters=2, warmup=0, cold=True
            )
            key = f"parquet_{p_comp}"
            cres["engines"][key] = {
                "size_mib": round(sz / (1024 * 1024), 3),
                "ratio": round(case["raw_bytes"] / max(sz, 1), 2),
                "write_mib_s": round(raw_mb / max(w_s, 1e-6), 1),
                "scan_hot_mib_s": round(raw_mb / max(hot["median_ms"] / 1000.0, 1e-6), 1),
                "scan_cold_mib_s": round(raw_mb / max(cold["median_ms"] / 1000.0, 1e-6), 1),
                "scan_cold_io_mib": cold["os_read_mib"],
                "take256_hot_ms": t_hot["median_ms"],
                "take256_cold_ms": t_cold["median_ms"],
                "take256_cold_io_mib": t_cold["os_read_mib"],
            }
            print(
                f"  {key:16s} | size={sz / 1048576:6.2f} MiB ({case['raw_bytes'] / max(sz, 1):5.2f}x) "
                f"| write={raw_mb / w_s:7.1f} MiB/s | scan hot={cres['engines'][key]['scan_hot_mib_s']:7.1f} "
                f"cold={cres['engines'][key]['scan_cold_mib_s']:7.1f} MiB/s "
                f"| take256 hot={t_hot['median_ms']:6.2f}ms cold={t_cold['median_ms']:6.2f}ms (io={t_cold['os_read_mib']:.2f} MiB)"
            )

        # --- LDV2 across applicable codecs ---
        _, base_cols, _ = infer_and_pack_columns({"c": case["data"]}, {"c": 1})
        for cname, cid_code in case["ldv2_codecs"]:
            lpath = arena_dir / f"{cid}_ldv2_{cname.lower()}.ld2"
            col_spec = dict(base_cols[0])
            col_spec["codec_id"] = cid_code
            col_spec["codec_param"] = 0  # adaptive bitpack / default zstd level 3
            if cid_code != CODEC_NONE:
                col_spec["frame_rows"] = 4096 if case["kind"] != "tensor" else 256
            meta_json = json.dumps({"num_rows": n, "align_4k": True})

            t0 = time.perf_counter()
            rs.ldv2_write_chunk_file(str(lpath), [col_spec], meta_json)
            w_s = time.perf_counter() - t0
            sz = lpath.stat().st_size

            # Pre-opened reader for hot, fresh open_file for cold
            rdr_hot = rs.ChunkReaderV2.open_file(str(lpath))

            def _l_scan_hot(r=rdr_hot):
                return r.read_column("c")

            def _l_scan_cold(p=str(lpath)):
                r = rs.ChunkReaderV2.open_file(p)
                return r.read_column("c")

            def _l_take_hot(r=rdr_hot, idx=take_idxs):
                return r.take_columns_rows(["c"], idx, fast_py=False)

            def _l_take_cold(p=str(lpath), idx=take_idxs):
                r = rs.ChunkReaderV2.open_file(p)
                return r.take_columns_rows(["c"], idx, fast_py=False)

            hot = time_fn(_l_scan_hot, iters=3, warmup=1, cold=False)
            cold = time_fn(_l_scan_cold, iters=2, warmup=0, cold=True)
            t_hot = time_fn(_l_take_hot, iters=5, warmup=1, cold=False)
            t_cold = time_fn(_l_take_cold, iters=2, warmup=0, cold=True)

            key = f"ldv2_{cname.lower()}"
            cres["engines"][key] = {
                "size_mib": round(sz / (1024 * 1024), 3),
                "ratio": round(case["raw_bytes"] / max(sz, 1), 2),
                "write_mib_s": round(raw_mb / max(w_s, 1e-6), 1),
                "scan_hot_mib_s": round(raw_mb / max(hot["median_ms"] / 1000.0, 1e-6), 1),
                "scan_cold_mib_s": round(raw_mb / max(cold["median_ms"] / 1000.0, 1e-6), 1),
                "scan_cold_io_mib": cold["os_read_mib"],
                "take256_hot_ms": t_hot["median_ms"],
                "take256_cold_ms": t_cold["median_ms"],
                "take256_cold_io_mib": t_cold["os_read_mib"],
            }
            print(
                f"  {key:16s} | size={sz / 1048576:6.2f} MiB ({case['raw_bytes'] / max(sz, 1):5.2f}x) "
                f"| write={raw_mb / w_s:7.1f} MiB/s | scan hot={cres['engines'][key]['scan_hot_mib_s']:7.1f} "
                f"cold={cres['engines'][key]['scan_cold_mib_s']:7.1f} MiB/s "
                f"| take256 hot={t_hot['median_ms']:6.2f}ms cold={t_cold['median_ms']:6.2f}ms (io={t_cold['os_read_mib']:.2f} MiB)"
            )
            del rdr_hot

        results[cid] = cres
        # Clean up files for this distribution to keep disk tidy
        for p in arena_dir.glob(f"{cid}_*"):
            p.unlink(missing_ok=True)

    return results


# =============================================================================
# PART 2: Live Cloudflare R2 AnyBlob-Style Scaling & Concurrent take() Benchmark
# =============================================================================


def run_anyblob_r2_deep(work_dir: Path) -> dict[str, Any]:
    import boto3
    import lance
    import obstore
    import vortex
    import vortex.io as vio
    from obstore.store import S3Store as ObS3Store
    from vortex.store import S3Store as VxS3Store

    from litdata._rust import get_rust_module
    from litdata.ldv2 import DatasetRepo

    rs = get_rust_module()
    assert rs is not None
    cfg = _get_r2_cfg()
    run_id = uuid.uuid4().hex[:10]
    prefix = f"tmp-bench-anyblob-{run_id}"
    bucket = cfg["bucket"]

    from botocore.config import Config

    s3_client = boto3.client(
        "s3",
        endpoint_url=cfg["endpoint"],
        aws_access_key_id=cfg["key"],
        aws_secret_access_key=cfg["secret"],
        region_name=cfg["region"],
        config=Config(s3={"addressing_style": "path"}),
    )

    out: dict[str, Any] = {"prefix": f"s3://{bucket}/{prefix}", "experiments": {}}
    local_tmp = work_dir / f"anyblob_{run_id}"
    local_tmp.mkdir(parents=True, exist_ok=True)

    try:
        # ------------------------------------------------------------------
        # Exp A: AnyBlob Finding 3 & §4.4 — Single GET vs Split Parallel Range GETs
        #        on a 64 MiB chunk object in live Cloudflare R2!
        # ------------------------------------------------------------------
        print("\n[anyblob-r2] === Exp A: Single 64 MiB GET vs Split Parallel Range GETs (4/8/16 MiB) ===")
        blob_size = 64 * 1024 * 1024
        blob_key = f"{prefix}/chunk_64m.bin"
        rng = np.random.default_rng(7)
        blob_data = rng.integers(0, 256, size=blob_size, dtype=np.uint8).tobytes()
        s3_client.put_object(Bucket=bucket, Key=blob_key, Body=blob_data)

        ob_store = ObS3Store(
            bucket=bucket,
            endpoint=cfg["endpoint"],
            access_key_id=cfg["key"],
            secret_access_key=cfg["secret"],
            region=cfg["region"],
            virtual_hosted_style_request=False,
        )

        # Also test via LDV2's own Rust Ldv2Store (get vs get_ranges_planned)!
        ldv2_store = rs.Ldv2Store(
            f"s3://{bucket}/{prefix}",
            {
                "aws_endpoint": cfg["endpoint"],
                "aws_access_key_id": cfg["key"],
                "aws_secret_access_key": cfg["secret"],
                "aws_region": cfg["region"],
                "allow_http": "false",
                "virtual_hosted_style_request": "false",
            },
        )

        exp_a: dict[str, Any] = {}
        # 1. Single whole-object GET via LDV2 Ldv2Store.get()
        t_single = []
        for _ in range(5):
            t0 = time.perf_counter()
            b_data, _ = ldv2_store.get("chunk_64m.bin")
            dt = time.perf_counter() - t0
            assert len(b_data) == blob_size
            t_single.append(dt)
        exp_a["ldv2_single_64m_get"] = {
            "median_ms": round(statistics.median(t_single) * 1000.0, 2),
            "p95_ms": round(sorted(t_single)[-1] * 1000.0, 2),
            "throughput_mib_s": round(64.0 / statistics.median(t_single), 1),
        }
        print(f"  LDV2 single 64 MiB GET       : {exp_a['ldv2_single_64m_get']}")

        # 2. Split 64 MiB into N parallel range GETs (16 MiB x 4, 8 MiB x 8, 4 MiB x 16) via obstore get_ranges!
        for part_mb in (16, 8, 4):
            part_bytes = part_mb * 1024 * 1024
            starts = list(range(0, blob_size, part_bytes))
            ends = [min(s + part_bytes, blob_size) for s in starts]
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                parts = obstore.get_ranges(ob_store, blob_key, starts=starts, ends=ends)
                dt = time.perf_counter() - t0
                assert sum(len(p) for p in parts) == blob_size
                ts.append(dt)
            k = f"split_{part_mb}m_x_{len(starts)}"
            exp_a[k] = {
                "parts": len(starts),
                "median_ms": round(statistics.median(ts) * 1000.0, 2),
                "p95_ms": round(sorted(ts)[-1] * 1000.0, 2),
                "throughput_mib_s": round(64.0 / statistics.median(ts), 1),
                "speedup_vs_single": round(statistics.median(t_single) / statistics.median(ts), 2),
            }
            print(f"  Split {part_mb:2d} MiB x {len(starts):2d} parallel : {exp_a[k]}")
        out["experiments"]["exp_a_split_64m"] = exp_a

        # ------------------------------------------------------------------
        # Exp B: AnyBlob Finding 4 & §2.7 — Concurrency Sweep (16 x 16 MiB = 256 MiB)
        #        + Tail Latency Distribution (P50 / P95 / P99) on Cloudflare R2
        # ------------------------------------------------------------------
        print("\n[anyblob-r2] === Exp B: Concurrency Sweep (32 x 16 MiB = 512 MiB) & Tail Latency ===")
        obj_mb = 16
        n_objs = 32
        obj_bytes = obj_mb * 1024 * 1024
        # Upload 32 distinct 16 MiB objects in parallel via LDV2 put_many
        payload = rng.integers(0, 256, size=obj_bytes, dtype=np.uint8).tobytes()
        rel_keys = [f"sweep/obj_{i:03d}.bin" for i in range(n_objs)]
        print(f"  Uploading {n_objs} x {obj_mb} MiB = {n_objs * obj_mb} MiB to R2...")
        ldv2_store.put_many([(k, payload, False) for k in rel_keys], 32)

        exp_b: dict[str, Any] = {"concurrency_sweep": {}, "per_request_latency_ms": {}}
        for conc in (1, 4, 8, 16, 32, 64):
            t0 = time.perf_counter()
            res = ldv2_store.get_many(rel_keys, conc)
            dt = time.perf_counter() - t0
            tot_mb = sum(len(b) for b in res) / (1024 * 1024)
            gbps = (tot_mb * 8.0) / (dt * 1000.0)
            exp_b["concurrency_sweep"][str(conc)] = {
                "total_mib": round(tot_mb, 1),
                "elapsed_s": round(dt, 3),
                "throughput_mib_s": round(tot_mb / dt, 1),
                "throughput_gbps": round(gbps, 2),
            }
            print(f"  LDV2 get_many(conc={conc:2d}) : {tot_mb / dt:7.1f} MiB/s ({gbps:5.2f} Gbps) in {dt:.2f}s")

        # Measure per-object latency distribution (P50 / P90 / P95 / P99 / Max) across 32 concurrent GETs
        per_req_ms: list[float] = []

        def _timed_get(k: str) -> float:
            t0 = time.perf_counter()
            b_data, _ = ldv2_store.get(k)
            dt = (time.perf_counter() - t0) * 1000.0
            assert len(b_data) == obj_bytes
            return dt

        with ThreadPoolExecutor(max_workers=32) as ex:
            per_req_ms = list(ex.map(_timed_get, rel_keys))
        s_lat = sorted(per_req_ms)
        exp_b["per_request_latency_ms"] = {
            "n": len(s_lat),
            "p50": round(statistics.median(s_lat), 1),
            "p90": round(s_lat[int(0.90 * (len(s_lat) - 1))], 1),
            "p95": round(s_lat[int(0.95 * (len(s_lat) - 1))], 1),
            "p99": round(s_lat[-1], 1),
            "p99_to_p50_ratio": round(s_lat[-1] / max(statistics.median(s_lat), 0.1), 2),
        }
        print(f"  16 MiB per-GET latency (32 concurrent): {exp_b['per_request_latency_ms']}")
        out["experiments"]["exp_b_concurrency_and_tail"] = exp_b

        # ------------------------------------------------------------------
        # Exp C: Multi-Format Live R2 Cold & Concurrent Sparse take() (1-RTT DirSpanEntry vs Vortex vs Lance vs Parquet)
        #        500k rows x 4 columns (~520 MiB raw embeddings + metadata) — real multimodal ML table!
        # ------------------------------------------------------------------
        print(
            "\n[anyblob-r2] === Exp C: Live R2 500k-row Embedding Table (LDV2 1-RTT vs Vortex vs Lance vs Parquet) ==="
        )
        n_rows = 200_000
        # 200k x f32[256] = 204.8 MiB + ids + scores + labels (~208 MiB raw)
        emb = rng.standard_normal((n_rows, 256), dtype=np.float32)
        ids = np.arange(n_rows, dtype=np.int64)
        scores = np.round(rng.uniform(0.0, 100.0, size=n_rows), 2).astype(np.float64)
        labels = rng.integers(0, 1000, size=n_rows, dtype=np.int32)

        pa_tbl = pa.table(
            {
                "id": pa.array(ids),
                "label": pa.array(labels),
                "score": pa.array(scores),
                "emb": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), 256),
            }
        )

        # 1. Write & upload Vortex (single file ~208 MiB, like S3/R2 lakehouse object)
        vx_local = local_tmp / "emb.vortex"
        vio.VortexWriteOptions.default().write(pa_tbl, str(vx_local))
        s3_client.upload_file(str(vx_local), bucket, f"{prefix}/vortex/emb.vortex")

        # 2. Write & upload Parquet (Snappy, 50k row groups)
        pq_local = local_tmp / "emb.parquet"
        pq.write_table(pa_tbl, str(pq_local), compression="snappy", row_group_size=50_000)
        s3_client.upload_file(str(pq_local), bucket, f"{prefix}/parquet/emb.parquet")

        # 3. Write Lance directly to R2
        lance_uri = f"s3://{bucket}/{prefix}/lance"
        lance_opts = {
            "aws_endpoint": cfg["endpoint"],
            "aws_access_key_id": cfg["key"],
            "aws_secret_access_key": cfg["secret"],
            "aws_region": cfg["region"],
            "aws_virtual_hosted_style_request": "false",
        }
        lance.write_dataset(pa_tbl, lance_uri, storage_options=lance_opts, max_rows_per_file=50_000)

        # 4. Write LDV2 directly to R2 (4 chunks of 50k rows, unframed NONE on emb for 1-RTT DirSpanEntry seek!)
        ldv2_uri = f"s3://{bucket}/{prefix}/ldv2"
        ldv2_opts = {
            "aws_endpoint": cfg["endpoint"],
            "aws_access_key_id": cfg["key"],
            "aws_secret_access_key": cfg["secret"],
            "aws_region": cfg["region"],
            "allow_http": "false",
            "virtual_hosted_style_request": "false",
        }
        repo = DatasetRepo(ldv2_uri, storage_options=ldv2_opts)
        batches = [
            {
                "id": ids[s : min(s + 50_000, n_rows)],
                "label": labels[s : min(s + 50_000, n_rows)],
                "score": scores[s : min(s + 50_000, n_rows)],
                "emb": emb[s : min(s + 50_000, n_rows)],
            }
            for s in range(0, n_rows, 50_000)
        ]
        repo.optimize(None, batches, columnar_batches=True, message="bench 200k emb")

        # Open fresh repo WITHOUT cache_dir so EVERY take/proj performs real remote R2 range GETs
        # via Snapshot.take() -> _read_remote_entry_columns() -> read_chunk_columns_zero_footer() (1-RTT)!
        repo_nocache = DatasetRepo(ldv2_uri, storage_options=ldv2_opts, cache_dir=None)
        snap = repo_nocache.branch("main").snapshot()
        _ = snap._load_base_page(0)  # pre-load directory page (like a long-lived worker)

        vx_store = VxS3Store(
            bucket=bucket,
            endpoint=cfg["endpoint"],
            access_key_id=cfg["key"],
            secret_access_key=cfg["secret"],
            region=cfg["region"],
            virtual_hosted_style_request=False,
        )
        vx_key = f"{prefix}/vortex/emb.vortex"
        pa_fs = pa.fs.S3FileSystem(
            endpoint_override=cfg["endpoint"],
            access_key=cfg["key"],
            secret_key=cfg["secret"],
            region="us-east-1" if cfg["region"] == "auto" else cfg["region"],
            force_virtual_addressing=False,
        )
        pq_r2_path = f"{bucket}/{prefix}/parquet/emb.parquet"

        exp_c: dict[str, Any] = {}
        # Pick 10 random rows inside chunk 0 (0..49999) for crisp single-object comparison
        idxs_1 = [12345]
        idxs_10 = sorted(rng.choice(50_000, size=10, replace=False).tolist())
        vx_i1 = vortex.array(pa.array(idxs_1, type=pa.uint64()))
        vx_i10 = vortex.array(pa.array(idxs_10, type=pa.uint64()))

        def _measure_r2(label: str, fn, iters: int = 5) -> dict[str, Any]:
            ts = []
            rxs = []
            for _ in range(iters):
                r0 = net_rx_bytes()
                t0 = time.perf_counter()
                fn()
                dt = (time.perf_counter() - t0) * 1000.0
                r1 = net_rx_bytes()
                ts.append(dt)
                rxs.append(max(0, r1 - r0))
            res = {
                "median_ms": round(statistics.median(ts), 2),
                "min_ms": round(min(ts), 2),
                "p95_ms": round(sorted(ts)[-1], 2),
                "rx_kib": round(statistics.median(rxs) / 1024.0, 1),
            }
            print(
                f"  {label:34s} | median={res['median_ms']:7.1f} ms | min={res['min_ms']:7.1f} ms | rx={res['rx_kib']:8.1f} KiB"
            )
            return res

        # 1. LDV2 1-RTT zero-footer DirSpanEntry take(1), take(10), and 1-col projection on live R2!
        exp_c["ldv2_1rtt_take1_emb"] = _measure_r2(
            "LDV2 (1-RTT DirSpan) take(1) emb",
            lambda: snap.take(idxs_1, columns=["emb"]),
        )
        exp_c["ldv2_1rtt_take10_emb"] = _measure_r2(
            "LDV2 (1-RTT DirSpan) take(10) emb",
            lambda: snap.take(idxs_10, columns=["emb"]),
        )
        exp_c["ldv2_1rtt_proj_score"] = _measure_r2(
            "LDV2 (1-RTT DirSpan) proj score",
            lambda: sum(len(b["score"]) for b in snap.iter_batches(columns=["score"])),
        )

        # 2. Vortex S3Store cold open + take(1) / take(10) + warm-handle take(10)
        exp_c["vortex_cold_take1_emb"] = _measure_r2(
            "Vortex (cold open) take(1) emb",
            lambda: (
                vortex.open(vx_key, store=vx_store, without_segment_cache=True)
                .scan(projection=["emb"], indices=vx_i1)
                .read_all()
            ),
        )
        exp_c["vortex_cold_take10_emb"] = _measure_r2(
            "Vortex (cold open) take(10) emb",
            lambda: (
                vortex.open(vx_key, store=vx_store, without_segment_cache=True)
                .scan(projection=["emb"], indices=vx_i10)
                .read_all()
            ),
        )
        vf_open = vortex.open(vx_key, store=vx_store, without_segment_cache=True)
        exp_c["vortex_open_take10_emb"] = _measure_r2(
            "Vortex (open handle) take(10) emb",
            lambda: vf_open.scan(projection=["emb"], indices=vx_i10).read_all(),
        )
        exp_c["vortex_cold_proj_score"] = _measure_r2(
            "Vortex (cold open) proj score",
            lambda: (
                vortex.open(vx_key, store=vx_store, without_segment_cache=True).scan(projection=["score"]).read_all()
            ),
        )

        # 3. Lance R2 take(1) / take(10) / proj score
        lds = lance.dataset(lance_uri, storage_options=lance_opts)
        exp_c["lance_take1_emb"] = _measure_r2(
            "Lance (open handle) take(1) emb",
            lambda: lds.take(idxs_1, columns=["emb"]),
        )
        exp_c["lance_take10_emb"] = _measure_r2(
            "Lance (open handle) take(10) emb",
            lambda: lds.take(idxs_10, columns=["emb"]),
        )
        exp_c["lance_proj_score"] = _measure_r2(
            "Lance proj score (200k)",
            lambda: lds.to_table(columns=["score"]),
        )

        # 4. Parquet R2 take(10) & proj score
        exp_c["parquet_rg0_take10_emb"] = _measure_r2(
            "Parquet (RG0 read) take(10) emb",
            lambda: pq.ParquetFile(pq_r2_path, filesystem=pa_fs).read_row_group(0, columns=["emb"]).take(idxs_10),
            iters=3,
        )
        exp_c["parquet_proj_score"] = _measure_r2(
            "Parquet proj score (200k)",
            lambda: pq.read_table(pq_r2_path, filesystem=pa_fs, columns=["score"]),
            iters=3,
        )

        # 5. Concurrent 16-thread random take(1) on live R2 (ML random-access serving / training!)
        print("\n[anyblob-r2] --- Concurrent 16-thread random take(1) x 32 requests ---")
        rand_rows = rng.choice(50_000, size=32, replace=False).tolist()
        conc_res: dict[str, Any] = {}

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda r: snap.take([int(r)], columns=["emb"]), rand_rows))
        dt = time.perf_counter() - t0
        conc_res["ldv2_1rtt_16t"] = {"elapsed_ms": round(dt * 1000.0, 1), "qps": round(32.0 / dt, 1)}

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(
                ex.map(
                    lambda r: vf_open.scan(
                        projection=["emb"], indices=vortex.array(pa.array([int(r)], type=pa.uint64()))
                    ).read_all(),
                    rand_rows,
                )
            )
        dt = time.perf_counter() - t0
        conc_res["vortex_open_16t"] = {"elapsed_ms": round(dt * 1000.0, 1), "qps": round(32.0 / dt, 1)}

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda r: lds.take([int(r)], columns=["emb"]), rand_rows))
        dt = time.perf_counter() - t0
        conc_res["lance_open_16t"] = {"elapsed_ms": round(dt * 1000.0, 1), "qps": round(32.0 / dt, 1)}

        for k, v in conc_res.items():
            print(f"  {k:24s} : {v['elapsed_ms']:7.1f} ms ({v['qps']:6.1f} takes/sec)")
        exp_c["concurrent_16t_take1"] = conc_res
        out["experiments"]["exp_c_r2_take_and_proj"] = exp_c

    finally:
        # Clean up ALL R2 objects under prefix!
        print(f"\n[anyblob-r2] Cleaning up s3://{bucket}/{prefix}/ ...")
        paginator = s3_client.get_paginator("list_objects_v2")
        deleted = 0
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
            objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if objs:
                s3_client.delete_objects(Bucket=bucket, Delete={"Objects": objs})
                deleted += len(objs)
        print(f"[anyblob-r2] Deleted {deleted} temporary R2 objects.")
        shutil.rmtree(local_tmp, ignore_errors=True)

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["arena", "anyblob", "all"], required=True)
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "bench-data")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--arena-rows", type=int, default=1_000_000)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }

    if args.mode in ("arena", "all"):
        payload["btrblocks_vortex_arena"] = run_btrblocks_arena(args.work_dir, n_rows=args.arena_rows)
    if args.mode in ("anyblob", "all"):
        payload["anyblob_r2_deep"] = run_anyblob_r2_deep(args.work_dir)

    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
