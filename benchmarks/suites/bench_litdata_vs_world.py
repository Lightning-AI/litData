#!/usr/bin/env python3
"""Head-to-head competitive benchmark suite: LitData latest (LDV2 + litdata-rs + DLPack) vs 2026 peers.

Suites:
  - storage : W1-W5 columnar/AI storage (Write, Full Scan Hot/Cold, Column Projection Hot/Cold + OS I/O,
              Random Access take(k) Hot/Cold + OS I/O, Filtering & Sidecar Enrichment)
              Engines: LitData v2 (NONE / BP+LZ4 / ZSTD / AES-256-GCM), LitData v1,
                       Vortex (default & compact), Lance, Parquet (Snappy & Zstd),
                       Arrow IPC (mmap), Polars, DuckDB, HuggingFace Datasets
  - dlpack  : W2-DLPack A/B (CPU + CUDA GPU H2D tensor delivery across f32, u16, bf16, fp8_e4m3fn)
              Engines: LDV2 DLPack, LDV2 NumPy/PEP3118, LDV2 StreamingDataset direct,
                       Safetensors, Arrow IPC, Parquet, Vortex, Lance
  - loaders : W6 multi-worker PyTorch ML training DataLoaders (LLM tokens + Multimodal VLM JPEGs)
              Throughput, TTFB, Peak RSS, and Checkpoint save/resume latency & size
              Engines: LitData v2 (thread/process), LitData v1 (thread/process),
                       MosaicML Streaming (MDS), WebDataset, Google Grain (ArrayRecord),
                       HuggingFace Datasets, Lance
  - cloud   : W7 live Cloudflare R2 / S3 remote scan, projection, and sparse take(1)/take(10)
              latency & exact network read amplification
              Engines: LitData v2 (NodeCache cold/warm, 1-RTT DirSpanEntry), Lance, Vortex,
                       PyArrow Parquet, Polars
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

import litdata as ld
from litdata.ldv2 import CODEC_BITPACK, CODEC_LZ4, CODEC_ZSTD, col

# ---------------------------------------------------------------------------
# Measurement & System Helpers
# ---------------------------------------------------------------------------


def drop_os_caches() -> bool:
    """Drop Linux page/dentry/inode caches for true cold NVMe I/O measurement."""
    try:
        subprocess.run(
            ["sudo", "-n", "sh", "-c", "sync && echo 3 > /proc/sys/vm/drop_caches"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        return True
    except Exception:
        return False


def proc_io_read_bytes() -> int:
    """Read Linux `/proc/self/io` `read_bytes` (actual storage bytes read from block layer)."""
    try:
        with open("/proc/self/io", encoding="utf-8") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return 0


def proc_io_write_bytes() -> int:
    try:
        with open("/proc/self/io", encoding="utf-8") as f:
            for line in f:
                if line.startswith("write_bytes:"):
                    return int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return 0


def net_rx_bytes() -> int:
    """Total non-loopback network RX bytes from `/proc/net/dev`."""
    total = 0
    try:
        with open("/proc/net/dev", encoding="utf-8") as f:
            for line in f.readlines()[2:]:
                if ":" not in line:
                    continue
                iface, rest = line.split(":", 1)
                iface = iface.strip()
                if iface == "lo":
                    continue
                cols = rest.split()
                if cols:
                    total += int(cols[0])
    except Exception:
        pass
    return total


def rss_mib() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def time_hot(fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5) -> dict[str, Any]:
    last = None
    for _ in range(warmup):
        last = fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        times.append(time.perf_counter() - t0)
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "runs_s": [round(x, 6) for x in times],
        "result": last,
    }


def time_cold(
    fn: Callable[[], Any],
    *,
    repeats: int = 3,
    before_drop: Callable[[], None] | None = None,
) -> dict[str, Any]:
    times: list[float] = []
    io_reads: list[int] = []
    last = None
    for _ in range(repeats):
        if before_drop is not None:
            before_drop()
        gc.collect()
        dropped = drop_os_caches()
        r0 = proc_io_read_bytes()
        t0 = time.perf_counter()
        last = fn()
        dt = time.perf_counter() - t0
        r1 = proc_io_read_bytes()
        times.append(dt)
        io_reads.append(max(0, r1 - r0))
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "median_io_read_bytes": int(statistics.median(io_reads)),
        "dropped_caches": dropped,
        "result": last,
    }


def safe_run(label: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return fn()
    except Exception as exc:
        print(f"  [SKIP/ERR] {label}: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc(limit=2)
        return {"error": f"{type(exc).__name__}: {exc}"}


def env_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": sys.version.split()[0],
        "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": {},
    }
    for mod_name in [
        "litdata",
        "numpy",
        "pyarrow",
        "polars",
        "duckdb",
        "vortex",
        "lance",
        "safetensors",
        "webdataset",
        "streaming",
        "grain",
        "datasets",
    ]:
        try:
            m = __import__(mod_name)
            meta["packages"][mod_name] = getattr(m, "__version__", "installed")
        except Exception:
            meta["packages"][mod_name] = None
    return meta


# ---------------------------------------------------------------------------
# Data Generators (Deterministic seed=42)
# ---------------------------------------------------------------------------


def make_wide_table(n_rows: int, n_extra_f32: int = 12, emb_dim: int = 64) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    cols: dict[str, np.ndarray] = {
        "id": np.arange(n_rows, dtype=np.int64),
        "bucket": ((np.arange(n_rows, dtype=np.int64) * 100) // max(n_rows, 1)).astype(np.int32),
        "label": rng.integers(0, 1000, size=n_rows, dtype=np.int32),
        "score": rng.random(n_rows, dtype=np.float32),
        "emb": rng.standard_normal((n_rows, emb_dim)).astype(np.float32),
    }
    for k in range(n_extra_f32):
        cols[f"feat_{k:02d}"] = rng.standard_normal(n_rows).astype(np.float32)
    return cols


def wide_dict_to_arrow(cols: dict[str, np.ndarray]) -> pa.Table:
    pa_cols: dict[str, pa.Array] = {}
    for k, v in cols.items():
        if v.ndim == 2:
            pa_cols[k] = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v.shape[1])
        else:
            pa_cols[k] = pa.array(v)
    return pa.table(pa_cols)


def wide_chunk_batches(cols: dict[str, np.ndarray], chunk_size: int) -> list[dict[str, np.ndarray]]:
    n = len(cols["id"])
    return [{k: v[s : min(s + chunk_size, n)] for k, v in cols.items()} for s in range(0, n, chunk_size)]


def _materialize_arrow_table(tbl: pa.Table) -> int:
    """Force full materialization of Arrow columns into contiguous numpy buffers (prevents lazy cheating)."""
    total = 0
    for col_arr in tbl.columns:
        combined = col_arr.combine_chunks()
        if pa.types.is_fixed_size_list(combined.type):
            arr = combined.values.to_numpy(zero_copy_only=False)
        else:
            arr = combined.to_numpy(zero_copy_only=False)
        total += len(arr)
    return tbl.num_rows


# ---------------------------------------------------------------------------
# SUITE 1: STORAGE FORMATS (W1 Write, W2 Scan, W3 Projection, W4 Take, W5 Filter/Enrich)
# ---------------------------------------------------------------------------


def run_suite_storage(work_dir: Path, n_rows: int = 500_000, chunk_size: int = 10_000) -> dict[str, Any]:
    print(
        f"\n==================== SUITE 1: STORAGE (n_rows={n_rows:,}, chunk_size={chunk_size:,}) ====================",
        flush=True,
    )
    sdir = work_dir / "storage"
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True)

    cols = make_wide_table(n_rows)
    raw_bytes = sum(v.nbytes for v in cols.values())
    raw_mib = raw_bytes / (1024 * 1024)
    batches = wide_chunk_batches(cols, chunk_size)
    pa_tbl = wide_dict_to_arrow(cols)
    expected_5pct_rows = int((cols["bucket"] < 5).sum())
    expected_25pct_rows = int((cols["label"] < 250).sum())

    rng = np.random.default_rng(123)
    take_ks = [1, 16, 256, max(1, n_rows // 100)]
    take_indices: dict[int, list[int]] = {
        k: sorted(rng.choice(n_rows, size=k, replace=False).tolist()) for k in take_ks
    }
    take_indices_unsorted: dict[int, list[int]] = {
        k: rng.choice(n_rows, size=k, replace=False).tolist() for k in take_ks
    }

    out: dict[str, Any] = {
        "n_rows": n_rows,
        "chunk_size": chunk_size,
        "raw_mib": round(raw_mib, 2),
        "write": {},
        "full_scan_hot": {},
        "full_scan_cold": {},
        "proj_1col_hot": {},
        "proj_1col_cold": {},
        "proj_2col_hot": {},
        "proj_2col_cold": {},
        "take_hot": {str(k): {} for k in take_ks},
        "take_cold": {str(k): {} for k in take_ks},
        "filter_5pct": {},
        "filter_25pct": {},
        "enrich_add_col": {},
    }
    print(f"Dataset: {n_rows:,} rows x 17 cols = {raw_mib:.2f} MiB raw ({len(batches)} chunks)", flush=True)

    # ---- W1: WRITE ----
    print("\n--- [W1] Sequential Write & Disk Size ---", flush=True)
    paths: dict[str, Path] = {}
    snaps: dict[str, Any] = {}

    # 1a. LDV2 (NONE)
    def _w_ldv2_none() -> dict[str, Any]:
        p = sdir / "ldv2_none"
        paths["ldv2_none"] = p
        t0 = time.perf_counter()
        snap = ld.DatasetRepo(str(p)).optimize(None, batches, columnar_batches=True, message="w1")
        dt = time.perf_counter() - t0
        snaps["ldv2_none"] = snap
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1b. LDV2 (BITPACK + LZ4)
    def _w_ldv2_bp_lz4() -> dict[str, Any]:
        p = sdir / "ldv2_bp_lz4"
        paths["ldv2_bp_lz4"] = p
        cmap = {
            "id": (CODEC_BITPACK, 0),
            "bucket": (CODEC_BITPACK, 0),
            "label": (CODEC_BITPACK, 0),
            "emb": (CODEC_LZ4, 0),
            "score": (CODEC_LZ4, 0),
        }
        t0 = time.perf_counter()
        snap = ld.DatasetRepo(str(p)).optimize(None, batches, codecs=cmap, columnar_batches=True, message="w1")
        dt = time.perf_counter() - t0
        snaps["ldv2_bp_lz4"] = snap
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1c. LDV2 (BITPACK + ZSTD)
    def _w_ldv2_zstd() -> dict[str, Any]:
        p = sdir / "ldv2_zstd"
        paths["ldv2_zstd"] = p
        cmap = {k: ((CODEC_BITPACK, 0) if k in ("id", "bucket", "label") else (CODEC_ZSTD, 3)) for k in cols}
        t0 = time.perf_counter()
        snap = ld.DatasetRepo(str(p)).optimize(None, batches, codecs=cmap, columnar_batches=True, message="w1")
        dt = time.perf_counter() - t0
        snaps["ldv2_zstd"] = snap
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1d. LDV2 (AES-256-GCM)
    def _w_ldv2_aes() -> dict[str, Any]:
        p = sdir / "ldv2_aes"
        paths["ldv2_aes"] = p
        dek = bytes(range(32))
        repo = ld.DatasetRepo(str(p), dek_map={1: dek})
        t0 = time.perf_counter()
        snap = repo.optimize(None, batches, key_id=1, columnar_batches=True, message="w1-enc")
        dt = time.perf_counter() - t0
        snaps["ldv2_aes"] = snap
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1e. LitData v1 (BinaryWriter)
    def _w_litdata_v1() -> dict[str, Any]:
        from litdata.streaming.writer import BinaryWriter

        p = sdir / "litdata_v1"
        p.mkdir(parents=True, exist_ok=True)
        paths["litdata_v1"] = p
        keys = list(cols.keys())
        t0 = time.perf_counter()
        w = BinaryWriter(str(p), chunk_size=chunk_size)
        for i in range(n_rows):
            w.add_item(i, {k: cols[k][i] for k in keys})
        w.done()
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1f. Vortex (default)
    def _w_vortex_default() -> dict[str, Any]:
        import vortex

        p = sdir / "vortex_default.vortex"
        paths["vortex_default"] = p
        t0 = time.perf_counter()
        vortex.io.VortexWriteOptions.default().write(pa_tbl, str(p))
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1g. Vortex (compact)
    def _w_vortex_compact() -> dict[str, Any]:
        import vortex

        p = sdir / "vortex_compact.vortex"
        paths["vortex_compact"] = p
        t0 = time.perf_counter()
        vortex.io.VortexWriteOptions.compact().write(pa_tbl, str(p))
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1h. Lance (stable v2)
    def _w_lance() -> dict[str, Any]:
        import lance

        p = sdir / "dataset.lance"
        paths["lance"] = p
        t0 = time.perf_counter()
        lance.write_dataset(
            pa_tbl, str(p), max_rows_per_file=n_rows, max_rows_per_group=chunk_size, data_storage_version="stable"
        )
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1i. Parquet (Snappy)
    def _w_pq_snappy() -> dict[str, Any]:
        p = sdir / "parquet_snappy.parquet"
        paths["parquet_snappy"] = p
        t0 = time.perf_counter()
        pq.write_table(pa_tbl, p, compression="snappy", row_group_size=chunk_size)
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1j. Parquet (Zstd)
    def _w_pq_zstd() -> dict[str, Any]:
        p = sdir / "parquet_zstd.parquet"
        paths["parquet_zstd"] = p
        t0 = time.perf_counter()
        pq.write_table(pa_tbl, p, compression="zstd", compression_level=3, row_group_size=chunk_size)
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1k. Arrow IPC (Feather mmap)
    def _w_arrow_ipc() -> dict[str, Any]:
        p = sdir / "arrow_ipc.feather"
        paths["arrow_ipc"] = p
        t0 = time.perf_counter()
        with pa.OSFile(str(p), "wb") as sink, pa_ipc.new_file(sink, pa_tbl.schema) as writer:
            for b in pa_tbl.to_batches(max_chunksize=chunk_size):
                writer.write_batch(b)
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    # 1l. HuggingFace Datasets (Arrow mmap)
    def _w_hf_datasets() -> dict[str, Any]:
        import datasets

        p = sdir / "hf_datasets"
        paths["hf_datasets"] = p
        t0 = time.perf_counter()
        ds = datasets.Dataset(pa_tbl)
        ds.save_to_disk(str(p))
        dt = time.perf_counter() - t0
        sz = dir_size_bytes(p) / (1024 * 1024)
        return {
            "mib_s": round(raw_mib / dt, 1),
            "time_ms": round(dt * 1000, 1),
            "disk_mib": round(sz, 2),
            "ratio": round(raw_mib / sz, 2),
        }

    writers = [
        ("LDV2 (NONE)", _w_ldv2_none),
        ("LDV2 (BP+LZ4)", _w_ldv2_bp_lz4),
        ("LDV2 (BP+ZSTD)", _w_ldv2_zstd),
        ("LDV2 (AES-256-GCM)", _w_ldv2_aes),
        ("Vortex (default)", _w_vortex_default),
        ("Vortex (compact)", _w_vortex_compact),
        ("Lance (v2)", _w_lance),
        ("Parquet (Snappy)", _w_pq_snappy),
        ("Parquet (Zstd)", _w_pq_zstd),
        ("Arrow IPC (mmap)", _w_arrow_ipc),
        ("HF Datasets", _w_hf_datasets),
        ("LitData v1", _w_litdata_v1),
    ]
    for name, fn in writers:
        res = safe_run(f"W1:{name}", fn)
        out["write"][name] = res
        if "mib_s" in res:
            print(
                f"  {name:20s}  write: {res['mib_s']:8.1f} MiB/s ({res['time_ms']:7.1f} ms) | disk: {res['disk_mib']:6.2f} MiB ({res['ratio']:.2f}x)",
                flush=True,
            )

    # Helper closures for W2 / W3 / W4
    def _release_ldv2_mmaps() -> None:
        for s in snaps.values():
            if hasattr(s, "close"):
                s.close()

    def _ldv2_scan(key: str, columns: list[str] | None = None, fresh: bool = False) -> tuple[int, float]:
        t0 = time.perf_counter()
        if fresh:
            dek_map = {1: bytes(range(32))} if key == "ldv2_aes" else None
            snap = ld.DatasetRepo(str(paths[key]), dek_map=dek_map).branch("main").snapshot()
        else:
            snap = snaps[key]
        ttfb = None
        n = 0
        try:
            for b in snap.iter_batches(columns=columns):
                if ttfb is None:
                    ttfb = time.perf_counter() - t0
                first_col = next(iter(b.values()))
                n += len(first_col)
        finally:
            if fresh and hasattr(snap, "close"):
                snap.close()
        assert n == n_rows, f"expected {n_rows}, got {n}"
        return n, (ttfb or 0.0) * 1000.0

    def _vortex_scan(key: str, columns: list[str] | None = None, mmap: bool = True) -> tuple[int, float]:
        import vortex

        t0 = time.perf_counter()
        vf = vortex.open(str(paths[key]), memory_map=mmap)
        ttfb = None
        n = 0
        for batch in vf.scan(projection=columns).to_arrow():
            if ttfb is None:
                ttfb = time.perf_counter() - t0
            for arr in batch.columns:
                if pa.types.is_fixed_size_list(arr.type):
                    _ = arr.values.to_numpy(zero_copy_only=False)
                else:
                    _ = arr.to_numpy(zero_copy_only=False)
            n += batch.num_rows
        assert n == n_rows
        return n, (ttfb or 0.0) * 1000.0

    def _lance_scan(columns: list[str] | None = None) -> tuple[int, float]:
        import lance

        t0 = time.perf_counter()
        ds = lance.dataset(str(paths["lance"]))
        ttfb = None
        n = 0
        for batch in ds.to_batches(columns=columns, batch_size=chunk_size):
            if ttfb is None:
                ttfb = time.perf_counter() - t0
            for arr in batch.columns:
                if pa.types.is_fixed_size_list(arr.type):
                    _ = arr.values.to_numpy(zero_copy_only=False)
                else:
                    _ = arr.to_numpy(zero_copy_only=False)
            n += batch.num_rows
        assert n == n_rows
        return n, (ttfb or 0.0) * 1000.0

    def _pq_scan(key: str, columns: list[str] | None = None) -> tuple[int, float]:
        t0 = time.perf_counter()
        tbl = pq.read_table(paths[key], columns=columns)
        ttfb = (time.perf_counter() - t0) * 1000.0
        n = _materialize_arrow_table(tbl)
        assert n == n_rows
        return n, ttfb

    def _arrow_ipc_scan(columns: list[str] | None = None) -> tuple[int, float]:
        t0 = time.perf_counter()
        ttfb = None
        n = 0
        with pa.memory_map(str(paths["arrow_ipc"]), "rb") as src:
            reader = pa_ipc.open_file(src)
            for i in range(reader.num_record_batches):
                batch = reader.get_batch(i)
                if columns is not None:
                    batch = batch.select(columns)
                if ttfb is None:
                    ttfb = time.perf_counter() - t0
                for arr in batch.columns:
                    if pa.types.is_fixed_size_list(arr.type):
                        _ = arr.values.to_numpy(zero_copy_only=False)
                    else:
                        _ = arr.to_numpy(zero_copy_only=False)
                n += batch.num_rows
        assert n == n_rows
        return n, (ttfb or 0.0) * 1000.0

    def _polars_scan(columns: list[str] | None = None) -> tuple[int, float]:
        import polars as pl

        t0 = time.perf_counter()
        df = pl.read_parquet(paths["parquet_snappy"], columns=columns)
        ttfb = (time.perf_counter() - t0) * 1000.0
        assert df.height == n_rows
        return df.height, ttfb

    def _duckdb_scan(columns: list[str] | None = None) -> tuple[int, float]:
        import duckdb

        sel = "*" if columns is None else ", ".join(columns)
        t0 = time.perf_counter()
        tbl = duckdb.sql(f"SELECT {sel} FROM read_parquet('{paths['parquet_snappy']}')").to_arrow_table()
        ttfb = (time.perf_counter() - t0) * 1000.0
        n = _materialize_arrow_table(tbl)
        assert n == n_rows
        return n, ttfb

    def _hf_scan(columns: list[str] | None = None) -> tuple[int, float]:
        import datasets

        t0 = time.perf_counter()
        ds = datasets.load_from_disk(str(paths["hf_datasets"]))
        tbl = ds.data.table if columns is None else ds.data.table.select(columns)
        ttfb = (time.perf_counter() - t0) * 1000.0
        n = _materialize_arrow_table(tbl)
        assert n == n_rows
        return n, ttfb

    def _v1_scan(columns: list[str] | None = None) -> tuple[int, float]:
        t0 = time.perf_counter()
        ds_v1 = ld.StreamingDataset(str(paths["litdata_v1"]), shuffle=False, allow_pickle=True)
        n_total = len(ds_v1)
        ttfb = None
        n = 0
        for i in range(n_total):
            row = ds_v1[i]
            if ttfb is None:
                ttfb = time.perf_counter() - t0
            if columns is not None:
                _ = tuple(row[col_name] for col_name in columns)
            n += 1
        assert n == n_rows
        return n, (ttfb or 0.0) * 1000.0

    scan_arms: list[tuple[str, Callable[[list[str] | None, bool], tuple[int, float]]]] = [
        ("LDV2 (NONE)", lambda c, cold: _ldv2_scan("ldv2_none", c, fresh=cold)),
        ("LDV2 (BP+LZ4)", lambda c, cold: _ldv2_scan("ldv2_bp_lz4", c, fresh=cold)),
        ("LDV2 (BP+ZSTD)", lambda c, cold: _ldv2_scan("ldv2_zstd", c, fresh=cold)),
        ("LDV2 (AES-256-GCM)", lambda c, cold: _ldv2_scan("ldv2_aes", c, fresh=cold)),
        ("Vortex (default, mmap)", lambda c, cold: _vortex_scan("vortex_default", c, mmap=True)),
        ("Vortex (default, io)", lambda c, cold: _vortex_scan("vortex_default", c, mmap=False)),
        ("Vortex (compact, mmap)", lambda c, cold: _vortex_scan("vortex_compact", c, mmap=True)),
        ("Lance (v2)", lambda c, cold: _lance_scan(c)),
        ("Parquet (Snappy)", lambda c, cold: _pq_scan("parquet_snappy", c)),
        ("Parquet (Zstd)", lambda c, cold: _pq_scan("parquet_zstd", c)),
        ("Arrow IPC (mmap)", lambda c, cold: _arrow_ipc_scan(c)),
        ("Polars (Parquet)", lambda c, cold: _polars_scan(c)),
        ("DuckDB (Parquet)", lambda c, cold: _duckdb_scan(c)),
        ("HF Datasets (Arrow)", lambda c, cold: _hf_scan(c)),
        ("LitData v1", lambda c, cold: _v1_scan(c)),
    ]

    # ---- W2: FULL SCAN (Hot & Cold) ----
    print("\n--- [W2] Full-Dataset Scan (Hot & Cold) ---", flush=True)
    for name, fn in scan_arms:
        reps_hot = 2 if name == "LitData v1" else 5
        warm = 0 if name == "LitData v1" else 1
        r_hot = safe_run(
            f"W2-hot:{name}",
            lambda fn=fn, warm=warm, reps_hot=reps_hot: time_hot(
                lambda: fn(None, False), warmup=warm, repeats=reps_hot
            ),
        )
        if "median_s" in r_hot:
            dt = r_hot["median_s"]
            ttfb_ms = r_hot["result"][1]
            out["full_scan_hot"][name] = {
                "mib_s": round(raw_mib / dt, 1),
                "rows_s": round(n_rows / dt, 0),
                "time_ms": round(dt * 1000, 2),
                "ttfb_ms": round(ttfb_ms, 2),
            }
        else:
            out["full_scan_hot"][name] = r_hot

        reps_cold = 1 if name == "LitData v1" else 3
        r_cold = safe_run(
            f"W2-cold:{name}",
            lambda fn=fn, reps_cold=reps_cold: time_cold(
                lambda: fn(None, True), repeats=reps_cold, before_drop=_release_ldv2_mmaps
            ),
        )
        if "median_s" in r_cold:
            dt = r_cold["median_s"]
            io_mib = r_cold["median_io_read_bytes"] / (1024 * 1024)
            out["full_scan_cold"][name] = {
                "mib_s": round(raw_mib / dt, 1),
                "rows_s": round(n_rows / dt, 0),
                "time_ms": round(dt * 1000, 2),
                "os_read_mib": round(io_mib, 2),
            }
        else:
            out["full_scan_cold"][name] = r_cold

        h_s = (
            f"{out['full_scan_hot'][name].get('mib_s', 'ERR'):>8}"
            if isinstance(out["full_scan_hot"][name], dict)
            else "ERR"
        )
        c_s = (
            f"{out['full_scan_cold'][name].get('mib_s', 'ERR'):>8}"
            if isinstance(out["full_scan_cold"][name], dict)
            else "ERR"
        )
        io_s = (
            f"{out['full_scan_cold'][name].get('os_read_mib', 0):6.1f} MiB"
            if "os_read_mib" in out["full_scan_cold"][name]
            else "   N/A"
        )
        print(f"  {name:24s}  hot: {h_s} MiB/s | cold: {c_s} MiB/s (OS read: {io_s})", flush=True)

    # ---- W3: COLUMN PROJECTION (1/17 and 2/17, Hot & Cold + OS I/O) ----
    for proj_key, proj_cols in [("proj_1col", ["label"]), ("proj_2col", ["id", "score"])]:
        print(f"\n--- [W3] Column Projection {proj_cols} (Hot & Cold + OS I/O) ---", flush=True)
        for name, fn in scan_arms:
            if name == "LitData v1" and proj_key == "proj_2col":
                continue
            reps_hot = 1 if name == "LitData v1" else 5
            warm = 0 if name == "LitData v1" else 1
            r_hot = safe_run(
                f"W3-hot:{proj_key}:{name}",
                lambda fn=fn, proj_cols=proj_cols, warm=warm, reps_hot=reps_hot: time_hot(
                    lambda: fn(proj_cols, False), warmup=warm, repeats=reps_hot
                ),
            )
            if "median_s" in r_hot:
                dt = r_hot["median_s"]
                out[f"{proj_key}_hot"][name] = {"rows_s": round(n_rows / dt, 0), "time_ms": round(dt * 1000, 2)}
            else:
                out[f"{proj_key}_hot"][name] = r_hot

            reps_cold = 1 if name == "LitData v1" else 3
            r_cold = safe_run(
                f"W3-cold:{proj_key}:{name}",
                lambda fn=fn, proj_cols=proj_cols, reps_cold=reps_cold: time_cold(
                    lambda: fn(proj_cols, True), repeats=reps_cold, before_drop=_release_ldv2_mmaps
                ),
            )
            if "median_s" in r_cold:
                dt = r_cold["median_s"]
                io_mib = r_cold["median_io_read_bytes"] / (1024 * 1024)
                out[f"{proj_key}_cold"][name] = {
                    "rows_s": round(n_rows / dt, 0),
                    "time_ms": round(dt * 1000, 2),
                    "os_read_mib": round(io_mib, 2),
                }
            else:
                out[f"{proj_key}_cold"][name] = r_cold

            h_ms = out[f"{proj_key}_hot"][name].get("time_ms", -1)
            c_ms = out[f"{proj_key}_cold"][name].get("time_ms", -1)
            c_io = out[f"{proj_key}_cold"][name].get("os_read_mib", -1)
            print(
                f"  {name:24s}  hot: {h_ms:7.2f} ms ({n_rows / max(h_ms / 1000, 1e-6) / 1e6:6.2f}M/s) | cold: {c_ms:7.2f} ms (OS read: {c_io:6.2f} MiB)",
                flush=True,
            )

    # ---- W4: RANDOM ACCESS take(k) (Hot & Cold + OS I/O) ----
    print("\n--- [W4] Random Access take(k) (Hot & Cold + OS I/O) ---", flush=True)
    # Pre-open handles for hot take; fresh handles for cold take!
    import datasets as hf_ds
    import lance as lance_mod
    import vortex as vortex_mod

    _v1_hot = ld.StreamingDataset(str(paths["litdata_v1"]), shuffle=False, allow_pickle=True)
    _ = len(_v1_hot)

    def _open_w4_hot_handles() -> dict[str, Any]:
        return {
            "ldv2_none": snaps["ldv2_none"],
            "ldv2_bp_lz4": snaps["ldv2_bp_lz4"],
            "vortex_def": vortex_mod.open(str(paths["vortex_default"]), memory_map=True),
            "vortex_cmp": vortex_mod.open(str(paths["vortex_compact"]), memory_map=True),
            "lance": lance_mod.dataset(str(paths["lance"])),
            "hf": hf_ds.load_from_disk(str(paths["hf_datasets"])),
            "v1": _v1_hot,
        }

    hot_handles: dict[str, Any] = {}

    def _release_w4_mmaps() -> None:
        _release_ldv2_mmaps()
        hot_handles.clear()

    def _make_take_arms(k: int) -> list[tuple[str, Callable[[bool], int]]]:
        idxs = take_indices[k]
        idxs_u = take_indices_unsorted[k]
        vtx_idx_arr = vortex_mod.array(pa.array(idxs, type=pa.uint64()))

        def _ldv2_take(key: str, cold: bool) -> int:
            s = ld.DatasetRepo(str(paths[key])).branch("main").snapshot() if cold else hot_handles[key]
            try:
                got = s.take(idxs_u)
                assert len(got["id"]) == k
            finally:
                if cold and hasattr(s, "close"):
                    s.close()
            return k

        def _vortex_take(key: str, hkey: str, cold: bool) -> int:
            vf = (
                vortex_mod.open(str(paths[key]), memory_map=not cold, without_segment_cache=cold)
                if cold
                else hot_handles[hkey]
            )
            tbl = vf.scan(indices=vtx_idx_arr).read_all().to_arrow_table()
            _materialize_arrow_table(tbl)
            assert tbl.num_rows == k
            return k

        def _lance_take(cold: bool) -> int:
            ds = lance_mod.dataset(str(paths["lance"])) if cold else hot_handles["lance"]
            tbl = ds.take(idxs_u)
            _materialize_arrow_table(tbl)
            assert tbl.num_rows == k
            return k

        def _pq_take(key: str, cold: bool) -> int:
            # Parquet has no sub-row-group random seek; read only touching row groups + take.
            pf = pq.ParquetFile(paths[key])
            rg_to_local: dict[int, list[int]] = {}
            for row_i in idxs:
                rg = row_i // chunk_size
                rg_to_local.setdefault(rg, []).append(row_i - rg * chunk_size)
            parts = []
            for rg, locs in rg_to_local.items():
                rg_tbl = pf.read_row_group(rg)
                parts.append(rg_tbl.take(locs))
            tbl = pa.concat_tables(parts)
            _materialize_arrow_table(tbl)
            assert tbl.num_rows == k
            return k

        def _ipc_take(cold: bool) -> int:
            with pa.memory_map(str(paths["arrow_ipc"]), "rb") as src:
                reader = pa_ipc.open_file(src)
                rg_to_local: dict[int, list[int]] = {}
                for row_i in idxs:
                    rg = row_i // chunk_size
                    rg_to_local.setdefault(rg, []).append(row_i - rg * chunk_size)
                parts = [reader.get_batch(rg).take(locs) for rg, locs in rg_to_local.items()]
                tbl = pa.Table.from_batches(parts)
                _materialize_arrow_table(tbl)
                assert tbl.num_rows == k
                return k

        def _hf_take(cold: bool) -> int:
            ds = hf_ds.load_from_disk(str(paths["hf_datasets"])) if cold else hot_handles["hf"]
            tbl = ds.data.table.take(idxs_u)
            _materialize_arrow_table(tbl)
            assert tbl.num_rows == k
            return k

        def _v1_take(cold: bool) -> int:
            if cold:
                ds_v1 = ld.StreamingDataset(str(paths["litdata_v1"]), shuffle=False, allow_pickle=True)
                _ = len(ds_v1)
            else:
                ds_v1 = hot_handles["v1"]
            got = [ds_v1[i] for i in idxs_u]
            assert len(got) == k
            return k

        return [
            ("LDV2 (NONE)", lambda cold: _ldv2_take("ldv2_none", cold)),
            ("LDV2 (BP+LZ4)", lambda cold: _ldv2_take("ldv2_bp_lz4", cold)),
            ("Vortex (default)", lambda cold: _vortex_take("vortex_default", "vortex_def", cold)),
            ("Vortex (compact)", lambda cold: _vortex_take("vortex_compact", "vortex_cmp", cold)),
            ("Lance (v2)", _lance_take),
            ("Parquet (Snappy)", lambda cold: _pq_take("parquet_snappy", cold)),
            ("Arrow IPC (mmap)", _ipc_take),
            ("HF Datasets (Arrow)", _hf_take),
            ("LitData v1", _v1_take),
        ]

    for k in take_ks:
        print(f"  [take k={k}]", flush=True)
        for name, fn in _make_take_arms(k):
            if name == "LitData v1" and k >= 1000:
                continue
            warm = 0 if (name == "LitData v1" and k >= 256) else 1
            reps_h = 1 if (name == "LitData v1" and k >= 256) else 7
            reps_c = 1 if (name == "LitData v1" and k >= 256) else 3
            hot_handles.clear()
            hot_handles.update(_open_w4_hot_handles())
            r_hot = safe_run(
                f"W4-hot:k={k}:{name}",
                lambda fn=fn, warm=warm, reps_h=reps_h: time_hot(lambda: fn(False), warmup=warm, repeats=reps_h),
            )
            r_cold = safe_run(
                f"W4-cold:k={k}:{name}",
                lambda fn=fn, reps_c=reps_c: time_cold(lambda: fn(True), repeats=reps_c, before_drop=_release_w4_mmaps),
            )
            if "median_s" in r_hot:
                out["take_hot"][str(k)][name] = {"time_ms": round(r_hot["median_s"] * 1000, 3)}
            else:
                out["take_hot"][str(k)][name] = r_hot
            if "median_s" in r_cold:
                out["take_cold"][str(k)][name] = {
                    "time_ms": round(r_cold["median_s"] * 1000, 3),
                    "os_read_mib": round(r_cold["median_io_read_bytes"] / (1024 * 1024), 3),
                }
            else:
                out["take_cold"][str(k)][name] = r_cold
            hms = out["take_hot"][str(k)][name].get("time_ms", -1)
            cms = out["take_cold"][str(k)][name].get("time_ms", -1)
            cio = out["take_cold"][str(k)][name].get("os_read_mib", -1)
            print(f"    {name:22s}  hot: {hms:8.3f} ms | cold: {cms:8.3f} ms (OS read: {cio:7.3f} MiB)", flush=True)

    # ---- W5: SELECTIVE FILTERING & ENRICHMENT ----
    print("\n--- [W5] Selective Filtering (5% monotonic & 25% random) ---", flush=True)
    # Build LDV2 Roaring LDSV views first (record build time + materialized scan time!)
    b_none = ld.DatasetRepo(str(paths["ldv2_none"])).branch("main")
    t0 = time.perf_counter()
    snap_v5 = b_none.create_view("v_5pct", where=col("bucket") < 5)
    dt_v5_build = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    snap_v25 = b_none.create_view("v_25pct", where=col("label") < 250)
    dt_v25_build = (time.perf_counter() - t0) * 1000.0

    def _run_filters(
        pct_key: str, expected_n: int, view_name: str, snap_v: Any, col_name: str, thresh: int, build_ms: float
    ) -> None:
        import duckdb
        import polars as pl
        import vortex.expr as ve

        arms: list[tuple[str, Callable[[], int]]] = [
            (
                "LDV2 (Roaring LDSV)",
                lambda: sum(len(b["id"]) for b in snap_v.iter_batches(columns=["id", "score"], view=view_name)),
            ),
            (
                "LDV2 (live ZoneMap+filter)",
                lambda: sum(
                    len(b["id"])
                    for b in snaps["ldv2_none"].iter_batches(columns=["id", "score"], where=col(col_name) < thresh)
                ),
            ),
            (
                "Vortex (default, pushdown)",
                lambda: _materialize_arrow_table(
                    vortex_mod.open(str(paths["vortex_default"]), memory_map=True)
                    .scan(
                        projection=["id", "score"], expr=ve.column(col_name) < ve.literal(vortex_mod.int_(32), thresh)
                    )
                    .read_all()
                    .to_arrow_table()
                ),
            ),
            (
                "Lance (scanner filter)",
                lambda: _materialize_arrow_table(
                    lance_mod.dataset(str(paths["lance"])).to_table(
                        columns=["id", "score"], filter=f"{col_name} < {thresh}"
                    )
                ),
            ),
            (
                "Parquet (Snappy filter)",
                lambda: _materialize_arrow_table(
                    pq.read_table(paths["parquet_snappy"], columns=["id", "score"], filters=[(col_name, "<", thresh)])
                ),
            ),
            (
                "Polars (scan_parquet)",
                lambda: (
                    pl.scan_parquet(paths["parquet_snappy"])
                    .filter(pl.col(col_name) < thresh)
                    .select(["id", "score"])
                    .collect()
                    .height
                ),
            ),
            (
                "DuckDB (Parquet)",
                lambda: _materialize_arrow_table(
                    duckdb.sql(
                        f"SELECT id, score FROM read_parquet('{paths['parquet_snappy']}') WHERE {col_name} < {thresh}"
                    ).to_arrow_table()
                ),
            ),
        ]
        print(
            f"  [{pct_key}: {col_name} < {thresh}, expected={expected_n:,} rows] (LDV2 view build: {build_ms:.1f} ms)",
            flush=True,
        )
        for name, fn in arms:
            r = safe_run(f"W5:{pct_key}:{name}", lambda fn=fn: time_hot(fn, warmup=1, repeats=5))
            if "median_s" in r:
                assert r["result"] == expected_n, f"{name}: got {r['result']} != {expected_n}"
                dt = r["median_s"]
                entry = {"time_ms": round(dt * 1000, 2), "rows_s": round(expected_n / dt, 0)}
                if "LDSV" in name:
                    entry["view_build_ms"] = round(build_ms, 2)
                out[pct_key][name] = entry
                print(f"    {name:28s}  {dt * 1000:7.2f} ms ({expected_n / dt / 1e6:6.2f}M matched rows/s)", flush=True)
            else:
                out[pct_key][name] = r

    _run_filters("filter_5pct", expected_5pct_rows, "v_5pct", snap_v5, "bucket", 5, dt_v5_build)
    _run_filters("filter_25pct", expected_25pct_rows, "v_25pct", snap_v25, "label", 250, dt_v25_build)

    # Column Enrichment (add 1 f32 column to 500k rows)
    print("\n--- [W5b] Column Enrichment (add 1 float32 quality column to 500k rows) ---", flush=True)
    quality = (cols["score"] * 2.0 + 0.1).astype(np.float32)

    def _enrich_ldv2() -> dict[str, Any]:
        sz_before = dir_size_bytes(paths["ldv2_none"])
        t0 = time.perf_counter()
        s_enr = b_none.add_columns(
            lambda batch: {
                "quality_f32": (np.asarray(batch["score"], dtype=np.float32) * 2.0 + 0.1).astype(np.float32)
            },
            input_columns=["score"],
            layer="quality_layer",
        )
        dt = time.perf_counter() - t0
        delta_mib = (dir_size_bytes(paths["ldv2_none"]) - sz_before) / (1024 * 1024)
        # Verify joined scan
        t_j = time_hot(
            lambda: sum(len(b["quality_f32"]) for b in s_enr.iter_batches(columns=["id", "quality_f32"])),
            warmup=1,
            repeats=5,
        )
        return {
            "time_ms": round(dt * 1000, 2),
            "delta_mib": round(delta_mib, 2),
            "joined_scan_ms": round(t_j["median_s"] * 1000, 2),
        }

    def _enrich_lance() -> dict[str, Any]:
        p_l = sdir / "dataset_enrich.lance"
        shutil.copytree(paths["lance"], p_l)
        sz_before = dir_size_bytes(p_l)
        ds = lance_mod.dataset(str(p_l))
        t0 = time.perf_counter()
        ds.add_columns(pa.table({"quality_f32": pa.array(quality)}))
        dt = time.perf_counter() - t0
        delta_mib = (dir_size_bytes(p_l) - sz_before) / (1024 * 1024)
        ds2 = lance_mod.dataset(str(p_l))
        t_j = time_hot(
            lambda: _materialize_arrow_table(ds2.to_table(columns=["id", "quality_f32"])), warmup=1, repeats=5
        )
        return {
            "time_ms": round(dt * 1000, 2),
            "delta_mib": round(delta_mib, 2),
            "joined_scan_ms": round(t_j["median_s"] * 1000, 2),
        }

    def _enrich_parquet_rewrite() -> dict[str, Any]:
        p_out = sdir / "parquet_enriched.parquet"
        t0 = time.perf_counter()
        tbl = pq.read_table(paths["parquet_snappy"]).append_column("quality_f32", pa.array(quality))
        pq.write_table(tbl, p_out, compression="snappy", row_group_size=chunk_size)
        dt = time.perf_counter() - t0
        delta_mib = dir_size_bytes(p_out) / (1024 * 1024)
        t_j = time_hot(
            lambda: _materialize_arrow_table(pq.read_table(p_out, columns=["id", "quality_f32"])), warmup=1, repeats=5
        )
        return {
            "time_ms": round(dt * 1000, 2),
            "delta_mib": round(delta_mib, 2),
            "joined_scan_ms": round(t_j["median_s"] * 1000, 2),
        }

    for name, fn in [
        ("LDV2 (.col.ld2 sidecar)", _enrich_ldv2),
        ("Lance (add_columns)", _enrich_lance),
        ("Parquet (full rewrite)", _enrich_parquet_rewrite),
    ]:
        res = safe_run(f"W5b:{name}", fn)
        out["enrich_add_col"][name] = res
        if "time_ms" in res:
            print(
                f"  {name:26s}  add: {res['time_ms']:7.2f} ms | delta disk: {res['delta_mib']:6.2f} MiB | joined scan: {res['joined_scan_ms']:6.2f} ms",
                flush=True,
            )

    return out


# ---------------------------------------------------------------------------
# SUITE 2: DLPACK A/B & ZERO-COPY PYTORCH TENSOR DELIVERY (CPU + H200 GPU)
# ---------------------------------------------------------------------------


def run_suite_dlpack(work_dir: Path) -> dict[str, Any]:
    print("\n==================== SUITE 2: DLPACK A/B & PYTORCH TENSOR DELIVERY ====================", flush=True)
    ddir = work_dir / "dlpack"
    if ddir.exists():
        shutil.rmtree(ddir)
    ddir.mkdir(parents=True)

    from litdata.ldv2.stream import Ldv2StreamingDataset
    from litdata.ldv2.types import (
        TYPE_BF16,
        TYPE_F32,
        TYPE_FP8_E4M3FN,
        TYPE_U16,
        RawTypedTensor,
    )

    try:
        from litdata.ldv2.types import decode_dlpack_view
    except ImportError:
        decode_dlpack_view = None
    has_dlpack = decode_dlpack_view is not None and hasattr(Ldv2StreamingDataset, "read_chunk_columns_dlpack")
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file as st_save_file

        has_safetensors = True
    except ImportError:
        safe_open = None
        st_save_file = None
        has_safetensors = False

    try:
        import vortex
    except ImportError:
        vortex = None

    try:
        import lance
    except ImportError:
        lance = None

    has_cuda = torch.cuda.is_available()
    out: dict[str, Any] = {"cuda": has_cuda, "workloads": {}}

    specs = [
        ("f32_emb_256", 128_000, 256, 4_000, torch.float32, TYPE_F32, np.float32),
        ("u16_tok_2048", 64_000, 2048, 2_000, torch.uint16, TYPE_U16, np.uint16),
        ("bf16_emb_256", 128_000, 256, 4_000, torch.bfloat16, TYPE_BF16, None),
        ("fp8_e4m3_256", 128_000, 256, 4_000, torch.float8_e4m3fn, TYPE_FP8_E4M3FN, None),
    ]

    for wname, n_rows, dim, chunk_rows, td, ldv2_tid, np_dt in specs:
        wdir = ddir / wname
        wdir.mkdir(parents=True)
        n_chunks = n_rows // chunk_rows
        if td == torch.float32:
            src_t = torch.randn((n_rows, dim), dtype=torch.float32)
        elif td == torch.uint16:
            src_t = torch.randint(0, 50000, (n_rows, dim), dtype=torch.int32).to(torch.uint16)
        elif td == torch.bfloat16:
            src_t = torch.randn((n_rows, dim), dtype=torch.bfloat16)
        else:
            src_t = torch.randn((n_rows, dim), dtype=torch.float32).clamp(-200, 200).to(torch.float8_e4m3fn)

        nbytes = src_t.numel() * src_t.element_size()
        mib = nbytes / (1024 * 1024)
        print(f"\n--- [{wname}] ({n_rows:,} x {dim} {td}, {mib:.1f} MiB, {n_chunks} chunks) ---", flush=True)

        # Write LDV2
        p_ldv2 = wdir / "ldv2"
        repo = ld.DatasetRepo(str(p_ldv2))
        ldv2_batches = []
        for ci in range(n_chunks):
            sl = src_t[ci * chunk_rows : (ci + 1) * chunk_rows].contiguous()
            if np_dt is not None:
                ldv2_batches.append({"x": sl.numpy()})
            else:
                raw_u8 = sl.view(torch.uint8).numpy()
                ldv2_batches.append(
                    {"x": [RawTypedTensor(ldv2_tid, (dim,), raw_u8[r].tobytes()) for r in range(chunk_rows)]}
                )
        snap = repo.optimize(None, ldv2_batches, columnar_batches=True, message="dlpack-bench")
        ds_stream = Ldv2StreamingDataset(repo, shuffle=False)
        ds_stream._ensure_chunk_index()

        # Write Safetensors (sharded identically into n_chunks files for fair chunked streaming, plus single file!)
        p_st_single = wdir / "single.safetensors"
        st_files: list[Path] = []
        if has_safetensors:
            st_save_file({"x": src_t}, str(p_st_single))
            p_st_dir = wdir / "st_shards"
            p_st_dir.mkdir()
            for ci in range(n_chunks):
                fp = p_st_dir / f"shard_{ci:04d}.safetensors"
                st_save_file({"x": src_t[ci * chunk_rows : (ci + 1) * chunk_rows].contiguous()}, str(fp))
                st_files.append(fp)

        # Write Arrow IPC & Parquet & Vortex & Lance (for native NumPy/Arrow dtypes; for bf16/fp8 store raw u16/u8!)
        if td == torch.bfloat16:
            arrow_flat = pa.array(src_t.view(torch.uint16).numpy().reshape(-1))
        elif td == torch.float8_e4m3fn:
            arrow_flat = pa.array(src_t.view(torch.uint8).numpy().reshape(-1))
        else:
            arrow_flat = pa.array(src_t.numpy().reshape(-1))
        pa_tbl = pa.table({"x": pa.FixedSizeListArray.from_arrays(arrow_flat, dim)})

        p_ipc = wdir / "data.feather"
        with pa.OSFile(str(p_ipc), "wb") as sink, pa_ipc.new_file(sink, pa_tbl.schema) as wr:
            for b in pa_tbl.to_batches(max_chunksize=chunk_rows):
                wr.write_batch(b)
        p_pq = wdir / "data.parquet"
        pq.write_table(pa_tbl, p_pq, compression="snappy", row_group_size=chunk_rows)
        p_vtx = wdir / "data.vortex"
        if vortex is not None:
            vortex.io.VortexWriteOptions.default().write(pa_tbl, str(p_vtx))
        p_lance = wdir / "data.lance"
        if lance is not None:
            lance.write_dataset(
                pa_tbl,
                str(p_lance),
                max_rows_per_file=n_rows,
                max_rows_per_group=chunk_rows,
                data_storage_version="stable",
            )

        def _arrow_col_to_torch(arr: pa.FixedSizeListArray) -> torch.Tensor:
            np_flat = arr.values.to_numpy(zero_copy_only=False)
            t = torch.from_numpy(np_flat).reshape(-1, dim)
            if td == torch.bfloat16:
                return t.view(torch.bfloat16)
            if td == torch.float8_e4m3fn:
                return t.view(torch.float8_e4m3fn)
            return t

        def _consume(t: torch.Tensor, to_gpu: bool) -> int:
            if to_gpu:
                g = t.to("cuda", non_blocking=True)
                return int(g.shape[0])
            # Read 100% of tensor bytes uniformly across f32/u16/bf16/fp8 so both hot RAM
            # bandwidth and cold NVMe page faulting are genuinely exercised.
            raw_u8 = t.view(torch.uint8).reshape(-1)
            _ = int(raw_u8.view(torch.int64).sum().item()) if raw_u8.numel() % 8 == 0 else int(raw_u8.sum().item())
            return int(t.shape[0])

        hot_st_sharded: list[Any] = []
        hot_st_single: list[Any] = []
        hot_ipc: list[Any] = []
        hot_vtx: list[Any] = []
        hot_lance: list[Any] = []

        def _release_dlpack_mmaps() -> None:
            if hasattr(snap, "close"):
                snap.close()
            if hasattr(ds_stream, "_row_reader_lru"):
                ds_stream._row_reader_lru.clear()
            for f in hot_st_sharded:
                f.__exit__(None, None, None)
            hot_st_sharded.clear()
            for f in hot_st_single:
                f.__exit__(None, None, None)
            hot_st_single.clear()
            for src, _rd in hot_ipc:
                src.close()
            hot_ipc.clear()
            hot_vtx.clear()
            hot_lance.clear()

        def _ensure_hot_st_sharded() -> list[Any]:
            if not hot_st_sharded:
                for fp in st_files:
                    ctx = safe_open(str(fp), framework="pt", device="cpu")
                    ctx.__enter__()
                    hot_st_sharded.append(ctx)
            return hot_st_sharded

        def _ensure_hot_st_single() -> Any:
            if not hot_st_single:
                ctx = safe_open(str(p_st_single), framework="pt", device="cpu")
                ctx.__enter__()
                hot_st_single.append(ctx)
            return hot_st_single[0]

        def _ensure_hot_ipc() -> Any:
            if not hot_ipc:
                src = pa.memory_map(str(p_ipc), "rb")
                rd = pa_ipc.open_file(src)
                hot_ipc.append((src, rd))
            return hot_ipc[0][1]

        def _ensure_hot_vtx() -> Any:
            if not hot_vtx:
                hot_vtx.append(vortex.open(str(p_vtx), memory_map=True))
            return hot_vtx[0]

        def _ensure_hot_lance() -> Any:
            if not hot_lance:
                hot_lance.append(lance.dataset(str(p_lance)))
            return hot_lance[0]

        # Arm definitions returning total rows delivered; `cold=True` opens fresh handles & closes them.
        def _arm_ldv2_dlpack(to_gpu: bool, cold: bool) -> int:
            tot = 0
            try:
                for ci in range(n_chunks):
                    views = ds_stream.read_chunk_columns_dlpack(ci, columns=["x"])
                    t = torch.from_dlpack(views["x"])
                    assert t.dtype == td
                    assert tuple(t.shape) == (chunk_rows, dim)
                    tot += _consume(t, to_gpu)
                if to_gpu:
                    torch.cuda.synchronize()
            finally:
                if cold and hasattr(ds_stream, "_row_reader_lru"):
                    ds_stream._row_reader_lru.clear()
            return tot

        def _arm_ldv2_rust_dlpack_direct(to_gpu: bool, cold: bool) -> int:
            # Direct ChunkReaderV2 mmap -> zero-copy read_columns_dlpack (no StreamingDataset wrapper)
            tot = 0
            entries = ds_stream._ensure_chunk_index()["entries"]
            try:
                for ci in range(n_chunks):
                    _, _, ent, _, local_path = entries[ci]
                    reader = ds_stream._get_open_reader_for_chunk(ci, local_path)
                    if hasattr(reader, "read_columns_dlpack"):
                        v = reader.read_columns_dlpack(["x"])[0]
                    else:
                        raw = reader.read_columns(["x"], fast_py=False)
                        v = decode_dlpack_view(raw[0])
                    t = torch.from_dlpack(v)
                    assert t.dtype == td
                    tot += _consume(t, to_gpu)
                if to_gpu:
                    torch.cuda.synchronize()
            finally:
                if cold and hasattr(ds_stream, "_row_reader_lru"):
                    ds_stream._row_reader_lru.clear()
            return tot

        def _arm_ldv2_numpy(to_gpu: bool, cold: bool) -> int:
            tot = 0
            try:
                for b in snap.iter_batches(columns=["x"]):
                    arr = b["x"]
                    t = torch.from_numpy(arr) if isinstance(arr, np.ndarray) else torch.from_numpy(np.asarray(arr))
                    if td == torch.bfloat16 and t.dtype != torch.bfloat16:
                        t = t.view(torch.bfloat16)
                    elif td == torch.float8_e4m3fn and t.dtype != torch.float8_e4m3fn:
                        t = t.view(torch.float8_e4m3fn)
                    tot += _consume(t, to_gpu)
                if to_gpu:
                    torch.cuda.synchronize()
            finally:
                if cold and hasattr(snap, "close"):
                    snap.close()
            return tot

        def _arm_safetensors_sharded(to_gpu: bool, cold: bool) -> int:
            tot = 0
            if cold:
                for fp in st_files:
                    with safe_open(str(fp), framework="pt", device="cpu") as f:
                        t = f.get_tensor("x")
                        tot += _consume(t, to_gpu)
            else:
                for f in _ensure_hot_st_sharded():
                    t = f.get_tensor("x")
                    tot += _consume(t, to_gpu)
            if to_gpu:
                torch.cuda.synchronize()
            return tot

        def _arm_safetensors_single(to_gpu: bool, cold: bool) -> int:
            tot = 0
            if cold:
                with safe_open(str(p_st_single), framework="pt", device="cpu") as f:
                    sl = f.get_slice("x")
                    for ci in range(n_chunks):
                        t = sl[ci * chunk_rows : (ci + 1) * chunk_rows]
                        tot += _consume(t, to_gpu)
            else:
                f = _ensure_hot_st_single()
                sl = f.get_slice("x")
                for ci in range(n_chunks):
                    t = sl[ci * chunk_rows : (ci + 1) * chunk_rows]
                    tot += _consume(t, to_gpu)
            if to_gpu:
                torch.cuda.synchronize()
            return tot

        def _arm_arrow_ipc(to_gpu: bool, cold: bool) -> int:
            tot = 0
            if cold:
                with pa.memory_map(str(p_ipc), "rb") as src:
                    rd = pa_ipc.open_file(src)
                    for i in range(rd.num_record_batches):
                        t = _arrow_col_to_torch(rd.get_batch(i).column(0))
                        tot += _consume(t, to_gpu)
            else:
                rd = _ensure_hot_ipc()
                for i in range(rd.num_record_batches):
                    t = _arrow_col_to_torch(rd.get_batch(i).column(0))
                    tot += _consume(t, to_gpu)
            if to_gpu:
                torch.cuda.synchronize()
            return tot

        def _arm_parquet(to_gpu: bool, cold: bool) -> int:
            tot = 0
            pf = pq.ParquetFile(p_pq)
            for rg in range(pf.num_row_groups):
                t = _arrow_col_to_torch(pf.read_row_group(rg, columns=["x"]).column(0).combine_chunks())
                tot += _consume(t, to_gpu)
            if to_gpu:
                torch.cuda.synchronize()
            return tot

        def _arm_vortex(to_gpu: bool, cold: bool) -> int:
            tot = 0
            vf = vortex.open(str(p_vtx), memory_map=True) if cold else _ensure_hot_vtx()
            for batch in vf.scan(projection=["x"]).to_arrow():
                t = _arrow_col_to_torch(batch.column(0))
                tot += _consume(t, to_gpu)
            if to_gpu:
                torch.cuda.synchronize()
            return tot

        def _arm_lance(to_gpu: bool, cold: bool) -> int:
            tot = 0
            ds_l = lance.dataset(str(p_lance)) if cold else _ensure_hot_lance()
            for batch in ds_l.to_batches(columns=["x"], batch_size=chunk_rows):
                t = _arrow_col_to_torch(batch.column(0))
                tot += _consume(t, to_gpu)
            if to_gpu:
                torch.cuda.synchronize()
            return tot

        arms: list[tuple[str, Callable[[bool, bool], int]]] = []
        if has_dlpack:
            arms.extend(
                [
                    ("LDV2 DLPack (direct)", _arm_ldv2_rust_dlpack_direct),
                    ("LDV2 DLPack (dataset)", _arm_ldv2_dlpack),
                ]
            )
        arms.append(("LDV2 NumPy/PEP3118", _arm_ldv2_numpy))
        if has_safetensors:
            arms.extend(
                [
                    ("Safetensors (sharded)", _arm_safetensors_sharded),
                    ("Safetensors (single)", _arm_safetensors_single),
                ]
            )
        arms.extend(
            [
                ("Arrow IPC (mmap)", _arm_arrow_ipc),
                ("Parquet (Snappy)", _arm_parquet),
            ]
        )
        if vortex is not None:
            arms.append(("Vortex (mmap)", _arm_vortex))
        if lance is not None:
            arms.append(("Lance (v2)", _arm_lance))

        w_res: dict[str, Any] = {"mib": round(mib, 2), "cpu_hot": {}, "cpu_cold": {}, "gpu_h2d_hot": {}}
        for aname, afn in arms:
            r_cpu = safe_run(
                f"DLPack-CPU:{wname}:{aname}", lambda afn=afn: time_hot(lambda: afn(False, False), warmup=2, repeats=7)
            )
            if "median_s" in r_cpu:
                assert r_cpu["result"] == n_rows
                dt = r_cpu["median_s"]
                w_res["cpu_hot"][aname] = {"gib_s": round((mib / 1024.0) / dt, 2), "time_ms": round(dt * 1000, 2)}
            else:
                w_res["cpu_hot"][aname] = r_cpu

            r_cold = safe_run(
                f"DLPack-Cold:{wname}:{aname}",
                lambda afn=afn: time_cold(lambda: afn(False, True), repeats=3, before_drop=_release_dlpack_mmaps),
            )
            if "median_s" in r_cold:
                dt = r_cold["median_s"]
                io_mib = r_cold["median_io_read_bytes"] / (1024 * 1024)
                w_res["cpu_cold"][aname] = {
                    "gib_s": round((mib / 1024.0) / dt, 2),
                    "time_ms": round(dt * 1000, 2),
                    "os_read_mib": round(io_mib, 1),
                }
            else:
                w_res["cpu_cold"][aname] = r_cold

            if has_cuda:
                r_gpu = safe_run(
                    f"DLPack-GPU:{wname}:{aname}",
                    lambda afn=afn: time_hot(lambda: afn(True, False), warmup=2, repeats=7),
                )
                if "median_s" in r_gpu:
                    dt = r_gpu["median_s"]
                    w_res["gpu_h2d_hot"][aname] = {
                        "gib_s": round((mib / 1024.0) / dt, 2),
                        "time_ms": round(dt * 1000, 2),
                    }
                else:
                    w_res["gpu_h2d_hot"][aname] = r_gpu

            c_g = w_res["cpu_hot"][aname].get("gib_s", "ERR")
            cd_g = w_res["cpu_cold"][aname].get("gib_s", "ERR")
            cd_io = w_res["cpu_cold"][aname].get("os_read_mib", -1)
            g_g = w_res["gpu_h2d_hot"].get(aname, {}).get("gib_s", "-")
            print(
                f"  {aname:24s}  CPU hot: {str(c_g):>7} GiB/s | CPU cold: {str(cd_g):>6} GiB/s (OS: {cd_io:5.1f} MiB) | H200 H2D: {str(g_g):>6} GiB/s",
                flush=True,
            )

        _release_dlpack_mmaps()
        ds_stream.close()
        out["workloads"][wname] = w_res

    return out


# ---------------------------------------------------------------------------
# SUITE 3: ML TRAINING DATALOADERS (LLM Tokens & Multimodal VLM JPEGs)
# ---------------------------------------------------------------------------


def _wds_dec_tok(raw: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=torch.uint16)


def _wds_identity(x: Any) -> Any:
    return x


def _wds_decode_utf8(c: bytes) -> str:
    return c.decode("utf-8")


def _wds_to_int(y: Any) -> int:
    return int(y)


def _make_synthetic_jpegs(count: int, size: int = 256) -> list[bytes]:
    from PIL import Image

    rng = np.random.default_rng(7)
    # Build 64 distinct realistic-entropy JPEGs and cycle with slight variation so compression doesn't collapse artificially
    pool: list[bytes] = []
    for i in range(min(64, count)):
        arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        # Smooth slightly so JPEG size is realistic ~18-28 KiB (like ImageNet/VLM images)
        arr[1:, :, :] = (arr[1:, :, :].astype(np.uint16) + arr[:-1, :, :].astype(np.uint16)) // 2
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=85)
        pool.append(buf.getvalue())
    return [pool[i % len(pool)] for i in range(count)]


def _measure_loader(
    make_iter: Callable[[], Any], expected_samples: int, batch_len_fn: Callable[[Any], int], raw_mib: float
) -> dict[str, Any]:
    gc.collect()
    rss0 = rss_mib()
    t0 = time.perf_counter()
    it = make_iter()
    ttfb_ms = None
    seen = 0
    peak_rss = rss0
    for idx, batch in enumerate(it):
        if ttfb_ms is None:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        seen += batch_len_fn(batch)
        if idx % 64 == 0:
            peak_rss = max(peak_rss, rss_mib())
    dt = time.perf_counter() - t0
    peak_rss = max(peak_rss, rss_mib())
    assert seen == expected_samples, f"expected {expected_samples} samples, got {seen}"
    return {
        "samples_s": round(seen / dt, 1),
        "mib_s": round(raw_mib / dt, 1),
        "time_s": round(dt, 3),
        "ttfb_ms": round(ttfb_ms or 0.0, 2),
        "peak_rss_mib": round(peak_rss, 1),
    }


def run_suite_loaders(work_dir: Path, workers_list: list[int] | None = None) -> dict[str, Any]:
    if workers_list is None:
        workers_list = [0, 4, 8]
    print(
        f"\n==================== SUITE 3: ML TRAINING DATALOADERS (workers={workers_list}) ====================",
        flush=True,
    )
    ldir = work_dir / "loaders"
    if ldir.exists():
        shutil.rmtree(ldir)
    ldir.mkdir(parents=True)

    out: dict[str, Any] = {
        "llm_tokens": {"write": {}, "stream": {}, "checkpoint": {}},
        "vlm_jpeg": {"write": {}, "stream": {}},
    }

    # ---- DATASET 3A: LLM 2048-token blocks (100,000 rows x uint16[2048] = 390.6 MiB) ----
    n_tok = 100_000
    seq_len = 2048
    tok_chunk = 2_000
    tok_bs = 64
    rng = np.random.default_rng(42)
    toks = rng.integers(0, 50257, size=(n_tok, seq_len), dtype=np.uint16)
    tok_mib = toks.nbytes / (1024 * 1024)
    print(
        f"\n--- [W6-A] LLM Token Blocks: {n_tok:,} x uint16[{seq_len}] ({tok_mib:.1f} MiB, bs={tok_bs}) ---", flush=True
    )

    # Prepare formats
    # 1. LDV2
    p_tok_v2 = ldir / "tok_ldv2"
    t0 = time.perf_counter()
    tok_batches = [{"tokens": toks[s : s + tok_chunk]} for s in range(0, n_tok, tok_chunk)]
    ld.DatasetRepo(str(p_tok_v2)).optimize(None, tok_batches, columnar_batches=True, message="tok")
    dt = time.perf_counter() - t0
    out["llm_tokens"]["write"]["LDV2"] = {
        "time_s": round(dt, 2),
        "disk_mib": round(dir_size_bytes(p_tok_v2) / (1024 * 1024), 1),
    }

    # 2. LitData v1
    from litdata.streaming.writer import BinaryWriter

    p_tok_v1 = ldir / "tok_v1"
    p_tok_v1.mkdir()
    t0 = time.perf_counter()
    bw = BinaryWriter(str(p_tok_v1), chunk_size=tok_chunk)
    for i in range(n_tok):
        bw.add_item(i, toks[i])
    bw.done()
    dt = time.perf_counter() - t0
    out["llm_tokens"]["write"]["LitData v1"] = {
        "time_s": round(dt, 2),
        "disk_mib": round(dir_size_bytes(p_tok_v1) / (1024 * 1024), 1),
    }

    # 3. MosaicML Streaming (MDS)
    p_tok_mds = ldir / "tok_mds"
    has_mds = False
    try:
        from streaming import MDSWriter

        t0 = time.perf_counter()
        with MDSWriter(
            out=str(p_tok_mds), columns={"tokens": "ndarray:uint16:2048"}, size_limit=16 * 1024 * 1024
        ) as mw:
            for i in range(n_tok):
                mw.write({"tokens": toks[i]})
        dt = time.perf_counter() - t0
        out["llm_tokens"]["write"]["MosaicML MDS"] = {
            "time_s": round(dt, 2),
            "disk_mib": round(dir_size_bytes(p_tok_mds) / (1024 * 1024), 1),
        }
        has_mds = True
    except Exception as e:
        out["llm_tokens"]["write"]["MosaicML MDS"] = {"error": str(e)}

    # 4. WebDataset (.tar shards)
    p_tok_wds = ldir / "tok_wds"
    p_tok_wds.mkdir()
    wds_shards = []
    t0 = time.perf_counter()
    n_wds_shards = n_tok // tok_chunk
    for si in range(n_wds_shards):
        sp = p_tok_wds / f"shard-{si:05d}.tar"
        wds_shards.append(str(sp))
        with tarfile.open(sp, "w") as tf:
            for j in range(tok_chunk):
                idx = si * tok_chunk + j
                raw = toks[idx].tobytes()
                ti = tarfile.TarInfo(name=f"{idx:07d}.bin")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
    dt = time.perf_counter() - t0
    out["llm_tokens"]["write"]["WebDataset"] = {
        "time_s": round(dt, 2),
        "disk_mib": round(dir_size_bytes(p_tok_wds) / (1024 * 1024), 1),
    }

    # 5. Google Grain (ArrayRecord)
    p_tok_ar = ldir / "tok_ar"
    p_tok_ar.mkdir()
    has_grain = False
    ar_files: list[str] = []
    try:
        from array_record.python.array_record_module import ArrayRecordWriter

        t0 = time.perf_counter()
        for si in range(n_wds_shards):
            ap = str(p_tok_ar / f"shard-{si:05d}.array_record")
            ar_files.append(ap)
            aw = ArrayRecordWriter(ap, "group_size:1")
            for j in range(tok_chunk):
                aw.write(toks[si * tok_chunk + j].tobytes())
            aw.close()
        dt = time.perf_counter() - t0
        out["llm_tokens"]["write"]["Google Grain (AR)"] = {
            "time_s": round(dt, 2),
            "disk_mib": round(dir_size_bytes(p_tok_ar) / (1024 * 1024), 1),
        }
        has_grain = True
    except Exception as e:
        out["llm_tokens"]["write"]["Google Grain (AR)"] = {"error": str(e)}

    # 6. HuggingFace Datasets
    p_tok_hf = ldir / "tok_hf"
    has_hf = False
    try:
        import datasets

        t0 = time.perf_counter()
        pa_tok = pa.table({"tokens": pa.FixedSizeListArray.from_arrays(pa.array(toks.reshape(-1)), seq_len)})
        datasets.Dataset(pa_tok).save_to_disk(str(p_tok_hf))
        dt = time.perf_counter() - t0
        out["llm_tokens"]["write"]["HF Datasets"] = {
            "time_s": round(dt, 2),
            "disk_mib": round(dir_size_bytes(p_tok_hf) / (1024 * 1024), 1),
        }
        has_hf = True
    except Exception as e:
        out["llm_tokens"]["write"]["HF Datasets"] = {"error": str(e)}

    # 7. Lance
    p_tok_lance = ldir / "tok_lance.lance"
    has_lance = False
    try:
        import lance

        t0 = time.perf_counter()
        pa_tok = pa.table({"tokens": pa.FixedSizeListArray.from_arrays(pa.array(toks.reshape(-1)), seq_len)})
        lance.write_dataset(
            pa_tok,
            str(p_tok_lance),
            max_rows_per_file=n_tok,
            max_rows_per_group=tok_chunk,
            data_storage_version="stable",
        )
        dt = time.perf_counter() - t0
        out["llm_tokens"]["write"]["Lance (v2)"] = {
            "time_s": round(dt, 2),
            "disk_mib": round(dir_size_bytes(p_tok_lance) / (1024 * 1024), 1),
        }
        has_lance = True
    except Exception as e:
        out["llm_tokens"]["write"]["Lance (v2)"] = {"error": str(e)}

    for k, v in out["llm_tokens"]["write"].items():
        if "time_s" in v:
            print(
                f"  Write {k:22s}: {v['time_s']:6.2f} s ({tok_mib / max(v['time_s'], 1e-6):7.1f} MiB/s) | disk: {v['disk_mib']:6.1f} MiB",
                flush=True,
            )

    # Stream across worker counts!
    for nw in workers_list:
        print(f"  [Stream LLM tokens, num_workers={nw}]", flush=True)
        wkey = f"w{nw}"
        out["llm_tokens"]["stream"][wkey] = {}

        # LDV2 (thread)
        def _run_ldv2_tok(backend: str, nw: int = nw) -> dict[str, Any]:
            ds = ld.StreamingDataset(str(p_tok_v2), shuffle=False)
            dl = ld.StreamingDataLoader(ds, batch_size=tok_bs, num_workers=nw, backend=backend)
            try:
                return _measure_loader(
                    lambda: iter(dl), n_tok, lambda b: len(b["tokens"]) if isinstance(b, dict) else len(b), tok_mib
                )
            finally:
                ds._backend.close()

        for bname, bmode in [("LDV2 (thread)", "thread"), ("LDV2 (process)", "process")]:
            if nw == 0 and bmode == "process":
                continue
            r = safe_run(f"W6A:{bname}:w{nw}", lambda bmode=bmode: _run_ldv2_tok(bmode))
            out["llm_tokens"]["stream"][wkey][bname] = r
            if "samples_s" in r:
                print(
                    f"    {bname:24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        # LitData v1
        def _run_v1_tok(backend: str, nw: int = nw) -> dict[str, Any]:
            ds = ld.StreamingDataset(str(p_tok_v1), shuffle=False)
            dl = ld.StreamingDataLoader(ds, batch_size=tok_bs, num_workers=nw, backend=backend)
            return _measure_loader(lambda: iter(dl), n_tok, lambda b: len(b), tok_mib)

        for bname, bmode in [("LitData v1 (thread)", "thread"), ("LitData v1 (process)", "process")]:
            if nw == 0 and bmode == "process":
                continue
            r = safe_run(f"W6A:{bname}:w{nw}", lambda bmode=bmode: _run_v1_tok(bmode))
            out["llm_tokens"]["stream"][wkey][bname] = r
            if "samples_s" in r:
                print(
                    f"    {bname:24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        # MosaicML Streaming (MDS)
        if has_mds:

            def _run_mds_tok(nw: int = nw) -> dict[str, Any]:
                from streaming import StreamingDataLoader as MdsDL
                from streaming import StreamingDataset as MdsDS

                ds = MdsDS(local=str(p_tok_mds), shuffle=False, batch_size=tok_bs)
                dl = MdsDL(ds, batch_size=tok_bs, num_workers=nw)
                return _measure_loader(lambda: iter(dl), n_tok, lambda b: len(b["tokens"]), tok_mib)

            r = safe_run(f"W6A:MDS:w{nw}", _run_mds_tok)
            out["llm_tokens"]["stream"][wkey]["MosaicML MDS"] = r
            if "samples_s" in r:
                print(
                    f"    {'MosaicML MDS':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        # WebDataset
        def _run_wds_tok(nw: int = nw) -> dict[str, Any]:
            import webdataset as wds

            ds = wds.WebDataset(wds_shards, shardshuffle=False).to_tuple("bin").map_tuple(_wds_dec_tok).batched(tok_bs)
            dl = DataLoader(ds, batch_size=None, num_workers=nw)
            return _measure_loader(lambda: iter(dl), n_tok, lambda b: len(b[0]), tok_mib)

        r = safe_run(f"W6A:WDS:w{nw}", _run_wds_tok)
        out["llm_tokens"]["stream"][wkey]["WebDataset"] = r
        if "samples_s" in r:
            print(
                f"    {'WebDataset':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                flush=True,
            )

        # Google Grain
        if has_grain:

            def _run_grain_tok(nw: int = nw) -> dict[str, Any]:
                import grain

                src = grain.sources.ArrayRecordDataSource(ar_files)
                ds = grain.MapDataset.source(src).map(lambda b: np.frombuffer(b, dtype=np.uint16)).batch(tok_bs)
                if nw > 0:
                    ds = ds.to_iter_dataset(grain.ReadOptions(num_threads=nw, prefetch_buffer_size=nw * 4))
                else:
                    ds = ds.to_iter_dataset()
                return _measure_loader(lambda: iter(ds), n_tok, lambda b: len(b), tok_mib)

            r = safe_run(f"W6A:Grain:w{nw}", _run_grain_tok)
            out["llm_tokens"]["stream"][wkey]["Google Grain (AR)"] = r
            if "samples_s" in r:
                print(
                    f"    {'Google Grain (AR)':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        # HuggingFace Datasets
        if has_hf:

            def _run_hf_tok(nw: int = nw) -> dict[str, Any]:
                import datasets

                ds = datasets.load_from_disk(str(p_tok_hf)).with_format("torch")
                dl = DataLoader(ds, batch_size=tok_bs, num_workers=nw)
                return _measure_loader(lambda: iter(dl), n_tok, lambda b: len(b["tokens"]), tok_mib)

            r = safe_run(f"W6A:HF:w{nw}", _run_hf_tok)
            out["llm_tokens"]["stream"][wkey]["HF Datasets"] = r
            if "samples_s" in r:
                print(
                    f"    {'HF Datasets':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        # Lance native batched iterator (runs at nw==0 as multi-threaded Rust)
        if has_lance and nw == 0:

            def _run_lance_tok() -> dict[str, Any]:
                import lance

                ds_l = lance.dataset(str(p_tok_lance))

                def _gen():
                    for rb in ds_l.to_batches(columns=["tokens"], batch_size=tok_bs):
                        yield torch.from_numpy(rb.column(0).values.to_numpy(zero_copy_only=False)).reshape(-1, seq_len)

                return _measure_loader(_gen, n_tok, lambda b: len(b), tok_mib)

            r = safe_run("W6A:Lance:w0", _run_lance_tok)
            out["llm_tokens"]["stream"][wkey]["Lance (native Rust)"] = r
            if "samples_s" in r:
                print(
                    f"    {'Lance (native Rust)':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

    # ---- CHECKPOINTING BENCHMARK (inspired by DatologyAI Dataloader Arena) ----
    print("\n--- [W6-Ckpt] Stateful Checkpoint Save / Resume Latency & Size (mid-epoch) ---", flush=True)

    # 1. LDV2
    def _ckpt_ldv2() -> dict[str, Any]:
        ds = ld.StreamingDataset(str(p_tok_v2), shuffle=True, seed=42)
        dl = ld.StreamingDataLoader(ds, batch_size=tok_bs, num_workers=0)
        it = iter(dl)
        for _ in range(50):
            next(it)
        t0 = time.perf_counter()
        sd = dl.state_dict()
        payload = json.dumps(sd).encode("utf-8")
        save_ms = (time.perf_counter() - t0) * 1000.0
        ds._backend.close()

        ds2 = ld.StreamingDataset(str(p_tok_v2), shuffle=True, seed=42)
        dl2 = ld.StreamingDataLoader(ds2, batch_size=tok_bs, num_workers=0)
        t0 = time.perf_counter()
        dl2.load_state_dict(json.loads(payload.decode("utf-8")))
        _ = next(iter(dl2))
        resume_ms = (time.perf_counter() - t0) * 1000.0
        ds2._backend.close()
        return {"save_ms": round(save_ms, 3), "resume_first_batch_ms": round(resume_ms, 3), "size_bytes": len(payload)}

    # 2. LitData v1
    def _ckpt_v1() -> dict[str, Any]:
        ds = ld.StreamingDataset(str(p_tok_v1), shuffle=True, seed=42)
        dl = ld.StreamingDataLoader(ds, batch_size=tok_bs, num_workers=0)
        it = iter(dl)
        for _ in range(50):
            next(it)
        t0 = time.perf_counter()
        sd = dl.state_dict()
        payload = json.dumps(sd).encode("utf-8")
        save_ms = (time.perf_counter() - t0) * 1000.0

        ds2 = ld.StreamingDataset(str(p_tok_v1), shuffle=True, seed=42)
        dl2 = ld.StreamingDataLoader(ds2, batch_size=tok_bs, num_workers=0)
        t0 = time.perf_counter()
        dl2.load_state_dict(json.loads(payload.decode("utf-8")))
        _ = next(iter(dl2))
        resume_ms = (time.perf_counter() - t0) * 1000.0
        return {"save_ms": round(save_ms, 3), "resume_first_batch_ms": round(resume_ms, 3), "size_bytes": len(payload)}

    # 3. MosaicML MDS
    def _ckpt_mds() -> dict[str, Any]:
        from streaming import StreamingDataLoader as MdsDL
        from streaming import StreamingDataset as MdsDS

        ds = MdsDS(local=str(p_tok_mds), shuffle=True, shuffle_seed=42, batch_size=tok_bs)
        dl = MdsDL(ds, batch_size=tok_bs, num_workers=0)
        it = iter(dl)
        for _ in range(50):
            next(it)
        t0 = time.perf_counter()
        sd = dl.state_dict()
        payload = json.dumps(sd).encode("utf-8")
        save_ms = (time.perf_counter() - t0) * 1000.0

        ds2 = MdsDS(local=str(p_tok_mds), shuffle=True, shuffle_seed=42, batch_size=tok_bs)
        dl2 = MdsDL(ds2, batch_size=tok_bs, num_workers=0)
        t0 = time.perf_counter()
        dl2.load_state_dict(json.loads(payload.decode("utf-8")))
        _ = next(iter(dl2))
        resume_ms = (time.perf_counter() - t0) * 1000.0
        return {"save_ms": round(save_ms, 3), "resume_first_batch_ms": round(resume_ms, 3), "size_bytes": len(payload)}

    # 4. Google Grain
    def _ckpt_grain() -> dict[str, Any]:
        import grain

        src = grain.sources.ArrayRecordDataSource(ar_files)
        ds = (
            grain.MapDataset.source(src)
            .shuffle(seed=42)
            .map(lambda b: np.frombuffer(b, dtype=np.uint16))
            .batch(tok_bs)
            .to_iter_dataset()
        )
        it = iter(ds)
        for _ in range(50):
            next(it)
        t0 = time.perf_counter()
        state = it.get_state()
        payload = json.dumps(state).encode("utf-8")
        save_ms = (time.perf_counter() - t0) * 1000.0

        ds2 = (
            grain.MapDataset.source(src)
            .shuffle(seed=42)
            .map(lambda b: np.frombuffer(b, dtype=np.uint16))
            .batch(tok_bs)
            .to_iter_dataset()
        )
        it2 = iter(ds2)
        t0 = time.perf_counter()
        it2.set_state(json.loads(payload.decode("utf-8")))
        _ = next(it2)
        resume_ms = (time.perf_counter() - t0) * 1000.0
        return {"save_ms": round(save_ms, 3), "resume_first_batch_ms": round(resume_ms, 3), "size_bytes": len(payload)}

    ckpt_arms = [("LDV2", _ckpt_ldv2), ("LitData v1", _ckpt_v1)]
    if has_mds:
        ckpt_arms.append(("MosaicML MDS", _ckpt_mds))
    if has_grain:
        ckpt_arms.append(("Google Grain", _ckpt_grain))
    for name, fn in ckpt_arms:
        r = safe_run(f"W6-Ckpt:{name}", fn)
        out["llm_tokens"]["checkpoint"][name] = r
        if "save_ms" in r:
            print(
                f"  {name:18s}  save: {r['save_ms']:6.3f} ms | resume->1st batch: {r['resume_first_batch_ms']:7.3f} ms | size: {r['size_bytes']:,} B",
                flush=True,
            )

    # ---- DATASET 3B: MULTIMODAL VLM (20,000 rows x JPEG + caption + label, ~360-500 MiB) ----
    n_vlm = 20_000
    vlm_chunk = 1_000
    vlm_bs = 32
    jpegs = _make_synthetic_jpegs(n_vlm, size=256)
    captions = [
        f"A detailed multimodal vision-language caption describing scene #{i} with objects and layout."
        for i in range(n_vlm)
    ]
    labels = np.arange(n_vlm, dtype=np.int32) % 1000
    vlm_mib = (sum(len(j) for j in jpegs) + sum(len(c) for c in captions) + labels.nbytes) / (1024 * 1024)
    print(
        f"\n--- [W6-B] Multimodal VLM Fetch-and-Batch: {n_vlm:,} rows (JPEG+caption+label, {vlm_mib:.1f} MiB, bs={vlm_bs}) ---",
        flush=True,
    )

    # Prepare VLM formats
    p_vlm_v2 = ldir / "vlm_ldv2"
    t0 = time.perf_counter()
    vlm_batches = [
        {"image": jpegs[s : s + vlm_chunk], "caption": captions[s : s + vlm_chunk], "label": labels[s : s + vlm_chunk]}
        for s in range(0, n_vlm, vlm_chunk)
    ]
    ld.DatasetRepo(str(p_vlm_v2)).optimize(None, vlm_batches, columnar_batches=True, message="vlm")
    out["vlm_jpeg"]["write"]["LDV2"] = {
        "time_s": round(time.perf_counter() - t0, 2),
        "disk_mib": round(dir_size_bytes(p_vlm_v2) / (1024 * 1024), 1),
    }

    p_vlm_v1 = ldir / "vlm_v1"
    p_vlm_v1.mkdir()
    t0 = time.perf_counter()
    bw = BinaryWriter(str(p_vlm_v1), chunk_size=vlm_chunk)
    for i in range(n_vlm):
        bw.add_item(i, {"image": jpegs[i], "caption": captions[i], "label": int(labels[i])})
    bw.done()
    out["vlm_jpeg"]["write"]["LitData v1"] = {
        "time_s": round(time.perf_counter() - t0, 2),
        "disk_mib": round(dir_size_bytes(p_vlm_v1) / (1024 * 1024), 1),
    }

    p_vlm_mds = ldir / "vlm_mds"
    if has_mds:
        from streaming import MDSWriter

        t0 = time.perf_counter()
        with MDSWriter(
            out=str(p_vlm_mds),
            columns={"image": "bytes", "caption": "str", "label": "int32"},
            size_limit=32 * 1024 * 1024,
        ) as mw:
            for i in range(n_vlm):
                mw.write({"image": jpegs[i], "caption": captions[i], "label": int(labels[i])})
        out["vlm_jpeg"]["write"]["MosaicML MDS"] = {
            "time_s": round(time.perf_counter() - t0, 2),
            "disk_mib": round(dir_size_bytes(p_vlm_mds) / (1024 * 1024), 1),
        }

    p_vlm_wds = ldir / "vlm_wds"
    p_vlm_wds.mkdir()
    vlm_wds_shards = []
    t0 = time.perf_counter()
    for si in range(n_vlm // vlm_chunk):
        sp = p_vlm_wds / f"shard-{si:05d}.tar"
        vlm_wds_shards.append(str(sp))
        with tarfile.open(sp, "w") as tf:
            for j in range(vlm_chunk):
                idx = si * vlm_chunk + j
                for ext, raw in (
                    ("jpg", jpegs[idx]),
                    ("txt", captions[idx].encode("utf-8")),
                    ("cls", str(int(labels[idx])).encode("utf-8")),
                ):
                    ti = tarfile.TarInfo(name=f"{idx:07d}.{ext}")
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))
    out["vlm_jpeg"]["write"]["WebDataset"] = {
        "time_s": round(time.perf_counter() - t0, 2),
        "disk_mib": round(dir_size_bytes(p_vlm_wds) / (1024 * 1024), 1),
    }

    p_vlm_ar = ldir / "vlm_ar"
    p_vlm_ar.mkdir()
    vlm_ar_files: list[str] = []
    if has_grain:
        import struct

        from array_record.python.array_record_module import ArrayRecordWriter

        t0 = time.perf_counter()
        for si in range(n_vlm // vlm_chunk):
            ap = str(p_vlm_ar / f"shard-{si:05d}.array_record")
            vlm_ar_files.append(ap)
            aw = ArrayRecordWriter(ap, "group_size:1")
            for j in range(vlm_chunk):
                idx = si * vlm_chunk + j
                cb = captions[idx].encode("utf-8")
                jb = jpegs[idx]
                aw.write(struct.pack("<IIi", len(jb), len(cb), int(labels[idx])) + jb + cb)
            aw.close()
        out["vlm_jpeg"]["write"]["Google Grain (AR)"] = {
            "time_s": round(time.perf_counter() - t0, 2),
            "disk_mib": round(dir_size_bytes(p_vlm_ar) / (1024 * 1024), 1),
        }

    p_vlm_hf = ldir / "vlm_hf"
    if has_hf:
        import datasets

        t0 = time.perf_counter()
        pa_vlm = pa.table(
            {
                "image": pa.array(jpegs, type=pa.binary()),
                "caption": pa.array(captions, type=pa.string()),
                "label": pa.array(labels),
            }
        )
        datasets.Dataset(pa_vlm).save_to_disk(str(p_vlm_hf))
        out["vlm_jpeg"]["write"]["HF Datasets"] = {
            "time_s": round(time.perf_counter() - t0, 2),
            "disk_mib": round(dir_size_bytes(p_vlm_hf) / (1024 * 1024), 1),
        }

    p_vlm_lance = ldir / "vlm_lance.lance"
    if has_lance:
        import lance

        t0 = time.perf_counter()
        pa_vlm = pa.table(
            {
                "image": pa.array(jpegs, type=pa.binary()),
                "caption": pa.array(captions, type=pa.string()),
                "label": pa.array(labels),
            }
        )
        lance.write_dataset(
            pa_vlm,
            str(p_vlm_lance),
            max_rows_per_file=n_vlm,
            max_rows_per_group=vlm_chunk,
            data_storage_version="stable",
        )
        out["vlm_jpeg"]["write"]["Lance (v2)"] = {
            "time_s": round(time.perf_counter() - t0, 2),
            "disk_mib": round(dir_size_bytes(p_vlm_lance) / (1024 * 1024), 1),
        }

    for k, v in out["vlm_jpeg"]["write"].items():
        if "time_s" in v:
            print(
                f"  Write {k:22s}: {v['time_s']:6.2f} s ({vlm_mib / max(v['time_s'], 1e-6):7.1f} MiB/s) | disk: {v['disk_mib']:6.1f} MiB",
                flush=True,
            )

    for nw in workers_list:
        print(f"  [Stream VLM JPEGs, num_workers={nw}]", flush=True)
        wkey = f"w{nw}"
        out["vlm_jpeg"]["stream"][wkey] = {}

        def _vlm_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "image": [x["image"] for x in batch],
                "caption": [x["caption"] for x in batch],
                "label": torch.tensor([int(x["label"]) for x in batch], dtype=torch.int32),
            }

        def _run_ldv2_vlm(backend: str, nw: int = nw) -> dict[str, Any]:
            ds = ld.StreamingDataset(str(p_vlm_v2), shuffle=False)
            dl = ld.StreamingDataLoader(ds, batch_size=vlm_bs, num_workers=nw, backend=backend)
            try:
                return _measure_loader(lambda: iter(dl), n_vlm, lambda b: len(b["label"]), vlm_mib)
            finally:
                ds._backend.close()

        for bname, bmode in [("LDV2 (thread)", "thread"), ("LDV2 (process)", "process")]:
            if nw == 0 and bmode == "process":
                continue
            r = safe_run(f"W6B:{bname}:w{nw}", lambda bmode=bmode: _run_ldv2_vlm(bmode))
            out["vlm_jpeg"]["stream"][wkey][bname] = r
            if "samples_s" in r:
                print(
                    f"    {bname:24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        def _run_v1_vlm(backend: str, nw: int = nw) -> dict[str, Any]:
            ds = ld.StreamingDataset(str(p_vlm_v1), shuffle=False)
            dl = ld.StreamingDataLoader(ds, batch_size=vlm_bs, num_workers=nw, backend=backend)
            return _measure_loader(lambda: iter(dl), n_vlm, lambda b: len(b["label"]), vlm_mib)

        for bname, bmode in [("LitData v1 (thread)", "thread"), ("LitData v1 (process)", "process")]:
            if nw == 0 and bmode == "process":
                continue
            r = safe_run(f"W6B:{bname}:w{nw}", lambda bmode=bmode: _run_v1_vlm(bmode))
            out["vlm_jpeg"]["stream"][wkey][bname] = r
            if "samples_s" in r:
                print(
                    f"    {bname:24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        if has_mds:

            def _run_mds_vlm(nw: int = nw) -> dict[str, Any]:
                from streaming import StreamingDataLoader as MdsDL
                from streaming import StreamingDataset as MdsDS

                ds = MdsDS(local=str(p_vlm_mds), shuffle=False, batch_size=vlm_bs)
                dl = MdsDL(ds, batch_size=vlm_bs, num_workers=nw, collate_fn=_vlm_collate)
                return _measure_loader(lambda: iter(dl), n_vlm, lambda b: len(b["label"]), vlm_mib)

            r = safe_run(f"W6B:MDS:w{nw}", _run_mds_vlm)
            out["vlm_jpeg"]["stream"][wkey]["MosaicML MDS"] = r
            if "samples_s" in r:
                print(
                    f"    {'MosaicML MDS':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        def _run_wds_vlm(nw: int = nw) -> dict[str, Any]:
            import webdataset as wds

            ds = (
                wds.WebDataset(vlm_wds_shards, shardshuffle=False)
                .to_tuple("jpg", "txt", "cls")
                .map_tuple(_wds_identity, _wds_decode_utf8, _wds_to_int)
                .batched(vlm_bs)
            )
            dl = DataLoader(ds, batch_size=None, num_workers=nw)
            return _measure_loader(lambda: iter(dl), n_vlm, lambda b: len(b[2]), vlm_mib)

        r = safe_run(f"W6B:WDS:w{nw}", _run_wds_vlm)
        out["vlm_jpeg"]["stream"][wkey]["WebDataset"] = r
        if "samples_s" in r:
            print(
                f"    {'WebDataset':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                flush=True,
            )

        if has_grain:

            def _run_grain_vlm(nw: int = nw) -> dict[str, Any]:
                import struct

                import grain

                def _unpack(raw: bytes) -> dict[str, Any]:
                    jl, cl, lbl = struct.unpack_from("<IIi", raw, 0)
                    return {
                        "image": raw[12 : 12 + jl],
                        "caption": raw[12 + jl : 12 + jl + cl].decode("utf-8"),
                        "label": lbl,
                    }

                src = grain.sources.ArrayRecordDataSource(vlm_ar_files)
                ds = grain.MapDataset.source(src).map(_unpack).batch(vlm_bs, batch_fn=_vlm_collate)
                if nw > 0:
                    ds = ds.to_iter_dataset(grain.ReadOptions(num_threads=nw, prefetch_buffer_size=nw * 4))
                else:
                    ds = ds.to_iter_dataset()
                return _measure_loader(lambda: iter(ds), n_vlm, lambda b: len(b["label"]), vlm_mib)

            r = safe_run(f"W6B:Grain:w{nw}", _run_grain_vlm)
            out["vlm_jpeg"]["stream"][wkey]["Google Grain (AR)"] = r
            if "samples_s" in r:
                print(
                    f"    {'Google Grain (AR)':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        if has_hf:

            def _run_hf_vlm(nw: int = nw) -> dict[str, Any]:
                import datasets

                ds = datasets.load_from_disk(str(p_vlm_hf))
                dl = DataLoader(ds, batch_size=vlm_bs, num_workers=nw, collate_fn=_vlm_collate)
                return _measure_loader(lambda: iter(dl), n_vlm, lambda b: len(b["label"]), vlm_mib)

            r = safe_run(f"W6B:HF:w{nw}", _run_hf_vlm)
            out["vlm_jpeg"]["stream"][wkey]["HF Datasets"] = r
            if "samples_s" in r:
                print(
                    f"    {'HF Datasets':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

        if has_lance and nw == 0:

            def _run_lance_vlm() -> dict[str, Any]:
                import lance

                ds_l = lance.dataset(str(p_vlm_lance))

                def _gen():
                    for rb in ds_l.to_batches(batch_size=vlm_bs):
                        yield {
                            "image": rb.column("image").to_pylist(),
                            "caption": rb.column("caption").to_pylist(),
                            "label": torch.from_numpy(rb.column("label").to_numpy(zero_copy_only=False)),
                        }

                return _measure_loader(_gen, n_vlm, lambda b: len(b["label"]), vlm_mib)

            r = safe_run("W6B:Lance:w0", _run_lance_vlm)
            out["vlm_jpeg"]["stream"][wkey]["Lance (native Rust)"] = r
            if "samples_s" in r:
                print(
                    f"    {'Lance (native Rust)':24s}  {r['samples_s']:10,.1f} samp/s ({r['mib_s']:8.1f} MiB/s) | TTFB: {r['ttfb_ms']:6.1f} ms | RSS: {r['peak_rss_mib']:6.1f} MiB",
                    flush=True,
                )

    return out


# ---------------------------------------------------------------------------
# SUITE 4: LIVE CLOUD OBJECT STORE (Cloudflare R2 / S3)
# ---------------------------------------------------------------------------


def _resolve_r2_config() -> dict[str, str]:
    import boto3
    from botocore.config import Config

    sess = boto3.Session()
    creds = sess.get_credentials()
    frozen = creds.get_frozen_credentials() if creds is not None else None
    endpoint = os.environ.get("S3_ENDPOINT", "") or os.environ.get("AWS_ENDPOINT_URL", "")
    region = os.environ.get("AWS_REGION", "") or os.environ.get("AWS_DEFAULT_REGION", "") or "auto"
    cand_buckets = []
    if os.environ.get("BENCH_R2_BUCKET"):
        cand_buckets.append(os.environ["BENCH_R2_BUCKET"])
    try:
        with open("/proc/mounts") as mf:
            for line in mf:
                if "fuse.litfs" in line and ":s3{" in line:
                    b = line.split()[0].split("}:", 1)[-1]
                    if b and b not in cand_buckets:
                        cand_buckets.append(b)
    except Exception:
        pass
    if os.environ.get("LIGHTNING_BUCKET_NAME") and os.environ["LIGHTNING_BUCKET_NAME"] not in cand_buckets:
        cand_buckets.append(os.environ["LIGHTNING_BUCKET_NAME"])
    cand_buckets.sort(key=lambda b: ("litdata" not in b, b))
    bucket = cand_buckets[0] if cand_buckets else ""
    ak = (frozen.access_key if frozen else "") or os.environ.get("AWS_ACCESS_KEY_ID", "")
    sk = (frozen.secret_key if frozen else "") or os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    tok = (frozen.token if frozen else "") or os.environ.get("AWS_SESSION_TOKEN", "")
    if not (ak and sk):
        for ek, ev in sorted(os.environ.items()):
            if not ek.startswith("bucket_credentials_"):
                continue
            try:
                d = json.loads(ev)
                cak, csk = d.get("access_key_id", ""), d.get("secret_access_key", "")
                acct = d.get("account_id", "")
                ep = d.get("endpoint") or (f"https://{acct}.r2.cloudflarestorage.com" if acct else endpoint)
                if not (cak and csk and ep):
                    continue
                cli = boto3.client(
                    "s3",
                    endpoint_url=ep,
                    aws_access_key_id=cak,
                    aws_secret_access_key=csk,
                    region_name="auto",
                    config=Config(s3={"addressing_style": "path"}),
                )
                for cb in cand_buckets:
                    try:
                        pk = f"tmp-probe-{uuid.uuid4().hex[:8]}"
                        cli.put_object(Bucket=cb, Key=pk, Body=b"ok")
                        cli.delete_object(Bucket=cb, Key=pk)
                        ak, sk, endpoint, bucket = cak, csk, ep, cb
                        break
                    except Exception:
                        continue
                if ak and sk:
                    break
            except Exception:
                pass
    if not bucket or not endpoint or not (ak and sk):
        raise RuntimeError(
            f"Missing R2/S3 env config (bucket={bucket!r}, endpoint={bool(endpoint)}, creds={bool(ak and sk)})"
        )
    print(f"[r2] Resolved live R2 bucket={bucket!r} endpoint={endpoint}", flush=True)
    return {
        "bucket": bucket,
        "endpoint": endpoint,
        "region": region,
        "access_key": ak,
        "secret_key": sk,
        "token": tok,
    }


def run_suite_cloud(work_dir: Path, n_rows: int = 200_000, chunk_size: int = 10_000) -> dict[str, Any]:
    print(
        f"\n==================== SUITE 4: LIVE CLOUD OBJECT STORE (R2/S3, n_rows={n_rows:,}) ====================",
        flush=True,
    )
    cfg = _resolve_r2_config()
    run_id = uuid.uuid4().hex[:10]
    prefix = f"tmp-bench-ldv2-comp-{run_id}"
    bucket = cfg["bucket"]
    endpoint = cfg["endpoint"]
    print(f"Target: s3://{bucket}/{prefix}/ (endpoint={endpoint})", flush=True)

    import boto3
    import lance
    import polars as pl
    import pyarrow.fs as pafs
    import vortex
    import vortex.store as vstore
    from botocore.config import Config

    s3_client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=cfg["access_key"],
        aws_secret_access_key=cfg["secret_key"],
        aws_session_token=cfg["token"] or None,
        region_name=cfg["region"] if cfg["region"] != "auto" else "us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )

    cols = make_wide_table(n_rows)
    raw_mib = sum(v.nbytes for v in cols.values()) / (1024 * 1024)
    batches = wide_chunk_batches(cols, chunk_size)
    pa_tbl = wide_dict_to_arrow(cols)

    cdir = work_dir / "cloud_stage"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)

    storage_opts_ldv2 = {
        "aws_endpoint": endpoint,
        "aws_access_key_id": cfg["access_key"],
        "aws_secret_access_key": cfg["secret_key"],
        "aws_region": cfg["region"],
        "virtual_hosted_style_request": "false",
    }
    if cfg["token"]:
        storage_opts_ldv2["aws_session_token"] = cfg["token"]

    lance_opts = {
        "endpoint": endpoint,
        "aws_access_key_id": cfg["access_key"],
        "aws_secret_access_key": cfg["secret_key"],
        "region": "us-east-1" if cfg["region"] == "auto" else cfg["region"],
        "virtual_hosted_style_request": "false",
    }
    if cfg["token"]:
        lance_opts["aws_session_token"] = cfg["token"]

    polars_opts = {
        "aws_endpoint_url": endpoint,
        "aws_access_key_id": cfg["access_key"],
        "aws_secret_access_key": cfg["secret_key"],
        "aws_region": "us-east-1" if cfg["region"] == "auto" else cfg["region"],
    }
    if cfg["token"]:
        polars_opts["aws_session_token"] = cfg["token"]

    out: dict[str, Any] = {
        "n_rows": n_rows,
        "chunk_size": chunk_size,
        "raw_mib": round(raw_mib, 2),
        "endpoint": endpoint,
        "full_scan_cold": {},
        "full_scan_warm": {},
        "proj_2col_cold": {},
        "take_1_cold": {},
        "take_10_cold": {},
    }

    def _upload_tree(local_root: Path, remote_sub: str) -> None:
        if local_root.is_file():
            s3_client.upload_file(str(local_root), bucket, f"{prefix}/{remote_sub}")
            return
        for fp in local_root.rglob("*"):
            if fp.is_file():
                rel = fp.relative_to(local_root).as_posix()
                s3_client.upload_file(str(fp), bucket, f"{prefix}/{remote_sub}/{rel}")

    def _measure_net(fn: Callable[[], Any], repeats: int = 3) -> dict[str, Any]:
        times = []
        rxs = []
        last = None
        for _ in range(repeats):
            gc.collect()
            rx0 = net_rx_bytes()
            t0 = time.perf_counter()
            last = fn()
            dt = time.perf_counter() - t0
            rx1 = net_rx_bytes()
            times.append(dt)
            rxs.append(max(0, rx1 - rx0))
        return {
            "median_s": statistics.median(times),
            "median_rx_mib": round(statistics.median(rxs) / (1024 * 1024), 3),
            "result": last,
        }

    try:
        # 1. Upload LDV2 directly via DatasetRepo remote write (also stage local files for other formats)
        ldv2_uri = f"s3://{bucket}/{prefix}/ldv2"
        print("  Uploading LDV2, Parquet, Vortex, and Lance datasets to R2...", flush=True)
        ld.DatasetRepo(ldv2_uri, storage_options=storage_opts_ldv2).optimize(
            None, batches, columnar_batches=True, message="cloud"
        )

        p_pq: Path = cdir / "data.parquet"
        pq.write_table(pa_tbl, p_pq, compression="snappy", row_group_size=chunk_size)
        _upload_tree(p_pq, "parquet/data.parquet")

        p_vtx = cdir / "data.vortex"
        vortex.io.VortexWriteOptions.default().write(pa_tbl, str(p_vtx))
        _upload_tree(p_vtx, "vortex/data.vortex")

        p_lance = cdir / "data.lance"
        lance.write_dataset(
            pa_tbl, str(p_lance), max_rows_per_file=n_rows, max_rows_per_group=chunk_size, data_storage_version="stable"
        )
        _upload_tree(p_lance, "lance/data.lance")

        pq_s3_path = f"{bucket}/{prefix}/parquet/data.parquet"
        pq_s3_uri = f"s3://{pq_s3_path}"
        lance_s3_uri = f"s3://{bucket}/{prefix}/lance/data.lance"
        vtx_s3_key = f"{prefix}/vortex/data.vortex"

        def _make_pa_s3() -> pafs.S3FileSystem:
            return pafs.S3FileSystem(
                access_key=cfg["access_key"],
                secret_key=cfg["secret_key"],
                session_token=cfg["token"] or None,
                endpoint_override=endpoint,
                region="us-east-1" if cfg["region"] == "auto" else cfg["region"],
                force_virtual_addressing=False,
            )

        def _make_vtx_store() -> Any:
            kw: dict[str, Any] = {
                "endpoint": endpoint,
                "access_key_id": cfg["access_key"],
                "secret_access_key": cfg["secret_key"],
                "region": "us-east-1" if cfg["region"] == "auto" else cfg["region"],
                "virtual_hosted_style_request": False,
            }
            if cfg["token"]:
                kw["session_token"] = cfg["token"]
            return vstore.S3Store(bucket, **kw)

        # ---- W7a: FULL SCAN COLD & WARM ----
        print("\n--- [W7-a] R2 Full Scan (Cold) ---", flush=True)

        def _r2_ldv2_scan(columns: list[str] | None, cache_dir: Path | None) -> int:
            cdir_arg = str(cache_dir) if cache_dir is not None else str(cdir / f"nc_{uuid.uuid4().hex[:8]}")
            repo = ld.DatasetRepo(ldv2_uri, storage_options=storage_opts_ldv2, cache_dir=cdir_arg)
            snap = repo.branch("main").snapshot()
            n = sum(len(b["id"]) for b in snap.iter_batches(columns=columns))
            assert n == n_rows
            return n

        def _r2_lance_scan(columns: list[str] | None) -> int:
            ds = lance.dataset(lance_s3_uri, storage_options=lance_opts)
            n = _materialize_arrow_table(ds.to_table(columns=columns))
            assert n == n_rows
            return n

        def _r2_vortex_scan(columns: list[str] | None) -> int:
            vf = vortex.open(vtx_s3_key, store=_make_vtx_store(), without_segment_cache=True)
            tbl = vf.scan(projection=columns).read_all().to_arrow_table()
            n = _materialize_arrow_table(tbl)
            assert n == n_rows
            return n

        def _r2_pq_scan(columns: list[str] | None) -> int:
            tbl = pq.read_table(pq_s3_path, filesystem=_make_pa_s3(), columns=columns)
            n = _materialize_arrow_table(tbl)
            assert n == n_rows
            return n

        def _r2_polars_scan(columns: list[str] | None) -> int:
            lf = pl.scan_parquet(pq_s3_uri, storage_options=polars_opts)
            if columns is not None:
                lf = lf.select(columns)
            df = lf.collect()
            assert df.height == n_rows
            return df.height

        r2_scan_arms = [
            ("LDV2 (NodeCache cold)", lambda c: _r2_ldv2_scan(c, None)),
            ("Lance (v2 R2)", _r2_lance_scan),
            ("Vortex (R2)", _r2_vortex_scan),
            ("Parquet (PyArrow R2)", _r2_pq_scan),
            ("Polars (Parquet R2)", _r2_polars_scan),
        ]
        for name, fn in r2_scan_arms:
            r = safe_run(f"W7-full:{name}", lambda fn=fn: _measure_net(lambda: fn(None), repeats=2))
            if "median_s" in r:
                dt = r["median_s"]
                out["full_scan_cold"][name] = {
                    "mib_s": round(raw_mib / dt, 1),
                    "time_ms": round(dt * 1000, 1),
                    "rx_mib": r["median_rx_mib"],
                }
                print(
                    f"  {name:24s}  {raw_mib / dt:7.1f} MiB/s ({dt * 1000:7.1f} ms) | RX: {r['median_rx_mib']:6.2f} MiB",
                    flush=True,
                )
            else:
                out["full_scan_cold"][name] = r

        # LDV2 warm NodeCache full scan
        warm_nc = cdir / "nc_warm"
        _r2_ldv2_scan(None, warm_nc)
        r_warm = safe_run("W7-warm:LDV2", lambda: _measure_net(lambda: _r2_ldv2_scan(None, warm_nc), repeats=3))
        if "median_s" in r_warm:
            dt = r_warm["median_s"]
            out["full_scan_warm"]["LDV2 (NodeCache warm)"] = {
                "mib_s": round(raw_mib / dt, 1),
                "time_ms": round(dt * 1000, 1),
                "rx_mib": r_warm["median_rx_mib"],
            }
            print(
                f"  {'LDV2 (NodeCache warm)':24s}  {raw_mib / dt:7.1f} MiB/s ({dt * 1000:7.1f} ms) | RX: {r_warm['median_rx_mib']:6.2f} MiB",
                flush=True,
            )

        # ---- W7b: PROJECTED 2/17 COLUMNS COLD ----
        print("\n--- [W7-b] R2 Projected Scan ['id', 'score'] (2/17 cols, Cold + Network Egress) ---", flush=True)
        for name, fn in r2_scan_arms:
            r = safe_run(f"W7-proj:{name}", lambda fn=fn: _measure_net(lambda: fn(["id", "score"]), repeats=2))
            if "median_s" in r:
                dt = r["median_s"]
                out["proj_2col_cold"][name] = {
                    "rows_s": round(n_rows / dt, 0),
                    "time_ms": round(dt * 1000, 1),
                    "rx_mib": r["median_rx_mib"],
                }
                print(
                    f"  {name:24s}  {dt * 1000:7.1f} ms ({n_rows / dt / 1e3:7.1f}k rows/s) | RX: {r['median_rx_mib']:6.3f} MiB",
                    flush=True,
                )
            else:
                out["proj_2col_cold"][name] = r

        # ---- W7c: SPARSE RANDOM take(1) & take(10) COLD (Read Amplification Arena!) ----
        rng = np.random.default_rng(999)
        for k, out_key in [(1, "take_1_cold"), (10, "take_10_cold")]:
            idxs = sorted(rng.choice(n_rows, size=k, replace=False).tolist())
            vtx_idxs = vortex.array(pa.array(idxs, type=pa.uint64()))
            print(f"\n--- [W7-c] R2 Sparse Random take({k}) (Cold + Exact Network Read Amplification) ---", flush=True)

            # Pre-open snapshot/dataset metadata once (representing a live reader) OR cold open — measure BOTH!
            def _r2_ldv2_take_cold() -> int:
                repo = ld.DatasetRepo(
                    ldv2_uri, storage_options=storage_opts_ldv2, cache_dir=str(cdir / f"nc_t_{uuid.uuid4().hex[:8]}")
                )
                snap = repo.branch("main").snapshot()
                got = snap.take(idxs, columns=["id", "emb"])
                assert len(got["id"]) == k
                return k

            # Warm manifest / cold data (no chunk cached yet, like a running training/inference service)
            snap_live = (
                ld.DatasetRepo(ldv2_uri, storage_options=storage_opts_ldv2, cache_dir=str(cdir / f"nc_live_{k}"))
                .branch("main")
                .snapshot()
            )
            _ = snap_live._load_base_page(0)

            def _r2_ldv2_take_live() -> int:
                # Fresh empty cache dir on each call to force remote range GET while reusing manifest metadata
                snap_tmp = (
                    ld.DatasetRepo(
                        ldv2_uri,
                        storage_options=storage_opts_ldv2,
                        cache_dir=str(cdir / f"nc_tl_{uuid.uuid4().hex[:8]}"),
                    )
                    .branch("main")
                    .snapshot()
                )
                snap_tmp._base_page_cache.update(snap_live._base_page_cache)
                got = snap_tmp.take(idxs, columns=["id", "emb"])
                assert len(got["id"]) == k
                return k

            def _r2_lance_take() -> int:
                ds = lance.dataset(lance_s3_uri, storage_options=lance_opts)
                tbl = ds.take(idxs, columns=["id", "emb"])
                _materialize_arrow_table(tbl)
                assert tbl.num_rows == k
                return k

            def _r2_vortex_take() -> int:
                vf = vortex.open(vtx_s3_key, store=_make_vtx_store(), without_segment_cache=True)
                tbl = vf.scan(projection=["id", "emb"], indices=vtx_idxs).read_all().to_arrow_table()
                _materialize_arrow_table(tbl)
                assert tbl.num_rows == k
                return k

            def _r2_pq_take() -> int:
                pf = pq.ParquetFile(pq_s3_path, filesystem=_make_pa_s3())
                rg_to_local: dict[int, list[int]] = {}
                for row_i in idxs:
                    rg = row_i // chunk_size
                    rg_to_local.setdefault(rg, []).append(row_i - rg * chunk_size)
                parts = [pf.read_row_group(rg, columns=["id", "emb"]).take(locs) for rg, locs in rg_to_local.items()]
                tbl = pa.concat_tables(parts)
                _materialize_arrow_table(tbl)
                assert tbl.num_rows == k
                return k

            for name, fn in [
                ("LDV2 (cold open+take)", _r2_ldv2_take_cold),
                ("LDV2 (1-RTT span take)", _r2_ldv2_take_live),
                ("Lance (v2 R2)", _r2_lance_take),
                ("Vortex (R2)", _r2_vortex_take),
                ("Parquet (PyArrow R2)", _r2_pq_take),
            ]:
                r = safe_run(f"W7-take{k}:{name}", lambda fn=fn: _measure_net(fn, repeats=3))
                if "median_s" in r:
                    out[out_key][name] = {"time_ms": round(r["median_s"] * 1000, 1), "rx_mib": r["median_rx_mib"]}
                    print(
                        f"  {name:24s}  {r['median_s'] * 1000:7.1f} ms | RX: {r['median_rx_mib']:7.3f} MiB", flush=True
                    )
                else:
                    out[out_key][name] = r

    finally:
        # Clean up all temporary objects uploaded to R2!
        print(f"  Cleaning up R2 prefix s3://{bucket}/{prefix}/ ...", flush=True)
        try:
            paginator = s3_client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/"):
                objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
                if objs:
                    s3_client.delete_objects(Bucket=bucket, Delete={"Objects": objs})
            print("  R2 cleanup complete.", flush=True)
        except Exception as exc:
            print(f"  [WARN] R2 cleanup error: {exc}", flush=True)

    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="LitData Latest Competitive Benchmark Suite")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated suites from {storage,dlpack,loaders,cloud} or 'all'",
    )
    parser.add_argument("--work-dir", type=str, default=str(Path.home() / "bench-data"))
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--storage-rows", type=int, default=500_000)
    parser.add_argument("--cloud-rows", type=int, default=200_000)
    parser.add_argument("--workers", type=str, default="0,4,8")
    parser.add_argument("--merge", action="store_true", help="Merge into existing --out-json instead of overwriting")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    workers_list = [int(x) for x in args.workers.split(",") if x.strip()]

    out_path = Path(args.out_json)
    if args.merge and out_path.exists():
        report: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        report["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        report.setdefault("suites", {})
    else:
        report = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "env": env_metadata(),
            "suites": {},
        }
    print(f"Environment: {json.dumps(report['env'], indent=2)}", flush=True)

    suites = (
        ["storage", "dlpack", "loaders", "cloud"]
        if args.suite == "all"
        else [s.strip() for s in args.suite.split(",") if s.strip()]
    )
    for s in suites:
        if s == "storage":
            report["suites"]["storage"] = run_suite_storage(work_dir, n_rows=args.storage_rows)
        elif s == "dlpack":
            report["suites"]["dlpack"] = run_suite_dlpack(work_dir)
        elif s == "loaders":
            report["suites"]["loaders"] = run_suite_loaders(work_dir, workers_list=workers_list)
        elif s == "cloud":
            report["suites"]["cloud"] = run_suite_cloud(work_dir, n_rows=args.cloud_rows)

        # Incremental save after each suite so partial progress is never lost
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved benchmark JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
