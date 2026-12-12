#!/usr/bin/env python3
# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""End-to-end LDV2 Contract 3 benchmark suite (C1–C5b, Encryption, NodeCache, DataLoader, vs v1 & Parquet).

Workloads covered:
  - C1: Sequential full-dataset write & scan (LDV2 uncompressed, LZ4, BITPACK vs LitData v1 vs Parquet)
  - C2: Column projection (1 of 16 columns: LDV2 zero-copy mmap vs LitData v1 full-row decode vs Parquet)
  - C3: Sparse random `take()` (1% and 5% row indices across 100k rows)
  - C4: Zero-rewrite `.col.ld2` sidecar enrichment + joined scan vs full dataset rewrite
  - C5a/C5b: Roaring `LDSV` view creation (with ZoneMap pruning skip ratio!) & filtered scan (5% & 25%)
  - ENC: Authenticated AES-256-GCM + HKDF-SHA256 write/read overhead vs plaintext
  - CLOUD: Rust `object_store` (`memory://`) + Hybrid `NodeCache` cold vs warm throughput
  - MP: Multi-worker PyTorch `DataLoader` (`num_workers=0, 2, 4`) throughput & fork/spawn scaling

Run:
  .venv/bin/python scripts/bench/bench_ldv2_e2e.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import litdata as ld  # noqa: E402
from litdata.ldv2 import CODEC_BITPACK, CODEC_LZ4, CODEC_ZSTD, col  # noqa: E402
from litdata.streaming.writer import BinaryWriter  # noqa: E402


def _fmt_rate(n: float, dt: float, unit: str) -> str:
    return f"{n / max(dt, 1e-9):,.1f} {unit}/s ({dt * 1000:.1f} ms)"


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _generate_wide_table(n_rows: int, n_extra_f32: int = 12, emb_dim: int = 64) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    cols: dict[str, Any] = {
        "id": np.arange(n_rows, dtype=np.int64),
        "bucket": ((np.arange(n_rows, dtype=np.int64) * 100) // max(n_rows, 1)).astype(
            np.int32
        ),  # monotonic 0..99 for ZoneMap pruning
        "label": rng.integers(0, 1000, size=n_rows, dtype=np.int32),
        "score": rng.random(n_rows, dtype=np.float32),
        "emb": rng.standard_normal((n_rows, emb_dim)).astype(np.float32),
    }
    for k in range(n_extra_f32):
        cols[f"feat_{k:02d}"] = rng.standard_normal(n_rows).astype(np.float32)
    return cols


def _iter_chunk_batches(table: dict[str, Any], chunk_size: int) -> list[dict[str, Any]]:
    n = len(table["id"])
    batches = []
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        # Convert slice to row dicts only for v1; LDV2 write path can also accept chunk-level columnar batches
        batches.append({k: v[s:e] for k, v in table.items()})
    return batches


def _write_ldv2_columnar(
    repo: ld.DatasetRepo,
    batches: list[dict[str, Any]],
    *,
    codecs: dict[str, tuple[int, int]] | None = None,
    key_id: int | None = None,
) -> tuple[Any, float]:
    """Writes columnar numpy batches into LDV2 via `DatasetRepo.optimize`."""
    # Expand batches to records or feed batches directly — let's measure realistic optimize()!
    # Note: optimize() accepts an iterable of row dicts; let's also benchmark direct Rust chunk writes!
    t0 = time.perf_counter()
    # Feed row dicts in chunk_size batches
    records = []
    for b in batches:
        n = len(b["id"])
        keys = list(b.keys())
        for i in range(n):
            records.append({k: b[k][i] for k in keys})
    snap = repo.optimize(
        None,
        records,
        chunk_size=len(batches[0]["id"]),
        codecs=codecs,
        key_id=key_id,
        message="bench-ingest",
    )
    return snap, time.perf_counter() - t0


def _write_ldv2_fast_columnar(
    repo: ld.DatasetRepo,
    batches: list[dict[str, Any]],
    *,
    codecs: dict[str, tuple[int, int]] | None = None,
    key_id: int | None = None,
) -> tuple[Any, float]:
    """Benchmarks official `DatasetRepo.optimize(..., columnar_batches=True)` end-to-end."""
    t0 = time.perf_counter()
    snap = repo.optimize(
        None,
        batches,
        codecs=codecs,
        key_id=key_id,
        columnar_batches=True,
        message="columnar-bench",
    )
    return snap, time.perf_counter() - t0


def run_benchmarks(n_rows: int = 100_000, chunk_size: int = 5_000) -> dict[str, Any]:
    results: dict[str, Any] = {"n_rows": n_rows, "chunk_size": chunk_size}
    print(f"=== LDV2 End-to-End Benchmark Suite (n_rows={n_rows:,}, chunk_size={chunk_size:,}, 17 cols) ===")

    table = _generate_wide_table(n_rows)
    raw_bytes = sum(v.nbytes for v in table.values())
    raw_mb = raw_bytes / (1024 * 1024)
    batches = _iter_chunk_batches(table, chunk_size)
    print(f"Dataset uncompressed payload: {raw_mb:.1f} MiB ({len(batches)} chunks)\n")

    with tempfile.TemporaryDirectory(prefix="ldv2_bench_") as tmp_s:
        tmp = Path(tmp_s)

        # ------------------------------------------------------------------
        # C1: Sequential Write & Full Scan (LDV2 NONE / LZ4 / BITPACK vs v1 vs Parquet)
        # ------------------------------------------------------------------
        print("--- [C1] Sequential Write & Full Scan ---")
        # 1a. LDV2 Uncompressed
        p_none = tmp / "ldv2_none"
        repo_none = ld.DatasetRepo(str(p_none))
        snap_none, dt_w_none = _write_ldv2_fast_columnar(repo_none, batches)
        sz_none = _dir_bytes(p_none) / (1024 * 1024)

        t0 = time.perf_counter()
        n_seen = sum(len(b["id"]) for b in snap_none.iter_batches())
        dt_r_none = time.perf_counter() - t0
        assert n_seen == n_rows
        print(
            f"  LDV2 (NONE)    write: {_fmt_rate(raw_mb, dt_w_none, 'MiB')} | "
            f"disk: {sz_none:5.1f} MiB | full-scan: {_fmt_rate(raw_mb, dt_r_none, 'MiB')} "
            f"({_fmt_rate(n_rows, dt_r_none, 'rows')})"
        )

        # 1b. LDV2 LZ4 + BITPACK on integer cols
        p_lz4 = tmp / "ldv2_lz4"
        repo_lz4 = ld.DatasetRepo(str(p_lz4))
        codec_map = {
            "id": (CODEC_BITPACK, 0),
            "bucket": (CODEC_BITPACK, 0),
            "label": (CODEC_BITPACK, 0),
            "emb": (CODEC_LZ4, 0),
            "score": (CODEC_LZ4, 0),
        }
        snap_lz4, dt_w_lz4 = _write_ldv2_fast_columnar(repo_lz4, batches, codecs=codec_map)
        sz_lz4 = _dir_bytes(p_lz4) / (1024 * 1024)

        t0 = time.perf_counter()
        n_seen = sum(len(b["id"]) for b in snap_lz4.iter_batches())
        dt_r_lz4 = time.perf_counter() - t0
        assert n_seen == n_rows
        print(
            f"  LDV2 (BP+LZ4)  write: {_fmt_rate(raw_mb, dt_w_lz4, 'MiB')} | "
            f"disk: {sz_lz4:5.1f} MiB | full-scan: {_fmt_rate(raw_mb, dt_r_lz4, 'MiB')} "
            f"({_fmt_rate(n_rows, dt_r_lz4, 'rows')})"
        )

        # 1c. PyArrow Parquet (snappy) baseline
        p_pq = tmp / "baseline.parquet"
        pa_cols = {
            k: (pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v.shape[1]) if v.ndim == 2 else pa.array(v))
            for k, v in table.items()
        }
        pa_tbl = pa.table(pa_cols)
        t0 = time.perf_counter()
        pq.write_table(pa_tbl, p_pq, compression="snappy", row_group_size=chunk_size)
        dt_w_pq = time.perf_counter() - t0
        sz_pq = p_pq.stat().st_size / (1024 * 1024)
        t0 = time.perf_counter()
        tbl_read = pq.read_table(p_pq)
        dt_r_pq = time.perf_counter() - t0
        assert tbl_read.num_rows == n_rows
        print(
            f"  Parquet(snap)  write: {_fmt_rate(raw_mb, dt_w_pq, 'MiB')} | "
            f"disk: {sz_pq:5.1f} MiB | full-scan: {_fmt_rate(raw_mb, dt_r_pq, 'MiB')} "
            f"({_fmt_rate(n_rows, dt_r_pq, 'rows')})"
        )

        # 1d. LitData v1 BinaryWriter/StreamingDataset baseline (subset 20k rows to keep bench crisp)
        v1_rows = min(20_000, n_rows)
        v1_mb = raw_mb * (v1_rows / n_rows)
        p_v1 = tmp / "litdata_v1"
        p_v1.mkdir()
        t0 = time.perf_counter()
        bw = BinaryWriter(str(p_v1), chunk_size=chunk_size)
        keys = list(table.keys())
        for i in range(v1_rows):
            bw[i] = {k: (table[k][i] if table[k].ndim == 2 else table[k][i].item()) for k in keys}
        bw.done()
        dt_w_v1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        ds_v1 = ld.StreamingDataset(str(p_v1), format="v1")
        v1_seen = sum(1 for _ in ds_v1)
        dt_r_v1 = time.perf_counter() - t0
        assert v1_seen == v1_rows
        print(
            f"  LitData v1     write: {_fmt_rate(v1_mb, dt_w_v1, 'MiB')} | "
            f"full-scan (row-dict): {_fmt_rate(v1_mb, dt_r_v1, 'MiB')} ({_fmt_rate(v1_rows, dt_r_v1, 'rows')})"
        )

        results["c1"] = {
            "ldv2_none_write_mibs": raw_mb / dt_w_none,
            "ldv2_none_read_mibs": raw_mb / dt_r_none,
            "ldv2_lz4_write_mibs": raw_mb / dt_w_lz4,
            "ldv2_lz4_read_mibs": raw_mb / dt_r_lz4,
            "parquet_read_mibs": raw_mb / dt_r_pq,
            "v1_read_mibs": v1_mb / dt_r_v1,
        }

        # ------------------------------------------------------------------
        # C2: Column Projection (1 of 17 columns: `score`)
        # ------------------------------------------------------------------
        print("\n--- [C2] Column Projection (1 of 17 columns: `score`) ---")
        t0 = time.perf_counter()
        s_ldv2 = sum(float(b["score"].sum()) for b in snap_none.iter_batches(columns=["score"]))
        dt_c2_ldv2 = time.perf_counter() - t0

        t0 = time.perf_counter()
        s_pq = float(pq.read_table(p_pq, columns=["score"]).column("score").to_numpy().sum())
        dt_c2_pq = time.perf_counter() - t0

        t0 = time.perf_counter()
        sum(float(r["score"]) for r in ld.StreamingDataset(str(p_v1), format="v1"))
        dt_c2_v1 = (time.perf_counter() - t0) * (n_rows / v1_rows)

        assert abs(s_ldv2 - s_pq) < 1.0
        print(
            f"  LDV2 mmap proj(1/17): {_fmt_rate(n_rows, dt_c2_ldv2, 'rows')}  "
            f"({dt_c2_v1 / dt_c2_ldv2:.1f}x faster than v1!)"
        )
        print(f"  Parquet   proj(1/17): {_fmt_rate(n_rows, dt_c2_pq, 'rows')}")
        print(f"  LitData v1 (extrap.): {_fmt_rate(n_rows, dt_c2_v1, 'rows')}  (must decode all 17 cols)")
        results["c2"] = {
            "ldv2_proj_ms": dt_c2_ldv2 * 1000,
            "parquet_proj_ms": dt_c2_pq * 1000,
            "v1_extrap_ms": dt_c2_v1 * 1000,
            "speedup_vs_v1": dt_c2_v1 / dt_c2_ldv2,
        }

        # ------------------------------------------------------------------
        # C3: Sparse Random Take (1% and 5% across 100k rows)
        # ------------------------------------------------------------------
        print("\n--- [C3] Sparse Random `take()` ---")
        rng = np.random.default_rng(7)
        for pct in (1, 5):
            k = int(n_rows * pct / 100)
            idx = sorted(rng.choice(n_rows, size=k, replace=False).tolist())
            t0 = time.perf_counter()
            taken = snap_none.take(idx, columns=["id", "score", "emb"])
            dt = time.perf_counter() - t0
            assert len(taken["id"]) == k
            print(f"  LDV2 take({pct}% = {k:,} rows, 3 cols): {_fmt_rate(k, dt, 'rows')}")
            results[f"c3_take_{pct}pct_ms"] = dt * 1000

        # ------------------------------------------------------------------
        # C4: Zero-Rewrite `.col.ld2` Sidecar Enrichment + Joined Scan
        # ------------------------------------------------------------------
        print("\n--- [C4] Zero-Rewrite `.col.ld2` Sidecar Enrichment ---")
        t0 = time.perf_counter()
        snap_sc = repo_none.branch("main").add_columns(
            lambda b: {"reward": np.asarray(b["score"], dtype=np.float32) * 2.0 + 0.5},
            input_columns=["score"],
            layer="rewards_v1",
            message="sidecar bench",
        )
        dt_sc_write = time.perf_counter() - t0
        sc_disk_mb = _dir_bytes(p_none / "sidecars") / (1024 * 1024)

        t0 = time.perf_counter()
        n_joined = sum(len(b["id"]) for b in snap_sc.iter_batches(columns=["id", "score", "reward"]))
        dt_sc_read = time.perf_counter() - t0
        assert n_joined == n_rows
        print(
            f"  Sidecar add_columns:  {_fmt_rate(n_rows, dt_sc_write, 'rows')} | "
            f"delta disk: {sc_disk_mb:.2f} MiB "
            f"(vs {sz_none:.1f} MiB full rewrite = {sz_none / max(sc_disk_mb, 1e-6):.1f}x less I/O!)"
        )
        print(f"  Joined base+sidecar:  {_fmt_rate(n_rows, dt_sc_read, 'rows')}")
        results["c4"] = {
            "sidecar_write_ms": dt_sc_write * 1000,
            "sidecar_disk_mb": sc_disk_mb,
            "io_reduction_x": sz_none / max(sc_disk_mb, 1e-6),
            "joined_scan_ms": dt_sc_read * 1000,
        }

        # ------------------------------------------------------------------
        # C5a/C5b: Roaring `LDSV` Selection Views + ZoneMap Pruning
        # ------------------------------------------------------------------
        print("\n--- [C5a/C5b] Roaring `LDSV` Views + ZoneMap Pruning ---")
        # C5a: 5% selectivity on monotonic `bucket` -> ZoneMaps prune 95% of chunks!
        reads_called = 0
        orig_read = ld.ldv2.repo.Snapshot._read_chunk_columns

        def _spy(self_s: Any, *a: Any, **kw: Any) -> Any:
            nonlocal reads_called
            reads_called += 1
            return orig_read(self_s, *a, **kw)

        ld.ldv2.repo.Snapshot._read_chunk_columns = _spy  # type: ignore[method-assign]
        try:
            t0 = time.perf_counter()
            snap_v5 = repo_none.branch("main").create_view("top_5pct", where=col("bucket") >= 95, weights=col("score"))
            dt_v5_create = time.perf_counter() - t0
        finally:
            ld.ldv2.repo.Snapshot._read_chunk_columns = orig_read  # type: ignore[method-assign]

        t0 = time.perf_counter()
        n_v5 = sum(len(b["id"]) for b in snap_v5.iter_batches(columns=["id", "score", "reward"], view="top_5pct"))
        dt_v5_scan = time.perf_counter() - t0
        print(
            f"  View create (5% monotonic): {dt_v5_create * 1000:.1f} ms | "
            f"ZoneMap read {reads_called}/{len(batches)} chunks (skipped {len(batches) - reads_called}!) | "
            f"scan: {_fmt_rate(n_v5, dt_v5_scan, 'rows')}"
        )

        # C5b: 25% selectivity across all chunks (non-monotonic `score >= 0.75`)
        t0 = time.perf_counter()
        snap_v25 = repo_none.branch("main").create_view("score_25pct", where=col("score") >= 0.75)
        dt_v25_create = time.perf_counter() - t0
        t0 = time.perf_counter()
        n_v25 = sum(len(b["id"]) for b in snap_v25.iter_batches(columns=["id", "score", "reward"], view="score_25pct"))
        dt_v25_scan = time.perf_counter() - t0
        print(
            f"  View create (25% random):   {dt_v25_create * 1000:.1f} ms | "
            f"selected={n_v25:,} | scan: {_fmt_rate(n_v25, dt_v25_scan, 'rows')}"
        )
        results["c5"] = {
            "v5_create_ms": dt_v5_create * 1000,
            "v5_chunks_read": reads_called,
            "v5_chunks_total": len(batches),
            "v5_scan_ms": dt_v5_scan * 1000,
            "v25_create_ms": dt_v25_create * 1000,
            "v25_scan_ms": dt_v25_scan * 1000,
        }

        # ------------------------------------------------------------------
        # ENC: AES-256-GCM + HKDF-SHA256 Authenticated Encryption Overhead
        # ------------------------------------------------------------------
        print("\n--- [ENC] AES-256-GCM + HKDF-SHA256 Authenticated Encryption ---")
        dek = os.urandom(32)
        p_enc = tmp / "ldv2_enc"
        repo_enc = ld.DatasetRepo(str(p_enc), dek_map={1: dek}, default_key_id=1, require_encryption=True)
        snap_enc, dt_w_enc = _write_ldv2_fast_columnar(repo_enc, batches, key_id=1)
        t0 = time.perf_counter()
        n_enc = sum(len(b["id"]) for b in snap_enc.iter_batches())
        dt_r_enc = time.perf_counter() - t0
        assert n_enc == n_rows
        print(
            f"  AES-256-GCM    write: {_fmt_rate(raw_mb, dt_w_enc, 'MiB')} | "
            f"full-scan: {_fmt_rate(raw_mb, dt_r_enc, 'MiB')} ({dt_r_enc / dt_r_none:.2f}x vs plaintext)"
        )
        results["enc"] = {
            "write_mibs": raw_mb / dt_w_enc,
            "read_mibs": raw_mb / dt_r_enc,
            "overhead_vs_plain_x": dt_r_enc / dt_r_none,
        }

        # ------------------------------------------------------------------
        # CLOUD: Rust `object_store` (`memory://`) + Hybrid `NodeCache` Cold vs Warm
        # ------------------------------------------------------------------
        print("\n--- [CLOUD] Rust object_store (`memory://`) + Hybrid `NodeCache` ---")
        mem_uri = f"memory://bench-{uuid.uuid4().hex}"
        cache_dir = tmp / "node_cache"
        repo_cloud = ld.DatasetRepo(mem_uri, cache_dir=str(cache_dir), cache_block_size=1024 * 1024)
        snap_cloud, dt_w_cloud = _write_ldv2_fast_columnar(repo_cloud, batches)

        t0 = time.perf_counter()
        _ = sum(len(b["id"]) for b in snap_cloud.iter_batches(columns=["id", "score", "emb"]))
        dt_cold = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = sum(len(b["id"]) for b in snap_cloud.iter_batches(columns=["id", "score", "emb"]))
        dt_warm = time.perf_counter() - t0
        cstats = repo_cloud.cache_stats() or {}
        print(
            f"  memory:// write: {_fmt_rate(raw_mb, dt_w_cloud, 'MiB')} | "
            f"cold scan: {dt_cold * 1000:.1f} ms | warm NodeCache scan: {dt_warm * 1000:.1f} ms | "
            f"hit_bytes={cstats.get('cache_hit_bytes', 0) / (1024 * 1024):.1f} MiB"
        )
        results["cloud_cache"] = {
            "cold_ms": dt_cold * 1000,
            "warm_ms": dt_warm * 1000,
            "stats": cstats,
        }

        # ------------------------------------------------------------------
        # MP: PyTorch DataLoader Multi-Worker Scaling (`num_workers = 0, 2, 4`)
        # ------------------------------------------------------------------
        print("\n--- [MP] PyTorch DataLoader (`StreamingDataset` LDV2 Auto-Detect) ---")
        mp_res = {}
        for nw in (0, 2, 4):
            ds = ld.StreamingDataset(str(p_none), shuffle=True, seed=99, columns=["id", "score", "emb"])
            if nw == 0:
                loader = DataLoader(ds, batch_size=256, num_workers=0)
                t0 = time.perf_counter()
                seen = sum(len(batch["id"]) for batch in loader)
                dt = time.perf_counter() - t0
                mode = "main"
            else:
                # Use persistent_workers=True on spawn (safe after multi-threaded PyArrow/Tokio on macOS,
                # and times steady-state epoch 2 without PyTorch's IterableDataset spawn teardown stall!)
                loader = DataLoader(ds, batch_size=256, num_workers=nw, persistent_workers=True)
                _ = sum(len(batch["id"]) for batch in loader)  # warm up worker pool (epoch 0)
                ds.set_epoch(1)
                t0 = time.perf_counter()
                seen = sum(len(batch["id"]) for batch in loader)
                dt = time.perf_counter() - t0
                mode = "persistent-steady"
                del loader
            assert seen == n_rows
            print(
                f"  DataLoader(num_workers={nw}, {mode}, batch_size=256, shuffle=True): {_fmt_rate(n_rows, dt, 'rows')}"
            )
            mp_res[f"nw_{nw}_rows_per_s"] = n_rows / dt
        results["dataloader"] = mp_res

        # ------------------------------------------------------------------
        # TYPES: Rich Multimodal Schema (UTF8, BINARY, JSON, BOOL, Nullable, LIST, VAR_TENSOR)
        # ------------------------------------------------------------------
        print("\n--- [TYPES] Rich Multimodal Schema (UTF8 + BINARY + JSON + BOOL + Nullable + LIST + VAR_TENSOR) ---")
        n_rich = min(20_000, n_rows)
        rich_rows = [
            {
                "id": i,
                "prompt": f"user query #{i}: summarize storage engine invariants for chunk {i // 1000}",
                "payload": os.urandom(64) if i % 10 == 0 else b"x" * 64,
                "flag": (i % 2 == 0),
                "opt_score": None if (i % 7 == 0) else float(i % 100) * 0.25,
                "meta": {"src": "web", "rank": i % 10, "tags": ["a", "b"]},
                "token_ids": [i % 97, (i + 1) % 97, (i + 2) % 97, (i + 3) % 97],
                "var_vec": np.full((2 + (i % 6),), float(i % 13), dtype=np.float32),
            }
            for i in range(n_rich)
        ]
        p_rich_none = tmp / "ldv2_rich_none"
        p_rich_zstd = tmp / "ldv2_rich_zstd"
        zstd_codecs = {
            "prompt": (CODEC_ZSTD, 3),
            "payload": (CODEC_ZSTD, 3),
            "meta": (CODEC_ZSTD, 3),
            "token_ids": (CODEC_ZSTD, 3),
            "var_vec": (CODEC_ZSTD, 3),
        }
        t0 = time.perf_counter()
        snap_rn = ld.DatasetRepo(str(p_rich_none)).optimize(lambda x: x, rich_rows, chunk_size=5000)
        dt_rn_w = time.perf_counter() - t0
        t0 = time.perf_counter()
        cnt_rn = sum(len(b["id"]) for b in snap_rn.iter_batches())
        dt_rn_r = time.perf_counter() - t0
        assert cnt_rn == n_rich

        t0 = time.perf_counter()
        snap_rz = ld.DatasetRepo(str(p_rich_zstd)).optimize(lambda x: x, rich_rows, chunk_size=5000, codecs=zstd_codecs)
        dt_rz_w = time.perf_counter() - t0
        t0 = time.perf_counter()
        cnt_rz = sum(len(b["id"]) for b in snap_rz.iter_batches())
        dt_rz_r = time.perf_counter() - t0
        assert cnt_rz == n_rich

        sz_rn = _dir_bytes(p_rich_none) / (1024 * 1024)
        sz_rz = _dir_bytes(p_rich_zstd) / (1024 * 1024)
        print(
            f"  Rich ({n_rich:,} rows, 8 cols) NONE: write={_fmt_rate(n_rich, dt_rn_w, 'rows')} | "
            f"read={_fmt_rate(n_rich, dt_rn_r, 'rows')} | disk={sz_rn:.2f} MiB"
        )
        print(
            f"  Rich ({n_rich:,} rows, 8 cols) ZSTD: write={_fmt_rate(n_rich, dt_rz_w, 'rows')} | "
            f"read={_fmt_rate(n_rich, dt_rz_r, 'rows')} | disk={sz_rz:.2f} MiB ({sz_rn / max(sz_rz, 1e-6):.2f}x ratio)"
        )
        results["rich_types"] = {
            "n_rows": n_rich,
            "none_read_rows_per_s": n_rich / dt_rn_r,
            "zstd_read_rows_per_s": n_rich / dt_rz_r,
            "none_disk_mib": sz_rn,
            "zstd_disk_mib": sz_rz,
            "zstd_ratio": sz_rn / max(sz_rz, 1e-6),
        }

    print("\n=== ALL LDV2 BENCHMARKS COMPLETED SUCCESSFULLY ===")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="End-to-end LDV2 Contract 3 benchmark suite")
    ap.add_argument("--rows", type=int, default=100_000, help="Number of rows (default: 100000)")
    ap.add_argument("--chunk-rows", type=int, default=5_000, help="Rows per chunk (default: 5000)")
    ap.add_argument("--json", type=str, default=None, help="Optional path to save JSON summary")
    args = ap.parse_args()
    res = run_benchmarks(n_rows=args.rows, chunk_size=args.chunk_rows)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
