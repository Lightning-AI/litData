#!/usr/bin/env python3
"""Head-to-head CRUD & curation benchmark for LitData v2 (LDV2).

Measures latency and physical write amplification across:
  - Dataset A (tabular + dense embeddings + sidecar + selection view):
      A1: Point update of 1 row (`update({42: {'label': 9}})`)
      A2: ZoneMap-pruned predicate update (`index < 10%`)
      A3: Full-scan predicate update (`quality_score < 0.05` across all chunks)
      A4: Sidecar-only column update (`qc_score` where `index < 10%`)
      A5: Point key delete (`delete(where=index.isin(2k ids))`)
      A6: Full-scan predicate delete (`quality_score < 0.2` + view sync)
      A7: Upsert (1k updates + 1k inserts `on='index'`)
      A8: 3-step curation pipeline (`update` + `delete` + `upsert`) — sequential vs single `branch.transaction()`
      A9: Compaction (`compact(chunk_size=..., fold_sidecars=True)`)
  - Dataset B (multimodal incompressible 16 KB binary blobs):
      B1: Metadata-column update across all chunks (`update({'label': 0}, where=quality_score < 0.1)`)
      B2: Single-row metadata update (`update({42: {'label': 999}})`)
      B3: Sparse key delete (`delete(where=index.isin(500 ids))`)

Supports `--strategy auto` (Rust sparse/dense overlays + Deletion Vectors) vs `--strategy rewrite`
(physical CoW chunk rewrite) and `--scale local|large` (for multi-GB H200 NVMe runs).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from litdata.ldv2 import DatasetRepo, col


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, fn))
    return total


def _build_dataset_a(repo_dir: Path, n_rows: int, chunk_size: int) -> DatasetRepo:
    repo = DatasetRepo(str(repo_dir))
    rng = np.random.default_rng(42)
    emb_dim = 64

    def _batches():
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            n = end - start
            idx = np.arange(start, end, dtype=np.int64)
            yield {
                "index": idx,
                "label": (idx % 10).astype(np.int64),
                "quality_score": rng.random(n, dtype=np.float32),
                "caption": [f"sample caption number {i} for curation" for i in range(start, end)],
                "emb": rng.standard_normal((n, emb_dim)).astype(np.float32),
            }

    repo.optimize(None, _batches(), chunk_size=chunk_size, columnar_batches=True)
    b = repo.branch("main")
    b.add_columns(
        lambda batch: {"qc_score": np.asarray(batch["quality_score"], dtype=np.float32) * np.float32(0.5)},
        input_columns=["quality_score"],
        layer="qc",
    )
    b.create_view("hq", where=col("quality_score") >= 0.5)
    return repo


def _build_dataset_b(repo_dir: Path, n_rows: int, chunk_size: int, blob_bytes: int = 16384) -> DatasetRepo:
    repo = DatasetRepo(str(repo_dir))
    rng = np.random.default_rng(123)
    # Pre-generate an incompressible random byte pool (each row slices a distinct 16 KB window)
    pool = rng.bytes(blob_bytes + chunk_size * 64)

    def _batches():
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            n = end - start
            idx = np.arange(start, end, dtype=np.int64)
            blobs = [pool[(i * 64) : (i * 64) + blob_bytes] for i in range(n)]
            yield {
                "index": idx,
                "image": blobs,
                "label": (idx % 100).astype(np.int64),
                "quality_score": rng.random(n, dtype=np.float32),
            }

    repo.optimize(None, _batches(), chunk_size=chunk_size, columnar_batches=True)
    return repo


def _time_op(repo: DatasetRepo, base_dir: Path, fn) -> dict[str, Any]:
    b0 = _dir_bytes(base_dir)
    t0 = time.perf_counter()
    snap = fn()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    b1 = _dir_bytes(base_dir)
    return {
        "ms": round(dt_ms, 2),
        "written_kb": round(max(0, b1 - b0) / 1024.0, 2),
        "rows": snap.total_rows,
        "chunks": snap.total_chunks,
    }


def run_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    """Run Dataset A and Dataset B CRUD benchmarks and return structured metrics."""
    if args.scale == "large":
        rows_a = args.rows_a or 10_000_000
        chunk_a = args.chunk_a or 20_000
        rows_b = args.rows_b or 500_000
        chunk_b = args.chunk_b or 2_000
    else:
        rows_a = args.rows_a or 1_000_000
        chunk_a = args.chunk_a or 20_000
        rows_b = args.rows_b or 50_000
        chunk_b = args.chunk_b or 2_000

    root = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="ldv2_crud_bench_"))
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"scale": args.scale, "strategy": args.strategy, "A": {}, "B": {}}

    try:
        # ---- Dataset A ----
        dir_a = root / "ds_a"
        if dir_a.exists():
            shutil.rmtree(dir_a)
        print(f"Building Dataset A: {rows_a:,} rows ({rows_a // chunk_a} chunks x {chunk_a:,})...", flush=True)
        t_build = time.perf_counter()
        repo_a = _build_dataset_a(dir_a, rows_a, chunk_a)
        base_a_mb = _dir_bytes(dir_a) / (1024 * 1024)
        print(f"Dataset A built in {time.perf_counter() - t_build:.1f}s ({base_a_mb:.1f} MB)", flush=True)
        results["A"]["meta"] = {"rows": rows_a, "chunk_size": chunk_a, "base_mb": round(base_a_mb, 1)}

        strat = args.strategy
        del_strat = "dv" if strat == "auto" else strat
        ten_pct = max(chunk_a, rows_a // 10)
        compact_cs = min(rows_a, chunk_a * 5)

        def _branch(name: str):
            return repo_a.create_branch(name, source="main")

        # A1: Point update 1 row
        b = _branch("a1")
        results["A"]["A1_point_update_1row"] = _time_op(
            repo_a, dir_a, lambda: b.update({42: {"label": 9}}, strategy=strat)
        )
        print(f"  A1 point update (1 row):       {results['A']['A1_point_update_1row']}", flush=True)

        # A2: ZoneMap-pruned predicate update (10% chunks)
        b = _branch("a2")
        results["A"]["A2_pred_update_10pct"] = _time_op(
            repo_a, dir_a, lambda: b.update({"label": 0}, where=col("index") < ten_pct, strategy=strat)
        )
        print(f"  A2 pred update (10% chunks):   {results['A']['A2_pred_update_10pct']}", flush=True)

        # A3: Full-scan predicate update (all chunks, ~5% rows)
        b = _branch("a3")
        results["A"]["A3_pred_update_all_chunks"] = _time_op(
            repo_a, dir_a, lambda: b.update({"label": 0}, where=col("quality_score") < 0.05, strategy=strat)
        )
        print(f"  A3 pred update (all chunks):   {results['A']['A3_pred_update_all_chunks']}", flush=True)

        # A4: Sidecar-only update (10% chunks)
        b = _branch("a4")
        results["A"]["A4_sidecar_only_update"] = _time_op(
            repo_a,
            dir_a,
            lambda: b.update({"qc_score": np.float32(1.0)}, where=col("index") < ten_pct, strategy=strat),
        )
        print(f"  A4 sidecar-only update:        {results['A']['A4_sidecar_only_update']}", flush=True)

        # A5: Point key delete (2,000 IDs across 10% chunks)
        del_ids = list(range(0, ten_pct, max(1, ten_pct // 2000)))[:2000]
        b = _branch("a5")
        results["A"]["A5_delete_2k_keys"] = _time_op(
            repo_a, dir_a, lambda: b.delete(where=col("index").isin(del_ids), strategy=del_strat)
        )
        print(f"  A5 delete 2k keys:             {results['A']['A5_delete_2k_keys']}", flush=True)

        # A6: Full-scan predicate delete (~20% rows + view sync)
        b = _branch("a6")
        results["A"]["A6_delete_20pct_all_chunks"] = _time_op(
            repo_a, dir_a, lambda: b.delete(where=col("quality_score") < 0.2, strategy=del_strat)
        )
        print(f"  A6 delete 20% (all chunks):    {results['A']['A6_delete_20pct_all_chunks']}", flush=True)

        # A7: Upsert (1,000 updates + 1,000 inserts)
        rng_u = np.random.default_rng(7)
        upd_ids = list(range(0, ten_pct, max(1, ten_pct // 1000)))[:1000]
        upsert_recs = [
            {
                "index": i,
                "label": 7,
                "quality_score": np.float32(0.99),
                "caption": f"upserted {i}",
                "emb": rng_u.standard_normal(64).astype(np.float32),
            }
            for i in upd_ids
        ] + [
            {
                "index": rows_a + j,
                "label": 3,
                "quality_score": np.float32(0.85),
                "caption": f"inserted {j}",
                "emb": rng_u.standard_normal(64).astype(np.float32),
            }
            for j in range(1000)
        ]
        b = _branch("a7")
        results["A"]["A7_upsert_1k_1k"] = _time_op(
            repo_a, dir_a, lambda: b.upsert(upsert_recs, on="index", strategy=strat)
        )
        print(f"  A7 upsert (1k upd + 1k ins):   {results['A']['A7_upsert_1k_1k']}", flush=True)

        # A8: 3-step pipeline (update + delete + upsert) — both sequential and single-commit transaction!
        b_seq = _branch("a8_seq")

        def _run_a8_seq():
            b_seq.update({"label": 0}, where=col("quality_score") < 0.05, strategy=strat)
            b_seq.delete(where=col("index").isin(del_ids), strategy=del_strat)
            return b_seq.upsert(upsert_recs, on="index", strategy=strat)

        results["A"]["A8_3step_sequential"] = _time_op(repo_a, dir_a, _run_a8_seq)
        print(f"  A8 3-step sequential:          {results['A']['A8_3step_sequential']}", flush=True)

        if strat == "auto":
            b_tx = _branch("a8_tx")

            def _run_a8_tx():
                with b_tx.transaction(message="3-step curation") as tx:
                    tx.update({"label": 0}, where=col("quality_score") < 0.05)
                    tx.delete(where=col("index").isin(del_ids))
                    tx.upsert(upsert_recs, on="index")
                assert tx.snapshot is not None
                return tx.snapshot

            results["A"]["A8_3step_transaction"] = _time_op(repo_a, dir_a, _run_a8_tx)
            print(f"  A8 3-step transaction (1 tx):  {results['A']['A8_3step_transaction']}", flush=True)

        # A9: Compact (coalesce + fold sidecars + strip DVs)
        b_comp = repo_a.create_branch("a9", source="a8_tx" if strat == "auto" else "a8_seq")
        results["A"]["A9_compact_fold_sidecars"] = _time_op(
            repo_a, dir_a, lambda: b_comp.compact(chunk_size=compact_cs, fold_sidecars=True)
        )
        print(f"  A9 compact (fold_sidecars):    {results['A']['A9_compact_fold_sidecars']}", flush=True)

        # ---- Dataset B (Multimodal 16 KB blobs) ----
        dir_b = root / "ds_b"
        if dir_b.exists():
            shutil.rmtree(dir_b)
        print(f"\nBuilding Dataset B: {rows_b:,} rows x 16 KB blobs ({rows_b // chunk_b} chunks)...", flush=True)
        t_build = time.perf_counter()
        repo_b = _build_dataset_b(dir_b, rows_b, chunk_b)
        base_b_mb = _dir_bytes(dir_b) / (1024 * 1024)
        print(f"Dataset B built in {time.perf_counter() - t_build:.1f}s ({base_b_mb:.1f} MB)", flush=True)
        results["B"]["meta"] = {"rows": rows_b, "chunk_size": chunk_b, "base_mb": round(base_b_mb, 1)}

        b1 = repo_b.create_branch("b1", source="main")
        results["B"]["B1_meta_update_all_chunks"] = _time_op(
            repo_b, dir_b, lambda: b1.update({"label": 0}, where=col("quality_score") < 0.1, strategy=strat)
        )
        print(f"  B1 meta update (all chunks):   {results['B']['B1_meta_update_all_chunks']}", flush=True)

        b2 = repo_b.create_branch("b2", source="main")
        results["B"]["B2_point_update_1row"] = _time_op(
            repo_b, dir_b, lambda: b2.update({42: {"label": 999}}, strategy=strat)
        )
        print(f"  B2 point update (1 row):       {results['B']['B2_point_update_1row']}", flush=True)

        del_b_ids = list(range(0, min(rows_b, chunk_b * 5), max(1, (chunk_b * 5) // 500)))[:500]
        b3 = repo_b.create_branch("b3", source="main")
        results["B"]["B3_delete_500_keys"] = _time_op(
            repo_b, dir_b, lambda: b3.delete(where=col("index").isin(del_b_ids), strategy=del_strat)
        )
        print(f"  B3 delete 500 keys:            {results['B']['B3_delete_500_keys']}", flush=True)

        if args.json_out:
            Path(args.json_out).write_text(json.dumps(results, indent=2))
        return results
    finally:
        if not args.keep_data and not args.work_dir:
            shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    """Parse CLI arguments and run LDV2 CRUD benchmarks."""
    parser = argparse.ArgumentParser(description="Benchmark LDV2 CRUD engine (Rust overlays + DVs + compact)")
    parser.add_argument("--scale", choices=["local", "large"], default="local")
    parser.add_argument("--strategy", choices=["auto", "rewrite"], default="auto")
    parser.add_argument("--rows-a", type=int, default=None)
    parser.add_argument("--chunk-a", type=int, default=None)
    parser.add_argument("--rows-b", type=int, default=None)
    parser.add_argument("--chunk-b", type=int, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--keep-data", action="store_true")
    args = parser.parse_args()
    res = run_benchmarks(args)
    print("\nJSON_RESULTS:", json.dumps(res))


if __name__ == "__main__":
    main()
