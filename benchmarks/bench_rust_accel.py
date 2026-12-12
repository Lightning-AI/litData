#!/usr/bin/env python3
# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reproducible A/B Benchmark Suite for `litdata-rs` (`LITDATA_USE_RUST=0` vs `1`).

Runs all 4 ROI workloads in isolated subprocesses across Python 3.13 (GIL) and Python 3.14t (`PYTHON_GIL=0`):
  - Bench 1: TokensLoader (`text_4096`, 64 MiB chunks) + PinnedBatchRing + H200 CUDA H2D (`MTok/s`, `GiB/s`)
  - Bench 2: PyTreeLoader (`LDFZ01` framed-zstd + PinnedBatchRing + H200 H2D & `vlm_mammoth`) (`samples/s`, `GiB/s`)
  - Bench 3: SequencePacker (`wrap` & `best_fit`) + `feistel_permute` (`MTok/s`, `M indices/s`)
  - Bench 4: Parallel Tar / small-file -> `.bin` chunk ingestion (classic & `LDFZ01` zstd) (`files/s`, `MB/s`)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_DATA_DIR = Path(os.environ.get("LITDATA_BENCH_DATA", "/tmp/bench_data"))  # noqa: S108
FRAMED_BENCH_DIR = Path(os.environ.get("LITDATA_BENCH_FRAMED", "/tmp/bench_data_rust_framed_64m"))  # noqa: S108
INGEST_FIXTURE_DIR = Path(os.environ.get("LITDATA_BENCH_INGEST", "/tmp/bench_data_rust_ingest_src"))  # noqa: S108


def _ensure_framed_zstd_dataset(out_dir: Path, num_chunks: int = 8, items_per_chunk: int = 2048) -> Path:
    """Create a realistic ~64 MiB/chunk (uncompressed) LDFZ01 batch-framed zstd PyTree dataset."""
    if (out_dir / "index.json").exists():
        return out_dir
    import numpy as np
    import torch

    from litdata.streaming.writer import BinaryWriter

    out_dir.mkdir(parents=True, exist_ok=True)
    # Each sample: (64, 128) float32 = 32 KiB + int64 + float64 -> 2048 items ~= 64 MiB uncompressed/chunk.
    rng = np.random.default_rng(42)
    base_patterns = [torch.from_numpy(rng.integers(0, 64, size=(64, 128)).astype(np.float32) * 0.25) for _ in range(32)]
    writer = BinaryWriter(
        str(out_dir),
        chunk_size=items_per_chunk,
        compression="zstd:3",
        compression_level="batch",
        compression_batch_size=128,
    )
    total = num_chunks * items_per_chunk
    for i in range(total):
        writer[i] = {
            "features": base_patterns[i & 31],
            "label": i % 1000,
            "score": float(i % 100) * 0.01,
        }
    writer.done()
    return out_dir


def _ensure_ingest_fixtures(
    base_dir: Path, num_files: int = 8000, payload_bytes: int = 16384
) -> tuple[Path, list[Path]]:
    """Create a directory of small files and 4 .tar archives (~131 MB total) for ingestion benchmarking."""
    files_dir = base_dir / "small_files"
    tar_dir = base_dir / "tars"
    marker = base_dir / ".ready"
    if marker.exists():
        tar_paths = sorted(tar_dir.glob("shard_*.tar"))
        return files_dir, tar_paths

    if base_dir.exists():
        shutil.rmtree(base_dir)
    files_dir.mkdir(parents=True, exist_ok=True)
    tar_dir.mkdir(parents=True, exist_ok=True)

    # Moderately compressible synthetic binary blobs (realistic mix of structured text + binary)
    block = (b"lightning-litdata-rust-ingest-benchmark-payload-" * 64)[:payload_bytes]
    n_tars = 4
    per_tar = num_files // n_tars
    tar_paths: list[Path] = []
    for t_idx in range(n_tars):
        tp = tar_dir / f"shard_{t_idx:02d}.tar"
        tar_paths.append(tp)
        with tarfile.open(tp, "w") as tf:
            for j in range(per_tar):
                idx = t_idx * per_tar + j
                name = f"sample_{idx:06d}.bin"
                data = f"hdr-{idx:06d}-".encode() + block[11:]
                (files_dir / name).write_bytes(data)
                ti = tarfile.TarInfo(name=name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    marker.write_text("ok")
    return files_dir, tar_paths


def bench_tokens(
    *,
    dataset_dir: Path,
    batch_size: int = 256,
    num_workers: int = 8,
    pinned_ring_size: int = 8,
    duration_s: float = 6.0,
    warmup_batches: int = 8,
    shuffle: bool = True,
) -> dict[str, Any]:
    """Measure TokensLoader + PinnedBatchRing + CUDA H2D throughput."""
    import torch

    from litdata._rust import rust_available
    from litdata.streaming import StreamingDataLoader, StreamingDataset, TokensLoader

    has_cuda = torch.cuda.is_available()
    device = "cuda:0" if has_cuda else None
    if has_cuda:
        torch.cuda.set_device(0)

    ds = StreamingDataset(
        str(dataset_dir),
        item_loader=TokensLoader(block_size=4096),
        shuffle=shuffle,
        seed=42,
        drop_last=True,
    )
    dl = StreamingDataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        backend="thread",
        pinned_ring_size=pinned_ring_size,
        prefetch_device=device,
        device_prefetch_depth=4 if has_cuda else 0,
        drop_last=True,
    )

    seen_batches = 0
    measured_tokens = 0
    measured_bytes = 0
    measured_batches = 0
    t_start = 0.0

    for batch in dl:
        if has_cuda:
            # Touch GPU tensor asynchronously to ensure H2D completion on stream
            _ = batch.shape
        seen_batches += 1
        if seen_batches == warmup_batches:
            if has_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            continue
        if seen_batches > warmup_batches:
            measured_batches += 1
            measured_tokens += int(batch.numel())
            measured_bytes += int(batch.numel() * batch.element_size())
            if time.perf_counter() - t_start >= duration_s:
                break

    if has_cuda:
        torch.cuda.synchronize()
    elapsed = max(1e-9, time.perf_counter() - t_start)
    return {
        "rust": rust_available(),
        "batches": measured_batches,
        "elapsed_s": round(elapsed, 3),
        "mtok_s": round(measured_tokens / elapsed / 1e6, 2),
        "gib_s": round(measured_bytes / elapsed / (1024**3), 2),
    }


def bench_pytree_framed_zstd(
    *,
    dataset_dir: Path,
    batch_size: int = 128,
    num_workers: int = 8,
    pinned_ring_size: int = 8,
    duration_s: float = 6.0,
    warmup_batches: int = 4,
) -> dict[str, Any]:
    """Measure PyTreeLoader LDFZ01 batch-framed zstd + PinnedBatchRing + CUDA H2D throughput."""
    import torch

    from litdata._rust import rust_available
    from litdata.streaming import StreamingDataLoader, StreamingDataset

    has_cuda = torch.cuda.is_available()
    device = "cuda:0" if has_cuda else None
    if has_cuda:
        torch.cuda.set_device(0)

    ds = StreamingDataset(str(dataset_dir), shuffle=True, seed=7, drop_last=True)
    dl = StreamingDataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        backend="thread",
        pinned_ring_size=pinned_ring_size,
        prefetch_device=device,
        device_prefetch_depth=4 if has_cuda else 0,
        drop_last=True,
    )

    seen = 0
    samples = 0
    total_bytes = 0
    t_start = 0.0

    while True:
        for batch in dl:
            seen += 1
            if seen == warmup_batches:
                if has_cuda:
                    torch.cuda.synchronize()
                t_start = time.perf_counter()
                continue
            if seen > warmup_batches:
                feat = batch["features"]
                samples += int(feat.shape[0])
                total_bytes += int(
                    feat.numel() * feat.element_size()
                    + batch["label"].numel() * batch["label"].element_size()
                    + batch["score"].numel() * batch["score"].element_size()
                )
                if time.perf_counter() - t_start >= duration_s:
                    break
        if seen > warmup_batches and time.perf_counter() - t_start >= duration_s:
            break

    if has_cuda:
        torch.cuda.synchronize()
    elapsed = max(1e-9, time.perf_counter() - t_start)
    return {
        "rust": rust_available(),
        "samples": samples,
        "elapsed_s": round(elapsed, 3),
        "samples_s": round(samples / elapsed, 1),
        "gib_s": round(total_bytes / elapsed / (1024**3), 2),
    }


def bench_pytree_vlm(
    *,
    dataset_dir: Path,
    batch_size: int = 64,
    num_workers: int = 8,
    duration_s: float = 5.0,
    warmup_batches: int = 4,
) -> dict[str, Any]:
    """Measure PyTreeLoader real VLM (`vlm_mammoth`) batch throughput."""
    from litdata._rust import rust_available
    from litdata.streaming import StreamingDataLoader, StreamingDataset

    ds = StreamingDataset(str(dataset_dir), shuffle=False)
    dl = StreamingDataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        backend="thread",
        collate_fn=lambda x: x,
    )

    seen = 0
    samples = 0
    total_bytes = 0
    t_start = 0.0
    for batch in dl:
        seen += 1
        if seen == warmup_batches:
            t_start = time.perf_counter()
            continue
        if seen > warmup_batches:
            samples += len(batch)
            for item in batch:
                txt = item.get("text", "")
                total_bytes += len(txt) if isinstance(txt, (bytes, str)) else 0
                imgs = item.get("images")
                if isinstance(imgs, list):
                    for im in imgs:
                        total_bytes += len(im) if isinstance(im, (bytes, bytearray, str)) else 0
            if time.perf_counter() - t_start >= duration_s:
                break

    elapsed = max(1e-9, time.perf_counter() - t_start)
    return {
        "rust": rust_available(),
        "samples": samples,
        "elapsed_s": round(elapsed, 3),
        "samples_s": round(samples / elapsed, 1),
        "gib_s": round(total_bytes / elapsed / (1024**3), 2),
    }


def bench_packer_and_feistel() -> dict[str, Any]:
    """Measure SequencePacker (`wrap` & `best_fit`) and Feistel permutation throughput."""
    import numpy as np

    from litdata._rust import rust_available
    from litdata.pipeline.packing import SequencePacker
    from litdata.streaming.elastic import feistel_permute_batch, feistel_permute_range

    rng = np.random.default_rng(2026)
    num_docs = 30_000
    lengths = rng.integers(128, 1536, size=num_docs, dtype=np.int64)
    total_tokens = int(lengths.sum())
    offsets = np.zeros(num_docs + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tokens_concat = rng.integers(1, 50_000, size=total_tokens, dtype=np.int64)
    source_ids = rng.integers(0, 4, size=num_docs, dtype=np.int64)

    out: dict[str, Any] = {"rust": rust_available(), "total_tokens": total_tokens}

    for strategy in ("wrap", "best_fit"):
        packer = SequencePacker(
            max_seq_len=4096,
            strategy=strategy,
            homogeneity="none",
            num_bins=16,
            drop_remainder=False,
            truncate_long=True,
        )
        t0 = time.perf_counter()
        res = packer.push_batch((tokens_concat, offsets), source_ids=source_ids, return_contiguous=True)
        _ = packer.flush()
        elapsed = max(1e-9, time.perf_counter() - t0)
        assert isinstance(res, dict)
        out[f"packer_{strategy}_mtok_s"] = round(total_tokens / elapsed / 1e6, 2)
        out[f"packer_{strategy}_s"] = round(elapsed, 4)

    # Feistel benchmark (500K indices for fair Py vs Rust timing)
    n_perm = 500_000
    idx_arr = np.arange(n_perm, dtype=np.int64)
    t0 = time.perf_counter()
    _ = feistel_permute_batch(idx_arr, n_perm + 137, 42)
    t_batch = max(1e-9, time.perf_counter() - t0)

    t0 = time.perf_counter()
    _ = feistel_permute_range(0, n_perm, n_perm + 137, 42)
    t_range = max(1e-9, time.perf_counter() - t0)

    out["feistel_batch_m_s"] = round(n_perm / t_batch / 1e6, 2)
    out["feistel_range_m_s"] = round(n_perm / t_range / 1e6, 2)
    return out


def bench_ingest() -> dict[str, Any]:
    """Measure parallel tar and small-file chunk ingestion throughput."""
    from litdata._rust import rust_available
    from litdata.streaming.rust_ingest import ingest_files_to_chunks, ingest_tar_to_chunks

    files_dir, tar_paths = _ensure_ingest_fixtures(INGEST_FIXTURE_DIR)
    file_paths = sorted(files_dir.glob("sample_*.bin"))
    total_files = len(file_paths)
    total_mb = sum(p.stat().st_size for p in file_paths) / (1024 * 1024)

    results: dict[str, Any] = {
        "rust": rust_available(),
        "num_files": total_files,
        "total_mb": round(total_mb, 1),
    }

    for kind, comp in (("classic", None), ("framed_zstd", "zstd:3")):
        with tempfile.TemporaryDirectory(prefix=f"litdata_ingest_tar_{kind}_") as td:
            t0 = time.perf_counter()
            ingest_tar_to_chunks(tar_paths, td, chunk_bytes=64 * 1024 * 1024, compression=comp)
            dt = max(1e-9, time.perf_counter() - t0)
            results[f"tar_{kind}_files_s"] = round(total_files / dt, 1)
            results[f"tar_{kind}_mb_s"] = round(total_mb / dt, 1)

        with tempfile.TemporaryDirectory(prefix=f"litdata_ingest_files_{kind}_") as td:
            t0 = time.perf_counter()
            ingest_files_to_chunks(file_paths, td, chunk_bytes=64 * 1024 * 1024, compression=comp)
            dt = max(1e-9, time.perf_counter() - t0)
            results[f"files_{kind}_files_s"] = round(total_files / dt, 1)
            results[f"files_{kind}_mb_s"] = round(total_mb / dt, 1)

    return results


def _run_worker(args: argparse.Namespace) -> None:
    if args.bench == "tokens":
        res = bench_tokens(dataset_dir=Path(args.dataset_dir), shuffle=not args.no_shuffle)
    elif args.bench == "pytree_framed":
        _ensure_framed_zstd_dataset(FRAMED_BENCH_DIR)
        res = bench_pytree_framed_zstd(dataset_dir=FRAMED_BENCH_DIR)
    elif args.bench == "pytree_vlm":
        res = bench_pytree_vlm(dataset_dir=Path(args.dataset_dir))
    elif args.bench == "packer_feistel":
        res = bench_packer_and_feistel()
    elif args.bench == "ingest":
        res = bench_ingest()
    else:
        raise ValueError(f"Unknown bench: {args.bench}")
    print("BENCH_JSON:" + json.dumps(res), flush=True)


def _spawn_case(python_bin: str, bench: str, use_rust: str, extra_args: list[str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    env["LITDATA_USE_RUST"] = use_rust
    if "314t" in python_bin:
        env["PYTHON_GIL"] = "0"
    cmd = [python_bin, __file__, "--worker", "--bench", bench, *(extra_args or [])]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)  # noqa: S603
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:") :])
    raise RuntimeError(f"Missing BENCH_JSON output:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def main() -> None:
    """Run all configured A/B benchmark workloads."""
    parser = argparse.ArgumentParser(description="A/B benchmark suite for litdata-rs")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--bench", type=str, default="all")
    parser.add_argument("--dataset-dir", type=str, default=str(BENCH_DATA_DIR / "text_4096"))
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument(
        "--pythons",
        nargs="+",
        default=[
            "/teamspace/studios/this_studio/.venv-py313/bin/python",
            "/teamspace/studios/this_studio/.venv-py314t/bin/python",
        ],
    )
    args = parser.parse_args()

    if args.worker:
        _run_worker(args)
        return

    # Pre-generate synthetic fixtures once outside timed subprocesses.
    print("Preparing benchmark fixtures...", flush=True)
    _ensure_framed_zstd_dataset(FRAMED_BENCH_DIR)
    _ensure_ingest_fixtures(INGEST_FIXTURE_DIR)

    all_results: dict[str, Any] = {}
    for py_bin in args.pythons:
        label = "py314t" if "314t" in py_bin else "py313"
        print(f"\n================ {label} ({py_bin}) ================", flush=True)
        py_res: dict[str, Any] = {}
        cases: list[tuple[str, str, list[str]]] = [
            ("bench1_tokens_shuffled", "tokens", ["--dataset-dir", str(BENCH_DATA_DIR / "text_4096")]),
            ("bench1_tokens_seq", "tokens", ["--dataset-dir", str(BENCH_DATA_DIR / "text_4096"), "--no-shuffle"]),
            ("bench2a_pytree_framed_zstd_gpu", "pytree_framed", []),
            ("bench2b_pytree_vlm", "pytree_vlm", ["--dataset-dir", str(BENCH_DATA_DIR / "vlm_mammoth")]),
            ("bench3_packer_feistel", "packer_feistel", []),
            ("bench4_ingest", "ingest", []),
        ]
        for name, bench_id, extra in cases:
            if args.bench != "all" and args.bench != bench_id and args.bench != name:
                continue
            r0 = _spawn_case(py_bin, bench_id, "0", extra)
            r1 = _spawn_case(py_bin, bench_id, "1", extra)
            py_res[name] = {"python": r0, "rust": r1}
            print(f"  [{name}]\n    PY: {r0}\n    RS: {r1}", flush=True)
        all_results[label] = py_res

    print("\nFINAL_SUMMARY_JSON:" + json.dumps(all_results, indent=2), flush=True)


if __name__ == "__main__":
    main()
