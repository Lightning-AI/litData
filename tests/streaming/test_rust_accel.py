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

"""Parity, fallback, checkpointing, ingestion, and corruption-safety tests for `litdata-rs`."""

from __future__ import annotations

import gzip
import importlib
import io
import os
import struct
import sys
import tarfile
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch

from litdata._rust import get_rust_module, rust_available, rust_info
from litdata.pipeline.packing import PackOp, SequencePacker
from litdata.pipeline.types import FlushSentinel, PipelineRecord
from litdata.streaming import StreamingDataLoader, StreamingDataset, TokensLoader
from litdata.streaming.elastic import (
    feistel_permute,
    feistel_permute_batch,
    feistel_permute_inverse,
    feistel_permute_range,
)
from litdata.streaming.item_loader import PyTreeLoader
from litdata.streaming.rust_ingest import ingest_files_to_chunks, ingest_tar_to_chunks
from litdata.streaming.writer import BinaryWriter


def _require_rust() -> Any:
    prev = os.environ.get("LITDATA_USE_RUST")
    os.environ["LITDATA_USE_RUST"] = "auto"
    try:
        mod = get_rust_module()
    finally:
        if prev is None:
            os.environ.pop("LITDATA_USE_RUST", None)
        else:
            os.environ["LITDATA_USE_RUST"] = prev
    if mod is None:
        pytest.skip("_litdata_rs extension is not installed")
    return mod


def _assert_nested_equal(a: Any, b: Any) -> None:
    assert type(a) is type(b), f"type mismatch: {type(a)} vs {type(b)}"
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert torch.equal(a.cpu(), b.cpu())
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            _assert_nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_nested_equal(x, y)
    elif isinstance(a, float):
        assert a == b or (np.isnan(a) and np.isnan(b))
    else:
        assert a == b


def _collect_loader(loader: StreamingDataLoader) -> list[Any]:
    out = []
    for batch in loader:
        if isinstance(batch, torch.Tensor):
            out.append(batch.cpu().clone())
        elif isinstance(batch, dict):
            out.append({k: v.cpu().clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
        elif isinstance(batch, (list, tuple)):
            out.append([v.cpu().clone() if isinstance(v, torch.Tensor) else v for v in batch])
        else:
            out.append(batch)
    return out


# ============================================================================
# 1. Env var toggle & fallback semantics
# ============================================================================


def test_rust_env_var_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_rust()

    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    assert not rust_available()
    assert get_rust_module() is None
    assert rust_info()["available"] is False
    assert rust_info()["mode"] == "off"

    monkeypatch.setenv("LITDATA_USE_RUST", "false")
    assert not rust_available()

    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    assert rust_available()
    mod = get_rust_module()
    assert mod is not None
    info = rust_info()
    assert info["available"] is True
    assert info["mode"] == "require"
    assert info["rayon_num_threads"] >= 1

    monkeypatch.setenv("LITDATA_USE_RUST", "auto")
    assert rust_available()

    monkeypatch.setenv("LITDATA_USE_RUST", "invalid_value")
    with pytest.raises(ValueError, match="LITDATA_USE_RUST"):
        rust_available()


# ============================================================================
# 2. TokensLoader parity (CPU, PinnedBatchRing, CUDA prefetch, partial last)
# ============================================================================


@pytest.mark.parametrize("use_tensor_ser", [False, True])
@pytest.mark.parametrize("pinned_ring_size", [0, 4])
@pytest.mark.parametrize("drop_last", [False, True])
def test_tokens_loader_rust_vs_python_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_tensor_ser: bool,
    pinned_ring_size: int,
    drop_last: bool,
) -> None:
    _require_rust()
    block_size = 64
    num_items = 75  # non-multiple of batch_size=8 across multiple chunks
    writer = BinaryWriter(str(tmp_path), chunk_size=30, item_loader=TokensLoader(block_size=block_size))
    rng = np.random.default_rng(42)
    for i in range(num_items):
        toks = rng.integers(0, 50_000, size=(block_size,), dtype=np.int32)
        writer[i] = torch.from_numpy(toks) if use_tensor_ser else toks.astype(np.uint32)
    writer.done()

    def _run(mode: str, device: str | None = None) -> list[Any]:
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        ds = StreamingDataset(
            str(tmp_path),
            item_loader=TokensLoader(block_size=block_size),
            shuffle=True,
            seed=123,
            drop_last=drop_last,
        )
        dl = StreamingDataLoader(
            ds,
            batch_size=8,
            num_workers=2 if pinned_ring_size else 0,
            backend="thread" if pinned_ring_size else "process",
            pinned_ring_size=pinned_ring_size,
            prefetch_device=device,
            drop_last=drop_last,
        )
        return _collect_loader(dl)

    py_batches = _run("0")
    rs_batches = _run("1")
    assert len(py_batches) > 0
    _assert_nested_equal(py_batches, rs_batches)

    if pinned_ring_size > 0 and torch.cuda.is_available():
        cuda_batches = _run("1", device="cuda:0")
        _assert_nested_equal(py_batches, cuda_batches)


# ============================================================================
# 3. PyTreeLoader parity (all 9 serializers + LDFZ01 + sample zstd + ring + CUDA)
# ============================================================================


@pytest.mark.parametrize(
    ("compression", "compression_level"),
    [
        (None, "chunk"),
        ("zstd:3", "batch"),
        ("zstd:3", "sample"),
    ],
)
@pytest.mark.parametrize("pinned_ring_size", [0, 4])
def test_pytree_fixed_numeric_and_zstd_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compression: str | None,
    compression_level: str,
    pinned_ring_size: int,
) -> None:
    _require_rust()
    rng = np.random.default_rng(7)
    writer = BinaryWriter(
        str(tmp_path),
        chunk_size=20,
        compression=compression,
        compression_level=compression_level,
        compression_batch_size=6,
    )
    for i in range(45):  # spans 3 chunks + partial last batch for batch_size=8
        writer[i] = {
            "t2d": torch.from_numpy(rng.standard_normal((4, 3)).astype(np.float32)),
            "f16_1d": torch.tensor([i, i + 1, i + 2], dtype=torch.float16),
            "np_arr": rng.integers(-100, 100, size=(2, 5), dtype=np.int16),
            "u32": np.array([i, i * 2, i * 3, i * 4], dtype=np.uint32),
            "ival": i - 20,
            "fval": float(i) * 0.25 + 0.125,
            "bval": bool(i % 2 == 0),
        }
    writer.done()

    def _run(mode: str, device: str | None = None) -> list[Any]:
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        ds = StreamingDataset(str(tmp_path), shuffle=True, seed=99)
        dl = StreamingDataLoader(
            ds,
            batch_size=8,
            num_workers=2 if pinned_ring_size else 0,
            backend="thread" if pinned_ring_size else "process",
            pinned_ring_size=pinned_ring_size,
            prefetch_device=device,
        )
        return _collect_loader(dl)

    py_batches = _run("0")
    rs_batches = _run("1")
    assert len(py_batches) == 6  # 45 / 8 -> 5 full + 1 partial (5 items)
    _assert_nested_equal(py_batches, rs_batches)

    if pinned_ring_size > 0 and torch.cuda.is_available():
        cuda_batches = _run("1", device="cuda:0")
        _assert_nested_equal(py_batches, cuda_batches)


@pytest.mark.parametrize(
    ("compression", "compression_level"),
    [
        (None, "chunk"),
        ("zstd:3", "batch"),
        ("zstd:3", "sample"),
    ],
)
def test_pytree_mixed_bytes_strings_json_and_variable_shapes_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compression: str | None,
    compression_level: str,
) -> None:
    _require_rust()
    writer = BinaryWriter(
        str(tmp_path),
        chunk_size=15,
        compression=compression,
        compression_level=compression_level,
        compression_batch_size=5,
    )
    for i in range(33):
        writer[i] = {
            "raw_bytes": f"bytes-payload-{i}".encode(),
            "text": f"hello-unicode-日本語-{i}" if i % 3 else "",
            "meta": {"idx": i, "tags": [f"t{i}", i % 5]},
            "var_tensor": torch.arange(i % 7, dtype=torch.int64),  # includes 0-length empty tensor!
            "var_np": np.arange((i % 5) + 1, dtype=np.float32),
            "ival": i,
            "fval": i / 4.0,
            "bval": bool(i % 3 == 0),
        }
    writer.done()

    def _run(mode: str) -> list[Any]:
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        ds = StreamingDataset(str(tmp_path), shuffle=False)
        dl = StreamingDataLoader(ds, batch_size=6, num_workers=0, collate_fn=lambda x: x)
        return list(dl)

    py_batches = _run("0")
    rs_batches = _run("1")
    assert len(py_batches) == 6
    _assert_nested_equal(py_batches, rs_batches)
    # Verify BytesSerializer produces owned `bytes`, never `memoryview`.
    for batch in rs_batches:
        for sample in batch:
            assert type(sample["raw_bytes"]) is bytes


# ============================================================================
# 4. Corruption & bounds safety (clean Python exceptions, never panic/segfault)
# ============================================================================


def test_corrupt_chunks_raise_clean_exceptions(tmp_path: Path) -> None:
    rs = _require_rust()

    # Truncated classic chunk
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(b"\x01\x00\x00")
    with pytest.raises(RuntimeError):
        rs.read_pytree_items(str(trunc), [0], ["int"])

    # Non-monotonic offsets
    bad_mono = tmp_path / "bad_mono.bin"
    bad_mono.write_bytes(struct.pack("<4I", 2, 16, 12, 20) + b"\x00" * 16)
    with pytest.raises(RuntimeError, match="non-monotonic"):
        rs.read_pytree_items(str(bad_mono), [0], ["int"])

    # Out-of-bounds offset
    bad_oob = tmp_path / "bad_oob.bin"
    bad_oob.write_bytes(struct.pack("<3I", 1, 12, 99999) + b"\x00" * 8)
    with pytest.raises(RuntimeError, match="exceeds file size"):
        rs.read_pytree_items(str(bad_oob), [0], ["int"])

    # Missing LDFZ01 magic when expect_framed=True
    plain = tmp_path / "plain.bin"
    plain.write_bytes(struct.pack("<3I", 1, 12, 20) + struct.pack("<I", 4) + b"abcd")
    with pytest.raises(RuntimeError, match="LDFZ01"):
        rs.read_pytree_items(str(plain), [0], ["bytes"], expect_framed=True)

    # Corrupt LDFZ01 zstd frame payload
    out_dir = tmp_path / "framed_corrupt"
    out_dir.mkdir()
    src_file = tmp_path / "f0.bin"
    src_file.write_bytes(b"hello world repeated " * 50)
    res = rs.write_chunks_from_files([str(src_file)], str(out_dir), compression="zstd:3", compression_batch_size=4)
    chunk_p = out_dir / res["chunks"][0]["filename"]
    raw = bytearray(chunk_p.read_bytes())
    raw[-3] ^= 0xFF
    raw[-2] ^= 0xAA
    chunk_p.write_bytes(raw)
    rs.evict_chunk(str(chunk_p))
    with pytest.raises(RuntimeError):
        rs.read_pytree_items(str(chunk_p), [0], ["bytes", "str"], expect_framed=True)

    # Read-only destination buffer rejected cleanly
    ro = np.zeros((4, 8), dtype=np.int32)
    ro.setflags(write=False)
    tok_chunk = tmp_path / "toks.bin"
    tok_chunk.write_bytes(b"\x00" * 256)
    with pytest.raises((BufferError, ValueError, TypeError)):
        rs.read_tokens_batch_into(str(tok_chunk), 16, 32, [0], ro, 0)


# ============================================================================
# 5. SequencePacker & PackOp parity + Python <-> Rust checkpoint round-trip
# ============================================================================


@pytest.mark.parametrize("strategy", ["wrap", "first_fit", "best_fit"])
@pytest.mark.parametrize("homogeneity", ["none", "full"])
@pytest.mark.parametrize("drop_remainder", [False, True])
@pytest.mark.parametrize("eos_token_id", [None, 2])
def test_sequence_packer_rust_vs_python_parity_and_checkpoint_interop(
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    homogeneity: str,
    drop_remainder: bool,
    eos_token_id: int | None,
) -> None:
    _require_rust()
    rng = np.random.default_rng(1234)
    docs = [rng.integers(10, 5000, size=int(rng.integers(1, 20)), dtype=np.int64) for _ in range(80)]
    source_ids = [int(rng.integers(0, 3)) for _ in range(80)]
    kwargs: dict[str, Any] = {
        "max_seq_len": 16,
        "strategy": strategy,
        "homogeneity": homogeneity,
        "eos_token_id": eos_token_id,
        "pad_token_id": 0,
        "num_bins": 6,
        "drop_remainder": drop_remainder,
        "truncate_long": True,
    }

    # Pure Python full run
    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    py_packer = SequencePacker(**kwargs)
    py_out: list[dict[str, Any]] = []
    for d, sid in zip(docs, source_ids):
        py_out.extend(py_packer.push(d, source_id=sid))
    py_out.extend(py_packer.flush(is_lane_end=True))

    # Rust single push full run
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    rs_packer = SequencePacker(**kwargs)
    rs_out: list[dict[str, Any]] = []
    for d, sid in zip(docs, source_ids):
        rs_out.extend(rs_packer.push(d, source_id=sid))
    rs_out.extend(rs_packer.flush(is_lane_end=True))
    _assert_nested_equal(py_out, rs_out)

    # Rust push_batch full run (pre-concatenated zero-copy)
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    for i, d in enumerate(docs):
        offsets[i + 1] = offsets[i] + len(d)
    concat = np.concatenate(docs)
    rs_batch_packer = SequencePacker(**kwargs)
    rs_batch_out = rs_batch_packer.push_batch((concat, offsets), source_ids=source_ids)
    assert isinstance(rs_batch_out, list)
    rs_batch_out.extend(rs_batch_packer.flush(is_lane_end=True))
    _assert_nested_equal(py_out, rs_batch_out)

    # Cross-backend checkpoint round-trip: Python first half -> Rust second half
    split = 37
    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    p1 = SequencePacker(**kwargs)
    mixed_out: list[dict[str, Any]] = []
    for d, sid in zip(docs[:split], source_ids[:split]):
        mixed_out.extend(p1.push(d, source_id=sid))
    state_from_py = p1.to_state()

    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    p2 = SequencePacker(**kwargs)
    p2.from_state(state_from_py)
    for d, sid in zip(docs[split:], source_ids[split:]):
        mixed_out.extend(p2.push(d, source_id=sid))
    mixed_out.extend(p2.flush(is_lane_end=True))
    _assert_nested_equal(py_out, mixed_out)

    # Reverse checkpoint round-trip: Rust first half -> Python second half
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    r1 = SequencePacker(**kwargs)
    rev_out: list[dict[str, Any]] = []
    for d, sid in zip(docs[:split], source_ids[:split]):
        rev_out.extend(r1.push(d, source_id=sid))
    state_from_rs = r1.to_state()

    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    r2 = SequencePacker(**kwargs)
    r2.from_state(state_from_rs)
    for d, sid in zip(docs[split:], source_ids[split:]):
        rev_out.extend(r2.push(d, source_id=sid))
    rev_out.extend(r2.flush(is_lane_end=True))
    _assert_nested_equal(py_out, rev_out)


@pytest.mark.parametrize("strategy", ["wrap", "first_fit", "best_fit"])
@pytest.mark.parametrize("homogeneity", ["none", "full"])
def test_pack_op_rust_vs_python_and_checkpoint_interop(
    monkeypatch: pytest.MonkeyPatch,
    strategy: Literal["wrap", "first_fit", "best_fit"],
    homogeneity: Literal["none", "full"],
) -> None:
    _require_rust()
    rng = np.random.default_rng(55)
    records = [
        PipelineRecord(
            payload={"input_ids": rng.integers(1, 900, size=int(rng.integers(2, 18)), dtype=np.int64)},
            lane_id=i % 2,
            seq_id=i,
            source_id=i % 3,
            source_name=f"src_{i % 3}",
            chunk_id=i // 10,
            item_id=i,
        )
        for i in range(60)
    ]

    def _run_pack_op(mode: str) -> list[tuple[Any, ...]]:
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        op = PackOp(
            seq_len=16,
            strategy=strategy,
            flat=True,
            pad_token_id=0,
            num_bins=5,
            drop_remainder=True,
            truncate_long=True,
            homogeneity=homogeneity,
        )
        out: list[PipelineRecord] = []
        for idx, rec in enumerate(records):
            out.extend(op.process(rec))
            if idx == 29:
                out.extend(op.on_flush(FlushSentinel(lane_id=0, chunk_round=1)))
                out.extend(op.on_flush(FlushSentinel(lane_id=1, chunk_round=1)))
        out.extend(op.on_lane_end(0))
        out.extend(op.on_lane_end(1))
        return [(r.lane_id, r.seq_id, r.source_id, r.component_weights, r.payload) for r in out]

    py_res = _run_pack_op("0")
    rs_res = _run_pack_op("1")
    _assert_nested_equal(py_res, rs_res)

    # Checkpoint in Python PackOp -> restore into Rust PackOp
    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    op_py = PackOp(seq_len=16, strategy=strategy, flat=True, num_bins=5, truncate_long=True, homogeneity=homogeneity)
    out_full: list[PipelineRecord] = []
    for rec in records:
        out_full.extend(op_py.process(rec))
    out_full.extend(op_py.on_lane_end(0))
    out_full.extend(op_py.on_lane_end(1))

    op_a = PackOp(seq_len=16, strategy=strategy, flat=True, num_bins=5, truncate_long=True, homogeneity=homogeneity)
    out_split: list[PipelineRecord] = []
    for rec in records[:25]:
        out_split.extend(op_a.process(rec))
    st0 = op_a.lane_state(0)
    st1 = op_a.lane_state(1)

    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    op_b = PackOp(seq_len=16, strategy=strategy, flat=True, num_bins=5, truncate_long=True, homogeneity=homogeneity)
    op_b.restore_lane_state(0, st0)
    op_b.restore_lane_state(1, st1)
    for rec in records[25:]:
        out_split.extend(op_b.process(rec))
    out_split.extend(op_b.on_lane_end(0))
    out_split.extend(op_b.on_lane_end(1))

    _assert_nested_equal(
        [(r.lane_id, r.seq_id, r.source_id, r.component_weights, r.payload) for r in out_full],
        [(r.lane_id, r.seq_id, r.source_id, r.component_weights, r.payload) for r in out_split],
    )


# ============================================================================
# 6. Feistel permutation exact parity (10,000+ indices, pow2 & non-pow2)
# ============================================================================


@pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 256, 1000, 4096, 10007, 16384])
def test_feistel_permute_rust_vs_python_exact_parity(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    _require_rust()
    seed = 20261210
    indices = np.arange(n, dtype=np.int64)

    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    py_batch = feistel_permute_batch(indices, n, seed)
    py_range = feistel_permute_range(0, n, n, seed)
    np.testing.assert_array_equal(py_batch, py_range)
    assert len(set(py_batch.tolist())) == n  # strict bijection

    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    rs_batch = feistel_permute_batch(indices, n, seed)
    rs_range = feistel_permute_range(0, n, n, seed)
    rs_prealloc = np.empty(n, dtype=np.int64)
    feistel_permute_batch(indices, n, seed, out=rs_prealloc)

    np.testing.assert_array_equal(py_batch, rs_batch)
    np.testing.assert_array_equal(py_batch, rs_range)
    np.testing.assert_array_equal(py_batch, rs_prealloc)

    # Exact inverse
    rs_inv = feistel_permute_batch(rs_batch, n, seed, inverse=True)
    np.testing.assert_array_equal(rs_inv, indices)

    # Scalar parity spot check
    for idx in [0, n // 2, n - 1]:
        monkeypatch.setenv("LITDATA_USE_RUST", "0")
        p_val = feistel_permute(idx, n, seed)
        monkeypatch.setenv("LITDATA_USE_RUST", "1")
        r_val = feistel_permute(idx, n, seed)
        assert p_val == r_val == int(rs_batch[idx])
        assert feistel_permute_inverse(r_val, n, seed) == idx


# ============================================================================
# 7. Parallel Tar & Small-File Rust Ingestion -> StreamingDataset readback
# ============================================================================


@pytest.mark.parametrize("tar_kind", ["plain", "gz", "zst"])
@pytest.mark.parametrize("compression", [None, "zstd:3"])
def test_tar_ingest_roundtrip_readable_by_streaming_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tar_kind: str,
    compression: str | None,
) -> None:
    rs = _require_rust()
    expected = [(f"dir/sample_{i:04d}.bin", f"data-{i:04d}-".encode() * ((i % 7) + 1)) for i in range(40)]

    plain_tar = tmp_path / "src.tar"
    with tarfile.open(plain_tar, "w") as tf:
        for name, payload in expected:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    if tar_kind == "plain":
        src_tar = plain_tar
    elif tar_kind == "gz":
        src_tar = tmp_path / "src.tar.gz"
        with gzip.open(src_tar, "wb") as gz:
            gz.write(plain_tar.read_bytes())
    else:
        src_tar = tmp_path / "src.tar.zst"
        zstd_mod = (
            importlib.import_module("compression.zstd") if sys.version_info >= (3, 14) else pytest.importorskip("zstd")
        )
        src_tar.write_bytes(zstd_mod.compress(plain_tar.read_bytes()))

    # Direct parallel tar reader parity
    direct_entries = rs.read_tar_entries_parallel([str(src_tar)])
    assert direct_entries == expected

    # Rust tar -> .bin chunks + index.json
    comp_tag = (compression or "raw").replace(":", "_")
    out_dir = tmp_path / f"chunks_{tar_kind}_{comp_tag}"
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    res = ingest_tar_to_chunks(
        [src_tar],
        out_dir,
        chunk_size=15,
        compression=compression,
        compression_batch_size=5,
        schema="key_bytes",
    )
    assert res["backend"] == "rust"
    assert sum(c["chunk_size"] for c in res["chunks"]) == len(expected)

    # Read back with StreamingDataset under BOTH LITDATA_USE_RUST=0 and LITDATA_USE_RUST=1!
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        ds = StreamingDataset(str(out_dir), shuffle=False)
        dl = StreamingDataLoader(ds, batch_size=7, num_workers=0, collate_fn=lambda x: x)
        got = [item for batch in dl for item in batch]
        assert len(got) == len(expected)
        for item, (ek, ev) in zip(got, expected):
            assert item["key"] == ek
            assert item["data"] == ev
            assert type(item["data"]) is bytes


@pytest.mark.parametrize("schema", ["key_bytes", "bytes"])
@pytest.mark.parametrize("compression", [None, "zstd:1"])
def test_small_files_ingest_rust_vs_python_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    schema: Literal["key_bytes", "bytes"],
    compression: str | None,
) -> None:
    _require_rust()
    src_dir = tmp_path / "files"
    src_dir.mkdir()
    paths = []
    keys = []
    expected = []
    for i in range(30):
        p = src_dir / f"item_{i:03d}.bin"
        payload = f"small-file-content-{i}-".encode() * 12
        p.write_bytes(payload)
        paths.append(p)
        keys.append(f"k/{i:03d}")
        expected.append((f"k/{i:03d}", payload))

    out_rs = tmp_path / "out_rs"
    out_py = tmp_path / "out_py"

    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    r_rs = ingest_files_to_chunks(
        paths, out_rs, keys=keys, chunk_size=12, compression=compression, compression_batch_size=4, schema=schema
    )
    assert r_rs["backend"] == "rust"

    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    r_py = ingest_files_to_chunks(
        paths, out_py, keys=keys, chunk_size=12, compression=compression, compression_batch_size=4, schema=schema
    )
    assert r_py["backend"] == "python"

    # Read back both datasets and confirm identical items!
    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    items_from_rs_chunks = list(StreamingDataset(str(out_rs), shuffle=False))
    items_from_py_chunks = list(StreamingDataset(str(out_py), shuffle=False))
    _assert_nested_equal(items_from_rs_chunks, items_from_py_chunks)
    if schema == "key_bytes":
        assert [(it["key"], it["data"]) for it in items_from_rs_chunks] == expected
    else:
        assert items_from_rs_chunks == [ev for _, ev in expected]


# ============================================================================
# 8. Hardening regression tests (soundness, safety, edge cases, integration)
# ============================================================================


def test_missing_rust_extension_import_error_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import litdata._rust as rust_mod

    orig_cached = rust_mod._CACHED_MOD
    orig_err = rust_mod._IMPORT_ERROR
    orig_import = importlib.import_module

    def _fail_import(name: str, package: str | None = None) -> Any:
        if name in ("litdata._litdata_rs", "_litdata_rs"):
            raise ImportError(f"simulated missing {name}")
        return orig_import(name, package)

    monkeypatch.setattr(rust_mod, "_CACHED_MOD", rust_mod._UNSET)
    monkeypatch.setattr(rust_mod, "_IMPORT_ERROR", None)
    monkeypatch.setattr(importlib, "import_module", _fail_import)
    try:
        monkeypatch.setenv("LITDATA_USE_RUST", "0")
        assert get_rust_module() is None
        assert not rust_available()

        monkeypatch.setenv("LITDATA_USE_RUST", "auto")
        assert get_rust_module() is None
        assert not rust_available()

        monkeypatch.setenv("LITDATA_USE_RUST", "1")
        with pytest.raises(ImportError, match="_litdata_rs"):
            get_rust_module()
    finally:
        rust_mod._CACHED_MOD = orig_cached
        rust_mod._IMPORT_ERROR = orig_err


def test_feistel_hardening_inplace_overlap_dtype_no_partial_mutation_and_large_n(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rs = _require_rust()
    seed = 987654321

    # In-place out=arr matches out-of-place under both Rust and Python (no aliasing UB!)
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        n = 513
        src = np.arange(n, dtype=np.int64)
        expected = feistel_permute_batch(src, n, seed)
        inplace = src.copy()
        ret = feistel_permute_batch(inplace, n, seed, out=inplace)
        assert ret is inplace
        np.testing.assert_array_equal(inplace, expected)
        # Inverse in-place restores original order
        feistel_permute_batch(inplace, n, seed, out=inplace, inverse=True)
        np.testing.assert_array_equal(inplace, src)

    # Partial overlapping slices (`buf[:-1]` -> `buf[1:]`) safely materialize without aliasing UB
    buf = np.arange(16, dtype=np.int64)
    expected_overlap = feistel_permute_batch(buf[:-1].copy(), 100, seed)
    rs.feistel_permute_batch(buf[:-1], 100, seed, out=buf[1:])
    np.testing.assert_array_equal(buf[1:], expected_overlap)

    # Non-int64 dtypes rejected directly by Rust buffer validation
    with pytest.raises(ValueError, match="int64"):
        rs.feistel_permute_batch(np.array([1.0, 2.0], dtype=np.float64), 10, seed)
    with pytest.raises(ValueError, match="int64"):
        rs.feistel_permute_batch(np.array([1, 2], dtype=">i8"), 10, seed)

    # No partial mutation of `out` when a later index is out of bounds (both Rust & Python)
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        out = np.full(4, -777, dtype=np.int64)
        with pytest.raises(ValueError, match="out of (bounds|range)"):
            feistel_permute_batch(np.array([0, 1, 2, 10], dtype=np.int64), 10, seed, out=out)
        np.testing.assert_array_equal(out, np.full(4, -777, dtype=np.int64))

        with pytest.raises(ValueError, match="out of (bounds|range)"):
            feistel_permute_batch(np.array([0, 1, -1, 2], dtype=np.int64), 10, seed, out=out)
        np.testing.assert_array_equal(out, np.full(4, -777, dtype=np.int64))

    # Edge cases: n == 0, index < 0, index >= n, huge n > 2**32 and n > 2**62
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        with pytest.raises(ValueError, match="n must be > 0"):
            feistel_permute(0, 0, seed)
        with pytest.raises(ValueError, match="out of bounds"):
            feistel_permute(-1, 10, seed)
        with pytest.raises(ValueError, match="out of bounds"):
            feistel_permute(10, 10, seed)
        with pytest.raises(ValueError, match="n must be > 0"):
            feistel_permute_batch(np.array([], dtype=np.int64), 0, seed)

        for big_n in ((1 << 35) + 12345, (1 << 62) + 777):
            for idx in (0, 1, 42, big_n // 2, big_n - 1):
                y = feistel_permute(idx, big_n, seed)
                assert 0 <= y < big_n
                assert feistel_permute_inverse(y, big_n, seed) == idx


def test_sequence_packer_hardening_edge_cases_dtypes_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rs = _require_rust()

    # Corrupt from_state with bin length >= max_seq_len rejected in BOTH Rust and Python
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        p = SequencePacker(max_seq_len=8, strategy="wrap")
        bad_eq = {"domains": {"__none__": [{"segments": [{"tokens": list(range(8)), "source_id": 0}], "length": 8}]}}
        bad_gt = {"domains": {"__none__": [{"segments": [{"tokens": list(range(10)), "source_id": 0}], "length": 10}]}}
        with pytest.raises(ValueError, match="restored open bin length"):
            p.from_state(bad_eq)
        with pytest.raises(ValueError, match="restored open bin length"):
            p.from_state(bad_gt)

    # Direct Rust binding rejects float / non-native-endian buffers instead of bit-reinterpreting
    rp = rs.RustSequencePacker(8, strategy="wrap")
    with pytest.raises(ValueError, match="integer buffer"):
        rp.push(np.array([1.5, 2.5, 3.5], dtype=np.float64))
    with pytest.raises(ValueError, match="integer buffer"):
        rp.push(np.array([1, 2, 3], dtype=">i8"))
    with pytest.raises(ValueError, match="int64"):
        rp.push_batch(np.array([1.0, 2.0], dtype=np.float64), np.array([0, 2], dtype=np.int64))

    # Empty docs, truncate_long=False (drops long docs), non-contiguous & torch.Tensor inputs
    raw_inputs: list[Any] = [
        np.array([], dtype=np.int64),
        np.arange(10, dtype=np.int32)[::2],  # non-contiguous int32 slice
        torch.tensor([100, 101, 102, 103, 104, 105, 106, 107, 108, 109], dtype=torch.int64),  # > seq_len=8
        torch.tensor([20, 21, 22], dtype=torch.int16),
        [],
        [30, 31, 32, 33, 34],
    ]
    if torch.cuda.is_available():
        raw_inputs.append(torch.tensor([40, 41, 42], dtype=torch.int64, device="cuda:0"))

    for packing_strategy in ("wrap", "first_fit", "best_fit"):
        for trunc in (False, True):
            results = {}
            for mode in ("0", "1"):
                monkeypatch.setenv("LITDATA_USE_RUST", mode)
                packer = SequencePacker(
                    max_seq_len=8,
                    strategy=packing_strategy,
                    eos_token_id=None,
                    pad_token_id=-1,
                    truncate_long=trunc,
                )
                out: list[dict[str, Any]] = []
                for doc in raw_inputs:
                    out.extend(packer.push(doc))
                out.extend(packer.flush(is_lane_end=True))
                results[mode] = out
            _assert_nested_equal(results["0"], results["1"])

    # Multi-threaded concurrent access to one shared RustSequencePacker (3.14t safety)
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    shared = rs.RustSequencePacker(16, strategy="wrap")
    errors: list[BaseException] = []
    emitted_counts = [0] * 4

    def _worker(tid: int) -> None:
        try:
            toks = np.arange(tid * 100, tid * 100 + 64, dtype=np.int64)
            offs = np.array([0, 10, 25, 44, 64], dtype=np.int64)
            for _ in range(25):
                res = shared.push_batch(toks, offs, lane_ids=np.full(4, tid, dtype=np.int64))
                emitted_counts[tid] += int(res["num_emitted"])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    assert all(c > 0 for c in emitted_counts)


def test_chunk_reader_hardening_no_partial_slot_mutation_rewrite_and_monkeypatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rs = _require_rust()

    # 1. `read_pytree_batch_into` MUST NOT partially mutate destination slot if a later item mismatches!
    ragged_dir = tmp_path / "ragged"
    w = BinaryWriter(str(ragged_dir), chunk_size=10)
    w[0] = {"x": torch.full((2, 3), 11.0, dtype=torch.float32)}
    w[1] = {"x": torch.full((4, 3), 22.0, dtype=torch.float32)}  # shape mismatch on row 1!
    w.done()
    w._merge_no_wait()
    chunk_p = str(ragged_dir / "chunk-0-0.bin")

    sentinel_slot = torch.full((2, 2, 3), -99.0, dtype=torch.float32)
    ok = rs.read_pytree_batch_into(
        chunk_p,
        [0, 1],
        ["tensor"],
        [0],
        [[2, 3]],
        [2 * 3 * 4],
        [sentinel_slot.reshape(-1).view(torch.uint8).numpy()],
        0,
        False,
        False,
        2,
    )
    assert ok is False
    # Row 0 MUST still hold -99.0 (zero partial mutation!)
    assert torch.equal(sentinel_slot, torch.full((2, 2, 3), -99.0, dtype=torch.float32))

    # 2. bfloat16 tensor ring slot support via `_tensor_to_writable_buf` + `read_pytree_batch_into`
    from litdata.streaming.item_loader import _tensor_to_writable_buf

    bf_vals = [torch.full((2, 4), float(i), dtype=torch.bfloat16) for i in range(4)]
    bf_items = []
    for t in bf_vals:
        raw_t = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        leaf = struct.pack(">IIII", 10, 2, 2, 4) + raw_t  # dtype_idx=10 (bfloat16), rank=2, shape=(2, 4)
        bf_items.append(struct.pack("<I", len(leaf)) + leaf)
    header_len = 4 + (len(bf_items) + 1) * 4
    offs = [header_len]
    for it in bf_items:
        offs.append(offs[-1] + len(it))
    bf_chunk = tmp_path / "bf16_chunk.bin"
    bf_chunk.write_bytes(struct.pack("<I", len(bf_items)) + struct.pack(f"<{len(offs)}I", *offs) + b"".join(bf_items))

    bf_slot = torch.empty((4, 2, 4), dtype=torch.bfloat16)
    ok_bf = rs.read_pytree_batch_into(
        str(bf_chunk),
        [0, 1, 2, 3],
        ["tensor"],
        [10],
        [[2, 4]],
        [2 * 4 * 2],
        [_tensor_to_writable_buf(bf_slot)],
        0,
        False,
        False,
        4,
    )
    assert ok_bf is True
    for i in range(4):
        assert torch.equal(bf_slot[i], bf_vals[i])

    # 3. File rewrite invalidates ChunkReader cache automatically & tight frame cap works
    reader = rs.ChunkReader(max_chunks=4, max_frame_entries=4, max_frame_bytes=128)
    rw_dir = tmp_path / "rw"
    rw_dir.mkdir()
    src_a = tmp_path / "a.bin"
    src_a.write_bytes(b"payload-alpha-" * 30)
    rs.write_chunks_from_files([str(src_a)], str(rw_dir), compression="zstd:1", compression_batch_size=2)
    rw_chunk = rw_dir / "chunk-0-0.bin"
    cols_a = reader.read_pytree_items(str(rw_chunk), [0], ["bytes", "str"], expect_framed=True)
    assert cols_a[0][1][0] == b"payload-alpha-" * 30

    src_b = tmp_path / "b.bin"
    src_b.write_bytes(b"payload-BETA-updated-" * 35)
    rs.write_chunks_from_files([str(src_b)], str(rw_dir), compression="zstd:1", compression_batch_size=2)
    cols_b = reader.read_pytree_items(str(rw_chunk), [0], ["bytes", "str"], expect_framed=True)
    assert cols_b[0][1][0] == b"payload-BETA-updated-" * 35

    # 4. Classic chunk with offsets[0] overlapping header table rejected cleanly
    bad_first = tmp_path / "bad_first.bin"
    bad_first.write_bytes(struct.pack("<3I", 1, 4, 16) + b"\x00" * 16)
    with pytest.raises(RuntimeError, match="overlaps classic header"):
        rs.read_pytree_items(str(bad_first), [0], ["int"])

    # 5. Instance-level monkeypatch of serializer.deserialize bypasses Rust built-in fast path
    patch_dir = tmp_path / "inst_patch"
    wp = BinaryWriter(str(patch_dir), chunk_size=10)
    for i in range(6):
        wp[i] = {"n": i, "t": torch.tensor([i], dtype=torch.int64)}
    wp.done()
    wp._merge_no_wait()
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    ds_p = StreamingDataset(str(patch_dir), shuffle=False)
    _ = ds_p[0]
    assert ds_p.cache is not None
    assert ds_p.cache._reader._config is not None
    loader_p = ds_p.cache._reader._item_loader
    assert isinstance(loader_p, PyTreeLoader)
    specs_before, _ = loader_p._get_rust_field_specs()
    assert "int" in specs_before
    int_ser = loader_p._serializers["int"]
    orig_deser = int_ser.deserialize
    setattr(int_ser, "deserialize", lambda b: orig_deser(b) + 1000)
    specs_after, ring_ok_after = loader_p._get_rust_field_specs()
    assert specs_after[0] == "raw"
    assert ring_ok_after is False
    # Verify direct load_batch invokes the instance-patched deserialize
    ch_path, ch_begin, ch_size = ds_p.cache._reader._config.get_chunk_meta(0)
    loader_p.set_mmap_allowed_chunks({0})
    loaded_batch = loader_p.load_batch(list(range(6)), 0, ch_path, ch_begin, ch_size)
    assert loaded_batch is not None
    assert [it["n"] for it in loaded_batch] == [1000, 1001, 1002, 1003, 1004, 1005]


def test_ingest_hardening_weird_tar_traversal_and_python_fallback_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_rust()

    # Build a tar with dir, symlink, hardlink, zero-byte file, and PAX long filename
    weird_tar = tmp_path / "weird.tar"
    with tarfile.open(weird_tar, "w", format=tarfile.PAX_FORMAT) as tf:
        d_info = tarfile.TarInfo(name="subdir/")
        d_info.type = tarfile.DIRTYPE
        tf.addfile(d_info)

        s_info = tarfile.TarInfo(name="subdir/link")
        s_info.type = tarfile.SYMTYPE
        s_info.linkname = "empty.bin"
        tf.addfile(s_info)

        z_info = tarfile.TarInfo(name="subdir/empty.bin")
        z_info.size = 0
        tf.addfile(z_info, io.BytesIO(b""))

        h_info = tarfile.TarInfo(name="subdir/hardlink")
        h_info.type = tarfile.LNKTYPE
        h_info.linkname = "subdir/empty.bin"
        tf.addfile(h_info)

        long_name = f"deep/{'a' * 120}/leaf.bin"
        p_info = tarfile.TarInfo(name=long_name)
        p_info.size = 5
        tf.addfile(p_info, io.BytesIO(b"hello"))

    for mode, expected_backend in (("0", "python"), ("1", "rust")):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        out_dir = tmp_path / f"weird_out_{mode}"
        res = ingest_tar_to_chunks(weird_tar, out_dir, chunk_size=10)
        assert res["backend"] == expected_backend
        assert Path(res["index_path"]).is_file()
        assert isinstance(res["chunks"], list)
        assert len(res["chunks"]) == 1
        assert isinstance(res["chunks"][0], dict)
        assert res["chunks"][0]["chunk_size"] == 2
        ds = StreamingDataset(str(out_dir), shuffle=False)
        items = list(ds)
        assert [(it["key"], it["data"]) for it in items] == [
            ("subdir/empty.bin", b""),
            (long_name, b"hello"),
        ]

    # Path traversal tar rejected cleanly by BOTH Rust and Python fallback
    evil_tar = tmp_path / "evil.tar"
    with tarfile.open(evil_tar, "w") as tf:
        ti = tarfile.TarInfo(name="../escape.bin")
        ti.size = 3
        tf.addfile(ti, io.BytesIO(b"bad"))

    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        with pytest.raises((RuntimeError, ValueError), match="traversal|disallowed"):
            ingest_tar_to_chunks(evil_tar, tmp_path / f"evil_out_{mode}")

    # Empty file list & invalid argument validation
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        empty_out = tmp_path / f"empty_{mode}"
        res_empty = ingest_files_to_chunks([], empty_out)
        assert res_empty["chunks"] == []
        assert Path(res_empty["index_path"]).is_file()

        with pytest.raises(ValueError, match="chunk_size"):
            ingest_files_to_chunks([], tmp_path / "bad1", chunk_size=0)
        with pytest.raises(ValueError, match="chunk_bytes"):
            ingest_files_to_chunks([], tmp_path / "bad2", chunk_bytes=0)
        with pytest.raises(ValueError, match="out of supported range"):
            ingest_files_to_chunks([], tmp_path / "bad3", compression="zstd:99")
        with pytest.raises(ValueError, match="compression_batch_size"):
            ingest_files_to_chunks([], tmp_path / "bad4", compression="zstd", compression_batch_size=0)


def test_dataloader_checkpoint_transforms_combined_and_custom_deserialize_into(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litdata.streaming import CombinedStreamingDataset
    from litdata.streaming.serializers import Serializer

    _require_rust()

    # Build two datasets for checkpointing, transforms, and CombinedStreamingDataset
    ds_a_dir = tmp_path / "ds_a"
    ds_b_dir = tmp_path / "ds_b"
    for d, offset in ((ds_a_dir, 0), (ds_b_dir, 1000)):
        w = BinaryWriter(
            str(d), chunk_size=12, compression="zstd:1", compression_level="batch", compression_batch_size=4
        )
        for i in range(30):
            w[i] = {"x": torch.tensor([offset + i, offset + i + 1], dtype=torch.int64), "y": offset + i}
        w.done()
        w._merge_no_wait()

    # 1. Mid-epoch checkpointing (state_dict / load_state_dict) with drop_last=False
    def _run_with_resume(mode: str) -> list[Any]:
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        ds1 = StreamingDataset(str(ds_a_dir), shuffle=True, seed=77, drop_last=False)
        dl1 = StreamingDataLoader(ds1, batch_size=4, num_workers=0, drop_last=False)
        seen: list[Any] = []
        state: dict[str, Any] | None = None
        for step, batch in enumerate(dl1):
            seen.append({k: v.cpu().clone() for k, v in batch.items()})
            if step == 2:
                state = dl1.state_dict()
                break
        assert state is not None

        ds2 = StreamingDataset(str(ds_a_dir), shuffle=True, seed=77, drop_last=False)
        dl2 = StreamingDataLoader(ds2, batch_size=4, num_workers=0, drop_last=False)
        dl2.load_state_dict(state)
        for batch in dl2:
            seen.append({k: v.cpu().clone() for k, v in batch.items()})
        return seen

    _assert_nested_equal(_run_with_resume("0"), _run_with_resume("1"))

    # 2. Transforms (single callable + list of callables) parity
    def _t1(sample: dict[str, Any]) -> dict[str, Any]:
        return {"x": sample["x"] * 2, "y": sample["y"] + 1}

    def _t2(sample: dict[str, Any]) -> dict[str, Any]:
        return {"x": sample["x"] + 3, "y": sample["y"]}

    for tfm in (_t1, [_t1, _t2]):
        out_by_mode = {}
        for mode in ("0", "1"):
            monkeypatch.setenv("LITDATA_USE_RUST", mode)
            ds = StreamingDataset(str(ds_a_dir), shuffle=False, transform=tfm)
            dl = StreamingDataLoader(ds, batch_size=5, num_workers=0)
            out_by_mode[mode] = _collect_loader(dl)
        _assert_nested_equal(out_by_mode["0"], out_by_mode["1"])

    # 3. CombinedStreamingDataset parity
    comb_by_mode = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        comb = CombinedStreamingDataset(
            [
                StreamingDataset(str(ds_a_dir), shuffle=False),
                StreamingDataset(str(ds_b_dir), shuffle=False),
            ],
            seed=42,
            weights=[0.5, 0.5],
        )
        dl = StreamingDataLoader(comb, batch_size=4, num_workers=0)
        comb_by_mode[mode] = _collect_loader(dl)
    _assert_nested_equal(comb_by_mode["0"], comb_by_mode["1"])

    # 4. Custom deserialize_into serializer (same protocol as FusedJPEGDecoder) + PinnedBatchRing + CUDA
    class _FixedVecIntoSerializer(Serializer):
        def serialize(self, item: Any) -> tuple[bytes, str | None]:
            return item, "fixed_vec"

        def deserialize(self, data: bytes) -> torch.Tensor:
            return torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()

        def deserialize_into(self, data: bytes, dst: torch.Tensor) -> bool:
            if dst.dtype != torch.uint8 or dst.numel() != len(data):
                return False
            dst.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
            return True

        def can_serialize(self, data: Any) -> bool:
            return isinstance(data, bytes)

    custom_dir = tmp_path / "custom_into"
    wc = BinaryWriter(str(custom_dir), chunk_size=10, serializers={"fixed_vec": _FixedVecIntoSerializer()})
    for i in range(16):
        wc[i] = {"img": bytes([(i + j) % 256 for j in range(12)]), "label": i}
    wc.done()
    wc._merge_no_wait()

    into_by_mode = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        ds_c = StreamingDataset(str(custom_dir), shuffle=False, serializers={"fixed_vec": _FixedVecIntoSerializer()})
        dl_c = StreamingDataLoader(
            ds_c,
            batch_size=4,
            num_workers=1,
            backend="thread",
            pinned_ring_size=2,
            prefetch_device="cuda:0" if torch.cuda.is_available() else None,
        )
        into_by_mode[mode] = _collect_loader(dl_c)
    _assert_nested_equal(into_by_mode["0"], into_by_mode["1"])


def test_fused_jpeg_pinned_ring_and_cuda_prefetch_rust_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    from litdata.streaming import FusedJPEGDecoder

    _require_rust()
    jpeg_dir = tmp_path / "jpegs"
    w = BinaryWriter(str(jpeg_dir), chunk_size=10)
    rng = np.random.default_rng(11)
    for i in range(16):
        arr = rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
        buf = io.BytesIO()
        pil_image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
        w[i] = {"image": buf.getvalue(), "label": i}
    w.done()
    w._merge_no_wait()

    out_by_mode = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("LITDATA_USE_RUST", mode)
        dec = FusedJPEGDecoder(output_size=(48, 48), mode="center", layout="CHW")
        ds = StreamingDataset(str(jpeg_dir), shuffle=False, serializers={"bytes": dec, "jpeg": dec})
        dl = StreamingDataLoader(
            ds,
            batch_size=4,
            num_workers=2,
            backend="thread",
            pinned_ring_size=2,
            prefetch_device="cuda:0" if torch.cuda.is_available() else None,
        )
        out_by_mode[mode] = _collect_loader(dl)
    _assert_nested_equal(out_by_mode["0"], out_by_mode["1"])
    assert out_by_mode["1"][0]["image"].shape == (4, 3, 48, 48)
    assert out_by_mode["1"][0]["image"].dtype == torch.uint8


def test_streaming_ingest_multi_wave_parity_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-wave bounded-memory streaming ingest matches Python and cleans up all staged files on error."""
    _require_rust()
    src = tmp_path / "src"
    src.mkdir()
    paths = []
    keys = []
    for i in range(60):
        p = src / f"f_{i:03d}.bin"
        p.write_bytes(f"wave-payload-{i:03d}".encode())
        paths.append(p)
        keys.append(f"cls/{i:03d}")

    out_rs = tmp_path / "out_rs"
    out_py = tmp_path / "out_py"
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    r_rs = ingest_files_to_chunks(paths, out_rs, keys=keys, chunk_size=2, schema="key_bytes")
    assert r_rs["backend"] == "rust"
    assert len(r_rs["chunks"]) == 30

    monkeypatch.setenv("LITDATA_USE_RUST", "0")
    r_py = ingest_files_to_chunks(paths, out_py, keys=keys, chunk_size=2, schema="key_bytes")
    assert r_py["backend"] == "python"
    assert len(r_py["chunks"]) == 30

    _assert_nested_equal(
        list(StreamingDataset(str(out_rs), shuffle=False)),
        list(StreamingDataset(str(out_py), shuffle=False)),
    )

    # Error in a later wave after earlier waves already staged `.tmp` chunks leaves zero leftovers.
    out_err = tmp_path / "out_err"
    monkeypatch.setenv("LITDATA_USE_RUST", "1")
    with pytest.raises(RuntimeError):
        ingest_files_to_chunks([*paths, src / "missing.bin"], out_err, chunk_size=2, schema="key_bytes")
    assert list(out_err.iterdir()) == []
