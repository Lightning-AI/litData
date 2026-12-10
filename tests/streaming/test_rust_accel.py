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
import os
import struct
import tarfile
from pathlib import Path
from typing import Any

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
    strategy: str,
    homogeneity: str,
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
            import io

            tf.addfile(ti, io.BytesIO(payload))

    if tar_kind == "plain":
        src_tar = plain_tar
    elif tar_kind == "gz":
        src_tar = tmp_path / "src.tar.gz"
        with gzip.open(src_tar, "wb") as gz:
            gz.write(plain_tar.read_bytes())
    else:
        src_tar = tmp_path / "src.tar.zst"
        import sys

        if sys.version_info >= (3, 14):
            from compression import zstd as zstd_mod  # type: ignore[import-not-found]
        else:
            import zstd as zstd_mod
        src_tar.write_bytes(zstd_mod.compress(plain_tar.read_bytes()))

    # Direct parallel tar reader parity
    direct_entries = rs.read_tar_entries_parallel([str(src_tar)])
    assert direct_entries == expected

    # Rust tar -> .bin chunks + index.json
    out_dir = tmp_path / f"chunks_{tar_kind}_{compression or 'raw'}"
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
    schema: str,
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
