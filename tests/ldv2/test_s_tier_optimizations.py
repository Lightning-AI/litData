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
"""Regression & parity tests for Post-Wave-4 S-tier LDV2 + FusedJPEG optimizations (S1-S5)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from litdata._rust import require_ldv2_rs
from litdata.ldv2 import CODEC_LZ4, CODEC_NONE, CODEC_ZSTD, DatasetRepo
from litdata.ldv2.types import decode_rust_column
from litdata.streaming import StreamingDataLoader, StreamingDataset
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.item_loader import TokensLoader

rs = require_ldv2_rs()


def _make_jpeg(seed: int, size: tuple[int, int] = (96, 80), exif_orientation: int | None = None) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[0x0112] = exif_orientation
        img.save(buf, format="JPEG", quality=85, exif=exif)
    else:
        img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_s1_jpeg_mt_and_ptrs_direct_parity_including_exif_fallback(tmp_path: Path) -> None:
    """S1a + S1b: decode_jpeg_batch_mt & take_bytes_ptrs_and_i32_into match serial decode bit-for-bit."""
    n = 64
    jpegs = [
        _make_jpeg(100 + i, size=(96 + (i % 3) * 16, 80 + (i % 2) * 16), exif_orientation=(6 if i in (7, 29) else None))
        for i in range(n)
    ]
    labels = np.arange(n, dtype=np.int32)

    repo = DatasetRepo(str(tmp_path / "img_repo"), allow_unsafe_local_fs=True)
    snap = repo.optimize(None, [{"image": jpegs, "label": labels}], columnar_batches=True)
    base_dir = tmp_path / "img_repo"
    chunk_files = list((base_dir / "chunks").rglob("*.ld2"))
    assert len(chunk_files) == 1
    reader = rs.ChunkReaderV2.open_file(str(chunk_files[0]), None, False)

    # Verify vectorized _next_seeds_u64 matches scalar _next_seed bit-for-bit.
    dec_a = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", seed=12345, layout="HWC")
    dec_b = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", seed=12345, layout="HWC")
    scalar_seeds = np.array([dec_a._next_seed(None) for _ in range(n)], dtype=np.uint64)
    vec_seeds = dec_b._next_seeds_u64(n)
    np.testing.assert_array_equal(scalar_seeds, vec_seeds)

    # Compare serial decode_batch_into (1 thread) vs MT decode_batch_into (4 threads)
    # vs zero-object take_bytes_ptrs_and_i32_into + decode_batch_ptrs_into (4 threads).
    rows = np.arange(n, dtype=np.int64)
    dst_serial = torch.empty((n, 64, 64, 3), dtype=torch.uint8)
    dst_mt = torch.empty((n, 64, 64, 3), dtype=torch.uint8)
    dst_ptrs = torch.empty((n, 64, 64, 3), dtype=torch.uint8)
    lbl_out = torch.empty(n, dtype=torch.int64)

    dec1 = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", seed=999, layout="HWC")
    dec2 = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", seed=999, layout="HWC")
    dec3 = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", seed=999, layout="HWC")

    dec1.decode_batch_into(jpegs, dst_serial, num_threads=1)
    dec2.decode_batch_into(jpegs, dst_mt, num_threads=4)

    ptrs = np.empty(n, dtype=np.uintp)
    lens = np.empty(n, dtype=np.uintp)
    lbl_u8 = lbl_out.view(torch.uint8).numpy().reshape(-1)
    keepalive = reader.take_bytes_ptrs_and_i32_into("image", "label", rows, ptrs, lens, lbl_u8, 0, 8)
    assert keepalive is not None
    try:
        dec3.decode_batch_ptrs_into(ptrs, lens, n, dst_ptrs, num_threads=4)
    finally:
        del keepalive

    assert torch.equal(dst_serial, dst_mt)
    assert torch.equal(dst_serial, dst_ptrs)
    np.testing.assert_array_equal(lbl_out.numpy(), labels.astype(np.int64))

    # Aliased destination buffers must be rejected cleanly.
    with pytest.raises(ValueError, match="alias"):
        reader.take_bytes_ptrs_and_i32_into("image", "label", rows, ptrs, ptrs, lbl_u8, 0, 8)

    # Full end-to-end StreamingDataLoader with pinned_ring_size < num_workers exercises jpeg_intra_threads > 1.
    ds = StreamingDataset(
        str(base_dir),
        shuffle=False,
        serializers={"jpeg": FusedJPEGDecoder(output_size=(64, 64), mode="center", layout="HWC")},
    )
    loader = StreamingDataLoader(
        ds,
        batch_size=16,
        num_workers=4,
        backend="thread",
        pinned_ring_size=2,
    )
    seen_labels: list[int] = []
    for imgs, lbls in loader:
        assert imgs.shape == (16, 64, 64, 3)
        assert imgs.dtype == torch.uint8
        seen_labels.extend(int(x) for x in lbls.tolist())
    assert sorted(seen_labels) == list(range(n))
    assert snap.total_rows == n


def test_s1c_shared_reader_pool_dynamic_sizing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S1c: _SharedReaderPool scales with num_workers and honors LITDATA_LDV2_READER_POOL_SIZE."""
    repo = DatasetRepo(str(tmp_path / "pool_repo"), allow_unsafe_local_fs=True)
    repo.optimize(None, [{"x": np.arange(16, dtype=np.int64)}], columnar_batches=True)

    ds_small = StreamingDataset(str(tmp_path / "pool_repo"))
    plan_small = ds_small.prepare_shared_plan(num_workers=4, batch_size=4, keep_reader=True)
    assert plan_small.reader_pool._max_entries == 128
    ds_mid = StreamingDataset(str(tmp_path / "pool_repo"))
    plan = ds_mid.prepare_shared_plan(num_workers=96, batch_size=4, keep_reader=True)
    assert plan.reader_pool._max_entries == 192
    ds_cap = StreamingDataset(str(tmp_path / "pool_repo"))
    plan_cap = ds_cap.prepare_shared_plan(num_workers=200, batch_size=4, keep_reader=True)
    assert plan_cap.reader_pool._max_entries == 256

    monkeypatch.setenv("LITDATA_LDV2_READER_POOL_SIZE", "96")
    ds2 = StreamingDataset(str(tmp_path / "pool_repo"))
    plan2 = ds2.prepare_shared_plan(num_workers=64, batch_size=4, keep_reader=True)
    assert plan2.reader_pool._max_entries == 96


def test_s3a_token_slab_allocator_non_aliasing_and_reuse(tmp_path: Path) -> None:
    """S3a: Token batch slab allocator prevents aliasing when retained and reuses slabs when dropped."""
    # 16 batches * 64 rows * 1024 uint32 = 256 KiB per batch -> exercises slab allocator (>= 256 KiB).
    batch_size = 64
    seq_len = 1024
    num_batches = 20
    total_rows = batch_size * num_batches

    repo = DatasetRepo(str(tmp_path / "tok_repo"), allow_unsafe_local_fs=True)
    batches_in = []
    for b in range(num_batches):
        base = b * batch_size
        vals = np.repeat(np.arange(base, base + batch_size, dtype=np.uint32)[:, None], seq_len, axis=1)
        batches_in.append({"tokens": vals})
    repo.optimize(None, batches_in, columnar_batches=True)

    ds = StreamingDataset(
        str(tmp_path / "tok_repo"),
        shuffle=False,
        item_loader=TokensLoader(block_size=seq_len),
    )

    # 1. Retention safety: holding all batches in a list MUST never alias or overwrite earlier batches.
    loader = StreamingDataLoader(ds, batch_size=batch_size, num_workers=1, backend="thread")
    retained = list(loader)
    assert len(retained) == num_batches
    for b, tensor in enumerate(retained):
        assert tensor.shape == (batch_size, seq_len)
        expected_first_col = np.arange(b * batch_size, (b + 1) * batch_size, dtype=np.uint32)
        np.testing.assert_array_equal(tensor[:, 0].numpy(), expected_first_col)
        np.testing.assert_array_equal(tensor[:, -1].numpy(), expected_first_col)

    # 2. Sole-owner reuse: streaming & dropping each batch immediately reuses slabs cleanly.
    ds2 = StreamingDataset(
        str(tmp_path / "tok_repo"),
        shuffle=False,
        item_loader=TokensLoader(block_size=seq_len),
    )
    iter(ds2)
    worker_iter = ds2._backend._worker_iter
    assert worker_iter is not None
    seen_ptrs: set[int] = set()
    reused = False
    for b in range(num_batches):
        t = worker_iter.next_batch_tensor(batch_size, False)
        ptr = int(t.data_ptr())
        if ptr in seen_ptrs:
            reused = True
        seen_ptrs.add(ptr)
        expected_first_col = np.arange(b * batch_size, (b + 1) * batch_size, dtype=np.uint32)
        np.testing.assert_array_equal(t[:, 0].numpy(), expected_first_col)
        del t
    assert reused, "expected token slab allocator to recycle sole-owned slab when consumer drops tensors"
    assert total_rows == batch_size * num_batches


def test_s3b_vlm_worker_local_chunk_mv_and_stale_guard(tmp_path: Path) -> None:
    """S3b: raw_mmap_memoryview + take_vlm_batch_fast(chunk_mv=...) parity and stale-mv safety guard."""
    repo = DatasetRepo(str(tmp_path / "vlm_repo"), allow_unsafe_local_fs=True)
    rows_a = [
        {"id": i, "text": f"sample-a-{i}", "images": [f"imgA-{i}-0".encode(), f"imgA-{i}-1".encode()]}
        for i in range(12)
    ]
    rows_b = [{"id": 100 + i, "text": f"sample-b-{i}", "images": [f"imgB-{i}-0".encode()]} for i in range(12)]
    repo.optimize(None, rows_a, chunk_size=12)
    repo.branch("main").append(rows_b, chunk_size=12)
    chunk_files = sorted((tmp_path / "vlm_repo" / "chunks").rglob("*.ld2"))
    assert len(chunk_files) == 2

    rdr_a = rs.ChunkReaderV2.open_file(str(chunk_files[0]), None, False)
    rdr_b = rs.ChunkReaderV2.open_file(str(chunk_files[1]), None, False)
    mv_a = rdr_a.raw_mmap_memoryview()
    mv_b = rdr_b.raw_mmap_memoryview()
    assert isinstance(mv_a, memoryview)
    assert isinstance(mv_b, memoryview)

    idx = [0, 3, 7, 11]
    res_default = rdr_a.take_vlm_batch_fast("id", "text", "images", idx, False, None)
    res_mv = rdr_a.take_vlm_batch_fast("id", "text", "images", idx, False, mv_a)
    res_copy = rdr_a.take_vlm_batch_fast("id", "text", "images", idx, True, None)
    # Passing a stale memoryview from chunk B to chunk A MUST safely fall back and still return chunk A's bytes!
    res_stale = rdr_a.take_vlm_batch_fast("id", "text", "images", idx, False, mv_b)

    def _norm(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"id": r["id"], "text": r["text"], "images": [bytes(x) for x in r["images"]]} for r in batch]

    assert res_default is not None
    assert res_mv is not None
    assert res_copy is not None
    assert res_stale is not None
    assert _norm(res_mv) == _norm(res_default)
    assert _norm(res_copy) == _norm(res_default)
    assert _norm(res_stale) == _norm(res_default)


def test_s4b_fast_py_direct_varlen_and_list_varlen_parity(tmp_path: Path) -> None:
    """S4b: Rust fast_py=True matches Python decode_rust_column on varlen + list_varlen (with nulls)."""
    repo = DatasetRepo(str(tmp_path / "fastpy_repo"), allow_unsafe_local_fs=True)
    rows = [
        {
            "s": None if i % 5 == 0 else f"unicode-αβγ-{i}",
            "b": None if i % 7 == 0 else bytes([i % 256, (i * 3) % 256, 42]),
            "ls": None if i % 6 == 0 else [f"tag-{i}-{j}" for j in range(i % 4)],
            "lb": None if i % 8 == 0 else [f"bin-{i}-{j}".encode() for j in range(1 + (i % 3))],
            "li": None if i % 9 == 0 else [i, i + 1, i + 2],
        }
        for i in range(64)
    ]
    repo.optimize(None, rows, chunk_size=64)
    chunk_files = list((tmp_path / "fastpy_repo" / "chunks").rglob("*.ld2"))
    assert len(chunk_files) == 1
    reader = rs.ChunkReaderV2.open_file(str(chunk_files[0]), None, False)

    col_names = ["s", "b", "ls", "lb", "li"]
    raw_slow = reader.read_columns(col_names, fast_py=False)
    raw_fast = reader.read_columns(col_names, fast_py=True)
    for cs, cf in zip(raw_slow, raw_fast):
        if cf["kind"] in ("varlen", "list_varlen") and cf.get("elem_dtype_id") in (None, 12, 13):
            assert "py_values" in cf
        assert decode_rust_column(cf) == decode_rust_column(cs)

    take_idx = [0, 5, 6, 7, 8, 9, 17, 63]
    take_slow = reader.take_columns_rows(col_names, take_idx, fast_py=False)
    take_fast = reader.take_columns_rows(col_names, take_idx, fast_py=True)
    for cs, cf in zip(take_slow, take_fast):
        assert decode_rust_column(cf) == decode_rust_column(cs)


def test_s4c_parallel_columnar_write_determinism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S4c: Parallel multi-chunk write pipeline matches serial write ordering, schema, and values."""
    batches = []
    for c in range(10):
        base = c * 128
        d: dict[str, Any] = {
            "id": np.arange(base, base + 128, dtype=np.int64),
            "vec": np.full((128, 8), float(c), dtype=np.float32),
            "txt": [f"chunk-{c}-row-{r}" for r in range(128)],
            "extra": [None] * 128 if c < 4 else [base + r for r in range(128)],
        }
        batches.append(d)

    codecs = {"id": (CODEC_NONE, 0), "vec": (CODEC_LZ4, 0), "txt": (CODEC_ZSTD, 1)}
    dek_map = {1: bytes([0xAB] * 32)}

    monkeypatch.setenv("LITDATA_LDV2_WRITE_WORKERS", "1")
    repo_seq = DatasetRepo(str(tmp_path / "seq_repo"), allow_unsafe_local_fs=True, dek_map=dek_map, default_key_id=1)
    snap_seq = repo_seq.optimize(None, batches, codecs=codecs, columnar_batches=True)

    monkeypatch.setenv("LITDATA_LDV2_WRITE_WORKERS", "4")
    repo_par = DatasetRepo(str(tmp_path / "par_repo"), allow_unsafe_local_fs=True, dek_map=dek_map, default_key_id=1)
    snap_par = repo_par.optimize(None, batches, codecs=codecs, columnar_batches=True)

    assert snap_par.total_rows == snap_seq.total_rows == 1280
    assert snap_par.columns == snap_seq.columns
    cols_seq = snap_seq.take(range(1280))
    cols_par = snap_par.take(range(1280))
    assert cols_par["id"] == cols_seq["id"]
    assert cols_par["txt"] == cols_seq["txt"]
    assert cols_par["extra"] == cols_seq["extra"]
    for a, b in zip(cols_seq["vec"], cols_par["vec"]):
        np.testing.assert_array_equal(a, b)
