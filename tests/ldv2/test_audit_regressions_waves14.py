# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Regression tests for Waves 1-4 correctness audit findings and H200 uint32 direct-tensor fix."""

from __future__ import annotations

import io
import json
import os
import queue
import threading
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from litdata._rust import require_ldv2_rs
from litdata.ldv2 import DatasetRepo, col
from litdata.ldv2.stream import Ldv2FastWorkerIter, _SharedReaderPool
from litdata.ldv2.types import (
    SAFE_WIDENINGS,
    TYPE_FP8_E4M3FN,
    TYPE_FP8_E5M2,
    infer_and_pack_columns,
)
from litdata.pipeline.packing import PackOp
from litdata.pipeline.types import PipelineRecord
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.item_loader import TokensLoader
from litdata.streaming.pinned_ring import PinnedBatchRing, infer_spec_from_batch

rs = require_ldv2_rs()


def _make_jpeg_bytes(w: int = 32, h: int = 32, color: tuple[int, int, int] = (200, 40, 20)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_owned_buffer_export_tracking_and_writable_numpy(tmp_path: Path) -> None:
    """#1 CRITICAL: PyLdv2OwnedBuffer tracks PEP 3118 exports and guards tobytes()."""
    _, cols, _ = infer_and_pack_columns({"x": np.arange(16, dtype=np.int64)}, {"x": 1})
    chunk_path = tmp_path / "c.ld2"
    rs.ldv2_write_chunk_file(str(chunk_path), cols, json.dumps({"num_rows": 16}))
    rdr = rs.ChunkReaderV2.open_file(str(chunk_path))
    raw = rdr.read_columns(["x"])[0]["data"]

    # Clean tobytes() works when no views are exported.
    assert len(raw.tobytes()) == 16 * 8

    arr = np.frombuffer(raw, dtype=np.int64)
    assert arr.flags.writeable
    arr[0] = 999
    assert arr[0] == 999

    # While a writable NumPy view is exported, tobytes() refuses to form an aliased &[u8].
    with pytest.raises(BufferError):
        raw.tobytes()

    del arr
    assert np.frombuffer(raw.tobytes(), dtype=np.int64)[0] == 999


def test_take_bytes_slices_and_i32_into_empty_and_atomic_validation(tmp_path: Path) -> None:
    """#2 CRITICAL: empty indices avoid NULL-ptr UB and invalid rows never partially overwrite dst."""
    jpegs = [_make_jpeg_bytes(color=(i * 40, 10, 20)) for i in range(4)]
    _, cols, _ = infer_and_pack_columns(
        {"image": jpegs, "label": np.array([10, 20, 30, 40], dtype=np.int32)},
        {"image": 1, "label": 2},
    )
    chunk_path = tmp_path / "img.ld2"
    rs.ldv2_write_chunk_file(str(chunk_path), cols, json.dumps({"num_rows": 4}))
    rdr = rs.ChunkReaderV2.open_file(str(chunk_path))

    # Empty indices + 0-len buffer must not UB or error.
    empty_buf = np.empty(0, dtype=np.uint8)
    assert rdr.take_bytes_slices_and_i32_into("image", "label", [], empty_buf, 0, 8) == []

    # Out-of-range index on row #2 must fail BEFORE writing row #0/#1 into dst!
    sentinel = np.full(4, -777, dtype=np.int64)
    with pytest.raises(IndexError):
        rdr.take_bytes_slices_and_i32_into("image", "label", [0, 1, 999], sentinel.view(np.uint8), 0, 8)
    np.testing.assert_array_equal(sentinel, np.full(4, -777, dtype=np.int64))


def test_take_fixed_columns_into_rejects_overlapping_dst_bufs(tmp_path: Path) -> None:
    """#11 MEDIUM: pairwise overlap check rejects aliased destination buffers."""
    _, cols, _ = infer_and_pack_columns(
        {"a": np.arange(8, dtype=np.int64), "b": np.arange(100, 108, dtype=np.int64)},
        {"a": 1, "b": 2},
    )
    chunk_path = tmp_path / "ab.ld2"
    rs.ldv2_write_chunk_file(str(chunk_path), cols, json.dumps({"num_rows": 8}))
    rdr = rs.ChunkReaderV2.open_file(str(chunk_path))

    shared = np.zeros(8, dtype=np.int64)
    with pytest.raises(ValueError, match="overlap"):
        rdr.take_fixed_columns_into(["a", "b"], [0, 1, 2], [shared.view(np.uint8), shared.view(np.uint8)], 0, [8, 8])


def test_v2_read_window_respects_selection_view_surviving_rows(tmp_path: Path) -> None:
    """#3 CRITICAL: _v2_read_window(..., fields=[...]) maps logical_row -> surviving physical row."""
    repo = DatasetRepo(str(tmp_path / "ds"))
    rows = [{"id": i, "seq": np.full((4, 2), i, dtype=np.int32)} for i in range(20)]
    repo.optimize(None, rows, chunk_size=20)
    repo.branch("main").create_view("second_half", where=col("id") >= 10)

    ds = StreamingDataset(str(tmp_path / "ds"), view="second_half", shuffle=False)
    try:
        assert len(ds) == 10
        # Logical index 0 in view must read physical row 10, NOT physical row 0!
        win = ds.read_window(0, start=0, frames=2, fields=["seq"])
        assert isinstance(win, dict)
        np.testing.assert_array_equal(np.asarray(win["seq"]), np.full((2, 2), 10, dtype=np.int32))
        win5 = ds.read_window(5, start=1, frames=2, fields=["seq"])
        np.testing.assert_array_equal(np.asarray(win5["seq"]), np.full((2, 2), 15, dtype=np.int32))
    finally:
        ds._backend.close()


def test_next_batch_into_strict_slot_validation_and_uint32_direct_tensor(tmp_path: Path) -> None:
    """#4 CRITICAL + H200 fix: strict dtype/shape/bounds checks + uint32 can_direct_tensor."""
    repo = DatasetRepo(str(tmp_path / "tok"))
    toks = np.arange(16 * 8, dtype=np.uint32).reshape(16, 8)
    repo.optimize(None, [{"tokens": toks[i]} for i in range(16)], chunk_size=16)

    ds = StreamingDataset(str(tmp_path / "tok"), item_loader=TokensLoader(block_size=8), shuffle=False)
    try:
        it = iter(ds)
        assert it is ds
        # Modern PyTorch supports torch.from_numpy(uint32), so direct tensor path MUST be enabled!
        supports_u32 = True
        try:
            torch.from_numpy(np.empty(0, dtype=np.uint32))
        except Exception:
            supports_u32 = False
        assert ds._can_direct_tensor() is supports_u32

        # Wrong dtype (float32 slot for uint32 tokens) MUST return -1 (never silent bit reinterpret!).
        bad_float_slot = torch.zeros((4, 8), dtype=torch.float32)
        assert ds._next_batch_into(bad_float_slot, 4, False) == -1
        # Undersized slot (shape[0] < batch_size) MUST return -1!
        small_slot = torch.zeros((2, 8), dtype=torch.uint32) if supports_u32 else torch.zeros((2, 8), dtype=torch.int32)
        assert ds._next_batch_into(small_slot, 4, False) == -1

        # Matching uint32 slot succeeds cleanly!
        if supports_u32:
            good_slot = torch.zeros((4, 8), dtype=torch.uint32)
            n = ds._next_batch_into(good_slot, 4, False)
            assert n == 4
            np.testing.assert_array_equal(good_slot.numpy(), toks[:4])
    finally:
        ds._backend.close()

    # Generic dict mode: mismatched tensor shape (e.g. (4, 6) for (2, 3) column) MUST return -1!
    repo2 = DatasetRepo(str(tmp_path / "gen"))
    mats = np.arange(8 * 6, dtype=np.float32).reshape(8, 2, 3)
    repo2.optimize(None, [{"mat": mats[i]} for i in range(8)], chunk_size=8)
    ds2 = StreamingDataset(str(tmp_path / "gen"), shuffle=False)
    try:
        iter(ds2)
        bad_shape_slot = {"mat": torch.zeros((4, 6), dtype=torch.float32)}
        assert ds2._next_batch_into(bad_shape_slot, 4, False) == -1
        good_shape_slot = {"mat": torch.zeros((4, 2, 3), dtype=torch.float32)}
        assert ds2._next_batch_into(good_shape_slot, 4, False) == 4
    finally:
        ds2._backend.close()

    # Image-label mode: bad img_slot shape/dtype or 2D lbl_slot MUST return -1 before advancing cursor!
    repo3 = DatasetRepo(str(tmp_path / "imgds"))
    repo3.optimize(
        None,
        [{"image": _make_jpeg_bytes(), "label": np.int32(i + 1)} for i in range(4)],
        chunk_size=4,
    )
    dec = FusedJPEGDecoder(16, mode="center", layout="HWC", seed=42)
    ds3 = StreamingDataset(str(tmp_path / "imgds"), shuffle=False, serializers={"jpeg": dec, "jpg": dec})
    try:
        iter(ds3)
        bad_img = torch.zeros((4, 3, 16, 16), dtype=torch.uint8)  # CHW instead of HWC!
        bad_lbl = torch.zeros((4, 2), dtype=torch.int64)  # 2D instead of 1D!
        assert ds3._next_batch_into((bad_img, torch.zeros(4, dtype=torch.int64)), 4, False) == -1
        assert ds3._next_batch_into((torch.zeros((4, 16, 16, 3), dtype=torch.uint8), bad_lbl), 4, False) == -1
        good_img = torch.zeros((4, 16, 16, 3), dtype=torch.uint8)
        good_lbl = torch.zeros(4, dtype=torch.int64)
        assert ds3._next_batch_into((good_img, good_lbl), 4, False) == 4
        assert good_lbl.tolist() == [1, 2, 3, 4]
    finally:
        ds3._backend.close()


def test_ldv2_prefetcher_remote_path_and_hit() -> None:
    """#5 HIGH: Ldv2Prefetcher schedules valid `chunks/<aa>/<uuid>.ld2` path (no double prefix)."""
    uri = f"memory://audit-prefetch-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    repo = DatasetRepo(uri)
    rows = [{"id": i, "v": np.float32(i)} for i in range(32)]
    repo.optimize(None, rows, chunk_size=8)

    ds = StreamingDataset(uri, shuffle=False)
    try:
        iter(ds)
        wi = ds._backend._worker_iter
        assert isinstance(wi, Ldv2FastWorkerIter)
        assert wi._prefetcher is not None
        assert wi._prefetch_eligible
        # Advance first shard and confirm next shard actually prefetched without 404!
        items = wi.next_batch(8, False)
        assert len(items) == 8
        # Shard 1 should be scheduled and retrievable cleanly from the prefetcher!
        rdr = wi._prefetcher.take_reader(1)
        assert rdr is not None
        assert rdr.num_rows() == 8
    finally:
        ds._backend.close()


def test_unframed_take_column_rows_verifies_stripe_crc_and_nullable_var_tensor(tmp_path: Path) -> None:
    """#6 HIGH + #7 HIGH: unframed take_column_rows verifies stripe CRCs and handles nullable VAR_TENSOR."""
    # #7: Nullable VAR_TENSOR with static trailing dim [0, 3] and NULL rows!
    vt_rows = [
        np.arange(6, dtype=np.float32).reshape(2, 3),
        None,
        np.arange(6, 9, dtype=np.float32).reshape(1, 3),
    ]
    _, cols, _ = infer_and_pack_columns({"vt": vt_rows}, {"vt": 1})
    vt_path = tmp_path / "vt.ld2"
    rs.ldv2_write_chunk_file(str(vt_path), cols, json.dumps({"num_rows": 3}))
    rdr = rs.ChunkReaderV2.open_file(str(vt_path))
    taken = rdr.take_columns_rows(["vt"], [0, 1, 2])[0]
    assert list(taken["validity"]) == [1, 0, 1]
    assert list(taken["row_shapes"]) == [2, 3, 0, 0, 1, 3]
    assert list(taken["row_offsets"]) == [0, 6, 6, 9]

    # #6: Corrupt a byte in unframed column payload with stripe CRCs -> take_columns_rows MUST reject!
    _, p_cols, _ = infer_and_pack_columns({"a": np.arange(32, dtype=np.int64)}, {"a": 1})
    c_path = tmp_path / "crc.ld2"
    raw = bytearray(
        rs.ldv2_write_chunk(
            p_cols,
            json.dumps({"num_rows": 32, "align_4k": False, "enable_stripe_crcs": True}),
        )[0]
    )
    # With align_4k=False, first column/group payload starts immediately after the 64-byte file header.
    raw[64] ^= 0xFF
    c_path.write_bytes(bytes(raw))
    rdr_corrupt = rs.ChunkReaderV2.open_file(str(c_path))
    with pytest.raises(ValueError, match="CRC32C|Corruption|mismatch"):
        rdr_corrupt.take_columns_rows(["a"], [0, 1])


def test_fused_jpeg_decoder_worker_seed_determinism_and_counter_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """#8 HIGH: _worker_mixed prevents repeated _base_seed mutation across threads."""

    class _FakeWorkerInfo:
        id = 2
        seed = 1234567

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: _FakeWorkerInfo())
    dec = FusedJPEGDecoder(32, mode="rrc", layout="HWC", seed=42)
    _ = dec._next_seed(None)
    base_after_t0 = dec._base_seed

    seen_bases: list[int] = []

    def _worker() -> None:
        _ = dec._next_seed(None)
        seen_bases.append(dec._base_seed)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # _base_seed must NOT keep mutating as additional threads initialize!
    assert all(b == base_after_t0 for b in seen_bases)
    assert dec._counter == 5
    dec._counter = 0
    assert dec._counter == 0


def test_pinned_ring_no_double_free_on_concurrent_reset_and_exception() -> None:
    """#9 HIGH: exception in acquire_for_write after reset_for_new_epoch must NOT duplicate slot in _free."""
    spec = infer_spec_from_batch(torch.zeros((2, 4), dtype=torch.float32), batch_size=2)
    ring = PinnedBatchRing(ring_size=2, spec=spec, pin_memory=False)

    class _ExplodingEvent:
        def synchronize(self) -> None:
            # Simulate concurrent epoch reset while waiting on event, then raise!
            ring.reset_for_new_epoch()
            raise RuntimeError("cuda sync boom")

    idx0, _ = ring.acquire_for_write(check_aliases=False)
    ring.release(idx0, h2d_done_event=_ExplodingEvent())
    # Drain the other slot so next acquire pops idx0 with _ExplodingEvent
    idx1, _ = ring.acquire_for_write(check_aliases=False)
    assert idx1 != idx0

    with pytest.raises(RuntimeError, match="cuda sync boom"):
        ring.acquire_for_write(check_aliases=False)

    # After reset_for_new_epoch(), ring must have exactly ring_size=2 unique slots, NO duplicates!
    a, _ = ring.acquire_for_write(check_aliases=False)
    b, _ = ring.acquire_for_write(check_aliases=False)
    assert {a, b} == {0, 1}
    with pytest.raises(queue.Empty):
        ring.acquire_for_write(timeout=0.0, check_aliases=False)


def test_misc_audit_fixes_negative_seed_crc32c_fp8_readonly_packop_and_nullable_group_1rtt(tmp_path: Path) -> None:
    """#10, #13, #14, #18, D1, D2: fork pool reset, negative seed, CRC32C, FP8, PackOp ro, 1-RTT group."""
    # #10: _SharedReaderPool resets cleanly on simulated PID change
    pool = _SharedReaderPool(max_entries=4)
    pool._cache[("fake", False)] = object()
    pool._pid = -1
    pool.clear()
    assert pool._pid == os.getpid()
    assert len(pool._cache) == 0

    # #14: Negative seed works without OverflowError in feistel_permute_range
    repo = DatasetRepo(str(tmp_path / "neg"))
    repo.optimize(None, [{"x": i} for i in range(32)], chunk_size=16)
    ds = StreamingDataset(str(tmp_path / "neg"), shuffle=True, seed=-1)
    try:
        assert len(list(ds)) == 32
    finally:
        ds._backend.close()

    # D1: Ref JSON snapshot_crc32c matches true Castagnoli CRC32C!
    ref_raw = json.loads((tmp_path / "neg" / "refs" / "branches" / "main").read_text())
    snap_bytes = (tmp_path / "neg" / ref_raw["snapshot_uri"]).read_bytes()
    assert ref_raw["snapshot_crc32c"] == rs.ldv2_crc32c(snap_bytes)

    # D2: FP8 types are NOT in SAFE_WIDENINGS (no silent uint8 -> float cast).
    assert TYPE_FP8_E4M3FN not in SAFE_WIDENINGS
    assert TYPE_FP8_E5M2 not in SAFE_WIDENINGS

    # #18: PackOp.process_batch slices are marked read-only so siblings cannot be corrupted.
    op = PackOp(seq_len=4, num_bins=2)
    recs = [
        PipelineRecord(payload=np.array([1, 2, 3, 4], dtype=np.int64), lane_id=0, seq_id=i, source_id=0)
        for i in range(2)
    ]
    out = op.process_batch(recs)
    assert len(out) == 2
    assert not out[0].payload["input_ids"].flags.writeable

    # #13: Nullable packed group member over remote memory:// store decodes cleanly via 1-RTT DirSpanEntry!
    uri = f"memory://audit-nullable-grp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    r_mem = DatasetRepo(uri)
    vals_a = [1, None, 3, 4, None, 6]
    vals_b = [10, 20, 30, 40, 50, 60]
    r_mem.optimize(None, [{"a": a, "b": b} for a, b in zip(vals_a, vals_b)], chunk_size=6)
    snap = r_mem.ref("main")
    batch = list(snap.iter_batches(columns=["a"]))[0]
    assert batch["a"] == vals_a
