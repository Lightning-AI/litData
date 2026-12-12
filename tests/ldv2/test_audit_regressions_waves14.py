# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Regression tests for Waves 1-4 correctness audit findings and H200 uint32 direct-tensor fix."""

from __future__ import annotations

import io
import json
import os
import pickle
import queue
import struct
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from litdata._rust import require_ldv2_rs
from litdata.ldv2 import DatasetRepo, col
from litdata.ldv2.exceptions import SchemaEvolutionError
from litdata.ldv2.stream import Ldv2FastWorkerIter, _SharedReaderPool
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    SAFE_WIDENINGS,
    TYPE_F32,
    TYPE_F64,
    TYPE_FP8_E4M3FN,
    TYPE_FP8_E5M2,
    default_value_to_zone_map,
    infer_and_pack_columns,
)
from litdata.pipeline.packing import PackOp
from litdata.pipeline.types import PipelineRecord
from litdata.processing.data_processor import _checkpoint_config_filename
from litdata.processing.writer_backend import V2ChunkSink, cleanup_v2_staging
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.decoders import FusedJPEGDecoder, _retire_thread_counter
from litdata.streaming.item_loader import TokensLoader
from litdata.streaming.pinned_ring import PinnedBatchRing, infer_spec_from_batch
from litdata.streaming.resolver import Dir
from litdata.utilities.keys_index import _polars_cloud_paths_and_options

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


def test_wave2_decoders_lockfree_retire_fork_safety_and_negative_native_rc() -> None:
    """Wave 2: lock-free _retire_thread_counter, race-free fork lock reset, and negative native rc error."""
    dec = FusedJPEGDecoder(16, mode="rrc", layout="HWC", seed=42)
    _ = dec._next_seed(None)
    rgen = dec._reset_gen
    cell = [7]

    # Must NOT self-deadlock when weakref.finalize invokes _retire_thread_counter while _counter_lock is held.
    with dec._counter_lock:
        _retire_thread_counter(weakref.ref(dec), cell, rgen)
    assert dec._counter == 8
    assert cell[0] == 0

    # Concurrent _ensure_fork_safe_counter_lock() after PID change must return one single shared lock.
    dec_fork = FusedJPEGDecoder(16, mode="rrc", layout="HWC", seed=42)
    dec_fork._pid = -1
    barrier = threading.Barrier(4)
    seen_locks: list[threading.Lock] = []
    seen_mu = threading.Lock()

    def _grab_lock() -> None:
        barrier.wait()
        _, lk = dec_fork._ensure_fork_safe_counter_lock()
        with seen_mu:
            seen_locks.append(lk)

    threads = [threading.Thread(target=_grab_lock) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(seen_locks) == 4
    assert all(lk is seen_locks[0] for lk in seen_locks)
    assert dec_fork._pid == os.getpid()

    # Native batch helper returning negative error code (-1) must raise RuntimeError in both batch methods.
    class _FailingNativeLib:
        def decode_jpeg_batch(self, *args: object) -> int:
            return -1

    dec_err = FusedJPEGDecoder(16, mode="center", layout="HWC", seed=42)
    dec_err._lib = _FailingNativeLib()
    dst = torch.zeros((2, 16, 16, 3), dtype=torch.uint8)
    jpg = _make_jpeg_bytes(16, 16)
    with pytest.raises(RuntimeError, match="error code -1"):
        dec_err.decode_batch_into([jpg, jpg], dst)

    arr = np.frombuffer(jpg, dtype=np.uint8)
    ptrs = np.array([arr.ctypes.data, arr.ctypes.data], dtype=np.uintp)
    lens = np.array([arr.size, arr.size], dtype=np.uintp)
    with pytest.raises(RuntimeError, match="error code -1"):
        dec_err.decode_batch_ptrs_into(ptrs, lens, 2, dst)


def test_wave2_writer_backend_node_scoped_cleanup_and_key_id_zero(tmp_path: Path) -> None:
    """Wave 2: node-scoped cleanup_v2_staging preserves peer node files; key_id == 0 resolves DEK."""
    out_dir = Dir(path=str(tmp_path / "staged"))
    store = DatasetRepo(out_dir)._get_store()
    run_id = "run-multinode"
    files = [
        f"staging/{run_id}/node-0000-worker-000000.manifest.json",
        f"staging/{run_id}/node-0000-worker-000001.checkpoint.json",
        f"staging/{run_id}/node-0000.ready",
        f"staging/{run_id}/node-0001-worker-000002.manifest.json",
        f"staging/{run_id}/node-0001.ready",
    ]
    for rel in files:
        store.put(rel, b"{}", False)

    cleanup_v2_staging(output_dir=out_dir, run_id=run_id, node_rank=0)
    listed = json.loads(store.list_prefix(f"staging/{run_id}/"))
    remaining = {it["path"] for it in listed}
    assert remaining == {
        f"staging/{run_id}/node-0001-worker-000002.manifest.json",
        f"staging/{run_id}/node-0001.ready",
    }

    # key_id == 0 is falsy in Python; V2ChunkSink must still resolve dek from self._dek_map.
    captured: dict[str, Any] = {}

    class _CaptureStore:
        def is_local(self) -> bool:
            return True

        def write_and_put_chunk(
            self, chunk_rel: str, rust_cols: Any, opts_json: str, dek: Any, *, async_upload: bool = False
        ) -> str:
            captured["opts"] = json.loads(opts_json)
            captured["dek"] = dek
            return json.dumps({"chunk_uuid_hex": captured["opts"]["chunk_uuid_hex"], "num_rows": 1})

    fake_dek = b"\x22" * 32
    enc_dir = tmp_path / "key0"
    sink = V2ChunkSink(
        cache_dir=str(enc_dir),
        output_dir=Dir(path=str(enc_dir)),
        rank=0,
        chunk_size=1,
        chunk_bytes=None,
    )
    sink._dek_map = {0: fake_dek}
    sink._key_id = 0
    sink._repo._get_store = lambda: _CaptureStore()  # type: ignore[method-assign]
    sink[0] = {"x": 42}
    sink._flush_chunk()
    assert captured["opts"]["key_id"] == 0
    assert captured["dek"] == fake_dek


def test_wave2_checkpoint_config_filename_and_keys_index_scheme_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2: per-node checkpoint config filename and Polars gcs:// / azure:// normalization."""
    monkeypatch.setenv("DATA_OPTIMIZER_NUM_NODES", "1")
    monkeypatch.setenv("DATA_OPTIMIZER_NODE_RANK", "0")
    assert _checkpoint_config_filename() == "config.json"

    monkeypatch.setenv("DATA_OPTIMIZER_NUM_NODES", "4")
    monkeypatch.setenv("DATA_OPTIMIZER_NODE_RANK", "2")
    assert _checkpoint_config_filename() == "config-node-2.json"

    gs_paths, gs_opts = _polars_cloud_paths_and_options(
        ["gcs://my-bucket/ds/keys/shard-00000.parquet"], {"google_service_account": "fake-sa"}
    )
    assert gs_paths == ["gs://my-bucket/ds/keys/shard-00000.parquet"]
    assert gs_opts == {"google_service_account": "fake-sa"}

    az_paths, az_opts = _polars_cloud_paths_and_options(
        ["azure://my-container/ds/keys/shard-00000.parquet"], {"account_name": "acct"}
    )
    assert az_paths == ["az://my-container/ds/keys/shard-00000.parquet"]
    assert az_opts == {"account_name": "acct"}


def test_wave2_dataset_update_preserves_compression_codecs(tmp_path: Path) -> None:
    """Wave 2: dataset_update() preserves per-column compression codecs when rewriting LDV2 chunks."""
    pytest.importorskip("polars")
    from litdata.streaming.dataset_update import dataset_update
    from litdata.utilities.keys_index import write_keys_store

    ds_dir = str(tmp_path / "compressed_upd")
    repo = DatasetRepo(ds_dir)
    rows = [{"id": i, "text": f"payload-{i}-" + ("abc" * 40)} for i in range(8)]
    repo.optimize(None, rows, chunk_size=8, codecs={"id": (3, 3), "text": (3, 5)})
    write_keys_store(ds_dir, [f"k-{i}" for i in range(8)], num_shards=1)

    with dataset_update(ds_dir) as upd:
        upd["k-2"] = {"id": 2, "text": "updated-" + ("xyz" * 40)}
        upd.commit()

    snap = DatasetRepo(ds_dir).branch("main").snapshot()
    ent = snap._load_base_page(0)[0]
    spans = ent.get("spans") or []
    assert spans
    codecs_found = {(int(sp["codec_id"]), int(sp["codec_param"])) for sp in spans}
    assert (3, 5) in codecs_found


def test_wave2_merge_v2_datasets_fails_before_copying_on_deleted_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2: _merge_v2_datasets() validates deleted-row commit support BEFORE copying any chunks."""
    from litdata.ldv2.branch import Branch
    from litdata.processing.functions import _merge_v2_datasets

    in_dir = tmp_path / "in_del"
    out_dir = tmp_path / "out_del"
    repo = DatasetRepo(str(in_dir))
    repo.optimize(None, [{"x": i} for i in range(4)], chunk_size=4)

    orig_snapshot = Branch.snapshot

    def _snapshot_with_deleted(self: Any) -> Any:
        snap = orig_snapshot(self)
        snap._root["meta"]["total_deleted_rows"] = 1
        return snap

    def _no_deleted_rows_commit(
        self: Any,
        dir_entries: list[dict[str, Any]],
        schema_descs: list[dict[str, Any]],
        *,
        branch: str = "main",
        mode: str = "create",
        message: str = "",
        pytree_spec_json: str = "{}",
    ) -> Any:
        raise AssertionError("commit_prewritten_chunks should not be reached")

    monkeypatch.setattr(Branch, "snapshot", _snapshot_with_deleted)
    monkeypatch.setattr(DatasetRepo, "commit_prewritten_chunks", _no_deleted_rows_commit)
    with pytest.raises(NotImplementedError, match="delete-vector commit support"):
        _merge_v2_datasets([Dir(path=str(in_dir))], Dir(path=str(out_dir)), max_workers=1)

    assert not (out_dir / "chunks").exists()
    assert not (out_dir / "deletes").exists()


def test_wave2_ldv2_empty_list_append_rejected(tmp_path: Path) -> None:
    """Wave 2: empty list [] cannot append onto an int64 column."""
    repo = DatasetRepo(str(tmp_path / "empty_list_append"))
    repo.optimize(None, [{"x": 1}, {"x": 2}], chunk_size=2)
    with pytest.raises(SchemaEvolutionError):
        repo.branch("main").append([{"x": []}])


def test_wave2_ldv2_nan_default_zone_map_not_falsely_pruned() -> None:
    """Wave 2: default_value_to_zone_map NaN must NOT falsely prune ~(NaN > 0.0)."""
    for ltype, fmt in ((TYPE_F32, "<f"), (TYPE_F64, "<d")):
        nan_col_meta = {
            "logical_column_id": 1,
            "logical_type_id": ltype,
            "flags": COL_SCHEMA_FLAG_HAS_DEFAULT,
            "default_value_bytes": list(struct.pack(fmt, float("nan"))),
        }
        zm = default_value_to_zone_map(nan_col_meta)
        zm_map = {"x": zm} if zm is not None else {}
        assert (~(col("x") > 0.0)).zone_map_can_prune(zm_map, rs.ldv2_zone_map_can_prune) is False


def test_wave2_ldv2_fast_worker_iter_pickle_at_shard_boundary(tmp_path: Path) -> None:
    """Wave 2: Ldv2FastWorkerIter pickle at shard boundary preserves remaining buffered rows."""
    repo = DatasetRepo(str(tmp_path / "pkl_boundary"))
    repo.optimize(None, [{"id": i} for i in range(128)], chunk_size=64)
    ds = StreamingDataset(str(tmp_path / "pkl_boundary"), shuffle=False)
    try:
        iter(ds)
        wi = ds._backend._worker_iter
        assert isinstance(wi, Ldv2FastWorkerIter)
        # First __next__() fills _micro_buf with all 64 rows of shard 0 (_row_pos == _row_len == 64).
        first = next(wi)
        assert first["id"] == 0
        assert wi._row_pos == wi._row_len
        restored = pickle.loads(pickle.dumps(wi))  # noqa: S301
        got_ids = [first["id"], *(r["id"] for r in restored)]
        assert got_ids == list(range(128))
    finally:
        ds._backend.close()


def test_wave2_ldv2_snapshot_fill_missing_col_preserves_empty_string_default(tmp_path: Path) -> None:
    """Wave 2: Snapshot._fill_missing_col preserves empty string '' default (not None)."""
    repo = DatasetRepo(str(tmp_path / "empty_str_default"))
    repo.optimize(None, [{"id": i} for i in range(20)], chunk_size=10)
    s_sc = repo.branch("main").add_columns(
        lambda b: {"tag": [f"t{i}" for i in b["id"]]},
        input_columns=["id"],
        layer="tag_layer",
        chunk_indices=[1],
    )
    s_copy = repo.snapshot(s_sc.id)
    tag_col = next(c for c in s_copy._root["schema"]["columns"] if c["name"] == "tag")
    tag_col["flags"] = int(tag_col["flags"]) | COL_SCHEMA_FLAG_HAS_DEFAULT
    tag_col["default_value_bytes"] = []
    got = s_copy.take([0, 5, 10, 15], columns=["id", "tag"])
    assert got["tag"] == ["", "", "t10", "t15"]


def test_wave3_bitpack_all_null_and_dataset_update_var_tensor_promotion(tmp_path: Path) -> None:
    """Wave 3: CODEC_BITPACK stays valid across all-null chunks, value widening, and fixed->var tensor promotion."""
    pytest.importorskip("polars")
    from litdata.ldv2.types import CODEC_BITPACK
    from litdata.streaming.dataset_update import dataset_update
    from litdata.utilities.keys_index import write_keys_store

    # 1. All-null chunk on a CODEC_BITPACK column must not fail Rust validate_column_codec.
    all_null_dir = str(tmp_path / "bitpack_all_null")
    DatasetRepo(all_null_dir).optimize(
        None,
        [{"x": None}, {"x": 7}],
        chunk_size=1,
        codecs={"x": (CODEC_BITPACK, 0)},
    )
    snap_null = DatasetRepo(all_null_dir).branch("main").snapshot()
    assert snap_null.take([0, 1], columns=["x"])["x"] == [None, 7]

    # 2. dataset_update() rewriting a BITPACK fixed-tensor chunk to var-tensor and widening scalar range.
    ds_dir = str(tmp_path / "bitpack_upd")
    rows = [
        {"id": 1, "tok": np.arange(8, dtype=np.int32)},
        {"id": 2, "tok": np.arange(8, 16, dtype=np.int32)},
    ]
    DatasetRepo(ds_dir).optimize(
        None,
        rows,
        chunk_size=2,
        codecs={"id": (CODEC_BITPACK, 8), "tok": (CODEC_BITPACK, 8)},
    )
    write_keys_store(ds_dir, ["k-0", "k-1"], num_shards=1)

    with dataset_update(ds_dir) as upd:
        # Widen id beyond 8-bit fixed bitpack AND change tok shape to trigger FIXED_TENSOR -> VAR_TENSOR.
        upd["k-0"] = {"id": 100_000, "tok": np.arange(12, dtype=np.int32)}
        upd.commit()

    snap = DatasetRepo(ds_dir).branch("main").snapshot()
    out = snap.take([0, 1], columns=["id", "tok"])
    assert out["id"] == [100_000, 2]
    assert np.array_equal(out["tok"][0], np.arange(12, dtype=np.int32))
    assert np.array_equal(out["tok"][1], np.arange(8, 16, dtype=np.int32))


def test_wave3_multinode_checkpoint_cleanup_and_save_config_exist_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 3: non-final nodes must not delete peer .checkpoints/, and _save_current_config tolerates existing dir."""
    from litdata.processing.data_processor import DataChunkRecipe, DataProcessor

    out_dir = tmp_path / "mn_cp"
    cp_dir = out_dir / ".checkpoints"
    cp_dir.mkdir(parents=True)
    peer_cfg = cp_dir / "config-node-1.json"
    peer_cfg.write_text('{"num_workers": 1, "workers_user_items": [[2]]}', encoding="utf-8")

    # _save_current_config with pre-existing .checkpoints/ succeeds (exist_ok=True).
    monkeypatch.setenv("DATA_OPTIMIZER_NUM_NODES", "2")
    monkeypatch.setenv("DATA_OPTIMIZER_NODE_RANK", "0")
    dp = DataProcessor(input_dir=str(tmp_path), output_dir=str(out_dir), num_workers=1, use_checkpoint=True)
    dp._save_current_config([[1]])
    assert (cp_dir / "config-node-0.json").exists()
    assert peer_cfg.exists()

    # Non-final node (rank 0 of 2) finishing run() must NOT delete peer checkpoints.
    class _NoOpRecipe(DataChunkRecipe):
        def prepare_structure(self, input_dir: Any) -> list[int]:
            return [1, 2]

        def prepare_item(self, item_metadata: Any) -> dict[str, int]:
            return {"x": int(item_metadata)}

        def _done(self, size: Any, delete_cached_files: Any, output_dir: Any) -> None:
            return None

    dp2 = DataProcessor(
        input_dir=str(tmp_path), output_dir=str(out_dir), num_workers=1, use_checkpoint=True, weights=[1, 1]
    )
    monkeypatch.setattr(dp2, "_create_process_workers", lambda *a, **kw: None)
    monkeypatch.setattr(dp2, "_start_chunk_writers", lambda *a, **kw: None)
    monkeypatch.setattr(dp2, "_start_node_io_pools", lambda *a, **kw: None)
    monkeypatch.setattr(dp2, "_start_node_work_queue", lambda *a, **kw: None)
    dp2.run(_NoOpRecipe(chunk_size=1))
    assert peer_cfg.exists(), "non-final node must not wipe peer .checkpoints/"

    # Final coordinator node (rank 1 of 2) cleans up .checkpoints/ after _done().
    monkeypatch.setenv("DATA_OPTIMIZER_NODE_RANK", "1")
    dp3 = DataProcessor(
        input_dir=str(tmp_path), output_dir=str(out_dir), num_workers=1, use_checkpoint=True, weights=[1, 1]
    )
    monkeypatch.setattr(dp3, "_create_process_workers", lambda *a, **kw: None)
    monkeypatch.setattr(dp3, "_start_chunk_writers", lambda *a, **kw: None)
    monkeypatch.setattr(dp3, "_start_node_io_pools", lambda *a, **kw: None)
    monkeypatch.setattr(dp3, "_start_node_work_queue", lambda *a, **kw: None)
    dp3.run(_NoOpRecipe(chunk_size=1))
    assert not cp_dir.exists(), "final coordinator node should clean up .checkpoints/ after barrier"
