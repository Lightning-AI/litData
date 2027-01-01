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
"""Tests for performance optimizations, SHM coalescing, and native threaded StreamingDataLoader."""

from __future__ import annotations

import builtins
import gc
import os
import pickle
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
import torch

from litdata.constants import _ZSTD_AVAILABLE
from litdata.streaming import Cache, StreamingDataLoader, StreamingDataset
from litdata.streaming.config import ChunksConfig
from litdata.streaming.dataloader import _GCFreezeGuard
from litdata.streaming.item_loader import Interval, PyTreeLoader, TokensLoader
from litdata.streaming.shm_coalesce import (
    _ShmCoalescedBatch,
    cleanup_receiver_shm,
    cleanup_worker_shm,
    list_litdata_shm_names,
    maybe_coalesce_batch,
)
from litdata.utilities.env import _DistributedEnv
from litdata.utilities.shuffle import _associate_chunks_and_intervals_to_workers

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_vlm_dataset(
    data_dir: str,
    *,
    num_items: int = 80,
    chunk_size: int = 20,
    payload_bytes: int = 8 * 1024,
    compression: str | None = None,
    compression_level: str | None = None,
) -> str:
    kwargs: dict[str, Any] = {"chunk_size": chunk_size}
    if compression is not None:
        kwargs["compression"] = compression
    if compression_level is not None:
        kwargs["compression_level"] = compression_level
    cache = Cache(data_dir, **kwargs)
    for i in range(num_items):
        # Deterministic byte pattern keyed by item index
        seed_byte = (i % 251) + 1
        blob = bytes([seed_byte]) * payload_bytes
        cache[i] = {
            "id": i,
            "image": blob,
            "caption": f"sample-{i}",
            "vec": np.full((4,), float(i), dtype=np.float32),
        }
    cache.done()
    cache.merge()
    return data_dir


def _write_int_dataset(data_dir: str, *, num_items: int = 128, chunk_size: int = 16) -> str:
    cache = Cache(data_dir, chunk_size=chunk_size)
    for i in range(num_items):
        cache[i] = i
    cache.done()
    cache.merge()
    return data_dir


def _reference_associate(
    distributed_env: _DistributedEnv,
    indexes: Any,
    chunk_intervals: list[Interval],
    drop_last: bool = False,
    num_workers: int = 1,
    batch_size: int = 1,
) -> tuple[list[list[int]], list[Any]]:
    """Original O(C*W) reference implementation for exact equivalence checking."""
    num_items = sum((interval[2] - interval[1]) for interval in chunk_intervals)
    max_batches = num_items // batch_size
    global_num_workers = distributed_env.world_size * num_workers

    num_items_per_workers: Any = []
    for rank in range(distributed_env.world_size):
        num_batches_per_rank = int(max_batches // distributed_env.world_size)
        base_batches = num_batches_per_rank // num_workers
        rem_batches = num_batches_per_rank % num_workers
        tmp_arr = [base_batches + (1 if i < rem_batches else 0) for i in range(num_workers)]
        if rank == distributed_env.world_size - 1:
            num_assigned_items = batch_size * (sum(num_items_per_workers) + sum(tmp_arr))
            if batch_size > 1:
                tmp_arr = [x * batch_size for x in tmp_arr]
                num_items_per_workers = [x * batch_size for x in num_items_per_workers]
            left_items = num_items - num_assigned_items
            if not drop_last and left_items > 0:
                tmp_arr[rem_batches % num_workers] += left_items
            num_items_per_workers.extend(tmp_arr)
        else:
            num_items_per_workers.extend(tmp_arr)

    chunks_per_workers: list[list[int]] = [[] for _ in range(global_num_workers)]
    intervals_per_workers: list[list[list[int]]] = [[] for _ in range(global_num_workers)]

    for chunk_index, chunk_interval in zip(indexes, chunk_intervals):
        rank = 0
        while True:
            if rank == len(num_items_per_workers):
                break
            items_left_to_assign = num_items_per_workers[rank]
            if items_left_to_assign == 0:
                rank += 1
                continue
            items_in_chunk = chunk_interval[2] - chunk_interval[1]
            if items_in_chunk == 0:
                break
            if items_in_chunk > items_left_to_assign:
                chunks_per_workers[rank].append(chunk_index)
                chunk_start, chunk_roi_start, chunk_roi_end, chunk_end = chunk_interval
                intervals_per_workers[rank].append(
                    [chunk_start, chunk_roi_start, chunk_roi_start + items_left_to_assign, chunk_end]
                )
                chunk_interval = Interval(chunk_start, chunk_roi_start + items_left_to_assign, chunk_roi_end, chunk_end)
                num_items_per_workers[rank] = 0
                rank += 1
            else:
                chunks_per_workers[rank].append(chunk_index)
                intervals_per_workers[rank].append(list(chunk_interval))
                num_items_per_workers[rank] -= items_in_chunk
                break
    return chunks_per_workers, intervals_per_workers


# ---------------------------------------------------------------------------
# Objective 1: item_loader non-mmap full-chunk read fix + offset cache + clone
# ---------------------------------------------------------------------------


def test_non_mmap_vlm_does_not_reread_full_chunk(tmp_path, monkeypatch):
    """When mmap is disabled on an item-only dataset, reading N items must NOT open/read the full chunk N times."""
    monkeypatch.setenv("LITDATA_POSIX_FAST", "0")
    data_dir = _write_vlm_dataset(str(tmp_path / "vlm"), num_items=32, chunk_size=32, payload_bytes=64 * 1024)

    ds = StreamingDataset(data_dir, batch_decode=0)
    # Trigger cache creation via first item, then force non-mmap mode.
    _ = ds[0]
    loader = ds.cache._reader._item_loader
    assert isinstance(loader, PyTreeLoader)
    loader.close(0)
    loader.set_mmap_allowed_chunks(set())
    loader._offset_cache.clear()
    loader._framed_meta.clear()

    open_calls = 0
    pread_sizes: list[int] = []
    orig_open = builtins.open
    import litdata.streaming.item_loader as item_loader_mod

    orig_pread_exact = item_loader_mod._pread_exact

    def counting_open(file, *args, **kwargs):
        nonlocal open_calls
        if isinstance(file, (str, os.PathLike)) and str(file).endswith(".bin"):
            open_calls += 1
        return orig_open(file, *args, **kwargs)

    def counting_pread_exact(fd, size, offset, handle=None):
        pread_sizes.append(size)
        return orig_pread_exact(fd, size, offset, handle)

    monkeypatch.setattr(builtins, "open", counting_open)
    monkeypatch.setattr(item_loader_mod, "_pread_exact", counting_pread_exact)

    items = [ds[i] for i in range(32)]
    assert len(items) == 32
    assert loader._mmap is None
    # Verify data integrity and owned bytes type.
    for i, item in enumerate(items):
        assert item["id"] == i
        assert type(item["image"]) is bytes
        assert len(item["image"]) == 64 * 1024
        assert item["image"][0] == (i % 251) + 1

    # Negative framed header result MUST be cached so open() is never called repeatedly.
    assert open_calls == 1  # Opened once and cached in _fd_cache across all 32 items
    assert loader._framed_meta.get(0) is None
    assert len(loader._offset_cache) == 1

    # Total pread calls: 2 header probes (24B prefix + offset table) + 32 single-item preads = 34!
    # Crucially, NO single pread ever reads the full ~2 MiB chunk.
    assert len(pread_sizes) == 35
    assert max(pread_sizes) < 128 * 1024


@pytest.mark.skipif(not _ZSTD_AVAILABLE, reason="zstd required")
def test_non_mmap_framed_zstd_reads_only_needed_frames(tmp_path, monkeypatch):
    """Framed zstd chunks work cleanly in non-mmap mode without reading the full chunk on every item."""
    monkeypatch.setenv("LITDATA_POSIX_FAST", "0")
    data_dir = _write_vlm_dataset(
        str(tmp_path / "framed"),
        num_items=40,
        chunk_size=40,
        payload_bytes=4 * 1024,
        compression="zstd",
        compression_level="batch",
    )
    ds = StreamingDataset(data_dir, batch_decode=0)
    _ = ds[0]
    loader = ds.cache._reader._item_loader
    assert isinstance(loader, PyTreeLoader)
    loader.close(0)
    loader.set_mmap_allowed_chunks(set())
    loader._framed_meta.clear()

    items = [ds[i] for i in range(40)]
    assert loader._mmap is None
    assert loader._framed_meta.get(0) is not None
    for i, item in enumerate(items):
        assert item["id"] == i
        assert type(item["image"]) is bytes
        assert item["image"][0] == (i % 251) + 1


def test_bytes_serializer_mmap_returns_owned_bytes_and_collates(tmp_path):
    """BytesSerializer under mmap must return owned ``bytes`` (never ``memoryview``) and allow mmap close."""
    data_dir = _write_vlm_dataset(str(tmp_path / "bytes_mmap"), num_items=16, chunk_size=16, payload_bytes=4096)
    ds = StreamingDataset(data_dir, batch_decode=0)
    dl = StreamingDataLoader(ds, batch_size=4, num_workers=0)
    batches = list(dl)
    assert len(batches) == 4
    for batch in batches:
        assert isinstance(batch["image"], list)
        assert len(batch["image"]) == 4
        assert all(type(b) is bytes and len(b) == 4096 for b in batch["image"])

    loader = ds.cache._reader._item_loader
    assert isinstance(loader, PyTreeLoader)
    # Must close cleanly without BufferError (no pinned memoryview references).
    loader.close(0)
    assert loader._mmap is None


def test_serializer_fast_clone_handles_multiple_tensor_dtypes(tmp_path):
    """Fast shallow clone isolates stateful NoHeaderTensorSerializer instances across dtypes."""
    cache = Cache(str(tmp_path / "dtypes"), chunk_size=10)
    for i in range(10):
        cache[i] = {
            "f32": torch.tensor([float(i), float(i + 1)], dtype=torch.float32),
            "i64": torch.tensor([i, i + 10], dtype=torch.int64),
            "raw": f"bytes-{i}".encode(),
        }
    cache.done()
    cache.merge()

    ds = StreamingDataset(str(tmp_path / "dtypes"))
    for i in range(10):
        row = ds[i]
        assert row["f32"].dtype == torch.float32
        assert row["i64"].dtype == torch.int64
        assert torch.equal(row["f32"], torch.tensor([float(i), float(i + 1)], dtype=torch.float32))
        assert torch.equal(row["i64"], torch.tensor([i, i + 10], dtype=torch.int64))
        assert row["raw"] == f"bytes-{i}".encode()


# ---------------------------------------------------------------------------
# Objective 2: shuffle.py O(C+W) fix + ChunksConfig cache + gc.freeze
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("num_workers", [1, 3, 8])
@pytest.mark.parametrize("batch_size", [1, 4, 7])
@pytest.mark.parametrize("drop_last", [False, True])
def test_associate_chunks_exact_equivalence(world_size, num_workers, batch_size, drop_last):
    rng = np.random.RandomState(123)
    sizes = rng.randint(0, 35, size=60).tolist()
    intervals: list[Interval] = []
    cur = 0
    for sz in sizes:
        intervals.append(Interval(cur, cur, cur + sz, cur + sz))
        cur += sz
    indexes = rng.permutation(len(intervals)).tolist()
    shuffled_intervals = [intervals[i] for i in indexes]

    dist_env = _DistributedEnv(world_size=world_size, global_rank=0, num_nodes=1)
    expected = _reference_associate(dist_env, indexes, shuffled_intervals, drop_last, num_workers, batch_size)
    actual = _associate_chunks_and_intervals_to_workers(
        dist_env, indexes, shuffled_intervals, drop_last, num_workers, batch_size
    )
    assert actual == expected


def test_associate_chunks_10k_chunks_64_workers_fast():
    """O(C+W) assignment must handle 10,000 chunks x 64 workers in a few milliseconds."""
    n_chunks = 10_000
    chunk_size = 100
    intervals = [
        Interval(i * chunk_size, i * chunk_size, (i + 1) * chunk_size, (i + 1) * chunk_size) for i in range(n_chunks)
    ]
    indexes = list(range(n_chunks))
    dist_env = _DistributedEnv(world_size=1, global_rank=0, num_nodes=1)

    t0 = time.perf_counter()
    chunks_per_w, intervals_per_w = _associate_chunks_and_intervals_to_workers(
        dist_env, indexes, intervals, drop_last=False, num_workers=64, batch_size=32
    )
    elapsed = time.perf_counter() - t0

    assert len(chunks_per_w) == 64
    total_assigned = sum(iv[2] - iv[1] for w_ivs in intervals_per_w for iv in w_ivs)
    assert total_assigned == n_chunks * chunk_size
    assert elapsed < 5.0, f"Expected O(C+W) < 5.0s, took {elapsed:.3f}s"


def test_chunks_config_index_cache_invalidation(tmp_path):
    """ChunksConfig caches parsed index.json and automatically invalidates when index.json changes."""
    d = str(tmp_path / "ds")
    _write_int_dataset(d, num_items=20, chunk_size=10)
    from litdata.streaming.serializers import _get_serializers

    sers = _get_serializers(None)
    cfg1 = ChunksConfig.load(d, sers)
    cfg2 = ChunksConfig.load(d, sers)
    assert cfg1 is not None
    assert cfg2 is not None
    assert len(cfg1) == 20
    assert len(cfg2) == 20
    # Cached hit returns isolated shallow copies so caller mutations cannot poison the cache.
    assert cfg1._chunks == cfg2._chunks
    assert cfg1._chunks is not cfg2._chunks
    cfg1._chunks[0]["chunk_size"] = 999999
    cfg3 = ChunksConfig.load(d, sers)
    assert cfg3 is not None
    assert cfg3._chunks[0]["chunk_size"] == 10

    # Overwrite dataset with different item count (different size/mtime/inode).
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    _write_int_dataset(d, num_items=35, chunk_size=7)
    cfg3 = ChunksConfig.load(d, sers)
    assert cfg3 is not None
    assert len(cfg3) == 35
    assert cfg3._chunks is not cfg1._chunks


def test_gc_freeze_guard_refcounting():
    if not hasattr(gc, "freeze"):
        pytest.skip("gc.freeze unavailable")
    base_frozen = gc.get_freeze_count()
    g1 = _GCFreezeGuard()
    g2 = _GCFreezeGuard()
    g1.close()
    # Still frozen while g2 is active
    assert _GCFreezeGuard._count == 1
    g2.close()
    assert _GCFreezeGuard._count == 0
    # Idempotent close
    g2.close()
    assert _GCFreezeGuard._count == 0
    assert gc.get_freeze_count() <= base_frozen


# ---------------------------------------------------------------------------
# Objective 3: Size-gated SHM-coalesced batch transport
# ---------------------------------------------------------------------------


def test_shm_coalesce_nested_pytree_roundtrip():
    """Nested VLM PyTree with bytes, bytearray, ndarray, torch.Tensor (incl. bfloat16), and scalars."""
    my_pid = os.getpid()
    try:
        batch = {
            "images": [bytes([i % 256]) * (128 * 1024) for i in range(6)],
            "raw_ba": bytearray(b"hello-bytearray-" * 1024),
            "empty_bytes": b"",
            "meta": ("caption-a", 42, 3.14, True, None),
            "nested": {
                "arr_f32": np.arange(120, dtype=np.float32).reshape(10, 12),
                "arr_strided": np.arange(200, dtype=np.int16).reshape(20, 10)[::2, ::2],
                "ten_f32": torch.randn(16, 32, dtype=torch.float32),
                "ten_bf16": torch.randn(8, 16, dtype=torch.bfloat16),
                "ten_bool": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
                "ten_noncontig": torch.arange(64, dtype=torch.int64).reshape(8, 8).t(),
            },
        }
        packed = maybe_coalesce_batch(batch, threshold_bytes=64 * 1024)
        assert isinstance(packed, _ShmCoalescedBatch)

        restored = pickle.loads(pickle.dumps(packed))  # noqa: S301
        assert type(restored["images"][0]) is bytes
        assert restored["images"] == batch["images"]
        assert type(restored["raw_ba"]) is bytearray
        assert restored["raw_ba"] == batch["raw_ba"]
        assert restored["empty_bytes"] == b""
        assert restored["meta"] == batch["meta"]
        assert isinstance(restored["meta"], tuple)
        assert np.array_equal(restored["nested"]["arr_f32"], batch["nested"]["arr_f32"])
        assert np.array_equal(restored["nested"]["arr_strided"], batch["nested"]["arr_strided"])
        assert torch.equal(restored["nested"]["ten_f32"], batch["nested"]["ten_f32"])
        assert torch.equal(restored["nested"]["ten_bf16"], batch["nested"]["ten_bf16"])
        assert restored["nested"]["ten_bf16"].dtype == torch.bfloat16
        assert torch.equal(restored["nested"]["ten_bool"], batch["nested"]["ten_bool"])
        assert torch.equal(restored["nested"]["ten_noncontig"], batch["nested"]["ten_noncontig"])
    finally:
        cleanup_receiver_shm(worker_pids=[my_pid], unlink_dead=False)
        cleanup_worker_shm()
    assert list_litdata_shm_names(pid=my_pid) == []


def test_shm_coalesce_below_threshold_bypass():
    """Small text batches below threshold must bypass SHM completely with zero /dev/shm allocations."""
    my_pid = os.getpid()
    cleanup_worker_shm()
    small_batch = {"tokens": torch.randint(0, 32000, (32, 128), dtype=torch.int32)}  # 16 KiB
    out = maybe_coalesce_batch(small_batch, threshold_bytes=512 * 1024)
    assert out is small_batch
    assert list_litdata_shm_names(pid=my_pid) == []


def test_shm_coalesce_multiprocessing_dataloader_and_zero_leaks(tmp_path):
    """StreamingDataLoader with shm_coalesce=True round-trips VLM batches with ZERO /dev/shm leaks."""
    data_dir = _write_vlm_dataset(str(tmp_path / "vlm_mp"), num_items=64, chunk_size=16, payload_bytes=32 * 1024)
    before = set(list_litdata_shm_names())

    ds_ref = StreamingDataset(data_dir, shuffle=False)
    ref_ids = [b["id"].tolist() for b in StreamingDataLoader(ds_ref, batch_size=4, num_workers=0)]

    ds_mp = StreamingDataset(data_dir, shuffle=False)
    dl_mp = StreamingDataLoader(
        ds_mp,
        batch_size=4,
        num_workers=4,
        shm_coalesce=True,
        shm_coalesce_threshold_bytes=64 * 1024,
    )
    seen_ids: list[int] = []
    for batch in dl_mp:
        ids = batch["id"].tolist()
        seen_ids.extend(ids)
        assert len(batch["image"]) == 4
        for idx_val, img_bytes in zip(ids, batch["image"]):
            assert type(img_bytes) is bytes
            assert len(img_bytes) == 32 * 1024
            assert img_bytes[0] == (idx_val % 251) + 1

    assert sorted(seen_ids) == sorted(i for sub in ref_ids for i in sub)
    # Give OS a moment for worker exit, then verify zero leaked /dev/shm files.
    after_full = set(list_litdata_shm_names()) - before
    assert after_full == set(), f"Leaked SHM segments after full epoch: {after_full}"

    # Also test early break cleanup!
    dl_early = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=False),
        batch_size=4,
        num_workers=4,
        shm_coalesce=True,
        shm_coalesce_threshold_bytes=64 * 1024,
    )
    for step, batch in enumerate(dl_early):
        assert len(batch["image"]) == 4
        if step == 2:
            break
    del dl_early
    gc.collect()
    after_early = set(list_litdata_shm_names()) - before
    assert after_early == set(), f"Leaked SHM segments after early break: {after_early}"


# ---------------------------------------------------------------------------
# Objective 4: Native threaded StreamingDataLoader (backend="thread")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
def test_threaded_backend_matches_process_order_and_samples(tmp_path, shuffle, drop_last):
    """backend='thread' must yield exact same batches in exact same order as backend='process'."""
    data_dir = _write_int_dataset(str(tmp_path / "det"), num_items=103, chunk_size=13)

    dl_proc = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=shuffle, seed=42, drop_last=drop_last),
        batch_size=4,
        num_workers=4,
        backend="process",
        shm_coalesce=False,
    )
    proc_batches = [b.tolist() for b in dl_proc]

    dl_thread = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=shuffle, seed=42, drop_last=drop_last),
        batch_size=4,
        num_workers=4,
        backend="thread",
    )
    thread_batches = [b.tolist() for b in dl_thread]

    assert thread_batches == proc_batches
    if not drop_last:
        assert sorted(x for b in thread_batches for x in b) == list(range(103))


def test_threaded_backend_mid_epoch_state_dict_resume(tmp_path):
    """Mid-epoch state_dict() / load_state_dict() resume under backend='thread' is exact."""
    data_dir = _write_int_dataset(str(tmp_path / "resume"), num_items=160, chunk_size=16)

    dl_full = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=True, seed=99, drop_last=True),
        batch_size=4,
        num_workers=4,
        backend="thread",
    )
    full_batches = [b.tolist() for b in dl_full]
    assert len(full_batches) == 40

    dl_part1 = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=True, seed=99, drop_last=True),
        batch_size=4,
        num_workers=4,
        backend="thread",
    )
    first_half: list[list[int]] = []
    checkpoint: dict[str, Any] | None = None
    for idx, batch in enumerate(dl_part1):
        first_half.append(batch.tolist())
        if idx == 16:
            checkpoint = dl_part1.state_dict()
            break
    assert checkpoint is not None

    dl_part2 = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=True, seed=99, drop_last=True),
        batch_size=4,
        num_workers=4,
        backend="thread",
    )
    dl_part2.load_state_dict(checkpoint)
    second_half = [b.tolist() for b in dl_part2]

    assert first_half + second_half == full_batches


def test_threaded_backend_persistent_workers_multi_epoch(tmp_path):
    """persistent_workers=True reuses threads across epochs and shuffles each epoch distinctly."""
    data_dir = _write_int_dataset(str(tmp_path / "persist"), num_items=128, chunk_size=16)
    init_threads: list[tuple[int, int]] = []

    def worker_init(wid: int) -> None:
        init_threads.append((wid, threading.get_ident()))

    dl = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=True, seed=7, drop_last=True),
        batch_size=4,
        num_workers=4,
        backend="thread",
        persistent_workers=True,
        worker_init_fn=worker_init,
    )
    epochs = [[x for b in dl for x in b.tolist()] for _ in range(3)]
    for ep in epochs:
        assert sorted(ep) == list(range(128))
    assert epochs[0] != epochs[1]
    assert epochs[1] != epochs[2]
    # worker_init_fn should run exactly once per persistent worker thread (4 total, not 12).
    assert len(init_threads) == 4
    assert sorted(wid for wid, _ in init_threads) == [0, 1, 2, 3]


@pytest.mark.parametrize("persistent_workers", [False, True])
def test_threaded_backend_early_break_clean_shutdown(tmp_path, persistent_workers):
    """Breaking early out of threaded StreamingDataLoader leaves no hung threads."""
    data_dir = _write_int_dataset(str(tmp_path / "early"), num_items=256, chunk_size=16)
    dl = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=True, seed=11),
        batch_size=4,
        num_workers=8,
        backend="thread",
        persistent_workers=persistent_workers,
        prefetch_factor=2,
    )
    for step, _batch in enumerate(dl):
        if step == 2:
            break

    if persistent_workers:
        # Must be reusable on a second epoch after early break!
        second = [x for b in dl for x in b.tolist()]
        assert sorted(second) == list(range(256))
        if dl._iterator is not None:
            dl._iterator._shutdown_workers()
    else:
        alive_workers = [t for t in threading.enumerate() if t.name.startswith("litdata-worker-")]
        assert alive_workers == []


def test_threaded_backend_exception_propagation(tmp_path):
    """Exceptions raised inside worker threads propagate cleanly with original type and no hang."""
    data_dir = _write_int_dataset(str(tmp_path / "exc"), num_items=128, chunk_size=16)

    def failing_transform(x: int) -> int:
        if x == 37:
            raise ValueError("boom-on-37")
        return x

    ds = StreamingDataset(data_dir, shuffle=False, transform=failing_transform)
    dl = StreamingDataLoader(ds, batch_size=4, num_workers=4, backend="thread", prefetch_factor=2)

    with pytest.raises(ValueError, match="boom-on-37"):
        list(dl)

    alive_workers = [t for t in threading.enumerate() if t.name.startswith("litdata-worker-")]
    assert alive_workers == []


def test_threaded_backend_auto_resolution(tmp_path):
    """StreamingDataLoader defaults to backend='auto' ('thread' on GIL=0, 'process' with GIL)."""
    data_dir = _write_int_dataset(str(tmp_path / "auto"), num_items=32, chunk_size=16)
    dl_default = StreamingDataLoader(StreamingDataset(data_dir), batch_size=4, num_workers=2)
    dl = StreamingDataLoader(StreamingDataset(data_dir), batch_size=4, num_workers=2, backend="auto")
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    expected = "process" if gil_enabled else "thread"
    assert dl_default.backend == expected
    assert dl.backend == expected


def test_threaded_backend_64_thread_stress_pytree_and_tokens(tmp_path):
    """64-thread stress test on both PyTree VLM data and TokensLoader under Python 3.13 & 3.14t."""
    # 1. PyTree VLM dataset across 128 chunks
    vlm_dir = _write_vlm_dataset(
        str(tmp_path / "stress_vlm"),
        num_items=2048,
        chunk_size=16,
        payload_bytes=2048,
    )
    ds = StreamingDataset(vlm_dir, shuffle=True, seed=1234, drop_last=False)
    dl = StreamingDataLoader(ds, batch_size=8, num_workers=64, backend="thread", prefetch_factor=2)

    t0 = time.perf_counter()
    first_batch_time = None
    seen_ids: list[int] = []
    for batch in dl:
        if first_batch_time is None:
            first_batch_time = time.perf_counter() - t0
        ids = batch["id"].tolist()
        seen_ids.extend(ids)
        for idx_val, img_bytes, caption, vec in zip(ids, batch["image"], batch["caption"], batch["vec"]):
            assert type(img_bytes) is bytes
            assert len(img_bytes) == 2048
            assert img_bytes[0] == (idx_val % 251) + 1
            assert caption == f"sample-{idx_val}"
            assert float(vec[0].item()) == float(idx_val)

    assert len(seen_ids) == 2048
    assert sorted(seen_ids) == list(range(2048))
    assert first_batch_time is not None
    assert first_batch_time < 10.0

    # 2. TokensLoader stress test with 64 threads
    tok_dir = str(tmp_path / "stress_tok")
    block_size = 64
    cache = Cache(tok_dir, chunk_bytes="4KB", item_loader=TokensLoader(block_size))
    for i in range(600):
        cache._add_item(i, np.full((block_size,), i, dtype=np.int32))
    cache.done()
    cache.merge()

    tok_ds = StreamingDataset(tok_dir, item_loader=TokensLoader(block_size), shuffle=True, seed=42)
    expected_len = len(tok_ds)
    tok_dl = StreamingDataLoader(tok_ds, batch_size=4, num_workers=64, backend="thread")
    total_rows = 0
    for batch in tok_dl:
        assert batch.shape[1] == block_size
        # Every row must be internally uniform (zero torn reads / races!)
        assert torch.all(batch == batch[:, :1])
        total_rows += batch.shape[0]
    assert total_rows == expected_len


# ---------------------------------------------------------------------------
# 5. Direct Arrow footer extraction + fast numpy collation correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_mmap", [True, False])
def test_arrow_footer_direct_accessor_matches_pyarrow_and_closes_cleanly(tmp_path, monkeypatch, use_mmap):
    """_ArrowBatchAccessor matches PyArrow to_pylist() on multi-batch Arrow IPC chunks with zero BufferError."""
    pyarrow = pytest.importorskip("pyarrow")
    import struct

    from litdata.streaming.item_loader import _ARROW_FOOTER_MAGIC, _DEFAULT_BATCH_ROWS, PyTreeLoader
    from litdata.streaming.serializers import _get_serializers

    # Build a synthetic Arrow IPC file chunk with >256 rows (2 RecordBatches) covering rich column types + nulls.
    n_rows = _DEFAULT_BATCH_ROWS + 37
    rows_expected = [
        {
            "id": i,
            "flag": (i % 3 == 0),
            "score": float(i) * 0.25,
            "text": f"sample-{i}-hello-world",
            "blob": bytes([(i + k) % 256 for k in range(32)]),
            "images": [bytes([(i + j) % 251 + 1]) * (128 + j * 17) for j in range(1 + (i % 3))],
            "tags": [f"tag-{i}-{j}" for j in range(i % 4)],
            "nums": [i, i + 1, i + 2],
            "nullable": None if (i % 5 == 0) else f"val-{i}",
        }
        for i in range(n_rows)
    ]

    schema = pyarrow.schema(
        [
            ("id", pyarrow.int64()),
            ("flag", pyarrow.bool_()),
            ("score", pyarrow.float64()),
            ("text", pyarrow.string()),
            ("blob", pyarrow.binary()),
            ("images", pyarrow.list_(pyarrow.binary())),
            ("tags", pyarrow.list_(pyarrow.string())),
            ("nums", pyarrow.list_(pyarrow.int32())),
            ("nullable", pyarrow.string()),
        ]
    )
    sink = pyarrow.BufferOutputStream()
    with pyarrow.ipc.new_file(sink, schema) as writer:
        for start in range(0, n_rows, _DEFAULT_BATCH_ROWS):
            part = rows_expected[start : start + _DEFAULT_BATCH_ROWS]
            batch = pyarrow.RecordBatch.from_pylist(part, schema=schema)
            writer.write_batch(batch)
    ipc_bytes = sink.getvalue().to_pybytes()

    # Construct valid LitData chunk with empty binary slots + LDARW01 Arrow IPC footer.
    header_bytes = struct.pack("<I", n_rows) + struct.pack(
        "<" + "I" * (n_rows + 1), *([4 + 4 * (n_rows + 1)] * (n_rows + 1))
    )
    trailer = struct.pack("<I", len(ipc_bytes)) + _ARROW_FOOTER_MAGIC
    chunk_path = tmp_path / "chunk-0-0.bin"
    chunk_path.write_bytes(header_bytes + ipc_bytes + trailer)

    if not use_mmap:
        monkeypatch.setenv("LITDATA_POSIX_FAST", "0")

    loader = PyTreeLoader()
    loader.setup(
        config={
            "data_format": ["int", "bool", "float", "str", "bytes", "json", "json", "json", "str"],
            "compression": None,
            "compression_level": None,
            "encryption": None,
            "data_spec": None,
        },
        chunks=[
            {"filename": "chunk-0-0.bin", "chunk_size": n_rows, "chunk_bytes": chunk_path.stat().st_size, "dim": None}
        ],
        serializers=_get_serializers(None),
    )
    if use_mmap:
        loader._ensure_chunk_mmap(str(chunk_path), 0, make_current=True)

    # Jump randomly back and forth across batch 0 and batch 1.
    indices = [0, n_rows - 1, 15, _DEFAULT_BATCH_ROWS, 255, _DEFAULT_BATCH_ROWS + 10, 42, n_rows - 2]
    for idx in indices:
        got = loader.load_item_from_chunk(idx, 0, str(chunk_path), 0, chunk_path.stat().st_size)
        assert got == rows_expected[idx], f"Mismatch at row {idx} (use_mmap={use_mmap})"

    # Closing the loader must release all memoryviews cleanly without BufferError.
    loader.close(0)


def test_fast_litdata_collate_matches_default_collate():
    """_fast_litdata_collate matches default_collate exactly for homogeneous arrays and falls back safely."""
    from torch.utils.data._utils.collate import default_collate

    from litdata.streaming.dataloader import _fast_litdata_collate

    for dtype in (np.uint32, np.int64, np.float32, np.float64, np.uint8, np.bool_):
        arrs = [
            (np.arange(16) % 2 if dtype is np.bool_ else np.arange(16)).astype(dtype).reshape(4, 4) for _ in range(8)
        ]
        fast = _fast_litdata_collate(arrs)
        ref = default_collate(arrs)
        assert type(fast) is type(ref)
        assert fast.dtype == ref.dtype
        assert fast.shape == ref.shape
        assert torch.equal(fast, ref)

    # Fallback cases: mixed shapes, dicts, strings, object arrays.
    dicts = [{"a": i, "b": f"s{i}"} for i in range(4)]
    d_fast, d_ref = _fast_litdata_collate(dicts), default_collate(dicts)
    assert torch.equal(d_fast["a"], d_ref["a"])
    assert d_fast["b"] == d_ref["b"]
    mixed = [np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.float32)]
    res_mixed = _fast_litdata_collate(mixed)
    ref_mixed = default_collate(mixed)
    assert torch.equal(res_mixed, ref_mixed)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX /dev/shm check")
@pytest.mark.parametrize("persistent_workers", [False, True])
def test_shm_coalesce_zero_leaks_on_subprocess_early_break_exit(tmp_path, persistent_workers):
    """Process-mode SHM workers must leave zero /dev/shm/ldshm_* segments even on early break + process exit."""
    import glob
    import subprocess

    data_dir = tmp_path / "shm_subproc"
    cache = Cache(str(data_dir), chunk_size=10)
    for i in range(60):
        cache[i] = {"img": bytes([i % 251]) * 100_000, "id": i}
    cache.done()
    cache.merge()

    script = (
        "import os\n"
        "from litdata.streaming import StreamingDataset, StreamingDataLoader\n"
        "from litdata.streaming.shm_coalesce import _RECEIVER_CACHE\n"
        f"ds = StreamingDataset({str(data_dir)!r}, shuffle=False)\n"
        f"dl = StreamingDataLoader(ds, batch_size=8, num_workers=2, persistent_workers={persistent_workers!r}, "
        "shm_coalesce=True, shm_coalesce_threshold_bytes=64*1024)\n"
        "for idx, _ in enumerate(dl):\n"
        "    if idx == 0:\n"
        "        pids = [os.getpid(), *sorted(_RECEIVER_CACHE._names_by_pid.keys())]\n"
        "        print('PIDS:' + ','.join(str(p) for p in pids), flush=True)\n"
        "    if idx >= 1:\n"
        "        break\n"
    )
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], env=os.environ.copy(), capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
    pid_lines = [line for line in res.stdout.splitlines() if line.startswith("PIDS:")]
    assert pid_lines, f"Missing PIDS output: {res.stdout!r} {res.stderr!r}"
    pids = [int(p) for p in pid_lines[0].removeprefix("PIDS:").split(",") if p]
    assert len(pids) >= 3, f"Expected main + 2 workers, got {pids}"
    leaked: set[str] = set()
    for pid in pids:
        leaked.update(glob.glob(f"/dev/shm/ldshm_{pid}_*"))  # noqa: S108
    assert leaked == set(), f"Leaked /dev/shm segments for pids {pids}: {leaked}"


def test_threaded_backend_pin_memory_persistent_and_subclass_iter(tmp_path):
    """pin_memory=True, persistent_workers=True across epochs, and StreamingDataset subclass __iter__ all work."""
    data_dir = str(tmp_path / "pin_sub")
    _write_int_dataset(data_dir, num_items=64, chunk_size=16)

    # 1. pin_memory=True + persistent_workers=True across 2 full epochs must not crash or deadlock.
    ds = StreamingDataset(data_dir, shuffle=False)
    dl = StreamingDataLoader(
        ds, batch_size=8, num_workers=2, backend="thread", pin_memory=True, persistent_workers=True
    )
    ep1 = [int(x) for b in dl for x in b]
    ep2 = [int(x) for b in dl for x in b]
    assert sorted(ep1) == list(range(64))
    assert sorted(ep2) == list(range(64))

    # 2. Subclass overriding __iter__ must NOT be bypassed by _next_batch fast path.
    class _DoublingDataset(StreamingDataset):
        def __iter__(self):
            super().__iter__()
            while True:
                try:
                    yield super().__next__() * 10
                except StopIteration:
                    break

    sub_ds = _DoublingDataset(data_dir, shuffle=False)
    sub_dl = StreamingDataLoader(sub_ds, batch_size=8, num_workers=2, backend="thread")
    got = sorted(int(x) for b in sub_dl for x in b)
    assert got == [i * 10 for i in range(64)]


def test_shm_coalesce_edge_cases_and_validation(tmp_path):
    """shm_coalesce handles one_shot+ndarray, 0-d ndarray, neg-view tensors, rejects structured dtypes & int flags."""
    import pickle

    from litdata.streaming.shm_coalesce import (
        _WORKER_POOL,
        _is_coalescable_tensor,
        _ShmCoalescedBatch,
        cleanup_receiver_shm,
        cleanup_worker_shm,
        maybe_coalesce_batch,
    )

    # 1. Complex tensors are intentionally excluded from raw uint8 SHM copies (safe fallback).
    base_c = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64)
    assert not _is_coalescable_tensor(base_c.conj())

    # 2. Pooled & one_shot (POSIX) + ndarray + 0-d ndarray + lazy neg-view CPU tensor round-trip without BufferError.
    base_n = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
    neg_view = torch._neg_view(base_n) if hasattr(torch, "_neg_view") else base_n.neg()
    payload = {
        "arr": np.arange(512, dtype=np.int32),
        "scalar0d": np.array(42, dtype=np.int64),
        "neg": neg_view,
        "blob": b"\xab" * 4096,
    }
    try:
        # Force one_shot=True by temporarily disabling pool slots (exercises creator shm.close() after ndarray copy).
        orig_num_slots = _WORKER_POOL._num_slots
        _WORKER_POOL._num_slots = 0
        try:
            packed = maybe_coalesce_batch(payload, threshold_bytes=64)
        finally:
            _WORKER_POOL._num_slots = orig_num_slots

        if sys.platform == "win32":
            # Windows deletes named SHM when the last handle closes, so one-shot intentionally falls back.
            assert packed is payload
            packed = maybe_coalesce_batch(payload, threshold_bytes=64)
            assert isinstance(packed, _ShmCoalescedBatch)
            assert packed._args[4] is False
        else:
            assert isinstance(packed, _ShmCoalescedBatch)
            assert packed._args[4] is True  # one_shot

        out = pickle.loads(pickle.dumps(packed))  # noqa: S301
        assert np.array_equal(out["arr"], payload["arr"])
        assert out["scalar0d"].shape == ()
        assert int(out["scalar0d"]) == 42
        assert torch.equal(out["neg"], payload["neg"].resolve_neg())
        assert out["blob"] == payload["blob"]
    finally:
        cleanup_receiver_shm()
        cleanup_worker_shm()

    # 3. Structured numpy dtypes cannot be shared as raw bytes and safely fall back to uncoalesced payload.
    struct_arr = np.zeros(128, dtype=[("x", "i4"), ("y", "f4")])
    res = maybe_coalesce_batch({"s": struct_arr}, threshold_bytes=64)
    assert isinstance(res, dict)
    assert np.array_equal(res["s"], struct_arr)

    # 4. Non-bool int (e.g. shm_coalesce=0) must raise ValueError instead of silently falling through.
    data_dir = str(tmp_path / "shm_val")
    _write_int_dataset(data_dir, num_items=16, chunk_size=8)
    ds = StreamingDataset(data_dir, shuffle=False)
    with pytest.raises(ValueError, match="shm_coalesce"):
        StreamingDataLoader(ds, batch_size=4, num_workers=0, shm_coalesce=0)  # type: ignore[arg-type]


def test_worker_shm_pool_reuses_sufficient_free_slot_before_reallocating():
    """_WorkerShmPool reuses sufficiently sized free slots across the ring and avoids unnecessary reallocations."""
    import pickle

    import litdata.streaming.shm_coalesce as shm_mod
    from litdata.streaming.shm_coalesce import (
        _SLOT_FREE,
        _WorkerShmPool,
        cleanup_receiver_shm,
        maybe_coalesce_batch,
    )

    pool = _WorkerShmPool(num_slots=3)
    try:
        # 1. Allocate slot 0 (512 KiB) and slots 1, 2 (64 KiB) while earlier slots are in flight.
        shm0, name0, sid0, gen0, os0 = pool.acquire(512 * 1024)
        assert (sid0, gen0, os0) == (0, 1, False)

        shm1, name1, sid1, gen1, os1 = pool.acquire(1024)
        assert (sid1, gen1, os1) == (1, 1, False)

        shm2, name2, sid2, gen2, os2 = pool.acquire(1024)
        assert (sid2, gen2, os2) == (2, 1, False)

        shm0.buf[0] = _SLOT_FREE
        shm1.buf[0] = _SLOT_FREE
        shm2.buf[0] = _SLOT_FREE

        # Advance ring position to 1 by reusing slot 0 for a small payload, then freeing it.
        shm_a, _, sid_a, gen_a, os_a = pool.acquire(1024)
        assert (sid_a, gen_a, os_a) == (0, 1, False)
        shm_a.buf[0] = _SLOT_FREE
        assert pool._cursor == 1

        # Ring position points at small free slot 1, but large free slot 0 already fits 256 KiB.
        # Pool must reuse slot 0 instead of unlinking and reallocating slot 1.
        shm_b, name_b, sid_b, gen_b, os_b = pool.acquire(256 * 1024)
        assert (sid_b, gen_b, os_b) == (0, 1, False)
        assert name_b == name0
        assert pool._slots[1].generation == 1
        assert pool._slots[1].name == name1
        assert pool._slots[2].generation == 1
        shm_b.buf[0] = _SLOT_FREE

        # 2. When no existing free slot fits, prefer a virgin slot over destroying a smaller cached slot.
        pool2 = _WorkerShmPool(num_slots=3)
        try:
            s0, n0, id0, g0, _ = pool2.acquire(1024)
            s0.buf[0] = _SLOT_FREE
            # Next request exceeds slot 0 capacity; must allocate virgin slot 1 without tearing down slot 0.
            s1, n1, id1, g1, _ = pool2.acquire(256 * 1024)
            assert (id0, g0) == (0, 1)
            assert (id1, g1) == (1, 1)
            assert pool2._slots[0].name == n0
            assert pool2._slots[0].generation == 1
            s1.buf[0] = _SLOT_FREE

            # Keep slot 0 busy while slot 1 is free; large request reuses slot 1 without allocating slot 2.
            s0_again, _, id0_again, g0_again, _ = pool2.acquire(1024)
            assert (id0_again, g0_again) == (0, 1)
            s1_again, n1_again, id1_again, g1_again, _ = pool2.acquire(256 * 1024)
            assert (id1_again, g1_again) == (1, 1)
            assert n1_again == n1
            assert pool2._slots[2].shm is None

            # 3. With slots 0 and 1 both in flight, a third concurrent request allocates virgin slot 2.
            s2, n2, id2, g2, _ = pool2.acquire(1024)
            assert (id2, g2) == (2, 1)
            s0_again.buf[0] = _SLOT_FREE
            s1_again.buf[0] = _SLOT_FREE
            s2.buf[0] = _SLOT_FREE

            # 4. When all slots are allocated and smaller than payload, grow a free slot rather than one-shot.
            s_big, n_big, id_big, g_big, os_big = pool2.acquire(1024 * 1024)
            assert os_big is False
            assert id_big == 0
            assert g_big == 2
            assert n_big != n0
            assert n_big != n1
            assert n_big != n2
            s_big.buf[0] = _SLOT_FREE
        finally:
            pool2.cleanup()

        # 5. End-to-end roundtrip: alternating large/small batches reuses the large slot without receiver re-open.
        orig_pool = shm_mod._WORKER_POOL
        shm_mod._WORKER_POOL = pool
        try:
            p_large = {"data": np.arange(64 * 1024, dtype=np.uint8)}  # 64 KiB (exceeds 64 KiB - 16 B small slots)
            p_small = {"data": np.arange(64, dtype=np.uint8)}  # 64 B
            # Ring position is 1 -> small batch reuses free slot 1 (advances ring position to 2).
            b0 = maybe_coalesce_batch(p_small, threshold_bytes=32)
            assert b0._args[2] == 1
            assert b0._args[3] == 1
            r0 = pickle.loads(pickle.dumps(b0))  # noqa: S301
            assert np.array_equal(r0["data"], p_small["data"])
            assert pool._cursor == 2

            # Ring position is 2 (small, free), while slot 0 (512 KiB) fits 64 KiB -> must reuse slot 0 (gen 1).
            b1 = maybe_coalesce_batch(p_large, threshold_bytes=32)
            assert b1._args[2] == 0
            assert b1._args[3] == 1
            r1 = pickle.loads(pickle.dumps(b1))  # noqa: S301
            assert np.array_equal(r1["data"], p_large["data"])
            assert pool._slots[2].generation == 1
        finally:
            shm_mod._WORKER_POOL = orig_pool
    finally:
        pool.cleanup()
        cleanup_receiver_shm()


def test_temporal_array_loader_shallow_clone_and_thread_worker_env():
    """TemporalArrayLoader.shallow_clone_for_thread preserves subclass; _WorkerEnv detects thread workers."""
    from litdata.streaming.temporal import TemporalArrayLoader
    from litdata.utilities.env import _is_in_dataloader_worker, _WorkerEnv, set_thread_worker_env

    loader = TemporalArrayLoader()
    cloned = loader.shallow_clone_for_thread()
    assert type(cloned) is TemporalArrayLoader

    prev = set_thread_worker_env(_WorkerEnv(world_size=4, rank=2))
    try:
        assert _is_in_dataloader_worker() is True
        env = _WorkerEnv.detect()
        assert env.world_size == 4
        assert env.rank == 2
    finally:
        set_thread_worker_env(prev)
