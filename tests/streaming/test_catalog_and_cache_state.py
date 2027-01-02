"""End-to-end and unit tests for mmap-backed ``ShardCatalog`` and ``CacheSharedState``."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import pickle
import shutil
import signal
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from litdata import CombinedStreamingDataset, StreamingDataLoader, StreamingDataset, TokensLoader
from litdata.constants import _INDEX_FILENAME
from litdata.streaming.cache import Cache
from litdata.streaming.cache_state import (
    CHUNK_ABSENT,
    CHUNK_DOWNLOADING,
    CHUNK_EVICTABLE,
    CHUNK_EVICTING,
    CHUNK_READY,
    CacheSharedState,
    _state_paths_for_cache_dir,
    open_cache_shared_state,
)
from litdata.streaming.catalog import (
    ShardCatalog,
    clear_catalog_caches,
    open_shard_catalog,
)
from litdata.streaming.config import ChunksConfig
from litdata.streaming.item_loader import PyTreeLoader
from litdata.streaming.serializers import _get_serializers
from litdata.utilities._pytree import tree_flatten, treespec_dumps


def _make_index_json(
    directory: str,
    chunks: list[dict],
    config: dict | None = None,
) -> str:
    os.makedirs(directory, exist_ok=True)
    if config is None:
        config = {
            "chunk_bytes": 67_108_864,
            "chunk_size": None,
            "compression": None,
            "data_format": ["int"],
            "data_spec": treespec_dumps(tree_flatten(0)[1]),
            "encryption": None,
            "item_loader": None,
            "subsampled_files": None,
        }
    index_path = os.path.join(directory, _INDEX_FILENAME)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "config": config}, f)
    return index_path


# ---------------------------------------------------------------------------
# Multiprocessing worker entrypoints (top-level so ``spawn`` can pickle them)
# ---------------------------------------------------------------------------


def _mp_compile_catalog_worker(cache_dir: str, runtime_dir: str, barrier: mp.Barrier, out_queue: mp.Queue) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    clear_catalog_caches()
    barrier.wait()
    res = open_shard_catalog(cache_dir, min_chunks=0)
    assert res is not None
    cat, raw_cfg, _ = res
    out_queue.put(
        (cat.catalog_path, len(cat), cat.total_bytes, cat.total_items, cat[0]["filename"], raw_cfg["chunk_bytes"])
    )


def _mp_unpickle_catalog_worker(payload: bytes, out_queue: mp.Queue) -> None:
    cat: ShardCatalog = pickle.loads(payload)  # noqa: S301
    out_queue.put((len(cat), cat.total_bytes, cat.total_items, cat[0]["filename"], cat[-1]["filename"]))


def _wait_for_spawn_ready(proc: mp.Process, ready_event: mp.Event, *, timeout: float = 60.0) -> None:
    """Wait for a spawned worker to signal readiness, failing fast on crash and cleaning up on timeout."""
    deadline = time.monotonic() + timeout
    while not ready_event.wait(timeout=0.25):
        if not proc.is_alive():
            proc.join(timeout=1.0)
            raise AssertionError(f"Spawned worker exited early with code {proc.exitcode} before signaling ready")
        if time.monotonic() >= deadline:
            proc.kill()
            proc.join(timeout=5.0)
            raise AssertionError(f"Spawned worker did not signal ready within {timeout:.1f}s")


def _mp_sigkill_downloader_victim(cache_dir: str, runtime_dir: str, n_chunks: int, ready_event: mp.Event) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    state = CacheSharedState(cache_dir, n_chunks, max_cache_bytes=4000)
    assert state.try_claim_download(0, 1000, max_slots=2) == "acquired"
    state.mark_ready(1, 1000, claim_slot_if_absent=True)
    state.increment_ref(1)
    ready_event.set()
    while True:
        time.sleep(0.5)


def _mp_refcount_hammer_worker(
    cache_dir: str,
    runtime_dir: str,
    n_chunks: int,
    iters: int,
    barrier: mp.Barrier,
    out_queue: mp.Queue,
) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    state = CacheSharedState(cache_dir, n_chunks)
    barrier.wait()
    for _ in range(iters):
        for cid in range(n_chunks):
            state.increment_ref(cid)
        for cid in range(n_chunks):
            state.decrement_ref(cid)
    state.close()
    out_queue.put("ok")


def _mp_sigkill_victim_worker(
    cache_dir: str,
    runtime_dir: str,
    n_chunks: int,
    ready_event: mp.Event,
) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    state = CacheSharedState(cache_dir, n_chunks)
    # Acquire multiple refs across distinct chunks, then block until SIGKILL.
    state.increment_ref(0)
    state.increment_ref(3)
    state.increment_ref(3)
    state.increment_ref(7)
    ready_event.set()
    while True:
        time.sleep(10.0)


def _mp_slot_worker(
    cache_dir: str,
    runtime_dir: str,
    n_chunks: int,
    max_slots: int,
    barrier: mp.Barrier,
    out_queue: mp.Queue,
) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    state = CacheSharedState(cache_dir, n_chunks)
    barrier.wait()
    acquired = 0
    for _ in range(max_slots):
        if state.acquire_slot(max_slots):
            acquired += 1
    out_queue.put(acquired)
    state.close()


# ===========================================================================
# Part A: ShardCatalog tests
# ===========================================================================


def test_shard_catalog_roundtrip_all_fields_and_extras(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    clear_catalog_caches()

    data_dir = tmp_path / "dataset"
    chunks = [
        {"filename": "chunk-0-0.bin", "chunk_bytes": 1024, "chunk_size": 10, "dim": None},
        {"filename": "chunk-0-1.bin", "chunk_bytes": 2048, "chunk_size": 20, "dim": 4096},
        # Missing optional key ("dim") + extra Parquet/MDS metadata preserved losslessly.
        {
            "filename": "chunk-0-2.parquet",
            "chunk_bytes": 4096,
            "chunk_size": 30,
            "column_sizes": [100, 200, 300],
            "custom_meta": {"codec": "zstd", "rows": 30},
        },
        # Explicit None chunk_bytes / chunk_size.
        {"filename": "chunk-0-3.bin", "chunk_bytes": None, "chunk_size": 5, "dim": None},
    ]
    _make_index_json(str(data_dir), chunks)

    res = open_shard_catalog(str(data_dir), min_chunks=0)
    assert res is not None
    cat, raw_cfg, _ = res

    assert isinstance(cat, ShardCatalog)
    assert len(cat) == 4
    assert cat.total_bytes == 1024 + 2048 + 4096
    assert cat.total_items == 10 + 20 + 30 + 5
    assert cat.has_any_dim is True
    assert raw_cfg["chunk_bytes"] == 67_108_864

    # Lossless dict equality including key presence/absence and extras.
    for i, expected in enumerate(chunks):
        rec = cat[i]
        assert dict(rec) == expected
        assert rec == expected
        assert set(rec.keys()) == set(expected.keys())
        for k, v in expected.items():
            assert k in rec
            assert rec[k] == v

    assert "dim" not in cat[2]
    assert cat[2]["column_sizes"] == [100, 200, 300]
    assert cat[2]["custom_meta"] == {"codec": "zstd", "rows": 30}
    assert cat[-1] == chunks[-1]
    assert [dict(c) for c in cat[1:3]] == chunks[1:3]
    assert cat.find_filename("chunk-0-2.parquet") == 2
    assert cat.find_filename("nonexistent.bin") is None
    assert cat == chunks

    # Zero extra files created inside dataset directory!
    assert os.listdir(data_dir) == [_INDEX_FILENAME]


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX non-root chmod test")
def test_shard_catalog_read_only_input_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    data_dir = tmp_path / "ro_dataset"
    cache = Cache(str(data_dir), chunk_size=5)
    for i in range(15):
        cache[i] = i
    cache.done()
    cache.merge()

    index_path = data_dir / _INDEX_FILENAME
    os.chmod(index_path, stat.S_IRUSR)
    os.chmod(data_dir, stat.S_IRUSR | stat.S_IXUSR)
    try:
        ds = StreamingDataset(str(data_dir), shuffle=False)
        items = [ds[i] for i in range(len(ds))]
        assert items == list(range(15))
        assert ds.cache is not None
        assert isinstance(ds.cache._reader.config._chunks, ShardCatalog)
    finally:
        os.chmod(data_dir, 0o700)
        os.chmod(index_path, 0o600)


def test_shard_catalog_copy_on_write_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    clear_catalog_caches()

    data_dir = tmp_path / "cow"
    chunks = [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 100, "chunk_size": 10, "dim": None} for i in range(5)]
    _make_index_json(str(data_dir), chunks)

    cat1, _, _ = open_shard_catalog(str(data_dir), min_chunks=0)  # type: ignore[misc]
    cat2, _, _ = open_shard_catalog(str(data_dir), min_chunks=0)  # type: ignore[misc]

    # Mutate via item assignment on ShardCatalog AND via dict-like update on a record.
    cat1[0] = {**cat1[0], "chunk_size": 999, "chunk_bytes": 555}
    assert cat1[0]["chunk_size"] == 999
    assert cat1.chunk_size(0) == 999
    assert cat1.chunk_bytes(0) == 555
    assert cat1.total_items == 999 + 40
    assert cat1.total_bytes == 555 + 400

    # Other views sharing the same mmap backing are completely unaffected.
    assert cat2[0]["chunk_size"] == 10
    assert cat2.chunk_size(0) == 10
    assert cat2.total_items == 50
    assert cat2.total_bytes == 500

    cat3, _, _ = open_shard_catalog(str(data_dir), min_chunks=0)  # type: ignore[misc]
    assert cat3[0]["chunk_size"] == 10


def test_shard_catalog_invalidation_on_index_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    clear_catalog_caches()

    data_dir = tmp_path / "rewrite"
    chunks_v1 = [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 100, "chunk_size": 10, "dim": None} for i in range(10)]
    _make_index_json(str(data_dir), chunks_v1)

    cat1, _, _ = open_shard_catalog(str(data_dir), min_chunks=0)  # type: ignore[misc]
    assert len(cat1) == 10
    path1 = cat1.catalog_path

    # Rewrite index.json with 15 chunks (different size + mtime).
    chunks_v2 = [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 200, "chunk_size": 12, "dim": None} for i in range(15)]
    _make_index_json(str(data_dir), chunks_v2)

    cat2, _, _ = open_shard_catalog(str(data_dir), min_chunks=0)  # type: ignore[misc]
    assert len(cat2) == 15
    assert cat2.total_bytes == 15 * 200
    assert cat2.total_items == 15 * 12
    assert cat2.catalog_path != path1


def test_shard_catalog_subsample_and_spawn_pickle(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    clear_catalog_caches()

    data_dir = tmp_path / "subsample"
    n = 5_000
    chunks = [
        {"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000 + i, "chunk_size": 10 + (i % 7), "dim": None}
        for i in range(n)
    ]
    _make_index_json(str(data_dir), chunks)

    cat, _, _ = open_shard_catalog(str(data_dir), min_chunks=0)  # type: ignore[misc]
    full_pkl = pickle.dumps(cat)
    # Full catalog pickle sends only the path, not 5,000 chunk dicts!
    assert len(full_pkl) < 1024

    chosen = [4200, 3, 1999, 0, 4999, 17]
    sub_files = [f"chunk-0-{i}.bin" for i in chosen]
    sub = cat.subsample(sub_files)
    assert isinstance(sub, ShardCatalog)
    assert sub.is_subsampled is True
    assert len(sub) == len(chosen)
    for local_i, orig_i in enumerate(chosen):
        assert sub.to_original_index(local_i) == orig_i
        assert sub[local_i]["filename"] == f"chunk-0-{orig_i}.bin"
        assert sub.chunk_bytes(local_i) == 1000 + orig_i
    assert sub.total_bytes == sum(1000 + i for i in chosen)
    assert sub.total_items == sum(10 + (i % 7) for i in chosen)
    assert sub.find_filename("chunk-0-1999.bin") == 2

    # Unpickle inside a real ``spawn`` subprocess (verifies zero-copy IPC across processes).
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_mp_unpickle_catalog_worker, args=(pickle.dumps(sub), q))
    p.start()
    p.join(timeout=30)
    assert p.exitcode == 0
    length, total_bytes, total_items, first_fn, last_fn = q.get(timeout=5)
    assert length == len(chosen)
    assert total_bytes == sub.total_bytes
    assert total_items == sub.total_items
    assert first_fn == "chunk-0-4200.bin"
    assert last_fn == "chunk-0-17.bin"


def test_shard_catalog_multiprocess_concurrent_compile_race(tmp_path):
    runtime_dir = str(tmp_path / "runtime")
    data_dir = str(tmp_path / "race_dataset")
    chunks = [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 4096, "chunk_size": 100, "dim": None} for i in range(600)]
    _make_index_json(data_dir, chunks)

    n_procs = 6
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(n_procs)
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_mp_compile_catalog_worker, args=(data_dir, runtime_dir, barrier, q)) for _ in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    results = [q.get(timeout=5) for _ in range(n_procs)]
    paths = {r[0] for r in results}
    assert len(paths) == 1
    for r in results:
        assert r[1:] == (600, 600 * 4096, 600 * 100, "chunk-0-0.bin", 67_108_864)

    # Atomic replace leaves no stray .tmp files in runtime dir.
    stray_tmp = [f for f in os.listdir(runtime_dir) if ".tmp" in f]
    assert stray_tmp == []


def test_shard_catalog_scale_intervals_and_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    clear_catalog_caches()

    data_dir = tmp_path / "scale"
    n = 25_000
    chunks = [
        {"filename": f"chunk-0-{i}.bin", "chunk_bytes": 67_108_864, "chunk_size": 100 + (i % 5), "dim": 8192}
        for i in range(n)
    ]
    cfg = {
        "chunk_bytes": 67_108_864,
        "compression": None,
        "data_format": ["int"],
        "data_spec": treespec_dumps(tree_flatten(0)[1]),
    }
    _make_index_json(str(data_dir), chunks, config=cfg)

    # Cold compile once.
    res = open_shard_catalog(str(data_dir))
    assert res is not None
    cat_cold = res[0]
    assert len(cat_cold) == n

    # Warm open from disk after clearing in-process cache must be fast (< 50ms).
    clear_catalog_caches()
    t0 = time.perf_counter()
    res_warm = open_shard_catalog(str(data_dir))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert res_warm is not None
    cat = res_warm[0]
    assert elapsed_ms < 50.0, f"Warm catalog open took {elapsed_ms:.2f}ms"

    # PyTreeLoader & TokensLoader generate_intervals match raw list[dict] exactly.
    serializers = _get_serializers(None)
    pt_raw = PyTreeLoader()
    pt_raw.setup(cfg, chunks, serializers)
    pt_cat = PyTreeLoader()
    pt_cat.setup(cfg, cat, serializers)
    assert pt_cat.generate_intervals() == pt_raw.generate_intervals()

    tok_cfg = {**cfg, "data_format": ["no_header_tensor:8"]}
    tok_raw = TokensLoader(block_size=1024)
    tok_raw.setup(tok_cfg, chunks, serializers)
    tok_cat = TokensLoader(block_size=1024)
    tok_cat.setup(tok_cfg, cat, serializers)
    assert tok_cat.generate_intervals() == tok_raw.generate_intervals()

    # Kill switch falls back cleanly to plain list[dict].
    monkeypatch.setenv("LITDATA_MMAP_CATALOG", "0")
    assert open_shard_catalog(str(data_dir), min_chunks=0) is None
    config = ChunksConfig.load(str(data_dir), serializers, None, PyTreeLoader())
    assert config is not None
    assert isinstance(config._chunks, list)


def test_shard_catalog_min_chunks_threshold(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", raising=False)
    clear_catalog_caches()

    tiny_dir = tmp_path / "tiny"
    _make_index_json(
        str(tiny_dir),
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 100, "chunk_size": 5, "dim": None} for i in range(10)],
    )
    # Default threshold (256) skips compiling tiny index.
    assert open_shard_catalog(str(tiny_dir)) is None
    # Explicit min_chunks=0 compiles it.
    res = open_shard_catalog(str(tiny_dir), min_chunks=0)
    assert res is not None
    assert isinstance(res[0], ShardCatalog)


# ===========================================================================
# Part B: CacheSharedState tests
# ===========================================================================


def test_cache_state_multithread_and_multiprocess_refcount_hammer(tmp_path, monkeypatch):
    runtime_dir = str(tmp_path / "runtime")
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", runtime_dir)
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1024, "chunk_size": 10, "dim": None} for i in range(12)],
    )

    n_chunks = 12
    state = CacheSharedState(cache_dir, n_chunks)

    # 1. Multi-thread hammer (8 threads x 100 iterations).
    def _thread_worker() -> None:
        for _ in range(100):
            for cid in range(n_chunks):
                state.increment_ref(cid)
            for cid in range(n_chunks):
                state.decrement_ref(cid)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_thread_worker) for _ in range(8)]
        for f in futs:
            f.result()

    for cid in range(n_chunks):
        assert state.refcount(cid) == 0

    # 2. Multi-process hammer (4 spawned processes x 50 iterations).
    ctx = mp.get_context("spawn")
    n_procs = 4
    barrier = ctx.Barrier(n_procs)
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_mp_refcount_hammer_worker, args=(cache_dir, runtime_dir, n_chunks, 50, barrier, q))
        for _ in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    assert [q.get(timeout=5) for _ in range(n_procs)] == ["ok"] * n_procs
    for cid in range(n_chunks):
        assert state.refcount(cid) == 0

    # Zero legacy .cnt files in cache_dir.
    assert [f for f in os.listdir(cache_dir) if f.endswith(".cnt") or f.endswith(".cnt.lock")] == []
    state.close()


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL test requires POSIX")
def test_cache_state_sigkill_lease_recovery(tmp_path, monkeypatch):
    runtime_dir = str(tmp_path / "runtime")
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", runtime_dir)
    cache_dir = str(tmp_path / "cache_sigkill")
    os.makedirs(cache_dir)
    n_chunks = 10
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1024, "chunk_size": 10, "dim": None} for i in range(n_chunks)],
    )

    parent_state = CacheSharedState(cache_dir, n_chunks)
    # Parent (live worker) holds refs on chunks 3 and 5.
    parent_state.increment_ref(3)
    parent_state.increment_ref(5)

    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    victim = ctx.Process(target=_mp_sigkill_victim_worker, args=(cache_dir, runtime_dir, n_chunks, ready))
    victim.start()
    _wait_for_spawn_ready(victim, ready)

    # Victim holds: chunk 0 (+1), chunk 3 (+2), chunk 7 (+1). Parent holds: chunk 3 (+1), chunk 5 (+1).
    assert parent_state.refcount(0) == 1
    assert parent_state.refcount(3) == 3
    assert parent_state.refcount(5) == 1
    assert parent_state.refcount(7) == 1

    # Hard kill with SIGKILL (no finally/atexit/__del__ runs!).
    assert victim.pid is not None
    os.kill(victim.pid, signal.SIGKILL)
    victim.join(timeout=10)
    assert victim.exitcode == -signal.SIGKILL

    # Deterministic reclamation of ONLY the dead worker's leases.
    reaped = parent_state.reap_dead_leases()
    assert reaped >= 1
    assert parent_state.refcount(0) == 0
    assert parent_state.refcount(3) == 1  # live parent's ref preserved!
    assert parent_state.refcount(5) == 1  # live parent's ref preserved!
    assert parent_state.refcount(7) == 0

    parent_state.decrement_ref(3)
    parent_state.decrement_ref(5)
    assert all(parent_state.refcount(i) == 0 for i in range(n_chunks))
    parent_state.close()


def test_cache_state_global_lru_eviction_and_pinned_protection(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    cache_dir = str(tmp_path / "cache_lru")
    os.makedirs(cache_dir)
    n_chunks = 6
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(n_chunks)],
    )

    state = CacheSharedState(cache_dir, n_chunks, max_cache_bytes=3000)
    for i in range(5):
        state.mark_downloading(i, 1000)
        assert state.chunk_state(i) == CHUNK_DOWNLOADING
        state.mark_ready(i, 1000)
        assert state.chunk_state(i) == CHUNK_READY
    assert state.used_bytes == 5000

    # Unconsumed READY chunks are NEVER stolen by default claim_lru_victims().
    assert state.claim_lru_victims(max_victims=2) == []

    # Mark chunks 0..3 as consumed/evictable (chunk 4 stays READY/in-use).
    for i in range(4):
        state.mark_evictable(i)
        assert state.chunk_state(i) == CHUNK_EVICTABLE

    # Refresh chunk 0 so access order is: 1 (oldest), 2, 3, 0 (newest).
    state.touch(0)
    # Pin chunk 1 with an active reader refcount.
    state.increment_ref(1)

    victims = state.claim_lru_victims(bytes_to_free=2000, max_victims=2)
    assert victims == [2, 3]
    assert state.chunk_state(2) == CHUNK_EVICTING
    assert state.chunk_state(3) == CHUNK_EVICTING

    # Second concurrent evictor cannot double-claim 2 or 3; gets oldest remaining (0).
    victims2 = state.claim_lru_victims(max_victims=2)
    assert victims2 == [0]

    # Finish evicting 2, abort evicting 3, finish evicting 0.
    freed = state.finish_evict(2, release_slot=False)
    assert freed == 1000
    assert state.chunk_state(2) == CHUNK_ABSENT
    assert state.used_bytes == 4000

    state.abort_evict(3)
    assert state.chunk_state(3) == CHUNK_EVICTABLE
    assert state.used_bytes == 4000

    state.finish_evict(0, release_slot=False)
    assert state.used_bytes == 3000

    # Unpinning 1 makes it eligible again (older than 3).
    state.decrement_ref(1)
    assert state.claim_lru_victims(max_victims=1) == [1]
    state.close()


def test_cache_state_slot_budget_and_path_stability(tmp_path, monkeypatch):
    runtime_dir = str(tmp_path / "runtime")
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", runtime_dir)
    cache_dir = str(tmp_path / "cache_slots")
    os.makedirs(cache_dir)
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(10)],
    )

    # Regression check: creating/deleting files inside cache_dir changes cache_dir's
    # st_ctime_ns/st_mtime_ns, which MUST NOT change the resolved .ldcache path!
    path_before, _ = _state_paths_for_cache_dir(cache_dir, 10)
    dummy_chunk = os.path.join(cache_dir, "chunk-0-0.bin")
    with open(dummy_chunk, "wb") as f:
        f.write(b"hello")
    path_after_create, _ = _state_paths_for_cache_dir(cache_dir, 10)
    os.remove(dummy_chunk)
    path_after_delete, _ = _state_paths_for_cache_dir(cache_dir, 10)
    assert path_before == path_after_create == path_after_delete

    # Multi-process atomic slot budgeting: total acquired across 4 processes == max_slots.
    max_slots = 5
    state = CacheSharedState(cache_dir, 10)
    state.reset_slots(0)

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_mp_slot_worker, args=(cache_dir, runtime_dir, 10, max_slots, barrier, q)) for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    total_acquired = sum(q.get(timeout=5) for _ in range(4))
    assert total_acquired == max_slots
    assert state.used_slots == max_slots

    for _ in range(max_slots):
        state.release_slot()
    assert state.used_slots == 0
    state.close()


def test_cache_state_kill_switch_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_SHARED_CACHE_STATE", "0")
    data_dir = tmp_path / "ks_data"
    cache_dir = tmp_path / "ks_cache"
    cache = Cache(str(data_dir), chunk_size=5)
    for i in range(15):
        cache[i] = i
    cache.done()
    cache.merge()

    shutil.copytree(data_dir, cache_dir)
    assert open_cache_shared_state(str(cache_dir), 3) is None

    config = ChunksConfig.load(str(cache_dir), _get_serializers(None), str(data_dir), PyTreeLoader())
    assert config is not None
    assert config.cache_state is None
    config.increment_local_lock(0)
    assert config.remaining_locks(0) == 1
    assert config.decrement_local_lock(0) == 0


# ===========================================================================
# Part C: End-to-End StreamingDataset + StreamingDataLoader tests
# ===========================================================================


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
@pytest.mark.parametrize("backend", ["process", "thread"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_e2e_streaming_dataloader_process_and_thread_backends(tmp_path, monkeypatch, backend, shuffle):
    runtime_dir = tmp_path / "runtime"
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(runtime_dir))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    data_dir = tmp_path / "remote_data"
    cache_dir = tmp_path / "local_cache"
    os.makedirs(cache_dir)

    num_items = 210
    cache = Cache(str(data_dir), chunk_size=7)
    for i in range(num_items):
        cache[i] = {"idx": i, "val": i * 2}
    cache.done()
    cache.merge()

    dataset = StreamingDataset(
        f"local:{data_dir}",
        cache_dir=str(cache_dir),
        shuffle=shuffle,
        drop_last=False,
        max_cache_size=512,
    )
    assert len(dataset) == num_items

    dataloader = StreamingDataLoader(
        dataset,
        batch_size=4,
        num_workers=3,
        backend=backend,
    )

    # Stream 2 full epochs end-to-end.
    for _epoch in range(2):
        seen_indices: list[int] = []
        for batch in dataloader:
            idxs = batch["idx"].tolist() if isinstance(batch["idx"], torch.Tensor) else list(batch["idx"])
            vals = batch["val"].tolist() if isinstance(batch["val"], torch.Tensor) else list(batch["val"])
            for k, v in zip(idxs, vals):
                assert v == k * 2
                seen_indices.append(int(k))
        assert sorted(seen_indices) == list(range(num_items))

    # Zero legacy .cnt / slot lock files and zero .ldcat/.ldcache files inside cache_dir or data_dir!
    for root_dir in (cache_dir, data_dir):
        for _dp, _dn, filenames in os.walk(root_dir):
            for fn in filenames:
                assert not fn.endswith((".cnt", ".cnt.lock", ".ldcat", ".ldcache"))
                assert ".litdata_cache_slots" not in fn

    # Inspect the resolved cache dir used by the workers: confirm ShardCatalog + CacheSharedState
    # were active and all shared-chunk refcounts cleanly released back to 0.
    resolved_cache_dir = dataset.input_dir.path
    cfg = ChunksConfig.load(resolved_cache_dir, _get_serializers(None), str(data_dir), PyTreeLoader())
    assert cfg is not None
    assert isinstance(cfg._chunks, ShardCatalog)
    state = cfg.cache_state
    assert state is not None
    assert all(state.refcount(i) == 0 for i in range(state.n_chunks))


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
def test_e2e_tokens_loader_and_combined_streaming_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    # 1. TokensLoader E2E with ShardCatalog (dim column) + CacheSharedState.
    tok_dir = tmp_path / "tokens_data"
    tok_cache = tmp_path / "tokens_cache"
    os.makedirs(tok_cache)

    c_tok = Cache(str(tok_dir), chunk_size=128, item_loader=TokensLoader())
    for i in range(64):
        c_tok[i] = torch.arange(i * 16, (i + 1) * 16, dtype=torch.int32)
    c_tok.done()
    c_tok.merge()

    tok_ds = StreamingDataset(
        f"local:{tok_dir}",
        cache_dir=str(tok_cache),
        item_loader=TokensLoader(block_size=32),
        shuffle=False,
        drop_last=False,
    )
    tok_cfg = ChunksConfig.load(
        tok_ds.input_dir.path, _get_serializers(None), str(tok_dir), TokensLoader(block_size=32)
    )
    assert tok_cfg is not None
    assert isinstance(tok_cfg._chunks, ShardCatalog)
    assert tok_cfg._chunks.has_any_dim is True

    tok_loader = StreamingDataLoader(tok_ds, batch_size=2, num_workers=2)
    blocks = []
    for batch in tok_loader:
        for row in batch:
            blocks.append(row.tolist())
    assert len(blocks) == len(tok_ds)
    flat = [x for b in blocks for x in b]
    assert sorted(flat) == list(range(len(flat)))

    # 2. CombinedStreamingDataset E2E over two datasets sharing the runtime dir.
    d1 = tmp_path / "mix_a"
    d2 = tmp_path / "mix_b"
    for d, offset in ((d1, 0), (d2, 1000)):
        c = Cache(str(d), chunk_size=5)
        for i in range(40):
            c[i] = offset + i
        c.done()
        c.merge()

    ds_a = StreamingDataset(str(d1), shuffle=False)
    ds_b = StreamingDataset(str(d2), shuffle=False)
    combined = CombinedStreamingDataset([ds_a, ds_b], weights=[0.5, 0.5], seed=42)
    comb_loader = StreamingDataLoader(combined, batch_size=4, num_workers=2)
    seen = []
    for batch in comb_loader:
        seen.extend(int(x) for x in batch)
    assert len(seen) > 0
    assert any(x < 1000 for x in seen)
    assert any(x >= 1000 for x in seen)


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
def test_e2e_large_chunk_count_auto_enables_shard_catalog(tmp_path, monkeypatch):
    """Dataset with >= 256 chunks automatically uses ShardCatalog with default env settings."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", raising=False)
    monkeypatch.delenv("LITDATA_MMAP_CATALOG", raising=False)
    clear_catalog_caches()

    data_dir = tmp_path / "large_remote"
    cache_dir = tmp_path / "large_cache"
    os.makedirs(cache_dir)

    num_items = 560  # 280 chunks of size 2 (> default 256 threshold!)
    cache = Cache(str(data_dir), chunk_size=2)
    for i in range(num_items):
        cache[i] = i
    cache.done()
    cache.merge()

    ds = StreamingDataset(
        f"local:{data_dir}",
        cache_dir=str(cache_dir),
        shuffle=False,
        drop_last=False,
        max_cache_size=4096,
    )
    cfg = ChunksConfig.load(ds.input_dir.path, _get_serializers(None), str(data_dir), PyTreeLoader())
    assert cfg is not None
    assert isinstance(cfg._chunks, ShardCatalog)
    assert len(cfg._chunks) == 280

    loader = StreamingDataLoader(ds, batch_size=8, num_workers=2)
    seen = []
    for batch in loader:
        seen.extend(int(x) for x in batch)
    assert sorted(seen) == list(range(num_items))


def test_cache_state_try_claim_download_slot_invariant(tmp_path, monkeypatch):
    """Per-chunk atomic download claims never double-count slots or double-decrement on races."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    cache_dir = str(tmp_path / "claim_cache")
    os.makedirs(cache_dir)
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(6)],
    )

    state = CacheSharedState(cache_dir, 6, max_cache_bytes=2000)
    # Claim chunk 0 -> acquired (1 slot); concurrent second worker sees in_flight (still 1 slot!).
    assert state.try_claim_download(0, 1000, max_slots=2) == "acquired"
    assert state.try_claim_download(0, 1000, max_slots=2) == "in_flight"
    assert state.used_slots == 1

    # Claim chunk 1 -> acquired (2 slots == max_slots); chunk 2 -> full!
    assert state.try_claim_download(1, 1000, max_slots=2) == "acquired"
    assert state.used_slots == 2
    assert state.try_claim_download(2, 1000, max_slots=2) == "full"
    # Progress overcommit (force=True) allows starved worker 1 slot while keeping accounting exact.
    assert state.try_claim_download(2, 1000, max_slots=2, force=True) == "acquired"
    assert state.used_slots == 3

    # Abort chunk 2 -> cleanly reverts DOWNLOADING -> ABSENT and decrements 1 slot.
    state.abort_download(2)
    state.abort_download(2)  # idempotent
    assert state.chunk_state(2) == CHUNK_ABSENT
    assert state.used_slots == 2

    # Mark 0 ready; second claim sees present (0 slots acquired).
    state.mark_ready(0, 1000)
    assert state.try_claim_download(0, 1000, max_slots=2) == "present"
    assert state.used_slots == 2

    # Concurrent double mark_absent(release_slot=True) decrements slot only ONCE.
    assert state.mark_absent(0, release_slot=True) == 1000
    assert state.mark_absent(0, release_slot=True) == 0
    assert state.used_slots == 1
    assert state.mark_absent(1, release_slot=True) == 1000
    assert state.used_slots == 0
    state.close()


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL test requires POSIX")
def test_cache_state_warm_cache_sync_try_pin_and_single_worker_sigkill_download(tmp_path, monkeypatch):
    """Warm-cache resume chunks start EVICTABLE, try_pin_existing pins safely, and single-worker SIGKILL recovers."""
    runtime_dir = str(tmp_path / "runtime")
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", runtime_dir)
    cache_dir = str(tmp_path / "warm_cache")
    os.makedirs(cache_dir)
    n_chunks = 6
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(n_chunks)],
    )

    state = CacheSharedState(cache_dir, n_chunks, max_cache_bytes=4000)
    # Pre-existing chunks on a warm cache dir start EVICTABLE (so skipped pre-checkpoint chunks can be evicted).
    state.sync_from_disk({2: 1000, 3: 1000}, force=False)
    assert state.chunk_state(2) == CHUNK_EVICTABLE
    assert state.chunk_state(3) == CHUNK_EVICTABLE

    # Atomically pin chunk 2 -> promotes EVICTABLE -> READY with refcount +1; chunk 3 remains evictable!
    assert state.try_pin_existing(2, 1000, increment_ref=True) == "pinned"
    assert state.chunk_state(2) == CHUNK_READY
    assert state.refcount(2) == 1
    assert state.claim_lru_victims(max_victims=2) == [3]
    # While chunk 3 is EVICTING, try_pin_existing refuses to reuse it.
    assert state.try_pin_existing(3, 1000, increment_ref=True) == "evicting"
    state.finish_evict(3, release_slot=True)
    state.decrement_ref(2)
    state.mark_evictable(2)

    # Single-worker SIGKILL while holding a DOWNLOADING slot AND a READY refcount (parent stays alive!).
    state.reset_slots(0)
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    victim = ctx.Process(target=_mp_sigkill_downloader_victim, args=(cache_dir, runtime_dir, n_chunks, ready))
    victim.start()
    _wait_for_spawn_ready(victim, ready)
    assert state.chunk_state(0) == CHUNK_DOWNLOADING
    assert state.chunk_state(1) == CHUNK_READY
    assert state.refcount(1) == 1
    assert state.used_slots == 2

    assert victim.pid is not None
    os.kill(victim.pid, signal.SIGKILL)
    victim.join(timeout=10)
    assert victim.exitcode == -signal.SIGKILL

    # Dead downloader's DOWNLOADING chunk 0 is immediately reclaimable by try_claim_download(),
    # which also auto-reaps the dead PID's lease on chunk 1 (demoting orphaned READY -> EVICTABLE).
    assert state.try_claim_download(0, 1000, max_slots=2) == "acquired"
    state.abort_download(0)
    assert state.chunk_state(0) == CHUNK_ABSENT

    # Reaping is idempotent and chunk 1's refcount is 0 + EVICTABLE.
    # Chunk 2 was touched earlier than chunk 1, so global LRU returns [2, 1].
    assert state.reap_dead_leases() >= 0
    assert state.refcount(1) == 0
    assert state.chunk_state(1) == CHUNK_EVICTABLE
    assert state.claim_lru_victims(max_victims=2) == [2, 1]
    state.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
@pytest.mark.parametrize(("num_workers", "backend"), [(0, "process"), (2, "thread")])
def test_e2e_early_break_and_same_process_resume_zero_refcount_leak(tmp_path, monkeypatch, num_workers, backend):
    """Breaking out mid-epoch in the same process leaks zero refcounts and resumes cleanly on a warm cache."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    data_dir = tmp_path / "remote_resume"
    cache_dir = tmp_path / "warm_cache"
    os.makedirs(cache_dir)

    num_items = 160
    cache = Cache(str(data_dir), chunk_size=8)  # 20 chunks
    for i in range(num_items):
        cache[i] = i
    cache.done()
    cache.merge()

    ds1 = StreamingDataset(
        f"local:{data_dir}",
        cache_dir=str(cache_dir),
        shuffle=True,
        seed=42,
        drop_last=False,
        max_cache_size=512,
    )
    loader1 = StreamingDataLoader(ds1, batch_size=4, num_workers=num_workers, backend=backend)

    seen_before: list[int] = []
    saved_state: dict | None = None
    for step, batch in enumerate(loader1):
        seen_before.extend(int(x) for x in batch)
        if step == 14:
            saved_state = loader1.state_dict()
            break
    assert saved_state is not None
    # Explicit reader cleanup / GC in same process must release all lazy + shared refs!
    ds1._close_reader()

    cfg = ChunksConfig.load(ds1.input_dir.path, _get_serializers(None), str(data_dir), PyTreeLoader())
    assert cfg is not None
    assert isinstance(cfg._chunks, ShardCatalog)
    state = cfg.cache_state
    assert state is not None
    assert all(state.refcount(i) == 0 for i in range(state.n_chunks))

    # Resume in the SAME process against the SAME warm cache_dir.
    ds2 = StreamingDataset(
        f"local:{data_dir}",
        cache_dir=str(cache_dir),
        shuffle=True,
        seed=42,
        drop_last=False,
        max_cache_size=512,
    )
    loader2 = StreamingDataLoader(ds2, batch_size=4, num_workers=num_workers, backend=backend)
    loader2.load_state_dict(saved_state)
    seen_after: list[int] = []
    for batch in loader2:
        seen_after.extend(int(x) for x in batch)

    combined = seen_before + seen_after
    assert len(combined) == num_items
    assert sorted(combined) == list(range(num_items))
    assert all(state.refcount(i) == 0 for i in range(state.n_chunks))


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
def test_e2e_streaming_dataset_elastic_resize_remote_tight_cache(tmp_path, monkeypatch):
    """Elastic topology resize (num_workers 2 -> 3, batch_size 4 -> 5) over remote dataset + tight cache."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    data_dir = tmp_path / "remote_elastic"
    cache_dir = tmp_path / "elastic_cache"
    os.makedirs(cache_dir)

    num_items = 180
    cache = Cache(str(data_dir), chunk_size=10)  # 18 chunks
    for i in range(num_items):
        cache[i] = i
    cache.done()
    cache.merge()

    # Phase 1: 2 workers, batch_size=4, stop mid-epoch.
    ds1 = StreamingDataset(
        f"local:{data_dir}",
        cache_dir=str(cache_dir),
        shuffle=True,
        seed=123,
        drop_last=False,
        max_cache_size=512,
    )
    loader1 = StreamingDataLoader(ds1, batch_size=4, num_workers=2, backend="thread")
    seen_part1: list[int] = []
    ckpt: dict | None = None
    for step, batch in enumerate(loader1):
        seen_part1.extend(int(x) for x in batch)
        if step == 19:
            ckpt = loader1.state_dict()
            break
    assert ckpt is not None

    # Phase 2: resize to 3 workers, batch_size=5 (triggers restripe_items repeated chunk visits!).
    ds2 = StreamingDataset(
        f"local:{data_dir}",
        cache_dir=str(cache_dir),
        shuffle=True,
        seed=123,
        drop_last=False,
        max_cache_size=512,
    )
    loader2 = StreamingDataLoader(ds2, batch_size=5, num_workers=3, backend="thread")
    loader2.load_state_dict(ckpt)
    seen_part2: list[int] = []
    for batch in loader2:
        seen_part2.extend(int(x) for x in batch)

    all_seen = seen_part1 + seen_part2
    assert len(all_seen) == num_items
    assert sorted(all_seen) == list(range(num_items))

    cfg = ChunksConfig.load(ds2.input_dir.path, _get_serializers(None), str(data_dir), PyTreeLoader())
    assert cfg is not None
    assert cfg.cache_state is not None
    assert all(cfg.cache_state.refcount(i) == 0 for i in range(cfg.cache_state.n_chunks))


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
def test_e2e_combined_streaming_dataset_elastic_lanes_remote_tight_cache(tmp_path, monkeypatch):
    """CombinedStreamingDataset(num_lanes=...) with remote datasets, tight cache, subchunk sharing, and resize."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    d_a = tmp_path / "comb_remote_a"
    d_b = tmp_path / "comb_remote_b"
    cache_a = tmp_path / "comb_cache_a"
    cache_b = tmp_path / "comb_cache_b"
    os.makedirs(cache_a)
    os.makedirs(cache_b)

    # Dataset A: 12 chunks (normal disjoint chunk->lane assignment with 8 lanes)
    c_a = Cache(str(d_a), chunk_size=8)
    for i in range(96):
        c_a[i] = i
    c_a.done()
    c_a.merge()

    # Dataset B: 3 chunks (< 8 lanes -> exercises subchunk partitioning + shared-chunk locks!)
    c_b = Cache(str(d_b), chunk_size=16)
    for i in range(48):
        c_b[i] = 10_000 + i
    c_b.done()
    c_b.merge()

    def _make_combined():
        ds_a = StreamingDataset(f"local:{d_a}", cache_dir=str(cache_a), shuffle=True, seed=7, max_cache_size=512)
        ds_b = StreamingDataset(f"local:{d_b}", cache_dir=str(cache_b), shuffle=True, seed=11, max_cache_size=512)
        return CombinedStreamingDataset(
            [ds_a, ds_b],
            weights=[0.5, 0.5],
            seed=42,
            num_lanes=8,
            exhaustion_policy="repeat",
            max_repeats=1,
        )

    # Run half with 2 workers, checkpoint, then resize to 3 workers on the same warm cache dirs.
    comb1 = _make_combined()
    loader1 = StreamingDataLoader(comb1, batch_size=4, num_workers=2, backend="thread")
    part1: list[int] = []
    ckpt: dict | None = None
    for step, batch in enumerate(loader1):
        part1.extend(int(x) for x in batch)
        if step == 15:
            ckpt = loader1.state_dict()
            break
    assert ckpt is not None

    comb2 = _make_combined()
    loader2 = StreamingDataLoader(comb2, batch_size=4, num_workers=3, backend="thread")
    loader2.load_state_dict(ckpt)
    part2: list[int] = []
    for batch in loader2:
        part2.extend(int(x) for x in batch)

    total = part1 + part2
    a_items = [x for x in total if x < 10_000]
    b_items = [x - 10_000 for x in total if x >= 10_000]
    # Both datasets with max_repeats=1 yield 2 full epochs (192 items from A, 96 items from B) or stop at end.
    assert len(a_items) > 0
    assert len(b_items) > 0
    assert set(a_items).issubset(set(range(96)))
    assert set(b_items).issubset(set(range(48)))

    for ds, rdir in zip(comb2._datasets, (d_a, d_b)):
        cfg = ChunksConfig.load(ds.input_dir.path, _get_serializers(None), str(rdir), PyTreeLoader())
        assert cfg is not None
        assert isinstance(cfg._chunks, ShardCatalog)
        assert cfg.cache_state is not None
        assert all(cfg.cache_state.refcount(i) == 0 for i in range(cfg.cache_state.n_chunks))


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
@pytest.mark.parametrize("runner", ["inline", "thread"])
def test_e2e_pipeline_elastic_resize_and_mixture_remote_tight_cache(tmp_path, monkeypatch, runner):
    """litdata.pipeline.Pipeline over remote datasets with tight max_cache_size, multi-epoch, elastic resize & mix."""
    from litdata.pipeline import Pipeline

    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    # 1. Single-source Pipeline: 12 remote chunks across 8 lanes with tiny max_cache_size (must NOT deadlock!),
    #    multi-epoch (epoch 0 + epoch 1), AND mid-epoch elastic resize (world_size 1 -> 2).
    d1 = tmp_path / "pipe_remote_1"
    c1 = tmp_path / "pipe_cache_1"
    os.makedirs(c1)
    w1 = Cache(str(d1), chunk_size=8)
    for i in range(96):
        w1[i] = {"id": i}
    w1.done()
    w1.merge()

    ds1 = StreamingDataset(f"local:{d1}", cache_dir=str(c1), shuffle=True, seed=19, max_cache_size=256)
    pipe = Pipeline.from_dataset(
        ds1,
        num_lanes=8,
        shuffle=True,
        seed=19,
        runner=runner,
        num_workers=2 if runner == "thread" else 1,
    )

    # Full Epoch 0 and Epoch 1 on the same warm cache directory.
    for ep in range(2):
        pipe.set_epoch(ep)
        seen = [int(rec["id"]) for rec in pipe]
        assert sorted(seen) == list(range(96))

    # Elastic checkpoint mid-epoch on world_size=1 -> resume split across world_size=2!
    pipe_w1 = Pipeline.from_dataset(
        StreamingDataset(f"local:{d1}", cache_dir=str(c1), shuffle=True, seed=19, max_cache_size=256),
        num_lanes=8,
        shuffle=True,
        seed=19,
        world_size=1,
        rank=0,
        runner=runner,
        num_workers=2 if runner == "thread" else 1,
    )
    first_half: list[int] = []
    ckpt: dict | None = None
    for idx, rec in enumerate(pipe_w1):
        first_half.append(int(rec["id"]))
        if idx == 39:
            ckpt = pipe_w1.state_dict()
            break
    assert ckpt is not None

    second_half: list[int] = []
    for r in range(2):
        pipe_r = Pipeline.from_dataset(
            StreamingDataset(f"local:{d1}", cache_dir=str(c1), shuffle=True, seed=19, max_cache_size=256),
            num_lanes=8,
            shuffle=True,
            seed=19,
            world_size=2,
            rank=r,
            runner=runner,
            num_workers=2 if runner == "thread" else 1,
        )
        pipe_r.load_state_dict(ckpt)
        second_half.extend(int(rec["id"]) for rec in pipe_r)

    assert sorted(first_half + second_half) == list(range(96))

    # 2. Mixture Pipeline with sub-chunk partitioning (3 chunks across 8 lanes!) + repeat policy + tight cache.
    d2 = tmp_path / "pipe_remote_2"
    c2 = tmp_path / "pipe_cache_2"
    os.makedirs(c2)
    w2 = Cache(str(d2), chunk_size=12)  # 3 chunks (< 8 lanes!)
    for i in range(36):
        w2[i] = {"id": 1000 + i}
    w2.done()
    w2.merge()

    mix_ds1 = StreamingDataset(f"local:{d1}", cache_dir=str(c1), shuffle=True, seed=1, max_cache_size=256)
    mix_ds2 = StreamingDataset(f"local:{d2}", cache_dir=str(c2), shuffle=True, seed=2, max_cache_size=256)
    mix_pipe = Pipeline.from_mixture(
        [mix_ds1, mix_ds2],
        weights=[0.5, 0.5],
        num_lanes=8,
        shuffle=True,
        seed=5,
        exhaustion_policy=["stop", "repeat"],
        max_repeats=[0, 1],
        runner=runner,
        num_workers=2 if runner == "thread" else 1,
    )
    mix_seen = [int(rec["id"]) for rec in mix_pipe]
    assert any(x < 1000 for x in mix_seen)
    assert any(x >= 1000 for x in mix_seen)

    for ds_check, rdir in ((mix_ds1, d1), (mix_ds2, d2)):
        cfg = ChunksConfig.load(ds_check.input_dir.path, _get_serializers(None), str(rdir), PyTreeLoader())
        assert cfg is not None
        assert isinstance(cfg._chunks, ShardCatalog)
        assert cfg.cache_state is not None
        assert all(cfg.cache_state.refcount(i) == 0 for i in range(cfg.cache_state.n_chunks))


def test_subsampled_non_catalog_cache_state_maps_original_chunk_indices(tmp_path, monkeypatch):
    """Subsampled ChunksConfig without ShardCatalog still maps local->original chunk indices in CacheSharedState."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG", "0")
    clear_catalog_caches()

    data_dir = tmp_path / "sub_remote"
    cache_dir = tmp_path / "sub_cache"
    os.makedirs(cache_dir)
    c = Cache(str(data_dir), chunk_size=4)
    for i in range(40):  # 10 chunks
        c[i] = i
    c.done()
    c.merge()
    shutil.copy2(data_dir / _INDEX_FILENAME, cache_dir / _INDEX_FILENAME)

    subset = ["chunk-0-5.bin", "chunk-0-7.bin", "chunk-0-9.bin"]
    cfg = ChunksConfig.load(
        str(cache_dir),
        _get_serializers(None),
        f"local:{data_dir}",
        PyTreeLoader(),
        subsampled_files=subset,
    )
    assert cfg is not None
    assert isinstance(cfg._chunks, list)
    assert cfg._to_original_chunk_index(0) == 5
    assert cfg._to_original_chunk_index(1) == 7
    assert cfg._to_original_chunk_index(2) == 9

    state = cfg.cache_state
    assert state is not None
    assert state.n_chunks == 10
    cfg.increment_local_lock(0)
    assert state.refcount(5) == 1
    assert state.refcount(0) == 0
    assert cfg.decrement_local_lock(0) == 0
    assert state.refcount(5) == 0

    # Chained ShardCatalog.subsample() rejects chunks already filtered out.
    monkeypatch.setenv("LITDATA_MMAP_CATALOG", "1")
    res = open_shard_catalog(str(cache_dir), min_chunks=0)
    assert res is not None
    sub1 = res[0].subsample(["chunk-0-5.bin", "chunk-0-7.bin"])
    sub2 = sub1.subsample(["chunk-0-7.bin"])
    assert len(sub2) == 1
    assert sub2.to_original_index(0) == 7
    with pytest.raises(ValueError, match="Mismatch in subsampled files"):
        sub1.subsample(["chunk-0-0.bin"])


def test_cache_state_sync_from_disk_force_preserves_downloading_and_evicting(tmp_path, monkeypatch):
    """sync_from_disk(force=True) never clobbers in-flight DOWNLOADING/EVICTING states or their slots."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    cache_dir = str(tmp_path / "sync_cache")
    os.makedirs(cache_dir)
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(5)],
    )

    state = CacheSharedState(cache_dir, 5, max_cache_bytes=4000)
    assert state.try_claim_download(0, 1000, max_slots=4) == "acquired"
    state.mark_ready(1, 1000, claim_slot_if_absent=True)
    state.mark_evictable(1)
    assert state.claim_lru_victims(max_victims=1) == [1]
    assert state.chunk_state(1) == CHUNK_EVICTING
    state.mark_ready(2, 1000, claim_slot_if_absent=True)
    assert state.used_slots == 3

    # Reconcile while chunk 0 is DOWNLOADING (not on disk yet) and chunk 1 is EVICTING (still on disk).
    state.sync_from_disk({1: 1000, 2: 1000}, force=True)
    assert state.chunk_state(0) == CHUNK_DOWNLOADING
    assert state.chunk_state(1) == CHUNK_EVICTING
    assert state.chunk_state(2) == CHUNK_READY
    assert state.used_slots == 3
    assert state.used_bytes == 3000
    state.close()


def test_tokens_loader_dims_array_none_sentinel_falls_back(tmp_path, monkeypatch):
    """TokensLoader with a chunk having dim=None falls back cleanly instead of dividing -1 sentinel."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    clear_catalog_caches()

    data_dir = tmp_path / "tok_mixed"
    cfg = {
        "chunk_bytes": 1024,
        "compression": None,
        "data_format": ["no_header_tensor:8"],
        "data_spec": treespec_dumps(tree_flatten(0)[1]),
    }
    _make_index_json(
        str(data_dir),
        [
            {"filename": "chunk-0-0.bin", "chunk_bytes": 1024, "chunk_size": 10, "dim": 128},
            {"filename": "chunk-0-1.bin", "chunk_bytes": 1024, "chunk_size": 10, "dim": None},
        ],
        config=cfg,
    )
    res = open_shard_catalog(str(data_dir), min_chunks=0)
    assert res is not None
    cat = res[0]
    loader = TokensLoader(block_size=32)
    loader.setup(cfg, cat, _get_serializers(None))
    with pytest.raises(TypeError):
        loader.generate_intervals()


@pytest.mark.skipif(sys.platform == "win32", reason="Multi-worker POSIX E2E test")
def test_e2e_combined_exhaustion_stop_and_compressed_remote_tight_cache(tmp_path, monkeypatch):
    """Combined exhaustion_policy='stop' releases sibling dataset locks immediately, and compressed remote works."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    d_short = tmp_path / "stop_short"
    d_long = tmp_path / "stop_long"
    c_short = tmp_path / "cache_short"
    c_long = tmp_path / "cache_long"
    os.makedirs(c_short)
    os.makedirs(c_long)

    w_s = Cache(str(d_short), chunk_size=4)
    for i in range(16):
        w_s[i] = i
    w_s.done()
    w_s.merge()

    w_l = Cache(str(d_long), chunk_size=4)
    for i in range(80):
        w_l[i] = 1000 + i
    w_l.done()
    w_l.merge()

    ds_s = StreamingDataset(f"local:{d_short}", cache_dir=str(c_short), shuffle=False, max_cache_size=256)
    ds_l = StreamingDataset(f"local:{d_long}", cache_dir=str(c_long), shuffle=False, max_cache_size=256)
    comb = CombinedStreamingDataset([ds_s, ds_l], weights=[0.5, 0.5], seed=7, num_lanes=4, exhaustion_policy="stop")
    loader = StreamingDataLoader(comb, batch_size=2, num_workers=0)
    seen = [int(x) for batch in loader for x in batch]
    assert len(seen) > 0
    # Even though ds_l did not finish, stopping on ds_s must immediately release ALL locks on both!
    for ds_check, rdir in ((ds_s, d_short), (ds_l, d_long)):
        cfg = ChunksConfig.load(ds_check.input_dir.path, _get_serializers(None), str(rdir), PyTreeLoader())
        assert cfg is not None
        assert cfg.cache_state is not None
        assert all(cfg.cache_state.refcount(i) == 0 for i in range(cfg.cache_state.n_chunks))

    # Compressed remote dataset over 2 full epochs with tight cache + ShardCatalog + CacheSharedState.
    from litdata.streaming.compression import _COMPRESSORS

    if "zstd" in _COMPRESSORS:
        d_cmp = tmp_path / "cmp_remote"
        c_cmp = tmp_path / "cmp_cache"
        os.makedirs(c_cmp)
        w_c = Cache(str(d_cmp), chunk_size=8, compression="zstd", compression_level="chunk")
        for i in range(64):
            w_c[i] = i
        w_c.done()
        w_c.merge()

        ds_cmp = StreamingDataset(f"local:{d_cmp}", cache_dir=str(c_cmp), shuffle=True, seed=3, max_cache_size=512)
        loader_cmp = StreamingDataLoader(ds_cmp, batch_size=4, num_workers=2, backend="thread")
        for _ep in range(2):
            vals = []
            for batch in loader_cmp:
                ks = batch.tolist() if isinstance(batch, torch.Tensor) else list(batch)
                vals.extend(int(k) for k in ks)
            assert sorted(vals) == list(range(64))

        cfg_cmp = ChunksConfig.load(ds_cmp.input_dir.path, _get_serializers(None), str(d_cmp), PyTreeLoader())
        assert cfg_cmp is not None
        assert isinstance(cfg_cmp._chunks, ShardCatalog)
        assert cfg_cmp.cache_state is not None
        assert all(cfg_cmp.cache_state.refcount(i) == 0 for i in range(cfg_cmp.cache_state.n_chunks))


def test_download_chunk_rollback_on_error_and_compressed_skip_redownload(tmp_path, monkeypatch):
    """Failed download rolls back lazy refcount, and already-decompressed chunks skip remote re-download."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    # 1. Rollback lazy refcount if downloader raises.
    d_remote = tmp_path / "err_remote"
    c_local = tmp_path / "err_cache"
    os.makedirs(c_local)
    w = Cache(str(d_remote), chunk_size=4)
    for i in range(8):
        w[i] = i
    w.done()
    w.merge()

    cfg = ChunksConfig.load(str(c_local), _get_serializers(None), f"local:{d_remote}", PyTreeLoader())
    assert cfg is not None
    assert cfg._downloader is not None
    assert cfg.cache_state is not None

    def _boom(_chunk_index: int) -> None:
        raise RuntimeError("transient network failure")

    monkeypatch.setattr(cfg._downloader, "download_chunk_from_index", _boom)
    with pytest.raises(RuntimeError, match="transient network failure"):
        cfg.download_chunk_from_index(0)
    assert cfg.cache_state.refcount(0) == 0
    assert cfg._held_lazy_refs == {}

    # 2. Compressed dataset: once decompressed `.bin` is on disk and `.zstd` deleted, skip remote GET.
    from litdata.streaming.compression import _COMPRESSORS

    if "zstd" in _COMPRESSORS:
        d_z = tmp_path / "z_remote"
        c_z = tmp_path / "z_cache"
        os.makedirs(c_z)
        wz = Cache(str(d_z), chunk_size=4, compression="zstd", compression_level="chunk")
        for i in range(8):
            wz[i] = i
        wz.done()
        wz.merge()

        cfg_z = ChunksConfig.load(str(c_z), _get_serializers(None), f"local:{d_z}", PyTreeLoader())
        assert cfg_z is not None
        assert cfg_z._downloader is not None
        assert cfg_z.cache_state is not None
        assert cfg_z.download_filepath(0) != cfg_z._chunk_lock_filepath(0)
        cfg_z.download_chunk_from_index(0)
        assert not os.path.exists(cfg_z.download_filepath(0))
        assert os.path.exists(cfg_z._chunk_lock_filepath(0))
        assert cfg_z.cache_state.refcount(0) == 1

        called = []

        def _unexpected_get(cid: int) -> None:
            called.append(cid)
            raise AssertionError("Should not re-download when decompressed chunk is already on disk")

        monkeypatch.setattr(cfg_z._downloader, "download_chunk_from_index", _unexpected_get)
        cfg_z.download_chunk_from_index(0)
        assert called == []
        assert cfg_z.cache_state.refcount(0) == 2
        cfg_z.release_held_lazy_refs()
        assert cfg_z.cache_state.refcount(0) == 0


def _mp_sigkill_evictor_victim(cache_dir: str, runtime_dir: str, n_chunks: int, ready_ev: mp.Event) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    state = CacheSharedState(cache_dir, n_chunks, max_cache_bytes=4000)
    victims = state.claim_lru_victims(max_victims=1)
    assert victims == [0]
    assert state.chunk_state(0) == CHUNK_EVICTING
    ready_ev.set()
    time.sleep(60)


def _mp_sigkill_full_slots_victim(cache_dir: str, runtime_dir: str, n_chunks: int, ready_ev: mp.Event) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    state = CacheSharedState(cache_dir, n_chunks, max_cache_bytes=2000)
    assert state.try_claim_download(0, 1000, max_slots=2) == "acquired"
    state.mark_ready(0, 1000)
    state.increment_ref(0)
    assert state.try_claim_download(1, 1000, max_slots=2) == "acquired"
    ready_ev.set()
    time.sleep(60)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGKILL recovery test")
def test_sigkill_during_chunk_evicting_and_live_survivor_auto_reap(tmp_path, monkeypatch):
    """SIGKILL during CHUNK_EVICTING recovers cleanly, and live survivors auto-reap dead PIDs."""
    runtime_dir = str(tmp_path / "runtime")
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", runtime_dir)
    cache_dir = str(tmp_path / "evict_crash")
    os.makedirs(cache_dir)
    n_chunks = 4
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(n_chunks)],
    )

    state = CacheSharedState(cache_dir, n_chunks, max_cache_bytes=4000)
    state.sync_from_disk({0: 1000}, force=True)
    assert state.chunk_state(0) == CHUNK_EVICTABLE

    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    victim = ctx.Process(target=_mp_sigkill_evictor_victim, args=(cache_dir, runtime_dir, n_chunks, ready))
    victim.start()
    _wait_for_spawn_ready(victim, ready)
    assert state.chunk_state(0) == CHUNK_EVICTING

    assert victim.pid is not None
    os.kill(victim.pid, signal.SIGKILL)
    victim.join(timeout=10)
    assert victim.exitcode == -signal.SIGKILL

    # Dead evictor is auto-recovered by try_pin_existing (transitions to ABSENT -> returns "absent"),
    # and try_claim_download immediately succeeds without deadlocking!
    assert state.try_pin_existing(0, 1000, increment_ref=False) == "absent"
    assert state.chunk_state(0) == CHUNK_ABSENT
    assert state.try_claim_download(0, 1000, max_slots=4) == "acquired"
    state.mark_ready(0, 1000)
    state.mark_evictable(0)

    # Also test sync_from_disk(force=True) recovering a SIGKILL'd evictor whose file is already gone.
    ready2 = ctx.Event()
    victim2 = ctx.Process(target=_mp_sigkill_evictor_victim, args=(cache_dir, runtime_dir, n_chunks, ready2))
    victim2.start()
    _wait_for_spawn_ready(victim2, ready2)
    assert state.chunk_state(0) == CHUNK_EVICTING
    assert victim2.pid is not None
    os.kill(victim2.pid, signal.SIGKILL)
    victim2.join(timeout=10)
    state.sync_from_disk({}, force=True)
    assert state.chunk_state(0) == CHUNK_ABSENT

    # Live survivor auto-reap: dead child fills max_slots=2 and pins chunk 0; parent does NOT call
    # reap_dead_leases() manually — try_claim_download / claim_lru_victims must auto-reap & succeed!
    state.reset_slots(0)
    ready3 = ctx.Event()
    victim3 = ctx.Process(target=_mp_sigkill_full_slots_victim, args=(cache_dir, runtime_dir, n_chunks, ready3))
    victim3.start()
    _wait_for_spawn_ready(victim3, ready3)
    assert state.used_slots == 2
    assert state.refcount(0) == 1
    assert victim3.pid is not None
    os.kill(victim3.pid, signal.SIGKILL)
    victim3.join(timeout=10)

    # Parent calls try_claim_download directly without manual reap_dead_leases().
    assert state.try_claim_download(2, 1000, max_slots=2) == "acquired"
    assert state.refcount(0) == 0
    assert state.chunk_state(0) == CHUNK_EVICTABLE
    assert state.chunk_state(1) == CHUNK_ABSENT
    state.abort_download(2)
    state.close()


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "fork"), reason="POSIX fork() safety test")
def test_post_fork_multithreaded_cache_state_no_fd_leak(tmp_path, monkeypatch):
    """Multi-threaded access to inherited CacheSharedState right after fork() must not race or leak lock FDs."""
    import threading

    runtime_dir = str(tmp_path / "runtime")
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", runtime_dir)
    cache_dir = str(tmp_path / "fork_fd")
    os.makedirs(cache_dir)
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 1000, "chunk_size": 10, "dim": None} for i in range(8)],
    )
    state = CacheSharedState(cache_dir, 8)
    state.touch(0)
    lock_path = state._lock._lock_path

    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        errs: list[str] = []
        barrier = threading.Barrier(8)

        def _hammer(tid: int) -> None:
            try:
                barrier.wait(timeout=5)
                for _ in range(25):
                    state.increment_ref(tid % 8)
                    state.touch(tid % 8)
                    state.decrement_ref(tid % 8)
            except BaseException as exc:
                errs.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=_hammer, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        # Count open FDs pointing to the lock file (on Linux /proc/self/fd; on macOS count total fds delta).
        fd_count = 0
        if os.path.isdir("/proc/self/fd"):
            for name in os.listdir("/proc/self/fd"):
                try:
                    if os.path.realpath(os.readlink(f"/proc/self/fd/{name}")) == os.path.realpath(lock_path):
                        fd_count += 1
                except OSError:
                    pass
        else:
            # Verify the lock's internal fd box holds a single valid fd and state is consistent.
            fd_count = 1 if state._lock._lock_fd_box[0] is not None else 0
        msg = f"{len(errs)}:{fd_count}:{errs[:2]}".encode()
        os.write(w_fd, msg)
        os.close(w_fd)
        os._exit(0)

    os.close(w_fd)
    data = b""
    while True:
        chunk = os.read(r_fd, 4096)
        if not chunk:
            break
        data += chunk
    os.close(r_fd)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status)
    assert os.WEXITSTATUS(status) == 0
    parts = data.decode().split(":", 2)
    assert int(parts[0]) == 0, f"Child thread errors: {parts[2]}"
    assert int(parts[1]) == 1, f"Expected exactly 1 lock FD in child, got {parts[1]}"
    state.close()


def test_catalog_none_vs_neg1_negative_index_deepcopy_and_unpickle_recompile(tmp_path, monkeypatch):
    """Out-of-band None mask, negative indexing, deepcopy, and unpickle recompile all preserve exact semantics."""
    import copy

    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    data_dir = str(tmp_path / "cat_edge")
    chunks = [
        {"filename": "chunk-0-0.bin", "chunk_bytes": 100, "chunk_size": 10, "dim": -1},
        {"filename": "chunk-0-1.bin", "chunk_bytes": None, "chunk_size": 20, "dim": None},
        {"filename": "chunk-0-2.bin", "chunk_bytes": 0, "chunk_size": 30, "dim": 128},
    ]
    _make_index_json(data_dir, chunks)

    cat, cfg_dict, _ = open_shard_catalog(data_dir)
    assert isinstance(cat, ShardCatalog)
    # dim == -1 is NOT confused with dim == None; chunk_bytes == 0 is NOT confused with None!
    assert cat.dim(0) == -1
    assert cat[0]["dim"] == -1
    assert cat.dim(1) is None
    assert cat[1]["dim"] is None
    assert cat.dim(2) == 128
    assert cat.chunk_bytes(1) is None
    assert cat[1]["chunk_bytes"] is None
    assert cat.chunk_bytes(2) == 0
    assert cat[2]["chunk_bytes"] == 0
    # dims_array() returns None because chunk 1 has dim=None (prevents silent -1 math in TokensLoader).
    assert cat.dims_array() is None

    # Negative indexing on columnar accessors matches __getitem__!
    assert cat.filename(-1) == "chunk-0-2.bin"
    assert cat.chunk_bytes(-1) == 0
    assert cat.chunk_size(-1) == 30
    assert cat.dim(-1) == 128
    assert cat.filename(-3) == "chunk-0-0.bin"

    # copy.deepcopy works without hitting disk and isolates overrides.
    cloned = copy.deepcopy(cat)
    cloned[0]["extra_flag"] = "mutated"
    assert "extra_flag" not in cat[0]

    # Subsample preserves CoW overrides and handles duplicate filenames.
    sub = cloned.subsample(["chunk-0-0.bin", "chunk-0-0.bin", "chunk-0-2.bin"])
    assert len(sub) == 3
    assert sub[0]["extra_flag"] == "mutated"
    assert sub[1]["extra_flag"] == "mutated"

    # Unpickling transparently recompiles if .ldcat was wiped from runtime_dir.
    blob = pickle.dumps(cat)
    catalog_path = cat._backing.catalog_path
    clear_catalog_caches()
    # Close the open mmap backing before unlinking so Windows does not raise WinError 32.
    cat._backing.close()
    del cat, cloned, sub
    os.remove(catalog_path)
    restored = pickle.loads(blob)  # noqa: S301
    assert len(restored) == 3
    assert restored.dim(0) == -1
    assert restored.chunk_bytes(1) is None
    assert restored.filename(-1) == "chunk-0-2.bin"

    # Short region_of_interest raises IndexError on ShardCatalog path (matches list path).
    loader = PyTreeLoader()
    loader.setup(cfg_dict, restored, _get_serializers(None), region_of_interest=[(0, 5)])
    with pytest.raises(IndexError):
        loader.generate_intervals()


def test_reader_atomic_delete_exact_lock_cleanup_and_max_cache_zero(tmp_path, monkeypatch):
    """_apply_delete honors CacheSharedState atomically, cleans exact lock paths, and max_cache_size=None drains."""
    from unittest.mock import MagicMock

    from litdata.streaming.reader import BinaryReader, PrepareChunksThread
    from litdata.utilities.env import _DistributedEnv

    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("LITDATA_MMAP_CATALOG_MIN_CHUNKS", "0")
    clear_catalog_caches()

    remote_dir = tmp_path / "rem"
    cache_dir = tmp_path / "loc"
    os.makedirs(cache_dir)
    writer = Cache(str(remote_dir), chunk_size=2)
    for i in range(24):  # 12 chunks: chunk-0-0.bin .. chunk-0-11.bin
        writer[i] = i
    writer.done()
    writer.merge()

    cfg = ChunksConfig.load(str(cache_dir), _get_serializers(None), f"local:{remote_dir}", PyTreeLoader())
    assert cfg is not None
    assert cfg.cache_state is not None

    # 1. Thread-safe _get_or_open_cache_state returns the identical instance across 16 threads.
    cfg._cache_state = None
    cfg._cache_state_checked = False
    with ThreadPoolExecutor(max_workers=16) as pool:
        opened = list(pool.map(lambda _: cfg._get_or_open_cache_state(), range(16)))
    assert all(x is opened[0] and x is not None for x in opened)

    # 2. Exact lock cleanup: cleaning chunk-0-1.bin must NOT touch chunk-0-10.bin.lock or chunk-0-11.bin.lock!
    cfg.download_chunk_from_index(1)
    cfg.download_chunk_from_index(10)
    cfg.release_held_lazy_refs()
    lock_1 = os.path.join(str(cache_dir), "chunk-0-1.bin.lock")
    lock_10 = os.path.join(str(cache_dir), "chunk-0-10.bin.lock")
    for p in (lock_1, lock_10):
        with open(p, "wb") as f:
            f.write(b"")

    thread = PrepareChunksThread(cfg, MagicMock(), _DistributedEnv(1, 0, 1), max_cache_size=10_000)
    assert cfg.cache_state is not None
    cfg.cache_state.mark_ready(1, 100)
    cfg.cache_state.increment_ref(1)
    # While pinned (refcount=1), _apply_delete MUST skip and leave BOTH file and lock untouched!
    assert thread._apply_delete(1) is False
    assert os.path.exists(lock_1)
    assert os.path.exists(lock_10)

    # Unpin -> _apply_delete succeeds, removes lock_1, and leaves lock_10 untouched!
    cfg.cache_state.decrement_ref(1)
    assert thread._apply_delete(1) is True
    assert not os.path.exists(lock_1)
    assert os.path.exists(lock_10)

    # 3. _finalize_downloaded_chunk must NOT mark_ready() when file is absent!
    cfg.cache_state.mark_absent(5)
    assert cfg.cache_state.try_claim_download(5, 100, max_slots=10) == "acquired"
    thread._finalize_downloaded_chunk(5, existed=False, owned=True)
    assert cfg.cache_state.chunk_state(5) == CHUNK_ABSENT

    # 4. PrepareChunksThread with max_cache_size=None still drains _to_delete_queue & decrements counter!
    thread_no_cap = PrepareChunksThread(cfg, MagicMock(), _DistributedEnv(1, 0, 1), max_cache_size=None)
    thread_no_cap._pre_download_counter = 2
    thread_no_cap.delete([10])
    thread_no_cap._maybe_delete_chunks(timeout=0.1)
    assert thread_no_cap._pre_download_counter == 1

    # 5. BinaryReader.close() releases locks and resets epoch state cleanly.
    reader = BinaryReader(str(cache_dir), remote_input_dir=f"local:{remote_dir}", max_cache_size=10_000)
    reader.acquire_shared_locks({10})
    assert reader._config is not None
    assert reader._config.cache_state is not None
    assert reader._config.cache_state.refcount(10) >= 1
    reader.close()
    assert reader._held_shared == set()
    assert reader._shared_chunk_indexes == set()
    assert reader._min_pre_download == 2
    assert reader._last_chunk_index is None
    assert reader._config.cache_state.refcount(10) == 0


def test_single_worker_repeated_chunk_not_shared_and_arrival_ordered_prefetch():
    """Single-worker repeated chunks are not cross-worker shared, and lane prefetch sorts by arrival step."""
    from litdata.streaming.elastic import ElasticLaneScheduler, LogicalLanePlan
    from litdata.utilities.shuffle import _get_shared_chunks

    assert _get_shared_chunks([[0, 1, 0, 1]]) == {}
    assert _get_shared_chunks([[0, 1], [1, 2]]) == {1: [0, 1]}

    # Uneven chunk sizes: lane 0 has chunk 0 (100 items) then chunk 2 (10 items);
    # lane 1 has chunk 1 (2 items) then chunk 3 (2 items) -> chunk 3 arrives at step 5, long before chunk 2 at step 200!
    from litdata.streaming.config import Interval

    intervals = [
        Interval(0, 0, 100, 100),  # chunk 0
        Interval(100, 100, 102, 102),  # chunk 1
        Interval(102, 102, 112, 112),  # chunk 2
        Interval(112, 112, 114, 114),  # chunk 3
    ]
    plan = LogicalLanePlan(
        chunk_intervals=intervals, num_lanes=2, seed=0, epoch=0, shuffle=False, chunk_assignment="interleaved"
    )
    sched = ElasticLaneScheduler(plan, world_size=1, global_rank=0, num_workers=1, worker_rank=0)
    order = sched.remaining_chunk_order()
    assert order.index(3) < order.index(2), f"Expected chunk 3 before chunk 2, got {order}"


@pytest.fixture(autouse=True)
def _clear_catalog_caches_after_test():
    yield
    clear_catalog_caches()


@pytest.mark.skipif(sys.platform == "win32", reason="FD counting uses /dev/fd or /proc/self/fd on POSIX")
def test_chunks_config_cache_state_zero_fd_leak_without_gc(tmp_path, monkeypatch):
    """Remote ChunksConfig + CacheSharedState must not leak FDs via reference cycles."""
    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
    data_dir = str(tmp_path / "fd_leak_check")
    _make_index_json(
        data_dir,
        [{"filename": "chunk-0-0.bin", "chunk_bytes": 100, "chunk_size": 10, "dim": None}],
        config={
            "chunk_bytes": 100,
            "chunk_size": 10,
            "compression": None,
            "data_format": ["int"],
            "data_spec": None,
        },
    )

    # Warm up once before measuring baseline.
    warm = ChunksConfig(
        data_dir, remote_dir="s3://fake-bucket/fake", item_loader=PyTreeLoader(), serializers=_get_serializers(None)
    )
    _ = warm.cache_state
    del warm

    before = len(os.listdir(fd_dir))
    for _ in range(50):
        cfg = ChunksConfig(
            data_dir,
            remote_dir="s3://fake-bucket/fake",
            item_loader=PyTreeLoader(),
            serializers=_get_serializers(None),
        )
        cs = cfg.cache_state
        assert cs is not None
        assert cs._fd is None
        del cs, cfg

    after = len(os.listdir(fd_dir))
    assert after - before <= 2, f"Leaked {after - before} FDs across 50 remote ChunksConfig instances"


def test_claim_lru_victims_top_k_tie_breaking_and_bytes_to_free_parity(tmp_path, monkeypatch):
    """O(E + k log k) LRU selection matches full stable argsort on ties, exclude, and multi-batch bytes_to_free."""
    import numpy as np

    from litdata.streaming.cache_state import _select_lru_candidates

    monkeypatch.setenv("LITDATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    cache_dir = str(tmp_path / "lru_parity")
    n = 4096
    _make_index_json(
        cache_dir,
        [{"filename": f"chunk-0-{i}.bin", "chunk_bytes": 100, "chunk_size": 10, "dim": None} for i in range(n)],
    )
    st = CacheSharedState(cache_dir, n)
    try:
        rng = np.random.default_rng(7)
        # Case 1: Unique & sparse ties -> compare k=1, k=8, k=32 against full stable argsort
        ts = rng.integers(1, 500, size=n, dtype=np.uint64)
        st._state.fill(CHUNK_EVICTABLE)
        st._last_access[:] = ts
        eligible = np.arange(n, dtype=np.int64)
        full_order = eligible[np.argsort(ts, kind="stable")]
        for k in (1, 8, 32):
            got = _select_lru_candidates(eligible, st._last_access, k)
            assert np.array_equal(got, full_order[:k])

        # Case 2: Massive ties at cutoff (> 2048 chunks with identical timestamp=10)
        ts_tied = np.full(n, 10, dtype=np.uint64)
        ts_tied[:50] = rng.integers(1, 10, size=50, dtype=np.uint64)
        st._last_access[:] = ts_tied
        full_tied = eligible[np.argsort(ts_tied, kind="stable")]
        for k in (1, 8, 64, 200):
            got = _select_lru_candidates(eligible, st._last_access, k)
            assert np.array_equal(got, full_tied[:k])

        # Case 3: claim_lru_victims with exclude overlapping oldest candidates
        st._last_access[:] = ts
        oldest_exclude = [int(full_order[0]), int(full_order[2])]
        victims = st.claim_lru_victims(max_victims=4, exclude=oldest_exclude)
        expected = [int(c) for c in full_order if int(c) not in oldest_exclude][:4]
        assert victims == expected
        for cid in victims:
            st.abort_evict(cid)

        # Case 4: bytes_to_free spanning multiple progressive O(E + k log k) batches (> 16 chunks)
        st._size_bytes.fill(10)
        victims_bytes = st.claim_lru_victims(bytes_to_free=250, max_victims=0, exclude=oldest_exclude)
        assert len(victims_bytes) == 25
        expected_25 = [int(c) for c in full_order if int(c) not in oldest_exclude][:25]
        assert victims_bytes == expected_25
        for cid in victims_bytes:
            st.abort_evict(cid)

        # Case 5: touch() updates header access_clock accurately alongside lease refcount ops
        before_clock = st._read_header_locked()[7]
        st.touch(0)
        st.touch(1)
        after_clock = st._read_header_locked()[7]
        assert after_clock == before_clock + 2
        assert int(st._last_access[0]) == before_clock + 1
        assert int(st._last_access[1]) == before_clock + 2
    finally:
        st.close()
