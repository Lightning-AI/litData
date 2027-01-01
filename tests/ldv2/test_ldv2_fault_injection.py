# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Fault-injection, concurrency, Peterson-barrier GC, and NodeCache self-healing tests for LDV2."""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litdata._rust import get_rust_module

if get_rust_module() is None:
    pytest.skip("litdata._litdata_rs extension is not available", allow_module_level=True)

import litdata as ld
from litdata.ldv2 import (
    BranchDeletedError,
    GcAbortedError,
    ReaderLease,
    SnapshotBeingGarbageCollectedError,
    VerificationError,
)


def _rows(start: int, count: int) -> list[dict[str, Any]]:
    return [{"id": i, "val": np.float32(i * 1.5)} for i in range(start, start + count)]


def test_concurrent_cas_append_auto_rebase(tmp_path: Path) -> None:
    """Spawns concurrent threads appending to `main`; CAS auto-rebase MUST preserve EVERY row with zero loss!"""
    uri = str(tmp_path / "cas_race")
    repo = ld.DatasetRepo(uri)
    repo.optimize(None, _rows(0, 20), chunk_size=10, message="init")

    def _worker(worker_idx: int) -> str:
        r = ld.DatasetRepo(uri)
        base = 1000 * (worker_idx + 1)
        snap = r.branch("main").append(_rows(base, 15), chunk_size=15, message=f"w{worker_idx}")
        return snap.id

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker, i) for i in range(4)]
        for f in futs:
            f.result()

    final = repo.branch("main").snapshot()
    assert final.total_rows == 20 + 4 * 15
    all_ids = [r["id"] for r in final.stream(columns=["id"])]
    expected = set(range(20))
    for w in range(4):
        expected |= set(range(1000 * (w + 1), 1000 * (w + 1) + 15))
    assert set(all_ids) == expected
    assert repo.verify("main", deep=True).ok


def test_deleted_branch_mid_tx_raises_branch_deleted_error(tmp_path: Path) -> None:
    """Deleting a branch after opening a handle triggers BranchDeletedError on commit."""
    uri = str(tmp_path / "del_branch")
    repo = ld.DatasetRepo(uri)
    repo.optimize(None, _rows(0, 10), chunk_size=10)
    b = repo.create_branch("ephemeral", source="main")

    # Delete the branch out from under `b`
    repo.delete_branch("ephemeral")
    with pytest.raises(BranchDeletedError):
        b.rename_columns({"val": "val2"})


def test_gc_fail_closed_on_heartbeat_without_born(tmp_path: Path) -> None:
    """Contract 2 §3: an orphaned `.hb` file without its paired `.born` MUST abort GC fail-closed (`GcAbortedError`)."""
    uri = str(tmp_path / "gc_hb_orphan")
    repo = ld.DatasetRepo(uri)
    repo.optimize(None, _rows(0, 10), chunk_size=10)
    store = repo._get_store()

    # Inject a lone `.hb` lease without matching `.born`
    store.put(
        "leases/writers/corrupt-tx-1.hb",
        json.dumps({"tx_id": "corrupt-tx-1", "heartbeat_unix_ms": int(time.time() * 1000)}).encode(),
        True,
    )
    with pytest.raises(GcAbortedError):
        repo.gc(retention_hours=0.0, min_retained_snapshots=1)


def test_gc_peterson_barrier_reader_lease_and_tombstone_race(tmp_path: Path) -> None:
    """Verifies Peterson barrier: active `gc/tombstone-*` aborts new `ReaderLease` cleanly."""
    uri = str(tmp_path / "peterson_race")
    repo = ld.DatasetRepo(uri)
    s1 = repo.optimize(None, _rows(0, 10), chunk_size=10)
    store = repo._get_store()

    # Simulate GC having published Phase-1 tombstone for s1
    store.put(
        "gc/tombstone-sim.json",
        json.dumps({"gc_tx": "gc-sim", "candidate_snapshots": [s1.id]}).encode(),
        True,
    )
    with pytest.raises(SnapshotBeingGarbageCollectedError):
        ReaderLease(store, s1.id, job_id="job-1", background_heartbeat=False).acquire()

    # Clean up simulated tombstone; acquiring lease now succeeds cleanly!
    store.delete("gc/tombstone-sim.json")
    with ReaderLease(store, s1.id, job_id="job-2", background_heartbeat=False) as rl:
        rl.assert_valid_before_mutation()


def test_gc_reclaims_unreferenced_objects_and_preserves_tags_leases_and_v1(tmp_path: Path) -> None:
    """Full two-phase GC sweep: deletes expired unreferenced snapshots/chunks, preserves tags/active leases/v1 files."""
    uri = str(tmp_path / "gc_sweep")
    repo = ld.DatasetRepo(uri)

    # Create s1 (tagged), s2 (will be unreferenced after overwrite), s3 (HEAD on main)
    s1 = repo.optimize(None, _rows(0, 10), chunk_size=10, message="s1")
    repo.create_tag("keep-s1", ref=s1)

    # Overwrite main with s2 (pinned by ReaderLease), then s3_dead (expired), then s4_head (HEAD)
    s2 = repo.optimize(None, _rows(100, 10), chunk_size=10, mode="overwrite", message="s2")
    s3_dead = repo.optimize(None, _rows(200, 10), chunk_size=10, mode="overwrite", message="s3-dead")
    s4_head = repo.optimize(None, _rows(300, 10), chunk_size=10, mode="overwrite", message="s4-head")

    # Place v1 legacy files + profiles/* to ensure GC NEVER deletes them!
    store = repo._get_store()
    store.put("index.json", b'{"chunks": []}', False)
    store.put("profiles/default.json", b'{"preset": "nvme"}', False)
    # Place an old orphan chunk directly in chunks/00/
    orphan_path = tmp_path / "gc_sweep" / "chunks" / "00" / f"{'00' * 16}.ld2"
    orphan_path.parent.mkdir(parents=True, exist_ok=True)
    orphan_path.write_bytes(b"orphan-garbage")
    # Backdate mtime of s3_dead snapshot & orphan chunk so retention/grace window triggers cleanly
    old_ts = time.time() - 48 * 3600
    os.utime(orphan_path, (old_ts, old_ts))
    os.utime(tmp_path / "gc_sweep" / "snapshots" / f"{s3_dead.id}.ldm", (old_ts, old_ts))
    # Also backdate s3_dead's chunk(s)
    s3_entries = s3_dead._load_base_page(0)
    s3_chunk_hex = s3_entries[0]["chunk_uuid_hex"]
    s3_chunk_file = tmp_path / "gc_sweep" / "chunks" / s3_chunk_hex[:2] / f"{s3_chunk_hex}.ld2"
    os.utime(s3_chunk_file, (old_ts, old_ts))

    # Hold an active ReaderLease on s2 during GC!
    with ReaderLease(store, s2.id, job_id="active-trainer", background_heartbeat=False):
        report = repo.gc(
            retention_hours=0.0,
            min_retained_snapshots=1,
            orphan_grace_hours=1.0,
            dry_run=False,
            cooldown_secs=0.0,
        )

    # s1 (tag), s2 (active ReaderLease), and s4_head (main branch) MUST ALL survive!
    assert s1.id in report.live_snapshots
    assert s2.id in report.live_snapshots
    assert s4_head.id in report.live_snapshots
    # s3_dead and its chunk + orphan chunk MUST be reclaimed!
    assert f"snapshots/{s3_dead.id}.ldm" in report.deleted_snapshots
    assert not (tmp_path / "gc_sweep" / "snapshots" / f"{s3_dead.id}.ldm").exists()
    assert not s3_chunk_file.exists()
    assert not orphan_path.exists()

    # Preserved control & v1 files MUST remain intact!
    assert (tmp_path / "gc_sweep" / "index.json").exists()
    assert (tmp_path / "gc_sweep" / "profiles" / "default.json").exists()
    assert (tmp_path / "gc_sweep" / "HEAD").exists()
    assert repo.verify("main", deep=True).ok
    assert repo.verify(s1.id, deep=True).ok
    assert repo.verify(s2.id, deep=True).ok


def test_corruption_detection_and_node_cache_self_healing(tmp_path: Path) -> None:
    """Verifies deep chunk verification catches bit flips and NodeCache heals corrupted blocks."""
    # Part 1: Local chunk bit-rot detection
    local_uri = str(tmp_path / "corrupt_local")
    repo_local = ld.DatasetRepo(local_uri)
    repo_local.optimize(None, _rows(0, 30), chunk_size=30)
    chunk_file = next((tmp_path / "corrupt_local" / "chunks").rglob("*.ld2"))
    raw = bytearray(chunk_file.read_bytes())
    raw[80] ^= 0xFF  # Flip payload byte -> breaks stripe CRC!
    chunk_file.write_bytes(bytes(raw))
    with pytest.raises((VerificationError, ValueError, RuntimeError)):
        repo_local.verify("main", deep=True)

    # Part 2: Hybrid NodeCache bit-rot self-healing on `memory://` cloud backend!
    mem_uri = f"memory://heal-{uuid.uuid4().hex}"
    cache_dir = tmp_path / "node_cache"
    repo_mem = ld.DatasetRepo(mem_uri, cache_dir=str(cache_dir), cache_block_size=4096)
    s = repo_mem.optimize(None, _rows(0, 40), chunk_size=20)

    # First read populates NodeCache
    first = s.take([0, 39], columns=["id", "val"])
    assert first["id"] == [0, 39]

    # Locate cached `.ldcb` files inside cache_dir and corrupt EVERY ONE of them on disk!
    blk_files = list(cache_dir.rglob("*.ldcb"))
    assert len(blk_files) > 0, "Expected NodeCache to have materialized `.ldcb` files"
    for bf in blk_files:
        bdata = bytearray(bf.read_bytes())
        bdata[0] ^= 0xAA  # Flip first byte -> breaks trailing 16B LDCB xxHash3-64 CRC!
        bf.write_bytes(bytes(bdata))

    # Next read MUST transparently detect CRC mismatch, auto-evict, re-fetch from memory:// store, and succeed!
    second = s.take([0, 39], columns=["id", "val"])
    assert second == first
    stats = repo_mem.cache_stats()
    assert stats is not None
    assert stats["cache_corrupt_evictions"] >= 1, f"Expected NodeCache to heal corruption, stats={stats}"


def test_fresh_lease_fast_path_detects_eviction_and_shared_scheduler_renews(tmp_path: Path) -> None:
    """Fresh-lease head_many fast path catches evicted/tampered leases and shared scheduler renews short leases."""
    import time

    from litdata.ldv2.exceptions import WriterLeaseExpiredError
    from litdata.ldv2.leases import WriterLease

    repo = ld.DatasetRepo(str(tmp_path / "lease_fp"))
    s0 = repo.optimize(None, _rows(0, 10), chunk_size=10)
    store = repo._get_store()

    # 1. Evicted .hb is caught on fresh-lease fast path
    with WriterLease(repo._get_store, base_snapshot_id=s0.id) as wl:
        store.delete(wl.hb_path)
        with pytest.raises(WriterLeaseExpiredError, match="heartbeat"):
            wl.assert_and_renew_before_commit([])

    # 2. Tampered .hb (changed ETag) is caught on fresh-lease fast path
    with WriterLease(repo._get_store, base_snapshot_id=s0.id) as wl:
        store.put(wl.hb_path, b'{"tx_id":"tampered"}', True)
        with pytest.raises(WriterLeaseExpiredError, match="heartbeat"):
            wl.assert_and_renew_before_commit([])

    # 3. Evicted .born is caught on fresh-lease fast path
    with WriterLease(repo._get_store, base_snapshot_id=s0.id) as wl:
        store.delete(wl.born_path)
        with pytest.raises(WriterLeaseExpiredError, match="birth marker"):
            wl.assert_and_renew_before_commit([])

    # 4. Evicted base ReaderLease is caught on fresh-lease fast path
    with WriterLease(repo._get_store, base_snapshot_id=s0.id) as wl:
        assert wl._base_reader_lease is not None
        store.delete(wl._base_reader_lease.path)
        with pytest.raises(WriterLeaseExpiredError, match="ReaderLease"):
            wl.assert_and_renew_before_commit([])

    # 5. Shared heartbeat scheduler renews a short-interval lease concurrently with repeated
    # assert_and_renew_before_commit() probes without false self-eviction from ETag rotation,
    # even when head_many() takes longer than hb_interval_secs.
    class _SlowHeadManyStore:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def head_many(self, paths: list[str], concurrency: int = 32) -> str:
            time.sleep(0.03)
            return self._inner.head_many(paths, concurrency)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    slow_store = _SlowHeadManyStore(store)
    with WriterLease(
        lambda: slow_store,
        base_snapshot_id=s0.id,
        hb_ttl_secs=10.0,
        hb_interval_secs=0.015,
        background_heartbeat=True,
    ) as wl:
        # Trigger fresh-lease fast path right after acquire while background heartbeat ticks during head_many
        wl.assert_and_renew_before_commit([])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and getattr(wl, "_hb_renew_seq", 0) < 2:
            wl.assert_and_renew_before_commit([])
            time.sleep(0.005)
        assert getattr(wl, "_hb_renew_seq", 0) >= 2
        for _ in range(5):
            wl.assert_and_renew_before_commit([])

    # 6. Leaked lease without explicit release() is pruned from _LEASE_SCHEDULER._active on GC
    import gc

    from litdata.ldv2.leases import _LEASE_SCHEDULER

    leaked = WriterLease(repo._get_store, hb_ttl_secs=60.0, hb_interval_secs=60.0, background_heartbeat=True).acquire()
    tok = leaked._sched_token
    assert tok is not None
    assert tok in _LEASE_SCHEDULER._active
    born_p, hb_p = leaked.born_path, leaked.hb_path
    del leaked
    gc.collect()
    assert tok not in _LEASE_SCHEDULER._active
    for p in (hb_p, born_p):
        store.delete(p)


def test_leases_never_resurrect_evicted_lease_when_put_omits_cas_token() -> None:
    """CAS-capable stores whose put() omits e_tag/version must never fall back to unconditional put()."""
    import hashlib

    from litdata.ldv2.exceptions import WriterLeaseExpiredError
    from litdata.ldv2.leases import WriterLease

    class _PutWithoutEtagStore:
        def __init__(self) -> None:
            self.data: dict[str, bytes] = {}
            self.calls: list[tuple[str, str]] = []

        @staticmethod
        def _etag(payload: bytes) -> str:
            return hashlib.sha256(payload).hexdigest()

        def put(self, path: str, data: bytes, overwrite: bool = False) -> str:
            self.calls.append(("put", path))
            self.data[path] = bytes(data)
            return "{}"

        def put_if_not_exists(self, path: str, data: bytes, overwrite: bool = False) -> str:
            self.calls.append(("put_if_not_exists", path))
            if path in self.data:
                raise FileExistsError(path)
            self.data[path] = bytes(data)
            return "{}"

        def put_if_match(
            self,
            path: str,
            data: bytes,
            expected_etag: str | None = None,
            expected_version: str | None = None,
            overwrite: bool = False,
        ) -> str:
            self.calls.append(("put_if_match", path))
            if path not in self.data:
                raise FileNotFoundError(path)
            cur_etag = self._etag(self.data[path])
            if expected_etag != cur_etag:
                raise RuntimeError("Ldv2CasConflictError: etag mismatch")
            self.data[path] = bytes(data)
            return json.dumps({"e_tag": self._etag(self.data[path]), "version": None})

        def get(self, path: str) -> tuple[bytes, str]:
            if path not in self.data:
                raise FileNotFoundError(path)
            payload = self.data[path]
            return payload, json.dumps({"e_tag": self._etag(payload), "version": None})

        def head(self, path: str) -> str:
            if path not in self.data:
                raise FileNotFoundError(path)
            return json.dumps({"e_tag": self._etag(self.data[path]), "version": None})

        def list_prefix(self, prefix: str) -> str:
            return json.dumps([k for k in self.data if k.startswith(prefix)])

        def delete(self, path: str) -> None:
            self.data.pop(path, None)

    # 1. Evicted ReaderLease must fail closed without resurrecting the file.
    st_r = _PutWithoutEtagStore()
    st_r.put("snapshots/s1.ldm", b"snap", True)
    rl = ReaderLease(st_r, "s1", job_id="job-evict", background_heartbeat=False).acquire()
    st_r.delete(rl.path)
    with pytest.raises(WriterLeaseExpiredError, match="ReaderLease"):
        rl.assert_valid_before_mutation()
    assert rl.path not in st_r.data
    assert [c for c in st_r.calls if c[1] == rl.path] == [("put", rl.path)]

    # 2. Live ReaderLease recovers CAS precondition via get() and renews via put_if_match().
    st_r_live = _PutWithoutEtagStore()
    st_r_live.put("snapshots/s1.ldm", b"snap", True)
    with ReaderLease(st_r_live, "s1", job_id="job-live", background_heartbeat=False) as rl_live:
        rl_live.assert_valid_before_mutation()
        assert ("put_if_match", rl_live.path) in st_r_live.calls
        assert rl_live.path in st_r_live.data

    # 3. Evicted WriterLease heartbeat must fail closed without resurrecting .hb.
    st_w = _PutWithoutEtagStore()
    wl = WriterLease(st_w, tx_id="tx-evict", background_heartbeat=False).acquire()
    st_w.delete(wl.hb_path)
    with pytest.raises(WriterLeaseExpiredError, match="WriterLease heartbeat"):
        wl.assert_and_renew_before_commit([])
    assert wl.hb_path not in st_w.data
    assert ("put", wl.hb_path) not in st_w.calls

    # 4. Live WriterLease recovers CAS precondition via get() and renews .hb via put_if_match().
    st_w_live = _PutWithoutEtagStore()
    with WriterLease(st_w_live, tx_id="tx-live", background_heartbeat=False) as wl_live:
        wl_live.assert_and_renew_before_commit([])
        assert ("put_if_match", wl_live.hb_path) in st_w_live.calls
        assert wl_live.hb_path in st_w_live.data


def test_leases_cas_conflict_recovery_requires_non_null_precondition() -> None:
    """CasConflict self-healing must fail closed when refreshed get() metadata omits e_tag/version."""
    from litdata.ldv2.exceptions import WriterLeaseExpiredError
    from litdata.ldv2.leases import WriterLease

    class Ldv2CasConflictError(RuntimeError):
        pass

    class _ConflictNoMetaStore:
        def __init__(self) -> None:
            self.data: dict[str, bytes] = {}
            self.put_if_match_calls: list[tuple[str, str | None, str | None]] = []

        def put(self, path: str, data: bytes, overwrite: bool = False) -> str:
            self.data[path] = bytes(data)
            return json.dumps({"e_tag": "etag-0", "version": None})

        def put_if_not_exists(self, path: str, data: bytes, overwrite: bool = False) -> str:
            self.data[path] = bytes(data)
            return json.dumps({"e_tag": "etag-0", "version": None})

        def put_if_match(
            self,
            path: str,
            data: bytes,
            expected_etag: str | None = None,
            expected_version: str | None = None,
            overwrite: bool = False,
        ) -> str:
            self.put_if_match_calls.append((path, expected_etag, expected_version))
            raise Ldv2CasConflictError("stale etag")

        def get(self, path: str) -> tuple[bytes, str]:
            return self.data[path], "{}"  # omits e_tag and version

        def head(self, path: str) -> str:
            if path not in self.data:
                raise FileNotFoundError(path)
            return "{}"

        def list_prefix(self, prefix: str) -> str:
            return json.dumps([k for k in self.data if k.startswith(prefix)])

        def delete(self, path: str) -> None:
            self.data.pop(path, None)

    st_r = _ConflictNoMetaStore()
    st_r.put("snapshots/s1.ldm", b"snap", True)
    rl = ReaderLease(st_r, "s1", job_id="job-conflict", background_heartbeat=False).acquire()
    with pytest.raises(WriterLeaseExpiredError, match="ReaderLease"):
        rl.assert_valid_before_mutation()
    assert all(etag is not None or ver is not None for _, etag, ver in st_r.put_if_match_calls)

    st_w = _ConflictNoMetaStore()
    wl = WriterLease(st_w, tx_id="tx-conflict", background_heartbeat=False).acquire()
    with pytest.raises(WriterLeaseExpiredError, match="WriterLease heartbeat"):
        wl.assert_and_renew_before_commit([])
    assert all(etag is not None or ver is not None for _, etag, ver in st_w.put_if_match_calls)
