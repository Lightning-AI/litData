# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Two-file writer leases, monotonic zombie-writer fence, and Peterson reader leases."""

from __future__ import annotations

import contextlib
import heapq
import json
import os
import threading
import time
import uuid
import weakref
from typing import Any

from litdata.ldv2.exceptions import (
    SnapshotBeingGarbageCollectedError,
    SnapshotNotFoundError,
    WriterLeaseExpiredError,
)

DEFAULT_WRITER_HB_TTL_SECS = 2 * 3600  # 2 hours
DEFAULT_WRITER_HB_INTERVAL_SECS = 15 * 60  # 15 minutes
DEFAULT_WRITER_ZOMBIE_MARGIN_SECS = 30 * 60  # 30 minutes (fence at 90 min)

DEFAULT_READER_LEASE_TTL_SECS = 4 * 3600  # 4 hours
DEFAULT_READER_HB_INTERVAL_SECS = 15 * 60  # 15 minutes
DEFAULT_READER_ZOMBIE_MARGIN_SECS = 30 * 60


class _SharedLeaseThread(threading.Thread):
    """Shared daemon lease-heartbeat thread exposing `.stop()` for clean test/process teardown."""

    def __init__(self, scheduler: _SharedLeaseScheduler, owner_pid: int) -> None:
        super().__init__(
            target=scheduler._run,
            args=(owner_pid, self),
            name="ldv2-lease-heartbeat",
            daemon=True,
        )
        self._scheduler = scheduler
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True
        with self._scheduler._cond:
            self._scheduler._cond.notify_all()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)


class _SharedLeaseScheduler:
    """Process-wide fork-safe daemon timer wheel for lease heartbeats.

    Avoids spawning and joining 2 OS threads on every short-lived commit while still
    renewing long-running leases promptly on schedule.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._pid = os.getpid()
        self._next_token = 1
        # token -> (interval_secs, backoff_secs, weakref(lease))
        self._active: dict[int, tuple[float, float, Any]] = {}
        # min-heap of (due_mono, token)
        self._heap: list[tuple[float, int]] = []
        self._thread: _SharedLeaseThread | None = None

    def _reset_after_fork(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._pid = os.getpid()
        self._next_token = 1
        self._active = {}
        self._heap = []
        self._thread = None

    def register(self, lease: Any, interval_secs: float) -> int:
        if os.getpid() != self._pid:
            self._reset_after_fork()
        interval = max(0.005, float(interval_secs))
        due = time.monotonic() + interval
        with self._cond:
            token = self._next_token
            self._next_token += 1

            def _on_gc(_ref: Any, tok: int = token) -> None:
                self.unregister(tok)

            lease_ref = weakref.ref(lease, _on_gc)
            prev_earliest = self._heap[0][0] if self._heap else None
            self._active[token] = (interval, 1.0, lease_ref)
            heapq.heappush(self._heap, (due, token))
            if self._thread is None or not self._thread.is_alive() or self._thread._stopped:
                t = _SharedLeaseThread(self, self._pid)
                self._thread = t
                t.start()
            elif prev_earliest is None or due < prev_earliest:
                self._cond.notify()
        return token

    def unregister(self, token: int | None) -> None:
        if token is None or os is None or os.getpid() != self._pid:
            return
        with self._lock:
            self._active.pop(token, None)
            if len(self._heap) > max(64, 4 * len(self._active)):
                self._heap = [(d, tok) for d, tok in self._heap if tok in self._active]
                heapq.heapify(self._heap)

    def _run(self, owner_pid: int, thread_ref: _SharedLeaseThread) -> None:
        while True:
            with self._cond:
                if thread_ref._stopped or os.getpid() != owner_pid:
                    return
                while self._heap and self._heap[0][1] not in self._active:
                    heapq.heappop(self._heap)
                if not self._heap:
                    self._cond.wait(timeout=30.0)
                    continue
                due, token = self._heap[0]
                now = time.monotonic()
                if due > now:
                    self._cond.wait(timeout=due - now)
                    continue
                heapq.heappop(self._heap)
                entry = self._active.get(token)
                if entry is None:
                    continue
                interval, backoff, lease_ref = entry

            if thread_ref._stopped or os.getpid() != owner_pid:
                return
            lease = lease_ref()
            if lease is None:
                self.unregister(token)
                continue

            status = "ok"
            try:
                status = lease._background_renew_tick()
            except Exception:
                status = "retry"
            finally:
                del lease

            with self._cond:
                if thread_ref._stopped or os.getpid() != owner_pid:
                    return
                if token not in self._active:
                    continue
                if status == "stop":
                    self._active.pop(token, None)
                elif status == "ok":
                    self._active[token] = (interval, 1.0, lease_ref)
                    heapq.heappush(self._heap, (time.monotonic() + interval, token))
                else:
                    next_backoff = min(max(backoff * 2.0, 1.0), 60.0)
                    wait_s = min(next_backoff, interval)
                    self._active[token] = (interval, next_backoff, lease_ref)
                    heapq.heappush(self._heap, (time.monotonic() + wait_s, token))


_LEASE_SCHEDULER = _SharedLeaseScheduler()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_LEASE_SCHEDULER._reset_after_fork)


def _list_active_tombstones(store: Any) -> tuple[set[str], set[str]]:
    """Single-pass scan of `gc/tombstone-*` returning `(tombstoned_snapshots, tombstoned_keys)`."""
    entries = json.loads(store.list_prefix("gc/"))
    snaps: set[str] = set()
    keys: set[str] = set()
    for ent in entries:
        if not ent["path"].startswith("gc/tombstone-"):
            continue
        try:
            raw, _ = store.get(ent["path"])
            doc = json.loads(raw.decode("utf-8"))
            snaps.update(doc.get("candidate_snapshots", []))
            keys.update(doc.get("candidate_keys", []))
        except FileNotFoundError:
            continue
    return snaps, keys


def _list_tombstoned_snapshots(store: Any) -> set[str]:
    """Lists all active `gc/tombstone-*` files and returns the union of tombstoned snapshot IDs."""
    snaps, _ = _list_active_tombstones(store)
    return snaps


def _list_tombstoned_keys(store: Any) -> set[str]:
    """Lists all active `gc/tombstone-*` files and returns the union of tombstoned object keys."""
    _, keys = _list_active_tombstones(store)
    return keys


class ReaderLease:
    """Invisible reader / ref-mutator lease implementing the Peterson GC barrier.

    Always writes `leases/readers/<snapshot_id>/<job_id>.json` FIRST, THEN checks
    `gc/tombstone-*` and `HEAD snapshots/<snapshot_id>.ldm`!
    """

    def __init__(
        self,
        store: Any,
        snapshot_id: str,
        job_id: str | None = None,
        ttl_secs: float = DEFAULT_READER_LEASE_TTL_SECS,
        heartbeat_interval_secs: float = DEFAULT_READER_HB_INTERVAL_SECS,
        zombie_margin_secs: float | None = None,
        background_heartbeat: bool = False,
    ) -> None:
        self._store_factory = store if callable(store) else (lambda: store)
        self.snapshot_id = snapshot_id
        self.job_id = job_id or f"job-{uuid.uuid4().hex}"
        self.ttl_secs = ttl_secs
        self.heartbeat_interval_secs = heartbeat_interval_secs
        self.zombie_margin_secs = (
            min(DEFAULT_READER_ZOMBIE_MARGIN_SECS, ttl_secs * 0.25)
            if zombie_margin_secs is None
            else zombie_margin_secs
        )
        self._background_heartbeat = background_heartbeat
        self.path = f"leases/readers/{snapshot_id}/{self.job_id}.json"
        self._owner_pid = os.getpid()
        self._state_lock = threading.RLock()
        self._last_ack_mono = 0.0
        self._etag: str | None = None
        self._version: str | None = None
        self._stop_evt = threading.Event()
        self._sched_token: int | None = None
        self._acquired = False

    def _payload(self, renew_seq: int = 0) -> bytes:
        return json.dumps(
            {
                "snapshot_id": self.snapshot_id,
                "job_id": self.job_id,
                "pid": os.getpid(),
                "ttl_secs": self.ttl_secs,
                "renew_seq": renew_seq,
            }
        ).encode("utf-8")

    @staticmethod
    def _parse_put_etag_version(put_res_json: Any) -> tuple[str | None, str | None]:
        if isinstance(put_res_json, str):
            try:
                doc = json.loads(put_res_json)
                if isinstance(doc, dict):
                    return doc.get("e_tag"), doc.get("version")
            except Exception:  # noqa: S110
                pass
        return None, None

    def _renew_cas_locked(self, st: Any) -> None:
        """Renew the reader lease via conditional CAS so a GC-evicted lease is never resurrected."""
        next_seq = getattr(self, "_renew_seq", 0) + 1
        payload = self._payload(renew_seq=next_seq)
        t_start = time.monotonic()
        if hasattr(st, "put_if_match"):
            etag, ver = self._etag, self._version
            if etag is None and ver is None:
                with contextlib.suppress(Exception):
                    _, meta_cur = st.get(self.path)
                    etag, ver = self._parse_put_etag_version(meta_cur)
            if etag is None and ver is None:
                self._acquired = False
                self._stop_evt.set()
                raise WriterLeaseExpiredError(
                    f"ReaderLease {self.path!r} was evicted or lacks a CAS precondition token"
                )
            try:
                res = st.put_if_match(self.path, payload, etag, ver, True)
            except Exception as exc:
                cls_name = type(exc).__name__
                if isinstance(exc, FileNotFoundError) or "CasConflict" in cls_name:
                    if "CasConflict" in cls_name:
                        with contextlib.suppress(Exception):
                            raw_cur, meta_cur = st.get(self.path)
                            cur_doc = json.loads(raw_cur.decode("utf-8"))
                            cur_etag, cur_ver = self._parse_put_etag_version(meta_cur)
                            if (
                                (cur_etag is not None or cur_ver is not None)
                                and cur_doc.get("job_id") == self.job_id
                                and int(cur_doc.get("renew_seq", -1)) >= getattr(self, "_renew_seq", 0)
                            ):
                                res = st.put_if_match(self.path, payload, cur_etag, cur_ver, True)
                                new_etag, new_ver = self._parse_put_etag_version(res)
                                self._etag = new_etag
                                self._version = new_ver
                                self._renew_seq = next_seq
                                self._last_ack_mono = t_start
                                return
                    self._acquired = False
                    self._stop_evt.set()
                    raise WriterLeaseExpiredError(
                        f"ReaderLease {self.path!r} was evicted or modified concurrently"
                    ) from exc
                raise
        else:
            res = st.put(self.path, payload, True)
        new_etag, new_ver = self._parse_put_etag_version(res)
        self._etag = new_etag
        self._version = new_ver
        self._renew_seq = next_seq
        self._last_ack_mono = t_start

    def acquire(self) -> ReaderLease:
        """Executes the Peterson barrier: write lease -> check tombstones + HEAD snapshot."""
        st = self._store_factory()
        t_start = time.monotonic()
        put_res = st.put(self.path, self._payload(renew_seq=0), True)
        etag, ver = self._parse_put_etag_version(put_res)
        with self._state_lock:
            self._etag = etag
            self._version = ver
            self._renew_seq = 0
            self._last_ack_mono = t_start
            self._acquired = True

        try:
            # Peterson barrier check #1: list gc/tombstone-*
            if self.snapshot_id in _list_tombstoned_snapshots(st):
                raise SnapshotBeingGarbageCollectedError(f"Snapshot {self.snapshot_id!r} is in an active GC tombstone")

            # Peterson barrier check #2: HEAD snapshots/<S>.ldm
            snap_path = f"snapshots/{self.snapshot_id}.ldm"
            try:
                st.head(snap_path)
            except FileNotFoundError as exc:
                raise SnapshotNotFoundError(f"Snapshot {self.snapshot_id!r} not found") from exc

            if self._background_heartbeat:
                self._start_heartbeat()
        except BaseException:
            self.release()
            raise
        return self

    def _is_fresh_locked(self) -> tuple[bool, float, float]:
        elapsed = time.monotonic() - self._last_ack_mono
        limit = max(0.0, self.ttl_secs - self.zombie_margin_secs)
        fresh_window = min(self.heartbeat_interval_secs * 0.5, limit * 0.25)
        is_fresh = elapsed < fresh_window and (self._etag is not None or self._version is not None)
        return is_fresh, elapsed, limit

    def assert_valid_before_mutation(self) -> None:
        """Enforces the monotonic zombie fence + CAS renewal (or ETag HEAD check if fresh) + Peterson check."""
        with self._state_lock:
            if not self._acquired:
                raise WriterLeaseExpiredError("ReaderLease not acquired")
            is_fresh, elapsed, limit = self._is_fresh_locked()
            if elapsed > limit:
                raise WriterLeaseExpiredError(f"ReaderLease monotonic fence tripped ({elapsed:.1f}s > {limit:.1f}s)")
            st = self._store_factory()
            if is_fresh and hasattr(st, "head_many"):
                metas = json.loads(st.head_many([self.path, f"snapshots/{self.snapshot_id}.ldm"], 2))
                lease_meta, snap_meta = metas[0], metas[1]
                if (
                    lease_meta is None
                    or lease_meta.get("e_tag") != self._etag
                    or lease_meta.get("version") != self._version
                ):
                    self._acquired = False
                    self._stop_evt.set()
                    raise WriterLeaseExpiredError(f"ReaderLease {self.path!r} was evicted or modified concurrently")
                if snap_meta is None:
                    raise WriterLeaseExpiredError(f"Snapshot {self.snapshot_id!r} was deleted")
                if self.snapshot_id in _list_tombstoned_snapshots(st):
                    raise WriterLeaseExpiredError(f"Snapshot {self.snapshot_id!r} entered a GC tombstone")
                return
            self._renew_cas_locked(st)
        # Re-check GC tombstones and snapshot existence after CAS renewal
        if self.snapshot_id in _list_tombstoned_snapshots(st):
            raise WriterLeaseExpiredError(f"Snapshot {self.snapshot_id!r} entered a GC tombstone")
        try:
            st.head(f"snapshots/{self.snapshot_id}.ldm")
        except FileNotFoundError as exc:
            raise WriterLeaseExpiredError(f"Snapshot {self.snapshot_id!r} was deleted") from exc

    def _background_renew_tick(self) -> str:
        if self._stop_evt.is_set() or os.getpid() != self._owner_pid:
            return "stop"
        try:
            with self._state_lock:
                if self._stop_evt.is_set() or not self._acquired or os.getpid() != self._owner_pid:
                    return "stop"
                self._renew_cas_locked(self._store_factory())
            return "ok"
        except WriterLeaseExpiredError:
            return "stop"
        except Exception:
            return "retry"

    def _start_heartbeat(self) -> None:
        self._sched_token = _LEASE_SCHEDULER.register(self, self.heartbeat_interval_secs)

    def release(self) -> None:
        self._stop_evt.set()
        tok = self._sched_token
        self._sched_token = None
        _LEASE_SCHEDULER.unregister(tok)
        if os.getpid() != self._owner_pid:
            # Forked child must never acquire a potentially deadlocked parent `_state_lock` or delete parent leases.
            self._acquired = False
            return
        with self._state_lock:
            should_delete = self._acquired
            if should_delete:
                self._acquired = False
                with contextlib.suppress(Exception):
                    self._store_factory().delete(self.path)

    def __enter__(self) -> ReaderLease:
        return self.acquire()

    def __exit__(self, *args: Any) -> None:
        self.release()


class WriterLease:
    """Two-file writer lease (``leases/writers/<tx_id>.born`` + ``.hb``).

    - `.born` is written ONCE via conditional create (`put_if_not_exists`) — immutable birth watermark!
    - `.hb` is renewed periodically (`2h` TTL) and fenced monotonically (`90 min` limit).
    - Optional `base_snapshot_id` automatically holds a Peterson-checked `ReaderLease` for multi-day
      incremental writers!
    """

    def __init__(
        self,
        store: Any,
        tx_id: str | None = None,
        base_snapshot_id: str | None = None,
        hb_ttl_secs: float = DEFAULT_WRITER_HB_TTL_SECS,
        hb_interval_secs: float = DEFAULT_WRITER_HB_INTERVAL_SECS,
        zombie_margin_secs: float | None = None,
        background_heartbeat: bool = True,
    ) -> None:
        self._store_factory = store if callable(store) else (lambda: store)
        self.tx_id = tx_id or uuid.uuid4().hex
        self.base_snapshot_id = base_snapshot_id
        self.hb_ttl_secs = hb_ttl_secs
        self.hb_interval_secs = hb_interval_secs
        self.zombie_margin_secs = (
            min(DEFAULT_WRITER_ZOMBIE_MARGIN_SECS, hb_ttl_secs * 0.25)
            if zombie_margin_secs is None
            else zombie_margin_secs
        )
        self._background_heartbeat = background_heartbeat
        self.born_path = f"leases/writers/{self.tx_id}.born"
        self.hb_path = f"leases/writers/{self.tx_id}.hb"
        self._owner_pid = os.getpid()
        self._state_lock = threading.RLock()
        self._last_hb_ack_mono = 0.0
        self._hb_etag: str | None = None
        self._hb_version: str | None = None
        self._stop_evt = threading.Event()
        self._sched_token: int | None = None
        self._base_reader_lease: ReaderLease | None = None
        self._acquired = False

    def _meta_bytes(self, renew_seq: int = 0) -> bytes:
        return json.dumps(
            {
                "tx_id": self.tx_id,
                "pid": os.getpid(),
                "base_snapshot_id": self.base_snapshot_id,
                "hb_ttl_secs": self.hb_ttl_secs,
                "renew_seq": renew_seq,
            }
        ).encode("utf-8")

    @staticmethod
    def _parse_put_etag_version(put_res_json: Any) -> tuple[str | None, str | None]:
        if isinstance(put_res_json, str):
            try:
                doc = json.loads(put_res_json)
                if isinstance(doc, dict):
                    return doc.get("e_tag"), doc.get("version")
            except Exception:  # noqa: S110
                pass
        return None, None

    def _renew_hb_cas_locked(self, st: Any) -> None:
        """Renew `.hb` using conditional CAS so a GC-deleted heartbeat can never be silently resurrected."""
        next_seq = getattr(self, "_hb_renew_seq", 0) + 1
        payload = self._meta_bytes(renew_seq=next_seq)
        t_start = time.monotonic()
        if hasattr(st, "put_if_match"):
            etag, ver = self._hb_etag, self._hb_version
            if etag is None and ver is None:
                with contextlib.suppress(Exception):
                    _, meta_cur = st.get(self.hb_path)
                    etag, ver = self._parse_put_etag_version(meta_cur)
            if etag is None and ver is None:
                self._acquired = False
                self._stop_evt.set()
                raise WriterLeaseExpiredError(
                    f"WriterLease heartbeat {self.hb_path!r} was evicted or lacks a CAS precondition token"
                )
            try:
                res = st.put_if_match(self.hb_path, payload, etag, ver, True)
            except Exception as exc:
                cls_name = type(exc).__name__
                if isinstance(exc, FileNotFoundError) or "CasConflict" in cls_name:
                    if "CasConflict" in cls_name:
                        with contextlib.suppress(Exception):
                            raw_cur, meta_cur = st.get(self.hb_path)
                            cur_doc = json.loads(raw_cur.decode("utf-8"))
                            cur_etag, cur_ver = self._parse_put_etag_version(meta_cur)
                            if (
                                (cur_etag is not None or cur_ver is not None)
                                and cur_doc.get("tx_id") == self.tx_id
                                and int(cur_doc.get("renew_seq", -1)) >= getattr(self, "_hb_renew_seq", 0)
                            ):
                                res = st.put_if_match(self.hb_path, payload, cur_etag, cur_ver, True)
                                new_etag, new_ver = self._parse_put_etag_version(res)
                                self._hb_etag = new_etag
                                self._hb_version = new_ver
                                self._hb_renew_seq = next_seq
                                self._last_hb_ack_mono = t_start
                                return
                    self._acquired = False
                    self._stop_evt.set()
                    raise WriterLeaseExpiredError(
                        f"WriterLease heartbeat {self.hb_path!r} was evicted or modified concurrently"
                    ) from exc
                raise
        else:
            res = st.put(self.hb_path, payload, True)
        new_etag, new_ver = self._parse_put_etag_version(res)
        self._hb_etag = new_etag
        self._hb_version = new_ver
        self._hb_renew_seq = next_seq
        self._last_hb_ack_mono = t_start

    def acquire(self) -> WriterLease:
        payload = self._meta_bytes(renew_seq=0)
        st = self._store_factory()
        # 1. Write immutable .born FIRST (conditional create -> immutable server LastModified!)
        st.put_if_not_exists(self.born_path, payload, True)
        # 2. Write initial .hb (clean up .born on failure so GC watermark isn't wedged)
        t_start = time.monotonic()
        try:
            hb_res = st.put_if_not_exists(self.hb_path, payload, True)
        except BaseException:
            with contextlib.suppress(Exception):
                st.delete(self.born_path)
            raise
        etag, ver = self._parse_put_etag_version(hb_res)
        with self._state_lock:
            self._hb_etag = etag
            self._hb_version = ver
            self._hb_renew_seq = 0
            self._last_hb_ack_mono = t_start
            self._acquired = True

        # 3. Protect base snapshot if incremental (align heartbeat interval & TTL with writer lease)
        if self.base_snapshot_id is not None:
            try:
                self._base_reader_lease = ReaderLease(
                    self._store_factory,
                    self.base_snapshot_id,
                    job_id=f"writer-{self.tx_id}",
                    ttl_secs=max(DEFAULT_READER_LEASE_TTL_SECS, self.hb_ttl_secs * 2.0),
                    heartbeat_interval_secs=self.hb_interval_secs,
                    zombie_margin_secs=self.zombie_margin_secs,
                    background_heartbeat=self._background_heartbeat,
                ).acquire()
            except BaseException:
                self.release()
                raise

        if self._background_heartbeat:
            self._start_heartbeat()
        return self

    def assert_and_renew_before_commit(self, newly_written_ca_keys: list[str] | None = None) -> None:
        """Enforces the monotonic zombie-writer fence, verifies/renews ``.hb`` and ``.born``,
        and runs the content-addressed resurrection guard before flipping refs.
        """
        st = self._store_factory()
        ca_keys = list(newly_written_ca_keys) if newly_written_ca_keys else []

        # Fast path for recently-acquired/renewed leases: verify `.born`, `.hb` (ETag+version),
        # base ReaderLease (ETag+version + snapshot HEAD), and all newly written CA keys in one
        # parallel `head_many` batch + one `gc/` tombstone scan — avoiding 2 extra CAS writes/fsyncs.
        # Hold wl._state_lock (and rlease._state_lock in strict wl -> rlease order) across
        # `head_many` so our own background heartbeat cannot rotate ETags in flight.
        used_fresh_batch = False
        rlease = self._base_reader_lease
        with contextlib.ExitStack() as lock_stack:
            lock_stack.enter_context(self._state_lock)
            if not self._acquired:
                raise WriterLeaseExpiredError("WriterLease not acquired")
            elapsed = time.monotonic() - self._last_hb_ack_mono
            limit = max(0.0, self.hb_ttl_secs - self.zombie_margin_secs)
            if elapsed > limit:
                raise WriterLeaseExpiredError(
                    f"WriterLease monotonic fence tripped ({elapsed:.1f}s > {limit:.1f}s); aborting commit"
                )
            fresh_window = min(self.hb_interval_secs * 0.5, limit * 0.25)
            w_fresh = elapsed < fresh_window and (self._hb_etag is not None or self._hb_version is not None)
            if w_fresh and hasattr(st, "head_many"):
                can_probe = False
                if rlease is None:
                    can_probe = True
                else:
                    lock_stack.enter_context(rlease._state_lock)
                    if not rlease._acquired:
                        raise WriterLeaseExpiredError("ReaderLease not acquired")
                    r_fresh, r_elapsed, r_limit = rlease._is_fresh_locked()
                    if r_elapsed > r_limit:
                        raise WriterLeaseExpiredError(
                            f"ReaderLease monotonic fence tripped ({r_elapsed:.1f}s > {r_limit:.1f}s)"
                        )
                    can_probe = r_fresh

                if can_probe:
                    probe_paths = [self.born_path, self.hb_path]
                    if rlease is not None:
                        probe_paths.append(rlease.path)
                        probe_paths.append(f"snapshots/{rlease.snapshot_id}.ldm")
                    ca_offset = len(probe_paths)
                    probe_paths.extend(ca_keys)
                    metas = json.loads(st.head_many(probe_paths, 32))
                    if metas[0] is None:
                        self._acquired = False
                        self._stop_evt.set()
                        raise WriterLeaseExpiredError(f"WriterLease birth marker {self.born_path!r} was evicted")
                    hb_meta = metas[1]
                    if (
                        hb_meta is None
                        or hb_meta.get("e_tag") != self._hb_etag
                        or hb_meta.get("version") != self._hb_version
                    ):
                        self._acquired = False
                        self._stop_evt.set()
                        raise WriterLeaseExpiredError(
                            f"WriterLease heartbeat {self.hb_path!r} was evicted or modified concurrently"
                        )
                    if rlease is not None:
                        rl_meta, snap_meta = metas[2], metas[3]
                        if (
                            rl_meta is None
                            or rl_meta.get("e_tag") != rlease._etag
                            or rl_meta.get("version") != rlease._version
                        ):
                            rlease._acquired = False
                            rlease._stop_evt.set()
                            raise WriterLeaseExpiredError(
                                f"ReaderLease {rlease.path!r} was evicted or modified concurrently"
                            )
                        if snap_meta is None:
                            raise WriterLeaseExpiredError(f"Snapshot {rlease.snapshot_id!r} was deleted")
                    for key, meta in zip(ca_keys, metas[ca_offset:]):
                        if meta is None:
                            raise FileNotFoundError(f"Newly written key {key!r} disappeared before commit")
                    used_fresh_batch = True

        if used_fresh_batch:
            if rlease is not None or ca_keys:
                tomb_snaps, tomb_keys = _list_active_tombstones(st)
                if rlease is not None and rlease.snapshot_id in tomb_snaps:
                    raise WriterLeaseExpiredError(f"Snapshot {rlease.snapshot_id!r} entered a GC tombstone")
                for key in ca_keys:
                    if key in tomb_keys:
                        raise SnapshotBeingGarbageCollectedError(
                            f"Newly written content-addressed key {key!r} overlaps active GC tombstone"
                        )
            return

        with self._state_lock:
            # Verify immutable .born still exists (detects GC lease eviction!)
            try:
                st.head(self.born_path)
            except FileNotFoundError as exc:
                self._acquired = False
                self._stop_evt.set()
                raise WriterLeaseExpiredError(f"WriterLease birth marker {self.born_path!r} was evicted") from exc
            # Renew .hb via CAS right before signing the final ref CAS PutObject
            self._renew_hb_cas_locked(st)

        if rlease is not None:
            rlease.assert_valid_before_mutation()

        # Content-addressed resurrection guard:
        # Check gc/tombstone-* AND HEAD-verify every newly written content-addressed key!
        if ca_keys:
            tombstoned = _list_tombstoned_keys(st)
            for key in ca_keys:
                if key in tombstoned:
                    raise SnapshotBeingGarbageCollectedError(
                        f"Newly written content-addressed key {key!r} overlaps active GC tombstone"
                    )
            if hasattr(st, "head_many") and len(ca_keys) > 1:
                metas = json.loads(st.head_many(ca_keys, 32))
                for key, meta in zip(ca_keys, metas):
                    if meta is None:
                        raise FileNotFoundError(f"Newly written key {key!r} disappeared before commit")
            else:
                for key in ca_keys:
                    st.head(key)

    def _background_renew_tick(self) -> str:
        if self._stop_evt.is_set() or os.getpid() != self._owner_pid:
            return "stop"
        try:
            # Serialize heartbeat PUT against release() so a slow in-flight cloud PUT
            # can never recreate `.hb` after release() deleted `.hb` and `.born`!
            with self._state_lock:
                if self._stop_evt.is_set() or not self._acquired or os.getpid() != self._owner_pid:
                    return "stop"
                self._renew_hb_cas_locked(self._store_factory())
            return "ok"
        except WriterLeaseExpiredError:
            return "stop"
        except Exception:
            return "retry"

    def _start_heartbeat(self) -> None:
        self._sched_token = _LEASE_SCHEDULER.register(self, self.hb_interval_secs)

    def release(self) -> None:
        """Releases writer lease in safe order: .hb BEFORE .born, then base reader lease."""
        self._stop_evt.set()
        tok = self._sched_token
        self._sched_token = None
        _LEASE_SCHEDULER.unregister(tok)
        if os.getpid() != self._owner_pid:
            # Forked child must never acquire a potentially deadlocked parent `_state_lock` or delete parent leases.
            self._acquired = False
            if self._base_reader_lease is not None:
                self._base_reader_lease.release()
                self._base_reader_lease = None
            return
        with self._state_lock:
            should_delete = self._acquired
            if should_delete:
                self._acquired = False
                # Always delete .hb BEFORE .born while holding _state_lock so no heartbeat PUT
                # can interleave, and ONLY delete .born if .hb deletion succeeded!
                hb_deleted = False
                with contextlib.suppress(Exception):
                    self._store_factory().delete(self.hb_path)
                    hb_deleted = True
                if hb_deleted:
                    with contextlib.suppress(Exception):
                        self._store_factory().delete(self.born_path)
        if self._base_reader_lease is not None:
            self._base_reader_lease.release()
            self._base_reader_lease = None

    def __enter__(self) -> WriterLease:
        return self.acquire()

    def __exit__(self, *args: Any) -> None:
        self.release()
