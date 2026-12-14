# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Two-file writer leases, monotonic zombie-writer fence, and Peterson reader leases."""

from __future__ import annotations

import contextlib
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


class _LeaseHeartbeatThread(threading.Thread):
    """Daemon lease-heartbeat thread exposing `.stop()` so test/process teardown stops it cleanly."""

    def __init__(self, target: Any, name: str, stop_evt: threading.Event) -> None:
        super().__init__(target=target, name=name, daemon=True)
        self._stop_evt = stop_evt

    def stop(self) -> None:
        self._stop_evt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)


def _list_tombstoned_snapshots(store: Any) -> set[str]:
    """Lists all active `gc/tombstone-*` files and returns the union of tombstoned snapshot IDs."""
    entries = json.loads(store.list_prefix("gc/"))
    tombstoned: set[str] = set()
    for ent in entries:
        if not ent["path"].startswith("gc/tombstone-"):
            continue
        try:
            raw, _ = store.get(ent["path"])
            doc = json.loads(raw.decode("utf-8"))
            tombstoned.update(doc.get("candidate_snapshots", []))
        except FileNotFoundError:
            continue
    return tombstoned


def _list_tombstoned_keys(store: Any) -> set[str]:
    """Lists all active `gc/tombstone-*` files and returns the union of tombstoned object keys."""
    entries = json.loads(store.list_prefix("gc/"))
    keys: set[str] = set()
    for ent in entries:
        if not ent["path"].startswith("gc/tombstone-"):
            continue
        try:
            raw, _ = store.get(ent["path"])
            doc = json.loads(raw.decode("utf-8"))
            keys.update(doc.get("candidate_keys", []))
        except FileNotFoundError:
            continue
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
        self._thread: _LeaseHeartbeatThread | None = None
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
        if (self._etag is not None or self._version is not None) and hasattr(st, "put_if_match"):
            try:
                res = st.put_if_match(self.path, payload, self._etag, self._version, True)
            except Exception as exc:
                cls_name = type(exc).__name__
                if isinstance(exc, FileNotFoundError) or "CasConflict" in cls_name:
                    if "CasConflict" in cls_name:
                        with contextlib.suppress(Exception):
                            raw_cur, meta_cur = st.get(self.path)
                            cur_doc = json.loads(raw_cur.decode("utf-8"))
                            if cur_doc.get("job_id") == self.job_id and int(cur_doc.get("renew_seq", -1)) >= getattr(
                                self, "_renew_seq", 0
                            ):
                                m = json.loads(meta_cur) if meta_cur else {}
                                cur_etag, cur_ver = m.get("e_tag"), m.get("version")
                                res = st.put_if_match(self.path, payload, cur_etag, cur_ver, True)
                                etag, ver = self._parse_put_etag_version(res)
                                self._etag = etag
                                self._version = ver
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
        etag, ver = self._parse_put_etag_version(res)
        self._etag = etag
        self._version = ver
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

    def assert_valid_before_mutation(self) -> None:
        """Enforces the monotonic zombie fence + CAS renewal + Peterson check before ref CAS."""
        with self._state_lock:
            if not self._acquired:
                raise WriterLeaseExpiredError("ReaderLease not acquired")
            elapsed = time.monotonic() - self._last_ack_mono
            limit = max(0.0, self.ttl_secs - self.zombie_margin_secs)
            if elapsed > limit:
                raise WriterLeaseExpiredError(f"ReaderLease monotonic fence tripped ({elapsed:.1f}s > {limit:.1f}s)")
            st = self._store_factory()
            self._renew_cas_locked(st)
        # Re-check GC tombstones and snapshot existence after CAS renewal
        if self.snapshot_id in _list_tombstoned_snapshots(st):
            raise WriterLeaseExpiredError(f"Snapshot {self.snapshot_id!r} entered a GC tombstone")
        try:
            st.head(f"snapshots/{self.snapshot_id}.ldm")
        except FileNotFoundError as exc:
            raise WriterLeaseExpiredError(f"Snapshot {self.snapshot_id!r} was deleted") from exc

    def _start_heartbeat(self) -> None:
        stop_evt = self._stop_evt
        interval = self.heartbeat_interval_secs
        owner_pid = self._owner_pid
        lease_ref = weakref.ref(self)
        weakref.finalize(self, stop_evt.set)

        def _loop() -> None:
            backoff = 1.0
            while True:
                wait_s = interval if backoff <= 1.0 else min(backoff, interval)
                if stop_evt.wait(wait_s):
                    return
                if os.getpid() != owner_pid:
                    return
                lease = lease_ref()
                if lease is None:
                    return
                try:
                    with lease._state_lock:
                        if stop_evt.is_set() or not lease._acquired or os.getpid() != owner_pid:
                            return
                        lease._renew_cas_locked(lease._store_factory())
                    backoff = 1.0
                except WriterLeaseExpiredError:
                    return
                except Exception:
                    # Retry transient network/credential errors with bounded backoff rather than
                    # silently letting the lease expire on a single 503 blip.
                    backoff = min(backoff * 2.0, 60.0)
                finally:
                    del lease

        self._thread = _LeaseHeartbeatThread(target=_loop, name=f"ldv2-rlease-{self.job_id[:8]}", stop_evt=stop_evt)
        self._thread.start()

    def release(self) -> None:
        self._stop_evt.set()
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
        if self._thread is not None:
            self._thread.stop()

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
        self._thread: _LeaseHeartbeatThread | None = None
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
        """Renew `.hb` using conditional CAS when etag/version is known so a GC-deleted
        heartbeat can never be silently resurrected.
        """
        next_seq = getattr(self, "_hb_renew_seq", 0) + 1
        payload = self._meta_bytes(renew_seq=next_seq)
        t_start = time.monotonic()
        if (self._hb_etag is not None or self._hb_version is not None) and hasattr(st, "put_if_match"):
            try:
                res = st.put_if_match(self.hb_path, payload, self._hb_etag, self._hb_version, True)
            except Exception as exc:
                cls_name = type(exc).__name__
                if isinstance(exc, FileNotFoundError) or "CasConflict" in cls_name:
                    if "CasConflict" in cls_name:
                        with contextlib.suppress(Exception):
                            raw_cur, meta_cur = st.get(self.hb_path)
                            cur_doc = json.loads(raw_cur.decode("utf-8"))
                            if cur_doc.get("tx_id") == self.tx_id and int(cur_doc.get("renew_seq", -1)) >= getattr(
                                self, "_hb_renew_seq", 0
                            ):
                                m = json.loads(meta_cur) if meta_cur else {}
                                cur_etag, cur_ver = m.get("e_tag"), m.get("version")
                                res = st.put_if_match(self.hb_path, payload, cur_etag, cur_ver, True)
                                etag, ver = self._parse_put_etag_version(res)
                                self._hb_etag = etag
                                self._hb_version = ver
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
        etag, ver = self._parse_put_etag_version(res)
        self._hb_etag = etag
        self._hb_version = ver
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
        """Enforces the monotonic zombie-writer fence, renews ``.hb`` via CAS, verifies ``.born``,
        and runs the content-addressed resurrection guard before flipping refs.
        """
        st = self._store_factory()
        with self._state_lock:
            if not self._acquired:
                raise WriterLeaseExpiredError("WriterLease not acquired")
            elapsed = time.monotonic() - self._last_hb_ack_mono
            limit = max(0.0, self.hb_ttl_secs - self.zombie_margin_secs)
            if elapsed > limit:
                raise WriterLeaseExpiredError(
                    f"WriterLease monotonic fence tripped ({elapsed:.1f}s > {limit:.1f}s); aborting commit"
                )
            # Verify immutable .born still exists (detects GC lease eviction!)
            try:
                st.head(self.born_path)
            except FileNotFoundError as exc:
                self._acquired = False
                self._stop_evt.set()
                raise WriterLeaseExpiredError(f"WriterLease birth marker {self.born_path!r} was evicted") from exc
            # Renew .hb via CAS right before signing the final ref CAS PutObject
            self._renew_hb_cas_locked(st)

        if self._base_reader_lease is not None:
            self._base_reader_lease.assert_valid_before_mutation()

        # Content-addressed resurrection guard:
        # Check gc/tombstone-* AND HEAD-verify every newly written content-addressed key!
        if newly_written_ca_keys:
            tombstoned = _list_tombstoned_keys(st)
            for key in newly_written_ca_keys:
                if key in tombstoned:
                    raise SnapshotBeingGarbageCollectedError(
                        f"Newly written content-addressed key {key!r} overlaps active GC tombstone"
                    )
            if hasattr(st, "head_many") and len(newly_written_ca_keys) > 1:
                metas = json.loads(st.head_many(newly_written_ca_keys, 32))
                for key, meta in zip(newly_written_ca_keys, metas):
                    if meta is None:
                        raise FileNotFoundError(f"Newly written key {key!r} disappeared before commit")
            else:
                for key in newly_written_ca_keys:
                    st.head(key)

    def _start_heartbeat(self) -> None:
        stop_evt = self._stop_evt
        interval = self.hb_interval_secs
        owner_pid = self._owner_pid
        lease_ref = weakref.ref(self)
        weakref.finalize(self, stop_evt.set)

        def _loop() -> None:
            backoff = 1.0
            while True:
                wait_s = interval if backoff <= 1.0 else min(backoff, interval)
                if stop_evt.wait(wait_s):
                    return
                if os.getpid() != owner_pid:
                    return
                lease = lease_ref()
                if lease is None:
                    return
                try:
                    # Serialize heartbeat PUT against release() so a slow in-flight cloud PUT
                    # can never recreate `.hb` after release() deleted `.hb` and `.born`!
                    with lease._state_lock:
                        if stop_evt.is_set() or not lease._acquired or os.getpid() != owner_pid:
                            return
                        lease._renew_hb_cas_locked(lease._store_factory())
                    backoff = 1.0
                except WriterLeaseExpiredError:
                    return
                except Exception:
                    backoff = min(backoff * 2.0, 60.0)
                finally:
                    del lease

        self._thread = _LeaseHeartbeatThread(target=_loop, name=f"ldv2-wlease-{self.tx_id[:8]}", stop_evt=stop_evt)
        self._thread.start()

    def release(self) -> None:
        """Releases writer lease in safe order: .hb BEFORE .born, then base reader lease."""
        self._stop_evt.set()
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
        if self._thread is not None:
            self._thread.stop()
        if self._base_reader_lease is not None:
            self._base_reader_lease.release()
            self._base_reader_lease = None

    def __enter__(self) -> WriterLease:
        return self.acquire()

    def __exit__(self, *args: Any) -> None:
        self.release()
