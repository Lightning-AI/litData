# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Contract 2 §2.3 & §3 Two-File Writer Leases, Zombie-Writer Fence, & Peterson Reader Leases."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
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


def _list_tombstoned_snapshots(store: Any) -> set[str]:
    """Lists all active `gc/tombstone-*` files and returns the union of tombstoned snapshot IDs."""
    entries = json.loads(store.list_prefix("gc/tombstone-"))
    tombstoned: set[str] = set()
    for ent in entries:
        try:
            raw, _ = store.get(ent["path"])
            doc = json.loads(raw.decode("utf-8"))
            tombstoned.update(doc.get("candidate_snapshots", []))
        except FileNotFoundError:
            continue
    return tombstoned


def _list_tombstoned_keys(store: Any) -> set[str]:
    """Lists all active `gc/tombstone-*` files and returns the union of tombstoned object keys."""
    entries = json.loads(store.list_prefix("gc/tombstone-"))
    keys: set[str] = set()
    for ent in entries:
        try:
            raw, _ = store.get(ent["path"])
            doc = json.loads(raw.decode("utf-8"))
            keys.update(doc.get("candidate_keys", []))
        except FileNotFoundError:
            continue
    return keys


class ReaderLease:
    """Invisible reader / ref-mutator lease implementing the Contract 2 §3 Peterson barrier.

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
        zombie_margin_secs: float = DEFAULT_READER_ZOMBIE_MARGIN_SECS,
        background_heartbeat: bool = False,
    ) -> None:
        self._store = store
        self.snapshot_id = snapshot_id
        self.job_id = job_id or f"job-{uuid.uuid4().hex}"
        self.ttl_secs = ttl_secs
        self.heartbeat_interval_secs = heartbeat_interval_secs
        self.zombie_margin_secs = zombie_margin_secs
        self._background_heartbeat = background_heartbeat
        self.path = f"leases/readers/{snapshot_id}/{self.job_id}.json"
        self._owner_pid = os.getpid()
        self._last_ack_mono = 0.0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._acquired = False

    def _payload(self) -> bytes:
        return json.dumps(
            {
                "snapshot_id": self.snapshot_id,
                "job_id": self.job_id,
                "pid": os.getpid(),
                "ttl_secs": self.ttl_secs,
            }
        ).encode("utf-8")

    def acquire(self) -> ReaderLease:
        """Executes the Peterson barrier: write lease -> check tombstones + HEAD snapshot."""
        self._store.put(self.path, self._payload(), True)
        self._last_ack_mono = time.monotonic()
        self._acquired = True

        # Peterson barrier check #1: list gc/tombstone-*
        if self.snapshot_id in _list_tombstoned_snapshots(self._store):
            self.release()
            raise SnapshotBeingGarbageCollectedError(f"Snapshot {self.snapshot_id!r} is in an active GC tombstone")

        # Peterson barrier check #2: HEAD snapshots/<S>.ldm
        snap_path = f"snapshots/{self.snapshot_id}.ldm"
        try:
            self._store.head(snap_path)
        except FileNotFoundError as exc:
            self.release()
            raise SnapshotNotFoundError(f"Snapshot {self.snapshot_id!r} not found") from exc

        if self._background_heartbeat:
            self._start_heartbeat()
        return self

    def assert_valid_before_mutation(self) -> None:
        """Enforces the monotonic zombie fence before signing a ref CAS PutObject."""
        if not self._acquired:
            raise WriterLeaseExpiredError("ReaderLease not acquired")
        elapsed = time.monotonic() - self._last_ack_mono
        limit = max(0.0, self.ttl_secs - self.zombie_margin_secs)
        if elapsed > limit:
            raise WriterLeaseExpiredError(f"ReaderLease monotonic fence tripped ({elapsed:.1f}s > {limit:.1f}s)")
        # Renew immediately before ref CAS write
        self._store.put(self.path, self._payload(), True)
        self._last_ack_mono = time.monotonic()

    def _start_heartbeat(self) -> None:
        def _loop() -> None:
            while not self._stop_evt.wait(self.heartbeat_interval_secs):
                if os.getpid() != self._owner_pid:
                    return
                try:
                    self._store.put(self.path, self._payload(), True)
                    self._last_ack_mono = time.monotonic()
                except Exception:
                    return

        self._thread = threading.Thread(target=_loop, name=f"ldv2-rlease-{self.job_id[:8]}", daemon=True)
        self._thread.start()

    def release(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._acquired and os.getpid() == self._owner_pid:
            with contextlib.suppress(Exception):
                self._store.delete(self.path)
            self._acquired = False

    def __enter__(self) -> ReaderLease:
        return self.acquire()

    def __exit__(self, *args: Any) -> None:
        self.release()


class WriterLease:
    """Contract 2 §2.3 Two-File Writer Lease (`leases/writers/<tx_id>.born` + `.hb`).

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
        zombie_margin_secs: float = DEFAULT_WRITER_ZOMBIE_MARGIN_SECS,
        background_heartbeat: bool = True,
    ) -> None:
        self._store = store
        self.tx_id = tx_id or uuid.uuid4().hex
        self.base_snapshot_id = base_snapshot_id
        self.hb_ttl_secs = hb_ttl_secs
        self.hb_interval_secs = hb_interval_secs
        self.zombie_margin_secs = zombie_margin_secs
        self._background_heartbeat = background_heartbeat
        self.born_path = f"leases/writers/{self.tx_id}.born"
        self.hb_path = f"leases/writers/{self.tx_id}.hb"
        self._owner_pid = os.getpid()
        self._last_hb_ack_mono = 0.0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._base_reader_lease: ReaderLease | None = None
        self._acquired = False

    def _meta_bytes(self) -> bytes:
        return json.dumps(
            {
                "tx_id": self.tx_id,
                "pid": os.getpid(),
                "base_snapshot_id": self.base_snapshot_id,
                "hb_ttl_secs": self.hb_ttl_secs,
            }
        ).encode("utf-8")

    def acquire(self) -> WriterLease:
        payload = self._meta_bytes()
        # 1. Write immutable .born FIRST (conditional create -> immutable server LastModified!)
        self._store.put_if_not_exists(self.born_path, payload, True)
        # 2. Write initial .hb
        self._store.put(self.hb_path, payload, True)
        self._last_hb_ack_mono = time.monotonic()
        self._acquired = True

        # 3. Protect base snapshot if incremental
        if self.base_snapshot_id is not None:
            try:
                self._base_reader_lease = ReaderLease(
                    self._store,
                    self.base_snapshot_id,
                    job_id=f"writer-{self.tx_id}",
                    background_heartbeat=self._background_heartbeat,
                ).acquire()
            except Exception:
                self.release()
                raise

        if self._background_heartbeat:
            self._start_heartbeat()
        return self

    def assert_and_renew_before_commit(self, newly_written_ca_keys: list[str] | None = None) -> None:
        """Enforces the monotonic zombie-writer fence, renews `.hb`, and runs the
        Contract 2 §2.3 content-addressed resurrection guard before flipping refs!
        """
        if not self._acquired:
            raise WriterLeaseExpiredError("WriterLease not acquired")
        elapsed = time.monotonic() - self._last_hb_ack_mono
        limit = max(0.0, self.hb_ttl_secs - self.zombie_margin_secs)
        if elapsed > limit:
            raise WriterLeaseExpiredError(
                f"WriterLease monotonic fence tripped ({elapsed:.1f}s > {limit:.1f}s); aborting commit"
            )

        # Renew .hb right before signing the final CAS PutObject
        self._store.put(self.hb_path, self._meta_bytes(), True)
        self._last_hb_ack_mono = time.monotonic()

        # Content-addressed resurrection guard (Contract 2 §2.3 step 2):
        # Check gc/tombstone-* AND HEAD-verify every newly written content-addressed key!
        if newly_written_ca_keys:
            tombstoned = _list_tombstoned_keys(self._store)
            for key in newly_written_ca_keys:
                if key in tombstoned:
                    raise SnapshotBeingGarbageCollectedError(
                        f"Newly written content-addressed key {key!r} overlaps active GC tombstone"
                    )
                self._store.head(key)

    def _start_heartbeat(self) -> None:
        def _loop() -> None:
            while not self._stop_evt.wait(self.hb_interval_secs):
                if os.getpid() != self._owner_pid:
                    return
                try:
                    self._store.put(self.hb_path, self._meta_bytes(), True)
                    self._last_hb_ack_mono = time.monotonic()
                except Exception:
                    return

        self._thread = threading.Thread(target=_loop, name=f"ldv2-wlease-{self.tx_id[:8]}", daemon=True)
        self._thread.start()

    def release(self) -> None:
        """Releases writer lease in safe order: .hb BEFORE .born, then base reader lease."""
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._acquired and os.getpid() == self._owner_pid:
            # Always delete .hb BEFORE .born so GC never sees .hb without .born!
            with contextlib.suppress(Exception):
                self._store.delete(self.hb_path)
            with contextlib.suppress(Exception):
                self._store.delete(self.born_path)
            self._acquired = False
        if self._base_reader_lease is not None:
            self._base_reader_lease.release()
            self._base_reader_lease = None

    def __enter__(self) -> WriterLease:
        return self.acquire()

    def __exit__(self, *args: Any) -> None:
        self.release()
