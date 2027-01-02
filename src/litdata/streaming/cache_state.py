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

"""Node-wide file-backed mmap cache state and cross-process coordination.

Replaces per-chunk ``.cnt`` / ``.cnt.lock`` files, ``.litdata_cache_slots`` files,
and hot-path ``os.scandir()`` directory scans with a single fixed-layout ``mmap``
state file in the node-local runtime directory (outside ``cache_dir`` and outside
``/dev/shm`` so Docker 64 MiB ``/dev/shm`` limits and ``os.listdir(cache_dir)``
expectations are never affected).

Provides:
- Atomic multi-rank / multi-worker chunk reference counting
- Exact byte-accurate node-wide ``used_bytes`` tracking and slot budgeting
- Logical-clock LRU victim selection across all ranks sharing ``cache_dir``
- Per-process PID lease tracking with deterministic ``SIGKILL`` crash recovery
- Cross-platform locking (OFD ``fcntl.flock`` on Linux/macOS, ``FileLock`` on
  Windows) paired with fork-safe in-process ``threading.Lock``
"""

from __future__ import annotations

import hashlib
import logging
import mmap
import os
import struct
import sys
import threading
import time
import weakref
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from typing import Any

import numpy as np
from filelock import FileLock, Timeout

from litdata.streaming.catalog import get_runtime_dir

if sys.platform != "win32":
    import fcntl
else:
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("litdata.streaming.cache_state")

_STATE_MAGIC = b"LDCST001"
_STATE_VERSION = 1
# Header (64 bytes):
# magic(8), version(4), n_chunks(4), max_leases(4), reserved_slots(4),
# used_bytes(8), max_cache_bytes(8), access_clock(8), initialized(8), generation(8)
_HEADER_STRUCT = struct.Struct("<8sIIIIQQQQQ")
_HEADER_SIZE = _HEADER_STRUCT.size  # 64 bytes
_ACCESS_CLOCK_OFFSET = 40
_U64_STRUCT = struct.Struct("<Q")
_FLOCK_EX = fcntl.LOCK_EX if fcntl is not None else 0
_FLOCK_UN = fcntl.LOCK_UN if fcntl is not None else 0

CHUNK_ABSENT = 0
CHUNK_DOWNLOADING = 1
CHUNK_READY = 2
CHUNK_EVICTABLE = 3
CHUNK_EVICTING = 4

_MAX_LEASES = 256
_MAX_TRACKED_PER_LEASE = 256
_LEASE_ROW_BYTES = _MAX_TRACKED_PER_LEASE * 4
_I32_STRUCT = struct.Struct("<i")
_I64_STRUCT = struct.Struct("<q")
_EMPTY_LEASE_ROW = b"\xff" * _LEASE_ROW_BYTES
_ZERO_LEASE_ROW = b"\x00" * _LEASE_ROW_BYTES

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_FORK_EPOCH: int = 0


def _before_fork() -> None:
    _THREAD_LOCKS_GUARD.acquire()


def _after_fork_parent() -> None:
    _THREAD_LOCKS_GUARD.release()


def _reset_after_fork() -> None:
    """Reset module-level locks in a forked child so no lock is inherited held."""
    global _THREAD_LOCKS_GUARD, _THREAD_LOCKS, _FORK_EPOCH
    _THREAD_LOCKS_GUARD = threading.Lock()
    _THREAD_LOCKS = {}
    _FORK_EPOCH += 1


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_reset_after_fork,
    )


def _align8(n: int) -> int:
    return (n + 7) & ~7


def shared_cache_state_enabled() -> bool:
    """Return True unless explicitly disabled via ``LITDATA_SHARED_CACHE_STATE=0``."""
    raw = os.environ.get("LITDATA_SHARED_CACHE_STATE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _get_thread_lock_unlocked(lock_path: str) -> threading.Lock:
    key = os.path.realpath(lock_path)
    lock = _THREAD_LOCKS.get(key)
    if lock is None:
        lock = threading.Lock()
        _THREAD_LOCKS[key] = lock
    return lock


def _get_thread_lock(lock_path: str) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        return _get_thread_lock_unlocked(lock_path)


def _pid_is_alive(pid: int) -> bool:
    """Return True if OS process ``pid`` is alive (and not a Linux zombie)."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    # On Linux, an un-reaped zombie/dead task still succeeds os.kill(pid, 0); check /proc/<pid>/stat.
    if sys.platform.startswith("linux"):
        with suppress(OSError):
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                stat_text = f.read()
            rparen = stat_text.rfind(")")
            if rparen != -1:
                fields = stat_text[rparen + 2 :].split()
                if fields and fields[0] in ("Z", "X", "x"):
                    return False
    return True


def _close_state_resources(mm: mmap.mmap | None, state_fd: int | None, lock_fd_box: list[int | None]) -> None:
    if mm is not None:
        with suppress(Exception):
            mm.close()
    if state_fd is not None:
        with suppress(OSError):
            os.close(state_fd)
    lfd = lock_fd_box[0]
    if lfd is not None:
        lock_fd_box[0] = None
        with suppress(OSError):
            os.close(lfd)


class _LockCtx:
    """Lightweight reusable-slot context manager avoiding ``@contextmanager`` generator overhead."""

    __slots__ = ("_lock", "_tlock", "_lfd")

    def __init__(self, lock: _InterProcessLock) -> None:
        self._lock = lock
        self._tlock = lock._thread_lock
        self._lfd = -1

    def __enter__(self) -> None:
        lock = self._lock
        tlock = lock._refresh_thread_lock() if lock._fork_epoch != _FORK_EPOCH else lock._thread_lock
        self._tlock = tlock
        tlock.acquire()
        try:
            if lock._closed:
                raise ValueError("CacheSharedState is closed")
            lock._ensure_pid_locked()
            if sys.platform == "win32":
                win_lock = lock._win_lock
                if win_lock is None:
                    win_lock = FileLock(lock._lock_path, timeout=30)
                    lock._win_lock = win_lock
                win_lock.acquire()
                self._lfd = -1
            else:
                lfd = lock._lock_fd_box[0]
                assert lfd is not None
                if fcntl is not None:
                    fcntl.flock(lfd, _FLOCK_EX)
                self._lfd = lfd
        except BaseException:
            tlock.release()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            lfd = self._lfd
            if lfd >= 0:
                if fcntl is not None:
                    fcntl.flock(lfd, _FLOCK_UN)
            else:
                win_lock = self._lock._win_lock
                if win_lock is not None:
                    win_lock.release()
        finally:
            self._tlock.release()


class _InterProcessLock:
    """Thread-safe, fork-safe, cross-platform mutex over a node-local lock file."""

    def __init__(self, lock_path: str) -> None:
        self._lock_path = lock_path
        self._owner_pid = os.getpid()
        self._closed = False
        self._lock_fd_box: list[int | None] = [None]
        self._win_lock: FileLock | None = None
        with _THREAD_LOCKS_GUARD:
            self._fork_epoch = _FORK_EPOCH
            self._thread_lock = _get_thread_lock_unlocked(self._lock_path)
        if sys.platform != "win32":
            self._open_fd()
        else:
            os.makedirs(os.path.dirname(self._lock_path), exist_ok=True)
            self._win_lock = FileLock(self._lock_path, timeout=30)

    @property
    def _lock_fd(self) -> int | None:
        return self._lock_fd_box[0]

    def _open_fd(self) -> None:
        os.makedirs(os.path.dirname(self._lock_path), exist_ok=True)
        self._lock_fd_box[0] = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)

    def _ensure_pid_locked(self) -> None:
        """Must be called while holding ``self._thread_lock``."""
        cur_pid = os.getpid()
        if cur_pid != self._owner_pid:
            # Forked child must open a fresh Open File Description so flock()
            # excludes the parent and sibling workers.
            old_fd = self._lock_fd_box[0]
            if old_fd is not None:
                self._lock_fd_box[0] = None
                with suppress(OSError):
                    os.close(old_fd)
            self._owner_pid = cur_pid
            if sys.platform != "win32":
                self._open_fd()
            else:
                self._win_lock = FileLock(self._lock_path, timeout=30)
        elif sys.platform != "win32" and self._lock_fd_box[0] is None:
            self._open_fd()

    def _refresh_thread_lock(self) -> threading.Lock:
        with _THREAD_LOCKS_GUARD:
            epoch = _FORK_EPOCH
            if self._fork_epoch != epoch:
                self._thread_lock = _get_thread_lock_unlocked(self._lock_path)
                self._fork_epoch = epoch
            return self._thread_lock

    def acquire(self) -> _LockCtx:
        return _LockCtx(self)

    def close(self) -> None:
        tlock = self._refresh_thread_lock() if self._fork_epoch != _FORK_EPOCH else self._thread_lock
        with tlock:
            self._closed = True
            old_fd = self._lock_fd_box[0]
            if old_fd is not None:
                self._lock_fd_box[0] = None
                with suppress(OSError):
                    os.close(old_fd)
            self._win_lock = None


def _layout_offsets(n_chunks: int, max_leases: int = _MAX_LEASES) -> dict[str, int]:
    """Compute 8-byte aligned section offsets and total file size for ``LDCST001``."""
    off = _HEADER_SIZE
    state_off = off
    off = _align8(state_off + n_chunks)

    refcount_off = off
    off = _align8(refcount_off + n_chunks * 4)

    size_off = off
    off = _align8(size_off + n_chunks * 8)

    access_off = off
    off = _align8(access_off + n_chunks * 8)

    dl_owner_off = off
    off = _align8(dl_owner_off + n_chunks * 8)

    lease_pids_off = off
    off = _align8(lease_pids_off + max_leases * 8)

    lease_overflow_off = off
    off = _align8(lease_overflow_off + max_leases)

    lease_chunks_off = off
    off = _align8(lease_chunks_off + max_leases * _MAX_TRACKED_PER_LEASE * 4)

    lease_counts_off = off
    off = _align8(lease_counts_off + max_leases * _MAX_TRACKED_PER_LEASE * 4)

    return {
        "state": state_off,
        "refcount": refcount_off,
        "size_bytes": size_off,
        "last_access": access_off,
        "download_owner_pid": dl_owner_off,
        "lease_pids": lease_pids_off,
        "lease_overflow": lease_overflow_off,
        "lease_chunks": lease_chunks_off,
        "lease_counts": lease_counts_off,
        "total_size": max(_HEADER_SIZE, off),
    }


def _state_paths_for_cache_dir(cache_dir: str, n_chunks: int) -> tuple[str, str]:
    real_dir = os.path.realpath(cache_dir)
    # Key on immutable directory identity (dev + ino + birthtime if supported) plus the
    # index.json fingerprint. Never include cache_dir's st_ctime_ns/st_mtime_ns: those
    # change on every chunk file create/delete inside cache_dir, which would split workers
    # onto different .ldcache files!
    try:
        st = os.stat(real_dir)
        birth = getattr(st, "st_birthtime_ns", None)
        if birth is None:
            birth = getattr(st, "st_birthtime", None)
        dir_identity = f"{st.st_dev}|{st.st_ino}|{birth}"
    except OSError:
        dir_identity = "missing"
    index_path = os.path.join(real_dir, "index.json")
    try:
        ist = os.stat(index_path)
        idx_identity = f"{ist.st_ino}|{ist.st_mtime_ns}|{ist.st_size}"
    except OSError:
        idx_identity = "no-index"
    digest = hashlib.sha256(
        f"v{_STATE_VERSION}|{real_dir}|{dir_identity}|{idx_identity}|{n_chunks}".encode()
    ).hexdigest()[:32]
    runtime_dir = get_runtime_dir()
    state_path = os.path.join(runtime_dir, f"cache-{digest}.ldcache")
    lock_path = state_path + ".lock"
    return state_path, lock_path


def _select_lru_candidates(eligible: np.ndarray, last_access: np.ndarray, limit: int) -> np.ndarray:
    """Return up to ``limit`` chunk IDs from ascending ``eligible`` ordered by ascending
    ``(last_access[cid], cid)`` in O(E + k log k) time when ``limit << len(eligible)``.
    """
    n = len(eligible)
    if n <= 1 or limit <= 0:
        return eligible[:limit]
    if limit >= n // 8:
        return eligible[np.argsort(last_access[eligible], kind="stable")[:limit]]

    access = last_access[eligible]
    if limit == 1:
        # np.argmin breaks ties by first occurrence; since `eligible` is strictly ascending by
        # chunk_index, this is identical to stable argsort[0].
        min_pos = int(np.argmin(access))
        return eligible[min_pos : min_pos + 1]

    part = np.argpartition(access, limit - 1)[:limit]
    cutoff = int(access[part].max())
    strict = np.nonzero(access < cutoff)[0]
    eq = np.nonzero(access == cutoff)[0]
    tie_budget = max(limit * 4, 1024)
    if len(strict) + len(eq) <= tie_budget:
        if len(strict) == limit - 1:
            ordered_strict = strict[np.argsort(access[strict], kind="stable")] if len(strict) > 1 else strict
            return eligible[np.concatenate((ordered_strict, eq[:1]))]
        cand = np.concatenate((strict, eq))
        return eligible[cand[np.argsort(access[cand], kind="stable")[:limit]]]
    ordered_strict = strict[np.argsort(access[strict], kind="stable")] if len(strict) > 1 else strict
    take_eq = limit - len(ordered_strict)
    return eligible[np.concatenate((ordered_strict, eq[:take_eq]))]


class CacheSharedState:
    """Node-wide shared mmap state for chunk refcounting, byte accounting, and LRU eviction."""

    def __init__(
        self,
        cache_dir: str,
        n_chunks: int,
        *,
        max_cache_bytes: int = 0,
        state_path: str | None = None,
        lock_path: str | None = None,
    ) -> None:
        self._init_instance(
            cache_dir,
            n_chunks,
            max_cache_bytes=max_cache_bytes,
            state_path=state_path,
            lock_path=lock_path,
        )

    def _init_instance(
        self,
        cache_dir: str,
        n_chunks: int,
        *,
        max_cache_bytes: int = 0,
        state_path: str | None = None,
        lock_path: str | None = None,
    ) -> None:
        self._cache_dir = os.path.abspath(cache_dir)
        self._n_chunks = max(0, int(n_chunks))
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        if state_path is None or lock_path is None:
            state_path, lock_path = _state_paths_for_cache_dir(self._cache_dir, self._n_chunks)
        self._state_path = state_path
        self._lock_path = lock_path
        self._offsets = _layout_offsets(self._n_chunks, _MAX_LEASES)
        self._total_size = self._offsets["total_size"]
        self._owner_pid = os.getpid()
        self._cached_lease_slot: int = -1
        self._closed = False
        self._last_reap_monotonic: float = 0.0
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._lock = _InterProcessLock(self._lock_path)
        self._open_and_init()
        self._finalizer = weakref.finalize(self, _close_state_resources, self._mm, self._fd, self._lock._lock_fd_box)

    @property
    def state_path(self) -> str:
        return self._state_path

    @property
    def lock_path(self) -> str:
        return self._lock_path

    @property
    def n_chunks(self) -> int:
        return self._n_chunks

    def _bind_views(self) -> None:
        assert self._mm is not None
        n = self._n_chunks
        offs = self._offsets
        self._state = np.frombuffer(self._mm, dtype=np.uint8, count=n, offset=offs["state"])
        self._refcount = np.frombuffer(self._mm, dtype="<i4", count=n, offset=offs["refcount"])
        self._size_bytes = np.frombuffer(self._mm, dtype="<u8", count=n, offset=offs["size_bytes"])
        self._last_access = np.frombuffer(self._mm, dtype="<u8", count=n, offset=offs["last_access"])
        self._download_owner_pid = np.frombuffer(self._mm, dtype="<i8", count=n, offset=offs["download_owner_pid"])
        self._lease_pids = np.frombuffer(self._mm, dtype="<i8", count=_MAX_LEASES, offset=offs["lease_pids"])
        self._lease_overflow = np.frombuffer(self._mm, dtype=np.uint8, count=_MAX_LEASES, offset=offs["lease_overflow"])
        self._lease_chunks = np.frombuffer(
            self._mm, dtype="<i4", count=_MAX_LEASES * _MAX_TRACKED_PER_LEASE, offset=offs["lease_chunks"]
        ).reshape(_MAX_LEASES, _MAX_TRACKED_PER_LEASE)
        self._lease_counts = np.frombuffer(
            self._mm, dtype="<i4", count=_MAX_LEASES * _MAX_TRACKED_PER_LEASE, offset=offs["lease_counts"]
        ).reshape(_MAX_LEASES, _MAX_TRACKED_PER_LEASE)
        self._lease_pids_off = offs["lease_pids"]
        self._lease_pids_end = offs["lease_pids"] + _MAX_LEASES * 8
        self._lease_chunks_off = offs["lease_chunks"]
        self._lease_counts_off = offs["lease_counts"]
        self._lease_overflow_off = offs["lease_overflow"]

    def _read_header_locked(self) -> tuple[bytes, int, int, int, int, int, int, int, int, int]:
        assert self._mm is not None
        return _HEADER_STRUCT.unpack_from(self._mm, 0)

    def _write_header_locked(
        self,
        *,
        reserved_slots: int,
        used_bytes: int,
        max_cache_bytes: int,
        access_clock: int,
        initialized: int,
        generation: int,
    ) -> None:
        assert self._mm is not None
        _HEADER_STRUCT.pack_into(
            self._mm,
            0,
            _STATE_MAGIC,
            _STATE_VERSION,
            self._n_chunks,
            _MAX_LEASES,
            max(0, int(reserved_slots)),
            max(0, int(used_bytes)),
            max(0, int(max_cache_bytes)),
            max(0, int(access_clock)),
            int(initialized),
            max(0, int(generation)),
        )

    def _reset_file_locked(self) -> None:
        assert self._mm is not None
        self._state.fill(CHUNK_ABSENT)
        self._refcount.fill(0)
        self._size_bytes.fill(0)
        self._last_access.fill(0)
        self._download_owner_pid.fill(0)
        self._lease_pids.fill(0)
        self._lease_overflow.fill(0)
        self._lease_chunks.fill(-1)
        self._lease_counts.fill(0)
        self._cached_lease_slot = -1
        self._write_header_locked(
            reserved_slots=0,
            used_bytes=0,
            max_cache_bytes=self._max_cache_bytes,
            access_clock=0,
            initialized=0,
            generation=1,
        )

    def _open_and_init(self) -> None:
        os.makedirs(os.path.dirname(self._state_path), exist_ok=True)
        with self._lock.acquire():
            fd = os.open(self._state_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                cur_size = os.fstat(fd).st_size
                needs_init = cur_size != self._total_size
                if needs_init:
                    os.ftruncate(fd, self._total_size)
                    if hasattr(os, "posix_fallocate"):
                        try:
                            os.posix_fallocate(fd, 0, self._total_size)
                        except OSError as exc:
                            # EOPNOTSUPP / EINVAL / ENOSYS on special FSes can fall back to sparse ftruncate;
                            # ENOSPC must propagate so open_cache_shared_state falls back instead of SIGBUS.
                            import errno

                            if exc.errno == errno.ENOSPC:
                                raise
                mm = mmap.mmap(fd, self._total_size, access=mmap.ACCESS_WRITE)
                if os.name != "nt":
                    # On POSIX, closing the file descriptor after mmap() keeps the mapping
                    # alive without holding an idle FD (avoids EMFILE under low RLIMIT_NOFILE).
                    os.close(fd)
                    fd = None
            except Exception:
                if fd is not None:
                    with suppress(OSError):
                        os.close(fd)
                raise

            self._fd = fd
            self._mm = mm
            self._bind_views()

            if needs_init:
                self._reset_file_locked()
            else:
                magic, version, n_chunks, max_leases, *_ = self._read_header_locked()
                if (
                    magic != _STATE_MAGIC
                    or version != _STATE_VERSION
                    or n_chunks != self._n_chunks
                    or max_leases != _MAX_LEASES
                ):
                    self._reset_file_locked()
                else:
                    # Reclaim any dead leases left behind by SIGKILL'd workers.
                    self._reap_dead_leases_locked()
                    if self._max_cache_bytes > 0:
                        _, _, _, _, rslots, ubytes, cur_max, clock, init_flag, gen = self._read_header_locked()
                        if cur_max == 0:
                            self._write_header_locked(
                                reserved_slots=rslots,
                                used_bytes=ubytes,
                                max_cache_bytes=self._max_cache_bytes,
                                access_clock=clock,
                                initialized=init_flag,
                                generation=gen,
                            )

            self._ensure_lease_slot_locked()

    def _ensure_fork_safe(self) -> None:
        if self._closed:
            raise ValueError("CacheSharedState is closed")
        cur_pid = os.getpid()
        if cur_pid != self._owner_pid:
            with self._lock.acquire():
                if self._closed:
                    raise ValueError("CacheSharedState is closed")
                if cur_pid != self._owner_pid:
                    self._ensure_lease_slot_locked()
                    self._owner_pid = cur_pid

    def _find_lease_slot_locked(self, pid: int) -> int:
        slot = self._cached_lease_slot
        mm = self._mm
        assert mm is not None
        pid_bytes = _I64_STRUCT.pack(pid)
        if 0 <= slot < _MAX_LEASES:
            off = self._lease_pids_off + slot * 8
            if mm[off : off + 8] == pid_bytes:
                return slot
        boff = mm.find(pid_bytes, self._lease_pids_off, self._lease_pids_end)
        return (boff - self._lease_pids_off) >> 3 if boff != -1 else -1

    def _ensure_lease_slot_locked(self, pid: int | None = None) -> int:
        if pid is None:
            pid = os.getpid()
        mm = self._mm
        assert mm is not None
        pid_bytes = _I64_STRUCT.pack(pid)
        slot = self._cached_lease_slot
        if 0 <= slot < _MAX_LEASES:
            off = self._lease_pids_off + slot * 8
            if mm[off : off + 8] == pid_bytes:
                return slot
        boff = mm.find(pid_bytes, self._lease_pids_off, self._lease_pids_end)
        if boff != -1:
            slot = (boff - self._lease_pids_off) >> 3
            self._cached_lease_slot = slot
            return slot
        zero_boff = mm.find(b"\x00" * 8, self._lease_pids_off, self._lease_pids_end)
        if zero_boff == -1:
            self._reap_dead_leases_locked()
            zero_boff = mm.find(b"\x00" * 8, self._lease_pids_off, self._lease_pids_end)
            if zero_boff == -1:
                self._cached_lease_slot = -1
                return -1
        slot = (zero_boff - self._lease_pids_off) >> 3
        self._lease_pids[slot] = pid
        self._lease_overflow[slot] = 0
        c_off = self._lease_chunks_off + slot * _LEASE_ROW_BYTES
        mm[c_off : c_off + _LEASE_ROW_BYTES] = _EMPTY_LEASE_ROW
        cnt_off = self._lease_counts_off + slot * _LEASE_ROW_BYTES
        mm[cnt_off : cnt_off + _LEASE_ROW_BYTES] = _ZERO_LEASE_ROW
        self._cached_lease_slot = slot
        return slot

    def _record_lease_delta_locked(self, chunk_index: int, delta: int, pid: int | None = None) -> None:
        slot = self._ensure_lease_slot_locked(pid)
        if slot == -1:
            return
        mm = self._mm
        assert mm is not None
        c_off = self._lease_chunks_off + slot * _LEASE_ROW_BYTES
        c_end = c_off + _LEASE_ROW_BYTES
        cnt_base = self._lease_counts_off + slot * _LEASE_ROW_BYTES
        boff = mm.find(_I32_STRUCT.pack(chunk_index), c_off, c_end)
        if boff != -1:
            cnt_pos = cnt_base + (boff - c_off)
            new_cnt = _I32_STRUCT.unpack_from(mm, cnt_pos)[0] + delta
            if new_cnt <= 0:
                _I32_STRUCT.pack_into(mm, boff, -1)
                _I32_STRUCT.pack_into(mm, cnt_pos, 0)
            else:
                _I32_STRUCT.pack_into(mm, cnt_pos, new_cnt)
            return
        if delta > 0:
            empty_boff = mm.find(_EMPTY_LEASE_ROW[:4], c_off, c_end)
            if empty_boff != -1:
                _I32_STRUCT.pack_into(mm, empty_boff, chunk_index)
                _I32_STRUCT.pack_into(mm, cnt_base + (empty_boff - c_off), delta)
            else:
                self._lease_overflow[slot] = 1

    def _maybe_reap_dead_leases_locked(self, *, min_interval_s: float = 0.5) -> int:
        """Rate-limited dead-lease reap for live workers hitting slot/LRU exhaustion."""
        now = time.monotonic()
        if now - self._last_reap_monotonic < min_interval_s:
            return 0
        self._last_reap_monotonic = now
        return self._reap_dead_leases_locked()

    def _reap_dead_leases_locked(self) -> int:
        """Reclaim refcounts, orphaned READY chunks, and stale DOWNLOADING/EVICTING slots from dead PIDs."""
        my_pid = os.getpid()
        self._last_reap_monotonic = time.monotonic()
        self._cached_lease_slot = -1
        reaped = 0
        any_overflow_dead = False
        other_alive = 0
        alive_cache: dict[int, bool] = {}

        def _is_alive(pid: int) -> bool:
            cached = alive_cache.get(pid)
            if cached is not None:
                return cached
            res = _pid_is_alive(pid)
            alive_cache[pid] = res
            return res

        for slot in range(_MAX_LEASES):
            pid = int(self._lease_pids[slot])
            if pid <= 0 or pid == my_pid:
                continue
            if _is_alive(pid):
                other_alive += 1
                continue

            reaped += 1
            if int(self._lease_overflow[slot]) != 0:
                any_overflow_dead = True
            chunks_row = self._lease_chunks[slot]
            counts_row = self._lease_counts[slot]
            for k in range(_MAX_TRACKED_PER_LEASE):
                cid = int(chunks_row[k])
                cnt = int(counts_row[k])
                if 0 <= cid < self._n_chunks and cnt > 0:
                    new_rc = max(0, int(self._refcount[cid]) - cnt)
                    self._refcount[cid] = new_rc
                    if new_rc == 0 and int(self._state[cid]) == CHUNK_READY:
                        self._state[cid] = CHUNK_EVICTABLE
            self._lease_pids[slot] = 0
            self._lease_overflow[slot] = 0
            self._lease_chunks[slot, :] = -1
            self._lease_counts[slot, :] = 0

        # Reclaim any CHUNK_DOWNLOADING or CHUNK_EVICTING slots owned by a dead process
        # (including single-worker SIGKILL while sibling workers are still alive).
        reclaimed_count = 0
        reclaimed_bytes = 0
        live_other_owners = False
        in_flight_indices = np.nonzero((self._state == CHUNK_DOWNLOADING) | (self._state == CHUNK_EVICTING))[0]
        for raw_cid in in_flight_indices:
            cid = int(raw_cid)
            owner = int(self._download_owner_pid[cid])
            if owner > 0 and owner != my_pid:
                if _is_alive(owner):
                    live_other_owners = True
                else:
                    reclaimed_bytes += int(self._size_bytes[cid])
                    reclaimed_count += 1
                    self._state[cid] = CHUNK_ABSENT
                    self._size_bytes[cid] = 0
                    self._download_owner_pid[cid] = 0

        if reclaimed_count > 0:
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            self._write_header_locked(
                reserved_slots=max(0, rslots - reclaimed_count),
                used_bytes=max(0, ubytes - reclaimed_bytes),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen + 1,
            )

        # If every previous process died (full job crash / restart on warm cache), clear
        # overflow refs, demote unreferenced READY chunks to EVICTABLE, and reset any
        # ownerless stale DOWNLOADING/EVICTING entries safely without clobbering my_pid.
        if reaped > 0 and other_alive == 0 and not live_other_owners:
            my_slot = self._find_lease_slot_locked(my_pid)
            my_has_refs = (
                (my_slot == -1)
                or (int(self._lease_overflow[my_slot]) != 0)
                or bool(np.any(self._lease_counts[my_slot] > 0))
            )
            if not my_has_refs:
                if any_overflow_dead:
                    self._refcount.fill(0)
                orphaned_ready = (self._state == CHUNK_READY) & (self._refcount == 0)
                if np.any(orphaned_ready):
                    self._state[orphaned_ready] = CHUNK_EVICTABLE
                stale_in_flight = ((self._state == CHUNK_DOWNLOADING) | (self._state == CHUNK_EVICTING)) & (
                    self._download_owner_pid != my_pid
                )
                if np.any(stale_in_flight):
                    stale_bytes = int(self._size_bytes[stale_in_flight].sum(dtype=np.uint64))
                    stale_count = int(np.count_nonzero(stale_in_flight))
                    self._state[stale_in_flight] = CHUNK_ABSENT
                    self._size_bytes[stale_in_flight] = 0
                    self._download_owner_pid[stale_in_flight] = 0
                    _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
                    self._write_header_locked(
                        reserved_slots=max(0, rslots - stale_count),
                        used_bytes=max(0, ubytes - stale_bytes),
                        max_cache_bytes=max_b,
                        access_clock=clock,
                        initialized=init_flag,
                        generation=gen + 1,
                    )
        return reaped

    def reap_dead_leases(self) -> int:
        """Public trigger to reclaim leases from dead/SIGKILL'd processes."""
        self._ensure_fork_safe()
        with self._lock.acquire():
            return self._reap_dead_leases_locked()

    # ------------------------------------------------------------------
    # Reference counting (replaces per-chunk .cnt / .cnt.lock files)
    # ------------------------------------------------------------------

    def increment_ref(self, chunk_index: int) -> int:
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return 0
        with self._lock.acquire():
            new_val = int(self._refcount[chunk_index]) + 1
            self._refcount[chunk_index] = new_val
            self._record_lease_delta_locked(chunk_index, +1)
            return new_val

    def decrement_ref(self, chunk_index: int) -> int:
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return 0
        with self._lock.acquire():
            new_val = max(0, int(self._refcount[chunk_index]) - 1)
            self._refcount[chunk_index] = new_val
            self._record_lease_delta_locked(chunk_index, -1)
            return new_val

    def refcount(self, chunk_index: int) -> int:
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return 0
        with self._lock.acquire():
            return int(self._refcount[chunk_index])

    # ------------------------------------------------------------------
    # Chunk lifecycle, byte accounting, and logical-clock LRU tracking
    # ------------------------------------------------------------------

    @property
    def used_bytes(self) -> int:
        self._ensure_fork_safe()
        with self._lock.acquire():
            return int(self._read_header_locked()[5])

    @property
    def used_slots(self) -> int:
        self._ensure_fork_safe()
        with self._lock.acquire():
            return int(self._read_header_locked()[4])

    @property
    def initialized(self) -> bool:
        self._ensure_fork_safe()
        with self._lock.acquire():
            return bool(self._read_header_locked()[8])

    def chunk_state(self, chunk_index: int) -> int:
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return CHUNK_ABSENT
        with self._lock.acquire():
            return int(self._state[chunk_index])

    def sync_from_disk(self, present_chunks: Mapping[int, int], *, force: bool = False) -> int:
        """Initialize or reconcile on-disk chunk states and ``used_bytes`` from disk.

        Pre-existing on-disk chunks discovered with ``refcount == 0`` (e.g. left over from a
        previous epoch or pre-checkpoint run on a warm cache directory) are marked
        ``CHUNK_EVICTABLE`` so skipped chunks can be evicted immediately under tight cache
        budgets; any worker that actually needs a pre-existing chunk promotes it atomically
        to ``CHUNK_READY`` via :meth:`try_pin_existing`.
        """
        self._ensure_fork_safe()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            if init_flag and not force:
                return int(ubytes)
            if force:
                self._reap_dead_leases_locked()
                _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()

            active_mask = (self._state == CHUNK_DOWNLOADING) | (self._state == CHUNK_EVICTING)
            present_mask = np.zeros(self._n_chunks, dtype=np.bool_)
            for idx, sz in present_chunks.items():
                if not (0 <= idx < self._n_chunks):
                    continue
                present_mask[idx] = True
                if active_mask[idx]:
                    continue
                prev_state = int(self._state[idx])
                if prev_state == CHUNK_ABSENT:
                    self._state[idx] = CHUNK_READY if int(self._refcount[idx]) > 0 else CHUNK_EVICTABLE
                    self._download_owner_pid[idx] = 0
                self._size_bytes[idx] = max(0, int(sz))
                if int(self._last_access[idx]) == 0:
                    clock += 1
                    self._last_access[idx] = clock

            # Never clobber active in-flight transitions or pinned chunks with refcount > 0.
            clear_mask = (~present_mask) & (~active_mask) & (self._state != CHUNK_ABSENT) & (self._refcount == 0)
            if np.any(clear_mask):
                self._state[clear_mask] = CHUNK_ABSENT
                self._size_bytes[clear_mask] = 0
                self._download_owner_pid[clear_mask] = 0

            occupied_mask = self._state != CHUNK_ABSENT
            occupied_count = int(np.count_nonzero(occupied_mask))
            total = int(self._size_bytes[occupied_mask].sum(dtype=np.uint64)) if occupied_count else 0
            new_slots = max(rslots, occupied_count) if not force else occupied_count
            self._write_header_locked(
                reserved_slots=new_slots,
                used_bytes=total,
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=1,
                generation=gen + 1,
            )
            return total

    def mark_downloading(self, chunk_index: int, expected_bytes: int) -> None:
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return
        expected = max(0, int(expected_bytes))
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            prev_bytes = int(self._size_bytes[chunk_index])
            if prev_state in (CHUNK_READY, CHUNK_EVICTABLE, CHUNK_EVICTING):
                return
            delta = expected - (prev_bytes if prev_state == CHUNK_DOWNLOADING else 0)
            self._state[chunk_index] = CHUNK_DOWNLOADING
            self._size_bytes[chunk_index] = expected
            self._download_owner_pid[chunk_index] = os.getpid()
            clock += 1
            self._last_access[chunk_index] = clock
            self._write_header_locked(
                reserved_slots=rslots,
                used_bytes=max(0, ubytes + delta),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )

    def mark_ready(
        self,
        chunk_index: int,
        actual_bytes: int,
        *,
        claim_slot_if_absent: bool = False,
    ) -> None:
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return
        actual = max(0, int(actual_bytes))
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            if prev_state == CHUNK_EVICTING:
                return
            prev_bytes = (
                int(self._size_bytes[chunk_index])
                if prev_state in (CHUNK_DOWNLOADING, CHUNK_READY, CHUNK_EVICTABLE)
                else 0
            )
            new_slots = rslots + 1 if (claim_slot_if_absent and prev_state == CHUNK_ABSENT) else rslots
            self._state[chunk_index] = CHUNK_READY
            self._size_bytes[chunk_index] = actual
            self._download_owner_pid[chunk_index] = 0
            clock += 1
            self._last_access[chunk_index] = clock
            self._write_header_locked(
                reserved_slots=new_slots,
                used_bytes=max(0, ubytes - prev_bytes + actual),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )

    def try_pin_existing(
        self,
        chunk_index: int,
        actual_bytes: int,
        *,
        claim_slot_if_absent: bool = False,
        increment_ref: bool = False,
    ) -> str:
        """Atomically pin an already-on-disk chunk before reading/reusing it.

        Prevents multi-epoch / warm-cache resume races where a sibling worker is concurrently
        evicting (``CHUNK_EVICTING``) or downloading (``CHUNK_DOWNLOADING``) the file, or
        could pick it as an LRU victim while it is in ``CHUNK_EVICTABLE``.

        Returns ``"pinned"``, ``"evicting"``, ``"in_flight"``, or ``"absent"``.
        """
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return "absent"
        actual = max(0, int(actual_bytes))
        my_pid = os.getpid()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            if prev_state == CHUNK_EVICTING:
                owner = int(self._download_owner_pid[chunk_index])
                if owner > 0 and owner != my_pid and not _pid_is_alive(owner):
                    self._reap_dead_leases_locked()
                    return "absent"
                return "evicting"
            if prev_state == CHUNK_DOWNLOADING:
                owner = int(self._download_owner_pid[chunk_index])
                if owner > 0 and owner != my_pid and not _pid_is_alive(owner):
                    self._reap_dead_leases_locked()
                    return "absent"
                return "in_flight"
            prev_bytes = int(self._size_bytes[chunk_index]) if prev_state in (CHUNK_READY, CHUNK_EVICTABLE) else 0
            new_slots = rslots + 1 if (claim_slot_if_absent and prev_state == CHUNK_ABSENT) else rslots
            self._state[chunk_index] = CHUNK_READY
            self._size_bytes[chunk_index] = actual
            self._download_owner_pid[chunk_index] = 0
            clock += 1
            self._last_access[chunk_index] = clock
            if increment_ref:
                self._refcount[chunk_index] = int(self._refcount[chunk_index]) + 1
                self._record_lease_delta_locked(chunk_index, +1)
            self._write_header_locked(
                reserved_slots=new_slots,
                used_bytes=max(0, ubytes - prev_bytes + actual),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )
            return "pinned"

    def mark_evictable(self, chunk_index: int, actual_bytes: int | None = None) -> None:
        """Mark an on-disk chunk as consumed and eligible for global LRU eviction."""
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            if prev_state not in (CHUNK_READY, CHUNK_EVICTABLE):
                return
            if int(self._refcount[chunk_index]) > 0:
                return
            prev_bytes = int(self._size_bytes[chunk_index])
            new_bytes = max(0, int(actual_bytes)) if actual_bytes is not None else prev_bytes
            self._state[chunk_index] = CHUNK_EVICTABLE
            self._size_bytes[chunk_index] = new_bytes
            self._write_header_locked(
                reserved_slots=rslots,
                used_bytes=max(0, ubytes - prev_bytes + new_bytes),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )

    def touch(self, chunk_index: int) -> None:
        """Record an LRU access tick for ``chunk_index``."""
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return
        with self._lock.acquire():
            mm = self._mm
            assert mm is not None
            clock = _U64_STRUCT.unpack_from(mm, _ACCESS_CLOCK_OFFSET)[0] + 1
            self._last_access[chunk_index] = clock
            _U64_STRUCT.pack_into(mm, _ACCESS_CLOCK_OFFSET, clock)

    def mark_absent(self, chunk_index: int, *, release_slot: bool = False, force: bool = False) -> int:
        """Mark ``chunk_index`` removed from disk and subtract its bytes from ``used_bytes``."""
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return 0
        my_pid = os.getpid()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            if not force:
                if prev_state in (CHUNK_DOWNLOADING, CHUNK_EVICTING):
                    owner = int(self._download_owner_pid[chunk_index])
                    if owner > 0 and owner != my_pid and _pid_is_alive(owner):
                        return 0
                if prev_state == CHUNK_READY and int(self._refcount[chunk_index]) > 0:
                    return 0
            prev_bytes = (
                int(self._size_bytes[chunk_index])
                if prev_state in (CHUNK_DOWNLOADING, CHUNK_READY, CHUNK_EVICTABLE, CHUNK_EVICTING)
                else 0
            )
            self._state[chunk_index] = CHUNK_ABSENT
            self._size_bytes[chunk_index] = 0
            self._download_owner_pid[chunk_index] = 0
            new_slots = max(0, rslots - 1) if (release_slot and prev_state != CHUNK_ABSENT) else rslots
            self._write_header_locked(
                reserved_slots=new_slots,
                used_bytes=max(0, ubytes - prev_bytes),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )
            return prev_bytes

    # ------------------------------------------------------------------
    # Atomic slot budgeting (replaces .litdata_cache_slots + scandir)
    # ------------------------------------------------------------------

    def try_claim_download(
        self,
        chunk_index: int,
        expected_bytes: int,
        max_slots: int,
        *,
        force: bool = False,
    ) -> str:
        """Atomically claim a download slot tied to ``chunk_index``'s lifecycle.

        Returns one of:
        - ``"acquired"``: transitioned ``ABSENT -> DOWNLOADING`` and reserved 1 slot.
        - ``"present"``: chunk is already ``READY`` or ``EVICTABLE`` (0 slots acquired).
        - ``"in_flight"``: another worker already owns the slot and is downloading it.
        - ``"busy"``: chunk is currently ``EVICTING``; caller should retry briefly.
        - ``"full"``: ``reserved_slots >= max_slots`` and ``force=False``.
        """
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return "full"
        limit = max(1, int(max_slots))
        expected = max(0, int(expected_bytes))
        my_pid = os.getpid()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            if prev_state in (CHUNK_READY, CHUNK_EVICTABLE):
                return "present"
            if prev_state == CHUNK_DOWNLOADING:
                owner = int(self._download_owner_pid[chunk_index])
                if owner > 0 and owner != my_pid and not _pid_is_alive(owner):
                    # Persist dead-owner reclamation (header + dead leases) immediately so
                    # even a subsequent "full" return cannot leak slots or bytes.
                    self._reap_dead_leases_locked()
                    _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
                    prev_state = int(self._state[chunk_index])
                    if prev_state in (CHUNK_READY, CHUNK_EVICTABLE):
                        return "present"
                else:
                    return "in_flight"
            elif prev_state == CHUNK_EVICTING:
                owner = int(self._download_owner_pid[chunk_index])
                if owner > 0 and owner != my_pid and not _pid_is_alive(owner):
                    self._reap_dead_leases_locked()
                    _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
                    prev_state = int(self._state[chunk_index])
                    if prev_state in (CHUNK_READY, CHUNK_EVICTABLE):
                        return "present"
                else:
                    return "busy"
            if not force and rslots >= limit:
                if self._maybe_reap_dead_leases_locked() > 0:
                    _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
                    prev_state = int(self._state[chunk_index])
                    if prev_state in (CHUNK_READY, CHUNK_EVICTABLE):
                        return "present"
                if rslots >= limit:
                    return "full"
            self._state[chunk_index] = CHUNK_DOWNLOADING
            self._size_bytes[chunk_index] = expected
            self._download_owner_pid[chunk_index] = my_pid
            clock += 1
            self._last_access[chunk_index] = clock
            self._write_header_locked(
                reserved_slots=rslots + 1,
                used_bytes=ubytes + expected,
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )
            return "acquired"

    def abort_download(self, chunk_index: int) -> None:
        """Release a slot claimed by ``try_claim_download`` if download failed."""
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return
        my_pid = os.getpid()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            if int(self._state[chunk_index]) != CHUNK_DOWNLOADING:
                return
            owner = int(self._download_owner_pid[chunk_index])
            if owner not in (0, my_pid):
                return
            prev_bytes = int(self._size_bytes[chunk_index])
            self._state[chunk_index] = CHUNK_ABSENT
            self._size_bytes[chunk_index] = 0
            self._download_owner_pid[chunk_index] = 0
            self._write_header_locked(
                reserved_slots=max(0, rslots - 1),
                used_bytes=max(0, ubytes - prev_bytes),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )

    def acquire_slot(self, max_slots: int, *, force: bool = False) -> bool:
        self._ensure_fork_safe()
        limit = max(1, int(max_slots))
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            if not force and rslots >= limit and self._maybe_reap_dead_leases_locked() > 0:
                _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            if force or rslots < limit:
                self._write_header_locked(
                    reserved_slots=rslots + 1,
                    used_bytes=ubytes,
                    max_cache_bytes=max_b,
                    access_clock=clock,
                    initialized=init_flag,
                    generation=gen,
                )
                return True
            return False

    def release_slot(self) -> int:
        self._ensure_fork_safe()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            new_slots = max(0, rslots - 1)
            self._write_header_locked(
                reserved_slots=new_slots,
                used_bytes=ubytes,
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )
            return new_slots

    def reset_slots(self, count: int = 0) -> None:
        self._ensure_fork_safe()
        with self._lock.acquire():
            _, _, _, _, _, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            self._write_header_locked(
                reserved_slots=max(0, int(count)),
                used_bytes=ubytes,
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )

    # ------------------------------------------------------------------
    # Global LRU victim selection across all ranks sharing cache_dir
    # ------------------------------------------------------------------

    def claim_lru_victims(
        self,
        *,
        bytes_to_free: int = 0,
        max_victims: int = 1,
        exclude: Iterable[int] = (),
        include_ready: bool = False,
    ) -> list[int]:
        """Atomically select and claim oldest unreferenced ``EVICTABLE`` chunks for eviction.

        By default only ``CHUNK_EVICTABLE`` chunks (already finished by their consumer,
        with ``refcount == 0``) are eligible so one worker never steals another worker's
        prefetched-but-unread chunk. Pass ``include_ready=True`` to also include
        ``CHUNK_READY`` chunks with ``refcount == 0``.

        Claimed chunks transition to ``CHUNK_EVICTING`` so concurrent workers do
        not race to unlink the same file. Call ``finish_evict(cid)`` after
        unlinking or ``abort_evict(cid)`` if deletion could not proceed.
        """
        self._ensure_fork_safe()
        excluded = set(exclude)
        my_pid = os.getpid()
        with self._lock.acquire():
            for attempt in range(2):
                if include_ready:
                    state_mask = (self._state == CHUNK_EVICTABLE) | (self._state == CHUNK_READY)
                else:
                    state_mask = self._state == CHUNK_EVICTABLE
                eligible = np.nonzero(state_mask & (self._refcount == 0))[0]
                n_elig = len(eligible)
                if n_elig > 0:
                    victims: list[int] = []
                    freed = 0
                    if bytes_to_free <= 0:
                        target = max(1, max_victims)
                        order = _select_lru_candidates(eligible, self._last_access, target + len(excluded))
                        for raw_cid in order:
                            cid = int(raw_cid)
                            if cid in excluded:
                                continue
                            self._state[cid] = CHUNK_EVICTING
                            self._download_owner_pid[cid] = my_pid
                            victims.append(cid)
                            if len(victims) >= target:
                                break
                    else:
                        # Select in exponentially growing O(E + k log k) batches until
                        # `bytes_to_free` or `max_victims` is satisfied, avoiding full O(E log E)
                        # sorts when a small prefix suffices.
                        k = (max_victims if max_victims > 0 else 16) + len(excluded)
                        seen_pos = 0
                        order_full: np.ndarray | None = None
                        while True:
                            if order_full is None:
                                batch = _select_lru_candidates(eligible, self._last_access, k)[seen_pos:]
                            else:
                                batch = order_full[seen_pos:]
                            for raw_cid in batch:
                                cid = int(raw_cid)
                                if cid in excluded:
                                    continue
                                self._state[cid] = CHUNK_EVICTING
                                self._download_owner_pid[cid] = my_pid
                                victims.append(cid)
                                freed += max(1, int(self._size_bytes[cid]))
                                if freed >= bytes_to_free or (max_victims > 0 and len(victims) >= max_victims):
                                    break
                            if (
                                (
                                    victims
                                    and (freed >= bytes_to_free or (max_victims > 0 and len(victims) >= max_victims))
                                )
                                or order_full is not None
                                or k >= n_elig
                            ):
                                break
                            seen_pos += len(batch)
                            k *= 4
                            if k >= n_elig // 8:
                                order_full = eligible[np.argsort(self._last_access[eligible], kind="stable")]
                    if victims:
                        return victims
                # No eligible victims found: try a rate-limited dead-lease reap once.
                if attempt == 0 and self._maybe_reap_dead_leases_locked() > 0:
                    continue
                return []
            return []

    def try_claim_delete(self, chunk_index: int, *, skip_lock: bool = False) -> str:
        """Atomically transition a chunk to ``EVICTING`` before unlinking on disk.

        Returns:
            - ``"claimed"``: transitioned ``READY``/``EVICTABLE`` -> ``EVICTING``
              (caller owns the slot and must call ``finish_evict`` or ``abort_evict``).
            - ``"claimed_untracked"``: transitioned ``ABSENT`` -> ``EVICTING`` to serialize
              cleanup of an untracked/partial file on disk (caller must pass
              ``release_slot=False`` to ``finish_evict`` and ``restore_state=CHUNK_ABSENT``
              to ``abort_evict``).
            - ``"skip"``: chunk is referenced, actively downloading, or being evicted by
              another live process — caller must not unlink.
        """
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return "skip"
        my_pid = os.getpid()
        with self._lock.acquire():
            prev_state = int(self._state[chunk_index])
            if prev_state == CHUNK_EVICTING:
                owner = int(self._download_owner_pid[chunk_index])
                if owner > 0 and owner != my_pid and not _pid_is_alive(owner):
                    self._reap_dead_leases_locked()
                    prev_state = int(self._state[chunk_index])
                else:
                    return "skip"
            if prev_state == CHUNK_DOWNLOADING:
                owner = int(self._download_owner_pid[chunk_index])
                if owner > 0 and owner != my_pid and not _pid_is_alive(owner):
                    self._reap_dead_leases_locked()
                    prev_state = int(self._state[chunk_index])
                else:
                    return "skip"
            if not skip_lock and int(self._refcount[chunk_index]) > 0:
                return "skip"
            if prev_state in (CHUNK_READY, CHUNK_EVICTABLE):
                self._state[chunk_index] = CHUNK_EVICTING
                self._download_owner_pid[chunk_index] = my_pid
                return "claimed"
            if prev_state == CHUNK_ABSENT:
                self._state[chunk_index] = CHUNK_EVICTING
                self._download_owner_pid[chunk_index] = my_pid
                return "claimed_untracked"
            return "skip"

    def finish_evict(self, chunk_index: int, *, release_slot: bool = True) -> int:
        """Complete eviction of a claimed victim: mark ``ABSENT`` and free budget."""
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return 0
        my_pid = os.getpid()
        with self._lock.acquire():
            _, _, _, _, rslots, ubytes, max_b, clock, init_flag, gen = self._read_header_locked()
            prev_state = int(self._state[chunk_index])
            if prev_state != CHUNK_EVICTING:
                return 0
            owner = int(self._download_owner_pid[chunk_index])
            if owner not in (0, my_pid):
                return 0
            prev_bytes = int(self._size_bytes[chunk_index])
            self._state[chunk_index] = CHUNK_ABSENT
            self._size_bytes[chunk_index] = 0
            self._download_owner_pid[chunk_index] = 0
            new_slots = max(0, rslots - 1) if release_slot else rslots
            self._write_header_locked(
                reserved_slots=new_slots,
                used_bytes=max(0, ubytes - prev_bytes),
                max_cache_bytes=max_b,
                access_clock=clock,
                initialized=init_flag,
                generation=gen,
            )
            return prev_bytes

    def abort_evict(self, chunk_index: int, *, restore_state: int = CHUNK_EVICTABLE) -> None:
        """Return a claimed victim back to ``EVICTABLE`` (or ``READY`` if pinned) if deletion failed."""
        self._ensure_fork_safe()
        if not (0 <= chunk_index < self._n_chunks):
            return
        my_pid = os.getpid()
        with self._lock.acquire():
            if int(self._state[chunk_index]) != CHUNK_EVICTING:
                return
            owner = int(self._download_owner_pid[chunk_index])
            if owner not in (0, my_pid):
                return
            self._download_owner_pid[chunk_index] = 0
            self._state[chunk_index] = CHUNK_READY if int(self._refcount[chunk_index]) > 0 else restore_state

    # ------------------------------------------------------------------
    # Lifecycle & pickling (for spawn workers)
    # ------------------------------------------------------------------

    def close(self) -> None:
        tlock = _get_thread_lock(self._lock_path)
        with tlock:
            if self._closed:
                return
            # Release our PID lease slot cleanly if no refs are still tracked for this PID.
            if self._mm is not None and not self._lock._closed:
                with suppress(Exception):
                    self._lock._ensure_pid_locked()
                    if sys.platform != "win32" and fcntl is not None and self._lock._lock_fd_box[0] is not None:
                        lfd = self._lock._lock_fd_box[0]
                        fcntl.flock(lfd, fcntl.LOCK_EX)
                        try:
                            my_slot = self._find_lease_slot_locked(os.getpid())
                            if (
                                my_slot != -1
                                and int(self._lease_overflow[my_slot]) == 0
                                and not bool(np.any(self._lease_counts[my_slot] > 0))
                            ):
                                self._lease_pids[my_slot] = 0
                                self._lease_chunks[my_slot, :] = -1
                                self._lease_counts[my_slot, :] = 0
                        finally:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
            self._closed = True
            self._lock._closed = True
            # Release NumPy views before closing mmap.
            self._state = np.empty(0, dtype=np.uint8)
            self._refcount = np.empty(0, dtype="<i4")
            self._size_bytes = np.empty(0, dtype="<u8")
            self._last_access = np.empty(0, dtype="<u8")
            self._download_owner_pid = np.empty(0, dtype="<i8")
            self._lease_pids = np.empty(0, dtype="<i8")
            self._lease_overflow = np.empty(0, dtype=np.uint8)
            self._lease_chunks = np.empty((0, 0), dtype="<i4")
            self._lease_counts = np.empty((0, 0), dtype="<i4")
            self._finalizer()
            self._mm = None
            self._fd = None

    def __getstate__(self) -> dict[str, Any]:
        return {
            "cache_dir": self._cache_dir,
            "n_chunks": self._n_chunks,
            "max_cache_bytes": self._max_cache_bytes,
            "state_path": self._state_path,
            "lock_path": self._lock_path,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._init_instance(
            state["cache_dir"],
            state["n_chunks"],
            max_cache_bytes=state["max_cache_bytes"],
            state_path=state["state_path"],
            lock_path=state["lock_path"],
        )


def open_cache_shared_state(
    cache_dir: str,
    n_chunks: int,
    *,
    max_cache_bytes: int = 0,
) -> CacheSharedState | None:
    """Open (or create) the node-wide ``CacheSharedState`` for ``cache_dir``.

    Returns ``None`` if disabled via ``LITDATA_SHARED_CACHE_STATE=0``, if
    ``n_chunks == 0``, or if the node-local runtime directory is not writable.
    """
    if not shared_cache_state_enabled() or n_chunks <= 0:
        return None
    try:
        return CacheSharedState(cache_dir, n_chunks, max_cache_bytes=max_cache_bytes)
    except (OSError, Timeout) as exc:
        logger.debug("CacheSharedState unavailable for %s (%s); falling back to legacy lock files", cache_dir, exc)
        return None


def scan_existing_chunks(cache_dir: str, filenames: Sequence[str], chunk_bytes: Sequence[int]) -> dict[int, int]:
    """Build a one-shot ``{chunk_index: byte_size}`` map of chunks already present on disk."""
    present: dict[int, int] = {}
    has_subdirs = False
    try:
        on_disk: dict[str, os.DirEntry[str]] = {}
        with os.scandir(cache_dir) as entries:
            for e in entries:
                if e.is_file(follow_symlinks=False):
                    on_disk[e.name] = e
                elif e.is_dir(follow_symlinks=False):
                    has_subdirs = True
    except OSError:
        return present
    if not on_disk and not has_subdirs:
        return present
    for idx, fname in enumerate(filenames):
        entry = on_disk.get(fname)
        if entry is None:
            # Handle nested subdirectories if chunk filenames contain path separators.
            if has_subdirs and ("/" in fname or os.sep in fname):
                full = os.path.join(cache_dir, fname)
                if os.path.isfile(full):
                    present[idx] = (
                        int(chunk_bytes[idx])
                        if idx < len(chunk_bytes) and chunk_bytes[idx] > 0
                        else os.path.getsize(full)
                    )
            continue
        sz = int(chunk_bytes[idx]) if idx < len(chunk_bytes) and chunk_bytes[idx] > 0 else 0
        if sz <= 0:
            with suppress(OSError):
                sz = entry.stat(follow_symlinks=False).st_size
        present[idx] = sz
    return present
