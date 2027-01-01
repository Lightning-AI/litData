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
"""Size-gated shared-memory batch coalescing for multiprocessing DataLoader IPC.

Packs variable-size ``bytes``, ``bytearray``, ``np.ndarray``, and CPU ``torch.Tensor``
leaves inside arbitrary nested PyTrees (``dict`` / ``list`` / ``tuple``) into a single
contiguous POSIX ``SharedMemory`` arena when total payload bytes >= threshold.

Below the threshold (e.g. small text token batches), batches bypass SHM completely
with near-zero overhead. Above the threshold (e.g. VLM / image / audio / heavy tensor
batches), workers reuse a per-worker ring pool of SHM slots (0 syscalls in steady state)
to avoid pickle-pipe bottlenecks while guaranteeing zero ``/dev/shm`` leaks.
"""

from __future__ import annotations

import atexit
import contextlib
import inspect
import os
import secrets
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
import torch

DEFAULT_SHM_COALESCE_THRESHOLD_BYTES: int = 512 * 1024  # 512 KiB
_DEFAULT_RING_SLOTS: int = 8
_RECEIVER_CACHE_MAX: int = 1024
_HEADER_SIZE: int = 16  # 16-byte aligned payload start; byte 0 holds slot state
_ALIGN: int = 16
_ALLOC_GRANULARITY: int = 64 * 1024  # 64 KiB growth granularity
_MIN_DEV_SHM_HEADROOM: int = 4 * 1024 * 1024  # Keep at least 4 MiB free in /dev/shm to avoid SIGBUS
_SHM_PREFIX: str = "ldshm_"

_SLOT_FREE: int = 0
_SLOT_IN_USE: int = 1

_KIND_BYTES: int = 0
_KIND_BYTEARRAY: int = 1
_KIND_NDARRAY: int = 2
_KIND_TENSOR: int = 3

# Python 3.13+ added ``track=False`` to avoid spurious resource_tracker warnings on
# cross-process shared memory handles whose lifecycle is explicitly managed here.
_SHM_HAS_TRACK: bool = "track" in inspect.signature(SharedMemory.__init__).parameters

_posixshmem: Any
try:
    import _posixshmem as _posixshmem_mod

    _posixshmem = _posixshmem_mod
except ImportError:
    _posixshmem = None


def _open_shm(name: str | None = None, *, create: bool = False, size: int = 0) -> SharedMemory:
    kwargs: dict[str, Any] = {"name": name, "create": create, "size": size}
    if _SHM_HAS_TRACK:
        kwargs["track"] = False
    shm = SharedMemory(**kwargs)
    if not _SHM_HAS_TRACK:
        # Lifecycle is explicitly managed by _WorkerShmPool / _ReceiverShmCache / atexit;
        # unregister from resource_tracker on Python < 3.13 to avoid premature unlinks on
        # spawn workers and spurious leak warnings in the parent process.
        with contextlib.suppress(Exception):
            from multiprocessing import resource_tracker

            shm_name = getattr(shm, "_name", None)
            if shm_name:
                resource_tracker.unregister(shm_name, "shared_memory")
    return shm


def _align_up(n: int, align: int = _ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _unlink_name(name: str) -> None:
    if _posixshmem is not None:
        with contextlib.suppress(FileNotFoundError, OSError):
            _posixshmem.shm_unlink(f"/{name}" if not name.startswith("/") else name)
        return
    try:
        shm = _open_shm(name=name, create=False)
    except (FileNotFoundError, OSError, ValueError):
        return
    try:
        with contextlib.suppress(FileNotFoundError, OSError):
            shm.unlink()
    finally:
        with contextlib.suppress(OSError):
            shm.close()


def _check_dev_shm_space(alloc_size: int) -> None:
    """Raise ``OSError`` if ``/dev/shm`` lacks enough free space + headroom (prevents Docker SIGBUS)."""
    if sys.platform != "linux" or not os.path.isdir("/dev/shm"):  # noqa: S108
        return
    try:
        st = os.statvfs("/dev/shm")  # noqa: S108
    except OSError:
        return
    free_bytes = st.f_bavail * st.f_frsize
    total_bytes = st.f_blocks * st.f_frsize
    headroom = min(_MIN_DEV_SHM_HEADROOM, total_bytes // 8)
    if free_bytes < alloc_size + headroom:
        raise OSError(f"Insufficient /dev/shm space for {alloc_size} bytes (free={free_bytes}, headroom={headroom})")


class _Placeholder:
    """Marker inside the pickled PyTree skeleton pointing to entry ``idx``."""

    __slots__ = ("idx",)

    def __init__(self, idx: int) -> None:
        self.idx = idx

    def __reduce__(self) -> tuple[Any, tuple[int]]:
        return (_Placeholder, (self.idx,))


def _is_coalescable_tensor(obj: Any) -> bool:
    return (
        isinstance(obj, torch.Tensor)
        and obj.device.type == "cpu"
        and obj.layout == torch.strided
        and not obj.is_quantized
        and not obj.is_complex()
        and not obj.requires_grad
        and obj.numel() > 0
    )


def _is_coalescable_ndarray(obj: Any) -> bool:
    return (
        isinstance(obj, np.ndarray)
        and not obj.dtype.hasobject
        and obj.dtype.names is None
        and obj.dtype.subdtype is None
        and obj.dtype.kind != "T"
        and obj.nbytes > 0
    )


def _estimate_payload_bytes(obj: Any, stop_at: int) -> int:
    """Fast size probe that short-circuits once ``stop_at`` bytes is reached."""
    t = type(obj)
    if t is bytes or t is bytearray:
        return len(obj)
    if t is torch.Tensor:
        if _is_coalescable_tensor(obj):
            return obj.numel() * obj.element_size()
        return 0
    if t is np.ndarray:
        return obj.nbytes if _is_coalescable_ndarray(obj) else 0
    if t is dict:
        total = 0
        for v in obj.values():
            total += _estimate_payload_bytes(v, stop_at - total)
            if total >= stop_at:
                return total
        return total
    if t is list or t is tuple:
        total = 0
        for v in obj:
            total += _estimate_payload_bytes(v, stop_at - total)
            if total >= stop_at:
                return total
        return total
    # Subclass fallback (e.g. Tensor subclass or dict subclass)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, torch.Tensor):
        return (obj.numel() * obj.element_size()) if _is_coalescable_tensor(obj) else 0
    if isinstance(obj, np.ndarray):
        return obj.nbytes if _is_coalescable_ndarray(obj) else 0
    return 0


def _collect_leaves(
    obj: Any,
    leaves: list[tuple[int, Any, int, Any, tuple[int, ...] | None]],
) -> Any:
    """Replace coalescable leaves with ``_Placeholder`` and record copy descriptors."""
    t = type(obj)
    if t is bytes:
        n = len(obj)
        if n > 0:
            idx = len(leaves)
            leaves.append((_KIND_BYTES, obj, n, None, None))
            return _Placeholder(idx)
        return obj
    if t is bytearray:
        n = len(obj)
        if n > 0:
            idx = len(leaves)
            leaves.append((_KIND_BYTEARRAY, obj, n, None, None))
            return _Placeholder(idx)
        return obj
    if t is np.ndarray:
        if _is_coalescable_ndarray(obj):
            arr = obj if obj.flags.c_contiguous else np.ascontiguousarray(obj)
            idx = len(leaves)
            leaves.append((_KIND_NDARRAY, arr, arr.nbytes, arr.dtype.str, arr.shape))
            return _Placeholder(idx)
        return obj
    if t is torch.Tensor:
        if _is_coalescable_tensor(obj):
            ten = obj
            if ten.is_conj():
                ten = ten.resolve_conj()
            if ten.is_neg():
                ten = ten.resolve_neg()
            if not ten.is_contiguous():
                ten = ten.contiguous()
            nbytes = ten.numel() * ten.element_size()
            idx = len(leaves)
            leaves.append((_KIND_TENSOR, ten, nbytes, ten.dtype, tuple(ten.shape)))
            return _Placeholder(idx)
        return obj
    if t is dict:
        return {k: _collect_leaves(v, leaves) for k, v in obj.items()}
    if t is list:
        return [_collect_leaves(v, leaves) for v in obj]
    if t is tuple:
        return tuple(_collect_leaves(v, leaves) for v in obj)
    return obj


def _rebuild_tree(skeleton: Any, values: list[Any]) -> Any:
    t = type(skeleton)
    if t is _Placeholder:
        return values[skeleton.idx]
    if t is dict:
        return {k: _rebuild_tree(v, values) for k, v in skeleton.items()}
    if t is list:
        return [_rebuild_tree(v, values) for v in skeleton]
    if t is tuple:
        return tuple(_rebuild_tree(v, values) for v in skeleton)
    return skeleton


class _PoolSlot:
    __slots__ = ("slot_id", "generation", "name", "shm", "capacity")

    def __init__(self, slot_id: int) -> None:
        self.slot_id = slot_id
        self.generation = 0
        self.name: str = ""
        self.shm: SharedMemory | None = None
        self.capacity: int = 0


class _WorkerShmPool:
    """Per-process ring pool of reusable POSIX SharedMemory arenas."""

    def __init__(self, num_slots: int = _DEFAULT_RING_SLOTS) -> None:
        self._pid: int = os.getpid()
        self._tag: str = secrets.token_hex(4)
        self._lock = threading.Lock()
        self._num_slots = max(2, int(num_slots))
        self._slots: list[_PoolSlot] = [_PoolSlot(i) for i in range(self._num_slots)]
        self._cursor: int = 0
        self._oneshot_seq: int = 0

    def ensure_pid(self) -> None:
        pid = os.getpid()
        if pid != self._pid:
            # Post-fork child: drop inherited parent descriptors without closing/unlinking them.
            self._pid = pid
            self._tag = secrets.token_hex(4)
            self._slots = [_PoolSlot(i) for i in range(self._num_slots)]
            self._cursor = 0
            self._oneshot_seq = 0
            self._lock = threading.Lock()

    def acquire(self, payload_bytes: int) -> tuple[SharedMemory, str, int, int, bool]:
        """Return ``(shm, name, slot_id, generation, one_shot)`` with capacity >= ``payload_bytes``."""
        self.ensure_pid()
        needed = _HEADER_SIZE + payload_bytes
        with self._lock:
            n = self._num_slots

            def _select_slot(predicate: Callable[[_PoolSlot], bool]) -> _PoolSlot | None:
                for offset in range(n):
                    idx = (self._cursor + offset) % n
                    slot = self._slots[idx]
                    if predicate(slot):
                        self._cursor = (idx + 1) % n
                        return slot
                return None

            # 1. Prefer any already-allocated free slot with enough capacity (0 syscalls, 0 receiver re-open).
            reusable = _select_slot(
                lambda s: (
                    s.shm is not None
                    and s.shm.buf is not None
                    and s.shm.buf[0] == _SLOT_FREE
                    and s.capacity >= payload_bytes
                )
            )
            if reusable is not None:
                assert reusable.shm is not None
                assert reusable.shm.buf is not None
                reusable.shm.buf[0] = _SLOT_IN_USE
                return reusable.shm, reusable.name, reusable.slot_id, reusable.generation, False

            # 2. Otherwise allocate a virgin slot before tearing down a smaller cached slot;
            # 3. Otherwise grow the first free under-sized slot.
            slot = _select_slot(lambda s: s.shm is None) or _select_slot(
                lambda s: s.shm is None or s.shm.buf is None or s.shm.buf[0] == _SLOT_FREE
            )
            if slot is None:
                if sys.platform == "win32":
                    # Windows deletes named shared memory when the last handle closes, so one-shot
                    # handoff after close is unsupported; fall back to standard pickling.
                    raise OSError("All SHM ring slots busy and one-shot SHM is unsupported on Windows")

                # All ring slots are currently in flight — allocate a one-shot segment.
                self._oneshot_seq += 1
                seq = self._oneshot_seq
                alloc_size = _align_up(needed, _ALLOC_GRANULARITY)
                _check_dev_shm_space(alloc_size)
                name = f"{_SHM_PREFIX}{self._pid}_{self._tag}_os_{seq}"
                _unlink_name(name)
                shm = _open_shm(name=name, create=True, size=alloc_size)
                assert shm.buf is not None
                shm.buf[0] = _SLOT_IN_USE
                return shm, name, -1, seq, True

            # Allocate or grow the selected slot.
            prev_capacity = slot.capacity
            if slot.shm is not None:
                old_shm = slot.shm
                slot.shm = None
                slot.capacity = 0
                with contextlib.suppress(FileNotFoundError, OSError):
                    old_shm.unlink()
                with contextlib.suppress(OSError):
                    old_shm.close()

            slot.generation += 1
            alloc_payload = max(payload_bytes, prev_capacity * 2)
            alloc_size = _align_up(_HEADER_SIZE + alloc_payload, _ALLOC_GRANULARITY)
            _check_dev_shm_space(alloc_size)
            name = f"{_SHM_PREFIX}{self._pid}_{self._tag}_{slot.slot_id}_{slot.generation}"
            # Remove any stale segment with the same name (e.g. PID reuse).
            _unlink_name(name)
            shm = _open_shm(name=name, create=True, size=alloc_size)
            assert shm.buf is not None
            shm.buf[0] = _SLOT_IN_USE
            slot.shm = shm
            slot.name = name
            slot.capacity = alloc_size - _HEADER_SIZE
            return shm, name, slot.slot_id, slot.generation, False

    def cleanup(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            for slot in self._slots:
                shm = slot.shm
                slot.shm = None
                if shm is None:
                    continue
                # Wait briefly if the consumer is finishing unpacking an in-flight batch.
                if shm.buf is not None and shm.buf[0] != _SLOT_FREE:
                    deadline = time.monotonic() + 0.05
                    while shm.buf[0] != _SLOT_FREE and time.monotonic() < deadline:
                        time.sleep(0.001)
                is_free = shm.buf is None or shm.buf[0] == _SLOT_FREE
                if is_free:
                    with contextlib.suppress(FileNotFoundError, OSError):
                        shm.unlink()
                with contextlib.suppress(OSError):
                    shm.close()
                slot.capacity = 0


_WORKER_POOL = _WorkerShmPool()


class _CachedHandle:
    __slots__ = ("generation", "name", "shm", "active_readers", "retired")

    def __init__(self, generation: int, name: str, shm: SharedMemory) -> None:
        self.generation = generation
        self.name = name
        self.shm = shm
        self.active_readers: int = 0
        self.retired: bool = False


class _ReceiverShmCache:
    """Receiver-side cache of opened SharedMemory handles keyed by ``(worker_pid, slot_id)``."""

    def __init__(self, max_handles: int = _RECEIVER_CACHE_MAX) -> None:
        self._lock = threading.Lock()
        self._max_handles = max_handles
        # (worker_pid, slot_id) -> _CachedHandle
        self._handles: OrderedDict[tuple[int, int], _CachedHandle] = OrderedDict()
        # worker_pid -> set of all segment names observed from that worker
        self._names_by_pid: dict[int, set[str]] = {}

    def register_worker_pids(self, worker_pids: list[int] | set[int]) -> None:
        with self._lock:
            for pid in worker_pids:
                self._names_by_pid.setdefault(pid, set())

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._handles = OrderedDict()
        self._names_by_pid = {}

    @staticmethod
    def _retire_or_close(entry: _CachedHandle, to_close: list[SharedMemory]) -> None:
        entry.retired = True
        if entry.active_readers == 0:
            to_close.append(entry.shm)

    @contextlib.contextmanager
    def borrow(self, worker_pid: int, slot_id: int, generation: int, name: str) -> Iterator[SharedMemory]:
        key = (worker_pid, slot_id)
        to_close: list[SharedMemory] = []
        with self._lock:
            entry = self._handles.get(key)
            if entry is not None and entry.generation == generation and entry.name == name:
                entry.active_readers += 1
                self._handles.move_to_end(key)
            else:
                if entry is not None:
                    self._handles.pop(key, None)
                    self._retire_or_close(entry, to_close)

                shm = _open_shm(name=name, create=False)
                entry = _CachedHandle(generation, name, shm)
                entry.active_readers = 1
                self._handles[key] = entry
                self._handles.move_to_end(key)
                names = self._names_by_pid.get(worker_pid)
                if names is None:
                    names = set()
                    self._names_by_pid[worker_pid] = names
                names.add(name)

                while len(self._handles) > self._max_handles:
                    _, evicted = self._handles.popitem(last=False)
                    self._retire_or_close(evicted, to_close)

        for old_shm in to_close:
            with contextlib.suppress(OSError, BufferError):
                old_shm.close()

        try:
            yield entry.shm
        finally:
            close_now: SharedMemory | None = None
            with self._lock:
                entry.active_readers -= 1
                if entry.retired and entry.active_readers == 0:
                    close_now = entry.shm
            if close_now is not None:
                with contextlib.suppress(OSError, BufferError):
                    close_now.close()

    def cleanup(self, worker_pids: set[int] | list[int] | None = None, *, unlink_dead: bool = True) -> None:
        target_pids = set(worker_pids) if worker_pids is not None else None
        to_close: list[SharedMemory] = []
        with self._lock:
            keys = list(self._handles.keys())
            for key in keys:
                pid, _ = key
                if target_pids is not None and pid not in target_pids:
                    continue
                entry = self._handles.pop(key, None)
                if entry is not None:
                    self._retire_or_close(entry, to_close)

            pids_to_sweep = list(target_pids) if target_pids is not None else list(self._names_by_pid.keys())
            names_to_unlink: list[str] = []
            for pid in pids_to_sweep:
                names = self._names_by_pid.pop(pid, None)
                if names and unlink_dead:
                    names_to_unlink.extend(names)

        for shm in to_close:
            with contextlib.suppress(OSError, BufferError):
                shm.close()

        if unlink_dead:
            for name in names_to_unlink:
                _unlink_name(name)
            sweep_pids = target_pids if target_pids is not None else set(pids_to_sweep)
            if sweep_pids:
                _sweep_dev_shm_for_pids(sweep_pids)


def _sweep_dev_shm_for_pids(pids: set[int]) -> None:
    """Best-effort sweep of ``/dev/shm`` for segments owned by exited worker PIDs."""
    shm_dir = "/dev/shm"  # noqa: S108
    if not os.path.isdir(shm_dir):
        return
    prefixes = tuple(f"{_SHM_PREFIX}{pid}_" for pid in pids)
    if not prefixes:
        return
    try:
        entries = os.listdir(shm_dir)
    except OSError:
        return
    for fname in entries:
        if fname.startswith(prefixes):
            with contextlib.suppress(FileNotFoundError, PermissionError, OSError):
                os.unlink(os.path.join(shm_dir, fname))


_RECEIVER_CACHE = _ReceiverShmCache()


def _reset_after_fork() -> None:
    _WORKER_POOL.ensure_pid()
    _RECEIVER_CACHE.reset_after_fork()


def cleanup_worker_shm() -> None:
    """Close and unlink all free SHM pool slots owned by this process."""
    _WORKER_POOL.cleanup()


def register_receiver_worker_pids(worker_pids: list[int] | set[int]) -> None:
    """Register spawned DataLoader worker PIDs so atexit sweeps their SHM segments."""
    _RECEIVER_CACHE.register_worker_pids(worker_pids)


def cleanup_receiver_shm(worker_pids: set[int] | list[int] | None = None, *, unlink_dead: bool = True) -> None:
    """Close receiver-cached SHM handles and unlink any leftover segments from exited workers."""
    _RECEIVER_CACHE.cleanup(worker_pids=worker_pids, unlink_dead=unlink_dead)


def _atexit_cleanup() -> None:
    cleanup_worker_shm()
    cleanup_receiver_shm(unlink_dead=True)


atexit.register(_atexit_cleanup)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _unpack_shm_batch(
    name: str,
    worker_pid: int,
    slot_id: int,
    generation: int,
    one_shot: bool,
    skeleton: Any,
    descriptors: list[tuple[int, int, int, Any, tuple[int, ...] | None]],
) -> Any:
    """Reconstruct exact Python objects from a coalesced SHM arena and release the slot."""
    if not (
        isinstance(name, str)
        and name.startswith(_SHM_PREFIX)
        and "/" not in name
        and "\\" not in name
        and ".." not in name
    ):
        raise ValueError(f"Invalid SHM coalescing segment name: {name!r}")

    if one_shot:
        shm = _open_shm(name=name, create=False)
        buf: memoryview | None = None
        try:
            buf = shm.buf
            assert buf is not None
            values = _materialize_values(buf, descriptors)
            return _rebuild_tree(skeleton, values)
        finally:
            buf = None
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()
            with contextlib.suppress(OSError):
                shm.close()

    with _RECEIVER_CACHE.borrow(worker_pid, slot_id, generation, name) as shm:
        buf = shm.buf
        assert buf is not None
        try:
            values = _materialize_values(buf, descriptors)
            return _rebuild_tree(skeleton, values)
        finally:
            # Mark slot free immediately — all objects have been copied out into owned Python buffers.
            buf[0] = _SLOT_FREE
            buf = None


def _materialize_values(
    buf: memoryview,
    descriptors: list[tuple[int, int, int, Any, tuple[int, ...] | None]],
) -> list[Any]:
    buf_len = len(buf)
    values: list[Any] = [None] * len(descriptors)
    for i, (kind, offset, nbytes, dtype_meta, shape) in enumerate(descriptors):
        if offset < _HEADER_SIZE or nbytes < 0 or offset + nbytes > buf_len:
            raise ValueError(
                f"SHM coalescing descriptor out of bounds: offset={offset}, nbytes={nbytes}, buf_len={buf_len}"
            )
        if kind == _KIND_BYTES:
            values[i] = bytes(buf[offset : offset + nbytes])
        elif kind == _KIND_BYTEARRAY:
            values[i] = bytearray(buf[offset : offset + nbytes])
        elif kind == _KIND_NDARRAY:
            dt = np.dtype(dtype_meta)
            if dt.hasobject or dt.names is not None or dt.subdtype is not None or dt.kind == "T":
                raise ValueError(f"Unsupported SHM coalescing ndarray dtype: {dt!r}")
            if dt.itemsize <= 0 or nbytes % dt.itemsize != 0:
                raise ValueError(f"Invalid SHM coalescing ndarray size: nbytes={nbytes}, itemsize={dt.itemsize}")
            count = nbytes // dt.itemsize
            view = np.frombuffer(buf, dtype=dt, count=count, offset=offset)
            try:
                values[i] = view.reshape(shape).copy()
            finally:
                del view
        elif kind == _KIND_TENSOR:
            assert shape is not None
            out = torch.empty(shape, dtype=dtype_meta)
            if out.numel() * out.element_size() != nbytes:
                raise ValueError(
                    f"SHM coalescing tensor byte-size mismatch: shape={shape}, dtype={dtype_meta}, nbytes={nbytes}"
                )
            src_u8 = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=offset)
            try:
                out.reshape(-1).view(torch.uint8).copy_(src_u8)
            finally:
                del src_u8
            values[i] = out
        else:
            raise ValueError(f"Unknown SHM coalescing leaf kind: {kind}")
    return values


class _ShmCoalescedBatch:
    """Tiny picklable envelope referencing a contiguous SHM arena."""

    __slots__ = ("_args",)

    def __init__(
        self,
        name: str,
        worker_pid: int,
        slot_id: int,
        generation: int,
        one_shot: bool,
        skeleton: Any,
        descriptors: list[tuple[int, int, int, Any, tuple[int, ...] | None]],
    ) -> None:
        self._args = (name, worker_pid, slot_id, generation, one_shot, skeleton, descriptors)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_unpack_shm_batch, self._args)


def maybe_coalesce_batch(
    batch: Any,
    *,
    threshold_bytes: int = DEFAULT_SHM_COALESCE_THRESHOLD_BYTES,
) -> Any:
    """Coalesce ``batch`` into a single SHM arena if its payload >= ``threshold_bytes``.

    Returns ``batch`` untouched when below threshold or when no coalescable leaves exist.
    """
    if threshold_bytes > 0 and _estimate_payload_bytes(batch, threshold_bytes) < threshold_bytes:
        return batch

    leaves: list[tuple[int, Any, int, Any, tuple[int, ...] | None]] = []
    skeleton = _collect_leaves(batch, leaves)
    if not leaves:
        return batch

    # Lay out payload with 16-byte alignment for ndarray/tensor leaves.
    descriptors: list[tuple[int, int, int, Any, tuple[int, ...] | None]] = []
    cursor = _HEADER_SIZE
    for kind, _obj, nbytes, dtype_meta, shape in leaves:
        if kind >= _KIND_NDARRAY:
            cursor = _align_up(cursor, _ALIGN)
        descriptors.append((kind, cursor, nbytes, dtype_meta, shape))
        cursor += nbytes

    payload_bytes = cursor - _HEADER_SIZE
    if payload_bytes < threshold_bytes:
        return batch

    try:
        shm, name, slot_id, generation, one_shot = _WORKER_POOL.acquire(payload_bytes)
    except OSError:
        return batch
    buf: memoryview | None = shm.buf
    assert buf is not None

    try:
        for (kind, obj, nbytes, _dtype_meta, _shape), (_, offset, _, _, _) in zip(leaves, descriptors):
            if kind in (_KIND_BYTES, _KIND_BYTEARRAY):
                buf[offset : offset + nbytes] = obj
            elif kind == _KIND_NDARRAY:
                dst = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=offset)
                try:
                    np.copyto(dst, obj.reshape(-1).view(np.uint8))
                finally:
                    del dst
            elif kind == _KIND_TENSOR:
                dst_u8 = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=offset)
                try:
                    dst_u8.copy_(obj.reshape(-1).view(torch.uint8))
                finally:
                    del dst_u8

        # Publish after all bytes are written.
        buf[0] = _SLOT_IN_USE
    except Exception:
        if one_shot:
            buf = None
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()
            with contextlib.suppress(OSError):
                shm.close()
        else:
            if buf is not None:
                buf[0] = _SLOT_FREE
        raise

    if one_shot:
        # Release memoryview before closing the creator handle; segment stays alive on POSIX until receiver unlinks it.
        buf = None
        with contextlib.suppress(OSError):
            shm.close()

    return _ShmCoalescedBatch(
        name=name,
        worker_pid=os.getpid(),
        slot_id=slot_id,
        generation=generation,
        one_shot=one_shot,
        skeleton=skeleton,
        descriptors=descriptors,
    )


def list_litdata_shm_names(pid: int | None = None) -> list[str]:
    """List active LitData SHM segments in ``/dev/shm`` (useful for diagnostics & tests)."""
    shm_dir = "/dev/shm"  # noqa: S108
    if not os.path.isdir(shm_dir):
        return []
    prefix = f"{_SHM_PREFIX}{pid}_" if pid is not None else _SHM_PREFIX
    try:
        return sorted(f for f in os.listdir(shm_dir) if f.startswith(prefix))
    except OSError:
        return []
