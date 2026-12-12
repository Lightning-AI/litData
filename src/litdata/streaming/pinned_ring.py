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
"""Preallocated pinned host batch ring buffer with CUDA-event-safe slot recycling."""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
import torch


def _is_namedtuple(obj: Any) -> bool:
    if not isinstance(obj, tuple) or type(obj) is tuple:
        return False
    fields = getattr(obj, "_fields", None)
    return isinstance(fields, tuple) and all(isinstance(f, str) for f in fields)


def _is_ring_eligible_tensor(t: torch.Tensor) -> bool:
    return (
        type(t) is torch.Tensor
        and t.device.type == "cpu"
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_quantized
        and not t.requires_grad
    )


def _scalar_dtype(item: Any) -> torch.dtype | None:
    t = type(item)
    if t is bool or isinstance(item, np.bool_):
        return torch.bool
    if t is int:
        return torch.int64
    if t is float:
        return torch.float64
    if isinstance(item, (np.integer, np.floating)):
        try:
            return torch.from_numpy(np.asarray(item)).dtype
        except (TypeError, ValueError):
            return None
    if isinstance(item, int):
        return torch.int64
    if isinstance(item, float):
        return torch.float64
    return None


def _resolve_cuda_device_index(cuda_device: int | None, pin_memory_device: str) -> int | None:
    if cuda_device is not None:
        return int(cuda_device)
    if pin_memory_device:
        dev = torch.device(pin_memory_device)
        if dev.type == "cuda":
            if dev.index is not None:
                return int(dev.index)
            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
    return None


def _is_tensor_spec(obj: Any) -> bool:
    return (
        type(obj) is tuple
        and len(obj) == 2
        and type(obj[0]) is tuple
        and all(type(d) is int and d >= 0 for d in obj[0])
        and isinstance(obj[1], torch.dtype)
    )


def _alloc_from_spec_inner(spec: Any, *, pin_memory: bool) -> Any:
    if _is_tensor_spec(spec):
        shape, dtype = spec
        if pin_memory:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        return torch.empty(shape, dtype=dtype)
    if type(spec) is dict:
        return {k: _alloc_from_spec_inner(v, pin_memory=pin_memory) for k, v in spec.items()}
    if type(spec) is tuple:
        return tuple(_alloc_from_spec_inner(v, pin_memory=pin_memory) for v in spec)
    if _is_namedtuple(spec):
        cls: Any = type(spec)
        return cls(*(_alloc_from_spec_inner(v, pin_memory=pin_memory) for v in spec))
    if type(spec) is list:
        return [_alloc_from_spec_inner(v, pin_memory=pin_memory) for v in spec]
    raise TypeError(f"Unsupported PinnedBatchRing spec node: {type(spec)!r}")


def _alloc_from_spec(
    spec: Any,
    *,
    pin_memory: bool,
    pin_memory_device: str = "",
    cuda_device: int | None = None,
) -> Any:
    use_pin = bool(pin_memory and torch.cuda.is_available())
    resolved_cuda_device = _resolve_cuda_device_index(cuda_device, pin_memory_device) if use_pin else None
    if resolved_cuda_device is not None:
        with torch.cuda.device(resolved_cuda_device):
            return _alloc_from_spec_inner(spec, pin_memory=use_pin)
    return _alloc_from_spec_inner(spec, pin_memory=use_pin)


def infer_spec_from_batch(batch: Any, batch_size: int) -> Any | None:
    """Infer a ``PinnedBatchRing`` tensor spec from a collated sample batch, or ``None`` if unsupported."""
    if isinstance(batch, torch.Tensor):
        if not _is_ring_eligible_tensor(batch) or batch.ndim == 0 or batch.shape[0] > batch_size:
            return None
        return ((batch_size, *batch.shape[1:]), batch.dtype)
    if type(batch) is dict:
        if not batch:
            return None
        out: dict[Any, Any] = {}
        for k, v in batch.items():
            sub = infer_spec_from_batch(v, batch_size)
            if sub is None:
                return None
            out[k] = sub
        return out
    if type(batch) is tuple or _is_namedtuple(batch):
        if not batch:
            return None
        subs = [infer_spec_from_batch(v, batch_size) for v in batch]
        if any(s is None for s in subs):
            return None
        if _is_namedtuple(batch):
            cls: Any = type(batch)
            return cls(*subs)
        return tuple(subs)
    if type(batch) is list:
        if not batch:
            return None
        subs = [infer_spec_from_batch(v, batch_size) for v in batch]
        if any(s is None for s in subs):
            return None
        return subs
    return None


def infer_spec_from_item(item: Any, batch_size: int) -> Any | None:
    """Infer a ``PinnedBatchRing`` tensor spec from a single uncollated item, or ``None`` if unsupported."""
    if isinstance(item, torch.Tensor):
        if not _is_ring_eligible_tensor(item):
            return None
        return ((batch_size, *item.shape), item.dtype)
    if isinstance(item, np.ndarray):
        try:
            t = torch.from_numpy(item)
        except (TypeError, ValueError):
            return None
        return ((batch_size, *t.shape), t.dtype)
    scalar_dt = _scalar_dtype(item)
    if scalar_dt is not None:
        return ((batch_size,), scalar_dt)
    if type(item) is dict:
        if not item:
            return None
        out: dict[Any, Any] = {}
        for k, v in item.items():
            sub = infer_spec_from_item(v, batch_size)
            if sub is None:
                return None
            out[k] = sub
        return out
    if type(item) is tuple or _is_namedtuple(item):
        if not item:
            return None
        subs = [infer_spec_from_item(v, batch_size) for v in item]
        if any(s is None for s in subs):
            return None
        if _is_namedtuple(item):
            cls: Any = type(item)
            return cls(*subs)
        return tuple(subs)
    if type(item) is list:
        if not item:
            return None
        subs = [infer_spec_from_item(v, batch_size) for v in item]
        if any(s is None for s in subs):
            return None
        return subs
    return None


def slice_slot(slot: Any, count: int, full_batch_size: int) -> Any:
    """Return ``slot`` directly when full, or a zero-copy ``[:count]`` view for short tail batches."""
    if count >= full_batch_size:
        return slot
    return slice_slot_range(slot, 0, count)


def slice_slot_range(slot: Any, start: int, end: int) -> Any:
    """Return a zero-copy ``[start:end]`` slice across every tensor leaf in ``slot``."""
    if isinstance(slot, torch.Tensor):
        return slot[start:end]
    if type(slot) is dict:
        return {k: slice_slot_range(v, start, end) for k, v in slot.items()}
    if type(slot) is tuple:
        return tuple(slice_slot_range(v, start, end) for v in slot)
    if _is_namedtuple(slot):
        cls: Any = type(slot)
        return cls(*(slice_slot_range(v, start, end) for v in slot))
    if type(slot) is list:
        return [slice_slot_range(v, start, end) for v in slot]
    return slot


def copy_batch_into_slot(slot: Any, batch: Any) -> tuple[Any, bool]:
    """Copy a collated CPU batch into ``slot`` in-place, returning ``(slot_view, True)`` or ``(None, False)``."""
    if isinstance(slot, torch.Tensor):
        if not isinstance(batch, torch.Tensor) or not _is_ring_eligible_tensor(batch):
            return None, False
        if batch.ndim != slot.ndim or batch.dtype != slot.dtype or batch.shape[1:] != slot.shape[1:]:
            return None, False
        n = batch.shape[0]
        if n > slot.shape[0]:
            return None, False
        dst = slot if n == slot.shape[0] else slot[:n]
        with torch.no_grad():
            dst.copy_(batch)
        return dst, True
    if type(slot) is dict:
        if type(batch) is not dict or len(batch) != len(slot):
            return None, False
        out: dict[Any, Any] = {}
        for k, s_val in slot.items():
            if k not in batch:
                return None, False
            v, ok = copy_batch_into_slot(s_val, batch[k])
            if not ok:
                return None, False
            out[k] = v
        return out, True
    if type(slot) is tuple or _is_namedtuple(slot):
        slot_type = type(slot)
        if type(batch) is not slot_type or len(batch) != len(slot):
            return None, False
        vals = []
        for s_val, b_val in zip(slot, batch):
            v, ok = copy_batch_into_slot(s_val, b_val)
            if not ok:
                return None, False
            vals.append(v)
        if _is_namedtuple(slot):
            cls: Any = slot_type
            return cls(*vals), True
        return tuple(vals), True
    if type(slot) is list:
        if type(batch) is not list or len(batch) != len(slot):
            return None, False
        vals = []
        for s_val, b_val in zip(slot, batch):
            v, ok = copy_batch_into_slot(s_val, b_val)
            if not ok:
                return None, False
            vals.append(v)
        return vals, True
    return None, False


def copy_items_into_slot(slot: Any, items: list[Any], dst_offset: int = 0) -> tuple[Any, bool]:
    """Collate a list of uncollated CPU items directly into ``slot`` with zero intermediate batch allocation."""
    n = len(items)
    if n == 0 or dst_offset < 0:
        return None, False

    if isinstance(slot, torch.Tensor):
        if dst_offset + n > slot.shape[0]:
            return None, False
        dst = slot if dst_offset == 0 and n == slot.shape[0] else slot[dst_offset : dst_offset + n]
        first = items[0]
        if isinstance(first, torch.Tensor):
            expected_shape = slot.shape[1:]
            expected_dtype = slot.dtype
            for item in items:
                if (
                    not isinstance(item, torch.Tensor)
                    or not _is_ring_eligible_tensor(item)
                    or item.dtype != expected_dtype
                    or item.shape != expected_shape
                ):
                    return None, False
            with torch.no_grad():
                torch.stack(items, out=dst)
            return dst, True
        if isinstance(first, np.ndarray):
            expected_shape = slot.shape[1:]
            expected_dtype = slot.dtype
            tensors: list[torch.Tensor] = []
            for item in items:
                if not isinstance(item, np.ndarray):
                    return None, False
                try:
                    t = torch.from_numpy(item)
                except (TypeError, ValueError):
                    return None, False
                if t.dtype != expected_dtype or t.shape != expected_shape:
                    return None, False
                tensors.append(t)
            with torch.no_grad():
                torch.stack(tensors, out=dst)
            return dst, True
        scalar_dt = _scalar_dtype(first)
        if scalar_dt is not None:
            if slot.ndim != 1 or scalar_dt != slot.dtype:
                return None, False
            first_type = type(first)
            for item in items[1:]:
                if type(item) is not first_type and _scalar_dtype(item) != scalar_dt:
                    return None, False
            try:
                with torch.no_grad():
                    dst.copy_(torch.as_tensor(items, dtype=slot.dtype))
            except (TypeError, ValueError, RuntimeError, OverflowError):
                return None, False
            return dst, True
        return None, False

    if type(slot) is dict:
        first = items[0]
        if type(first) is not dict:
            return None, False
        slot_len = len(slot)
        if not all(type(it) is dict and len(it) == slot_len for it in items):
            return None, False
        out: dict[Any, Any] = {}
        for k, s_val in slot.items():
            try:
                col = [it[k] for it in items]
            except KeyError:
                return None, False
            v, ok = copy_items_into_slot(s_val, col, dst_offset)
            if not ok:
                return None, False
            out[k] = v
        return out, True

    if type(slot) is tuple or _is_namedtuple(slot):
        slot_type = type(slot)
        first = items[0]
        if type(first) is not slot_type:
            return None, False
        slot_len = len(slot)
        if not all(type(it) is slot_type and len(it) == slot_len for it in items):
            return None, False
        vals = []
        for idx, s_val in enumerate(slot):
            v, ok = copy_items_into_slot(s_val, [it[idx] for it in items], dst_offset)
            if not ok:
                return None, False
            vals.append(v)
        if _is_namedtuple(slot):
            cls: Any = slot_type
            return cls(*vals), True
        return tuple(vals), True

    if type(slot) is list:
        first = items[0]
        if type(first) is not list:
            return None, False
        slot_len = len(slot)
        if not all(type(it) is list and len(it) == slot_len for it in items):
            return None, False
        vals = []
        for idx, s_val in enumerate(slot):
            v, ok = copy_items_into_slot(s_val, [it[idx] for it in items], dst_offset)
            if not ok:
                return None, False
            vals.append(v)
        return vals, True

    return None, False


_HAS_STORAGE_USE_COUNT = hasattr(torch._C, "_storage_Use_Count")


def _storage_use_count(tensor: torch.Tensor) -> int:
    return int(torch._C._storage_Use_Count(tensor.untyped_storage()._cdata))


def _probe_py_refcount(slot: Any) -> int:
    return sys.getrefcount(slot)


def _calibrate_solo_refcounts() -> tuple[int, int]:
    # Calibrate against the exact call-frame reference count of the running Python
    # interpreter (Python 3.14+ / PEP 703 omits temporary borrowed-argument refs
    # that Python <=3.13 counted in sys.getrefcount). Both `_probe_py_refcount` and
    # `_has_external_tensor_ref` avoid closures/generator expressions so `slot` is
    # never promoted to a cell variable (`MAKE_CELL` / `LOAD_DEREF`).
    holder = [object()]
    solo_py_rc = _probe_py_refcount(holder[0])
    solo_storage_uc = _storage_use_count(torch.empty(1)) if _HAS_STORAGE_USE_COUNT else 0
    return solo_py_rc, solo_storage_uc


_SOLO_PY_REFCOUNT, _SOLO_STORAGE_USE_COUNT = _calibrate_solo_refcounts()


def _has_external_tensor_ref(slot: Any) -> bool:
    """Return True if any tensor inside ``slot`` (or a view/numpy alias of it) is still referenced externally."""
    if not _HAS_STORAGE_USE_COUNT:
        # Fail closed when storage use count cannot be inspected (e.g. PyTorch 2.4.0):
        # retained slice views, short-tail `slice_slot` views, and `.numpy()` views do
        # not bump the parent tensor's Python refcount, so we cannot safely prove no alias.
        return True
    if isinstance(slot, torch.Tensor):
        if sys.getrefcount(slot) > _SOLO_PY_REFCOUNT:
            return True
        return _storage_use_count(slot) > _SOLO_STORAGE_USE_COUNT
    if isinstance(slot, dict):
        if sys.getrefcount(slot) > _SOLO_PY_REFCOUNT:
            return True
        # Explicit loop (never a generator expression) so `slot` is not captured in a
        # closure cell, which would bump `sys.getrefcount(slot)` on Python 3.14+.
        for k in slot:  # noqa: SIM110
            if _has_external_tensor_ref(slot[k]):
                return True
        return False
    if isinstance(slot, (tuple, list)):
        if sys.getrefcount(slot) > _SOLO_PY_REFCOUNT:
            return True
        for i in range(len(slot)):  # noqa: SIM110
            if _has_external_tensor_ref(slot[i]):
                return True
        return False
    return False


class _SlotReleaseHandle:
    """One-shot callable handle that releases a ``PinnedBatchRing`` slot with zero per-batch Lock allocation."""

    __slots__ = ("_generation", "_on_released", "_released", "_ring", "_slot_idx")

    def __init__(
        self,
        ring: PinnedBatchRing,
        slot_idx: int,
        generation: int,
        on_released: Callable[[], None] | None,
    ) -> None:
        self._ring = ring
        self._slot_idx = slot_idx
        self._generation = generation
        self._on_released = on_released
        self._released = False

    def __call__(self, h2d_done_event: Any | None = None) -> None:
        ring = self._ring
        with ring._state_lock:
            if self._released:
                return
            self._released = True
            ring._release_for_generation_locked(self._slot_idx, h2d_done_event, self._generation)
        if self._on_released is not None:
            self._on_released()


class PinnedBatchRing:
    """Ring of ``ring_size`` preallocated pinned host batch buffers with CUDA-event-safe recycling.

    Eliminates per-batch ``cudaHostAlloc`` / ``pin_memory()`` overhead and CPU heap churn by
    reusing a fixed ring of pinned host buffers across batches:

    - **With async H2D prefetch (:class:`AsyncCUDAPrefetcher`):** Each released slot carries the
      ``torch.cuda.Event`` recorded on the H2D copy stream. ``acquire_for_write()`` waits ONLY
      for ``h2d_done.synchronize()`` (DMA read completion), never for GPU training compute.
    - **Without GPU prefetch (CPU-only mode):** When ``check_aliases=True`` is passed to
      ``acquire_for_write()``, the ring verifies that no consumer retained a reference to the
      previously yielded host tensors (via ``sys.getrefcount`` and storage use count) before
      overwriting a slot, transparently replacing the slot if an external reference escaped.

    Args:
        ring_size: Number of preallocated batch slots in the ring (must be >= 1).
        spec: Optional batch schema — either ``(shape, dtype)`` or a nested PyTree (``dict``,
            ``tuple``, ``list``) of ``(shape, dtype)`` leaves. When omitted, the ring allocates
            slots lazily on the first :meth:`ensure_initialized_from_item` or
            :meth:`ensure_initialized_from_batch` call.
        pin_memory: Pin host memory when CUDA is available (default ``True``). Falls back
            transparently to regular contiguous CPU tensors on CPU-only / macOS machines.
        pin_memory_device: Optional device string forwarded when pinning memory.
        cuda_device: Optional CUDA device index used as the active ``torch.cuda.device`` context
            when pinning host memory. Overrides any device index parsed from ``pin_memory_device``.
    """

    def __init__(
        self,
        ring_size: int,
        spec: Any | None = None,
        *,
        pin_memory: bool = True,
        pin_memory_device: str = "",
        cuda_device: int | None = None,
    ) -> None:
        if ring_size < 1:
            raise ValueError(f"`ring_size` must be >= 1, got {ring_size!r}.")
        self.ring_size = int(ring_size)
        self._use_pin = bool(pin_memory and torch.cuda.is_available())
        self._pin_memory_device = str(pin_memory_device or "")
        self._cuda_device_index: int | None = _resolve_cuda_device_index(cuda_device, self._pin_memory_device)
        self._spec: Any | None = spec
        self._init_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._not_empty = threading.Condition(self._state_lock)
        self._slots: list[Any] = []
        self._events: list[Any] = [None] * self.ring_size
        self._in_use: list[bool] = [False] * self.ring_size
        self._free: deque[int] = deque()
        self._alias_replacements = 0
        self._generation = 0
        self._initialized = False

        if spec is not None:
            self._allocate_all_locked(spec)

    def _allocate_all_locked(self, spec: Any) -> None:
        slots = [
            _alloc_from_spec(
                spec,
                pin_memory=self._use_pin,
                pin_memory_device=self._pin_memory_device,
                cuda_device=self._cuda_device_index,
            )
            for _ in range(self.ring_size)
        ]
        with self._state_lock:
            self._spec = spec
            self._slots = slots
            self._free.clear()
            for i in range(self.ring_size):
                self._events[i] = None
                self._in_use[i] = False
                self._free.append(i)
            self._initialized = True
            self._not_empty.notify_all()

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def is_pinned(self) -> bool:
        return self._use_pin

    @property
    def spec(self) -> Any | None:
        return self._spec

    @property
    def alias_replacements(self) -> int:
        """Number of times a CPU-only slot was replaced because user code retained a reference."""
        with self._state_lock:
            return self._alias_replacements

    @property
    def slots(self) -> list[Any]:
        return self._slots

    def ensure_initialized_from_item(self, item: Any, batch_size: int) -> bool:
        """Lazily allocate ring slots from a single sample item's shape/dtype schema."""
        if self._initialized:
            return True
        with self._init_lock:
            if self._initialized:
                return True
            spec = infer_spec_from_item(item, batch_size)
            if spec is None:
                return False
            self._allocate_all_locked(spec)
            return True

    def ensure_initialized_from_batch(self, batch: Any, batch_size: int) -> bool:
        """Lazily allocate ring slots from a collated batch's shape/dtype schema."""
        if self._initialized:
            return True
        with self._init_lock:
            if self._initialized:
                return True
            spec = infer_spec_from_batch(batch, batch_size)
            if spec is None:
                return False
            self._allocate_all_locked(spec)
            return True

    def acquire_for_write(
        self,
        timeout: float | None = None,
        *,
        check_aliases: bool = False,
    ) -> tuple[int, Any]:
        """Acquire a free ring slot and wait for any pending H2D DMA event before returning it."""
        slot_idx, _gen, slot = self.acquire_for_write_with_generation(timeout=timeout, check_aliases=check_aliases)
        return slot_idx, slot

    def acquire_for_write_with_generation(
        self,
        timeout: float | None = None,
        *,
        check_aliases: bool = False,
    ) -> tuple[int, int, Any]:
        """Acquire a free ring slot and return ``(slot_idx, generation, slot)``.

        If the ring generation advances (via :meth:`reset_for_new_epoch`) while waiting on DMA
        synchronization or alias checks, allocates an orphan slot outside ``_state_lock`` and
        returns ``(-1, -1, orphan_slot)`` so callers never overwrite or release a slot belonging
        to the new generation.
        """
        if not self._initialized:
            raise RuntimeError("PinnedBatchRing has not been initialized with a tensor spec yet.")
        # Single lock acquisition for pop + state transition (eliminates queue.Queue double-locking).
        with self._state_lock:
            if not self._free:
                if timeout is None:
                    while not self._free:
                        self._not_empty.wait()
                else:
                    if timeout < 0:
                        raise ValueError("'timeout' must be a non-negative number")
                    deadline = time.monotonic() + timeout
                    while not self._free:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise queue.Empty
                        self._not_empty.wait(rem)
            slot_idx = self._free.popleft()
            gen = self._generation
            ev = self._events[slot_idx]
            self._events[slot_idx] = None
            self._in_use[slot_idx] = True
        ev_synced = ev is None
        try:
            if ev is not None:
                ev.synchronize()
                ev_synced = True
            orphan_candidate: Any = None
            if check_aliases:
                with self._state_lock:
                    stale = self._generation != gen
                if not stale and _has_external_tensor_ref(self._slots[slot_idx]):
                    new_slot = _alloc_from_spec(
                        self._spec,
                        pin_memory=self._use_pin,
                        pin_memory_device=self._pin_memory_device,
                        cuda_device=self._cuda_device_index,
                    )
                    with self._state_lock:
                        if self._generation == gen:
                            self._slots[slot_idx] = new_slot
                            self._alias_replacements += 1
                        else:
                            orphan_candidate = new_slot
            with self._state_lock:
                if self._generation == gen:
                    return slot_idx, gen, self._slots[slot_idx]
                spec = self._spec
            if orphan_candidate is not None:
                return -1, -1, orphan_candidate
            orphan_slot = _alloc_from_spec(
                spec,
                pin_memory=self._use_pin,
                pin_memory_device=self._pin_memory_device,
                cuda_device=self._cuda_device_index,
            )
            return -1, -1, orphan_slot
        except BaseException:
            fresh_slot = None
            if not ev_synced and ev is not None and self._spec is not None:
                fresh_slot = _alloc_from_spec(
                    self._spec,
                    pin_memory=self._use_pin,
                    pin_memory_device=self._pin_memory_device,
                    cuda_device=self._cuda_device_index,
                )
            with self._state_lock:
                if self._generation == gen and self._in_use[slot_idx]:
                    if fresh_slot is not None:
                        self._slots[slot_idx] = fresh_slot
                    self._in_use[slot_idx] = False
                    self._free.append(slot_idx)
                    self._not_empty.notify()
            raise

    def release(self, slot_idx: int, h2d_done_event: Any | None = None) -> None:
        """Release ``slot_idx`` back to the ring (``slot_idx < 0`` is a clean no-op)."""
        if slot_idx < 0:
            return
        with self._state_lock:
            if not self._in_use[slot_idx]:
                return
            self._in_use[slot_idx] = False
            self._events[slot_idx] = h2d_done_event
            self._free.append(slot_idx)
            self._not_empty.notify()

    def release_for_generation(self, slot_idx: int, generation: int, h2d_done_event: Any | None = None) -> None:
        """Release ``slot_idx`` only if the ring is still on ``generation`` (``slot_idx < 0`` is a no-op)."""
        if slot_idx < 0:
            return
        with self._state_lock:
            self._release_for_generation_locked(slot_idx, h2d_done_event, generation)

    def _release_for_generation_locked(self, slot_idx: int, h2d_done_event: Any | None, generation: int) -> None:
        if slot_idx < 0 or self._generation != generation or not self._in_use[slot_idx]:
            return
        self._in_use[slot_idx] = False
        self._events[slot_idx] = h2d_done_event
        self._free.append(slot_idx)
        self._not_empty.notify()

    def reset_for_new_epoch(self) -> None:
        """Reclaim all ring slots for a new epoch, replacing any slots still held by abandoned consumers."""
        with self._init_lock:
            replacements: dict[int, Any] = {}
            while True:
                with self._state_lock:
                    if not self._initialized:
                        return
                    spec = self._spec
                    missing = (
                        [
                            idx
                            for idx in range(self.ring_size)
                            if (self._in_use[idx] or self._events[idx] is not None) and idx not in replacements
                        ]
                        if spec is not None
                        else []
                    )
                    if not missing:
                        self._generation += 1
                        self._free.clear()
                        for idx in range(self.ring_size):
                            if idx in replacements:
                                self._slots[idx] = replacements[idx]
                            self._events[idx] = None
                            self._in_use[idx] = False
                            self._free.append(idx)
                        self._not_empty.notify_all()
                        return
                # Allocate replacement pinned buffers outside _state_lock so concurrent
                # readers/releasers are never blocked on cudaHostAlloc / pin_memory.
                for idx in missing:
                    replacements[idx] = _alloc_from_spec(
                        spec,
                        pin_memory=self._use_pin,
                        pin_memory_device=self._pin_memory_device,
                        cuda_device=self._cuda_device_index,
                    )

    def make_release_callback(
        self,
        slot_idx: int,
        on_released: Callable[[], None] | None = None,
        *,
        generation: int | None = None,
    ) -> Callable[[Any | None], None]:
        """Return a one-shot callback that releases ``slot_idx`` and invokes ``on_released``.

        When ``slot_idx < 0`` (e.g. an orphan slot returned after a generation advance),
        the callback treats slot release as a no-op while still firing ``on_released`` once.
        """
        if generation is None:
            with self._state_lock:
                generation = self._generation
        return _SlotReleaseHandle(self, slot_idx, generation, on_released)
