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
from collections.abc import Callable
from typing import Any

import numpy as np
import torch


def _is_tensor_spec(obj: Any) -> bool:
    return (
        isinstance(obj, tuple)
        and len(obj) == 2
        and isinstance(obj[0], tuple)
        and all(isinstance(d, int) and d >= 0 for d in obj[0])
        and isinstance(obj[1], torch.dtype)
    )


def _alloc_from_spec(spec: Any, *, pin_memory: bool, pin_memory_device: str) -> Any:
    if _is_tensor_spec(spec):
        shape, dtype = spec
        if pin_memory:
            kwargs: dict[str, Any] = {"dtype": dtype, "pin_memory": True}
            if pin_memory_device:
                kwargs["device"] = "cpu"
            return torch.empty(shape, **kwargs)
        return torch.empty(shape, dtype=dtype)
    if isinstance(spec, dict):
        return {
            k: _alloc_from_spec(v, pin_memory=pin_memory, pin_memory_device=pin_memory_device) for k, v in spec.items()
        }
    if isinstance(spec, tuple):
        vals = (_alloc_from_spec(v, pin_memory=pin_memory, pin_memory_device=pin_memory_device) for v in spec)
        if hasattr(spec, "_fields"):
            return type(spec)(*vals)
        return tuple(vals)
    if isinstance(spec, list):
        return [_alloc_from_spec(v, pin_memory=pin_memory, pin_memory_device=pin_memory_device) for v in spec]
    raise TypeError(f"Unsupported PinnedBatchRing spec node: {type(spec)!r}")


def infer_spec_from_batch(batch: Any, batch_size: int) -> Any | None:
    """Infer a ``PinnedBatchRing`` tensor spec from a collated sample batch, or ``None`` if unsupported."""
    if isinstance(batch, torch.Tensor):
        if batch.device.type != "cpu" or batch.ndim == 0:
            return None
        return ((batch_size, *batch.shape[1:]), batch.dtype)
    if isinstance(batch, dict):
        if not batch:
            return None
        out: dict[Any, Any] = {}
        for k, v in batch.items():
            sub = infer_spec_from_batch(v, batch_size)
            if sub is None:
                return None
            out[k] = sub
        return out
    if isinstance(batch, tuple):
        if not batch:
            return None
        subs = [infer_spec_from_batch(v, batch_size) for v in batch]
        if any(s is None for s in subs):
            return None
        if hasattr(batch, "_fields"):
            cls: Any = type(batch)
            return cls(*subs)
        return tuple(subs)
    if isinstance(batch, list):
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
        if item.device.type != "cpu":
            return None
        return ((batch_size, *item.shape), item.dtype)
    if isinstance(item, np.ndarray):
        try:
            t = torch.from_numpy(item)
        except TypeError:
            return None
        return ((batch_size, *t.shape), t.dtype)
    if isinstance(item, bool):
        return ((batch_size,), torch.bool)
    if isinstance(item, (int, np.integer)):
        return ((batch_size,), torch.int64)
    if isinstance(item, (float, np.floating)):
        return ((batch_size,), torch.float64)
    if isinstance(item, dict):
        if not item:
            return None
        out: dict[Any, Any] = {}
        for k, v in item.items():
            sub = infer_spec_from_item(v, batch_size)
            if sub is None:
                return None
            out[k] = sub
        return out
    if isinstance(item, tuple):
        if not item:
            return None
        subs = [infer_spec_from_item(v, batch_size) for v in item]
        if any(s is None for s in subs):
            return None
        if hasattr(item, "_fields"):
            cls: Any = type(item)
            return cls(*subs)
        return tuple(subs)
    if isinstance(item, list):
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
    if isinstance(slot, dict):
        return {k: slice_slot_range(v, start, end) for k, v in slot.items()}
    if isinstance(slot, tuple):
        sliced = (slice_slot_range(v, start, end) for v in slot)
        if hasattr(slot, "_fields"):
            return type(slot)(*sliced)
        return tuple(sliced)
    if isinstance(slot, list):
        return [slice_slot_range(v, start, end) for v in slot]
    return slot


def copy_batch_into_slot(slot: Any, batch: Any) -> tuple[Any, bool]:
    """Copy a collated CPU batch into ``slot`` in-place, returning ``(slot_view, True)`` or ``(None, False)``."""
    if isinstance(slot, torch.Tensor):
        if not isinstance(batch, torch.Tensor) or batch.device.type != "cpu":
            return None, False
        if batch.ndim != slot.ndim or batch.dtype != slot.dtype or batch.shape[1:] != slot.shape[1:]:
            return None, False
        n = batch.shape[0]
        if n > slot.shape[0]:
            return None, False
        dst = slot if n == slot.shape[0] else slot[:n]
        dst.copy_(batch)
        return dst, True
    if isinstance(slot, dict):
        if not isinstance(batch, dict) or len(batch) != len(slot):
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
    if isinstance(slot, (tuple, list)):
        if not isinstance(batch, (tuple, list)) or len(batch) != len(slot):
            return None, False
        vals = []
        for s_val, b_val in zip(slot, batch):
            v, ok = copy_batch_into_slot(s_val, b_val)
            if not ok:
                return None, False
            vals.append(v)
        if isinstance(slot, tuple):
            return (type(slot)(*vals) if hasattr(slot, "_fields") else tuple(vals)), True
        return vals, True
    return None, False


def copy_items_into_slot(slot: Any, items: list[Any]) -> tuple[Any, bool]:
    """Collate a list of uncollated CPU items directly into ``slot`` with zero intermediate batch allocation."""
    n = len(items)
    if n == 0:
        return None, False

    if isinstance(slot, torch.Tensor):
        if n > slot.shape[0]:
            return None, False
        dst = slot if n == slot.shape[0] else slot[:n]
        first = items[0]
        if isinstance(first, torch.Tensor):
            expected_shape = slot.shape[1:]
            expected_dtype = slot.dtype
            for item in items:
                if (
                    not isinstance(item, torch.Tensor)
                    or item.device.type != "cpu"
                    or item.dtype != expected_dtype
                    or item.shape != expected_shape
                ):
                    return None, False
            torch.stack(items, out=dst)
            return dst, True
        if isinstance(first, np.ndarray):
            expected_shape = slot.shape[1:]
            expected_dtype = slot.dtype
            tensors = []
            for item in items:
                if not isinstance(item, np.ndarray):
                    return None, False
                try:
                    t = torch.from_numpy(item)
                except TypeError:
                    return None, False
                if t.dtype != expected_dtype or t.shape != expected_shape:
                    return None, False
                tensors.append(t)
            torch.stack(tensors, out=dst)
            return dst, True
        if isinstance(first, (bool, int, float, np.integer, np.floating)):
            if slot.ndim != 1:
                return None, False
            try:
                dst.copy_(torch.as_tensor(items, dtype=slot.dtype))
            except (TypeError, ValueError, RuntimeError):
                return None, False
            return dst, True
        return None, False

    if isinstance(slot, dict):
        if not all(isinstance(it, dict) and len(it) == len(slot) for it in items):
            return None, False
        out: dict[Any, Any] = {}
        for k, s_val in slot.items():
            try:
                col = [it[k] for it in items]
            except KeyError:
                return None, False
            v, ok = copy_items_into_slot(s_val, col)
            if not ok:
                return None, False
            out[k] = v
        return out, True

    if isinstance(slot, (tuple, list)):
        if not all(isinstance(it, (tuple, list)) and len(it) == len(slot) for it in items):
            return None, False
        vals = []
        for idx, s_val in enumerate(slot):
            v, ok = copy_items_into_slot(s_val, [it[idx] for it in items])
            if not ok:
                return None, False
            vals.append(v)
        if isinstance(slot, tuple):
            return (type(slot)(*vals) if hasattr(slot, "_fields") else tuple(vals)), True
        return vals, True

    return None, False


_HAS_STORAGE_USE_COUNT = hasattr(torch._C, "_storage_Use_Count")


def _storage_use_count(tensor: torch.Tensor) -> int:
    return int(torch._C._storage_Use_Count(tensor.untyped_storage()._cdata))


def _calibrate_solo_refcounts() -> tuple[int, int]:
    # Calibrate against the exact call-frame reference count of the running Python
    # interpreter (Python 3.14+ / PEP 703 omits temporary borrowed-argument refs
    # that Python <=3.13 counted in sys.getrefcount).
    def _probe(obj: Any) -> int:
        return sys.getrefcount(obj)

    holder = [object()]
    solo_py_rc = _probe(holder[0])
    solo_storage_uc = _storage_use_count(torch.empty(1)) if _HAS_STORAGE_USE_COUNT else 0
    return solo_py_rc, solo_storage_uc


_SOLO_PY_REFCOUNT, _SOLO_STORAGE_USE_COUNT = _calibrate_solo_refcounts()


def _has_external_tensor_ref(slot: Any) -> bool:
    """Return True if any tensor inside ``slot`` (or a view/numpy alias of it) is still referenced externally."""
    if isinstance(slot, torch.Tensor):
        if sys.getrefcount(slot) > _SOLO_PY_REFCOUNT:
            return True
        return bool(_HAS_STORAGE_USE_COUNT and _storage_use_count(slot) > _SOLO_STORAGE_USE_COUNT)
    if isinstance(slot, dict):
        if sys.getrefcount(slot) > _SOLO_PY_REFCOUNT:
            return True
        return any(_has_external_tensor_ref(slot[k]) for k in slot)
    if isinstance(slot, (tuple, list)):
        if sys.getrefcount(slot) > _SOLO_PY_REFCOUNT:
            return True
        return any(_has_external_tensor_ref(slot[i]) for i in range(len(slot)))
    return False


class PinnedBatchRing:
    """Ring of ``ring_size`` preallocated pinned host batch buffers with CUDA-event-safe recycling.

    Eliminates per-batch ``cudaHostAlloc`` / ``pin_memory()`` overhead and CPU heap churn by
    reusing a fixed ring of pinned host buffers across batches:

    - **With async H2D prefetch (:class:`AsyncCUDAPrefetcher`):** Each released slot carries the
      ``torch.cuda.Event`` recorded on the H2D copy stream. ``acquire_for_write()`` waits ONLY
      for ``h2d_done.synchronize()`` (DMA read completion), never for GPU training compute.
    - **Without GPU prefetch (CPU-only mode):** When ``check_aliases=True`` is passed to
      ``acquire_for_write()``, the ring verifies that no consumer retained a reference to the
      previously yielded host tensors (via ``sys.getrefcount``) before overwriting a slot,
      transparently replacing the slot if an external reference escaped.

    Args:
        ring_size: Number of preallocated batch slots in the ring (must be >= 1).
        spec: Optional batch schema — either ``(shape, dtype)`` or a nested PyTree (``dict``,
            ``tuple``, ``list``) of ``(shape, dtype)`` leaves. When omitted, the ring allocates
            slots lazily on the first :meth:`ensure_initialized_from_item` or
            :meth:`ensure_initialized_from_batch` call.
        pin_memory: Pin host memory when CUDA is available (default ``True``). Falls back
            transparently to regular contiguous CPU tensors on CPU-only / macOS machines.
        pin_memory_device: Optional device string forwarded when pinning memory.
    """

    def __init__(
        self,
        ring_size: int,
        spec: Any | None = None,
        *,
        pin_memory: bool = True,
        pin_memory_device: str = "",
    ) -> None:
        if ring_size < 1:
            raise ValueError(f"`ring_size` must be >= 1, got {ring_size!r}.")
        self.ring_size = int(ring_size)
        self._use_pin = bool(pin_memory and torch.cuda.is_available())
        self._pin_memory_device = str(pin_memory_device or "")
        self._spec: Any | None = spec
        self._init_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._slots: list[Any] = []
        self._events: list[Any] = [None] * self.ring_size
        self._in_use: list[bool] = [False] * self.ring_size
        self._free: queue.Queue[int] = queue.Queue(maxsize=self.ring_size)
        self._alias_replacements = 0
        self._initialized = False

        if spec is not None:
            self._allocate_all_locked(spec)

    def _allocate_all_locked(self, spec: Any) -> None:
        self._spec = spec
        self._slots = [
            _alloc_from_spec(spec, pin_memory=self._use_pin, pin_memory_device=self._pin_memory_device)
            for _ in range(self.ring_size)
        ]
        for i in range(self.ring_size):
            self._events[i] = None
            self._in_use[i] = False
            self._free.put(i)
        self._initialized = True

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
        if not self._initialized:
            raise RuntimeError("PinnedBatchRing has not been initialized with a tensor spec yet.")
        slot_idx = self._free.get(timeout=timeout)
        with self._state_lock:
            ev = self._events[slot_idx]
            self._events[slot_idx] = None
            self._in_use[slot_idx] = True
        if ev is not None:
            ev.synchronize()
        if check_aliases and _has_external_tensor_ref(self._slots[slot_idx]):
            self._slots[slot_idx] = _alloc_from_spec(
                self._spec, pin_memory=self._use_pin, pin_memory_device=self._pin_memory_device
            )
            self._alias_replacements += 1
        return slot_idx, self._slots[slot_idx]

    def release(self, slot_idx: int, h2d_done_event: Any | None = None) -> None:
        """Release ``slot_idx`` back to the ring, optionally gated on an H2D completion ``torch.cuda.Event``."""
        with self._state_lock:
            if not self._in_use[slot_idx]:
                return
            self._in_use[slot_idx] = False
            self._events[slot_idx] = h2d_done_event
        self._free.put(slot_idx)

    def make_release_callback(
        self, slot_idx: int, on_released: Callable[[], None] | None = None
    ) -> Callable[[Any | None], None]:
        """Return a one-shot callback that releases ``slot_idx`` and invokes ``on_released``."""
        released = False
        lock = threading.Lock()

        def _cb(h2d_done_event: Any | None = None) -> None:
            nonlocal released
            with lock:
                if released:
                    return
                released = True
            self.release(slot_idx, h2d_done_event)
            if on_released is not None:
                on_released()

        return _cb
