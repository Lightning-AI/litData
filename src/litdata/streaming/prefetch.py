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
"""Dedicated CUDA-stream double-buffered H2D prefetcher with record_stream() safety."""

from __future__ import annotations

import contextlib
import dataclasses
import queue
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch
import torch.utils._pytree as _torch_pytree

_SPARSE_ROW_LAYOUTS: tuple[Any, ...] = tuple(
    layout for name in ("sparse_csr", "sparse_bsr") if (layout := getattr(torch, name, None)) is not None
)
_SPARSE_COL_LAYOUTS: tuple[Any, ...] = tuple(
    layout for name in ("sparse_csc", "sparse_bsc") if (layout := getattr(torch, name, None)) is not None
)


def _same_device(src: torch.device, dst: torch.device) -> bool:
    if src == dst:
        return True
    if src.type != dst.type:
        return False
    if dst.index is None:
        if src.type == "cuda":
            return src.index == torch.cuda.current_device()
        return True
    return False


def _wait_stream_once(
    target_stream: torch.cuda.Stream,
    source_stream: torch.cuda.Stream | None,
    waited_streams: set[int] | None,
) -> None:
    if source_stream is None or source_stream == target_stream:
        return
    key = int(getattr(source_stream, "cuda_stream", id(source_stream)))
    if waited_streams is not None:
        if key in waited_streams:
            return
        waited_streams.add(key)
    target_stream.wait_stream(source_stream)


def _to_device(
    obj: Any,
    device: torch.device,
    *,
    non_blocking: bool,
    src_stream: torch.cuda.Stream | None = None,
    caller_stream: torch.cuda.Stream | None = None,
    target_stream: torch.cuda.Stream | None = None,
    _waited_streams: set[int] | None = None,
) -> Any:
    if isinstance(obj, torch.Tensor):
        if _same_device(obj.device, device):
            if obj.is_cuda and target_stream is not None:
                _wait_stream_once(target_stream, src_stream, _waited_streams)
                _wait_stream_once(target_stream, caller_stream, _waited_streams)
            return obj
        if obj.is_cuda and target_stream is not None:
            _wait_stream_once(target_stream, torch.cuda.current_stream(obj.device), _waited_streams)
        return obj.to(device, non_blocking=non_blocking)

    typ = type(obj)
    if typ is dict:
        return {
            k: _to_device(
                v,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for k, v in obj.items()
        }
    if typ is list:
        return [
            _to_device(
                v,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for v in obj
        ]
    if typ is tuple:
        return tuple(
            _to_device(
                v,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for v in obj
        )

    node_def = _torch_pytree.SUPPORTED_NODES.get(typ)
    if node_def is not None:
        children, ctx = node_def.flatten_fn(obj)
        mapped_children = [
            _to_device(
                c,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for c in children
        ]
        return node_def.unflatten_fn(mapped_children, ctx)

    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return typ(
            *(
                _to_device(
                    v,
                    device,
                    non_blocking=non_blocking,
                    src_stream=src_stream,
                    caller_stream=caller_stream,
                    target_stream=target_stream,
                    _waited_streams=_waited_streams,
                )
                for v in obj
            )
        )

    if isinstance(obj, Mapping):
        mapped = {
            k: _to_device(
                v,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for k, v in obj.items()
        }
        try:
            return typ(mapped)
        except TypeError:
            try:
                return typ(**mapped)
            except TypeError:
                return mapped

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = dataclasses.fields(obj)
        init_kwargs = {
            f.name: _to_device(
                getattr(obj, f.name),
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for f in fields
            if f.init and hasattr(obj, f.name)
        }
        try:
            res = dataclasses.replace(obj, **init_kwargs)
        except TypeError:
            try:
                res = typ(**init_kwargs)
            except TypeError:
                return obj
        for f in fields:
            if not f.init and hasattr(obj, f.name):
                old_val = getattr(obj, f.name)
                if not hasattr(res, f.name) or getattr(res, f.name) is old_val:
                    new_val = _to_device(
                        old_val,
                        device,
                        non_blocking=non_blocking,
                        src_stream=src_stream,
                        caller_stream=caller_stream,
                        target_stream=target_stream,
                        _waited_streams=_waited_streams,
                    )
                    if new_val is not old_val:
                        with contextlib.suppress(AttributeError, TypeError):
                            object.__setattr__(res, f.name, new_val)
        return res

    if isinstance(obj, tuple):
        vals = tuple(
            _to_device(
                v,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for v in obj
        )
        try:
            return typ(vals)
        except TypeError:
            return vals

    if isinstance(obj, list):
        list_vals = [
            _to_device(
                v,
                device,
                non_blocking=non_blocking,
                src_stream=src_stream,
                caller_stream=caller_stream,
                target_stream=target_stream,
                _waited_streams=_waited_streams,
            )
            for v in obj
        ]
        try:
            return typ(list_vals)
        except TypeError:
            return list_vals

    return obj


def _record_tensor_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    if not tensor.is_cuda or tensor.device != stream.device:
        return
    if tensor.is_sparse:
        for comp in (tensor._indices(), tensor._values()):
            if comp.is_cuda and comp.device == stream.device:
                comp.record_stream(stream)
        return
    layout = tensor.layout
    if layout in _SPARSE_ROW_LAYOUTS:
        for comp in (tensor.crow_indices(), tensor.col_indices(), tensor.values()):
            if comp.is_cuda and comp.device == stream.device:
                comp.record_stream(stream)
        return
    if layout in _SPARSE_COL_LAYOUTS:
        for comp in (tensor.ccol_indices(), tensor.row_indices(), tensor.values()):
            if comp.is_cuda and comp.device == stream.device:
                comp.record_stream(stream)
        return
    if tensor.is_nested:
        recorded = False
        for attr in ("values", "_values"):
            raw = getattr(tensor, attr, None)
            if raw is None:
                continue
            try:
                comp = raw() if callable(raw) else raw
            except (NotImplementedError, RuntimeError):
                continue
            if isinstance(comp, torch.Tensor) and comp.is_cuda and comp.device == stream.device:
                with contextlib.suppress(NotImplementedError, RuntimeError):
                    comp.record_stream(stream)
                    recorded = True
                    break
        for attr in ("offsets", "_offsets"):
            raw = getattr(tensor, attr, None)
            if raw is None:
                continue
            try:
                comp = raw() if callable(raw) else raw
            except (NotImplementedError, RuntimeError):
                continue
            if isinstance(comp, torch.Tensor) and comp.is_cuda and comp.device == stream.device:
                with contextlib.suppress(NotImplementedError, RuntimeError):
                    comp.record_stream(stream)
                break
        if not recorded:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                tensor.record_stream(stream)
        return
    tensor.record_stream(stream)


def _record_stream(obj: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(obj, torch.Tensor):
        _record_tensor_stream(obj, stream)
        return

    typ = type(obj)
    if typ is dict:
        for v in obj.values():
            _record_stream(v, stream)
        return
    if typ is list or typ is tuple:
        for v in obj:
            _record_stream(v, stream)
        return

    node_def = _torch_pytree.SUPPORTED_NODES.get(typ)
    if node_def is not None:
        children, _ = node_def.flatten_fn(obj)
        for c in children:
            _record_stream(c, stream)
        return

    if isinstance(obj, Mapping):
        for v in obj.values():
            _record_stream(v, stream)
        return

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if hasattr(obj, f.name):
                _record_stream(getattr(obj, f.name), stream)
        return

    if isinstance(obj, (tuple, list)):
        for v in obj:
            _record_stream(v, stream)


def _make_ring_release(item: Any) -> Callable[[Any | None], None] | None:
    if len(item) == 3:
        slot_idx, _batch, target = item
        if callable(target):
            return target
        if target is not None:

            def _release(ev: Any | None = None) -> None:
                target.release(slot_idx, ev)

            return _release
    return None


def _release_ring_item(item: Any, h2d_done_event: Any | None) -> None:
    if len(item) == 3:
        slot_idx, _batch, target = item
        if callable(target):
            target(h2d_done_event)
        elif target is not None:
            target.release(slot_idx, h2d_done_event)


class _AsyncCUDAPrefetcherIter(Iterator[Any]):
    """Iterator returned by :class:`AsyncCUDAPrefetcher` for CUDA devices."""

    def __init__(
        self,
        loader: Any,
        device: torch.device,
        h2d_stream: torch.cuda.Stream,
        *,
        prefetch_depth: int,
        ring_aware: bool,
        non_blocking: bool,
        cancel_fn: Callable[[], None] | None,
    ) -> None:
        self._device = device
        self._cancel_fn = cancel_fn
        self._q: queue.Queue[Any] = queue.Queue(maxsize=prefetch_depth)
        self._stop_ev = threading.Event()
        self._sentinel = object()
        self._exc_box: list[BaseException] = []
        self._closed = False
        self._exhausted = False
        caller_stream = torch.cuda.current_stream(device)

        def _put_or_stop(payload: Any) -> bool:
            while not self._stop_ev.is_set():
                try:
                    self._q.put(payload, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _h2d_worker() -> None:
            torch.cuda.set_device(device)
            raw_iter: Any = None
            try:
                raw_iter = iter(loader)
                for item in raw_iter:
                    if self._stop_ev.is_set():
                        if ring_aware:
                            cb = _make_ring_release(item)
                            item = None
                            if cb is not None:
                                cb(None)
                        else:
                            item = None
                        break

                    release_cb: Callable[[Any | None], None] | None = None
                    if ring_aware:
                        host_batch = item[1]
                        release_cb = _make_ring_release(item)
                    else:
                        host_batch = item
                    item = None

                    src_stream = torch.cuda.current_stream(device)
                    waited_streams: set[int] = set()
                    try:
                        with torch.cuda.stream(h2d_stream):
                            gpu_batch = _to_device(
                                host_batch,
                                device,
                                non_blocking=non_blocking,
                                src_stream=src_stream,
                                caller_stream=caller_stream,
                                target_stream=h2d_stream,
                                _waited_streams=waited_streams,
                            )
                            h2d_done = torch.cuda.Event()
                            h2d_done.record(h2d_stream)
                    except BaseException:
                        host_batch = None
                        if release_cb is not None:
                            err_ev: torch.cuda.Event | None = None
                            with contextlib.suppress(Exception):
                                err_ev = torch.cuda.Event()
                                err_ev.record(h2d_stream)
                            release_cb(err_ev)
                        raise

                    host_batch = None
                    if release_cb is not None:
                        release_cb(h2d_done)
                        release_cb = None

                    if not _put_or_stop((gpu_batch, h2d_done)):
                        gpu_batch = None
                        break
                    gpu_batch = None
            except BaseException as exc:
                self._exc_box.append(exc)
            finally:
                if raw_iter is not None:
                    close_fn = getattr(raw_iter, "close", None)
                    if callable(close_fn):
                        with contextlib.suppress(Exception):
                            close_fn()
                while True:
                    if self._stop_ev.is_set():
                        with contextlib.suppress(queue.Empty):
                            self._q.get_nowait()
                        try:
                            self._q.put_nowait(self._sentinel)
                            break
                        except queue.Full:
                            continue
                    try:
                        self._q.put(self._sentinel, timeout=0.05)
                        break
                    except queue.Full:
                        continue

        self._worker = threading.Thread(target=_h2d_worker, name="litdata-h2d-prefetch", daemon=True)
        self._worker.start()

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if self._closed or self._exhausted:
            raise StopIteration
        item = self._q.get()
        if item is self._sentinel:
            self._exhausted = True
            self._worker.join(timeout=5.0)
            self._closed = True
            if self._exc_box:
                raise self._exc_box[0]
            raise StopIteration
        gpu_batch, h2d_done = item
        cur_stream = torch.cuda.current_stream(self._device)
        cur_stream.wait_event(h2d_done)
        _record_stream(gpu_batch, cur_stream)
        return gpu_batch

    def close(self) -> None:
        """Stop prefetching, invoke ``cancel_fn`` if set, and join the H2D worker thread."""
        if self._closed:
            return
        self._closed = True
        self._stop_ev.set()
        if self._cancel_fn is not None:
            with contextlib.suppress(Exception):
                self._cancel_fn()
        join_deadline = time.monotonic() + 5.0
        while self._worker.is_alive() and time.monotonic() < join_deadline:
            with contextlib.suppress(queue.Empty):
                self._q.get_nowait()
            self._worker.join(timeout=0.05)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class AsyncCUDAPrefetcher:
    """Dedicated ``torch.cuda.Stream`` double-buffered host-to-device prefetcher.

    Overlaps pinned host-to-GPU DMA copies with GPU compute so the training loop never
    pays the synchronous ``.to(device)`` host stall:

    1. A lightweight background thread copies upcoming batches onto ``device`` on a
       dedicated ``torch.cuda.Stream`` via ``non_blocking=True`` and records an
       ``h2d_done = torch.cuda.Event()`` immediately after queuing the DMA transfer.
    2. When ``ring_aware=True`` (used automatically by ``StreamingDataLoader`` when both
       ``pinned_ring_size > 0`` and ``prefetch_device`` are set), the pinned host slot is
       released back to :class:`PinnedBatchRing` tagged with ``h2d_done`` right after DMA
       submission — producers never wait on GPU compute.
    3. Right before yielding each GPU batch to the consumer, the current CUDA stream waits
       on ``h2d_done`` and calls ``tensor.record_stream(cur_stream)`` on every CUDA tensor
       in the PyTree so PyTorch's caching allocator never recycles memory while compute
       kernels are still reading it.

    When ``device`` is non-CUDA (e.g. ``"cpu"`` or ``"mps"``), falls back cleanly to a
    synchronous recursive ``.to(device)`` pass without requiring CUDA.

    Args:
        loader: Any iterable yielding CPU batches (or ``(slot_idx, batch, ring_or_cb)``
            tuples when ``ring_aware=True``).
        device: Target PyTorch device (e.g. ``"cuda"``, ``"cuda:0"``, ``torch.device(...)``).
        prefetch_depth: Number of batches to prefetch onto the target device (default ``2``).
        ring_aware: Whether ``loader`` yields ``(slot_idx, batch, ring_or_release_cb)``
            tuples for zero-stall :class:`PinnedBatchRing` slot recycling.
        non_blocking: Pass ``non_blocking=True`` to ``Tensor.to(...)`` on CUDA (default ``True``).
        cancel_fn: Optional cooperative cancellation callback invoked inside ``close()``
            before joining the background H2D worker thread.
        defer_non_cuda_release: Defer CPU ring slot release by 1 step in non-CUDA mode
            (safe when ring size >= 2) to eliminate false-positive alias replacements.
    """

    def __init__(
        self,
        loader: Any,
        device: str | torch.device = "cuda",
        *,
        prefetch_depth: int = 2,
        ring_aware: bool = False,
        non_blocking: bool = True,
        cancel_fn: Callable[[], None] | None = None,
        defer_non_cuda_release: bool = False,
    ) -> None:
        if prefetch_depth < 1:
            raise ValueError(f"`prefetch_depth` must be >= 1, got {prefetch_depth!r}.")
        self.loader = loader
        self.device = torch.device(device)
        self.prefetch_depth = int(prefetch_depth)
        self.ring_aware = bool(ring_aware)
        self.non_blocking = bool(non_blocking)
        self._cancel_fn = cancel_fn
        self._defer_non_cuda_release = bool(defer_non_cuda_release)
        self._active_iter_ref: weakref.ReferenceType[Any] | None = None

        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"AsyncCUDAPrefetcher requested CUDA device {self.device!r}, but CUDA is not available."
                )
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            self._h2d_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
        else:
            self._h2d_stream = None

    def __len__(self) -> int:
        return len(self.loader)

    def close(self) -> None:
        """Close the currently active iterator, invoking ``cancel_fn`` before joining."""
        ref = self._active_iter_ref
        self._active_iter_ref = None
        active = ref() if ref is not None else None
        if active is not None:
            close_fn = getattr(active, "close", None)
            if callable(close_fn):
                close_fn()
        elif self._cancel_fn is not None:
            with contextlib.suppress(Exception):
                self._cancel_fn()

    def _iter_non_cuda(self) -> Iterator[Any]:
        raw_iter = iter(self.loader)
        prev_release: Callable[[Any | None], None] | None = None
        cur_release: Callable[[Any | None], None] | None = None
        item: Any = None
        host_batch: Any = None
        out: Any = None
        exhausted = False
        try:
            for item in raw_iter:
                if self.ring_aware:
                    host_batch = item[1]
                    target = item[2] if len(item) == 3 else None
                    cur_release = _make_ring_release(item)
                    can_defer = self.device.type == "cpu" and (
                        self._defer_non_cuda_release or getattr(target, "ring_size", 0) >= 2
                    )
                    target = None
                    item = None
                    try:
                        out = _to_device(host_batch, self.device, non_blocking=False)
                        host_batch = None
                        if self.device.type != "cpu" and cur_release is not None:
                            cur_release(None)
                            cur_release = None
                        yield out
                    finally:
                        out = None
                        host_batch = None
                        if can_defer:
                            if prev_release is not None:
                                prev_release(None)
                                prev_release = None
                            prev_release = cur_release
                            cur_release = None
                        elif cur_release is not None:
                            cur_release(None)
                            cur_release = None
                else:
                    out = _to_device(item, self.device, non_blocking=False)
                    item = None
                    yield out
                    out = None
            exhausted = True
        finally:
            item = None
            host_batch = None
            out = None
            if not exhausted and self._cancel_fn is not None:
                with contextlib.suppress(Exception):
                    self._cancel_fn()
            if cur_release is not None:
                cur_release(None)
                cur_release = None
            if prev_release is not None:
                prev_release(None)
                prev_release = None
            close_fn = getattr(raw_iter, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def __iter__(self) -> Iterator[Any]:
        if self._h2d_stream is None:
            gen = self._iter_non_cuda()
            with contextlib.suppress(TypeError):
                self._active_iter_ref = weakref.ref(gen)
            return gen

        it = _AsyncCUDAPrefetcherIter(
            self.loader,
            self.device,
            self._h2d_stream,
            prefetch_depth=self.prefetch_depth,
            ring_aware=self.ring_aware,
            non_blocking=self.non_blocking,
            cancel_fn=self._cancel_fn,
        )
        self._active_iter_ref = weakref.ref(it)
        return it
