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
import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch


def _to_device(obj: Any, device: torch.device, *, non_blocking: bool) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: _to_device(v, device, non_blocking=non_blocking) for k, v in obj.items()}
    if isinstance(obj, tuple):
        vals = (_to_device(v, device, non_blocking=non_blocking) for v in obj)
        if hasattr(obj, "_fields"):
            return type(obj)(*vals)
        return tuple(vals)
    if isinstance(obj, list):
        return [_to_device(v, device, non_blocking=non_blocking) for v in obj]
    return obj


def _record_stream(obj: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, dict):
        for v in obj.values():
            _record_stream(v, stream)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            _record_stream(v, stream)


def _release_ring_item(item: Any, h2d_done_event: Any | None) -> None:
    if len(item) == 3:
        slot_idx, _batch, target = item
        if callable(target):
            target(h2d_done_event)
        elif target is not None:
            target.release(slot_idx, h2d_done_event)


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
    """

    def __init__(
        self,
        loader: Any,
        device: str | torch.device = "cuda",
        *,
        prefetch_depth: int = 2,
        ring_aware: bool = False,
        non_blocking: bool = True,
    ) -> None:
        if prefetch_depth < 1:
            raise ValueError(f"`prefetch_depth` must be >= 1, got {prefetch_depth!r}.")
        self.loader = loader
        self.device = torch.device(device)
        self.prefetch_depth = int(prefetch_depth)
        self.ring_aware = bool(ring_aware)
        self.non_blocking = bool(non_blocking)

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

    def _iter_non_cuda(self) -> Iterator[Any]:
        raw_iter = iter(self.loader)
        try:
            for item in raw_iter:
                if self.ring_aware:
                    host_batch = item[1]
                    try:
                        out = _to_device(host_batch, self.device, non_blocking=False)
                        yield out
                    finally:
                        _release_ring_item(item, None)
                else:
                    yield _to_device(item, self.device, non_blocking=False)
        finally:
            close_fn = getattr(raw_iter, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def __iter__(self) -> Iterator[Any]:
        if self._h2d_stream is None:
            yield from self._iter_non_cuda()
            return

        h2d_stream = self._h2d_stream
        device = self.device
        non_blocking = self.non_blocking
        ring_aware = self.ring_aware

        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_depth)
        stop_ev = threading.Event()
        sentinel = object()
        exc_box: list[BaseException] = []

        def _put_or_stop(payload: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    q.put(payload, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _h2d_worker() -> None:
            torch.cuda.set_device(device)
            raw_iter: Any = None
            try:
                raw_iter = iter(self.loader)
                for item in raw_iter:
                    if stop_ev.is_set():
                        if ring_aware:
                            _release_ring_item(item, None)
                        break

                    host_batch = item[1] if ring_aware else item
                    release_cb: Callable[[Any | None], None] | None = None
                    if ring_aware:
                        release_cb = lambda ev, _it=item: _release_ring_item(_it, ev)

                    try:
                        with torch.cuda.stream(h2d_stream):
                            gpu_batch = _to_device(host_batch, device, non_blocking=non_blocking)
                            h2d_done = torch.cuda.Event()
                            h2d_done.record(h2d_stream)
                    except BaseException:
                        if release_cb is not None:
                            release_cb(None)
                        raise

                    if release_cb is not None:
                        release_cb(h2d_done)

                    if not _put_or_stop((gpu_batch, h2d_done)):
                        break
            except BaseException as exc:
                exc_box.append(exc)
            finally:
                if raw_iter is not None:
                    close_fn = getattr(raw_iter, "close", None)
                    if callable(close_fn):
                        with contextlib.suppress(Exception):
                            close_fn()
                while True:
                    try:
                        q.put(sentinel, timeout=0.05)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            with contextlib.suppress(queue.Empty):
                                q.get_nowait()

        worker = threading.Thread(target=_h2d_worker, name="litdata-h2d-prefetch", daemon=True)
        worker.start()

        try:
            while True:
                item = q.get()
                if item is sentinel:
                    if exc_box:
                        raise exc_box[0]
                    break
                gpu_batch, h2d_done = item
                cur_stream = torch.cuda.current_stream(device)
                cur_stream.wait_event(h2d_done)
                _record_stream(gpu_batch, cur_stream)
                yield gpu_batch
        finally:
            stop_ev.set()
            join_deadline = time.monotonic() + 5.0
            while worker.is_alive() and time.monotonic() < join_deadline:
                with contextlib.suppress(queue.Empty):
                    q.get_nowait()
                worker.join(timeout=0.05)
