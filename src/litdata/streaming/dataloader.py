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
import asyncio
import atexit
import concurrent.futures
import contextlib
import cProfile
import gc
import inspect
import logging
import multiprocessing
import os
import pstats
import queue
import sys
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from importlib import reload
from itertools import cycle
from typing import Any, Literal, cast

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
from torch.utils.data._utils.collate import default_collate
from torch.utils.data._utils.fetch import _BaseDatasetFetcher
from torch.utils.data.dataloader import (
    DataLoader,
    _BaseDataLoaderIter,
    _DatasetKind,
    _MultiProcessingDataLoaderIter,
    _SingleProcessDataLoaderIter,
)
from torch.utils.data.sampler import BatchSampler, Sampler

from litdata.constants import _DEFAULT_CHUNK_BYTES, _VIZ_TRACKER_AVAILABLE
from litdata.debugger import CAT_BATCH, CAT_EPOCH, emit_trace
from litdata.streaming import Cache
from litdata.streaming.collate import litdata_collate
from litdata.streaming.combined import _COMBINED_ELASTIC_FORMAT, CombinedStreamingDataset
from litdata.streaming.dataset import StreamingDataset, _replay_sampling, set_thread_worker_env
from litdata.streaming.elastic import _round_down_drop_first, sample_in_epoch_from_state, topology_changed
from litdata.streaming.parallel import ParallelStreamingDataset
from litdata.streaming.pinned_ring import PinnedBatchRing, copy_batch_into_slot, copy_items_into_slot, slice_slot
from litdata.streaming.posix_fast import posix_max_data_workers, raise_nofile_limit
from litdata.streaming.prefetch import AsyncCUDAPrefetcher
from litdata.streaming.sampler import CacheBatchSampler
from litdata.streaming.shm_coalesce import (
    DEFAULT_SHM_COALESCE_THRESHOLD_BYTES,
    cleanup_receiver_shm,
    maybe_coalesce_batch,
    register_receiver_worker_pids,
)
from litdata.streaming.timing import StreamingTimingStats
from litdata.utilities._pytree import tree_flatten, tree_map
from litdata.utilities.base import (
    __ELASTIC_ITER_KEY__,
    __ELASTIC_STATE_KEY__,
    __NUM_CYCLES_KEY__,
    __NUM_SAMPLES_YIELDED_KEY__,
    __SAMPLES_KEY__,
    _BaseStreamingDatasetWrapper,
)
from litdata.utilities.env import _DistributedEnv, _WorkerEnv

logger = logging.getLogger("litdata.streaming.dataloader")

_CPROFILE_MAIN_STEM = "cprofile_main"
_CPROFILE_WORKER_STEM = "cprofile_worker0"


def _cprofile_output_dir(profile_dir: str | None) -> str:
    path = os.path.abspath(profile_dir or os.getcwd())
    os.makedirs(path, exist_ok=True)
    return path


def _dump_cprofile(profiler: cProfile.Profile, stem: str) -> None:
    """Write ``{stem}.prof`` and a short ``{stem}.txt`` tottime/cumtime dump."""
    profiler.disable()
    prof_path = f"{stem}.prof"
    txt_path = f"{stem}.txt"
    profiler.dump_stats(prof_path)
    with open(txt_path, "w", encoding="utf-8") as handle:
        handle.write(
            "Prefer tottime (self time). cumtime mixes threads in the same process "
            "(worker 0 includes fetch + prefetch + collate) and over-counts waits.\n"
            "C extensions (JPEG decode, upsample, S3/obstore) appear on the Python caller.\n\n"
        )
        stats = pstats.Stats(profiler, stream=handle)
        stats.strip_dirs()
        handle.write("--- tottime ---\n")
        stats.sort_stats("tottime").print_stats(40)
        handle.write("\n--- cumtime ---\n")
        stats.sort_stats("cumtime").print_stats(40)
        handle.write("\n--- litdata ---\n")
        stats.sort_stats("tottime").print_stats("litdata", 40)
    print(f"[litdata] cProfile wrote {prof_path} and {txt_path}", flush=True)


class _LitDataProcessWorkerInit:
    """Picklable worker init wrapper that propagates ``LITDATA_DATALOADER_WORKERS`` into
    forked/spawned worker processes so Rust Tokio/Rayon pools & cloud semaphores auto-scale.
    """

    def __init__(self, num_workers: int, user_init_fn: Callable[[int], None] | None = None) -> None:
        self._num_workers = max(1, int(num_workers))
        self._user_init_fn = user_init_fn

    def __call__(self, worker_id: int) -> None:
        os.environ["LITDATA_DATALOADER_WORKERS"] = str(self._num_workers)
        if self._user_init_fn is not None:
            self._user_init_fn(worker_id)


def _equal_items(data_1: Any, data_2: Any) -> bool:
    data_1_flattened, _ = tree_flatten(data_1)
    data_2_flattened, _ = tree_flatten(data_2)

    if len(data_1_flattened) != len(data_2_flattened):
        return False

    return all(_equal_item(d1, d2) for d1, d2 in zip(data_1_flattened, data_2_flattened))


def _equal_item(d1: Any, d2: Any) -> bool:
    if not isinstance(d1, type(d2)):
        return False
    equality = d1 == d2
    if isinstance(equality, torch.Tensor):
        return bool(equality.all().item())
    return equality is True


class CacheDataset(Dataset):
    def __init__(
        self,
        dataset: Any,
        cache_dir: str,
        chunk_bytes: int | None,
        chunk_size: int | None,
        compression: str | None,
    ):
        """The `CacheDataset` is a dataset wrapper to provide a beginner experience with the Cache.

        Args:
            dataset: The dataset of the user
            cache_dir: The folder where the chunks are written to.
            chunk_bytes: The maximal number of bytes to write within a chunk.
            chunk_size: The maximal number of items to write to a chunk.
            compression: The compression algorithm to use to reduce the size of the chunk.

        """
        self._dataset = dataset
        self._cache = Cache(cache_dir, chunk_bytes=chunk_bytes, chunk_size=chunk_size, compression=compression)
        self._is_deterministic = False

    def __len__(self) -> int:
        return len(self._cache) if self._cache.filled else len(self._dataset)

    def __getitem__(self, index: int) -> Any:
        data_1 = self._cache[index] if self._cache.filled else self._dataset[index]
        if not self._cache.filled:
            if not self._is_deterministic:
                data2 = self._dataset[index]
                if not _equal_items(data_1, data2):
                    raise ValueError(
                        f"Your dataset items aren't deterministic. Found {data_1} and {data2} for index {index}."
                        "\n HINT: Use the `litdata.cache.Cache` directly within your dataset."
                    )
                self._is_deterministic = True
            self._cache[index] = data_1
        return data_1


class CacheCollateFn:
    """This CacheCollateFn is used to accelerate the processing of the data generated using the Cache.

    During the chunking phase, there is no need to return any data from the DataLoader reducing some time.

    Additionally, if the user makes their __getitem__ asynchronous, collate executes them in parallel.

    """

    def __init__(self, collate_fn: Callable | None = None) -> None:
        self.collate_fn = collate_fn or default_collate

    def __call__(self, items: list[Any]) -> Any:
        if all(item is None for item in items):
            return None

        # If the __getitem__ method is asynchronous, collect all the items.
        if all(inspect.iscoroutine(item) for item in items):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            items = loop.run_until_complete(asyncio.gather(*items))

        return self.collate_fn([item for item in items if item is not None])


class _SingleProcessDataLoaderIterPatch(_SingleProcessDataLoaderIter):
    """This is ç to inform the cache is done chunking."""

    def _next_data(self) -> Any:
        try:
            data = None
            while data is None:
                data = super()._next_data()
            return data
        except StopIteration:
            for v in self._dataset_fetcher.dataset.__dict__.values():
                if isinstance(v, Cache):
                    v.done()
                    if not v.filled:
                        v.merge(1)
            raise StopIteration()


class WorkerLoop:
    """Wrap the PyTorch DataLoader WorkerLoop to perform caching and profiling."""

    def __init__(self, global_rank: int, profile: bool = False) -> None:
        self._global_rank = global_rank
        self._profile = profile

    def __call__(
        self,
        dataset_kind: Any,
        dataset: Any,
        index_queue: Any,
        data_queue: Any,
        done_event: Any,
        auto_collation: Any,
        collate_fn: Any,
        drop_last: Any,
        base_seed: Any,
        init_fn: Any,
        worker_id: Any,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        from torch.utils.data._utils import worker

        from litdata.streaming.cache import Cache

        enable_profiling = self._global_rank == 0 and worker_id == 0 and _VIZ_TRACKER_AVAILABLE and self._profile

        if enable_profiling:
            from viztracer import VizTracer

            tracer = VizTracer(output_file=os.path.join(os.getcwd(), "trace.json"))
            tracer.start()

        # Reload to remove the patching
        reloaded_worker = reload(worker)
        create_fetcher = _DatasetKind.create_fetcher
        fetcher = None

        def create_fetcher_fn(*args: Any, **kwargs: Any) -> "_BaseDatasetFetcher":
            nonlocal fetcher
            fetcher = create_fetcher(*args, **kwargs)
            return fetcher

        _DatasetKind.create_fetcher = create_fetcher_fn  # type: ignore

        reloaded_worker._worker_loop(
            dataset_kind,
            dataset,
            index_queue,
            data_queue,
            done_event,
            auto_collation,
            collate_fn,
            drop_last,
            base_seed,
            init_fn,
            worker_id,
            *args,
            **kwargs,
        )

        if dataset_kind == _DatasetKind.Map:
            assert fetcher
            for v in fetcher.dataset.__dict__.values():
                if isinstance(v, Cache):
                    v.done()

        if enable_profiling:
            tracer.stop()
            tracer.save()


class _MultiProcessingDataLoaderIterPatch(_MultiProcessingDataLoaderIter):
    def __init__(self, loader: DataLoader) -> None:
        self._cache = loader._cache
        self._num_workers = loader.num_workers
        # Patch PyTorch worker loop to call the `cache.done()` method.
        from torch.utils.data._utils import worker

        # WorkerLoop takes *args/**kwargs so it survives torch changing the private
        # signature, which mypy checks against the exact arity torch declares today.
        worker._worker_loop = WorkerLoop(loader._global_rank, loader._profile)  # type: ignore[assignment]
        super().__init__(loader)

    def _shutdown_workers(self) -> None:
        super()._shutdown_workers()

        # If the data isn't filled, we trigger an indedm merge
        if not self._cache.filled:
            self._cache.merge(self._num_workers)

    def _next_data(self) -> Any:
        try:
            data = None
            while data is None:
                data = super()._next_data()
            return data
        except StopIteration as e:
            raise e


class CacheDataLoader(DataLoader):
    __doc__ = DataLoader.__doc__

    def __init__(
        self,
        dataset: Any,
        *args: Any,
        sampler: Sampler | None = None,
        batch_sampler: BatchSampler | None = None,
        num_workers: int = 0,
        shuffle: bool = False,
        generator: torch.Generator | None = None,
        batch_size: int | None = None,
        drop_last: bool = False,
        cache_dir: str | None = None,
        chunk_bytes: int | None = _DEFAULT_CHUNK_BYTES,
        compression: str | None = None,
        profile: bool = False,
        collate_fn: Callable | None = None,
        **kwargs: Any,
    ) -> None:
        if sampler:
            raise ValueError(
                "The CacheDataLoader relies on its own internal sampler. Passing a sampler isn't supported."
            )

        if batch_sampler:
            raise ValueError(
                "The CacheDataLoader relies on its own internal sampler. Passing a batch_sampler isn't supported."
            )

        if isinstance(dataset, IterableDataset):
            raise ValueError("Only map-based dataset are supported by the CacheDataLoader for now.")

        if profile and not _VIZ_TRACKER_AVAILABLE:
            raise ModuleNotFoundError("To enable DataLoader profiling, run `pip install viztracer`.")

        cache_list = [v for v in dataset.__dict__.values() if isinstance(v, Cache)]

        if len(cache_list) > 1:
            raise ValueError(
                "We found several Cache used as attributes from your dataset. Only one is support for now."
            )

        if len(cache_list) == 0:
            if cache_dir is None:
                raise ValueError("You should provide a `cache_dir` filepath to the CacheDataLoader.")

            dataset = CacheDataset(dataset, cache_dir, chunk_bytes, batch_size, compression)
            cache = dataset._cache
        else:
            cache = cache_list[0]

        if not cache.filled and shuffle:
            logger.info("Shuffle is ignored during the caching phase phase.")

        self._cache = cache

        distributed_env = _DistributedEnv.detect()
        self._global_rank = distributed_env.global_rank

        batch_sampler = CacheBatchSampler(
            len(dataset),
            distributed_env.world_size,
            self._global_rank,
            num_workers,
            batch_size or 1,
            drop_last,
            shuffle,
            cache,
        )

        self._profile = profile

        super().__init__(
            dataset,
            *args,
            batch_sampler=batch_sampler,  # type: ignore
            collate_fn=CacheCollateFn(collate_fn),
            num_workers=num_workers,
            **kwargs,
        )

    def _get_iterator(self) -> "_BaseDataLoaderIter":
        """Overridden to ensure the `Cache.done()` method is triggered on iteration done."""
        if self.num_workers == 0:
            return _SingleProcessDataLoaderIterPatch(self)
        self.check_worker_number_rationality()
        return _MultiProcessingDataLoaderIterPatch(self)


def _wrapper(fetcher: Any, func: Callable, tracer: Any, profile: int, profile_dir: str, skip_batches: int) -> Callable:
    counter = 0

    def wrap(*args: Any, **kwargs: Any) -> Any:
        nonlocal counter
        nonlocal tracer

        if skip_batches > 0 and skip_batches == counter and tracer is None:
            from viztracer import VizTracer

            output_file = os.path.join(profile_dir, "result.json")

            if os.path.exists(output_file):
                os.remove(output_file)

            tracer = VizTracer(output_file=output_file, verbose=0, tracer_entries=100000000)
            tracer.start()

        result = func(*args, **kwargs)

        if tracer is not None and tracer.enable and counter == (profile + skip_batches):
            tracer.stop()
            tracer.save()
            print(
                f"Saved {os.path.join(profile_dir, 'result.json')} file after {profile} batches."
                "Use chrome://tracing/ to view it."
            )
            fetcher.fetch = func

        counter += 1
        return result

    return wrap


class _ProfileWorkerLoop:
    """Wrap the PyTorch DataLoader WorkerLoop to add profiling."""

    def __init__(self, profile: int | bool, skip_batches: int, profile_dir: str | None = None):
        self._profile = profile
        self._skip_batches = skip_batches
        self._profile_dir = profile_dir if profile_dir else os.getcwd()

    def __call__(
        self,
        dataset_kind: Any,
        dataset: Any,
        index_queue: Any,
        data_queue: Any,
        done_event: Any,
        auto_collation: Any,
        collate_fn: Any,
        drop_last: Any,
        base_seed: Any,
        init_fn: Any,
        worker_id: Any,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        from torch.utils.data._utils import worker
        from viztracer import VizTracer

        tracer = None

        if worker_id == 0 and self._skip_batches == 0:
            output_file = os.path.join(self._profile_dir, "result.json")

            if os.path.exists(output_file):
                os.remove(output_file)

            tracer = VizTracer(output_file=output_file, verbose=0)
            tracer.start()

        # Reload to remove the patching
        reloaded_worker = reload(worker)
        create_fetcher = _DatasetKind.create_fetcher
        fetcher = None

        def create_fetcher_fn(*args: Any, **kwargs: Any) -> "_BaseDatasetFetcher":
            nonlocal fetcher
            fetcher = create_fetcher(*args, **kwargs)

            if worker_id == 0 and isinstance(self._profile, int):
                fetcher.fetch = _wrapper(
                    fetcher, fetcher.fetch, tracer, self._profile, self._profile_dir, self._skip_batches
                )
            return fetcher

        _DatasetKind.create_fetcher = create_fetcher_fn  # type: ignore

        reloaded_worker._worker_loop(
            dataset_kind,
            dataset,
            index_queue,
            data_queue,
            done_event,
            auto_collation,
            collate_fn,
            drop_last,
            base_seed,
            init_fn,
            worker_id,
            *args,
            **kwargs,
        )

        if tracer is not None and worker_id == 0 and isinstance(self._profile, bool):
            tracer.stop()
            tracer.save()


class _CProfileWorkerLoop:
    """cProfile worker 0's DataLoader loop (stdlib; no viztracer)."""

    def __init__(self, profile_dir: str) -> None:
        self._profile_dir = profile_dir

    def __call__(
        self,
        dataset_kind: Any,
        dataset: Any,
        index_queue: Any,
        data_queue: Any,
        done_event: Any,
        auto_collation: Any,
        collate_fn: Any,
        drop_last: Any,
        base_seed: Any,
        init_fn: Any,
        worker_id: Any,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        from torch.utils.data._utils import worker

        profiler: cProfile.Profile | None = None
        if worker_id == 0:
            profiler = cProfile.Profile()
            profiler.enable()

        reloaded_worker = reload(worker)
        try:
            reloaded_worker._worker_loop(
                dataset_kind,
                dataset,
                index_queue,
                data_queue,
                done_event,
                auto_collation,
                collate_fn,
                drop_last,
                base_seed,
                init_fn,
                worker_id,
                *args,
                **kwargs,
            )
        finally:
            if profiler is not None:
                _dump_cprofile(profiler, os.path.join(self._profile_dir, _CPROFILE_WORKER_STEM))


class _GCFreezeGuard:
    """Refcounted ``gc.freeze()`` guard to avoid CoW page faults across ``fork()``."""

    _lock = threading.Lock()
    _count = 0

    def __init__(self) -> None:
        self._active = False
        if not hasattr(gc, "freeze") or not hasattr(gc, "unfreeze"):
            return
        with _GCFreezeGuard._lock:
            if _GCFreezeGuard._count == 0:
                gc.collect()
                gc.freeze()
            _GCFreezeGuard._count += 1
            self._active = True

    def close(self) -> None:
        with _GCFreezeGuard._lock:
            if not self._active:
                return
            self._active = False
            _GCFreezeGuard._count -= 1
            if _GCFreezeGuard._count == 0:
                gc.unfreeze()

    @classmethod
    def _reset_in_child(cls) -> None:
        cls._lock = threading.Lock()
        cls._count = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_GCFreezeGuard._reset_in_child)


class _StreamingMultiProcessingDataLoaderIter(_MultiProcessingDataLoaderIter):
    def __init__(self, loader: DataLoader) -> None:
        # Hold a weakref to `loader` so `loader._iterator <-> iter` never forms a reference
        # cycle that `gc.freeze()` would pin into the permanent generation (leaking workers).
        self._loader_ref: weakref.ReferenceType[Any] = weakref.ref(loader)
        self._profile_dir: str | None = getattr(loader, "_profile_dir", None)
        self._shm_coalesce_active: bool = bool(getattr(loader, "_shm_coalesce_active", False))
        self._indexes = (
            list(range(loader._latest_worker_idx, loader.num_workers)) if loader._latest_worker_idx > 0 else []
        )
        self._num_workers = loader.num_workers
        self._cprofile: cProfile.Profile | None = None
        self._gc_freeze: _GCFreezeGuard | None = None
        self._worker_pids: list[int] = []
        self._cancel_event = threading.Event()

        # Precompute index cache & worker chunk plan ONCE in the parent before fork so
        # all W forked workers inherit them via CoW instead of redoing O(C*W) work W times.
        if isinstance(loader.dataset, StreamingDataset):
            loader.dataset.prepare_shared_plan(loader.num_workers, loader.batch_size or 1, keep_reader=False)
        elif isinstance(loader.dataset, CombinedStreamingDataset):
            loader.dataset.prepare_shared_plan(loader.num_workers, loader.batch_size or 1, keep_reader=False)
            loader.dataset._ensure_cross_process_weights()

        distributed_env = _DistributedEnv.detect()
        profile_cprofile = bool(getattr(loader, "_profile_cprofile", False))
        from torch.utils.data._utils import worker

        original_worker_loop: Any = None

        if distributed_env.global_rank == 0:
            if loader._profile_batches and _VIZ_TRACKER_AVAILABLE:
                original_worker_loop = worker._worker_loop
                worker._worker_loop = _ProfileWorkerLoop(  # type: ignore[assignment]
                    loader._profile_batches, loader._profile_skip_batches, loader._profile_dir
                )
            elif profile_cprofile:
                original_worker_loop = worker._worker_loop
                worker._worker_loop = _CProfileWorkerLoop(  # type: ignore[assignment]
                    _cprofile_output_dir(loader._profile_dir)
                )

        if _is_fork_context(loader.multiprocessing_context):
            self._gc_freeze = _GCFreezeGuard()

        # Workers fork/spawn here. Enable the parent profiler only after that so
        # the child does not inherit an active cProfile (one profiler per process).
        try:
            super().__init__(loader)
        except BaseException:
            if self._gc_freeze is not None:
                self._gc_freeze.close()
                self._gc_freeze = None
            raise
        finally:
            if original_worker_loop is not None:
                worker._worker_loop = original_worker_loop

        self._worker_pids = [w.pid for w in getattr(self, "_workers", ()) if w.pid is not None]
        self._shm_atexit_cb = None
        if self._shm_coalesce_active and self._worker_pids:
            register_receiver_worker_pids(self._worker_pids)
            iter_ref = weakref.ref(self)
            pids_copy = list(self._worker_pids)

            def _on_exit() -> None:
                it = iter_ref()
                if it is not None:
                    it._shutdown_workers()
                else:
                    cleanup_receiver_shm(pids_copy, unlink_dead=True)

            self._shm_atexit_cb = _on_exit
            atexit.register(_on_exit)

        if profile_cprofile and distributed_env.global_rank == 0:
            self._cprofile = cProfile.Profile()
            self._cprofile.enable()

    @property
    def _loader(self) -> Any:
        return self._loader_ref()

    def _signal_cancel(self) -> None:
        """Cooperatively wake ``_get_data`` / ``_next_data`` so a background prefetcher exits before shutdown."""
        self._cancel_event.set()

    def _reset(self, loader: Any, first_iter: bool = False) -> None:
        self._cancel_event.clear()
        super()._reset(loader, first_iter)

    def _next_data(self) -> Any:
        if self._cancel_event.is_set():
            raise StopIteration
        return super()._next_data()

    def _get_data(self) -> Any:
        cancel_ev = self._cancel_event
        if cancel_ev.is_set():
            raise StopIteration

        poll_s = 0.05
        if self._timeout > 0:
            deadline = time.monotonic() + self._timeout
            while True:
                if cancel_ev.is_set():
                    raise StopIteration
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(f"DataLoader timed out after {self._timeout} seconds")
                success, data = self._try_get_data(timeout=min(remaining, poll_s))
                if success:
                    return data
        elif self._pin_memory:
            while self._pin_memory_thread.is_alive():
                if cancel_ev.is_set():
                    raise StopIteration
                success, data = self._try_get_data(timeout=poll_s)
                if success:
                    return data
            if cancel_ev.is_set():
                raise StopIteration
            raise RuntimeError("Pin memory thread exited unexpectedly")
        else:
            while True:
                if cancel_ev.is_set():
                    raise StopIteration
                success, data = self._try_get_data(timeout=poll_s)
                if success:
                    return data

    def _shutdown_workers(self) -> None:
        self._cancel_event.set()
        if self._cprofile is not None:
            stem = os.path.join(_cprofile_output_dir(self._profile_dir), _CPROFILE_MAIN_STEM)
            _dump_cprofile(self._cprofile, stem)
            self._cprofile = None
        try:
            super()._shutdown_workers()
        finally:
            cb = getattr(self, "_shm_atexit_cb", None)
            if cb is not None:
                self._shm_atexit_cb = None
                atexit.unregister(cb)
            if self._shm_coalesce_active:
                cleanup_receiver_shm(self._worker_pids, unlink_dead=True)
            if self._gc_freeze is not None:
                self._gc_freeze.close()
                self._gc_freeze = None

    def _try_put_index(self) -> None:
        # Used to restart on the right DataLoader worker
        loader = self._loader_ref()
        if loader is not None and loader.restore and self._indexes:
            assert self._tasks_outstanding < self._prefetch_factor * self._num_workers

            try:
                index = self._next_index()
            except StopIteration:
                return
            worker_queue_idx = self._indexes.pop(0)

            self._index_queues[worker_queue_idx].put((self._send_idx, index))
            self._task_info[self._send_idx] = (worker_queue_idx,)
            self._tasks_outstanding += 1
            self._send_idx += 1
        else:
            super()._try_put_index()


_THREAD_WORKER_DONE = object()


class _ThreadWorkerError:
    __slots__ = ("worker_id", "exc", "tb_str")

    def __init__(self, worker_id: int, exc: BaseException, tb_str: str) -> None:
        self.worker_id = worker_id
        self.exc = exc
        self.tb_str = tb_str


class _RingBatchItem:
    __slots__ = ("slot_idx", "generation", "batch", "worker_id", "wrapper_meta")

    def __init__(
        self,
        slot_idx: int,
        generation: int,
        batch: Any,
        worker_id: int,
        wrapper_meta: dict[str, Any] | None = None,
    ) -> None:
        self.slot_idx = slot_idx
        self.generation = generation
        self.batch = batch
        self.worker_id = worker_id
        self.wrapper_meta = wrapper_meta


def _shutdown_iter_from_ref(ref: "weakref.ReferenceType[_StreamingThreadedDataLoaderIter]") -> None:
    it = ref()
    if it is not None:
        with contextlib.suppress(Exception):
            it._shutdown_workers()


def _normalize_item_to_template(template: Any, item: Any) -> Any:
    """Normalize leaf types in ``item`` (ndarray / Python scalars) to match ``torch.Tensor`` leaves in ``template``."""
    if isinstance(template, torch.Tensor):
        if isinstance(item, torch.Tensor):
            return item
        if isinstance(item, np.ndarray):
            return torch.as_tensor(item)
        if isinstance(item, (bool, int, float, np.bool_, np.integer, np.floating)):
            return torch.as_tensor(item, dtype=template.dtype)
        return item
    if isinstance(template, dict) and isinstance(item, dict) and len(template) == len(item):
        if all(k in item for k in template):
            return {k: _normalize_item_to_template(template[k], item[k]) for k in template}
        return item
    if isinstance(template, tuple) and isinstance(item, tuple) and len(template) == len(item):
        vals = (_normalize_item_to_template(t_v, i_v) for t_v, i_v in zip(template, item))
        if hasattr(template, "_fields"):
            cls: Any = type(template)
            return cls(*vals)
        return tuple(vals)
    if isinstance(template, list) and isinstance(item, list) and len(template) == len(item):
        return [_normalize_item_to_template(t_v, i_v) for t_v, i_v in zip(template, item)]
    return item


def _infer_batch_sample_count(batch: Any, default_bs: int, *, custom_collate: bool = False) -> int:
    """Return actual sample count in a collated batch (partial tail, 0-D tensors, nested dicts, custom collate)."""
    if default_bs <= 0:
        return 0
    if isinstance(batch, (torch.Tensor, np.ndarray)):
        return min(default_bs, int(batch.shape[0])) if batch.ndim > 0 else 1

    def _find_tensor_len(node: Any) -> int | None:
        if isinstance(node, (torch.Tensor, np.ndarray)):
            return min(default_bs, int(node.shape[0])) if node.ndim > 0 else None
        # Default collation transposes nested sequences. A custom collator may instead return
        # a list of variable-length tensors, one per sample.
        if isinstance(node, dict) or (not custom_collate and isinstance(node, (list, tuple))):
            for v in node.values() if isinstance(node, dict) else node:
                found = _find_tensor_len(v)
                if found is not None:
                    return found
        return None

    def _find_seq_len(node: Any) -> int | None:
        if isinstance(node, dict):
            for v in node.values():
                if isinstance(v, (str, bytes, bytearray, memoryview, torch.Tensor, np.ndarray)):
                    continue
                if isinstance(v, dict):
                    found = _find_seq_len(v)
                    if found is not None:
                        return found
                elif hasattr(v, "__len__"):
                    return min(default_bs, len(v))
        return None

    if isinstance(batch, dict):
        tlen = _find_tensor_len(batch)
        if tlen is not None:
            return tlen
        slen = _find_seq_len(batch)
        if slen is not None:
            return slen
        return default_bs
    if isinstance(batch, (list, tuple)):
        if not batch:
            return 0
        # Scan all elements for a batched tensor/array first so PyTorch default_collate
        # outputs like (tuple_of_strings, label_tensor), (dict_of_lists, label_tensor),
        # or [0d_tensor, label_tensor] report the true batch size instead of len(tuple).
        for el in batch:
            if isinstance(el, (torch.Tensor, np.ndarray)) and el.ndim > 0:
                return min(default_bs, int(el.shape[0]))
        for el in batch:
            if isinstance(el, dict):
                tlen = _find_tensor_len(el)
                if tlen is not None:
                    return tlen
                slen = _find_seq_len(el)
                if slen is not None:
                    return slen
        first = batch[0]
        if isinstance(first, (list, tuple)):
            n = len(first)
            return min(default_bs, n) if n > 0 else default_bs
        return min(default_bs, len(batch))
    if hasattr(batch, "__len__") and not isinstance(batch, (str, bytes, bytearray, memoryview)):
        n = len(batch)
        return min(default_bs, n) if n > 0 else default_bs
    return default_bs


def _snapshot_dataset_state_preserving_loaded(
    dataset: Any,
    fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Snapshot dataset state via ``fn()`` without mutating any loaded ``_state_dict`` in place."""
    targets: list[Any] = []
    if isinstance(dataset, StreamingDataset):
        targets.append(dataset)
    elif hasattr(dataset, "_datasets"):
        targets.extend(d for d in dataset._datasets if isinstance(d, StreamingDataset))

    saved: list[tuple[Any, Any]] = []
    for ds in targets:
        orig = ds._state_dict
        if orig is not None:
            saved.append((ds, orig))
            ds._state_dict = deepcopy(orig)
    try:
        return deepcopy(fn())
    finally:
        for ds, orig in saved:
            ds._state_dict = orig


class _StreamingThreadedDataLoaderIter(_BaseDataLoaderIter):
    """Native multithreaded iterator for ``StreamingDataLoader(backend='thread')``.

    Shares a single parsed ``ChunksConfig`` and precomputed worker plan across all worker
    threads with zero pickling, zero IPC copies, and parallel per-thread collation. Drains
    per-worker bounded queues in exact deterministic round-robin order matching process mode.
    """

    def __init__(self, loader: "StreamingDataLoader", *, cuda_device: int | None = None) -> None:
        super().__init__(loader)
        self._num_workers = int(loader.num_workers)
        self._batch_size = int(loader.batch_size or 1)
        self._auto_collation = bool(loader._auto_collation)
        self._drop_last = bool(loader.drop_last or getattr(loader.dataset, "drop_last", False))
        self._prefetch_factor = max(1, int(loader._prefetch_factor or 2))
        self._collate_fn = loader.collate_fn
        self._has_custom_collate = bool(getattr(loader, "_has_custom_collate", False))
        self._worker_init_fn = loader.worker_init_fn
        self._timeout = float(loader.timeout or 0.0)
        self._persistent_workers = bool(loader.persistent_workers)
        self._is_streaming_ds = isinstance(loader.dataset, StreamingDataset)
        self._cuda_device: int | None = (
            cuda_device if cuda_device is not None else getattr(loader, "_target_cuda_device", None)
        )

        self._pinned_ring_size = int(getattr(loader, "_pinned_ring_size", 0))
        self._ring: PinnedBatchRing | None = (
            PinnedBatchRing(
                self._pinned_ring_size,
                pin_memory=True,
                pin_memory_device=self._pin_memory_device or "",
                cuda_device=self._cuda_device,
            )
            if self._pinned_ring_size > 0 and self._auto_collation
            else None
        )
        prefetch_dev = getattr(loader, "_prefetch_device", None)
        self._ring_check_aliases = prefetch_dev is None or torch.device(prefetch_dev).type == "cpu"
        self._ring_yield_handle = False
        self._ring_unsupported = False
        self._pending_direct_release: Callable[[Any], None] | None = None
        self._gate_lock = threading.Lock()
        self._gate_order: list[int] = []
        self._gate_cursor: int = 0
        self._gate_sems: list[threading.Semaphore] = [threading.Semaphore(0) for _ in range(self._num_workers)]

        self._shutdown = False
        self._epoch_finished = False
        self._epoch_id = 0
        self._stop_event = threading.Event()
        self._epoch_cancel_event = threading.Event()
        self._error_lock = threading.Lock()
        self._worker_error: _ThreadWorkerError | None = None

        self._queues: list[queue.Queue[Any]] = [
            queue.Queue(maxsize=self._prefetch_factor) for _ in range(self._num_workers)
        ]
        self._epoch_events: list[threading.Event] = [threading.Event() for _ in range(self._num_workers)]
        self._epoch_done_events: list[threading.Event] = [threading.Event() for _ in range(self._num_workers)]
        for ev in self._epoch_done_events:
            ev.set()
        self._epoch_datasets: list[Any] = [None] * self._num_workers
        self._shared_reader: Any = None
        self._active_workers: deque[int] = deque()
        self._last_worker_id: int = 0

        self._threads: list[threading.Thread] = []
        self._prepare_epoch(loader)

        for worker_id in range(self._num_workers):
            t = threading.Thread(
                target=self._worker_main,
                args=(worker_id,),
                name=f"litdata-worker-{worker_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

        # Ensure persistent worker threads shut down promptly if the loader is garbage-collected,
        # without holding a strong reference from the loader to transient iterators.
        self._loader_finalizer = (
            weakref.finalize(loader, _shutdown_iter_from_ref, weakref.ref(self)) if self._persistent_workers else None
        )

    def _wait_epoch_done(self, *, wait_timeout_s: float | None = None) -> None:
        deadline = (time.monotonic() + wait_timeout_s) if wait_timeout_s is not None else None
        for w, ev in enumerate(self._epoch_done_events):
            while not ev.wait(timeout=0.05):
                for q in self._queues:
                    self._drain_queue(q)
                if w < len(self._threads) and not self._threads[w].is_alive():
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    return

    def _prepare_epoch(self, loader: "StreamingDataLoader") -> None:
        # Ensure all worker threads have finished tearing down the prior epoch before rebinding state.
        if self._threads:
            self._wait_epoch_done()

        self._epoch_id += 1
        self._epoch_finished = False
        self._epoch_cancel_event.clear()
        with self._error_lock:
            self._worker_error = None

        env_jpeg_t = os.environ.get("LITDATA_FUSED_JPEG_THREADS", "").strip()
        if env_jpeg_t.isdigit() and int(env_jpeg_t) >= 1:
            jpeg_intra_threads = int(env_jpeg_t)
        elif self._ring is not None and 0 < self._pinned_ring_size < self._num_workers:
            jpeg_intra_threads = min(4, max(1, self._num_workers // self._pinned_ring_size))
        else:
            jpeg_intra_threads = 1

        if self._is_streaming_ds:
            assert isinstance(loader.dataset, StreamingDataset)
            self._shared_reader = loader.dataset.prepare_shared_plan(
                self._num_workers, self._batch_size, keep_reader=True
            )
            for w in range(self._num_workers):
                wds = loader.dataset._make_thread_worker_dataset(
                    w, self._num_workers, shared_reader=self._shared_reader
                )
                wds._ldv2_jpeg_intra_threads = jpeg_intra_threads
                self._epoch_datasets[w] = wds
        elif isinstance(loader.dataset, CombinedStreamingDataset):
            datasets_list = loader.dataset._datasets
            if len(datasets_list) > 2:

                def _prep_child(ds: Any) -> Any:
                    if isinstance(ds, StreamingDataset):
                        return ds.prepare_shared_plan(self._num_workers, self._batch_size, keep_reader=True)
                    return None

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(datasets_list))) as pool:
                    shared_readers = list(pool.map(_prep_child, datasets_list))
            else:
                shared_readers = [
                    ds.prepare_shared_plan(self._num_workers, self._batch_size, keep_reader=True)
                    if isinstance(ds, StreamingDataset)
                    else None
                    for ds in datasets_list
                ]
            self._shared_reader = shared_readers
            for w in range(self._num_workers):
                self._epoch_datasets[w] = loader.dataset._make_thread_worker_dataset(
                    w, self._num_workers, shared_readers=shared_readers
                )
        else:
            for w in range(self._num_workers):
                self._epoch_datasets[w] = deepcopy(loader.dataset)

        start_worker = (loader._latest_worker_idx % self._num_workers) if loader.restore else 0
        self._active_workers = deque((start_worker + i) % self._num_workers for i in range(self._num_workers))
        self._cuda_device = getattr(loader, "_target_cuda_device", self._cuda_device)

        if self._pending_direct_release is not None:
            pending_cb = self._pending_direct_release
            self._pending_direct_release = None
            pending_cb(None)

        for w in range(self._num_workers):
            self._drain_queue(self._queues[w])

        if self._ring is not None:
            self._ring.reset_for_new_epoch()
            with self._gate_lock:
                self._gate_order = list(self._active_workers)
                self._gate_sems = [threading.Semaphore(0) for _ in range(self._num_workers)]
                n_act = len(self._gate_order)
                if n_act > 0:
                    for k in range(self._pinned_ring_size):
                        self._gate_sems[self._gate_order[k % n_act]].release()
                    self._gate_cursor = self._pinned_ring_size % n_act
                else:
                    self._gate_cursor = 0

        for w in range(self._num_workers):
            self._epoch_done_events[w].clear()
            self._epoch_events[w].set()

    def _reset(self, loader: "StreamingDataLoader", first_iter: bool = False) -> None:
        super()._reset(loader, first_iter)
        if first_iter:
            return
        self._abort_current_epoch()
        self._prepare_epoch(loader)

    def _drain_queue(self, q: queue.Queue[Any]) -> None:
        ring = self._ring
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                return
            if ring is not None and isinstance(item, _RingBatchItem):
                ring.release_for_generation(item.slot_idx, item.generation, None)

    def _wake_all_gate_waiters(self) -> None:
        for sem in self._gate_sems:
            sem.release()

    def _signal_cancel(self, *, expected_epoch_id: int | None = None) -> None:
        """Signal workers and any consumer waiting in ``_next_data`` to exit promptly."""
        if expected_epoch_id is not None and expected_epoch_id != self._epoch_id:
            return
        self._epoch_cancel_event.set()
        if self._ring is not None:
            self._wake_all_gate_waiters()

    def _grant_one_permit_locked(self) -> None:
        if not self._gate_order:
            return
        self._gate_cursor %= len(self._gate_order)
        target_wid = self._gate_order[self._gate_cursor]
        self._gate_cursor = (self._gate_cursor + 1) % len(self._gate_order)
        self._gate_sems[target_wid].release()

    def _acquire_ring_permit(self, worker_id: int) -> bool:
        sem = self._gate_sems[worker_id]
        cancel_ev = self._epoch_cancel_event
        stop_ev = self._stop_event
        while not cancel_ev.is_set() and not stop_ev.is_set():
            if sem.acquire(timeout=0.05):
                return not (cancel_ev.is_set() or stop_ev.is_set())
        return False

    def _release_ring_permit(self, *, expected_epoch_id: int | None = None) -> None:
        with self._gate_lock:
            if expected_epoch_id is not None and expected_epoch_id != self._epoch_id:
                return
            self._grant_one_permit_locked()

    def _remove_gate_worker(self, worker_id: int) -> None:
        with self._gate_lock:
            if worker_id in self._gate_order:
                idx = self._gate_order.index(worker_id)
                self._gate_order.pop(idx)
                if idx < self._gate_cursor:
                    self._gate_cursor -= 1
                if self._gate_order:
                    self._gate_cursor %= len(self._gate_order)
                else:
                    self._gate_cursor = 0
            sem = self._gate_sems[worker_id]
            unspent = 0
            while sem.acquire(blocking=False):
                unspent += 1
            for _ in range(unspent):
                self._grant_one_permit_locked()

    def _acquire_ring_slot(self) -> tuple[int, int, Any]:
        ring = self._ring
        assert ring is not None
        while not self._epoch_cancel_event.is_set() and not self._stop_event.is_set():
            try:
                return ring.acquire_for_write_with_generation(timeout=0.05, check_aliases=self._ring_check_aliases)
            except queue.Empty:
                continue
        return -1, -1, None

    def _put_item(self, q: queue.Queue[Any], item: Any, *, must_deliver: bool = False) -> bool:
        while True:
            if self._stop_event.is_set():
                return False
            if not must_deliver and self._epoch_cancel_event.is_set():
                return False
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                if must_deliver and self._epoch_cancel_event.is_set():
                    with contextlib.suppress(queue.Empty):
                        evicted = q.get_nowait()
                        if self._ring is not None and isinstance(evicted, _RingBatchItem):
                            self._ring.release_for_generation(evicted.slot_idx, evicted.generation, None)

    def _worker_main(self, worker_id: int) -> None:
        worker_env = _WorkerEnv(world_size=self._num_workers, rank=worker_id)
        set_thread_worker_env(worker_env)
        if self._cuda_device is not None and torch.cuda.is_available():
            torch.cuda.set_device(self._cuda_device)
        q = self._queues[worker_id]
        epoch_ev = self._epoch_events[worker_id]
        done_ev = self._epoch_done_events[worker_id]
        init_called = False
        try:
            while not self._stop_event.is_set():
                while not epoch_ev.wait(timeout=0.05):
                    if self._stop_event.is_set():
                        return
                epoch_ev.clear()
                if self._stop_event.is_set():
                    return

                if self._cuda_device is not None and torch.cuda.is_available():
                    torch.cuda.set_device(self._cuda_device)

                worker_ds = self._epoch_datasets[worker_id]
                self._epoch_datasets[worker_id] = None
                try:
                    if not init_called and self._worker_init_fn is not None:
                        self._worker_init_fn(worker_id)
                        init_called = True

                    self._run_worker_epoch(worker_id, worker_ds, q)
                except BaseException as exc:
                    err = _ThreadWorkerError(worker_id, exc, traceback.format_exc())
                    with self._error_lock:
                        if self._worker_error is None:
                            self._worker_error = err
                    self._signal_cancel()
                    if hasattr(worker_ds, "_close_reader"):
                        with contextlib.suppress(Exception):
                            worker_ds._close_reader()
                    self._put_item(q, err, must_deliver=True)
                else:
                    if hasattr(worker_ds, "_close_reader"):
                        with contextlib.suppress(Exception):
                            worker_ds._close_reader()
                    if not self._stop_event.is_set():
                        self._put_item(q, _THREAD_WORKER_DONE, must_deliver=True)
                finally:
                    if hasattr(worker_ds, "_close_reader"):
                        with contextlib.suppress(Exception):
                            worker_ds._close_reader()
                    done_ev.set()

                if not self._persistent_workers:
                    return
        finally:
            set_thread_worker_env(None)

    def _run_worker_epoch(self, worker_id: int, worker_ds: Any, q: queue.Queue[Any]) -> None:
        batch_size = self._batch_size
        drop_last = self._drop_last
        collate_fn = self._collate_fn
        auto_collation = self._auto_collation
        cancel_ev = self._epoch_cancel_event
        stop_ev = self._stop_event

        worker_iter = iter(worker_ds)
        use_fast_batch = auto_collation and worker_iter is worker_ds and type(worker_ds) is StreamingDataset

        ring = self._ring
        if ring is not None and auto_collation:
            self._run_worker_epoch_ring(
                worker_id,
                worker_ds,
                worker_iter,
                q,
                use_fast_batch=use_fast_batch,
            )
            return

        if use_fast_batch:
            if not self._has_custom_collate and worker_ds._can_direct_tensor():
                next_tensor = worker_ds._next_batch_tensor
                while not cancel_ev.is_set() and not stop_ev.is_set():
                    try:
                        batch = next_tensor(batch_size, drop_last)
                    except StopIteration:
                        break
                    if not self._put_item(q, batch):
                        break
                return
            next_batch = worker_ds._next_batch
            while not cancel_ev.is_set() and not stop_ev.is_set():
                try:
                    items = next_batch(batch_size, drop_last)
                except StopIteration:
                    break
                batch = collate_fn(items) if collate_fn is not None else items
                if not self._put_item(q, batch):
                    break
        elif auto_collation:
            while not cancel_ev.is_set() and not stop_ev.is_set():
                items = []
                for _ in range(batch_size):
                    try:
                        items.append(next(worker_iter))
                    except StopIteration:
                        break
                if not items or (drop_last and len(items) < batch_size):
                    break
                batch = collate_fn(items) if collate_fn is not None else items
                if not self._put_item(q, batch):
                    break
        else:
            while not cancel_ev.is_set() and not stop_ev.is_set():
                try:
                    item = next(worker_iter)
                except StopIteration:
                    break
                if collate_fn is not None:
                    item = collate_fn(item)
                if not self._put_item(q, item):
                    break

    def _run_worker_epoch_ring(
        self,
        worker_id: int,
        worker_ds: Any,
        worker_iter: Any,
        q: queue.Queue[Any],
        *,
        use_fast_batch: bool,
    ) -> None:
        ring = self._ring
        assert ring is not None
        batch_size = self._batch_size
        drop_last = self._drop_last
        collate_fn = self._collate_fn
        has_custom_collate = self._has_custom_collate
        cancel_ev = self._epoch_cancel_event
        stop_ev = self._stop_event

        direct_into_ok = use_fast_batch and not has_custom_collate

        def _fetch_items() -> list[Any]:
            if use_fast_batch:
                return worker_ds._next_batch(batch_size, drop_last)
            items_out: list[Any] = []
            for _ in range(batch_size):
                try:
                    items_out.append(next(worker_iter))
                except StopIteration:
                    break
            if not items_out or (drop_last and len(items_out) < batch_size):
                raise StopIteration
            return items_out

        def _split_wrapper(batch_obj: Any) -> tuple[Any, dict[str, Any] | None]:
            if isinstance(batch_obj, dict) and __NUM_SAMPLES_YIELDED_KEY__ in batch_obj:
                meta = {k: v for k, v in batch_obj.items() if k != __SAMPLES_KEY__}
                return batch_obj[__SAMPLES_KEY__], meta
            return batch_obj, None

        consecutive_copy_failures = 0
        while not cancel_ev.is_set() and not stop_ev.is_set():
            if not self._acquire_ring_permit(worker_id):
                break

            permit_transferred = False
            slot_idx = -1
            slot_gen = -1
            slot_transferred = False
            slot: Any = None
            batch_view: Any = None
            ring_item: Any = None
            batch: Any = None
            sample_batch: Any = None
            try:
                if self._ring_unsupported or not ring.initialized:
                    try:
                        items = _fetch_items()
                    except StopIteration:
                        break
                    batch = collate_fn(items) if collate_fn is not None else items
                    if not self._ring_unsupported:
                        sample_batch, _ = _split_wrapper(batch)
                        if not ring.ensure_initialized_from_batch(sample_batch, batch_size):
                            self._ring_unsupported = True
                    if self._put_item(q, batch):
                        permit_transferred = True
                        continue
                    break

                slot_idx, slot_gen, slot = self._acquire_ring_slot()
                if slot_idx < 0:
                    break

                if direct_into_ok:
                    try:
                        n_written = worker_ds._next_batch_into(slot, batch_size, drop_last)
                    except StopIteration:
                        break

                    if n_written > 0:
                        batch_view = slice_slot(slot, n_written, batch_size)
                        ring_item = _RingBatchItem(slot_idx, slot_gen, batch_view, worker_id)
                        if self._put_item(q, ring_item):
                            slot_transferred = True
                            permit_transferred = True
                            consecutive_copy_failures = 0
                            continue
                        break

                    if n_written <= -2:
                        written = -2 - n_written
                        direct_into_ok = False
                        self._ring_unsupported = True
                        # Clone already-written rows out of the slot before releasing it, then read remainder.
                        prefix_items = [tree_map(lambda t, i=idx: t[i].clone(), slot) for idx in range(written)]
                        ring.release_for_generation(slot_idx, slot_gen, None)
                        slot_idx = -1
                        rem = batch_size - written
                        tail_items: list[Any] = []
                        tail_eof = False
                        if rem > 0:
                            try:
                                tail_items = worker_ds._next_batch(rem, False)
                            except StopIteration:
                                tail_eof = True
                        if prefix_items and tail_items:
                            template = prefix_items[0]
                            tail_items = [_normalize_item_to_template(template, it) for it in tail_items]
                        all_items = prefix_items + tail_items
                        if not all_items or (drop_last and len(all_items) < batch_size):
                            if not tail_eof:
                                worker_ds.current_epoch += 1
                                worker_ds.reset_state_dict()
                            break
                        batch = collate_fn(all_items) if collate_fn is not None else all_items
                        if self._put_item(q, batch):
                            permit_transferred = True
                            continue
                        break

                    # n_written == -1: dataset does not support direct-into; no items consumed.
                    direct_into_ok = False

                try:
                    items = _fetch_items()
                except StopIteration:
                    break

                if use_fast_batch and not has_custom_collate:
                    batch_view, ok = copy_items_into_slot(slot, items)
                    wrapper_meta = None
                    if not ok:
                        batch = collate_fn(items) if collate_fn is not None else items
                        batch_view, ok = copy_batch_into_slot(slot, batch)
                else:
                    batch = collate_fn(items) if collate_fn is not None else items
                    sample_batch, wrapper_meta = _split_wrapper(batch)
                    batch_view, ok = copy_batch_into_slot(slot, sample_batch)

                if ok:
                    consecutive_copy_failures = 0
                    ring_item = _RingBatchItem(slot_idx, slot_gen, batch_view, worker_id, wrapper_meta=wrapper_meta)
                    if self._put_item(q, ring_item):
                        slot_transferred = True
                        permit_transferred = True
                        continue
                    break

                consecutive_copy_failures += 1
                if consecutive_copy_failures >= 2:
                    self._ring_unsupported = True
                ring.release_for_generation(slot_idx, slot_gen, None)
                slot_idx = -1
                if self._put_item(q, batch):
                    permit_transferred = True
                    continue
                break
            finally:
                slot = None
                batch_view = None
                ring_item = None
                batch = None
                sample_batch = None
                if slot_idx >= 0 and not slot_transferred:
                    ring.release_for_generation(slot_idx, slot_gen, None)
                if not permit_transferred:
                    self._release_ring_permit()

    def _raise_worker_error(self, err: _ThreadWorkerError) -> None:
        self._abort_current_epoch()
        if not self._persistent_workers:
            self._shutdown_workers()
        exc = err.exc
        if hasattr(exc, "add_note"):
            exc.add_note(f"Caught in StreamingDataLoader thread worker {err.worker_id}:\n{err.tb_str}")
        raise exc

    def _next_data(self) -> Any:
        if self._pending_direct_release is not None:
            prev_cb = self._pending_direct_release
            self._pending_direct_release = None
            prev_cb(None)

        deadline = (time.monotonic() + self._timeout) if self._timeout > 0 else None
        cancel_ev = self._epoch_cancel_event
        stop_ev = self._stop_event
        while self._active_workers:
            if cancel_ev.is_set() or stop_ev.is_set():
                with self._error_lock:
                    err = self._worker_error
                if err is not None:
                    self._raise_worker_error(err)
                raise StopIteration
            w = self._active_workers[0]
            q = self._queues[w]
            try:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise queue.Empty
                    item = q.get(timeout=min(remaining, 0.05))
                else:
                    item = q.get(timeout=0.05)
            except queue.Empty as exc:
                if cancel_ev.is_set() or stop_ev.is_set():
                    with self._error_lock:
                        err = self._worker_error
                    if err is not None:
                        self._raise_worker_error(err)
                    raise StopIteration from None
                if deadline is not None and time.monotonic() >= deadline:
                    self._abort_current_epoch(wait_timeout_s=0.5)
                    raise RuntimeError(f"DataLoader timed out after {self._timeout} seconds") from exc
                continue

            if item is _THREAD_WORKER_DONE:
                self._active_workers.popleft()
                if self._ring is not None:
                    self._remove_gate_worker(w)
                continue

            if isinstance(item, _ThreadWorkerError):
                self._raise_worker_error(item)

            self._last_worker_id = w
            self._active_workers.rotate(-1)

            if self._ring is not None:
                item_epoch_id = self._epoch_id
                if isinstance(item, _RingBatchItem):
                    slot_idx = item.slot_idx
                    batch_out: Any = item.batch
                    if item.wrapper_meta is not None:
                        batch_out = {**item.wrapper_meta, __SAMPLES_KEY__: batch_out}
                    ring = self._ring

                    def _on_released(_eid: int = item_epoch_id) -> None:
                        self._release_ring_permit(expected_epoch_id=_eid)

                    release_cb = ring.make_release_callback(
                        slot_idx, on_released=_on_released, generation=item.generation
                    )
                    if self._ring_yield_handle:
                        return (slot_idx, batch_out, release_cb)
                    # Direct consumption without StreamingDataLoader.__iter__: keep slot alive until next call.
                    self._pending_direct_release = release_cb
                    return batch_out

                if self._pin_memory:
                    from torch.utils.data._utils.pin_memory import pin_memory

                    device = self._pin_memory_device or None
                    item = pin_memory(item, device) if device is not None else pin_memory(item)

                released_plain = False
                plain_lock = threading.Lock()

                def _release_permit_only(_ev: Any = None, _eid: int = item_epoch_id) -> None:
                    nonlocal released_plain
                    with plain_lock:
                        if released_plain:
                            return
                        released_plain = True
                    self._release_ring_permit(expected_epoch_id=_eid)

                if self._ring_yield_handle:
                    return (-1, item, _release_permit_only)
                self._pending_direct_release = _release_permit_only
                return item

            if self._pin_memory:
                from torch.utils.data._utils.pin_memory import pin_memory

                device = self._pin_memory_device or None
                item = pin_memory(item, device) if device is not None else pin_memory(item)
            return item

        self._epoch_finished = True
        with self._error_lock:
            err = self._worker_error
        if err is not None:
            self._raise_worker_error(err)

        if not self._persistent_workers:
            self._shutdown_workers()
        raise StopIteration

    def _abort_current_epoch(
        self,
        *,
        expected_epoch_id: int | None = None,
        wait_timeout_s: float | None = None,
    ) -> None:
        if expected_epoch_id is not None and expected_epoch_id != self._epoch_id:
            return
        if self._pending_direct_release is not None:
            cb = self._pending_direct_release
            self._pending_direct_release = None
            cb(None)
        if self._epoch_finished:
            return
        self._epoch_cancel_event.set()
        if self._ring is not None:
            self._wake_all_gate_waiters()
        for q in self._queues:
            self._drain_queue(q)
        self._wait_epoch_done(wait_timeout_s=wait_timeout_s)
        for q in self._queues:
            self._drain_queue(q)
        self._active_workers.clear()
        self._epoch_finished = True

    def _shutdown_workers(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._pending_direct_release is not None:
            cb = self._pending_direct_release
            self._pending_direct_release = None
            cb(None)
        self._epoch_cancel_event.set()
        self._stop_event.set()
        if self._ring is not None:
            self._wake_all_gate_waiters()
        for ev in self._epoch_events:
            ev.set()
        for q in self._queues:
            self._drain_queue(q)
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=5.0)
        for q in self._queues:
            self._drain_queue(q)
        self._threads.clear()
        self._active_workers.clear()
        if self._shared_reader is not None:
            readers = self._shared_reader if isinstance(self._shared_reader, list) else [self._shared_reader]
            for reader in readers:
                if reader is None:
                    continue
                with contextlib.suppress(Exception):
                    ldr = getattr(reader, "_item_loader", None)
                    if ldr is not None and hasattr(ldr, "_close_open_chunk"):
                        ldr._close_open_chunk()
            self._shared_reader = None
        self._epoch_finished = True
        finalizer = getattr(self, "_loader_finalizer", None)
        if finalizer is not None:
            finalizer.detach()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._shutdown_workers()


_NATIVE_BYTEORDERS = ("=", "|", "<" if sys.byteorder == "little" else ">")


def _fast_litdata_collate(items: list[Any]) -> Any:
    """Fast path for homogeneous numeric ``np.ndarray`` batches in threaded/in-process mode.

    Avoids per-item ``torch.as_tensor`` overhead inside PyTorch's ``default_collate``,
    which contends on internal C++/NumPy dispatch under free-threaded Python 3.14t.
    Produces an identical ``torch.Tensor`` and falls back to ``litdata_collate`` otherwise.
    """
    if items:
        first = items[0]
        if type(first) is np.ndarray:
            dtype = first.dtype
            if dtype.kind in ("b", "i", "u", "f", "c") and dtype.byteorder in _NATIVE_BYTEORDERS:
                shape = first.shape
                same = True
                for x in items:
                    if type(x) is not np.ndarray or x.shape != shape or x.dtype != dtype:
                        same = False
                        break
                if same:
                    with contextlib.suppress(Exception):
                        return torch.from_numpy(np.stack(items, axis=0))
    return litdata_collate(items)


def _iceoryx2_worker_entry(
    worker_id: int,
    num_workers: int,
    dataset: Any,
    batch_size: int,
    auto_collation: bool,
    drop_last: bool,
    collate_fn: Callable | None,
    worker_init_fn: Callable | None,
    channel_cfg: Any,
    has_custom_collate: bool = False,
) -> None:
    """Subprocess worker entry point for ``StreamingDataLoader(ipc_backend='iceoryx2')``."""
    from torch.utils.data._utils import worker as torch_worker

    from litdata.streaming.ipc_iceoryx2 import ChannelClosedError, Iceoryx2SPSCChannel

    info = torch_worker.WorkerInfo(id=worker_id, num_workers=num_workers, seed=torch.initial_seed(), dataset=dataset)
    torch_worker._worker_info = info
    if worker_init_fn is not None:
        worker_init_fn(worker_id)

    ch = Iceoryx2SPSCChannel.from_config(channel_cfg, role="producer")
    try:
        it = iter(dataset)
        use_fast_batch = auto_collation and it is dataset and type(dataset) is StreamingDataset
        if use_fast_batch:
            if not has_custom_collate and dataset._can_direct_tensor():
                next_tensor = dataset._next_batch_tensor
                while True:
                    try:
                        batch = next_tensor(batch_size, drop_last)
                    except StopIteration:
                        break
                    if not ch.send(batch):
                        return
            else:
                next_batch = dataset._next_batch
                while True:
                    try:
                        items = next_batch(batch_size, drop_last)
                    except StopIteration:
                        break
                    batch = collate_fn(items) if collate_fn is not None else items
                    if not ch.send(batch):
                        return
        elif auto_collation:
            while True:
                items = []
                for _ in range(batch_size):
                    try:
                        items.append(next(it))
                    except StopIteration:
                        break
                if not items or (drop_last and len(items) < batch_size):
                    break
                batch = collate_fn(items) if collate_fn is not None else items
                if not ch.send(batch):
                    return
        else:
            for item in it:
                out = collate_fn(item) if collate_fn is not None else item
                if not ch.send(out):
                    return
        ch.send_eof()
    except ChannelClosedError:
        return
    except BaseException as exc:
        with contextlib.suppress(Exception):
            ch.send_error(exc)
    finally:
        if hasattr(dataset, "_close_reader"):
            with contextlib.suppress(Exception):
                dataset._close_reader()
        elif isinstance(dataset, CombinedStreamingDataset):
            for child_ds in getattr(dataset, "_datasets", ()):
                if hasattr(child_ds, "_close_reader"):
                    with contextlib.suppress(Exception):
                        child_ds._close_reader()
        with contextlib.suppress(Exception):
            ch.close()


class _StreamingIceoryx2DataLoaderIter(_BaseDataLoaderIter):
    """Multiprocess iterator powered by ``iceoryx2`` lock-free shared-memory IPC."""

    def __init__(self, loader: "StreamingDataLoader") -> None:
        from litdata.streaming.ipc_iceoryx2 import Iceoryx2WorkerTransport

        super().__init__(loader)
        self._num_workers = int(loader.num_workers)
        self._batch_size = int(loader.batch_size or 1)
        self._auto_collation = bool(loader._auto_collation)
        self._drop_last = bool(loader.drop_last or getattr(loader.dataset, "drop_last", False))
        self._prefetch_factor = max(1, int(loader._prefetch_factor or 2))
        self._timeout = float(loader.timeout or 0.0)
        if getattr(loader, "_pinned_ring_size", 0) > 0:
            self._pin_memory = False
        self._cancel_event = threading.Event()
        self._shutdown = False
        self._last_worker_id: int = 0
        self._workers: list[Any] = []
        self._transport: Any = None

        if isinstance(loader.dataset, StreamingDataset):
            loader.dataset.prepare_shared_plan(self._num_workers, self._batch_size, keep_reader=False)
        elif isinstance(loader.dataset, CombinedStreamingDataset):
            loader.dataset.prepare_shared_plan(self._num_workers, self._batch_size, keep_reader=False)
            loader.dataset._ensure_cross_process_weights()

        buf_size = max(4, self._prefetch_factor + 2)
        self._transport = Iceoryx2WorkerTransport(
            num_workers=self._num_workers,
            buffer_size=buf_size,
            max_borrowed_samples=max(16, buf_size * 2),
            zero_copy=bool(getattr(loader, "_iceoryx2_zero_copy", False)),
            deterministic=True,
        )

        # Always use spawn (or explicit non-fork context) so iceoryx2 nodes remain fork-safe across epochs.
        mp_ctx = loader.multiprocessing_context
        ctx: Any
        if mp_ctx is None or _is_fork_context(mp_ctx):
            ctx = multiprocessing.get_context("spawn")
        elif isinstance(mp_ctx, str):
            ctx = multiprocessing.get_context(mp_ctx)
        else:
            ctx = mp_ctx

        # Start all worker processes BEFORE opening the parent consumer iceoryx2 Node.
        try:
            for worker_id in range(self._num_workers):
                cfg = self._transport.worker_config(worker_id)
                proc = ctx.Process(
                    target=_iceoryx2_worker_entry,
                    args=(
                        worker_id,
                        self._num_workers,
                        loader.dataset,
                        self._batch_size,
                        self._auto_collation,
                        self._drop_last,
                        loader.collate_fn,
                        loader.worker_init_fn,
                        cfg,
                        bool(getattr(loader, "_has_custom_collate", False)),
                    ),
                    daemon=True,
                )
                proc.start()
                self._workers.append(proc)

            self._transport.open_consumer()
            if loader.restore and loader._latest_worker_idx > 0:
                self._transport._cursor = loader._latest_worker_idx % self._num_workers
        except Exception:
            self._shutdown_workers()
            raise

    def _signal_cancel(self) -> None:
        """Cooperatively wake ``_next_data`` so a background prefetcher exits before shutdown."""
        self._cancel_event.set()

    def _next_data(self) -> Any:
        from litdata.streaming.ipc_iceoryx2 import EndOfStream

        total_timeout = self._timeout if self._timeout > 0 else 60.0
        deadline = time.monotonic() + total_timeout
        cancel_ev = self._cancel_event
        while True:
            if cancel_ev.is_set() or self._shutdown or self._transport is None:
                raise StopIteration
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(f"Iceoryx2DataLoader timed out after {total_timeout:.1f}s waiting for worker batch.")
            try:
                batch = self._transport.recv_next(timeout_s=min(remaining, 0.05))
                break
            except TimeoutError:
                if cancel_ev.is_set() or self._shutdown:
                    raise StopIteration from None
                crashed = [(p.pid, int(p.exitcode)) for p in self._workers if p.exitcode not in (0, None)]
                if crashed:
                    self._shutdown_workers()
                    raise RuntimeError(
                        "Iceoryx2 DataLoader worker process(es) exited unexpectedly: "
                        + ", ".join(f"pid={pid} exitcode={code}" for pid, code in crashed)
                    ) from None
                if self._workers and not any(p.is_alive() for p in self._workers):
                    batch = EndOfStream
                    break
        if cancel_ev.is_set():
            raise StopIteration
        if batch is EndOfStream:
            crashed = self._shutdown_workers(check_exitcodes=True)
            if crashed:
                raise RuntimeError(
                    "Iceoryx2 DataLoader worker process(es) exited unexpectedly: "
                    + ", ".join(f"pid={pid} exitcode={code}" for pid, code in crashed)
                )
            raise StopIteration
        last_wid = self._transport.last_worker_id
        self._last_worker_id = int(last_wid) if last_wid is not None else 0
        if self._pin_memory:
            from torch.utils.data._utils.pin_memory import pin_memory

            device = self._pin_memory_device or None
            batch = pin_memory(batch, device) if device is not None else pin_memory(batch)
        return batch

    def _shutdown_workers(self, *, check_exitcodes: bool = False) -> list[tuple[int | None, int]]:
        self._cancel_event.set()
        if self._shutdown:
            return []
        self._shutdown = True
        if self._transport is not None:
            with contextlib.suppress(Exception):
                self._transport.close()
            self._transport = None
        crashed: list[tuple[int | None, int]] = []
        for p in self._workers:
            with contextlib.suppress(Exception):
                p.join(timeout=3.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)
                if check_exitcodes and p.exitcode not in (0, None):
                    crashed.append((p.pid, int(p.exitcode)))
        self._workers.clear()
        return crashed

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._shutdown_workers()


class StreamingDataLoaderCollateFn:
    def __init__(
        self,
        collate_fn: Callable | None = None,
        *,
        shm_coalesce: bool = False,
        shm_coalesce_threshold_bytes: int = DEFAULT_SHM_COALESCE_THRESHOLD_BYTES,
    ) -> None:
        self.collate_fn = collate_fn or default_collate
        self.shm_coalesce = shm_coalesce
        self.shm_coalesce_threshold_bytes = shm_coalesce_threshold_bytes

    def __call__(self, items: list[Any]) -> Any:
        if len(items) > 0 and isinstance(items[0], dict) and __NUM_SAMPLES_YIELDED_KEY__ in items[0]:
            batch = self.collate_fn([item[__SAMPLES_KEY__] for item in items])
            out: dict[str, Any] = {
                __SAMPLES_KEY__: batch,
                __NUM_SAMPLES_YIELDED_KEY__: list(torch.tensor(items[-1][__NUM_SAMPLES_YIELDED_KEY__]).reshape(-1, 1)),
                **(
                    {__NUM_CYCLES_KEY__: list(torch.tensor(items[-1][__NUM_CYCLES_KEY__]).reshape(-1, 1))}
                    if __NUM_CYCLES_KEY__ in items[0]
                    else {}
                ),
            }
            elastic_iter = items[-1].get(__ELASTIC_ITER_KEY__)
            if elastic_iter is not None:
                out[__ELASTIC_STATE_KEY__] = elastic_iter.worker_elastic_snapshot()
            if self.shm_coalesce and torch.utils.data.get_worker_info() is not None:
                return maybe_coalesce_batch(out, threshold_bytes=self.shm_coalesce_threshold_bytes)
            return out

        batch = self.collate_fn(items)
        if self.shm_coalesce and torch.utils.data.get_worker_info() is not None:
            return maybe_coalesce_batch(batch, threshold_bytes=self.shm_coalesce_threshold_bytes)
        return batch


def _is_fork_context(multiprocessing_context: Any) -> bool:
    import multiprocessing as mp

    if multiprocessing_context is None:
        try:
            return mp.get_start_method(allow_none=False) == "fork"
        except Exception:
            return False

    if isinstance(multiprocessing_context, str):
        return multiprocessing_context == "fork"

    if hasattr(multiprocessing_context, "get_start_method"):
        try:
            return multiprocessing_context.get_start_method() == "fork"
        except Exception:
            return False

    if hasattr(multiprocessing_context, "start_method"):
        return multiprocessing_context.start_method == "fork"

    return False


def _has_parquet_loader(dataset: Any) -> bool:
    from litdata.streaming.dataset import StreamingDataset
    from litdata.streaming.item_loader import ParquetLoader

    if isinstance(dataset, StreamingDataset):
        return isinstance(dataset.item_loader, ParquetLoader)

    if hasattr(dataset, "_datasets") and isinstance(dataset._datasets, (list, tuple)):
        return any(_has_parquet_loader(d) for d in dataset._datasets)

    return False


class StreamingDataLoader(DataLoader):
    r"""The StreamingDataLoader combines a dataset and a sampler, and provides an iterable over the given dataset.

    The :class:`~litdata.streaming.dataloader.StreamingDataLoader` supports either a
    StreamingDataset and CombinedStreamingDataset datasets with single- or multi-process loading,
    customizing
    loading order and optional automatic batching (collation) and memory pinning.

    See :py:mod:`torch.utils.data` documentation page for more details.

    Args:
        dataset (Dataset): dataset from which to load the data.
        batch_size (int, optional): how many samples per batch to load
            (default: ``1``).
        shuffle (bool, optional): set to ``True`` to have the data reshuffled
            at every epoch (default: ``False``).
        num_workers (int, optional): how many subprocesses to use for data
            loading. ``0`` means that the data will be loaded in the main process.
            (default: ``0``)
        collate_fn (Callable, optional): merges a list of samples to form a
            mini-batch of Tensor(s).  Used when using batched loading from a
            map-style dataset.
        pin_memory (bool, optional): If ``True``, the data loader will copy Tensors
            into device/CUDA pinned memory before returning them.  If your data elements
            are a custom type, or your :attr:`collate_fn` returns a batch that is a custom type,
            see the example below.
        timeout (numeric, optional): if positive, the timeout value for collecting a batch
            from workers. Should always be non-negative. (default: ``0``)
        worker_init_fn (Callable, optional): If not ``None``, this will be called on each
            worker subprocess with the worker id (an int in ``[0, num_workers - 1]``) as
            input, after seeding and before data loading. (default: ``None``)
        multiprocessing_context (str or multiprocessing.context.BaseContext, optional): If
            ``None``, the default `multiprocessing context`_ of your operating system will
            be used. (default: ``None``)
        generator (torch.Generator, optional): If not ``None``, this RNG will be used
            by RandomSampler to generate random indexes and multiprocessing to generate
            ``base_seed`` for workers. (default: ``None``)
        prefetch_factor (int, optional, keyword-only arg): Number of batches loaded
            in advance by each worker. ``2`` means there will be a total of
            2 * num_workers batches prefetched across all workers. (default value depends
            on the set value for num_workers. If value of num_workers=0 default is ``None``.
            Otherwise, if value of ``num_workers > 0`` default is ``2``).
        persistent_workers (bool, optional): If ``True``, the data loader will not shut down
            the worker processes after a dataset has been consumed once. This allows to
            maintain the workers `Dataset` instances alive. (default: ``False``)
        pin_memory_device (str, optional): the device to :attr:`pin_memory` to if ``pin_memory`` is
            ``True``.
        profile_skip_batches (int): How many batches to skip before recording
        profile_batches (int, bool, optional): Whether to record data loading profile and generate a result.json file.
        profile_dir (int, bool,  optional): Where to store the recorded trace when profile_batches is enabled.
        profile_cprofile (bool, optional): Write stdlib cProfile stats for the main process and
            worker 0 (``cprofile_main.prof`` / ``cprofile_worker0.prof``). Cannot be combined
            with ``profile_batches`` (both use ``sys.setprofile``).
        pinned_ring_size (int, optional): Number of preallocated pinned host batch slots in a
            :class:`~litdata.streaming.pinned_ring.PinnedBatchRing` reused across batches to avoid
            per-batch pinning and CPU heap churn. Set to ``0`` to disable (default: ``0``).
            Requires an integer ``batch_size`` (auto-collation).
        prefetch_device (torch.device or str, optional): Target PyTorch device (e.g. ``"cuda"``,
            ``"cuda:0"``, ``"cpu"``) to asynchronously prefetch batches onto via
            :class:`~litdata.streaming.prefetch.AsyncCUDAPrefetcher` on a dedicated CUDA copy
            stream. Set to ``None`` to disable (default: ``None``).
        device_prefetch_depth (int, optional): Number of batches to prefetch ahead onto
            ``prefetch_device`` when ``prefetch_device`` is set (default: ``2``).

    """

    __doc__ = DataLoader.__doc__

    def __init__(
        self,
        dataset: StreamingDataset | _BaseStreamingDatasetWrapper,
        *args: Any,
        batch_size: int = 1,
        num_workers: int = 0,
        profile_batches: bool | int = False,
        profile_skip_batches: int = 0,
        profile_dir: str | None = None,
        profile_cprofile: bool = False,
        prefetch_factor: int | None = None,
        shuffle: bool | None = None,
        drop_last: bool | None = None,
        collate_fn: Callable | None = None,
        backend: Literal["process", "thread", "auto"] = "auto",
        shm_coalesce: bool | str = "auto",
        shm_coalesce_threshold_bytes: int = DEFAULT_SHM_COALESCE_THRESHOLD_BYTES,
        ipc_backend: Literal["auto", "shm", "iceoryx2", "pickle"] = "auto",
        iceoryx2_zero_copy: bool = False,
        pinned_ring_size: int = 0,
        prefetch_device: torch.device | str | None = None,
        device_prefetch_depth: int = 2,
        **kwargs: Any,
    ) -> None:  # pyright: ignore
        """Initialize a StreamingDataLoader.

        Args:
            dataset: Streaming dataset or wrapper to iterate over.
            *args: Positional arguments forwarded to :class:`torch.utils.data.DataLoader`.
            batch_size: Number of samples per batch (default: ``1``).
            num_workers: Number of worker processes or threads (default: ``0``).
            profile_batches: Enable viztracer profiling for the given number of batches or full run.
            profile_skip_batches: Number of batches to skip before starting viztracer profiling.
            profile_dir: Directory where profiling output files are written.
            profile_cprofile: Enable stdlib cProfile recording for main process and worker 0.
            prefetch_factor: Number of batches prefetched per worker.
            shuffle: Override shuffle setting on ``dataset`` if provided.
            drop_last: Override ``drop_last`` setting on ``dataset`` if provided.
            collate_fn: Optional custom batch collation callable.
            backend: Worker execution backend (``"process"``, ``"thread"``, or ``"auto"``).
            shm_coalesce: Coalesce tensor leaves into shared memory across process workers.
            shm_coalesce_threshold_bytes: Minimum batch byte size to trigger SHM coalescing.
            ipc_backend: Inter-process transport backend (``"auto"``, ``"shm"``, ``"iceoryx2"``, ``"pickle"``).
            iceoryx2_zero_copy: Return zero-copy shared-memory views when using ``ipc_backend="iceoryx2"``.
            pinned_ring_size: Number of preallocated pinned host batch slots in a
                :class:`~litdata.streaming.pinned_ring.PinnedBatchRing` reused across batches
                (``0`` disables the ring; requires a non-``None`` integer ``batch_size``).
            prefetch_device: Optional target PyTorch device (e.g. ``"cuda"``, ``"cuda:0"``, ``"cpu"``)
                for asynchronous H2D prefetching via :class:`~litdata.streaming.prefetch.AsyncCUDAPrefetcher`.
            device_prefetch_depth: Number of batches to prefetch ahead onto ``prefetch_device`` (default: ``2``).
            **kwargs: Additional keyword arguments forwarded to :class:`torch.utils.data.DataLoader`.
        """
        if backend not in ("process", "thread", "auto"):
            raise ValueError(f"`backend` must be one of 'process', 'thread', or 'auto', got {backend!r}.")

        if pinned_ring_size < 0:
            raise ValueError(f"`pinned_ring_size` must be >= 0, got {pinned_ring_size!r}.")

        if pinned_ring_size > 0 and batch_size is None:
            raise ValueError("`pinned_ring_size > 0` requires a non-None integer `batch_size` (auto-collation).")

        if device_prefetch_depth < 1:
            raise ValueError(f"`device_prefetch_depth` must be >= 1, got {device_prefetch_depth!r}.")

        parsed_prefetch_device: torch.device | None = None
        if prefetch_device is not None:
            try:
                parsed_prefetch_device = torch.device(prefetch_device)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"Invalid `prefetch_device`: {prefetch_device!r}.") from exc
            if parsed_prefetch_device.type == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        f"`prefetch_device={prefetch_device!r}` requested CUDA, but CUDA is not available."
                    )
                if parsed_prefetch_device.index is not None:
                    dev_count = torch.cuda.device_count()
                    if not (0 <= parsed_prefetch_device.index < dev_count):
                        raise ValueError(
                            f"`prefetch_device={prefetch_device!r}` index {parsed_prefetch_device.index} is out of "
                            f"range for {dev_count} available CUDA device(s)."
                        )

        if not (isinstance(shm_coalesce, bool) or shm_coalesce == "auto"):
            raise ValueError(f"`shm_coalesce` must be True, False, or 'auto', got {shm_coalesce!r}.")

        if ipc_backend not in ("auto", "shm", "iceoryx2", "pickle"):
            raise ValueError(
                f"`ipc_backend` must be one of 'auto', 'shm', 'iceoryx2', or 'pickle', got {ipc_backend!r}."
            )

        if shm_coalesce_threshold_bytes < 0:
            raise ValueError(f"`shm_coalesce_threshold_bytes` must be >= 0, got {shm_coalesce_threshold_bytes!r}.")

        if not isinstance(dataset, (StreamingDataset, _BaseStreamingDatasetWrapper)):
            raise RuntimeError(
                "The provided dataset should be either an instance of StreamingDataset, CombinedStreamingDataset or "
                f"ParallelStreamingDataset. Found {dataset}."
            )

        if backend == "auto":
            gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
            resolved_backend: Literal["process", "thread"] = (
                "thread"
                if (not gil_enabled and isinstance(dataset, (StreamingDataset, CombinedStreamingDataset)))
                else "process"
            )
        else:
            resolved_backend = backend

        use_iceoryx2 = ipc_backend == "iceoryx2" and resolved_backend == "process" and num_workers > 0
        if use_iceoryx2:
            from litdata.streaming.ipc_iceoryx2 import is_iceoryx2_available

            if not is_iceoryx2_available():
                raise ImportError(
                    "ipc_backend='iceoryx2' requires `iceoryx2` and `msgpack`. "
                    "Install with `pip install iceoryx2 msgpack`."
                )

        if (
            resolved_backend == "process"
            and num_workers > 0
            and not use_iceoryx2
            and _is_fork_context(kwargs.get("multiprocessing_context"))
            and _has_parquet_loader(dataset)
        ):
            raise RuntimeError(
                "The `ParquetLoader` uses Polars, which is not compatible with the `fork` multiprocessing context "
                "used by PyTorch's DataLoader on Linux. Using `fork` will cause deadlocks due to Polars' "
                "internal thread pool. Please pass `multiprocessing_context='spawn'` (or 'forkserver') to "
                "`StreamingDataLoader`. Check thread: https://github.com/Lightning-AI/litData/issues/823"
            )

        if shuffle is not None:
            dataset.set_shuffle(shuffle)

        if drop_last is not None:
            dataset.set_drop_last(drop_last)

        posix = getattr(dataset, "posix_fast", None)
        if posix is not None and num_workers > 0:
            if resolved_backend == "process":
                capped = posix_max_data_workers(requested=num_workers)
                if capped < num_workers:
                    logger.warning(
                        "POSIX-fast: reducing num_workers %s → %s so worker RSS fits MemAvailable "
                        "(set LITDATA_POSIX_MAX_WORKERS=0 to disable).",
                        num_workers,
                        capped,
                    )
                    num_workers = capped
            raise_nofile_limit()

        dataset.set_batch_size(batch_size)
        dataset.set_num_workers(num_workers)

        shuffle = None

        if profile_batches and profile_cprofile:
            raise ValueError(
                "`profile_batches` (viztracer) and `profile_cprofile` both install a profiler; enable only one of them."
            )

        if profile_batches and not _VIZ_TRACKER_AVAILABLE:
            raise ModuleNotFoundError("To use profile_batches, viztracer is required. Run `pip install viztracer`")

        if profile_batches and num_workers == 0:
            raise ValueError("Profiling is supported only with num_workers >= 1.")

        shm_auto_supported = sys.platform == "linux" and os.path.isdir("/dev/shm")  # noqa: S108
        shm_active = (
            num_workers > 0
            and resolved_backend == "process"
            and not use_iceoryx2
            and ipc_backend != "pickle"
            and (shm_coalesce is True or (shm_coalesce == "auto" and shm_auto_supported))
        )

        has_custom_collate = collate_fn is not None
        if collate_fn is None:
            collate_fn = (
                _fast_litdata_collate if (resolved_backend == "thread" or num_workers == 0) else litdata_collate
            )
        collate_fn = StreamingDataLoaderCollateFn(
            collate_fn,
            shm_coalesce=shm_active,
            shm_coalesce_threshold_bytes=shm_coalesce_threshold_bytes,
        )

        self._backend_arg = backend
        self._resolved_backend: Literal["process", "thread"] = resolved_backend
        self._ipc_backend_arg = ipc_backend
        self._use_iceoryx2 = use_iceoryx2
        self._iceoryx2_zero_copy = bool(iceoryx2_zero_copy)
        self._shm_coalesce_active = shm_active
        self._shm_coalesce_threshold_bytes = shm_coalesce_threshold_bytes
        self._has_custom_collate = has_custom_collate
        self._pinned_ring_size = int(pinned_ring_size)
        self._prefetch_device: torch.device | None = parsed_prefetch_device
        self._device_prefetch_depth = int(device_prefetch_depth)
        self._target_cuda_device: int | None = None
        self._consumer_ring: PinnedBatchRing | None = None
        self._consumer_ring_unsupported = False
        self._zero_worker_dataset_state: dict[str, Any] | None = None

        self.current_epoch = 0
        self.batch_size = batch_size
        self.num_workers = num_workers
        self._profile_batches = profile_batches
        self._profile_skip_batches = profile_skip_batches
        self._profile_dir = profile_dir
        self._profile_cprofile = profile_cprofile
        self._cprofile_main: cProfile.Profile | None = None
        self._num_samples_yielded_streaming = 0
        self._num_samples_yielded_wrapper: dict[int, list[int]] = {}
        self._elastic_worker_states: dict[int, dict[str, Any]] = {}
        self._restored_elastic_state: dict[str, Any] | None = None
        self._num_cycles: dict[int, list[int]] = {}
        self.rng_state: Any | None = None
        self._resume_worker_idx = 0
        self._worker_idx_iter: Any | None = None
        self._latest_worker_idx = 0
        self.restore = False
        self._prefetch_factor = (2 if num_workers > 0 else None) if prefetch_factor is None else prefetch_factor

        # When PinnedBatchRing manages pinned host buffers in the consumer (non-thread backend or num_workers == 0),
        # suppress PyTorch's redundant pin_memory thread/copy so batches are not double-pinned into separate buffers.
        super_kwargs = dict(kwargs)
        if self._pinned_ring_size > 0 and (resolved_backend != "thread" or num_workers == 0):
            super_kwargs["pin_memory"] = False
        if resolved_backend == "process" and num_workers > 0:
            super_kwargs["worker_init_fn"] = _LitDataProcessWorkerInit(num_workers, super_kwargs.get("worker_init_fn"))

        eff_drop_last = bool(drop_last) if drop_last is not None else bool(getattr(dataset, "drop_last", False))
        super().__init__(
            dataset,
            *args,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=eff_drop_last,
            prefetch_factor=self._prefetch_factor,
            collate_fn=collate_fn,
            **super_kwargs,
        )  # type: ignore

    @property
    def backend(self) -> Literal["process", "thread"]:
        return self._resolved_backend

    def _resolve_target_cuda_device(self) -> int | None:
        """Resolve the target CUDA device index on the main thread when entering ``__iter__``."""
        if (
            self._prefetch_device is None
            and self._pinned_ring_size <= 0
            and not self.pin_memory
            and not self.pin_memory_device
        ):
            return None
        if not torch.cuda.is_available():
            return None
        if self._prefetch_device is not None and self._prefetch_device.type == "cuda":
            if self._prefetch_device.index is not None:
                return int(self._prefetch_device.index)
            return int(torch.cuda.current_device())
        if self.pin_memory_device:
            with contextlib.suppress(TypeError, ValueError, RuntimeError):
                pm_dev = torch.device(self.pin_memory_device)
                if pm_dev.type == "cuda":
                    if pm_dev.index is not None:
                        return int(pm_dev.index)
                    if torch.cuda.is_initialized():
                        return int(torch.cuda.current_device())
        if torch.cuda.is_initialized():
            return int(torch.cuda.current_device())
        return None

    def _reset_worker_cycle(self, start: int) -> None:
        self._latest_worker_idx = start
        self._worker_idx_iter = cycle(range(self.num_workers or 1))
        for _ in range(start):
            next(self._worker_idx_iter)

    def __iter__(self) -> Any:
        if (
            isinstance(self.dataset, ParallelStreamingDataset)
            and self.dataset.is_cycling()
            and self.dataset.resume
            and self.current_epoch != 0
        ):
            # For cycling ParallelStreamingDataset with resume=True, we maintain dataset position across epochs
            # instead of resetting to index 0. This block handles two scenarios:
            # 1. Automatic epoch transitions: When `self.restore` is False, we persist the current state via
            #    load_state_dict() to continue from where we left off, then increment the epoch.
            # 2. Manual checkpoint resume: When `self.restore` is True (set by an explicit load_state_dict() call),
            #    we skip re-saving state since the position was already restored from the checkpoint.
            # In both cases, we clear `self.restore` to ensure subsequent epochs trigger automatic state persistence.
            if not self.restore:
                self.load_state_dict(self.state_dict())
                self.current_epoch += 1
            self.restore = False
        elif not self.restore:
            self._reset_worker_cycle(0)
            self._num_samples_yielded_wrapper = {}
            self._elastic_worker_states = {}
            self._restored_elastic_state = None
            self._num_samples_yielded_streaming = 0
            self._num_cycles = {}
            self.dataset.reset_state_dict()
            self.current_epoch += 1

        self._zero_worker_dataset_state = None
        target_cuda_dev = self._resolve_target_cuda_device()
        self._target_cuda_device = target_cuda_dev

        self.dataset.set_epoch(self.current_epoch)
        remaining_batches = None
        if self.restore and isinstance(self.dataset, StreamingDataset) and self.dataset._elastic_drop_first is None:
            assert self.batch_size
            # An early break replays the same checkpoint. Restart both the count and the worker order.
            self._reset_worker_cycle(self._resume_worker_idx)
            if self.dataset._state_dict:
                self._num_samples_yielded_streaming = self.dataset._state_dict["num_samples_yielded"]
            # Workers can have different partial tails. Count the batches left in each worker's actual
            # replay plan, independently of the shape returned by collate_fn.
            offsets = _replay_sampling(self._num_samples_yielded_streaming, self.batch_size, self.num_workers or 1)
            remaining_batches = self.dataset._backend.get_num_batches(
                self.num_workers, self.batch_size, worker_offsets=offsets
            )

        infer_batch_size = _infer_batch_sample_count
        if self._has_custom_collate:
            infer_batch_size = partial(_infer_batch_sample_count, custom_collate=True)
        worker_idx_iter = self._worker_idx_iter

        def _record_streaming_batch(batch_n: int) -> None:
            nonlocal remaining_batches
            self._latest_worker_idx = next(worker_idx_iter)  # type: ignore
            self._num_samples_yielded_streaming += batch_n
            # Length-aware consumers can stop at the final yield without requesting StopIteration.
            if remaining_batches is not None:
                remaining_batches -= 1
                if remaining_batches == 0:
                    self.restore = False

        emit_trace("dataloader", "B", CAT_EPOCH, epoch=self.current_epoch)
        batch_idx = 0
        if self._profile_cprofile and self.num_workers == 0:
            self._cprofile_main = cProfile.Profile()
            self._cprofile_main.enable()

        base_iter: Any = None
        thread_epoch_id: int | None = None
        prefetch_iter: Any = None
        try:
            if self._pinned_ring_size > 0 or self._prefetch_device is not None:
                is_streaming_ds = isinstance(self.dataset, StreamingDataset)
                if not is_streaming_ds:
                    self.dataset._set_use_streaming_dataloader(True)
                bs = int(self.batch_size or 1)
                timing = StreamingTimingStats.instance()
                trace_on = bool(os.environ.get("LITDATA_TRACE"))
                base_iter = super().__iter__()
                is_threaded = isinstance(base_iter, _StreamingThreadedDataLoaderIter)
                if is_threaded:
                    thread_epoch_id = base_iter._epoch_id
                threaded_ring_active = is_threaded and base_iter._ring is not None
                if threaded_ring_active:
                    base_iter._ring_yield_handle = True
                consumer_ring_active = self._pinned_ring_size > 0 and not threaded_ring_active
                if consumer_ring_active:
                    if self._consumer_ring is None:
                        self._consumer_ring = PinnedBatchRing(
                            self._pinned_ring_size,
                            pin_memory=True,
                            pin_memory_device=self.pin_memory_device,
                            cuda_device=target_cuda_dev,
                        )
                    else:
                        self._consumer_ring.reset_for_new_epoch()

                def _split_wrapper(raw_batch: Any) -> tuple[Any, dict[str, Any] | None]:
                    if not is_streaming_ds and isinstance(raw_batch, dict) and __NUM_SAMPLES_YIELDED_KEY__ in raw_batch:
                        meta = {k: v for k, v in raw_batch.items() if k != __SAMPLES_KEY__}
                        return raw_batch[__SAMPLES_KEY__], meta
                    return raw_batch, None

                use_prefetch = self._prefetch_device is not None

                def _apply_consumer_state(
                    worker_id: int | None, wrapper_meta: dict[str, Any] | None, batch_n: int = bs
                ) -> None:
                    if is_streaming_ds:
                        _record_streaming_batch(batch_n)
                        return
                    self._latest_worker_idx = (
                        worker_id if worker_id is not None else next(self._worker_idx_iter)  # type: ignore
                    )
                    if wrapper_meta is not None:
                        self._num_samples_yielded_wrapper[self._latest_worker_idx] = [
                            sample[-1].item() if bs > 1 else sample.item()
                            for sample in wrapper_meta[__NUM_SAMPLES_YIELDED_KEY__]
                        ]
                        if __ELASTIC_STATE_KEY__ in wrapper_meta:
                            self._elastic_worker_states[self._latest_worker_idx] = wrapper_meta[__ELASTIC_STATE_KEY__]
                        if __NUM_CYCLES_KEY__ in wrapper_meta:
                            self._num_cycles[self._latest_worker_idx] = [
                                cycle[-1].item() if bs > 1 else cycle.item()
                                for cycle in wrapper_meta[__NUM_CYCLES_KEY__]
                            ]
                            if not (self.num_workers == 0 and use_prefetch):
                                self.dataset.update_epoch_counters(self._num_cycles[self._latest_worker_idx])

                if use_prefetch:
                    assert self._prefetch_device is not None
                    prefetch_device = (
                        torch.device("cuda", target_cuda_dev)
                        if self._prefetch_device.type == "cuda" and target_cuda_dev is not None
                        else self._prefetch_device
                    )
                    prefetch_is_cpu = prefetch_device.type == "cpu"
                    meta_q: deque[tuple[int | None, dict[str, Any] | None, dict[str, Any] | None, int]] = deque()
                    ring_aware = threaded_ring_active or consumer_ring_active

                    cancel_fn: Callable[[], None] | None = None
                    if isinstance(base_iter, _StreamingThreadedDataLoaderIter):
                        _tid = thread_epoch_id
                        _bit = base_iter

                        def _cancel_threaded() -> None:
                            _bit._signal_cancel(expected_epoch_id=_tid)

                        cancel_fn = _cancel_threaded
                    elif isinstance(
                        base_iter, (_StreamingIceoryx2DataLoaderIter, _StreamingMultiProcessingDataLoaderIter)
                    ):
                        cancel_fn = base_iter._signal_cancel

                    fed_samples_streaming = self._num_samples_yielded_streaming
                    fed_wrapper_samples: dict[int, list[int]] = deepcopy(self._num_samples_yielded_wrapper)
                    fed_num_cycles: dict[int, list[int]] = deepcopy(self._num_cycles)

                    def _capture_zero_worker_state(
                        wrapper_meta: dict[str, Any] | None, batch_n: int = bs
                    ) -> dict[str, Any] | None:
                        nonlocal fed_samples_streaming
                        if self.num_workers != 0:
                            return None
                        if is_streaming_ds:
                            fed_samples_streaming += batch_n
                            return _snapshot_dataset_state_preserving_loaded(
                                self.dataset,
                                lambda: self.dataset.state_dict(fed_samples_streaming, self.num_workers, bs),
                            )
                        if wrapper_meta is not None:
                            fed_wrapper_samples[0] = [
                                sample[-1].item() if bs > 1 else sample.item()
                                for sample in wrapper_meta[__NUM_SAMPLES_YIELDED_KEY__]
                            ]
                            if __NUM_CYCLES_KEY__ in wrapper_meta:
                                fed_num_cycles[0] = [
                                    cycle_v[-1].item() if bs > 1 else cycle_v.item()
                                    for cycle_v in wrapper_meta[__NUM_CYCLES_KEY__]
                                ]
                                self.dataset.update_epoch_counters(fed_num_cycles[0])
                        if isinstance(self.dataset, CombinedStreamingDataset):
                            if getattr(self.dataset, "_num_lanes", None) is not None:
                                return _snapshot_dataset_state_preserving_loaded(
                                    self.dataset,
                                    lambda: self.dataset.elastic_state_dict(self.num_workers, bs),
                                )
                            fed_num_samples = [0 for _ in range(len(self.dataset._datasets))]
                            for w_idx in fed_wrapper_samples:
                                for d_idx, samples_y in enumerate(fed_wrapper_samples[w_idx]):
                                    fed_num_samples[d_idx] += samples_y
                            return _snapshot_dataset_state_preserving_loaded(
                                self.dataset,
                                lambda: self.dataset.state_dict(self.num_workers, bs, fed_num_samples),
                            )
                        if isinstance(self.dataset, ParallelStreamingDataset):
                            fed_num_samples, _ = self.dataset.get_num_samples_yielded(
                                fed_wrapper_samples, fed_num_cycles
                            )
                            return _snapshot_dataset_state_preserving_loaded(
                                self.dataset,
                                lambda: self.dataset.state_dict(self.num_workers, bs, fed_num_samples),
                            )
                        return None

                    def _feed_prefetcher() -> Any:
                        if threaded_ring_active:
                            for slot_idx, raw_batch, release_cb in base_iter:
                                wid = base_iter._last_worker_id
                                sample_batch, wrapper_meta = _split_wrapper(raw_batch)
                                raw_batch = None
                                batch_n = infer_batch_size(sample_batch, bs) if is_streaming_ds else bs
                                meta_q.append((wid, wrapper_meta, None, batch_n))
                                yield (slot_idx, sample_batch, release_cb)
                                sample_batch = None
                                release_cb = None
                        elif consumer_ring_active:
                            c_ring = self._consumer_ring
                            assert c_ring is not None
                            consumer_copy_failures = 0
                            for raw_batch in base_iter:
                                wid = (
                                    base_iter._last_worker_id
                                    if isinstance(
                                        base_iter, (_StreamingIceoryx2DataLoaderIter, _StreamingThreadedDataLoaderIter)
                                    )
                                    else None
                                )
                                sample_batch, wrapper_meta = _split_wrapper(raw_batch)
                                raw_batch = None
                                batch_n = infer_batch_size(sample_batch, bs) if is_streaming_ds else bs
                                ds_state = _capture_zero_worker_state(wrapper_meta, batch_n)
                                meta_q.append((wid, wrapper_meta, ds_state, batch_n))
                                if self._consumer_ring_unsupported or not c_ring.initialized:
                                    if not self._consumer_ring_unsupported and not c_ring.ensure_initialized_from_batch(
                                        sample_batch, bs
                                    ):
                                        self._consumer_ring_unsupported = True
                                    yield (-1, sample_batch, lambda _ev=None: None)
                                    sample_batch = None
                                else:
                                    s_idx, s_gen, slot = c_ring.acquire_for_write_with_generation(
                                        check_aliases=prefetch_is_cpu
                                    )
                                    try:
                                        view, ok = copy_batch_into_slot(slot, sample_batch)
                                    except BaseException:
                                        slot = None
                                        c_ring.release_for_generation(s_idx, s_gen, None)
                                        raise
                                    slot = None
                                    if ok:
                                        consumer_copy_failures = 0
                                        cb = c_ring.make_release_callback(s_idx, generation=s_gen)
                                        sample_batch = None
                                        yield (s_idx, view, cb)
                                        view = None
                                        cb = None
                                    else:
                                        consumer_copy_failures += 1
                                        if consumer_copy_failures >= 2:
                                            self._consumer_ring_unsupported = True
                                        c_ring.release_for_generation(s_idx, s_gen, None)
                                        view = None
                                        yield (-1, sample_batch, lambda _ev=None: None)
                                        sample_batch = None
                        else:
                            for raw_batch in base_iter:
                                wid = (
                                    base_iter._last_worker_id
                                    if isinstance(
                                        base_iter, (_StreamingIceoryx2DataLoaderIter, _StreamingThreadedDataLoaderIter)
                                    )
                                    else None
                                )
                                sample_batch, wrapper_meta = _split_wrapper(raw_batch)
                                raw_batch = None
                                batch_n = infer_batch_size(sample_batch, bs) if is_streaming_ds else bs
                                ds_state = _capture_zero_worker_state(wrapper_meta, batch_n)
                                meta_q.append((wid, wrapper_meta, ds_state, batch_n))
                                yield sample_batch
                                sample_batch = None

                    active_prefetcher = AsyncCUDAPrefetcher(
                        _feed_prefetcher(),
                        device=prefetch_device,
                        prefetch_depth=self._device_prefetch_depth,
                        ring_aware=ring_aware,
                        cancel_fn=cancel_fn,
                        defer_non_cuda_release=self._pinned_ring_size >= 2,
                    )
                    prefetch_iter = iter(active_prefetcher)
                    for gpu_batch in prefetch_iter:
                        wid, wrapper_meta, ds_state, batch_n = meta_q.popleft()
                        if trace_on:
                            emit_trace("batch", "B", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                        t0 = timing.start() if timing.enabled else 0.0
                        _apply_consumer_state(wid, wrapper_meta, batch_n)
                        if self.num_workers == 0:
                            self._zero_worker_dataset_state = ds_state
                        if timing.enabled:
                            timing.record("dataloader_yield_s", t0)
                        yield gpu_batch
                        gpu_batch = None
                        if trace_on:
                            emit_trace("batch", "E", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                            batch_idx += 1
                else:
                    # CPU-only pinned ring path (no prefetch_device).
                    defer_release = self._pinned_ring_size >= 2
                    prev_release: Callable[[Any], None] | None = None
                    cur_release: Callable[[Any], None] | None = None
                    raw_batch = None
                    sample_batch = None
                    out_batch: Any = None
                    view: Any = None
                    try:
                        if threaded_ring_active:
                            for _slot_idx, raw_batch, release_cb in base_iter:
                                cur_release = release_cb
                                release_cb = None
                                wid = base_iter._last_worker_id
                                sample_batch, wrapper_meta = _split_wrapper(raw_batch)
                                raw_batch = None
                                if trace_on:
                                    emit_trace("batch", "B", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                                t0 = timing.start() if timing.enabled else 0.0
                                _apply_consumer_state(
                                    wid,
                                    wrapper_meta,
                                    infer_batch_size(sample_batch, bs) if is_streaming_ds else bs,
                                )
                                if timing.enabled:
                                    timing.record("dataloader_yield_s", t0)
                                yield sample_batch
                                sample_batch = None
                                if defer_release:
                                    if prev_release is not None:
                                        prev_release(None)
                                        prev_release = None
                                    prev_release = cur_release
                                    cur_release = None
                                elif cur_release is not None:
                                    cur_release(None)
                                    cur_release = None
                                if trace_on:
                                    emit_trace("batch", "E", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                                    batch_idx += 1
                        else:
                            c_ring = self._consumer_ring
                            consumer_copy_failures = 0
                            for raw_batch in base_iter:
                                wid = (
                                    base_iter._last_worker_id
                                    if isinstance(
                                        base_iter, (_StreamingIceoryx2DataLoaderIter, _StreamingThreadedDataLoaderIter)
                                    )
                                    else None
                                )
                                sample_batch, wrapper_meta = _split_wrapper(raw_batch)
                                raw_batch = None
                                out_batch = sample_batch
                                cur_release = None
                                if c_ring is not None:
                                    if self._consumer_ring_unsupported or not c_ring.initialized:
                                        if (
                                            not self._consumer_ring_unsupported
                                            and not c_ring.ensure_initialized_from_batch(sample_batch, bs)
                                        ):
                                            self._consumer_ring_unsupported = True
                                    else:
                                        s_idx, s_gen, slot = c_ring.acquire_for_write_with_generation(
                                            check_aliases=True
                                        )
                                        try:
                                            view, ok = copy_batch_into_slot(slot, sample_batch)
                                        except BaseException:
                                            slot = None
                                            c_ring.release_for_generation(s_idx, s_gen, None)
                                            raise
                                        slot = None
                                        if ok:
                                            consumer_copy_failures = 0
                                            out_batch = view
                                            cur_release = c_ring.make_release_callback(s_idx, generation=s_gen)
                                        else:
                                            consumer_copy_failures += 1
                                            if consumer_copy_failures >= 2:
                                                self._consumer_ring_unsupported = True
                                            c_ring.release_for_generation(s_idx, s_gen, None)
                                        view = None
                                sample_batch = None
                                if trace_on:
                                    emit_trace("batch", "B", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                                t0 = timing.start() if timing.enabled else 0.0
                                _apply_consumer_state(
                                    wid,
                                    wrapper_meta,
                                    infer_batch_size(out_batch, bs) if is_streaming_ds else bs,
                                )
                                if timing.enabled:
                                    timing.record("dataloader_yield_s", t0)
                                yield out_batch
                                out_batch = None
                                if defer_release:
                                    if prev_release is not None:
                                        prev_release(None)
                                        prev_release = None
                                    prev_release = cur_release
                                    cur_release = None
                                elif cur_release is not None:
                                    cur_release(None)
                                    cur_release = None
                                if trace_on:
                                    emit_trace("batch", "E", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                                    batch_idx += 1
                    finally:
                        raw_batch = None
                        sample_batch = None
                        out_batch = None
                        view = None
                        if cur_release is not None:
                            cur_release(None)
                            cur_release = None
                        if prev_release is not None:
                            prev_release(None)
                            prev_release = None
            elif isinstance(self.dataset, StreamingDataset):
                assert self.batch_size
                timing = StreamingTimingStats.instance()
                base_iter = super().__iter__()
                if isinstance(base_iter, _StreamingThreadedDataLoaderIter):
                    thread_epoch_id = base_iter._epoch_id
                if not timing.enabled and not os.environ.get("LITDATA_TRACE"):
                    bs = self.batch_size
                    for batch in base_iter:
                        _record_streaming_batch(infer_batch_size(batch, bs))
                        yield batch
                else:
                    for batch in base_iter:
                        emit_trace("batch", "B", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                        t0 = timing.start()
                        _record_streaming_batch(infer_batch_size(batch, self.batch_size))
                        timing.record("dataloader_yield_s", t0)
                        yield batch
                        emit_trace("batch", "E", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                        batch_idx += 1
            else:
                self.dataset._set_use_streaming_dataloader(True)
                assert self.batch_size
                # TODO: Inject a custom collate function to avoid collating the __NUM_SAMPLES_YIELDED__ key
                base_iter = super().__iter__()
                if isinstance(base_iter, _StreamingThreadedDataLoaderIter):
                    thread_epoch_id = base_iter._epoch_id
                for batch in base_iter:
                    emit_trace("batch", "B", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                    if isinstance(base_iter, (_StreamingIceoryx2DataLoaderIter, _StreamingThreadedDataLoaderIter)):
                        self._latest_worker_idx = base_iter._last_worker_id
                    else:
                        self._latest_worker_idx = next(self._worker_idx_iter)  # type: ignore
                    if isinstance(batch, dict) and __NUM_SAMPLES_YIELDED_KEY__ in batch:
                        self._num_samples_yielded_wrapper[self._latest_worker_idx] = [
                            sample[-1].item() if self.batch_size > 1 else sample.item()
                            for sample in batch[__NUM_SAMPLES_YIELDED_KEY__]
                        ]

                        if __ELASTIC_STATE_KEY__ in batch:
                            self._elastic_worker_states[self._latest_worker_idx] = batch[__ELASTIC_STATE_KEY__]

                        if __NUM_CYCLES_KEY__ in batch:
                            self._num_cycles[self._latest_worker_idx] = [
                                cycle[-1].item() if self.batch_size > 1 else cycle.item()
                                for cycle in batch[__NUM_CYCLES_KEY__]
                            ]
                            self.dataset.update_epoch_counters(self._num_cycles[self._latest_worker_idx])

                        yield batch[__SAMPLES_KEY__]
                    else:
                        yield batch
                    emit_trace("batch", "E", CAT_BATCH, batch=batch_idx, epoch=self.current_epoch)
                    batch_idx += 1

            # Keep this out of finally: a genuine early break must allow replay from the loaded checkpoint.
            emit_trace("dataloader", "E", CAT_EPOCH, epoch=self.current_epoch)
            self._zero_worker_dataset_state = None
            self.restore = False
        finally:
            if isinstance(base_iter, _StreamingThreadedDataLoaderIter) and prefetch_iter is not None:
                base_iter._signal_cancel(expected_epoch_id=thread_epoch_id)
            if prefetch_iter is not None:
                close_fn = getattr(prefetch_iter, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
            if isinstance(base_iter, _StreamingThreadedDataLoaderIter):
                if self.persistent_workers:
                    base_iter._abort_current_epoch(expected_epoch_id=thread_epoch_id)
                else:
                    base_iter._shutdown_workers()
            elif isinstance(base_iter, _StreamingIceoryx2DataLoaderIter) or (
                isinstance(base_iter, _StreamingMultiProcessingDataLoaderIter) and not self.persistent_workers
            ):
                base_iter._shutdown_workers()
            if self.num_workers == 0:
                if hasattr(self.dataset, "_close_reader"):
                    with contextlib.suppress(Exception):
                        self.dataset._close_reader()
                elif isinstance(self.dataset, CombinedStreamingDataset):
                    for child_ds in getattr(self.dataset, "_datasets", ()):
                        if hasattr(child_ds, "_close_reader"):
                            with contextlib.suppress(Exception):
                                child_ds._close_reader()
            self._dump_cprofile_main()

    def _dump_cprofile_main(self) -> None:
        """Flush the in-process cProfile started for ``num_workers == 0``."""
        profiler = self._cprofile_main
        if profiler is None:
            return
        self._cprofile_main = None
        _dump_cprofile(profiler, os.path.join(_cprofile_output_dir(self._profile_dir), _CPROFILE_MAIN_STEM))

    def __len__(self) -> int:
        if self._dataset_kind == _DatasetKind.Iterable:
            length = self._IterableDataset_len_called = self.dataset.get_len(self.num_workers, self.batch_size)
            if self.batch_size is not None:  # IterableDataset doesn't allow custom sampler or batch_sampler
                if isinstance(self.dataset, StreamingDataset):
                    return self.dataset._get_num_batches(self.num_workers, self.batch_size)
                from math import ceil

                return length // self.batch_size if self.drop_last else ceil(length / self.batch_size)
            return length
        return len(self._index_sampler)

    def state_dict(self) -> dict[str, Any]:
        if isinstance(self.dataset, StreamingDataset):
            assert self.batch_size
            if (
                self.restore
                and self._zero_worker_dataset_state is None
                and self.dataset._state_dict
                and self.dataset._state_dict["num_samples_yielded"] != self._num_samples_yielded_streaming
            ):
                # Saving moves the replay position. The next replay must start on the matching worker.
                self._resume_worker_idx = self._latest_worker_idx + 1
            ds_state = (
                deepcopy(self._zero_worker_dataset_state)
                if self._zero_worker_dataset_state is not None
                else self.dataset.state_dict(self._num_samples_yielded_streaming, self.num_workers, self.batch_size)
            )
            return {
                "dataset": ds_state,
                "current_epoch": self.current_epoch,
                "num_samples_yielded": self._num_samples_yielded_streaming,
                "latest_worker_idx": self._latest_worker_idx,
            }

        if isinstance(self.dataset, CombinedStreamingDataset):
            ws = self.dataset._get_weight_scheduler()
            ws_state = ws.state_dict() if ws is not None else None
            if getattr(self.dataset, "_num_lanes", None) is not None:
                assert self.batch_size
                candidates: list[dict[str, Any]] = []
                if self._restored_elastic_state:
                    candidates.append(self._restored_elastic_state)
                if self._elastic_worker_states:
                    candidates.extend(self._elastic_worker_states.values())
                if candidates:
                    ds_state = CombinedStreamingDataset.merge_elastic_state_dicts(candidates)
                    ds_state["current_epoch"] = self.current_epoch
                    # Ensure main-process live weights & attached WeightScheduler state override worker copies.
                    if self.dataset._live_target_weights is not None:
                        ds_state["mixer"]["live_weights"] = list(self.dataset._live_target_weights)
                        ds_state["mixer"]["live_weights_version"] = int(self.dataset._weights_version)
                    if ws_state is not None:
                        ds_state["weight_scheduler"] = ws_state
                elif self._zero_worker_dataset_state is not None:
                    ds_state = deepcopy(self._zero_worker_dataset_state)
                else:
                    ds_state = self.dataset.elastic_state_dict(self.num_workers, self.batch_size)
                out: dict[str, Any] = {
                    "dataset": ds_state,
                    "current_epoch": self.current_epoch,
                    "latest_worker_idx": self._latest_worker_idx,
                    "num_samples_yielded": deepcopy(self._num_samples_yielded_wrapper),
                }
                if ws_state is not None:
                    out["weight_scheduler"] = ws_state
                return out
            # initialize a list to track the number of samples yielded for each dataset
            num_samples_yielded = [0 for _ in range(len(self.dataset._datasets))]

            for worker_idx in self._num_samples_yielded_wrapper:
                for dataset_idx, samples_yielded in enumerate(self._num_samples_yielded_wrapper[worker_idx]):
                    num_samples_yielded[dataset_idx] += samples_yielded

        elif isinstance(self.dataset, ParallelStreamingDataset):
            num_samples_yielded, _ = self.dataset.get_num_samples_yielded(
                self._num_samples_yielded_wrapper, self._num_cycles
            )

        else:
            raise RuntimeError(
                "The provided dataset should be a `StreamingDataset`, a `CombinedStreamingDataset` or a "
                "`ParallelStreamingDataset`."
            )

        assert self.batch_size
        dataset_state = (
            deepcopy(self._zero_worker_dataset_state)
            if self._zero_worker_dataset_state is not None
            else self.dataset.state_dict(self.num_workers, self.batch_size, num_samples_yielded)
        )
        state_out: dict[str, Any] = {
            "dataset": dataset_state,
            "current_epoch": self.current_epoch,
            "latest_worker_idx": self._latest_worker_idx,
            "num_samples_yielded": deepcopy(self._num_samples_yielded_wrapper),
            **(
                {"num_cycles": deepcopy(self._num_cycles)} if isinstance(self.dataset, ParallelStreamingDataset) else {}
            ),
        }
        if isinstance(self.dataset, CombinedStreamingDataset):
            ws = self.dataset._get_weight_scheduler()
            if ws is not None:
                state_out["weight_scheduler"] = ws.state_dict()
        return state_out

    def load_state_dict(self, obj: dict[str, Any]) -> None:
        """Load a dict containing training state (called from non-worker process).

        This is called on each copy of the dataset when resuming.

        Args:
            obj (Any): The state.

        """
        self._zero_worker_dataset_state = None
        self.restore = False
        self.current_epoch = obj["current_epoch"]

        world_size = _DistributedEnv.detect().world_size
        num_workers = self.num_workers or 1
        batch_size = int(self.batch_size or 1)
        combined_elastic = isinstance(self.dataset, CombinedStreamingDataset) and (
            (isinstance(obj.get("dataset"), dict) and obj["dataset"].get("format") == _COMBINED_ELASTIC_FORMAT)
            or obj.get("format") == _COMBINED_ELASTIC_FORMAT
            or getattr(self.dataset, "_num_lanes", None) is not None
        )
        if isinstance(self.dataset, (CombinedStreamingDataset, ParallelStreamingDataset)) and not combined_elastic:
            children = obj.get("dataset")
            if isinstance(children, dict):
                for child in children.values():
                    if (
                        isinstance(child, dict)
                        and "input_dir_path" in child
                        and topology_changed(
                            child, world_size=world_size, num_workers=num_workers, batch_size=batch_size
                        )
                    ):
                        raise ValueError(
                            "CombinedStreamingDataset and ParallelStreamingDataset support resume only "
                            "when world_size, num_workers, and batch_size match the checkpoint. "
                            "Elastic restripe is implemented for StreamingDataset "
                            "(and CombinedStreamingDataset with num_lanes)."
                        )

        elastic = combined_elastic
        topo_changed_streaming = False
        if isinstance(self.dataset, StreamingDataset):
            ds_state = obj["dataset"]
            topo_changed_streaming = topology_changed(
                ds_state,
                world_size=world_size,
                num_workers=num_workers,
                batch_size=batch_size,
            )
            already_elastic = ds_state.get("resume_mode") == "elastic"
            elastic = topo_changed_streaming or already_elastic
            if topo_changed_streaming:
                # Topology changed: restripe from the canonical sample_in_epoch on the new grid.
                self._num_samples_yielded_streaming = 0
                drop_first = sample_in_epoch_from_state(ds_state)
                posix = getattr(self.dataset, "posix_fast", None)
                if posix is None or not posix.window_shuffle:
                    drop_first = _round_down_drop_first(drop_first, world_size, batch_size)
                self.dataset._elastic_drop_first = drop_first
            elif already_elastic:
                # Same-topology resume of an already-elastic run: preserve local worker progress
                # and keep `_elastic_drop_first` at the base restripe offset (not sample_in_epoch).
                local_yielded = int(obj["num_samples_yielded"])
                self._num_samples_yielded_streaming = local_yielded
                base_drop_first = max(0, sample_in_epoch_from_state(ds_state) - local_yielded * world_size)
                posix = getattr(self.dataset, "posix_fast", None)
                if posix is None or not posix.window_shuffle:
                    base_drop_first = _round_down_drop_first(base_drop_first, world_size, batch_size)
                self.dataset._elastic_drop_first = base_drop_first
            else:
                self._num_samples_yielded_streaming = obj["num_samples_yielded"]
        else:
            self._num_samples_yielded_wrapper = {} if combined_elastic else obj["num_samples_yielded"]

        if isinstance(self.dataset, ParallelStreamingDataset):
            self._num_cycles = obj["num_cycles"]

        # Used to restart on the next DataLoader worker from the previous run.
        self._resume_worker_idx = 0 if topo_changed_streaming or combined_elastic else obj["latest_worker_idx"] + 1
        self._reset_worker_cycle(self._resume_worker_idx)

        if isinstance(self.dataset, CombinedStreamingDataset):
            self.dataset._set_use_streaming_dataloader(True)
            if combined_elastic:
                raw_ds = obj.get("dataset")
                ds_payload = raw_ds if isinstance(raw_ds, dict) else obj
                if "weight_scheduler" not in ds_payload and obj.get("weight_scheduler") is not None:
                    ds_payload = dict(ds_payload)
                    ds_payload["weight_scheduler"] = obj["weight_scheduler"]
                self.dataset.load_elastic_state_dict(ds_payload)
                self._restored_elastic_state = deepcopy(ds_payload)
                self._elastic_worker_states = {}
                self._num_samples_yielded_wrapper = {}
                self.restore = True
            else:
                self.dataset.load_state_dict(obj)
                if obj.get("weight_scheduler") is not None:
                    self.dataset._apply_restored_weight_scheduler_state(obj["weight_scheduler"])

            total_samples_yielded = sum([sum(samples) for samples in self._num_samples_yielded_wrapper.values()])

            # Check if we need to restore for the case without weights.
            if (
                self.dataset._iterate_over_all
                and total_samples_yielded > 0
                and total_samples_yielded < len(self.dataset)  # type: ignore
            ):
                self.restore = True

            # Check if we need to restore for the case with weights.
            # Note: `len` is not available for CombinedStreamingDataset in case of provided weights.
            # TODO: handle the case with weights.
            if not self.dataset._iterate_over_all:
                self.restore = True

        elif isinstance(self.dataset, ParallelStreamingDataset):
            self.dataset._set_use_streaming_dataloader(True)
            self.dataset.load_state_dict(obj)
            num_samples_yielded, num_cycles = self.dataset.get_num_samples_yielded(
                self._num_samples_yielded_wrapper, self._num_cycles
            )
            if self.dataset.is_infinite():
                if any(samples > 0 for samples in num_samples_yielded):
                    self.restore = True
            else:
                dset_len = len(self.dataset)  # type: ignore
                if self.dataset.is_cycling():
                    dset_lens = self.dataset.get_all_lens()
                    for samples, cycles, length in zip(num_samples_yielded, num_cycles, dset_lens):
                        # infer where we are in the current epoch from the number of times we cycled, the dataset length
                        # i.e. cycle length, the number of samples yielded in the current cycle, and the epoch length
                        if 0 < (cycles * length + samples) % dset_len < dset_len:
                            self.restore = True
                            break
                elif any(0 < samples < dset_len for samples in num_samples_yielded):
                    self.restore = True

        elif isinstance(self.dataset, StreamingDataset):
            self.dataset.load_state_dict(obj["dataset"])

            # Inform that the dataloader is resuming (skip restore at epoch boundary:
            # sample_in_epoch == 0, >= epoch len, or drop_last tail smaller than one global batch).
            if elastic:
                sample_in_epoch_eff = sample_in_epoch_from_state(obj["dataset"])
                drop_first_eff = int(self.dataset._elastic_drop_first or 0)
                be = getattr(self.dataset, "_backend", None)
                total_epoch_samples = (
                    len(be._delegate)
                    if be is not None and getattr(be, "format_name", None) == "v2"
                    else len(self.dataset) * max(1, world_size)
                )
                eff_pos = drop_first_eff if topo_changed_streaming else sample_in_epoch_eff
                remaining_samples = total_epoch_samples - eff_pos
                has_next_batch = (
                    remaining_samples >= max(1, world_size * batch_size)
                    if getattr(self.dataset, "drop_last", False)
                    else remaining_samples > 0
                )
                if 0 < sample_in_epoch_eff < total_epoch_samples and has_next_batch:
                    self.restore = True
                else:
                    self.dataset._elastic_drop_first = None
            elif self._num_samples_yielded_streaming > 0 and self._num_samples_yielded_streaming < len(self.dataset):
                self.restore = True
        else:
            raise RuntimeError(
                "The provided dataset should be a `StreamingDataset`, a `CombinedStreamingDataset` or a "
                "`ParallelStreamingDataset`."
            )

    def _get_iterator(self) -> "_BaseDataLoaderIter":
        """Overridden to ensure the `Cache.done()` method is triggered on iteration done."""
        if self.num_workers == 0:
            if (
                isinstance(self.dataset, StreamingDataset)
                and type(self.dataset).__iter__ is StreamingDataset.__iter__
                and type(self.dataset).__next__ is StreamingDataset.__next__
                and self.dataset._backend.format_name == "v2"
                and not self._has_custom_collate
                and not self.pin_memory
                and self.batch_size is not None
                and self.batch_size > 0
            ):
                return cast("_BaseDataLoaderIter", _StreamingSingleProcessDirectIter(self))
            return _SingleProcessDataLoaderIter(self)
        if self._resolved_backend == "thread":
            return _StreamingThreadedDataLoaderIter(self, cuda_device=self._target_cuda_device)
        if self._use_iceoryx2:
            return _StreamingIceoryx2DataLoaderIter(self)
        self.check_worker_number_rationality()
        return _StreamingMultiProcessingDataLoaderIter(self)


class _StreamingSingleProcessDirectIter:
    """Zero-copy single-process (num_workers=0) direct batch iterator for LitData v2 datasets."""

    def __init__(self, loader: StreamingDataLoader) -> None:
        self._ds: StreamingDataset = cast("StreamingDataset", loader.dataset)
        self._batch_size = int(loader.batch_size or 1)
        self._drop_last = bool(loader.drop_last)
        self._collate_fn = loader.collate_fn
        self._ds_iter = iter(self._ds)
        self._use_direct = self._ds._can_direct_tensor()

    def __iter__(self) -> "_StreamingSingleProcessDirectIter":
        return self

    def __next__(self) -> Any:
        if self._use_direct:
            return self._ds._next_batch_tensor(self._batch_size, self._drop_last)
        items = self._ds._next_batch(self._batch_size, self._drop_last)
        return self._collate_fn(items)
