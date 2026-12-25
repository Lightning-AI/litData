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
"""LitData v1 binary-chunk ``DatasetBackend`` implementation."""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import threading
from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from litdata.constants import _INDEX_FILENAME
from litdata.streaming.backend import DatasetBackend
from litdata.streaming.item_loader import BaseItemLoader, ParquetLoader
from litdata.streaming.posix_fast import detect_posix_fast
from litdata.streaming.resolver import Dir, _resolve_dir
from litdata.streaming.sampler import ChunkedIndex
from litdata.utilities.dataset_utilities import load_index_file, subsample_streaming_dataset
from litdata.utilities.env import _WorkerEnv
from litdata.utilities.format import _convert_bytes_to_int, _is_absolute_cache_size, _parse_max_cache_size
from litdata.utilities.hf_dataset import index_hf_dataset
from litdata.utilities.subsample import shuffle_lists_together, subsample_filenames_and_roi

if TYPE_CHECKING:
    from litdata.streaming.dataset import StreamingDataset

logger = logging.getLogger(__name__)


class V1DatasetBackend(DatasetBackend):
    """LitData v1 binary-chunk backend backed by ``Cache`` + ``Shuffler``."""

    format_name: Literal["v1", "v2"] = "v1"
    initial_epoch: int = 1

    def __init__(
        self,
        ds: StreamingDataset,
        *,
        raw_input_dir: str | Dir | os.PathLike[str],
        cache_dir: str | Dir | os.PathLike[str] | None,
        item_loader: BaseItemLoader | None,
        subsample: float,
        shuffle: bool,
        seed: int,
        storage_options: dict[str, Any] | None,
        session_options: dict[str, Any] | None,
        index_path: str | None,
        window_direct_io: bool,
        batch_decode: int | str | bool,
        allow_pickle: bool,
        max_cache_size: int | float | str | None,
        _skip_init: bool = False,
    ) -> None:
        super().__init__(ds)
        if _skip_init:
            return

        fnmatch_pattern = None
        if isinstance(raw_input_dir, str) and raw_input_dir.endswith(".parquet"):
            raw_input_dir, fnmatch_pattern = os.path.split(raw_input_dir)

        resolved_input = _resolve_dir(
            os.fspath(raw_input_dir) if isinstance(raw_input_dir, os.PathLike) else raw_input_dir
        )
        resolved_cache = _resolve_dir(os.fspath(cache_dir) if isinstance(cache_dir, os.PathLike) else cache_dir)

        if resolved_input.url is not None and resolved_input.url.startswith("hf://"):
            if index_path is None and resolved_cache.path:
                cached_index = os.path.join(resolved_cache.path, _INDEX_FILENAME)
                if os.path.isfile(cached_index):
                    index_path = resolved_cache.path
            if index_path is None:
                index_path = index_hf_dataset(resolved_input.url, resolved_cache.path, storage_options)
            if item_loader is not None and not isinstance(item_loader, ParquetLoader):
                raise ValueError(
                    "Invalid item_loader for hf://datasets. "
                    "The item_loader must be an instance of ParquetLoader. "
                    "Please provide a valid ParquetLoader instance."
                )
            item_loader = item_loader or ParquetLoader()

        if not isinstance(window_direct_io, bool):
            raise ValueError("window_direct_io must be a boolean.")
        ds.window_direct_io = window_direct_io
        if window_direct_io:
            from litdata.utilities.direct_io import _check_nfs, _check_platform

            _check_platform()
            if resolved_input.url is not None or resolved_input.path is None:
                raise ValueError("window_direct_io requires a local NFS dataset path.")
            fd = os.open(resolved_input.path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                _check_nfs(fd)
            finally:
                os.close(fd)

        ds.input_dir = resolved_input
        ds.cache_dir = resolved_cache
        ds.item_loader = item_loader
        if ds.item_loader is not None:
            set_batch = getattr(ds.item_loader, "set_batch_decode", None)
            if callable(set_batch):
                set_batch(batch_decode)

        ds.subsampled_files, ds.region_of_interest = subsample_streaming_dataset(
            ds.input_dir,
            ds.cache_dir,
            ds.item_loader,
            subsample,
            shuffle,
            seed,
            storage_options,
            session_options,
            index_path,
            fnmatch_pattern,
        )

        ds.batch_decode = batch_decode
        ds._allow_pickle = allow_pickle
        if max_cache_size is not None and _is_absolute_cache_size(max_cache_size):
            max_cache_size_in_bytes = _parse_max_cache_size(max_cache_size)
            min_cache_size_in_bytes = _convert_bytes_to_int("25GB")
            if max_cache_size_in_bytes < min_cache_size_in_bytes:
                logger.warning(
                    "The provided `max_cache_size` is less than 25GB. "
                    "With many DataLoader workers and ~64MB chunks, peak cache is roughly "
                    "`num_workers * max_pre_download * chunk_size` (often 5–12GB). "
                    "Consider increasing `max_cache_size` to at least 25GB to avoid eviction thrash."
                )

        # Ensure data_connection_id is included in storage_options if available from input_dir
        if resolved_input.data_connection_id and storage_options is not None:
            storage_options = storage_options.copy()
            storage_options["data_connection_id"] = resolved_input.data_connection_id
        elif resolved_input.data_connection_id and storage_options is None:
            storage_options = {"data_connection_id": resolved_input.data_connection_id}
        ds.storage_options = storage_options

        ds.posix_fast = detect_posix_fast(
            resolved_input.path,
            storage_options,
            remote_url=resolved_input.url,
        )
        if ds.posix_fast is not None:
            logger.info(
                "StreamingDataset POSIX-fast %s: mmap chunks in place (no cache copy, no source delete).",
                ds.posix_fast.kind,
            )

    def chunk_intervals(self) -> list[list[int]]:
        ds = self._ds
        if ds.cache is None:
            forced_env = getattr(ds, "_forced_worker_env", None)
            ds.worker_env = forced_env if forced_env is not None else _WorkerEnv.detect()
            ds.cache = ds._create_cache(worker_env=ds.worker_env)
            ds.shuffler = ds._create_shuffler(ds.cache)
        # Sequential lane reads should prefetch full chunks via PrepareChunksThread, not per-item range GETs.
        ds.on_demand_bytes = False
        if getattr(ds.cache, "_reader", None) is not None:
            ds.cache._reader.on_demand_bytes = False
        return ds.cache.get_chunk_intervals()  # type: ignore[return-value]

    def avg_bytes_per_sample(self) -> float | None:
        ds = self._ds
        config = None
        if ds.cache is not None and getattr(ds.cache, "_reader", None) is not None:
            config = getattr(ds.cache._reader, "config", None)
        if config is None:
            try:
                cache = ds._create_cache(worker_env=_WorkerEnv.detect())
                if getattr(cache, "_reader", None) is not None:
                    config = getattr(cache._reader, "config", None)
            except Exception:
                config = None
        if config is None:
            return None
        try:
            chunks = getattr(config, "_chunks", None)
            intervals = config.intervals
            total_items = int(intervals[-1][-1]) if intervals else 0
            catalog_total = getattr(chunks, "total_bytes", None)
            if isinstance(catalog_total, int):
                total_bytes = catalog_total
            else:
                total_bytes = sum(int(c.get("chunk_bytes", 0)) for c in (chunks or []))
            if total_items > 0 and total_bytes > 0:
                return total_bytes / total_items
        except Exception:
            return None
        return None

    def get_len(self, num_workers: int, batch_size: int) -> int:
        ds = self._ds
        worker_env = _WorkerEnv.detect()
        if ds.shuffler is None:
            cache = ds._create_cache(worker_env=worker_env)
            ds.shuffler = ds._create_shuffler(cache)
        return ds.shuffler.get_len(ds.distributed_env, ds.num_workers, ds.batch_size, ds.current_epoch)

    def get_num_batches(self, num_workers: int, batch_size: int) -> int:
        ds = self._ds
        ds.get_len(num_workers, batch_size)
        assert ds.shuffler is not None
        _, workers_intervals = ds.shuffler.get_chunks_and_intervals_per_workers(
            ds.distributed_env, ds.num_workers, batch_size, ds.current_epoch
        )
        worker_start = ds.distributed_env.global_rank * ds.num_workers
        worker_end = worker_start + ds.num_workers
        num_batches = 0
        for intervals in workers_intervals[worker_start:worker_end]:
            # With `drop_last`, the shuffler has already trimmed each worker to whole batches.
            num_items = sum(interval[2] - interval[1] for interval in intervals)
            num_batches += -(-num_items // batch_size)
        return num_batches

    def prepare_shared_plan(
        self,
        num_workers: int,
        batch_size: int,
        *,
        keep_reader: bool = False,
    ) -> Any:
        return self._ds._v1_prepare_shared_reader(num_workers, batch_size, keep_reader=keep_reader)

    def clone_for_worker(
        self,
        worker_ds: StreamingDataset,
        worker_id: int,
        num_workers: int,
        shared_reader: Any = None,
    ) -> DatasetBackend:
        worker_ds._forced_worker_env = _WorkerEnv(world_size=num_workers, rank=worker_id)
        worker_ds._thread_shared_reader = shared_reader
        worker_ds.cache = None
        worker_ds.shuffler = None
        worker_ds.upcoming_indexes = deque()
        worker_ds._stashed_into_item = None
        worker_ds.worker_chunks = []
        worker_ds.worker_intervals = []
        worker_ds._elastic_item_lists = None
        worker_ds._state_dict = copy.deepcopy(self._ds._state_dict) if self._ds._state_dict is not None else None
        return V1DatasetBackend(
            worker_ds,
            raw_input_dir="",
            cache_dir=None,
            item_loader=None,
            subsample=1.0,
            shuffle=False,
            seed=0,
            storage_options=None,
            session_options=None,
            index_path=None,
            window_direct_io=False,
            batch_decode=False,
            allow_pickle=False,
            max_cache_size=None,
            _skip_init=True,
        )

    def close(self) -> None:
        ds = self._ds
        cache = getattr(ds, "cache", None)
        if cache is None:
            return
        reader = getattr(cache, "_reader", None)
        if reader is None:
            return
        if hasattr(reader, "close"):
            with contextlib.suppress(Exception):
                reader.close()
            return
        prep = getattr(reader, "_prepare_thread", None)
        if prep is not None:
            reader._prepare_thread = None
            if not getattr(prep, "_has_exited", True):
                with contextlib.suppress(Exception):
                    prep.force_stop()
                if prep.is_alive() and prep is not threading.current_thread():
                    with contextlib.suppress(Exception):
                        prep.join(timeout=5.0)
        closer = getattr(reader._item_loader, "_close_open_chunk", None)
        if closer is not None:
            with contextlib.suppress(Exception):
                closer()
        with contextlib.suppress(Exception):
            reader._release_all_locks()
        reader._remaining_chunk_visits = None
        reader._remaining_chunk_items = None

    def start_epoch(self) -> None:
        self._ds._v1_start_epoch()

    def read_item(self, index: ChunkedIndex | int | slice | str) -> Any:
        return self._ds._v1_read_item(index)

    def next_item(self) -> Any:
        return self._ds._v1_next_item()

    def next_batch(self, batch_size: int, drop_last: bool) -> list[Any]:
        return self._ds._v1_next_batch(batch_size, drop_last)

    def next_batch_into(self, slot: Any, batch_size: int, drop_last: bool) -> int:
        return self._ds._v1_next_batch_into(slot, batch_size, drop_last)

    def supports_lane_shared_locks(self) -> bool:
        return True

    def needs_lane_shared_locks(self) -> bool:
        ds = self._ds
        return ds.cache is None or not ds.cache._reader._held_shared

    def extra_state_dict(self, num_samples_yielded: int) -> tuple[int, dict[str, Any]]:
        ds = self._ds
        fields: dict[str, Any] = {
            "item_loader": ds.item_loader.state_dict() if ds.item_loader else None,
            "item_shuffle_window": ds._item_shuffle_window,
            "subsampled_files": ds.subsampled_files,
            "region_of_interest": ds.region_of_interest,
        }
        if ds._elastic_item_lists is not None or (ds._state_dict or {}).get("resume_mode") == "elastic":
            fields["resume_mode"] = "elastic"
        return num_samples_yielded, fields

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict:
            self._ds._state_dict = state_dict
            # The workers restore the epoch on their own copies, but the next checkpoint is written from this one.
            self._ds.current_epoch = state_dict.get("current_epoch", self._ds.current_epoch)

    def reset(self) -> None:
        ds = self._ds
        default_properties: dict[str, Any] = {
            "cache": None,
            "worker_env": None,
            "worker_chunks": [],
            "worker_intervals": [],
            "current_indexes": [],
            "upcoming_indexes": deque(),
            "chunk_index": 0,
            "worker_next_chunk_index": 0,
            "num_chunks": None,
            "global_index": 0,
            "index": 0,
            "has_triggered_download": False,
            "min_items_per_replica": None,
            "current_epoch": 1,
            "random_state": None,
            "shuffler": None,
            "_state_dict": None,
            "_precomputed_plan": None,
            "_thread_shared_reader": None,
            "_forced_worker_env": None,
            "_fast_local_ready": False,
            "_elastic_item_lists": None,
            "_elastic_drop_first": None,
            "_stashed_into_item": None,
            "num_workers": 1,
            "batch_size": 1,
            "index_counter": 0,
        }
        for prop, value in default_properties.items():
            setattr(ds, prop, value)

    def on_shuffle_changed(self, shuffle: bool) -> None:
        self._ds.shuffler = None

    def on_drop_last_changed(self, drop_last: bool) -> None:
        self._ds.shuffler = None

    def on_epoch_changed(self, current_epoch: int) -> None:
        if self._ds._state_dict is None:
            self._ds.current_epoch = current_epoch

    def on_on_demand_bytes_changed(self, value: bool) -> None:
        assert self._ds.cache is not None, "Cache must be initialized before setting on_demand_bytes."
        self._ds.cache._reader.on_demand_bytes = value

    def split(self, splits: list[float], *, seed: int, shuffle: bool) -> list[StreamingDataset]:
        ds = self._ds
        dummy_ds = ds._deepcopy()
        dummy_subsampled_chunk_filename = list(dummy_ds.subsampled_files)
        dummy_subsampled_roi = dummy_ds.region_of_interest

        input_dir = dummy_ds.input_dir
        assert input_dir.path
        if not os.path.exists(os.path.join(input_dir.path, _INDEX_FILENAME)):
            raise ValueError("Couldn't load original chunk file.")

        data = load_index_file(input_dir.path)
        original_chunks = data["chunks"]
        # Keep the dataset's own chunk order so each chunk stays paired with its region of interest.
        chunk_by_filename = {chunk["filename"]: chunk for chunk in original_chunks}
        missing_chunk_filename = next(
            (filename for filename in dummy_subsampled_chunk_filename if filename not in chunk_by_filename), None
        )
        if missing_chunk_filename is not None:
            raise ValueError(f"Couldn't find chunk file {missing_chunk_filename} in the index file.")
        subsampled_chunks = [chunk_by_filename[filename] for filename in dummy_subsampled_chunk_filename]

        new_datasets = [ds._deepcopy() for _ in splits]
        dataset_length = sum(my_roi[1] - my_roi[0] for my_roi in dummy_subsampled_roi)

        if shuffle:
            subsampled_chunks, dummy_subsampled_roi = shuffle_lists_together(
                subsampled_chunks, dummy_subsampled_roi, np.random.RandomState([seed])
            )

        item_count_list = [int(dataset_length * split) for split in splits]
        if any(item_count == 0 for item_count in item_count_list):
            logging.warning("Warning: some splits are having item count 0, this will lead to empty datasets")

        for i, item_count in enumerate(item_count_list):
            curr_chunk_filename, curr_chunk_roi, left_chunks, left_roi = subsample_filenames_and_roi(
                subsampled_chunks, dummy_subsampled_roi, item_count
            )
            new_datasets[i].subsampled_files = curr_chunk_filename
            new_datasets[i].region_of_interest = curr_chunk_roi
            new_datasets[i].reset()
            subsampled_chunks = left_chunks
            dummy_subsampled_roi = left_roi

        return new_datasets

    def subset(self, indices: Sequence[int] | slice) -> StreamingDataset:
        new_dataset = self._ds._deepcopy()
        if len(new_dataset.subsampled_files) != len(new_dataset.region_of_interest):
            raise ValueError("The provided dataset has mismatched subsampled_files and region_of_interest lengths.")

        dataset_length = sum(end - start for start, end in new_dataset.region_of_interest)
        if isinstance(indices, slice):
            indices = range(*indices.indices(dataset_length))
        if any(idx < 0 or idx >= dataset_length for idx in indices):
            raise ValueError(f"Subset indices must be in [0, {dataset_length - 1}] for the provided dataset.")

        chunk_starts: list[int] = []
        chunk_boundaries: list[tuple[str, int, int, int, int]] = []
        cursor = 0
        for filename, (roi_start, roi_end) in zip(new_dataset.subsampled_files, new_dataset.region_of_interest):
            chunk_len = roi_end - roi_start
            if chunk_len <= 0:
                continue
            chunk_starts.append(cursor)
            chunk_boundaries.append((filename, roi_start, roi_end, cursor, cursor + chunk_len))
            cursor += chunk_len

        new_subsampled_files: list[str] = []
        new_roi: list[tuple[int, int]] = []
        prev_chunk_idx: int | None = None

        for idx in indices:
            chunk_idx = bisect_right(chunk_starts, idx) - 1
            if chunk_idx < 0 or idx >= chunk_boundaries[chunk_idx][4]:
                raise ValueError(f"Index {idx} is out of bounds for the dataset.")
            filename, roi_start, _, global_start, _ = chunk_boundaries[chunk_idx]
            offset_in_chunk = roi_start + (idx - global_start)
            if new_roi and prev_chunk_idx == chunk_idx and offset_in_chunk == new_roi[-1][1]:
                new_roi[-1] = (new_roi[-1][0], new_roi[-1][1] + 1)
            else:
                new_subsampled_files.append(filename)
                new_roi.append((offset_in_chunk, offset_in_chunk + 1))
            prev_chunk_idx = chunk_idx

        new_dataset.subsampled_files = new_subsampled_files
        new_dataset.region_of_interest = new_roi
        new_dataset.reset()
        return new_dataset

    def clone_for_deepcopy(self, copied_ds: StreamingDataset) -> DatasetBackend:
        return V1DatasetBackend(
            copied_ds,
            raw_input_dir="",
            cache_dir=None,
            item_loader=None,
            subsample=1.0,
            shuffle=False,
            seed=0,
            storage_options=None,
            session_options=None,
            index_path=None,
            window_direct_io=False,
            batch_decode=False,
            allow_pickle=False,
            max_cache_size=None,
            _skip_init=True,
        )

    def state_for_pickle(self) -> DatasetBackend:
        return self
