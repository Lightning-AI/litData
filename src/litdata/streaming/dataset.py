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

import contextlib
import copy
import itertools
import logging
import os
import threading
from collections import Counter, deque
from collections.abc import Callable, Sequence
from pathlib import Path
from time import time
from typing import Any

import numpy as np
from torch.utils.data import IterableDataset

from litdata import __version__
from litdata.constants import _INDEX_FILENAME
from litdata.debugger import CAT_READ, CAT_SAMPLE, emit_trace, is_tracing
from litdata.helpers import _check_version_and_prompt_upgrade
from litdata.streaming import Cache
from litdata.streaming.config import ChunksConfig
from litdata.streaming.elastic import (
    Granularity,
    _round_down_drop_first,
    canonical_item_stream,
    lockstep_stream_from_worker_seqs,
    restripe_items,
    sample_in_epoch_from_state,
    topology_changed,
    worker_plan_to_chunks,
)
from litdata.streaming.item_loader import BaseItemLoader, ParquetLoader, PyTreeLoader
from litdata.streaming.posix_fast import PosixFastProfile, detect_posix_fast, posix_fast_supports_config
from litdata.streaming.resolver import Dir, _resolve_dir
from litdata.streaming.sampler import ChunkedIndex
from litdata.streaming.serializers import Serializer, _get_serializers
from litdata.streaming.shuffle import FullShuffle, NoShuffle, Shuffle, WindowShuffle, resolve_item_shuffle_window
from litdata.utilities.dataset_utilities import (
    _should_replace_path,
    _should_replace_path_filestores,
    _try_create_cache_dir,
    subsample_streaming_dataset,
)
from litdata.utilities.encryption import Encryption
from litdata.utilities.env import (
    _DistributedEnv,
    _is_in_dataloader_worker,
    _WorkerEnv,
    get_thread_worker_env,
)
from litdata.utilities.env import (
    set_thread_worker_env as set_thread_worker_env,
)
from litdata.utilities.format import _convert_bytes_to_int, _is_absolute_cache_size, _parse_max_cache_size
from litdata.utilities.hf_dataset import index_hf_dataset
from litdata.utilities.shuffle import _get_shared_chunks

logger = logging.getLogger("litdata.streaming.dataset")


class StreamingDataset(IterableDataset):
    """The streaming dataset can be used once your data have been optimised using the DatasetOptimiser class."""

    def __init__(
        self,
        input_dir: "str | Dir",
        cache_dir: "str | Dir | None" = None,
        item_loader: BaseItemLoader | None = None,
        shuffle: bool = False,
        drop_last: bool | None = None,
        seed: int = 42,
        serializers: dict[str, Serializer] | None = None,
        max_cache_size: int | float | str | None = None,
        subsample: float = 1.0,
        encryption: Encryption | None = None,
        storage_options: dict | None = None,
        session_options: dict | None = None,
        max_pre_download: int = 2,
        index_path: str | None = None,
        force_override_state_dict: bool = False,
        transform: Callable | list[Callable] | None = None,
        num_canonical_nodes: int | None = None,
        batch_decode: int | str | bool = "auto",
        item_shuffle_window: int | str | None = None,
        window_direct_io: bool = False,
        *,
        allow_pickle: bool = False,
        branch: str | None = None,
        tag: str | None = None,
        snapshot: str | None = None,
        ref: str | None = None,
        columns: list[str] | None = None,
        view: str | None = None,
        format: str = "auto",
        leases: str | bool = "auto",
        dek_map: dict[int, bytes] | None = None,
    ) -> None:
        """The streaming dataset can be used once your data have been optimised using the DatasetOptimiser class.

        Args:
            window_direct_io: Read windows through Linux NFS O_DIRECT handles, bypassing the client page cache.
                Only ``read_window`` / ``aread_window`` are supported in this mode; ordinary iteration is disabled.
                Requires an uncompressed, unencrypted local NFS dataset. Defaults to False.
            input_dir: Path to the folder where the input data is stored. Supports paths ending with `.parquet`
                with wildcards in the basename to stream specific Parquet files.
            cache_dir: Path to the folder where the cache data is stored. If not provided, the cache will be stored
                in the default cache directory.
            item_loader: The logic to load an item from a chunk.
            shuffle: Whether to shuffle the data.
            drop_last: If `True`, drops the last items to ensure that
                all processes/workers return the same amount of data.
                The argument `drop_last` is set to `True` in a distributed setting
                and `False` otherwise.
            seed: Random seed for shuffling.
            serializers: The serializers used to serialize and deserialize the chunks.
            max_cache_size: Cache budget. ``None`` (default) uses 75% of currently
                free disk and leaves at least 50GB free when possible. Pass a size
                (``"100G"`` / ``"50GB"``), a fraction of free disk (``0.90``), or
                set ``MAX_CACHE_SIZE``.
            subsample: Float representing fraction of the dataset to be randomly sampled (e.g., 0.1 => 10% of dataset).
            encryption: The encryption object to use for decrypting the data.
            storage_options: Additional connection options for accessing storage services.
            session_options: Additional connection options for accessing S3 services.
            max_pre_download: Maximum number of chunks that can be pre-downloaded by the StreamingDataset.
            index_path: Path to `index.json` for the Parquet dataset.
                If `index_path` is a directory, the function will look for `index.json` within it.
                If `index_path` is a full file path, it will use that directly.
            force_override_state_dict: Boolean flag for allowing local arguments to override a loaded state dict.
            transform: Optional transformation function or list of functions to apply to each item in the dataset.
            num_canonical_nodes: Frozen first-run node count recorded in checkpoints
                (default: first-run ``world_size``). Elastic resume rebuilds remaining
                IDs from that first-run shuffler assignment, not a different bucket layout.
            batch_decode: How many items to deserialize together after a chunk is local.
                ``"auto"`` (default) picks from the data format and mean sample size
                (256 for text/nested; 1 for JPEG/image/audio so each row is decoded
                once). ``0`` is per item, ``N`` is an aligned window, ``"all"`` is the
                whole chunk. Shuffle permutes items inside the same window so cheap
                leaves still hit the cache. ``LITDATA_BATCH_DECODE`` /
                ``LITDATA_BATCH_ROWS`` apply only when this is ``"auto"``.
            item_shuffle_window: In-chunk shuffle block size (pairs with ``batch_decode``).
                ``None`` / ``"auto"`` (default) is 256, or ``LITDATA_ITEM_SHUFFLE_WINDOW``.
                ``0`` / ``"full"`` is a full in-chunk permutation. Blocks are shuffled,
                then items inside each block.
            allow_pickle: Enable pickle deserialization for trusted datasets only. Defaults to False.
                This includes pickle-backed graph metadata. Pickle can execute arbitrary code.
            branch: LDV2 branch name to read from (activates LDV2 reader).
            tag: LDV2 immutable release tag to read from (activates LDV2 reader).
            snapshot: LDV2 concrete snapshot ID to pin (activates LDV2 reader).
            ref: LDV2 ref string (branch, tag, or snapshot ID) to resolve (activates LDV2 reader).
            columns: Optional column subset for LDV2 zero-copy column projection.
            view: Optional LDV2 Roaring selection view name to filter rows.
            format: Storage format selection: ``"auto"`` (default, detects LDV2 via ``refs/branches/main``),
                ``"v1"`` (force legacy LitData v1), or ``"v2"`` (force LDV2).
            leases: LDV2 rank-0 reader lease mode (``"auto"``, ``True``, or ``False``).
            dek_map: Optional mapping of ``key_id -> 32-byte DEK`` for encrypted LDV2 datasets.
        """
        _check_version_and_prompt_upgrade(__version__)

        super().__init__()
        self._ldv2_delegate: Any = None
        if not isinstance(shuffle, bool):
            raise ValueError(f"Shuffle should be a boolean. Found {shuffle}")

        if not isinstance(subsample, float) or subsample <= 0.0:
            raise ValueError("subsample must be a float with value greater than 0.")

        if format not in ("auto", "v1", "v2"):
            raise ValueError(f"format must be 'auto', 'v1', or 'v2'; got {format!r}")

        # LDV2 activation detection (Contract 2 §1: presence of `refs/branches/main` activates LDV2;
        # `format="v1"` forces legacy v1 rollback path).
        _ldv2_explicit = format == "v2" or any(x is not None for x in (branch, tag, snapshot, ref, columns, view))
        _raw_uri = (
            os.fspath(input_dir)
            if isinstance(input_dir, (str, os.PathLike))
            else getattr(input_dir, "url", None) or getattr(input_dir, "path", None)
        )
        _use_ldv2 = False
        _ldv2_uri: Any = _raw_uri
        if format != "v1" and isinstance(_raw_uri, str):
            _stripped = _raw_uri[len("local:") :] if _raw_uri.startswith("local:") else _raw_uri
            _resolved_probe = None
            if not _stripped.startswith(
                ("s3://", "r2://", "gs://", "azure://", "hf://", "memory://", "http://", "https://")
            ):
                _local_probe = _stripped[len("file://") :] if _stripped.startswith("file://") else _stripped
                _abs_probe = str(Path(_local_probe).absolute().resolve())
                if _abs_probe.startswith("/.project"):
                    _abs_probe = _local_probe
                _in_this_studio = _local_probe.startswith("/teamspace/studios/this_studio") or _abs_probe.startswith(
                    "/teamspace/studios/this_studio"
                )
                if not _in_this_studio and (
                    _local_probe.startswith("/teamspace/") or _abs_probe.startswith("/teamspace/")
                ):
                    _resolved_probe = _resolve_dir(_local_probe)
                    if _resolved_probe.url:
                        _stripped = _resolved_probe.url
            if _ldv2_explicit:
                _use_ldv2 = True
                _ldv2_uri = _resolved_probe if (_resolved_probe is not None and _resolved_probe.url) else _stripped
            elif "://" not in _stripped or _stripped.startswith("file://"):
                _local_p = _stripped[len("file://") :] if _stripped.startswith("file://") else _stripped
                _use_ldv2 = os.path.isfile(os.path.join(_local_p, "refs", "branches", "main"))
                if _use_ldv2:
                    _ldv2_uri = _local_p
            elif _stripped.startswith(("memory://", "s3://", "r2://", "gs://", "azure://")):
                from litdata._rust import get_rust_module as _get_rs

                if _get_rs() is not None:
                    try:
                        from litdata.ldv2.repo import DatasetRepo as _ProbeRepo

                        _probe_target = (
                            _resolved_probe if (_resolved_probe is not None and _resolved_probe.url) else _stripped
                        )
                        _probe_repo = _ProbeRepo(_probe_target, storage_options=storage_options)
                        _use_ldv2 = _probe_repo._get_store().head("refs/branches/main") is not None
                        if _use_ldv2:
                            _ldv2_uri = _probe_target
                    except Exception:
                        _use_ldv2 = False

        if _use_ldv2:
            from litdata.ldv2.repo import DatasetRepo, Ldv2StreamingDataset

            _cache_str = cache_dir if isinstance(cache_dir, str) else getattr(cache_dir, "path", None)
            _repo_target = input_dir if getattr(input_dir, "data_connection_id", None) else _ldv2_uri
            _repo = DatasetRepo(
                _repo_target,
                storage_options=storage_options,
                dek_map=dek_map,
                cache_dir=_cache_str,
            )
            self._ldv2_delegate = Ldv2StreamingDataset(
                _repo,
                branch=branch,
                tag=tag,
                snapshot_id=snapshot,
                ref=ref,
                columns=columns,
                view=view,
                shuffle=shuffle,
                seed=seed,
                leases=leases,
                subsample=subsample,
            )
            if isinstance(_ldv2_uri, str) and _ldv2_uri.startswith(("memory://", "http://", "https://")):
                self.input_dir = Dir(url=_ldv2_uri)
            else:
                self.input_dir = _resolve_dir(_ldv2_uri)
            self.cache_dir = _resolve_dir(cache_dir)
            self.subsampled_files: list[str] = []
            self.region_of_interest: list[tuple[int, int]] = []
            self.distributed_env = _DistributedEnv.detect()
            self.worker_env: _WorkerEnv | None = None
            self._forced_worker_env: _WorkerEnv | None = None
            self.num_canonical_nodes = num_canonical_nodes
            self._elastic_item_lists: list[list[int]] | None = None
            self._elastic_drop_first: int | None = None
            self._force_override_state_dict = force_override_state_dict
            self.max_cache_size = max_cache_size
            self.storage_options = storage_options
            self.session_options = session_options
            self.max_pre_download = max_pre_download
            self.item_shuffle_window = item_shuffle_window
            self._item_shuffle_window = resolve_item_shuffle_window(item_shuffle_window)
            self._encryption = encryption
            self._on_demand_bytes = True
            self.shuffle: bool = shuffle
            self.seed = seed
            self.current_epoch = 0
            self.drop_last = drop_last or False
            self.serializers = serializers
            self.item_loader = item_loader
            self.batch_size: int = 1
            self.num_workers: int = 1
            self.window_direct_io = False
            self.cache: Cache | None = None
            self.posix_fast: PosixFastProfile | None = None
            self._ldv2_shared_plan: Any = None
            self._ldv2_worker_iter: Any = None
            self._ldv2_worker_id: int = 0
            self._ldv2_num_workers: int = 1
            if transform is not None:
                transform_list = transform if isinstance(transform, list) else [transform]
                for t in transform_list:
                    if not callable(t):
                        raise ValueError(f"Transform should be a callable. Found {t}")
                self.transform = transform_list
            self._state_dict: dict[str, Any] | None = None
            return

        fnmatch_pattern = None
        if isinstance(input_dir, str) and input_dir.endswith(".parquet"):
            input_dir, fnmatch_pattern = os.path.split(input_dir)

        input_dir = _resolve_dir(input_dir)
        cache_dir = _resolve_dir(cache_dir)

        if input_dir.url is not None and input_dir.url.startswith("hf://"):
            if index_path is None and cache_dir.path:
                cached_index = os.path.join(cache_dir.path, _INDEX_FILENAME)
                if os.path.isfile(cached_index):
                    # ``index_parquet_dataset(uri, cache_dir)`` layout — no extra index_path.
                    index_path = cache_dir.path
            if index_path is None:
                # No index_path was provided. Attempt to load it from cache or generate it dynamically on the fly.
                index_path = index_hf_dataset(input_dir.url, cache_dir.path, storage_options)
            if item_loader is not None and not isinstance(item_loader, ParquetLoader):
                raise ValueError(
                    "Invalid item_loader for hf://datasets. "
                    "The item_loader must be an instance of ParquetLoader. "
                    "Please provide a valid ParquetLoader instance."
                )

            item_loader = item_loader or ParquetLoader()

        if not isinstance(window_direct_io, bool):
            raise ValueError("window_direct_io must be a boolean.")
        self.window_direct_io = window_direct_io
        if window_direct_io:
            from litdata.utilities.direct_io import _check_nfs, _check_platform

            _check_platform()
            if input_dir.url is not None or input_dir.path is None:
                raise ValueError("window_direct_io requires a local NFS dataset path.")
            fd = os.open(input_dir.path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                _check_nfs(fd)
            finally:
                os.close(fd)
        self.input_dir = input_dir
        self.cache_dir = cache_dir
        self.subsampled_files = []
        self.region_of_interest = []
        self.subsampled_files, self.region_of_interest = subsample_streaming_dataset(
            self.input_dir,
            self.cache_dir,
            item_loader,
            subsample,
            shuffle,
            seed,
            storage_options,
            session_options,
            index_path,
            fnmatch_pattern,
        )

        self.batch_decode = batch_decode
        self._allow_pickle = allow_pickle
        self.item_shuffle_window = item_shuffle_window
        self._item_shuffle_window = resolve_item_shuffle_window(item_shuffle_window)
        self.item_loader = item_loader
        if self.item_loader is not None:
            set_batch = getattr(self.item_loader, "set_batch_decode", None)
            if callable(set_batch):
                set_batch(batch_decode)
        self.shuffle = shuffle
        self.distributed_env = _DistributedEnv.detect()

        if self.distributed_env.world_size > 1:
            if drop_last is False:
                logger.warning(
                    "You're operating within a distributed environment and have disabled the `drop_last` option. "
                    "Please note that this configuration may lead to training interruptions if your system depends "
                    "on distributed collectives."
                )
            else:
                drop_last = True

        self.drop_last = drop_last or False

        self.seed = seed
        self.max_cache_size = max_cache_size

        if max_cache_size is not None and _is_absolute_cache_size(max_cache_size):
            max_cache_size_in_bytes = _parse_max_cache_size(max_cache_size)
            # Peak on-disk cache ≈ num_workers × max_pre_download × mean_chunk_size.
            min_cache_size_in_bytes = _convert_bytes_to_int("25GB")
            if max_cache_size_in_bytes < min_cache_size_in_bytes:
                logger.warning(
                    "The provided `max_cache_size` is less than 25GB. "
                    "With many DataLoader workers and ~64MB chunks, peak cache is roughly "
                    "`num_workers * max_pre_download * chunk_size` (often 5–12GB). "
                    "Consider increasing `max_cache_size` to at least 25GB to avoid eviction thrash."
                )

        self.cache = None
        self._window_pid = os.getpid()
        self.worker_env = None
        self.worker_chunks: list[int] = []  # chunk indexes that the current worker will download, read & stream
        self.worker_intervals: list[list[int]] = []  # chunk index intervals for the current worker
        # Upcoming in-chunk sample indexes for this worker. ``deque`` keeps ``popleft`` O(1);
        # a list ``pop(0)`` would be O(n) per sample for large chunks.
        self.upcoming_indexes: deque[int] = deque()
        # Stashed ``(chunk_index, item_index, decoded_item)`` when ``_next_batch_into`` decodes
        # a spillover item that does not fit the ring slot, preventing a double decode on fallback.
        self._stashed_into_item: tuple[int, int, Any] | None = None
        # Lazy parquet key index (``keys/shard-*.parquet``) for ``dataset[key]`` lookups.
        self._key_index: Any | None = None

        # which index of the array `self.worker_chunks` will we work on after this chunk is completely consumed
        self.worker_next_chunk_index = 0

        self.num_chunks: int | None = None  # total number of chunks that the current worker will work on
        # Dataset-wide chunk count for in-chunk shuffle RNG (not the worker's stripe length).
        self._shuffle_num_chunks: int = 0
        self.global_index = 0  # total number of samples processed by the current worker up until now

        # number of samples processed by the current worker in the current chunk
        self.consumed_sample_count_in_curr_chunk = 0
        self.has_triggered_download = False
        self.min_items_per_replica: int | None = None
        self.current_epoch = 1
        self.random_state = None
        self.shuffler: Shuffle | None = None
        self.serializers = serializers
        self._state_dict = None
        self._force_override_state_dict = force_override_state_dict
        self.num_canonical_nodes = num_canonical_nodes
        self._elastic_item_lists = None
        self._elastic_drop_first = None
        # Has slightly different meaning in the context of the dataset
        # We consider `num_workers = 0` from `torch.utils.DataLoader` still as 1 worker (the main process)
        self.num_workers = 1
        self.batch_size = 1
        self._encryption = encryption
        # Ensure data_connection_id is included in storage_options if available from input_dir
        if input_dir.data_connection_id and storage_options is not None:
            storage_options = storage_options.copy()
            storage_options["data_connection_id"] = input_dir.data_connection_id
        elif input_dir.data_connection_id and storage_options is None:
            storage_options = {"data_connection_id": input_dir.data_connection_id}
        self.storage_options = storage_options
        self.posix_fast = detect_posix_fast(
            input_dir.path,
            storage_options,
            remote_url=input_dir.url,
        )
        if self.posix_fast is not None:
            logger.info(
                "StreamingDataset POSIX-fast %s: mmap chunks in place (no cache copy, no source delete).",
                self.posix_fast.kind,
            )
        self.session_options = session_options
        self.max_pre_download = max_pre_download
        if transform is not None:
            transform = transform if isinstance(transform, list) else [transform]
            for t in transform:
                if not callable(t):
                    raise ValueError(f"Transform should be a callable. Found {t}")
            self.transform = transform
        self._on_demand_bytes = True  # true by default, when iterating, turn this off to store the chunks in the cache

    @property
    def on_demand_bytes(self) -> bool:
        return self._on_demand_bytes

    @on_demand_bytes.setter
    def on_demand_bytes(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise ValueError(f"on_demand_bytes should be a boolean. Found {value}")
        self._on_demand_bytes = value
        if self._ldv2_delegate is not None:
            return
        assert self.cache is not None, "Cache must be initialized before setting on_demand_bytes."
        self.cache._reader.on_demand_bytes = value

    def set_shuffle(self, shuffle: bool) -> None:
        """Set the shuffle parameter.

        Invalidates the shuffler cache when the parameter changes to ensure
        subsequent length calculations reflect the new shuffle setting.

        Args:
            shuffle: Whether to shuffle the dataset.

        """
        if self.shuffle != shuffle:
            self.shuffle = shuffle
            self.shuffler = None  # Reset shuffler to pick up new shuffle setting
            if self._ldv2_delegate is not None:
                self._ldv2_delegate._shuffle = shuffle
                self._ldv2_shared_plan = None

    def set_drop_last(self, drop_last: bool) -> None:
        """Set the drop_last parameter.

        Invalidates the shuffler cache when the parameter changes to ensure
        subsequent length calculations reflect the new drop_last setting.

        Args:
            drop_last: Whether to drop the last incomplete batch.

        """
        if self.drop_last != drop_last:
            self.drop_last = drop_last
            self.shuffler = None  # Reset shuffler to pick up new drop_last setting

    def set_epoch(self, current_epoch: int) -> None:
        """Set the current epoch to the dataset on epoch starts.

        When using the StreamingDataLoader, this is done automatically

        """
        if self._ldv2_delegate is not None:
            self._ldv2_delegate.set_epoch(current_epoch)
            self.current_epoch = current_epoch
            return
        # If the state dict has been reloaded, don't override the current epoch
        # The StreamingDataloader would clean this out
        if self._state_dict is None:
            self.current_epoch = current_epoch

    def _create_cache(self, worker_env: _WorkerEnv) -> Cache:
        shared_reader = getattr(self, "_thread_shared_reader", None)
        if shared_reader is not None:
            cache = object.__new__(Cache)
            cache._cache_dir = shared_reader._cache_dir
            cache._writer = None  # type: ignore[assignment]
            cache._reader = shared_reader.shallow_clone_for_thread(worker_env)
            cache._is_done = True
            cache._distributed_env = self.distributed_env
            cache._worker_env = worker_env
            cache._rank = self.distributed_env.global_rank * worker_env.world_size + worker_env.rank
            if (
                not self.window_direct_io
                and self.posix_fast is not None
                and self.posix_fast.in_place
                and cache._reader._config is not None
            ):
                chunks = cache._reader._config._chunks or []
                cache._reader.enable_posix_fast(
                    list(range(len(chunks))), keep=max(4, self.max_pre_download), prefetch=False
                )
            return cache

        allow_pickle = getattr(self, "_allow_pickle", False)
        skip_copy = self.window_direct_io or (self.posix_fast is not None and self.posix_fast.skip_cache_copy)
        if not skip_copy and _should_replace_path(self.input_dir.path):
            cache_path = _try_create_cache_dir(
                input_dir=self.input_dir.path if self.input_dir.path else self.input_dir.url,
                cache_dir=self.cache_dir.path,
            )
            if cache_path is not None:
                self.input_dir.path = cache_path

        if not self.window_direct_io and _should_replace_path_filestores(self.input_dir.path):
            # Load the config to know whether the dataset has been compressed
            config = ChunksConfig.load(
                self.input_dir.path or "",
                _get_serializers(self.serializers, allow_pickle=allow_pickle),
                None,
                self.item_loader or PyTreeLoader(batch_decode=self.batch_decode),
                self.subsampled_files,
                self.region_of_interest,
                self.storage_options,
                self.session_options,
            )

            # If the dataset is compressed, cache the decompressed files on local disk.
            # Benchmarking with non-compressed datasets stored on filestores showed that
            # copying files to local disk introduces unnecessary overhead and slows down
            # the first epoch. Therefore, we avoid caching non-compressed datasets locally.
            is_compressed = config and config._compressor is not None
            if is_compressed:
                cache_path = _try_create_cache_dir(
                    input_dir=self.input_dir.path if self.input_dir.path else self.input_dir.url,
                )
                if cache_path is not None:
                    self.input_dir.url = self.input_dir.path
                    self.input_dir.path = cache_path

        # Keep ``self.item_loader`` as the constructor value so checkpoints stay
        # ``item_loader: None`` when the user did not pass one. Workers still get a
        # PyTreeLoader via the local Cache; assigning here made resume see ``{}``.
        item_loader = self.item_loader
        if item_loader is None:
            item_loader = PyTreeLoader(batch_decode=self.batch_decode)
        else:
            set_batch = getattr(item_loader, "set_batch_decode", None)
            if callable(set_batch):
                set_batch(self.batch_decode)

        cache = Cache(
            input_dir=self.input_dir,
            subsampled_files=self.subsampled_files,
            region_of_interest=self.region_of_interest,
            item_loader=item_loader,
            chunk_bytes=1,
            serializers=self.serializers,
            max_cache_size=self.max_cache_size,
            encryption=self._encryption,
            storage_options=self.storage_options,
            session_options=self.session_options,
            max_pre_download=self.max_pre_download,
            on_demand_bytes=self._on_demand_bytes,
            allow_pickle=allow_pickle,
        )
        cache._reader._try_load_config()

        if not cache.filled:
            raise ValueError(
                f"The provided dataset `{self.input_dir}` doesn't contain any {_INDEX_FILENAME} file."
                "\n HINT: Did you successfully optimize a dataset to the provided `input_dir`?"
            )

        if self.posix_fast is not None and not posix_fast_supports_config(cache._reader._config):
            self.posix_fast = None

        if (
            not self.window_direct_io
            and self.posix_fast is not None
            and self.posix_fast.in_place
            and cache._reader._config is not None
        ):
            chunks = cache._reader._config._chunks or []
            cache._reader.enable_posix_fast(
                list(range(len(chunks))), keep=max(4, self.max_pre_download), prefetch=False
            )

        return cache

    def _resume_item_shuffle_window(self, state: dict[str, Any]) -> int:
        """Window from a checkpoint, or the pre-PR full in-chunk permute if omitted."""
        if "item_shuffle_window" in state:
            return resolve_item_shuffle_window(state["item_shuffle_window"])
        return 0

    def _create_shuffler(self, cache: Cache) -> Shuffle:
        seed = self.seed
        drop_last = self.drop_last
        item_window = self._item_shuffle_window
        if self._state_dict is not None:
            state: dict[str, Any] = self._state_dict
            seed = state["seed"]
            drop_last = state["drop_last"]
            item_window = self._resume_item_shuffle_window(state)
        if not self.shuffle:
            return NoShuffle(cache, seed, drop_last)
        if self.posix_fast is not None and self.posix_fast.window_shuffle:
            return WindowShuffle(cache, seed, drop_last, item_window=item_window)
        return FullShuffle(cache, seed, drop_last, item_window=item_window)

    def __len__(self) -> int:
        if self._ldv2_delegate is not None:
            return len(self._ldv2_delegate)
        return self.get_len(self.num_workers, self.batch_size if self.batch_size else 1)

    def set_batch_size(self, batch_size: int) -> None:
        self.batch_size = batch_size

    def set_num_workers(self, num_workers: int) -> None:
        self.num_workers = num_workers or 1

    def get_len(self, num_workers: int, batch_size: int) -> int:
        self.set_num_workers(num_workers)
        self.set_batch_size(batch_size)
        if self._ldv2_delegate is not None:
            total = len(self._ldv2_delegate)
            ws = max(1, int(self.distributed_env.world_size))
            per_rank = total // ws
            if self.drop_last and self.batch_size > 1:
                per_rank = (per_rank // self.batch_size) * self.batch_size
            return per_rank
        worker_env = _WorkerEnv.detect()
        if self.shuffler is None:
            cache = self._create_cache(worker_env=worker_env)
            self.shuffler = self._create_shuffler(cache)
        return self.shuffler.get_len(self.distributed_env, self.num_workers, self.batch_size, self.current_epoch)

    def _get_num_batches(self, num_workers: int, batch_size: int) -> int:
        """Count batches collated independently by each worker on this rank."""
        if self._ldv2_delegate is not None:
            self.set_num_workers(num_workers)
            self.set_batch_size(batch_size)
            plan = self._ldv2_shared_plan or self._ldv2_delegate.build_shared_plan(
                serializers=getattr(self, "serializers", None),
                item_loader=getattr(self, "item_loader", None),
                transform=getattr(self, "transform", None),
            )
            ws = max(1, int(self.distributed_env.world_size))
            gr = max(0, int(self.distributed_env.global_rank))
            nw = max(1, int(self.num_workers))
            bs = max(1, int(batch_size))
            from litdata.ldv2.repo import _ldv2_shard_order

            n_chunks = len(plan.chunks)
            order = _ldv2_shard_order(n_chunks, plan.shuffle, plan.seed + self.current_epoch * 0x9E37_79B9)
            total_workers = ws * nw
            num_batches = 0
            for w in range(nw):
                gw = gr * nw + w
                w_items = sum(plan.chunks[idx][2] for idx in order[gw::total_workers])
                num_batches += (w_items // bs) if self.drop_last else -(-w_items // bs)
            return num_batches
        self.get_len(num_workers, batch_size)
        assert self.shuffler is not None
        _, workers_intervals = self.shuffler.get_chunks_and_intervals_per_workers(
            self.distributed_env, self.num_workers, batch_size, self.current_epoch
        )
        worker_start = self.distributed_env.global_rank * self.num_workers
        worker_end = worker_start + self.num_workers
        num_batches = 0
        for intervals in workers_intervals[worker_start:worker_end]:
            # With `drop_last`, the shuffler has already trimmed each worker to whole batches.
            num_items = sum(interval[2] - interval[1] for interval in intervals)
            num_batches += -(-num_items // batch_size)
        return num_batches

    def _canonical_plans(
        self,
        *,
        drop_first: int,
        num_workers: int,
        batch_size: int,
    ) -> list[list[tuple[int, list[int]]]]:
        assert self.cache is not None
        assert self.shuffler is not None
        state = self._state_dict or {}
        init_world = int(state.get("initial_world_size", state.get("world_size", self.distributed_env.world_size)))
        init_nw = int(state.get("initial_num_workers", state.get("num_workers", num_workers)))
        init_bs = int(state.get("initial_batch_size", state.get("batch_size", batch_size)))
        init_world = max(1, init_world)
        init_nw = max(1, init_nw)
        init_bs = max(1, init_bs)
        init_nodes = int(state.get("initial_num_nodes", getattr(self.distributed_env, "num_nodes", 1)))
        init_nodes = max(1, init_nodes)
        ncn = state.get("num_canonical_nodes")
        if ncn is None:
            ncn = self.num_canonical_nodes if self.num_canonical_nodes is not None else init_world
        ncn = max(1, int(ncn))
        window = self.shuffler.window if isinstance(self.shuffler, WindowShuffle) else None
        granularity: Granularity = "chunk" if isinstance(self.shuffler, WindowShuffle) else "item"
        if granularity == "item":
            drop_first = _round_down_drop_first(drop_first, self.distributed_env.world_size, batch_size)
        seed = int(state.get("seed", self.seed))
        init_env = _DistributedEnv(init_world, 0, init_nodes)
        workers_chunks, workers_intervals = self.shuffler.get_chunks_and_intervals_per_workers(
            init_env, init_nw, init_bs, self.current_epoch
        )
        seqs: list[list[tuple[int, int]]] = []
        n_chunks = self._shuffle_num_chunks or len(self.cache.get_chunk_intervals())
        for wchunks, wintervals in zip(workers_chunks, workers_intervals):
            seq: list[tuple[int, int]] = []
            for chunk_i, interval in enumerate(wintervals):
                chunk_index = int(wchunks[chunk_i])
                items = self.shuffler(np.arange(interval[1], interval[2]), n_chunks, self.current_epoch, chunk_index)
                seq.extend((chunk_index, int(item)) for item in items)
            seqs.append(seq)
        if seqs:
            stream = lockstep_stream_from_worker_seqs(
                seqs, world_size=init_world, num_workers=init_nw, batch_size=init_bs
            )
        else:
            stream = canonical_item_stream(
                self.cache.get_chunk_intervals(),
                seed=seed,
                epoch=self.current_epoch,
                shuffle=self.shuffle,
                num_canonical_nodes=ncn,
                window=window,
            )
        return restripe_items(
            stream,
            world_size=self.distributed_env.world_size,
            num_workers=num_workers,
            batch_size=batch_size,
            drop_first=drop_first,
            drop_last=self.drop_last,
            granularity=granularity,
        )

    def _make_plan_key(
        self,
        num_workers: int,
        batch_size: int,
        epoch: int,
        seed: int,
        drop_last: bool,
        item_window: int,
    ) -> tuple[Any, ...]:
        return (
            epoch,
            num_workers,
            batch_size,
            self.distributed_env.world_size,
            self.distributed_env.global_rank,
            self.distributed_env.num_nodes,
            seed,
            self.shuffle,
            drop_last,
            item_window,
            self.posix_fast.window_shuffle if self.posix_fast is not None else False,
            self.input_dir.path,
            tuple(self.subsampled_files) if self.subsampled_files is not None else None,
            tuple(self.region_of_interest) if self.region_of_interest is not None else None,
            self.max_cache_size,
        )

    def prepare_shared_plan(
        self,
        num_workers: int,
        batch_size: int,
        *,
        keep_reader: bool = False,
    ) -> Any:
        """Pre-load index metadata and compute the worker chunk plan ONCE in the parent.

        All forked workers (via CoW + ``_INDEX_CACHE``) or threaded workers (via shared
        ``ChunksConfig`` + ``_precomputed_plan``) reuse this work in O(1), slashing
        64-worker TTFB.
        """
        if self._ldv2_delegate is not None:
            if self._ldv2_shared_plan is None:
                self._ldv2_shared_plan = self._ldv2_delegate.build_shared_plan(
                    serializers=getattr(self, "serializers", None),
                    item_loader=getattr(self, "item_loader", None),
                    transform=getattr(self, "transform", None),
                )
            return self._ldv2_shared_plan
        if self.window_direct_io:
            return None
        if os.getenv("DATA_OPTIMIZER_GLOBAL_RANK"):
            self.distributed_env = _DistributedEnv.detect()

        eff_workers = max(1, int(num_workers or 1))
        eff_batch = max(1, int(batch_size or self.batch_size or 1))
        worker_env = _WorkerEnv(world_size=eff_workers, rank=0)

        created_temp_cache = False
        cache = self.cache
        if cache is None:
            cache = self._create_cache(worker_env=worker_env)
            created_temp_cache = True
        if cache._reader._config is None:
            cache._reader._try_load_config()
        if cache._reader._config is not None:
            cache._reader._config.prepopulate_chunk_meta()

        use_canonical = False
        epoch = self.current_epoch
        seed = self.seed
        drop_last = self.drop_last
        item_window = self._item_shuffle_window
        if self._state_dict:
            state: dict[str, Any] = self._state_dict
            epoch = state.get("current_epoch", epoch)
            seed = state.get("seed", seed)
            drop_last = state.get("drop_last", drop_last)
            item_window = self._resume_item_shuffle_window(state)
            same_topology = not topology_changed(
                state,
                world_size=self.distributed_env.world_size,
                num_workers=eff_workers,
                batch_size=eff_batch,
            )
            if (not same_topology) or state.get("resume_mode") == "elastic":
                use_canonical = True

        if not use_canonical:
            plan_key = self._make_plan_key(eff_workers, eff_batch, epoch, seed, drop_last, item_window)
            existing = getattr(self, "_precomputed_plan", None)
            if existing is None or existing[0] != plan_key:
                shuffler = self._create_shuffler(cache)
                workers_chunks, workers_intervals = shuffler.get_chunks_and_intervals_per_workers(
                    self.distributed_env, eff_workers, eff_batch, epoch
                )
                node_size = self.distributed_env.world_size // self.distributed_env.num_nodes
                first_rank_this_node = (self.distributed_env.global_rank // node_size) * node_size
                worker_start = first_rank_this_node * eff_workers
                worker_end = worker_start + node_size * eff_workers
                shared_chunks = _get_shared_chunks(workers_chunks[worker_start:worker_end])
                keep_shard = getattr(shuffler, "node_shard_fits", None)
                self._precomputed_plan: Any = (plan_key, workers_chunks, workers_intervals, shared_chunks, keep_shard)
        else:
            self._precomputed_plan = None

        if keep_reader:
            self.cache = cache
            return cache._reader

        # For fork(), do not retain open file descriptors or Cache locks on the parent dataset.
        if created_temp_cache:
            closer = getattr(cache._reader._item_loader, "_close_open_chunk", None)
            if closer is not None:
                closer()
        return None

    def _make_thread_worker_dataset(
        self,
        worker_id: int,
        num_workers: int,
        shared_reader: Any = None,
    ) -> "StreamingDataset":
        """Create an isolated per-thread dataset view sharing read-only metadata."""
        if self._ldv2_delegate is not None:
            worker_ds = copy.copy(self)
            worker_ds._ldv2_delegate = self._ldv2_delegate.clone_for_worker()
            worker_ds._ldv2_shared_plan = shared_reader if shared_reader is not None else self._ldv2_shared_plan
            worker_ds._ldv2_worker_id = worker_id
            worker_ds._ldv2_num_workers = max(1, num_workers)
            worker_ds._ldv2_worker_iter = None
            worker_ds._forced_worker_env = _WorkerEnv(world_size=max(1, num_workers), rank=worker_id)
            worker_ds.current_epoch = self.current_epoch
            worker_ds._state_dict = copy.deepcopy(self._state_dict) if self._state_dict is not None else None
            worker_ds._elastic_drop_first = self._elastic_drop_first
            return worker_ds
        worker_ds = copy.copy(self)
        worker_ds._forced_worker_env = _WorkerEnv(world_size=num_workers, rank=worker_id)
        worker_ds._thread_shared_reader = shared_reader
        worker_ds.cache = None
        worker_ds.shuffler = None
        worker_ds.upcoming_indexes = deque()
        worker_ds._stashed_into_item = None
        worker_ds.worker_chunks = []
        worker_ds.worker_intervals = []
        worker_ds._elastic_item_lists = None
        worker_ds._state_dict = copy.deepcopy(self._state_dict) if self._state_dict is not None else None
        return worker_ds

    def _close_reader(self) -> None:
        """Release reader mmaps, fds, and shared locks held by this dataset instance."""
        if self._ldv2_delegate is not None:
            if getattr(self, "_ldv2_worker_iter", None) is not None:
                with contextlib.suppress(Exception):
                    self._ldv2_worker_iter.close()
                self._ldv2_worker_iter = None
            with contextlib.suppress(Exception):
                self._ldv2_delegate.close_readers()
            return
        cache = getattr(self, "cache", None)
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

    def __iter__(self) -> "StreamingDataset":
        if self._ldv2_delegate is not None:
            if os.getenv("DATA_OPTIMIZER_GLOBAL_RANK"):
                self.distributed_env = _DistributedEnv.detect()
            plan = getattr(self, "_ldv2_shared_plan", None)
            if plan is None:
                plan = self._ldv2_delegate.build_shared_plan(
                    serializers=getattr(self, "serializers", None),
                    item_loader=getattr(self, "item_loader", None),
                    transform=getattr(self, "transform", None),
                )
                self._ldv2_shared_plan = plan

            from litdata.ldv2.repo import Ldv2FastWorkerIter, build_ldv2_canonical_visits

            forced_env = getattr(self, "_forced_worker_env", None) or get_thread_worker_env()
            if forced_env is not None:
                worker_id, num_workers = forced_env.rank, forced_env.world_size
            else:
                worker_id = getattr(self, "_ldv2_worker_id", 0)
                num_workers = getattr(self, "_ldv2_num_workers", 1)
                if num_workers == 1:
                    from torch.utils.data import get_worker_info

                    wi = get_worker_info()
                    if wi is not None:
                        worker_id, num_workers = wi.id, wi.num_workers

            ws = max(1, int(self.distributed_env.world_size))
            gr = max(0, int(self.distributed_env.global_rank))
            eff_epoch = self.current_epoch
            skip_samples = 0
            elastic_visits: list[tuple[int, list[int]]] | None = None

            ldv2_state = self._state_dict
            if ldv2_state is not None:
                eff_epoch = int(ldv2_state.get("current_epoch", ldv2_state.get("epoch", eff_epoch)))
                self.current_epoch = eff_epoch
                self._ldv2_delegate.set_epoch(eff_epoch)
                same_topology = not topology_changed(
                    ldv2_state,
                    world_size=ws,
                    num_workers=num_workers,
                    batch_size=self.batch_size,
                )
                use_elastic = (
                    (not same_topology)
                    or ldv2_state.get("resume_mode") == "elastic"
                    or (self._elastic_drop_first is not None and self._elastic_drop_first > 0)
                )
                if use_elastic:
                    elastic_visits, drop_first = build_ldv2_canonical_visits(
                        plan,
                        epoch=eff_epoch,
                        state=ldv2_state,
                        world_size=ws,
                        global_rank=gr,
                        num_workers=num_workers,
                        worker_id=worker_id,
                        batch_size=self.batch_size,
                        drop_last=self.drop_last,
                        elastic_drop_first=self._elastic_drop_first,
                        replay_workers=same_topology and ldv2_state.get("resume_mode") == "elastic",
                    )
                    self._elastic_drop_first = drop_first
                    if not same_topology:
                        ldv2_state["resume_mode"] = "elastic"
                else:
                    local_yielded = int(ldv2_state.get("num_samples_yielded", 0))
                    if local_yielded > 0:
                        indexes = _replay_sampling(
                            local_yielded, int(ldv2_state.get("batch_size", self.batch_size)), num_workers
                        )
                        skip_samples = int(indexes.get(worker_id, 0))
            elif self._elastic_drop_first is not None and self._elastic_drop_first > 0:
                elastic_visits, drop_first = build_ldv2_canonical_visits(
                    plan,
                    epoch=eff_epoch,
                    state={},
                    world_size=ws,
                    global_rank=gr,
                    num_workers=num_workers,
                    worker_id=worker_id,
                    batch_size=self.batch_size,
                    drop_last=self.drop_last,
                    elastic_drop_first=self._elastic_drop_first,
                )
                self._elastic_drop_first = drop_first
            elif getattr(self._ldv2_delegate, "_resume_skip", 0) > 0:
                skip_samples = int(self._ldv2_delegate._resume_skip)
                self._ldv2_delegate._resume_skip = 0

            self._ldv2_worker_iter = Ldv2FastWorkerIter(
                plan,
                worker_id=worker_id,
                num_workers=num_workers,
                world_size=ws,
                global_rank=gr,
                epoch=eff_epoch,
                skip_samples=skip_samples,
                elastic_visits=elastic_visits,
                delegate=self._ldv2_delegate,
            )
            return self
        if self.window_direct_io:
            raise RuntimeError("Use read_window/aread_window when window_direct_io=True.")
        # Release any locks/threads left over from an earlier aborted epoch on this dataset
        # instance (e.g. early break with num_workers=0 or persistent workers).
        if self.cache is not None:
            self._close_reader()
        # When the StreamingDataset is used within map or optimize, let's refetch the distributed env.
        if os.getenv("DATA_OPTIMIZER_GLOBAL_RANK"):
            self.distributed_env = _DistributedEnv.detect()

        # Threaded StreamingDataLoader sets ``_forced_worker_env`` (or thread-local worker env) so
        # each loader thread gets a distinct rank without touching os.environ or torch's process info.
        forced_worker_env = getattr(self, "_forced_worker_env", None) or get_thread_worker_env()
        self.worker_env = forced_worker_env if forced_worker_env is not None else _WorkerEnv.detect()
        self.cache = self._create_cache(worker_env=self.worker_env)
        self.shuffler = self._create_shuffler(self.cache)
        self._shuffle_num_chunks = len(self.cache.get_chunk_intervals())
        self.on_demand_bytes = False  # reset on_demand_bytes to False, and store chunks in the cache

        # Handle restart. Fresh epochs and same-topology resume keep today's shuffler order.
        use_canonical = False
        same_topology = True
        eff_seed = self.seed
        eff_drop_last = self.drop_last
        eff_item_window = self._item_shuffle_window
        if self._state_dict:
            self._validate_state_dict()
            state: dict[str, Any] = self._state_dict
            self.current_epoch = state["current_epoch"]
            eff_seed = state["seed"]
            eff_drop_last = state["drop_last"]
            eff_item_window = self._resume_item_shuffle_window(state)
            same_topology = not topology_changed(
                state,
                world_size=self.distributed_env.world_size,
                num_workers=self.worker_env.world_size,
                batch_size=self.batch_size,
            )
            if (not same_topology) or state.get("resume_mode") == "elastic":
                use_canonical = True

        self._elastic_item_lists = None
        if not use_canonical:
            self._elastic_drop_first = None

        workers_intervals: list[Any] | None = None
        precomputed_shared_chunks: dict[int, list[int]] | None = None
        keep_shard: Any = None
        if use_canonical:
            workers_chunks = self._setup_elastic_resume(replay_workers=bool(self._state_dict) and same_topology)
            keep_shard = getattr(self.shuffler, "node_shard_fits", None)
        else:
            plan = getattr(self, "_precomputed_plan", None)
            plan_key = self._make_plan_key(
                self.worker_env.world_size,
                self.batch_size,
                self.current_epoch,
                eff_seed,
                eff_drop_last,
                eff_item_window,
            )
            if plan is not None and plan[0] == plan_key:
                _, workers_chunks, workers_intervals, precomputed_shared_chunks, keep_shard = plan
            else:
                workers_chunks, workers_intervals = self.shuffler.get_chunks_and_intervals_per_workers(
                    self.distributed_env, self.worker_env.world_size, self.batch_size, self.current_epoch
                )
                keep_shard = getattr(self.shuffler, "node_shard_fits", None)

            worker_rank = self.distributed_env.global_rank * self.worker_env.world_size + self.worker_env.rank
            self.worker_chunks = workers_chunks[worker_rank]
            self.worker_intervals = workers_intervals[worker_rank]

            # The max number of samples to return from `__next__` (in worker)
            self.stop_length = sum(interval[2] - interval[1] for interval in self.worker_intervals)

        if keep_shard is not None:
            self.cache._reader.set_keep_node_shard(bool(keep_shard))

        if precomputed_shared_chunks is not None:
            shared_chunks = precomputed_shared_chunks
        else:
            node_size = self.distributed_env.world_size // self.distributed_env.num_nodes
            first_rank_this_node = (self.distributed_env.global_rank // node_size) * node_size
            workers_per_rank = self.worker_env.world_size
            num_workers_per_node = node_size * workers_per_rank
            worker_start = first_rank_this_node * workers_per_rank
            worker_end = worker_start + num_workers_per_node
            shared_chunks = _get_shared_chunks(workers_chunks[worker_start:worker_end])
        posix = self.posix_fast is not None and self.posix_fast.in_place
        if posix:
            # Source chunks are never deleted, so shared mmap is safe (FFCV OS-cache model).
            # Defer upfront prefetch to first chunk access so 64 workers don't synchronously
            # open 256 files before yielding batch 0.
            self.cache._reader.enable_posix_fast(
                list(dict.fromkeys(self.worker_chunks)),
                keep=max(4, self.max_pre_download),
                prefetch=False,
            )

        # Handle restart (strict replay) BEFORE acquiring shared locks so only chunks this
        # worker will actually still visit are locked and counted. Elastic already applied
        # drop_first in _setup_elastic_resume.
        if self._state_dict and not use_canonical:
            assert workers_intervals is not None
            self._resume(workers_chunks, workers_intervals)
        else:
            self.num_chunks = len(self.worker_chunks)
            self.upcoming_indexes = deque()
            self.worker_next_chunk_index = 0
            self.global_index = 0
            self.consumed_sample_count_in_curr_chunk = 0

        if not posix and self.cache is not None:
            start_pos = max(0, self.worker_next_chunk_index - (1 if self.upcoming_indexes else 0))
            rem_chunks = [int(c) for c in self.worker_chunks[start_pos:]]
            rem_set = set(rem_chunks)
            my_shared_chunks = {chunk_index for chunk_index in rem_set if chunk_index in shared_chunks}
            self.cache._reader.acquire_shared_locks(my_shared_chunks)
            my_nonshared_chunks = rem_set - shared_chunks.keys()
            self.cache._reader.enable_mmap_for_chunks(my_nonshared_chunks)

            # Collapse consecutive identical chunks (BinaryReader only releases on chunk change).
            collapsed_visits = [cid for cid, _ in itertools.groupby(rem_chunks)]
            if len(collapsed_visits) > len(rem_set):
                # Peak simultaneously-live chunks across repeated visits sets the min prefetch floor.
                last_pos = {cid: i for i, cid in enumerate(collapsed_visits)}
                live: set[int] = set()
                peak_live = 2
                for i, cid in enumerate(collapsed_visits):
                    live.add(cid)
                    if len(live) > peak_live:
                        peak_live = len(live)
                    if i == last_pos[cid]:
                        live.discard(cid)
                self.cache._reader.set_chunk_visit_counts(dict(Counter(collapsed_visits)), min_active_chunks=peak_live)
            else:
                self.cache._reader.set_chunk_visit_counts(None)

        self.has_triggered_download = False
        self._stashed_into_item = None
        self.last_time = time()
        self._has_transform = hasattr(self, "transform")
        self._fast_local_ready = (
            type(self) is StreamingDataset
            and self.cache is not None
            and self.cache._reader.can_fast_local_read()
            and not is_tracing(CAT_SAMPLE)
            and not is_tracing(CAT_READ)
        )

        return self

    def _resume(self, workers_chunks: list[list[int]], workers_intervals: list[Any]) -> None:
        assert self._state_dict
        assert self.worker_env
        assert self.shuffler

        state: dict[str, Any] = self._state_dict

        num_workers = state["num_workers"]
        batch_size = state["batch_size"]

        num_samples_yielded = self._state_dict["num_samples_yielded"]

        worker_start = self.distributed_env.global_rank * num_workers
        worker_end = worker_start + num_workers

        # replay sampling from each worker / chunks using the batch size
        indexes = _replay_sampling(num_samples_yielded, batch_size, num_workers)
        chunks_index, indexes = _replay_chunks_sampling(
            workers_intervals={i: workers_intervals[j] for i, j in enumerate(range(worker_start, worker_end))},
            indexes=indexes,
        )

        # select the chunks and intervals associated to this worker
        worker_rank = self.distributed_env.global_rank * self.worker_env.world_size + self.worker_env.rank
        worker_local_rank = self.worker_env.rank

        self.num_chunks = len(workers_intervals[worker_rank])
        self.worker_next_chunk_index = chunks_index[worker_local_rank]
        self.worker_chunks = workers_chunks[worker_rank]
        self.worker_intervals = workers_intervals[worker_rank]

        if self.worker_next_chunk_index >= self.num_chunks:
            # This can happen when interrupting and resuming after some but not all workers are done.
            # Proceeding would result in an indexing error when attempting to access the next chunk.
            # To prevent this we exit early and let the worker raise a StopIteration in __next__.
            self.upcoming_indexes = deque()
            self.global_index = 0
            self.consumed_sample_count_in_curr_chunk = 0
            return

        assert self.cache is not None
        # replay the indexes for the current chunks
        interval = self.worker_intervals[self.worker_next_chunk_index]
        current_indexes = np.arange(interval[1], interval[2])

        # re-shuffle the indexes (seed from global chunk id, not the worker-local position)
        current_indexes = self.shuffler(
            current_indexes,
            self._shuffle_num_chunks,
            self.current_epoch,
            int(self.worker_chunks[self.worker_next_chunk_index]),
        )

        # skip any indexes already consumed
        current_indexes = current_indexes[indexes[worker_local_rank] :]
        self.upcoming_indexes = deque(current_indexes)

        self.global_index = indexes[worker_local_rank]

        # bump the chunk_index
        self.worker_next_chunk_index += 1
        if self.posix_fast is not None and self.posix_fast.in_place and self.cache is not None:
            keep = max(4, self.max_pre_download)
            start = max(self.worker_next_chunk_index - 1, 0)
            self.cache._reader.prefetch_posix_window(self.worker_chunks[start : start + keep])

    def _skip_elastic_worker_prefix(self, skip: int) -> None:
        """Drop already-yielded items from this worker's canonical plan (same-topology resume)."""
        skip = max(0, int(skip))
        if skip == 0 or not self._elastic_item_lists:
            return
        lists = self._elastic_item_lists
        idx = 0
        remaining = skip
        while remaining and idx < len(lists):
            n = len(lists[idx])
            if remaining >= n:
                remaining -= n
                idx += 1
            else:
                lists[idx] = lists[idx][remaining:]
                remaining = 0
                break
        self._elastic_item_lists = lists[idx:]
        self.worker_chunks = self.worker_chunks[idx:]
        self.worker_intervals = self.worker_intervals[idx:]
        self.num_chunks = len(self.worker_chunks)
        self.stop_length = sum(len(items) for items in self._elastic_item_lists)

    def _setup_elastic_resume(self, replay_workers: bool = False) -> list[list[int]]:
        """Build this worker's plan from the frozen canonical stream (fresh epoch or resume)."""
        assert self.cache is not None
        assert self.worker_env is not None
        assert self.shuffler is not None

        state = self._state_dict or {}
        world_size = self.distributed_env.world_size
        local_yielded = int(state.get("num_samples_yielded", 0)) if state else 0
        if replay_workers and state:
            # Keep the worker grid from the last restripe; skip per-worker from this checkpoint.
            drop_first = max(0, sample_in_epoch_from_state(state) - local_yielded * world_size)
        elif state:
            drop_first = sample_in_epoch_from_state(state)
        else:
            drop_first = int(self._elastic_drop_first or 0)
        plans = self._canonical_plans(
            drop_first=drop_first,
            num_workers=self.worker_env.world_size,
            batch_size=self.batch_size,
        )
        granularity: Granularity = "chunk" if isinstance(self.shuffler, WindowShuffle) else "item"
        if granularity == "item":
            drop_first = _round_down_drop_first(drop_first, self.distributed_env.world_size, self.batch_size)
        self._elastic_drop_first = drop_first
        if state:
            ncn = state.get("num_canonical_nodes")
            if ncn is None:
                ncn = (
                    self.num_canonical_nodes
                    if self.num_canonical_nodes is not None
                    else state.get("initial_world_size", self.distributed_env.world_size)
                )
            if topology_changed(
                state,
                world_size=self.distributed_env.world_size,
                num_workers=self.worker_env.world_size,
                batch_size=self.batch_size,
            ):
                state["resume_mode"] = "elastic"
            state["num_canonical_nodes"] = max(1, int(ncn))

        workers_chunks: list[list[int]] = []
        for visits in plans:
            chunks, _, _ = worker_plan_to_chunks(visits)
            workers_chunks.append(chunks)

        worker_rank = self.distributed_env.global_rank * self.worker_env.world_size + self.worker_env.rank
        self.worker_chunks, self.worker_intervals, self._elastic_item_lists = worker_plan_to_chunks(plans[worker_rank])
        self.stop_length = sum(len(items) for items in self._elastic_item_lists)
        self.num_chunks = len(self.worker_chunks)
        if replay_workers and state:
            indexes = _replay_sampling(
                local_yielded, int(state.get("batch_size", self.batch_size)), self.worker_env.world_size
            )
            self._skip_elastic_worker_prefix(indexes.get(self.worker_env.rank, 0))
        if drop_first:
            logger.info(
                "Elastic resume: dropped %s samples from the canonical stream; "
                "this worker has %s remaining (world_size=%s, num_workers=%s, granularity=%s).",
                drop_first,
                self.stop_length,
                self.distributed_env.world_size,
                self.worker_env.world_size,
                granularity,
            )
        return workers_chunks

    def __getitem__(self, index: ChunkedIndex | int | slice | str) -> Any:
        if self._ldv2_delegate is not None:
            serializers = getattr(self, "serializers", None)
            item_loader = getattr(self, "item_loader", None)
            if isinstance(index, ChunkedIndex):
                if index.chunk_index is not None:
                    item = self._ldv2_delegate.read_chunk_row(
                        int(index.chunk_index),
                        int(index.index),
                        serializers=serializers,
                        item_loader=item_loader,
                    )
                else:
                    item = self._ldv2_delegate.read_global_index(
                        int(index.index),
                        serializers=serializers,
                        item_loader=item_loader,
                    )
            elif isinstance(index, int):
                item = self._ldv2_delegate.read_global_index(
                    index,
                    serializers=serializers,
                    item_loader=item_loader,
                )
            elif isinstance(index, slice):
                start, stop, step = index.indices(len(self))
                return [self[i] for i in range(start, stop, step)]
            else:
                raise TypeError(f"Unsupported index type for LDV2 StreamingDataset: {type(index).__name__}")
            if hasattr(self, "transform"):
                if isinstance(self.transform, list):
                    for transform_fn in self.transform:
                        item = transform_fn(item)
                else:
                    item = self.transform(item)
            return item
        if self.window_direct_io:
            raise RuntimeError("Use read_window/aread_window when window_direct_io=True.")
        if self.cache is None:
            forced_worker_env = getattr(self, "_forced_worker_env", None) or get_thread_worker_env()
            self.worker_env = forced_worker_env if forced_worker_env is not None else _WorkerEnv.detect()
            self.cache = self._create_cache(worker_env=self.worker_env)
            self.shuffler = self._create_shuffler(self.cache)
        # String keys go through the keys/ store. Int remains a global sample index;
        # use ``get_by_key`` for int entity keys.
        if isinstance(index, str):
            return self.get_by_key(index)
        if isinstance(index, int):
            index = ChunkedIndex(*self.cache._get_chunk_index_from_index(index))
        elif isinstance(index, slice):
            self.on_demand_bytes = False  # for slices, we always want to store the chunks
            start, stop, step = index.indices(len(self))
            _my_indices = list(range(start, stop, step))
            _my_cache_indices = [ChunkedIndex(*self.cache._get_chunk_index_from_index(idx)) for idx in _my_indices]
            return [self.cache[chnk_idx] for chnk_idx in _my_cache_indices]
        tracing_sample = is_tracing(CAT_SAMPLE)
        if tracing_sample:
            emit_trace(
                "sample",
                "B",
                CAT_SAMPLE,
                chunk=getattr(index, "chunk_index", ""),
                index=getattr(index, "index", index),
            )
        item = self.cache[index]
        if hasattr(self, "transform"):
            if isinstance(self.transform, list):
                for transform_fn in self.transform:
                    item = transform_fn(item)
            else:
                item = self.transform(item)
        if tracing_sample:
            emit_trace(
                "sample",
                "E",
                CAT_SAMPLE,
                chunk=getattr(index, "chunk_index", ""),
                index=getattr(index, "index", index),
            )

        return item

    @property
    def frame_counts(self) -> list[int]:
        """Frame counts in record-index order for data written with ``TemporalArrayLoader``.

        Reads index metadata only, including the dataset's subsample/split selection.
        Use these counts to keep application-specific window sampling outside storage code.
        """
        self._ensure_window_reader()
        assert self.cache is not None
        config = self.cache._reader.config
        if config.config.get("item_loader") != "TemporalArrayLoader":
            raise ValueError("frame_counts requires data written with TemporalArrayLoader.")
        chunks = config._chunks
        assert chunks is not None
        return [
            count
            for chunk, interval in zip(chunks, config.intervals)
            for count in chunk["temporal_frames"][interval[1] - interval[0] : interval[2] - interval[0]]
        ]

    def _ensure_window_reader(self) -> Any:
        from litdata.streaming.window import _WindowReader

        if getattr(self, "_window_pid", os.getpid()) != os.getpid():
            self.cache = None
            self.shuffler = None
        self._window_pid = os.getpid()
        if self.cache is None:
            self.worker_env = _WorkerEnv.detect()
            self.cache = self._create_cache(worker_env=self.worker_env)
            self.shuffler = self._create_shuffler(self.cache)
        reader = self.cache._reader
        if reader._config is None:
            reader._try_load_config()
        config = reader.config
        window_reader = getattr(reader, "_window_reader", None)
        if window_reader is None or window_reader.config is not config:
            window_reader = reader._window_reader = _WindowReader(
                config,
                posix_fast=reader._posix_fast,
                mmap_keep=reader._posix_keep,
                posix_willneed=reader._posix_willneed,
                direct_io=self.window_direct_io,
            )
        return window_reader

    def read_window(
        self,
        index: int,
        start: int,
        frames: int,
        fields: Sequence[str] | None = None,
        *,
        max_concurrent_reads: int = 8,
    ) -> dict[str, Any]:
        """Read selected axis-0 frames directly from a record written by ``optimize``.

        Records must be flat dictionaries; selected fields must be fixed-width NumPy arrays
        or CPU tensors with matching frame-axis lengths. ``fields=None`` selects all fields;
        an empty sequence returns an empty dictionary without payload I/O. Windows use
        ``[start, start + frames)`` and must fit entirely within the selected arrays.

        Requires uncompressed, unencrypted PyTree chunks and built-in array serializers.
        S3/R2 fetch array ranges plus small, bounded-cache metadata reads. Other cloud
        backends may download a whole chunk. Returned arrays/tensors are writable and
        independent of the source. Dataset transforms are not applied to partial records.

        POSIX TemporalArrayLoader windows use bounded in-place chunk mappings when
        POSIX-fast is enabled. Only selected group views are decoded; source chunks
        must remain immutable while in use. The synchronous path executes in the
        caller's thread; the async path offloads page faults and decoding to a thread.

        This explicit random-access operation does not advance the iteration/checkpoint
        position or assign requests to ranks/workers. Use ``aread_window`` for async callers.
        Dataset objects should be initialized independently in each process, as usual.

        For example, ``read_window(0, start=3, frames=4, fields=["features", "valid"])``
        returns frames 3, 4, 5 and 6 from record 0. A field shaped ``(T, 2)`` becomes
        ``(4, 2)``. Windows never cross records, pad or wrap; the application's sampler
        chooses valid starts using ``frame_counts`` for TemporalArrayLoader datasets.
        That loader stores whole tracks in field groups: selecting any field fetches
        its group's window, but returns only requested fields. See temporal.py and
        window.py for the binary layout and the corresponding byte-range calculation.
        """
        # A synchronous POSIX window need not make a round-trip through the
        # async cloud runner. Callers may already have their own worker threads.
        if self.posix_fast is not None:
            reader, chunked_index = self._prepare_window_request(index, start, frames, max_concurrent_reads)
            if reader.posix_windows:
                return reader.read_posix_window(chunked_index, start, frames, fields)
        from litdata.raw.dataset import _get_loop_runner

        return _get_loop_runner().run(
            self.aread_window(index, start, frames, fields, max_concurrent_reads=max_concurrent_reads)
        )

    async def aread_window(
        self,
        index: int,
        start: int,
        frames: int,
        fields: Sequence[str] | None = None,
        *,
        max_concurrent_reads: int = 8,
    ) -> dict[str, Any]:
        """Async :meth:`read_window`, with bounded parallel field reads per call.

        The first call initializes dataset metadata synchronously. Reuse one dataset per
        worker/event loop; callers bound simultaneous window requests. Cancellation drains
        child tasks, but an SDK/thread fallback may finish its underlying I/O afterward.
        """
        window_reader, chunked_index = self._prepare_window_request(index, start, frames, max_concurrent_reads)
        return await window_reader.read(chunked_index, start, frames, fields, max_concurrent_reads)

    def _prepare_window_request(
        self, index: int, start: int, frames: int, max_concurrent_reads: int
    ) -> tuple[Any, ChunkedIndex]:
        for name, value in (("index", index), ("start", start), ("frames", frames)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if index < 0 or start < 0 or frames < 1:
            raise IndexError("index/start must be nonnegative and frames must be positive.")
        if (
            not isinstance(max_concurrent_reads, int)
            or isinstance(max_concurrent_reads, bool)
            or max_concurrent_reads < 1
        ):
            raise ValueError("max_concurrent_reads must be a positive integer.")
        if self.serializers:
            raise ValueError("Window reads require the built-in array serializers.")
        window_reader = self._ensure_window_reader()
        assert self.cache is not None
        if index >= window_reader.length:
            raise IndexError("Unknown record index.")
        chunked_index = ChunkedIndex(*self.cache._get_chunk_index_from_index(index))
        return window_reader, chunked_index

    def get_by_key(self, key: Any) -> Any:
        """Load a sample by entity key from the ``keys/`` store (str or int keys).

        The key store is read from the dataset root (local cache if present, else
        the remote URL). Remote lookups use Polars ``scan_parquet`` with predicate
        pushdown so shards stay in object storage.
        """
        from litdata.utilities.keys_index import KeyIndex, has_keys_index

        if self.cache is None:
            self.worker_env = _WorkerEnv.detect()
            self.cache = self._create_cache(worker_env=self.worker_env)
            self.shuffler = self._create_shuffler(self.cache)

        if self._key_index is None:
            local_root = self.input_dir.path
            remote_root = self.input_dir.url
            root: str | None = None
            if local_root and has_keys_index(local_root):
                root = local_root
            elif remote_root and has_keys_index(remote_root, self.storage_options):
                root = remote_root
            if root is None:
                raise KeyError(f"Keyed access requires a keys/ index next to the dataset. Missing for key={key!r}.")
            self._key_index = KeyIndex(root, storage_options=self.storage_options)

        global_index, chunk_index, chunk_offset = self._key_index.resolve(key)
        if chunk_index >= 0:
            chunked = ChunkedIndex(index=chunk_offset, chunk_index=chunk_index)
        else:
            chunked = ChunkedIndex(*self.cache._get_chunk_index_from_index(global_index))
        return self[chunked]

    def __next__(self) -> Any:
        if self._ldv2_delegate is not None and getattr(self, "_ldv2_worker_iter", None) is not None:
            try:
                return self._ldv2_worker_iter.__next__()
            except StopIteration:
                self.current_epoch += 1
                self.reset_state_dict()
                raise
        # check if we have reached the end of the dataset (i.e., all the chunks have been processed)
        if self.global_index >= self.stop_length:
            # global_index: total number of samples processed by the current worker across all chunks
            # stop_length: max number of samples that the current worker will process
            # if they are equal, means, worker has processed all the chunks
            self.current_epoch += 1
            self.reset_state_dict()
            self.on_demand_bytes = True  # reset on_demand_bytes to True
            raise StopIteration

        # Lazily re-populate the interval to reduce memory usage.
        if len(self.upcoming_indexes) == 0:
            # check if it's not the end of the epoch
            if self.num_chunks is not None and self.worker_next_chunk_index >= self.num_chunks:
                self.current_epoch += 1
                self.reset_state_dict()
                self.on_demand_bytes = True  # reset on_demand_bytes to True
                raise StopIteration

            # if upcoming_indexes is empty, means either:
            #   - it's the start of a new epoch, or,
            #   - we have processed all the indexes in the current chunk
            #
            # we need to move to the next chunk (or first chunk if it's the start)
            # reset consumed_sample_count_in_curr_chunk as we are switching to a new chunk
            self.consumed_sample_count_in_curr_chunk = 0

            # `next_worker_chunks_index` is the index of the chunk that we will be working on now
            assert self.num_chunks is not None
            if self._elastic_item_lists is not None:
                self.upcoming_indexes = deque(self._elastic_item_lists[self.worker_next_chunk_index])
            else:
                interval = self.worker_intervals[self.worker_next_chunk_index]
                current_indexes = np.arange(interval[1], interval[2])
                assert self.shuffler is not None
                self.upcoming_indexes = deque(
                    self.shuffler(
                        current_indexes,
                        self._shuffle_num_chunks,
                        self.current_epoch,
                        int(self.worker_chunks[self.worker_next_chunk_index]),
                    )
                )

            self.worker_next_chunk_index += 1  # bump the chunk_index
            if self.posix_fast is not None and self.posix_fast.in_place and self.cache is not None:
                start = self.worker_next_chunk_index - 1
                keep = 1 if start == 0 else max(4, self.max_pre_download)
                self.cache._reader.prefetch_posix_window(self.worker_chunks[start : start + keep])

        # Get the first index (O(1) with deque)
        index = self.upcoming_indexes.popleft()

        chunk_indexes = (
            None
            if self.has_triggered_download
            else list(dict.fromkeys(self.worker_chunks[self.worker_next_chunk_index - 1 :]))
        )
        is_last_index = (self.worker_next_chunk_index) == self.num_chunks and len(self.upcoming_indexes) == 0
        chunk_index = self.worker_chunks[self.worker_next_chunk_index - 1]
        chunk_size = (
            self.worker_intervals[self.worker_next_chunk_index - 1][2]
            - self.worker_intervals[self.worker_next_chunk_index - 1][1]
        )

        stashed = getattr(self, "_stashed_into_item", None)
        if stashed is not None:
            self._stashed_into_item = None
            if stashed[0] == chunk_index and stashed[1] == index:
                data = stashed[2]
                if hasattr(self, "transform"):
                    if isinstance(self.transform, list):
                        for t in self.transform:
                            data = t(data)
                    else:
                        data = self.transform(data)
                self.has_triggered_download = True
                self.global_index += 1
                self.consumed_sample_count_in_curr_chunk += 1
                return data

        # Call the `__getitem__` method.
        data = self.__getitem__(
            ChunkedIndex(
                index=index,
                chunk_index=chunk_index,
                # We provide the chunks indexes only one the first
                chunk_indexes=chunk_indexes,
                is_last_index=is_last_index,
                chunk_size=chunk_size,
            )
        )

        self.has_triggered_download = True
        self.global_index += 1  # total number of samples processed by the current worker
        self.consumed_sample_count_in_curr_chunk += 1  # number of samples processed in the current chunk

        return data

    def _advance_chunk_for_batch(self) -> bool:
        """Load the next chunk's index deque. Returns False if this worker is exhausted."""
        if self.num_chunks is not None and self.worker_next_chunk_index >= self.num_chunks:
            return False

        self.consumed_sample_count_in_curr_chunk = 0
        if self._elastic_item_lists is not None:
            self.upcoming_indexes = deque(self._elastic_item_lists[self.worker_next_chunk_index])
        else:
            interval = self.worker_intervals[self.worker_next_chunk_index]
            current_indexes = np.arange(interval[1], interval[2])
            assert self.shuffler is not None
            self.upcoming_indexes = deque(
                self.shuffler(
                    current_indexes,
                    self._shuffle_num_chunks,
                    self.current_epoch,
                    int(self.worker_chunks[self.worker_next_chunk_index]),
                )
            )
        self.worker_next_chunk_index += 1
        if self.posix_fast is not None and self.posix_fast.in_place and self.cache is not None:
            start = self.worker_next_chunk_index - 1
            keep = 1 if start == 0 else max(4, self.max_pre_download)
            self.cache._reader.prefetch_posix_window(self.worker_chunks[start : start + keep])
        return True

    def _next_batch(self, batch_size: int, drop_last: bool) -> list[Any]:
        """Fetch up to ``batch_size`` items with minimal per-sample Python overhead."""
        if self._ldv2_delegate is not None and getattr(self, "_ldv2_worker_iter", None) is not None:
            try:
                return self._ldv2_worker_iter.next_batch(batch_size, drop_last)
            except StopIteration:
                self.current_epoch += 1
                self.reset_state_dict()
                raise
        if not getattr(self, "_fast_local_ready", False):
            items: list[Any] = []
            for _ in range(batch_size):
                try:
                    items.append(self.__next__())
                except StopIteration:
                    break
            if not items or (drop_last and len(items) < batch_size):
                raise StopIteration
            return items

        assert self.cache is not None
        reader = self.cache._reader
        read_fast = reader.read_fast_local
        has_transform = self._has_transform
        transform = self.transform if has_transform else None
        is_transform_list = isinstance(transform, list)
        worker_chunks = self.worker_chunks

        items = []
        append = items.append
        remaining = batch_size
        while remaining > 0:
            upcoming = self.upcoming_indexes
            while not upcoming:
                if not self._advance_chunk_for_batch():
                    if not items or (drop_last and len(items) < batch_size):
                        self.current_epoch += 1
                        self.reset_state_dict()
                        self.on_demand_bytes = True
                        raise StopIteration
                    return items
                upcoming = self.upcoming_indexes

            chunk_index = worker_chunks[self.worker_next_chunk_index - 1]
            take = remaining if len(upcoming) >= remaining else len(upcoming)
            popleft = upcoming.popleft

            stashed = getattr(self, "_stashed_into_item", None)
            if stashed is not None:
                self._stashed_into_item = None
                if stashed[0] == chunk_index and stashed[1] == upcoming[0]:
                    popleft()
                    item = stashed[2]
                    if has_transform:
                        if is_transform_list:
                            for fn in transform:  # type: ignore[union-attr]
                                item = fn(item)
                        else:
                            item = transform(item)  # type: ignore[misc,operator]
                    append(item)
                    self.has_triggered_download = True
                    self.global_index += 1
                    self.consumed_sample_count_in_curr_chunk += 1
                    remaining -= 1
                    take -= 1
                    if take == 0:
                        continue

            if take >= 2:
                read_batch = getattr(reader, "read_fast_local_batch", None)
                if read_batch is not None:
                    batch_indices = [upcoming[i] for i in range(take)]
                    batch_items = read_batch(batch_indices, chunk_index)
                    if batch_items is not None:
                        for _ in range(take):
                            popleft()
                        if not has_transform:
                            items.extend(batch_items)
                        elif is_transform_list:
                            for item in batch_items:
                                for fn in transform:  # type: ignore[union-attr]
                                    item = fn(item)
                                append(item)
                        else:
                            for item in batch_items:
                                append(transform(item))  # type: ignore[misc,operator]
                        self.has_triggered_download = True
                        self.global_index += take
                        self.consumed_sample_count_in_curr_chunk += take
                        remaining -= take
                        continue

            if not has_transform:
                for _ in range(take):
                    append(read_fast(popleft(), chunk_index))
            elif is_transform_list:
                for _ in range(take):
                    item = read_fast(popleft(), chunk_index)
                    for fn in transform:  # type: ignore[union-attr]
                        item = fn(item)
                    append(item)
            else:
                for _ in range(take):
                    append(transform(read_fast(popleft(), chunk_index)))  # type: ignore[misc,operator]

            self.has_triggered_download = True
            self.global_index += take
            self.consumed_sample_count_in_curr_chunk += take
            remaining -= take

        return items

    def _next_batch_into(self, slot: Any, batch_size: int, drop_last: bool) -> int:
        """Fill up to ``batch_size`` items directly into preallocated ``slot`` with zero per-sample allocation.

        Returns the number of items written (``1..batch_size``), or ``-1`` (without consuming any
        item) if direct-into-slot decoding is unsupported for this dataset/item loader.
        Raises ``StopIteration`` when the epoch is exhausted.
        """
        if self._ldv2_delegate is not None and getattr(self, "_ldv2_worker_iter", None) is not None:
            try:
                return self._ldv2_worker_iter.next_batch_into(slot, batch_size, drop_last)
            except StopIteration:
                self.current_epoch += 1
                self.reset_state_dict()
                raise
        if not getattr(self, "_fast_local_ready", False) or self._has_transform:
            return -1

        assert self.cache is not None
        reader = self.cache._reader
        read_into = reader.read_fast_local_into
        has_batch_into = hasattr(reader._item_loader, "load_batch_into")
        read_batch_into = reader.read_fast_local_batch_into if has_batch_into else None
        worker_chunks = self.worker_chunks

        written = 0
        while written < batch_size:
            upcoming = self.upcoming_indexes
            while not upcoming:
                if not self._advance_chunk_for_batch():
                    if written == 0 or (drop_last and written < batch_size):
                        self.current_epoch += 1
                        self.reset_state_dict()
                        self.on_demand_bytes = True
                        raise StopIteration
                    return written
                upcoming = self.upcoming_indexes

            chunk_index = worker_chunks[self.worker_next_chunk_index - 1]
            take = min(batch_size - written, len(upcoming))
            popleft = upcoming.popleft

            stashed = getattr(self, "_stashed_into_item", None)
            if stashed is not None:
                self._stashed_into_item = None
                if stashed[0] == chunk_index and stashed[1] == upcoming[0]:
                    from litdata.streaming.pinned_ring import copy_items_into_slot, slice_slot_range

                    row_slice = slice_slot_range(slot, written, written + 1)
                    _, ok = copy_items_into_slot(row_slice, [stashed[2]])
                    if not ok:
                        self._stashed_into_item = stashed
                        return -1 if written == 0 else -2 - written
                    popleft()
                    written += 1
                    self.has_triggered_download = True
                    self.global_index += 1
                    self.consumed_sample_count_in_curr_chunk += 1
                    continue

            if read_batch_into is not None:
                batch_indices = [upcoming[i] for i in range(take)]
                if read_batch_into(slot, written, batch_indices, chunk_index):
                    for _ in range(take):
                        popleft()
                    written += take
                    self.has_triggered_download = True
                    self.global_index += take
                    self.consumed_sample_count_in_curr_chunk += take
                    continue

            chunk_written = 0
            for _ in range(take):
                idx = upcoming[0]
                if not read_into(slot, written, idx, chunk_index):
                    if written == 0:
                        return -1
                    # Mid-batch schema/chunk change (e.g. switch to Arrow/compressed chunk):
                    # fall back for this single item via read_fast_local + copy_items_into_slot.
                    from litdata.streaming.pinned_ring import copy_items_into_slot, slice_slot_range

                    item = reader.read_fast_local(idx, chunk_index)
                    row_slice = slice_slot_range(slot, written, written + 1)
                    _, ok = copy_items_into_slot(row_slice, [item])
                    if not ok:
                        # Stash the decoded item so the fallback _next_batch/__next__ never double-decodes it.
                        self._stashed_into_item = (chunk_index, idx, item)
                        if chunk_written > 0:
                            self.has_triggered_download = True
                            self.global_index += chunk_written
                            self.consumed_sample_count_in_curr_chunk += chunk_written
                        return -2 - written
                popleft()
                written += 1
                chunk_written += 1

            if chunk_written > 0:
                self.has_triggered_download = True
                self.global_index += chunk_written
                self.consumed_sample_count_in_curr_chunk += chunk_written

        return written

    def state_dict(self, num_samples_yielded: int = 0, num_workers: int = 1, batch_size: int = 1) -> dict[str, Any]:
        if self._ldv2_delegate is not None:
            if _is_in_dataloader_worker():
                raise RuntimeError("The method `state_dict` should only be called in the main process.")
            world_size = self.distributed_env.world_size
            ncn = self.num_canonical_nodes
            if ncn is None:
                ncn = (self._state_dict or {}).get("num_canonical_nodes") or (self._state_dict or {}).get(
                    "initial_world_size", world_size
                )
            base = self._ldv2_delegate.state_dict()
            effective_yielded = num_samples_yielded if num_samples_yielded > 0 else int(base.get("rows_yielded", 0))
            sample_in_epoch = (self._elastic_drop_first or 0) + effective_yielded * world_size
            payload: dict[str, Any] = {
                **base,
                "format": "ldv2",
                "num_samples_yielded": effective_yielded,
                "num_workers": num_workers or 1,
                "batch_size": batch_size,
                "current_epoch": self.current_epoch,
                "input_dir_path": self.input_dir.path,
                "input_dir_url": self.input_dir.url,
                "cache_dir_path": self.cache_dir.path,
                "drop_last": self.drop_last,
                "seed": self.seed,
                "world_size": world_size,
                "shuffle": self.shuffle,
                "state_version": 2,
                "sample_in_epoch": sample_in_epoch,
                "num_canonical_nodes": int(ncn),
                "initial_world_size": (self._state_dict or {}).get("initial_world_size", world_size),
                "initial_num_workers": (self._state_dict or {}).get("initial_num_workers", num_workers or 1),
                "initial_batch_size": (self._state_dict or {}).get("initial_batch_size", batch_size),
                "initial_num_nodes": (self._state_dict or {}).get(
                    "initial_num_nodes", max(1, int(self.distributed_env.num_nodes))
                ),
            }
            if (self._elastic_drop_first is not None and self._elastic_drop_first > 0) or (self._state_dict or {}).get(
                "resume_mode"
            ) == "elastic":
                payload["resume_mode"] = "elastic"
            if self._state_dict is not None:
                merged = dict(self._state_dict)
                merged.update(payload)
                return merged
            return payload
        if _is_in_dataloader_worker():
            raise RuntimeError("The method `state_dict` should only be called in the main process.")

        world_size = self.distributed_env.world_size
        ncn = self.num_canonical_nodes
        if ncn is None:
            ncn = (self._state_dict or {}).get("num_canonical_nodes") or (self._state_dict or {}).get(
                "initial_world_size", world_size
            )
        sample_in_epoch = (self._elastic_drop_first or 0) + num_samples_yielded * world_size

        payload = {
            "num_samples_yielded": num_samples_yielded,
            "num_workers": num_workers or 1,
            "batch_size": batch_size,
            "current_epoch": self.current_epoch,
            "input_dir_path": self.input_dir.path,
            "input_dir_url": self.input_dir.url,
            "cache_dir_path": self.cache_dir.path,
            "item_loader": self.item_loader.state_dict() if self.item_loader else None,
            "drop_last": self.drop_last,
            "seed": self.seed,
            "item_shuffle_window": self._item_shuffle_window,
            "world_size": world_size,
            "shuffle": self.shuffle,
            "subsampled_files": self.subsampled_files,
            "region_of_interest": self.region_of_interest,
            "state_version": 2,
            "sample_in_epoch": sample_in_epoch,
            "num_canonical_nodes": int(ncn),
            "initial_world_size": (self._state_dict or {}).get("initial_world_size", world_size),
            "initial_num_workers": (self._state_dict or {}).get("initial_num_workers", num_workers or 1),
            "initial_batch_size": (self._state_dict or {}).get("initial_batch_size", batch_size),
            "initial_num_nodes": (self._state_dict or {}).get(
                "initial_num_nodes", max(1, int(self.distributed_env.num_nodes))
            ),
        }
        if self._elastic_item_lists is not None or (self._state_dict or {}).get("resume_mode") == "elastic":
            payload["resume_mode"] = "elastic"

        if self._state_dict is not None:
            self._state_dict.update(payload)
            return self._state_dict
        return payload

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._ldv2_delegate is not None:
            if not state_dict:
                return
            if "snapshot_id" in state_dict:
                self._ldv2_delegate.load_state_dict(state_dict)
                self._ldv2_shared_plan = None
            if "current_epoch" in state_dict:
                self.current_epoch = int(state_dict["current_epoch"])
                self._ldv2_delegate.set_epoch(self.current_epoch)
            elif "epoch" in state_dict:
                self.current_epoch = int(state_dict["epoch"])
            # Distinguish DataLoader resume (num_samples_yielded/sample_in_epoch/resume_mode) from direct ds resume.
            if (
                int(state_dict.get("num_samples_yielded", 0)) > 0
                or int(state_dict.get("sample_in_epoch", 0)) > 0
                or state_dict.get("resume_mode") == "elastic"
            ):
                self._state_dict = dict(state_dict)
                self._ldv2_delegate._resume_skip = 0
            return
        if state_dict:
            # the state is restored within the workers
            self._state_dict = state_dict

    def reset_state_dict(self) -> None:
        self._state_dict = None
        self._elastic_item_lists = None
        self._elastic_drop_first = None
        self._stashed_into_item = None

    def _validate_state_dict(self) -> None:
        if self._force_override_state_dict:
            logger.warning(
                "Using state dict override, may lead to unexpected behavior if you're not certain what you're doing."
            )

        assert self._state_dict
        assert self.worker_env
        assert self.cache

        state: dict[str, Any] = self._state_dict
        if state["shuffle"] != self.shuffle:
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `shuffle` state doesn't match the current one. "
                    f"Found `{self.shuffle}` instead of `{state['shuffle']}`."
                )
            state["shuffle"] = self.shuffle
            logger.warning(
                f"Overriding state shuffle {state['shuffle']} to {self.shuffle}, "
                "this may lead to repeated or skipped datapoints within an episode."
            )

        if state["num_workers"] != self.worker_env.world_size:
            logger.info(
                "num_workers changed from %s to %s; using elastic resume (no duplicates).",
                state["num_workers"],
                self.worker_env.world_size,
            )

        # Note: We need to check whether the path has been resolved to its associated cache.
        # In this case, validate the cache folder is the same.
        if _should_replace_path(state["input_dir_path"]):
            cache_path = _try_create_cache_dir(
                input_dir=state["input_dir_path"] if state["input_dir_path"] else state["input_dir_url"],
                cache_dir=state.get("cache_dir_path"),
            )
            if cache_path != self.input_dir.path:
                if not self._force_override_state_dict:
                    raise ValueError(
                        "The provided `input_dir` path state doesn't match the current one. "
                        f"Found `{self.input_dir.path}` instead of `{cache_path}`."
                    )
                state["input_dir_path"] = self.input_dir.path
                logger.warning(
                    f"Overriding state input_dir_path {state['input_dir_path']} to {self.input_dir.path}, "
                    "this may lead to entirely different data loading."
                )

        elif state["input_dir_path"] != self.input_dir.path:
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `input_dir` path state doesn't match the current one. "
                    f"Found `{self.input_dir.path}` instead of `{state['input_dir_path']}`."
                )
            state["input_dir_path"] = self.input_dir.path
            logger.warning(
                f"Overriding state input_dir_path {state['input_dir_path']} to {self.input_dir.path}, "
                "this may lead to entirely different data loading."
            )

        if state["input_dir_url"] != self.input_dir.url:
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `input_dir` URL state doesn't match the current one. "
                    f"Found `{self.input_dir.url}` instead of `{state['input_dir_url']}`."
                )
            state["input_dir_url"] = self.input_dir.url
            logger.warning(
                f"Overriding state input_dir_url {state['input_dir_url']} to {self.input_dir.url}, "
                "this may lead to entirely different data loading."
            )

        if state["seed"] != self.seed:
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `seed` state doesn't match the current one. "
                    f"Found `{self.seed}` instead of `{state['seed']}`."
                )
            state["seed"] = self.seed
            logger.warning(
                f"Overriding state seed {state['seed']} to {self.seed}, "
                "this may lead to repeated or skipped datapoints within an episode."
            )

        if self.item_loader and state["item_loader"] != self.item_loader.state_dict():
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `item_loader` state doesn't match the current one. "
                    f"Found `{self.item_loader.state_dict()}` instead of `{state['item_loader']}`."
                )
            logger.warning(f"Overriding state item_loader {state['item_loader']} to {self.item_loader.state_dict()}.")
            state["item_loader"] = self.item_loader.state_dict()

        if "item_shuffle_window" not in state:
            # Pre-PR checkpoints omitted this field and used a full in-chunk permute.
            state["item_shuffle_window"] = 0
            self._item_shuffle_window = 0
            saved_item_window = None
        else:
            saved_item_window = resolve_item_shuffle_window(state["item_shuffle_window"])
        if saved_item_window is not None and saved_item_window != self._item_shuffle_window:
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `item_shuffle_window` state doesn't match the current one. "
                    f"Found `{self._item_shuffle_window}` instead of `{state['item_shuffle_window']}`."
                )
            state["item_shuffle_window"] = self._item_shuffle_window
            logger.warning(
                f"Overriding state item_shuffle_window {state['item_shuffle_window']} to {self._item_shuffle_window}, "
                "this may lead to repeated or skipped datapoints within an episode."
            )

        if state["drop_last"] != self.drop_last:
            if not self._force_override_state_dict:
                raise ValueError(
                    "The provided `drop_last` state doesn't match the current one. "
                    f"Found `{self.drop_last}` instead of `{state['drop_last']}`."
                )
            state["drop_last"] = self.drop_last
            logger.warning(f"Overriding state drop_last {state['drop_last']} to {self.drop_last}.")

        if state["num_samples_yielded"] > len(self):
            raise ValueError(
                "The provided `num_samples_yielded` state is greater than the dataset length. "
                f"Found `{state['num_samples_yielded']}` instead of `{len(self)}`."
            )

    def subset(self, indices: "Sequence[int] | slice") -> "StreamingDataset":
        """Return a copy restricted to the given global indices (or a ``slice``)."""
        from litdata.utilities.train_test_split import subset_dataset

        return subset_dataset(self, indices)

    def reset(self) -> None:
        self._close_reader()
        if self._ldv2_delegate is not None:
            self.current_epoch = 0
            self._state_dict = None
            self._elastic_item_lists = None
            self._elastic_drop_first = None
            self._forced_worker_env = None
            self._ldv2_shared_plan = None
            self._ldv2_worker_iter = None
            self._ldv2_delegate._rows_yielded = 0
            self._ldv2_delegate._resume_skip = 0
            self._ldv2_delegate._chunk_index_cache = None
            self.num_workers = 1
            self.batch_size = 1
            return
        # undo all the properties associated with original dataset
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
            "num_workers": 1,
            "batch_size": 1,
        }

        for prop, value in default_properties.items():
            setattr(self, prop, value)


def is_integer(value: str) -> bool:
    try:
        int(value)
        return True
    except Exception:
        return False


def _replay_sampling(num_samples_yielded: int, batch_size: int, num_workers: int) -> dict[int, int]:
    """This function replays the sampling from the dataloader."""
    divisible_num_batches_yielded = num_samples_yielded // (num_workers * batch_size)

    indexes = {}
    for worker_idx in range(num_workers):
        indexes[worker_idx] = divisible_num_batches_yielded * batch_size

    num_samples_yielded = num_samples_yielded - (num_workers * divisible_num_batches_yielded * batch_size)

    # take care of the reminder
    worker_idx = 0  # reset the worker_idx
    while True:
        if num_samples_yielded >= batch_size:
            indexes[worker_idx] += batch_size
            worker_idx = (worker_idx + 1) % num_workers
            num_samples_yielded -= batch_size
        else:
            indexes[worker_idx] += num_samples_yielded
            break
    return indexes


def _replay_chunks_sampling(
    workers_intervals: dict[int, list[Any]], indexes: dict[int, int]
) -> tuple[dict[int, int], dict[int, int]]:
    chunks_index = {}

    for worker_idx in range(len(workers_intervals)):
        chunks_index[worker_idx] = 0

    for worker_idx, intervals in workers_intervals.items():
        for interval in intervals:
            size = interval[2] - interval[1]
            if indexes[worker_idx] >= size:
                indexes[worker_idx] -= size
                chunks_index[worker_idx] += 1
            else:
                # We've reached the chunk where resuming needs to take place (for this worker)
                break

    return chunks_index, indexes
