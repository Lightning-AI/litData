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

import bisect
import contextlib
import logging
import os
import threading
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from contextlib import suppress
from copy import deepcopy
from functools import cached_property
from itertools import accumulate
from pathlib import Path
from time import time
from typing import Any, Optional

from filelock import FileLock, Timeout

from litdata.constants import _INDEX_FILENAME, _MAX_WAIT_TIME
from litdata.debugger import CAT_LOCK, emit_trace
from litdata.exceptions import ChunkWaitTimeoutError
from litdata.streaming.cache_state import CacheSharedState, open_cache_shared_state, scan_existing_chunks
from litdata.streaming.catalog import ShardCatalog, open_shard_catalog
from litdata.streaming.compression import _COMPRESSORS, Compressor
from litdata.streaming.downloader import get_downloader
from litdata.streaming.framed_zstd import is_in_file_compression
from litdata.streaming.item_loader import BaseItemLoader, Interval, PyTreeLoader, TokensLoader
from litdata.streaming.sampler import ChunkedIndex
from litdata.streaming.serializers import Serializer
from litdata.utilities._pytree import tree_unflatten, treespec_loads
from litdata.utilities.dataset_utilities import load_index_file
from litdata.utilities.path_safety import _join_within_root

logger = logging.getLogger("litdata.streaming.config")

_INDEX_CACHE_MAX_ENTRIES = 64
_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: OrderedDict[tuple[str, int, int, int, int, int], tuple[list[dict[str, Any]], dict[str, Any], Any]] = (
    OrderedDict()
)


def _load_index_cached(cache_dir: str) -> tuple[Any, dict[str, Any], Any]:
    """Load and parse index.json via node-shared mmap ShardCatalog (with JSON cache fallback).

    Compiles ``index.json`` once per node into an OS-page-cache-shared binary
    catalog so all ranks and workers share read-only mmap pages with near-zero
    per-process RSS. Falls back to stat-validated process-local JSON caching
    when ``LITDATA_MMAP_CATALOG=0`` or the runtime directory is unavailable.
    """
    catalog_result = open_shard_catalog(cache_dir)
    if catalog_result is not None:
        return catalog_result

    index_path = os.path.join(cache_dir, _INDEX_FILENAME)
    stat_key: tuple[str, int, int, int, int, int] | None = None
    try:
        st = os.stat(index_path)
        stat_key = (os.path.abspath(cache_dir), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    except OSError:
        stat_key = None

    if stat_key is not None:
        with _INDEX_CACHE_LOCK:
            cached = _INDEX_CACHE.get(stat_key)
            if cached is not None:
                _INDEX_CACHE.move_to_end(stat_key)
                chunks, raw_cfg, parsed_spec = cached
                return [dict(c) for c in chunks], deepcopy(raw_cfg), parsed_spec

    data = load_index_file(cache_dir)
    chunks = data["chunks"]
    raw_cfg = data["config"]
    parsed_spec = treespec_loads(raw_cfg["data_spec"]) if raw_cfg.get("data_spec") is not None else None

    if stat_key is not None:
        with _INDEX_CACHE_LOCK:
            _INDEX_CACHE[stat_key] = ([dict(c) for c in chunks], deepcopy(raw_cfg), parsed_spec)
            _INDEX_CACHE.move_to_end(stat_key)
            while len(_INDEX_CACHE) > _INDEX_CACHE_MAX_ENTRIES:
                _INDEX_CACHE.popitem(last=False)

    return chunks, dict(raw_cfg), parsed_spec


class ChunksConfig:
    def __init__(
        self,
        cache_dir: str,
        serializers: dict[str, Serializer],
        remote_dir: str | None,
        item_loader: BaseItemLoader | None = None,
        subsampled_files: list[str] | None = None,
        region_of_interest: list[tuple[int, int]] | None = None,
        storage_options: dict | None = None,
        session_options: dict | None = None,
    ) -> None:
        """Reads the index files associated a chunked dataset and enables to map an index to its chunk.

        Arguments:
            cache_dir: The path to cache folder.
            serializers: The serializers used to serialize and deserialize the chunks.
            remote_dir: The path to a remote folder where the data are located.
                The scheme needs to be added to the path.
            item_loader: The item loader used to load the data from the chunks.
            subsampled_files: List of subsampled chunk files loaded from `input_dir/index.json` file.
            region_of_interest: List of tuples of {start,end} of region of interest for each chunk.
            storage_options: Additional connection options for accessing storage services.
            session_options: Additional options for S3 session.

        """
        self._cache_dir = cache_dir
        self._intervals: list[Interval] = []
        self._config = None
        self._chunks = None
        self._remote_dir = remote_dir
        self._item_loader = item_loader or PyTreeLoader()
        self._storage_options = storage_options
        self._session_options = session_options

        # load data from `index.json` file (stat-validated process cache)
        _original_chunks, self._config, _parsed_spec = _load_index_cached(self._cache_dir)
        self._validate_item_loader()

        assert _original_chunks is not None

        self._local_to_orig_chunk_index: list[int] | None = None
        if subsampled_files is None:
            self._chunks = _original_chunks
        elif isinstance(_original_chunks, ShardCatalog):
            self._chunks = _original_chunks.subsample(subsampled_files)
        else:
            self._chunks = load_subsampled_chunks(subsampled_files, _original_chunks)
            # Map subsampled local chunk index -> original chunk index so CacheSharedState
            # (indexed over all original chunks) tracks refcounts & eviction on the right chunk.
            orig_by_name = {c["filename"]: i for i, c in enumerate(_original_chunks)}
            self._local_to_orig_chunk_index = [orig_by_name[c["filename"]] for c in self._chunks]

        if _parsed_spec is not None:
            self._config["data_spec"] = _parsed_spec

        assert self._chunks is not None
        self._item_loader.setup(self._config, self._chunks, serializers, region_of_interest)
        set_remote = getattr(self._item_loader, "set_remote_source", None)
        if callable(set_remote):
            set_remote(self._remote_dir, self._storage_options)
        self._intervals = self._item_loader.generate_intervals()
        self._length = self._intervals[-1][-1] if len(self._intervals) > 0 else 0
        self._downloader = None

        # Node-wide mmap CacheSharedState (opened lazily only when remote/eviction coordination runs).
        self._cache_state: CacheSharedState | None = None
        self._cache_state_checked: bool = False
        self._cache_state_lock = threading.Lock()
        self._local_path_to_chunk_indexes: dict[str, list[int]] | None = None

        # In-process "file is visible" Events, set after atomic publish (download or decompress).
        self._file_published: dict[str, threading.Event] = {}
        self._file_published_lock = threading.Lock()

        if remote_dir:
            self._downloader = get_downloader(
                remote_dir, cache_dir, self._chunks, self._storage_options, self._session_options
            )
            self._bind_downloader_callbacks(self._downloader)

        self._compressor_name = self._config["compression"]
        self._compressor: Compressor | None = None

        if self._compressor_name:
            if len(_COMPRESSORS) == 0:
                raise ValueError(
                    "No compression algorithms are installed. To use zstd compression,  run `pip install zstd`."
                )
            # Batch/sample frames live inside ``.bin``; do not whole-file inflate.
            if is_in_file_compression(self._config.get("compression_level")):
                if self._compressor_name not in _COMPRESSORS:
                    raise ValueError(
                        f"The provided compression {self._compressor_name} isn't available in {sorted(_COMPRESSORS)}",
                    )
                self._compressor = None
            elif self._compressor_name not in _COMPRESSORS:
                raise ValueError(
                    f"The provided compression {self._compressor_name} isn't available in {sorted(_COMPRESSORS)}",
                )
            else:
                self._compressor = _COMPRESSORS[self._compressor_name]

        self._skip_chunk_indexes_deletion: list[int] | None = None
        # Chunk indexes that are shared across workers on this node. Shared chunks are
        # reference-counted *eagerly* (incremented at iteration start by the reader), so their
        # lazy download-time increment is skipped to keep the count balanced. See reader.py.
        self._shared_chunk_indexes: set[int] = set()
        # Non-shared chunks incremented lazily at prefetch/download time by this worker.
        # Tracked (PID-scoped for fork safety) so early-break / aborted-epoch / same-process
        # resume can release every unread prefetched refcount without children double-decrementing
        # refs owned by a parent process.
        self._held_lazy_refs: dict[int, int] = {}
        self._held_lazy_refs_lock = threading.Lock()
        self._held_lazy_refs_owner_pid: int = os.getpid()
        self.zero_based_roi: list[tuple[int, int]] | None = None
        self._zero_based_roi_ends: list[int] | None = None
        # Memoizes ``__getitem__`` results per chunk_index (invariant once the config is loaded);
        # avoids rebuilding the chunk path on every item read.
        self._chunk_meta_cache: dict[int, tuple[str, int, int]] = {}
        # Optional pre-built read-only list of (local_chunkpath, begin, filesize_bytes) indexed by
        # chunk_index for lock-free O(1) lookup across concurrent threads.
        self._chunk_meta_list: list[tuple[str, int, int]] | None = None
        self._original_chunks_for_size_map: Any = _original_chunks
        self._filename_to_size_map: dict[str, int] | None = None

    @property
    def filename_to_size_map(self) -> dict[str, int]:
        if self._filename_to_size_map is None:
            size_map: dict[str, int] = {}
            orig = self._original_chunks_for_size_map
            decompressed = self._decompressed_filename
            if isinstance(orig, ShardCatalog):
                for i in range(len(orig)):
                    filename_without_compression = decompressed(orig.filename(i))
                    size_map[filename_without_compression] = int(orig.chunk_bytes(i) or 0)
            else:
                for cnk in orig:
                    # files downloaded while reading are decompressed, so store the name without compression
                    filename_without_compression = decompressed(cnk["filename"])
                    size_map[filename_without_compression] = cnk["chunk_bytes"]
            self._filename_to_size_map = size_map
        return self._filename_to_size_map

    @filename_to_size_map.setter
    def filename_to_size_map(self, value: dict[str, int]) -> None:
        self._filename_to_size_map = value

    def _bind_downloader_callbacks(self, downloader: Any) -> None:
        """Bind weakref-backed callbacks on ``downloader`` to avoid a ChunksConfig <-> Downloader cycle."""
        cfg_ref = weakref.ref(self)

        def _on_file_published(path: str) -> None:
            cfg = cfg_ref()
            if cfg is not None:
                cfg.notify_file_published(path)

        def _cache_state_provider(max_cache_bytes: int = 0) -> CacheSharedState | None:
            cfg = cfg_ref()
            return cfg._get_or_open_cache_state(max_cache_bytes) if cfg is not None else None

        def _to_original_chunk_index(chunk_index: int) -> int:
            cfg = cfg_ref()
            return cfg._to_original_chunk_index(chunk_index) if cfg is not None else int(chunk_index)

        downloader._on_file_published = _on_file_published
        downloader._cache_state_provider = _cache_state_provider
        downloader._to_original_chunk_index = _to_original_chunk_index

    def _to_original_chunk_index(self, chunk_index: int) -> int:
        chunks = self._chunks
        if isinstance(chunks, ShardCatalog):
            return chunks.to_original_index(chunk_index)
        idx_map = getattr(self, "_local_to_orig_chunk_index", None)
        if idx_map is not None:
            return int(idx_map[chunk_index])
        return int(chunk_index)

    def _get_or_open_cache_state(self, max_cache_bytes: int = 0) -> CacheSharedState | None:
        if self._cache_state is not None:
            return self._cache_state
        if self._cache_state_checked:
            return None
        with self._cache_state_lock:
            if self._cache_state is not None:
                return self._cache_state
            if self._cache_state_checked:
                return None
            orig = self._original_chunks_for_size_map
            n_orig = len(orig) if orig is not None else 0
            try:
                self._cache_state = open_cache_shared_state(self._cache_dir, n_orig, max_cache_bytes=max_cache_bytes)
            finally:
                self._cache_state_checked = True
            return self._cache_state

    @property
    def cache_state(self) -> CacheSharedState | None:
        """Lazily opened node-wide mmap ``CacheSharedState`` for ``self._cache_dir``."""
        return self._get_or_open_cache_state()

    def sync_cache_state_from_disk(self, *, force: bool = False) -> int | None:
        """Synchronize ``CacheSharedState`` once with chunks already present in ``self._cache_dir``."""
        cs = self._get_or_open_cache_state()
        if cs is None:
            return None
        if cs.initialized and not force:
            return cs.used_bytes
        # O(1) fast path for cold empty cache directories (avoids materializing N filenames).
        try:
            with os.scandir(self._cache_dir) as entries:
                has_any = any(e.name != _INDEX_FILENAME for e in entries)
        except OSError:
            has_any = False
        if not has_any:
            return cs.sync_from_disk({}, force=force)
        orig = self._original_chunks_for_size_map
        decompressed = self._decompressed_filename
        if isinstance(orig, ShardCatalog):
            filenames = [decompressed(orig.filename(i)) for i in range(len(orig))]
            sizes = [int(orig.chunk_bytes(i) or 0) for i in range(len(orig))]
        else:
            filenames = [decompressed(c["filename"]) for c in orig]
            sizes = [int(c.get("chunk_bytes") or 0) for c in orig]
        present = scan_existing_chunks(self._cache_dir, filenames, sizes)
        return cs.sync_from_disk(present, force=force)

    def _get_chunk_indexes_from_local_path(self, local_chunkpath: str) -> list[int]:
        """Resolve a decompressed local chunk path back to all matching local chunk indexes."""
        if self._local_path_to_chunk_indexes is None:
            meta_list = self.prepopulate_chunk_meta()
            mapping: dict[str, list[int]] = {}
            for idx, meta in enumerate(meta_list):
                mapping.setdefault(os.path.abspath(meta[0]), []).append(idx)
            self._local_path_to_chunk_indexes = mapping
        return self._local_path_to_chunk_indexes.get(os.path.abspath(local_chunkpath), [])

    def _get_chunk_index_from_local_path(self, local_chunkpath: str) -> int | None:
        """Resolve a decompressed local chunk path back to its local ``chunk_index``."""
        matches = self._get_chunk_indexes_from_local_path(local_chunkpath)
        return matches[0] if matches else None

    def prepopulate_chunk_meta(self) -> list[tuple[str, int, int]]:
        """Build a read-only table of chunk metadata for lock-free concurrent thread reads."""
        if self._chunk_meta_list is not None:
            return self._chunk_meta_list
        assert self._chunks is not None
        cache_dir = self._cache_dir
        intervals = self._intervals
        decompressed = self._decompressed_filename
        meta_list: list[tuple[str, int, int]] = []
        if isinstance(self._chunks, ShardCatalog):
            chunks = self._chunks
            for idx in range(len(chunks)):
                filename = decompressed(chunks.filename(idx))
                local_chunkpath = _join_within_root(cache_dir, filename, "chunk filename")
                meta_list.append((local_chunkpath, intervals[idx][0], int(chunks.chunk_bytes(idx) or 0)))
        else:
            for idx, chunk in enumerate(self._chunks):
                filename = decompressed(chunk["filename"])
                local_chunkpath = _join_within_root(cache_dir, filename, "chunk filename")
                meta_list.append((local_chunkpath, intervals[idx][0], chunk["chunk_bytes"]))
        self._chunk_meta_list = meta_list
        return meta_list

    def clone_for_worker(self, item_loader: BaseItemLoader) -> "ChunksConfig":
        """Create a lightweight worker view sharing immutable chunk index & metadata."""
        self.prepopulate_chunk_meta()
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        if isinstance(self._chunks, ShardCatalog):
            clone._chunks = self._chunks.clone_view()
        clone._item_loader = item_loader
        clone._skip_chunk_indexes_deletion = None
        clone._shared_chunk_indexes = set()
        clone._held_lazy_refs = {}
        clone._held_lazy_refs_lock = threading.Lock()
        clone._held_lazy_refs_owner_pid = os.getpid()
        clone._cache_state_lock = threading.Lock()
        clone._chunk_meta_cache = {}
        clone._file_published = {}
        clone._file_published_lock = threading.Lock()
        if self._remote_dir and clone._chunks is not None:
            clone._downloader = get_downloader(
                self._remote_dir, self._cache_dir, clone._chunks, self._storage_options, self._session_options
            )
            clone._bind_downloader_callbacks(clone._downloader)
        return clone

    def can_delete(self, chunk_index: int) -> bool:
        if self._skip_chunk_indexes_deletion is None:
            return True
        return chunk_index not in self._skip_chunk_indexes_deletion

    def _chunk_lock_filepath(self, chunk_index: int) -> str:
        """The (decompressed) local chunk path whose ``.cnt``/``.lock`` files hold the refcount."""
        chunk_filepath, _, _ = self[ChunkedIndex(index=-1, chunk_index=chunk_index)]
        return chunk_filepath

    def _decompressed_filename(self, filename: str) -> str:
        if self._compressor is None:
            return filename
        parent, separator, basename = filename.rpartition("/")
        return parent + separator + basename.replace(f".{self._compressor_name}", "")

    def remaining_locks(self, chunk_index: int) -> int:
        """Return the current reference count held on a chunk (0 if none)."""
        cs = self._get_or_open_cache_state()
        if cs is not None:
            return cs.refcount(self._to_original_chunk_index(chunk_index))

        countpath = self._chunk_lock_filepath(chunk_index) + ".cnt"
        if not os.path.exists(countpath):
            return 0
        with suppress(FileNotFoundError), open(countpath) as count_f:
            try:
                return int(count_f.read().strip())
            except Exception:
                return 1
        return 0

    def record_lazy_ref(self, chunk_index: int) -> None:
        """Record a non-shared lazy refcount acquired by this worker."""
        cur_pid = os.getpid()
        with self._held_lazy_refs_lock:
            if cur_pid != self._held_lazy_refs_owner_pid:
                self._held_lazy_refs.clear()
                self._held_lazy_refs_owner_pid = cur_pid
            self._held_lazy_refs[chunk_index] = self._held_lazy_refs.get(chunk_index, 0) + 1

    def consume_lazy_ref(self, chunk_index: int) -> bool:
        """Consume one recorded non-shared lazy refcount for ``chunk_index``."""
        cur_pid = os.getpid()
        with self._held_lazy_refs_lock:
            if cur_pid != self._held_lazy_refs_owner_pid:
                self._held_lazy_refs.clear()
                self._held_lazy_refs_owner_pid = cur_pid
                return False
            cur = self._held_lazy_refs.get(chunk_index, 0)
            if cur <= 0:
                return False
            if cur == 1:
                del self._held_lazy_refs[chunk_index]
            else:
                self._held_lazy_refs[chunk_index] = cur - 1
            return True

    def release_held_lazy_refs(self) -> None:
        """Release all remaining non-shared lazy refcounts held by this worker (e.g. on early break)."""
        cur_pid = os.getpid()
        with self._held_lazy_refs_lock:
            if cur_pid != self._held_lazy_refs_owner_pid:
                # Never release refcounts inherited from a parent across fork().
                self._held_lazy_refs.clear()
                self._held_lazy_refs_owner_pid = cur_pid
                return
            if not self._held_lazy_refs:
                return
            remaining = dict(self._held_lazy_refs)
            self._held_lazy_refs.clear()
        cs = self._cache_state
        for chunk_index, count in remaining.items():
            last_rc = 0
            for _ in range(count):
                last_rc = self._decrement_local_lock_raw(chunk_index)
            if cs is not None and last_rc == 0:
                cs.mark_evictable(self._to_original_chunk_index(chunk_index))

    def increment_local_lock(self, chunk_index: int) -> None:
        """Add one reference to a chunk's local lock (a co-reader intends to use it)."""
        if self._downloader is None and self._compressor is None:
            return
        cs = self._get_or_open_cache_state()
        if cs is not None:
            emit_trace("lock", "B", CAT_LOCK, op="increment", chunk=chunk_index)
            curr_count = cs.increment_ref(self._to_original_chunk_index(chunk_index))
            emit_trace("lock", "E", CAT_LOCK, op="increment", chunk=chunk_index, count=curr_count)
            return
        if self._downloader is not None:
            self._downloader._increment_local_lock(self._chunk_lock_filepath(chunk_index), chunk_index)
            return
        # Local compressed dataset with legacy .cnt fallback.
        countpath = self._chunk_lock_filepath(chunk_index) + ".cnt"
        with suppress(Timeout, FileNotFoundError, PermissionError), FileLock(countpath + ".lock", timeout=1):
            try:
                with open(countpath) as count_f:
                    curr_count = int(count_f.read().strip())
            except Exception:
                curr_count = 0
            with open(countpath, "w+") as count_f:
                count_f.write(str(curr_count + 1))

    def decrement_local_lock(self, chunk_index: int) -> int:
        """Remove one reference from a chunk's local lock; return the remaining count.

        Moved here (from ``PrepareChunksThread``) so the reader can release eagerly-acquired locks
        during teardown without depending on the prefetch thread still being alive.
        """
        if self._downloader is None and self._compressor is None:
            return 0
        if chunk_index not in self._shared_chunk_indexes:
            self.consume_lazy_ref(chunk_index)
        return self._decrement_local_lock_raw(chunk_index)

    def _decrement_local_lock_raw(self, chunk_index: int) -> int:
        cs = self._get_or_open_cache_state()
        if cs is not None:
            emit_trace("lock", "B", CAT_LOCK, op="decrement", chunk=chunk_index)
            curr_count = cs.decrement_ref(self._to_original_chunk_index(chunk_index))
            emit_trace("lock", "E", CAT_LOCK, op="decrement", chunk=chunk_index, count=curr_count)
            return curr_count

        countpath = self._chunk_lock_filepath(chunk_index) + ".cnt"
        lock_path = countpath + ".lock"
        curr_count = 0
        remove_lock = False
        with suppress(Timeout, FileNotFoundError, PermissionError), FileLock(lock_path, timeout=3):
            if os.path.exists(countpath):
                with open(countpath) as count_f:
                    try:
                        curr_count = int(count_f.read().strip())
                    except Exception:
                        curr_count = 1
                curr_count -= 1
                if curr_count <= 0:
                    with suppress(FileNotFoundError, PermissionError):
                        os.remove(countpath)
                    remove_lock = True
                else:
                    with open(countpath, "w+") as count_f:
                        emit_trace("lock", "B", CAT_LOCK, op="decrement", chunk=chunk_index, count=curr_count)
                        count_f.write(str(curr_count))
                        emit_trace("lock", "E", CAT_LOCK, op="decrement", chunk=chunk_index, count=curr_count)
            else:
                remove_lock = True
        # FileLock doesn't delete its lock file on release — we clean it up manually.
        # This must happen after release (Windows can't delete open files) and after the
        # work is done (on Linux, deleting an in-use lock file lets other processes lock
        # on a new inode, bypassing mutual exclusion).
        if remove_lock:
            with suppress(FileNotFoundError, PermissionError):
                os.remove(lock_path)
        return curr_count

    @property
    def skip_chunk_indexes_deletion(self) -> list[int] | None:
        return self._skip_chunk_indexes_deletion

    @skip_chunk_indexes_deletion.setter
    def skip_chunk_indexes_deletion(self, skip_chunk_indexes_deletion: list[int]) -> None:
        self._skip_chunk_indexes_deletion = skip_chunk_indexes_deletion

    def download_chunk_from_index(self, chunk_index: int, skip_lock: bool = False) -> None:
        # ``hf://`` parquet is opened with fsspec range reads; do not GET the whole file.
        if getattr(self._item_loader, "uses_direct_remote", False) is True:
            return

        local_chunkpath = self.download_filepath(chunk_index)
        lock_chunkpath = self._chunk_lock_filepath(chunk_index)

        # Shared chunks are reference-counted eagerly by the reader (before any reading), so their
        # download-time increment is skipped here to avoid double-counting. Non-shared chunks keep
        # the original pay-as-you-download refcounting.
        lazily_ref_counted = chunk_index not in self._shared_chunk_indexes

        # Compressed chunks remove their `.zstd` source once inflated; if the decompressed `.bin`
        # is already on disk, avoid re-downloading the compressed archive from remote storage.
        has_managed_cache = self._downloader is not None or self._compressor is not None
        if lock_chunkpath != local_chunkpath and os.path.exists(lock_chunkpath):
            if has_managed_cache and not skip_lock and lazily_ref_counted:
                self.increment_local_lock(chunk_index)
                self.record_lazy_ref(chunk_index)
            return

        if os.path.exists(local_chunkpath):
            self.try_decompress(local_chunkpath)

            if has_managed_cache and not skip_lock and lazily_ref_counted:
                # We don't want to redownload the base, but we should mark
                # it as having been requested by something
                self.increment_local_lock(chunk_index)
                self.record_lazy_ref(chunk_index)
            return

        if self._downloader is None:
            return

        did_lazy_inc = False
        if not skip_lock and lazily_ref_counted:
            self.increment_local_lock(chunk_index)
            self.record_lazy_ref(chunk_index)
            did_lazy_inc = True

        try:
            self._downloader.download_chunk_from_index(chunk_index)
            self.try_decompress(local_chunkpath)
        except BaseException:
            if did_lazy_inc:
                self.decrement_local_lock(chunk_index)
            raise

    def download_chunk_bytes_from_index(self, chunk_index: int, offset: int, length: int) -> bytes:
        local_chunkpath = self.download_filepath(chunk_index)

        if os.path.exists(local_chunkpath):
            with open(local_chunkpath, "rb") as f:
                f.seek(offset)
                return f.read(length)

        if self._compressor is not None:
            raise ValueError(
                "The `download_chunk_bytes_from_index` method is not supported for compressed chunks. "
                "Please, use `download_chunk_from_index` instead."
            )

        if self._downloader is None:
            raise RuntimeError("The downloader is not initialized. Please, initialize it before downloading chunks.")

        return self._downloader.download_chunk_bytes_from_index(chunk_index, offset, length)

    def notify_file_published(self, local_filepath: str) -> None:
        """Mark ``local_filepath`` as atomically published and, if it is a readable chunk, signal ready."""
        path = os.path.abspath(local_filepath)
        with self._file_published_lock:
            event = self._file_published.get(path)
            if event is None:
                event = threading.Event()
                self._file_published[path] = event
            event.set()

    def wait_file_published(self, local_filepath: str, timeout: float) -> bool:
        """Wait for an in-process publish Event; fall back to ``exists`` for other workers."""
        path = os.path.abspath(local_filepath)
        with self._file_published_lock:
            event = self._file_published.get(path)
            if event is None:
                event = threading.Event()
                self._file_published[path] = event
        if event.wait(timeout=timeout):
            return True
        return os.path.exists(path)

    def _remove_compressed_source(self, local_chunkpath: str, target_local_chunkpath: str) -> None:
        """Drop the compressed download once the decompressed chunk is on disk."""
        if local_chunkpath == target_local_chunkpath:
            return
        with contextlib.suppress(FileNotFoundError, PermissionError):
            os.remove(local_chunkpath)

    def try_decompress(self, local_chunkpath: str) -> None:
        if self._compressor is None:
            return

        relative_path = Path(local_chunkpath).relative_to(self._cache_dir).as_posix()
        filename = self._decompressed_filename(relative_path)
        target_local_chunkpath = _join_within_root(self._cache_dir, filename, "decompressed chunk filename")

        if os.path.exists(target_local_chunkpath):
            self._remove_compressed_source(local_chunkpath, target_local_chunkpath)
            return

        # Wait until the downloader publishes the compressed file, or another worker
        # publishes the decompressed target. Cross-process downloads still fall back to exists.
        start_time = time()
        while not os.path.exists(target_local_chunkpath) and not os.path.exists(local_chunkpath):
            self.wait_file_published(local_chunkpath, 0.05)
            self.wait_file_published(target_local_chunkpath, 0.0)
            if (time() - start_time) > _MAX_WAIT_TIME:
                raise ChunkWaitTimeoutError(local_chunkpath, time() - start_time)

        if os.path.exists(target_local_chunkpath):
            self._remove_compressed_source(local_chunkpath, target_local_chunkpath)
            return

        decompress_lock = _join_within_root(self._cache_dir, filename + ".decompress.lock", "decompression lock")
        try:
            with FileLock(decompress_lock, timeout=_MAX_WAIT_TIME):
                if os.path.exists(target_local_chunkpath):
                    self._remove_compressed_source(local_chunkpath, target_local_chunkpath)
                    return

                assert self._chunks is not None
                chunk_index = self._get_chunk_index_from_filename(relative_path)
                expected_bytes = int(self._chunks[chunk_index]["chunk_bytes"])
                tmp_path = _join_within_root(
                    self._cache_dir,
                    f"{filename}.tmp.{os.getpid()}.{threading.get_ident()}",
                    "decompression temporary file",
                )
                try:
                    self._compressor.decompress_file(local_chunkpath, tmp_path)
                    if os.stat(tmp_path).st_size < expected_bytes:
                        raise OSError(
                            f"Decompressed chunk {target_local_chunkpath} is smaller than expected "
                            f"({os.stat(tmp_path).st_size} < {expected_bytes})."
                        )
                    os.replace(tmp_path, target_local_chunkpath)
                    self.notify_file_published(target_local_chunkpath)
                except Exception:
                    with contextlib.suppress(FileNotFoundError, PermissionError):
                        os.remove(tmp_path)
                    raise
                self._remove_compressed_source(local_chunkpath, target_local_chunkpath)
        finally:
            # FileLock leaves its lock file behind; remove after release.
            with contextlib.suppress(Exception):
                os.remove(decompress_lock)

    @property
    def intervals(self) -> list[Interval]:
        if self._intervals is None:
            raise RuntimeError("The intervals should be defined.")
        return self._intervals

    @property
    def num_bytes(self) -> int:
        if self._config is None:
            raise RuntimeError("The config should be defined.")
        assert self._chunks is not None
        if isinstance(self._chunks, ShardCatalog):
            return self._chunks.total_bytes
        return sum(c["chunk_bytes"] for c in self._chunks)

    @property
    def data_format(self) -> Any:
        if self._config is None:
            raise RuntimeError("The config should be defined.")
        return self._config["data_format"]

    @property
    def data_format_unflattened(self) -> Any:
        if self._config is None:
            raise RuntimeError("The config should be defined.")
        return tree_unflatten(self._config["data_format"], self._config["data_spec"])

    @property
    def compression(self) -> Any:
        if self._config is None:
            raise RuntimeError("The config should be defined.")
        return self._config["compression"]

    @property
    def chunk_bytes(self) -> int:
        if self._config is None:
            raise RuntimeError("The config should be defined.")
        return self._config["chunk_bytes"]

    @property
    def config(self) -> dict[str, Any]:
        if self._config is None:
            raise RuntimeError("The config should be defined.")
        return self._config

    @cached_property
    def _keyed_view(self) -> tuple[list[int], dict[int, list[int]]] | None:
        """Map original chunks to all their occurrences in this view, lazily on the first key lookup."""
        original = self._original_chunks_for_size_map
        if len(original) == len(self.intervals) and all(
            self._to_original_chunk_index(i) == i
            and iv.chunk_start == iv.roi_start_idx
            and iv.chunk_end == iv.roi_end_idx
            for i, iv in enumerate(self.intervals)
        ):
            return None

        ends = list(accumulate(int(chunk["chunk_size"]) for chunk in original))
        locations: dict[int, list[int]] = defaultdict(list)
        for local in range(len(self.intervals)):
            locations[self._to_original_chunk_index(local)].append(local)
        return ends, locations

    def _resolve_key_location(self, global_index: int, chunk_index: int, chunk_offset: int) -> ChunkedIndex | None:
        """Translate a root keys/ entry to an included row, even if a chunk occurs more than once."""
        view = self._keyed_view
        if view is None:
            if chunk_index < 0:
                return ChunkedIndex(*self._get_chunk_index_from_index(global_index))
            return ChunkedIndex(index=chunk_offset, chunk_index=chunk_index)

        ends, locations = view
        if chunk_index < 0:  # Older key stores only contain the global row index.
            chunk_index = bisect.bisect_right(ends, global_index)
        if chunk_index not in locations:
            return None
        offset = global_index - (ends[chunk_index - 1] if chunk_index else 0)
        for local in locations[chunk_index]:
            interval = self.intervals[local]
            index = interval.chunk_start + offset
            if interval.roi_start_idx <= index < interval.roi_end_idx:
                return ChunkedIndex(index=index, chunk_index=local)
        return None

    def _get_chunk_index_from_index(self, index: int) -> tuple[int, int]:
        if self.zero_based_roi is None:
            # zero_based_roi is a list of tuples (start, end),
            # to efficiently find the chunk index.
            # Example:
            #  self._intervals = [(0, 5, 10, 10), (10, 10, 20, 20)]
            #  self.zero_based_roi = [(0, 5), (5, 15)]

            zero_based: list[tuple[int, int]] = []
            ends: list[int] = []
            start = 0
            for curr_interval in self._intervals:
                diff = curr_interval[2] - curr_interval[1]  # roi_start, roi_end
                end = start + diff
                zero_based.append((start, end))
                ends.append(end)
                start = end
            # Publish ends BEFORE zero_based_roi so readers never see zero_based_roi without ends.
            self._zero_based_roi_ends = ends
            self.zero_based_roi = zero_based

        ends_opt = self._zero_based_roi_ends
        zero_based = self.zero_based_roi
        # Negative indices count from the end, as in a list.
        position = index + ends_opt[-1] if index < 0 and ends_opt else index
        if position >= 0 and ends_opt is not None and zero_based is not None:
            chunk_index = bisect.bisect_right(ends_opt, position)
            if chunk_index < len(zero_based):
                internal = zero_based[chunk_index]
                if internal[0] <= position < internal[1]:
                    real_index_to_read_from = self._intervals[chunk_index][1] + (position - internal[0])
                    return real_index_to_read_from, chunk_index

        raise ValueError(
            f"The provided index {index} didn't find a match within the chunk intervals {self._intervals}."
        )

    def get_chunk_meta(self, chunk_index: int) -> tuple[str, int, int]:
        """Return ``(local_chunkpath, begin, filesize_bytes)`` for ``chunk_index``."""
        meta_list = self._chunk_meta_list
        if meta_list is not None:
            return meta_list[chunk_index]

        cached = self._chunk_meta_cache.get(chunk_index)
        if cached is not None:
            return cached

        assert self._chunks is not None
        if isinstance(self._chunks, ShardCatalog):
            raw_filename = self._chunks.filename(chunk_index)
            filesize_bytes = int(self._chunks.chunk_bytes(chunk_index) or 0)
        else:
            chunk = self._chunks[chunk_index]
            raw_filename = chunk["filename"]
            filesize_bytes = chunk["chunk_bytes"]

        filename = self._decompressed_filename(raw_filename)
        local_chunkpath = _join_within_root(self._cache_dir, filename, "chunk filename")

        begin = self._intervals[chunk_index][0]

        meta = (local_chunkpath, begin, filesize_bytes)
        self._chunk_meta_cache[chunk_index] = meta
        return meta

    def __getitem__(self, index: ChunkedIndex) -> tuple[str, int, int]:
        """Find the associated chunk metadata."""
        return self.get_chunk_meta(index.chunk_index)

    def download_filepath(self, chunk_index: int) -> str:
        """The raw on-disk path that the chunk is downloaded to before any decompression."""
        assert self._chunks is not None
        raw_filename = (
            self._chunks.filename(chunk_index)
            if isinstance(self._chunks, ShardCatalog)
            else self._chunks[chunk_index]["filename"]
        )
        return _join_within_root(self._cache_dir, raw_filename, "chunk filename")

    def _get_chunk_index_from_filename(self, chunk_filename: str) -> int:
        """Retrieves the associated chunk_index for a given chunk filename."""
        assert self._chunks is not None
        if isinstance(self._chunks, ShardCatalog):
            found = self._chunks.find_filename(chunk_filename)
            if found is not None:
                return found
            raise ValueError(f"The provided filename doesn't exist {chunk_filename}.")
        for chunk_index, chunk in enumerate(self._chunks):
            if chunk["filename"] == chunk_filename:
                return chunk_index
        raise ValueError(f"The provided filename doesn't exist {chunk_filename}.")

    @classmethod
    def load(
        cls,
        cache_dir: str,
        serializers: dict[str, Serializer],
        remote_dir: str | None = None,
        item_loader: BaseItemLoader | None = None,
        subsampled_files: list[str] | None = None,
        region_of_interest: list[tuple[int, int]] | None = None,
        storage_options: dict | None = None,
        session_options: dict | None = None,
    ) -> Optional["ChunksConfig"]:
        cache_index_filepath = os.path.join(cache_dir, _INDEX_FILENAME)

        if isinstance(remote_dir, str):
            # for remote_dir, we try downloading `index.json` file.
            # If the files are stored on HF, they don't have an index file, so we can skip downloading it.
            if remote_dir.startswith("hf://"):
                if not os.path.exists(cache_index_filepath):
                    raise RuntimeError(
                        f"This should not have happened. No index.json file found in cache: {cache_index_filepath}"
                    )
            else:
                downloader = get_downloader(remote_dir, cache_dir, [], storage_options, session_options)
                downloader.download_file(os.path.join(remote_dir, _INDEX_FILENAME), cache_index_filepath)

        if not os.path.exists(cache_index_filepath):
            return None

        return ChunksConfig(
            cache_dir,
            serializers,
            remote_dir,
            item_loader,
            subsampled_files,
            region_of_interest,
            storage_options,
            session_options,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # threading.Lock / Event are not picklable (DataLoader spawn / deepcopy).
        state["_file_published"] = {}
        state["_file_published_lock"] = None
        state["_held_lazy_refs"] = {}
        state["_held_lazy_refs_lock"] = None
        state["_shared_chunk_indexes"] = set()
        # Re-open CacheSharedState lazily in the spawned worker (zero FD transfer).
        state["_cache_state"] = None
        state["_cache_state_checked"] = False
        state["_cache_state_lock"] = None
        # Drop lazily-rebuilt O(N) metadata caches so spawn pickles stay tiny with ShardCatalog.
        state["_local_path_to_chunk_indexes"] = None
        state["_chunk_meta_list"] = None
        state["_chunk_meta_cache"] = {}
        state["_filename_to_size_map"] = None
        state.pop("_keyed_view", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._file_published = {}
        self._file_published_lock = threading.Lock()
        self._held_lazy_refs = {}
        self._held_lazy_refs_lock = threading.Lock()
        self._held_lazy_refs_owner_pid = os.getpid()
        self._cache_state_lock = threading.Lock()
        if not hasattr(self, "_shared_chunk_indexes") or self._shared_chunk_indexes is None:
            self._shared_chunk_indexes = set()
        if not hasattr(self, "_cache_state"):
            self._cache_state = None
        if not hasattr(self, "_cache_state_checked"):
            self._cache_state_checked = False
        if not hasattr(self, "_local_path_to_chunk_indexes"):
            self._local_path_to_chunk_indexes = None
        if self._downloader is not None:
            self._bind_downloader_callbacks(self._downloader)

    def __len__(self) -> int:
        return self._length

    def _validate_item_loader(self) -> None:
        assert self._config
        if "item_loader" in self._config:
            if self._item_loader.__class__.__name__ != self._config["item_loader"]:
                item_loader = self._config["item_loader"]
                raise ValueError(f"Please, use Cache(..., item_loader={item_loader}(...))")
        else:
            if (
                len(self._config["data_format"]) == 1
                and self._config["data_format"][0].startswith("no_header_tensor")
                and not isinstance(self._item_loader, TokensLoader)
            ):
                raise ValueError("Please, use Cache(..., item_loader=TokensLoader(block_size=...))")


def load_subsampled_chunks(subsampled_files: list[str], original_chunks: Sequence[Any]) -> Any:
    """Loads Chunks based on subsample provided."""
    if isinstance(original_chunks, ShardCatalog):
        return original_chunks.subsample(subsampled_files)
    # Fast path for the common case where subsampled_files matches original_chunks in order.
    if len(subsampled_files) == len(original_chunks) and all(
        f == c["filename"] for f, c in zip(subsampled_files, original_chunks)
    ):
        return original_chunks

    _subsampled_chunks: list[dict[str, Any]] = [{} for _ in range(len(subsampled_files))]

    assert len(_subsampled_chunks) == len(subsampled_files)

    filename_dict = defaultdict(list)

    # Populate the dictionary with filenames and their indices
    for index, filename in enumerate(subsampled_files):
        filename_dict[filename].append(index)

    for curr_chunk in original_chunks:
        if curr_chunk["filename"] in filename_dict:
            for idx in filename_dict[curr_chunk["filename"]]:
                _subsampled_chunks[idx] = curr_chunk

    # if any idx of _subsampled_chunks is None, means,
    # some elements in subsampled_files were not actually part of chunks
    # raise error
    if any(not _subsampled_chunk for _subsampled_chunk in _subsampled_chunks):
        raise ValueError(
            "Mismatch in subsampled files and the chunks loaded",
            "Make sure subsampled chunks are actually part of the original chunk",
        )

    return _subsampled_chunks
