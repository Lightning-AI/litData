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
"""Unified storage backend abstraction for LitData v1 and LDV2 ``StreamingDataset``.

Format detection, URI normalization, metadata queries, random indexing, epoch iteration,
zero-copy batch fast paths, checkpointing, and dataset splitting all route through a single
``DatasetBackend`` interface so ``StreamingDataset``, ``StreamingDataLoader``,
``CombinedStreamingDataset``, and ``train_test_split`` contain zero format-specific branches.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from litdata.constants import _INDEX_FILENAME
from litdata.streaming.item_loader import BaseItemLoader
from litdata.streaming.resolver import Dir, _resolve_dir
from litdata.streaming.sampler import ChunkedIndex
from litdata.utilities.format import _is_absolute_cache_size, _parse_max_cache_size
from litdata.utilities.uri import CLOUD_SCHEMES, LDV2_CLOUD_SCHEMES, normalize_local_uri, resolve_teamspace_uri

if TYPE_CHECKING:
    from litdata.streaming.dataset import StreamingDataset

logger = logging.getLogger(__name__)


def detect_dataset_format(
    input_dir: str | Dir | os.PathLike[str],
    *,
    format: str = "auto",
    storage_options: dict[str, Any] | None = None,
    branch: str | None = None,
    tag: str | None = None,
    snapshot: str | None = None,
    ref: str | None = None,
    columns: list[str] | None = None,
    view: str | None = None,
) -> tuple[Literal["v1", "v2"], Any]:
    """Detect whether ``input_dir`` is a v1 or LDV2 dataset and return ``(format, resolved_target)``.

    This is the single canonical format-detection boundary used by ``StreamingDataset`` and
    ``is_complete_dataset``. Presence of ``refs/branches/main`` (Contract 2 §1) activates LDV2
    under ``format="auto"``; explicit LDV2 kwargs or ``format="v2"`` force LDV2; ``format="v1"``
    forces legacy v1.
    """
    if format not in ("auto", "v1", "v2"):
        raise ValueError(f"Unsupported format {format!r}. Expected 'auto', 'v1', or 'v2'.")

    ldv2_explicit = format == "v2" or any(x is not None for x in (branch, tag, snapshot, ref, columns, view))
    if format == "v1":
        return "v1", input_dir

    raw_uri = (
        os.fspath(input_dir)
        if isinstance(input_dir, (str, os.PathLike))
        else getattr(input_dir, "url", None) or getattr(input_dir, "path", None)
    )
    if not isinstance(raw_uri, str):
        return ("v2", input_dir) if ldv2_explicit else ("v1", input_dir)

    resolved_uri, data_connection_id = resolve_teamspace_uri(input_dir)
    local_probe = resolved_uri if resolved_uri.startswith(CLOUD_SCHEMES) else normalize_local_uri(resolved_uri)

    if ldv2_explicit:
        if isinstance(input_dir, Dir) and getattr(input_dir, "data_connection_id", None):
            target: Any = input_dir
        elif data_connection_id and resolved_uri.startswith(CLOUD_SCHEMES):
            target = Dir(path=None, url=resolved_uri, data_connection_id=data_connection_id)
        elif not resolved_uri.startswith(CLOUD_SCHEMES):
            target = local_probe
        else:
            target = resolved_uri
        return "v2", target

    if not resolved_uri.startswith(CLOUD_SCHEMES) and ("://" not in resolved_uri or resolved_uri.startswith("file://")):
        if os.path.isfile(os.path.join(local_probe, "refs", "branches", "main")):
            return "v2", local_probe
        return "v1", input_dir

    if resolved_uri.startswith(LDV2_CLOUD_SCHEMES):
        from litdata._rust import get_rust_module as _get_rs

        if _get_rs() is not None:
            from litdata.ldv2.repo import DatasetRepo as _ProbeRepo

            if isinstance(input_dir, Dir) and getattr(input_dir, "data_connection_id", None):
                probe_target: Any = input_dir
            elif data_connection_id:
                probe_target = Dir(path=None, url=resolved_uri, data_connection_id=data_connection_id)
            else:
                probe_target = resolved_uri
            try:
                probe_repo = _ProbeRepo(probe_target, storage_options=storage_options)
                if probe_repo._get_store().head("refs/branches/main") is not None:
                    return "v2", probe_target
            except FileNotFoundError:
                return "v1", input_dir
            except Exception as exc:
                # Only treat missing-key / bucket-404 as v1 fallback; surface auth or transport errors
                # clearly if the caller didn't supply a v1 index either, or log warning on ambiguous error.
                msg = str(exc).lower()
                if "not found" in msg or "404" in msg or "no such key" in msg:
                    return "v1", input_dir
                logger.warning("LDV2 probe failed on %s (%s); falling back to v1 detection", probe_target, exc)
                return "v1", input_dir

    return "v1", input_dir


def is_complete_dataset_dir(
    input_dir: str | os.PathLike[str] | Dir,
    *,
    storage_options: dict[str, Any] | None = None,
) -> bool:
    """Return True when ``input_dir`` has a v1 ``index.json`` or an initialized LDV2 repository."""
    if isinstance(input_dir, Dir) and not input_dir.url and not input_dir.path:
        return False

    resolved_uri, dc_id = resolve_teamspace_uri(input_dir)
    if not resolved_uri.startswith(CLOUD_SCHEMES):
        local_dir = normalize_local_uri(resolved_uri)
        if os.path.isfile(os.path.join(local_dir, _INDEX_FILENAME)):
            return True
        branches_dir = os.path.join(local_dir, "refs", "branches")
        if os.path.isdir(branches_dir) and os.path.isdir(os.path.join(local_dir, "snapshots")):
            with os.scandir(branches_dir) as it:
                if any(e.is_file() for e in it):
                    return True
        return False

    dir_obj = (
        input_dir
        if isinstance(input_dir, Dir) and input_dir.url == resolved_uri
        else Dir(path=None, url=resolved_uri, data_connection_id=dc_id)
    )

    if dir_obj is not None and dir_obj.url:
        from litdata._rust import get_rust_module as _get_rs

        if _get_rs() is not None:
            try:
                from litdata.ldv2.repo import DatasetRepo

                repo = DatasetRepo(dir_obj, storage_options=storage_options)
                store = repo._get_store()
                if json.loads(store.list_prefix("refs/branches/")):
                    return True
                return store.head(_INDEX_FILENAME) is not None
            except Exception as exc:
                logger.debug("LDV2 completeness probe failed for %s (%s); falling back to v1", dir_obj.url, exc)

        # Fallback to v1 fs_provider index.json probe when Rust is disabled or unavailable.
        try:
            from litdata.streaming.fs_provider import _get_fs_provider
            from litdata.utilities.dataset_utilities import construct_storage_options

            merged = construct_storage_options(storage_options, dir_obj)
            fs = _get_fs_provider(dir_obj.url, merged)
            index_url = dir_obj.url.rstrip("/") + "/" + _INDEX_FILENAME
            return bool(fs.exists(index_url))
        except Exception:
            return False
    return False


class DatasetBackend(ABC):
    """Storage-format backend interface consumed by ``StreamingDataset`` and its ecosystem."""

    format_name: Literal["v1", "v2"]
    initial_epoch: int

    def __init__(self, ds: StreamingDataset) -> None:
        self._ds = ds

    @abstractmethod
    def chunk_intervals(self) -> list[list[int]]:
        """Return ``[[begin, start, end, chunk_end], ...]`` chunk row intervals."""

    @abstractmethod
    def avg_bytes_per_sample(self) -> float | None:
        """Estimate average on-disk bytes per sample from metadata (zero data I/O)."""

    @abstractmethod
    def get_len(self, num_workers: int, batch_size: int) -> int:
        """Return per-rank sample count for the given worker and batch topology."""

    @abstractmethod
    def get_num_batches(
        self, num_workers: int, batch_size: int, *, worker_offsets: dict[int, int] | None = None
    ) -> int:
        """Count batches on this rank, optionally skipping each worker's replayed prefix."""

    @abstractmethod
    def prepare_shared_plan(
        self,
        num_workers: int,
        batch_size: int,
        *,
        keep_reader: bool = False,
    ) -> Any:
        """Pre-load immutable metadata / chunk plan once in the parent process."""

    @abstractmethod
    def clone_for_worker(
        self,
        worker_ds: StreamingDataset,
        worker_id: int,
        num_workers: int,
        shared_reader: Any = None,
    ) -> DatasetBackend:
        """Create an isolated per-worker backend attached to ``worker_ds``."""

    def release_open_handles(self) -> None:
        """Release any open file descriptors / mmap handles without resetting epoch state."""
        self.close()

    @abstractmethod
    def close(self) -> None:
        """Release any open file descriptors, mmaps, or background prefetch threads."""

    @abstractmethod
    def start_epoch(self) -> None:
        """Prepare worker-local iteration state at the start of ``iter(dataset)``."""

    @abstractmethod
    def read_item(self, index: ChunkedIndex | int | slice | str) -> Any:
        """Random-access a single sample (before applying ``StreamingDataset.transform``)."""

    @abstractmethod
    def next_item(self) -> Any:
        """Return the next sample for this worker, advancing epoch & resetting state on exhaustion."""

    @abstractmethod
    def next_batch(self, batch_size: int, drop_last: bool) -> list[Any]:
        """Return up to ``batch_size`` samples with minimal per-sample Python overhead."""

    @abstractmethod
    def next_batch_into(self, slot: Any, batch_size: int, drop_last: bool) -> int:
        """Decode directly into a preallocated ring ``slot``; returns ``-1`` if unsupported."""

    def can_direct_tensor(self) -> bool:
        """Return True when this backend can emit an already-collated tensor batch directly."""
        return False

    def next_batch_tensor(self, batch_size: int, drop_last: bool) -> Any:
        """Emit an already-collated tensor batch directly (when ``can_direct_tensor()`` is True)."""
        raise NotImplementedError

    @abstractmethod
    def extra_state_dict(self, num_samples_yielded: int) -> tuple[int, dict[str, Any]]:
        """Return ``(effective_num_samples_yielded, format_specific_state_fields)``."""

    @abstractmethod
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore checkpointed backend state."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all runtime iteration/cache state back to initial defaults."""

    def on_shuffle_changed(self, shuffle: bool) -> None:
        pass

    def on_drop_last_changed(self, drop_last: bool) -> None:
        pass

    def on_epoch_changed(self, current_epoch: int) -> None:
        pass

    def on_on_demand_bytes_changed(self, value: bool) -> None:
        pass

    def supports_lane_shared_locks(self) -> bool:
        """Return True when lane readers should coordinate shared-chunk locks on this backend."""
        return False

    def needs_lane_shared_locks(self) -> bool:
        """Return True when shared-chunk locks should be (re-)acquired before the next lane read."""
        return False

    @abstractmethod
    def split(self, splits: list[float], *, seed: int, shuffle: bool) -> list[StreamingDataset]:
        """Split the owning dataset into non-overlapping proportion subsets."""

    @abstractmethod
    def subset(self, indices: Sequence[int] | slice) -> StreamingDataset:
        """Return a copy of the owning dataset restricted to ``indices``."""

    @abstractmethod
    def clone_for_deepcopy(self, copied_ds: StreamingDataset) -> DatasetBackend:
        """Return an isolated backend attached to a deep-copied ``StreamingDataset``."""

    @abstractmethod
    def state_for_pickle(self) -> DatasetBackend:
        """Return a pickle-safe view of this backend (clearing open mmaps/iterators)."""


from litdata.streaming.v1_backend import V1DatasetBackend  # noqa: E402
from litdata.streaming.v2_backend import V2DatasetBackend  # noqa: E402


def create_dataset_backend(
    ds: StreamingDataset,
    *,
    input_dir: str | Dir | os.PathLike[str] | Any,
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
    branch: str | None,
    tag: str | None,
    snapshot: str | None,
    ref: str | None,
    columns: list[str] | None,
    view: str | None,
    format: str,
    leases: str | bool,
    dek_map: dict[int, bytes] | None,
    encryption: Any = None,
) -> DatasetBackend:
    """Single factory instantiating either ``V1DatasetBackend`` or ``V2DatasetBackend``."""
    from litdata.ldv2.branch import Branch as _Ldv2Branch
    from litdata.ldv2.repo import DatasetRepo as _Ldv2Repo
    from litdata.ldv2.snapshot import Snapshot as _Ldv2Snapshot
    from litdata.ldv2.snapshot import Tag as _Ldv2Tag

    explicit_refs = [
        name
        for name, val in (("branch", branch), ("tag", tag), ("snapshot", snapshot), ("ref", ref))
        if val is not None
    ]
    if len(explicit_refs) > 1:
        raise ValueError(f"Pass at most one of branch, tag, snapshot, or ref; got {', '.join(explicit_refs)}.")

    direct_repo: Any = None
    if isinstance(input_dir, _Ldv2Repo):
        direct_repo = input_dir
        if not explicit_refs:
            branch = input_dir.active_branch
    elif isinstance(input_dir, _Ldv2Branch):
        if explicit_refs:
            raise ValueError(
                f"Cannot pass {', '.join(explicit_refs)} when input_dir is already a Branch ({input_dir.name!r})."
            )
        direct_repo = input_dir._repo
        branch = input_dir.name
    elif isinstance(input_dir, _Ldv2Snapshot):
        if explicit_refs:
            raise ValueError(
                f"Cannot pass {', '.join(explicit_refs)} when input_dir is already a Snapshot ({input_dir.id!r})."
            )
        direct_repo = input_dir._repo
        snapshot = input_dir.id
    elif isinstance(input_dir, _Ldv2Tag):
        if explicit_refs:
            raise ValueError(
                f"Cannot pass {', '.join(explicit_refs)} when input_dir is already a Tag ({input_dir.name!r})."
            )
        direct_repo = input_dir._repo
        tag = input_dir.name

    if direct_repo is not None:
        if format not in ("auto", "v2"):
            raise ValueError(
                f"format={format!r} is incompatible with an LDV2 {type(input_dir).__name__} object; "
                "use format='auto' or format='v2'."
            )
        conflicting = [
            name
            for name, val in (
                ("encryption", encryption),
                ("dek_map", dek_map),
                ("storage_options", storage_options if storage_options else None),
                ("cache_dir", cache_dir),
                ("max_cache_size", max_cache_size),
            )
            if val is not None
        ]
        if conflicting:
            raise ValueError(
                f"Cannot pass repo-level argument(s) {', '.join(conflicting)} when input_dir is already a "
                f"{type(input_dir).__name__}; configure them on DatasetRepo(...) instead."
            )
        from litdata.ldv2.stream import Ldv2StreamingDataset

        delegate = Ldv2StreamingDataset(
            direct_repo,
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
            item_loader=item_loader,
            allow_pickle=allow_pickle,
        )
        ds.input_dir = _resolve_dir(direct_repo.uri)
        ds.cache_dir = _resolve_dir(os.fspath(cache_dir) if isinstance(cache_dir, os.PathLike) else cache_dir)
        ds.subsampled_files = []
        ds.region_of_interest = []
        ds.window_direct_io = False
        ds.posix_fast = None
        ds.storage_options = storage_options
        ds.item_loader = item_loader
        ds._allow_pickle = allow_pickle
        return V2DatasetBackend(ds, delegate)

    fmt, target = detect_dataset_format(
        input_dir,
        format=format,
        storage_options=storage_options,
        branch=branch,
        tag=tag,
        snapshot=snapshot,
        ref=ref,
        columns=columns,
        view=view,
    )
    if fmt == "v2":
        from litdata.ldv2.repo import DatasetRepo
        from litdata.ldv2.stream import Ldv2StreamingDataset
        from litdata.ldv2.types import extract_v2_dek_map

        cache_str = (
            os.fspath(cache_dir) if isinstance(cache_dir, (str, os.PathLike)) else getattr(cache_dir, "path", None)
        )
        eff_dek_map = dek_map
        if eff_dek_map is None and encryption is not None:
            eff_dek_map, _ = extract_v2_dek_map(encryption)
        cache_max_bytes: int | None = None
        if max_cache_size is not None and _is_absolute_cache_size(max_cache_size):
            cache_max_bytes = _parse_max_cache_size(max_cache_size)
        repo_target = input_dir if getattr(input_dir, "data_connection_id", None) else target
        repo = DatasetRepo(
            repo_target,
            storage_options=storage_options,
            dek_map=eff_dek_map,
            cache_dir=cache_str,
            cache_max_bytes=cache_max_bytes,
        )
        delegate = Ldv2StreamingDataset(
            repo,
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
            item_loader=item_loader,
            allow_pickle=allow_pickle,
        )
        ds.input_dir = _resolve_dir(repo_target)
        ds.cache_dir = _resolve_dir(os.fspath(cache_dir) if isinstance(cache_dir, os.PathLike) else cache_dir)
        ds.subsampled_files = []
        ds.region_of_interest = []
        ds.window_direct_io = False
        ds.posix_fast = None
        ds.storage_options = storage_options
        ds.item_loader = item_loader
        ds._allow_pickle = allow_pickle
        return V2DatasetBackend(ds, delegate)

    return V1DatasetBackend(
        ds,
        raw_input_dir=input_dir,
        cache_dir=cache_dir,
        item_loader=item_loader,
        subsample=subsample,
        shuffle=shuffle,
        seed=seed,
        storage_options=storage_options,
        session_options=session_options,
        index_path=index_path,
        window_direct_io=window_direct_io,
        batch_decode=cast(Any, batch_decode),
        allow_pickle=allow_pickle,
        max_cache_size=cast(Any, max_cache_size),
    )


__all__ = [
    "CLOUD_SCHEMES",
    "LDV2_CLOUD_SCHEMES",
    "DatasetBackend",
    "V1DatasetBackend",
    "V2DatasetBackend",
    "create_dataset_backend",
    "detect_dataset_format",
    "is_complete_dataset_dir",
    "normalize_local_uri",
]
