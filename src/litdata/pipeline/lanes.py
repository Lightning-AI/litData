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

"""Fixed logical lane adapters and output multiplexing for ``litdata.pipeline``."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from litdata.pipeline.types import FlushSentinel, LaneEndSentinel, PipelineRecord
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.elastic import (
    ChunkAssignmentPolicy,
    ElasticLaneScheduler,
    LaneAssignmentPolicy,
    LaneCursor,
    LogicalLanePlan,
    feistel_permute,
    feistel_permute_batch,
    feistel_permute_inverse,
    feistel_permute_range,
    recommended_num_lanes,
)
from litdata.streaming.sampler import ChunkedIndex
from litdata.utilities.env import _WorkerEnv

__all__ = [
    "ChunkAssignmentPolicy",
    "DatasetLaneSource",
    "ElasticLaneScheduler",
    "LaneAssignmentPolicy",
    "LaneCursor",
    "LogicalLanePlan",
    "TailLaneMultiplexer",
    "feistel_permute",
    "feistel_permute_batch",
    "feistel_permute_inverse",
    "feistel_permute_range",
    "recommended_num_lanes",
]


def _is_ldv2_stream_source(source: Any) -> bool:
    """Return True when ``source`` exposes the native LDV2 chunk-addressed streaming interface."""
    return (
        callable(getattr(source, "get_chunk_intervals", None))
        and callable(getattr(source, "read_chunk_row", None))
        and callable(getattr(source, "clone_for_worker", None))
    )


def _maybe_stream_ldv2_handle(
    source: Any,
    *,
    shuffle: bool,
    seed: int,
    item_loader: Any | None,
    dataset_kwargs: Mapping[str, Any] | None,
) -> Any:
    """Convert LDV2 ``Branch`` / ``Snapshot`` / ``Tag`` / ``DatasetView`` handles into an ``Ldv2StreamingDataset``."""
    try:
        from litdata.ldv2.branch import Branch
        from litdata.ldv2.snapshot import DatasetView, Snapshot, Tag
    except Exception:
        return source
    if isinstance(source, (Branch, Snapshot, Tag, DatasetView)):
        kwargs = dict(dataset_kwargs or {})
        if item_loader is not None:
            kwargs.setdefault("item_loader", item_loader)
        return source.stream(shuffle=shuffle, seed=seed, **kwargs)
    return source


def _resolve_source_plan(
    source: Any,
    *,
    num_lanes: int,
    seed: int,
    epoch: int,
    shuffle: bool,
    chunk_assignment: ChunkAssignmentPolicy = "interleaved",
    virtual_chunk_size: int | None = None,
    item_loader: Any | None = None,
    dataset_kwargs: Mapping[str, Any] | None = None,
) -> tuple[LogicalLanePlan, Callable[[int, int, list[int] | None, bool], Any], Any]:
    """Turn a path, ``StreamingDataset``, ``Ldv2StreamingDataset``, sequence, or iterable into a plan + reader."""
    if isinstance(source, (str, os.PathLike)):
        kwargs = dict(dataset_kwargs or {})
        if item_loader is not None:
            kwargs["item_loader"] = item_loader
        source = StreamingDataset(input_dir=os.fspath(source), shuffle=shuffle, seed=seed, **kwargs)
    else:
        source = _maybe_stream_ldv2_handle(
            source,
            shuffle=shuffle,
            seed=seed,
            item_loader=item_loader,
            dataset_kwargs=dataset_kwargs,
        )

    if isinstance(source, StreamingDataset):
        intervals = source.chunk_intervals()
        plan = LogicalLanePlan(
            intervals,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
            chunk_assignment=chunk_assignment,
        )

        def _read_streaming(
            chunk_index: int,
            item_index: int,
            chunk_indexes: list[int] | None = None,
            is_last_index: bool = False,
        ) -> Any:
            return source[
                ChunkedIndex(
                    index=item_index,
                    chunk_index=chunk_index,
                    chunk_indexes=chunk_indexes,
                    is_last_index=is_last_index,
                )
            ]

        return plan, _read_streaming, source

    if _is_ldv2_stream_source(source):
        intervals = source.get_chunk_intervals()
        plan = LogicalLanePlan(
            intervals,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
            chunk_assignment=chunk_assignment,
        )

        def _read_ldv2(
            chunk_index: int,
            item_index: int,
            _chunk_indexes: list[int] | None = None,
            _is_last_index: bool = False,
            _ds: Any = source,
        ) -> Any:
            return _ds.read_chunk_row(chunk_index, item_index, is_global=True)

        return plan, _read_ldv2, source

    if not (hasattr(source, "__len__") and hasattr(source, "__getitem__")):
        source = list(source)

    total = len(source)
    if virtual_chunk_size is not None and virtual_chunk_size > 0:
        csize = int(virtual_chunk_size)
    else:
        # Pick a chunk size that gives every lane at least 1-2 chunks when possible.
        target_chunks = max(num_lanes * 2, 1)
        csize = max(1, (total + target_chunks - 1) // target_chunks) if total > 0 else 1

    seq_intervals: list[list[int]] = []
    for start in range(0, total, csize):
        end = min(total, start + csize)
        seq_intervals.append([start, start, end, end])

    plan = LogicalLanePlan(
        seq_intervals,
        num_lanes=num_lanes,
        seed=seed,
        epoch=epoch,
        shuffle=shuffle,
        chunk_assignment=chunk_assignment,
    )

    def _read_seq(
        _chunk_index: int,
        item_index: int,
        _chunk_indexes: list[int] | None = None,
        _is_last_index: bool = False,
    ) -> Any:
        return source[item_index]

    return plan, _read_seq, source


class DatasetLaneSource:
    """Single-dataset lane-addressed source with O(L) cursors and periodic flush sentinels."""

    def __init__(
        self,
        source: Any,
        *,
        name: str = "default",
        source_id: int = 0,
        num_lanes: int = 64,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = True,
        chunk_assignment: ChunkAssignmentPolicy = "interleaved",
        flush_every_k_chunks: int = 8,
        virtual_chunk_size: int | None = None,
        item_loader: Any | None = None,
        dataset_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = str(name)
        self.source_id = int(source_id)
        self.num_lanes = int(num_lanes)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.chunk_assignment: ChunkAssignmentPolicy = chunk_assignment
        self.flush_every_k_chunks = max(0, int(flush_every_k_chunks))
        self._virtual_chunk_size = virtual_chunk_size
        self._item_loader = item_loader
        self._dataset_kwargs = dict(dataset_kwargs or {})

        self.plan, self._reader, self.dataset = _resolve_source_plan(
            source,
            num_lanes=self.num_lanes,
            seed=self.seed,
            epoch=self.epoch,
            shuffle=self.shuffle,
            chunk_assignment=self.chunk_assignment,
            virtual_chunk_size=self._virtual_chunk_size,
            item_loader=self._item_loader,
            dataset_kwargs=self._dataset_kwargs,
        )

        # Per-lane lazy state: only created for lanes actually accessed on this rank.
        self._epoch_plans: dict[int, LogicalLanePlan] = {self.epoch: self.plan}
        self._cursors: dict[int, LaneCursor] = {}
        self._chunk_items_cache: dict[int, tuple[int, list[int]]] = {}
        self._seq_ids: dict[int, int] = {}
        self._chunks_since_flush: dict[int, int] = {}
        self._flush_rounds: dict[int, int] = {}
        self._pending_flush: dict[int, bool] = {}
        self._download_triggered: dict[int, bool] = {}
        self._node_lanes_for_locks: tuple[int, ...] | None = None

    @property
    def source_names(self) -> tuple[str, ...]:
        return (self.name,)

    @property
    def total_items(self) -> int:
        return self.plan.total_items

    def _plan_for_epoch(self, epoch: int) -> LogicalLanePlan:
        plan = self._epoch_plans.get(epoch)
        if plan is None:
            plan = self.plan.for_epoch(epoch)
            self._epoch_plans[epoch] = plan
        return plan

    def _ensure_lane(self, lane_id: int) -> LaneCursor:
        cursor = self._cursors.get(lane_id)
        if cursor is None:
            empty = self.plan.lane_length(lane_id) == 0
            cursor = LaneCursor(lane_id=lane_id, epoch=self.epoch, exhausted=empty)
            self._cursors[lane_id] = cursor
            self._seq_ids[lane_id] = 0
            self._chunks_since_flush[lane_id] = 0
            self._flush_rounds[lane_id] = 0
            self._pending_flush[lane_id] = False
        return cursor

    def set_epoch(self, epoch: int) -> None:
        self.close()
        self.epoch = int(epoch)
        self.plan = self._plan_for_epoch(self.epoch)
        self._cursors.clear()
        self._chunk_items_cache.clear()
        self._seq_ids.clear()
        self._chunks_since_flush.clear()
        self._flush_rounds.clear()
        self._pending_flush.clear()
        self._download_triggered.clear()

    def set_flush_every_k_chunks(self, k: int) -> None:
        self.flush_every_k_chunks = max(0, int(k))

    def close(self) -> None:
        if isinstance(self.dataset, StreamingDataset) and hasattr(self.dataset, "_close_reader"):
            self.dataset._close_reader()
        elif callable(getattr(self.dataset, "close_readers", None)):
            self.dataset.close_readers()

    def acquire_lane_shared_locks(self, lane_id: int, all_node_lanes: Sequence[int]) -> None:
        """Eagerly acquire shared locks for chunks shared across lanes on this node."""
        self._node_lanes_for_locks = tuple(int(lid) for lid in all_node_lanes)
        if not isinstance(self.dataset, StreamingDataset) or not self.dataset._supports_lane_shared_locks():
            return
        cursor = self._ensure_lane(lane_id)
        if cursor.exhausted:
            return
        plan = self._plan_for_epoch(cursor.epoch)
        my_chunks = {int(c) for c in plan.lane_chunks(lane_id)[cursor.chunk_pos :]}
        if not my_chunks:
            return
        if self.dataset.cache is None:
            forced_env = getattr(self.dataset, "_forced_worker_env", None)
            self.dataset.worker_env = forced_env if forced_env is not None else _WorkerEnv.detect()
            self.dataset.cache = self.dataset._create_cache(worker_env=self.dataset.worker_env)
            self.dataset.shuffler = self.dataset._create_shuffler(self.dataset.cache)
        reader = self.dataset.cache._reader
        if getattr(reader, "_posix_fast", False):
            return
        my_shared: set[int] = set()
        if plan.uses_subchunk_partitioning and len(all_node_lanes) > 1:
            chunk_counts: dict[int, int] = {}
            for lid in all_node_lanes:
                for cid in set(plan.lane_chunks(int(lid))):
                    chunk_counts[int(cid)] = chunk_counts.get(int(cid), 0) + 1
            my_shared = {cid for cid in my_chunks if chunk_counts.get(cid, 0) > 1}
        reader.acquire_shared_locks(my_shared)
        reader.enable_mmap_for_chunks(my_chunks - my_shared)

    def clone_fresh(self, *, worker_id: int = 0, num_workers: int = 1) -> DatasetLaneSource:
        """Create a lightweight clone sharing the immutable dataset & plan but fresh cursors."""
        clone = DatasetLaneSource.__new__(DatasetLaneSource)
        clone.name = self.name
        clone.source_id = self.source_id
        clone.num_lanes = self.num_lanes
        clone.seed = self.seed
        clone.epoch = self.epoch
        clone.shuffle = self.shuffle
        clone.chunk_assignment = self.chunk_assignment
        clone.flush_every_k_chunks = self.flush_every_k_chunks
        clone._virtual_chunk_size = self._virtual_chunk_size
        clone._item_loader = self._item_loader
        clone._dataset_kwargs = dict(self._dataset_kwargs)
        clone.plan = self.plan
        clone._epoch_plans = dict(self._epoch_plans)
        if isinstance(self.dataset, StreamingDataset) and hasattr(self.dataset, "_make_thread_worker_dataset"):
            # Thread-private StreamingDataset clone shares immutable ChunksConfig & index but owns
            # an independent Cache/ItemLoader/mmap state (zero cross-thread lock contention).
            shared_reader = (
                getattr(self.dataset.cache, "_reader", None)
                if self.dataset.cache is not None
                else getattr(self.dataset, "_thread_shared_reader", None)
            )
            w_ds = self.dataset._make_thread_worker_dataset(
                worker_id=worker_id, num_workers=max(1, int(num_workers)), shared_reader=shared_reader
            )
            w_ds._on_demand_bytes = False
            if w_ds.cache is not None and getattr(w_ds.cache, "_reader", None) is not None:
                w_ds.cache._reader.on_demand_bytes = False
            clone.dataset = w_ds

            def _read_clone(
                chunk_index: int,
                item_index: int,
                chunk_indexes: list[int] | None = None,
                is_last_index: bool = False,
                _ds: Any = w_ds,
            ) -> Any:
                return _ds[
                    ChunkedIndex(
                        index=item_index,
                        chunk_index=chunk_index,
                        chunk_indexes=chunk_indexes,
                        is_last_index=is_last_index,
                    )
                ]

            clone._reader = _read_clone
        elif _is_ldv2_stream_source(self.dataset):
            # Thread-private LDV2 clone shares immutable chunk metadata & store with independent LRU caches.
            w_ds = self.dataset.clone_for_worker()
            clone.dataset = w_ds

            def _read_ldv2_clone(
                chunk_index: int,
                item_index: int,
                _chunk_indexes: list[int] | None = None,
                _is_last_index: bool = False,
                _ds: Any = w_ds,
            ) -> Any:
                return _ds.read_chunk_row(chunk_index, item_index, is_global=True)

            clone._reader = _read_ldv2_clone
        else:
            clone.dataset = self.dataset
            clone._reader = self._reader
        clone._cursors = {}
        clone._chunk_items_cache = {}
        clone._seq_ids = {}
        clone._chunks_since_flush = {}
        clone._flush_rounds = {}
        clone._pending_flush = {}
        clone._download_triggered = {}
        clone._node_lanes_for_locks = None
        return clone

    def initial_lane_state(self, lane_id: int) -> dict[str, Any]:
        """Return fresh lane state for ``lane_id`` without mutating ``self``."""
        empty = self.plan.lane_length(lane_id) == 0
        return {
            "cursor": LaneCursor(lane_id=lane_id, epoch=self.epoch, exhausted=empty).to_dict(),
            "seq_id": 0,
            "chunks_since_flush": 0,
            "flush_round": 0,
            "pending_flush": False,
        }

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        cursor = self._ensure_lane(lane_id)
        return {
            "cursor": cursor.to_dict(),
            "seq_id": int(self._seq_ids[lane_id]),
            "chunks_since_flush": int(self._chunks_since_flush[lane_id]),
            "flush_round": int(self._flush_rounds[lane_id]),
            "pending_flush": bool(self._pending_flush[lane_id]),
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        cursor = LaneCursor.from_dict(state["cursor"])
        plan = self._plan_for_epoch(cursor.epoch)
        chunks = plan.lane_chunks(lane_id)
        if cursor.chunk_pos >= len(chunks) or plan.lane_length(lane_id) == 0:
            cursor.exhausted = True
        self._cursors[lane_id] = cursor
        self._chunk_items_cache.pop(lane_id, None)
        self._seq_ids[lane_id] = int(state.get("seq_id", cursor.samples_yielded))
        self._chunks_since_flush[lane_id] = int(state.get("chunks_since_flush", 0))
        self._flush_rounds[lane_id] = int(state.get("flush_round", 0))
        self._pending_flush[lane_id] = bool(state.get("pending_flush", False))
        self._download_triggered.pop(lane_id, None)

    def next_event_for_lane(self, lane_id: int) -> PipelineRecord | FlushSentinel | LaneEndSentinel:
        """Pull the next record or sentinel for ``lane_id`` with O(1) cursor update."""
        cursor = self._ensure_lane(lane_id)

        if self._pending_flush.get(lane_id, False):
            self._pending_flush[lane_id] = False
            self._flush_rounds[lane_id] += 1
            return FlushSentinel(
                lane_id=lane_id,
                chunk_round=self._flush_rounds[lane_id],
                reason="periodic",
                source_cursor_after=self.lane_state(lane_id),
            )

        if cursor.exhausted:
            return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))

        plan = self._plan_for_epoch(cursor.epoch)
        chunks = plan.lane_chunks(lane_id)
        is_streaming = isinstance(self.dataset, StreamingDataset)
        while cursor.chunk_pos < len(chunks):
            chunk_index = chunks[cursor.chunk_pos]
            cached = self._chunk_items_cache.get(lane_id)
            if cached is not None and cached[0] == cursor.chunk_pos:
                items = cached[1]
            else:
                items = plan.lane_chunk_items(lane_id, cursor.chunk_pos)
                self._chunk_items_cache[lane_id] = (cursor.chunk_pos, items)
            if cursor.item_pos < len(items):
                item_index = items[cursor.item_pos]
                is_chunk_end = (cursor.item_pos + 1) >= len(items)
                is_lane_last = is_chunk_end and not any(
                    plan.lane_segment_len(lane_id, p) > 0 for p in range(cursor.chunk_pos + 1, len(chunks))
                )
                first_read = not self._download_triggered.get(lane_id, False)
                if (
                    first_read
                    and self._node_lanes_for_locks is not None
                    and isinstance(self.dataset, StreamingDataset)
                    and self.dataset._needs_lane_shared_locks()
                ):
                    # Re-arm shared locks if a repeat policy advanced the epoch mid-run.
                    self.acquire_lane_shared_locks(lane_id, self._node_lanes_for_locks)
                upcoming = list(chunks[cursor.chunk_pos :]) if (is_streaming and first_read) else None
                self._download_triggered[lane_id] = True
                payload = self._reader(chunk_index, item_index, upcoming, is_lane_last)
                seq_id = self._seq_ids[lane_id]
                self._seq_ids[lane_id] = seq_id + 1

                cursor.item_pos += 1
                cursor.samples_yielded += 1
                if cursor.item_pos >= len(items):
                    cursor.chunk_pos += 1
                    cursor.item_pos = 0
                    self._chunk_items_cache.pop(lane_id, None)
                    while cursor.chunk_pos < len(chunks):
                        if plan.lane_segment_len(lane_id, cursor.chunk_pos) > 0:
                            break
                        cursor.chunk_pos += 1
                    if cursor.chunk_pos >= len(chunks):
                        cursor.exhausted = True
                    elif self.flush_every_k_chunks > 0:
                        self._chunks_since_flush[lane_id] += 1
                        if self._chunks_since_flush[lane_id] >= self.flush_every_k_chunks:
                            self._chunks_since_flush[lane_id] = 0
                            self._pending_flush[lane_id] = True

                return PipelineRecord(
                    payload=payload,
                    lane_id=lane_id,
                    seq_id=seq_id,
                    source_id=self.source_id,
                    source_name=self.name,
                    chunk_id=chunk_index,
                    item_id=item_index,
                    source_cursor_after=self.lane_state(lane_id),
                )

            cursor.chunk_pos += 1
            cursor.item_pos = 0
            self._chunk_items_cache.pop(lane_id, None)

        cursor.exhausted = True
        return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))

    def describe(self) -> str:
        ds_type = type(self.dataset).__name__
        return (
            f"DatasetLaneSource(name={self.name!r}, type={ds_type}, "
            f"chunks={self.plan.n_chunks}, items={self.plan.total_items}, "
            f"lanes={self.num_lanes}, shuffle={self.shuffle}, flush_every_k_chunks={self.flush_every_k_chunks})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        # O(N_chunks) plan metadata + O(owned_lanes) active chunk index caches
        return self.plan.n_chunks * 32 + max(1, num_owned_lanes) * 4096


class TailLaneMultiplexer:
    """Strict round-robin output multiplexer across owned logical lanes.

    Guarantees deterministic per-rank emission order independent of worker completion
    timing (e.g. under multi-threaded execution on Python 3.14t). Bypasses buffering
    entirely when owning a single lane.
    """

    def __init__(
        self,
        owned_lanes: Sequence[int],
        *,
        rr_pos: int = 0,
        should_advance: Callable[[Any], bool] | None = None,
    ) -> None:
        self.owned_lanes: tuple[int, ...] = tuple(owned_lanes)
        self._n = len(self.owned_lanes)
        self._rr_pos: int = int(rr_pos) % self._n if self._n > 0 else 0
        self._should_advance = should_advance
        self._buffers: dict[int, deque[Any]] = {lid: deque() for lid in self.owned_lanes}
        self._done: dict[int, bool] = dict.fromkeys(self.owned_lanes, False)

    @property
    def rr_pos(self) -> int:
        return self._rr_pos

    @property
    def single_lane_bypass(self) -> bool:
        return self._n == 1

    def push(self, lane_id: int, item: Any) -> None:
        self._buffers[lane_id].append(item)

    def mark_done(self, lane_id: int) -> None:
        self._done[lane_id] = True

    def next_needed_lane(self) -> int | None:
        """Return the next lane in round-robin order that is not yet exhausted."""
        for offset in range(self._n):
            idx = (self._rr_pos + offset) % self._n
            lid = self.owned_lanes[idx]
            if self._buffers[lid] or not self._done[lid]:
                return lid
        return None

    def try_pop(self) -> tuple[bool, int | None, Any]:
        """If the current round-robin lane has a ready output, pop and advance pointer."""
        if self._n == 0:
            return False, None, None
        for offset in range(self._n):
            idx = (self._rr_pos + offset) % self._n
            lid = self.owned_lanes[idx]
            buf = self._buffers[lid]
            if buf:
                item = buf.popleft()
                if self._should_advance is None or self._should_advance(item):
                    self._rr_pos = (idx + 1) % self._n
                else:
                    self._rr_pos = idx
                return True, lid, item
            if not self._done[lid]:
                # Must wait for this lane before advancing so round-robin stays exact!
                self._rr_pos = idx
                return False, lid, None
        return False, None, None

    def all_done(self) -> bool:
        return all(self._done[lid] and not self._buffers[lid] for lid in self.owned_lanes)

    def state_dict(self) -> dict[str, Any]:
        return {
            "owned_lanes": list(self.owned_lanes),
            "rr_pos": int(self._rr_pos),
        }

    def copy_buffers_empty(self) -> bool:
        return all(not buf for buf in self._buffers.values())

    def snapshot_rr(self) -> int:
        return int(self._rr_pos)

    def set_rr_pos(self, rr_pos: int) -> None:
        if self._n > 0:
            self._rr_pos = int(rr_pos) % self._n
