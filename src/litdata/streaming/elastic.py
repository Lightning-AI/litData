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

"""Elastic resume: lazy canonical streams and fixed logical lane planning.

This module provides two elastic determinism mechanisms:

1. **Fixed logical lanes** (:class:`LogicalLanePlan`, :class:`LaneCursor`,
   :class:`ElasticLaneScheduler`): partitions an epoch's chunks deterministically
   into ``L`` fixed hardware-independent lanes from step 0 and maps lanes to any
   ``(world_size, global_rank, num_workers, worker_rank)`` topology. State is
   strictly ``O(L)`` (kilobytes even at 1B+ samples) and supports exact per-lane
   ordering and global sample parity across arbitrary rank/worker resizes.

2. **Lazy canonical item stream** (:class:`CanonicalItemStream`,
   :func:`canonical_item_stream`, :func:`slice_canonical_stream`,
   :func:`restripe_items`): keeps the legacy 1D canonical stream API backwards
   compatible while replacing full ``O(N_samples)`` list materialization with
   ``O(N_chunks)`` prefix-sum indexing and lazy chunk-at-a-time streaming.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np

from litdata.utilities.shuffle import _window_shuffle

Granularity = Literal["item", "chunk"]
LaneAssignmentPolicy = Literal["contiguous", "interleaved"]
ChunkAssignmentPolicy = Literal["interleaved", "contiguous"]

_ELASTIC_LANES_FORMAT = "litdata.elastic_lanes.v1"


def _extract_roi(interval: Any) -> tuple[int, int]:
    """Extract ``(roi_start, roi_end)`` from a 4-element or 2-element interval."""
    if len(interval) >= 3:
        return int(interval[1]), int(interval[2])
    if len(interval) == 2:
        return int(interval[0]), int(interval[1])
    raise ValueError(f"Expected interval of length >= 2, got {interval!r}")


def _make_rng(*parts: int) -> np.random.RandomState:
    """Create a deterministic ``RandomState`` accepting negative or >32-bit integer parts.

    Preserves exact bit-for-bit compatibility with ``np.random.RandomState(list(parts))``
    when every part already fits in uint32.
    """
    arr: list[int] = []
    for p in parts:
        v = int(p)
        if 0 <= v <= 0xFFFFFFFF:
            arr.append(v)
        else:
            v_u64 = v & 0xFFFFFFFFFFFFFFFF
            arr.append(0x80000000 | (v_u64 & 0x7FFFFFFF))
            arr.append((v_u64 >> 32) & 0xFFFFFFFF)
    return np.random.RandomState(arr)


def _permute_chunk_items(
    roi_start: int,
    roi_end: int,
    *,
    seed: int,
    n_chunks: int,
    epoch: int,
    chunk_index: int,
    shuffle: bool,
    window: int | None = None,
) -> list[int]:
    """Deterministically order items inside a single chunk."""
    if roi_end <= roi_start:
        return []
    items = list(range(roi_start, roi_end))
    if not shuffle:
        return items
    rng = _make_rng(seed, n_chunks, epoch, chunk_index)
    if window is not None and window > 1:
        return _window_shuffle(items, window, rng)
    return rng.permutation(items).tolist()


def topology_changed(state: dict[str, Any], *, world_size: int, num_workers: int, batch_size: int) -> bool:
    """True when resume cannot use per-worker prefix replay."""

    def _workers(value: Any) -> int:
        n = int(value)
        return n if n > 0 else 1

    return (
        int(state.get("world_size", world_size)) != int(world_size)
        or _workers(state.get("num_workers", num_workers)) != _workers(num_workers)
        or int(state.get("batch_size", batch_size)) != int(batch_size)
    )


def sample_in_epoch_from_state(state: dict[str, Any]) -> int:
    """Global samples already taken in this epoch."""
    if "sample_in_epoch" in state:
        return max(0, int(state["sample_in_epoch"]))
    yielded = int(state.get("num_samples_yielded", 0))
    world_size = max(1, int(state.get("world_size", 1)))
    return yielded * world_size


def canonical_chunk_order(
    n_chunks: int,
    *,
    seed: int,
    epoch: int,
    shuffle: bool,
    num_canonical_nodes: int,
    window: int | None = None,
) -> list[int]:
    """Chunk visit order independent of physical world size."""
    if n_chunks <= 0:
        return []
    ncn = max(1, int(num_canonical_nodes))
    indexes = list(range(n_chunks))
    if shuffle:
        indexes = _make_rng(seed, epoch).permutation(indexes).tolist()
    if ncn == 1 or n_chunks == 1:
        return indexes
    # Contiguous buckets so a chunk never straddles two canonical nodes.
    buckets: list[list[int]] = [[] for _ in range(ncn)]
    for i, chunk_index in enumerate(indexes):
        buckets[min(ncn - 1, i * ncn // n_chunks)].append(chunk_index)
    if window is not None and window > 1:
        out: list[int] = []
        for bucket_idx, bucket in enumerate(buckets):
            rng = _make_rng(seed, epoch, bucket_idx)
            out.extend(_window_shuffle(bucket, window, rng))
        return out
    return [c for bucket in buckets for c in bucket]


class CanonicalItemStream(Sequence[tuple[int, int]]):
    """Lazy ``O(N_chunks)`` view over an epoch's canonical ``(chunk_index, item_index)`` stream.

    Avoids materializing a giant ``list[tuple[int, int]]`` for datasets with tens or
    hundreds of millions of samples. Supports ``len()``, random indexing in
    ``O(log N_chunks)``, bounded lazy slicing via :meth:`iter_slice`, and list-compatible
    slicing/equality for legacy callers.
    """

    def __init__(
        self,
        chunk_intervals: Sequence[Any],
        *,
        seed: int,
        epoch: int,
        shuffle: bool,
        num_canonical_nodes: int = 1,
        window: int | None = None,
        cache_chunks: int = 4,
    ) -> None:
        self._n_chunks = len(chunk_intervals)
        self._seed = int(seed)
        self._epoch = int(epoch)
        self._shuffle = bool(shuffle)
        self._num_canonical_nodes = max(1, int(num_canonical_nodes))
        self._window = window
        self._cache_chunks = max(1, int(cache_chunks))

        self._rois: list[tuple[int, int]] = [_extract_roi(iv) for iv in chunk_intervals]
        self._chunk_order: list[int] = canonical_chunk_order(
            self._n_chunks,
            seed=self._seed,
            epoch=self._epoch,
            shuffle=self._shuffle,
            num_canonical_nodes=self._num_canonical_nodes,
            window=self._window,
        )

        # Prefix sums over chunk lengths in canonical order for O(log C) random access & skip.
        prefix_ends: list[int] = []
        running = 0
        for chunk_index in self._chunk_order:
            roi_start, roi_end = self._rois[chunk_index]
            running += max(0, roi_end - roi_start)
            prefix_ends.append(running)
        self._prefix_ends = prefix_ends
        self._total_items = running
        self._chunk_cache: OrderedDict[int, list[int]] = OrderedDict()

    def _get_chunk_items(self, chunk_index: int) -> list[int]:
        cached = self._chunk_cache.get(chunk_index)
        if cached is not None:
            self._chunk_cache.move_to_end(chunk_index)
            return cached
        roi_start, roi_end = self._rois[chunk_index]
        items = _permute_chunk_items(
            roi_start,
            roi_end,
            seed=self._seed,
            n_chunks=self._n_chunks,
            epoch=self._epoch,
            chunk_index=chunk_index,
            shuffle=self._shuffle,
            window=self._window,
        )
        self._chunk_cache[chunk_index] = items
        if len(self._chunk_cache) > self._cache_chunks:
            self._chunk_cache.popitem(last=False)
        return items

    def __len__(self) -> int:
        return self._total_items

    def __bool__(self) -> bool:
        return self._total_items > 0

    def chunk_at(self, index: int) -> int:
        """Return the ``chunk_index`` containing global position ``index`` in O(log N_chunks)."""
        if index < 0:
            index += self._total_items
        if index < 0 or index >= self._total_items:
            raise IndexError(f"CanonicalItemStream index out of range: {index}")
        pos = bisect_right(self._prefix_ends, index)
        return self._chunk_order[pos]

    def iter_slice(self, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, int]]:
        """Lazily yield ``(chunk_index, item_index)`` in ``[start, stop)`` without touching skipped chunks."""
        total = self._total_items
        if stop is None:
            stop = total
        start = max(0, min(int(start), total))
        stop = max(start, min(int(stop), total))
        if start >= stop or not self._chunk_order:
            return

        pos = bisect_right(self._prefix_ends, start)
        chunk_start = self._prefix_ends[pos - 1] if pos > 0 else 0
        cursor = start

        while pos < len(self._chunk_order) and cursor < stop:
            chunk_end = self._prefix_ends[pos]
            if chunk_end <= cursor:
                pos += 1
                chunk_start = chunk_end
                continue

            chunk_index = self._chunk_order[pos]
            items = self._get_chunk_items(chunk_index)
            local_start = cursor - chunk_start
            local_stop = min(chunk_end, stop) - chunk_start
            for item in items[local_start:local_stop]:
                yield (chunk_index, item)
            cursor = min(chunk_end, stop)
            pos += 1
            chunk_start = chunk_end

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return self.iter_slice(0, self._total_items)

    @overload
    def __getitem__(self, index: int) -> tuple[int, int]: ...

    @overload
    def __getitem__(self, index: slice) -> list[tuple[int, int]]: ...

    def __getitem__(self, index: int | slice) -> tuple[int, int] | list[tuple[int, int]]:
        if isinstance(index, slice):
            start, stop, step = index.indices(self._total_items)
            if step == 1:
                return list(self.iter_slice(start, stop))
            return [self[i] for i in range(start, stop, step)]

        idx = int(index)
        if idx < 0:
            idx += self._total_items
        if idx < 0 or idx >= self._total_items:
            raise IndexError(f"CanonicalItemStream index out of range: {index}")
        pos = bisect_right(self._prefix_ends, idx)
        chunk_start = self._prefix_ends[pos - 1] if pos > 0 else 0
        chunk_index = self._chunk_order[pos]
        items = self._get_chunk_items(chunk_index)
        return (chunk_index, items[idx - chunk_start])

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CanonicalItemStream):
            if (
                self._n_chunks == other._n_chunks
                and self._seed == other._seed
                and self._epoch == other._epoch
                and self._shuffle == other._shuffle
                and self._num_canonical_nodes == other._num_canonical_nodes
                and self._window == other._window
                and self._rois == other._rois
            ):
                return True
            if self._total_items != other._total_items:
                return False
            return all(a == b for a, b in zip(self, other))
        if isinstance(other, list):
            if self._total_items != len(other):
                return False
            return all(a == b for a, b in zip(self, other))
        return NotImplemented


def canonical_item_stream(
    chunk_intervals: Sequence[Any],
    *,
    seed: int,
    epoch: int,
    shuffle: bool,
    num_canonical_nodes: int = 1,
    window: int | None = None,
) -> CanonicalItemStream:
    """Lazy 1D ``(chunk_index, item_index)`` stream for the epoch with ``O(N_chunks)`` memory."""
    return CanonicalItemStream(
        chunk_intervals,
        seed=seed,
        epoch=epoch,
        shuffle=shuffle,
        num_canonical_nodes=num_canonical_nodes,
        window=window,
    )


def slice_canonical_stream(
    chunk_intervals: Sequence[Any],
    *,
    start: int = 0,
    stop: int | None = None,
    seed: int,
    epoch: int,
    shuffle: bool,
    num_canonical_nodes: int = 1,
    window: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Lazily iterate ``[start, stop)`` of the canonical item stream, skipping earlier chunks in O(log C)."""
    stream = CanonicalItemStream(
        chunk_intervals,
        seed=seed,
        epoch=epoch,
        shuffle=shuffle,
        num_canonical_nodes=num_canonical_nodes,
        window=window,
    )
    return stream.iter_slice(start, stop)


def _round_down_drop_first(drop_first: int, world_size: int, batch_size: int) -> int:
    """Align the prefix to a global batch so every rank stays in lockstep."""
    drop_first = max(0, int(drop_first))
    stride = max(1, int(world_size) * max(1, int(batch_size)))
    return drop_first - (drop_first % stride)


def _group_visits(pairs: Iterable[tuple[int, int]]) -> list[tuple[int, list[int]]]:
    """Collapse consecutive same-chunk items into visits."""
    visits: list[tuple[int, list[int]]] = []
    for chunk_index, item in pairs:
        if visits and visits[-1][0] == chunk_index:
            visits[-1][1].append(item)
        else:
            visits.append((chunk_index, [item]))
    return visits


def restripe_items(
    stream: Sequence[tuple[int, int]],
    *,
    world_size: int,
    num_workers: int,
    batch_size: int,
    drop_first: int = 0,
    drop_last: bool = False,
    granularity: Granularity = "item",
) -> list[list[tuple[int, list[int]]]]:
    """Assign remaining canonical items to ``world_size * num_workers`` worker plans.

    Returns one plan per global worker: a list of ``(chunk_index, item_ids)`` visits.
    """
    world_size = max(1, int(world_size))
    num_workers = max(1, int(num_workers))
    batch_size = max(1, int(batch_size))
    global_workers = world_size * num_workers
    total = len(stream)
    is_lazy = isinstance(stream, CanonicalItemStream)

    if granularity == "chunk":
        drop_pos = max(0, int(drop_first))
        if drop_pos >= total:
            return [[] for _ in range(global_workers)]

        skip_chunk: int | None = None
        if drop_pos > 0:
            first_chunk = stream.chunk_at(drop_pos) if is_lazy else stream[drop_pos][0]
            prev_chunk = stream.chunk_at(drop_pos - 1) if is_lazy else stream[drop_pos - 1][0]
            if prev_chunk == first_chunk:
                skip_chunk = first_chunk

        remaining_iter: Iterable[tuple[int, int]] = stream.iter_slice(drop_pos, total) if is_lazy else stream[drop_pos:]
        if skip_chunk is not None:
            remaining_iter = (p for p in remaining_iter if p[0] != skip_chunk)

        chunk_groups = _group_visits(remaining_iter)
        if drop_last and chunk_groups:
            cap = len(chunk_groups) // global_workers
            chunk_groups = chunk_groups[: cap * global_workers]
        chunk_plans: list[list[tuple[int, list[int]]]] = [[] for _ in range(global_workers)]
        for i, visit in enumerate(chunk_groups):
            chunk_plans[i % global_workers].append(visit)
        return chunk_plans

    drop_first = _round_down_drop_first(drop_first, world_size, batch_size)
    if drop_first >= total:
        return [[] for _ in range(global_workers)]

    stop = total
    if drop_last:
        stride = global_workers * batch_size
        remaining_len = total - drop_first
        stop = drop_first + (remaining_len // stride) * stride

    pair_iter: Iterable[tuple[int, int]] = stream.iter_slice(drop_first, stop) if is_lazy else stream[drop_first:stop]

    pair_plans: list[list[tuple[int, int]]] = [[] for _ in range(global_workers)]
    # Consecutive batches cycle ranks, then workers within a rank.
    for i, pair in enumerate(pair_iter):
        batch_idx = i // batch_size
        rank = batch_idx % world_size
        worker = (batch_idx // world_size) % num_workers
        global_worker = rank * num_workers + worker
        pair_plans[global_worker].append(pair)

    return [_group_visits(pairs) for pairs in pair_plans]


def lockstep_stream_from_worker_seqs(
    seqs: list[list[tuple[int, int]]],
    *,
    world_size: int,
    num_workers: int,
    batch_size: int,
) -> list[tuple[int, int]]:
    """Rebuild the global 1D order implied by DDP lockstep + worker cycling.

    This is the inverse of ``restripe_items`` (item granularity): consecutive
    ``batch_size`` items go to rank ``batch_idx % world_size``, then workers
    cycle. Used so elastic ``drop_first`` skips the same IDs that were served
    under the original shuffler assignment.
    """
    world_size = max(1, int(world_size))
    num_workers = max(1, int(num_workers))
    batch_size = max(1, int(batch_size))
    heads = [0] * len(seqs)
    total = sum(len(s) for s in seqs)
    stream: list[tuple[int, int]] = []
    i = 0
    while len(stream) < total:
        batch_idx = i // batch_size
        rank = batch_idx % world_size
        worker = (batch_idx // world_size) % num_workers
        gw = rank * num_workers + worker
        if gw < len(seqs) and heads[gw] < len(seqs[gw]):
            stream.append(seqs[gw][heads[gw]])
            heads[gw] += 1
        i += 1
    return stream


def worker_plan_to_chunks(
    visits: list[tuple[int, list[int]]],
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Convert visits to ``worker_chunks``, dummy intervals, and per-visit item lists."""
    chunks: list[int] = []
    intervals: list[list[int]] = []
    item_lists: list[list[int]] = []
    for chunk_index, items in visits:
        if not items:
            continue
        chunks.append(int(chunk_index))
        n = len(items)
        # Dummy ROI length matches visit size so stop_length / chunk_size stay consistent.
        intervals.append([0, 0, n, n])
        item_lists.append(list(items))
    return chunks, intervals, item_lists


# ---------------------------------------------------------------------------
# Fixed Logical Lanes Elastic Determinism (O(L) state, zero epoch materialization)
# ---------------------------------------------------------------------------


def recommended_num_lanes(
    expected_world_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    *,
    max_lanes: int = 256,
) -> int:
    """Compute a clean lane count divisible by all expected GPU counts (capped at ``max_lanes``)."""
    valid = [max(1, int(w)) for w in expected_world_sizes if int(w) > 0]
    if not valid:
        return 64
    lcm = math.lcm(*valid)
    return min(lcm, max(1, int(max_lanes)))


def _balanced_slice(items: Sequence[int], num_parts: int, part_index: int) -> list[int]:
    """Partition ``items`` into ``num_parts`` contiguous slices differing by at most 1 element."""
    num_parts = max(1, int(num_parts))
    part_index = int(part_index)
    if part_index < 0 or part_index >= num_parts:
        raise ValueError(f"part_index {part_index} out of range for num_parts={num_parts}")
    base, rem = divmod(len(items), num_parts)
    start = part_index * base + min(part_index, rem)
    end = start + base + (1 if part_index < rem else 0)
    return list(items[start:end])


@dataclass(slots=True)
class LaneCursor:
    """Compact O(1) progress cursor for one logical lane."""

    lane_id: int
    chunk_pos: int = 0
    item_pos: int = 0
    samples_yielded: int = 0
    epoch: int = 0
    exhausted: bool = False

    def copy(self) -> LaneCursor:
        return LaneCursor(
            lane_id=self.lane_id,
            chunk_pos=self.chunk_pos,
            item_pos=self.item_pos,
            samples_yielded=self.samples_yielded,
            epoch=self.epoch,
            exhausted=self.exhausted,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane_id": int(self.lane_id),
            "chunk_pos": int(self.chunk_pos),
            "item_pos": int(self.item_pos),
            "samples_yielded": int(self.samples_yielded),
            "epoch": int(self.epoch),
            "exhausted": bool(self.exhausted),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LaneCursor:
        return cls(
            lane_id=int(data["lane_id"]),
            chunk_pos=max(0, int(data.get("chunk_pos", 0))),
            item_pos=max(0, int(data.get("item_pos", 0))),
            samples_yielded=max(0, int(data.get("samples_yielded", 0))),
            epoch=int(data.get("epoch", 0)),
            exhausted=bool(data.get("exhausted", False)),
        )

    def progress_key(self) -> tuple[int, int, int, int, int]:
        """Monotonic ordering key for merging duplicate cursor snapshots."""
        return (
            self.epoch,
            1 if self.exhausted else 0,
            self.samples_yielded,
            self.chunk_pos,
            self.item_pos,
        )


class LogicalLanePlan:
    """Hardware-independent partitioning of an epoch's chunks into ``num_lanes`` logical lanes.

    Each lane owns a deterministic, disjoint ordered sequence of chunks and per-chunk item
    permutations determined purely by ``(seed, epoch, num_lanes, shuffle, window)``.
    Physical topology ``(world_size, global_rank, num_workers, worker_rank)`` only determines
    which lanes a worker reads — never what any lane produces.
    """

    def __init__(
        self,
        chunk_intervals: Sequence[Any],
        *,
        num_lanes: int = 64,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = True,
        window: int | None = None,
        chunk_assignment: ChunkAssignmentPolicy = "interleaved",
    ) -> None:
        if num_lanes < 1:
            raise ValueError(f"num_lanes must be >= 1, got {num_lanes}")
        if chunk_assignment not in ("interleaved", "contiguous"):
            raise ValueError(f"chunk_assignment must be interleaved or contiguous, got {chunk_assignment!r}")

        self.num_lanes = int(num_lanes)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.window = window
        self.chunk_assignment: ChunkAssignmentPolicy = chunk_assignment

        self._rois: list[tuple[int, int]] = [_extract_roi(iv) for iv in chunk_intervals]
        self._n_chunks = len(self._rois)

        order = list(range(self._n_chunks))
        if self.shuffle and self._n_chunks > 1:
            order = _make_rng(self.seed, self.epoch).permutation(order).tolist()

        lane_chunks: list[list[int]] = [[] for _ in range(self.num_lanes)]
        # Each segment is (chunk_index, sub_start, sub_end) within chunk_items(chunk_index).
        lane_segments: list[list[tuple[int, int, int]]] = [[] for _ in range(self.num_lanes)]
        if 0 < self._n_chunks < self.num_lanes:
            # When num_lanes exceeds n_chunks, partition each chunk permuted item sequence
            # into disjoint balanced slices across lanes so every rank stays active with 0 overlaps.
            all_lane_ids = list(range(self.num_lanes))
            for pos, chunk_idx in enumerate(order):
                roi_start, roi_end = self._rois[chunk_idx]
                chunk_len = max(0, roi_end - roi_start)
                chunk_lanes = _balanced_slice(all_lane_ids, self._n_chunks, pos)
                base, rem = divmod(chunk_len, len(chunk_lanes))
                cursor = 0
                for sub_i, lid in enumerate(chunk_lanes):
                    sub_len = base + (1 if sub_i < rem else 0)
                    if sub_len > 0:
                        lane_chunks[lid].append(chunk_idx)
                        lane_segments[lid].append((chunk_idx, cursor, cursor + sub_len))
                    cursor += sub_len
        elif chunk_assignment == "interleaved":
            for pos, chunk_idx in enumerate(order):
                roi_start, roi_end = self._rois[chunk_idx]
                chunk_len = max(0, roi_end - roi_start)
                lid = pos % self.num_lanes
                lane_chunks[lid].append(chunk_idx)
                lane_segments[lid].append((chunk_idx, 0, chunk_len))
        else:
            for lane_id in range(self.num_lanes):
                chunks_for_lane = _balanced_slice(order, self.num_lanes, lane_id)
                lane_chunks[lane_id] = chunks_for_lane
                for chunk_idx in chunks_for_lane:
                    roi_start, roi_end = self._rois[chunk_idx]
                    lane_segments[lane_id].append((chunk_idx, 0, max(0, roi_end - roi_start)))

        self._lane_chunks: tuple[tuple[int, ...], ...] = tuple(tuple(c) for c in lane_chunks)
        self._lane_segments: tuple[tuple[tuple[int, int, int], ...], ...] = tuple(tuple(segs) for segs in lane_segments)
        self._lane_lengths: tuple[int, ...] = tuple(
            sum(sub_end - sub_start for _, sub_start, sub_end in segs) for segs in self._lane_segments
        )
        self._uses_subchunk_partitioning: bool = 0 < self._n_chunks < self.num_lanes
        self._total_items = sum(self._lane_lengths)

    @property
    def uses_subchunk_partitioning(self) -> bool:
        return self._uses_subchunk_partitioning

    @property
    def n_chunks(self) -> int:
        return self._n_chunks

    @property
    def total_items(self) -> int:
        return self._total_items

    def lane_chunks(self, lane_id: int) -> tuple[int, ...]:
        return self._lane_chunks[lane_id]

    def lane_length(self, lane_id: int) -> int:
        return self._lane_lengths[lane_id]

    def chunk_roi(self, chunk_index: int) -> tuple[int, int]:
        return self._rois[chunk_index]

    def chunk_items(self, chunk_index: int) -> list[int]:
        """Return the deterministic item visit order for ``chunk_index``."""
        roi_start, roi_end = self._rois[chunk_index]
        return _permute_chunk_items(
            roi_start,
            roi_end,
            seed=self.seed,
            n_chunks=self._n_chunks,
            epoch=self.epoch,
            chunk_index=chunk_index,
            shuffle=self.shuffle,
            window=self.window,
        )

    def assign_rank_lanes(
        self,
        world_size: int,
        global_rank: int,
        *,
        policy: LaneAssignmentPolicy = "contiguous",
    ) -> list[int]:
        """Deterministically map logical lanes to a data-parallel rank."""
        world_size = max(1, int(world_size))
        global_rank = int(global_rank)
        if global_rank < 0 or global_rank >= world_size:
            raise ValueError(f"global_rank {global_rank} out of range for world_size={world_size}")
        all_lanes = list(range(self.num_lanes))
        if policy == "contiguous":
            return _balanced_slice(all_lanes, world_size, global_rank)
        if policy == "interleaved":
            return [lane_id for lane_id in all_lanes if lane_id % world_size == global_rank]
        raise ValueError(f"Unknown lane assignment policy: {policy!r}")

    def assign_lanes(
        self,
        world_size: int,
        global_rank: int,
        num_workers: int = 1,
        worker_rank: int = 0,
        *,
        policy: LaneAssignmentPolicy = "contiguous",
    ) -> list[int]:
        """Deterministically map logical lanes to ``(world_size, global_rank, num_workers, worker_rank)``."""
        rank_lanes = self.assign_rank_lanes(world_size, global_rank, policy=policy)
        num_workers = max(1, int(num_workers))
        worker_rank = int(worker_rank)
        if worker_rank < 0 or worker_rank >= num_workers:
            raise ValueError(f"worker_rank {worker_rank} out of range for num_workers={num_workers}")
        if policy == "interleaved":
            return [lane_id for idx, lane_id in enumerate(rank_lanes) if idx % num_workers == worker_rank]
        return _balanced_slice(rank_lanes, num_workers, worker_rank)

    def lane_chunk_items(self, lane_id: int, chunk_pos: int) -> list[int]:
        """Return the deterministic item visit slice for ``(lane_id, chunk_pos)``."""
        chunk_index, sub_start, sub_end = self._lane_segments[lane_id][chunk_pos]
        items = self.chunk_items(chunk_index)
        if sub_start == 0 and sub_end == len(items):
            return items
        return items[sub_start:sub_end]

    def lane_segment_len(self, lane_id: int, chunk_pos: int) -> int:
        _, sub_start, sub_end = self._lane_segments[lane_id][chunk_pos]
        return max(0, sub_end - sub_start)

    def iter_lane(
        self,
        lane_id: int,
        *,
        start_chunk_pos: int = 0,
        start_item_pos: int = 0,
    ) -> Iterator[tuple[int, int]]:
        """Lazily yield ``(chunk_index, item_index)`` for one lane from ``(start_chunk_pos, start_item_pos)``."""
        chunks = self._lane_chunks[lane_id]
        for pos in range(max(0, start_chunk_pos), len(chunks)):
            chunk_index = chunks[pos]
            items = self.lane_chunk_items(lane_id, pos)
            offset = max(0, start_item_pos) if pos == start_chunk_pos else 0
            for item in items[offset:]:
                yield (chunk_index, item)

    def for_epoch(self, epoch: int) -> LogicalLanePlan:
        """Create a new plan for ``epoch`` keeping all other settings fixed."""
        return LogicalLanePlan(
            self._rois,
            num_lanes=self.num_lanes,
            seed=self.seed,
            epoch=epoch,
            shuffle=self.shuffle,
            window=self.window,
            chunk_assignment=self.chunk_assignment,
        )


class ElasticLaneScheduler:
    """Lazy ``O(L)``-state lane multiplexer supporting arbitrary elastic topology changes.

    Owns a disjoint subset of lanes from a :class:`LogicalLanePlan`, multiplexes them
    round-robin with lazy chunk-at-a-time materialization (never materializing the full
    epoch), and supports ``state_dict()`` / ``merge_state_dicts()`` / ``load_state_dict()``
    across any ``(world_size_a, num_workers_a) -> (world_size_b, num_workers_b)`` resize
    with zero duplicates, zero dropped samples, and exact per-lane ordering.
    """

    def __init__(
        self,
        plan: LogicalLanePlan,
        *,
        world_size: int = 1,
        global_rank: int = 0,
        num_workers: int = 1,
        worker_rank: int = 0,
        lane_policy: LaneAssignmentPolicy = "contiguous",
    ) -> None:
        self.plan = plan
        self.world_size = max(1, int(world_size))
        self.global_rank = int(global_rank)
        self.num_workers = max(1, int(num_workers))
        self.worker_rank = int(worker_rank)
        self.lane_policy: LaneAssignmentPolicy = lane_policy

        self.owned_lanes: list[int] = plan.assign_lanes(
            self.world_size,
            self.global_rank,
            self.num_workers,
            self.worker_rank,
            policy=lane_policy,
        )
        self.cursors: dict[int, LaneCursor] = {}
        self._epoch_plans: dict[int, LogicalLanePlan] = {plan.epoch: plan}
        self._active_chunk_items: dict[int, tuple[int, int, list[int]]] = {}
        self._rr_pos: int = 0
        self._init_fresh_cursors()

    def _plan_for_epoch(self, epoch: int) -> LogicalLanePlan:
        p = self._epoch_plans.get(epoch)
        if p is None:
            p = self.plan.for_epoch(epoch)
            self._epoch_plans[epoch] = p
        return p

    def _plan_for_lane(self, lane_id: int) -> LogicalLanePlan:
        cur = self.cursors.get(lane_id)
        if cur is None or cur.epoch == self.plan.epoch:
            return self.plan
        return self._plan_for_epoch(cur.epoch)

    def _init_fresh_cursors(self) -> None:
        self.cursors = {}
        self._active_chunk_items.clear()
        for lane_id in self.owned_lanes:
            empty = self.plan.lane_length(lane_id) == 0
            self.cursors[lane_id] = LaneCursor(
                lane_id=lane_id,
                chunk_pos=0,
                item_pos=0,
                samples_yielded=0,
                epoch=self.plan.epoch,
                exhausted=empty,
            )
        self._rr_pos = 0

    def _topology_key(self) -> str:
        lanes_str = ",".join(str(lid) for lid in self.owned_lanes)
        return f"w{self.num_workers}:r{self.worker_rank}:l[{lanes_str}]"

    @property
    def total_yielded(self) -> int:
        return sum(c.samples_yielded for c in self.cursors.values())

    @property
    def remaining_items(self) -> int:
        total = 0
        for lane_id, cursor in self.cursors.items():
            if cursor.exhausted:
                continue
            lane_plan = self._plan_for_lane(lane_id)
            total += max(0, lane_plan.lane_length(lane_id) - cursor.samples_yielded)
        return total

    @property
    def exhausted(self) -> bool:
        return all(c.exhausted for c in self.cursors.values())

    def remaining_chunk_order(self) -> list[int]:
        """Return unique remaining chunk indexes across owned lanes in round-robin arrival order."""
        if not self.owned_lanes:
            return []
        # Compute each chunk's earliest arrival step under round-robin across active lanes so
        # lanes with short chunks don't starve behind lanes with huge chunks during prefetch.
        events: list[tuple[int, int, int]] = []
        active_lanes = [lid for lid in self.owned_lanes if not self.cursors[lid].exhausted]
        n_active = len(active_lanes)
        if n_active == 0:
            return []
        for lane_ord, lid in enumerate(active_lanes):
            cur = self.cursors[lid]
            lane_plan = self._plan_for_lane(lid)
            chunks = lane_plan.lane_chunks(lid)
            offset_in_lane = 0
            for pos in range(cur.chunk_pos, len(chunks)):
                seg_len = lane_plan.lane_segment_len(lid, pos)
                if pos == cur.chunk_pos:
                    seg_len = max(0, seg_len - cur.item_pos)
                if seg_len <= 0:
                    continue
                arrival_step = offset_in_lane * n_active + lane_ord
                events.append((arrival_step, lane_ord, int(chunks[pos])))
                offset_in_lane += seg_len
        events.sort()
        seen: set[int] = set()
        order: list[int] = []
        for _, _, cid in events:
            if cid not in seen:
                seen.add(cid)
                order.append(cid)
        return order

    def peek_cursor(self, lane_id: int) -> LaneCursor:
        return self.cursors[lane_id].copy()

    def set_cursor(self, cursor: LaneCursor) -> None:
        """Restore one owned lane to a specific :class:`LaneCursor`."""
        lane_id = cursor.lane_id
        if lane_id not in self.cursors:
            raise KeyError(f"Lane {lane_id} is not owned by this scheduler (owned={self.owned_lanes})")
        restored = cursor.copy()
        lane_plan = self._plan_for_epoch(restored.epoch)
        chunks = lane_plan.lane_chunks(lane_id)
        if restored.chunk_pos >= len(chunks) or lane_plan.lane_length(lane_id) == 0:
            restored.exhausted = True
        self.cursors[lane_id] = restored
        self._active_chunk_items.pop(lane_id, None)

    def _advance_to_valid_position(self, lane_id: int) -> tuple[int, list[int]] | None:
        cursor = self.cursors[lane_id]
        if cursor.exhausted:
            return None
        lane_plan = self._plan_for_lane(lane_id)
        chunks = lane_plan.lane_chunks(lane_id)
        while cursor.chunk_pos < len(chunks):
            chunk_index = chunks[cursor.chunk_pos]
            cached = self._active_chunk_items.get(lane_id)
            if cached is not None and cached[0] == cursor.epoch and cached[1] == cursor.chunk_pos:
                items = cached[2]
            else:
                items = lane_plan.lane_chunk_items(lane_id, cursor.chunk_pos)
                self._active_chunk_items[lane_id] = (cursor.epoch, cursor.chunk_pos, items)
            if cursor.item_pos < len(items):
                return chunk_index, items
            cursor.chunk_pos += 1
            cursor.item_pos = 0
            self._active_chunk_items.pop(lane_id, None)
        cursor.exhausted = True
        self._active_chunk_items.pop(lane_id, None)
        return None

    def next_for_lane(self, lane_id: int) -> tuple[int, int] | None:
        """Pull the next ``(chunk_index, item_index)`` from ``lane_id`` and advance its cursor."""
        loaded = self._advance_to_valid_position(lane_id)
        if loaded is None:
            return None
        chunk_index, items = loaded
        cursor = self.cursors[lane_id]
        lane_plan = self._plan_for_lane(lane_id)
        item_index = items[cursor.item_pos]
        cursor.item_pos += 1
        cursor.samples_yielded += 1

        # Eagerly roll chunk boundary & free single-chunk cache when the chunk finishes.
        if cursor.item_pos >= len(items):
            cursor.chunk_pos += 1
            cursor.item_pos = 0
            self._active_chunk_items.pop(lane_id, None)
            chunks = lane_plan.lane_chunks(lane_id)
            while cursor.chunk_pos < len(chunks):
                if lane_plan.lane_segment_len(lane_id, cursor.chunk_pos) > 0:
                    break
                cursor.chunk_pos += 1
            if cursor.chunk_pos >= len(chunks):
                cursor.exhausted = True

        return (chunk_index, item_index)

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        """Lazily yield ``(lane_id, chunk_index, item_index)`` round-robin across owned lanes."""
        n = len(self.owned_lanes)
        if n == 0:
            return
        while True:
            emitted = False
            for offset in range(n):
                idx = (self._rr_pos + offset) % n
                lane_id = self.owned_lanes[idx]
                item = self.next_for_lane(lane_id)
                if item is not None:
                    self._rr_pos = (idx + 1) % n
                    yield (lane_id, item[0], item[1])
                    emitted = True
                    break
            if not emitted:
                return

    def iter_items(self) -> Iterator[tuple[int, int]]:
        """Lazily yield ``(chunk_index, item_index)`` round-robin across owned lanes."""
        for _, chunk_index, item_index in self:
            yield (chunk_index, item_index)

    def set_epoch(self, epoch: int) -> None:
        """Advance to ``epoch``, rebuilding the deterministic chunk plan and resetting cursors."""
        self.plan = self._plan_for_epoch(epoch)
        self._init_fresh_cursors()

    def state_dict(self) -> dict[str, Any]:
        """Return a compact ``O(len(owned_lanes))`` serializable checkpoint."""
        return {
            "format": _ELASTIC_LANES_FORMAT,
            "num_lanes": self.plan.num_lanes,
            "seed": self.plan.seed,
            "epoch": self.plan.epoch,
            "shuffle": self.plan.shuffle,
            "window": self.plan.window,
            "chunk_assignment": self.plan.chunk_assignment,
            "world_size": self.world_size,
            "global_rank": self.global_rank,
            "num_workers": self.num_workers,
            "worker_rank": self.worker_rank,
            "owned_lanes": list(self.owned_lanes),
            "rr_pos": int(self._rr_pos),
            "rr_by_key": {self._topology_key(): int(self._rr_pos)},
            "lanes": {str(lid): self.cursors[lid].to_dict() for lid in self.owned_lanes},
        }

    @staticmethod
    def merge_state_dicts(
        states: Sequence[Mapping[str, Any]],
        *,
        allow_mixed_epochs: bool = False,
    ) -> dict[str, Any]:
        """Merge local state dicts from any ``(world_size, num_workers)`` topology into one global O(L) state."""
        non_empty = [s for s in states if s]
        if not non_empty:
            return {}

        first = non_empty[0]
        fmt = first.get("format", _ELASTIC_LANES_FORMAT)
        if fmt != _ELASTIC_LANES_FORMAT:
            raise ValueError(f"Unsupported elastic lane checkpoint format: {fmt!r}")

        num_lanes = int(first["num_lanes"])
        seed = int(first["seed"])
        epoch = int(first["epoch"])
        shuffle = bool(first.get("shuffle", True))
        window = first.get("window")
        chunk_assignment = first.get("chunk_assignment", "interleaved")

        merged_lanes: dict[str, dict[str, Any]] = {}
        merged_rr: dict[str, int] = {}
        merged_rr_progress: dict[str, tuple[int, int]] = {}
        max_epoch = epoch

        for state in non_empty:
            st_fmt = state.get("format", _ELASTIC_LANES_FORMAT)
            if st_fmt != _ELASTIC_LANES_FORMAT:
                raise ValueError(f"Unsupported elastic lane checkpoint format: {st_fmt!r}")
            if int(state["num_lanes"]) != num_lanes:
                raise ValueError(
                    f"Cannot merge elastic lane states with mismatched num_lanes: {state['num_lanes']} != {num_lanes}"
                )
            if int(state["seed"]) != seed:
                raise ValueError(f"Cannot merge elastic lane states with mismatched seed: {state['seed']} != {seed}")
            st_epoch = int(state["epoch"])
            if not allow_mixed_epochs and st_epoch != epoch:
                raise ValueError(f"Cannot merge elastic lane states with mismatched epoch: {st_epoch} != {epoch}")
            if st_epoch > max_epoch:
                max_epoch = st_epoch
            if "shuffle" in state and bool(state["shuffle"]) != shuffle:
                raise ValueError(
                    f"Cannot merge elastic lane states with mismatched shuffle: {state['shuffle']!r} != {shuffle!r}"
                )
            if "window" in state and state["window"] != window:
                raise ValueError(
                    f"Cannot merge elastic lane states with mismatched window: {state['window']!r} != {window!r}"
                )
            if "chunk_assignment" in state and state["chunk_assignment"] != chunk_assignment:
                raise ValueError(
                    "Cannot merge elastic lane states with mismatched chunk_assignment: "
                    f"{state['chunk_assignment']!r} != {chunk_assignment!r}"
                )

            state_lanes = state.get("lanes", {})
            state_progress = (
                st_epoch,
                sum(int(c.get("samples_yielded", 0)) for c in state_lanes.values() if isinstance(c, Mapping)),
            )
            for k, v in state.get("rr_by_key", {}).items():
                sk = str(k)
                if sk not in merged_rr_progress or state_progress >= merged_rr_progress[sk]:
                    merged_rr_progress[sk] = state_progress
                    merged_rr[sk] = int(v)
            for lid_str, raw_cursor in state_lanes.items():
                cand = LaneCursor.from_dict(raw_cursor)
                if str(cand.lane_id) != str(lid_str):
                    raise ValueError(
                        f"Elastic lane cursor key mismatch: key={lid_str!r} != cursor.lane_id={cand.lane_id}"
                    )
                existing_raw = merged_lanes.get(str(lid_str))
                if existing_raw is None or cand.progress_key() >= LaneCursor.from_dict(existing_raw).progress_key():
                    merged_lanes[str(lid_str)] = cand.to_dict()

        return {
            "format": _ELASTIC_LANES_FORMAT,
            "num_lanes": num_lanes,
            "seed": seed,
            "epoch": max_epoch if allow_mixed_epochs else epoch,
            "shuffle": shuffle,
            "window": window,
            "chunk_assignment": chunk_assignment,
            "rr_by_key": merged_rr,
            "lanes": merged_lanes,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore owned lane cursors from a local or merged global elastic lane state dict."""
        if not state:
            return
        fmt = state.get("format", _ELASTIC_LANES_FORMAT)
        if fmt != _ELASTIC_LANES_FORMAT:
            raise ValueError(f"Unsupported elastic lane checkpoint format: {fmt!r}")

        ckpt_lanes = int(state["num_lanes"])
        if ckpt_lanes != self.plan.num_lanes:
            raise ValueError(
                f"Cannot restore elastic lane checkpoint with num_lanes={ckpt_lanes} "
                f"into scheduler with num_lanes={self.plan.num_lanes}"
            )
        if "seed" in state and int(state["seed"]) != self.plan.seed:
            raise ValueError(
                f"Cannot restore elastic lane checkpoint with seed={state['seed']} "
                f"into scheduler with seed={self.plan.seed}"
            )
        if "shuffle" in state and bool(state["shuffle"]) != self.plan.shuffle:
            raise ValueError(
                f"Cannot restore elastic lane checkpoint with shuffle={state['shuffle']!r} "
                f"into scheduler with shuffle={self.plan.shuffle!r}"
            )
        if "window" in state and state["window"] != self.plan.window:
            raise ValueError(
                f"Cannot restore elastic lane checkpoint with window={state['window']!r} "
                f"into scheduler with window={self.plan.window!r}"
            )
        if "chunk_assignment" in state and state["chunk_assignment"] != self.plan.chunk_assignment:
            raise ValueError(
                f"Cannot restore elastic lane checkpoint with chunk_assignment={state['chunk_assignment']!r} "
                f"into scheduler with chunk_assignment={self.plan.chunk_assignment!r}"
            )

        ckpt_epoch = int(state.get("epoch", self.plan.epoch))
        if ckpt_epoch != self.plan.epoch:
            self.plan = self._plan_for_epoch(ckpt_epoch)
            self._init_fresh_cursors()

        raw_lanes = state.get("lanes", {})
        self._active_chunk_items.clear()
        for lane_id in self.owned_lanes:
            raw_cursor = raw_lanes.get(str(lane_id))
            if raw_cursor is None:
                raw_cursor = raw_lanes.get(lane_id)
            if raw_cursor is not None:
                cand = LaneCursor.from_dict(raw_cursor)
                if cand.lane_id != lane_id:
                    raise ValueError(f"Elastic lane cursor lane_id mismatch: expected {lane_id}, got {cand.lane_id}")
                self.set_cursor(cand)
            else:
                empty = self.plan.lane_length(lane_id) == 0
                self.cursors[lane_id] = LaneCursor(
                    lane_id=lane_id,
                    epoch=self.plan.epoch,
                    exhausted=empty,
                )

        # Restore exact round-robin pointer if topology matches; otherwise start from least-progressed owned lane.
        topo_key = self._topology_key()
        rr_by_key = state.get("rr_by_key", {})
        if topo_key in rr_by_key and self.owned_lanes:
            self._rr_pos = int(rr_by_key[topo_key]) % len(self.owned_lanes)
        elif self.owned_lanes:
            active_indices = [i for i, lid in enumerate(self.owned_lanes) if not self.cursors[lid].exhausted]
            if active_indices:
                self._rr_pos = min(active_indices, key=lambda i: (self.cursors[self.owned_lanes[i]].samples_yielded, i))
            else:
                self._rr_pos = 0


# ============================================================================
# O(1) Cycle-Walking 4-Round Balanced Feistel Permutation (Python + Rust)
# ============================================================================

_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15
_MIX_MUL_1 = 0xBF58476D1CE4E5B9
_MIX_MUL_2 = 0x94D049BB133111EB


def _splitmix64_py(z: int) -> int:
    z = (z + _GOLDEN_GAMMA) & _MASK64
    z = ((z ^ (z >> 30)) * _MIX_MUL_1) & _MASK64
    z = ((z ^ (z >> 27)) * _MIX_MUL_2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _feistel_params_py(n: int, seed: int) -> tuple[int, int, tuple[int, int, int, int]]:
    raw_bits = (n - 1).bit_length()
    bits = max(2, (raw_bits + 1) & ~1)
    half = bits // 2
    mask = (1 << half) - 1
    seed64 = seed & _MASK64
    rk = (
        _splitmix64_py(seed64 ^ ((0 * _GOLDEN_GAMMA) & _MASK64)),
        _splitmix64_py(seed64 ^ ((1 * _GOLDEN_GAMMA) & _MASK64)),
        _splitmix64_py(seed64 ^ ((2 * _GOLDEN_GAMMA) & _MASK64)),
        _splitmix64_py(seed64 ^ ((3 * _GOLDEN_GAMMA) & _MASK64)),
    )
    return half, mask, rk


def _feistel_permute_py(idx: int, n: int, seed: int) -> int:
    if n <= 0:
        raise ValueError("n must be > 0")
    if idx < 0 or idx >= n:
        raise ValueError(f"idx {idx} out of bounds for n={n}")
    if n == 1:
        return 0
    half, mask, rk = _feistel_params_py(n, seed)
    x = idx
    while True:
        left = (x >> half) & mask
        right = x & mask
        for key in rk:
            f = _splitmix64_py(right ^ key) & mask
            left, right = right, left ^ f
        x = (left << half) | right
        if x < n:
            return x


def _feistel_permute_inverse_py(val: int, n: int, seed: int) -> int:
    if n <= 0:
        raise ValueError("n must be > 0")
    if val < 0 or val >= n:
        raise ValueError(f"val {val} out of bounds for n={n}")
    if n == 1:
        return 0
    half, mask, rk = _feistel_params_py(n, seed)
    x = val
    while True:
        left = (x >> half) & mask
        right = x & mask
        for key in reversed(rk):
            old_right = left
            f = _splitmix64_py(old_right ^ key) & mask
            left = right ^ f
            right = old_right
        x = (left << half) | right
        if x < n:
            return x


def feistel_permute(idx: int, n: int, seed: int) -> int:
    """Deterministically permute ``idx`` in ``[0, n)`` using a 4-round cycle-walking Feistel bijection."""
    from litdata._rust import get_rust_module

    rs = get_rust_module()
    if rs is not None and 0 <= idx < n and n <= _MASK64:
        return int(rs.feistel_permute(int(idx), int(n), int(seed) & _MASK64))
    return _feistel_permute_py(int(idx), int(n), int(seed))


def feistel_permute_inverse(val: int, n: int, seed: int) -> int:
    """Exact inverse of :func:`feistel_permute`."""
    from litdata._rust import get_rust_module

    rs = get_rust_module()
    if rs is not None and 0 <= val < n and n <= _MASK64:
        return int(rs.feistel_permute_inverse(int(val), int(n), int(seed) & _MASK64))
    return _feistel_permute_inverse_py(int(val), int(n), int(seed))


def feistel_permute_batch(
    indices: np.ndarray | Sequence[int],
    n: int,
    seed: int,
    *,
    out: np.ndarray | None = None,
    inverse: bool = False,
) -> np.ndarray:
    """Vectorized Feistel permutation over a 1D sequence/array of indices in ``[0, n)``.

    Uses GIL-free Rayon-parallel Rust acceleration when ``_litdata_rs`` is installed and enabled.
    """
    from litdata._rust import get_rust_module

    arr = np.ascontiguousarray(indices, dtype=np.int64).reshape(-1)
    if out is not None and (out.dtype != np.int64 or not out.flags.c_contiguous or out.size != arr.size):
        raise ValueError(f"out must be a contiguous int64 array of size {arr.size}")
    if n <= 0:
        raise ValueError("n must be > 0")
    rs = get_rust_module()
    if rs is not None and n <= _MASK64:
        seed64 = int(seed) & _MASK64
        if out is not None:
            rs.feistel_permute_batch(arr, int(n), seed64, out=out, inverse=bool(inverse))
            return out
        ba = rs.feistel_permute_batch(arr, int(n), seed64, out=None, inverse=bool(inverse))
        return np.frombuffer(ba, dtype=np.int64).reshape(arr.shape)

    # Pure-Python fallback
    result = out if out is not None else np.empty(arr.shape, dtype=np.int64)
    if arr.size == 0:
        return result
    fn = _feistel_permute_inverse_py if inverse else _feistel_permute_py
    n_i = int(n)
    seed_i = int(seed)
    vals = arr.tolist()
    for idx in vals:
        if idx < 0 or idx >= n_i:
            raise ValueError(f"idx {idx} out of bounds for n={n_i}")
    flat_out = result.reshape(-1)
    for i, idx in enumerate(vals):
        flat_out[i] = fn(idx, n_i, seed_i)
    return result


def feistel_permute_range(
    start: int,
    count: int,
    n: int,
    seed: int,
    *,
    out: np.ndarray | None = None,
    inverse: bool = False,
) -> np.ndarray:
    """Permute the contiguous index range ``[start, start + count)`` inside ``[0, n)``."""
    from litdata._rust import get_rust_module

    if n <= 0:
        raise ValueError("n must be > 0")
    if start < 0 or count < 0:
        raise ValueError(f"start ({start}) and count ({count}) must be non-negative")
    if out is not None and (out.dtype != np.int64 or not out.flags.c_contiguous or out.size != count):
        raise ValueError(f"out must be a contiguous int64 array of size {count}")
    rs = get_rust_module()
    if rs is not None and n <= _MASK64:
        seed64 = int(seed) & _MASK64
        if out is not None:
            rs.feistel_permute_range(int(start), int(count), int(n), seed64, out=out, inverse=bool(inverse))
            return out
        ba = rs.feistel_permute_range(int(start), int(count), int(n), seed64, out=None, inverse=bool(inverse))
        return np.frombuffer(ba, dtype=np.int64)

    result = out if out is not None else np.empty(count, dtype=np.int64)
    if count == 0:
        if n <= 0:
            raise ValueError("n must be > 0")
        return result
    if start + count > n:
        raise ValueError(f"range [{start}, {start + count}) exceeds n={n}")
    fn = _feistel_permute_inverse_py if inverse else _feistel_permute_py
    n_i = int(n)
    seed_i = int(seed)
    flat_out = result.reshape(-1)
    for i in range(count):
        flat_out[i] = fn(start + i, n_i, seed_i)
    return result
