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

"""Composable, elastically deterministic Pipeline API for Pretraining & RL."""

from __future__ import annotations

import concurrent.futures
import contextlib
import multiprocessing
import pickle
import queue
import sys
import threading
import warnings
import weakref
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from typing import Any, Literal, TypeAlias

import numpy as np

from litdata.pipeline.checkpoint import (
    PIPELINE_CHECKPOINT_FORMAT,
    merge_pipeline_state_dicts,
    validate_pipeline_checkpoint,
)
from litdata.pipeline.lanes import (
    ChunkAssignmentPolicy,
    DatasetLaneSource,
    LaneAssignmentPolicy,
    TailLaneMultiplexer,
)
from litdata.pipeline.mixture import (
    DynamicMixtureController,
    ExhaustionPolicy,
    MixtureLaneSource,
    WeightMode,
    WeightSchedule,
)
from litdata.pipeline.operators import (
    BatchOp,
    EnsureMixtureOp,
    FilterOp,
    MapOp,
    Operator,
    ReorderBuffer,
    ShuffleOp,
    TokenizeOp,
)
from litdata.pipeline.packing import PackingHomogeneity, PackingStrategy, PackOp
from litdata.pipeline.rl import BatchGroupsOp, GroupRepeatOp, MixReplayOp, ReplayBuffer
from litdata.pipeline.types import (
    CursorAdvance,
    FlushSentinel,
    LaneEndSentinel,
    PipelineRecord,
    decode_checkpoint_value,
    encode_checkpoint_value,
)
from litdata.streaming.elastic import _balanced_slice
from litdata.utilities.env import _DistributedEnv

RunnerMode: TypeAlias = Literal["inline", "thread", "process", "auto"]
_LaneSource: TypeAlias = DatasetLaneSource | MixtureLaneSource


def _resolve_runner_mode(runner: RunnerMode, num_workers: int) -> Literal["inline", "thread", "process"]:
    if runner == "auto":
        return "thread" if num_workers > 1 else "inline"
    if runner not in ("inline", "thread", "process"):
        raise ValueError(f"runner must be 'inline', 'thread', 'process', or 'auto'; got {runner!r}")
    return runner


def _json_safe_state(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _json_safe_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe_state(v) for v in obj]
    return obj


def _format_bytes(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} B"
    if nbytes < 1024 * 1024:
        return f"{nbytes / 1024:.1f} KB"
    if nbytes < 1024 * 1024 * 1024:
        return f"{nbytes / (1024 * 1024):.2f} MB"
    return f"{nbytes / (1024 * 1024 * 1024):.2f} GB"


def _assign_rank_lanes(num_lanes: int, world_size: int, rank: int, policy: LaneAssignmentPolicy) -> list[int]:
    world_size = max(1, int(world_size))
    rank = int(rank)
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    all_lanes = list(range(num_lanes))
    if policy == "contiguous":
        return _balanced_slice(all_lanes, world_size, rank)
    if policy == "interleaved":
        return [lid for lid in all_lanes if lid % world_size == rank]
    raise ValueError(f"Unknown lane_policy: {policy!r}")


def _can_pickle(obj: Any) -> bool:
    try:
        pickle.dumps(obj)
        return True
    except Exception:
        return False


def _run_stateless_op_parallel(
    op: MapOp | TokenizeOp,
    records: list[PipelineRecord],
    executor: concurrent.futures.Executor,
) -> list[PipelineRecord]:
    """Execute a stateless ``MapOp`` or ``TokenizeOp`` across ``records`` via ``executor`` + ``ReorderBuffer``."""
    if not records:
        return []

    if (isinstance(op, MapOp) and op.batch_input) or isinstance(op, TokenizeOp):
        # Split into microbatches of size ceil(len / parallelism)
        n = len(records)
        chunks = max(1, min(op.parallelism, n))
        batch_sz = (n + chunks - 1) // chunks
        slices = [records[i : i + batch_sz] for i in range(0, n, batch_sz)]
        futs = {executor.submit(op.apply_batch_payloads, [r.payload for r in sl]): idx for idx, sl in enumerate(slices)}
        reorder = ReorderBuffer(start_seq=0, max_buffered=len(slices) + 4)
        out: list[PipelineRecord] = []
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            mapped_slice = fut.result()
            if op.ordered:
                for sl_idx, payload_list in reorder.put(idx, (idx, mapped_slice)):
                    for rec, new_payload in zip(slices[sl_idx], payload_list):
                        out.append(rec.replace_payload(new_payload))
            else:
                for rec, new_payload in zip(slices[idx], mapped_slice):
                    out.append(rec.replace_payload(new_payload))
        return out

    fn = op.apply_payload
    futs = {executor.submit(fn, rec.payload): idx for idx, rec in enumerate(records)}
    if not op.ordered:
        out = []
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            out.append(records[idx].replace_payload(fut.result()))
        return out

    reorder = ReorderBuffer(start_seq=0, max_buffered=len(records) + 4)
    out = []
    for fut in concurrent.futures.as_completed(futs):
        idx = futs[fut]
        res = fut.result()
        for seq_idx, payload in reorder.put(idx, (idx, res)):
            out.append(records[seq_idx].replace_payload(payload))
    return out


def _record_key(record: PipelineRecord) -> tuple[int, int, int]:
    """Identify the source item a record was read from."""
    return int(record.source_id), int(record.chunk_id), int(record.item_id)


class _LaneExecutor:
    """Self-contained per-lane pull executor with exact post-output state snapshots.

    Handles:
        - Micro-windowed stateless prefix execution with ``ReorderBuffer`` when any
          stateless op has ``parallelism > 1``.
        - Strict committed-cursor tracking so prefetched/lookahead records past the
          last yielded output are never lost or duplicated across checkpoints. Records that an
          ``ordered=False`` stage released ahead of the cursor are listed in the checkpoint and
          skipped when the source reaches them again.
        - Per-output ready queue so multi-output events (``group_repeat``, packing
          flushes) can checkpoint cleanly mid-expansion without losing remaining items.
    """

    def __init__(
        self,
        lane_id: int,
        source: _LaneSource,
        ops: list[Operator],
        *,
        stage_executor: concurrent.futures.Executor | None = None,
        saved_state: Mapping[str, Any] | None = None,
    ) -> None:
        self.lane_id = int(lane_id)
        self.source = source
        self.ops = ops
        self.stage_executor = stage_executor

        # Split operators into stateless prefix (eligible for parallel micro-windowing) and stateful suffix.
        first_stateful = len(ops)
        for idx, op in enumerate(ops):
            if not op.is_stateless:
                first_stateful = idx
                break
        self._first_stateful = first_stateful
        self._max_prefix_parallelism = max((op.parallelism for op in ops[:first_stateful]), default=1)

        self._lookahead: deque[PipelineRecord | FlushSentinel | LaneEndSentinel | CursorAdvance] = deque()
        self._ready_payloads: deque[Any] = deque()
        self._committed_source_cursor: dict[str, Any] = source.lane_state(self.lane_id)
        # Records consumed past the committed cursor, and those of them the source has yet to reach after a restore.
        self._consumed_ahead: list[tuple[int, int, int]] = []
        self._to_skip: Counter[tuple[int, int, int]] = Counter()
        self._outputs_yielded: int = 0
        self._source_ended: bool = False
        self._exhausted: bool = False

        if saved_state:
            self.restore_state(saved_state)

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    def snapshot_state(self) -> dict[str, Any]:
        # _committed_source_cursor is a freshly constructed dict per step (not mutated in-place),
        # and ready_payloads is almost always empty on steady-state pull_next().
        return {
            "lane_id": self.lane_id,
            "source": self._committed_source_cursor,
            "consumed_ahead": [list(key) for key in self._consumed_ahead],
            "ops": [op.lane_state(self.lane_id) for op in self.ops],
            "ready_payloads": (
                [encode_checkpoint_value(p) for p in self._ready_payloads] if self._ready_payloads else []
            ),
            "outputs_yielded": int(self._outputs_yielded),
            "source_ended": bool(self._source_ended),
            "exhausted": bool(self._exhausted),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        src_st = state.get("source")
        if isinstance(src_st, Mapping):
            self.source.restore_lane_state(self.lane_id, src_st)
            self._committed_source_cursor = deepcopy(dict(src_st))
        self._consumed_ahead = [(int(s), int(c), int(i)) for s, c, i in state.get("consumed_ahead", [])]
        self._to_skip = Counter(self._consumed_ahead)
        saved_ops = state.get("ops", [])
        for op, op_st in zip(self.ops, saved_ops):
            if isinstance(op_st, Mapping):
                op.restore_lane_state(self.lane_id, op_st)
        self._ready_payloads = deque(decode_checkpoint_value(p) for p in state.get("ready_payloads", []))
        self._outputs_yielded = int(state.get("outputs_yielded", 0))
        self._source_ended = bool(state.get("source_ended", False))
        self._exhausted = bool(state.get("exhausted", False))
        self._lookahead.clear()

    def _refill_lookahead(self) -> None:
        """Pull one event (or one parallel micro-window) through the stateless prefix."""
        if self._source_ended:
            return

        prefix_ops = self.ops[: self._first_stateful]
        suffix_ops = self.ops[self._first_stateful :]
        use_parallel = self._max_prefix_parallelism > 1 and self.stage_executor is not None
        has_batch_op = any(
            isinstance(op, TokenizeOp) or (isinstance(op, MapOp) and op.batch_input) for op in prefix_ops
        ) or any(isinstance(op, PackOp) and op._rust_packer is not None for op in suffix_ops)
        if use_parallel:
            window_size = max(self._max_prefix_parallelism * 4, 32 if has_batch_op else 8)
        elif has_batch_op:
            window_size = 64
        else:
            window_size = 1

        records: list[PipelineRecord] = []
        trailing_sentinel: FlushSentinel | LaneEndSentinel | None = None
        last_pulled_cursor: dict[str, Any] | None = None
        skipped = False

        for _ in range(window_size):
            ev = self.source.next_event_for_lane(self.lane_id)
            if isinstance(ev, PipelineRecord):
                last_pulled_cursor = ev.source_cursor_after
                if self._to_skip and self._to_skip[_record_key(ev)] > 0:
                    self._to_skip[_record_key(ev)] -= 1
                    skipped = True
                else:
                    records.append(ev)
            else:
                trailing_sentinel = ev
                break

        # Run stateless prefix over the pulled records
        current: list[PipelineRecord] = records
        reordered_unordered = False
        for op in prefix_ops:
            if not current:
                break
            if (
                use_parallel
                and self.stage_executor is not None
                and isinstance(op, (MapOp, TokenizeOp))
                and op.parallelism > 1
            ):
                current = _run_stateless_op_parallel(op, current, self.stage_executor)
                if not op.ordered and len(current) > 1:
                    reordered_unordered = True
            elif (isinstance(op, TokenizeOp) or (isinstance(op, MapOp) and op.batch_input)) and len(current) > 1:
                mapped = op.apply_batch_payloads([r.payload for r in current])
                current = [rec.replace_payload(p) for rec, p in zip(current, mapped)]
            else:
                nxt: list[PipelineRecord] = []
                for rec in current:
                    nxt.extend(op.process(rec))
                current = nxt

        if (reordered_unordered or skipped) and current:
            # An unordered parallel stage can emit a later record before an earlier one; only advance
            # the committed source cursor once the entire unordered micro-window has drained so
            # checkpointing mid-window never skips unyielded earlier records. Until then,
            # _commit_cursor() tracks the records that were already consumed.
            current = [
                PipelineRecord(
                    payload=r.payload,
                    lane_id=r.lane_id,
                    seq_id=r.seq_id,
                    source_id=r.source_id,
                    source_name=r.source_name,
                    chunk_id=r.chunk_id,
                    item_id=r.item_id,
                    component_weights=r.component_weights,
                    source_cursor_after=(last_pulled_cursor if i == len(current) - 1 else None),
                )
                for i, r in enumerate(current)
            ]

        if current:
            self._lookahead.extend(current)
        elif last_pulled_cursor is not None and trailing_sentinel is None:
            # Every record in this window was filtered out or skipped; still advance committed source cursor!
            self._lookahead.append(CursorAdvance(lane_id=self.lane_id, source_cursor_after=last_pulled_cursor))

        if trailing_sentinel is not None:
            self._lookahead.append(trailing_sentinel)

    def _commit_cursor(self, ev: PipelineRecord | FlushSentinel | LaneEndSentinel | CursorAdvance) -> None:
        """Advance the committed source cursor, or note that ``ev`` was consumed ahead of it."""
        if ev.source_cursor_after is not None:
            self._committed_source_cursor = ev.source_cursor_after
            if self._consumed_ahead:
                self._consumed_ahead = list(self._to_skip.elements())
        elif isinstance(ev, PipelineRecord):
            self._consumed_ahead.append(_record_key(ev))

    def _feed_suffix(self, ev: PipelineRecord | FlushSentinel | LaneEndSentinel | CursorAdvance) -> list[Any]:
        """Push one event through the stateful operator suffix and return final payloads."""
        self._commit_cursor(ev)

        if isinstance(ev, CursorAdvance):
            return []

        suffix_ops = self.ops[self._first_stateful :]

        if isinstance(ev, PipelineRecord):
            current: list[PipelineRecord] = [ev]
            for op in suffix_ops:
                nxt: list[PipelineRecord] = []
                for rec in current:
                    nxt.extend(op.process(rec))
                current = nxt
                if not current:
                    break
            return [r.payload for r in current]

        if isinstance(ev, FlushSentinel):
            # Cascade flush down the suffix: each op's flushed outputs pass through downstream ops!
            emitted: list[PipelineRecord] = []
            for idx, op in enumerate(suffix_ops):
                flushed = list(op.on_flush(ev))
                if not flushed:
                    continue
                downstream = flushed
                for down_op in suffix_ops[idx + 1 :]:
                    nxt = []
                    for rec in downstream:
                        nxt.extend(down_op.process(rec))
                    downstream = nxt
                    if not downstream:
                        break
                emitted.extend(downstream)
            return [r.payload for r in emitted]

        # LaneEndSentinel: cascade end-of-lane flushes in exact stage order
        self._source_ended = True
        emitted = []
        for idx, op in enumerate(suffix_ops):
            flushed = list(op.on_lane_end(self.lane_id))
            if not flushed:
                continue
            downstream = flushed
            for down_op in suffix_ops[idx + 1 :]:
                nxt = []
                for rec in downstream:
                    nxt.extend(down_op.process(rec))
                downstream = nxt
                if not downstream:
                    break
            emitted.extend(downstream)
        return [r.payload for r in emitted]

    def _feed_suffix_batch(self, records: list[PipelineRecord]) -> list[Any]:
        """Push a contiguous run of ``PipelineRecord`` events through the stateful suffix,
        exploiting vectorized ``PackOp.process_batch`` when present.
        """
        for rec in records:
            self._commit_cursor(rec)
        suffix_ops = self.ops[self._first_stateful :]
        current: list[PipelineRecord] = records
        for op in suffix_ops:
            if isinstance(op, PackOp) and op._rust_packer is not None and len(current) > 1:
                current = op.process_batch(current)
            else:
                nxt: list[PipelineRecord] = []
                for rec in current:
                    nxt.extend(op.process(rec))
                current = nxt
            if not current:
                break
        return [r.payload for r in current]

    def pull_next(self, *, capture_snapshot: bool = False) -> tuple[bool, Any, dict[str, Any] | None]:
        """Pull the next output payload for this lane.

        Returns ``(has_item, payload, post_yield_state_snapshot)``.
        """
        suffix_has_batch_pack = any(
            isinstance(op, PackOp) and op._rust_packer is not None for op in self.ops[self._first_stateful :]
        )
        while not self._ready_payloads:
            if self._exhausted:
                return False, None, (self.snapshot_state() if capture_snapshot else None)
            if self._source_ended:
                self._exhausted = True
                return False, None, (self.snapshot_state() if capture_snapshot else None)
            if not self._lookahead:
                self._refill_lookahead()
                if not self._lookahead:
                    self._exhausted = True
                    return False, None, (self.snapshot_state() if capture_snapshot else None)
            if suffix_has_batch_pack and isinstance(self._lookahead[0], PipelineRecord):
                batch_recs: list[PipelineRecord] = []
                while self._lookahead and isinstance(self._lookahead[0], PipelineRecord):
                    rec = self._lookahead.popleft()
                    assert isinstance(rec, PipelineRecord)
                    batch_recs.append(rec)
                outputs = (
                    self._feed_suffix_batch(batch_recs) if len(batch_recs) > 1 else self._feed_suffix(batch_recs[0])
                )
            else:
                ev = self._lookahead.popleft()
                outputs = self._feed_suffix(ev)
            if outputs:
                self._ready_payloads.extend(outputs)
            elif self._source_ended and not self._ready_payloads:
                self._exhausted = True
                return False, None, (self.snapshot_state() if capture_snapshot else None)

        payload = self._ready_payloads.popleft()
        self._outputs_yielded += 1
        if self._source_ended and not self._ready_payloads:
            self._exhausted = True
        snap = self.snapshot_state() if capture_snapshot else None
        return True, payload, snap


def _resolve_num_lanes(num_lanes: int, world_size: int | None, align_lanes: bool) -> int:
    n = int(num_lanes)
    if n < 1:
        raise ValueError(f"num_lanes must be >= 1, got {num_lanes}")
    if not align_lanes:
        return n
    eff_ws = int(world_size) if world_size is not None else max(1, int(_DistributedEnv.detect().world_size))
    if eff_ws > 1 and n % eff_ws != 0:
        return ((n + eff_ws - 1) // eff_ws) * eff_ws
    return n


class Pipeline:
    """Composable, elastically deterministic data pipeline for Pretraining and RL.

    Built around fixed logical lanes (``num_lanes``): per-lane output streams are
    invariant to ``world_size``, ``num_workers``, ``runner``, and per-stage
    ``parallelism``. Checkpoints are strictly ``O(num_lanes)`` and merge cleanly
    across arbitrary GPU / worker topology changes.
    """

    def __init__(
        self,
        source: _LaneSource,
        *,
        ops: Sequence[Operator] = (),
        num_workers: int = 1,
        runner: RunnerMode = "inline",
        world_size: int | None = None,
        rank: int | None = None,
        lane_policy: LaneAssignmentPolicy = "contiguous",
        prefetch_factor: int = 2,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        resolved_runner = _resolve_runner_mode(runner, int(num_workers))
        if world_size is None or rank is None:
            dist_env = _DistributedEnv.detect()
            eff_world_size = max(1, int(dist_env.world_size if world_size is None else world_size))
            eff_rank = int(dist_env.global_rank if rank is None else rank)
        else:
            eff_world_size = int(world_size)
            eff_rank = int(rank)
        if eff_world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {eff_world_size}")
        if eff_rank < 0 or eff_rank >= eff_world_size:
            raise ValueError(f"rank {eff_rank} out of range for world_size={eff_world_size}")

        self._source: _LaneSource = source
        self._ops: list[Operator] = list(ops)
        self._num_workers: int = int(num_workers)
        self._runner: Literal["inline", "thread", "process"] = resolved_runner
        self._world_size: int = eff_world_size
        self._rank: int = eff_rank
        self._lane_policy: LaneAssignmentPolicy = lane_policy
        self._prefetch_factor: int = max(1, int(prefetch_factor))

        # Bind source names onto any name-aware operators (e.g. EnsureMixtureOp)
        for op in self._ops:
            op.bind_source_names(self._source.source_names)

        # Attached PyTorch-style WeightScheduler (weakref to avoid cycles)
        self._weight_scheduler_ref: weakref.ReferenceType[Any] | None = None
        self._pending_weight_scheduler_state: dict[str, Any] | None = None

        # Checkpoint / execution tracking state
        self._pending_checkpoint: dict[str, Any] | None = None
        self._active_lane_states: dict[int, dict[str, Any]] = {}
        self._active_rr_pos: int = 0
        self._active_owned_lanes: list[int] = self.owned_lanes

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    @classmethod
    def from_path(
        cls,
        path: str,
        *,
        shuffle: bool = True,
        seed: int = 42,
        num_lanes: int = 64,
        align_lanes: bool = False,
        item_loader: Any | None = None,
        chunk_assignment: ChunkAssignmentPolicy = "interleaved",
        flush_every_k_chunks: int = 8,
        num_workers: int = 1,
        runner: RunnerMode = "inline",
        world_size: int | None = None,
        rank: int | None = None,
        lane_policy: LaneAssignmentPolicy = "contiguous",
        prefetch_factor: int = 2,
        **dataset_kwargs: Any,
    ) -> Pipeline:
        """Create a Pipeline streaming directly from a LitData dataset directory or remote path."""
        eff_lanes = _resolve_num_lanes(num_lanes, world_size, align_lanes)
        source = DatasetLaneSource(
            path,
            name="default",
            num_lanes=eff_lanes,
            seed=seed,
            shuffle=shuffle,
            chunk_assignment=chunk_assignment,
            flush_every_k_chunks=flush_every_k_chunks,
            item_loader=item_loader,
            dataset_kwargs=dataset_kwargs,
        )
        return cls(
            source,
            num_workers=num_workers,
            runner=runner,
            world_size=world_size,
            rank=rank,
            lane_policy=lane_policy,
            prefetch_factor=prefetch_factor,
        )

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        *,
        name: str = "default",
        shuffle: bool = True,
        seed: int = 42,
        num_lanes: int = 64,
        align_lanes: bool = False,
        chunk_assignment: ChunkAssignmentPolicy = "interleaved",
        flush_every_k_chunks: int = 8,
        virtual_chunk_size: int | None = None,
        item_loader: Any | None = None,
        dataset_kwargs: Mapping[str, Any] | None = None,
        num_workers: int = 1,
        runner: RunnerMode = "inline",
        world_size: int | None = None,
        rank: int | None = None,
        lane_policy: LaneAssignmentPolicy = "contiguous",
        prefetch_factor: int = 2,
    ) -> Pipeline:
        """Create a Pipeline from a ``StreamingDataset``, LDV2 handle/view, indexable sequence, or iterable."""
        eff_lanes = _resolve_num_lanes(num_lanes, world_size, align_lanes)
        source = DatasetLaneSource(
            dataset,
            name=name,
            num_lanes=eff_lanes,
            seed=seed,
            shuffle=shuffle,
            chunk_assignment=chunk_assignment,
            flush_every_k_chunks=flush_every_k_chunks,
            virtual_chunk_size=virtual_chunk_size,
            item_loader=item_loader,
            dataset_kwargs=dataset_kwargs,
        )
        return cls(
            source,
            num_workers=num_workers,
            runner=runner,
            world_size=world_size,
            rank=rank,
            lane_policy=lane_policy,
            prefetch_factor=prefetch_factor,
        )

    @classmethod
    def from_mixture(
        cls,
        sources: Sequence[Any] | Mapping[str, Any],
        *,
        weights: (
            Sequence[float]
            | Mapping[str, float]
            | WeightSchedule
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
            | DynamicMixtureController
            | None
        ) = None,
        schedule: WeightSchedule | None = None,
        controller: DynamicMixtureController | None = None,
        weight_mode: WeightMode = "samples",
        tokens_per_byte: Sequence[float] | float | None = None,
        tokens_per_sample: Sequence[float] | None = None,
        tokenizer: Any | None = None,
        calibration_samples: int = 256,
        exhaustion_policy: ExhaustionPolicy | Sequence[ExhaustionPolicy] | Mapping[str, ExhaustionPolicy] = "stop",
        max_repeats: int | Sequence[int | None] | Mapping[str, int | None] | None = None,
        num_lanes: int = 64,
        align_lanes: bool = False,
        seed: int = 42,
        shuffle: bool = True,
        chunk_assignment: ChunkAssignmentPolicy = "interleaved",
        flush_every_k_chunks: int = 8,
        item_loader: Any | None = None,
        dataset_kwargs: Mapping[str, Any] | None = None,
        num_workers: int = 1,
        runner: RunnerMode = "inline",
        world_size: int | None = None,
        rank: int | None = None,
        lane_policy: LaneAssignmentPolicy = "contiguous",
        prefetch_factor: int = 2,
    ) -> Pipeline:
        """Create a lane-independent multi-source mixture Pipeline with token-aware, scheduled, or live weights.

        Pass ``controller=...`` here (canonical) to bind a live :class:`DynamicMixtureController` at construction.
        """
        eff_lanes = _resolve_num_lanes(num_lanes, world_size, align_lanes)
        mix = MixtureLaneSource(
            sources,
            weights=weights,
            schedule=schedule,
            controller=controller,
            weight_mode=weight_mode,
            tokens_per_byte=tokens_per_byte,
            tokens_per_sample=tokens_per_sample,
            tokenizer=tokenizer,
            calibration_samples=calibration_samples,
            exhaustion_policy=exhaustion_policy,
            max_repeats=max_repeats,
            num_lanes=eff_lanes,
            seed=seed,
            shuffle=shuffle,
            chunk_assignment=chunk_assignment,
            flush_every_k_chunks=flush_every_k_chunks,
            item_loader=item_loader,
            dataset_kwargs=dataset_kwargs,
        )
        return cls(
            mix,
            num_workers=num_workers,
            runner=runner,
            world_size=world_size,
            rank=rank,
            lane_policy=lane_policy,
            prefetch_factor=prefetch_factor,
        )

    # Ergonomic alias
    mix = from_mixture

    # ------------------------------------------------------------------
    # Properties & runtime configuration
    # ------------------------------------------------------------------

    @property
    def num_lanes(self) -> int:
        return self._source.num_lanes

    @property
    def seed(self) -> int:
        return self._source.seed

    @property
    def epoch(self) -> int:
        return self._source.epoch

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def num_workers(self) -> int:
        return self._num_workers

    @property
    def runner(self) -> RunnerMode:
        return self._runner

    @property
    def owned_lanes(self) -> list[int]:
        return _assign_rank_lanes(self.num_lanes, self._world_size, self._rank, self._lane_policy)

    @property
    def source_names(self) -> tuple[str, ...]:
        return self._source.source_names

    @property
    def stage_names(self) -> list[str]:
        return [op.name for op in self._ops]

    def _clone_with(
        self,
        *,
        extra_op: Operator | None = None,
        source: _LaneSource | None = None,
        num_workers: int | None = None,
        runner: RunnerMode | None = None,
        world_size: int | None = None,
        rank: int | None = None,
        lane_policy: LaneAssignmentPolicy | None = None,
        prefetch_factor: int | None = None,
    ) -> Pipeline:
        new_ops = [op.clone_fresh() for op in self._ops]
        if extra_op is not None:
            new_ops.append(extra_op)
        return Pipeline(
            source if source is not None else self._source.clone_fresh(),
            ops=new_ops,
            num_workers=self._num_workers if num_workers is None else num_workers,
            runner=self._runner if runner is None else runner,
            world_size=self._world_size if world_size is None else world_size,
            rank=self._rank if rank is None else rank,
            lane_policy=self._lane_policy if lane_policy is None else lane_policy,
            prefetch_factor=self._prefetch_factor if prefetch_factor is None else prefetch_factor,
        )

    def with_runtime(
        self,
        *,
        num_workers: int | None = None,
        runner: RunnerMode | None = None,
        backend: RunnerMode | None = None,
        world_size: int | None = None,
        rank: int | None = None,
        lane_policy: LaneAssignmentPolicy | None = None,
        prefetch_factor: int | None = None,
    ) -> Pipeline:
        """Return a Pipeline configured with execution settings (never alters per-lane data output!)."""
        if runner is not None and backend is not None:
            raise ValueError("Pass either runner= or backend=, not both.")
        eff_runner = backend if backend is not None else runner
        return self._clone_with(
            num_workers=num_workers,
            runner=eff_runner,
            world_size=world_size,
            rank=rank,
            lane_policy=lane_policy,
            prefetch_factor=prefetch_factor,
        )

    # Alias for ergonomics
    configure = with_runtime

    # ------------------------------------------------------------------
    # Composable chainable operators
    # ------------------------------------------------------------------

    def map(
        self,
        fn: Callable[[Any], Any],
        *,
        parallelism: int = 1,
        ordered: bool = True,
        batch_input: bool = False,
        name: str | None = None,
    ) -> Pipeline:
        """Apply a stateless transform with optional thread/process parallelism and ordered reordering."""
        return self._clone_with(
            extra_op=MapOp(fn, parallelism=parallelism, ordered=ordered, batch_input=batch_input, name=name)
        )

    def filter(self, predicate: Callable[[Any], bool], *, name: str | None = None) -> Pipeline:
        """Keep only records satisfying ``predicate(payload)`` while tracking per-lane lineage."""
        return self._clone_with(extra_op=FilterOp(predicate, name=name))

    def tokenize(
        self,
        tokenizer: Any,
        *,
        field: str = "text",
        output_field: str = "input_ids",
        max_length: int | None = None,
        add_eos: bool = True,
        eos_token_id: int | None = None,
        parallelism: int = 1,
        preserve_fields: bool = False,
        dtype: Any = np.int64,
    ) -> Pipeline:
        """Tokenize text payloads using tiktoken, fastokens, tuetoken, tiktoken-fast, HuggingFace, or any callable."""
        return self._clone_with(
            extra_op=TokenizeOp(
                tokenizer,
                field=field,
                output_field=output_field,
                max_length=max_length,
                add_eos=add_eos,
                eos_token_id=eos_token_id,
                parallelism=parallelism,
                preserve_fields=preserve_fields,
                dtype=dtype,
            )
        )

    def pack(
        self,
        seq_len: int,
        *,
        strategy: PackingStrategy = "wrap",
        flat: bool = True,
        pad_token_id: int = 0,
        flush_every_k_chunks: int = 8,
        field: str = "input_ids",
        num_bins: int = 16,
        drop_remainder: bool = False,
        truncate_long: bool = False,
        homogeneity: PackingHomogeneity = "none",
    ) -> Pipeline:
        """Online n->m sequence/bin packing with FlashAttention ``cu_seqlens`` & periodic bounded flushes."""
        src = self._source.clone_fresh()
        src.set_flush_every_k_chunks(flush_every_k_chunks)
        return self._clone_with(
            source=src,
            extra_op=PackOp(
                seq_len,
                strategy=strategy,
                flat=flat,
                pad_token_id=pad_token_id,
                flush_every_k_chunks=flush_every_k_chunks,
                field=field,
                num_bins=num_bins,
                drop_remainder=drop_remainder,
                truncate_long=truncate_long,
                homogeneity=homogeneity,
            ),
        )

    def shuffle(
        self,
        buffer_size: int = 1024,
        *,
        seed: int = 42,
        flush_on_sentinel: bool = False,
    ) -> Pipeline:
        """Deterministic lane-aware streaming reservoir shuffle."""
        return self._clone_with(
            extra_op=ShuffleOp(buffer_size=buffer_size, seed=seed, flush_on_sentinel=flush_on_sentinel)
        )

    def ensure_mixture(
        self,
        target_weights: Sequence[float] | Mapping[str | int, float],
        *,
        max_buffer_size: int = 4096,
        weight_by: Literal["auto", "samples", "tokens"] | str | Callable[[Any], float] = "auto",
    ) -> Pipeline:
        """Online SWRR mixture-ratio correction buffer after filtering or packing."""
        op = EnsureMixtureOp(target_weights, max_buffer_size=max_buffer_size, weight_by=weight_by)
        op.bind_source_names(self._source.source_names)
        return self._clone_with(extra_op=op)

    def batch(
        self,
        batch_size: int,
        *,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
    ) -> Pipeline:
        """Collate records per lane into stacked NumPy/PyTorch/PyTree batches."""
        return self._clone_with(extra_op=BatchOp(batch_size=batch_size, drop_last=drop_last, collate_fn=collate_fn))

    # ------------------------------------------------------------------
    # RL & Post-Training first-class operators
    # ------------------------------------------------------------------

    def group_repeat(
        self,
        group_size: int,
        *,
        id_field: str = "prompt_id",
        group_id_field: str = "group_id",
        group_idx_field: str = "group_idx",
    ) -> Pipeline:
        """GRPO / RLOO group rollout expansion: emit each prompt ``group_size`` times deterministically."""
        return self._clone_with(
            extra_op=GroupRepeatOp(
                group_size,
                id_field=id_field,
                group_id_field=group_id_field,
                group_idx_field=group_idx_field,
            )
        )

    def dynamic_mixture(self, controller: DynamicMixtureController) -> Pipeline:
        """Attach a thread-safe :class:`DynamicMixtureController` for live mid-epoch RL curriculum steering.

        Prefer passing ``controller=...`` directly to :meth:`Pipeline.from_mixture` when constructing
        the pipeline; calling ``dynamic_mixture()`` when a different controller is already attached
        emits a :class:`UserWarning`.
        """
        if not isinstance(self._source, MixtureLaneSource):
            raise TypeError("dynamic_mixture() requires a Pipeline created via Pipeline.from_mixture(...)")
        if self._source.has_explicit_controller:
            if controller is self._source.controller:
                return self._clone_with()
            warnings.warn(
                "Pipeline already has a DynamicMixtureController attached (via from_mixture(..., controller=...) "
                "or a prior dynamic_mixture(...) call); replacing it with a different controller. "
                "Prefer passing controller=... once to Pipeline.from_mixture(...).",
                UserWarning,
                stacklevel=2,
            )
        src = self._source.clone_fresh()
        src.set_controller(controller)
        return self._clone_with(source=src)

    def set_weights(self, new_weights: Sequence[float] | Mapping[str | int, float]) -> list[float]:
        """Thread-safely steer mixture weights live mid-epoch without restarting workers."""
        if not isinstance(self._source, MixtureLaneSource):
            raise TypeError("set_weights() requires a Pipeline created via Pipeline.from_mixture(...)")
        return self._source.set_weights(new_weights)

    def get_weights(self) -> list[float]:
        """Return current mixture weights (requires a mixture Pipeline)."""
        if not isinstance(self._source, MixtureLaneSource):
            raise TypeError("get_weights() requires a Pipeline created via Pipeline.from_mixture(...)")
        return self._source.get_weights()

    def _attach_weight_scheduler(self, scheduler: Any) -> None:
        self._weight_scheduler_ref = weakref.ref(scheduler)

    def _get_weight_scheduler(self) -> Any | None:
        ref = getattr(self, "_weight_scheduler_ref", None)
        return ref() if ref is not None else None

    def _consume_pending_weight_scheduler_state(self) -> dict[str, Any] | None:
        pending = getattr(self, "_pending_weight_scheduler_state", None)
        self._pending_weight_scheduler_state = None
        return pending

    def _apply_restored_weight_scheduler_state(self, ws_state: Mapping[str, Any] | None) -> None:
        if not isinstance(ws_state, Mapping) or not ws_state:
            return
        ws = self._get_weight_scheduler()
        if ws is not None:
            ws.load_state_dict(ws_state)
            self._pending_weight_scheduler_state = None
        else:
            self._pending_weight_scheduler_state = deepcopy(dict(ws_state))
            if isinstance(self._source, MixtureLaneSource) and "last_weights" in ws_state:
                self._source.set_weights(ws_state["last_weights"])

    def mix_replay(
        self,
        replay_buffer: ReplayBuffer,
        *,
        replay_ratio: float = 0.2,
        seed: int = 42,
        consume: bool = False,
        tag_field: str | None = None,
        group_idx_field: str | None = "group_idx",
        group_size: int | None = None,
        group_id_field: str = "group_id",
        group_size_field: str = "group_size",
        id_field: str = "prompt_id",
    ) -> Pipeline:
        """Interleave trajectories from a live thread-safe :class:`ReplayBuffer` with offline data."""
        return self._clone_with(
            extra_op=MixReplayOp(
                replay_buffer,
                replay_ratio=replay_ratio,
                seed=seed,
                consume=consume,
                tag_field=tag_field,
                group_idx_field=group_idx_field,
                group_size=group_size,
                group_id_field=group_id_field,
                group_size_field=group_size_field,
                id_field=id_field,
            )
        )

    def batch_groups(
        self,
        num_groups: int,
        *,
        group_size: int | None = None,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        group_id_field: str = "group_id",
        group_idx_field: str = "group_idx",
        group_size_field: str = "group_size",
    ) -> Pipeline:
        """Batch complete GRPO/RLOO prompt groups without ever splitting a group across batch boundaries."""
        return self._clone_with(
            extra_op=BatchGroupsOp(
                num_groups,
                group_size=group_size,
                drop_last=drop_last,
                collate_fn=collate_fn,
                group_id_field=group_id_field,
                group_idx_field=group_idx_field,
                group_size_field=group_size_field,
            )
        )

    def _build_mux_should_advance(self) -> Callable[[Any], bool] | None:
        """Return a lane-advance predicate that keeps unbatched ``group_repeat`` groups atomic across lanes."""
        last_group_op: GroupRepeatOp | None = None
        for op in self._ops:
            if isinstance(op, GroupRepeatOp):
                last_group_op = op
            elif isinstance(op, (BatchOp, BatchGroupsOp, PackOp)):
                last_group_op = None
        if last_group_op is None or last_group_op.group_size <= 1:
            return None
        idx_field = last_group_op.group_idx_field
        size_field = last_group_op.group_size_field
        default_size = last_group_op.group_size

        def _should_advance(entry: Any) -> bool:
            payload = entry[0] if isinstance(entry, tuple) and entry else entry
            if not isinstance(payload, Mapping) or idx_field not in payload:
                return True
            try:
                g_idx = int(payload[idx_field])
                g_size = int(payload.get(size_field, default_size))
            except (TypeError, ValueError):
                return True
            return g_idx + 1 >= g_size

        return _should_advance

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def explain(self) -> str:
        """Return a crisp summary of stages, lane topology, parallelism, runner mode, and memory footprint."""
        owned = self.owned_lanes
        n_owned = len(owned)
        src_mem = self._source.estimated_memory_bytes(n_owned)
        total_mem = src_mem

        lines = [
            "LitData Pipeline Plan",
            "=" * 60,
            f"  Topology   : world_size={self._world_size}, rank={self._rank}, "
            f"num_lanes={self.num_lanes}, owned_lanes={n_owned} ({owned[:8]}{'...' if n_owned > 8 else ''})",
            f"  Execution  : runner={self._runner!r}, num_workers={self._num_workers}, "
            f"prefetch_factor={self._prefetch_factor}, seed={self.seed}, epoch={self.epoch}",
            f"  Source     : {self._source.describe()}  [est. {_format_bytes(src_mem)}]",
        ]
        if self._world_size > 1 and self.num_lanes % self._world_size != 0:
            min_lanes = self.num_lanes // self._world_size
            max_lanes = min_lanes + 1
            extra_ranks = self.num_lanes % self._world_size
            lines.append(
                f"  Warning    : num_lanes={self.num_lanes} is not divisible by world_size={self._world_size} "
                f"({extra_ranks} rank(s) own {max_lanes} lanes, remaining own {min_lanes}). "
                "Uneven lane counts can cause DDP collective desync at epoch end; "
                "pass align_lanes=True or choose num_lanes divisible by world_size."
            )
        lines.append("  Stages     :")
        if not self._ops:
            lines.append("    (passthrough - no operators)")
        else:
            for idx, op in enumerate(self._ops):
                kind = "stateless" if op.is_stateless else "stateful"
                mem = op.estimated_memory_bytes(n_owned)
                total_mem += mem
                lines.append(f"    [{idx}] {op.describe()}  <{kind}, p={op.parallelism}, est. {_format_bytes(mem)}>")
        lines.append("-" * 60)
        lines.append(f"  Estimated memory footprint (this rank): {_format_bytes(total_mem)}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Epoch & Elastic Checkpointing
    # ------------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """Advance the pipeline to ``epoch``, clearing prior epoch lane cursors."""
        self._source.set_epoch(epoch)
        self._pending_checkpoint = None
        self._active_lane_states.clear()
        self._active_rr_pos = 0

    def _topology_key(self, owned: Sequence[int]) -> str:
        lanes_str = ",".join(str(lid) for lid in owned)
        return f"l[{lanes_str}]"

    def _get_replay_ops(self) -> list[tuple[int, MixReplayOp]]:
        return [(idx, op) for idx, op in enumerate(self._ops) if isinstance(op, MixReplayOp)]

    def state_dict(self) -> dict[str, Any]:
        """Return a compact O(len(owned_lanes)) elastic checkpoint matching the last yielded output."""
        owned = self._active_owned_lanes
        pending_lanes = (
            self._pending_checkpoint.get("lanes", {})
            if self._pending_checkpoint is not None and not self._active_lane_states
            else {}
        )
        lanes_out: dict[str, dict[str, Any]] = {}
        for lid in owned:
            st = self._active_lane_states.get(lid)
            if st is None and pending_lanes:
                st = pending_lanes.get(str(lid)) or pending_lanes.get(lid)
            if st is not None:
                lanes_out[str(lid)] = deepcopy(st)
            else:
                lanes_out[str(lid)] = {
                    "lane_id": lid,
                    "source": self._source.initial_lane_state(lid),
                    "ops": [op.clone_fresh().lane_state(lid) for op in self._ops],
                    "ready_payloads": [],
                    "outputs_yielded": 0,
                    "source_ended": False,
                    "exhausted": False,
                }
        ctrl_state = self._source.controller.state_dict() if isinstance(self._source, MixtureLaneSource) else None
        ws = self._get_weight_scheduler()
        replay_ops = self._get_replay_ops()
        replay_state = encode_checkpoint_value(replay_ops[0][1].replay_buffer.state_dict()) if replay_ops else None
        if self._pending_checkpoint is not None and not self._active_lane_states:
            rr_by_key = deepcopy(dict(self._pending_checkpoint.get("rr_by_key", {})))
            if self._topology_key(owned) not in rr_by_key:
                rr_by_key[self._topology_key(owned)] = int(self._initial_rr_pos(owned, self._pending_checkpoint, {}))
        else:
            rr_by_key = {self._topology_key(owned): int(self._active_rr_pos)}
        out: dict[str, Any] = {
            "format": PIPELINE_CHECKPOINT_FORMAT,
            "num_lanes": self.num_lanes,
            "seed": self.seed,
            "epoch": self.epoch,
            "stage_names": self.stage_names,
            "world_size": self._world_size,
            "rank": self._rank,
            "num_workers": self._num_workers,
            "owned_lanes": list(owned),
            "rr_by_key": rr_by_key,
            "controller": ctrl_state,
            "weight_scheduler": ws.state_dict() if ws is not None else None,
            "replay_buffer": replay_state,
            "lanes": lanes_out,
        }
        if len(replay_ops) > 1:
            out["replay_buffers"] = {
                str(idx): encode_checkpoint_value(op.replay_buffer.state_dict()) for idx, op in replay_ops
            }
        return out

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Load a local or merged elastic checkpoint onto the current rank/worker topology."""
        if not state:
            return
        validate_pipeline_checkpoint(
            state,
            expected_num_lanes=self.num_lanes,
            expected_stage_names=self.stage_names,
        )
        ckpt_epoch = int(state.get("epoch", self.epoch))
        if ckpt_epoch != self.epoch:
            self._source.set_epoch(ckpt_epoch)
        if isinstance(self._source, MixtureLaneSource):
            ctrl_st = state.get("controller")
            if isinstance(ctrl_st, Mapping):
                self._source.controller.load_state_dict(ctrl_st)
            else:
                self._source.controller.mark_live_override(False)
        self._apply_restored_weight_scheduler_state(state.get("weight_scheduler"))
        replay_ops = self._get_replay_ops()
        if replay_ops:
            multi_rb = state.get("replay_buffers")
            if isinstance(multi_rb, Mapping):
                restored_ids: set[int] = set()
                for idx, op in replay_ops:
                    rb_st = multi_rb.get(str(idx))
                    if rb_st is None and idx in multi_rb:
                        rb_st = multi_rb.get(idx)
                    if isinstance(rb_st, Mapping) and id(op.replay_buffer) not in restored_ids:
                        op.replay_buffer.load_state_dict(decode_checkpoint_value(rb_st))
                        restored_ids.add(id(op.replay_buffer))
            else:
                rb_st = state.get("replay_buffer")
                if isinstance(rb_st, Mapping):
                    replay_ops[0][1].replay_buffer.load_state_dict(decode_checkpoint_value(rb_st))
        self._pending_checkpoint = deepcopy(dict(state))
        self._active_lane_states.clear()
        self._active_rr_pos = 0

    @staticmethod
    def merge_state_dicts(states: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Merge checkpoints from arbitrary previous ranks/workers into one canonical O(L) checkpoint."""
        return merge_pipeline_state_dicts(states)

    def sync_state_dicts_distributed(self, *, group: Any = None) -> dict[str, Any]:
        """All-gather ``self.state_dict()`` across ``torch.distributed`` ranks and return one merged checkpoint.

        Returns ``self.state_dict()`` directly when ``torch.distributed`` is unavailable,
        uninitialized, or single-rank.
        """
        local_state = self.state_dict()
        try:
            import torch.distributed as dist

            dist_ready = dist.is_available() and dist.is_initialized()
        except Exception:
            dist = None  # type: ignore[assignment]
            dist_ready = False

        if not dist_ready or dist is None or int(dist.get_world_size(group=group)) <= 1:
            return local_state

        world_size = int(dist.get_world_size(group=group))
        gathered: list[dict[str, Any]] = [{} for _ in range(world_size)]
        dist.all_gather_object(gathered, local_state, group=group)
        return Pipeline.merge_state_dicts(gathered)

    # ------------------------------------------------------------------
    # Iteration & Execution Engine (inline, thread, process runners)
    # ------------------------------------------------------------------

    def _build_stage_executor(self) -> concurrent.futures.Executor | None:
        max_p = max((op.parallelism for op in self._ops if op.is_stateless), default=1)
        if max_p <= 1:
            return None
        if self._runner == "process":
            stateless_parallel_ops = [op for op in self._ops if op.is_stateless and op.parallelism > 1]
            all_picklable = all(
                _can_pickle(op.fn if isinstance(op, MapOp) else op.tokenizer) for op in stateless_parallel_ops
            )
            if all_picklable:
                ctx = multiprocessing.get_context("spawn")
                return concurrent.futures.ProcessPoolExecutor(max_workers=max_p, mp_context=ctx)
        return concurrent.futures.ThreadPoolExecutor(max_workers=max_p)

    def _initial_rr_pos(
        self, owned: Sequence[int], ckpt: Mapping[str, Any] | None, lane_states: Mapping[int, dict[str, Any]]
    ) -> int:
        if not owned or not ckpt:
            return 0
        key = self._topology_key(owned)
        rr_by_key = ckpt.get("rr_by_key", {})
        if key in rr_by_key:
            return int(rr_by_key[key]) % len(owned)
        # Topology changed: pick least-progressed non-exhausted owned lane for balanced resumption.
        active = [i for i, lid in enumerate(owned) if not lane_states.get(lid, {}).get("exhausted", False)]
        if not active:
            return 0
        return min(active, key=lambda i: (int(lane_states.get(owned[i], {}).get("outputs_yielded", 0)), i))

    def __iter__(self) -> Iterator[Any]:
        owned = self.owned_lanes
        self._active_owned_lanes = list(owned)
        ckpt = self._pending_checkpoint
        self._pending_checkpoint = None

        if not owned:
            self._active_lane_states = {}
            self._active_rr_pos = 0
            return

        if self._runner == "thread" and self._num_workers > 1 and len(owned) > 1:
            yield from self._iter_threaded_workers(owned, ckpt)
        else:
            yield from self._iter_inline_or_stage_pool(owned, ckpt)

    def _node_lanes_for_shared_locks(self) -> list[int]:
        """Return all lanes active on this physical node for shared-chunk lock coordination."""
        dist = _DistributedEnv.detect()
        num_nodes = max(1, dist.num_nodes) if self._world_size == dist.world_size else 1
        node_size = max(1, self._world_size // num_nodes)
        first_rank = (self._rank // node_size) * node_size
        lanes: list[int] = []
        for r in range(first_rank, min(self._world_size, first_rank + node_size)):
            lanes.extend(_assign_rank_lanes(self.num_lanes, self._world_size, r, self._lane_policy))
        return lanes or list(self.owned_lanes)

    def _iter_inline_or_stage_pool(
        self,
        owned: Sequence[int],
        ckpt: Mapping[str, Any] | None,
    ) -> Iterator[Any]:
        """Single-consumer execution (with optional ThreadPool/ProcessPool for parallel stateless stages)."""
        stage_executor = self._build_stage_executor()
        executors: dict[int, _LaneExecutor] = {}
        try:
            # Build independent per-lane executors (each owns fresh cloned source & op instances)
            saved_lanes = ckpt.get("lanes", {}) if ckpt else {}
            init_states: dict[int, dict[str, Any]] = {}
            node_lanes = self._node_lanes_for_shared_locks()

            for idx, lid in enumerate(owned):
                lane_src = self._source.clone_fresh(worker_id=idx, num_workers=len(owned))
                lane_ops = [op.clone_fresh() for op in self._ops]
                for op in lane_ops:
                    op.bind_source_names(lane_src.source_names)
                saved = saved_lanes.get(str(lid)) or saved_lanes.get(lid)
                ex = _LaneExecutor(
                    lid,
                    lane_src,
                    lane_ops,
                    stage_executor=stage_executor,
                    saved_state=saved,
                )
                if not ex.exhausted:
                    lane_src.acquire_lane_shared_locks(lid, node_lanes)
                executors[lid] = ex
                init_states[lid] = ex.snapshot_state()

            self._active_lane_states = init_states
            rr_start = self._initial_rr_pos(owned, ckpt, init_states)
            mux = TailLaneMultiplexer(owned, rr_pos=rr_start, should_advance=self._build_mux_should_advance())
            for lid, ex in executors.items():
                if ex.exhausted:
                    mux.mark_done(lid)
            self._active_rr_pos = mux.rr_pos

            while not mux.all_done():
                lid = mux.next_needed_lane()
                if lid is None:
                    break
                ex = executors[lid]
                has_item, payload, snap = ex.pull_next(capture_snapshot=True)
                if has_item:
                    mux.push(lid, (payload, snap))
                    ok, out_lid, entry = mux.try_pop()
                    if ok and out_lid is not None:
                        out_payload, out_snap = entry
                        if out_snap is not None:
                            self._active_lane_states[out_lid] = out_snap
                        self._active_rr_pos = mux.rr_pos
                        yield out_payload
                else:
                    if snap is not None:
                        self._active_lane_states[lid] = snap
                    mux.mark_done(lid)
                    self._active_rr_pos = mux.rr_pos
        finally:
            for ex in executors.values():
                with contextlib.suppress(Exception):
                    ex.source.close()
            if stage_executor is not None:
                stage_executor.shutdown(wait=True)

    def _iter_threaded_workers(
        self,
        owned: Sequence[int],
        ckpt: Mapping[str, Any] | None,
    ) -> Iterator[Any]:
        """Multi-threaded lane-partitioned runner (true multi-core on Python 3.14t) with exact TailLaneMultiplexer!

        Each worker thread owns a disjoint subset of ``owned`` lanes and pushes
        ``(lane_id, payload, committed_lane_snapshot)`` into per-lane bounded queues.
        The consumer multiplexes in strict round-robin order across ``owned`` lanes,
        producing bit-for-bit identical output to ``runner="inline"`` and exact
        zero-drop checkpointing even with prefetching!
        """
        n_workers = min(self._num_workers, len(owned))
        saved_lanes = ckpt.get("lanes", {}) if ckpt else {}
        stage_executor: Any = None
        prebuilt_executors: dict[int, _LaneExecutor] = {}
        threads: list[threading.Thread] = []
        stop_event = threading.Event()
        closed_lanes: set[int] = set()
        closed_lock = threading.Lock()
        try:
            stage_executor = self._build_stage_executor()

            # Pre-clone per-lane sources & ops on the main thread BEFORE spawning workers to
            # avoid concurrent clone_fresh() races and prevent mutating template self._source.
            init_states: dict[int, dict[str, Any]] = {}
            node_lanes = self._node_lanes_for_shared_locks()
            for idx, lid in enumerate(owned):
                lane_src = self._source.clone_fresh(worker_id=idx, num_workers=len(owned))
                lane_ops = [op.clone_fresh() for op in self._ops]
                for op in lane_ops:
                    op.bind_source_names(lane_src.source_names)
                saved = saved_lanes.get(str(lid)) or saved_lanes.get(lid)
                ex = _LaneExecutor(
                    lid,
                    lane_src,
                    lane_ops,
                    stage_executor=stage_executor,
                    saved_state=saved,
                )
                if not ex.exhausted:
                    lane_src.acquire_lane_shared_locks(lid, node_lanes)
                prebuilt_executors[lid] = ex
                init_states[lid] = ex.snapshot_state()
            self._active_lane_states = init_states
            rr_start = self._initial_rr_pos(owned, ckpt, init_states)
            mux = TailLaneMultiplexer(owned, rr_pos=rr_start, should_advance=self._build_mux_should_advance())
            for lid, ex in prebuilt_executors.items():
                if ex.exhausted:
                    mux.mark_done(lid)
            self._active_rr_pos = mux.rr_pos

            # Per-lane bounded queues ensure memory stays O(owned_lanes * prefetch_factor) with clean backpressure.
            lane_queues: dict[int, queue.Queue[tuple[str, Any, dict[str, Any] | None]]] = {
                lid: queue.Queue(maxsize=self._prefetch_factor) for lid in owned
            }
            errors: list[BaseException] = []
            error_lock = threading.Lock()

            def _put_with_stop(
                q: queue.Queue[tuple[str, Any, dict[str, Any] | None]],
                item: tuple[str, Any, dict[str, Any] | None],
            ) -> bool:
                while not stop_event.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _worker_fn(worker_lanes: list[int]) -> None:
                executors: dict[int, _LaneExecutor] = {lid: prebuilt_executors[lid] for lid in worker_lanes}
                try:
                    active = [lid for lid in worker_lanes if not executors[lid].exhausted]
                    while active and not stop_event.is_set():
                        next_active: list[int] = []
                        progressed = False
                        for lid in active:
                            if stop_event.is_set():
                                return
                            if lane_queues[lid].full():
                                next_active.append(lid)
                                continue
                            ex = executors[lid]
                            has_item, payload, snap = ex.pull_next(capture_snapshot=True)
                            progressed = True
                            if has_item:
                                if not _put_with_stop(lane_queues[lid], ("item", payload, snap)):
                                    return
                                next_active.append(lid)
                            else:
                                if not _put_with_stop(lane_queues[lid], ("end", None, snap)):
                                    return
                        active = next_active
                        if active and not progressed:
                            stop_event.wait(0.002)
                except BaseException as exc:
                    with error_lock:
                        errors.append(exc)
                    stop_event.set()
                finally:
                    for lid, ex in executors.items():
                        with contextlib.suppress(Exception):
                            ex.source.close()
                        with closed_lock:
                            closed_lanes.add(lid)

            for w_idx in range(n_workers):
                w_lanes = _balanced_slice(owned, n_workers, w_idx)
                if not w_lanes:
                    continue
                t = threading.Thread(target=_worker_fn, args=(w_lanes,), name=f"litdata-pipe-w{w_idx}", daemon=True)
                t.start()
                threads.append(t)

            while not mux.all_done():
                lid = mux.next_needed_lane()
                if lid is None:
                    break
                q = lane_queues[lid]
                while True:
                    if errors:
                        raise errors[0]
                    try:
                        kind, payload, snap = q.get(timeout=0.05)
                        break
                    except queue.Empty:
                        if errors:
                            raise errors[0]
                        continue

                if kind == "item":
                    mux.push(lid, (payload, snap))
                    ok, out_lid, entry = mux.try_pop()
                    if ok and out_lid is not None:
                        out_payload, out_snap = entry
                        if out_snap is not None:
                            self._active_lane_states[out_lid] = out_snap
                        self._active_rr_pos = mux.rr_pos
                        yield out_payload
                else:
                    if snap is not None:
                        self._active_lane_states[lid] = snap
                    mux.mark_done(lid)
                    self._active_rr_pos = mux.rr_pos
        finally:
            stop_event.set()
            alive_after_join = False
            if not sys.is_finalizing():
                for t in threads:
                    with contextlib.suppress(Exception):
                        t.join(timeout=5.0)
                    if t.is_alive():
                        alive_after_join = True
            if not alive_after_join:
                for lid, ex in prebuilt_executors.items():
                    with closed_lock:
                        already_closed = lid in closed_lanes
                    if not already_closed:
                        with contextlib.suppress(Exception):
                            ex.source.close()
            if stage_executor is not None:
                stage_executor.shutdown(wait=True)
