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

"""First-class RL and post-training primitives (GRPO group repeat, online replay buffer)."""

from __future__ import annotations

import math
import random
import threading
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from litdata.pipeline.operators import Operator, default_collate
from litdata.pipeline.types import PipelineRecord


class ReplayBuffer:
    """Thread-safe bounded online replay buffer for RL rollouts & trajectories.

    Safe to push from live actor/rollout threads while training workers stream concurrently
    (including under Python 3.14t free-threading). Supports uniform and prioritized sampling
    as well as checkpoint serialization.
    """

    def __init__(self, capacity: int = 16384, *, prioritized: bool = False) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = int(capacity)
        self._prioritized = bool(prioritized)
        self._lock = threading.RLock()
        self._items: deque[tuple[Any, float]] = deque(maxlen=self._capacity)
        self._total_pushed: int = 0

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            state = self.__dict__.copy()
            state.pop("_lock", None)
            return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def prioritized(self) -> bool:
        return self._prioritized

    @property
    def total_pushed(self) -> int:
        with self._lock:
            return self._total_pushed

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def push(self, item: Any, *, priority: float = 1.0) -> None:
        """Append one trajectory/rollout to the replay buffer."""
        p = float(priority)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"priority must be finite and positive, got {priority!r}")
        with self._lock:
            self._items.append((item, p))
            self._total_pushed += 1

    def extend(self, items: Iterable[Any], *, priorities: Sequence[float] | None = None) -> None:
        """Append multiple trajectories/rollouts atomically."""
        item_list = list(items)
        if priorities is not None and len(priorities) != len(item_list):
            raise ValueError(f"priorities length ({len(priorities)}) must match items ({len(item_list)})")
        validated: list[tuple[Any, float]] = []
        if priorities is None:
            validated = [(it, 1.0) for it in item_list]
        else:
            for it, p in zip(item_list, priorities):
                pf = float(p)
                if not math.isfinite(pf) or pf <= 0.0:
                    raise ValueError(f"priority must be finite and positive, got {p!r}")
                validated.append((it, pf))
        with self._lock:
            self._items.extend(validated)
            self._total_pushed += len(validated)

    def sync_distributed(
        self,
        items: Iterable[Any] = (),
        *,
        priorities: Sequence[float] | None = None,
        group: Any = None,
    ) -> int:
        """All-gather ``items`` across ``torch.distributed`` ranks and append identically on every rank.

        Falls back to a local :meth:`extend` when ``torch.distributed`` is unavailable,
        uninitialized, or single-rank. Returns the total number of items appended on this rank.
        """
        item_list = list(items)
        if priorities is not None and len(priorities) != len(item_list):
            raise ValueError(f"priorities length ({len(priorities)}) must match items ({len(item_list)})")
        validated: list[tuple[Any, float]] = []
        if priorities is None:
            validated = [(it, 1.0) for it in item_list]
        else:
            for it, p in zip(item_list, priorities):
                pf = float(p)
                if not math.isfinite(pf) or pf <= 0.0:
                    raise ValueError(f"priority must be finite and positive, got {p!r}")
                validated.append((it, pf))

        try:
            import torch.distributed as dist

            dist_ready = dist.is_available() and dist.is_initialized()
        except Exception:
            dist = None  # type: ignore[assignment]
            dist_ready = False

        if not dist_ready or dist is None:
            if validated:
                with self._lock:
                    self._items.extend(validated)
                    self._total_pushed += len(validated)
            return len(validated)

        world_size = int(dist.get_world_size(group=group))
        if world_size <= 1:
            if validated:
                with self._lock:
                    self._items.extend(validated)
                    self._total_pushed += len(validated)
            return len(validated)

        gathered: list[list[tuple[Any, float]]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered, validated, group=group)
        merged: list[tuple[Any, float]] = []
        for rank_pairs in gathered:
            for it, p in rank_pairs:
                pf = float(p)
                if not math.isfinite(pf) or pf <= 0.0:
                    raise ValueError(f"priority must be finite and positive, got {p!r}")
                merged.append((it, pf))
        if merged:
            with self._lock:
                self._items.extend(merged)
                self._total_pushed += len(merged)
        return len(merged)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def sample(self, rng: random.Random, *, consume: bool = False) -> tuple[bool, Any]:
        """Sample one item from the buffer using ``rng`` (returns ``(False, None)`` if empty)."""
        with self._lock:
            n = len(self._items)
            if n == 0:
                return False, None
            if not self._prioritized:
                idx = rng.randrange(n)
            else:
                max_p = max(p for _, p in self._items)
                inv_max = 1.0 / max_p if max_p > 0.0 else 1.0
                cum: list[float] = []
                total = 0.0
                for _, p in self._items:
                    total += p * inv_max
                    cum.append(total)
                idx = bisect_right(cum, rng.random() * total, 0, n - 1)
            item, _ = self._items[idx]
            if consume:
                del self._items[idx]
            return True, deepcopy(item)

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "capacity": self._capacity,
                "prioritized": self._prioritized,
                "total_pushed": self._total_pushed,
                "items": [(deepcopy(it), float(p)) for it, p in self._items],
            }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        with self._lock:
            self._items = deque(
                [(deepcopy(it), float(p)) for it, p in state.get("items", [])],
                maxlen=self._capacity,
            )
            self._total_pushed = int(state.get("total_pushed", len(self._items)))


class GroupRepeatOp(Operator):
    """GRPO / RLOO group rollout expansion operator.

    Emits each incoming prompt ``group_size`` times tagged with a deterministic
    ``group_id`` and ``group_idx`` (``0 .. group_size - 1``). Because per-lane prompt
    counters and unyielded group tails are checkpointed per lane, elastic topology
    changes never split or duplicate prompt groups.
    """

    def __init__(
        self,
        group_size: int,
        *,
        id_field: str = "prompt_id",
        group_id_field: str = "group_id",
        group_idx_field: str = "group_idx",
        group_size_field: str = "group_size",
    ) -> None:
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        self.group_size = int(group_size)
        self.id_field = str(id_field)
        self.group_id_field = str(group_id_field)
        self.group_idx_field = str(group_idx_field)
        self.group_size_field = str(group_size_field)

        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = f"group_repeat({self.group_size})"
        self._prompt_counters: dict[int, int] = {}

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        lid = record.lane_id
        prompt_seq = self._prompt_counters.get(lid, 0)
        self._prompt_counters[lid] = prompt_seq + 1

        payload = record.payload
        if isinstance(payload, Mapping) and self.id_field in payload:
            group_id = payload[self.id_field]
        else:
            group_id = f"lane{lid}_prompt{prompt_seq}"

        out: list[PipelineRecord] = []
        for g_idx in range(self.group_size):
            if isinstance(payload, Mapping):
                copy_payload: dict[str, Any] = deepcopy(dict(payload))
                copy_payload[self.group_id_field] = group_id
                copy_payload[self.group_idx_field] = g_idx
                copy_payload[self.group_size_field] = self.group_size
                if self.id_field not in copy_payload:
                    copy_payload[self.id_field] = group_id
            else:
                copy_payload = {
                    "prompt": deepcopy(payload),
                    self.id_field: group_id,
                    self.group_id_field: group_id,
                    self.group_idx_field: g_idx,
                    self.group_size_field: self.group_size,
                }
            out.append(record.replace_payload(copy_payload))
        return out

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        return {"prompt_counter": int(self._prompt_counters.get(lane_id, 0))}

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        self._prompt_counters[lane_id] = int(state.get("prompt_counter", 0))

    def clone_fresh(self) -> GroupRepeatOp:
        return GroupRepeatOp(
            group_size=self.group_size,
            id_field=self.id_field,
            group_id_field=self.group_id_field,
            group_idx_field=self.group_idx_field,
            group_size_field=self.group_size_field,
        )

    def describe(self) -> str:
        return f"group_repeat(group_size={self.group_size}, id_field={self.id_field!r})"

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return max(1, num_owned_lanes) * self.group_size * 512


class MixReplayOp(Operator):
    """Interleaves online trajectories from a thread-safe :class:`ReplayBuffer` with offline data.

    Uses geometric interleaving per offline record so the exact expected fraction of
    emitted items from the replay buffer equals ``replay_ratio`` without dropping a
    single offline record. When the buffer is empty, offline records pass through
    immediately without blocking.
    """

    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        *,
        replay_ratio: float = 0.2,
        seed: int = 42,
        consume: bool = False,
        tag_field: str | None = None,
        max_consecutive_replay: int = 16,
        group_idx_field: str | None = "group_idx",
        group_size: int | None = None,
        group_id_field: str = "group_id",
        group_size_field: str = "group_size",
        id_field: str = "prompt_id",
    ) -> None:
        if not (0.0 <= replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")
        if group_size is not None and int(group_size) < 1:
            raise ValueError(f"group_size must be >= 1 when specified, got {group_size}")
        self.replay_buffer = replay_buffer
        self.replay_ratio = float(replay_ratio)
        self.seed = int(seed)
        self.consume = bool(consume)
        self.tag_field = tag_field
        self.max_consecutive_replay = max(1, int(max_consecutive_replay))
        self.group_idx_field = group_idx_field
        self.group_size = int(group_size) if group_size is not None else None
        self.group_id_field = str(group_id_field)
        self.group_size_field = str(group_size_field)
        self.id_field = str(id_field)

        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = f"mix_replay({self.replay_ratio:.2f})"

        self._rngs: dict[int, random.Random] = {}
        self._replay_emitted: dict[int, int] = {}
        self._replay_group_counters: dict[int, int] = {}

    def _ensure_lane(self, lane_id: int) -> random.Random:
        rng = self._rngs.get(lane_id)
        if rng is None:
            rng = random.Random((self.seed * 1000003) ^ (lane_id + 131))  # noqa: S311
            self._rngs[lane_id] = rng
            self._replay_emitted[lane_id] = 0
            self._replay_group_counters[lane_id] = 0
        return rng

    def _tag_payload(self, payload: Any, is_replay: bool) -> Any:
        if self.tag_field is None:
            return payload
        if isinstance(payload, Mapping):
            out = dict(payload)
            out[self.tag_field] = is_replay
            return out
        return payload

    def _is_group_boundary(self, payload: Any) -> bool:
        if self.group_idx_field is None or not isinstance(payload, Mapping) or self.group_idx_field not in payload:
            return True
        try:
            return int(payload[self.group_idx_field]) == 0
        except (TypeError, ValueError):
            return True

    def _effective_group_size(self, payload: Any) -> int:
        if self.group_size is not None:
            return self.group_size
        if (
            self.group_idx_field is not None
            and isinstance(payload, Mapping)
            and self.group_idx_field in payload
            and self.group_size_field in payload
        ):
            try:
                g = int(payload[self.group_size_field])
                if g >= 1:
                    return g
            except (TypeError, ValueError):
                pass
        return 1

    def _prepare_replay_payloads(
        self,
        replay_item: Any,
        *,
        eff_g: int,
        lid: int,
        ref_payload: Any,
    ) -> list[Any]:
        if eff_g <= 1:
            return [self._tag_payload(replay_item, True)]

        g_seq = self._replay_group_counters.get(lid, 0)
        self._replay_group_counters[lid] = g_seq + 1
        idx_field = self.group_idx_field or "group_idx"

        if isinstance(replay_item, (list, tuple)) and len(replay_item) == eff_g:
            raw_members = list(replay_item)
        else:
            raw_members = [deepcopy(replay_item) for _ in range(eff_g)]

        first_m = raw_members[0]
        if isinstance(first_m, Mapping) and self.group_id_field in first_m and first_m[self.group_id_field] is not None:
            default_gid = first_m[self.group_id_field]
        elif isinstance(first_m, Mapping) and self.id_field in first_m and first_m[self.id_field] is not None:
            default_gid = first_m[self.id_field]
        else:
            default_gid = f"replay_lane{lid}_group{g_seq}"

        ref_has_id = isinstance(ref_payload, Mapping) and self.id_field in ref_payload
        prepared: list[Any] = []
        for g_idx, member in enumerate(raw_members):
            if isinstance(member, Mapping):
                out = dict(member)
                if self.group_id_field not in out or out[self.group_id_field] is None:
                    out[self.group_id_field] = default_gid
                out[idx_field] = g_idx
                out[self.group_size_field] = eff_g
                if ref_has_id and self.id_field not in out:
                    out[self.id_field] = out[self.group_id_field]
                if self.tag_field is not None:
                    out[self.tag_field] = True
                prepared.append(out)
            else:
                out = {
                    "prompt": member,
                    self.group_id_field: default_gid,
                    idx_field: g_idx,
                    self.group_size_field: eff_g,
                }
                if ref_has_id:
                    out[self.id_field] = default_gid
                if self.tag_field is not None:
                    out[self.tag_field] = True
                prepared.append(out)
        return prepared

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        lid = record.lane_id
        rng = self._ensure_lane(lid)
        emitted: list[PipelineRecord] = []

        if self.replay_ratio > 0.0 and len(self.replay_buffer) > 0 and self._is_group_boundary(record.payload):
            eff_g = self._effective_group_size(record.payload)
            injected = 0
            while injected < self.max_consecutive_replay and rng.random() < self.replay_ratio:
                ok, replay_item = self.replay_buffer.sample(rng, consume=self.consume)
                if not ok:
                    break
                for tagged in self._prepare_replay_payloads(
                    replay_item, eff_g=eff_g, lid=lid, ref_payload=record.payload
                ):
                    emitted.append(
                        PipelineRecord(
                            payload=tagged,
                            lane_id=lid,
                            seq_id=record.seq_id,
                            source_id=-1,
                            source_name="replay_buffer",
                            chunk_id=record.chunk_id,
                            item_id=record.item_id,
                            source_cursor_after=record.source_cursor_after,
                        )
                    )
                    self._replay_emitted[lid] = self._replay_emitted.get(lid, 0) + 1
                injected += 1

        offline_payload = self._tag_payload(record.payload, False)
        emitted.append(record.replace_payload(offline_payload))
        return emitted

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        rng = self._ensure_lane(lane_id)
        ver, internal, gauss = rng.getstate()
        return {
            "rng": [int(ver), list(internal), gauss],
            "replay_emitted": int(self._replay_emitted.get(lane_id, 0)),
            "replay_group_counter": int(self._replay_group_counters.get(lane_id, 0)),
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        rng = self._ensure_lane(lane_id)
        raw_rng = state.get("rng")
        if raw_rng is not None:
            rng.setstate((int(raw_rng[0]), tuple(raw_rng[1]), raw_rng[2]))
        self._replay_emitted[lane_id] = int(state.get("replay_emitted", 0))
        self._replay_group_counters[lane_id] = int(state.get("replay_group_counter", 0))

    def clone_fresh(self) -> MixReplayOp:
        # Intentionally share the live ReplayBuffer reference across fresh iterators/workers!
        return MixReplayOp(
            replay_buffer=self.replay_buffer,
            replay_ratio=self.replay_ratio,
            seed=self.seed,
            consume=self.consume,
            tag_field=self.tag_field,
            max_consecutive_replay=self.max_consecutive_replay,
            group_idx_field=self.group_idx_field,
            group_size=self.group_size,
            group_id_field=self.group_id_field,
            group_size_field=self.group_size_field,
            id_field=self.id_field,
        )

    def describe(self) -> str:
        gs = f", group_size={self.group_size}" if self.group_size is not None else ""
        return (
            f"mix_replay(replay_ratio={self.replay_ratio}, buffer_capacity={self.replay_buffer.capacity}, "
            f"prioritized={self.replay_buffer.prioritized}{gs})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return self.replay_buffer.capacity * 512


class BatchGroupsOp(Operator):
    """Group-aware batching operator for GRPO / RLOO pipelines.

    Collects complete prompt groups without ever splitting a group across batch
    boundaries, and collates ``num_groups`` whole groups per output batch.
    """

    def __init__(
        self,
        num_groups: int,
        *,
        group_size: int | None = None,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        group_id_field: str = "group_id",
        group_idx_field: str = "group_idx",
        group_size_field: str = "group_size",
    ) -> None:
        if num_groups < 1:
            raise ValueError(f"num_groups must be >= 1, got {num_groups}")
        if group_size is not None and int(group_size) < 1:
            raise ValueError(f"group_size must be >= 1 when specified, got {group_size}")
        self.num_groups = int(num_groups)
        self.group_size = int(group_size) if group_size is not None else None
        self.drop_last = bool(drop_last)
        self.collate_fn = collate_fn or default_collate
        self.group_id_field = str(group_id_field)
        self.group_idx_field = str(group_idx_field)
        self.group_size_field = str(group_size_field)

        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = f"batch_groups({self.num_groups})"

        self._current_group: dict[int, list[PipelineRecord]] = {}
        self._ready_groups: dict[int, list[list[PipelineRecord]]] = {}

    def _collate_records(self, records: list[PipelineRecord]) -> PipelineRecord:
        payload = self.collate_fn([r.payload for r in records])
        last = records[-1]
        comp_weights: dict[int, float] | None = None
        if any(r.component_weights for r in records):
            agg: dict[int, float] = defaultdict(float)
            for r in records:
                if r.component_weights:
                    for cid, w in r.component_weights.items():
                        agg[cid] += w
                else:
                    agg[r.source_id] += 1.0
            comp_weights = dict(agg)
        return PipelineRecord(
            payload=payload,
            lane_id=last.lane_id,
            seq_id=last.seq_id,
            source_id=last.source_id,
            source_name=last.source_name,
            chunk_id=last.chunk_id,
            item_id=last.item_id,
            component_weights=comp_weights,
            source_cursor_after=last.source_cursor_after,
        )

    def _starts_new_group(self, cur: list[PipelineRecord], incoming: PipelineRecord) -> bool:
        if not cur:
            return False
        payload = incoming.payload
        prev_payload = cur[-1].payload
        if isinstance(payload, Mapping):
            if self.group_idx_field in payload:
                try:
                    if int(payload[self.group_idx_field]) == 0:
                        return True
                except (TypeError, ValueError):
                    pass
            if (
                self.group_id_field in payload
                and isinstance(prev_payload, Mapping)
                and self.group_id_field in prev_payload
                and payload[self.group_id_field] != prev_payload[self.group_id_field]
            ):
                return True
        return self.group_size is not None and len(cur) >= self.group_size

    def _is_group_complete(self, cur: list[PipelineRecord]) -> bool:
        if not cur:
            return False
        payload = cur[-1].payload
        expected_g: int | None = self.group_size
        if expected_g is None and isinstance(payload, Mapping) and self.group_size_field in payload:
            try:
                g = int(payload[self.group_size_field])
                if g >= 1:
                    expected_g = g
            except (TypeError, ValueError):
                expected_g = None
        if expected_g is not None:
            if len(cur) >= expected_g:
                return True
            if isinstance(payload, Mapping) and self.group_idx_field in payload:
                try:
                    if int(payload[self.group_idx_field]) + 1 >= expected_g:
                        return True
                except (TypeError, ValueError):
                    pass
            return False
        # No group metadata and no fixed group_size -> treat standalone items as 1-item groups.
        return not (
            isinstance(payload, Mapping) and (self.group_id_field in payload or self.group_idx_field in payload)
        )

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        lid = record.lane_id
        cur = self._current_group.setdefault(lid, [])
        ready = self._ready_groups.setdefault(lid, [])

        if self._starts_new_group(cur, record):
            ready.append(cur)
            cur = []
            self._current_group[lid] = cur

        cur.append(record)
        if self._is_group_complete(cur):
            ready.append(cur)
            self._current_group[lid] = []

        out: list[PipelineRecord] = []
        while len(ready) >= self.num_groups:
            chosen = ready[: self.num_groups]
            del ready[: self.num_groups]
            flat = [rec for grp in chosen for rec in grp]
            out.append(self._collate_records(flat))
        return out

    def on_lane_end(self, lane_id: int) -> Iterable[PipelineRecord]:
        cur = self._current_group.get(lane_id)
        ready = self._ready_groups.setdefault(lane_id, [])
        if cur:
            if not self.drop_last or self._is_group_complete(cur):
                ready.append(list(cur))
            cur.clear()

        out: list[PipelineRecord] = []
        while len(ready) >= self.num_groups:
            chosen = ready[: self.num_groups]
            del ready[: self.num_groups]
            flat = [rec for grp in chosen for rec in grp]
            out.append(self._collate_records(flat))

        if ready:
            if not self.drop_last:
                flat = [rec for grp in ready for rec in grp]
                out.append(self._collate_records(flat))
            ready.clear()
        return out

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        return {
            "current_group": [rec.to_dict() for rec in self._current_group.get(lane_id, [])],
            "ready_groups": [[rec.to_dict() for rec in grp] for grp in self._ready_groups.get(lane_id, [])],
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        self._current_group[lane_id] = [PipelineRecord.from_dict(rec) for rec in state.get("current_group", [])]
        self._ready_groups[lane_id] = [
            [PipelineRecord.from_dict(rec) for rec in grp] for grp in state.get("ready_groups", [])
        ]

    def clone_fresh(self) -> BatchGroupsOp:
        return BatchGroupsOp(
            num_groups=self.num_groups,
            group_size=self.group_size,
            drop_last=self.drop_last,
            collate_fn=self.collate_fn,
            group_id_field=self.group_id_field,
            group_idx_field=self.group_idx_field,
            group_size_field=self.group_size_field,
        )

    def describe(self) -> str:
        gs = f", group_size={self.group_size}" if self.group_size is not None else ""
        return f"batch_groups(num_groups={self.num_groups}{gs}, drop_last={self.drop_last})"

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        g = self.group_size or 4
        return max(1, num_owned_lanes) * self.num_groups * g * 8192
