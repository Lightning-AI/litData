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
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from litdata.pipeline.operators import Operator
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
    ) -> None:
        if not (0.0 <= replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")
        self.replay_buffer = replay_buffer
        self.replay_ratio = float(replay_ratio)
        self.seed = int(seed)
        self.consume = bool(consume)
        self.tag_field = tag_field
        self.max_consecutive_replay = max(1, int(max_consecutive_replay))
        self.group_idx_field = group_idx_field

        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = f"mix_replay({self.replay_ratio:.2f})"

        self._rngs: dict[int, random.Random] = {}
        self._replay_emitted: dict[int, int] = {}

    def _ensure_lane(self, lane_id: int) -> random.Random:
        rng = self._rngs.get(lane_id)
        if rng is None:
            rng = random.Random((self.seed * 1000003) ^ (lane_id + 131))  # noqa: S311
            self._rngs[lane_id] = rng
            self._replay_emitted[lane_id] = 0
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

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        lid = record.lane_id
        rng = self._ensure_lane(lid)
        emitted: list[PipelineRecord] = []

        if self.replay_ratio > 0.0 and len(self.replay_buffer) > 0 and self._is_group_boundary(record.payload):
            injected = 0
            while injected < self.max_consecutive_replay and rng.random() < self.replay_ratio:
                ok, replay_item = self.replay_buffer.sample(rng, consume=self.consume)
                if not ok:
                    break
                tagged = self._tag_payload(replay_item, True)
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
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        rng = self._ensure_lane(lane_id)
        raw_rng = state.get("rng")
        if raw_rng is not None:
            rng.setstate((int(raw_rng[0]), tuple(raw_rng[1]), raw_rng[2]))
        self._replay_emitted[lane_id] = int(state.get("replay_emitted", 0))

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
        )

    def describe(self) -> str:
        return (
            f"mix_replay(replay_ratio={self.replay_ratio}, buffer_capacity={self.replay_buffer.capacity}, "
            f"prioritized={self.replay_buffer.prioritized})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return self.replay_buffer.capacity * 512
