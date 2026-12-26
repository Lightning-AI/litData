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

import heapq
import math
import random
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from itertools import chain, islice
from typing import Any

from litdata.pipeline.operators import Operator, default_collate
from litdata.pipeline.types import PipelineRecord, decode_checkpoint_value, encode_checkpoint_value


class _SplitMix64Rng:
    """Compact deterministic counter-based PRNG (2 integers of checkpoint state vs 625-int MT)."""

    __slots__ = ("_counter", "_seed")

    def __init__(self, seed: int, counter: int = 0) -> None:
        self._seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self._counter = int(counter)

    def _next_u64(self) -> int:
        self._counter += 1
        z = (self._seed + self._counter * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def random(self) -> float:
        return (self._next_u64() >> 11) * (1.0 / (1 << 53))

    def randrange(self, stop: int) -> int:
        if stop <= 0:
            raise ValueError(f"empty range for randrange({stop})")
        if stop == 1:
            return 0
        limit = (1 << 64) - ((1 << 64) % stop)
        while True:
            x = self._next_u64()
            if x < limit:
                return x % stop


class _UniformRing:
    """Bounded FIFO with constant-time lookup by logical (oldest-first) index."""

    __slots__ = ("_capacity", "_data", "_head")

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._data: list[tuple[Any, float]] = []
        self._head = 0

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> tuple[Any, float]:
        if self._head:
            index = (self._head + index) % self._capacity
        return self._data[index]

    def __iter__(self) -> Iterator[tuple[Any, float]]:
        if not self._head:
            return iter(self._data)
        return chain(islice(self._data, self._head, None), islice(self._data, self._head))

    def append(self, entry: tuple[Any, float]) -> None:
        if len(self._data) < self._capacity:
            self._data.append(entry)
        else:
            self._data[self._head] = entry
            self._head = (self._head + 1) % self._capacity

    def extend(self, entries: list[tuple[Any, float]]) -> None:
        if len(entries) >= self._capacity:
            self._data = entries[-self._capacity :]
            self._head = 0
            return
        room = self._capacity - len(self._data)
        if len(entries) <= room:
            self._data.extend(entries)
            return
        if room:
            self._data.extend(entries[:room])
            entries = entries[room:]

        # Once full, a batch spans at most two contiguous slices.
        end = self._head + len(entries)
        if end <= self._capacity:
            self._data[self._head : end] = entries
        else:
            first = self._capacity - self._head
            self._data[self._head :] = entries[:first]
            self._data[: end - self._capacity] = entries[first:]
        self._head = end % self._capacity


class ReplayBuffer:
    """Thread-safe bounded online replay buffer for RL rollouts & trajectories.

    Safe to push from live actor/rollout threads while training workers stream concurrently
    (including under Python 3.14t free-threading). Supports O(1) uniform FIFO ring sampling
    for non-consuming workloads (switches to a deque on the first consuming draw until clear or reload),
    O(log N) prioritized SumTree sampling with priority-consistent eviction (ties broken in
    favor of recency), optional key-based deduplication (``key_field``), in-place priority
    updates, and JSON / ``torch.load(..., weights_only=True)``-safe checkpoint serialization.
    """

    def __init__(
        self,
        capacity: int = 16384,
        *,
        prioritized: bool = False,
        key_field: str | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = int(capacity)
        self._prioritized = bool(prioritized)
        self._key_field: str | None = str(key_field) if key_field is not None else None
        self._lock = threading.RLock()
        self._items: _UniformRing | deque[tuple[Any, float]] = _UniformRing(self._capacity)
        self._fifo_keys: set[Any] = set()
        self._total_pushed: int = 0
        self._default_rng: random.Random | None = None
        # Prioritized O(log N) SumTree + lazy min-heap eviction storage (allocated lazily on first push).
        self._tree_size: int = 1 << (self._capacity - 1).bit_length()
        self._tree: list[float] = []
        self._slots: list[Any] = []
        self._priorities: list[float] = []
        self._seqs: list[int] = []
        self._slot_keys: list[tuple[bool, Any]] = []
        self._key_to_slot: dict[Any, int] = {}
        self._free_slots: list[int] = []
        self._min_heap: list[tuple[float, int, int]] = []
        self._next_seq: int = 0
        self._size: int = 0

    def _extract_key(self, item: Any) -> tuple[bool, Any]:
        if self._key_field is None or not isinstance(item, Mapping) or self._key_field not in item:
            return False, None
        key = item[self._key_field]
        try:
            hash(key)
        except TypeError:
            return False, None
        return True, key

    def _ensure_prioritized_storage(self) -> None:
        if not self._tree:
            self._tree = [0.0] * (2 * self._tree_size)
            self._slots = [None] * self._capacity
            self._priorities = [0.0] * self._capacity
            self._seqs = [0] * self._capacity
            self._slot_keys = [(False, None)] * self._capacity
            self._key_to_slot = {}
            self._free_slots = list(range(self._capacity - 1, -1, -1))
            self._min_heap = []

    def _tree_set(self, slot: int, weight: float) -> None:
        tree = self._tree
        i = slot + self._tree_size
        tree[i] = weight
        i >>= 1
        while i >= 1:
            tree[i] = tree[i << 1] + tree[(i << 1) | 1]
            i >>= 1

    def _rebuild_min_heap(self) -> None:
        self._min_heap = [(p, self._seqs[s], s) for s, p in enumerate(self._priorities) if p > 0.0]
        heapq.heapify(self._min_heap)

    def _compact_min_heap_if_needed(self) -> None:
        if len(self._min_heap) > max(64, 4 * self._capacity):
            self._rebuild_min_heap()

    def _peek_min_slot(self) -> tuple[float, int, int] | None:
        heap = self._min_heap
        prios = self._priorities
        seqs = self._seqs
        while heap:
            p, seq, slot = heap[0]
            if prios[slot] == p and seqs[slot] == seq and p > 0.0:
                return (p, seq, slot)
            heapq.heappop(heap)
        return None

    def _push_prioritized_locked(self, item: Any, p: float) -> None:
        self._ensure_prioritized_storage()
        seq = self._next_seq
        self._next_seq += 1
        has_key, key = self._extract_key(item)
        if has_key and key in self._key_to_slot:
            slot = self._key_to_slot[key]
            self._slots[slot] = item
            self._priorities[slot] = p
            self._seqs[slot] = seq
            self._tree_set(slot, p)
            heapq.heappush(self._min_heap, (p, seq, slot))
            self._compact_min_heap_if_needed()
            return
        if self._free_slots:
            slot = self._free_slots.pop()
            self._size += 1
        else:
            min_entry = self._peek_min_slot()
            if min_entry is None:
                return
            min_p, _, min_slot = min_entry
            # Keep top-capacity entries by priority, breaking ties in favor of recency.
            if p < min_p:
                return
            heapq.heappop(self._min_heap)
            slot = min_slot
            old_has_key, old_key = self._slot_keys[slot]
            if old_has_key and self._key_to_slot.get(old_key) == slot:
                del self._key_to_slot[old_key]
        self._slots[slot] = item
        self._priorities[slot] = p
        self._seqs[slot] = seq
        self._slot_keys[slot] = (has_key, key)
        if has_key:
            self._key_to_slot[key] = slot
        self._tree_set(slot, p)
        heapq.heappush(self._min_heap, (p, seq, slot))
        self._compact_min_heap_if_needed()

    def _replace_uniform_locked(self, entries: list[tuple[Any, float]]) -> None:
        if isinstance(self._items, deque):
            self._items = deque(entries, maxlen=self._capacity)
        else:
            self._items = _UniformRing(self._capacity)
            self._items.extend(entries)

    def _push_uniform_locked(self, item: Any, p: float) -> None:
        if self._key_field is None:
            self._items.append((item, p))
            return
        has_key, key = self._extract_key(item)
        if has_key and key in self._fifo_keys:
            # Replace existing entry in place and refresh its recency without evicting another key.
            kept: list[tuple[Any, float]] = []
            for existing_item, existing_p in self._items:
                ex_has, ex_key = self._extract_key(existing_item)
                if ex_has and ex_key == key:
                    continue
                kept.append((existing_item, existing_p))
            kept.append((item, p))
            self._replace_uniform_locked(kept)
            return
        if len(self._items) == self._capacity:
            evicted_item, _ = self._items[0]
            ev_has, ev_key = self._extract_key(evicted_item)
            if ev_has:
                self._fifo_keys.discard(ev_key)
        self._items.append((item, p))
        if has_key:
            self._fifo_keys.add(key)

    def __getstate__(self) -> dict[str, Any]:
        # Serialize only occupied items (compact for process-worker spawn even at large capacity).
        with self._lock:
            return self.state_dict()

    def __setstate__(self, state: dict[str, Any]) -> None:
        capacity = int(state.get("capacity", state.get("_capacity", 16384)))
        prioritized = bool(state.get("prioritized", state.get("_prioritized", False)))
        raw_kf = state.get("key_field", state.get("_key_field"))
        key_field = str(raw_kf) if raw_kf is not None else None
        self.__init__(capacity=capacity, prioritized=prioritized, key_field=key_field)  # type: ignore[misc]
        if "items" in state:
            self.load_state_dict(state)
        elif "_items" in state:
            self.load_state_dict(
                {
                    "items": list(state["_items"]),
                    "total_pushed": int(state.get("_total_pushed", len(state["_items"]))),
                }
            )

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def prioritized(self) -> bool:
        return self._prioritized

    @property
    def key_field(self) -> str | None:
        return self._key_field

    @property
    def total_pushed(self) -> int:
        with self._lock:
            return self._total_pushed

    def __len__(self) -> int:
        with self._lock:
            return self._size if self._prioritized else len(self._items)

    def push(self, item: Any, *, priority: float = 1.0) -> None:
        """Append one trajectory/rollout to the replay buffer."""
        p = float(priority)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"priority must be finite and positive, got {priority!r}")
        with self._lock:
            if self._prioritized:
                self._push_prioritized_locked(item, p)
            else:
                self._push_uniform_locked(item, p)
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
            if self._prioritized:
                for it, pf in validated:
                    self._push_prioritized_locked(it, pf)
            elif self._key_field is None:
                self._items.extend(validated)
            else:
                for it, pf in validated:
                    self._push_uniform_locked(it, pf)
            self._total_pushed += len(validated)

    def update_priorities(self, fn: Callable[[Any, float], float | None]) -> int:
        """Update priorities in place for entries where ``fn(item, current_priority)`` returns a new priority.

        Returns the number of updated entries. Validates all returned priorities before applying
        so an invalid priority never leaves the buffer partially updated. For prioritized replay,
        a full refresh rebuilds the sampling tree and eviction heap in linear time.
        """
        with self._lock:
            if self._prioritized:
                if self._size == 0 or not self._tree:
                    return 0
                pending: list[tuple[int, float]] = []
                for slot in range(self._capacity):
                    cur_p = self._priorities[slot]
                    if cur_p <= 0.0:
                        continue
                    new_p_raw = fn(self._slots[slot], cur_p)
                    if new_p_raw is None:
                        continue
                    new_p = float(new_p_raw)
                    if not math.isfinite(new_p) or new_p <= 0.0:
                        raise ValueError(f"priority must be finite and positive, got {new_p_raw!r}")
                    pending.append((slot, new_p))

                # Rebuilding visits the entire tree, including empty slots. Compare against
                # capacity rather than the number of live items in a partially filled buffer.
                if len(pending) * 2 >= self._capacity:
                    tree = self._tree
                    for slot, new_p in pending:
                        self._priorities[slot] = new_p
                        tree[self._tree_size + slot] = new_p
                    for i in range(self._tree_size - 1, 0, -1):
                        tree[i] = tree[2 * i] + tree[2 * i + 1]
                    self._rebuild_min_heap()
                    return len(pending)

                for slot, new_p in pending:
                    self._priorities[slot] = new_p
                    self._tree_set(slot, new_p)
                    heapq.heappush(self._min_heap, (new_p, self._seqs[slot], slot))
                if pending:
                    self._compact_min_heap_if_needed()
                return len(pending)

            if not self._items:
                return 0
            updated_items: list[tuple[Any, float]] = []
            count = 0
            for it, cur_p in self._items:
                new_p_raw = fn(it, cur_p)
                if new_p_raw is None:
                    updated_items.append((it, cur_p))
                else:
                    new_p = float(new_p_raw)
                    if not math.isfinite(new_p) or new_p <= 0.0:
                        raise ValueError(f"priority must be finite and positive, got {new_p_raw!r}")
                    updated_items.append((it, new_p))
                    count += 1
            if count:
                self._replace_uniform_locked(updated_items)
            return count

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
                    if self._prioritized:
                        for it, pf in validated:
                            self._push_prioritized_locked(it, pf)
                    elif self._key_field is None:
                        self._items.extend(validated)
                    else:
                        for it, pf in validated:
                            self._push_uniform_locked(it, pf)
                    self._total_pushed += len(validated)
            return len(validated)

        world_size = int(dist.get_world_size(group=group))
        if world_size <= 1:
            if validated:
                with self._lock:
                    if self._prioritized:
                        for it, pf in validated:
                            self._push_prioritized_locked(it, pf)
                    elif self._key_field is None:
                        self._items.extend(validated)
                    else:
                        for it, pf in validated:
                            self._push_uniform_locked(it, pf)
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
                if self._prioritized:
                    for it, pf in merged:
                        self._push_prioritized_locked(it, pf)
                elif self._key_field is None:
                    self._items.extend(merged)
                else:
                    for it, pf in merged:
                        self._push_uniform_locked(it, pf)
                self._total_pushed += len(merged)
        return len(merged)

    def clear(self) -> None:
        with self._lock:
            self._items = _UniformRing(self._capacity)
            self._fifo_keys.clear()
            self._tree = []
            self._slots = []
            self._priorities = []
            self._seqs = []
            self._slot_keys = []
            self._key_to_slot = {}
            self._free_slots = []
            self._min_heap = []
            self._size = 0

    def sample(
        self,
        rng: random.Random | _SplitMix64Rng | None = None,
        *,
        consume: bool = False,
    ) -> tuple[bool, Any]:
        """Sample one item from the buffer (uses a per-buffer RNG if ``rng`` is ``None``)."""
        with self._lock:
            if rng is None:
                if self._default_rng is None:
                    self._default_rng = random.Random()  # noqa: S311
                rng = self._default_rng
            if not self._prioritized:
                n = len(self._items)
                if n == 0:
                    return False, None
                idx = rng.randrange(n)
                item, _ = self._items[idx]
                if consume:
                    # Keep the deque path for repeated removals. Convert once in FIFO
                    # order so idx still names the same entry after a wraparound.
                    if isinstance(self._items, _UniformRing):
                        self._items = deque(self._items, maxlen=self._capacity)
                    del self._items[idx]
                    if self._key_field is not None:
                        has_k, k = self._extract_key(item)
                        if has_k:
                            self._fifo_keys.discard(k)
                return True, deepcopy(item)

            if self._size == 0 or not self._tree:
                return False, None
            tree = self._tree
            total = tree[1]
            if total > 0.0 and math.isfinite(total):
                # O(log capacity) SumTree traversal; always descends into a child with positive mass.
                target = rng.random() * total
                i = 1
                tree_size = self._tree_size
                while i < tree_size:
                    left = i << 1
                    left_sum = tree[left]
                    right = left | 1
                    if target < left_sum or tree[right] <= 0.0:
                        i = left
                    else:
                        target -= left_sum
                        i = right
                slot = i - tree_size
            else:
                # Overflow fallback for extreme float64 priorities (~1e308).
                live = [(s, self._priorities[s]) for s in range(self._capacity) if self._priorities[s] > 0.0]
                max_p = max(p for _, p in live)
                inv_max = 1.0 / max_p if max_p > 0.0 else 1.0
                norm_total = sum(p * inv_max for _, p in live)
                target = rng.random() * norm_total
                acc = 0.0
                slot = live[-1][0]
                for s, p in live:
                    acc += p * inv_max
                    if target < acc:
                        slot = s
                        break

            item = self._slots[slot]
            if consume:
                old_has_key, old_key = self._slot_keys[slot]
                if old_has_key and self._key_to_slot.get(old_key) == slot:
                    del self._key_to_slot[old_key]
                self._slot_keys[slot] = (False, None)
                self._slots[slot] = None
                self._priorities[slot] = 0.0
                self._seqs[slot] = 0
                self._tree_set(slot, 0.0)
                self._free_slots.append(slot)
                self._size -= 1
            return True, deepcopy(item)

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON- and ``torch.load(..., weights_only=True)``-safe checkpoint dict."""
        with self._lock:
            slot_order: list[int] = []
            if self._prioritized:
                # Keep items in eviction tie-break order, but remember which SumTree
                # leaf each draw would hit, including after a consume and refill.
                slot_order = [s for s, p in enumerate(self._priorities) if p > 0.0]
                slot_order.sort(key=self._seqs.__getitem__)
                items_out = [(encode_checkpoint_value(self._slots[s]), self._priorities[s]) for s in slot_order]
                # Untouched free slots already follow the default allocation order.
                # Only copy the part of the stack that has been rearranged.
                for i, slot in enumerate(self._free_slots):
                    if slot != self._capacity - 1 - i:
                        slot_order.extend(reversed(self._free_slots[i:]))
                        break
                while slot_order and slot_order[-1] == len(slot_order) - 1:
                    slot_order.pop()
            else:
                items_out = [(encode_checkpoint_value(it), float(p)) for it, p in self._items]
            out: dict[str, Any] = {
                "capacity": self._capacity,
                "prioritized": self._prioritized,
                "total_pushed": self._total_pushed,
                "items": items_out,
            }
            if slot_order:
                out["slot_order"] = slot_order
            if self._key_field is not None:
                out["key_field"] = self._key_field
            return out

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore buffer contents from a checkpoint dict produced by :meth:`state_dict`."""
        with self._lock:
            has_matching_capacity = type(state.get("capacity")) is int and state.get("capacity") == self._capacity
            raw_slot_order = state.get("slot_order") if self._prioritized and has_matching_capacity else None
            slot_order: list[int] | None = None
            if raw_slot_order is not None:
                if not isinstance(raw_slot_order, (list, tuple)):
                    raise ValueError("Invalid replay buffer slot_order")
                n = len(raw_slot_order)
                if (
                    n > self._capacity
                    or any(type(s) is not int or not 0 <= s < n for s in raw_slot_order)
                    or len(set(raw_slot_order)) != n
                ):
                    raise ValueError("Invalid replay buffer slot_order")
                slot_order = list(raw_slot_order)
            raw_kf = state.get("key_field")
            if raw_kf is not None:
                self._key_field = str(raw_kf)
            raw_items = [(decode_checkpoint_value(it), float(p)) for it, p in state.get("items", [])]
            if self._prioritized:
                self._tree = []
                self._slots = []
                self._priorities = []
                self._seqs = []
                self._slot_keys = []
                self._key_to_slot = {}
                self._free_slots = []
                self._min_heap = []
                self._size = 0
                self._next_seq = 0
                if slot_order:
                    self._ensure_prioritized_storage()
                    # Push pops from the end. Restore the allocation order before
                    # rebuilding the tree, eviction heap and key index as usual.
                    self._free_slots[-len(slot_order) :] = reversed(slot_order)
                for it, pf in raw_items:
                    if not math.isfinite(pf) or pf <= 0.0:
                        pf = 1.0
                    self._push_prioritized_locked(it, pf)
            else:
                self._items = _UniformRing(self._capacity)
                self._fifo_keys.clear()
                if self._key_field is None:
                    self._items.extend(raw_items)
                else:
                    for it, pf in raw_items:
                        self._push_uniform_locked(it, pf)
            self._total_pushed = int(state.get("total_pushed", len(self)))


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

        self._rngs: dict[int, random.Random | _SplitMix64Rng] = {}
        self._replay_emitted: dict[int, int] = {}
        self._replay_group_counters: dict[int, int] = {}

    def _ensure_lane(self, lane_id: int) -> random.Random | _SplitMix64Rng:
        rng = self._rngs.get(lane_id)
        if rng is None:
            rng = _SplitMix64Rng((self.seed * 1000003) ^ (lane_id + 131))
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
        if isinstance(rng, _SplitMix64Rng):
            return {
                "rng_counter": [int(rng._seed), int(rng._counter)],
                "replay_emitted": int(self._replay_emitted.get(lane_id, 0)),
                "replay_group_counter": int(self._replay_group_counters.get(lane_id, 0)),
            }
        ver, internal, gauss = rng.getstate()
        return {
            "rng": [int(ver), list(internal), gauss],
            "replay_emitted": int(self._replay_emitted.get(lane_id, 0)),
            "replay_group_counter": int(self._replay_group_counters.get(lane_id, 0)),
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        raw_counter = state.get("rng_counter")
        if raw_counter is not None:
            self._rngs[lane_id] = _SplitMix64Rng(int(raw_counter[0]), int(raw_counter[1]))
        else:
            raw_rng = state.get("rng")
            if raw_rng is not None:
                mt_rng = random.Random()  # noqa: S311
                mt_rng.setstate((int(raw_rng[0]), tuple(raw_rng[1]), raw_rng[2]))
                self._rngs[lane_id] = mt_rng
            else:
                self._ensure_lane(lane_id)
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
