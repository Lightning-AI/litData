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

"""Elastic O(L) checkpoint capture, validation, and merging for ``litdata.pipeline``."""

from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from litdata.streaming.weight_scheduler import merge_weight_scheduler_states

PIPELINE_CHECKPOINT_FORMAT = "litdata.pipeline.v1"


def _safe_replay_item_key(item: Any, priority: float) -> bytes | None:
    try:
        return pickle.dumps((item, float(priority)), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None


def merge_replay_buffer_states(states: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Merge per-rank :class:`ReplayBuffer` checkpoints deterministically.

    - Identical synced buffers across ranks keep a single exact copy (preserving intra-buffer duplicates).
    - Without ``key_field``, rank-local buffers are combined via multiset union capped to ``capacity``.
    - With ``key_field``, keep the last occurrence of each key in checkpoint order (the last occurrence
      at the highest priority for prioritized buffers). Its position determines recency for eviction.
    """
    valid = [s for s in states if isinstance(s, Mapping) and s]
    if not valid:
        return None
    if len(valid) == 1:
        return deepcopy(dict(valid[0]))

    capacity = max((int(s.get("capacity", 0)) for s in valid), default=0)
    prioritized = any(bool(s.get("prioritized", False)) for s in valid)
    key_field: str | None = next((str(s["key_field"]) for s in valid if s.get("key_field") is not None), None)

    non_empty = [s for s in valid if s.get("items")]
    if not non_empty:
        best_empty = max(valid, key=lambda s: int(s.get("total_pushed", 0)))
        return deepcopy(dict(best_empty))

    key_lists: list[list[bytes] | None] = []
    for s in non_empty:
        ks: list[bytes] = []
        ok = True
        for entry in s.get("items", []):
            if not (isinstance(entry, (tuple, list)) and len(entry) == 2):
                ok = False
                break
            k = _safe_replay_item_key(entry[0], float(entry[1]))
            if k is None:
                ok = False
                break
            ks.append(k)
        key_lists.append(ks if ok else None)

    if key_lists[0] is not None and all(kl == key_lists[0] for kl in key_lists):
        best = max(non_empty, key=lambda s: (int(s.get("total_pushed", 0)), len(s.get("items", ()))))
        return deepcopy(dict(best))

    merged_items: list[tuple[Any, float]] = []
    if key_field is not None:
        items_by_key: dict[Any, tuple[Any, float]] = {}
        for s in non_empty:
            for entry in s.get("items", []):
                if not (isinstance(entry, (tuple, list)) and len(entry) == 2):
                    continue
                item, prio = entry[0], float(entry[1])
                # Items without a usable key must remain distinct and retain their relative order.
                key = item[key_field] if isinstance(item, Mapping) and key_field in item else object()
                try:
                    hash(key)
                except TypeError:
                    key = object()
                previous = items_by_key.get(key)
                if previous is None or not prioritized or prio >= previous[1]:
                    # Reinsert so a replacement takes its new position before trimming to capacity.
                    items_by_key.pop(key, None)
                    items_by_key[key] = (deepcopy(item), prio)
        merged_items = list(items_by_key.values())
    else:
        merged_counts: dict[bytes, int] = {}
        for s in non_empty:
            local_counts: dict[bytes, int] = {}
            for entry in s.get("items", []):
                if not (isinstance(entry, (tuple, list)) and len(entry) == 2):
                    continue
                item, prio = entry[0], float(entry[1])
                k = _safe_replay_item_key(item, prio)
                if k is None:
                    merged_items.append((deepcopy(item), prio))
                    continue
                c = local_counts.get(k, 0) + 1
                local_counts[k] = c
                if c > merged_counts.get(k, 0):
                    merged_counts[k] = c
                    merged_items.append((deepcopy(item), prio))

    if capacity > 0 and len(merged_items) > capacity:
        if prioritized:
            # Keep top-capacity items by priority; break ties in favor of recency (higher index)
            # while preserving relative insertion order among retained items.
            top_indices = set(
                sorted(
                    range(len(merged_items)),
                    key=lambda idx: (merged_items[idx][1], idx),
                    reverse=True,
                )[:capacity]
            )
            merged_items = [item for idx, item in enumerate(merged_items) if idx in top_indices]
        else:
            merged_items = merged_items[-capacity:]

    total_pushed = max(max(int(s.get("total_pushed", 0)) for s in valid), len(merged_items))
    out: dict[str, Any] = {
        "capacity": capacity,
        "prioritized": prioritized,
        "total_pushed": total_pushed,
        "items": merged_items,
    }
    if key_field is not None:
        out["key_field"] = key_field
    return out


def lane_progress_key(lane_state: Mapping[str, Any]) -> tuple[int, int, int]:
    """Monotonic progress key for resolving duplicate lane entries when merging checkpoints."""
    exhausted = 1 if lane_state.get("exhausted", False) else 0
    yielded = int(lane_state.get("outputs_yielded", 0))
    source = lane_state.get("source", {})
    src_seq = int(source.get("seq_id", 0)) if isinstance(source, Mapping) else 0
    return (exhausted, yielded, src_seq)


def merge_pipeline_state_dicts(states: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge per-rank / per-worker pipeline state dicts into one canonical O(L) elastic checkpoint.

    Accepts checkpoints from any previous ``(world_size_a, num_workers_a)`` topology and
    produces a merged state dict loadable on any ``(world_size_b, num_workers_b)`` topology
    with exact per-lane determinism.
    """
    non_empty = [s for s in states if s]
    if not non_empty:
        return {}

    first = non_empty[0]
    fmt = first.get("format")
    if fmt != PIPELINE_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported pipeline checkpoint format: {fmt!r}")

    num_lanes = int(first["num_lanes"])
    seed = int(first["seed"])
    epoch = int(first.get("epoch", 0))
    stage_names = list(first.get("stage_names", []))

    merged_lanes: dict[str, dict[str, Any]] = {}
    merged_rr: dict[str, int] = {}
    merged_rr_progress: dict[str, tuple[int, int, int]] = {}
    latest_controller: dict[str, Any] | None = None
    best_controller_version = -1

    for state in non_empty:
        if state.get("format") != PIPELINE_CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported pipeline checkpoint format: {state.get('format')!r}")
        if int(state["num_lanes"]) != num_lanes:
            raise ValueError(
                f"Cannot merge pipeline checkpoints with mismatched num_lanes: {state['num_lanes']} != {num_lanes}"
            )
        if int(state["seed"]) != seed:
            raise ValueError(f"Cannot merge pipeline checkpoints with mismatched seed: {state['seed']} != {seed}")
        if int(state.get("epoch", 0)) != epoch:
            raise ValueError(
                f"Cannot merge pipeline checkpoints with mismatched epoch: {state.get('epoch', 0)} != {epoch}"
            )
        if list(state.get("stage_names", [])) != stage_names:
            raise ValueError(
                f"Cannot merge pipeline checkpoints with mismatched stages: {state.get('stage_names')} != {stage_names}"
            )

        state_lanes = state.get("lanes", {})
        state_progress = (
            sum(1 for l_st in state_lanes.values() if isinstance(l_st, Mapping) and l_st.get("exhausted", False)),
            sum(int(l_st.get("outputs_yielded", 0)) for l_st in state_lanes.values() if isinstance(l_st, Mapping)),
            sum(
                int(l_st.get("source", {}).get("seq_id", 0))
                for l_st in state_lanes.values()
                if isinstance(l_st, Mapping) and isinstance(l_st.get("source"), Mapping)
            ),
        )
        for k, v in state.get("rr_by_key", {}).items():
            ks = str(k)
            prev_p = merged_rr_progress.get(ks)
            if prev_p is None or state_progress >= prev_p:
                merged_rr[ks] = int(v)
                merged_rr_progress[ks] = state_progress

        ctrl = state.get("controller")
        if isinstance(ctrl, Mapping):
            ver = int(ctrl.get("version", 0))
            if ver >= best_controller_version:
                best_controller_version = ver
                latest_controller = deepcopy(dict(ctrl))

        for lid_str, lane_st in state_lanes.items():
            key = str(lid_str)
            existing = merged_lanes.get(key)
            if existing is None or lane_progress_key(lane_st) >= lane_progress_key(existing):
                merged_lanes[key] = deepcopy(dict(lane_st))

    merged_ws = merge_weight_scheduler_states([s.get("weight_scheduler") for s in non_empty])
    merged_rb = merge_replay_buffer_states([s.get("replay_buffer") for s in non_empty])

    multi_rb_keys: list[str] = []
    for s in non_empty:
        rbs = s.get("replay_buffers")
        if isinstance(rbs, Mapping):
            for k in rbs:
                ks = str(k)
                if ks not in multi_rb_keys:
                    multi_rb_keys.append(ks)

    out: dict[str, Any] = {
        "format": PIPELINE_CHECKPOINT_FORMAT,
        "num_lanes": num_lanes,
        "seed": seed,
        "epoch": epoch,
        "stage_names": stage_names,
        "rr_by_key": merged_rr,
        "controller": latest_controller,
        "weight_scheduler": merged_ws,
        "replay_buffer": merged_rb,
        "lanes": merged_lanes,
    }
    if multi_rb_keys:
        merged_rbs: dict[str, Any] = {}
        for ks in multi_rb_keys:
            per_key_states = [
                s["replay_buffers"].get(ks)
                for s in non_empty
                if isinstance(s.get("replay_buffers"), Mapping) and ks in s["replay_buffers"]
            ]
            merged_k = merge_replay_buffer_states(per_key_states)
            if merged_k is not None:
                merged_rbs[ks] = merged_k
        if merged_rbs:
            out["replay_buffers"] = merged_rbs
    return out


def validate_pipeline_checkpoint(
    state: Mapping[str, Any],
    *,
    expected_num_lanes: int,
    expected_stage_names: Sequence[str],
) -> None:
    """Validate that a checkpoint matches this pipeline's logical lane count and stage topology."""
    fmt = state.get("format")
    if fmt != PIPELINE_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported pipeline checkpoint format: {fmt!r}")
    ckpt_lanes = int(state["num_lanes"])
    if ckpt_lanes != expected_num_lanes:
        raise ValueError(
            f"Cannot load checkpoint with num_lanes={ckpt_lanes} into Pipeline with num_lanes={expected_num_lanes}"
        )
    if "stage_names" in state:
        ckpt_stages = list(state.get("stage_names", []))
        if ckpt_stages != list(expected_stage_names):
            raise ValueError(
                f"Cannot load checkpoint with stages {ckpt_stages} into Pipeline with stages "
                f"{list(expected_stage_names)}"
            )
