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

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from litdata.streaming.weight_scheduler import merge_weight_scheduler_states

PIPELINE_CHECKPOINT_FORMAT = "litdata.pipeline.v1"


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

    return {
        "format": PIPELINE_CHECKPOINT_FORMAT,
        "num_lanes": num_lanes,
        "seed": seed,
        "epoch": epoch,
        "stage_names": stage_names,
        "rr_by_key": merged_rr,
        "controller": latest_controller,
        "weight_scheduler": merged_ws,
        "lanes": merged_lanes,
    }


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
