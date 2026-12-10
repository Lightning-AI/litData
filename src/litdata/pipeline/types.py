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

"""Lightweight record and control sentinel types flowing through ``litdata.pipeline``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class PipelineRecord:
    """One data record travelling through a pipeline, carrying lane & lineage metadata.

    Attributes:
        payload: User-facing record payload (dict, array, tensor, text, etc.).
        lane_id: Fixed logical lane ID that owns this record.
        seq_id: Monotonic per-lane sequence number for deterministic reordering.
        source_id: Component dataset index in a mixture (0 for single-source pipelines).
        source_name: Human-readable component dataset name.
        chunk_id: Source chunk identifier (used for periodic flush boundaries).
        item_id: Source item identifier within the chunk.
        component_weights: Optional per-component token/sample contributions for packed
            multi-component records (consumed by :class:`EnsureMixtureOp`).
        source_cursor_after: Optional O(1) source cursor snapshot immediately after this
            record was drawn, enabling exact checkpoint boundaries under parallel lookahead.
    """

    payload: Any
    lane_id: int
    seq_id: int = 0
    source_id: int = 0
    source_name: str = "default"
    chunk_id: int = 0
    item_id: int = 0
    component_weights: dict[int, float] | None = None
    source_cursor_after: dict[str, Any] | None = None

    def replace_payload(
        self,
        new_payload: Any,
        *,
        component_weights: dict[int, float] | None = None,
    ) -> PipelineRecord:
        return PipelineRecord(
            payload=new_payload,
            lane_id=self.lane_id,
            seq_id=self.seq_id,
            source_id=self.source_id,
            source_name=self.source_name,
            chunk_id=self.chunk_id,
            item_id=self.item_id,
            component_weights=self.component_weights if component_weights is None else component_weights,
            source_cursor_after=self.source_cursor_after,
        )


@dataclass(slots=True)
class FlushSentinel:
    """Periodic per-lane flush marker emitted every ``flush_every_k_chunks`` chunks."""

    lane_id: int
    chunk_round: int
    reason: str = "periodic"
    source_cursor_after: dict[str, Any] | None = None


@dataclass(slots=True)
class LaneEndSentinel:
    """End-of-epoch sentinel indicating a logical lane has no more records."""

    lane_id: int
    source_cursor_after: dict[str, Any] | None = None


@dataclass(slots=True)
class CursorAdvance:
    """Internal marker recording that a filtered-out record advanced its lane's source cursor."""

    lane_id: int
    source_cursor_after: dict[str, Any] | None = None
