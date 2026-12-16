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

"""Composable, elastically deterministic data pipelines for Pretraining & RL."""

from litdata.pipeline.checkpoint import (
    PIPELINE_CHECKPOINT_FORMAT,
    merge_pipeline_state_dicts,
    merge_replay_buffer_states,
    validate_pipeline_checkpoint,
)
from litdata.pipeline.lanes import (
    ChunkAssignmentPolicy,
    DatasetLaneSource,
    ElasticLaneScheduler,
    LaneAssignmentPolicy,
    LaneCursor,
    LogicalLanePlan,
    TailLaneMultiplexer,
    feistel_permute,
    feistel_permute_batch,
    feistel_permute_inverse,
    feistel_permute_range,
    recommended_num_lanes,
)
from litdata.pipeline.mixture import (
    DEFAULT_FALLBACK_TOKENS_PER_BYTE,
    DynamicMixtureController,
    ExhaustionPolicy,
    MixtureLaneSource,
    SmoothWeightedRoundRobin,
    TokenCalibration,
    WeightMode,
    WeightSchedule,
    estimate_tokens_per_byte,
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
    default_collate,
)
from litdata.pipeline.packing import PackingHomogeneity, PackingStrategy, PackOp, SequencePacker
from litdata.pipeline.pipeline import Pipeline, RunnerMode
from litdata.pipeline.rl import BatchGroupsOp, GroupRepeatOp, MixReplayOp, ReplayBuffer
from litdata.pipeline.types import FlushSentinel, LaneEndSentinel, PipelineRecord
from litdata.streaming.weight_scheduler import (
    CooldownWeightScheduler,
    CosineAnnealingWeightScheduler,
    LambdaWeightScheduler,
    LinearWeightScheduler,
    LossAdaptiveWeightScheduler,
    MultiStepWeightScheduler,
    SequentialWeightScheduler,
    WeightScheduler,
)

__all__ = [
    "BatchGroupsOp",
    "BatchOp",
    "ChunkAssignmentPolicy",
    "CooldownWeightScheduler",
    "CosineAnnealingWeightScheduler",
    "DEFAULT_FALLBACK_TOKENS_PER_BYTE",
    "DatasetLaneSource",
    "DynamicMixtureController",
    "ElasticLaneScheduler",
    "EnsureMixtureOp",
    "ExhaustionPolicy",
    "FilterOp",
    "FlushSentinel",
    "GroupRepeatOp",
    "LambdaWeightScheduler",
    "LaneAssignmentPolicy",
    "LaneCursor",
    "LaneEndSentinel",
    "LinearWeightScheduler",
    "LogicalLanePlan",
    "LossAdaptiveWeightScheduler",
    "MapOp",
    "MixReplayOp",
    "MixtureLaneSource",
    "MultiStepWeightScheduler",
    "Operator",
    "PIPELINE_CHECKPOINT_FORMAT",
    "PackOp",
    "PackingHomogeneity",
    "PackingStrategy",
    "Pipeline",
    "PipelineRecord",
    "ReorderBuffer",
    "ReplayBuffer",
    "RunnerMode",
    "SequencePacker",
    "SequentialWeightScheduler",
    "ShuffleOp",
    "SmoothWeightedRoundRobin",
    "TailLaneMultiplexer",
    "TokenCalibration",
    "TokenizeOp",
    "WeightMode",
    "WeightSchedule",
    "WeightScheduler",
    "default_collate",
    "estimate_tokens_per_byte",
    "feistel_permute",
    "feistel_permute_batch",
    "feistel_permute_inverse",
    "feistel_permute_range",
    "merge_pipeline_state_dicts",
    "merge_replay_buffer_states",
    "recommended_num_lanes",
    "validate_pipeline_checkpoint",
]
