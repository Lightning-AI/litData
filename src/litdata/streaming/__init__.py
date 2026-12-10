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

from litdata.streaming.cache import Cache
from litdata.streaming.combined import CombinedStreamingDataset, WeightSchedule
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.item_loader import TokensLoader
from litdata.streaming.parallel import ParallelStreamingDataset
from litdata.streaming.pinned_ring import PinnedBatchRing
from litdata.streaming.prefetch import AsyncCUDAPrefetcher
from litdata.streaming.temporal import TemporalArrayLoader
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
    "Cache",
    "StreamingDataset",
    "CombinedStreamingDataset",
    "StreamingDataLoader",
    "TokensLoader",
    "TemporalArrayLoader",
    "ParallelStreamingDataset",
    "PinnedBatchRing",
    "AsyncCUDAPrefetcher",
    "FusedJPEGDecoder",
    "WeightSchedule",
    "WeightScheduler",
    "LambdaWeightScheduler",
    "MultiStepWeightScheduler",
    "LinearWeightScheduler",
    "CosineAnnealingWeightScheduler",
    "CooldownWeightScheduler",
    "SequentialWeightScheduler",
    "LossAdaptiveWeightScheduler",
]
