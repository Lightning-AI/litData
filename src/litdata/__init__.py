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
import importlib
import importlib.util
import warnings
from typing import TYPE_CHECKING, Any

from litdata.__about__ import *  # noqa: F403
from litdata.exceptions import ChunkWaitTimeoutError

if TYPE_CHECKING:
    from litdata.ldv2 import (
        Branch,
        ColumnSchema,
        DatasetRepo,
        Schema,
        Snapshot,
        Tag,
        Transaction,
        col,
        create_dataset,
        open_dataset,
        open_or_create_dataset,
    )
    from litdata.pipeline import Pipeline
    from litdata.processing.complete import complete_dataset, is_complete_dataset
    from litdata.processing.functions import map, merge_datasets, optimize, walk
    from litdata.processing.media_folder import iter_webdataset_tar, list_media_folder
    from litdata.raw.dataset import StreamingRawDataset
    from litdata.streaming.collate import litdata_collate
    from litdata.streaming.combined import CombinedStreamingDataset, WeightSchedule
    from litdata.streaming.dataloader import StreamingDataLoader
    from litdata.streaming.dataset import StreamingDataset
    from litdata.streaming.dataset_update import dataset_update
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
    from litdata.streaming.writer import index_parquet_dataset
    from litdata.types import (
        Audio,
        File,
        Graph,
        Image,
        Jpeg,
        JpegArray,
        Mesh,
        Nifti,
        Pdf,
        Pil,
        Tensor,
        Text,
        Tiff,
        Video,
    )
    from litdata.utilities.affinity import NumaAffinity, get_gpu_affinity, get_numa_affinity
    from litdata.utilities.breakpoint import breakpoint
    from litdata.utilities.hf_dataset import index_hf_dataset, optimize_hf
    from litdata.utilities.keys_index import build_keys_index
    from litdata.utilities.train_test_split import train_test_split

warnings.filterwarnings(
    "ignore",
    message=r"A newer version of lightning-sdk.*",
    category=UserWarning,
)

# Lazily resolved top-level exports so lightweight CLI / LDV2 metadata workflows
# (`import litdata.ldv2`, `litdata repo ...`) do not eagerly import `torch` / CUDA (~630 MiB RSS).
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "DatasetRepo": ("litdata.ldv2", "DatasetRepo"),
    "create_dataset": ("litdata.ldv2", "create_dataset"),
    "open_dataset": ("litdata.ldv2", "open_dataset"),
    "open_or_create_dataset": ("litdata.ldv2", "open_or_create_dataset"),
    "Branch": ("litdata.ldv2", "Branch"),
    "Snapshot": ("litdata.ldv2", "Snapshot"),
    "Tag": ("litdata.ldv2", "Tag"),
    "Transaction": ("litdata.ldv2", "Transaction"),
    "Schema": ("litdata.ldv2", "Schema"),
    "ColumnSchema": ("litdata.ldv2", "ColumnSchema"),
    "col": ("litdata.ldv2", "col"),
    "Pipeline": ("litdata.pipeline", "Pipeline"),
    "complete_dataset": ("litdata.processing.complete", "complete_dataset"),
    "is_complete_dataset": ("litdata.processing.complete", "is_complete_dataset"),
    "map": ("litdata.processing.functions", "map"),
    "merge_datasets": ("litdata.processing.functions", "merge_datasets"),
    "optimize": ("litdata.processing.functions", "optimize"),
    "walk": ("litdata.processing.functions", "walk"),
    "iter_webdataset_tar": ("litdata.processing.media_folder", "iter_webdataset_tar"),
    "list_media_folder": ("litdata.processing.media_folder", "list_media_folder"),
    "StreamingRawDataset": ("litdata.raw.dataset", "StreamingRawDataset"),
    "litdata_collate": ("litdata.streaming.collate", "litdata_collate"),
    "CombinedStreamingDataset": ("litdata.streaming.combined", "CombinedStreamingDataset"),
    "WeightSchedule": ("litdata.streaming.combined", "WeightSchedule"),
    "StreamingDataLoader": ("litdata.streaming.dataloader", "StreamingDataLoader"),
    "StreamingDataset": ("litdata.streaming.dataset", "StreamingDataset"),
    "dataset_update": ("litdata.streaming.dataset_update", "dataset_update"),
    "FusedJPEGDecoder": ("litdata.streaming.decoders", "FusedJPEGDecoder"),
    "TokensLoader": ("litdata.streaming.item_loader", "TokensLoader"),
    "ParallelStreamingDataset": ("litdata.streaming.parallel", "ParallelStreamingDataset"),
    "PinnedBatchRing": ("litdata.streaming.pinned_ring", "PinnedBatchRing"),
    "AsyncCUDAPrefetcher": ("litdata.streaming.prefetch", "AsyncCUDAPrefetcher"),
    "TemporalArrayLoader": ("litdata.streaming.temporal", "TemporalArrayLoader"),
    "CooldownWeightScheduler": ("litdata.streaming.weight_scheduler", "CooldownWeightScheduler"),
    "CosineAnnealingWeightScheduler": ("litdata.streaming.weight_scheduler", "CosineAnnealingWeightScheduler"),
    "LambdaWeightScheduler": ("litdata.streaming.weight_scheduler", "LambdaWeightScheduler"),
    "LinearWeightScheduler": ("litdata.streaming.weight_scheduler", "LinearWeightScheduler"),
    "LossAdaptiveWeightScheduler": ("litdata.streaming.weight_scheduler", "LossAdaptiveWeightScheduler"),
    "MultiStepWeightScheduler": ("litdata.streaming.weight_scheduler", "MultiStepWeightScheduler"),
    "SequentialWeightScheduler": ("litdata.streaming.weight_scheduler", "SequentialWeightScheduler"),
    "WeightScheduler": ("litdata.streaming.weight_scheduler", "WeightScheduler"),
    "index_parquet_dataset": ("litdata.streaming.writer", "index_parquet_dataset"),
    "Audio": ("litdata.types", "Audio"),
    "Video": ("litdata.types", "Video"),
    "Image": ("litdata.types", "Image"),
    "Jpeg": ("litdata.types", "Jpeg"),
    "JpegArray": ("litdata.types", "JpegArray"),
    "Pil": ("litdata.types", "Pil"),
    "Tiff": ("litdata.types", "Tiff"),
    "File": ("litdata.types", "File"),
    "Mesh": ("litdata.types", "Mesh"),
    "Pdf": ("litdata.types", "Pdf"),
    "Nifti": ("litdata.types", "Nifti"),
    "Tensor": ("litdata.types", "Tensor"),
    "Text": ("litdata.types", "Text"),
    "Graph": ("litdata.types", "Graph"),
    "NumaAffinity": ("litdata.utilities.affinity", "NumaAffinity"),
    "get_gpu_affinity": ("litdata.utilities.affinity", "get_gpu_affinity"),
    "get_numa_affinity": ("litdata.utilities.affinity", "get_numa_affinity"),
    "breakpoint": ("litdata.utilities.breakpoint", "breakpoint"),
    "index_hf_dataset": ("litdata.utilities.hf_dataset", "index_hf_dataset"),
    "optimize_hf": ("litdata.utilities.hf_dataset", "optimize_hf"),
    "build_keys_index": ("litdata.utilities.keys_index", "build_keys_index"),
    "train_test_split": ("litdata.utilities.train_test_split", "train_test_split"),
}

_HAS_LIGHTNING_SDK = importlib.util.find_spec("lightning_sdk") is not None

__all__ = [
    "NumaAffinity",
    "get_gpu_affinity",
    "get_numa_affinity",
    "StreamingDataset",
    "DatasetRepo",
    "create_dataset",
    "open_dataset",
    "open_or_create_dataset",
    "Branch",
    "Snapshot",
    "Tag",
    "Transaction",
    "Schema",
    "ColumnSchema",
    "col",
    "StreamingRawDataset",
    "CombinedStreamingDataset",
    "StreamingDataLoader",
    "litdata_collate",
    "TokensLoader",
    "TemporalArrayLoader",
    "ParallelStreamingDataset",
    "PinnedBatchRing",
    "AsyncCUDAPrefetcher",
    "FusedJPEGDecoder",
    "Pipeline",
    "WeightSchedule",
    "WeightScheduler",
    "LambdaWeightScheduler",
    "MultiStepWeightScheduler",
    "LinearWeightScheduler",
    "CosineAnnealingWeightScheduler",
    "CooldownWeightScheduler",
    "SequentialWeightScheduler",
    "LossAdaptiveWeightScheduler",
    "map",
    "optimize",
    "dataset_update",
    "build_keys_index",
    "walk",
    "list_media_folder",
    "iter_webdataset_tar",
    "train_test_split",
    "merge_datasets",
    "complete_dataset",
    "is_complete_dataset",
    "index_parquet_dataset",
    "index_hf_dataset",
    "optimize_hf",
    "breakpoint",
    "ChunkWaitTimeoutError",
    "Audio",
    "Video",
    "Image",
    "Jpeg",
    "JpegArray",
    "Pil",
    "Tiff",
    "File",
    "Mesh",
    "Pdf",
    "Nifti",
    "Tensor",
    "Text",
    "Graph",
]

if _HAS_LIGHTNING_SDK:
    __all__.append("Machine")


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    # `lightning_sdk` is slow to import, and every spawned dataloader / optimize worker imports `litdata`,
    # so `litdata.Machine` is resolved on first access instead of at import time.
    if name == "Machine" and _HAS_LIGHTNING_SDK:
        from lightning_sdk import Machine

        globals()["Machine"] = Machine
        return Machine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
