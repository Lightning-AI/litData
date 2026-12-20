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
"""Dataset splitting and subsetting utilities (format-agnostic via ``DatasetBackend``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from litdata import StreamingDataset


def train_test_split(
    streaming_dataset: StreamingDataset, splits: list[float], seed: int = 42, shuffle: bool = True
) -> list[StreamingDataset]:
    """Splits a StreamingDataset into multiple subsets for training, testing, and validation.

    This function splits a StreamingDataset into multiple non-overlapping subsets based on the provided proportions.
    These subsets can be used for training, testing, and validation purposes.

    Args:
        streaming_dataset: An instance of StreamingDataset that needs to be split.
        splits: A list of floats representing the proportion of data to be allocated to each split
                             (e.g., [0.8, 0.1, 0.1] for 80% training, 10% testing, and 10% validation).
        seed: An integer used to seed the random number generator for reproducibility.
        shuffle: A boolean indicating whether to shuffle the data before splitting.

    Returns:
        List[StreamingDataset]: A list of StreamingDataset instances, where each element represents a split of the
                                original dataset according to the proportions specified in the 'splits' argument.

    Raises:
        ValueError: If any element in the 'splits' list is not a float between 0 (inclusive) and 1 (exclusive).
        ValueError: If the sum of the values in the 'splits' list is greater than 1.
        Exception: If the provided StreamingDataset is already a subsample (not currently supported).

    """
    if any(not isinstance(split, float) for split in splits):
        raise ValueError("Each split should be a float.")

    if not all(0 <= _f <= 1 for _f in splits):
        raise ValueError("Each Split should be a float with each value in [0,1].")

    split_sum = sum(splits)
    if split_sum > 1 + 1e-12:
        raise ValueError("Splits' sum must be less than or equal to 1.")

    return streaming_dataset._backend.split(splits, seed=seed, shuffle=shuffle)


def subset_dataset(streaming_dataset: StreamingDataset, indices: Sequence[int] | slice) -> StreamingDataset:
    """Return a copy of ``streaming_dataset`` restricted to ``indices`` (global item order)."""
    return streaming_dataset._backend.subset(indices)


def deepcopy_dataset(dataset: Any) -> Any:
    """Return a deep copy of a dataset while temporarily detaching unpicklable background threads."""
    if isinstance(dataset, StreamingDataset):
        return dataset._deepcopy()
    from copy import deepcopy

    has_cache = getattr(dataset, "cache", None) is not None
    if has_cache:
        original_prepare_thread = dataset.cache._reader._prepare_thread
        original_force_download_queue = dataset.cache._reader._item_loader._force_download_queue
        dataset.cache._reader._prepare_thread = None
        dataset.cache._reader._item_loader._force_download_queue = None
    try:
        return deepcopy(dataset)
    finally:
        if has_cache:
            dataset.cache._reader._prepare_thread = original_prepare_thread
            dataset.cache._reader._item_loader._force_download_queue = original_force_download_queue
