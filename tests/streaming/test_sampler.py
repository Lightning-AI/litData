import random
from unittest import mock

import numpy as np
import pytest
import torch

from litdata.streaming.sampler import CacheBatchSampler


def seed_everything(random_seed):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)


@pytest.mark.parametrize(
    "params",
    [
        (
            21,
            1,
            [[0, 1, 2], [7, 8, 9], [14, 15, 16], [3, 4, 5], [10, 11, 12], [17, 18, 19], [6], [13], [20]],
            [[7, 0, 0], [1, 1, 1], [5, 5, 5], [0, 4, 4], [8, 3, 3], [2, 2, 2], [4], [3], [6]],
        ),
        (
            11,
            1,
            [[0, 1, 2], [3, 4, 5], [6, 7, 8], [], [], [9, 10]],
            [[1, 1, 1], [3, 3], [0, 0, 0], [2, 2, 2]],
        ),
        (8, 1, [[0, 1], [2, 3], [4, 5, 6], [], [], [7]], [[1, 1, 2], [3], [0, 0], [2, 2]]),
        (4, 1, [[0], [1], [2, 3]], [[0], [1], [2, 2]]),
        (
            9,
            1,
            [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
            [[0, 0, 0], [1, 1, 1], [2, 2, 2]],
        ),
        (
            19,
            1,
            [[0, 1, 2], [6, 7, 8], [12, 13, 14], [3, 4, 5], [9, 10, 11], [15, 16, 17], [], [], [18]],
            [[0, 0, 0], [1, 1, 1], [5, 5, 5], [2, 2, 2], [4, 4, 4], [3, 3, 3], [6]],
        ),
        (19, 2, [[0, 1, 2], [3, 4, 5], [6, 7, 8]], [[0, 0, 0], [5, 5, 5], [4, 4, 4], [6]]),
    ],
)
def test_cache_batch_sampler(params):
    seed_everything(42)

    cache = mock.MagicMock()
    cache.filled = False
    if params[1] > 1:
        batch_sampler = CacheBatchSampler(params[0], params[1], 0, 3, 3, False, True, cache)
        batches = []
        for batch in batch_sampler:
            batches.append(batch)
        assert batches == params[2], batches

        batch_sampler = CacheBatchSampler(params[0], 1, 0, 3, 3, False, True, cache)
        batches = []
        for batch in batch_sampler:
            batches.append(batch)

        chunks_interval = [[batch[0], batch[0], batch[-1] + 1, batch[-1] + 1] for batch in batches if len(batch)]
    else:
        batch_sampler = CacheBatchSampler(params[0], params[1], 0, 3, 3, False, True, cache)
        batches = []
        for batch in batch_sampler:
            batches.append(batch)
        assert batches == params[2], batches

        chunks_interval = [[batch[0], batch[0], batch[-1] + 1, batch[-1] + 1] for batch in batches if len(batch)]

    cache.filled = True
    cache.get_chunk_intervals.return_value = chunks_interval

    seed_everything(42)

    batch_sampler = CacheBatchSampler(params[0], params[1], 0, 3, 3, False, True, cache)

    batches_1 = []
    for batch in batch_sampler:
        batches_1.append(batch)

    def validate_batch(data, check_values):
        if params[1] == 1:
            assert all(b[0].chunk_indexes is not None for b in data[:3])
            assert all(b[1].chunk_indexes is None if len(b) > 1 else True for b in data[:3])
            assert all(b[0].chunk_indexes is None if len(b) else True for b in data[3:])
            if check_values:
                assert [[x.chunk_index for x in d] for d in data] == params[3]
        else:
            assert all(b[0].chunk_indexes is not None for b in data[:3])
            assert all(b[1].chunk_indexes is None if len(b) > 1 else True for b in data[:3])
            assert all(b[0].chunk_indexes is None if len(b) else True for b in data[3:])
            if check_values:
                assert [[x.chunk_index for x in d] for d in data] == params[3]

    validate_batch(batches_1, True)

    batches_2 = []
    for batch in batch_sampler:
        batches_2.append(batch)

    validate_batch(batches_2, False)
    if params[1] == 1:
        assert batches_1 != batches_2


def test_batch_sampler_imagenet():
    """Validate the Imagenet dataset is valid."""
    dataset_size = 1281167
    world_size = 1
    rank = 0
    num_workers = 32
    batch_size = 8
    cache = mock.MagicMock()
    cache.filled = False
    CacheBatchSampler(dataset_size, world_size, rank, num_workers, batch_size, False, True, cache)


@pytest.mark.parametrize("num_replicas", [1, 2])
@pytest.mark.parametrize("num_workers", [1, 3])
def test_cache_batch_sampler_empty_dataset(num_replicas, num_workers):
    """Empty datasets and empty chunk assignments yield zero batches without raising IndexError."""
    seed_everything(42)

    # Unfilled empty dataset (exercises __iter_non_distributed__, __iter_distributed__, and _validate)
    cache = mock.MagicMock()
    cache.filled = False
    sampler = CacheBatchSampler(
        0, num_replicas, 0, num_workers, batch_size=2, drop_last=False, shuffle=True, cache=cache
    )
    assert list(sampler) == []
    assert list(sampler) == []

    # Filled empty dataset with zero chunks (exercises __iter_from_chunks_*)
    cache.filled = True
    cache.get_chunk_intervals.return_value = []
    sampler = CacheBatchSampler(
        0, num_replicas, 0, num_workers, batch_size=2, drop_last=False, shuffle=True, cache=cache
    )
    assert list(sampler) == []
    assert list(sampler) == []


def test_cache_batch_sampler_empty_rank_and_empty_worker_batches():
    """Ranks with zero assigned chunks and all-empty worker lists yield no batches cleanly."""
    seed_everything(42)

    # Distributed filled cache with fewer chunks than replicas -> rank 1 gets 0 chunks
    cache = mock.MagicMock()
    cache.filled = True
    cache.get_chunk_intervals.return_value = [[0, 0, 5, 5]]
    sampler = CacheBatchSampler(
        5, num_replicas=2, global_rank=1, num_workers=2, batch_size=2, drop_last=False, shuffle=True, cache=cache
    )
    assert list(sampler) == []

    # Direct call to __iter_indices_per_workers__ with all-empty worker batch lists
    sampler_direct = CacheBatchSampler(
        0, num_replicas=1, global_rank=0, num_workers=2, batch_size=2, drop_last=False, shuffle=False, cache=cache
    )
    assert list(sampler_direct.__iter_indices_per_workers__([[], []])) == []
    assert list(sampler_direct.__iter_indices_per_workers__([])) == []
