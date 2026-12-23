import itertools

import numpy as np
import pytest

from litdata.streaming.item_loader import Interval
from litdata.utilities.env import _DistributedEnv
from litdata.utilities.shuffle import (
    _aggregate_shared_chunks_per_rank,
    _associate_chunks_and_intervals_to_workers,
    _associate_whole_chunks_to_workers,
    _associate_within_nodes,
    _find_chunks_per_workers_on_which_to_skip_deletion,
    _get_shared_chunks,
    _group_chunks_by_nodes,
    _intra_node_chunk_shuffle,
    _map_node_worker_rank_to_chunk_indexes_to_not_delete,
    _window_shuffle,
    _window_shuffle_chunks_and_intervals,
)


def test_intra_node_chunk_shuffle():
    chunks_per_workers = [
        [0, 1],  # rank 0, node 0, worker 0
        [2, 3],  # rank 0, node 0, worker 1
        [4, 5],  # rank 1, node 0, worker 0
        [6, 7],  # rank 1, node 0, worker 1
        [8, 9],  # rank 2, node 1, worker 0
        [10, 11],  # rank 2, node 1, worker 1
        [12, 13],  # rank 3, node 1, worker 0
        [14, 15],  # rank 3, node 1, worker 1
    ]

    # Each rank shuffles the chunks the same way
    shuffled_per_rank = [
        _intra_node_chunk_shuffle(
            distributed_env=_DistributedEnv(4, rank, 2),
            num_workers=2,
            chunks_per_workers=chunks_per_workers,
            seed=42,
            current_epoch=0,
        )
        for rank in range(4)
    ]
    assert shuffled_per_rank[0] == shuffled_per_rank[1] == shuffled_per_rank[2] == shuffled_per_rank[3]
    assert sorted(shuffled_per_rank[0]) == list(range(16))
    assert set(shuffled_per_rank[0][:8]) == set(range(8))
    assert set(shuffled_per_rank[0][8:]) == set(range(8, 16))

    # shuffles are different each epoch
    shuffled_per_rank = [
        _intra_node_chunk_shuffle(
            distributed_env=_DistributedEnv(4, 0, 2),
            num_workers=2,
            chunks_per_workers=chunks_per_workers,
            seed=42,
            current_epoch=epoch,
        )
        for epoch in range(4)
    ]
    for i, j in itertools.product(range(4), range(4)):
        # check that the shuffles are different (pairwise comparison)
        if i <= j:
            continue
        assert shuffled_per_rank[i] != shuffled_per_rank[j]


def test_intra_node_chunk_shuffle_dedupes_shared_chunks():
    """Shared slices must not re-enter associate() as two full copies of the same chunk."""
    chunks_per_workers = [
        [0, 1],  # rank 0, node 0, worker 0 — chunk 1 split with worker 1
        [1, 2],  # rank 0, node 0, worker 1
        [3, 4],  # rank 1, node 0
        [4, 5],  # rank 1, node 0 — chunk 4 split
        [6, 7],  # rank 2, node 1
        [7, 8],  # rank 2, node 1
        [9, 10],  # rank 3, node 1
        [10, 11],  # rank 3, node 1
    ]
    shuffled = _intra_node_chunk_shuffle(
        distributed_env=_DistributedEnv(4, 0, 2),
        num_workers=2,
        chunks_per_workers=chunks_per_workers,
        seed=42,
        current_epoch=2,
    )
    assert len(shuffled) == len(set(shuffled))
    assert set(shuffled) == set(range(12))
    assert set(shuffled[:6]) == set(range(6))
    assert set(shuffled[6:]) == set(range(6, 12))


def test_group_chunks_by_nodes():
    # 1 node x 1 processes x 2 workers
    chunks_per_workers = [[0, 1], [2, 3]]
    result = _group_chunks_by_nodes(chunks_per_workers, world_size=1, num_nodes=1, num_workers_per_process=2)
    expected = [[0, 1, 2, 3]]
    assert result == expected

    # 1 node x 2 processes x 2 workers
    chunks_per_workers = [
        [0, 1],  # rank 0, node 0, worker 0
        [2, 3],  # rank 0, node 0, worker 1
        [4, 5],  # rank 1, node 0, worker 0
        [6, 7],  # rank 1, node 0, worker 1
    ]
    result = _group_chunks_by_nodes(chunks_per_workers, world_size=2, num_nodes=1, num_workers_per_process=2)
    expected = [[0, 1, 2, 3, 4, 5, 6, 7]]
    assert result == expected

    # 2 nodes x 2 processes x 2 workers
    chunks_per_workers = [
        [0, 1],  # rank 0, node 0, worker 0
        [2, 3],  # rank 0, node 0, worker 1
        [4, 5],  # rank 1, node 0, worker 0
        [6, 7],  # rank 1, node 0, worker 1
        [8, 9],  # rank 2, node 1, worker 0
        [10, 11],  # rank 2, node 1, worker 1
        [12, 13],  # rank 3, node 1, worker 0
        [14, 15],  # rank 3, node 1, worker 1
    ]
    result = _group_chunks_by_nodes(chunks_per_workers, world_size=4, num_nodes=2, num_workers_per_process=2)
    expected = [
        [0, 1, 2, 3, 4, 5, 6, 7],  # chunks in node 0
        [8, 9, 10, 11, 12, 13, 14, 15],  # chunks in node 1
    ]
    assert result == expected


def test_associate_chunks_and_intervals_to_workers():
    indexes = [0, 1, 2, 3, 4, 5, 6, 7]
    chunk_intervals = [
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 50, 50),
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(4, 1, 2),
        indexes,
        chunk_intervals,
        drop_last=True,
    )

    assert workers_chunks == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert workers_intervals == [
        [[0, 0, 50, 50], [0, 0, 50, 50]],
        [[0, 0, 50, 50], [0, 0, 50, 50]],
        [[0, 0, 50, 50], [0, 0, 50, 50]],
        [[0, 0, 50, 50], [0, 0, 50, 50]],
    ]

    chunk_intervals = [
        Interval(0, 0, 50, 50),
        Interval(0, 0, 150, 150),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 12, 12),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 27, 27),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 33, 33),
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(4, 1, 2),
        indexes,
        chunk_intervals,
        drop_last=True,
    )

    assert workers_chunks == [[0, 1], [1, 2], [2, 3, 4, 5], [5, 6, 7]]
    assert sum([interval[2] - interval[1] for interval in workers_intervals[0]]) == 105
    assert sum([interval[2] - interval[1] for interval in workers_intervals[1]]) == 105
    assert sum([interval[2] - interval[1] for interval in workers_intervals[2]]) == 105
    assert sum([interval[2] - interval[1] for interval in workers_intervals[3]]) == 105

    assert workers_intervals == [
        [[0, 0, 50, 50], [0, 0, 55, 150]],
        [[0, 55, 150, 150], [0, 0, 10, 50]],
        [[0, 10, 50, 50], [0, 0, 12, 12], [0, 0, 50, 50], [0, 0, 3, 27]],
        [[0, 3, 27, 27], [0, 0, 50, 50], [0, 0, 31, 33]],
    ]

    chunk_intervals = [
        Interval(0, 0, 5, 5),
        Interval(0, 0, 150, 150),
        Interval(0, 0, 7, 7),
        Interval(0, 0, 12, 12),
        Interval(0, 0, 4, 4),
        Interval(0, 0, 27, 27),
        Interval(0, 0, 50, 50),
        Interval(0, 0, 1, 1),
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(4, 1, 2),
        indexes,
        chunk_intervals,
        drop_last=True,
    )

    assert workers_chunks == [[0, 1], [1], [1, 2, 3, 4, 5], [5, 6, 7]]
    assert sum([interval[2] - interval[1] for interval in workers_intervals[0]]) == 64
    assert sum([interval[2] - interval[1] for interval in workers_intervals[1]]) == 64
    assert sum([interval[2] - interval[1] for interval in workers_intervals[2]]) == 64
    assert sum([interval[2] - interval[1] for interval in workers_intervals[3]]) == 64
    assert workers_intervals == [
        [[0, 0, 5, 5], [0, 0, 59, 150]],
        [[0, 59, 123, 150]],
        [[0, 123, 150, 150], [0, 0, 7, 7], [0, 0, 12, 12], [0, 0, 4, 4], [0, 0, 14, 27]],
        [[0, 14, 27, 27], [0, 0, 50, 50], [0, 0, 1, 1]],
    ]

    chunk_intervals = [
        Interval(0, 0, 6, 6),
        Interval(0, 0, 6, 6),
        Interval(0, 0, 6, 6),
        Interval(0, 0, 6, 6),
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(1, 0, 1), range(0, 4), chunk_intervals, False, 8, 6
    )

    assert workers_intervals == [[[0, 0, 6, 6]], [[0, 0, 6, 6]], [[0, 0, 6, 6]], [[0, 0, 6, 6]], [], [], [], []]
    assert workers_chunks == [[0], [1], [2], [3], [], [], [], []]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(2, 0, 1), range(0, 4), chunk_intervals, False, 8, 6
    )

    assert workers_chunks == [[0], [1], [], [], [], [], [], [], [2], [3], [], [], [], [], [], []]
    assert workers_intervals == [
        [[0, 0, 6, 6]],
        [[0, 0, 6, 6]],
        [],
        [],
        [],
        [],
        [],
        [],
        [[0, 0, 6, 6]],
        [[0, 0, 6, 6]],
        [],
        [],
        [],
        [],
        [],
        [],
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(1, 0, 1), range(0, 4), chunk_intervals, False, 2, 8
    )
    assert workers_chunks == [[0, 1, 2], [2, 3]]
    assert workers_intervals == [[[0, 0, 6, 6], [0, 0, 6, 6], [0, 0, 4, 6]], [[0, 4, 6, 6], [0, 0, 6, 6]]]

    chunk_intervals = [
        Interval(0, 0, 6, 6),
        Interval(0, 0, 7, 7),
        Interval(0, 0, 6, 6),
        Interval(0, 0, 7, 8),
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(2, 0, 1), range(0, 4), chunk_intervals, False, 8, 6
    )

    assert sum([y[2] - y[1] for x in workers_intervals for y in x]) == 26
    assert workers_chunks == [[0], [1], [], [], [], [], [], [], [1, 2], [2, 3], [3], [], [], [], [], []]
    assert workers_intervals == [
        [[0, 0, 6, 6]],
        [[0, 0, 6, 7]],
        [],
        [],
        [],
        [],
        [],
        [],
        [[0, 6, 7, 7], [0, 0, 5, 6]],
        [[0, 5, 6, 6], [0, 0, 5, 8]],
        [[0, 5, 7, 8]],
        [],
        [],
        [],
        [],
        [],
    ]

    workers_chunks, workers_intervals = _associate_chunks_and_intervals_to_workers(
        _DistributedEnv(2, 0, 1), range(0, 4), chunk_intervals, True, 8, 6
    )

    assert sum([y[2] - y[1] for x in workers_intervals for y in x]) == 24
    assert workers_chunks == [[0], [1], [], [], [], [], [], [], [1, 2], [2, 3], [], [], [], [], [], []]
    assert workers_intervals == [
        [[0, 0, 6, 6]],
        [[0, 0, 6, 7]],
        [],
        [],
        [],
        [],
        [],
        [],
        [[0, 6, 7, 7], [0, 0, 5, 6]],
        [[0, 5, 6, 6], [0, 0, 5, 8]],
        [],
        [],
        [],
        [],
        [],
        [],
    ]


def test_get_shared_chunks():
    assert _get_shared_chunks([]) == {}
    assert _get_shared_chunks([[0]]) == {}
    assert _get_shared_chunks([[0], [1]]) == {}
    assert _get_shared_chunks([[0], [0, 1]]) == {0: [0, 1]}  # chunk 0 is shared by worker 0 and 1
    assert _get_shared_chunks([[0, 1], [1]]) == {1: [0, 1]}  # chunk 1 is shared by worker 0 and 1
    assert _get_shared_chunks([[2], [0, 1], [2, 3]]) == {2: [0, 2]}
    assert _get_shared_chunks([[2], [0, 1], [2, 3], [1, 4], [1]]) == {1: [1, 3, 4], 2: [0, 2]}


def test_find_chunks_per_workers_on_which_to_skip_deletion():
    # world size = 1, single worker
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=1,
        batch_size=1,
        workers_chunks=[[0]],
        workers_intervals=[[(0, 0, 50, 50)]],
    )
    assert chunks_to_disable == {}

    # world size = 1, multiple workers, no shared chunks
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=2,
        batch_size=5,
        workers_chunks=[[0], [1]],
        workers_intervals=[[(0, 0, 50, 50)], [(0, 0, 50, 50)]],
    )
    assert chunks_to_disable == {}

    # world size = 1, 2 workers sharing one chunk
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=2,
        batch_size=5,
        workers_chunks=[[0, 1], [1, 2]],
        workers_intervals=[[(0, 0, 50, 50), (0, 0, 25, 50)], [(0, 25, 50, 50), (0, 0, 50, 50)]],
    )
    assert chunks_to_disable == {1: [1]}

    # world size = 1, 2 workers sharing one chunk, different sizes with remainders to next chunk
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=2,
        batch_size=25,
        workers_chunks=[[0, 1], [1, 2]],
        workers_intervals=[[(0, 0, 70, 100), (0, 0, 55, 100)], [(0, 0, 105, 50), (0, 0, 55, 100)]],
    )
    assert chunks_to_disable == {1: [0]}

    # world size = 1, 4 workers sharing one chunk
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=4,
        batch_size=5,
        workers_chunks=[[0], [0], [0], [0]],
        workers_intervals=[[(0, 0, 50, 50)], [(0, 50, 100, 50)], [(0, 100, 150, 50)], [(0, 150, 200, 50)]],
    )
    assert chunks_to_disable == {0: [0, 1, 2]}

    # world size = 1, 4 workers sharing one chunk, different size
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=4,
        batch_size=5,
        workers_chunks=[[0], [0], [0], [0]],
        workers_intervals=[[(0, 0, 50, 50)], [(0, 50, 95, 50)], [(0, 95, 150, 50)], [(0, 150, 200, 50)]],
    )
    assert chunks_to_disable == {0: [0, 1, 3]}

    # world size 2, 2 workers per rank, varying batch size
    for batch_size in range(1, 7):
        chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
            num_workers=2,
            batch_size=batch_size,
            workers_chunks=[[0], [0], [0], [0]],
            workers_intervals=[
                [(0, 0, 50, 50)],
                [(0, 50, 95, 50)],
                [(0, 95, 145, 50)],
                [(0, 145, 205, 50)],  # last to access chunk 0
            ],
        )
        assert chunks_to_disable == {0: [0, 1, 2]}

    # world size 2, 2 workers per rank, sharing multiple chunks
    chunks_to_disable = _find_chunks_per_workers_on_which_to_skip_deletion(
        num_workers=2,
        batch_size=5,
        workers_chunks=[[0, 1], [3, 4], [1, 2], [4, 5]],
        workers_intervals=[
            [(0, 0, 50, 50), (0, 0, 50, 50)],
            [(0, 0, 50, 50), (0, 0, 50, 50)],
            [(0, 50, 100, 100), (0, 0, 50, 50)],
            [(0, 50, 100, 100), (0, 0, 50, 50)],
        ],
    )
    assert chunks_to_disable == {1: [2], 4: [3]}


def test_aggregate_shared_chunks_per_rank():
    # world size = 1, num workers per rank = 1
    num_workers = 1
    shared_chunks = {0: [0], 1: [0], 2: [0]}  # 3 chunks shared by 1 worker
    expected = {0: {0: [0]}, 1: {0: [0]}, 2: {0: [0]}}
    assert _aggregate_shared_chunks_per_rank(shared_chunks, num_workers) == expected

    # world size = 1, num workers per rank = 2
    num_workers = 2
    shared_chunks = {0: [0, 1], 1: [0, 1], 2: [0]}  # 3 chunks shared by 2 workers
    expected = {0: {0: [0, 1]}, 1: {0: [0, 1]}, 2: {0: [0]}}
    assert _aggregate_shared_chunks_per_rank(shared_chunks, num_workers) == expected

    # world size = 4, num workers per rank = 2
    num_workers = 2
    shared_chunks = {0: [0, 2], 1: [1, 3], 2: [2, 3]}  # 3 chunks distributed among 2 * 2 workers
    expected = {0: {0: [0], 1: [2]}, 1: {0: [1], 1: [3]}, 2: {1: [2, 3]}}
    assert _aggregate_shared_chunks_per_rank(shared_chunks, num_workers) == expected


def test_map_node_worker_rank_to_chunk_indexes_to_not_delete():
    chunks_to_workers = {10: [2, 3, 4], 20: [1, 2, 3], 30: [3, 4], 40: [4, 5, 6]}
    workers_to_chunks = _map_node_worker_rank_to_chunk_indexes_to_not_delete(chunks_to_workers)
    assert workers_to_chunks == {1: [20], 2: [10, 20], 3: [10, 20, 30], 4: [10, 30, 40], 5: [40], 6: [40]}


def test_window_shuffle_identity_and_locality():
    rng = np.random.RandomState(0)
    items = list(range(64))
    assert _window_shuffle(items, window=1, rng=rng) == items
    shuffled = _window_shuffle(items, window=8, rng=np.random.RandomState(0))
    assert sorted(shuffled) == items
    assert shuffled != items
    jumps = [abs(shuffled[i] - shuffled[i - 1]) for i in range(1, len(shuffled))]
    full = list(np.random.RandomState(0).permutation(items))
    full_jumps = [abs(full[i] - full[i - 1]) for i in range(1, len(full))]
    assert sum(jumps) / len(jumps) < sum(full_jumps) / len(full_jumps)


def test_window_shuffle_chunks_keeps_worker_sets():
    chunks = [list(range(0, 20)), list(range(20, 40))]
    intervals = [[[0, 0, 1, 1]] * 20, [[0, 0, 1, 1]] * 20]
    new_chunks, new_intervals = _window_shuffle_chunks_and_intervals(
        chunks, intervals, seed=42, current_epoch=1, window=8
    )
    assert set(new_chunks[0]) == set(chunks[0])
    assert set(new_chunks[1]) == set(chunks[1])
    assert new_chunks[0] != chunks[0]
    epoch2, _ = _window_shuffle_chunks_and_intervals(chunks, intervals, seed=42, current_epoch=2, window=8)
    assert epoch2[0] != new_chunks[0]
    for worker_chunks, worker_intervals in zip(new_chunks, new_intervals):
        assert len(worker_chunks) == len(worker_intervals)


def test_window_shuffle_item_order_is_local():
    from litdata.streaming.shuffle import WindowShuffle

    shuffler = WindowShuffle(cache=object(), seed=42, drop_last=False, window=8)  # type: ignore[arg-type]
    order = shuffler(np.arange(64), num_chunks=1, current_epoch=1, chunk_index=0)
    assert sorted(order) == list(range(64))
    assert order != list(range(64))
    jumps = [abs(order[i] - order[i - 1]) for i in range(1, len(order))]
    full = list(np.random.RandomState(42).permutation(64))
    full_jumps = [abs(full[i] - full[i - 1]) for i in range(1, len(full))]
    assert sum(jumps) / len(jumps) < sum(full_jumps) / len(full_jumps)


def test_associate_whole_chunks_never_shares():
    indexes = list(range(8))
    chunk_intervals = [Interval(0, 0, 50, 50) for _ in range(8)]
    workers_chunks, workers_intervals = _associate_whole_chunks_to_workers(
        _DistributedEnv(4, 0, 1),
        indexes,
        chunk_intervals,
        drop_last=True,
        num_workers=1,
        batch_size=1,
    )
    assert workers_chunks == [[0, 1], [2, 3], [4, 5], [6, 7]]
    seen: list[int] = []
    for chunks in workers_chunks:
        seen.extend(chunks)
        assert len(chunks) == len(set(chunks))
    assert sorted(seen) == indexes
    lengths = [sum(iv[2] - iv[1] for iv in ivs) for ivs in workers_intervals]
    assert lengths == [100, 100, 100, 100]


def test_associate_whole_chunks_large_tail_goes_to_next_worker():
    indexes = [0, 1, 2, 3]
    chunk_intervals = [
        Interval(0, 0, 10, 10),
        Interval(0, 0, 10, 10),
        Interval(0, 0, 10, 10),
        Interval(0, 0, 100, 100),
    ]
    workers_chunks, _ = _associate_whole_chunks_to_workers(
        _DistributedEnv(2, 0, 1), indexes, chunk_intervals, drop_last=False
    )
    assert set(workers_chunks[0]).isdisjoint(workers_chunks[1])
    assert set(workers_chunks[0]) | set(workers_chunks[1]) == set(indexes)
    assert 3 in workers_chunks[1]


def test_associate_within_nodes_keeps_chunks_on_the_node():
    env = _DistributedEnv(4, 0, 2)
    per_node = [[0, 1, 2, 3], [4, 5, 6, 7]]
    intervals = [{i: [0, 0, 10, 10] for i in chunk_indexes} for chunk_indexes in per_node]
    workers_chunks, _ = _associate_within_nodes(env, per_node, intervals, drop_last=True, num_workers=1, batch_size=1)
    assert set(workers_chunks[0] + workers_chunks[1]) == {0, 1, 2, 3}
    assert set(workers_chunks[2] + workers_chunks[3]) == {4, 5, 6, 7}


def test_node_shard_fits_in_cache():
    from litdata.utilities.shuffle import node_shard_fits_in_cache

    assert node_shard_fits_in_cache(10, None)
    assert node_shard_fits_in_cache(10, 0)
    assert node_shard_fits_in_cache(10, 10)
    assert not node_shard_fits_in_cache(11, 10)


class _FakeShuffleCache:
    def __init__(self, n: int = 16, items: int = 10, chunk_bytes: int = 100, max_cache: int = 10**12):
        self._intervals = [Interval(0, 0, items, items) for _ in range(n)]
        self._reader = type(
            "R",
            (),
            {
                "_config": type("C", (), {"_chunks": [{"chunk_bytes": chunk_bytes} for _ in range(n)]})(),
                "_max_cache_size": max_cache,
            },
        )()

    def get_chunk_intervals(self):
        return self._intervals


def test_full_shuffle_items_stay_in_decode_window(monkeypatch):
    from litdata.streaming.shuffle import FullShuffle, item_shuffle_window
    from litdata.utilities.shuffle import _block_shuffle

    monkeypatch.delenv("LITDATA_ITEM_SHUFFLE_WINDOW", raising=False)
    assert item_shuffle_window() == 256
    items = list(range(1024))
    blocked = _block_shuffle(items, 256, np.random.RandomState(0))
    assert sorted(blocked) == items
    starts = [(min(blocked[i : i + 256]) // 256) * 256 for i in range(0, 1024, 256)]
    assert sorted(starts) == [0, 256, 512, 768]
    assert starts != [0, 256, 512, 768]
    for offset, start in zip(range(0, 1024, 256), starts):
        block = blocked[offset : offset + 256]
        assert sorted(block) == list(range(start, start + 256))
        assert block != list(range(start, start + 256))

    shuffler = FullShuffle(cache=object(), seed=42, drop_last=False)  # type: ignore[arg-type]
    order = shuffler(np.arange(1024), num_chunks=1, current_epoch=1, chunk_index=0)
    assert sorted(order) == items
    order_starts = [(min(order[i : i + 256]) // 256) * 256 for i in range(0, 1024, 256)]
    assert sorted(order_starts) == [0, 256, 512, 768]
    assert order_starts != [0, 256, 512, 768]

    monkeypatch.setenv("LITDATA_ITEM_SHUFFLE_WINDOW", "0")
    assert item_shuffle_window() == 0
    env_full = FullShuffle(cache=object(), seed=42, drop_last=False)  # type: ignore[arg-type]
    scattered = env_full(np.arange(1024), num_chunks=1, current_epoch=1, chunk_index=0)
    assert sorted(scattered[:256]) != list(range(256))

    pinned = FullShuffle(cache=object(), seed=42, drop_last=False, item_window=64)  # type: ignore[arg-type]
    assert pinned.item_window == 64
    order64 = pinned(np.arange(256), num_chunks=1, current_epoch=1, chunk_index=0)
    starts = [(min(order64[i : i + 64]) // 64) * 64 for i in range(0, 256, 64)]
    assert sorted(starts) == [0, 64, 128, 192]


def test_full_shuffle_keeps_node_shard_when_it_fits():
    from litdata.streaming.shuffle import FullShuffle

    cache = _FakeShuffleCache(max_cache=10**12)
    shuffler = FullShuffle(cache, seed=42, drop_last=True)  # type: ignore[arg-type]
    env = _DistributedEnv(4, 0, 2)
    e1, _ = shuffler.get_chunks_and_intervals_per_workers(env, 1, 1, 1)
    e2, _ = shuffler.get_chunks_and_intervals_per_workers(env, 1, 1, 2)
    assert shuffler.node_shard_fits
    assert set(e1[0] + e1[1]) == set(e2[0] + e2[1])
    assert set(e1[2] + e1[3]) == set(e2[2] + e2[3])
    assert set(e2[0] + e2[1]).isdisjoint(set(e2[2] + e2[3]))


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("num_workers", [1, 2])
@pytest.mark.parametrize(("world_size", "num_nodes"), [(3, 3), (4, 2), (6, 3)])
def test_full_shuffle_kept_node_shard_is_even_and_disjoint(world_size, num_nodes, num_workers, drop_last):
    """Chunks split across nodes must not be read twice, and every rank needs the same number of batches."""
    from litdata.streaming.shuffle import FullShuffle

    # 160 items don't divide evenly, so some chunks are split across nodes and some items are left over.
    batch_size = 3
    num_items = 160
    shuffler = FullShuffle(_FakeShuffleCache(), seed=42, drop_last=drop_last)  # type: ignore[arg-type]
    env = _DistributedEnv(world_size, 0, num_nodes)
    batches_per_rank = num_items // batch_size // world_size

    dropped = []
    for epoch in range(1, 5):
        workers_chunks, workers_intervals = shuffler.get_chunks_and_intervals_per_workers(
            env, num_workers, batch_size, epoch
        )
        assert shuffler.node_shard_fits
        items = [
            [(chunk, i) for chunk, interval in zip(chunks, intervals) for i in range(interval[1], interval[2])]
            for chunks, intervals in zip(workers_chunks, workers_intervals)
        ]
        items_per_rank = [
            sum(len(worker_items) for worker_items in items[rank * num_workers : (rank + 1) * num_workers])
            for rank in range(world_size)
        ]
        expected = [batches_per_rank * batch_size] * world_size
        if not drop_last:
            expected[-1] += num_items - sum(expected)
        assert items_per_rank == expected

        seen = {item for worker_items in items for item in worker_items}
        assert len(seen) == sum(items_per_rank)
        dropped.append({(chunk, i) for chunk in range(16) for i in range(10)} - seen)

    if drop_last:
        assert not set.intersection(*dropped)


def test_full_shuffle_reschedules_globally_when_shard_does_not_fit():
    from litdata.streaming.shuffle import FullShuffle

    cache = _FakeShuffleCache(max_cache=1)
    shuffler = FullShuffle(cache, seed=42, drop_last=True)  # type: ignore[arg-type]
    env = _DistributedEnv(4, 0, 2)
    e1, _ = shuffler.get_chunks_and_intervals_per_workers(env, 1, 1, 1)
    e2, _ = shuffler.get_chunks_and_intervals_per_workers(env, 1, 1, 2)
    assert not shuffler.node_shard_fits
    assert set(e1[0] + e1[1]) != set(e2[0] + e2[1])
