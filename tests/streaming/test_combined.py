import json
import os
import sys
from copy import deepcopy
from itertools import islice
from unittest.mock import ANY, MagicMock

import numpy as np
import pytest
import torch
from torch.utils.data import IterableDataset
from torch.utils.data.dataloader import DataLoader

from litdata.streaming.cache import Cache
from litdata.streaming.combined import CombinedStreamingDataset
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import Dir, StreamingDataset
from litdata.utilities.env import _DistributedEnv


class TestCombinedStreamingDataset(CombinedStreamingDataset):
    def _check_datasets(self, datasets) -> None:
        pass

    def reset_state_dict(self):
        pass


def test_combined_dataset_num_samples_yield():
    dataset = TestCombinedStreamingDataset(
        [range(10), range(0, -10, -1)], 42, weights=(0.5, 0.5), iterate_over_all=False
    )
    dataset_iter = iter(dataset)

    data = list(dataset_iter)
    assert data == [0, 0, 1, 2, -1, -2, -3, 3, 4, 5, 6, -4, 7, 8, -5, -6, 9, -7, -8]

    dataset = TestCombinedStreamingDataset(
        [range(10), range(0, -10, -1)], 37, weights=(0.5, 0.5), iterate_over_all=False
    )
    dataset_iter = iter(dataset)

    data = list(dataset_iter)
    assert data == [0, 0, -1, -2, -3, -4, -5, 1, -6, 2, -7, -8, 3, 4, -9, 5]

    dataset = TestCombinedStreamingDataset(
        [range(10), range(0, -10, -1)], 23, weights=(0.5, 0.5), iterate_over_all=False
    )
    dataset_iter = iter(dataset)

    data = [next(dataset_iter) for _ in range(5)]
    assert data == [0, -1, -2, 0, -3]
    assert dataset._iterator._num_samples_yielded == [1, 4]
    assert next(dataset_iter) == 1
    assert dataset._iterator._num_samples_yielded == [2, 4]


class Range:
    def __init__(self, start, end, step=1):
        self.values = list(range(start, end, step))

    def set_epoch(self, epoch):
        self.values = np.random.RandomState([42, epoch]).permutation(self.values).tolist()

    def __iter__(self):
        yield from self.values

    def __len__(self):
        return len(self.values)


def test_combined_dataset_iterate_over_all_4_datasets():
    dataset = TestCombinedStreamingDataset(
        [Range(0, 10), Range(10, 20), Range(20, 30), Range(30, 40)], 42, iterate_over_all=True
    )
    data = []
    for i in range(2):
        dataset.set_epoch(i)
        data.append(list(dataset))

    assert len(data[0]) == 40
    assert data[0][-3:] == [11, 18, 19]
    assert data[1][-3:] == [18, 11, 12]


def test_combined_dataset_num_samples_yield_iterate_over_all():
    dataset = TestCombinedStreamingDataset([range(10), range(0, -10, -1)], 42, iterate_over_all=True)
    assert len(dataset) == 20
    samples = list(dataset)
    assert len(samples) == 20


def test_drop_last_and_shuffle():
    dataset_mock_1 = MagicMock()
    dataset_mock_2 = MagicMock()
    dataset_mock_1.__len__.return_value = 1
    dataset_mock_2.__len__.return_value = 1

    dataset = TestCombinedStreamingDataset([dataset_mock_1, dataset_mock_2], 42, iterate_over_all=True)
    StreamingDataLoader(dataset, shuffle=True, drop_last=True)

    dataset_mock_1.set_shuffle.assert_called()
    dataset_mock_2.set_shuffle.assert_called()

    dataset_mock_1.set_drop_last.assert_called()
    dataset_mock_2.set_drop_last.assert_called()

    dataset_mock_1.set_num_workers.assert_called()
    dataset_mock_2.set_num_workers.assert_called()

    dataset_mock_1.set_batch_size.assert_called()
    dataset_mock_2.set_batch_size.assert_called()


@pytest.mark.parametrize(("num_workers", "backend"), [(0, "process"), (2, "process"), (2, "thread")])
def test_weighted_combined_dataset_drops_partial_batches(prepare_combined_dataset, num_workers, backend):
    batch_size = 5

    def batch_contents(drop_last):
        streams = [StreamingDataset(path) for path in prepare_combined_dataset]
        dataset = CombinedStreamingDataset(streams, seed=42, weights=[0.2, 0.8], iterate_over_all=False)
        loader = StreamingDataLoader(
            dataset, batch_size=batch_size, num_workers=num_workers, drop_last=drop_last, backend=backend
        )
        return [batch.tolist() for batch in loader]

    batches = batch_contents(False)
    full_batches = [batch for batch in batches if len(batch) == batch_size]
    assert 0 < len(full_batches) < len(batches)
    assert batch_contents(True) == full_batches


class TestStatefulDataset:
    def __init__(self, size, step):
        self.size = size
        self.step = step
        self.counter = 0

    def __len__(self):
        return self.size

    def __iter__(self):
        self.counter = 0
        return self

    def __next__(self):
        if self.counter == self.size:
            raise StopIteration
        value = self.step * self.counter
        self.counter += 1
        return value

    def state_dict(self, *args, **kwargs):
        return {"counter": self.counter}

    def load_state_dict(self, state_dict):
        self.counter = state_dict["counter"]


def test_combined_dataset_state_dict():
    dataset = TestCombinedStreamingDataset(
        [TestStatefulDataset(10, 1), TestStatefulDataset(10, -1)],
        42,
        weights=(0.5, 0.5),
        iterate_over_all=False,
    )
    assert dataset.state_dict(0, 1) == {}
    dataset_iter = iter(dataset)
    assert dataset.state_dict(0, 1) == {"0": {"counter": 0}, "1": {"counter": 0}}

    dataset2 = TestCombinedStreamingDataset(
        [TestStatefulDataset(10, 1), TestStatefulDataset(10, -1)],
        42,
        weights=(0.5, 0.5),
        iterate_over_all=False,
    )
    assert dataset2.state_dict(0, 1) == {}

    data = []
    states = []
    for i, value in enumerate(dataset_iter):
        state = dataset.state_dict(i, 1)
        data.append(value)
        states.append(state)

    assert data == [0, 0, 1, 2, -1, -2, -3, 3, 4, 5, 6, -4, 7, 8, -5, -6, 9, -7, -8]
    assert states == [
        {"0": {"counter": 0}, "1": {"counter": 1}},
        {"0": {"counter": 1}, "1": {"counter": 1}},
        {"0": {"counter": 2}, "1": {"counter": 1}},
        {"0": {"counter": 3}, "1": {"counter": 1}},
        {"0": {"counter": 3}, "1": {"counter": 2}},
        {"0": {"counter": 3}, "1": {"counter": 3}},
        {"0": {"counter": 3}, "1": {"counter": 4}},
        {"0": {"counter": 4}, "1": {"counter": 4}},
        {"0": {"counter": 5}, "1": {"counter": 4}},
        {"0": {"counter": 6}, "1": {"counter": 4}},
        {"0": {"counter": 7}, "1": {"counter": 4}},
        {"0": {"counter": 7}, "1": {"counter": 5}},
        {"0": {"counter": 8}, "1": {"counter": 5}},
        {"0": {"counter": 9}, "1": {"counter": 5}},
        {"0": {"counter": 9}, "1": {"counter": 6}},
        {"0": {"counter": 9}, "1": {"counter": 7}},
        {"0": {"counter": 10}, "1": {"counter": 7}},
        {"0": {"counter": 10}, "1": {"counter": 8}},
        {"0": {"counter": 10}, "1": {"counter": 9}},
    ]

    dataset2 = TestCombinedStreamingDataset(
        [TestStatefulDataset(10, 1), TestStatefulDataset(10, -1)],
        42,
        weights=(0.5, 0.5),
        iterate_over_all=False,
    )
    assert dataset2.state_dict(0, 1) == {}
    dataset2_iter = iter(dataset2)

    data_2 = []
    for state in states:
        dataset.load_state_dict({"dataset": state})
        data_2.append(next(dataset2_iter))

    assert data == data_2


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1], [1]),
        ([2], [1]),
        ([2, 0.5], [0.8, 0.2]),
        ([1, 1, 1], [1 / 3, 1 / 3, 1 / 3]),
        ([0.3, 0, 0], [1.0, 0, 0]),
        (None, [1 / 3, 2 / 3]),
    ],
)
def test_combined_dataset_normalizes_weights(weights, expected):
    combined_dataset = TestCombinedStreamingDataset([[1], [2, 3]], weights=weights, iterate_over_all=False, seed=1)
    assert combined_dataset._weights == expected


class SimpleDataset(IterableDataset):
    def __init__(self, start, end):
        super().__init__()
        self._start = start
        self._end = end

    def __iter__(self):
        return iter(range(self._start, self._end))

    def state_dict(self, **kwargs):
        return kwargs

    def set_epoch(self, current_epoch):
        pass

    def set_shuffle(self, _):
        pass

    def set_drop_last(self, _):
        pass

    def set_batch_size(self, _):
        pass

    def set_num_workers(self, _):
        pass


def test_combined_dataset():
    dataset1 = SimpleDataset(0, 10)
    dataset2 = SimpleDataset(10, 20)
    dataset = TestCombinedStreamingDataset(
        datasets=[dataset1, dataset2], weights=[1.0, 0.0], iterate_over_all=False, seed=12345
    )

    res = list(dataset)
    assert res == list(range(0, 10))

    dataset1 = SimpleDataset(0, 10)
    dataset2 = SimpleDataset(10, 20)
    dataset = TestCombinedStreamingDataset(
        datasets=[dataset1, dataset2], weights=[0.0, 1.0], iterate_over_all=False, seed=12345
    )

    res = list(dataset)
    assert res == list(range(10, 20))

    dataset1 = SimpleDataset(0, 10)
    dataset2 = SimpleDataset(10, 20)
    dataset = TestCombinedStreamingDataset(
        datasets=[dataset1, dataset2], weights=[0.5, 0.5], iterate_over_all=False, seed=12345
    )

    res = list(dataset)
    assert 9 in res or 19 in res
    if len(res) > 10:
        assert 0 in res
        assert 10 in res

    dataset1 = SimpleDataset(0, 10)
    dataset2 = SimpleDataset(10, 20)
    dataset = TestCombinedStreamingDataset(
        datasets=[dataset1, dataset2], weights=[0.5, 0.5], iterate_over_all=False, seed=12345
    )
    dataloader = DataLoader(dataset, batch_size=2, num_workers=1)
    dataloader_iter = iter(dataloader)
    assert torch.equal(next(dataloader_iter), torch.Tensor([0, 1]))


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("num_workers", [1, 2])
def test_combined_dataset_with_per_stream_batching(tmpdir, batch_size, num_workers):
    num_of_datasets = 2
    dataset_ranges = [(0, 10), (10, 20)]
    dataset_paths = [str(tmpdir.join(f"dataset_{i}")) for i in range(num_of_datasets)]
    for dataset_path, (start, end) in zip(dataset_paths, dataset_ranges):
        os.makedirs(dataset_path)
        cache = Cache(input_dir=dataset_path, chunk_size=2)
        for i in range(start, end):
            cache[i] = i
        cache.done()
        cache.merge()

    datasets = [StreamingDataset(input_dir=str(dataset_path)) for dataset_path in dataset_paths]
    dataset = CombinedStreamingDataset(datasets=datasets, seed=12345, batching_method="per_stream")
    dataloader = StreamingDataLoader(dataset, batch_size=batch_size, num_workers=num_workers, drop_last=True)

    for batch in dataloader:
        # Ensure that the batch contains items exclusively from a single dataset
        assert all(x in range(0, 10) for x in batch) or all(x in range(10, 20) for x in batch), (
            f"Batch should contain elements from only one dataset but got {batch}"
        )


@pytest.mark.parametrize("batch_size", [1, 2])
def test_combined_dataset_with_dataloader_and_one_worker(batch_size):
    dataset1 = SimpleDataset(0, 10)
    dataset2 = SimpleDataset(10, 20)
    dataset = TestCombinedStreamingDataset(
        datasets=[dataset1, dataset2], weights=[0.5, 0.5], iterate_over_all=False, seed=12345
    )
    dataloader = StreamingDataLoader(dataset, num_workers=1, batch_size=batch_size, prefetch_factor=1)
    dataloader_iter = iter(dataloader)

    if batch_size == 2:
        assert torch.equal(next(dataloader_iter), torch.Tensor([0, 1]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([10, 2]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([3, 4]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([11, 5]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([6, 7]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([12, 8]))

    else:
        assert torch.equal(next(dataloader_iter), torch.Tensor([0]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([1]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([10]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([2]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([3]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([4]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([11]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([5]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([6]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([7]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([12]))
        assert torch.equal(next(dataloader_iter), torch.Tensor([8]))

    assert dataloader.state_dict() == {
        "dataset": {
            "0": {"num_samples_yielded": 9, "num_workers": 1, "batch_size": batch_size},
            "1": {"num_samples_yielded": 3, "num_workers": 1, "batch_size": batch_size},
        },
        "current_epoch": 1,
        "latest_worker_idx": 0,
        "num_samples_yielded": {0: [9, 3]},
    }


@pytest.mark.skipif(sys.platform == "win32", reason="too slow in CI")
def test_combined_dataset_with_dataloader_2_epochs(tmpdir):
    data_dir_1 = os.path.join(tmpdir, "data_1")
    data_dir_2 = os.path.join(tmpdir, "data_2")
    cache_dir_1 = os.path.join(tmpdir, "cache_dir_1")
    cache_dir_2 = os.path.join(tmpdir, "cache_dir_2")

    os.makedirs(data_dir_1)
    os.makedirs(data_dir_2)
    os.makedirs(cache_dir_1)
    os.makedirs(cache_dir_2)

    cache = Cache(input_dir=str(data_dir_1), chunk_size=2)

    for i in range(10):
        cache[i] = i

    cache.done()
    cache.merge()

    cache = Cache(input_dir=str(data_dir_2), chunk_size=2)

    for i in range(10):
        cache[i] = i + 5

    cache.done()
    cache.merge()

    dataset1 = StreamingDataset(input_dir=Dir(cache_dir_1, data_dir_1), shuffle=True)
    dataset2 = StreamingDataset(input_dir=Dir(cache_dir_2, data_dir_2), shuffle=True)
    dataset = CombinedStreamingDataset(
        datasets=[dataset1, dataset2], weights=[0.5, 0.5], iterate_over_all=False, seed=12345
    )
    dataloader = StreamingDataLoader(dataset, num_workers=3, batch_size=2)

    assert dataset1.current_epoch == 1
    assert dataset2.current_epoch == 1

    expected_dataset_state = {
        "dataset": {
            "0": {
                "num_samples_yielded": 0,
                "num_workers": 3,
                "batch_size": 2,
                "current_epoch": 1,
                "input_dir_path": ANY,
                "input_dir_url": ANY,
                "cache_dir_path": None,
                "item_loader": None,
                "drop_last": False,
                "seed": 42,
                "item_shuffle_window": ANY,
                "world_size": 1,
                "shuffle": True,
                "subsampled_files": ANY,
                "region_of_interest": ANY,
                "state_version": ANY,
                "sample_in_epoch": ANY,
                "num_canonical_nodes": ANY,
                "initial_world_size": ANY,
                "initial_num_workers": ANY,
                "initial_batch_size": ANY,
                "initial_num_nodes": ANY,
            },
            "1": {
                "num_samples_yielded": 0,
                "num_workers": 3,
                "batch_size": 2,
                "current_epoch": 1,
                "input_dir_path": ANY,
                "input_dir_url": ANY,
                "cache_dir_path": None,
                "item_loader": None,
                "drop_last": False,
                "seed": 42,
                "item_shuffle_window": ANY,
                "world_size": 1,
                "shuffle": True,
                "subsampled_files": ANY,
                "region_of_interest": ANY,
                "state_version": ANY,
                "sample_in_epoch": ANY,
                "num_canonical_nodes": ANY,
                "initial_world_size": ANY,
                "initial_num_workers": ANY,
                "initial_batch_size": ANY,
                "initial_num_nodes": ANY,
            },
        },
        "current_epoch": 1,
        "latest_worker_idx": 0,
        "num_samples_yielded": {},
    }
    expected_num_samples_yielded = [
        {0: [2, 0]},
        {0: [2, 0], 1: [2, 0]},
        {0: [2, 0], 1: [2, 0], 2: [2, 0]},
        {0: [3, 1], 1: [2, 0], 2: [2, 0]},
        {0: [3, 1], 1: [3, 1], 2: [2, 0]},
        {0: [3, 1], 1: [3, 1], 2: [2, 1]},
        {0: [4, 1], 1: [3, 1], 2: [2, 1]},
        {0: [4, 1], 1: [4, 1], 2: [2, 1]},
    ]
    expected_current_epoch = [1, 1, 1, 1, 1, 1, 1, 1]
    dataset_1_current_epoch = [1, 1, 1, 1, 1, 1, 1, 1]
    dataset_2_current_epoch = [1, 1, 1, 1, 1, 1, 1, 1]
    expected_latest_worker_idx = [0, 1, 2, 0, 1, 2, 0, 1]
    expected_dataset0_samples_yielded = [2, 4, 6, 7, 8, 8, 9, 10]
    expected_dataset1_samples_yielded = [0, 0, 0, 1, 2, 3, 3, 3]

    batches_1 = []

    for idx, batch in enumerate(dataloader):
        batches_1.append(batch)
        curr_state_dict = dataloader.state_dict()

        expected_dataset_state["num_samples_yielded"] = expected_num_samples_yielded[idx]
        expected_dataset_state["current_epoch"] = expected_current_epoch[idx]
        expected_dataset_state["latest_worker_idx"] = expected_latest_worker_idx[idx]
        expected_dataset_state["dataset"]["0"]["num_samples_yielded"] = expected_dataset0_samples_yielded[idx]
        expected_dataset_state["dataset"]["1"]["num_samples_yielded"] = expected_dataset1_samples_yielded[idx]
        expected_dataset_state["dataset"]["0"]["current_epoch"] = dataset_1_current_epoch[idx]
        expected_dataset_state["dataset"]["1"]["current_epoch"] = dataset_2_current_epoch[idx]

        assert curr_state_dict == expected_dataset_state

    assert dataset1.current_epoch == 1
    assert dataset2.current_epoch == 1

    saved_dataloader_state_dict = None

    batches_2 = []

    expected_num_samples_yielded = [
        {0: [2, 0]},
        {0: [2, 0], 1: [2, 0]},
        {0: [2, 0], 1: [2, 0], 2: [2, 0]},
        {0: [3, 1], 1: [2, 0], 2: [2, 0]},
        {0: [3, 1], 1: [3, 1], 2: [2, 0]},
        {0: [3, 1], 1: [3, 1], 2: [2, 1]},
        {0: [4, 1], 1: [3, 1], 2: [2, 1]},
        {0: [4, 1], 1: [4, 1], 2: [2, 1]},
    ]
    dataset_1_current_epoch = [2, 2, 2, 2, 2, 2, 2, 2]
    dataset_2_current_epoch = [2, 2, 2, 2, 2, 2, 2, 2]
    expected_current_epoch = [2, 2, 2, 2, 2, 2, 2, 2]
    expected_latest_worker_idx = [0, 1, 2, 0, 1, 2, 0, 1]
    expected_dataset0_samples_yielded = [2, 4, 6, 7, 8, 8, 9, 10]
    expected_dataset1_samples_yielded = [0, 0, 0, 1, 2, 3, 3, 3]
    for idx, batch in enumerate(dataloader):
        batches_2.append(batch)
        curr_state_dict = dataloader.state_dict()

        expected_dataset_state["num_samples_yielded"] = expected_num_samples_yielded[idx]
        expected_dataset_state["current_epoch"] = expected_current_epoch[idx]
        expected_dataset_state["latest_worker_idx"] = expected_latest_worker_idx[idx]
        expected_dataset_state["dataset"]["0"]["num_samples_yielded"] = expected_dataset0_samples_yielded[idx]
        expected_dataset_state["dataset"]["1"]["num_samples_yielded"] = expected_dataset1_samples_yielded[idx]
        expected_dataset_state["dataset"]["0"]["current_epoch"] = dataset_1_current_epoch[idx]
        expected_dataset_state["dataset"]["1"]["current_epoch"] = dataset_2_current_epoch[idx]

        assert curr_state_dict == expected_dataset_state

        if idx == 1:
            saved_dataloader_state_dict = deepcopy(curr_state_dict)

    assert dataset1.current_epoch == 2
    assert dataset2.current_epoch == 2

    assert sum(torch.equal(b1, b2) for b1, b2 in zip(batches_1, batches_2)) != len(batches_1)

    assert saved_dataloader_state_dict is not None
    dataloader.load_state_dict(saved_dataloader_state_dict)

    assert dataloader.restore

    batches_23 = []
    states_23 = []
    for batch in dataloader:
        batches_23.append(batch)
        states_23.append(dataloader.state_dict())

    assert sum(not torch.equal(b1, b2) for b1, b2 in zip(batches_2[2:], batches_23)) == 0
    assert states_23[0]["current_epoch"] == 2

    assert not dataloader.restore


def test_combined_dataset_dataloader_states_without_any_iterations(combined_dataset):
    dataloader = StreamingDataLoader(combined_dataset, batch_size=4)
    assert not dataloader.restore
    dataloader.load_state_dict(dataloader.state_dict())
    assert not dataloader.restore


@pytest.mark.timeout(120)
@pytest.mark.parametrize("num_workers", [0, 2, 4])
def test_combined_dataset_dataloader_states_complete_iterations(combined_dataset, num_workers):
    dataloader = StreamingDataLoader(combined_dataset, batch_size=4, num_workers=num_workers)
    assert len(dataloader) == 25, "Dataloader length should be 25 (50+50 items / batch size 4)"

    # Verify dataloader state after complete last iteration
    for _ in dataloader:
        assert dataloader.current_epoch == 1, "Current epoch should be 1"
        pass

    dataloader.load_state_dict(dataloader.state_dict())
    assert not dataloader.restore

    for _ in dataloader:
        assert dataloader.current_epoch == 2, "Current epoch should be 2"
        pass

    assert not dataloader.restore

    del dataloader


@pytest.mark.timeout(300)
@pytest.mark.parametrize(("num_workers", "break_at"), [(0, 10), (0, 15), (2, 15), (4, 15)])
def test_combined_dataset_dataloader_states_partial_iterations(combined_dataset, num_workers, break_at):
    # Verify dataloader state after partial last iteration
    dataloader = StreamingDataLoader(combined_dataset, batch_size=4, num_workers=num_workers)

    total_batches = len(dataloader)
    assert total_batches == 25, "Dataloader length should be 25 (100 items / batch size 4)"
    assert not dataloader.restore, "Dataloader should not be in restore state initially."

    # Partial iteration up to 'break_at'
    for batch_idx, batch in enumerate(dataloader):
        assert dataloader.current_epoch == 1, "Current epoch should be 1 during first iteration"
        if batch_idx == break_at:
            break

    assert not dataloader.restore, (
        "Dataloader should not be in restore state after partial iteration, before loading state."
    )
    dataloader.load_state_dict(dataloader.state_dict())
    assert dataloader.restore, "Dataloader should be in restore state after loading the state from a partial iteration."

    # Verify remaining batches in the first epoch
    count = 0
    for _ in dataloader:
        assert dataloader.current_epoch == 1, "Current epoch should be 1 during restore"
        count += 1
    expected_batches = total_batches - break_at - 1
    assert count >= expected_batches, (
        f"There should be at least{expected_batches} remaining batches in the first epoch."
    )
    assert not dataloader.restore, "Dataloader should not be in restore state after completing first epoch."

    # Verify batches in the second epoch
    samples_yielded = 0
    for batch in dataloader:
        assert dataloader.current_epoch == 2, "Current epoch should be 2 in the second iteration"
        samples_yielded += len(batch)
    assert samples_yielded == len(combined_dataset), "All samples should be yielded in the second epoch."


# -----------------------------------------------------------------------------
# New tests: per-dataset batch sizes with batching_method="per_stream"
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("batch_sizes", [[1, 2], [2, 3]])
def test_combined_dataset_per_dataset_batch_size(batch_sizes):
    """Validate that when individual batch sizes are provided for each inner dataset.

    The iterator respects these limits when *batching_method='per_stream'*.
    """
    # Build two trivial iterable datasets that produce easily distinguishable values
    dataset1 = SimpleDataset(0, 200)  # dataset 0 values 0-199
    dataset2 = SimpleDataset(1000, 1200)  # dataset 1 values 1000-1199

    cds = TestCombinedStreamingDataset(
        datasets=[dataset1, dataset2],
        weights=[0.5, 0.5],
        batching_method="per_stream",
        iterate_over_all=False,
        seed=123,
    )

    # Apply the per-dataset batch sizes
    cds.set_batch_size(batch_sizes)

    # Iterate a reasonable number of samples to observe several switches
    num_samples = 300
    iterator = iter(cds)

    # Helper to map value -> dataset index
    def get_ds_id(val):
        return 0 if val < 1000 else 1

    current_ds = None
    run_length = 0

    for _ in range(num_samples):
        val = next(iterator)
        ds_id = get_ds_id(val)

        if current_ds is None:
            # first sample
            current_ds = ds_id
            run_length = 1
        elif ds_id == current_ds:
            run_length += 1
        else:
            # dataset switch – verify previous run respected its quota
            assert run_length <= batch_sizes[current_ds], (
                f"Dataset {current_ds} emitted {run_length} consecutive samples (limit {batch_sizes[current_ds]})"
            )
            current_ds = ds_id
            run_length = 1

    # Final run check at loop end
    if current_ds is not None:
        assert run_length <= batch_sizes[current_ds]


@pytest.mark.skipif(sys.platform == "win32", reason="too slow in CI")
def test_combined_rejects_topology_change_on_resume(tmpdir):
    data_dir_1 = os.path.join(tmpdir, "data_1")
    data_dir_2 = os.path.join(tmpdir, "data_2")
    os.makedirs(data_dir_1)
    os.makedirs(data_dir_2)
    for path, offset in ((data_dir_1, 0), (data_dir_2, 10)):
        cache = Cache(input_dir=path, chunk_size=2)
        for i in range(8):
            cache[i] = i + offset
        cache.done()
        cache.merge()

    dataset = CombinedStreamingDataset(
        datasets=[StreamingDataset(input_dir=data_dir_1), StreamingDataset(input_dir=data_dir_2)],
        seed=12345,
        iterate_over_all=True,
    )
    loader = StreamingDataLoader(dataset, num_workers=1, batch_size=2)
    next(iter(loader))
    state = loader.state_dict()
    dataset_b = CombinedStreamingDataset(
        datasets=[StreamingDataset(input_dir=data_dir_1), StreamingDataset(input_dir=data_dir_2)],
        seed=12345,
        iterate_over_all=True,
    )
    loader_b = StreamingDataLoader(dataset_b, num_workers=4, batch_size=2)
    with pytest.raises(ValueError, match="support resume only"):
        loader_b.load_state_dict(state)


def test_combined_dataset_reset_state_dict_after_checkpoint_resume(tmpdir):
    data_dir_1 = os.path.join(tmpdir, "data_1")
    data_dir_2 = os.path.join(tmpdir, "data_2")
    os.makedirs(data_dir_1)
    os.makedirs(data_dir_2)
    for path, count, offset in ((data_dir_1, 10, 0), (data_dir_2, 12, 100)):
        cache = Cache(input_dir=path, chunk_size=2)
        for i in range(count):
            cache[i] = i + offset
        cache.done()
        cache.merge()

    def make_loader():
        dataset = CombinedStreamingDataset(
            datasets=[
                StreamingDataset(input_dir=data_dir_1, shuffle=True),
                StreamingDataset(input_dir=data_dir_2, shuffle=True),
            ],
            seed=42,
            iterate_over_all=True,
        )
        return StreamingDataLoader(dataset, num_workers=0, batch_size=2)

    # Baseline: run 2 full epochs without checkpoint resume
    ref_loader = make_loader()
    list(ref_loader)
    ref_epoch_2 = [batch.tolist() for batch in ref_loader]

    # Resumed: break mid-epoch 1, restore, finish epoch 1, then run epoch 2
    loader = make_loader()
    ckpt = None
    for idx, _ in enumerate(loader):
        if idx == 2:
            ckpt = deepcopy(loader.state_dict())
            break

    assert ckpt is not None
    loader.load_state_dict(ckpt)
    assert loader.restore

    # Finish epoch 1
    list(loader)
    assert not loader.restore

    # Epoch 2 should reset _num_samples_yielded and match the baseline epoch 2 batches and state
    resumed_epoch_2 = []
    epoch_2_mid_ckpt = None
    for idx, batch in enumerate(loader):
        resumed_epoch_2.append(batch.tolist())
        if idx == 2:
            epoch_2_mid_ckpt = deepcopy(loader.state_dict())

    assert resumed_epoch_2 == ref_epoch_2
    assert sum(loader.state_dict()["num_samples_yielded"][0]) == len(loader.dataset)

    # A mid-epoch checkpoint saved in epoch 2 must still be restorable
    assert epoch_2_mid_ckpt is not None
    loader.load_state_dict(epoch_2_mid_ckpt)
    assert loader.restore
    resumed_epoch_2_tail = [batch.tolist() for batch in loader]
    assert resumed_epoch_2_tail == ref_epoch_2[3:]


def _make_repeating_loader(tmp_path, policies, num_workers, max_repeats=None, batch_size=4, small_size=20):
    """Mix a small dataset with a 200-sample one."""
    datasets = []
    for name, count, offset in (("small", small_size, 0), ("large", 200, 1000)):
        input_dir = tmp_path / name
        if not input_dir.exists():
            cache = Cache(input_dir=str(input_dir), chunk_size=5)
            for i in range(count):
                cache[i] = i + offset
            cache.done()
            cache.merge()
        datasets.append(StreamingDataset(input_dir=str(input_dir), shuffle=True))
    dataset = CombinedStreamingDataset(
        datasets=datasets,
        weights=[0.5, 0.5],
        iterate_over_all=False,
        exhaustion_policy=policies,
        max_repeats=max_repeats,
    )
    return StreamingDataLoader(dataset, num_workers=num_workers, batch_size=batch_size, backend="thread")


@pytest.mark.parametrize(("epoch", "stops"), [(1, (16, 28)), (2, (16,))])
@pytest.mark.parametrize("policy", ["repeat", "reshuffle_on_repeat"])
@pytest.mark.parametrize("num_workers", [0, 1])
def test_combined_resume_after_a_dataset_repeated(tmp_path, num_workers, policy, epoch, stops):
    """Resuming continues the pass a repeating dataset was in, also when the resumed run is resumed again."""

    def make_loader():
        return _make_repeating_loader(tmp_path, [policy, "stop"], num_workers)

    ref_loader = make_loader()
    loader = make_loader()
    for _ in range(epoch - 1):
        list(ref_loader)
        list(loader)
    expected = [batch.tolist() for batch in ref_loader]

    batches = []
    for stop in stops:
        for batch in loader:
            batches.append(batch.tolist())
            if len(batches) == stop:
                state = deepcopy(loader.state_dict())
                break
        assert state["num_samples_yielded"][0][0] > 20
        loader = make_loader()
        loader.load_state_dict(state)
    batches.extend(batch.tolist() for batch in loader)

    assert batches == expected


@pytest.mark.parametrize("max_repeats", [1, None])
def test_combined_resume_at_the_end_of_a_pass(tmp_path, max_repeats):
    """A dataset stopped exactly at the end of a pass repeats on the next draw, unless it reached `max_repeats`."""

    def make_dataset():
        return _make_repeating_loader(tmp_path, ["reshuffle_on_repeat", "stop"], 0, [max_repeats, None]).dataset

    expected = list(make_dataset())
    small = [i for i, value in enumerate(expected) if value < 1000]
    for end in (small[19], small[39]):
        dataset = make_dataset()
        iterator = iter(dataset)
        values = [next(iterator) for _ in range(end + 1)]
        state = deepcopy(dataset.state_dict(num_workers=0, batch_size=4))

        resumed = make_dataset()
        resumed.load_state_dict(state)
        assert values + list(resumed) == expected


@pytest.mark.skipif(sys.platform == "win32", reason="too slow in CI")
@pytest.mark.parametrize(("batch_size", "stop"), [(4, 24), (64, 1)])
def test_combined_resume_repeats_with_several_workers(tmp_path, batch_size, stop):
    """Each worker continues its own pass.

    With 64 samples per batch, worker 0 reads the whole small dataset more than once before worker 1, which gets
    none of it, yields its first batch.
    """

    def make_loader():
        return _make_repeating_loader(tmp_path, "reshuffle_on_repeat", 2, batch_size=batch_size)

    # Both datasets repeat, so the loader never ends.
    expected = [batch.tolist() for batch in islice(make_loader(), stop + 20)]
    loader = make_loader()
    batches = [batch.tolist() for batch in islice(loader, stop)]

    resumed = make_loader()
    resumed.load_state_dict(loader.state_dict())
    batches.extend(batch.tolist() for batch in islice(resumed, 20))

    assert batches == expected


@pytest.mark.skipif(sys.platform == "win32", reason="too slow in CI")
@pytest.mark.parametrize("stop", [1, 2])
def test_combined_reload_state_into_a_used_loader(tmp_path, stop):
    """A used loader keeps the mixer state, which has only totals: a worker without a batch yet starts from zero."""

    def make_loader():
        return _make_repeating_loader(tmp_path, "reshuffle_on_repeat", 3)

    expected = [batch.tolist() for batch in islice(make_loader(), stop + 20)]
    loader = make_loader()
    batches = [batch.tolist() for batch in islice(loader, stop)]
    loader.load_state_dict(deepcopy(loader.state_dict()))
    batches.extend(batch.tolist() for batch in islice(loader, 20))

    assert batches == expected


@pytest.mark.parametrize("num_workers", [0, 1, 2])
def test_combined_resume_repeating_dataset_from_json_state(tmp_path, num_workers):
    """JSON turns the worker ranks into strings, a repeating dataset still continues where it was."""
    loader = _make_repeating_loader(tmp_path, ["repeat", "stop"], num_workers)
    before = [value for batch in islice(loader, 3) for value in batch.tolist() if value < 1000]
    resumed = _make_repeating_loader(tmp_path, ["repeat", "stop"], num_workers)
    resumed.load_state_dict(json.loads(json.dumps(loader.state_dict())))
    after = [value for batch in islice(resumed, 2) for value in batch.tolist() if value < 1000]

    assert before
    assert after
    assert not set(before) & set(after)


def test_combined_resume_repeating_dataset_without_mixer_state(tmp_path):
    """Without the counts of the mix, a repeating dataset continues from its own state."""
    dataset = _make_repeating_loader(tmp_path, ["repeat", "stop"], 0).dataset
    before = [value for value in islice(dataset, 12) if value < 1000]
    resumed = _make_repeating_loader(tmp_path, ["repeat", "stop"], 0).dataset
    resumed.load_state_dict(dataset.state_dict(num_workers=0, batch_size=4, include_mixer_state=False))
    after = [value for value in islice(resumed, 8) if value < 1000]

    assert before
    assert after
    assert not set(before) & set(after)


@pytest.mark.parametrize("rank", [0, 1])
def test_combined_resume_repeats_on_several_nodes(tmp_path, rank):
    """With two nodes, a rank reads a different number of samples in the first epoch than in later passes."""

    def make_dataset():
        dataset = _make_repeating_loader(tmp_path, "reshuffle_on_repeat", 0, batch_size=3).dataset
        for child in dataset._datasets:
            child.distributed_env = _DistributedEnv(world_size=2, global_rank=rank, num_nodes=2)
        return dataset

    expected = list(islice(make_dataset(), 100))
    dataset = make_dataset()
    values = list(islice(dataset, 60))
    resumed = make_dataset()
    resumed.load_state_dict(deepcopy(dataset.state_dict(num_workers=0, batch_size=3)))

    assert values + list(islice(resumed, 40)) == expected


@pytest.mark.parametrize("num_workers", [0, 1, 2])
def test_combined_state_after_a_json_resume(tmp_path, num_workers):
    """The state saved after a JSON resume counts each worker once."""
    policies = ["repeat", "stop"]
    loader = _make_repeating_loader(tmp_path, policies, num_workers)
    list(islice(loader, 4))
    states = []
    for load in (deepcopy, lambda state: json.loads(json.dumps(state))):
        resumed = _make_repeating_loader(tmp_path, policies, num_workers)
        resumed.load_state_dict(load(loader.state_dict()))
        list(islice(resumed, 4))
        states.append(resumed.state_dict())

    assert states[1] == states[0]


def test_combined_resume_again_after_a_failed_open(tmp_path, monkeypatch):
    """A dataset that fails to open keeps its state, so the next try still resumes."""

    def make_dataset():
        return _make_repeating_loader(tmp_path, ["repeat", "stop"], 0).dataset

    expected = list(islice(make_dataset(), 40))
    dataset = make_dataset()
    values = list(islice(dataset, 20))
    resumed = make_dataset()
    resumed.load_state_dict(deepcopy(dataset.state_dict(num_workers=0, batch_size=4)))
    with monkeypatch.context() as patch:
        patch.setattr(StreamingDataset, "_create_cache", MagicMock(side_effect=ConnectionError))
        with pytest.raises(ConnectionError):
            iter(resumed)

    assert values + list(islice(resumed, 20)) == expected


@pytest.mark.parametrize("failing_open", [1, 2, 3])
def test_combined_resume_on_several_nodes_after_a_failed_open(tmp_path, monkeypatch, failing_open):
    """The next try starts from the same epoch, whichever open of the resume failed."""

    def make_dataset():
        dataset = _make_repeating_loader(tmp_path, "reshuffle_on_repeat", 0, batch_size=3).dataset
        for child in dataset._datasets:
            child.distributed_env = _DistributedEnv(world_size=2, global_rank=0, num_nodes=2)
        return dataset

    expected = list(islice(make_dataset(), 100))
    dataset = make_dataset()
    values = list(islice(dataset, 60))
    resumed = make_dataset()
    resumed.load_state_dict(deepcopy(dataset.state_dict(num_workers=0, batch_size=3)))
    create_cache = StreamingDataset._create_cache
    opens = []

    def fail_once(self, *args, **kwargs):
        opens.append(self)
        if len(opens) == failing_open:
            raise ConnectionError
        return create_cache(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(StreamingDataset, "_create_cache", fail_once)
        with pytest.raises(ConnectionError):
            iter(resumed)

    assert values + list(islice(resumed, 40)) == expected


def test_combined_resume_repeats_with_ranks_and_workers(tmp_path, monkeypatch):
    """The last worker of the last rank resumes at the end of a pass, past the total of its rank."""

    def make_loader():
        loader = _make_repeating_loader(tmp_path, "repeat", 2, batch_size=2, small_size=7)
        for child in loader.dataset._datasets:
            child.set_drop_last(False)
        return loader

    make_loader()
    monkeypatch.setattr(_DistributedEnv, "detect", lambda: _DistributedEnv(world_size=2, global_rank=1, num_nodes=1))
    expected = [batch.tolist() for batch in islice(make_loader(), 32)]
    for stop in range(1, 13):
        loader = make_loader()
        batches = [batch.tolist() for batch in islice(loader, stop)]
        resumed = make_loader()
        resumed.load_state_dict(loader.state_dict())
        batches.extend(batch.tolist() for batch in islice(resumed, 20))
        assert batches == expected[: stop + 20], stop


def test_combined_resume_does_not_split_the_count_of_ldv2(tmp_path):
    """LDV2 has no number of samples per worker, so its count is passed on as it is."""

    def make_dataset():
        return _make_repeating_loader(tmp_path, ["repeat", "stop"], 0).dataset

    dataset = make_dataset()
    list(islice(dataset, 60))
    resumed = make_dataset()
    resumed.load_state_dict(deepcopy(dataset.state_dict(num_workers=0, batch_size=4)))
    small = resumed._datasets[0]
    small_state = small._state_dict
    assert small_state["num_samples_yielded"] > 20
    iterator = iter(resumed)

    small.load_state_dict(small_state)
    assert iterator._resume_repeating_dataset(0) is not None

    small.load_state_dict(small_state)
    small._backend = MagicMock(format_name="v2")
    assert iterator._resume_repeating_dataset(0) is None
    assert small._state_dict == small_state
