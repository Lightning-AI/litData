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
from pathlib import Path

import pytest
import torch

from litdata import train_test_split
from litdata.ldv2 import DatasetRepo
from litdata.streaming import StreamingDataLoader, StreamingDataset
from litdata.streaming.item_loader import TokensLoader


def _make_var_tokens_dataset(path: Path) -> None:
    # Creates 3 separate chunks via chunk_bytes limit:
    # chunk 0: 10 tokens [0..9]
    # chunk 1: 13 tokens [10..22]
    # chunk 2: 3 tokens  [23..25] (shorter than block_size=4 -> 0 windows)
    rows = [
        {"tokens": torch.arange(0, 4, dtype=torch.int32).reshape(1, 4)},
        {"tokens": torch.arange(4, 10, dtype=torch.int32).reshape(1, 6)},
        {"tokens": torch.arange(10, 17, dtype=torch.int32).reshape(1, 7)},
        {"tokens": torch.arange(17, 23, dtype=torch.int32).reshape(1, 6)},
        {"tokens": torch.arange(23, 26, dtype=torch.int32).reshape(1, 3)},
    ]
    repo = DatasetRepo.create(str(path))
    with repo.branch("main").transaction() as tx:
        tx.append(rows[:2], chunk_bytes=1024)
    with repo.branch("main").transaction() as tx:
        tx.append(rows[2:4], chunk_bytes=1024)
    with repo.branch("main").transaction() as tx:
        tx.append(rows[4:], chunk_bytes=1024)


@pytest.mark.parametrize(("stride", "starts"), [(2, [0, 2, 4, 6]), (4, [0, 4]), (6, [0, 6])])
def test_ldv2_fixed_tokens_loader_stride(tmp_path: Path, stride: int, starts: list[int]) -> None:
    out = tmp_path / f"fixed_stride_{stride}"
    repo = DatasetRepo.create(str(out))
    with repo.branch("main").transaction() as tx:
        for i in range(3):
            tx.append({"tokens": torch.arange(i * 10, (i + 1) * 10, dtype=torch.int64).reshape(1, 10)})

    loader = TokensLoader(4, stride=stride)
    ds = StreamingDataset(str(out), item_loader=loader, shuffle=False)
    expected = [list(range(offset + s, offset + s + 4)) for offset in (0, 10, 20) for s in starts]

    assert len(ds) == len(expected)
    assert [ds[i].tolist() for i in range(len(ds))] == expected
    assert [w.tolist() for w in ds] == expected

    dl_multi = StreamingDataLoader(
        StreamingDataset(str(out), item_loader=TokensLoader(4, stride=stride), shuffle=False),
        batch_size=3,
        num_workers=2,
    )
    got_multi = [row for batch in dl_multi for row in batch.tolist()]
    assert sorted(got_multi) == sorted(expected)


def test_ldv2_fixed_block_matching_shape_with_non_default_stride(tmp_path: Path) -> None:
    out = tmp_path / "fixed_matching_shape"
    repo = DatasetRepo.create(str(out))
    with repo.branch("main").transaction() as tx:
        tx.append({"tokens": torch.arange(0, 12, dtype=torch.int64).reshape(3, 4)})

    ds = StreamingDataset(str(out), item_loader=TokensLoader(block_size=4, stride=2), shuffle=False)
    expected = [list(range(s, s + 4)) for s in (0, 2, 4, 6, 8)]
    assert len(ds) == len(expected)
    assert [w.tolist() for w in ds] == expected

    dl = StreamingDataLoader(
        StreamingDataset(str(out), item_loader=TokensLoader(block_size=4, stride=2), shuffle=False),
        batch_size=2,
        num_workers=2,
    )
    got = [row for batch in dl for row in batch.tolist()]
    assert sorted(got) == sorted(expected)


@pytest.mark.parametrize(
    ("stride", "starts_per_chunk"),
    [
        (2, ([0, 2, 4, 6], [0, 2, 4, 6, 8], [])),
        (4, ([0, 4], [0, 4, 8], [])),
        (6, ([0, 6], [0, 6], [])),
    ],
)
def test_ldv2_var_tokens_loader_stride(
    tmp_path: Path, stride: int, starts_per_chunk: tuple[list[int], list[int], list[int]]
) -> None:
    out = tmp_path / f"var_stride_{stride}"
    _make_var_tokens_dataset(out)

    expected = [
        list(range(offset + s, offset + s + 4)) for offset, starts in zip((0, 10, 23), starts_per_chunk) for s in starts
    ]
    ds = StreamingDataset(str(out), item_loader=TokensLoader(4, stride=stride), shuffle=False)
    assert len(ds) == len(expected)
    assert [ds[i].tolist() for i in range(len(ds))] == expected
    assert [w.tolist() for w in ds] == expected

    dl = StreamingDataLoader(
        StreamingDataset(str(out), item_loader=TokensLoader(4, stride=stride), shuffle=False),
        batch_size=3,
        num_workers=2,
    )
    got = [row for batch in dl for row in batch.tolist()]
    assert sorted(got) == sorted(expected)

    dl_thread = StreamingDataLoader(
        StreamingDataset(str(out), item_loader=TokensLoader(4, stride=stride), shuffle=False),
        batch_size=3,
        num_workers=2,
        backend="thread",
    )
    got_thread = [row for batch in dl_thread for row in batch.tolist()]
    assert sorted(got_thread) == sorted(expected)


def test_ldv2_tokens_loader_stride_subsample_and_split(tmp_path: Path) -> None:
    out = tmp_path / "var_subsample_split"
    _make_var_tokens_dataset(out)

    full_ds = StreamingDataset(str(out), item_loader=TokensLoader(4, stride=2), shuffle=False)
    full_windows = [w.tolist() for w in full_ds]
    assert len(full_windows) == 9

    sub_ds = StreamingDataset(str(out), item_loader=TokensLoader(4, stride=2), shuffle=False, subsample=0.5)
    assert len(sub_ds) == len(full_windows) // 2
    assert [w.tolist() for w in sub_ds] == full_windows[: len(sub_ds)]

    train_ds, val_ds = train_test_split(full_ds, splits=[0.75, 0.25], shuffle=False)
    split_windows = [w.tolist() for w in train_ds] + [w.tolist() for w in val_ds]
    assert len(split_windows) <= len(full_windows)
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert split_windows == full_windows[: len(split_windows)]
