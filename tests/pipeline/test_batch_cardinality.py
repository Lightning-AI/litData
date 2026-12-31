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

import pytest

from litdata.pipeline import Pipeline


class BatchTokenizer:
    def __init__(self, delta: int) -> None:
        self.delta = delta

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(text)]

    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[list[int]]:
        encoded = [self.encode(text) for text in texts]
        if self.delta < 0:
            return encoded[:-1]
        if self.delta > 0:
            return [*encoded, [999]]
        return encoded


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("count", [1, 65])
def test_map_rejects_wrong_length_singleton_batch(delta: int, count: int) -> None:
    def transform(batch: list[int]) -> list[int]:
        result = [value + 1 for value in batch]
        if len(batch) == 1:
            return result[:-1] if delta < 0 else [*result, 999]
        return result

    pipe = Pipeline.from_dataset(list(range(count)), num_lanes=1, shuffle=False, virtual_chunk_size=count).map(
        transform, batch_input=True
    )
    with pytest.raises(ValueError, match=r"must preserve batch length \(1\)"):
        list(pipe)


def test_map_accepts_correct_length_singleton_batch() -> None:
    pipe = Pipeline.from_dataset(list(range(65)), num_lanes=1, shuffle=False, virtual_chunk_size=65).map(
        lambda batch: [value + 1 for value in batch], batch_input=True
    )
    assert list(pipe) == list(range(1, 66))


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize(("runner", "workers", "parallelism"), [("inline", 1, 1), ("thread", 2, 2)])
def test_tokenize_rejects_wrong_length_batch(delta: int, runner: str, workers: int, parallelism: int) -> None:
    pipe = Pipeline.from_dataset(
        [str(i) for i in range(12)], num_lanes=1, shuffle=False, runner=runner, num_workers=workers
    ).tokenize(BatchTokenizer(delta), add_eos=False, parallelism=parallelism)
    with pytest.raises(ValueError, match="tokenize.*must preserve batch length"):
        list(pipe)


@pytest.mark.parametrize(("runner", "workers", "parallelism"), [("inline", 1, 1), ("thread", 2, 2)])
def test_tokenize_accepts_correct_length_batch(runner: str, workers: int, parallelism: int) -> None:
    pipe = Pipeline.from_dataset(
        [str(i) for i in range(12)], num_lanes=1, shuffle=False, runner=runner, num_workers=workers
    ).tokenize(BatchTokenizer(0), add_eos=False, parallelism=parallelism)
    assert [record["input_ids"].tolist() for record in pipe] == [[i] for i in range(12)]
