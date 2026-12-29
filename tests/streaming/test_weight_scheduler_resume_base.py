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

from __future__ import annotations

import json

import pytest

from litdata.streaming.cache import Cache
from litdata.streaming.combined import CombinedStreamingDataset
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.weight_scheduler import (
    CooldownWeightScheduler,
    CosineAnnealingWeightScheduler,
    LambdaWeightScheduler,
    LinearWeightScheduler,
    MultiStepWeightScheduler,
    SequentialWeightScheduler,
)


@pytest.mark.parametrize("kind", ["linear", "cosine", "cooldown", "multistep", "sequential"])
@pytest.mark.parametrize("restore_order", ["constructed_after_load", "attached_before_load", "standalone"])
@pytest.mark.parametrize("partial", [True, False])
def test_scheduler_resume_uses_original_base(tmp_path, kind, restore_order, partial):
    """A checkpoint must preserve subsequent mixture weights, not only the checkpoint step."""
    paths = {}
    for source_id, name in enumerate(("a", "b", "c")):
        path = tmp_path / name
        path.mkdir()
        cache = Cache(input_dir=str(path), chunk_size=8)
        for i in range(32):
            cache[i] = {"id": source_id * 100 + i}
        cache.done()
        cache.merge()
        paths[name] = path

    def build():
        ds = CombinedStreamingDataset(
            {name: StreamingDataset(str(path)) for name, path in paths.items()},
            weights={"a": 0.8, "b": 0.1, "c": 0.1},
            num_lanes=4,
            world_size=1,
            global_rank=0,
        )
        return ds, StreamingDataLoader(ds, batch_size=2, num_workers=0, backend="thread")

    end = {"b": 0.8} if partial else [0.1, 0.8, 0.1]
    start = None if partial else [0.8, 0.1, 0.1]

    def scheduler(target):
        if kind == "linear":
            return LinearWeightScheduler(target, end, total_iters=12, start_weights=start)
        if kind == "cosine":
            return CosineAnnealingWeightScheduler(target, end, T_max=12, start_weights=start)
        if kind == "cooldown":
            return CooldownWeightScheduler(target, end, start_step=1, end_step=12, start_weights=start)
        if kind == "multistep":
            milestones = {12: end} if partial else {0: start, 12: end}
            return MultiStepWeightScheduler(target, milestones, interpolation="linear")
        return SequentialWeightScheduler(
            target,
            [
                LinearWeightScheduler(target, end, total_iters=6, start_weights=start, attach=False),
                CosineAnnealingWeightScheduler(target, end, T_max=6, start_weights=start, attach=False),
            ],
            milestones=[6],
        )

    ds1, loader1 = build()
    ds2, loader2 = build()
    try:
        original = scheduler(loader1)
        for step, _ in enumerate(loader1):
            original.step()
            if step == 3:
                break
        loader_state = json.loads(json.dumps(loader1.state_dict()))
        scheduler_state = json.loads(json.dumps(original.state_dict()))
        if restore_order == "constructed_after_load":
            loader2.load_state_dict(loader_state)
            restored = scheduler(loader2)
        elif restore_order == "attached_before_load":
            restored = scheduler(loader2)
            loader2.load_state_dict(loader_state)
        else:
            # Standalone restore to a target whose current weights differ from the original base.
            ds2.set_weights(original.get_last_weights_list())
            restored = scheduler(loader2)
            restored.load_state_dict(scheduler_state)

        assert restored.last_step == original.last_step == 4
        assert restored.get_last_weights_list() == pytest.approx(original.get_last_weights_list(), abs=1e-12)
        for t in (5, 6, 7, 10, 12, 14):
            assert restored.step(t) == pytest.approx(original.step(t), abs=1e-12)
            assert ds2.target_token_weights == pytest.approx(ds1.target_token_weights, abs=1e-12)
    finally:
        for loader in (loader1, loader2):
            if hasattr(loader, "close"):
                loader.close()
        ds1.close()
        ds2.close()


@pytest.mark.parametrize("bad_base", [[1.0], [1.0, 2.0, 3.0]])
def test_sequential_rejects_wrong_child_base_length(bad_base):
    class Target:
        target_token_weights = (0.2, 0.8)

        def set_weights(self, weights):
            self.target_token_weights = weights

    target = Target()
    child = LambdaWeightScheduler(target, lambda _: [0.2, 0.8], attach=False)
    scheduler = SequentialWeightScheduler(target, [child], [], attach=False)
    state = scheduler.state_dict()
    state["extra"]["children"][0]["base_weights"] = bad_base

    with pytest.raises(ValueError, match="base weights, expected 2"):
        scheduler.load_state_dict(state)
    assert child.base_weights == [0.2, 0.8]
