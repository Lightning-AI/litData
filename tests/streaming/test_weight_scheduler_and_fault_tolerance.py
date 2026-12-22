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
import math
import os
from collections import Counter

import numpy as np
import pytest
import torch

from litdata.pipeline import Pipeline, merge_pipeline_state_dicts
from litdata.streaming.cache import Cache
from litdata.streaming.combined import CombinedStreamingDataset, WeightSchedule
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.ipc_iceoryx2 import is_iceoryx2_available
from litdata.streaming.weight_scheduler import (
    CooldownWeightScheduler,
    CosineAnnealingWeightScheduler,
    LambdaWeightScheduler,
    LinearWeightScheduler,
    LossAdaptiveWeightScheduler,
    MultiStepWeightScheduler,
    SequentialWeightScheduler,
    merge_weight_scheduler_states,
)


def _make_dataset(root: str, name: str, count: int, chunk_size: int = 8, offset: int = 0) -> str:
    path = os.path.join(root, name)
    os.makedirs(path, exist_ok=True)
    cache = Cache(input_dir=path, chunk_size=chunk_size)
    for i in range(count):
        cache[i] = {"src": name, "id": offset + i, "val": np.full(8, offset + i, dtype=np.int64)}
    cache.done()
    cache.merge()
    return path


# ---------------------------------------------------------------------------
# 1. WeightScheduler family: math, ergonomics, zero-overhead no-op step
# ---------------------------------------------------------------------------


def test_weight_scheduler_curves_and_zero_overhead_noop(tmp_path):
    p_web = _make_dataset(str(tmp_path), "web", 32)
    p_code = _make_dataset(str(tmp_path), "code", 32, offset=1000)
    p_math = _make_dataset(str(tmp_path), "math", 32, offset=2000)

    ds = CombinedStreamingDataset(
        {"web": StreamingDataset(p_web), "code": StreamingDataset(p_code), "math": StreamingDataset(p_math)},
        weights={"web": 0.8, "code": 0.15, "math": 0.05},
        num_lanes=8,
    )

    # Track actual target writes to confirm zero-overhead no-op steps.
    writes: list[list[float]] = []
    orig_set = ds.set_weights

    def _spy_set(w):
        orig_set(w)
        writes.append(list(w) if not isinstance(w, dict) else list(w.values()))

    ds.set_weights = _spy_set  # type: ignore[method-assign]

    sched = MultiStepWeightScheduler(
        ds,
        milestones={
            0: {"web": 0.8, "code": 0.15, "math": 0.05},
            5: {"web": 0.2, "code": 0.5, "math": 0.3},
        },
        interpolation="step",
    )
    # Initial target already matches step 0 weights -> zero redundant writes!
    assert len(writes) == 0
    assert sched.get_last_weights() == pytest.approx({"web": 0.8, "code": 0.15, "math": 0.05})

    for _ in range(4):  # steps 1, 2, 3, 4: identical weights -> zero target writes!
        sched.step()
    assert len(writes) == 0

    sched.step()  # step 5 -> milestone triggers write!
    assert len(writes) == 1
    assert sched.get_last_weights() == pytest.approx({"web": 0.2, "code": 0.5, "math": 0.3})

    # Linear & Cosine & Cooldown & Lambda & Sequential
    lin = LinearWeightScheduler(
        ds,
        {"web": 0.0, "code": 1.0, "math": 0.0},
        total_iters=4,
        start_weights={"web": 1.0, "code": 0.0, "math": 0.0},
    )
    lin.step()
    lin.step()
    assert lin.get_last_weights() == pytest.approx({"web": 0.5, "code": 0.5, "math": 0.0})

    cos = CosineAnnealingWeightScheduler(ds, [0.0, 1.0, 0.0], T_max=4, start_weights=[1.0, 0.0, 0.0])
    cos.step()
    cos.step()
    assert cos.get_last_weights_list() == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)
    cos.step()
    cos.step()
    assert cos.get_last_weights_list() == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)

    cool = CooldownWeightScheduler(
        ds,
        [0.1, 0.5, 0.4],
        start_step=2,
        end_step=6,
        interpolation="linear",
        start_weights=[0.9, 0.1, 0.0],
    )
    cool.step()  # step 1: before cooldown
    assert cool.get_last_weights_list() == pytest.approx([0.9, 0.1, 0.0])
    for _ in range(3):  # step 4: midpoint
        cool.step()
    assert cool.get_last_weights_list() == pytest.approx([0.5, 0.3, 0.2], abs=1e-6)

    lam = LambdaWeightScheduler(ds, lambda step: {"web": 1.0, "code": float(step), "math": 0.0})
    lam.step()  # step 1 -> [0.5, 0.5, 0.0]
    assert lam.get_last_weights_list() == pytest.approx([0.5, 0.5, 0.0])

    seq = SequentialWeightScheduler(
        ds,
        schedulers=[
            LinearWeightScheduler(ds, [0.5, 0.5, 0.0], total_iters=2, start_weights=[1.0, 0.0, 0.0], attach=False),
            LinearWeightScheduler(ds, [0.0, 0.0, 1.0], total_iters=2, start_weights=[0.5, 0.5, 0.0], attach=False),
        ],
        milestones=[2],
    )
    seq.step()
    assert seq.get_last_weights_list() == pytest.approx([0.75, 0.25, 0.0])
    seq.step()
    assert seq.get_last_weights_list() == pytest.approx([0.5, 0.5, 0.0])
    seq.step()
    assert seq.get_last_weights_list() == pytest.approx([0.25, 0.25, 0.5])


def test_loss_adaptive_weight_scheduler_checkpoint_and_merge(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 16)
    p_b = _make_dataset(str(tmp_path), "b", 16, offset=100)
    ds = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights={"a": 0.5, "b": 0.5},
        num_lanes=4,
    )

    sched = LossAdaptiveWeightScheduler(ds, eta=1.0, ema_decay=0.5, min_weight=0.05)
    sched.step(losses={"a": 1.0, "b": 3.0})
    sched.step(losses={"a": 1.0, "b": 3.0})
    w_after_2 = sched.get_last_weights()
    assert isinstance(w_after_2, dict)
    assert w_after_2["b"] > w_after_2["a"]

    # Checkpoint & restore into a fresh scheduler: next step must produce bit-identical weights!
    sd = sched.state_dict()
    ds2 = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights={"a": 0.5, "b": 0.5},
        num_lanes=4,
    )
    sched2 = LossAdaptiveWeightScheduler(ds2, eta=1.0, ema_decay=0.5, min_weight=0.05)
    sched2.load_state_dict(sd)

    w1 = sched.step(losses={"a": 2.5, "b": 1.5})
    w2 = sched2.step(losses={"a": 2.5, "b": 1.5})
    assert w1 == pytest.approx(w2, abs=1e-12)
    assert sched2.last_step == sched.last_step == 3

    # Merge across ranks picks highest step deterministically
    merged = merge_weight_scheduler_states([sd, sched2.state_dict()])
    assert merged is not None
    assert merged["last_step"] == 3


def test_loss_adaptive_weight_scheduler_partial_losses(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 16)
    p_b = _make_dataset(str(tmp_path), "b", 16, offset=100)
    p_c = _make_dataset(str(tmp_path), "c", 16, offset=200)

    # Single-source partial loss update must up-weight the observed source with positive excess loss
    ds1 = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b), "c": StreamingDataset(p_c)},
        weights={"a": 0.5, "b": 0.3, "c": 0.2},
        num_lanes=4,
    )
    sched1 = LossAdaptiveWeightScheduler(ds1, eta=1.0, ema_decay=0.0, min_weight=0.0)
    w1 = sched1.step(losses={"a": 2.0})
    assert isinstance(w1, dict)
    raw1 = [0.5 * math.exp(2.0), 0.3, 0.2]
    total1 = sum(raw1)
    assert w1 == pytest.approx({"a": raw1[0] / total1, "b": raw1[1] / total1, "c": raw1[2] / total1}, abs=1e-12)
    assert w1["a"] > 0.5

    # Two-source partial loss update must not treat the unobserved source as having max excess loss
    ds2 = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b), "c": StreamingDataset(p_c)},
        weights={"a": 0.5, "b": 0.3, "c": 0.2},
        num_lanes=4,
    )
    sched2 = LossAdaptiveWeightScheduler(ds2, eta=1.0, ema_decay=0.0, min_weight=0.0)
    w2 = sched2.step(losses={"a": 2.0, "b": 1.0})
    assert isinstance(w2, dict)
    raw2 = [0.5 * math.exp(2.0), 0.3 * math.exp(1.0), 0.2]
    total2 = sum(raw2)
    assert w2 == pytest.approx({"a": raw2[0] / total2, "b": raw2[1] / total2, "c": raw2[2] / total2}, abs=1e-12)
    assert w2["b"] / w2["c"] > 0.3 / 0.2


def test_loss_adaptive_weight_scheduler_zero_weight_high_excess_loss(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 16)
    p_b = _make_dataset(str(tmp_path), "b", 16, offset=100)
    p_c = _make_dataset(str(tmp_path), "c", 16, offset=200)

    # Zero-weight domain with extreme excess loss must not underflow active sources to zero or overflow exp()
    ds = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b), "c": StreamingDataset(p_c)},
        weights={"a": 0.5, "b": 0.5, "c": 0.0},
        num_lanes=4,
    )
    sched = LossAdaptiveWeightScheduler(ds, eta=1.0, ema_decay=0.0, min_weight=0.0)
    w = sched.step(losses={"a": 1.0, "b": 2.0, "c": 800.0})
    assert isinstance(w, dict)
    raw_a = 0.5 * math.exp(-1.0)
    raw_b = 0.5 * math.exp(0.0)
    total = raw_a + raw_b
    assert w == pytest.approx({"a": raw_a / total, "b": raw_b / total, "c": 0.0}, abs=1e-12)

    # With min_weight > 0, zero-weight source receives the floor without crashing on step 1
    ds_floor = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b), "c": StreamingDataset(p_c)},
        weights={"a": 0.5, "b": 0.5, "c": 0.0},
        num_lanes=4,
    )
    sched_floor = LossAdaptiveWeightScheduler(ds_floor, eta=1.0, ema_decay=0.0, min_weight=0.01)
    w_floor = sched_floor.step(losses={"a": 1.0, "b": 1.0, "c": 800.0})
    assert isinstance(w_floor, dict)
    assert w_floor == pytest.approx({"a": 0.495, "b": 0.495, "c": 0.01}, abs=1e-12)

    # Partial update observing only the zero-weight source keeps active weights intact
    ds_partial = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b), "c": StreamingDataset(p_c)},
        weights={"a": 0.7, "b": 0.3, "c": 0.0},
        num_lanes=4,
    )
    sched_partial = LossAdaptiveWeightScheduler(ds_partial, eta=1.0, ema_decay=0.0, min_weight=0.0)
    w_partial = sched_partial.step(losses={"c": 800.0})
    assert w_partial == pytest.approx({"a": 0.7, "b": 0.3, "c": 0.0}, abs=1e-12)


def test_loss_adaptive_weight_scheduler_reference_losses_validation(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 16)
    p_b = _make_dataset(str(tmp_path), "b", 16, offset=100)
    ds = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights={"a": 0.5, "b": 0.5},
        num_lanes=4,
    )

    with pytest.raises(KeyError, match="Unknown source"):
        LossAdaptiveWeightScheduler(ds, reference_losses={"typo": 1.0}, attach=False)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            LossAdaptiveWeightScheduler(ds, reference_losses={"a": bad_val}, attach=False)
        with pytest.raises(ValueError, match="finite"):
            LossAdaptiveWeightScheduler(ds, reference_losses=[1.0, bad_val], attach=False)

    # Partial named reference_losses remains supported and defaults omitted sources to 0.0
    sched = LossAdaptiveWeightScheduler(ds, reference_losses={"a": 1.5}, eta=1.0, ema_decay=0.0, min_weight=0.0)
    w = sched.step(losses={"a": 1.5, "b": 1.5})
    assert isinstance(w, dict)
    assert w["b"] > w["a"]


def test_loss_adaptive_weight_scheduler_step_validation_and_atomicity(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 16)
    p_b = _make_dataset(str(tmp_path), "b", 16, offset=100)
    ds = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights={"a": 0.5, "b": 0.5},
        num_lanes=4,
    )
    sched = LossAdaptiveWeightScheduler(ds, eta=1.0, ema_decay=0.0, min_weight=0.0)
    assert sched.last_step == 0

    with pytest.raises(ValueError, match="step must be >= 0"):
        sched.step(losses={"a": 1.0}, step=-1)
    assert sched.last_step == 0

    with pytest.raises(KeyError, match="Unknown source"):
        sched.step(losses={"unknown": 1.0})
    assert sched.last_step == 0

    with pytest.raises(ValueError, match="finite"):
        sched.step(losses={"a": float("nan")})
    assert sched.last_step == 0


# ---------------------------------------------------------------------------
# 2. Fault-tolerant checkpoint/resume across ALL 3 orderings & all backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("backend", "num_workers"), [("thread", 0), ("thread", 2), ("process", 2)])
@pytest.mark.parametrize("restore_order", ["attached_before_load", "constructed_after_load", "explicit_separate"])
def test_dataloader_and_weight_scheduler_fault_tolerant_resume(tmp_path, backend, num_workers, restore_order):
    p_a = _make_dataset(str(tmp_path), "a", 48, chunk_size=8, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 48, chunk_size=8, offset=1000)

    milestones = {
        0: {"a": 0.8, "b": 0.2},
        4: {"a": 0.5, "b": 0.5},
        8: {"a": 0.2, "b": 0.8},
    }

    def _build():
        ds = CombinedStreamingDataset(
            {"a": StreamingDataset(p_a, shuffle=True, seed=11), "b": StreamingDataset(p_b, shuffle=True, seed=11)},
            weights={"a": 0.8, "b": 0.2},
            num_lanes=8,
            exhaustion_policy="stop",
            seed=11,
            iterate_over_all=True,
            world_size=1,
            global_rank=0,
        )
        loader = StreamingDataLoader(
            ds,
            batch_size=4,
            num_workers=num_workers,
            backend=backend,
            drop_last=False,
        )
        return ds, loader

    # Run until step 6, simulate crash after saving checkpoint!
    _, loader1 = _build()
    sched1 = MultiStepWeightScheduler(loader1, milestones=milestones, interpolation="linear")

    seen_before: list[int] = []
    batches_before = 0
    ckpt_loader = None
    ckpt_sched = None
    step_at_ckpt = -1
    weights_at_ckpt: list[float] = []

    for step, batch in enumerate(loader1):
        seen_before.extend(int(x) for x in batch["id"].tolist())
        batches_before += 1
        sched1.step()
        if step == 5:
            ckpt_loader = loader1.state_dict()
            ckpt_sched = sched1.state_dict()
            step_at_ckpt = sched1.last_step
            weights_at_ckpt = list(sched1.get_last_weights_list())
            # Ensure JSON serializable!
            json.dumps(ckpt_loader)
            break
    if hasattr(loader1, "close"):
        loader1.close()

    assert ckpt_loader is not None
    assert "weight_scheduler" in ckpt_loader
    assert step_at_ckpt == 6

    # Resume with chosen checkpointing style!
    ds2, loader2 = _build()
    if restore_order == "attached_before_load":
        sched2 = MultiStepWeightScheduler(loader2, milestones=milestones, interpolation="linear")
        loader2.load_state_dict(ckpt_loader)
    elif restore_order == "constructed_after_load":
        loader2.load_state_dict(ckpt_loader)
        sched2 = MultiStepWeightScheduler(loader2, milestones=milestones, interpolation="linear")
    else:
        sched2 = MultiStepWeightScheduler(loader2, milestones=milestones, interpolation="linear")
        loader2.load_state_dict(ckpt_loader)
        sched2.load_state_dict(ckpt_sched)

    assert sched2.last_step == step_at_ckpt
    assert sched2.get_last_weights_list() == pytest.approx(weights_at_ckpt, abs=1e-9)

    seen_after: list[int] = []
    batches_after = 0
    for batch in loader2:
        seen_after.extend(int(x) for x in batch["id"].tolist())
        batches_after += 1
        sched2.step()

    combined_seen = seen_before + seen_after
    # Zero duplicates!
    assert len(combined_seen) == len(set(combined_seen)), "Duplicate sample yielded after crash/resume!"
    # Exhaustion policy="stop" with iterate_over_all=True runs until first source hits 48 items;
    # Verify total progress is substantial and cleanly finished with zero overlaps.
    assert len(seen_after) > 0
    assert sched2.last_step == batches_before + batches_after
    # Schedule progressed all the way to final milestone weights!
    assert sched2.get_last_weights() == pytest.approx({"a": 0.2, "b": 0.8}, abs=1e-6)

    # Clean up process weight buffer if created
    ds2.close()


# ---------------------------------------------------------------------------
# 3. Cross-process live weight propagation (backend="process")
# ---------------------------------------------------------------------------


def test_cross_process_live_weight_propagation_and_no_shm_leak(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 256, chunk_size=16, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 256, chunk_size=16, offset=10000)

    ds = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a, shuffle=False), "b": StreamingDataset(p_b, shuffle=False)},
        weights={"a": 0.99, "b": 0.01},
        num_lanes=8,
        exhaustion_policy="repeat",
        seed=7,
        world_size=1,
        global_rank=0,
    )
    loader = StreamingDataLoader(ds, batch_size=8, num_workers=2, backend="process", prefetch_factor=2)
    sched = MultiStepWeightScheduler(
        loader,
        milestones={
            0: {"a": 0.99, "b": 0.01},
            10: {"a": 0.01, "b": 0.99},
        },
        interpolation="step",
    )

    early_counts: Counter[str] = Counter()
    late_counts: Counter[str] = Counter()
    shm_name: str | None = None

    for step, batch in enumerate(loader):
        if shm_name is None and ds._xproc_weights is not None:
            shm_name = ds._xproc_weights.name
        srcs = batch["src"]
        if step < 8:
            early_counts.update(srcs)
        elif 20 <= step < 36:
            late_counts.update(srcs)
        sched.step()
        if step >= 36:
            break

    ds.close()

    # Early batches must be overwhelmingly "a", late batches overwhelmingly "b" (live cross-process shift!).
    assert early_counts["a"] > early_counts["b"] * 5, f"Expected mostly 'a' early, got {early_counts}"
    assert late_counts["b"] > late_counts["a"] * 5, f"Expected mostly 'b' after live shift, got {late_counts}"
    assert shm_name is not None
    # Verify SHM segment was unlinked cleanly!
    shm_root = os.path.join(os.sep, "dev", "shm")
    if os.path.isdir(shm_root):
        assert not os.path.exists(os.path.join(shm_root, shm_name)), (
            f"Leaked cross-process weight SHM segment: {shm_name}"
        )


# ---------------------------------------------------------------------------
# 4. Elastic multi-rank resize (2 -> 4 -> 3 ranks) with WeightScheduler + 0 dupes / 0 skips
# ---------------------------------------------------------------------------


def test_elastic_multirank_resize_with_weight_scheduler_zero_dupes_zero_skips(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 64, chunk_size=8, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 64, chunk_size=8, offset=1000)

    milestones = {0: {"a": 0.8, "b": 0.2}, 20: {"a": 0.2, "b": 0.8}}

    def _run_stage(world_size: int, num_workers: int, merged_ckpt: dict | None, batches_per_rank: int | None):
        stage_ids: list[int] = []
        rank_ckpts: list[dict] = []
        for rank in range(world_size):
            ds = CombinedStreamingDataset(
                {"a": StreamingDataset(p_a, shuffle=True, seed=99), "b": StreamingDataset(p_b, shuffle=True, seed=99)},
                weights={"a": 0.8, "b": 0.2},
                num_lanes=12,
                exhaustion_policy="redistribute",
                seed=99,
                world_size=world_size,
                global_rank=rank,
            )
            loader = StreamingDataLoader(ds, batch_size=2, num_workers=num_workers, backend="thread", drop_last=False)
            sched = MultiStepWeightScheduler(loader, milestones=milestones, interpolation="linear")
            if merged_ckpt is not None:
                loader.load_state_dict(merged_ckpt)

            for taken, batch in enumerate(loader, start=1):
                stage_ids.extend(int(x) for x in batch["id"].tolist())
                sched.step()
                if batches_per_rank is not None and taken >= batches_per_rank:
                    break
            rank_ckpts.append(loader.state_dict())
        return stage_ids, rank_ckpts

    # Stage 1: 2 ranks x 2 workers (partial epoch — stop after 8 batches/rank)
    ids1, ckpts1 = _run_stage(world_size=2, num_workers=2, merged_ckpt=None, batches_per_rank=8)
    merged1 = CombinedStreamingDataset.merge_elastic_state_dicts(ckpts1)
    assert "weight_scheduler" in merged1
    assert merged1["weight_scheduler"]["last_step"] == 8

    # Stage 2: Scale UP to 4 ranks x 1 worker (stop after 5 batches/rank — note partial progress!)
    ids2, ckpts2 = _run_stage(world_size=4, num_workers=1, merged_ckpt=merged1, batches_per_rank=5)
    merged2 = CombinedStreamingDataset.merge_elastic_state_dicts(ckpts2)
    assert merged2["weight_scheduler"]["last_step"] == 13

    # Stage 3: Scale DOWN to 3 ranks x 2 workers and drain to completion!
    ids3, _ = _run_stage(world_size=3, num_workers=2, merged_ckpt=merged2, batches_per_rank=None)

    all_ids = ids1 + ids2 + ids3
    expected = set(range(64)) | set(range(1000, 1064))
    assert len(all_ids) == len(expected), f"Expected {len(expected)} items, got {len(all_ids)}"
    assert set(all_ids) == expected, f"Missing: {expected - set(all_ids)}, Extra: {set(all_ids) - expected}"


# ---------------------------------------------------------------------------
# 5. Pipeline.mix + WeightScheduler + sub-chunk elastic partitioning (num_chunks < num_lanes)
# ---------------------------------------------------------------------------


def test_pipeline_mix_weight_scheduler_and_elastic_subchunk_resume(tmp_path):
    # Only 2 chunks per dataset (16 items each), but 8 logical lanes across 4 ranks!
    # Regression test for sub-chunk duplication bug in DatasetLaneSource.
    p_a = _make_dataset(str(tmp_path), "a", 16, chunk_size=8, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 16, chunk_size=8, offset=100)

    milestones = {0: {"a": 0.75, "b": 0.25}, 6: {"a": 0.25, "b": 0.75}}

    def _run_pipe_stage(world_size: int, merged_ckpt: dict | None, max_items_per_rank: int | None):
        ids: list[int] = []
        ckpts: list[dict] = []
        for rank in range(world_size):
            pipe = Pipeline.mix(
                {"a": p_a, "b": p_b},
                weights={"a": 0.75, "b": 0.25},
                num_lanes=8,
                world_size=world_size,
                rank=rank,
                exhaustion_policy="redistribute",
                seed=42,
                runner="thread",
                num_workers=2,
            )
            sched = MultiStepWeightScheduler(pipe, milestones=milestones, interpolation="linear")
            if merged_ckpt is not None:
                pipe.load_state_dict(merged_ckpt)
            for taken, item in enumerate(pipe, start=1):
                ids.append(int(item["id"]))
                sched.step()
                if max_items_per_rank is not None and taken >= max_items_per_rank:
                    break
            ckpts.append(pipe.state_dict())
        return ids, ckpts

    # Stage 1: 4 ranks -> 3 items each = 12 items
    ids1, ckpts1 = _run_pipe_stage(world_size=4, merged_ckpt=None, max_items_per_rank=3)
    assert len(ids1) == 12
    assert len(set(ids1)) == 12, "Sub-chunk lanes duplicated items across ranks!"
    merged = merge_pipeline_state_dicts(ckpts1)
    assert merged["weight_scheduler"]["last_step"] == 3

    # Stage 2: resize 4 -> 2 ranks and drain remaining 20 items
    ids2, _ = _run_pipe_stage(world_size=2, merged_ckpt=merged, max_items_per_rank=None)

    all_ids = ids1 + ids2
    expected = set(range(16)) | set(range(100, 116))
    assert len(all_ids) == 32, f"Expected 32 total items, got {len(all_ids)}"
    assert set(all_ids) == expected


# ---------------------------------------------------------------------------
# 6. 50-dataset scalability: parallel startup, lazy weight=0, live switch & resume
# ---------------------------------------------------------------------------


def test_50_dataset_mixture_lazy_zero_weight_and_fault_tolerance(tmp_path):
    num_ds = 50
    datasets: dict[str, StreamingDataset] = {}
    phase1_weights: dict[str, float] = {}
    phase2_weights: dict[str, float] = {}

    for i in range(num_ds):
        name = f"ds_{i:02d}"
        p = _make_dataset(str(tmp_path), name, count=12, chunk_size=6, offset=i * 100)
        datasets[name] = StreamingDataset(p, shuffle=True, seed=i)
        phase1_weights[name] = 1.0 if i < 25 else 0.0
        phase2_weights[name] = 0.0 if i < 25 else 1.0

    combined = CombinedStreamingDataset(
        datasets,
        weights=phase1_weights,
        num_lanes=8,
        max_cache_size="256MB",
        exhaustion_policy="repeat",
        seed=123,
        world_size=1,
        global_rank=0,
    )
    assert len(combined.source_names) == 50

    loader = StreamingDataLoader(combined, batch_size=5, num_workers=2, backend="thread")
    sched = MultiStepWeightScheduler(loader, milestones={0: phase1_weights, 6: phase2_weights}, interpolation="step")

    phase1_srcs: set[str] = set()
    phase2_srcs: set[str] = set()
    ckpt = None

    for step, batch in enumerate(loader):
        if step < 5:
            phase1_srcs.update(batch["src"])
        elif step >= 10:
            phase2_srcs.update(batch["src"])
        sched.step()
        if step == 12:
            ckpt = loader.state_dict()
            break

    # Phase 1 MUST only sample from ds_00..ds_24 (zero-weight sources never sampled!)
    assert phase1_srcs
    assert all(int(s.split("_")[1]) < 25 for s in phase1_srcs)
    # Phase 2 MUST have shifted cleanly to ds_25..ds_49!
    assert phase2_srcs
    assert any(int(s.split("_")[1]) >= 25 for s in phase2_srcs)
    assert ckpt is not None
    # Checkpoint stays compact even with 50 datasets!
    assert len(json.dumps(ckpt)) < 64 * 1024

    # Restore into fresh 50-dataset loader & continue in phase 2
    datasets2 = {
        f"ds_{i:02d}": StreamingDataset(os.path.join(str(tmp_path), f"ds_{i:02d}"), shuffle=True, seed=i)
        for i in range(num_ds)
    }
    combined2 = CombinedStreamingDataset(
        datasets2,
        weights=phase1_weights,
        num_lanes=8,
        max_cache_size="256MB",
        exhaustion_policy="repeat",
        seed=123,
        world_size=1,
        global_rank=0,
    )
    loader2 = StreamingDataLoader(combined2, batch_size=5, num_workers=2, backend="thread")
    loader2.load_state_dict(ckpt)
    sched2 = MultiStepWeightScheduler(loader2, milestones={0: phase1_weights, 6: phase2_weights}, interpolation="step")
    assert sched2.last_step == 13
    # Active weights are phase 2 (ds_00..ds_24 all zero)
    restored_w = sched2.get_last_weights()
    assert isinstance(restored_w, dict)
    assert sum(restored_w[f"ds_{i:02d}"] for i in range(25)) == pytest.approx(0.0)
    assert sum(restored_w[f"ds_{i:02d}"] for i in range(25, 50)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 7. Audit regression tests: empty list[bytes], reader dynamic toggle, complex tensor SHM,
#    weight_schedule shortcut ergonomics, set_epoch checkpoint preservation
# ---------------------------------------------------------------------------


def test_empty_list_bytes_does_not_corrupt_schema(tmp_path):
    """Audit 1 regression: empty list in list[bytes] column must NOT be mis-tagged as JsonLeaf."""
    from litdata.streaming.serializers import JsonLeaf
    from litdata.types import infer_type, wrap_for_pytree

    schema = infer_type({"images": [b"img0_a", b"img0_b"], "caption": "two images"})
    wrapped = wrap_for_pytree({"images": [], "caption": "no images"}, schema, wrap_leaf=JsonLeaf)
    assert wrapped["images"] == []
    assert not isinstance(wrapped["images"], JsonLeaf)

    # Fixed-length list[bytes] rows also round-trip cleanly through Cache + StreamingDataset.
    data_dir = str(tmp_path / "vlm_list_bytes")
    os.makedirs(data_dir)
    cache = Cache(input_dir=data_dir, chunk_size=8)
    cache[0] = {"images": [b"img0_a", b"img0_b"], "caption": "row 0"}
    cache[1] = {"images": [b"img1_a", b"img1_b"], "caption": "row 1"}
    cache.done()
    cache.merge()

    ds = StreamingDataset(data_dir, shuffle=False)
    assert ds[0] == {"images": [b"img0_a", b"img0_b"], "caption": "row 0"}
    assert ds[1] == {"images": [b"img1_a", b"img1_b"], "caption": "row 1"}


def test_reader_dynamic_on_demand_bytes_toggle(tmp_path):
    """CI Ubuntu 3.14 regression: mutating reader.on_demand_bytes must take effect dynamically."""
    data_dir = _make_dataset(str(tmp_path), "ondemand", 16)
    ds = StreamingDataset(data_dir, shuffle=False)
    _ = ds[0]
    reader = ds.cache._reader
    # Simulate a remote uncompressed dataset eligible for on-demand byte reads.
    reader._can_on_demand_bytes = True
    reader.on_demand_bytes = True
    assert reader._use_on_demand_bytes is True
    reader.on_demand_bytes = False
    assert reader._use_on_demand_bytes is False


def test_shm_coalesce_handles_complex_tensors(tmp_path):
    """Audit 2 regression: complex tensors must not crash SHM coalescing (view(uint8) unsupported)."""
    data_dir = str(tmp_path / "complex_ds")
    os.makedirs(data_dir)
    cache = Cache(input_dir=data_dir, chunk_size=8)
    for i in range(16):
        cache[i] = {"z": torch.complex(torch.full((64, 64), float(i)), torch.full((64, 64), -float(i)))}
    cache.done()
    cache.merge()

    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(ds, batch_size=4, num_workers=2, backend="process", shm_coalesce=True)
    batches = list(loader)
    assert len(batches) == 4
    assert batches[0]["z"].is_complex()


def test_combined_ergonomics_schedule_shortcut_and_set_epoch(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 24, chunk_size=8, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 24, chunk_size=8, offset=100)

    # Milestone dict directly in weights= without duplicating weight_schedule=
    ds = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights={0: {"a": 0.9, "b": 0.1}, 10: {"a": 0.1, "b": 0.9}},
        num_lanes=4,
    )
    assert ds.weight_schedule is not None
    assert ds.get_weights() == pytest.approx([0.9, 0.1])

    # WeightSchedule directly in weights= with cosine interpolation
    sched = WeightSchedule.cosine([(0, {"a": 1.0, "b": 0.0}), (10, {"a": 0.0, "b": 1.0})])
    ds_cos = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights=sched,
        num_lanes=4,
    )
    assert ds_cos.weight_schedule is not None
    assert ds_cos.weight_schedule.weights_at(5) == pytest.approx([0.5, 0.5], abs=1e-6)

    # Negative weights rejected in weight_mode="tokens"
    with pytest.raises(ValueError, match="non-negative"):
        CombinedStreamingDataset(
            {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
            weights={"a": -1.0, "b": 2.0},
            weight_mode="tokens",
        )

    # set_epoch(same_epoch) preserves restored checkpoint; set_epoch(next_epoch) clears it
    it = iter(ds)
    _ = [next(it) for _ in range(5)]
    sd = ds.elastic_state_dict()
    ds_restored = CombinedStreamingDataset(
        {"a": StreamingDataset(p_a), "b": StreamingDataset(p_b)},
        weights=[0.5, 0.5],
        num_lanes=4,
    )
    ds_restored.load_elastic_state_dict(sd)
    ds_restored.set_epoch(0)  # same epoch -> MUST keep pending checkpoint!
    assert ds_restored._pending_elastic_state is not None
    ds_restored.set_epoch(1)  # new epoch -> clears pending checkpoint
    assert ds_restored._pending_elastic_state is None


# ---------------------------------------------------------------------------
# 8. StreamingDataLoader(ipc_backend="iceoryx2") end-to-end + checkpoint/resume
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not is_iceoryx2_available(), reason="iceoryx2 + msgpack required")
def test_streaming_dataloader_iceoryx2_ipc_backend_and_resume(tmp_path):
    p_a = _make_dataset(str(tmp_path), "a", 40, chunk_size=8, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 40, chunk_size=8, offset=1000)

    # 1. Single StreamingDataset across 2 epochs (verifies spawn fork-safety across epochs!)
    ds = StreamingDataset(p_a, shuffle=False)
    loader = StreamingDataLoader(ds, batch_size=4, num_workers=2, backend="process", ipc_backend="iceoryx2")
    ep1 = [int(x) for b in loader for x in b["id"].tolist()]
    ep2 = [int(x) for b in loader for x in b["id"].tolist()]
    assert sorted(ep1) == list(range(40))
    assert sorted(ep2) == list(range(40))

    # 2. CombinedStreamingDataset + WeightScheduler + mid-epoch checkpoint/resume over iceoryx2!
    def _build_comb():
        cds = CombinedStreamingDataset(
            {"a": StreamingDataset(p_a, shuffle=True, seed=5), "b": StreamingDataset(p_b, shuffle=True, seed=5)},
            weights={"a": 0.7, "b": 0.3},
            num_lanes=8,
            exhaustion_policy="redistribute",
            seed=5,
            world_size=1,
            global_rank=0,
        )
        ldr = StreamingDataLoader(
            cds,
            batch_size=4,
            num_workers=2,
            backend="process",
            ipc_backend="iceoryx2",
        )
        return cds, ldr

    cds1, ldr1 = _build_comb()
    ws1 = MultiStepWeightScheduler(ldr1, milestones={0: {"a": 0.7, "b": 0.3}, 5: {"a": 0.3, "b": 0.7}})
    seen1: list[int] = []
    ckpt = None
    for step, b in enumerate(ldr1):
        seen1.extend(int(x) for x in b["id"].tolist())
        ws1.step()
        if step == 5:
            ckpt = ldr1.state_dict()
            break
    cds1.close()

    assert ckpt is not None
    cds2, ldr2 = _build_comb()
    ws2 = MultiStepWeightScheduler(ldr2, milestones={0: {"a": 0.7, "b": 0.3}, 5: {"a": 0.3, "b": 0.7}})
    ldr2.load_state_dict(ckpt)
    assert ws2.last_step == 6
    seen2 = [int(x) for b in ldr2 for x in b["id"].tolist()]
    cds2.close()

    all_seen = seen1 + seen2
    expected = set(range(40)) | set(range(1000, 1040))
    assert len(all_seen) == 80
    assert set(all_seen) == expected


def test_pipeline_mix_weight_scheduler_phase_shift_across_elastic_resume(tmp_path):
    """Regression test: Pipeline.mix restored across elastic checkpoints must apply new WeightScheduler phase."""
    p_a = _make_dataset(str(tmp_path), "a", 120, chunk_size=12, offset=0)
    p_b = _make_dataset(str(tmp_path), "b", 120, chunk_size=12, offset=1000)
    p_c = _make_dataset(str(tmp_path), "c", 120, chunk_size=12, offset=2000)

    milestones = {
        0: {"a": 0.80, "b": 0.10, "c": 0.10},
        20: {"a": 0.10, "b": 0.80, "c": 0.10},
        40: {"a": 0.10, "b": 0.10, "c": 0.80},
    }

    def _run_stage(world_size: int, num_workers: int, steps_per_rank: int, ckpt: dict | None):
        states = []
        seen_ids: list[int] = []
        src_counts = {"a": 0, "b": 0, "c": 0}
        for rank in range(world_size):
            pipe = Pipeline.mix(
                {
                    "a": StreamingDataset(p_a, shuffle=True, seed=11),
                    "b": StreamingDataset(p_b, shuffle=True, seed=11),
                    "c": StreamingDataset(p_c, shuffle=True, seed=11),
                },
                weights={"a": 0.80, "b": 0.10, "c": 0.10},
                num_lanes=12,
                exhaustion_policy="redistribute",
                seed=11,
                world_size=world_size,
                rank=rank,
                runner="thread",
                num_workers=num_workers,
            )
            ws = MultiStepWeightScheduler(pipe, milestones=milestones, interpolation="step")
            if ckpt is not None:
                pipe.load_state_dict(ckpt)
            for count, item in enumerate(pipe, start=1):
                seen_ids.append(int(item["id"]))
                src_counts[str(item["src"])] += 1
                ws.step()
                if count >= steps_per_rank:
                    break
            states.append(pipe.state_dict())
        return Pipeline.merge_state_dicts(states), seen_ids, src_counts

    m1, seen1, cnt1 = _run_stage(2, 2, 20, None)
    m2, seen2, cnt2 = _run_stage(4, 2, 20, m1)
    _, seen3, cnt3 = _run_stage(3, 2, 20, m2)

    all_seen = seen1 + seen2 + seen3
    assert len(all_seen) == len(set(all_seen)), "Duplicate sample across Pipeline.mix elastic resize!"
    # Each stage MUST actually reflect its active MultiStepWeightScheduler milestone!
    assert cnt1["a"] / sum(cnt1.values()) >= 0.60, f"Stage 1 not a-heavy: {cnt1}"
    assert cnt2["b"] / sum(cnt2.values()) >= 0.60, f"Stage 2 not b-heavy: {cnt2}"
    assert cnt3["c"] / sum(cnt3.values()) >= 0.60, f"Stage 3 not c-heavy: {cnt3}"


def test_arrow_only_chunk_missing_pyarrow_raises_clear_error(tmp_path, monkeypatch):
    """Reading an Arrow-only (LDARW01) chunk without pyarrow raises ModuleNotFoundError instead of struct.error."""
    import struct

    from litdata.streaming import item_loader as il
    from litdata.streaming.serializers import _get_serializers

    chunk_path = tmp_path / "chunk-0-0.bin"
    # Build a synthetic Arrow-only chunk header (1 item, zero-length legacy row payload) + LDARW01 trailer
    fake_ipc = b"ARROW1" + b"\x00" * 32
    header = struct.pack("<3I", 1, 12, 12)  # n_items=1, offsets=[12, 12]
    trailer = struct.pack("<I", len(fake_ipc)) + il._ARROW_FOOTER_MAGIC
    chunk_path.write_bytes(header + fake_ipc + trailer)

    monkeypatch.setattr(il, "_PYARROW_AVAILABLE", False)

    loader = il.PyTreeLoader()
    loader.setup(
        config={"data_format": ["int"], "data_spec": "[1, null]"},
        chunks=[{"filename": "chunk-0-0.bin", "chunk_size": 1, "chunk_bytes": chunk_path.stat().st_size}],
        serializers=_get_serializers(None),
    )
    loader._offsets = [12, 12]
    with pytest.raises(ModuleNotFoundError, match="pyarrow"):
        loader._try_arrow_footer_rows(chunk_path.read_bytes(), 0, 0)
    with pytest.raises(ModuleNotFoundError, match="pyarrow"):
        loader._try_arrow_footer_fd(0, str(chunk_path), 0, offsets=[12, 12])
