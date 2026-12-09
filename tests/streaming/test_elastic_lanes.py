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
import os
import threading
import time
from collections import defaultdict

import numpy as np
import pytest

from litdata.streaming.cache import Cache
from litdata.streaming.combined import (
    CombinedStreamingDataset,
    CounterPRNG,
    WeightSchedule,
    estimate_tokens_per_byte,
)
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.elastic import (
    CanonicalItemStream,
    ElasticLaneScheduler,
    LaneCursor,
    LogicalLanePlan,
    canonical_item_stream,
    recommended_num_lanes,
    slice_canonical_stream,
)


class _RelaxedCombinedDataset(CombinedStreamingDataset):
    """Test helper allowing plain sequences / mock datasets alongside StreamingDatasets."""

    def _check_datasets(self, datasets) -> None:
        pass

    def reset_state_dict(self) -> None:
        self._num_samples_yielded = None
        self._pending_mixer_state = None
        self._pending_elastic_state = None


# ---------------------------------------------------------------------------
# Fixed Logical Lanes (LogicalLanePlan / LaneCursor / ElasticLaneScheduler)
# ---------------------------------------------------------------------------


def test_recommended_num_lanes():
    assert recommended_num_lanes((1, 2, 4, 8, 16, 32, 64)) == 64
    assert recommended_num_lanes((1, 2, 3, 4, 6, 8)) == 24
    assert recommended_num_lanes((1, 2, 4, 8, 16, 32, 64, 128), max_lanes=64) == 64


@pytest.mark.parametrize("world_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("num_workers", [1, 2, 3])
@pytest.mark.parametrize("lane_policy", ["contiguous", "interleaved"])
def test_logical_lane_plan_global_parity_across_topologies(world_size, num_workers, lane_policy):
    intervals = [[i * 7, i * 7, (i + 1) * 7, (i + 1) * 7] for i in range(48)]
    plan = LogicalLanePlan(intervals, num_lanes=16, seed=123, epoch=0, shuffle=True)

    ref_scheduler = ElasticLaneScheduler(plan, world_size=1, global_rank=0, num_workers=1, worker_rank=0)
    ref_by_lane: dict[int, list[tuple[int, int]]] = defaultdict(list)
    ref_all: list[tuple[int, int]] = []
    for lid, cid, iid in ref_scheduler:
        ref_by_lane[lid].append((cid, iid))
        ref_all.append((cid, iid))

    assert len(ref_all) == 48 * 7
    assert len(set(ref_all)) == len(ref_all)

    topo_by_lane: dict[int, list[tuple[int, int]]] = defaultdict(list)
    topo_all: list[tuple[int, int]] = []
    for rank in range(world_size):
        for w in range(num_workers):
            sched = ElasticLaneScheduler(
                plan,
                world_size=world_size,
                global_rank=rank,
                num_workers=num_workers,
                worker_rank=w,
                lane_policy=lane_policy,
            )
            for lid, cid, iid in sched:
                topo_by_lane[lid].append((cid, iid))
                topo_all.append((cid, iid))

    assert len(topo_all) == len(ref_all)
    assert len(set(topo_all)) == len(ref_all)
    assert set(topo_all) == set(ref_all)
    for lid in range(16):
        assert topo_by_lane[lid] == ref_by_lane[lid]


def test_elastic_lane_multi_resize_exact_per_lane_ordering():
    """Resize 4 ranks x 2 workers -> 8 ranks x 1 worker -> 2 ranks x 3 workers with exact parity."""
    intervals = [[i * 10, i * 10, (i + 1) * 10, (i + 1) * 10] for i in range(64)]
    plan = LogicalLanePlan(intervals, num_lanes=16, seed=42, epoch=2, shuffle=True)

    # Single-rank reference
    ref_by_lane: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for lid, cid, iid in ElasticLaneScheduler(plan):
        ref_by_lane[lid].append((cid, iid))

    observed_by_lane: dict[int, list[tuple[int, int]]] = defaultdict(list)
    observed_all: list[tuple[int, int]] = []

    def _run_phase(world_size: int, num_workers: int, steps_per_worker: int | None, merged_state):
        states = []
        for rank in range(world_size):
            for w in range(num_workers):
                sched = ElasticLaneScheduler(
                    plan,
                    world_size=world_size,
                    global_rank=rank,
                    num_workers=num_workers,
                    worker_rank=w,
                )
                if merged_state is not None:
                    sched.load_state_dict(merged_state)
                it = iter(sched)
                for taken, (lid, cid, iid) in enumerate(it, start=1):
                    observed_by_lane[lid].append((cid, iid))
                    observed_all.append((cid, iid))
                    if steps_per_worker is not None and taken >= steps_per_worker:
                        break
                states.append(sched.state_dict())
        return ElasticLaneScheduler.merge_state_dicts(states)

    # Phase 1: 4 ranks x 2 workers, take 15 items per worker
    merged_1 = _run_phase(4, 2, 15, None)
    # Phase 2: 8 ranks x 1 worker, take 20 items per worker
    merged_2 = _run_phase(8, 1, 20, merged_1)
    # Phase 3: 2 ranks x 3 workers, drain to completion
    merged_3 = _run_phase(2, 3, None, merged_2)

    assert len(observed_all) == 640
    assert len(set(observed_all)) == 640
    for lid in range(16):
        assert observed_by_lane[lid] == ref_by_lane[lid]
    assert all(LaneCursor.from_dict(c).exhausted for c in merged_3["lanes"].values())


def test_elastic_lane_same_topology_exact_interleaving_resume():
    intervals = [[i * 6, i * 6, (i + 1) * 6, (i + 1) * 6] for i in range(24)]
    plan = LogicalLanePlan(intervals, num_lanes=8, seed=7, epoch=0, shuffle=True)

    full = list(ElasticLaneScheduler(plan, world_size=2, global_rank=0, num_workers=1, worker_rank=0))

    sched_a = ElasticLaneScheduler(plan, world_size=2, global_rank=0, num_workers=1, worker_rank=0)
    it_a = iter(sched_a)
    first = [next(it_a) for _ in range(19)]
    ckpt = sched_a.state_dict()

    sched_b = ElasticLaneScheduler(plan, world_size=2, global_rank=0, num_workers=1, worker_rank=0)
    sched_b.load_state_dict(ckpt)
    rest = list(sched_b)

    assert first + rest == full


def test_elastic_lane_num_lanes_mismatch_raises():
    intervals = [[i * 4, i * 4, (i + 1) * 4, (i + 1) * 4] for i in range(16)]
    sched_8 = ElasticLaneScheduler(LogicalLanePlan(intervals, num_lanes=8, seed=1))
    ckpt_8 = sched_8.state_dict()
    sched_16 = ElasticLaneScheduler(LogicalLanePlan(intervals, num_lanes=16, seed=1))
    with pytest.raises(ValueError, match="num_lanes"):
        sched_16.load_state_dict(ckpt_8)


def test_elastic_lane_small_dataset_fewer_chunks_than_lanes():
    intervals = [[i * 5, i * 5, (i + 1) * 5, (i + 1) * 5] for i in range(5)]
    plan = LogicalLanePlan(intervals, num_lanes=64, seed=9, epoch=0, shuffle=True)
    all_items = []
    for rank in range(4):
        sched = ElasticLaneScheduler(plan, world_size=4, global_rank=rank)
        all_items.extend((cid, iid) for _, cid, iid in sched)
    assert len(all_items) == 25
    assert len(set(all_items)) == 25


def test_100m_samples_memory_and_state_size_is_o_l():
    """Verify O(N_chunks) lazy canonical stream & O(L) lane checkpoint at 100M samples!"""
    n_chunks = 10_000
    chunk_size = 10_000  # 100,000,000 total samples!
    intervals = [[i * chunk_size, i * chunk_size, (i + 1) * chunk_size, (i + 1) * chunk_size] for i in range(n_chunks)]

    t0 = time.perf_counter()
    stream = canonical_item_stream(intervals, seed=42, epoch=0, shuffle=True)
    assert isinstance(stream, CanonicalItemStream)
    assert len(stream) == 100_000_000
    # Slice deep at 99,995,000 without materializing the prefix!
    deep_slice = list(
        slice_canonical_stream(intervals, start=99_995_000, stop=99_995_050, seed=42, epoch=0, shuffle=True)
    )
    elapsed_stream = time.perf_counter() - t0
    assert len(deep_slice) == 50
    assert elapsed_stream < 15.0, f"Lazy 100M stream slice took too long: {elapsed_stream:.3f}s"

    # LogicalLanePlan + ElasticLaneScheduler on 100M samples -> O(L) state (~KB!)
    t1 = time.perf_counter()
    plan = LogicalLanePlan(intervals, num_lanes=64, seed=42, epoch=0, shuffle=True)
    sched = ElasticLaneScheduler(plan, world_size=1, global_rank=0)
    it = iter(sched)
    first_128 = [next(it) for _ in range(128)]
    ckpt = sched.state_dict()
    elapsed_lanes = time.perf_counter() - t1

    assert len(first_128) == 128
    assert len({(c, i) for _, c, i in first_128}) == 128
    serialized_bytes = len(json.dumps(ckpt).encode("utf-8"))
    assert serialized_bytes < 16_384, f"O(L) state too large: {serialized_bytes} bytes"
    assert elapsed_lanes < 15.0, f"100M lane planning took too long: {elapsed_lanes:.3f}s"


def test_elastic_lane_multi_epoch_progression():
    intervals = [[i * 5, i * 5, (i + 1) * 5, (i + 1) * 5] for i in range(16)]
    plan = LogicalLanePlan(intervals, num_lanes=8, seed=42, epoch=0, shuffle=True)
    sched = ElasticLaneScheduler(plan)
    e0 = list(sched.iter_items())
    sched.set_epoch(1)
    e1 = list(sched.iter_items())
    assert e0 != e1
    assert set(e0) == set(e1)


# ---------------------------------------------------------------------------
# Upgraded CombinedStreamingDataset tests
# ---------------------------------------------------------------------------


def test_combined_o1_rng_resume_mt19937_and_counter():
    ds_a = list(range(0, 500))
    ds_b = list(range(1000, 1500))

    # 1. CounterPRNG O(1) jump to step 10,000,000
    rng_counter = CounterPRNG(seed=42)
    t0 = time.perf_counter()
    rng_counter.jump(10_000_000)
    val_at_10m = rng_counter.random()
    jump_sec = time.perf_counter() - t0
    assert jump_sec < 1.0
    assert 0.0 <= val_at_10m < 1.0

    # Counter mode exact resume on CombinedStreamingDataset
    ref_ds = _RelaxedCombinedDataset(
        [ds_a, ds_b], seed=99, weights=[0.3, 0.7], iterate_over_all=False, rng_mode="counter"
    )
    ref_all = list(ref_ds)

    ds_part = _RelaxedCombinedDataset(
        [ds_a, ds_b], seed=99, weights=[0.3, 0.7], iterate_over_all=False, rng_mode="counter", num_lanes=4
    )
    it = iter(ds_part)
    prefix = [next(it) for _ in range(50)]
    ckpt = ds_part.elastic_state_dict()
    assert ckpt["mixer"]["rng_state"]["type"] == "counter"

    ds_resumed = _RelaxedCombinedDataset(
        [ds_a, ds_b], seed=99, weights=[0.3, 0.7], iterate_over_all=False, rng_mode="counter", num_lanes=4
    )
    ds_resumed.load_elastic_state_dict(ckpt)
    suffix = list(ds_resumed)

    # Same topology single-rank reference with num_lanes=4
    ds_lane_ref = _RelaxedCombinedDataset(
        [ds_a, ds_b], seed=99, weights=[0.3, 0.7], iterate_over_all=False, rng_mode="counter", num_lanes=4
    )
    assert prefix + suffix == list(ds_lane_ref)
    assert len(ref_all) > 0

    # 2. MT19937 O(1) rng_state resume via elastic_state_dict
    mt_ref = _RelaxedCombinedDataset([ds_a, ds_b], seed=42, weights=[0.4, 0.6], iterate_over_all=False, num_lanes=4)
    mt_full = list(mt_ref)

    mt_a = _RelaxedCombinedDataset([ds_a, ds_b], seed=42, weights=[0.4, 0.6], iterate_over_all=False, num_lanes=4)
    it_a = iter(mt_a)
    mt_prefix = [next(it_a) for _ in range(73)]
    mt_ckpt = mt_a.elastic_state_dict()
    assert mt_ckpt["mixer"]["rng_state"]["type"] == "mt19937"

    mt_b = _RelaxedCombinedDataset([ds_a, ds_b], seed=42, weights=[0.4, 0.6], iterate_over_all=False, num_lanes=4)
    mt_b.load_elastic_state_dict(mt_ckpt)
    mt_suffix = list(mt_b)
    assert mt_prefix + mt_suffix == mt_full


def test_combined_token_aware_mixture_weighting_books_vs_tweets():
    """Mixing long books (200 tok/sample) and short tweets (20 tok/sample) at 50/50 token target."""
    # Books: 200 words each; Tweets: 20 words each
    books = [{"text": " ".join(["bookword"] * 200), "src": "book"} for _ in range(1000)]
    tweets = [{"text": " ".join(["tweet"] * 20), "src": "tweet"} for _ in range(10000)]
    word_tok = lambda s: s.split()

    cal_book = estimate_tokens_per_byte(books, tokenizer=word_tok, num_samples=64)
    cal_tweet = estimate_tokens_per_byte(tweets, tokenizer=word_tok, num_samples=64)
    assert cal_book.avg_tokens_per_sample == pytest.approx(200.0, rel=1e-3)
    assert cal_tweet.avg_tokens_per_sample == pytest.approx(20.0, rel=1e-3)

    ds = _RelaxedCombinedDataset(
        [books, tweets],
        seed=42,
        weights=[0.5, 0.5],
        iterate_over_all=False,
        weight_mode="tokens",
        tokenizer=word_tok,
        calibration_samples=64,
    )
    # Sample weights should be ~1/11 for books and ~10/11 for tweets!
    assert ds.effective_sample_weights[0] == pytest.approx(1 / 11, rel=0.05)
    assert ds.effective_sample_weights[1] == pytest.approx(10 / 11, rel=0.05)

    it = iter(ds)
    tokens_by_src = {"book": 0, "tweet": 0}
    for _ in range(2000):
        rec = next(it)
        tokens_by_src[rec["src"]] += len(rec["text"].split())

    total_toks = tokens_by_src["book"] + tokens_by_src["tweet"]
    book_tok_share = tokens_by_src["book"] / total_toks
    assert 0.43 <= book_tok_share <= 0.57, f"Expected ~0.50 book token share, got {book_tok_share:.3f}"


def test_estimate_tokens_per_byte_with_streaming_dataset_metadata(tmpdir):
    data_dir = os.path.join(tmpdir, "text_ds")
    os.makedirs(data_dir)
    cache = Cache(input_dir=data_dir, chunk_size=16)
    for i in range(64):
        cache[i] = {"text": f"Lightning AI builds fast distributed training infrastructure sample {i} " * 4}
    cache.done()
    cache.merge()

    ds = StreamingDataset(input_dir=data_dir, shuffle=False)
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:

        def enc(s: str) -> list[int]:
            return [i + 1 for i, _ in enumerate(s.split())]

    cal = estimate_tokens_per_byte(ds, tokenizer=enc, num_samples=32)
    assert cal.source == "measured"
    assert cal.samples_measured == 32
    assert 0.05 < cal.tokens_per_byte < 1.0
    assert cal.avg_bytes_per_sample > 0
    assert cal.avg_tokens_per_sample > 10


def test_combined_weight_schedule_step_and_linear_and_cooldown():
    sched_step = WeightSchedule.piecewise_constant([(0, [0.9, 0.1]), (100, [0.1, 0.9])], unit="steps")
    assert sched_step.weights_at(0) == pytest.approx([0.9, 0.1])
    assert sched_step.weights_at(99) == pytest.approx([0.9, 0.1])
    assert sched_step.weights_at(100) == pytest.approx([0.1, 0.9])

    sched_lin = WeightSchedule.linear([(0, [0.8, 0.2]), (100, [0.2, 0.8])], unit="steps")
    assert sched_lin.weights_at(50) == pytest.approx([0.5, 0.5])
    assert WeightSchedule.from_dict(sched_lin.to_dict()).weights_at(25) == pytest.approx([0.65, 0.35])

    sched_cool = WeightSchedule.cooldown([0.9, 0.1], [0.2, 0.8], start_at=500, end_at=1000, unit="tokens")
    assert sched_cool.weights_at(200) == pytest.approx([0.9, 0.1])
    assert sched_cool.weights_at(750) == pytest.approx([0.55, 0.45])
    assert sched_cool.weights_at(1200) == pytest.approx([0.2, 0.8])

    # End-to-end scheduled shift on CombinedStreamingDataset
    ds_a = [("a", i) for i in range(1000)]
    ds_b = [("b", i) for i in range(1000)]
    ds = _RelaxedCombinedDataset(
        [ds_a, ds_b],
        seed=42,
        iterate_over_all=False,
        weight_schedule=WeightSchedule.piecewise_constant([(0, [0.95, 0.05]), (300, [0.05, 0.95])], unit="steps"),
    )
    it = iter(ds)
    early = [next(it)[0] for _ in range(300)]
    late = [next(it)[0] for _ in range(300)]
    assert early.count("a") > 250
    assert late.count("b") > 250


def test_combined_live_set_weights_thread_safe():
    ds_a = [("a", i) for i in range(5000)]
    ds_b = [("b", i) for i in range(5000)]
    ds = _RelaxedCombinedDataset([ds_a, ds_b], seed=11, weights=[0.95, 0.05], iterate_over_all=False)
    it = iter(ds)

    phase1 = [next(it)[0] for _ in range(200)]
    assert phase1.count("a") > 170

    # Concurrent update from another thread
    def _updater():
        ds.set_weights([0.05, 0.95])

    t = threading.Thread(target=_updater)
    t.start()
    t.join()

    phase2 = [next(it)[0] for _ in range(200)]
    assert phase2.count("b") > 170


def test_combined_exhaustion_policies():
    # 1. "stop": stops as soon as shorter dataset runs dry
    ds_stop = _RelaxedCombinedDataset(
        [[("a", i) for i in range(10)], [("b", i) for i in range(100)]],
        seed=42,
        weights=[0.8, 0.2],
        iterate_over_all=False,
        exhaustion_policy="stop",
    )
    items_stop = list(ds_stop)
    assert len(items_stop) < 110

    # 2. "redistribute": drains every item from both datasets
    ds_red = _RelaxedCombinedDataset(
        [[("a", i) for i in range(10)], [("b", i) for i in range(30)]],
        seed=42,
        weights=[0.8, 0.2],
        iterate_over_all=False,
        exhaustion_policy="redistribute",
    )
    items_red = list(ds_red)
    assert len(items_red) == 40
    assert sum(1 for k, _ in items_red if k == "a") == 10
    assert sum(1 for k, _ in items_red if k == "b") == 30

    # 3. "repeat" with max_repeats=2 -> 3 full passes of dataset A
    ds_rep = _RelaxedCombinedDataset(
        [[("a", i) for i in range(5)], [("b", i) for i in range(50)]],
        seed=42,
        weights=[0.9, 0.1],
        iterate_over_all=False,
        exhaustion_policy=["repeat", "stop"],
        max_repeats=[2, None],
    )
    items_rep = list(ds_rep)
    a_items = [v for k, v in items_rep if k == "a"]
    assert len(a_items) == 15  # initial pass + 2 repeats = 3 * 5

    # 4. "reshuffle_on_repeat" -> repeat pass has different order from initial pass
    class _EpochShuffledList:
        def __init__(self, n: int):
            self._base = list(range(n))
            self._epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self._epoch = epoch

        def __len__(self) -> int:
            return len(self._base)

        def __iter__(self):
            order = np.random.RandomState([123, self._epoch]).permutation(self._base).tolist()
            return iter(order)

    ds_reshuf = _RelaxedCombinedDataset(
        [_EpochShuffledList(20), [("b", i) for i in range(5)]],
        seed=7,
        weights=[0.95, 0.05],
        iterate_over_all=False,
        exhaustion_policy=["reshuffle_on_repeat", "redistribute"],
        max_repeats=[1, None],
    )
    out = list(ds_reshuf)
    a_vals = [x for x in out if isinstance(x, int)]
    assert len(a_vals) == 40
    pass1, pass2 = a_vals[:20], a_vals[20:]
    assert sorted(pass1) == sorted(pass2) == list(range(20))
    assert pass1 != pass2


def test_combined_elastic_topology_change_world_2_to_4():
    ds_a = [("a", i) for i in range(64)]
    ds_b = [("b", i) for i in range(64)]

    # Phase 1: world_size=2, consume 12 items per rank
    phase1_items = []
    states = []
    for rank in range(2):
        ds = _RelaxedCombinedDataset(
            [ds_a, ds_b],
            seed=42,
            weights=[0.5, 0.5],
            iterate_over_all=False,
            exhaustion_policy="redistribute",
            num_lanes=8,
            world_size=2,
            global_rank=rank,
        )
        it = iter(ds)
        for _ in range(12):
            phase1_items.append(next(it))
        states.append(ds.elastic_state_dict())

    merged = CombinedStreamingDataset.merge_elastic_state_dicts(states)

    # Phase 2: resize to world_size=4 and drain remaining items!
    phase2_items = []
    for rank in range(4):
        ds = _RelaxedCombinedDataset(
            [ds_a, ds_b],
            seed=42,
            weights=[0.5, 0.5],
            iterate_over_all=False,
            exhaustion_policy="redistribute",
            num_lanes=8,
            world_size=4,
            global_rank=rank,
        )
        ds.load_elastic_state_dict(merged)
        phase2_items.extend(list(ds))

    combined = phase1_items + phase2_items
    assert len(combined) == 128
    assert len(set(combined)) == 128
    assert set(combined) == set(ds_a) | set(ds_b)


def test_logical_lane_plan_more_lanes_than_chunks():
    # 16 chunks of 100 items each = 1,600 items across 96 logical lanes (32 ranks -> 3 lanes/rank).
    intervals = [(i * 100, i * 100, (i + 1) * 100, (i + 1) * 100) for i in range(16)]
    plan = LogicalLanePlan(intervals, num_lanes=96, seed=42, epoch=0, shuffle=True)
    assert plan.total_items == 1600
    assert all(plan.lane_length(lid) > 0 for lid in range(96))
    seen = []
    for lid in range(96):
        seen.extend(plan.iter_lane(lid))
    assert len(seen) == 1600
    assert len(set(seen)) == 1600


def test_combined_multi_resume_no_exponential_step_blowup():
    """Repeated elastic save -> merge -> resume cycles must accumulate step & tokens linearly, never O(W^K)."""
    ds_a = [f"a_{i}" for i in range(200)]
    ds_b = [f"b_{i}" for i in range(200)]

    merged: dict | None = None
    total_yielded = 0
    for _round in range(3):
        states = []
        for rank in range(2):
            ds = _RelaxedCombinedDataset(
                [ds_a, ds_b],
                seed=42,
                weights=[0.5, 0.5],
                iterate_over_all=False,
                exhaustion_policy="redistribute",
                num_lanes=4,
                world_size=2,
                global_rank=rank,
                weight_mode="tokens",
                tokens_per_sample=[10.0, 20.0],
            )
            if merged is not None:
                ds.load_elastic_state_dict(merged)
            it = iter(ds)
            for _ in range(10):
                next(it)
                total_yielded += 1
            states.append(ds.elastic_state_dict())
        merged = CombinedStreamingDataset.merge_elastic_state_dicts(states)

    assert merged is not None
    # 3 rounds * 2 ranks * 10 items = 60 total steps (previously blew up exponentially to 140+!).
    assert merged["mixer"]["step"] == total_yielded == 60
    assert 600.0 <= merged["mixer"]["tokens_yielded"] <= 1200.0


def test_combined_per_stream_resume_clear_live_weights_and_pickle(tmp_path):
    """per_stream resume, clear_live_weights(), WeightSchedule.cooldown(start_at=0), and post-iter pickle work."""
    import pickle

    # 1. WeightSchedule.cooldown(start_at=0) works without ValueError.
    sched = WeightSchedule.cooldown([0.5, 0.5], [0.1, 0.9], start_at=0, end_at=100)
    assert sched.weights_at(0) == [0.5, 0.5]
    assert sched.weights_at(100) == [0.1, 0.9]

    # 2. per_stream mid-batch resume produces exact deterministic continuation + picklable after iter.
    dir_a = str(tmp_path / "per_stream_a")
    dir_b = str(tmp_path / "per_stream_b")
    for d, prefix in ((dir_a, "a"), (dir_b, "b")):
        c = Cache(d, chunk_size=10)
        for i in range(40):
            c[i] = f"{prefix}_{i}"
        c.done()
        c.merge()

    full_ds = CombinedStreamingDataset(
        [StreamingDataset(dir_a, shuffle=False), StreamingDataset(dir_b, shuffle=False)],
        seed=7,
        weights=[0.5, 0.5],
        batching_method="per_stream",
        iterate_over_all=False,
        rng_mode="counter",
    )
    full_ds.batch_size = 4
    full_items = list(full_ds)
    assert pickle.loads(pickle.dumps(full_ds)) is not None  # noqa: S301

    part_ds = CombinedStreamingDataset(
        [StreamingDataset(dir_a, shuffle=False), StreamingDataset(dir_b, shuffle=False)],
        seed=7,
        weights=[0.5, 0.5],
        batching_method="per_stream",
        iterate_over_all=False,
        rng_mode="counter",
    )
    part_ds.batch_size = 4
    it = iter(part_ds)
    prefix_items = [next(it) for _ in range(14)]  # Stop mid-batch (14 % 4 == 2)
    snap = part_ds.state_dict(num_workers=0, batch_size=4, include_mixer_state=True)

    resumed_ds = CombinedStreamingDataset(
        [StreamingDataset(dir_a, shuffle=False), StreamingDataset(dir_b, shuffle=False)],
        seed=7,
        weights=[0.5, 0.5],
        batching_method="per_stream",
        iterate_over_all=False,
        rng_mode="counter",
    )
    resumed_ds.batch_size = 4
    resumed_ds.load_state_dict(snap)
    suffix = list(resumed_ds)
    assert prefix_items + suffix == full_items

    # 3. clear_live_weights restores base weights.
    part_ds.set_weights([0.9, 0.1])
    assert part_ds.get_weights() == [0.9, 0.1]
    part_ds.clear_live_weights()
    assert part_ds.get_weights() == [0.5, 0.5]

    # 4. Negative / bool max_repeats rejected.
    with pytest.raises(ValueError, match="max_repeats"):
        _RelaxedCombinedDataset([[1, 2], [3, 4]], max_repeats=-1)
    with pytest.raises(ValueError, match="max_repeats"):
        _RelaxedCombinedDataset([[1, 2], [3, 4]], max_repeats=True)  # type: ignore[arg-type]


def test_elastic_merge_mixed_epochs_reshuffle_on_repeat():
    """ElasticLaneScheduler.merge_state_dicts(allow_mixed_epochs=True) merges ranks on different repeat epochs."""
    intervals = [(i * 10, i * 10, (i + 1) * 10, (i + 1) * 10) for i in range(4)]
    plan0 = LogicalLanePlan(intervals, num_lanes=4, seed=42, epoch=0, shuffle=True)
    plan1 = plan0.for_epoch(1)
    sched_r0 = ElasticLaneScheduler(plan0, world_size=2, global_rank=0)
    sched_r1 = ElasticLaneScheduler(plan1, world_size=2, global_rank=1)
    sched_r0.next_for_lane(0)
    sched_r1.next_for_lane(2)

    s0 = sched_r0.state_dict()
    s1 = sched_r1.state_dict()
    with pytest.raises(ValueError, match="mismatched epoch"):
        ElasticLaneScheduler.merge_state_dicts([s0, s1])
    merged = ElasticLaneScheduler.merge_state_dicts([s0, s1], allow_mixed_epochs=True)
    assert len(merged["lanes"]) == 4
    assert merged["lanes"]["0"]["epoch"] == 0
    assert merged["lanes"]["2"]["epoch"] == 1
