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

import os
import threading
import time
from collections import Counter, defaultdict

import numpy as np
import pytest

from litdata.pipeline import (
    DynamicMixtureController,
    Pipeline,
    ReorderBuffer,
    ReplayBuffer,
)
from litdata.streaming.cache import Cache


# Top-level picklable functions for process-runner testing
def _double_text_fn(rec: dict) -> dict:
    return {**rec, "text": rec["text"] + " " + rec["text"]}


def _whitespace_tok_fn(text: str) -> list[int]:
    import zlib

    return [zlib.crc32(w.encode("utf-8")) % 1000 + 1 for w in text.split()]


def _get_test_tokenizer():
    """Return tiktoken cl100k_base if installed and usable, else a fast deterministic callable."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return _whitespace_tok_fn


def _assert_valid_flat_pack(pack: dict, seq_len: int, pad_token_id: int = 0) -> None:
    input_ids = pack["input_ids"]
    pos_ids = pack["position_ids"]
    cu_seqlens = pack["cu_seqlens"]
    mask = pack["attention_mask"]
    num_docs = pack["num_docs"]

    assert isinstance(input_ids, np.ndarray)
    assert input_ids.dtype == np.int64
    assert input_ids.shape == (seq_len,)
    assert isinstance(pos_ids, np.ndarray)
    assert pos_ids.dtype == np.int64
    assert pos_ids.shape == (seq_len,)
    assert isinstance(cu_seqlens, np.ndarray)
    assert cu_seqlens.dtype == np.int32
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == np.bool_
    assert mask.shape == (seq_len,)
    assert num_docs >= 1
    assert len(cu_seqlens) == num_docs + 1
    assert int(cu_seqlens[0]) == 0
    assert int(cu_seqlens[-1]) == int(mask.sum())
    assert int(cu_seqlens[-1]) <= seq_len
    assert np.all(np.diff(cu_seqlens) > 0)

    # Verify position_ids resets to 0 at every document boundary!
    for i in range(num_docs):
        s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        expected_pos = np.arange(e - s, dtype=np.int64)
        np.testing.assert_array_equal(pos_ids[s:e], expected_pos)
        assert np.all(mask[s:e])

    # Verify pad region
    pad_start = int(cu_seqlens[-1])
    if pad_start < seq_len:
        assert np.all(~mask[pad_start:])
        assert np.all(input_ids[pad_start:] == pad_token_id)
        assert np.all(pos_ids[pad_start:] == 0)


# ---------------------------------------------------------------------------
# ReorderBuffer unit test
# ---------------------------------------------------------------------------


def test_reorder_buffer_out_of_order_completions():
    rb = ReorderBuffer(start_seq=0, max_buffered=16)
    assert rb.put(2, "c") == []
    assert rb.put(1, "b") == []
    assert rb.put(0, "a") == ["a", "b", "c"]
    assert rb.next_seq == 3
    assert rb.put(4, "e") == []
    assert rb.put(3, "d") == ["d", "e"]


# ---------------------------------------------------------------------------
# Pretraining pipeline: from_path, map, filter, tokenize, pack, batch, explain
# ---------------------------------------------------------------------------


def test_pretraining_pipeline_from_path_with_tiktoken_pack_and_batch(tmpdir):
    data_dir = os.path.join(tmpdir, "pretrain_ds")
    os.makedirs(data_dir)
    cache = Cache(input_dir=data_dir, chunk_size=8)
    for i in range(64):
        cache[i] = {
            "id": i,
            "text": f"Document {i}: distributed ML data pipelines with fixed logical lanes " * (1 + (i % 4)),
            "quality": 0.9 if i % 5 != 0 else 0.1,
        }
    cache.done()
    cache.merge()

    enc = _get_test_tokenizer()
    seq_len = 48

    pipe = (
        Pipeline.from_path(data_dir, num_lanes=4, seed=42, shuffle=True)
        .filter(lambda r: r["quality"] >= 0.5)
        .map(lambda r: {**r, "text": r["text"].strip()}, parallelism=4, ordered=True)
        .tokenize(enc, field="text", output_field="input_ids", add_eos=True, parallelism=4)
        .pack(seq_len=seq_len, strategy="wrap", flat=True, pad_token_id=0, flush_every_k_chunks=2)
        .batch(batch_size=4, drop_last=False)
    )

    plan_str = pipe.explain()
    assert "LitData Pipeline Plan" in plan_str
    assert "num_lanes=4" in plan_str
    assert "tokenize" in plan_str
    assert "pack(seq_len=48" in plan_str
    assert "batch(batch_size=4" in plan_str
    assert "Estimated memory footprint" in plan_str

    batches = list(pipe)
    assert len(batches) > 0
    for b in batches:
        bsz = b["input_ids"].shape[0]
        assert 1 <= bsz <= 4
        assert b["input_ids"].shape == (bsz, seq_len)
        assert b["position_ids"].shape == (bsz, seq_len)
        assert b["attention_mask"].shape == (bsz, seq_len)
        assert isinstance(b["cu_seqlens"], list)
        assert len(b["cu_seqlens"]) == bsz
        assert b["num_docs"].shape == (bsz,)
        for i in range(bsz):
            _assert_valid_flat_pack(
                {
                    "input_ids": b["input_ids"][i],
                    "position_ids": b["position_ids"][i],
                    "cu_seqlens": b["cu_seqlens"][i],
                    "attention_mask": b["attention_mask"][i],
                    "num_docs": int(b["num_docs"][i]),
                },
                seq_len=seq_len,
                pad_token_id=0,
            )


@pytest.mark.parametrize("strategy", ["wrap", "first_fit", "best_fit"])
@pytest.mark.parametrize("flat", [True, False])
def test_packing_strategies_and_flashattention_invariants(strategy, flat):
    # Variable-length token sequences of lengths 3..14
    docs = [{"input_ids": np.arange(i * 100 + 1, i * 100 + 1 + (3 + (i % 12)), dtype=np.int64)} for i in range(60)]
    seq_len = 24
    pipe = Pipeline.from_dataset(docs, num_lanes=4, seed=7, shuffle=False, virtual_chunk_size=5).pack(
        seq_len=seq_len,
        strategy=strategy,
        flat=flat,
        pad_token_id=999,
        flush_every_k_chunks=2,
        num_bins=8,
    )
    packed = list(pipe)
    assert len(packed) > 0

    total_real_tokens = 0
    for p in packed:
        if flat:
            _assert_valid_flat_pack(p, seq_len=seq_len, pad_token_id=999)
            total_real_tokens += int(p["attention_mask"].sum())
        else:
            assert p["num_docs"] == len(p["packed_samples"]) == len(p["lengths"])
            assert sum(p["lengths"]) <= seq_len
            total_real_tokens += sum(p["lengths"])

    # Every single input token must be accounted for (no drop_remainder, all lengths <= seq_len)
    expected_total_tokens = sum(len(d["input_ids"]) for d in docs)
    assert total_real_tokens == expected_total_tokens


def test_best_fit_packs_tighter_than_first_fit_on_constructed_case():
    # Bin0 has 6/10 (rem=4), Bin1 has 8/10 (rem=2). Next doc has len=2:
    # best_fit places len=2 into Bin1 (exact fit 10/10, emitted immediately!),
    # while first_fit places len=2 into Bin0 (8/10, not emitted yet).
    docs = [
        {"input_ids": np.arange(1, 7, dtype=np.int64)},  # len 6 -> bin 0
        {"input_ids": np.arange(10, 18, dtype=np.int64)},  # len 8 -> bin 1
        {"input_ids": np.arange(20, 22, dtype=np.int64)},  # len 2
        {"input_ids": np.arange(30, 34, dtype=np.int64)},  # len 4
    ]
    bf = list(
        Pipeline.from_dataset(docs, num_lanes=1, shuffle=False, virtual_chunk_size=10).pack(
            seq_len=10, strategy="best_fit", flat=True, num_bins=4
        )
    )
    ff = list(
        Pipeline.from_dataset(docs, num_lanes=1, shuffle=False, virtual_chunk_size=10).pack(
            seq_len=10, strategy="first_fit", flat=True, num_bins=4
        )
    )
    # best_fit achieves 2 perfectly full bins (10+10 = 20 tokens, 0 padding!)
    assert len(bf) == 2
    assert all(int(p["attention_mask"].sum()) == 10 for p in bf)
    # first_fit splits into 3 bins (8, 8, 4)
    assert len(ff) == 3


def test_parallel_map_and_tokenize_bit_for_bit_identical_to_serial():
    records = [{"text": f"sample {i} lightning fast data streaming", "i": i} for i in range(120)]

    def _transform(rec):
        # Introduce small variable latency to force out-of-order thread completions!
        if rec["i"] % 3 == 0:
            time.sleep(0.0005)
        return {**rec, "text": rec["text"].upper()}

    tok = lambda s: [ord(c) % 251 + 1 for c in s[:30]]

    serial = list(
        Pipeline.from_dataset(records, num_lanes=4, seed=42, shuffle=True)
        .map(_transform, parallelism=1, ordered=True)
        .tokenize(tok, parallelism=1, add_eos=False)
    )
    parallel = list(
        Pipeline.from_dataset(records, num_lanes=4, seed=42, shuffle=True)
        .map(_transform, parallelism=6, ordered=True)
        .tokenize(tok, parallelism=6, add_eos=False)
    )
    assert len(serial) == len(parallel) == 120
    for a, b in zip(serial, parallel):
        np.testing.assert_array_equal(a["input_ids"], b["input_ids"])


def test_ensure_mixture_corrects_post_filter_and_post_pack_ratios():
    # Source A passes filter 100%, source B passes filter only 25%, input weights 50/50 -> raw stream is 80% A / 20% B.
    # ensure_mixture({"a": 0.5, "b": 0.5}) reorders buffered records to maintain 50/50 ratio over the prefix!
    src_a = [{"src": "a", "keep": True, "input_ids": np.array([1, 2, 3, 4], dtype=np.int64)} for _ in range(200)]
    src_b = [
        {"src": "b", "keep": (i % 4 == 0), "input_ids": np.array([5, 6, 7, 8], dtype=np.int64)} for i in range(400)
    ]

    pipe = (
        Pipeline.from_mixture(
            {"a": src_a, "b": src_b},
            weights={"a": 0.5, "b": 0.5},
            exhaustion_policy="redistribute",
            num_lanes=2,
            seed=42,
            shuffle=False,
        )
        .filter(lambda r: r["keep"])
        .ensure_mixture({"a": 0.5, "b": 0.5}, max_buffer_size=512, weight_by="samples")
    )
    it = iter(pipe)
    first_120 = [next(it)["src"] for _ in range(120)]
    counts = Counter(first_120)
    ratio_a = counts["a"] / len(first_120)
    assert 0.45 <= ratio_a <= 0.55, f"ensure_mixture should maintain ~0.50 ratio, got {ratio_a:.3f} ({counts})"

    # Also verify ensure_mixture works AFTER .pack() using component_weights!
    pipe_packed = (
        Pipeline.from_mixture(
            {"a": src_a, "b": src_b},
            weights={"a": 0.5, "b": 0.5},
            exhaustion_policy="redistribute",
            num_lanes=2,
            seed=42,
        )
        .filter(lambda r: r["keep"])
        .pack(seq_len=16, strategy="best_fit", flat=True, flush_every_k_chunks=4)
        .ensure_mixture({"a": 0.5, "b": 0.5}, max_buffer_size=64, weight_by="auto")
    )
    packed_out = list(pipe_packed)
    assert len(packed_out) > 0
    for p in packed_out:
        _assert_valid_flat_pack(p, seq_len=16)


# ---------------------------------------------------------------------------
# Elastic Checkpoint / Resume across Rank Resize (2 ranks -> 4 ranks)
# ---------------------------------------------------------------------------


def _serialize_batch(b: dict) -> tuple:
    return (
        tuple(b["input_ids"].reshape(-1).tolist()),
        tuple(b["position_ids"].reshape(-1).tolist()),
        tuple(b["attention_mask"].reshape(-1).tolist()),
        tuple(tuple(c.tolist()) for c in b["cu_seqlens"]),
    )


def test_pretraining_packing_elastic_resume_2_to_4_ranks_exact_parity():
    src_web = [{"text": f"web doc {i} " * (2 + (i % 5))} for i in range(96)]
    src_code = [{"text": f"def fn_{i}(): return {i} " * (2 + (i % 4))} for i in range(96)]
    tok = lambda s: [abs(hash(w)) % 500 + 1 for w in s.split()]

    def _build_pipe(world_size: int, rank: int, runner: str = "inline", num_workers: int = 1) -> Pipeline:
        return (
            Pipeline.from_mixture(
                {"web": src_web, "code": src_code},
                weights={"web": 0.6, "code": 0.4},
                exhaustion_policy="redistribute",
                num_lanes=8,
                seed=42,
                shuffle=True,
                world_size=world_size,
                rank=rank,
                runner=runner,
                num_workers=num_workers,
            )
            .tokenize(tok, field="text", add_eos=True, eos_token_id=2)
            .pack(seq_len=32, strategy="best_fit", flat=True, flush_every_k_chunks=2, num_bins=4)
            .batch(batch_size=2, drop_last=False)
        )

    # Reference: single rank uninterrupted
    ref_batches = [_serialize_batch(b) for b in _build_pipe(world_size=1, rank=0)]
    assert len(ref_batches) >= 16

    # Phase 1: 2 ranks, take 5 batches per rank, checkpoint & merge
    phase1_batches = []
    states_p1 = []
    for r in range(2):
        p = _build_pipe(world_size=2, rank=r)
        it = iter(p)
        for _ in range(5):
            phase1_batches.append(_serialize_batch(next(it)))
        states_p1.append(p.state_dict())

    merged_p1 = Pipeline.merge_state_dicts(states_p1)
    assert len(merged_p1["lanes"]) == 8

    # Phase 2: resize to 4 ranks, take 2 batches per rank, checkpoint & merge
    phase2_batches = []
    states_p2 = []
    for r in range(4):
        p = _build_pipe(world_size=4, rank=r)
        p.load_state_dict(merged_p1)
        it = iter(p)
        for _ in range(2):
            try:
                phase2_batches.append(_serialize_batch(next(it)))
            except StopIteration:
                break
        states_p2.append(p.state_dict())

    merged_p2 = Pipeline.merge_state_dicts(states_p2)

    # Phase 3: resize to 1 rank and finish epoch!
    p_final = _build_pipe(world_size=1, rank=0)
    p_final.load_state_dict(merged_p2)
    phase3_batches = [_serialize_batch(b) for b in p_final]

    all_resumed = phase1_batches + phase2_batches + phase3_batches
    assert Counter(all_resumed) == Counter(ref_batches), "Elastic 2->4->1 resume must have exact batch parity!"


# ---------------------------------------------------------------------------
# RL & Post-Training Pipelines: GRPO group_repeat, dynamic_mixture, mix_replay
# ---------------------------------------------------------------------------


def test_rl_grpo_group_repeat_and_elastic_resume_2_to_4_ranks():
    prompts = [{"prompt_id": f"p_{i}", "prompt": f"Solve math problem {i}", "difficulty": i % 3} for i in range(48)]
    group_size = 4

    def _build_rl_pipe(world_size: int, rank: int) -> Pipeline:
        return (
            Pipeline.from_dataset(
                prompts,
                num_lanes=8,
                seed=77,
                shuffle=True,
                world_size=world_size,
                rank=rank,
            )
            .group_repeat(group_size=group_size, id_field="prompt_id")
            .batch(batch_size=4, drop_last=False)
        )

    # Reference: verify every prompt appears exactly 4 times with group_idx 0..3
    ref_rollouts = []
    for batch in _build_rl_pipe(1, 0):
        for pid, gid, gidx in zip(batch["prompt_id"], batch["group_id"], batch["group_idx"].tolist()):
            ref_rollouts.append((pid, gid, gidx))
    assert len(ref_rollouts) == 48 * group_size
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for pid, gid, gidx in ref_rollouts:
        assert pid == gid
        by_prompt[pid].append(gidx)
    assert len(by_prompt) == 48
    assert all(idxs == [0, 1, 2, 3] for idxs in by_prompt.values())

    # Elastic 2 ranks -> 4 ranks mid-epoch (stopping mid-group cleanly!)
    p1_rollouts = []
    states = []
    for r in range(2):
        # Use batch_size=3 so stopping after 3 batches (= 9 rollouts) cuts RIGHT INSIDE a group of 4!
        pipe = (
            Pipeline.from_dataset(prompts, num_lanes=8, seed=77, shuffle=True, world_size=2, rank=r)
            .group_repeat(group_size=group_size, id_field="prompt_id")
            .batch(batch_size=3, drop_last=False)
        )
        it = iter(pipe)
        for _ in range(3):
            b = next(it)
            for pid, gid, gidx in zip(b["prompt_id"], b["group_id"], b["group_idx"].tolist()):
                p1_rollouts.append((pid, gid, gidx))
        states.append(pipe.state_dict())

    merged = Pipeline.merge_state_dicts(states)

    p2_rollouts = []
    for r in range(4):
        pipe = (
            Pipeline.from_dataset(prompts, num_lanes=8, seed=77, shuffle=True, world_size=4, rank=r)
            .group_repeat(group_size=group_size, id_field="prompt_id")
            .batch(batch_size=3, drop_last=False)
        )
        pipe.load_state_dict(merged)
        for b in pipe:
            for pid, gid, gidx in zip(b["prompt_id"], b["group_id"], b["group_idx"].tolist()):
                p2_rollouts.append((pid, gid, gidx))

    all_rollouts = p1_rollouts + p2_rollouts
    assert len(all_rollouts) == 48 * group_size
    assert len(set(all_rollouts)) == 48 * group_size
    assert Counter(all_rollouts) == Counter(ref_rollouts)


def test_rl_dynamic_curriculum_and_live_replay_buffer():
    easy = [{"task": "easy", "prompt_id": f"e_{i}"} for i in range(400)]
    hard = [{"task": "hard", "prompt_id": f"h_{i}"} for i in range(400)]

    controller = DynamicMixtureController({"easy": 0.9, "hard": 0.1})
    replay = ReplayBuffer(capacity=1024, prioritized=True)

    pipe = (
        Pipeline.from_mixture(
            {"easy": easy, "hard": hard},
            controller=controller,
            exhaustion_policy="redistribute",
            num_lanes=4,
            seed=42,
        )
        .dynamic_mixture(controller)
        .mix_replay(replay, replay_ratio=0.3, seed=42, tag_field="is_replay")
    )

    it = iter(pipe)

    # Phase 1: ReplayBuffer empty + easy-heavy curriculum
    phase1 = [next(it) for _ in range(80)]
    assert all(r["is_replay"] is False for r in phase1)
    assert sum(1 for r in phase1 if r["task"] == "easy") > 60

    # Actor thread pushes live high-priority rollouts & shifts curriculum via reward feedback!
    def _actor_update():
        for i in range(50):
            replay.push({"task": "rollout", "prompt_id": f"rl_{i}"}, priority=2.0 if i % 2 == 0 else 1.0)
        # Easy has high reward (0.95), hard has low reward (0.1) -> inverse_reward upsamples hard!
        controller.update_from_rewards({"easy": 0.95, "hard": 0.10}, temperature=0.2, mode="inverse_reward")

    t = threading.Thread(target=_actor_update)
    t.start()
    t.join()

    # Phase 2: Immediately sees live replay trajectories + hard-heavy curriculum!
    phase2 = [next(it) for _ in range(200)]
    replay_count = sum(1 for r in phase2 if r["is_replay"])
    offline_phase2 = [r for r in phase2 if not r["is_replay"]]
    hard_share = sum(1 for r in offline_phase2 if r["task"] == "hard") / max(1, len(offline_phase2))

    assert replay_count > 25, f"Expected live replay interleaving (~30%), got {replay_count}/200"
    assert hard_share > 0.70, f"Expected curriculum shift toward hard tasks, got {hard_share:.3f}"

    # Also test direct pipeline.set_weights(...) steering
    pipe.set_weights({"easy": 0.95, "hard": 0.05})
    phase3 = [next(it) for _ in range(120)]
    offline_phase3 = [r for r in phase3 if not r["is_replay"]]
    easy_share = sum(1 for r in offline_phase3 if r["task"] == "easy") / max(1, len(offline_phase3))
    assert easy_share > 0.75, f"Expected set_weights shift back to easy, got {easy_share:.3f}"


# ---------------------------------------------------------------------------
# Runner Parity: inline vs thread (Py3.13 & Py3.14t!) vs process + threaded checkpointing
# ---------------------------------------------------------------------------


def test_runner_parity_inline_vs_thread_vs_process_and_threaded_checkpoint():
    records = [{"id": i, "text": f"token_{i} alpha beta gamma delta"} for i in range(160)]

    base = (
        Pipeline.from_dataset(records, num_lanes=8, seed=42, shuffle=True)
        .map(_double_text_fn, parallelism=2, ordered=True)
        .tokenize(_whitespace_tok_fn, field="text", add_eos=False, parallelism=2)
        .pack(seq_len=24, strategy="wrap", flat=True, flush_every_k_chunks=2)
        .batch(batch_size=2, drop_last=False)
    )

    inline_out = [_serialize_batch(b) for b in base.with_runtime(runner="inline", num_workers=1)]
    thread_out = [_serialize_batch(b) for b in base.with_runtime(runner="thread", num_workers=4, prefetch_factor=3)]
    process_out = [_serialize_batch(b) for b in base.with_runtime(runner="process", num_workers=1)]

    assert len(inline_out) > 10
    assert thread_out == inline_out, "Threaded runner must match inline runner bit-for-bit!"
    assert process_out == inline_out, "Process runner must match inline runner bit-for-bit!"

    # Test mid-epoch checkpointing under threaded runner with active prefetching (ZERO dropped prefetched batches!)
    t_pipe_a = base.with_runtime(runner="thread", num_workers=4, prefetch_factor=3)
    it_a = iter(t_pipe_a)
    first_7 = [_serialize_batch(next(it_a)) for _ in range(7)]
    ckpt = t_pipe_a.state_dict()
    it_a.close()

    # Resume on DIFFERENT worker count (4 -> 2) under threaded runner
    t_pipe_b = base.with_runtime(runner="thread", num_workers=2, prefetch_factor=2)
    t_pipe_b.load_state_dict(ckpt)
    rest = [_serialize_batch(b) for b in t_pipe_b]

    assert first_7 + rest == inline_out, "Threaded checkpoint/resume must lose ZERO prefetched batches!"


def test_shuffle_op_checkpoint_determinism():
    records = [{"id": i} for i in range(100)]
    pipe = Pipeline.from_dataset(records, num_lanes=4, seed=42, shuffle=False).shuffle(buffer_size=8, seed=99)
    full = [r["id"] for r in pipe]
    assert len(full) == 100
    assert set(full) == set(range(100))
    assert full != list(range(100))

    pipe_a = Pipeline.from_dataset(records, num_lanes=4, seed=42, shuffle=False).shuffle(buffer_size=8, seed=99)
    it_a = iter(pipe_a)
    prefix = [next(it_a)["id"] for _ in range(37)]
    ckpt = pipe_a.state_dict()

    pipe_b = Pipeline.from_dataset(records, num_lanes=4, seed=42, shuffle=False).shuffle(buffer_size=8, seed=99)
    pipe_b.load_state_dict(ckpt)
    suffix = [r["id"] for r in pipe_b]
    assert prefix + suffix == full


def test_free_threaded_concurrency_stress():
    """Stress multi-threaded pipeline execution & concurrent replay/weight updates (especially on Python 3.14t)."""
    src_a = [{"text": f"stream_a item {i} " * 4, "id": i} for i in range(300)]
    src_b = [{"text": f"stream_b item {i} " * 4, "id": i} for i in range(300)]
    replay = ReplayBuffer(capacity=512)
    ctrl = DynamicMixtureController({"a": 0.5, "b": 0.5})
    enc = _get_test_tokenizer()

    pipe = (
        Pipeline.from_mixture(
            {"a": src_a, "b": src_b},
            controller=ctrl,
            exhaustion_policy="redistribute",
            num_lanes=8,
            seed=42,
            runner="thread",
            num_workers=4,
            prefetch_factor=2,
        )
        .mix_replay(replay, replay_ratio=0.1, seed=42)
        .tokenize(enc, field="text", add_eos=True, parallelism=4)
        .pack(seq_len=64, strategy="first_fit", flat=True, flush_every_k_chunks=4)
        .batch(batch_size=4)
    )

    stop = threading.Event()

    def _actor():
        idx = 0
        while not stop.is_set() and idx < 200:
            replay.push({"text": f"live rollout {idx} reasoning trace " * 3, "id": 10000 + idx})
            if idx % 20 == 0:
                w = 0.2 if (idx // 20) % 2 == 0 else 0.8
                ctrl.set_weights({"a": w, "b": 1.0 - w})
            idx += 1
            time.sleep(0.0005)

    actor = threading.Thread(target=_actor, daemon=True)
    actor.start()
    try:
        batches = list(pipe)
    finally:
        stop.set()
        actor.join(timeout=5.0)

    assert len(batches) > 0
    for b in batches:
        assert b["input_ids"].ndim == 2
        assert b["input_ids"].shape[1] == 64


def test_pipeline_linear_weight_schedule_no_starvation_and_state_before_iter():
    """Linear WeightSchedule tracks smoothly without SWRR starvation; state_dict() after load preserves checkpoint."""
    # 1. Linear WeightSchedule tracks smoothly without SWRR starvation.
    from litdata.streaming.combined import WeightSchedule

    src_a = [{"src": "a", "id": i} for i in range(150)]
    src_b = [{"src": "b", "id": i} for i in range(150)]
    sched = WeightSchedule.linear({0: [0.8, 0.2], 200: [0.2, 0.8]})

    pipe = Pipeline.from_mixture(
        {"a": src_a, "b": src_b},
        weights=sched,
        exhaustion_policy="stop",
        num_lanes=1,
        seed=42,
        shuffle=False,
    )
    items = [r["src"] for r in pipe]
    first_half = items[: len(items) // 2]
    second_half = items[len(items) // 2 :]
    # Neither stream is starved, and stream 'b' clearly rises in the second half.
    assert first_half.count("a") > first_half.count("b") > 0
    assert second_half.count("b") > second_half.count("a") > 0

    # state_dict() immediately after load_state_dict() before yielding must preserve the checkpoint.
    pipe_a = Pipeline.from_dataset([{"id": i} for i in range(40)], num_lanes=4, seed=42, shuffle=False)
    it = iter(pipe_a)
    _ = [next(it) for _ in range(10)]
    ckpt = pipe_a.state_dict()

    pipe_b = Pipeline.from_dataset([{"id": i} for i in range(40)], num_lanes=4, seed=42, shuffle=False)
    pipe_b.load_state_dict(ckpt)
    re_saved = pipe_b.state_dict()
    assert re_saved["lanes"] == ckpt["lanes"]


def test_pipeline_pack_drop_remainder_and_map_batch_input_and_rl_edge_cases():
    """Verify PackOp periodic flush & drop_remainder, serial MapOp(batch_input=True), ReplayBuffer & GroupRepeatOp."""
    # 1. PackOp wrap + drop_remainder keeps partial < seq_len buffer across periodic chunk flushes.
    docs = [{"input_ids": np.arange(5, dtype=np.int64)} for _ in range(16)]
    p_wrap = Pipeline.from_dataset(
        docs, num_lanes=1, seed=42, shuffle=False, virtual_chunk_size=1, flush_every_k_chunks=1
    ).pack(seq_len=8, strategy="wrap", drop_remainder=True, flush_every_k_chunks=1)
    packed_wrap = list(p_wrap)
    # 16 * 5 = 80 tokens -> exactly 10 full blocks of length 8 (0 discarded mid-epoch!).
    assert len(packed_wrap) == 10
    assert all(int(b["attention_mask"].sum()) == 8 for b in packed_wrap)

    # 2. PackOp first_fit + drop_remainder drops incomplete bins at lane end.
    p_ff = Pipeline.from_dataset(docs[:3], num_lanes=1, seed=42, shuffle=False).pack(
        seq_len=8, strategy="first_fit", drop_remainder=True
    )
    assert list(p_ff) == []

    # 3. PackOp flat=False + truncate_long=True truncates payload field too.
    long_docs = [{"input_ids": np.arange(12, dtype=np.int64)}]
    p_trunc = Pipeline.from_dataset(long_docs, num_lanes=1, seed=42, shuffle=False).pack(
        seq_len=8, strategy="first_fit", flat=False, truncate_long=True
    )
    out_trunc = list(p_trunc)
    assert len(out_trunc) == 1
    assert len(out_trunc[0]["packed_samples"][0]["input_ids"]) == 8

    # 4. Serial MapOp(batch_input=True, parallelism=1) executes in batches.
    seen_batch_sizes: list[int] = []

    def _batch_fn(batch: list[dict]) -> list[dict]:
        seen_batch_sizes.append(len(batch))
        return [{"v": x["v"] + 1} for x in batch]

    p_map = Pipeline.from_dataset([{"v": i} for i in range(20)], num_lanes=1, seed=42, shuffle=False).map(
        _batch_fn, batch_input=True, parallelism=1
    )
    res_map = list(p_map)
    assert [r["v"] for r in res_map] == list(range(1, 21))
    assert any(sz > 1 for sz in seen_batch_sizes)

    # 5. ReplayBuffer.extend() is atomic on invalid priority; GroupRepeatOp deep-copies nested payloads.
    rb = ReplayBuffer(capacity=16, prioritized=True)
    rb.push({"x": 0}, priority=1.0)
    with pytest.raises(ValueError, match="priority"):
        rb.extend([{"x": 1}, {"x": 2}], priorities=[1.0, -5.0])
    assert len(rb) == 1

    # 6. DynamicMixtureController partial reward update preserves unmentioned source mass.
    ctrl = DynamicMixtureController({"a": 0.5, "b": 0.3, "c": 0.2})
    w = ctrl.update_from_rewards({"a": 1.0}, min_weight=0.0)
    assert abs(w[0] - 0.5) < 1e-6
    assert abs(w[1] - 0.3) < 1e-6
    assert abs(w[2] - 0.2) < 1e-6

    # 7. GroupRepeatOp deep-copies mutable nested lists so group members don't alias.
    p_grp = Pipeline.from_dataset([{"prompt": "hi", "tags": ["a"]}], num_lanes=1, seed=42, shuffle=False).group_repeat(
        2
    )
    grp_items = list(p_grp)
    grp_items[0]["tags"].append("mutated")
    assert grp_items[1]["tags"] == ["a"]


def test_one_to_one_operators_reject_output_cardinality_changes():
    class ShortBatchTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [int(text)]

        def encode_batch(self, texts, add_special_tokens=False):
            return [self.encode(text) for text in texts[:-1]]

    class ExtraBatchTokenizer(ShortBatchTokenizer):
        def encode_batch(self, texts, add_special_tokens=False):
            return [self.encode(text) for text in texts] + [[999]]

    for tokenizer in (ShortBatchTokenizer(), ExtraBatchTokenizer()):
        for runner, workers, parallelism in [("inline", 1, 1), ("thread", 2, 2)]:
            pipe = Pipeline.from_dataset(
                [str(i) for i in range(65)],
                num_lanes=1,
                shuffle=False,
                runner=runner,
                num_workers=workers,
            ).tokenize(tokenizer, add_eos=False, parallelism=parallelism)
            with pytest.raises(ValueError, match="tokenize: tokenizer returned"):
                list(pipe)

    for bad_map in (lambda batch: [1, 2], lambda batch: []):
        pipe = Pipeline.from_dataset([0], num_lanes=1, shuffle=False).map(bad_map, batch_input=True)
        with pytest.raises(ValueError, match="must preserve batch length"):
            list(pipe)

    class GoodBatchTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [int(text)]

        def encode_batch(self, texts, add_special_tokens=False):
            return [self.encode(text) for text in texts]

    good_pipe = Pipeline.from_dataset([str(i) for i in range(12)], num_lanes=1, shuffle=False).tokenize(
        GoodBatchTokenizer(), add_eos=False, parallelism=2
    )
    assert len(list(good_pipe)) == 12
    mapped = list(
        Pipeline.from_dataset([0, 1], num_lanes=1, shuffle=False).map(
            lambda batch: [value + 1 for value in batch], batch_input=True
        )
    )
    assert mapped == [1, 2]


def test_rl_group_repeat_mix_replay_batch_and_batch_groups():
    """Verify .group_repeat(G).mix_replay(...).batch(P*G) keeps groups intact & collates dicts + .batch_groups()."""
    G = 4
    P = 2
    prompts = [{"prompt": f"p{i}"} for i in range(12)]

    # 1. Single-item replay buffer downstream of group_repeat(G) injects complete groups of G & collates to dict!
    rb = ReplayBuffer(capacity=16)
    rb.push({"prompt": "R0"})
    rb.push({"prompt": "R1"})

    pipe = (
        Pipeline.from_dataset(prompts, num_lanes=2, seed=7, shuffle=False)
        .group_repeat(G)
        .mix_replay(rb, replay_ratio=0.4, seed=7, tag_field="is_replay", group_idx_field="group_idx")
        .batch(P * G, drop_last=True)
    )
    batches = list(pipe)
    assert len(batches) > 0
    saw_replay = False
    for batch in batches:
        assert isinstance(batch, dict), f"Expected collated dict batch, got {type(batch).__name__}"
        assert len(batch["prompt"]) == P * G
        assert list(batch["group_idx"]) == [0, 1, 2, 3] * P
        assert all(int(gs) == G for gs in batch["group_size"])
        # Each group of G items must share the exact same group_id and is_replay flag.
        for g_start in range(0, P * G, G):
            g_ids = batch["group_id"][g_start : g_start + G]
            g_flags = batch["is_replay"][g_start : g_start + G]
            assert len(set(g_ids)) == 1
            assert len({bool(f) for f in g_flags}) == 1
            if bool(g_flags[0]):
                saw_replay = True
    assert saw_replay

    # 2. Pre-grouped list of G trajectories in ReplayBuffer unpacks all G distinct trajectories intact!
    rb_grp = ReplayBuffer(capacity=8)
    rb_grp.push([{"prompt": "G0", "step": k} for k in range(G)])
    pipe_grp = (
        Pipeline.from_dataset([{"prompt": f"p{i}", "step": -1} for i in range(6)], num_lanes=1, seed=11, shuffle=False)
        .group_repeat(G)
        .mix_replay(rb_grp, replay_ratio=0.5, seed=11, tag_field="is_replay")
        .batch_groups(num_groups=2, group_size=G)
    )
    g_batches = list(pipe_grp)
    assert len(g_batches) > 0
    saw_distinct_replay_steps = False
    for b in g_batches:
        assert isinstance(b, dict)
        n = len(b["prompt"])
        assert n % G == 0
        for g_start in range(0, n, G):
            assert list(b["group_idx"][g_start : g_start + G]) == list(range(G))
            if bool(b["is_replay"][g_start]):
                assert list(b["step"][g_start : g_start + G]) == list(range(G))
                saw_distinct_replay_steps = True
    assert saw_distinct_replay_steps

    # 3. batch_groups checkpoint & resume produces identical tail batches.
    full = list(
        Pipeline.from_dataset(prompts, num_lanes=2, seed=19, shuffle=False).group_repeat(G).batch_groups(num_groups=2)
    )
    pipe_ckpt = (
        Pipeline.from_dataset(prompts, num_lanes=2, seed=19, shuffle=False).group_repeat(G).batch_groups(num_groups=2)
    )
    it = iter(pipe_ckpt)
    prefix = [next(it), next(it)]
    sd = pipe_ckpt.state_dict()
    pipe_res = (
        Pipeline.from_dataset(prompts, num_lanes=2, seed=19, shuffle=False).group_repeat(G).batch_groups(num_groups=2)
    )
    pipe_res.load_state_dict(sd)
    resumed = prefix + list(pipe_res)
    assert len(resumed) == len(full)
    for b_a, b_b in zip(resumed, full):
        assert list(b_a["prompt"]) == list(b_b["prompt"])
        assert list(b_a["group_idx"]) == list(b_b["group_idx"])


def test_unbatched_multilane_group_repeat_is_contiguous_and_thread_safe():
    """Unbatched multi-lane .group_repeat(G) emits contiguous groups across inline & threaded runners + resume."""
    G = 4
    prompts = [{"prompt": f"p{i}"} for i in range(16)]

    # Inline runner: every consecutive slice of G items must belong to ONE group (group_idx 0..G-1).
    p_inline = Pipeline.from_dataset(prompts, num_lanes=4, seed=42, shuffle=False).group_repeat(G)
    items_inline = list(p_inline)
    assert len(items_inline) == len(prompts) * G
    for start in range(0, len(items_inline), G):
        grp = items_inline[start : start + G]
        assert [x["group_idx"] for x in grp] == list(range(G))
        assert len({x["group_id"] for x in grp}) == 1
        assert len({x["prompt"] for x in grp}) == 1

    # Threaded runner with num_workers=2 and prefetch_factor=1 (strictest deadlock test!) matches inline exactly.
    p_thread = (
        Pipeline.from_dataset(prompts, num_lanes=4, seed=42, shuffle=False)
        .group_repeat(G)
        .configure(runner="thread", num_workers=2, prefetch_factor=1)
    )
    items_thread = list(p_thread)
    assert [(x["prompt"], x["group_idx"]) for x in items_thread] == [
        (x["prompt"], x["group_idx"]) for x in items_inline
    ]

    # Mid-group checkpoint (after 6 items -> halfway through group 1) resumes without tearing!
    p_mid = Pipeline.from_dataset(prompts, num_lanes=4, seed=42, shuffle=False).group_repeat(G)
    it = iter(p_mid)
    head = [next(it) for _ in range(6)]
    sd = p_mid.state_dict()
    p_resume = Pipeline.from_dataset(prompts, num_lanes=4, seed=42, shuffle=False).group_repeat(G)
    p_resume.load_state_dict(sd)
    combined = head + list(p_resume)
    assert [(x["prompt"], x["group_idx"]) for x in combined] == [(x["prompt"], x["group_idx"]) for x in items_inline]


def test_dynamic_mixture_controller_sync_distributed_weighted_counts(monkeypatch: pytest.MonkeyPatch):
    """DynamicMixtureController.sync_distributed computes exact sample-weighted global means across ranks."""
    import types

    # Simulate 2 ranks with unequal counts: rank 0 has (0.9, 100), rank 1 has (0.1, 10).
    # Exact global mean for "easy" = (0.9*100 + 0.1*10) / 110 = 91/110 ~= 0.82727 (NOT unweighted 0.5!).
    rank_payloads = [
        {0: (0.9, 100.0), 1: (0.2, 20.0)},
        {0: (0.1, 10.0), 1: (0.8, 0.0)},  # count=0 on source 1 must be ignored!
    ]

    fake_dist = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda group=None: 2,
        get_rank=lambda group=None: 0,
        all_gather_object=lambda out_list, local_obj, group=None: out_list.__setitem__(
            slice(None), [local_obj, rank_payloads[1]]
        ),
    )
    import torch

    monkeypatch.setattr(torch, "distributed", fake_dist, raising=False)

    # 1. Tuple (mean, count) interface
    ctrl_tuple = DynamicMixtureController({"easy": 0.5, "hard": 0.5})
    ctrl_tuple.sync_distributed({"easy": (0.9, 100), "hard": (0.2, 20)}, ema_alpha=1.0)
    expected_easy = (0.9 * 100.0 + 0.1 * 10.0) / 110.0
    assert abs(ctrl_tuple.state_dict()["reward_ema"]["easy"] - expected_easy) < 1e-9
    assert abs(ctrl_tuple.state_dict()["reward_ema"]["hard"] - 0.2) < 1e-9

    # 2. Separate source_counts= interface produces identical weighted mean
    ctrl_counts = DynamicMixtureController({"easy": 0.5, "hard": 0.5})
    ctrl_counts.sync_distributed({"easy": 0.9, "hard": 0.2}, source_counts={"easy": 100, "hard": 20}, ema_alpha=1.0)
    assert abs(ctrl_counts.state_dict()["reward_ema"]["easy"] - expected_easy) < 1e-9
    assert abs(ctrl_counts.state_dict()["reward_ema"]["hard"] - 0.2) < 1e-9

    # 3. Reject ambiguous double-specification of count
    with pytest.raises(ValueError, match="both"):
        ctrl_counts.sync_distributed({"easy": (0.9, 100)}, source_counts={"easy": 50})


def test_pipeline_dynamic_mixture_warning_and_ddp_lane_alignment():
    """dynamic_mixture warns on double-binding a different controller, and align_lanes/explain guard DDP lane skew."""
    import warnings

    src_a = [{"id": i, "src": "a"} for i in range(8)]
    src_b = [{"id": i, "src": "b"} for i in range(8)]

    # 1. Passing controller= once to from_mixture, then re-passing the SAME controller is silent
    ctrl1 = DynamicMixtureController({"a": 0.5, "b": 0.5})
    ctrl2 = DynamicMixtureController({"a": 0.2, "b": 0.8})
    p_mix = Pipeline.from_mixture({"a": src_a, "b": src_b}, controller=ctrl1, num_lanes=4, shuffle=False)
    with warnings.catch_warnings(record=True) as caught_same:
        warnings.simplefilter("always")
        p_same = p_mix.dynamic_mixture(ctrl1)
    assert len(caught_same) == 0
    assert p_same.get_weights() == pytest.approx([0.5, 0.5])

    # Replacing an explicitly bound controller with a different one emits UserWarning and binds the new controller
    with pytest.warns(UserWarning, match="already has a DynamicMixtureController"):
        p_replaced = p_mix.dynamic_mixture(ctrl2)
    assert p_replaced.get_weights() == pytest.approx([0.2, 0.8])

    # Attaching a controller via dynamic_mixture() when none was passed to from_mixture() does NOT warn
    p_plain = Pipeline.from_mixture({"a": src_a, "b": src_b}, weights=[0.5, 0.5], num_lanes=4, shuffle=False)
    with warnings.catch_warnings(record=True) as caught_first:
        warnings.simplefilter("always")
        p_attached = p_plain.dynamic_mixture(ctrl2)
    assert len(caught_first) == 0
    assert p_attached.get_weights() == pytest.approx([0.2, 0.8])

    # 2. Uneven num_lanes % world_size != 0 surfaces a clear Warning in explain()
    p_skewed = Pipeline.from_dataset(src_a, num_lanes=10, world_size=4, rank=0, shuffle=False)
    plan_skewed = p_skewed.explain()
    assert "Warning    :" in plan_skewed
    assert "num_lanes=10" in plan_skewed
    assert "world_size=4" in plan_skewed
    assert "align_lanes=True" in plan_skewed

    # 3. align_lanes=True rounds num_lanes up to a multiple of world_size across from_dataset and from_mixture
    p_aligned = Pipeline.from_dataset(src_a, num_lanes=10, world_size=4, rank=0, align_lanes=True, shuffle=False)
    assert p_aligned.num_lanes == 12
    assert len(p_aligned.owned_lanes) == 3
    assert "Warning    :" not in p_aligned.explain()

    p_mix_aligned = Pipeline.from_mixture(
        {"a": src_a, "b": src_b},
        weights={"a": 0.5, "b": 0.5},
        num_lanes=5,
        world_size=4,
        rank=3,
        align_lanes=True,
        shuffle=False,
    )
    assert p_mix_aligned.num_lanes == 8
    assert len(p_mix_aligned.owned_lanes) == 2
    assert "Warning    :" not in p_mix_aligned.explain()


def test_pipeline_accepts_ldv2_branch_and_snapshot_view_handles_directly(tmp_path):
    """Pipeline.from_dataset and Pipeline.from_mixture accept branch.view(...) / snapshot.view(...) directly."""
    import litdata as ld

    repo = ld.DatasetRepo(str(tmp_path / "rl_tiers"), allow_unsafe_local_fs=True)
    records = [{"id": i, "tier": "easy" if i < 6 else "hard", "prompt": f"q{i}"} for i in range(12)]
    repo.optimize(None, records, chunk_size=4)
    branch = repo.branch("main")
    branch.create_view("tier_easy", where=ld.col("tier") == "easy")
    branch.create_view("tier_hard", where=ld.col("tier") == "hard")

    # 1. Pipeline.from_dataset(branch.view(...)) and snapshot.view(...)
    easy_items = list(Pipeline.from_dataset(branch.view("tier_easy"), num_lanes=2, shuffle=False))
    assert {x["id"] for x in easy_items} == {0, 1, 2, 3, 4, 5}
    hard_items = list(Pipeline.from_dataset(branch.snapshot().view("tier_hard"), num_lanes=2, shuffle=False))
    assert {x["id"] for x in hard_items} == {6, 7, 8, 9, 10, 11}

    # 2. Pipeline.from_mixture({"easy": branch.view(...), "hard": branch.view(...)})
    mix = Pipeline.from_mixture(
        {"easy": branch.view("tier_easy"), "hard": branch.view("tier_hard")},
        weights={"easy": 0.5, "hard": 0.5},
        exhaustion_policy="redistribute",
        num_lanes=2,
        shuffle=False,
    )
    mixed_items = list(mix)
    assert {x["tier"] for x in mixed_items} == {"easy", "hard"}
    assert {x["id"] for x in mixed_items} == set(range(12))


def test_view_column_projection_and_mixture_dataset_kwargs_grpo_replay(tmp_path):
    """branch.view(columns=...), .select(...), and Pipeline.from_mixture(dataset_kwargs=...) project cleanly."""
    import litdata as ld

    repo = ld.DatasetRepo(str(tmp_path / "rl_prompts"), allow_unsafe_local_fs=True)
    records = [
        {
            "prompt_id": f"p{i}",
            "question": f"What is {i}+{i}?",
            "answer": str(2 * i),
            "source": "math",
            "tier": "easy" if i < 8 else "hard",
            "difficulty_score": 0.2 if i < 8 else 0.9,
            "raw_level": 1 if i < 8 else 5,
            "curation_status": "verified",
            "quality_score": 0.95,
        }
        for i in range(16)
    ]
    repo.optimize(None, records, chunk_size=4)
    branch = repo.branch("main")
    branch.create_view("tier_easy", where=ld.col("tier") == "easy")
    branch.create_view("tier_hard", where=ld.col("tier") == "hard")

    prompt_cols = ("prompt_id", "question", "answer", "source", "tier", "difficulty_score")
    expected_keys = set(prompt_cols)

    # 1. Branch.view(..., columns=...) & SnapshotView.select(...) metadata + direct reads
    v_easy = branch.view("tier_easy", columns=prompt_cols)
    assert v_easy.columns == list(prompt_cols)
    assert v_easy.schema.names == list(prompt_cols)
    assert set(v_easy.to_list(limit=2)[0].keys()) == expected_keys
    assert set(v_easy.take(0).keys()) == expected_keys
    assert set(next(iter(v_easy.iter_batches())).keys()) == expected_keys

    v_hard_sel = branch.snapshot().view("tier_hard").select(prompt_cols)
    assert v_hard_sel.columns == list(prompt_cols)
    assert v_hard_sel.select(("prompt_id", "tier")).columns == ["prompt_id", "tier"]

    with pytest.raises(KeyError):
        branch.view("tier_easy", columns=("nonexistent_col",))
    with pytest.raises(KeyError):
        v_easy.select(("raw_level",))
    with pytest.raises(ValueError, match="non-empty"):
        branch.view("tier_easy", columns=())

    # 2. Projected BranchView handles in Pipeline.from_mixture + post-group_repeat ReplayBuffer collation
    replay = ReplayBuffer(capacity=16)
    for r in records[:4]:
        replay.push({k: r[k] for k in prompt_cols})

    G = 4
    P = 2
    pipe = (
        Pipeline.from_mixture(
            {
                "easy": branch.view("tier_easy", columns=prompt_cols),
                "hard": branch.view("tier_hard").select(prompt_cols),
            },
            weights={"easy": 0.5, "hard": 0.5},
            exhaustion_policy="redistribute",
            num_lanes=2,
            shuffle=False,
        )
        .group_repeat(G)
        .mix_replay(replay, replay_ratio=0.5, group_idx_field="group_idx", tag_field="is_replay")
        .batch_groups(num_groups=P, group_size=G)
    )
    batches = list(pipe)
    assert len(batches) > 0
    saw_replay = False
    for batch in batches:
        assert isinstance(batch, dict), f"Collation fell back to {type(batch)} due to mismatched keys"
        assert set(batch.keys()) == expected_keys | {"group_id", "group_idx", "group_size", "is_replay"}
        assert "raw_level" not in batch
        assert "curation_status" not in batch
        assert "quality_score" not in batch
        n = len(batch["group_idx"])
        assert n % G == 0
        for g_start in range(0, n, G):
            assert list(batch["group_idx"][g_start : g_start + G]) == list(range(G))
            assert len(set(batch["group_id"][g_start : g_start + G])) == 1
            if bool(batch["is_replay"][g_start]):
                saw_replay = True
    assert saw_replay

    # 3. Pipeline.from_mixture(..., dataset_kwargs=...) & Pipeline.from_dataset(..., dataset_kwargs=...)
    mix_kwargs = list(
        Pipeline.from_mixture(
            {"easy": branch.view("tier_easy"), "hard": branch.view("tier_hard")},
            weights={"easy": 0.5, "hard": 0.5},
            exhaustion_policy="redistribute",
            dataset_kwargs={"columns": prompt_cols},
            num_lanes=2,
            shuffle=False,
        )
    )
    assert len(mix_kwargs) == 16
    assert all(set(item.keys()) == expected_keys for item in mix_kwargs)

    ds_kwargs = list(
        Pipeline.from_dataset(
            branch,
            dataset_kwargs={"columns": ("prompt_id", "tier")},
            num_lanes=2,
            shuffle=False,
        )
    )
    assert len(ds_kwargs) == 16
    assert all(set(item.keys()) == {"prompt_id", "tier"} for item in ds_kwargs)


def test_pipeline_state_dict_persists_and_merges_replay_buffer():
    """Pipeline.state_dict/load_state_dict/merge_state_dicts include ReplayBuffer state automatically."""
    import numpy as np

    records = [{"prompt_id": f"p{i}", "x": i} for i in range(16)]

    # 1. Pipeline without ReplayBuffer emits replay_buffer=None
    plain_pipe = Pipeline.from_dataset(records, num_lanes=4, shuffle=False)
    assert plain_pipe.state_dict()["replay_buffer"] is None

    # 2. Single-rank save/restore automatically persists ReplayBuffer into a fresh empty buffer
    rb1 = ReplayBuffer(capacity=8, prioritized=True)
    rb1.push({"prompt_id": "r0", "x": 100}, priority=2.0)
    rb1.push({"prompt_id": "r1", "x": 101}, priority=0.5)

    p1 = (
        Pipeline.from_dataset(records, num_lanes=4, shuffle=False)
        .group_repeat(2)
        .mix_replay(rb1, replay_ratio=0.5, seed=11)
    )
    it1 = iter(p1)
    _ = [next(it1) for _ in range(4)]
    ckpt = p1.state_dict()
    assert ckpt["replay_buffer"] is not None
    assert len(ckpt["replay_buffer"]["items"]) == 2
    assert ckpt["replay_buffer"]["total_pushed"] == 2

    rb2 = ReplayBuffer(capacity=8, prioritized=True)
    assert len(rb2) == 0
    p2 = (
        Pipeline.from_dataset(records, num_lanes=4, shuffle=False)
        .group_repeat(2)
        .mix_replay(rb2, replay_ratio=0.5, seed=11)
    )
    p2.load_state_dict(ckpt)
    assert len(rb2) == 2
    assert rb2.state_dict()["total_pushed"] == 2
    assert rb2.state_dict()["items"] == rb1.state_dict()["items"]

    # 3. Legacy checkpoint without replay_buffer key preserves existing buffer untouched
    legacy_ckpt = dict(ckpt)
    legacy_ckpt.pop("replay_buffer")
    rb_legacy = ReplayBuffer(capacity=8)
    rb_legacy.push({"prompt_id": "keep", "x": 999})
    p_legacy = (
        Pipeline.from_dataset(records, num_lanes=4, shuffle=False)
        .group_repeat(2)
        .mix_replay(rb_legacy, replay_ratio=0.5, seed=11)
    )
    p_legacy.load_state_dict(legacy_ckpt)
    assert len(rb_legacy) == 1

    # 4. Multi-rank merge: identical synced buffers (with duplicates) do not duplicate
    rb_sync_a = ReplayBuffer(capacity=8)
    rb_sync_a.push({"prompt_id": "dup", "arr": np.array([1, 2])})
    rb_sync_a.push({"prompt_id": "dup", "arr": np.array([1, 2])})
    rb_sync_b = ReplayBuffer(capacity=8)
    rb_sync_b.push({"prompt_id": "dup", "arr": np.array([1, 2])})
    rb_sync_b.push({"prompt_id": "dup", "arr": np.array([1, 2])})

    p_r0 = Pipeline.from_dataset(records, num_lanes=4, shuffle=False, world_size=2, rank=0).mix_replay(rb_sync_a)
    p_r1 = Pipeline.from_dataset(records, num_lanes=4, shuffle=False, world_size=2, rank=1).mix_replay(rb_sync_b)
    merged_sync = Pipeline.merge_state_dicts([p_r0.state_dict(), p_r1.state_dict()])
    assert len(merged_sync["replay_buffer"]["items"]) == 2

    # 5. Multi-rank merge: disjoint rank-local replay buffers (including numpy arrays) union cleanly
    rb_loc_0 = ReplayBuffer(capacity=8)
    rb_loc_0.push({"prompt_id": "r0_a", "arr": np.array([10, 20])})
    rb_loc_1 = ReplayBuffer(capacity=8)
    rb_loc_1.push({"prompt_id": "r1_a", "arr": np.array([30, 40])})

    p_d0 = Pipeline.from_dataset(records, num_lanes=4, shuffle=False, world_size=2, rank=0).mix_replay(rb_loc_0)
    p_d1 = Pipeline.from_dataset(records, num_lanes=4, shuffle=False, world_size=2, rank=1).mix_replay(rb_loc_1)
    merged_disjoint = Pipeline.merge_state_dicts([p_d0.state_dict(), p_d1.state_dict()])
    merged_ids = {item["prompt_id"] for item, _ in merged_disjoint["replay_buffer"]["items"]}
    assert merged_ids == {"r0_a", "r1_a"}

    # Restoring merged multi-rank checkpoint onto new 4-rank topology populates each rank's fresh ReplayBuffer
    rb_resumed = ReplayBuffer(capacity=8)
    p_resumed = Pipeline.from_dataset(records, num_lanes=4, shuffle=False, world_size=4, rank=0).mix_replay(rb_resumed)
    p_resumed.load_state_dict(merged_disjoint)
    assert {item["prompt_id"] for item, _ in rb_resumed.state_dict()["items"]} == {"r0_a", "r1_a"}

    # 6. Mid-epoch rb.push() under runner="process" is captured by pipe.state_dict() and restored cleanly
    rb_proc = ReplayBuffer(capacity=8)
    p_proc = (
        Pipeline.from_dataset(records, num_lanes=4, shuffle=False, num_workers=1, runner="process")
        .group_repeat(2)
        .mix_replay(rb_proc, replay_ratio=0.5, seed=7)
    )
    it_proc = iter(p_proc)
    _ = next(it_proc)
    rb_proc.push({"prompt_id": "mid_epoch_proc", "x": 777})
    _ = next(it_proc)
    proc_ckpt = p_proc.state_dict()
    it_proc.close()
    assert proc_ckpt["replay_buffer"] is not None
    assert [it["prompt_id"] for it, _ in proc_ckpt["replay_buffer"]["items"]] == ["mid_epoch_proc"]

    rb_proc_restored = ReplayBuffer(capacity=8)
    p_proc_restored = (
        Pipeline.from_dataset(records, num_lanes=4, shuffle=False, num_workers=1, runner="process")
        .group_repeat(2)
        .mix_replay(rb_proc_restored, replay_ratio=0.5, seed=7)
    )
    p_proc_restored.load_state_dict(proc_ckpt)
    assert [it["prompt_id"] for it, _ in rb_proc_restored.state_dict()["items"]] == ["mid_epoch_proc"]


def test_pipeline_state_dict_json_and_torch_weights_only_roundtrip(tmp_path):
    """Pipeline.state_dict() is JSON-serializable and torch.load(weights_only=True)-safe across stateful ops."""
    import json
    import random

    import numpy as np
    import torch

    from litdata.pipeline.operators import BatchOp, EnsureMixtureOp, ShuffleOp, _EnsureBufferedItem
    from litdata.pipeline.rl import BatchGroupsOp
    from litdata.pipeline.types import PipelineRecord

    def _assert_nested_equal(a, b) -> None:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            assert isinstance(a, np.ndarray)
            assert isinstance(b, np.ndarray)
            assert a.dtype == b.dtype
            assert a.shape == b.shape
            assert np.array_equal(a, b)
        elif isinstance(a, dict) and isinstance(b, dict):
            assert set(a.keys()) == set(b.keys())
            for k in a:
                _assert_nested_equal(a[k], b[k])
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                _assert_nested_equal(x, y)
        else:
            assert a == b

    # 1. RL pipeline: group_repeat + mix_replay (with ndarray items) + batch_groups (mid-group & ready_groups)
    records = [{"prompt_id": f"p{i}", "x": i, "vec": np.array([i, i + 1], dtype=np.int32)} for i in range(24)]

    def _make_rl_pipe(rb: ReplayBuffer) -> Pipeline:
        return (
            Pipeline.from_dataset(records, num_lanes=4, shuffle=False)
            .group_repeat(3)
            .mix_replay(rb, replay_ratio=0.35, seed=19)
            .batch_groups(2, group_size=3, drop_last=False)
        )

    rb_ref = ReplayBuffer(capacity=16, prioritized=True)
    rb_ref.push({"prompt_id": "r0", "x": 100, "vec": np.array([100, 101], dtype=np.int32)}, priority=5.0)
    rb_ref.push({"prompt_id": "r1", "x": 101, "vec": np.array([101, 102], dtype=np.int32)}, priority=1.0)
    p_ref = _make_rl_pipe(rb_ref)
    it_ref = iter(p_ref)
    _ = [next(it_ref) for _ in range(3)]
    ckpt_rl = p_ref.state_dict()
    expected_tail_rl = list(it_ref)
    assert expected_tail_rl

    # JSON round-trip
    ckpt_rl_json = json.loads(json.dumps(ckpt_rl))
    rb_json = ReplayBuffer(capacity=16, prioritized=True)
    p_json = _make_rl_pipe(rb_json)
    p_json.load_state_dict(ckpt_rl_json)
    _assert_nested_equal(list(p_json), expected_tail_rl)
    ok_s, sample_item = rb_json.sample(random.Random(0))  # noqa: S311
    assert ok_s
    assert sample_item["vec"].dtype == np.int32

    # Standalone ReplayBuffer.state_dict() is also directly JSON- and weights_only=True-safe
    rb_standalone_state = rb_ref.state_dict()
    rb_standalone_json = json.loads(json.dumps(rb_standalone_state))
    rb_from_json = ReplayBuffer(capacity=16, prioritized=True)
    rb_from_json.load_state_dict(rb_standalone_json)
    assert len(rb_from_json) == len(rb_ref)
    pt_rb_path = tmp_path / "replay_only.pt"
    torch.save({"replay_state": rb_standalone_state}, pt_rb_path)
    loaded_rb_ckpt = torch.load(pt_rb_path, weights_only=True)
    rb_from_pt = ReplayBuffer(capacity=16, prioritized=True)
    rb_from_pt.load_state_dict(loaded_rb_ckpt["replay_state"])
    assert len(rb_from_pt) == len(rb_ref)
    for rb_check in (rb_from_json, rb_from_pt):
        ok_c, item_c = rb_check.sample(random.Random(7))  # noqa: S311
        assert ok_c
        assert isinstance(item_c["vec"], np.ndarray)
        assert item_c["vec"].dtype == np.int32
        assert item_c["vec"].shape == (2,)
    # Legacy checkpoints containing raw np.ndarray payloads still load cleanly
    rb_legacy = ReplayBuffer(capacity=16, prioritized=True)
    rb_legacy.load_state_dict(
        {
            "capacity": 16,
            "prioritized": True,
            "total_pushed": 1,
            "items": [({"prompt_id": "legacy", "vec": np.array([7, 8], dtype=np.int32)}, 2.0)],
        }
    )
    ok_l, item_l = rb_legacy.sample(random.Random(0))  # noqa: S311
    assert ok_l
    assert item_l["vec"].dtype == np.int32
    assert item_l["vec"].tolist() == [7, 8]

    # PyTorch weights_only=True round-trip
    pt_path_rl = tmp_path / "pipe_rl.pt"
    torch.save(ckpt_rl, pt_path_rl)
    ckpt_rl_pt = torch.load(pt_path_rl, weights_only=True)
    rb_pt = ReplayBuffer(capacity=16, prioritized=True)
    p_pt = _make_rl_pipe(rb_pt)
    p_pt.load_state_dict(ckpt_rl_pt)
    _assert_nested_equal(list(p_pt), expected_tail_rl)

    # 2. Pretraining/mixture pipeline: shuffle + ensure_mixture + batch (buffers populated mid-epoch)
    src_a = [{"src": "a", "val": i} for i in range(40)]
    src_b = [{"src": "b", "val": i} for i in range(40)]

    def _make_mix_pipe() -> Pipeline:
        return (
            Pipeline.from_mixture(
                {"a": src_a, "b": src_b},
                weights={"a": 0.7, "b": 0.3},
                num_lanes=2,
                shuffle=False,
            )
            .shuffle(buffer_size=5, seed=7)
            .ensure_mixture({"a": 0.5, "b": 0.5}, max_buffer_size=8, weight_by="samples")
            .batch(3, drop_last=False)
        )

    p_mix = _make_mix_pipe()
    it_mix = iter(p_mix)
    _ = [next(it_mix) for _ in range(4)]
    ckpt_mix = p_mix.state_dict()
    expected_tail_mix = list(it_mix)
    assert expected_tail_mix

    ckpt_mix_json = json.loads(json.dumps(ckpt_mix))
    p_mix_json = _make_mix_pipe()
    p_mix_json.load_state_dict(ckpt_mix_json)
    _assert_nested_equal(list(p_mix_json), expected_tail_mix)

    pt_path_mix = tmp_path / "pipe_mix.pt"
    torch.save(ckpt_mix, pt_path_mix)
    ckpt_mix_pt = torch.load(pt_path_mix, weights_only=True)
    p_mix_pt = _make_mix_pipe()
    p_mix_pt.load_state_dict(ckpt_mix_pt)
    _assert_nested_equal(list(p_mix_pt), expected_tail_mix)

    # 3. Direct operator unit checks (JSON + legacy PipelineRecord / _EnsureBufferedItem backwards compatibility)
    rec = PipelineRecord(
        payload={"prompt_id": "p0", "group_id": "p0", "group_idx": 0, "group_size": 2},
        lane_id=0,
        seq_id=7,
        source_id=1,
        source_name="code",
        chunk_id=2,
        item_id=3,
        component_weights={0: 0.25, 1: 0.75},
        source_cursor_after={"seq_id": 7},
    )

    # ShuffleOp
    shuf = ShuffleOp(buffer_size=4, seed=1)
    shuf.restore_lane_state(0, {"buffer": [rec]})
    shuf_st = json.loads(json.dumps(shuf.lane_state(0)))
    shuf2 = ShuffleOp(buffer_size=4, seed=1)
    shuf2.restore_lane_state(0, shuf_st)
    assert shuf2._buffers[0][0].component_weights == {0: 0.25, 1: 0.75}

    # BatchOp
    bop = BatchOp(batch_size=3)
    bop.restore_lane_state(0, {"buffer": [rec]})
    bop_st = json.loads(json.dumps(bop.lane_state(0)))
    bop2 = BatchOp(batch_size=3)
    bop2.restore_lane_state(0, bop_st)
    assert bop2._buffers[0][0].payload == rec.payload

    # BatchGroupsOp
    bgop = BatchGroupsOp(num_groups=2, group_size=2)
    bgop.restore_lane_state(0, {"current_group": [rec], "ready_groups": [[rec]]})
    bgop_st = json.loads(json.dumps(bgop.lane_state(0)))
    bgop2 = BatchGroupsOp(num_groups=2, group_size=2)
    bgop2.restore_lane_state(0, bgop_st)
    assert len(bgop2._current_group[0]) == 1
    assert len(bgop2._ready_groups[0]) == 1
    assert bgop2._ready_groups[0][0][0].seq_id == 7

    # EnsureMixtureOp
    emop = EnsureMixtureOp([0.5, 0.5], max_buffer_size=8)
    emop.bind_source_names(["a", "b"])
    legacy_item = _EnsureBufferedItem(record=rec, contributions={0: 0.25, 1: 0.75})
    base_swrr = emop.lane_state(0)["swrr"]
    emop.restore_lane_state(0, {"swrr": base_swrr, "singles": {"1": [legacy_item]}, "multis": [legacy_item]})
    emop_st = json.loads(json.dumps(emop.lane_state(0)))
    emop2 = EnsureMixtureOp([0.5, 0.5], max_buffer_size=8)
    emop2.bind_source_names(["a", "b"])
    emop2.restore_lane_state(0, emop_st)
    emop2_lane = emop2._ensure_lane(0)
    assert emop2_lane["singles"][1][0].contributions == {0: 0.25, 1: 0.75}
    assert emop2_lane["multis"][0].record.component_weights == {0: 0.25, 1: 0.75}


def test_merge_replay_buffer_states_preserves_top_priority_and_recency_ties():
    """Prioritized multi-rank replay merge retains top-priority items (with recency tie-breaking) up to capacity."""
    from litdata.pipeline import merge_replay_buffer_states

    # Rank 0 holds high-priority frontier prompts; rank 1 holds low-priority items; union (6) > capacity (3).
    rb0 = ReplayBuffer(capacity=3, prioritized=True)
    rb0.push({"id": "r0_high_a"}, priority=10.0)
    rb0.push({"id": "r0_mid_old"}, priority=5.0)
    rb0.push({"id": "r0_low"}, priority=1.0)

    rb1 = ReplayBuffer(capacity=3, prioritized=True)
    rb1.push({"id": "r1_high_b"}, priority=9.0)
    rb1.push({"id": "r1_mid_new"}, priority=5.0)
    rb1.push({"id": "r1_tiny"}, priority=0.5)

    merged_prio = merge_replay_buffer_states([rb0.state_dict(), rb1.state_dict()])
    assert merged_prio is not None
    assert merged_prio["prioritized"] is True
    assert len(merged_prio["items"]) == 3
    # Keeps 10.0 (r0_high_a), 9.0 (r1_high_b), and breaks the 5.0 tie in favor of recency (r1_mid_new over r0_mid_old),
    # preserving relative insertion order.
    assert [(it["id"], p) for it, p in merged_prio["items"]] == [
        ("r0_high_a", 10.0),
        ("r1_high_b", 9.0),
        ("r1_mid_new", 5.0),
    ]

    # Non-prioritized merge continues to evict oldest items by recency.
    rb_u0 = ReplayBuffer(capacity=3, prioritized=False)
    rb_u0.push({"id": "u0"}, priority=10.0)
    rb_u0.push({"id": "u1"}, priority=9.0)
    rb_u1 = ReplayBuffer(capacity=3, prioritized=False)
    rb_u1.push({"id": "u2"}, priority=1.0)
    rb_u1.push({"id": "u3"}, priority=1.0)

    merged_uniform = merge_replay_buffer_states([rb_u0.state_dict(), rb_u1.state_dict()])
    assert merged_uniform is not None
    assert [it["id"] for it, _ in merged_uniform["items"]] == ["u1", "u2", "u3"]


@pytest.mark.parametrize("capacity", [1, 3, 16])
def test_uniform_replay_matches_fifo_after_wraparound(capacity: int) -> None:
    import json
    import random
    from collections import deque

    rb = ReplayBuffer(capacity=capacity)
    expected: deque[int] = deque(maxlen=capacity)
    draws = random.Random(42)  # noqa: S311
    reference = random.Random(42)  # noqa: S311

    for i in range(10 * capacity):
        rb.push(i)
        expected.append(i)
        if i % 3 == 0:
            batch = [100 + i, 200 + i]
            rb.extend(batch)
            expected.extend(batch)

        # Wrap several times before switching to destructive sampling.
        consume = i >= 6 * capacity and i % 4 == 1
        index = reference.randrange(len(expected))
        assert rb.sample(draws, consume=consume) == (True, expected[index])
        if consume:
            del expected[index]
        assert rb.state_dict()["items"] == [(x, 1.0) for x in expected]

    restored = ReplayBuffer(capacity=capacity)
    restored.load_state_dict(json.loads(json.dumps(rb.state_dict())))
    assert restored.state_dict() == rb.state_dict()
    while expected:
        index = reference.randrange(len(expected))
        assert restored.sample(draws, consume=True) == (True, expected[index])
        del expected[index]
    assert restored.sample(draws) == (False, None)


def test_uniform_replay_bulk_overwrite_and_resume() -> None:
    import random

    # Partially filled ring crossing capacity in a single batch smaller than capacity.
    partial = ReplayBuffer(capacity=5)
    partial.extend([0, 1])
    partial.extend([2, 3, 4, 5])
    assert partial.state_dict()["items"] == [(i, 1.0) for i in range(1, 6)]

    rb = ReplayBuffer(capacity=5)
    rb.extend(list(range(8)))
    rb.extend([8, 9, 10])
    rb.extend([11, 12, 13])  # Cross the end of the backing list.
    state = rb.state_dict()
    assert state["items"] == [(i, 1.0) for i in range(9, 14)]
    restored = ReplayBuffer(capacity=5)
    restored.load_state_dict(state)
    first = random.Random(17)  # noqa: S311
    second = random.Random(17)  # noqa: S311
    for consume in (False, True, False, True):
        assert rb.sample(first, consume=consume) == restored.sample(second, consume=consume)
    assert rb.state_dict() == restored.state_dict()


def test_uniform_replay_wrapped_key_refresh_and_priority_order() -> None:
    import random

    rb = ReplayBuffer(capacity=3, key_field="id")
    rb.extend([{"id": i} for i in range(5)])
    rb.push({"id": 3, "new": True})
    rb.push({"id": 5})
    visited = []

    def update(item, priority):
        visited.append(item["id"])
        return priority + 1

    assert rb.update_priorities(update) == 3
    assert visited == [4, 3, 5]
    assert rb.state_dict()["items"] == [({"id": 4}, 2.0), ({"id": 3, "new": True}, 2.0), ({"id": 5}, 2.0)]
    rb.push({"id": 6})

    # Switch to deque mode via consume=True, then verify key refresh and update_priorities still work.
    ok, consumed = rb.sample(random.Random(0), consume=True)  # noqa: S311
    assert ok
    remaining_ids = [it["id"] for it, _ in rb.state_dict()["items"]]
    assert consumed["id"] not in remaining_ids
    refreshed_id = remaining_ids[0]
    rb.push({"id": refreshed_id, "refreshed": True}, priority=3.0)
    assert [it["id"] for it, _ in rb.state_dict()["items"]] == [*remaining_ids[1:], refreshed_id]
    assert rb.update_priorities(lambda _item, p: p + 1.0) == len(remaining_ids)

    rb.clear()
    rb.push({"id": 4})
    assert rb.state_dict()["items"] == [({"id": 4}, 1.0)]


def test_prioritized_replay_buffer_sumtree_eviction_and_update_priorities():
    """Prioritized ReplayBuffer uses O(log N) SumTree sampling, priority-consistent eviction, and atomic updates."""
    import pickle
    import random

    # 1. Priority-consistent eviction (ties broken in favor of recency) + chronological state_dict ordering
    rb = ReplayBuffer(capacity=3, prioritized=True)
    rb.push({"id": "a"}, priority=10.0)
    rb.push({"id": "b"}, priority=5.0)
    rb.push({"id": "c"}, priority=1.0)
    # Lower priority than current min (1.0) is ignored while total_pushed increments
    rb.push({"id": "drop_me"}, priority=0.5)
    assert len(rb) == 3
    assert rb.total_pushed == 4
    assert [it["id"] for it, _ in rb.state_dict()["items"]] == ["a", "b", "c"]
    # Higher priority evicts lowest-priority ("c")
    rb.push({"id": "d"}, priority=8.0)
    assert [it["id"] for it, _ in rb.state_dict()["items"]] == ["a", "b", "d"]
    # Equal to current min (5.0) breaks tie in favor of recency ("e" replaces "b")
    rb.push({"id": "e"}, priority=5.0)
    assert [(it["id"], p) for it, p in rb.state_dict()["items"]] == [("a", 10.0), ("d", 8.0), ("e", 5.0)]

    # 2. SumTree sampling matches analytical probability weights
    rng = random.Random(123)  # noqa: S311
    counts = {"a": 0, "d": 0, "e": 0}
    draws = 4600
    for _ in range(draws):
        ok, item = rb.sample(rng)
        assert ok
        counts[item["id"]] += 1
    assert abs(counts["a"] / draws - 10.0 / 23.0) < 0.03
    assert abs(counts["d"] / draws - 8.0 / 23.0) < 0.03
    assert abs(counts["e"] / draws - 5.0 / 23.0) < 0.03

    # 3. update_priorities is atomic on invalid priority and updates SumTree + eviction heap cleanly
    with pytest.raises(ValueError, match="priority"):
        rb.update_priorities(lambda item, p: -1.0 if item["id"] == "d" else 20.0)
    assert {it["id"]: p for it, p in rb.state_dict()["items"]} == {"a": 10.0, "d": 8.0, "e": 5.0}

    updated = rb.update_priorities(lambda item, p: 100.0 if item["id"] == "e" else None)
    assert updated == 1
    # Now "d" (8.0) is the minimum, so pushing priority 9.0 evicts "d" and keeps "e" (100.0)
    rb.push({"id": "f"}, priority=9.0)
    assert [it["id"] for it, _ in rb.state_dict()["items"]] == ["a", "e", "f"]

    # 4. consume=True removes sampled items and frees slots cleanly
    consumed_ids = set()
    for _ in range(3):
        ok, item = rb.sample(rng, consume=True)
        assert ok
        consumed_ids.add(item["id"])
    assert consumed_ids == {"a", "e", "f"}
    assert len(rb) == 0
    assert rb.sample(rng) == (False, None)

    # 5. Overflow fallback (~1e308 priorities) + compact pickle / state_dict round-trip
    rb_big = ReplayBuffer(capacity=16384, prioritized=True)
    assert len(pickle.dumps(rb_big)) < 1024  # empty large-capacity buffer pickles compactly
    rb_big.push({"id": "huge_a"}, priority=1e308)
    rb_big.push({"id": "huge_b"}, priority=1e308)
    ok, big_item = rb_big.sample(rng)
    assert ok
    assert big_item["id"] in {"huge_a", "huge_b"}

    restored = pickle.loads(pickle.dumps(rb_big))  # noqa: S301
    assert len(restored) == 2
    assert [it["id"] for it, _ in restored.state_dict()["items"]] == ["huge_a", "huge_b"]

    # 6. Exact capacity=3 prioritized eviction scenario: highest-priority earliest entry is retained
    rb_cap3 = ReplayBuffer(capacity=3, prioritized=True)
    rb_cap3.push({"id": "hi_first"}, priority=10.0)
    rb_cap3.push({"id": "lo_1"}, priority=0.1)
    rb_cap3.push({"id": "lo_2"}, priority=0.2)
    rb_cap3.push({"id": "mid_3"}, priority=5.0)
    assert [(it["id"], p) for it, p in rb_cap3.state_dict()["items"]] == [
        ("hi_first", 10.0),
        ("lo_2", 0.2),
        ("mid_3", 5.0),
    ]


def test_prioritized_replay_pipeline_resume_after_eviction() -> None:
    import json

    records = [{"id": i} for i in range(100, 164)]

    def make_pipeline(buffer: ReplayBuffer) -> Pipeline:
        return Pipeline.from_dataset(records, num_lanes=1, shuffle=False).mix_replay(buffer, replay_ratio=0.5, seed=42)

    buffer = ReplayBuffer(capacity=3, prioritized=True)
    buffer.extend([{"id": i} for i in range(4)])  # The newest item now occupies the first leaf.
    pipeline = make_pipeline(buffer)
    it = iter(pipeline)
    for _ in range(10):
        next(it)
    checkpoint = json.loads(json.dumps(pipeline.state_dict()))

    resumed = make_pipeline(ReplayBuffer(capacity=3, prioritized=True))
    resumed.load_state_dict(checkpoint)
    assert list(resumed) == list(it)


def test_prioritized_replay_resume_after_consume_and_refill() -> None:
    import random

    buffer = ReplayBuffer(capacity=8, prioritized=True)
    buffer.extend(list(range(4)))
    rng = random.Random(1)  # noqa: S311
    assert buffer.sample(rng, consume=True) == (True, 0)
    assert buffer.sample(rng, consume=True) == (True, 3)

    restored = ReplayBuffer(capacity=8, prioritized=True)
    restored.load_state_dict(buffer.state_dict())

    def refill_and_draw(rb: ReplayBuffer) -> list:
        rb.extend([4, 5], priorities=[2.0, 3.0])
        draws = random.Random(42)  # noqa: S311
        return [rb.sample(draws, consume=True) for _ in range(4)]

    assert refill_and_draw(restored) == refill_and_draw(buffer)

    # Draining to empty in non-LIFO order still preserves slot reuse order on refill.
    drained = ReplayBuffer(capacity=4, prioritized=True)
    drained.extend([0, 1, 2])
    drain_rng = random.Random(4)  # noqa: S311
    while len(drained) > 0:
        drained.sample(drain_rng, consume=True)
    drained_state = drained.state_dict()
    assert drained_state["items"] == []
    assert drained_state["slot_order"] == [2, 1, 0]
    drained_restored = ReplayBuffer(capacity=4, prioritized=True)
    drained_restored.load_state_dict(drained_state)
    assert refill_and_draw(drained_restored) == refill_and_draw(drained)


def test_prioritized_replay_slot_order_compatibility() -> None:
    import random

    rb = ReplayBuffer(capacity=16, prioritized=True, key_field="id")
    rb.extend([{"id": 0}, {"id": 1}])
    assert "slot_order" not in rb.state_dict()
    rb.push({"id": 0}, priority=2.0)
    state = rb.state_dict()
    assert state["slot_order"] == [1, 0]
    restored = ReplayBuffer(capacity=16, prioritized=True)
    restored.load_state_dict(state)
    assert restored.sample(random.Random(1)) == rb.sample(random.Random(1))  # noqa: S311

    for bad_slot_order in ([0, 0], {0, 1}, {0: 1, 1: 0}, 123, True, False, 0, ""):
        with pytest.raises(ValueError, match="slot_order"):
            restored.load_state_dict({**state, "slot_order": bad_slot_order})
        assert restored.state_dict() == state

    restored_tuple = ReplayBuffer(capacity=16, prioritized=True)
    restored_tuple.load_state_dict({**state, "slot_order": (1, 0)})
    assert restored_tuple.state_dict() == state

    restored_empty_order = ReplayBuffer(capacity=16, prioritized=True)
    restored_empty_order.load_state_dict({**state, "slot_order": []})
    assert "slot_order" not in restored_empty_order.state_dict()
    assert restored_empty_order.state_dict()["items"] == state["items"]

    smaller = ReplayBuffer(capacity=1, prioritized=True)
    smaller.load_state_dict(state)
    assert smaller.state_dict()["items"] == [({"id": 0}, 2.0)]
    del state["slot_order"]
    restored.load_state_dict(state)
    assert restored.state_dict() == state


def test_replay_buffer_key_field_deduplication_and_merge() -> None:
    """Optional key_field updates duplicate keys in place across push, extend, sync, checkpoint, and merge."""
    import pickle
    import random

    from litdata.pipeline.checkpoint import merge_replay_buffer_states

    # 1. Prioritized key_field deduplication: pushing the same prompt_id 5x keeps 1 up-to-date entry
    rb = ReplayBuffer(capacity=3, prioritized=True, key_field="prompt_id")
    assert rb.key_field == "prompt_id"
    for step in range(5):
        rb.push({"prompt_id": "p_frontier", "step": step}, priority=float(step + 1))
    assert len(rb) == 1
    assert rb.total_pushed == 5
    assert rb.state_dict()["key_field"] == "prompt_id"
    assert [(it["prompt_id"], it["step"], p) for it, p in rb.state_dict()["items"]] == [("p_frontier", 4, 5.0)]

    # Updating an existing key at full capacity must NOT evict another key
    rb.push({"prompt_id": "p_low", "step": 0}, priority=0.5)
    rb.push({"prompt_id": "p_mid", "step": 0}, priority=2.0)
    assert len(rb) == 3
    rb.push({"prompt_id": "p_frontier", "step": 9}, priority=0.1)
    assert len(rb) == 3
    assert {it["prompt_id"]: (it["step"], p) for it, p in rb.state_dict()["items"]} == {
        "p_frontier": (9, 0.1),
        "p_low": (0, 0.5),
        "p_mid": (0, 2.0),
    }
    # Now p_frontier (0.1) is the minimum, so pushing a higher-priority new key evicts p_frontier
    rb.push({"prompt_id": "p_new", "step": 1}, priority=1.0)
    assert {it["prompt_id"] for it, _ in rb.state_dict()["items"]} == {"p_low", "p_mid", "p_new"}
    # Re-inserting previously evicted key works cleanly
    rb.push({"prompt_id": "p_frontier", "step": 10}, priority=8.0)
    assert {it["prompt_id"] for it, _ in rb.state_dict()["items"]} == {"p_mid", "p_new", "p_frontier"}

    # consume=True releases the key so it can be re-pushed cleanly; pickle preserves key_field
    rb_copy = pickle.loads(pickle.dumps(rb))  # noqa: S301
    assert rb_copy.key_field == "prompt_id"
    ok, consumed = rb_copy.sample(random.Random(1), consume=True)  # noqa: S311
    assert ok
    rb_copy.push({"prompt_id": consumed["prompt_id"], "step": 99}, priority=50.0)
    assert len(rb_copy) == 3

    # 2. Uniform (prioritized=False) key_field deduplication refreshes recency without evicting neighbors
    rb_u = ReplayBuffer(capacity=3, prioritized=False, key_field="prompt_id")
    rb_u.extend([{"prompt_id": "a", "v": 1}, {"prompt_id": "b", "v": 1}, {"prompt_id": "c", "v": 1}])
    rb_u.push({"prompt_id": "a", "v": 2})  # refreshes "a" to tail instead of evicting "b"
    assert len(rb_u) == 3
    assert [(it["prompt_id"], it["v"]) for it, _ in rb_u.state_dict()["items"]] == [
        ("b", 1),
        ("c", 1),
        ("a", 2),
    ]
    rb_u.push({"prompt_id": "d", "v": 1})  # now evicts oldest ("b")
    assert [it["prompt_id"] for it, _ in rb_u.state_dict()["items"]] == ["c", "a", "d"]

    # 3. merge_replay_buffer_states collapses duplicate keys across ranks using key_field
    rb_r0 = ReplayBuffer(capacity=3, prioritized=True, key_field="prompt_id")
    rb_r0.push({"prompt_id": "p1", "rank": 0}, priority=2.0)
    rb_r0.push({"prompt_id": "p2", "rank": 0}, priority=1.0)
    rb_r1 = ReplayBuffer(capacity=3, prioritized=True, key_field="prompt_id")
    rb_r1.push({"prompt_id": "p1", "rank": 1}, priority=9.0)
    rb_r1.push({"prompt_id": "p3", "rank": 1}, priority=5.0)
    merged = merge_replay_buffer_states([rb_r0.state_dict(), rb_r1.state_dict()])
    assert merged["key_field"] == "prompt_id"
    assert {it["prompt_id"]: (it["rank"], p) for it, p in merged["items"]} == {
        "p1": (1, 9.0),
        "p2": (0, 1.0),
        "p3": (1, 5.0),
    }

    # 4. load_state_dict() restores key_field even if the resumed buffer omitted key_field in __init__
    rb_resumed = ReplayBuffer(capacity=3, prioritized=True)
    assert rb_resumed.key_field is None
    rb_resumed.load_state_dict(rb.state_dict())
    assert rb_resumed.key_field == "prompt_id"
    rb_resumed.push({"prompt_id": "p_frontier", "step": 100}, priority=12.0)
    assert len(rb_resumed) == 3
    assert {it["prompt_id"]: (it["step"], p) for it, p in rb_resumed.state_dict()["items"]}["p_frontier"] == (
        100,
        12.0,
    )

    # Same for uniform (prioritized=False) ReplayBuffer
    rb_u_resumed = ReplayBuffer(capacity=3, prioritized=False)
    rb_u_resumed.load_state_dict(rb_u.state_dict())
    assert rb_u_resumed.key_field == "prompt_id"
    rb_u_resumed.push({"prompt_id": "a", "v": 99})
    assert len(rb_u_resumed) == 3
    assert [(it["prompt_id"], it["v"]) for it, _ in rb_u_resumed.state_dict()["items"]] == [
        ("c", 1),
        ("d", 1),
        ("a", 99),
    ]


def test_checkpoint_encoding_torch_tensors_nan_inf_and_byte_arrays(tmp_path) -> None:
    """encode_checkpoint_value/decode_checkpoint_value handles torch.Tensor, NaN/Inf, and dtype='S'."""
    import json
    import math
    import random

    import numpy as np
    import torch

    from litdata.pipeline.types import decode_checkpoint_value, encode_checkpoint_value

    payload = {
        "prompt_id": "p0",
        "prompt_ids": torch.tensor([[10, 20, 30]], dtype=torch.int64),
        "old_logprobs": torch.tensor([-0.5, float("nan"), float("inf"), float("-inf")], dtype=torch.bfloat16),
        "advantages": torch.tensor([1.25, -0.75], dtype=torch.float32, requires_grad=True),
        "scalar_t": torch.tensor(3.5, dtype=torch.float16),
        "empty_t": torch.empty((0, 4), dtype=torch.float32),
        "mask_t": torch.tensor([True, False], dtype=torch.bool),
        "nan_arr": np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32),
        "bytes_arr": np.array([b"abc", b"x\x00y"], dtype="S4"),
        "scalar_nan": float("nan"),
        "scalar_pos_inf": float("inf"),
        "scalar_neg_inf": float("-inf"),
        "np_scalar_nan": np.float64("nan"),
        "np_scalar_inf": np.float32("-inf"),
    }

    rb = ReplayBuffer(capacity=4, prioritized=True, key_field="prompt_id")
    rb.push(payload, priority=3.0)
    sd = rb.state_dict()

    # Must succeed under strict JSON (allow_nan=False) AND torch.load(..., weights_only=True)
    strict_json_str = json.dumps(sd, allow_nan=False)
    sd_json = json.loads(strict_json_str)

    pt_path = tmp_path / "tensor_replay.pt"
    torch.save({"replay_state": sd}, pt_path)
    sd_pt = torch.load(pt_path, weights_only=True)["replay_state"]

    for restored_sd in (sd_json, sd_pt):
        rb_out = ReplayBuffer(capacity=4, prioritized=True)
        rb_out.load_state_dict(restored_sd)
        assert rb_out.key_field == "prompt_id"
        ok, item = rb_out.sample(random.Random(0))  # noqa: S311
        assert ok
        assert isinstance(item["prompt_ids"], torch.Tensor)
        assert item["prompt_ids"].dtype == torch.int64
        assert torch.equal(item["prompt_ids"], payload["prompt_ids"])

        assert isinstance(item["old_logprobs"], torch.Tensor)
        assert item["old_logprobs"].dtype == torch.bfloat16
        assert torch.isnan(item["old_logprobs"][1])
        assert torch.isposinf(item["old_logprobs"][2])
        assert torch.isneginf(item["old_logprobs"][3])
        assert float(item["old_logprobs"][0]) == pytest.approx(-0.5)

        assert isinstance(item["advantages"], torch.Tensor)
        assert item["advantages"].dtype == torch.float32
        assert torch.allclose(item["advantages"], payload["advantages"].detach())

        assert isinstance(item["scalar_t"], torch.Tensor)
        assert item["scalar_t"].shape == ()
        assert item["scalar_t"].dtype == torch.float16
        assert float(item["scalar_t"]) == pytest.approx(3.5)

        assert isinstance(item["empty_t"], torch.Tensor)
        assert item["empty_t"].shape == (0, 4)
        assert item["empty_t"].dtype == torch.float32

        assert isinstance(item["mask_t"], torch.Tensor)
        assert item["mask_t"].dtype == torch.bool
        assert torch.equal(item["mask_t"], payload["mask_t"])

        assert isinstance(item["nan_arr"], np.ndarray)
        assert item["nan_arr"].dtype == np.float32
        assert np.isnan(item["nan_arr"][1])
        assert np.isposinf(item["nan_arr"][2])
        assert np.isneginf(item["nan_arr"][3])
        assert item["nan_arr"][0] == pytest.approx(1.0)

        assert isinstance(item["bytes_arr"], np.ndarray)
        assert item["bytes_arr"].dtype == np.dtype("S4")
        assert item["bytes_arr"].tolist() == [b"abc", b"x\x00y"]

        assert math.isnan(item["scalar_nan"])
        assert math.isinf(item["scalar_pos_inf"])
        assert item["scalar_pos_inf"] > 0
        assert math.isinf(item["scalar_neg_inf"])
        assert item["scalar_neg_inf"] < 0
        assert math.isnan(item["np_scalar_nan"])
        assert math.isinf(item["np_scalar_inf"])
        assert item["np_scalar_inf"] < 0

    # ReplayBuffer.sample() works ergonomically with default rng=None (prioritized and uniform)
    for is_prio in (True, False):
        rb_default = ReplayBuffer(capacity=4, prioritized=is_prio)
        assert rb_default.sample() == (False, None)
        rb_default.push({"id": "only"}, priority=2.0)
        ok_d, item_d = rb_default.sample()
        assert ok_d
        assert item_d == {"id": "only"}
        ok_dc, item_dc = rb_default.sample(consume=True)
        assert ok_dc
        assert item_dc == {"id": "only"}
        assert len(rb_default) == 0

    # MixReplayOp counter-PRNG keeps 64-lane checkpoints tiny (~KB) & restores legacy MT state
    from litdata.pipeline.rl import MixReplayOp

    rb_64 = ReplayBuffer(capacity=8, prioritized=True)
    rb_64.push({"prompt_id": "r0"}, priority=1.0)
    mix_op = MixReplayOp(rb_64, replay_ratio=0.25, seed=7)
    states_64 = {str(lid): mix_op.lane_state(lid) for lid in range(64)}
    assert len(json.dumps(states_64)) < 12_000
    assert "rng_counter" in states_64["0"]

    legacy_rng = random.Random(99)  # noqa: S311
    ver, internal, gauss = legacy_rng.getstate()
    mix_legacy = MixReplayOp(rb_64, replay_ratio=0.25, seed=7)
    mix_legacy.restore_lane_state(0, {"rng": [int(ver), list(internal), gauss], "replay_emitted": 3})
    assert mix_legacy._ensure_lane(0).random() == legacy_rng.random()

    # Idempotency check & invalid dtype guard
    enc1 = encode_checkpoint_value(payload)
    assert encode_checkpoint_value(enc1) == enc1
    with pytest.raises(ValueError, match="Unsupported checkpoint torch dtype"):
        decode_checkpoint_value({"__litdata_torch_tensor__": True, "dtype": "load", "shape": [1], "data": [1]})


def test_default_collate_heterogeneous_lists_and_numeric_edge_cases() -> None:
    """default_collate preserves mixed/ragged lists and avoids numeric overflow or silent truncation."""
    from litdata.pipeline.operators import default_collate

    # Heterogeneous lists that start with a number must NOT crash, coerce to <U strings, or produce dtype=object
    mixed_nested = [[1, 2], [3, [4, 5]]]
    assert default_collate(mixed_nested) == mixed_nested

    mixed_str = [[1, 2], [3, "a"]]
    res_str = default_collate(mixed_str)
    assert isinstance(res_str, list)
    assert res_str == mixed_str

    mixed_none = [[1, 2], [3, None]]
    res_none = default_collate(mixed_none)
    assert isinstance(res_none, list)
    assert res_none == mixed_none

    mixed_bool_int = [[True, False], [1, 0]]
    res_bool_int = default_collate(mixed_bool_int)
    assert isinstance(res_bool_int, list)
    assert res_bool_int == mixed_bool_int

    # Unsigned 64-bit integers and out-of-range ints must not raise OverflowError
    u64_vals = [2**63, 2**64 - 1]
    res_u64 = default_collate(u64_vals)
    assert isinstance(res_u64, np.ndarray)
    assert res_u64.dtype == np.uint64
    np.testing.assert_array_equal(res_u64, np.array(u64_vals, dtype=np.uint64))

    mixed_sign_u64 = [-1, 2**63]
    assert default_collate(mixed_sign_u64) == mixed_sign_u64

    huge_ints = [10**30, 10**30 + 1]
    assert default_collate(huge_ints) == huge_ints

    # Mixed int + float scalars must collate identically regardless of element order
    int_then_float = default_collate([1, 2.5])
    float_then_int = default_collate([1.0, 2])
    assert isinstance(int_then_float, np.ndarray)
    assert int_then_float.dtype == np.float64
    np.testing.assert_array_equal(int_then_float, np.array([1.0, 2.5], dtype=np.float64))
    assert isinstance(float_then_int, np.ndarray)
    assert float_then_int.dtype == np.float64

    # Complex scalars must not silently drop their imaginary component
    float_and_complex = [1.0, np.complex128(1 + 2j)]
    res_complex = default_collate(float_and_complex)
    assert isinstance(res_complex, list)
    assert res_complex == float_and_complex

    # Overflowing int+float promotion must fall back cleanly to list
    overflow_float = [1.0, 10**400]
    assert default_collate(overflow_float) == overflow_float

    # NumPy bool scalars and homogeneous lists still collate into compact typed arrays
    res_np_bool = default_collate([np.bool_(True), np.bool_(False)])
    assert isinstance(res_np_bool, np.ndarray)
    assert res_np_bool.dtype == np.bool_
    np.testing.assert_array_equal(res_np_bool, np.array([True, False], dtype=np.bool_))

    res_list_int = default_collate([[1, 2], [3, 4]])
    assert isinstance(res_list_int, np.ndarray)
    assert res_list_int.dtype == np.int64
    np.testing.assert_array_equal(res_list_int, np.array([[1, 2], [3, 4]], dtype=np.int64))

    res_list_bool = default_collate([[True, False], [np.bool_(False), np.bool_(True)]])
    assert isinstance(res_list_bool, np.ndarray)
    assert res_list_bool.dtype == np.bool_
    np.testing.assert_array_equal(res_list_bool, np.array([[True, False], [False, True]], dtype=np.bool_))

    res_list_u64 = default_collate([[2**63, 2**63 + 1], [2**63 + 2, 2**64 - 1]])
    assert isinstance(res_list_u64, np.ndarray)
    assert res_list_u64.dtype == np.uint64

    res_list_huge = default_collate([[1, 10**30], [2, 3]])
    assert isinstance(res_list_huge, list)
    assert res_list_huge == [[1, 10**30], [2, 3]]


def test_pipeline_batch_preserves_mixed_lists_and_u64_ids() -> None:
    """Pipeline.batch() handles mixed list metadata and uint64 IDs without crashing or corrupting values."""
    records = [
        {"hash": 2**63 + 1, "meta": [1, "tag_a"], "nested": [1, 2], "score": 1},
        {"hash": 2**63 + 2, "meta": [2, "tag_b"], "nested": [3, [4, 5]], "score": 2.5},
    ]
    batches = list(Pipeline.from_dataset(records, num_lanes=1, shuffle=False).batch(2))
    assert len(batches) == 1
    b = batches[0]
    assert isinstance(b["hash"], np.ndarray)
    assert b["hash"].dtype == np.uint64
    np.testing.assert_array_equal(b["hash"], np.array([2**63 + 1, 2**63 + 2], dtype=np.uint64))
    assert b["meta"] == [[1, "tag_a"], [2, "tag_b"]]
    assert b["nested"] == [[1, 2], [3, [4, 5]]]
    assert isinstance(b["score"], np.ndarray)
    assert b["score"].dtype == np.float64
    np.testing.assert_array_equal(b["score"], np.array([1.0, 2.5], dtype=np.float64))
