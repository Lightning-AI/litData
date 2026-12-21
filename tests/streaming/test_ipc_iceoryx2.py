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
"""Unit and cross-process integration tests for ``litdata.streaming.ipc_iceoryx2``."""

from __future__ import annotations

import gc
import hashlib
import multiprocessing as mp
import os
import subprocess
import sys
import time
import weakref
from typing import Any

import numpy as np
import pytest
import torch

from litdata.streaming.ipc_iceoryx2 import (
    ChannelConfig,
    EndOfStream,
    Iceoryx2RolloutChannel,
    Iceoryx2SPSCChannel,
    Iceoryx2WorkerTransport,
    WorkerRemoteError,
    is_iceoryx2_available,
    pack_pytree_into_buffer,
    unpack_pytree_from_buffer,
    unpack_pytree_from_sample,
)

pytestmark = pytest.mark.skipif(not is_iceoryx2_available(), reason="iceoryx2 and msgpack are required")


# ---------------------------------------------------------------------------
# Helpers (top-level so multiprocessing 'spawn' can pickle targets cleanly)
# ---------------------------------------------------------------------------


def _make_vlm_sample(sample_id: int, img_sizes: tuple[int, ...] = (4096, 8192)) -> dict[str, Any]:
    rng = np.random.default_rng(sample_id + 100)
    images = [rng.bytes(sz) for sz in img_sizes]
    arr = rng.integers(0, 65535, size=(3, 17), dtype=np.uint32)
    ten = torch.arange(sample_id, sample_id + 24, dtype=torch.float32).reshape(4, 6)
    bf16 = torch.linspace(-1.0, 1.0, steps=12, dtype=torch.bfloat16)
    return {
        "id": sample_id,
        "text": f"Sample {sample_id}: describe the {len(images)} images accurately.",
        "images": images,
        "meta": {
            "score": float(sample_id) * 0.25,
            "valid": (sample_id % 2) == 0,
            "tag": None,
            "coords": (sample_id, sample_id + 1, "px"),
            101: "int-key",
            (1, 2): "tuple-key",
            "big_int": (1 << 80) + sample_id,
        },
        "raw_ba": bytearray(b"hello-bytearray-" + bytes([sample_id & 0xFF])),
        "raw_mv": memoryview(b"hello-memoryview"),
        "empty_bytes": b"",
        "np_u32": arr,
        "np_noncontig": arr[:, ::2],
        "np_0d": np.array(sample_id, dtype=np.int64),
        "np_empty": np.empty((0, 4), dtype=np.float32),
        "torch_f32": ten,
        "torch_noncontig": ten.t(),
        "torch_bf16": bf16,
        "torch_0d": torch.tensor(3.5, dtype=torch.float64),
        "torch_empty": torch.empty((0, 3), dtype=torch.int32),
    }


def _assert_vlm_equal(expected: dict[str, Any], actual: dict[str, Any], *, zero_copy: bool) -> None:
    assert actual["id"] == expected["id"]
    assert actual["text"] == expected["text"]
    assert actual["meta"] == expected["meta"]
    assert isinstance(actual["meta"]["coords"], tuple)

    assert len(actual["images"]) == len(expected["images"])
    for exp_img, act_img in zip(expected["images"], actual["images"]):
        if zero_copy:
            assert isinstance(act_img, memoryview)
            assert act_img.tobytes() == exp_img
        else:
            assert type(act_img) is bytes
            assert act_img == exp_img

    if zero_copy:
        assert isinstance(actual["raw_ba"], memoryview)
        assert actual["raw_ba"].tobytes() == bytes(expected["raw_ba"])
        assert isinstance(actual["raw_mv"], memoryview)
        assert actual["raw_mv"].tobytes() == expected["raw_mv"].tobytes()
        assert isinstance(actual["empty_bytes"], memoryview)
        assert len(actual["empty_bytes"]) == 0
    else:
        assert type(actual["raw_ba"]) is bytearray
        assert actual["raw_ba"] == expected["raw_ba"]
        assert isinstance(actual["raw_mv"], memoryview)
        assert actual["raw_mv"].tobytes() == expected["raw_mv"].tobytes()
        assert type(actual["empty_bytes"]) is bytes
        assert actual["empty_bytes"] == b""

    np.testing.assert_array_equal(actual["np_u32"], expected["np_u32"])
    np.testing.assert_array_equal(actual["np_noncontig"], expected["np_noncontig"])
    np.testing.assert_array_equal(actual["np_0d"], expected["np_0d"])
    assert actual["np_0d"].shape == ()
    assert actual["np_empty"].shape == (0, 4)
    assert actual["np_empty"].dtype == np.float32

    assert torch.equal(actual["torch_f32"], expected["torch_f32"])
    assert torch.equal(actual["torch_noncontig"], expected["torch_noncontig"])
    assert torch.equal(actual["torch_bf16"], expected["torch_bf16"])
    assert actual["torch_bf16"].dtype == torch.bfloat16
    assert torch.equal(actual["torch_0d"], expected["torch_0d"])
    assert actual["torch_0d"].shape == ()
    assert actual["torch_empty"].shape == (0, 3)
    assert actual["torch_empty"].dtype == torch.int32


def _spsc_variable_size_producer(cfg: ChannelConfig, sizes: list[int]) -> None:
    with Iceoryx2SPSCChannel.from_config(cfg, role="producer") as ch:
        assert ch.wait_for_consumer(timeout_s=15.0)
        for idx, sz in enumerate(sizes):
            pattern = bytes([(idx * 37 + b) & 0xFF for b in range(251)])
            payload = (pattern * (sz // len(pattern) + 1))[:sz]
            digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
            batch = {
                "idx": idx,
                "size": sz,
                "digest": digest,
                "blob": payload,
                "tensor": torch.full((16,), idx, dtype=torch.int64),
            }
            assert ch.send(batch)
        ch.send_eof(wait_ack=True, ack_timeout_s=10.0)


def _spsc_error_producer(cfg: ChannelConfig) -> None:
    with Iceoryx2SPSCChannel.from_config(cfg, role="producer") as ch:
        assert ch.wait_for_consumer(timeout_s=15.0)
        ch.send({"ok": 1})
        try:
            raise ValueError("synthetic-worker-boom")
        except ValueError as exc:
            ch.send_error(exc, wait_ack=True, ack_timeout_s=5.0)


def _spsc_early_close_producer(cfg: ChannelConfig, n_attempts: int) -> None:
    with Iceoryx2SPSCChannel.from_config(cfg, role="producer") as ch:
        if not ch.wait_for_consumer(timeout_s=15.0):
            return
        for i in range(n_attempts):
            delivered = ch.send({"seq": i, "buf": bytes([i & 0xFF]) * 4096})
            if not delivered:
                break


def _multi_worker_producer(cfg: ChannelConfig, worker_id: int, num_batches: int) -> None:
    with Iceoryx2SPSCChannel.from_config(cfg, role="producer") as ch:
        assert ch.wait_for_consumer(timeout_s=20.0)
        for b in range(num_batches):
            sz = 16 * 1024 * ((b % 4) + 1)
            fill = (worker_id * 31 + b) & 0xFF
            raw = bytes([fill]) * sz
            arr = np.full((64,), worker_id * 1000 + b, dtype=np.int32)
            batch = {
                "worker_id": worker_id,
                "batch_idx": b,
                "fill": fill,
                "size": sz,
                "raw": raw,
                "arr": arr,
            }
            assert ch.send(batch)
        ch.send_eof(wait_ack=True, ack_timeout_s=15.0)


def _rl_actor_producer(channel: Iceoryx2RolloutChannel, actor_id: int, n_rollouts: int) -> None:
    with channel.open_publisher() as pub:
        assert pub.wait_for_subscriber(timeout_s=15.0)
        for step in range(n_rollouts):
            prompt_len = 32 + (step * 17) % 128
            comp_len = 64 + (actor_id * 29 + step * 31) % 256
            img_sz = 4096 * ((step % 3) + 1)
            rollout = {
                "actor_id": actor_id,
                "step": step,
                "prompt_ids": torch.arange(prompt_len, dtype=torch.int32) + actor_id * 1000,
                "completion_ids": torch.arange(comp_len, dtype=torch.int32) + step * 100,
                "rewards": np.array([0.5 * actor_id + 0.1 * step, -0.25], dtype=np.float32),
                "logprobs": torch.linspace(-2.0, -0.1, steps=comp_len, dtype=torch.float32),
                "images": [bytes([(actor_id + step) & 0xFF]) * img_sz],
            }
            assert pub.publish(rollout) >= 1
        # Keep dynamic segment alive briefly until trainer drains all queued messages
        time.sleep(0.15)


# ---------------------------------------------------------------------------
# 1. PyTree buffer packing / unpacking tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zero_copy", [False, True])
def test_pytree_roundtrip_nested_vlm(zero_copy: bool) -> None:
    batch = [_make_vlm_sample(i, img_sizes=(2048, 3072 + i * 111)) for i in range(4)]
    buf = pack_pytree_into_buffer(batch)
    assert isinstance(buf, bytearray)

    decoded = unpack_pytree_from_buffer(buf, zero_copy=zero_copy)
    assert isinstance(decoded, list)
    assert len(decoded) == 4
    for exp, act in zip(batch, decoded):
        _assert_vlm_equal(exp, act, zero_copy=zero_copy)

    # Verify zero_copy=True truly views the buffer, while zero_copy=False owns independent copies.
    if zero_copy:
        assert decoded[0]["np_u32"].base is not None
    else:
        orig_img0 = bytes(decoded[0]["images"][0])
        buf[:] = b"\x00" * len(buf)
        assert decoded[0]["images"][0] == orig_img0


@pytest.mark.parametrize("zero_copy", [False, True])
def test_fast_path_single_leaves(zero_copy: bool) -> None:
    # Single torch.Tensor (Text-4096 shape)
    t_in = torch.from_numpy(np.arange(64 * 128, dtype=np.uint32).reshape(64, 128))
    t_out = unpack_pytree_from_buffer(pack_pytree_into_buffer(t_in), zero_copy=zero_copy)
    assert isinstance(t_out, torch.Tensor)
    assert t_out.dtype == torch.uint32
    assert torch.equal(t_out, t_in)

    # Single np.ndarray
    a_in = np.arange(512, dtype=np.float32).reshape(16, 32)
    a_out = unpack_pytree_from_buffer(pack_pytree_into_buffer(a_in), zero_copy=zero_copy)
    np.testing.assert_array_equal(a_out, a_in)

    # Single bytes / bytearray / memoryview / empty bytes
    b_in = b"fast-path-bytes" * 100
    b_out = unpack_pytree_from_buffer(pack_pytree_into_buffer(b_in), zero_copy=zero_copy)
    assert (b_out.tobytes() if zero_copy else b_out) == b_in

    ba_in = bytearray(b"fast-path-bytearray")
    ba_out = unpack_pytree_from_buffer(pack_pytree_into_buffer(ba_in), zero_copy=zero_copy)
    assert (ba_out.tobytes() if zero_copy else bytes(ba_out)) == bytes(ba_in)

    mv_in = memoryview(b"fast-path-memoryview")
    mv_out = unpack_pytree_from_buffer(pack_pytree_into_buffer(mv_in), zero_copy=zero_copy)
    assert isinstance(mv_out, memoryview)
    assert mv_out.tobytes() == b"fast-path-memoryview"

    empty_out = unpack_pytree_from_buffer(pack_pytree_into_buffer(b""), zero_copy=zero_copy)
    assert len(empty_out) == 0


def test_pytree_error_cases() -> None:
    with pytest.raises(TypeError, match="Unsupported object type"):
        pack_pytree_into_buffer(object())

    with pytest.raises(ValueError, match="Truncated frame"):
        unpack_pytree_from_buffer(b"short")

    with pytest.raises(ValueError, match="Invalid iceoryx2 LitData frame magic"):
        unpack_pytree_from_buffer(b"NOPE" + b"\x00" * 32)


# ---------------------------------------------------------------------------
# 2. SHM lease lifetime, 64-byte alignment, and immediate release
# ---------------------------------------------------------------------------


def test_shm_lease_alignment_and_gc_release() -> None:
    with Iceoryx2SPSCChannel("lease_test", role="both", buffer_size=4, max_borrowed_samples=8) as ch:
        sample = _make_vlm_sample(7, img_sizes=(4096,))
        assert ch.send(sample)

        decoded, lease = ch.recv(zero_copy=True, return_lease=True)
        assert lease is not None
        assert not lease.released
        lease_ref = weakref.ref(lease)

        # Verify true 64-byte virtual memory alignment inside SHM for ndarray & torch.Tensor!
        arr = decoded["np_u32"]
        ten = decoded["torch_f32"]
        img_mv = decoded["images"][0]
        assert int(arr.__array_interface__["data"][0]) % 64 == 0
        assert int(ten.data_ptr()) % 64 == 0

        _assert_vlm_equal(sample, decoded, zero_copy=True)

        # Keep only one view at a time and confirm lease stays alive until the final view drops.
        del decoded, lease
        gc.collect()
        assert lease_ref() is not None

        del img_mv
        gc.collect()
        assert lease_ref() is not None

        del arr
        gc.collect()
        assert lease_ref() is not None

        del ten
        gc.collect()
        assert lease_ref() is None


def test_spsc_zero_copy_false_immediate_release() -> None:
    with Iceoryx2SPSCChannel(
        "copy_release", role="both", buffer_size=2, max_borrowed_samples=2, initial_max_slice_len=64 * 1024
    ) as ch:
        # Receiving 20 batches with max_borrowed_samples=2 proves every sample is released immediately.
        kept = []
        for i in range(20):
            assert ch.send({"i": i, "data": bytes([i & 0xFF]) * 1024, "t": torch.full((8,), i, dtype=torch.int32)})
            item = ch.recv(zero_copy=False)
            kept.append(item)
        assert len(kept) == 20
        assert kept[0]["data"] == b"\x00" * 1024
        assert kept[19]["data"] == bytes([19]) * 1024
        assert kept[19]["t"].tolist() == [19] * 8


# ---------------------------------------------------------------------------
# 3. Cross-process variable-size SPSC (16 KiB -> 16 MiB) + error + early close
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zero_copy", [False, True])
def test_spsc_cross_process_variable_sizes(zero_copy: bool) -> None:
    # Start small (64 KiB) and grow dynamically up to 16 MiB via PowerOfTwo!
    sizes = [16 * 1024, 128 * 1024, 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024]
    ctx = mp.get_context("spawn")
    cfg = ChannelConfig(
        channel_name="var_size",
        run_id=f"varsz_{os.getpid()}_{int(zero_copy)}_{time.time_ns()}",
        buffer_size=2,
        max_borrowed_samples=8,
        initial_max_slice_len=64 * 1024,
        allocation_strategy="power_of_two",
        zero_copy=zero_copy,
    )
    proc = ctx.Process(target=_spsc_variable_size_producer, args=(cfg, sizes))
    proc.start()
    try:
        with Iceoryx2SPSCChannel.from_config(cfg, role="consumer") as consumer:
            received = 0
            while True:
                item = consumer.recv(timeout_s=20.0)
                if item is EndOfStream:
                    break
                idx = item["idx"]
                assert item["size"] == sizes[idx]
                blob = item["blob"]
                assert len(blob) == sizes[idx]
                raw = blob.tobytes() if zero_copy else blob
                assert hashlib.blake2b(raw, digest_size=16).hexdigest() == item["digest"]
                assert item["tensor"].tolist() == [idx] * 16
                received += 1
                del item
            assert received == len(sizes)
    finally:
        proc.join(timeout=15.0)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    assert proc.exitcode == 0


def test_spsc_cross_process_error_propagation() -> None:
    ctx = mp.get_context("spawn")
    cfg = ChannelConfig(
        channel_name="err_prop",
        run_id=f"err_{os.getpid()}_{time.time_ns()}",
        buffer_size=2,
        initial_max_slice_len=16 * 1024,
    )
    proc = ctx.Process(target=_spsc_error_producer, args=(cfg,))
    proc.start()
    try:
        with Iceoryx2SPSCChannel.from_config(cfg, role="consumer") as consumer:
            assert consumer.recv(timeout_s=15.0) == {"ok": 1}
            with pytest.raises(WorkerRemoteError, match="synthetic-worker-boom"):
                consumer.recv(timeout_s=15.0)
    finally:
        proc.join(timeout=10.0)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    assert proc.exitcode == 0


def test_spsc_early_consumer_close_unblocks_producer() -> None:
    ctx = mp.get_context("spawn")
    cfg = ChannelConfig(
        channel_name="early_close",
        run_id=f"early_{os.getpid()}_{time.time_ns()}",
        buffer_size=2,
        initial_max_slice_len=16 * 1024,
    )
    proc = ctx.Process(target=_spsc_early_close_producer, args=(cfg, 500))
    proc.start()
    try:
        with Iceoryx2SPSCChannel.from_config(cfg, role="consumer") as consumer:
            first = consumer.recv(timeout_s=15.0)
            assert first["seq"] == 0
            # Let producer fill buffer=2 and block in RetryUntilDelivered, then close consumer!
            time.sleep(0.05)
        proc.join(timeout=5.0)
        assert not proc.is_alive()
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join()


def test_spsc_clean_fork_before_node_init() -> None:
    """Verify fork works cleanly in a fresh Python process when workers fork BEFORE Node creation."""
    code = """
import multiprocessing as mp, os
from litdata.streaming.ipc_iceoryx2 import ChannelConfig, EndOfStream, Iceoryx2SPSCChannel

cfg = ChannelConfig(channel_name="fork_ok", run_id=f"fk_{os.getpid()}", buffer_size=2, initial_max_slice_len=65536)

def child():
    with Iceoryx2SPSCChannel.from_config(cfg, role="producer") as ch:
        assert ch.wait_for_consumer(timeout_s=10.0)
        for i in range(8):
            assert ch.send({"i": i, "b": bytes([i]) * 1024})
        ch.send_eof(wait_ack=True)

ctx = mp.get_context("fork")
p = ctx.Process(target=child)
p.start()
with Iceoryx2SPSCChannel.from_config(cfg, role="consumer") as ch:
    got = []
    while True:
        item = ch.recv(timeout_s=10.0, zero_copy=True)
        if item is EndOfStream:
            break
        got.append((item["i"], item["b"][0], len(item["b"])))
        del item
p.join(timeout=10.0)
assert p.exitcode == 0
assert got == [(i, i, 1024) for i in range(8)]
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20, check=False)  # noqa: S603
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 4. Multi-worker deterministic round-robin & WaitSet delivery (8 workers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("zero_copy", [False, True])
def test_multi_worker_transport_8_workers(deterministic: bool, zero_copy: bool) -> None:
    num_workers = 8
    batches_per_worker = 20
    ctx = mp.get_context("spawn")

    transport = Iceoryx2WorkerTransport(
        num_workers=num_workers,
        buffer_size=2,  # Tight backpressure!
        max_borrowed_samples=8,
        initial_max_slice_len=128 * 1024,
        zero_copy=zero_copy,
        deterministic=deterministic,
    )

    procs = [
        ctx.Process(target=_multi_worker_producer, args=(transport.worker_config(wid), wid, batches_per_worker))
        for wid in range(num_workers)
    ]
    for p in procs:
        p.start()

    try:
        seen_per_worker: dict[int, list[int]] = {w: [] for w in range(num_workers)}
        delivery_order: list[int] = []
        with transport.open_consumer():
            for batch in transport:
                wid = batch["worker_id"]
                bidx = batch["batch_idx"]
                fill = batch["fill"]
                raw = batch["raw"]
                assert len(raw) == batch["size"]
                assert raw[0] == fill
                assert raw[-1] == fill
                assert int(batch["arr"][0]) == wid * 1000 + bidx
                seen_per_worker[wid].append(bidx)
                delivery_order.append(wid)
                del batch

        for wid in range(num_workers):
            assert seen_per_worker[wid] == list(range(batches_per_worker))
        assert len(delivery_order) == num_workers * batches_per_worker

        if deterministic:
            expected_order = [w for _ in range(batches_per_worker) for w in range(num_workers)]
            assert delivery_order == expected_order
    finally:
        for p in procs:
            p.join(timeout=15.0)
            if p.is_alive():
                p.terminate()
                p.join()

    assert all(p.exitcode == 0 for p in procs)


# ---------------------------------------------------------------------------
# 5. Cross-process RL Rollout Channel (4 actors -> 1 trainer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zero_copy", [False, True])
def test_rl_rollout_channel_cross_process(zero_copy: bool) -> None:
    num_actors = 4
    rollouts_per_actor = 12
    ctx = mp.get_context("spawn")

    channel = Iceoryx2RolloutChannel(
        topic="grpo_rollouts",
        max_publishers=num_actors,
        max_subscribers=2,
        buffer_size=16,
        max_borrowed_samples=16,
        initial_max_slice_len=256 * 1024,
        drop_on_full=False,
        zero_copy=zero_copy,
    )

    with channel.open_subscriber(zero_copy=zero_copy) as sub:
        actors = [
            ctx.Process(target=_rl_actor_producer, args=(channel, aid, rollouts_per_actor)) for aid in range(num_actors)
        ]
        for p in actors:
            p.start()

        try:
            seen: dict[int, set[int]] = {aid: set() for aid in range(num_actors)}
            total_expected = num_actors * rollouts_per_actor
            total_got = 0
            while total_got < total_expected:
                batch = sub.receive_batch(max_items=4, timeout_s=15.0)
                for r in batch:
                    aid = r["actor_id"]
                    step = r["step"]
                    assert int(r["prompt_ids"][0].item()) == aid * 1000
                    assert int(r["completion_ids"][0].item()) == step * 100
                    assert r["rewards"].shape == (2,)
                    assert r["logprobs"].shape == r["completion_ids"].shape
                    img = r["images"][0]
                    assert img[0] == ((aid + step) & 0xFF)
                    assert img[-1] == ((aid + step) & 0xFF)
                    seen[aid].add(step)
                    total_got += 1
                del batch

            for aid in range(num_actors):
                assert seen[aid] == set(range(rollouts_per_actor))
        finally:
            for p in actors:
                p.join(timeout=15.0)
                if p.is_alive():
                    p.terminate()
                    p.join()

    assert all(p.exitcode == 0 for p in actors)


# ---------------------------------------------------------------------------
# Regression tests for iceoryx2==0.10.1 & Python 3.14t edge cases
# ---------------------------------------------------------------------------


def test_zero_copy_no_reference_cycle_with_gc_disabled() -> None:
    """Ensure zero-copy PyTree decoding creates zero reference cycles.

    With ``gc.disable()`` and ``max_borrowed_samples=2``, streaming 25 nested VLM
    PyTrees (including tuples, bytes, NumPy arrays, and PyTorch tensors) must
    never hit ``ExceedsMaxBorrows`` on Python 3.13 or free-threaded Python 3.14t.
    """
    gc.disable()
    try:
        with Iceoryx2SPSCChannel(
            "no_cycle",
            role="both",
            buffer_size=2,
            max_borrowed_samples=2,
            initial_max_slice_len=64 * 1024,
            zero_copy=True,
        ) as ch:
            payload = [
                {
                    "id": i,
                    "text": f"sample-{i}",
                    "images": [bytes([i & 0xFF]) * 2048],
                    "meta": (b"hdr", np.arange(8, dtype=np.float32), torch.arange(8, dtype=torch.int64)),
                }
                for i in range(4)
            ]
            for step in range(25):
                assert ch.send(payload)
                sample = ch._sub.receive()
                assert sample is not None
                out = unpack_pytree_from_sample(sample, zero_copy=True)
                assert len(out) == 4
                assert int(out[0]["images"][0][0]) == 0
                assert out[1]["meta"][0] == b"hdr"
                del out, sample
    finally:
        gc.enable()


def _sub_first_producer_proc(cfg: Any, n_items: int) -> None:
    ch = Iceoryx2SPSCChannel.from_config(cfg, role="producer")
    try:
        assert ch.wait_for_consumer(timeout_s=15.0)
        for i in range(n_items):
            assert ch.send({"seq": i, "blob": bytes([i & 0xFF]) * 4096})
        ch.send_eof(wait_ack=True, ack_timeout_s=10.0)
    finally:
        ch.close()


def test_spsc_sub_first_full_buffer_backpressure() -> None:
    """Verify lossless delivery when consumer opens before producer and delays first recv.

    Guards against the ``iceoryx2==0.10.1`` quirk where a pre-created subscriber
    whose ring fills before its first ``receive()`` causes ``send()`` to return 0
    despite ``BackpressureStrategy.RetryUntilDelivered``.
    """
    n_items = 20
    consumer = Iceoryx2SPSCChannel(
        "sub_first",
        role="consumer",
        buffer_size=2,
        max_borrowed_samples=4,
        initial_max_slice_len=64 * 1024,
        zero_copy=False,
    )
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_sub_first_producer_proc, args=(consumer.config, n_items))
    proc.start()
    try:
        # Let the producer attach and fill the 2-slot buffer before we call recv() once.
        time.sleep(0.5)
        got: list[int] = []
        while True:
            item = consumer.recv(timeout_s=15.0)
            if item is EndOfStream:
                break
            got.append(item["seq"])
            assert len(item["blob"]) == 4096
        assert got == list(range(n_items))
    finally:
        consumer.close()
        proc.join(timeout=15.0)
        assert proc.exitcode == 0


def test_ipc_validation_corrupted_frames_and_edge_types() -> None:
    """Validate frame header/leaf bounds, reject unsafe dtypes, and handle conj/neg, scalars & empty views."""
    import struct

    # 1. Reject unsafe dtypes (object, structured) on encode.
    with pytest.raises(TypeError):
        pack_pytree_into_buffer(np.array(["a", "b"], dtype=object))
    with pytest.raises(TypeError):
        pack_pytree_into_buffer({"x": np.zeros(4, dtype=[("a", "i4"), ("b", "f4")])})

    # 2. Edge types: conj/neg CPU tensors, np.generic scalars, empty multi-dim memoryview, bytes subclasses.
    class _MyBytes(bytes):
        pass

    base_c = torch.tensor([1.0 + 2.0j, -3.0 + 4.0j], dtype=torch.complex64)
    base_n = torch.tensor([2.0, -5.0], dtype=torch.float32)
    empty_mv = memoryview(np.empty((0, 3), dtype=np.float32))
    payload = {
        "conj": base_c.conj(),
        "neg": base_n.neg(),
        "np_int": np.int64(99),
        "np_float": np.float32(1.5),
        "empty_mv": empty_mv,
        "sub_bytes": _MyBytes(b"hello"),
    }
    buf = pack_pytree_into_buffer(payload)
    out = unpack_pytree_from_buffer(buf, zero_copy=False)
    assert torch.equal(out["conj"], payload["conj"].resolve_conj())
    assert torch.equal(out["neg"], payload["neg"].resolve_neg())
    assert out["np_int"] == 99
    assert abs(out["np_float"] - 1.5) < 1e-6
    assert len(out["empty_mv"]) == 0
    assert out["sub_bytes"] == b"hello"

    # 3. Corrupted header: meta_len exceeding data_offset must raise ValueError, not crash.
    bad_hdr = bytearray(buf)
    magic, version, kind, flags, _meta_len, data_offset, data_len = struct.unpack_from("<4sBBHIIQ", bad_hdr, 0)
    struct.pack_into("<4sBBHIIQ", bad_hdr, 0, magic, version, kind, flags, data_offset + 100, data_offset, data_len)
    with pytest.raises(ValueError, match="Corrupted frame"):
        unpack_pytree_from_buffer(bad_hdr, zero_copy=False)


def test_ipc_lease_refuses_premature_release_and_closed_try_recv() -> None:
    """ShmSampleLease refuses release() while views exist; try_recv on closed channel raises ChannelClosedError."""
    with Iceoryx2SPSCChannel("lease_guard", role="both", buffer_size=4, max_borrowed_samples=4) as ch:
        assert ch.send({"arr": np.arange(64, dtype=np.int32)})
        decoded, lease = ch.recv(zero_copy=True, return_lease=True)
        assert lease is not None
        with pytest.raises(BufferError):
            lease.release()
        del decoded
        gc.collect()
        lease.release()
        assert lease.released

        # role="both" send_eof(wait_ack=True) must not self-deadlock waiting for ACK.
        ch.send_eof(wait_ack=True, ack_timeout_s=1.0)
        assert ch.recv(timeout_s=1.0) is EndOfStream

    from litdata.streaming.ipc_iceoryx2 import ChannelClosedError

    with pytest.raises(ChannelClosedError):
        ch.try_recv()


def _empty_shard_producer_proc(cfg: Any) -> None:
    ch = Iceoryx2SPSCChannel.from_config(cfg, role="producer")
    try:
        # Empty shard: immediately send_eof() without sending any data batches first.
        ch.send_eof(wait_ack=True, ack_timeout_s=10.0)
    finally:
        ch.close()


def test_ipc_empty_shard_send_eof_waits_for_consumer() -> None:
    """An empty producer shard calling send_eof() before consumer opens still delivers EndOfStream cleanly."""
    cfg = ChannelConfig(channel_name="empty_eof", run_id=f"empty_{os.getpid()}", connect_timeout_s=10.0)
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_empty_shard_producer_proc, args=(cfg,))
    proc.start()
    try:
        # Delay consumer startup so producer enters send_eof() before subscriber exists.
        time.sleep(0.3)
        with Iceoryx2SPSCChannel.from_config(cfg, role="consumer") as consumer:
            assert consumer.recv(timeout_s=10.0) is EndOfStream
    finally:
        proc.join(timeout=10.0)
        assert proc.exitcode == 0
