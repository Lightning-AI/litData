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
"""Tests for PinnedBatchRing, AsyncCUDAPrefetcher, and FusedJPEGDecoder."""

from __future__ import annotations

import io
import pickle
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from litdata.streaming import (
    AsyncCUDAPrefetcher,
    Cache,
    CombinedStreamingDataset,
    FusedJPEGDecoder,
    PinnedBatchRing,
    StreamingDataLoader,
    StreamingDataset,
    TokensLoader,
)
from litdata.streaming.pinned_ring import copy_batch_into_slot, infer_spec_from_batch, slice_slot
from litdata.streaming.writer import BinaryWriter


def _make_gradient_image(w: int, h: int, *, mode: str = "RGB", seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    if mode == "L":
        arr = np.clip(0.5 * xs + 0.5 * ys + rng.uniform(-8, 8, (h, w)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L")
    if mode == "CMYK":
        c = np.clip(xs * np.ones((h, 1)), 0, 255).astype(np.uint8)
        m = np.clip(ys * np.ones((1, w)), 0, 255).astype(np.uint8)
        y = np.clip(255 - 0.5 * (xs + ys), 0, 255).astype(np.uint8)
        k = np.full((h, w), 16, dtype=np.uint8)
        return Image.fromarray(np.stack([c, m, y, k], axis=-1), mode="CMYK")
    r = np.clip(xs * np.ones((h, 1)) + rng.uniform(-6, 6, (h, w)), 0, 255).astype(np.uint8)
    g = np.clip(ys * np.ones((1, w)) + rng.uniform(-6, 6, (h, w)), 0, 255).astype(np.uint8)
    b = np.clip(255 - 0.5 * (xs + ys) + rng.uniform(-6, 6, (h, w)), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _encode_jpeg(img: Image.Image, *, quality: int = 92, subsampling: int = 2, progressive: bool = False) -> bytes:
    buf = io.BytesIO()
    kwargs: dict[str, Any] = {"format": "JPEG", "quality": quality, "progressive": progressive}
    if img.mode == "RGB":
        kwargs["subsampling"] = subsampling
    img.save(buf, **kwargs)
    return buf.getvalue()


def _write_tokens_dataset(root: str, *, num_chunks: int = 8, tokens_per_chunk: int = 256, block_size: int = 16) -> str:
    cache = Cache(root, chunk_bytes=f"{tokens_per_chunk * 4}B", item_loader=TokensLoader(block_size=block_size))
    idx = 0
    for _c in range(num_chunks):
        for _s in range(tokens_per_chunk // block_size):
            arr = torch.arange(idx * block_size, (idx + 1) * block_size, dtype=torch.int32)
            cache[idx] = arr
            idx += 1
    cache.done()
    cache.merge()
    return root


def _write_pytree_dataset(root: str, *, num_items: int = 96) -> str:
    writer = BinaryWriter(root, chunk_bytes="64KB")
    for i in range(num_items):
        writer[i] = {
            "x": np.full((4, 8), float(i), dtype=np.float32),
            "label": i,
        }
    writer.done()
    return root


def _write_jpeg_dataset(root: str, *, num_items: int = 48, as_pil_jpeg: bool = False) -> str:
    writer = BinaryWriter(root, chunk_bytes="512KB")
    for i in range(num_items):
        img = _make_gradient_image(128 + (i % 3) * 16, 96 + (i % 2) * 16, seed=i)
        raw = _encode_jpeg(img, quality=90)
        writer[i] = {
            "image": Image.open(io.BytesIO(raw)) if as_pil_jpeg else raw,
            "label": i,
        }
    writer.done()
    return root


# ---------------------------------------------------------------------------
# 1. FusedJPEGDecoder tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("subsampling", [0, 1, 2])
@pytest.mark.parametrize("progressive", [False, True])
def test_fused_jpeg_rgb_subsampling_and_progressive(subsampling: int, progressive: bool) -> None:
    img = _make_gradient_image(333, 217, seed=42)
    raw = _encode_jpeg(img, quality=95, subsampling=subsampling, progressive=progressive)

    dec_hwc = FusedJPEGDecoder(output_size=(112, 112), mode="center", crop_ratio=1.0, layout="HWC")
    dec_chw = FusedJPEGDecoder(output_size=(112, 112), mode="center", crop_ratio=1.0, layout="CHW")

    out_hwc = dec_hwc(raw)
    out_chw = dec_chw(raw)

    assert out_hwc.shape == (112, 112, 3)
    assert out_hwc.dtype == torch.uint8
    assert out_chw.shape == (3, 112, 112)
    assert out_chw.dtype == torch.uint8
    assert torch.equal(out_hwc.permute(2, 0, 1), out_chw)

    # Check visual fidelity against PIL reference (PSNR > 26 dB even across IDCT scale).
    w, h = img.size
    side = min(w, h)
    ref = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize(
        (112, 112), Image.Resampling.BILINEAR
    )
    ref_arr = np.asarray(ref, dtype=np.float32)
    got_arr = out_hwc.numpy().astype(np.float32)
    mse = float(np.mean((ref_arr - got_arr) ** 2))
    psnr = 99.0 if mse < 1e-6 else 10.0 * np.log10((255.0**2) / mse)
    assert psnr > 26.0, f"PSNR too low: {psnr:.2f} dB (native={dec_hwc.is_native_available})"


@pytest.mark.parametrize("mode", ["L", "CMYK"])
def test_fused_jpeg_grayscale_and_cmyk(mode: str) -> None:
    img = _make_gradient_image(200, 150, mode=mode, seed=7)
    raw = _encode_jpeg(img, quality=92)
    dec = FusedJPEGDecoder(output_size=(64, 64), mode="full", layout="HWC")
    out = dec(raw)
    assert out.shape == (64, 64, 3)
    assert out.dtype == torch.uint8
    if mode == "L":
        assert torch.equal(out[:, :, 0], out[:, :, 1])
        assert torch.equal(out[:, :, 1], out[:, :, 2])


def test_fused_jpeg_modes_upscale_corner_and_decode_into() -> None:
    small = _encode_jpeg(_make_gradient_image(64, 48, seed=1), quality=95)
    large = _encode_jpeg(_make_gradient_image(512, 384, seed=2), quality=95)

    # Upscaling
    dec_up = FusedJPEGDecoder(output_size=(192, 192), mode="full", layout="CHW")
    assert dec_up(small).shape == (3, 192, 192)

    # RRC determinism with fixed seed & variation across calls
    dec_rrc = FusedJPEGDecoder(output_size=(128, 128), mode="rrc", layout="CHW", seed=123)
    out1 = dec_rrc(large)
    out2 = dec_rrc(large)
    assert out1.shape == (3, 128, 128)
    assert out2.shape == (3, 128, 128)
    assert not torch.equal(out1, out2)

    # Explicit corner crops
    dec_tl = FusedJPEGDecoder(output_size=(64, 64), mode="explicit", crop_box=(0, 0, 128, 128), layout="HWC")
    dec_br = FusedJPEGDecoder(output_size=(64, 64), mode="explicit", crop_box=(384, 256, 128, 128), layout="HWC")
    top_left = dec_tl(large)
    bot_right = dec_br(large)
    assert top_left.shape == (64, 64, 3)
    assert not torch.equal(top_left, bot_right)

    # decode_into preallocated destination (and deserialize_into with memoryview)
    dst = torch.empty((3, 128, 128), dtype=torch.uint8)
    dec_center = FusedJPEGDecoder(output_size=(128, 128), mode="center", layout="CHW")
    ret = dec_center.decode_into(memoryview(large), dst)
    assert ret.data_ptr() == dst.data_ptr()
    assert torch.equal(dst, dec_center(large))


def test_fused_jpeg_corrupt_and_empty_inputs_safe() -> None:
    dec = FusedJPEGDecoder(output_size=(64, 64), mode="center", layout="CHW")
    for bad in (b"", b"\x00\x01\x02", b"\xff\xd8\xff\xe0" + b"\x00" * 32):
        with pytest.raises(ValueError, match="Failed to decode JPEG|FusedJPEGDecoder"):
            dec(bad)


def test_fused_jpeg_fallback_disable_env_and_pickling(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _encode_jpeg(_make_gradient_image(160, 120, seed=9), quality=90)

    dec = FusedJPEGDecoder(output_size=(80, 80), mode="center", layout="CHW", seed=77)
    dec_unpickled = pickle.loads(pickle.dumps(dec))  # noqa: S301
    assert torch.equal(dec(raw), dec_unpickled(raw))

    monkeypatch.setenv("LITDATA_FUSED_JPEG_DISABLE", "1")
    dec_fb = FusedJPEGDecoder(output_size=(80, 80), mode="center", layout="CHW")
    assert not dec_fb.is_native_available
    out_fb = dec_fb(raw)
    assert out_fb.shape == (3, 80, 80)
    assert out_fb.dtype == torch.uint8


@pytest.mark.parametrize("backend", ["thread", "process"])
@pytest.mark.parametrize("as_pil_jpeg", [False, True])
def test_fused_jpeg_streaming_dataset_e2e(tmp_path: Any, backend: str, as_pil_jpeg: bool) -> None:
    data_dir = _write_jpeg_dataset(
        str(tmp_path / f"jpegs_{backend}_{as_pil_jpeg}"), num_items=32, as_pil_jpeg=as_pil_jpeg
    )
    dec = FusedJPEGDecoder(output_size=(64, 64), mode="center", layout="CHW")
    ds = StreamingDataset(data_dir, shuffle=False, serializers={"bytes": dec, "jpeg": dec})
    loader = StreamingDataLoader(
        ds,
        batch_size=8,
        num_workers=2,
        backend=backend,
        pinned_ring_size=4 if backend == "thread" else 0,
    )
    labels: list[int] = []
    for batch in loader:
        assert batch["image"].shape == (8, 3, 64, 64)
        assert batch["image"].dtype == torch.uint8
        labels.extend(batch["label"].tolist())
    assert sorted(labels) == list(range(32))


# ---------------------------------------------------------------------------
# 2. PinnedBatchRing & StreamingDataLoader(pinned_ring_size=...) tests
# ---------------------------------------------------------------------------


def test_pinned_batch_ring_unit_alias_protection_and_short_slices() -> None:
    sample_batch = {
        "tokens": torch.arange(32, dtype=torch.int32).reshape(4, 8),
        "meta": (torch.zeros((4, 2), dtype=torch.float32),),
    }
    spec = infer_spec_from_batch(sample_batch, batch_size=4)
    assert spec is not None

    ring = PinnedBatchRing(ring_size=2, spec=spec, pin_memory=True)
    assert ring.initialized

    # Fill slot 0 and KEEP a reference (simulating saved.append(batch) in CPU user code).
    s0, slot0 = ring.acquire_for_write(check_aliases=True)
    view0, ok = copy_batch_into_slot(slot0, sample_batch)
    assert ok
    kept_ref = view0  # user retains reference to yielded batch!
    kept_slice = view0["tokens"][:2]  # AND a slice view!
    kept_numpy = view0["tokens"].numpy()  # AND a numpy view!
    expected_tokens = sample_batch["tokens"].clone()
    ring.release(s0, None)

    # Fill slot 1
    s1, slot1 = ring.acquire_for_write(check_aliases=True)
    ring.release(s1, None)

    # Re-acquire slot 0: ring MUST detect external alias and replace storage transparently!
    s0_again, slot0_new = ring.acquire_for_write(check_aliases=True)
    assert s0_again == s0
    slot0_new["tokens"].fill_(999)
    ring.release(s0_again, None)

    # Previously retained references MUST NOT have been corrupted!
    assert torch.equal(kept_ref["tokens"], expected_tokens)
    assert torch.equal(kept_slice, expected_tokens[:2])
    assert np.array_equal(kept_numpy, expected_tokens.numpy())

    # Short tail slice check
    tail = slice_slot(slot0_new, 2, 4)
    assert tail["tokens"].shape == (2, 8)
    assert tail["meta"][0].shape == (2, 2)


@pytest.mark.parametrize("ring_size", [1, 2, 4])
def test_streaming_dataloader_pinned_ring_small_ring_no_deadlock_and_exact_parity(
    tmp_path: Any, ring_size: int
) -> None:
    # 8 workers with ring_size < num_workers (1, 2, 4) must NEVER deadlock AND match non-ring order identically!
    data_dir = _write_tokens_dataset(
        str(tmp_path / f"toks_{ring_size}"), num_chunks=8, tokens_per_chunk=256, block_size=16
    )

    def _run(pinned_ring_size: int) -> list[torch.Tensor]:
        ds = StreamingDataset(data_dir, item_loader=TokensLoader(block_size=16), shuffle=False)
        loader = StreamingDataLoader(
            ds,
            batch_size=4,
            num_workers=8,
            backend="thread",
            drop_last=False,
            pinned_ring_size=pinned_ring_size,
        )
        # Intentionally retain EVERY yielded batch in a list to verify CPU alias protection too!
        return list(loader)

    ref_batches = _run(0)
    ring_batches = _run(ring_size)

    assert len(ref_batches) == len(ring_batches) > 0
    for ref, got in zip(ref_batches, ring_batches):
        assert torch.equal(ref, got)


def test_streaming_dataloader_pinned_ring_pytree_drop_last_false_and_persistent_epochs(tmp_path: Any) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "pytree"), num_items=77)  # non-divisible -> short tail batches!

    ds_ref = StreamingDataset(data_dir, shuffle=False)
    ref_loader = StreamingDataLoader(ds_ref, batch_size=8, num_workers=4, backend="thread", drop_last=False)
    ref_epoch = list(ref_loader)

    ds_ring = StreamingDataset(data_dir, shuffle=False)
    ring_loader = StreamingDataLoader(
        ds_ring,
        batch_size=8,
        num_workers=4,
        backend="thread",
        drop_last=False,
        persistent_workers=True,
        pinned_ring_size=3,
    )

    try:
        for _epoch in range(3):
            got_epoch = list(ring_loader)
            assert len(got_epoch) == len(ref_epoch)
            for ref, got in zip(ref_epoch, got_epoch):
                assert torch.equal(ref["x"], got["x"])
                assert torch.equal(ref["label"], got["label"])
    finally:
        if ring_loader._iterator is not None:
            ring_loader._iterator._shutdown_workers()


@pytest.mark.parametrize(("num_workers", "backend"), [(0, "thread"), (2, "process")])
def test_streaming_dataloader_pinned_ring_zero_workers_and_process_backend(
    tmp_path: Any, num_workers: int, backend: str
) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / f"proc_{num_workers}_{backend}"), num_items=40)
    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(
        ds,
        batch_size=8,
        num_workers=num_workers,
        backend=backend,
        pinned_ring_size=3,
    )
    batches = list(loader)
    labels = torch.cat([b["label"] for b in batches]).tolist()
    assert sorted(labels) == list(range(40))


def test_streaming_dataloader_pinned_ring_custom_collate_fn_preserved(tmp_path: Any) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "custom_collate"), num_items=32)

    def custom_collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            "x_doubled": torch.stack([torch.as_tensor(it["x"]) * 2.0 for it in items]),
            "label_plus_one": torch.tensor([it["label"] + 1 for it in items], dtype=torch.int64),
        }

    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(
        ds,
        batch_size=8,
        num_workers=2,
        backend="thread",
        collate_fn=custom_collate,
        pinned_ring_size=3,
    )
    batches = list(loader)
    assert len(batches) == 4
    labels = torch.cat([b["label_plus_one"] for b in batches]).tolist()
    assert sorted(labels) == list(range(1, 33))
    for b in batches:
        expected_x = (b["label_plus_one"] - 1).float().view(-1, 1, 1).expand(-1, 4, 8) * 2.0
        assert torch.equal(b["x_doubled"], expected_x)


def test_streaming_dataloader_pinned_ring_early_break_and_worker_exception(tmp_path: Any) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "err_break"), num_items=64)

    # Early break across multiple epochs with persistent_workers=True must not hang or leak slots.
    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(
        ds,
        batch_size=4,
        num_workers=4,
        backend="thread",
        persistent_workers=True,
        pinned_ring_size=2,
    )
    try:
        for _ in range(3):
            seen = 0
            for _batch in loader:
                seen += 1
                if seen == 3:
                    break
            assert seen == 3
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()

    # Worker exception must propagate cleanly without deadlocking ring slots.
    def failing_transform(item: Any) -> Any:
        if item["label"] == 10:
            raise ValueError("boom-on-10")
        return item

    ds_err = StreamingDataset(data_dir, shuffle=False, transform=failing_transform)
    loader_err = StreamingDataLoader(
        ds_err,
        batch_size=4,
        num_workers=2,
        backend="thread",
        pinned_ring_size=2,
    )
    with pytest.raises(ValueError, match="boom-on-10"):
        list(loader_err)


# ---------------------------------------------------------------------------
# 3. AsyncCUDAPrefetcher & StreamingDataLoader(prefetch_device=...) tests
# ---------------------------------------------------------------------------


def test_async_cuda_prefetcher_cpu_fallback_and_checkpoint_resume_parity(tmp_path: Any) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "ckpt_parity"), num_items=64)

    # Reference full run
    ds_ref = StreamingDataset(data_dir, shuffle=False)
    ref_loader = StreamingDataLoader(ds_ref, batch_size=4, num_workers=2, backend="thread")
    ref_labels = [b["label"].tolist() for b in ref_loader]

    # Run with prefetch_device="cpu" + pinned_ring_size=3, break halfway, checkpoint, resume!
    ds1 = StreamingDataset(data_dir, shuffle=False)
    loader1 = StreamingDataLoader(
        ds1,
        batch_size=4,
        num_workers=2,
        backend="thread",
        pinned_ring_size=3,
        prefetch_device="cpu",
        device_prefetch_depth=2,
    )
    part1: list[list[int]] = []
    ckpt: dict[str, Any] = {}
    for i, batch in enumerate(loader1):
        part1.append(batch["label"].tolist())
        if i == 5:
            ckpt = loader1.state_dict()
            break

    assert ckpt["num_samples_yielded"] == 24

    ds2 = StreamingDataset(data_dir, shuffle=False)
    loader2 = StreamingDataLoader(
        ds2,
        batch_size=4,
        num_workers=2,
        backend="thread",
        pinned_ring_size=3,
        prefetch_device="cpu",
        device_prefetch_depth=2,
    )
    loader2.load_state_dict(ckpt)
    part2 = [b["label"].tolist() for b in loader2]

    assert part1 + part2 == ref_labels


def test_combined_streaming_dataset_pinned_ring_and_prefetch_cpu(tmp_path: Any) -> None:
    dir_a = _write_pytree_dataset(str(tmp_path / "comb_a"), num_items=40)
    dir_b = _write_pytree_dataset(str(tmp_path / "comb_b"), num_items=40)
    ds_a = StreamingDataset(dir_a, shuffle=False)
    ds_b = StreamingDataset(dir_b, shuffle=False)
    combined = CombinedStreamingDataset([ds_a, ds_b], weights=[0.5, 0.5], seed=42)

    loader = StreamingDataLoader(
        combined,
        batch_size=4,
        num_workers=2,
        backend="thread",
        pinned_ring_size=3,
        prefetch_device="cpu",
    )
    batches = list(loader)
    assert len(batches) > 0
    for b in batches:
        assert b["x"].shape[1:] == (4, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU H2D prefetcher tests")
def test_cuda_pinned_ring_and_async_prefetcher_aliasing_and_ckpt_parity(tmp_path: Any) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "cuda_stress"), num_items=256)

    # CPU reference
    ds_ref = StreamingDataset(data_dir, shuffle=False)
    ref_loader = StreamingDataLoader(ds_ref, batch_size=8, num_workers=4, backend="thread")
    ref_batches = list(ref_loader)

    # GPU accelerated run with small ring_size=3 < num_workers=4 under live GPU matmul compute!
    ds_gpu = StreamingDataset(data_dir, shuffle=False)
    gpu_loader = StreamingDataLoader(
        ds_gpu,
        batch_size=8,
        num_workers=4,
        backend="thread",
        pinned_ring_size=3,
        prefetch_device="cuda",
        device_prefetch_depth=2,
    )
    weight = torch.eye(8, device="cuda", dtype=torch.float32)
    got_labels: list[torch.Tensor] = []
    got_sums: list[float] = []

    for step, batch in enumerate(gpu_loader):
        assert batch["x"].is_cuda
        assert batch["label"].is_cuda
        # Exercise real GPU kernels reading batch tensors across streams (record_stream safety!)
        out = batch["x"] @ weight
        got_sums.append(float(out.sum().item()))
        got_labels.append(batch["label"].cpu())
        assert torch.equal(out.cpu(), ref_batches[step]["x"])

    assert len(got_labels) == len(ref_batches)
    for ref, got in zip(ref_batches, got_labels):
        assert torch.equal(ref["label"], got)

    # Checkpoint resume parity on CUDA (ensures prefetch_depth does NOT advance state_dict early!)
    ds1 = StreamingDataset(data_dir, shuffle=False)
    l1 = StreamingDataLoader(
        ds1,
        batch_size=8,
        num_workers=4,
        backend="thread",
        pinned_ring_size=3,
        prefetch_device="cuda",
        device_prefetch_depth=3,
    )
    p1: list[torch.Tensor] = []
    ckpt: dict[str, Any] = {}
    for step, batch in enumerate(l1):
        p1.append(batch["label"].cpu())
        if step == 9:
            ckpt = l1.state_dict()
            break
    assert ckpt["num_samples_yielded"] == 80

    ds2 = StreamingDataset(data_dir, shuffle=False)
    l2 = StreamingDataLoader(
        ds2,
        batch_size=8,
        num_workers=4,
        backend="thread",
        pinned_ring_size=3,
        prefetch_device="cuda",
        device_prefetch_depth=3,
    )
    l2.load_state_dict(ckpt)
    p2 = [b["label"].cpu() for b in l2]
    assert len(p1) + len(p2) == len(ref_batches)
    for ref, got in zip(ref_batches, p1 + p2):
        assert torch.equal(ref["label"], got)

    # Standalone AsyncCUDAPrefetcher test + early break + exception propagation
    def _gen_err() -> Any:
        for i in range(10):
            if i == 4:
                raise RuntimeError("cuda-prefetch-boom")
            yield torch.full((4, 8), float(i), pin_memory=True)

    with pytest.raises(RuntimeError, match="cuda-prefetch-boom"):
        list(AsyncCUDAPrefetcher(_gen_err(), device="cuda", prefetch_depth=2))

    # Standalone PinnedBatchRing actually pins on CUDA
    spec = infer_spec_from_batch({"x": torch.zeros((4, 8))}, batch_size=4)
    assert spec is not None
    ring = PinnedBatchRing(2, spec=spec, pin_memory=True)
    s_idx, slot = ring.acquire_for_write()
    assert slot["x"].is_pinned()
    ring.release(s_idx, None)
