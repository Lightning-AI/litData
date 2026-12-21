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

import concurrent.futures
import copy
import gc
import io
import json
import pickle
import queue
import struct
import threading
import warnings
from collections import OrderedDict, UserDict
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

import litdata.streaming.pinned_ring as pinned_ring_mod
from litdata.constants import _PYARROW_AVAILABLE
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
from litdata.streaming.dataloader import _normalize_item_to_template
from litdata.streaming.decoders import _jpeg_exif_orientation
from litdata.streaming.item_loader import _ARROW_FOOTER_MAGIC, PyTreeLoader, append_arrow_row_footer
from litdata.streaming.pinned_ring import (
    _has_external_tensor_ref,
    copy_batch_into_slot,
    copy_items_into_slot,
    infer_spec_from_batch,
    infer_spec_from_item,
    slice_slot,
)
from litdata.streaming.serializers import (
    JsonLeaf,
    NumpySerializer,
    StringSerializer,
    TensorSerializer,
    _get_serializers,
)
from litdata.streaming.writer import BinaryWriter
from litdata.utilities._pytree import tree_map, treespec_loads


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


# ---------------------------------------------------------------------------
# 4. Regression tests: helpers
# ---------------------------------------------------------------------------


class _ZeroDimAwareNumpySerializer(NumpySerializer):
    """Write-time helper so 0-D and 2-D+ ndarrays both serialize under the stock ``numpy`` tag."""

    def can_serialize(self, item: Any) -> bool:
        return isinstance(item, np.ndarray) and item.ndim != 1


class _PrefixStrSerializer(StringSerializer):
    """Custom string serializer for Arrow IPC & dual-format regression tests."""

    def __init__(self, prefix: str = "CUSTOM:") -> None:
        super().__init__()
        self.prefix = prefix

    def deserialize(self, data: bytes) -> str:
        return f"{self.prefix}{data.decode('utf-8')}"


class _SamplePair(NamedTuple):
    a: torch.Tensor
    b: torch.Tensor


@dataclass
class _DataclassBatch:
    x: torch.Tensor
    meta: str
    derived: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.derived = self.x + 1


class _FailingSyncEvent:
    def synchronize(self) -> None:
        raise RuntimeError("event-sync-boom")


def _psnr_u8(ref: np.ndarray, got: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float32) - got.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-6 else 10.0 * float(np.log10((255.0**2) / mse))


def _strip_jpeg_app14(raw: bytes) -> bytes:
    """Remove APP14 (0xFF 0xEE) marker segments before SOS from a JPEG byte stream."""
    out = bytearray(raw[:2])
    pos = 2
    n = len(raw)
    while pos < n:
        assert raw[pos] == 0xFF
        mstart = pos
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        marker = raw[pos]
        pos += 1
        if marker in (0xDA, 0xD9):
            out.extend(raw[mstart:])
            break
        seg_len = (raw[pos] << 8) | raw[pos + 1]
        seg_end = pos + seg_len
        if marker != 0xEE:
            out.extend(raw[mstart:seg_end])
        pos = seg_end
    return bytes(out)


def _patch_jpeg_sof0_dimensions(raw: bytes, width: int, height: int) -> bytes:
    """Patch height/width fields in the SOF0 (0xFF 0xC0) marker of a baseline JPEG."""
    buf = bytearray(raw)
    pos = 2
    n = len(buf)
    while pos < n:
        assert buf[pos] == 0xFF
        while pos < n and buf[pos] == 0xFF:
            pos += 1
        marker = buf[pos]
        pos += 1
        if marker in (0xDA, 0xD9):
            break
        seg_len = (buf[pos] << 8) | buf[pos + 1]
        if marker == 0xC0:
            buf[pos + 3 : pos + 7] = struct.pack(">HH", height, width)
            return bytes(buf)
        pos += seg_len
    raise AssertionError("SOF0 marker not found in JPEG")


def _write_offset_pytree_dataset(root: str, *, num_items: int = 24, label_offset: int = 0) -> str:
    writer = BinaryWriter(root, chunk_size=8)
    for i in range(num_items):
        writer[i] = {
            "x": np.full((2, 4), float(i + label_offset), dtype=np.float32),
            "label": i + label_offset,
        }
    writer.done()
    writer.merge()
    return root


# ---------------------------------------------------------------------------
# 5. PinnedBatchRing zero-alias reuse, PyTorch 2.4 fail-closed & strict safety
# ---------------------------------------------------------------------------


def test_pinned_batch_ring_zero_alias_reuse_unit_and_cpu_dataloader(tmp_path: Any) -> None:
    # Unit: dropping every yielded view before the next write must incur ZERO alias replacements
    # across dict / tuple / list / tensor containers (covers Python 3.14 closure-cell fix).
    sample_batch = {
        "tokens": torch.arange(32, dtype=torch.int32).reshape(4, 8),
        "pair": (torch.ones((4, 2), dtype=torch.float32), [torch.zeros((4,), dtype=torch.int64)]),
    }
    spec = infer_spec_from_batch(sample_batch, batch_size=4)
    assert spec is not None

    has_storage_use_count = pinned_ring_mod._HAS_STORAGE_USE_COUNT

    ring = PinnedBatchRing(ring_size=2, spec=spec, pin_memory=True)
    for _ in range(8):
        s_idx, slot = ring.acquire_for_write(check_aliases=True)
        view, ok = copy_batch_into_slot(slot, sample_batch)
        assert ok
        assert view["tokens"].shape == (4, 8)
        del view, slot
        ring.release(s_idx, None)
    if has_storage_use_count:
        assert ring.alias_replacements == 0
    else:
        # PyTorch < 2.5 without `_storage_Use_Count` intentionally fails closed on CPU alias checks.
        assert ring.alias_replacements == 8

    # End-to-end CPU StreamingDataLoader: 1-step delayed release ensures zero alias replacements
    # even when the caller uses a plain `for _batch in loader: pass` loop over multiple ring wraps.
    data_dir = _write_pytree_dataset(str(tmp_path / "zero_alias_dl"), num_items=64)

    ds_thread = StreamingDataset(data_dir, shuffle=False)
    thread_loader = StreamingDataLoader(
        ds_thread,
        batch_size=4,
        num_workers=2,
        backend="thread",
        persistent_workers=True,
        pinned_ring_size=4,
    )
    try:
        for _batch in thread_loader:
            pass
        assert thread_loader._iterator is not None
        assert thread_loader._iterator._ring is not None
        if has_storage_use_count:
            assert thread_loader._iterator._ring.alias_replacements == 0
        else:
            assert thread_loader._iterator._ring.alias_replacements > 0
    finally:
        if thread_loader._iterator is not None:
            thread_loader._iterator._shutdown_workers()

    ds_zero = StreamingDataset(data_dir, shuffle=False)
    zero_loader = StreamingDataLoader(
        ds_zero,
        batch_size=4,
        num_workers=0,
        backend="thread",
        pinned_ring_size=4,
    )
    for _batch in zero_loader:
        pass
    assert zero_loader._consumer_ring is not None
    if has_storage_use_count:
        assert zero_loader._consumer_ring.alias_replacements == 0
    else:
        assert zero_loader._consumer_ring.alias_replacements > 0

    ds_pref = StreamingDataset(data_dir, shuffle=False)
    pref_loader = StreamingDataLoader(
        ds_pref,
        batch_size=4,
        num_workers=2,
        backend="thread",
        persistent_workers=True,
        pinned_ring_size=4,
        prefetch_device="cpu",
    )
    try:
        for _batch in pref_loader:
            pass
        assert pref_loader._iterator is not None
        assert pref_loader._iterator._ring is not None
        if has_storage_use_count:
            assert pref_loader._iterator._ring.alias_replacements == 0
        else:
            assert pref_loader._iterator._ring.alias_replacements > 0
    finally:
        if pref_loader._iterator is not None:
            pref_loader._iterator._shutdown_workers()


def test_pinned_batch_ring_isolated_view_aliases_and_pytorch24_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_batch = {
        "tokens": torch.arange(32, dtype=torch.int32).reshape(4, 8),
        "meta": (torch.arange(8, dtype=torch.float32).reshape(4, 2),),
    }
    expected_tokens = sample_batch["tokens"].clone()
    spec = infer_spec_from_batch(sample_batch, batch_size=4)
    assert spec is not None

    # 1. Each view alias tested in isolation AFTER dropping the parent container.
    for kind in ("slice", "numpy", "slice_slot"):
        ring = PinnedBatchRing(ring_size=2, spec=spec, pin_memory=True)
        s0, slot0 = ring.acquire_for_write(check_aliases=True)
        view0, ok = copy_batch_into_slot(slot0, sample_batch)
        assert ok

        if kind == "slice":
            retained: Any = view0["tokens"][:2]
        elif kind == "numpy":
            retained = view0["tokens"].numpy()
        else:
            retained = slice_slot(slot0, 2, 4)

        del view0, slot0
        ring.release(s0, None)

        s1, _ = ring.acquire_for_write(check_aliases=True)
        ring.release(s1, None)

        s0_again, slot0_new = ring.acquire_for_write(check_aliases=True)
        assert s0_again == s0
        if pinned_ring_mod._HAS_STORAGE_USE_COUNT:
            assert ring.alias_replacements == 1
        else:
            # PyTorch < 2.5 without `_storage_Use_Count` fails closed on every acquire_for_write(check_aliases=True).
            assert ring.alias_replacements == 3
        slot0_new["tokens"].fill_(999)
        ring.release(s0_again, None)

        if kind == "slice":
            assert torch.equal(retained, expected_tokens[:2])
        elif kind == "numpy":
            assert np.array_equal(retained, expected_tokens.numpy())
        else:
            assert torch.equal(retained["tokens"], expected_tokens[:2])

    # 2. Simulate PyTorch 2.4.0 without `_storage_Use_Count`: ring MUST fail closed and never overwrite views.
    monkeypatch.setattr(pinned_ring_mod, "_HAS_STORAGE_USE_COUNT", False)
    ring_24 = PinnedBatchRing(ring_size=2, spec=spec, pin_memory=True)
    assert _has_external_tensor_ref(ring_24.slots[0]) is True

    s0, slot0 = ring_24.acquire_for_write(check_aliases=True)
    view0, ok = copy_batch_into_slot(slot0, sample_batch)
    assert ok
    orig_ptr = slot0["tokens"].data_ptr()
    kept_slice = view0["tokens"][:2]
    kept_tail = slice_slot(slot0, 2, 4)
    del view0, slot0
    ring_24.release(s0, None)

    s1, _ = ring_24.acquire_for_write(check_aliases=True)
    ring_24.release(s1, None)

    s0_again, slot0_new = ring_24.acquire_for_write(check_aliases=True)
    assert s0_again == s0
    assert slot0_new["tokens"].data_ptr() != orig_ptr
    assert ring_24.alias_replacements >= 1
    slot0_new["tokens"].fill_(777)
    ring_24.release(s0_again, None)

    assert torch.equal(kept_slice, expected_tokens[:2])
    assert torch.equal(kept_tail["tokens"], expected_tokens[:2])


def test_pinned_batch_ring_strict_type_dtype_layout_container_safety() -> None:
    slot_f32 = torch.empty((4, 2), dtype=torch.float32)

    # requires_grad=True rejected everywhere
    grad_batch = torch.randn((4, 2), requires_grad=True)
    grad_item = torch.randn((2,), requires_grad=True)
    assert infer_spec_from_batch(grad_batch, 4) is None
    assert infer_spec_from_item(grad_item, 4) is None
    assert copy_batch_into_slot(slot_f32, grad_batch) == (None, False)
    assert copy_items_into_slot(slot_f32, [grad_item, grad_item]) == (None, False)

    # Sparse COO tensor rejected everywhere
    sp_batch = torch.sparse_coo_tensor([[0, 1], [1, 0]], [1.0, 2.0], (4, 2)).coalesce()
    sp_item = torch.sparse_coo_tensor([[0]], [1.0], (2,)).coalesce()
    assert infer_spec_from_batch(sp_batch, 4) is None
    assert infer_spec_from_item(sp_item, 4) is None
    assert copy_batch_into_slot(slot_f32, sp_batch) == (None, False)
    assert copy_items_into_slot(slot_f32, [sp_item, sp_item]) == (None, False)

    # Negative-stride NumPy array rejected safely
    neg_arr = np.arange(8, dtype=np.float32)[::-1]
    assert infer_spec_from_item(neg_arr, 4) is None
    assert copy_items_into_slot(torch.empty((4, 8), dtype=torch.float32), [neg_arr, neg_arr]) == (None, False)

    # NumPy scalar dtypes: exact inference & strict dtype matching
    assert infer_spec_from_item(np.bool_(True), 4) == ((4,), torch.bool)
    assert infer_spec_from_item(np.float32(1.5), 4) == ((4,), torch.float32)
    assert infer_spec_from_item(np.int32(7), 4) == ((4,), torch.int32)

    slot_bool = torch.empty((4,), dtype=torch.bool)
    slot_f32_1d = torch.empty((4,), dtype=torch.float32)
    slot_i32_1d = torch.empty((4,), dtype=torch.int32)
    slot_i64_1d = torch.empty((4,), dtype=torch.int64)

    v_b, ok_b = copy_items_into_slot(slot_bool, [np.bool_(True), np.bool_(False)])
    assert ok_b
    assert torch.equal(v_b, torch.tensor([True, False], dtype=torch.bool))
    v_f, ok_f = copy_items_into_slot(slot_f32_1d, [np.float32(1.25), np.float32(2.5)])
    assert ok_f
    assert torch.equal(v_f, torch.tensor([1.25, 2.5], dtype=torch.float32))
    v_i, ok_i = copy_items_into_slot(slot_i32_1d, [np.int32(10), np.int32(-3)])
    assert ok_i
    assert torch.equal(v_i, torch.tensor([10, -3], dtype=torch.int32))

    # Mismatched scalar dtypes and float -> int64 non-truncation
    assert copy_items_into_slot(slot_i64_1d, [np.int32(1), np.int32(2)]) == (None, False)
    assert copy_items_into_slot(slot_i64_1d, [1.5, 2.5, 3.5, 4.5]) == (None, False)
    assert copy_items_into_slot(slot_i64_1d, [1, 2.5, 3, 4]) == (None, False)
    assert copy_items_into_slot(slot_i64_1d, [True, False]) == (None, False)

    # OrderedDict rejected (exact `type is dict` required)
    od_batch = OrderedDict([("a", torch.zeros((4, 2)))])
    od_item = OrderedDict([("a", torch.zeros((2,)))])
    assert infer_spec_from_batch(od_batch, 4) is None
    assert infer_spec_from_item(od_item, 4) is None
    assert copy_batch_into_slot({"a": slot_f32}, od_batch) == (None, False)
    assert copy_items_into_slot({"a": slot_f32}, [od_item, od_item]) == (None, False)

    # list vs tuple (and NamedTuple vs plain tuple) rejected
    tuple_slot = (torch.empty((4, 2), dtype=torch.float32),)
    list_slot = [torch.empty((4, 2), dtype=torch.float32)]
    assert copy_batch_into_slot(tuple_slot, [torch.zeros((4, 2))]) == (None, False)
    assert copy_batch_into_slot(list_slot, (torch.zeros((4, 2)),)) == (None, False)
    assert copy_items_into_slot(tuple_slot, [[torch.zeros((2,))]]) == (None, False)
    assert copy_items_into_slot(list_slot, [(torch.zeros((2,)),)]) == (None, False)

    nt_batch = _SamplePair(torch.zeros((4, 2)), torch.ones((4, 2)))
    nt_spec = infer_spec_from_batch(nt_batch, 4)
    assert isinstance(nt_spec, _SamplePair)
    nt_slot = _SamplePair(torch.empty((4, 2)), torch.empty((4, 2)))
    assert copy_batch_into_slot(nt_slot, (torch.zeros((4, 2)), torch.ones((4, 2)))) == (None, False)
    nt_view, nt_ok = copy_batch_into_slot(nt_slot, nt_batch)
    assert nt_ok
    assert isinstance(nt_view, _SamplePair)

    # dim 0 > batch_size and 0-D batch rejected
    assert infer_spec_from_batch(torch.zeros((5, 2)), batch_size=4) is None
    assert infer_spec_from_batch(torch.tensor(1.0), batch_size=4) is None
    assert copy_batch_into_slot(slot_f32, torch.zeros((5, 2))) == (None, False)


def test_pinned_batch_ring_acquire_exception_recovery_and_reset_for_new_epoch() -> None:
    spec = infer_spec_from_batch(torch.zeros((4, 2), dtype=torch.int32), batch_size=4)
    assert spec is not None

    # Exception inside acquire_for_write (event.synchronize failure) must return slot cleanly to `_free`.
    ring_err = PinnedBatchRing(ring_size=1, spec=spec, pin_memory=False)
    s0, _ = ring_err.acquire_for_write()
    ring_err.release(s0, _FailingSyncEvent())

    with pytest.raises(RuntimeError, match="event-sync-boom"):
        ring_err.acquire_for_write(timeout=0.5)

    s0_rec, slot_rec = ring_err.acquire_for_write(timeout=0.5)
    assert s0_rec == s0
    slot_rec.fill_(42)
    ring_err.release(s0_rec, None)

    # reset_for_new_epoch() with an abandoned in-use slot + stale release callback.
    ring = PinnedBatchRing(ring_size=2, spec=spec, pin_memory=False)
    abandoned_idx, abandoned_slot = ring.acquire_for_write()
    abandoned_slot.fill_(111)
    abandoned_ptr = abandoned_slot.data_ptr()
    on_released_calls: list[int] = []
    stale_cb = ring.make_release_callback(abandoned_idx, on_released=lambda: on_released_calls.append(1))

    # Do NOT release `abandoned_idx`; start a new epoch.
    ring.reset_for_new_epoch()

    # Both slots must be acquirable, and the abandoned slot must have freshly allocated storage.
    a_idx, a_slot = ring.acquire_for_write(timeout=0.5)
    b_idx, b_slot = ring.acquire_for_write(timeout=0.5)
    assert {a_idx, b_idx} == {0, 1}
    new_for_abandoned = a_slot if a_idx == abandoned_idx else b_slot
    assert new_for_abandoned.data_ptr() != abandoned_ptr

    new_for_abandoned.fill_(999)
    assert torch.all(abandoned_slot == 111)

    # Firing the stale callback from generation 0 must NOT release the in-use slot in generation 1.
    stale_cb(None)
    assert len(on_released_calls) == 1
    with pytest.raises(queue.Empty):
        ring.acquire_for_write(timeout=0.05)

    ring.release(a_idx, None)
    ring.release(b_idx, None)


# ---------------------------------------------------------------------------
# 6. Multi-chunk PyTreeLoader.load_item_into & pre-validation tests
# ---------------------------------------------------------------------------


def test_pytree_loader_multichunk_load_item_into_all_serializers_zero_warnings(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "all_serializers_multichunk"
    data_dir.mkdir()

    writer = BinaryWriter(str(data_dir), chunk_size=8, serializers={"numpy": _ZeroDimAwareNumpySerializer()})
    num_items = 32  # 4 chunks (>= 3)
    for i in range(num_items):
        writer[i] = {
            "t1d": torch.arange(i, i + 4, dtype=torch.int32),  # NoHeaderTensorSerializer (1D)
            "t2d": torch.full((2, 3), float(i), dtype=torch.float32),  # TensorSerializer (2D)
            "t0d": torch.tensor(float(i) * 0.25, dtype=torch.float32),  # TensorSerializer (0D)
            "n1d": np.arange(i, i + 3, dtype=np.int64),  # NoHeaderNumpySerializer (1D)
            "n0d": np.array(float(i) * 0.5, dtype=np.float32),  # NumpySerializer (0D)
            "n2d": np.full((2, 4), i % 127, dtype=np.int16),  # NumpySerializer (2D)
            "ival": int(i),  # IntegerSerializer
            "fval": float(i) + 0.125,  # FloatSerializer
            "bval": bool(i % 2 == 0),  # BooleanSerializer
        }
    writer.done()
    writer.merge()

    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    chunks = index["chunks"]
    assert len(chunks) == 4
    cfg = dict(index["config"])
    data_format = cfg["data_format"]
    assert any(f.startswith("no_header_tensor:") for f in data_format)
    assert "tensor" in data_format
    assert any(f.startswith("no_header_numpy:") for f in data_format)
    assert "numpy" in data_format
    assert {"int", "float", "bool"}.issubset(set(data_format))

    # Part A: direct PyTreeLoader.load_item_into across all 4 chunks with posix_fast=False and ZERO UserWarnings.
    cfg_parsed = dict(cfg)
    cfg_parsed["data_spec"] = treespec_loads(cfg_parsed["data_spec"])
    pt_loader = PyTreeLoader()
    pt_loader.setup(cfg_parsed, chunks, _get_serializers(None))
    pt_loader.set_mmap_allowed_chunks(set(range(len(chunks))))
    assert pt_loader._posix_fast is False

    slot = {
        "t1d": torch.empty((8, 4), dtype=torch.int32),
        "t2d": torch.empty((8, 2, 3), dtype=torch.float32),
        "t0d": torch.empty((8,), dtype=torch.float32),
        "n1d": torch.empty((8, 3), dtype=torch.int64),
        "n0d": torch.empty((8,), dtype=torch.float32),
        "n2d": torch.empty((8, 2, 4), dtype=torch.int16),
        "ival": torch.empty((8,), dtype=torch.int64),
        "fval": torch.empty((8,), dtype=torch.float64),
        "bval": torch.empty((8,), dtype=torch.bool),
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for c_idx, ch in enumerate(chunks):
                begin = c_idx * 8
                ch_path = str(data_dir / ch["filename"])
                for local_i in range(8):
                    g_idx = begin + local_i
                    ok = pt_loader.load_item_into(slot, local_i, g_idx, c_idx, ch_path, begin, ch["chunk_bytes"])
                    assert ok
                for local_i in range(8):
                    g_idx = begin + local_i
                    assert torch.equal(slot["t1d"][local_i], torch.arange(g_idx, g_idx + 4, dtype=torch.int32))
                    assert torch.equal(slot["t2d"][local_i], torch.full((2, 3), float(g_idx), dtype=torch.float32))
                    assert slot["t0d"][local_i].item() == pytest.approx(float(g_idx) * 0.25)
                    assert torch.equal(slot["n1d"][local_i], torch.arange(g_idx, g_idx + 3, dtype=torch.int64))
                    assert slot["n0d"][local_i].item() == pytest.approx(float(g_idx) * 0.5)
                    assert torch.equal(slot["n2d"][local_i], torch.full((2, 4), g_idx % 127, dtype=torch.int16))
                    assert slot["ival"][local_i].item() == g_idx
                    assert slot["fval"][local_i].item() == pytest.approx(float(g_idx) + 0.125)
                    assert bool(slot["bval"][local_i].item()) is (g_idx % 2 == 0)
    finally:
        pt_loader._close_open_chunk()

    # Part B: end-to-end StreamingDataLoader(backend="thread", pinned_ring_size=2) with posix_fast=False.
    monkeypatch.setenv("LITDATA_POSIX_FAST", "0")
    ds_ref = StreamingDataset(str(data_dir), shuffle=False)
    assert ds_ref.posix_fast is None
    ref_batches = list(StreamingDataLoader(ds_ref, batch_size=4, num_workers=2, backend="thread", pinned_ring_size=0))

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ds_ring = StreamingDataset(str(data_dir), shuffle=False)
        assert ds_ring.posix_fast is None
        ring_batches = list(
            StreamingDataLoader(ds_ring, batch_size=4, num_workers=2, backend="thread", pinned_ring_size=2)
        )

    assert len(ring_batches) == len(ref_batches) == 8
    for ref, got in zip(ref_batches, ring_batches):
        for key in ("t1d", "t2d", "t0d", "n1d", "n0d", "n2d", "ival", "fval", "bval"):
            assert got[key].dtype == ref[key].dtype
            assert torch.equal(got[key], ref[key])


def test_pytree_loader_load_item_into_prevalidation_no_partial_mutation(tmp_path: Any) -> None:
    raw_jpeg = _encode_jpeg(_make_gradient_image(96, 96, seed=3), quality=90)

    # 1. Binary chunk with later mismatched leaf (dtype mismatch on label, shape mismatch on t1d).
    dir_bin = tmp_path / "preval_bin"
    dir_bin.mkdir()
    w_bin = BinaryWriter(str(dir_bin), chunk_size=4)
    for i in range(4):
        w_bin[i] = {"image": raw_jpeg, "t1d": torch.arange(i, i + 4, dtype=torch.int32), "label": i}
    w_bin.done()
    w_bin.merge()

    idx_bin = json.loads((dir_bin / "index.json").read_text(encoding="utf-8"))
    cfg_bin = dict(idx_bin["config"])
    cfg_bin["data_spec"] = treespec_loads(cfg_bin["data_spec"])
    ch_bin = idx_bin["chunks"][0]
    ch_bin_path = str(dir_bin / ch_bin["filename"])

    dec_bin = FusedJPEGDecoder(output_size=(32, 32), mode="rrc", layout="CHW", seed=42)
    loader_bin = PyTreeLoader()
    loader_bin.setup(cfg_bin, idx_bin["chunks"], _get_serializers({"bytes": dec_bin}))
    loader_bin.set_mmap_allowed_chunks({0})
    try:
        dec_cloned = loader_bin._serializers_list[0]
        assert isinstance(dec_cloned, FusedJPEGDecoder)
        assert dec_cloned._counter == 0

        # Mismatched label dtype (float32 instead of int64)
        bad_dtype_slot = {
            "image": torch.full((2, 3, 32, 32), 77, dtype=torch.uint8),
            "t1d": torch.full((2, 4), 88, dtype=torch.int32),
            "label": torch.full((2,), 99.0, dtype=torch.float32),
        }
        assert loader_bin.load_item_into(bad_dtype_slot, 0, 0, 0, ch_bin_path, 0, ch_bin["chunk_bytes"]) is False
        assert torch.all(bad_dtype_slot["image"] == 77)
        assert torch.all(bad_dtype_slot["t1d"] == 88)
        assert torch.all(bad_dtype_slot["label"] == 99.0)
        assert dec_cloned._counter == 0
        assert dec_bin._counter == 0

        # Mismatched t1d shape (5 instead of 4)
        bad_shape_slot = {
            "image": torch.full((2, 3, 32, 32), 44, dtype=torch.uint8),
            "t1d": torch.full((2, 5), 55, dtype=torch.int32),
            "label": torch.full((2,), 66, dtype=torch.int64),
        }
        assert loader_bin.load_item_into(bad_shape_slot, 0, 0, 0, ch_bin_path, 0, ch_bin["chunk_bytes"]) is False
        assert torch.all(bad_shape_slot["image"] == 44)
        assert torch.all(bad_shape_slot["t1d"] == 55)
        assert torch.all(bad_shape_slot["label"] == 66)
        assert dec_cloned._counter == 0
    finally:
        loader_bin._close_open_chunk()

    # 2. Binary chunk with later unsupported leaf (StringSerializer).
    dir_unsup = tmp_path / "preval_unsup"
    dir_unsup.mkdir()
    w_unsup = BinaryWriter(str(dir_unsup), chunk_size=4)
    for i in range(4):
        w_unsup[i] = {"image": raw_jpeg, "t1d": torch.arange(4, dtype=torch.int32), "tag": f"row-{i}"}
    w_unsup.done()
    w_unsup.merge()

    idx_u = json.loads((dir_unsup / "index.json").read_text(encoding="utf-8"))
    cfg_u = dict(idx_u["config"])
    cfg_u["data_spec"] = treespec_loads(cfg_u["data_spec"])
    ch_u = idx_u["chunks"][0]
    ch_u_path = str(dir_unsup / ch_u["filename"])

    dec_u = FusedJPEGDecoder(output_size=(32, 32), mode="rrc", layout="CHW", seed=42)
    loader_u = PyTreeLoader()
    loader_u.setup(cfg_u, idx_u["chunks"], _get_serializers({"bytes": dec_u}))
    loader_u.set_mmap_allowed_chunks({0})
    try:
        dec_u_cloned = loader_u._serializers_list[0]
        assert isinstance(dec_u_cloned, FusedJPEGDecoder)
        unsup_slot = {
            "image": torch.full((2, 3, 32, 32), 33, dtype=torch.uint8),
            "t1d": torch.full((2, 4), 22, dtype=torch.int32),
            "tag": torch.full((2,), 11, dtype=torch.int64),
        }
        assert loader_u.load_item_into(unsup_slot, 0, 0, 0, ch_u_path, 0, ch_u["chunk_bytes"]) is False
        assert torch.all(unsup_slot["image"] == 33)
        assert torch.all(unsup_slot["t1d"] == 22)
        assert torch.all(unsup_slot["tag"] == 11)
        assert dec_u_cloned._counter == 0
    finally:
        loader_u._close_open_chunk()

    # 3. Arrow-only chunk (_load_arrow_item_into) pre-validation leaves slot & decoder counter untouched.
    if _PYARROW_AVAILABLE:
        dir_arw = tmp_path / "preval_arrow"
        dir_arw.mkdir()
        w_arw = BinaryWriter(str(dir_arw), chunk_size=4)
        for i in range(4):
            w_arw[i] = {"image": raw_jpeg, "label": i}
        w_arw.done()
        w_arw.merge()

        idx_a = json.loads((dir_arw / "index.json").read_text(encoding="utf-8"))
        cfg_a = dict(idx_a["config"])
        cfg_a["data_spec"] = treespec_loads(cfg_a["data_spec"])
        ch_a = idx_a["chunks"][0]
        ch_a_path = dir_arw / ch_a["filename"]
        raw_chunk = ch_a_path.read_bytes()
        assert raw_chunk[-8:] == _ARROW_FOOTER_MAGIC
        n_items = struct.unpack_from("<I", raw_chunk, 0)[0]
        offsets = struct.unpack_from(f"<{n_items + 1}I", raw_chunk, 4)
        assert offsets[0] == offsets[-1]

        dec_a = FusedJPEGDecoder(output_size=(32, 32), mode="rrc", layout="CHW", seed=42)
        loader_a = PyTreeLoader()
        loader_a.setup(cfg_a, idx_a["chunks"], _get_serializers({"bytes": dec_a}))
        loader_a.set_mmap_allowed_chunks({0})
        try:
            dec_a_cloned = loader_a._serializers_list[0]
            assert isinstance(dec_a_cloned, FusedJPEGDecoder)
            bad_arw_slot = {
                "image": torch.full((2, 3, 32, 32), 61, dtype=torch.uint8),
                "label": torch.full((2,), 62.0, dtype=torch.float32),
            }
            assert loader_a.load_item_into(bad_arw_slot, 0, 0, 0, str(ch_a_path), 0, ch_a["chunk_bytes"]) is False
            assert torch.all(bad_arw_slot["image"] == 61)
            assert torch.all(bad_arw_slot["label"] == 62.0)
            assert dec_a_cloned._counter == 0

            good_arw_slot = {
                "image": torch.empty((2, 3, 32, 32), dtype=torch.uint8),
                "label": torch.empty((2,), dtype=torch.int64),
            }
            assert loader_a.load_item_into(good_arw_slot, 0, 0, 0, str(ch_a_path), 0, ch_a["chunk_bytes"]) is True
            assert dec_a_cloned._counter == 1
            assert good_arw_slot["label"][0].item() == 0
        finally:
            loader_a._close_open_chunk()


# ---------------------------------------------------------------------------
# 7. Arrow IPC (LDARW01) + FusedJPEGDecoder & custom serializers tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _PYARROW_AVAILABLE, reason="Requires pyarrow")
@pytest.mark.parametrize("chunk_format", ["arrow_only", "dual_format"])
@pytest.mark.parametrize("use_mmap", [True, False])
def test_arrow_ipc_custom_serializers_and_jsonleaf_mmap_and_fd(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    chunk_format: str,
    use_mmap: bool,
) -> None:
    import litdata.streaming.writer as writer_mod

    data_dir = tmp_path / f"arrow_{chunk_format}_{use_mmap}"
    data_dir.mkdir()

    num_items = 9
    raw_jpegs = [_encode_jpeg(_make_gradient_image(80, 64, seed=i), quality=92) for i in range(num_items)]
    expected_tags: list[list[str]] = [
        [] if i % 3 == 0 else ([f"solo-{i}"] if i % 3 == 1 else ["a", f"b-{i}"]) for i in range(num_items)
    ]
    samples = [
        {
            "image": raw_jpegs[i],
            "text": f"row-{i}",
            "tags": JsonLeaf(expected_tags[i]),
            "meta": JsonLeaf({"id": i, "vals": [i, i + 1]}),
        }
        for i in range(num_items)
    ]

    if chunk_format == "dual_format":
        # Build genuine binary pytree rows first, then attach the LDARW01 Arrow IPC footer.
        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "is_arrow_footer_type", lambda _schema: False)
            w = BinaryWriter(str(data_dir), chunk_size=num_items)
            for i, s in enumerate(samples):
                w[i] = s
            w.done()
            w.merge()
        idx_path = data_dir / "index.json"
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        chunk_path = data_dir / idx_data["chunks"][0]["filename"]
        dual_bytes = append_arrow_row_footer(chunk_path.read_bytes(), samples)
        chunk_path.write_bytes(dual_bytes)
        idx_data["chunks"][0]["chunk_bytes"] = len(dual_bytes)
        idx_path.write_text(json.dumps(idx_data), encoding="utf-8")
    else:
        w = BinaryWriter(str(data_dir), chunk_size=num_items)
        for i, s in enumerate(samples):
            w[i] = s
        w.done()
        w.merge()

    idx_data = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    chunk_meta = idx_data["chunks"][0]
    chunk_path = data_dir / chunk_meta["filename"]
    raw_chunk = chunk_path.read_bytes()
    assert raw_chunk[-8:] == _ARROW_FOOTER_MAGIC
    n_rows = struct.unpack_from("<I", raw_chunk, 0)[0]
    offsets = struct.unpack_from(f"<{n_rows + 1}I", raw_chunk, 4)
    if chunk_format == "arrow_only":
        assert offsets[0] == offsets[-1]
    else:
        assert offsets[0] < offsets[-1]

    dec = FusedJPEGDecoder(output_size=(32, 32), mode="center", layout="CHW")
    str_ser = _PrefixStrSerializer("CUSTOM:")
    custom_sers = {"bytes": dec, "str": str_ser}

    # Direct PyTreeLoader check exercising mmap (`_try_arrow_footer_rows`) vs non-mmap (`_try_arrow_footer_fd`).
    cfg = dict(idx_data["config"])
    cfg["data_spec"] = treespec_loads(cfg["data_spec"])
    pt_loader = PyTreeLoader()
    pt_loader.setup(cfg, idx_data["chunks"], _get_serializers(custom_sers))
    if use_mmap:
        pt_loader.set_mmap_allowed_chunks({0})
    else:
        pt_loader.set_mmap_allowed_chunks(set())

    try:
        for i in range(num_items):
            got = pt_loader.load_item_from_chunk(i, 0, str(chunk_path), 0, chunk_meta["chunk_bytes"])
            assert isinstance(got["image"], torch.Tensor)
            assert got["image"].shape == (3, 32, 32)
            assert got["image"].dtype == torch.uint8
            assert torch.equal(got["image"], dec(raw_jpegs[i]))
            assert got["text"] == f"CUSTOM:row-{i}"
            assert type(got["tags"]) is list
            assert got["tags"] == expected_tags[i]
            assert type(got["meta"]) is dict
            assert got["meta"] == {"id": i, "vals": [i, i + 1]}

        if chunk_format == "arrow_only":
            assert pt_loader._arrow_reader is not None
        else:
            assert 0 in pt_loader._no_arrow_chunks
    finally:
        pt_loader._close_open_chunk()

    # StreamingDataset end-to-end check with the same custom serializers.
    if not use_mmap:
        monkeypatch.setenv("LITDATA_POSIX_FAST", "0")
    ds = StreamingDataset(str(data_dir), shuffle=False, serializers=custom_sers)
    for i in range(num_items):
        got = ds[i]
        assert torch.equal(got["image"], dec(raw_jpegs[i]))
        assert got["text"] == f"CUSTOM:row-{i}"
        assert type(got["tags"]) is list
        assert got["tags"] == expected_tags[i]
        assert type(got["meta"]) is dict
        assert got["meta"] == {"id": i, "vals": [i, i + 1]}


# ---------------------------------------------------------------------------
# 8. Mid-batch dynamic-shape/dtype fallback (`n_written <= -2`) & zero double-decode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drop_last", [False, True])
def test_mid_batch_dynamic_shape_and_dtype_fallback_zero_double_decode(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, drop_last: bool
) -> None:
    # Part A: mid-batch dtype transition in StreamingDataLoader(backend="thread", pinned_ring_size=2)
    # hits `_next_batch_into` -> `n_written <= -2`, normalizes `int` labels, handles drop_last,
    # and never double-decodes the spillover item.
    # With batch_size=4, 11 items yields [0..3], [4..7] (spillover at item 6), and tail [8..10]
    # (kept when drop_last=False, dropped when drop_last=True); 7 items when drop_last=False also
    # exercises a short spillover batch [4..6].
    item_counts = (7, 11) if not drop_last else (8, 11)
    for total_items in item_counts:
        dir_dt = tmp_path / f"dyn_dtype_{drop_last}_{total_items}"
        dir_dt.mkdir()
        w = BinaryWriter(str(dir_dt), chunk_size=total_items)
        for i in range(total_items):
            dt = torch.float64 if i == 6 else torch.float32
            w[i] = {"x": torch.full((3, 8, 8), float(i), dtype=dt), "label": i}
        w.done()
        w.merge()

        deser_lock = threading.Lock()
        deser_seen: list[tuple[tuple[int, ...], torch.dtype, float]] = []
        orig_deser = TensorSerializer.deserialize

        def _spy_deser(self: TensorSerializer, data: bytes) -> torch.Tensor:
            out = orig_deser(self, data)
            with deser_lock:
                deser_seen.append((tuple(out.shape), out.dtype, float(out.reshape(-1)[0].item())))
            return out

        n_written_returns: list[int] = []
        orig_next_batch_into = StreamingDataset._next_batch_into

        def _spy_next_batch_into(self: StreamingDataset, slot: Any, batch_size: int, dl_flag: bool) -> int:
            res = orig_next_batch_into(self, slot, batch_size, dl_flag)
            n_written_returns.append(res)
            return res

        with monkeypatch.context() as mp:
            mp.setattr(TensorSerializer, "deserialize", _spy_deser)
            mp.setattr(StreamingDataset, "_next_batch_into", _spy_next_batch_into)

            ds = StreamingDataset(str(dir_dt), shuffle=False, batch_decode=0)
            loader = StreamingDataLoader(
                ds,
                batch_size=4,
                num_workers=1,
                backend="thread",
                drop_last=drop_last,
                pinned_ring_size=2,
            )
            batches = list(loader)

        assert -4 in n_written_returns  # written == 2 (items 4, 5) before spillover item 6!
        labels = [int(v) for b in batches for v in b["label"].tolist()]
        expected_count = (total_items // 4) * 4 if drop_last else total_items
        assert labels == list(range(expected_count))
        # Spillover item 6 (float64, value 6.0) MUST be deserialized exactly ONCE (zero double-decode!).
        spillover_decodes = [e for e in deser_seen if e[1] == torch.float64 and e[2] == 6.0]
        assert len(spillover_decodes) == 1

    # Part B: variable shapes mid-batch ((3, 8, 8) for items 0..1, (3, 12, 12) for item 2) + int label.
    dir_sh = tmp_path / f"dyn_shape_{drop_last}"
    dir_sh.mkdir()
    w_sh = BinaryWriter(str(dir_sh), chunk_size=7)
    shapes_7 = [(3, 8, 8), (3, 8, 8), (3, 12, 12), (3, 8, 8), (3, 8, 8), (3, 8, 8), (3, 12, 12)]
    for i, sh in enumerate(shapes_7):
        w_sh[i] = {"x": torch.full(sh, float(i), dtype=torch.float32), "label": i}
    w_sh.done()
    w_sh.merge()

    # B1: Direct `_next_batch_into` -> `n_written == -4` on item 2 ((3, 12, 12)) + `_next_batch` stash reuse.
    direct_decodes: list[tuple[tuple[int, ...], float]] = []
    orig_deser_b = TensorSerializer.deserialize

    def _spy_deser_b(self: TensorSerializer, data: bytes) -> torch.Tensor:
        out = orig_deser_b(self, data)
        direct_decodes.append((tuple(out.shape), float(out.reshape(-1)[0].item())))
        return out

    with monkeypatch.context() as mp:
        mp.setattr(TensorSerializer, "deserialize", _spy_deser_b)
        ds_direct = StreamingDataset(str(dir_sh), shuffle=False, batch_decode=0)
        ds_direct.set_batch_size(4)
        ds_direct.set_num_workers(0)
        iter(ds_direct)
        slot = {
            "x": torch.empty((4, 3, 8, 8), dtype=torch.float32),
            "label": torch.empty((4,), dtype=torch.int64),
        }
        n_written = ds_direct._next_batch_into(slot, batch_size=4, drop_last=drop_last)
        assert n_written == -4  # items 0 and 1 written; item 2 (3, 12, 12) spilled over!
        assert direct_decodes == [((3, 12, 12), 2.0)]

        prefix_items = [tree_map(lambda t, i=idx: t[i].clone(), slot) for idx in range(2)]
        tail_items = ds_direct._next_batch(2, False)
        # Item 2 must come from `_stashed_into_item` with ZERO extra decode; only item 3 decodes.
        assert direct_decodes == [((3, 12, 12), 2.0), ((3, 8, 8), 3.0)]
        normalized_tail = [_normalize_item_to_template(prefix_items[0], it) for it in tail_items]
        assert all(isinstance(it["label"], torch.Tensor) and it["label"].dtype == torch.int64 for it in normalized_tail)
        assert [int(it["label"].item()) for it in prefix_items + normalized_tail] == [0, 1, 2, 3]
        assert tuple(normalized_tail[0]["x"].shape) == (3, 12, 12)

    # B2: End-to-end StreamingDataLoader(backend="thread", pinned_ring_size=2) with custom pad collate_fn.
    def _pad_collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_h = max(int(it["x"].shape[1]) for it in items)
        max_w = max(int(it["x"].shape[2]) for it in items)
        xs = torch.zeros((len(items), 3, max_h, max_w), dtype=torch.float32)
        for idx, it in enumerate(items):
            h, w_dim = it["x"].shape[1], it["x"].shape[2]
            xs[idx, :, :h, :w_dim] = it["x"]
        labels_t = torch.tensor([int(it["label"]) for it in items], dtype=torch.int64)
        return {"x": xs, "label": labels_t}

    dl_decodes: list[tuple[tuple[int, ...], float]] = []
    dl_lock = threading.Lock()

    def _spy_deser_dl(self: TensorSerializer, data: bytes) -> torch.Tensor:
        out = orig_deser_b(self, data)
        with dl_lock:
            dl_decodes.append((tuple(out.shape), float(out.reshape(-1)[0].item())))
        return out

    with monkeypatch.context() as mp:
        mp.setattr(TensorSerializer, "deserialize", _spy_deser_dl)
        ds_dl = StreamingDataset(str(dir_sh), shuffle=False, batch_decode=0)
        loader_sh = StreamingDataLoader(
            ds_dl,
            batch_size=4,
            num_workers=1,
            backend="thread",
            drop_last=drop_last,
            collate_fn=_pad_collate,
            pinned_ring_size=2,
        )
        batches_sh = list(loader_sh)

    got_labels = [int(v) for b in batches_sh for v in b["label"].tolist()]
    assert got_labels == ([0, 1, 2, 3] if drop_last else list(range(7)))
    assert batches_sh[0]["x"].shape == (4, 3, 12, 12)
    # Spillover item 2 (shape (3, 12, 12), value 2.0) decoded exactly ONCE.
    assert dl_decodes.count(((3, 12, 12), 2.0)) == 1


# ---------------------------------------------------------------------------
# 9. StreamingDataLoader lifecycle, scoped cancel, validation & num_workers=0
# ---------------------------------------------------------------------------


def test_streaming_dataloader_persistent_worker_collate_exception_then_healthy_epoch2(tmp_path: Any) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "collate_exc_ep2"), num_items=32)

    state_lock = threading.Lock()
    should_fail = [True]
    calls = [0]

    def _flaky_collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        with state_lock:
            calls[0] += 1
            # Let batch 1 initialize the ring, then fail on a subsequent batch AFTER slot acquisition.
            if should_fail[0] and calls[0] == 2:
                raise RuntimeError("collate-epoch1-boom")
        return {
            "x": torch.stack([torch.as_tensor(it["x"]) for it in items]),
            "label": torch.tensor([it["label"] for it in items], dtype=torch.int64),
        }

    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(
        ds,
        batch_size=4,
        num_workers=2,
        backend="thread",
        persistent_workers=True,
        pinned_ring_size=2,
        prefetch_factor=1,
        collate_fn=_flaky_collate,
    )
    try:
        with pytest.raises(RuntimeError, match="collate-epoch1-boom"):
            list(loader)

        # Epoch 2 must complete cleanly with zero leaked ring slots and no deadlock.
        with state_lock:
            should_fail[0] = False
        epoch2_batches = list(loader)
        labels = [int(v) for b in epoch2_batches for v in b["label"].tolist()]
        assert sorted(labels) == list(range(32))
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


@pytest.mark.parametrize("prefetch_device", [None, "cpu"])
def test_streaming_dataloader_abandoned_iterator_scoped_cancel_epoch2(
    tmp_path: Any, prefetch_device: str | None
) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / f"abandoned_{prefetch_device}"), num_items=48)
    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(
        ds,
        batch_size=4,
        num_workers=2,
        backend="thread",
        persistent_workers=True,
        pinned_ring_size=2,
        prefetch_device=prefetch_device,
    )
    try:
        # Abandon Epoch 1 iterator without closing it.
        it1 = iter(loader)
        b1 = next(it1)
        assert b1["label"].shape == (4,)

        # Start Epoch 2 and consume 1 batch, then GC the abandoned Epoch 1 iterator.
        it2 = iter(loader)
        b2 = next(it2)
        del it1
        gc.collect()

        # Epoch 2 MUST NOT be prematurely cancelled or deadlocked by `it1`'s finalizer.
        epoch2_batches = [b2, *list(it2)]
        labels = [int(v) for b in epoch2_batches for v in b["label"].tolist()]
        assert sorted(labels) == list(range(48))
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


@pytest.mark.parametrize("prefetch_device", [None, "cpu"])
def test_streaming_dataloader_early_break_after_one_batch_then_epoch2(
    tmp_path: Any, prefetch_device: str | None
) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / f"break1_{prefetch_device}"), num_items=48)
    ds = StreamingDataset(data_dir, shuffle=False)
    loader = StreamingDataLoader(
        ds,
        batch_size=4,
        num_workers=2,
        backend="thread",
        persistent_workers=True,
        pinned_ring_size=2,
        prefetch_factor=1,
        prefetch_device=prefetch_device,
    )
    try:
        # Epoch 1: break immediately after 1 batch.
        seen_ep1 = 0
        for _batch in loader:
            seen_ep1 += 1
            break
        assert seen_ep1 == 1

        # Epoch 2: complete full epoch cleanly.
        epoch2_batches = list(loader)
        labels = [int(v) for b in epoch2_batches for v in b["label"].tolist()]
        assert sorted(labels) == list(range(48))
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


def test_streaming_dataloader_init_validation_no_thread_leak(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = _write_pytree_dataset(str(tmp_path / "init_val"), num_items=16)
    ds = StreamingDataset(data_dir, shuffle=False)
    threads_before = set(threading.enumerate())

    with pytest.raises(ValueError, match="Invalid `prefetch_device`"):
        StreamingDataLoader(ds, batch_size=4, num_workers=2, backend="thread", prefetch_device="invalid_device_xyz")

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            StreamingDataLoader(ds, batch_size=4, num_workers=2, backend="thread", prefetch_device="cuda")

    with pytest.raises(ValueError, match="pinned_ring_size > 0"):
        StreamingDataLoader(ds, batch_size=None, num_workers=0, pinned_ring_size=2)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="pinned_ring_size"):
        StreamingDataLoader(ds, batch_size=4, num_workers=0, pinned_ring_size=-1)

    with pytest.raises(ValueError, match="device_prefetch_depth"):
        StreamingDataLoader(ds, batch_size=4, num_workers=0, device_prefetch_depth=0)

    assert set(threading.enumerate()) == threads_before


def test_streaming_dataloader_zero_workers_process_prefetch_cpu_ring_checkpoint_parity(tmp_path: Any) -> None:
    # Part A: StreamingDataset with num_workers=0, backend="process", prefetch_device="cpu", pinned_ring_size=2.
    data_dir = _write_pytree_dataset(str(tmp_path / "nw0_stream"), num_items=40)
    ref_loader = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=False), batch_size=4, num_workers=0, backend="process"
    )
    ref_labels = [b["label"].tolist() for b in ref_loader]
    assert len(ref_labels) == 10

    full_loader = StreamingDataLoader(
        StreamingDataset(data_dir, shuffle=False),
        batch_size=4,
        num_workers=0,
        backend="process",
        prefetch_device="cpu",
        pinned_ring_size=2,
        device_prefetch_depth=2,
    )
    assert [b["label"].tolist() for b in full_loader] == ref_labels

    # Mid-epoch and near-end-of-epoch checkpoint resume parity.
    for break_step in (3, 8):
        l1 = StreamingDataLoader(
            StreamingDataset(data_dir, shuffle=False),
            batch_size=4,
            num_workers=0,
            backend="process",
            prefetch_device="cpu",
            pinned_ring_size=2,
            device_prefetch_depth=2,
        )
        part1: list[list[int]] = []
        ckpt: dict[str, Any] = {}
        for step, batch in enumerate(l1):
            part1.append(batch["label"].tolist())
            if step == break_step:
                ckpt = l1.state_dict()
                break

        l2 = StreamingDataLoader(
            StreamingDataset(data_dir, shuffle=False),
            batch_size=4,
            num_workers=0,
            backend="process",
            prefetch_device="cpu",
            pinned_ring_size=2,
            device_prefetch_depth=2,
        )
        l2.load_state_dict(ckpt)
        part2 = [b["label"].tolist() for b in l2]
        assert part1 + part2 == ref_labels

    # Part B: CombinedStreamingDataset with num_workers=0, backend="process", prefetch_device="cpu", pinned_ring_size=2.
    dir_a = _write_offset_pytree_dataset(str(tmp_path / "nw0_comb_a"), num_items=24, label_offset=0)
    dir_b = _write_offset_pytree_dataset(str(tmp_path / "nw0_comb_b"), num_items=24, label_offset=100)

    def _make_combined(*, accelerated: bool) -> StreamingDataLoader:
        comb = CombinedStreamingDataset(
            [StreamingDataset(dir_a, shuffle=False), StreamingDataset(dir_b, shuffle=False)],
            seed=42,
            iterate_over_all=True,
        )
        if accelerated:
            return StreamingDataLoader(
                comb,
                batch_size=4,
                num_workers=0,
                backend="process",
                prefetch_device="cpu",
                pinned_ring_size=2,
                device_prefetch_depth=2,
            )
        return StreamingDataLoader(comb, batch_size=4, num_workers=0, backend="process")

    comb_ref = [b["label"].tolist() for b in _make_combined(accelerated=False)]
    assert [b["label"].tolist() for b in _make_combined(accelerated=True)] == comb_ref

    c1 = _make_combined(accelerated=True)
    c_part1: list[list[int]] = []
    c_ckpt: dict[str, Any] = {}
    for step, batch in enumerate(c1):
        c_part1.append(batch["label"].tolist())
        if step == 4:
            c_ckpt = c1.state_dict()
            break

    c2 = _make_combined(accelerated=True)
    c2.load_state_dict(c_ckpt)
    c_part2 = [b["label"].tolist() for b in c2]
    assert c_part1 + c_part2 == comb_ref


# ---------------------------------------------------------------------------
# 10. FusedJPEGDecoder security, EXIF, CMYK, RNG, concurrency & parity tests
# ---------------------------------------------------------------------------


def test_fused_jpeg_truncated_and_decompression_bomb_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_raw = _encode_jpeg(_make_gradient_image(256, 192, seed=11), quality=92, progressive=False)
    truncated = valid_raw[: len(valid_raw) // 2]

    small_raw = _encode_jpeg(_make_gradient_image(32, 32, seed=12), quality=85, progressive=False)
    bomb_raw = _patch_jpeg_sof0_dimensions(small_raw, width=20000, height=20000)

    # Native path (when available)
    dec_native = FusedJPEGDecoder(output_size=(64, 64), mode="full", layout="CHW")
    if dec_native.is_native_available:
        with pytest.raises(ValueError, match="native error code -8"):
            dec_native(truncated)
        with pytest.raises(ValueError, match="native error code -4"):
            dec_native(bomb_raw)
    else:
        with pytest.raises(ValueError, match="Failed to decode JPEG"):
            dec_native(truncated)
        with pytest.raises(ValueError, match="Failed to decode JPEG"):
            dec_native(bomb_raw)

    # PIL fallback path
    monkeypatch.setenv("LITDATA_FUSED_JPEG_DISABLE", "1")
    dec_fb = FusedJPEGDecoder(output_size=(64, 64), mode="full", layout="CHW")
    assert not dec_fb.is_native_available
    with pytest.raises(ValueError, match="Failed to decode JPEG"):
        dec_fb(truncated)
    with pytest.raises(ValueError, match="Failed to decode JPEG"):
        dec_fb(bomb_raw)


@pytest.mark.parametrize("orientation", [6, 8])
def test_fused_jpeg_exif_orientation_6_and_8_native_and_fallback(
    monkeypatch: pytest.MonkeyPatch, orientation: int
) -> None:
    # Asymmetric non-square image with a bright white corner patch so rotation mismatches stand out clearly.
    arr = np.asarray(_make_gradient_image(160, 96, seed=orientation), dtype=np.uint8).copy()
    arr[:32, :48, :] = 255
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=98, exif=exif.tobytes())
    raw = buf.getvalue()

    assert _jpeg_exif_orientation(raw) == orientation

    # Reference via PIL.ImageOps.exif_transpose
    with Image.open(io.BytesIO(raw)) as pil_img:
        transposed = ImageOps.exif_transpose(pil_img).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        ref_hwc = np.asarray(transposed, dtype=np.uint8)
        untransposed = pil_img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        untransposed_hwc = np.asarray(untransposed, dtype=np.uint8)

    # Confirm the orientation actually changes pixels substantially.
    assert _psnr_u8(ref_hwc, untransposed_hwc) < 20.0

    # Native-enabled decoder must detect EXIF orientation and match exif_transpose pixel-for-pixel.
    dec_native = FusedJPEGDecoder(output_size=(64, 64), mode="full", layout="HWC")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out_native = dec_native(raw)
    assert np.array_equal(out_native.numpy(), ref_hwc)

    # Fallback mode must also match pixel-for-pixel.
    monkeypatch.setenv("LITDATA_FUSED_JPEG_DISABLE", "1")
    dec_fb = FusedJPEGDecoder(output_size=(64, 64), mode="full", layout="HWC")
    assert not dec_fb.is_native_available
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out_fb = dec_fb(raw)
    assert np.array_equal(out_fb.numpy(), ref_hwc)


def test_fused_jpeg_cmyk_adobe_and_non_adobe_fidelity() -> None:
    w, h = 128, 96
    xs = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    c = np.clip(xs * np.ones((h, 1)), 0, 255).astype(np.uint8)
    m = np.clip(ys * np.ones((1, w)), 0, 255).astype(np.uint8)
    y = np.clip(255 - 0.5 * (xs + ys), 0, 255).astype(np.uint8)
    k = np.full((h, w), 32, dtype=np.uint8)

    # Analytical RGB ground truth for standard CMYK ink planes (c, m, y, k).
    gt_r = ((255 - c.astype(np.uint32)) * (255 - k.astype(np.uint32)) + 127) // 255
    gt_g = ((255 - m.astype(np.uint32)) * (255 - k.astype(np.uint32)) + 127) // 255
    gt_b = ((255 - y.astype(np.uint32)) * (255 - k.astype(np.uint32)) + 127) // 255
    gt_rgb = np.stack([gt_r, gt_g, gt_b], axis=-1).astype(np.uint8)

    # Adobe APP14 CMYK JPEG: Pillow writes inverted CMYK with APP14 "Adobe".
    adobe_raw = _encode_jpeg(Image.fromarray(np.stack([c, m, y, k], axis=-1), mode="CMYK"), quality=98)
    assert b"Adobe" in adobe_raw[:64]

    # Non-Adobe CMYK JPEG: pre-invert before Pillow's inversion, then strip APP14 so the raw
    # stored CMYK channels equal true non-inverted (c, m, y, k) without an APP14 marker.
    inv_img = Image.fromarray(np.stack([255 - c, 255 - m, 255 - y, 255 - k], axis=-1), mode="CMYK")
    non_adobe_raw = _strip_jpeg_app14(_encode_jpeg(inv_img, quality=98))
    assert b"Adobe" not in non_adobe_raw[:64]

    dec = FusedJPEGDecoder(output_size=(h, w), mode="full", layout="HWC")
    out_adobe = dec(adobe_raw).numpy()
    assert _psnr_u8(gt_rgb, out_adobe) > 35.0

    with Image.open(io.BytesIO(adobe_raw)) as pil_adobe:
        pil_ref = np.asarray(pil_adobe.convert("RGB"), dtype=np.uint8)
    assert _psnr_u8(pil_ref, out_adobe) > 35.0

    if dec.is_native_available:
        out_non_adobe = dec(non_adobe_raw).numpy()
        assert _psnr_u8(gt_rgb, out_non_adobe) > 35.0
        # Stripping APP14 from the original Adobe-inverted stream must invert channels rather than matching gt_rgb.
        out_flipped = dec(_strip_jpeg_app14(adobe_raw)).numpy()
        assert _psnr_u8(gt_rgb, out_flipped) < 15.0


@pytest.mark.parametrize("mode", ["rrc", "center"])
def test_fused_jpeg_native_vs_fallback_rrc_and_center_parity_no_deprecation(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    raw = _encode_jpeg(_make_gradient_image(320, 240, seed=21), quality=95)

    dec_native = FusedJPEGDecoder(output_size=(96, 96), mode=mode, layout="CHW", seed=2026)  # type: ignore[arg-type]
    monkeypatch.setenv("LITDATA_FUSED_JPEG_DISABLE", "1")
    dec_fb = FusedJPEGDecoder(output_size=(96, 96), mode=mode, layout="CHW", seed=2026)  # type: ignore[arg-type]
    assert not dec_fb.is_native_available

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for _ in range(5):
            out_n = dec_native(raw)
            out_f = dec_fb(raw)
            assert out_n.shape == out_f.shape == (3, 96, 96)
            assert out_n.dtype == out_f.dtype == torch.uint8
            psnr = _psnr_u8(out_f.numpy(), out_n.numpy())
            assert psnr > 26.0, f"Native vs fallback PSNR too low for mode={mode}: {psnr:.2f} dB"


def test_fused_jpeg_copy_rng_independence_and_multithreaded_safety() -> None:
    raw = _encode_jpeg(_make_gradient_image(320, 240, seed=31), quality=92)

    dec1 = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", layout="CHW", seed=42)
    dec2 = copy.copy(dec1)
    assert dec1._counter_lock is not dec2._counter_lock
    assert dec1._base_seed != dec2._base_seed
    assert not torch.equal(dec1(raw), dec2(raw))

    dec_rand1 = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", layout="CHW", seed=None)
    dec_rand2 = copy.copy(dec_rand1)
    assert dec_rand1._counter_lock is not dec_rand2._counter_lock
    assert dec_rand1._base_seed != dec_rand2._base_seed

    # Concurrent decoding with a single shared RRC decoder across 4 threads.
    shared_dec = FusedJPEGDecoder(output_size=(64, 64), mode="rrc", layout="CHW", seed=42)

    def _worker_decode(_tid: int) -> list[torch.Tensor]:
        return [shared_dec(raw) for _ in range(16)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker_decode, range(4)))

    all_outs = [t for worker_res in results for t in worker_res]
    assert len(all_outs) == 64
    assert shared_dec._counter == 64
    for t in all_outs:
        assert t.shape == (3, 64, 64)
        assert t.dtype == torch.uint8


def test_fused_jpeg_invalid_init_args_and_decode_into_buffer_validation() -> None:
    invalid_kwargs_list: list[tuple[Any, dict[str, Any]]] = [
        (True, {}),
        ((True, 64), {}),
        (0, {}),
        ((64, 64), {"scale": (0.5, float("inf"))}),
        ((64, 64), {"scale": (0.8, 0.2)}),
        ((64, 64), {"ratio": (0.0, 1.0)}),
        ((64, 64), {"crop_ratio": float("nan")}),
        ((64, 64), {"mode": "resize"}),
        ((64, 64), {"mode": "explicit", "crop_box": None}),
        ((64, 64), {"mode": "explicit", "crop_box": (0, 0, 0, 32)}),
        ((64, 64), {"mode": "explicit", "crop_box": (0, 0, 32, -4)}),
        ((64, 64), {"seed": True}),
    ]
    for out_size, kw in invalid_kwargs_list:
        with pytest.raises(ValueError, match="."):
            FusedJPEGDecoder(output_size=out_size, **kw)

    raw = _encode_jpeg(_make_gradient_image(128, 96, seed=41), quality=92)
    dec = FusedJPEGDecoder(output_size=(64, 64), mode="center", layout="CHW")

    # Reject read-only dst buffer and inference tensor outside inference_mode().
    class _ReadOnlyTensor(torch.Tensor):
        def numpy(self, *args: Any, **kwargs: Any) -> np.ndarray:
            arr = super().numpy(*args, **kwargs)
            arr.setflags(write=False)
            return arr

    ro_dst = torch.zeros((3, 64, 64), dtype=torch.uint8).as_subclass(_ReadOnlyTensor)
    with pytest.raises(ValueError, match="writable"):
        dec.decode_into(raw, ro_dst)

    with torch.inference_mode():
        inf_dst = torch.empty((3, 64, 64), dtype=torch.uint8)
    with pytest.raises(ValueError, match="inference tensor"):
        dec.decode_into(raw, inf_dst)

    # Reject non-contiguous dst tensor.
    non_contig_dst = torch.empty((64, 64, 3), dtype=torch.uint8).permute(2, 0, 1)
    with pytest.raises(ValueError, match="contiguous"):
        dec.decode_into(raw, non_contig_dst)

    # Normalize non-contiguous memoryview (strided slice `[::2]`) and 2D memoryview.
    ref_out = dec(raw)
    interleaved = bytearray(len(raw) * 2)
    interleaved[0::2] = raw
    non_contig_mv = memoryview(interleaved)[::2]
    assert not non_contig_mv.c_contiguous

    dst1 = torch.empty((3, 64, 64), dtype=torch.uint8)
    dec.decode_into(non_contig_mv, dst1)
    assert torch.equal(dst1, ref_out)

    even_raw = raw if len(raw) % 2 == 0 else raw + b"\x00"
    mv_2d = memoryview(np.frombuffer(even_raw, dtype=np.uint8).reshape(2, -1))
    assert mv_2d.ndim == 2
    dst2 = torch.empty((3, 64, 64), dtype=torch.uint8)
    dec.decode_into(mv_2d, dst2)
    assert torch.equal(dst2, ref_out)


# ---------------------------------------------------------------------------
# 11. AsyncCUDAPrefetcher CPU-runnable, PyTree, cancel_fn & expanded CUDA tests
# ---------------------------------------------------------------------------


def test_async_cuda_prefetcher_cpu_lifecycle_pytree_and_cancel_fn() -> None:
    batches = [
        {
            "od": OrderedDict([("first", torch.full((2,), float(i))), ("second", torch.tensor([i]))]),
            "ud": UserDict({"v": torch.full((2, 2), float(i))}),
            "dc": _DataclassBatch(x=torch.full((2,), float(i)), meta=f"m{i}"),
            "nt": _SamplePair(torch.tensor([i]), torch.tensor([i + 1])),
        }
        for i in range(5)
    ]

    cancel_calls: list[int] = []
    pf = AsyncCUDAPrefetcher(batches, device="cpu", prefetch_depth=2, cancel_fn=lambda: cancel_calls.append(1))
    assert len(pf) == 5

    # Multi-epoch reuse & PyTree container preservation; normal exhaustion must NOT invoke cancel_fn.
    for _epoch in range(3):
        got = list(pf)
        assert len(got) == 5
        for i, item in enumerate(got):
            assert type(item["od"]) is OrderedDict
            assert list(item["od"].keys()) == ["first", "second"]
            assert torch.equal(item["od"]["first"], torch.full((2,), float(i)))
            assert isinstance(item["ud"], UserDict)
            assert torch.equal(item["ud"]["v"], torch.full((2, 2), float(i)))
            assert isinstance(item["dc"], _DataclassBatch)
            assert item["dc"].meta == f"m{i}"
            assert torch.equal(item["dc"].x, torch.full((2,), float(i)))
            assert torch.equal(item["dc"].derived, torch.full((2,), float(i) + 1.0))
            assert isinstance(item["nt"], _SamplePair)
            assert torch.equal(item["nt"].b, torch.tensor([i + 1]))
    assert cancel_calls == []

    # Early break invokes cancel_fn once when the generator exits.
    for idx, _item in enumerate(pf):
        if idx == 1:
            break
    gc.collect()
    assert len(cancel_calls) == 1

    # Explicit pf.close() on a live iterator also closes it and invokes cancel_fn once.
    live_it = iter(pf)
    next(live_it)
    pf.close()
    assert len(cancel_calls) == 2

    # Exception propagation on CPU + cancel_fn invocation.
    err_cancels: list[int] = []

    def _gen_err() -> Any:
        for i in range(5):
            if i == 2:
                raise RuntimeError("cpu-prefetch-boom")
            yield torch.full((2, 2), float(i))

    pf_err = AsyncCUDAPrefetcher(_gen_err(), device="cpu", prefetch_depth=2, cancel_fn=lambda: err_cancels.append(1))
    seen: list[torch.Tensor] = []

    def _consume_err() -> None:
        for b in pf_err:
            seen.append(b)

    with pytest.raises(RuntimeError, match="cpu-prefetch-boom"):
        _consume_err()
    assert len(seen) == 2
    assert len(err_cancels) == 1

    # Ring-aware CPU mode with deferred release releases every slot on finish, early break, and error.
    for mode in ("finish", "break", "error"):
        released_slots: list[int] = []

        def _ring_gen(fail_at: int | None = None) -> Any:
            for i in range(4):
                if fail_at is not None and i == fail_at:
                    raise RuntimeError("ring-gen-boom")
                yield (i, torch.full((2,), float(i)), lambda _ev=None, idx=i: released_slots.append(idx))

        pf_ring = AsyncCUDAPrefetcher(
            _ring_gen(fail_at=2 if mode == "error" else None),
            device="cpu",
            ring_aware=True,
            defer_non_cuda_release=True,
        )
        if mode == "finish":
            assert len(list(pf_ring)) == 4
            assert released_slots == [0, 1, 2, 3]
        elif mode == "break":
            for idx, _b in enumerate(pf_ring):
                if idx == 1:
                    break
            pf_ring.close()
            assert released_slots == [0, 1]
        else:
            with pytest.raises(RuntimeError, match="ring-gen-boom"):
                list(pf_ring)
            assert released_slots == [0, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU H2D prefetcher tests")
def test_cuda_zero_workers_ckpt_sparse_record_stream_and_process_multi_epoch(tmp_path: Any) -> None:
    # 1. num_workers=0 + prefetch_device="cuda" checkpoint parity (including near end-of-epoch).
    data_dir = _write_pytree_dataset(str(tmp_path / "cuda_nw0"), num_items=64)
    ref_labels = [
        b["label"] for b in StreamingDataLoader(StreamingDataset(data_dir, shuffle=False), batch_size=8, num_workers=0)
    ]
    assert len(ref_labels) == 8

    for break_step in (2, 6):  # mid-epoch & near end-of-epoch (prefetch_depth=3 crosses EOF)
        l1 = StreamingDataLoader(
            StreamingDataset(data_dir, shuffle=False),
            batch_size=8,
            num_workers=0,
            pinned_ring_size=2,
            prefetch_device="cuda",
            device_prefetch_depth=3,
        )
        p1: list[torch.Tensor] = []
        ckpt: dict[str, Any] = {}
        for step, batch in enumerate(l1):
            assert batch["x"].is_cuda
            p1.append(batch["label"].cpu())
            if step == break_step:
                ckpt = l1.state_dict()
                break

        l2 = StreamingDataLoader(
            StreamingDataset(data_dir, shuffle=False),
            batch_size=8,
            num_workers=0,
            pinned_ring_size=2,
            prefetch_device="cuda",
            device_prefetch_depth=3,
        )
        l2.load_state_dict(ckpt)
        p2 = [b["label"].cpu() for b in l2]
        assert len(p1) + len(p2) == len(ref_labels)
        for ref, got in zip(ref_labels, p1 + p2):
            assert torch.equal(ref, got)

    # 2. CombinedStreamingDataset + num_workers=0 + prefetch_device="cuda" checkpoint parity.
    dir_a = _write_offset_pytree_dataset(str(tmp_path / "cuda_comb_a"), num_items=24, label_offset=0)
    dir_b = _write_offset_pytree_dataset(str(tmp_path / "cuda_comb_b"), num_items=24, label_offset=100)

    def _make_cuda_combined(*, on_cuda: bool) -> StreamingDataLoader:
        comb = CombinedStreamingDataset(
            [StreamingDataset(dir_a, shuffle=False), StreamingDataset(dir_b, shuffle=False)],
            seed=42,
            iterate_over_all=True,
        )
        if on_cuda:
            return StreamingDataLoader(
                comb,
                batch_size=4,
                num_workers=0,
                pinned_ring_size=2,
                prefetch_device="cuda",
                device_prefetch_depth=3,
            )
        return StreamingDataLoader(comb, batch_size=4, num_workers=0)

    comb_ref = [b["label"].tolist() for b in _make_cuda_combined(on_cuda=False)]
    c1 = _make_cuda_combined(on_cuda=True)
    cp1: list[list[int]] = []
    c_ckpt: dict[str, Any] = {}
    for step, batch in enumerate(c1):
        assert batch["label"].is_cuda
        cp1.append(batch["label"].cpu().tolist())
        if step == 5:
            c_ckpt = c1.state_dict()
            break
    c2 = _make_cuda_combined(on_cuda=True)
    c2.load_state_dict(c_ckpt)
    cp2 = [b["label"].cpu().tolist() for b in c2]
    assert cp1 + cp2 == comb_ref

    # 3. Sparse COO and CSR tensor record_stream safety on CUDA.
    sparse_batches = [
        {
            "coo": torch.sparse_coo_tensor([[0, 1], [1, 2]], [float(i + 1), float(i + 2)], (3, 3)).coalesce(),
            "csr": torch.sparse_coo_tensor([[0, 2], [0, 1]], [float(i + 1), 1.0], (3, 3)).to_sparse_csr(),
        }
        for i in range(4)
    ]
    for i, gpu_b in enumerate(AsyncCUDAPrefetcher(sparse_batches, device="cuda", prefetch_depth=2)):
        assert gpu_b["coo"].is_cuda
        assert gpu_b["coo"].is_sparse
        assert gpu_b["csr"].is_cuda
        assert gpu_b["coo"].to_dense().sum().item() == pytest.approx(float(2 * i + 3))
        assert gpu_b["csr"].to_dense().sum().item() == pytest.approx(float(i + 2))

    # 4. backend="process" + prefetch_device="cuda" early break + multi-epoch parity.
    proc_ref_labels = [
        b["label"]
        for b in StreamingDataLoader(
            StreamingDataset(data_dir, shuffle=False), batch_size=8, num_workers=2, backend="process"
        )
    ]
    assert len(proc_ref_labels) == len(ref_labels)
    for persistent in (False, True):
        proc_loader = StreamingDataLoader(
            StreamingDataset(data_dir, shuffle=False),
            batch_size=8,
            num_workers=2,
            backend="process",
            persistent_workers=persistent,
            pinned_ring_size=2,
            prefetch_device="cuda",
            device_prefetch_depth=2,
        )
        try:
            for step, batch in enumerate(proc_loader):
                assert batch["x"].is_cuda
                if step == 1:
                    break
            ep2_labels = [b["label"].cpu() for b in proc_loader]
            assert len(ep2_labels) == len(proc_ref_labels)
            for ref, got in zip(proc_ref_labels, ep2_labels):
                assert torch.equal(ref, got)
        finally:
            if persistent and proc_loader._iterator is not None:
                proc_loader._iterator._shutdown_workers()


def test_nested_loads_depth_bool_and_exif_fill_bytes_and_batch_sample_count() -> None:
    """Regression coverage for nested payload bounds, JPEG EXIF 0xFF fill bytes, and batch sample counting."""
    import struct

    from litdata.streaming.dataloader import _infer_batch_sample_count
    from litdata.streaming.serializers import (
        _NEST_BOOL,
        _NEST_BOOLS,
        _NEST_DICT,
        _jpeg_has_exif_app1,
        _nested_loads,
        _nested_loads_at,
    )

    # Invalid bool byte > 1 in _NEST_BOOL and _NEST_BOOLS must raise ValueError.
    with pytest.raises(ValueError, match="bool"):
        _nested_loads_at(bytes([_NEST_BOOL, 2]), 0, 0)
    with pytest.raises(ValueError, match="bool"):
        _nested_loads_at(bytes([_NEST_BOOLS]) + struct.pack("<I", 1) + bytes([2]), 0, 0)

    # Excessive nesting depth (> 128) must raise ValueError rather than RecursionError.
    deep = bytearray()
    for _ in range(135):
        deep.append(_NEST_DICT)
        deep.extend(struct.pack("<II", 1, 1))
        deep.extend(b"k")
    deep.append(0x0B)  # _NEST_NONE
    with pytest.raises(ValueError, match="depth|JSON"):
        _nested_loads(bytes(deep))

    # Unknown tag inside nested container (depth > 0) must raise ValueError.
    bad_nested = bytes([_NEST_DICT]) + struct.pack("<II", 1, 1) + b"k" + bytes([0xFE])
    with pytest.raises(ValueError, match="Unknown nested payload tag"):
        _nested_loads_at(bad_nested, 0, 0)

    # JPEG EXIF APP1 scanner must skip 0xFF fill bytes per ITU-T T.81 B.1.1.2.
    exif_payload = b"Exif\x00\x00MM"
    app1_len = struct.pack(">H", len(exif_payload) + 2)
    jpeg_with_fill = b"\xff\xd8\xff\xff\xff\xe1" + app1_len + exif_payload + b"\xff\xda"
    assert _jpeg_has_exif_app1(jpeg_with_fill) is True

    # _infer_batch_sample_count must handle partial tail batches, 0-D tensors, and dict/list batches.
    assert _infer_batch_sample_count({"x": torch.zeros(3, 4)}, 8) == 3
    assert _infer_batch_sample_count(torch.tensor(42), 8) == 1
    assert _infer_batch_sample_count({"scalar": torch.tensor(42)}, 8) == 8
    assert _infer_batch_sample_count({"nested": {"x": torch.zeros(3, 4)}}, 8) == 3
    assert _infer_batch_sample_count([["a", "b", "c"], torch.zeros(3)], 8) == 3
    assert _infer_batch_sample_count([torch.zeros(5, 2), torch.zeros(5)], 8) == 5
    assert _infer_batch_sample_count((torch.zeros(0, 2),), 8) == 0


def test_jpeg_pixel_limit_not_bypassed_multi_app1_exif_and_extreme_crop_ratio() -> None:
    """Pixel-limit errors must not bypass into torchvision; multi-APP1 EXIF & extreme ratios are safe."""
    import struct

    from litdata.streaming.decoders import (
        _compute_crop_box_py,
        _ImagePixelLimitError,
        _jpeg_exif_orientation,
    )
    from litdata.streaming.serializers import _decode_image_tensor, _jpeg_has_exif_app1, _try_default_jpeg_decode

    # Empty buffer to _decode_image_tensor must raise ValueError, not IndexError.
    with pytest.raises(ValueError, match="[Ee]mpty"):
        _decode_image_tensor(b"")

    # EOI before any EXIF must return False cleanly.
    assert _jpeg_has_exif_app1(b"\xff\xd8\xff\xd9") is False

    # Multi-APP1 EXIF: first APP1 Exif has no orientation tag, second APP1 Exif has orientation=6 (BYTE type).
    def _make_exif_app1(tag_entries: bytes) -> bytes:
        tiff = (
            b"MM"
            + struct.pack(">HI", 42, 8)
            + struct.pack(">H", len(tag_entries) // 12)
            + tag_entries
            + b"\x00\x00\x00\x00"
        )
        payload = b"Exif\x00\x00" + tiff
        return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload

    app1_no_orient = _make_exif_app1(struct.pack(">HHII", 0x0100, 4, 1, 64))
    app1_byte_orient6 = _make_exif_app1(struct.pack(">HHI", 0x0112, 1, 1) + bytes([6, 0, 0, 0]))
    jpeg_multi_app1 = b"\xff\xd8" + app1_no_orient + app1_byte_orient6 + b"\xff\xda"
    assert _jpeg_exif_orientation(jpeg_multi_app1) == 6

    # Extreme aspect ratio in _compute_crop_box_py must not raise OverflowError.
    cx, cy, cw, ch = _compute_crop_box_py(64, 64, "rrc", (0.5, 1.0), (1e-300, 1e300), 0.875, None, 12345)
    assert 0 <= cx < 64
    assert 0 <= cy < 64
    assert 1 <= cw <= 64
    assert 1 <= ch <= 64

    # Decompression bomb (real JPEG with SOF0 patched to 10000 x 10000 = 100M > 90M pixel limit)
    # must raise _ImagePixelLimitError directly out of _try_default_jpeg_decode rather than falling
    # back to unguarded torchvision.
    import io

    from PIL import Image as PILImage

    from litdata.streaming.decoders import _get_default_jpeg_decoder

    buf = io.BytesIO()
    PILImage.new("RGB", (8, 8)).save(buf, format="JPEG")
    bomb_raw = bytearray(buf.getvalue())
    sof0_idx = bomb_raw.index(b"\xff\xc0")
    bomb_raw[sof0_idx + 5 : sof0_idx + 9] = struct.pack(">HH", 10000, 10000)
    bomb_jpeg = bytes(bomb_raw)
    if _get_default_jpeg_decoder().is_native_available:
        with pytest.raises(_ImagePixelLimitError):
            _try_default_jpeg_decode(bomb_jpeg)
    else:
        with pytest.raises(_ImagePixelLimitError):
            _get_default_jpeg_decoder()(bomb_jpeg)
