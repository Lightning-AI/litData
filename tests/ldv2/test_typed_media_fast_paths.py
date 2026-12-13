# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Tests for optimization-time typed media (`types.Image`/`types.Jpeg`) and direct columnar batch fast paths."""

from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image as PILImage

import litdata as ld
from litdata.ldv2 import DatasetRepo
from litdata.streaming import StreamingDataLoader, StreamingDataset
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.serializers import BytesSerializer
from litdata.types import Image as LitImage
from litdata.types import Jpeg as LitJpeg


def _make_jpeg_bytes(seed: int = 0, size: tuple[int, int] = (32, 32)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _emit_typed_dict_sample(i: int) -> dict[str, Any]:
    return {
        "photo": LitImage(bytes=_make_jpeg_bytes(i), format="jpeg"),
        "cls": np.int64(i * 10 + 3),
    }


def _emit_typed_tuple_sample(i: int) -> tuple[Any, int]:
    return (LitJpeg(bytes=_make_jpeg_bytes(i)), int(i + 100))


def test_typed_image_dict_arbitrary_col_name_and_rename(tmp_path: Path) -> None:
    """Typed ``types.Image`` dict streams via direct FusedJPEG/Bytes fast paths regardless of column name."""
    out_dir = tmp_path / "typed_img_dict"
    ld.optimize(
        fn=_emit_typed_dict_sample,
        inputs=list(range(16)),
        output_dir=str(out_dir),
        chunk_size=8,
        num_workers=1,
        format="v2",
    )

    repo = DatasetRepo(str(out_dir))
    snap = repo.branch("main").snapshot()
    spec = json.loads(snap._root["schema"]["pytree_spec_json"])
    assert spec["kind"] == "dict"
    assert spec["col_codecs"]["photo"]["kind"] == "media"
    assert spec["col_codecs"]["photo"]["format"] in ("image:jpg", "image:jpeg", "jpeg")

    # 1. Default read decodes to torch.Tensor (parity with v1 ImageSerializer)
    ds_def = StreamingDataset(str(out_dir), shuffle=False)
    try:
        items = list(ds_def)
        assert len(items) == 16
        assert isinstance(items[0]["photo"], torch.Tensor)
        assert items[0]["cls"] == 3
    finally:
        ds_def._backend.close()

    # 2. FusedJPEGDecoder enters direct zero-copy dict batch mode (no column-name guessing!)
    dec = FusedJPEGDecoder(16, mode="center", layout="HWC", seed=7)
    ds_fused = StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": dec})
    dl_fused = StreamingDataLoader(ds_fused, batch_size=8, num_workers=2, backend="thread")
    batches = list(dl_fused)
    assert len(batches) == 2
    assert batches[0]["photo"].shape == (8, 16, 16, 3)
    assert batches[0]["photo"].dtype == torch.uint8
    all_cls = sorted(int(x) for b in batches for x in b["cls"].tolist())
    assert all_cls == [i * 10 + 3 for i in range(16)]

    # 3. BytesSerializer passthrough enters direct raw-bytes batch mode
    ds_raw = StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": BytesSerializer()})
    dl_raw = StreamingDataLoader(ds_raw, batch_size=8, num_workers=0)
    raw_batches = list(dl_raw)
    assert len(raw_batches) == 2
    assert isinstance(raw_batches[0]["photo"], list)
    assert isinstance(raw_batches[0]["photo"][0], bytes)
    assert raw_batches[0]["photo"][0][:2] == b"\xff\xd8"

    # 4. Column rename preserves UUID-bound media codec & FusedJPEG fast path
    repo.branch("main").rename_columns({"photo": "frame"})
    ds_ren = StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": dec})
    dl_ren = StreamingDataLoader(ds_ren, batch_size=8, num_workers=2, backend="thread")
    ren_batches = list(dl_ren)
    assert len(ren_batches) == 2
    assert "frame" in ren_batches[0]
    assert ren_batches[0]["frame"].shape == (8, 16, 16, 3)


def test_typed_jpeg_tuple_direct_fused_decode(tmp_path: Path) -> None:
    """2-tuple `(types.Jpeg(...), label)` enters direct `image_label` FusedJPEG fast path."""
    out_dir = tmp_path / "typed_jpeg_tuple"
    ld.optimize(
        fn=_emit_typed_tuple_sample,
        inputs=list(range(12)),
        output_dir=str(out_dir),
        chunk_size=6,
        num_workers=1,
        format="v2",
    )
    dec = FusedJPEGDecoder(16, mode="center", layout="HWC", seed=11)
    ds = StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": dec})
    dl = StreamingDataLoader(ds, batch_size=6, num_workers=2, backend="thread")
    batches = list(dl)
    assert len(batches) == 2
    imgs, lbls = batches[0]
    assert imgs.shape == (6, 16, 16, 3)
    assert imgs.dtype == torch.uint8
    all_lbls = sorted(int(x) for _, lb in batches for x in lb.tolist())
    assert all_lbls == list(range(100, 112))


def test_remote_column_types_and_i64_labels_prefetch_fast_path() -> None:
    """Remote store with ``column_types`` and int64 labels uses ``Ldv2Prefetcher.open_now()`` mmap fast path."""
    uri = f"memory://typed-media-remote-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    repo = DatasetRepo(uri)
    jpegs = [_make_jpeg_bytes(i) for i in range(16)]
    labels = np.arange(1000, 1016, dtype=np.int64)
    repo.optimize(
        None,
        [{"jpeg": jpegs[:8], "label": labels[:8]}, {"jpeg": jpegs[8:], "label": labels[8:]}],
        columnar_batches=True,
        column_types={"jpeg": LitJpeg},
    )

    dec = FusedJPEGDecoder(16, mode="center", layout="HWC", seed=5)
    ds = StreamingDataset(uri, shuffle=False, serializers={"jpeg": dec})
    try:
        iter(ds)
        wi = ds._backend._worker_iter
        assert wi is not None
        assert wi.can_direct_tensor()
        batch = wi.next_batch_tensor(8, False)
        assert wi._reader is not None  # Zero-copy reader attached via Ldv2Prefetcher.open_now()!
        assert batch["jpeg"].shape == (8, 16, 16, 3)
        assert batch["label"].dtype == torch.int64
        assert batch["label"].tolist() == list(range(1000, 1008))
    finally:
        ds._backend.close()

    ds_raw = StreamingDataset(uri, shuffle=False, serializers={"jpeg": BytesSerializer()})
    dl_raw = StreamingDataLoader(ds_raw, batch_size=8, num_workers=2, backend="thread")
    raw_batches = list(dl_raw)
    assert len(raw_batches) == 2
    assert sorted(int(x) for b in raw_batches for x in b["label"].tolist()) == list(range(1000, 1016))
    assert all(b[:2] == b"\xff\xd8" for batch in raw_batches for b in batch["jpeg"])


@pytest.mark.parametrize("num_workers", [0, 2])
def test_direct_dict_batch_llm_tokens_and_vlm(tmp_path: Path, num_workers: int) -> None:
    """Native flat dicts (LLM uint16 tokens & VLM bytes+str+i32) use direct columnar batches."""
    tok_dir = tmp_path / f"tok_w{num_workers}"
    tok_repo = DatasetRepo(str(tok_dir))
    tok_arr = np.arange(32 * 64, dtype=np.uint16).reshape(32, 64)
    tok_repo.optimize(None, [{"tokens": tok_arr[:16]}, {"tokens": tok_arr[16:]}], columnar_batches=True)

    ds_tok = StreamingDataset(str(tok_dir), shuffle=False)
    dl_tok = StreamingDataLoader(ds_tok, batch_size=8, num_workers=num_workers, backend="thread")
    tok_batches = list(dl_tok)
    assert len(tok_batches) == 4
    assert tok_batches[0]["tokens"].shape == (8, 64)
    assert tok_batches[0]["tokens"].dtype == torch.uint16

    vlm_dir = tmp_path / f"vlm_w{num_workers}"
    vlm_repo = DatasetRepo(str(vlm_dir))
    vlm_repo.optimize(
        None,
        [
            {
                "image": [_make_jpeg_bytes(i) for i in range(16)],
                "caption": [f"caption {i}" for i in range(16)],
                "label": np.arange(16, dtype=np.int32),
            }
        ],
        columnar_batches=True,
    )
    ds_vlm = StreamingDataset(str(vlm_dir), shuffle=False)
    dl_vlm = StreamingDataLoader(ds_vlm, batch_size=4, num_workers=num_workers, backend="thread")
    vlm_batches = list(dl_vlm)
    assert len(vlm_batches) == 4
    assert isinstance(vlm_batches[0]["image"], list)
    assert isinstance(vlm_batches[0]["caption"], list)
    assert vlm_batches[0]["label"].dtype == torch.int32
    assert sorted(int(x) for b in vlm_batches for x in b["label"].tolist()) == list(range(16))
