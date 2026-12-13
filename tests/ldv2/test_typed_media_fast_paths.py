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


class _ZeroCopyViewDecoder:
    """Test decoder asserting it receives zero-copy ``memoryview`` slices (never copied ``bytes``)."""

    def __init__(self) -> None:
        self.seen_types: list[type] = []

    def deserialize(self, data: bytes | memoryview) -> int:
        self.seen_types.append(type(data))
        assert isinstance(data, memoryview)
        assert bytes(data[:2]) == b"\xff\xd8"
        return len(data)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_image_label_bytes_serializer_direct_raw_and_chunk_mv_views(tmp_path: Path, num_workers: int) -> None:
    """``image_label`` uses direct ``image_label_raw`` for ``BytesSerializer`` and ``chunk_mv`` for decoders."""
    out_dir = tmp_path / f"img_lbl_raw_w{num_workers}"
    ld.optimize(
        fn=_emit_typed_tuple_sample,
        inputs=list(range(16)),
        output_dir=str(out_dir),
        chunk_size=6,
        num_workers=1,
        format="v2",
    )

    # 1. BytesSerializer enters direct `image_label_raw` mode & returns owned `bytes` + int64 tensor
    ds_raw = StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": BytesSerializer()})
    try:
        iter(ds_raw)
        wi = ds_raw._backend._worker_iter
        assert wi is not None
        assert wi._direct_batch_mode == "image_label_raw"
        assert wi.can_direct_tensor()
    finally:
        ds_raw._backend.close()

    # Partial final batch (16 = 5 + 5 + 5 + 1) across multi-chunk boundaries
    dl_raw = StreamingDataLoader(
        StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": BytesSerializer()}),
        batch_size=5,
        num_workers=num_workers,
        backend="thread",
    )
    batches = list(dl_raw)
    assert sum(len(b[0]) for b in batches) == 16
    assert all(type(img) is bytes and img[:2] == b"\xff\xd8" for imgs, _ in batches for img in imgs)
    assert all(isinstance(lbls, torch.Tensor) and lbls.dtype == torch.int64 for _, lbls in batches)
    assert sorted(int(x) for _, lbls in batches for x in lbls.tolist()) == list(range(100, 116))

    # 2. BytesSerializer with transform (uses `next_batch` -> `take_bytes_views_and_i64(copy_bytes=True)`)
    if num_workers == 0:
        ds_tf = StreamingDataset(
            str(out_dir),
            shuffle=False,
            serializers={"jpeg": BytesSerializer()},
            transform=lambda pair: (len(pair[0]), pair[1], type(pair[0]) is bytes),
        )
        tf_items = list(ds_tf)
        assert len(tf_items) == 16
        assert all(is_bytes and nbytes > 0 for nbytes, _, is_bytes in tf_items)
        assert [lbl for _, lbl, _ in tf_items] == list(range(100, 116))

        # 3. Non-passthrough decoder reuses cached `raw_mmap_memoryview()` across shard boundaries
        dec = _ZeroCopyViewDecoder()
        ds_view = StreamingDataset(str(out_dir), shuffle=False, serializers={"jpeg": dec})
        view_items = list(ds_view)
        assert len(view_items) == 16
        assert len(dec.seen_types) == 16
        assert all(t is memoryview for t in dec.seen_types)
        assert [lbl for _, lbl in view_items] == list(range(100, 116))
        expected_lens = [len(_make_jpeg_bytes(i)) for i in range(16)]
        assert [nbytes for nbytes, _ in view_items] == expected_lens

        # 4. Flat `{"image", "label"}` schema with `BytesSerializer` on random access + streaming
        flat_dir = tmp_path / "flat_image_label"
        repo = DatasetRepo(str(flat_dir))
        jpegs = [_make_jpeg_bytes(i) for i in range(10)]
        repo.optimize(
            None,
            [
                {"image": jpegs[:5], "label": np.arange(5, dtype=np.int32)},
                {"image": jpegs[5:], "label": np.arange(5, 10, dtype=np.int32)},
            ],
            columnar_batches=True,
        )
        ds_flat = StreamingDataset(str(flat_dir), shuffle=False, serializers={"jpeg": BytesSerializer()})
        img0, lbl0 = ds_flat[0]
        assert type(img0) is bytes
        assert img0 == jpegs[0]
        assert lbl0 == 0
        dl_flat = StreamingDataLoader(ds_flat, batch_size=4, num_workers=0)
        flat_batches = list(dl_flat)
        assert [img for imgs, _ in flat_batches for img in imgs] == jpegs
        assert [int(x) for _, lbls in flat_batches for x in lbls.tolist()] == list(range(10))


def test_take_bytes_views_and_i64_and_into_edge_cases(tmp_path: Path) -> None:
    """Direct Rust binding tests for `take_bytes_views_and_i64` & `take_bytes_and_i64_into`."""
    from litdata import _litdata_rs as _rs

    chunk_dir = tmp_path / "bindings_edge"
    repo = DatasetRepo(str(chunk_dir))
    jpegs = [_make_jpeg_bytes(i) for i in range(8)]
    labels = np.arange(50, 58, dtype=np.int64)
    repo.optimize(None, [{"image": jpegs, "label": labels}], columnar_batches=True)

    chunk_files = list((chunk_dir / "chunks").rglob("*.ld2"))
    assert len(chunk_files) == 1
    chunk_path = chunk_files[0]
    reader = _rs.ChunkReaderV2.open_file(str(chunk_path))
    cmv = reader.raw_mmap_memoryview()
    assert isinstance(cmv, memoryview)

    # 1. Valid `chunk_mv` zero-copy views
    views, lbls = reader.take_bytes_views_and_i64("image", "label", [0, 3, 7], False, cmv)
    assert all(isinstance(v, memoryview) for v in views)
    assert [bytes(v) for v in views] == [jpegs[0], jpegs[3], jpegs[7]]
    assert lbls == [50, 53, 57]

    # 2. Mismatched `chunk_mv` falls back safely without reading foreign memory
    wrong_mv = memoryview(b"unrelated-buffer-contents")
    views_fb, lbls_fb = reader.take_bytes_views_and_i64("image", "label", [1, 2], False, wrong_mv)
    assert all(isinstance(v, memoryview) for v in views_fb)
    assert [bytes(v) for v in views_fb] == [jpegs[1], jpegs[2]]
    assert lbls_fb == [51, 52]

    # 3. `copy_bytes=True` returns owned `bytes`
    owned, lbls_c = reader.take_bytes_views_and_i64("image", "label", [4, 5], True, cmv)
    assert all(type(b) is bytes for b in owned)
    assert owned == [jpegs[4], jpegs[5]]
    assert lbls_c == [54, 55]

    # 4. `take_bytes_and_i64_into` writes int64 & int32 at dst_row_offset and never mutates on OOB error
    dst64 = np.full(6, -1, dtype=np.int64)
    out_b = reader.take_bytes_and_i64_into("image", "label", [2, 6], dst64.view(np.uint8), 2, 8)
    assert out_b == [jpegs[2], jpegs[6]]
    assert dst64.tolist() == [-1, -1, 52, 56, -1, -1]

    dst32 = np.full(4, -7, dtype=np.int32)
    out_b32 = reader.take_bytes_and_i64_into("image", "label", [0, 7], dst32.view(np.uint8), 1, 4)
    assert out_b32 == [jpegs[0], jpegs[7]]
    assert dst32.tolist() == [-7, 50, 57, -7]

    untouched = np.full(4, 999, dtype=np.int64)
    with pytest.raises(IndexError):
        reader.take_bytes_and_i64_into("image", "label", [0, 99], untouched.view(np.uint8), 0, 8)
    assert untouched.tolist() == [999, 999, 999, 999]

    # 5. Flip a byte inside the JPEG payload on disk -> stripe CRC32C MUST reject both fast paths!
    raw_bytes = bytearray(chunk_path.read_bytes())
    jpeg_pos = raw_bytes.find(jpegs[0])
    assert jpeg_pos > 64
    raw_bytes[jpeg_pos + 5] ^= 0xFF
    bad_path = tmp_path / "corrupt.ld2"
    bad_path.write_bytes(bytes(raw_bytes))
    bad_reader = _rs.ChunkReaderV2.open_file(str(bad_path))
    bad_cmv = bad_reader.raw_mmap_memoryview()
    with pytest.raises((ValueError, RuntimeError)):
        bad_reader.take_bytes_views_and_i64("image", "label", [0], False, bad_cmv)
    untouched2 = np.full(2, 777, dtype=np.int64)
    with pytest.raises((ValueError, RuntimeError)):
        bad_reader.take_bytes_and_i64_into("image", "label", [0], untouched2.view(np.uint8), 0, 8)
    assert untouched2.tolist() == [777, 777]
