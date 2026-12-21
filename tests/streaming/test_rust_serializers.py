# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Tests for High-ROI Rust serializer accelerations and LDV2 performance/correctness fixes."""

from __future__ import annotations

import io
import subprocess
import sys

import numpy as np
import pytest
import torch

from litdata._rust import get_rust_module
from litdata.ldv2 import DatasetRepo
from litdata.streaming.serializers import (
    GraphSerializer,
    JPEGArraySerializer,
    JPEGSerializer,
    JsonLeaf,
    JsonSerializer,
    NumpySerializer,
    TensorSerializer,
    _estimate_jpeg_quality,
    _jpeg_has_exif_app1,
    _nested_dumps_py,
)
from litdata.types import Graph

rs = get_rust_module()


def _make_jpeg_bytes(h: int, w: int, quality: int = 92, orientation: int | None = None) -> bytes:
    from PIL import Image

    rng = np.random.default_rng(1234 + h * 17 + w * 31 + (orientation or 0))
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    # Put asymmetric corner colors so every rotation/flip is uniquely distinguishable
    arr[: max(2, h // 4), : max(2, w // 4)] = [250, 10, 10]
    arr[-max(2, h // 4) :, : max(2, w // 4)] = [10, 250, 10]
    arr[: max(2, h // 4), -max(2, w // 4) :] = [10, 10, 250]
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(buf, format="JPEG", quality=quality, subsampling=0, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def test_rust_json_serializer_exact_wire_parity():
    ser = JsonSerializer()
    payloads = [
        None,
        True,
        False,
        0,
        -42,
        123456789012345,
        3.141592653589793,
        "hello 🌍 utf8",
        [],
        ["a", "b", "café"],
        [1, -2, 3, 2**62],
        [1.25, -2.5, 0.0],
        [True, False, True],
        {"k1": "v1", "nums": [1, 2, 3], "nested": {"ok": True, "empty": []}},
        [
            {"role": "system", "content": "you are helpful", "turn": 0, "score": 1.0, "ok": True, "meta": None},
            {"role": "user", "content": "hi", "turn": 1, "score": 0.5, "ok": False, "meta": None},
        ],
        [["nested"], ["lists", 1, True]],
        [1, "mixed", 3.5, None],
        2**80,  # out of i64 range -> JSON fallback
    ]
    for payload in payloads:
        rust_bytes, name = ser.serialize(JsonLeaf(payload))
        assert name == "json"
        py_bytes = _nested_dumps_py(payload)
        # Rust and Python binary payloads are byte-for-byte identical for all native binary tags
        if rust_bytes[0] != 0:
            assert rust_bytes == py_bytes, f"wire mismatch for {payload!r}"
        assert ser.deserialize(rust_bytes) == payload
        assert ser.deserialize(py_bytes) == payload

    # Legacy raw JSON payloads still decode (including leading whitespace \n and \t!)
    assert ser.deserialize(b'{"a":[1,2,3],"b":"ok"}') == {"a": [1, 2, 3], "b": "ok"}
    assert ser.deserialize(b'\n{"a": 1}') == {"a": 1}
    assert ser.deserialize(b'\t{"a": 1}') == {"a": 1}

    # Batch API round-trip (Rust-only)
    if rs is not None:
        batch_bytes = rs.nested_dumps_batch(payloads[:15])
        assert rs.nested_loads_batch(batch_bytes) == payloads[:15]


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_rust_jpeg_decode_all_8_exif_orientations(orientation: int):
    from PIL import Image, ImageOps

    # Deliberately non-square (48x32) so 90/270 deg rotations swap H and W
    raw = _make_jpeg_bytes(48, 32, quality=98, orientation=orientation)
    assert _jpeg_has_exif_app1(raw) is True
    if rs is not None:
        assert rs.jpeg_exif_orientation(raw) == orientation

    tensor = JPEGSerializer().deserialize(raw)
    assert tensor.dtype == torch.uint8
    assert tensor.ndim == 3
    assert tensor.shape[0] == 3

    # Reference via PIL ImageOps.exif_transpose
    pil_ref = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    ref_hwc = np.asarray(pil_ref)
    ref_chw = np.transpose(ref_hwc, (2, 0, 1))
    assert tuple(tensor.shape) == ref_chw.shape
    # Allow <=4 uint8 IDCT rounding difference between zune-jpeg SIMD and libjpeg
    diff = np.abs(tensor.numpy().astype(np.int16) - ref_chw.astype(np.int16))
    assert int(diff.max()) <= 4, f"EXIF orientation {orientation} max_diff={int(diff.max())}"
    assert float(diff.mean()) < 0.5, f"EXIF orientation {orientation} mean_diff={float(diff.mean())}"

    # HWC direct API matches too (Rust-only)
    if rs is not None:
        hwc_buf, h, w = rs.decode_jpeg_hwc(raw)
        hwc_arr = np.frombuffer(hwc_buf, dtype=np.uint8).reshape(h, w, 3)
        assert hwc_arr.shape == ref_hwc.shape
        hwc_diff = np.abs(hwc_arr.astype(np.int16) - ref_hwc.astype(np.int16))
        assert int(hwc_diff.max()) <= 4
        assert float(hwc_diff.mean()) < 0.5


def test_rust_jpeg_quality_and_parallel_array_and_batch():
    for q in (20, 50, 75, 85, 95, 100):
        raw = _make_jpeg_bytes(32, 32, quality=q)
        assert _estimate_jpeg_quality(raw) == q

    jpegs = [_make_jpeg_bytes(32 + i * 8, 40 + i * 4, quality=90) for i in range(6)]
    n_bytes = np.uint32(len(jpegs)).tobytes()
    sizes_bytes = np.array([len(b) for b in jpegs], dtype=np.uint32).tobytes()
    packed = n_bytes + sizes_bytes + b"".join(jpegs)

    decoded = JPEGArraySerializer().deserialize(packed)
    assert len(decoded) == 6
    for i, t in enumerate(decoded):
        assert t.dtype == torch.uint8
        assert tuple(t.shape) == (3, 32 + i * 8, 40 + i * 4)

    if rs is not None:
        batch_out = rs.decode_jpeg_batch_chw(jpegs)
        assert len(batch_out) == 6
        for i, (buf, h, w) in enumerate(batch_out):
            assert (h, w) == (32 + i * 8, 40 + i * 4)
            assert torch.equal(torch.frombuffer(buf, dtype=torch.uint8).reshape(3, h, w), decoded[i])


def test_rust_graph_tensor_numpy_serializers():
    t_ser = TensorSerializer()
    for shape in ((4, 5), (2, 3, 4), (0, 3), ()):
        t = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape)
        b, _ = t_ser.serialize(t)
        out = t_ser.deserialize(b)
        assert out.shape == t.shape
        assert out.dtype == t.dtype
        assert torch.equal(out, t)

    n_ser = NumpySerializer()
    arr = np.arange(24, dtype=np.int32).reshape(4, 6)
    b, _ = n_ser.serialize(arr)
    assert np.array_equal(n_ser.deserialize(b), arr)

    g = Graph(x=torch.ones(5, 3), edge_index=torch.tensor([[0, 1], [1, 2]]), y=torch.tensor([1]))
    g_bytes, name = GraphSerializer().serialize(g)
    assert name == "graph"
    g_out = GraphSerializer(allow_pickle=True).deserialize(g_bytes)
    assert torch.equal(g_out.x, g.x)
    assert torch.equal(g_out.edge_index, g.edge_index)


def test_ldv2_lazy_import_does_not_load_torch():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import litdata.ldv2; from litdata import DatasetRepo, col; "
            "assert 'torch' not in sys.modules, 'torch leaked!'; print('OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_cli_help_and_repo_help_without_torch():
    res_main = subprocess.run(
        [sys.executable, "-m", "litdata", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in res_main.stdout.lower()

    res_repo = subprocess.run(
        [sys.executable, "-m", "litdata", "repo", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in res_repo.stdout.lower()

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, litdata.__main__ as m; "
            "sys.argv = ['litdata', 'repo', '--help']; "
            "m.app(); "
            "assert 'torch' not in sys.modules, 'torch leaked during litdata repo --help!'; "
            "print('CLI_NO_TORCH_OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLI_NO_TORCH_OK" in proc.stdout


@pytest.mark.skipif(rs is None, reason="_litdata_rs not installed")
def test_ldv2_add_columns_preserves_float32_parallel_and_subset(tmp_path):
    repo = DatasetRepo(str(tmp_path / "repo"))
    rows_seed = [{"id": c * 16 + i, "val": float(np.float32(i / 15.0))} for c in range(4) for i in range(16)]
    repo.optimize(None, rows_seed, chunk_size=16, message="seed 4 chunks")
    main = repo.branch("main")

    # Parallel enricher returning np.float32 (must NOT silently widen to float64!)
    def enrich(batch):
        return {
            "score_f32": (batch["val"] * np.float32(2.0)).astype(np.float32),
            "emb_f32": np.stack([batch["val"], batch["val"] + np.float32(1.0)], axis=1).astype(np.float32),
        }

    snap = main.add_columns(enrich, input_columns=["val"], layer="scores", batch_size=8, max_workers=4)
    # Check stored schema logical_type_id is TYPE_F32, NOT TYPE_F64
    from litdata.ldv2.types import TYPE_F32, TYPE_FIXED_TENSOR

    by_name = {c["name"]: c for c in snap._root["schema"]["columns"]}
    assert by_name["score_f32"]["logical_type_id"] == TYPE_F32
    assert by_name["emb_f32"]["logical_type_id"] == TYPE_FIXED_TENSOR
    assert by_name["emb_f32"]["elem_dtype_id"] == TYPE_F32

    rows = list(snap.stream(columns=["id", "score_f32", "emb_f32"], shuffle=False))
    assert len(rows) == 64
    assert np.isclose(rows[5]["score_f32"], rows[5]["emb_f32"][0] * 2.0, atol=1e-6)

    # Subset backfill on chunk_indices=[1, 3] with replace=True preserves chunks 0 and 2
    def enrich_v2(batch):
        return {
            "score_f32": (batch["val"] * np.float32(10.0)).astype(np.float32),
            "emb_f32": np.stack([batch["val"], batch["val"] + np.float32(2.0)], axis=1).astype(np.float32),
        }

    snap2 = main.add_columns(
        enrich_v2,
        input_columns=["val"],
        layer="scores",
        batch_size=8,
        max_workers=2,
        replace=True,
        chunk_indices=[1, 3],
    )
    rows2 = list(snap2.stream(columns=["id", "score_f32"], shuffle=False))
    assert len(rows2) == 64
    # Chunk 0 unchanged (*2), Chunk 1 updated (*10)
    assert np.isclose(rows2[1]["score_f32"], rows[1]["score_f32"], atol=1e-5)
    assert np.isclose(rows2[17]["score_f32"], rows[17]["score_f32"] * 5.0, atol=1e-4)

    # Bug #2 regression: missing trailing-slash prefix returns empty in O(1) without scanning repo
    store = repo._get_store()
    assert store.list_prefix(".cas_probe/") == "[]"
    assert store.list_prefix("nonexistent/dir/") == "[]"
