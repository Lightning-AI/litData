# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Tests for zero-copy DLPack v0.8 / v1.0 export on Ldv2OwnedBuffer, Ldv2BufferSlice, and Ldv2DlpackView."""

from __future__ import annotations

import ctypes
import gc
import inspect
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from litdata._rust import get_rust_module
from litdata.ldv2 import DatasetRepo, col
from litdata.ldv2.stream import Ldv2StreamingDataset, _Ldv2StreamingDatasetBase
from litdata.ldv2.types import (
    TYPE_BF16,
    TYPE_BOOL,
    TYPE_COMPLEX64,
    TYPE_COMPLEX128,
    TYPE_F16,
    TYPE_F32,
    TYPE_F64,
    TYPE_FIXED_TENSOR,
    TYPE_FP4_E2M1,
    TYPE_FP8_E4M3FN,
    TYPE_FP8_E4M3FNUZ,
    TYPE_FP8_E5M2,
    TYPE_FP8_E5M2FNUZ,
    TYPE_FP8_E8M0,
    TYPE_I8,
    TYPE_I16,
    TYPE_I32,
    TYPE_I64,
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UTF8,
    RawTypedTensor,
    decode_dlpack_view,
    infer_and_pack_columns,
    to_dlpack_view,
)
from litdata.streaming.item_loader import TokensLoader

_rs = get_rust_module()
pytestmark = pytest.mark.skipif(_rs is None, reason="_litdata_rs extension not installed")
_TORCH_FROM_DLPACK_SUPPORTS_COPY = "copy" in inspect.signature(torch.from_dlpack).parameters
_NUMPY_DLPACK_WRITABLE = tuple(int(p) for p in np.__version__.split(".")[:2]) >= (2, 2)
_TORCH_SUPPORTS_FP8_DLPACK = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)
_FP8_TYPE_IDS = frozenset({TYPE_FP8_E4M3FN, TYPE_FP8_E5M2, TYPE_FP8_E4M3FNUZ, TYPE_FP8_E5M2FNUZ, TYPE_FP8_E8M0})


def _make_owned_buffer(raw: bytes, dtype_id: int = TYPE_U8, shape: list[int] | None = None) -> Any:
    """Create a real Rust Ldv2OwnedBuffer by round-tripping through ChunkReaderV2."""
    assert _rs is not None
    if shape is None:
        cols = [
            {
                "column_id": 0,
                "name": "x",
                "kind": "scalar",
                "logical_type_id": dtype_id,
                "data": raw,
            }
        ]
        num_rows = len(raw) if dtype_id == TYPE_U8 else 1
    else:
        num_rows = shape[0]
        inner = shape[1:]
        if inner:
            cols = [
                {
                    "column_id": 0,
                    "name": "x",
                    "kind": "fixed_tensor",
                    "elem_dtype_id": dtype_id,
                    "shape": inner,
                    "data": raw,
                }
            ]
        else:
            cols = [
                {
                    "column_id": 0,
                    "name": "x",
                    "kind": "scalar",
                    "logical_type_id": dtype_id,
                    "data": raw,
                }
            ]
    chunk_bytes, _ = _rs.ldv2_write_chunk(cols, json.dumps({"num_rows": num_rows}), None)
    reader = _rs.ChunkReaderV2.from_bytes(chunk_bytes)
    return reader.read_column("x")["data"]


def _buffer_base_ptr(buf: Any) -> int:
    """Read raw data address of an Ldv2OwnedBuffer / Ldv2BufferSlice without holding onto the view."""
    tmp = np.frombuffer(buf, dtype=np.uint8)
    addr = int(tmp.ctypes.data)
    del tmp
    return addr


def _capsule_name(cap: Any) -> bytes:
    """Inspect a Python PyCapsule's C name string without consuming it."""
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ctypes.py_object]
    get_name.restype = ctypes.c_char_p
    name = get_name(cap)
    assert name is not None
    return bytes(name)


def test_owned_buffer_untyped_dlpack_zero_copy_numpy_and_torch() -> None:
    payload = bytes(range(32))
    buf = _make_owned_buffer(payload)
    assert buf.__dlpack_device__() == (1, 0)
    base_ptr = _buffer_base_ptr(buf)

    arr = np.from_dlpack(buf)
    assert arr.dtype == np.uint8
    assert arr.shape == (32,)
    if _NUMPY_DLPACK_WRITABLE:
        assert arr.flags.writeable
    assert arr.ctypes.data == base_ptr
    np.testing.assert_array_equal(arr, np.arange(32, dtype=np.uint8))

    t = torch.from_dlpack(buf)
    assert t.dtype == torch.uint8
    assert tuple(t.shape) == (32,)
    assert t.data_ptr() == base_ptr

    # Mutating through a zero-copy DLPack view updates the underlying buffer in place.
    if _NUMPY_DLPACK_WRITABLE:
        arr[3] = 250
        assert int(t[3].item()) == 250
    else:
        t[3] = 250
        assert int(arr[3]) == 250

    # While writable DLPack views are live, tobytes() refuses to form an aliased &[u8].
    with pytest.raises(BufferError):
        buf.tobytes()

    del arr, t
    gc.collect()
    assert buf.tobytes()[3] == 250


@pytest.mark.parametrize(
    ("dtype_id", "np_dtype", "shape"),
    [
        (TYPE_BOOL, np.bool_, (2, 4)),
        (TYPE_I8, np.int8, (2, 4)),
        (TYPE_I16, np.int16, (2, 4)),
        (TYPE_I32, np.int32, (2, 4)),
        (TYPE_I64, np.int64, (2, 4)),
        (TYPE_U8, np.uint8, (2, 4)),
        (TYPE_U16, np.uint16, (2, 4)),
        (TYPE_U32, np.uint32, (2, 4)),
        (TYPE_U64, np.uint64, (2, 4)),
        (TYPE_F16, np.float16, (2, 4)),
        (TYPE_F32, np.float32, (2, 4)),
        (TYPE_F64, np.float64, (2, 4)),
        (TYPE_COMPLEX64, np.complex64, (2, 2)),
        (TYPE_COMPLEX128, np.complex128, (2, 2)),
    ],
)
def test_numpy_from_dlpack_typed_zero_copy_all_dtypes(
    dtype_id: int,
    np_dtype: Any,
    shape: tuple[int, ...],
) -> None:
    count = int(np.prod(shape))
    if np_dtype is np.bool_:
        src = np.array([i % 2 == 0 for i in range(count)], dtype=np.bool_).reshape(shape)
    elif np.issubdtype(np_dtype, np.complexfloating):
        src = (np.arange(count, dtype=np.float32) + 1j * np.arange(count, dtype=np.float32)).astype(np_dtype)
        src = src.reshape(shape)
    else:
        src = np.arange(count, dtype=np_dtype).reshape(shape)

    buf = _make_owned_buffer(src.tobytes())
    base_ptr = _buffer_base_ptr(buf)
    view = buf.view(dtype_id, shape)

    assert view.shape == shape
    assert view.dtype_id == dtype_id
    assert view.byte_offset == 0
    assert view.nbytes == src.nbytes
    assert view.readonly is False
    assert len(view) == shape[0]
    assert view.__dlpack_device__() == (1, 0)

    arr = np.from_dlpack(view)
    assert arr.dtype == np.dtype(np_dtype)
    assert arr.shape == shape
    if _NUMPY_DLPACK_WRITABLE:
        assert arr.flags.writeable
    assert arr.ctypes.data == base_ptr
    np.testing.assert_array_equal(arr, src)


_TORCH_DLPACK_CASES: list[tuple[int, torch.dtype]] = [
    (TYPE_BOOL, torch.bool),
    (TYPE_I8, torch.int8),
    (TYPE_I16, torch.int16),
    (TYPE_I32, torch.int32),
    (TYPE_I64, torch.int64),
    (TYPE_U8, torch.uint8),
    (TYPE_U16, torch.uint16),
    (TYPE_U32, torch.uint32),
    (TYPE_U64, torch.uint64),
    (TYPE_F16, torch.float16),
    (TYPE_BF16, torch.bfloat16),
    (TYPE_F32, torch.float32),
    (TYPE_F64, torch.float64),
    (TYPE_FP8_E4M3FN, torch.float8_e4m3fn),
    (TYPE_FP8_E5M2, torch.float8_e5m2),
    (TYPE_FP8_E4M3FNUZ, torch.float8_e4m3fnuz),
    (TYPE_FP8_E5M2FNUZ, torch.float8_e5m2fnuz),
    (TYPE_COMPLEX64, torch.complex64),
    (TYPE_COMPLEX128, torch.complex128),
]
if hasattr(torch, "float8_e8m0fnu"):
    _TORCH_DLPACK_CASES.append((TYPE_FP8_E8M0, torch.float8_e8m0fnu))


@pytest.mark.parametrize(("dtype_id", "torch_dtype"), _TORCH_DLPACK_CASES)
def test_torch_from_dlpack_typed_zero_copy_including_bf16_and_fp8(
    dtype_id: int,
    torch_dtype: torch.dtype,
) -> None:
    if dtype_id in _FP8_TYPE_IDS and not _TORCH_SUPPORTS_FP8_DLPACK:
        pytest.skip("PyTorch < 2.5 does not support DLPack v1.0 FP8 type codes")
    shape = (2, 3)
    fp8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if torch_dtype == torch.bool:
        src = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)
    elif fp8_e8m0 is not None and torch_dtype == fp8_e8m0:
        # E8M0 stores pure exponent bits (0..254); construct via raw uint8 view.
        src = torch.tensor([[127, 128, 129], [126, 130, 125]], dtype=torch.uint8).view(fp8_e8m0)
    elif torch_dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ):
        src = torch.tensor([[0.5, 1.0, -2.0], [3.5, -0.25, 4.0]], dtype=torch.float32).to(torch_dtype)
    elif torch_dtype in (torch.complex64, torch.complex128):
        src = torch.complex(
            torch.arange(6, dtype=torch.float32).reshape(shape),
            torch.arange(10, 16, dtype=torch.float32).reshape(shape),
        ).to(torch_dtype)
    else:
        src = torch.arange(6, dtype=torch.float32).reshape(shape).to(torch_dtype)

    raw = bytes(src.view(torch.uint8).reshape(-1).tolist())
    buf = _make_owned_buffer(raw)
    base_ptr = _buffer_base_ptr(buf)
    view = buf.view(dtype_id, shape)

    t = torch.from_dlpack(view)
    assert t.dtype == torch_dtype
    assert tuple(t.shape) == shape
    assert t.data_ptr() == base_ptr
    assert torch.equal(t.view(torch.uint8), src.view(torch.uint8))


def test_nonzero_byte_offset_scalar_and_empty_shapes() -> None:
    src = np.arange(12, dtype=np.float32)
    buf = _make_owned_buffer(src.tobytes())
    base_ptr = _buffer_base_ptr(buf)

    # Non-zero aligned byte_offset (skipping first 2 float32 elements = 8 bytes)
    v_off = buf.view(TYPE_F32, (2, 3), byte_offset=8)
    assert v_off.byte_offset == 8
    t_off = torch.from_dlpack(v_off)
    assert t_off.data_ptr() == base_ptr + 8
    np.testing.assert_array_equal(t_off.numpy(), src[2:8].reshape(2, 3))
    del t_off

    # 0-D scalar view
    v_scalar = buf.view(TYPE_F32, (), byte_offset=12)
    assert v_scalar.shape == ()
    with pytest.raises(TypeError, match="unsized"):
        len(v_scalar)
    t_scalar = torch.from_dlpack(v_scalar)
    assert tuple(t_scalar.shape) == ()
    assert t_scalar.data_ptr() == base_ptr + 12
    assert float(t_scalar.item()) == 3.0
    del t_scalar

    # 0-size tensor has NULL data pointer (data_ptr() == 0) per DLPack spec
    v_empty = buf.view(TYPE_F32, (2, 0, 3))
    assert v_empty.nbytes == 0
    t_empty = torch.from_dlpack(v_empty)
    assert tuple(t_empty.shape) == (2, 0, 3)
    assert t_empty.data_ptr() == 0
    a_empty = np.from_dlpack(v_empty)
    assert a_empty.shape == (2, 0, 3)
    del t_empty, a_empty


def test_lifetime_safety_after_buffer_and_view_gc_and_cross_thread_drop() -> None:
    expected = torch.linspace(-4.0, 4.0, 64, dtype=torch.bfloat16).reshape(8, 8)
    raw = bytes(expected.view(torch.uint8).reshape(-1).tolist())

    buf = _make_owned_buffer(raw)
    view = buf.view(TYPE_BF16, (8, 8))
    t = torch.from_dlpack(view)
    arr = np.from_dlpack(buf.view(TYPE_U16, (8, 8)))

    # Drop ALL Python producer handles and force full GC.
    del buf, view
    gc.collect()
    gc.collect()

    # Consumer tensors MUST remain 100% intact, readable, and writable.
    assert torch.equal(t, expected)
    np.testing.assert_array_equal(arr.view(np.uint8).reshape(-1), np.frombuffer(raw, dtype=np.uint8))
    t[0, 0] = 99.5
    assert float(t[0, 0].item()) == float(torch.tensor(99.5, dtype=torch.bfloat16).item())

    # Drop PyTorch tensor on a separate thread (exercising GIL-free deleter path).
    holder: list[Any] = [t]
    del t

    def _drop_on_worker() -> None:
        holder.clear()

    th = threading.Thread(target=_drop_on_worker)
    th.start()
    th.join()

    # NumPy array still keeps backing alive cleanly until dropped too.
    assert arr.shape == (8, 8)
    del arr
    gc.collect()


def test_unconsumed_capsule_destructor_releases_exports_zero_leak() -> None:
    buf = _make_owned_buffer(np.arange(16, dtype=np.float32).tobytes())
    view = buf.view(TYPE_F32, (4, 4))

    # Versioned v1.0 unconsumed capsule
    cap_v1 = view.__dlpack__(max_version=(1, 0))
    assert _capsule_name(cap_v1) == b"dltensor_versioned"
    # While unconsumed capsule holds a writable export, tobytes() must raise BufferError.
    with pytest.raises(BufferError):
        buf.tobytes()
    del cap_v1
    gc.collect()
    # Capsule destructor invoked deleter -> export count back to 0 -> tobytes() succeeds!
    assert len(buf.tobytes()) == 64

    # Legacy v0.8 unconsumed capsule (max_version=None and max_version=(0, 8))
    for mv in (None, (0, 8)):
        cap_v0 = view.__dlpack__(max_version=mv)
        assert _capsule_name(cap_v0) == b"dltensor"
        with pytest.raises(BufferError):
            buf.tobytes()
        del cap_v0
        gc.collect()
        assert len(buf.tobytes()) == 64


def test_dlpack_kwargs_copy_versions_device_and_stream_validation() -> None:
    src = np.arange(8, dtype=np.float32).reshape(2, 4)
    buf = _make_owned_buffer(src.tobytes())
    base_ptr = _buffer_base_ptr(buf)
    view = buf.view(TYPE_F32, (2, 4))

    # 1. copy=False -> zero-copy writable export; concurrent copy=True MUST raise BufferError (matching tobytes()).
    if _TORCH_FROM_DLPACK_SUPPORTS_COPY:
        t_zc = torch.from_dlpack(view, copy=False)
    else:
        t_zc = torch.from_dlpack(view.__dlpack__(max_version=None, copy=False))
    assert t_zc.data_ptr() == base_ptr

    with pytest.raises(BufferError):
        view.__dlpack__(max_version=(1, 0), copy=True)
    with pytest.raises(BufferError):
        np.from_dlpack(view, copy=True)
    if _TORCH_FROM_DLPACK_SUPPORTS_COPY:
        with pytest.raises(BufferError):
            torch.from_dlpack(view, copy=True)

    # Multiple concurrent writable zero-copy exports still succeed.
    a_zc = np.from_dlpack(view, copy=False)
    assert a_zc.ctypes.data == base_ptr

    del t_zc, a_zc
    gc.collect()

    # 2. After releasing writable views, copy=True succeeds and returns a 64-byte aligned independent copy.
    if _TORCH_FROM_DLPACK_SUPPORTS_COPY:
        t_cp = torch.from_dlpack(view, copy=True)
    else:
        t_cp = torch.from_dlpack(view.__dlpack__(max_version=None, copy=True))
    assert t_cp.data_ptr() != base_ptr
    assert t_cp.data_ptr() % 64 == 0
    np.testing.assert_array_equal(t_cp.numpy(), src)
    t_cp[0, 0] = -123.0
    assert np.frombuffer(buf.tobytes(), dtype=np.float32)[0] == 0.0

    a_cp = np.from_dlpack(view, copy=True)
    assert a_cp.ctypes.data != base_ptr
    assert a_cp.ctypes.data % 64 == 0
    np.testing.assert_array_equal(a_cp, src)
    del t_cp, a_cp
    gc.collect()

    # 3. copy=True MUST succeed concurrently with a live readonly=True zero-copy view.
    ro_view = buf.view(TYPE_F32, (2, 4), readonly=True)
    a_ro = np.from_dlpack(ro_view, copy=False)
    assert a_ro.ctypes.data == base_ptr
    assert a_ro.flags.writeable is False

    a_ro_cp = np.from_dlpack(ro_view, copy=True)
    assert a_ro_cp.ctypes.data != base_ptr
    assert a_ro_cp.ctypes.data % 64 == 0
    if _NUMPY_DLPACK_WRITABLE:
        assert a_ro_cp.flags.writeable is True
    np.testing.assert_array_equal(a_ro_cp, src)

    if _TORCH_FROM_DLPACK_SUPPORTS_COPY:
        t_ro_cp = torch.from_dlpack(ro_view, copy=True)
    else:
        t_ro_cp = torch.from_dlpack(ro_view.__dlpack__(max_version=None, copy=True))
    assert t_ro_cp.data_ptr() != base_ptr
    assert t_ro_cp.data_ptr() % 64 == 0
    np.testing.assert_array_equal(t_ro_cp.numpy(), src)

    del a_ro, a_ro_cp, t_ro_cp
    gc.collect()

    # Valid explicit CPU dl_device=(1, 0)
    cap_cpu = view.__dlpack__(dl_device=(1, 0), max_version=(1, 0))
    assert _capsule_name(cap_cpu) == b"dltensor_versioned"
    del cap_cpu

    # Unsupported dl_device -> BufferError
    with pytest.raises(BufferError, match="unsupported DLPack device"):
        view.__dlpack__(dl_device=(2, 0))
    with pytest.raises(BufferError, match="unsupported DLPack device"):
        view.__dlpack__(dl_device=(1, 1))

    # Non-None stream on CPU -> ValueError
    with pytest.raises(ValueError, match="stream=None"):
        view.__dlpack__(stream=1)

    # Negative max_version -> ValueError
    with pytest.raises(ValueError, match="max_version"):
        view.__dlpack__(max_version=(-1, 0))


def test_readonly_view_and_buffer_slice_dlpack_flags(tmp_path: Path) -> None:
    assert _rs is not None
    # 1. Read-only view on Ldv2OwnedBuffer
    src = np.arange(8, dtype=np.float32)
    buf = _make_owned_buffer(src.tobytes())
    base_ptr = _buffer_base_ptr(buf)
    ro_view = buf.view(TYPE_F32, (2, 4), readonly=True)
    assert ro_view.readonly is True

    # Legacy v0.8 without copy refuses read-only export (no READ_ONLY flag in v0.8).
    with pytest.raises(BufferError, match="read-only"):
        ro_view.__dlpack__(max_version=None)

    # Legacy v0.8 with copy=True succeeds (returns fresh writable copy).
    cap_cp = ro_view.__dlpack__(max_version=None, copy=True)
    assert _capsule_name(cap_cp) == b"dltensor"
    del cap_cp

    # Versioned v1.0 zero-copy propagates READ_ONLY flag cleanly to NumPy.
    arr_ro = np.from_dlpack(ro_view)
    assert arr_ro.ctypes.data == base_ptr
    assert arr_ro.flags.writeable is False
    # Concurrent reader (tobytes) allowed, concurrent writable export blocked.
    assert len(buf.tobytes()) == 32
    with pytest.raises(BufferError):
        np.frombuffer(buf, dtype=np.uint8)
    del arr_ro
    gc.collect()
    # Writable export works again once read-only DLPack tensor drops.
    assert np.frombuffer(buf, dtype=np.float32)[0] == 0.0

    # 2. Ldv2BufferSlice (immutable mmap-backed slice)
    raw_row = np.arange(8, dtype=np.float32).tobytes()
    _, cols, _ = infer_and_pack_columns({"blob": [raw_row, raw_row]}, {"blob": 1})
    chunk_path = tmp_path / "slice.ld2"
    _rs.ldv2_write_chunk_file(str(chunk_path), cols, json.dumps({"num_rows": 2, "align_4k": True}))
    reader = _rs.ChunkReaderV2.open_file(str(chunk_path))
    slices = reader.take_bytes_slices("blob", [0])
    assert slices is not None
    sl = slices[0]
    assert sl.__dlpack_device__() == (1, 0)
    sl_ptr = _buffer_base_ptr(sl)

    arr_u8 = np.from_dlpack(sl)
    assert arr_u8.dtype == np.uint8
    assert arr_u8.flags.writeable is False
    assert arr_u8.ctypes.data == sl_ptr

    # Copy works even for legacy v0.8 on Ldv2BufferSlice
    arr_cp = np.from_dlpack(sl, copy=True)
    if _NUMPY_DLPACK_WRITABLE:
        assert arr_cp.flags.writeable is True
    assert arr_cp.ctypes.data != sl_ptr
    assert bytes(arr_cp.tolist()) == raw_row

    with pytest.raises(BufferError, match="read-only"):
        sl.__dlpack__(max_version=None)

    with pytest.raises(ValueError, match="read-only"):
        to_dlpack_view(sl, TYPE_U8, readonly=False)


def test_view_bounds_alignment_overflow_and_dtype_errors() -> None:
    buf = _make_owned_buffer(bytes(16))

    with pytest.raises(ValueError, match="exceeds buffer length"):
        buf.view(TYPE_F32, (5,))
    with pytest.raises(ValueError, match="exceeds buffer length"):
        buf.view(TYPE_F32, (4,), byte_offset=4)
    with pytest.raises(ValueError, match="non-negative"):
        buf.view(TYPE_F32, (-1, 4))
    with pytest.raises(ValueError, match="aligned"):
        buf.view(TYPE_F32, (2,), byte_offset=2)
    with pytest.raises(ValueError, match="overflow"):
        buf.view(TYPE_F64, (1 << 62, 4))
    with pytest.raises(ValueError, match="unsupported"):
        buf.view(TYPE_UTF8, (4,))
    with pytest.raises(ValueError, match="unsupported"):
        buf.view(TYPE_FP4_E2M1, (4,))
    with pytest.raises(ValueError, match="unsupported"):
        buf.view(999, (4,))


def test_python_helpers_and_streaming_dataset_dlpack_end_to_end(tmp_path: Path) -> None:
    assert _rs is not None
    bf16_rows = torch.linspace(-2.0, 2.0, 16, dtype=torch.bfloat16).reshape(4, 4)
    fp8_rows = torch.tensor(
        [[0.5, 1.0, -1.5, 2.0], [0.25, -0.5, 3.0, -4.0], [1.5, 0.0, -2.0, 1.0], [2.5, -1.0, 0.5, -0.25]],
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    f32_rows = np.arange(16, dtype=np.float32).reshape(4, 4)
    i64_col = np.array([10, 20, 30, 40], dtype=np.int64)

    batch: dict[str, Any] = {
        "bf16": [RawTypedTensor(TYPE_BF16, (4,), bytes(bf16_rows[i].view(torch.uint8).tolist())) for i in range(4)],
        "fp8": [RawTypedTensor(TYPE_FP8_E4M3FN, (4,), bytes(fp8_rows[i].view(torch.uint8).tolist())) for i in range(4)],
        "f32": f32_rows,
        "id": i64_col,
    }

    # 1. Direct ChunkReaderV2 + decode_dlpack_view / to_dlpack_view
    _, cols, _ = infer_and_pack_columns(batch, {"bf16": 1, "fp8": 2, "f32": 3, "id": 4})
    chunk_path = tmp_path / "mixed.ld2"
    _rs.ldv2_write_chunk_file(str(chunk_path), cols, json.dumps({"num_rows": 4}))
    reader = _rs.ChunkReaderV2.open_file(str(chunk_path))

    raw_bf16 = reader.read_column("bf16")
    bf16_ptr = _buffer_base_ptr(raw_bf16["data"])
    t_bf16 = torch.from_dlpack(decode_dlpack_view(raw_bf16))
    assert t_bf16.dtype == torch.bfloat16
    assert tuple(t_bf16.shape) == (4, 4)
    assert t_bf16.data_ptr() == bf16_ptr
    assert torch.equal(t_bf16, bf16_rows)

    raw_fp8 = reader.read_column("fp8")
    fp8_ptr = _buffer_base_ptr(raw_fp8["data"])
    fp8_view = decode_dlpack_view(raw_fp8)
    assert fp8_view.dtype_id == TYPE_FP8_E4M3FN
    assert fp8_view.shape == (4, 4)
    if _TORCH_SUPPORTS_FP8_DLPACK:
        t_fp8 = torch.from_dlpack(fp8_view)
        assert t_fp8.dtype == torch.float8_e4m3fn
        assert tuple(t_fp8.shape) == (4, 4)
        assert t_fp8.data_ptr() == fp8_ptr
        assert torch.equal(t_fp8.view(torch.uint8), fp8_rows.view(torch.uint8))

    # to_dlpack_view with inferred 1-D shape
    raw_id = reader.read_column("id")
    id_ptr = _buffer_base_ptr(raw_id["data"])
    a_id = np.from_dlpack(to_dlpack_view(raw_id["data"], TYPE_I64))
    assert a_id.ctypes.data == id_ptr
    np.testing.assert_array_equal(a_id, i64_col)

    # 2. Ldv2StreamingDataset.read_chunk_columns_dlpack end-to-end
    repo = DatasetRepo(str(tmp_path / "repo"))
    rows = [{k: batch[k][i] for k in batch} for i in range(4)]
    repo.optimize(None, rows, chunk_size=4)
    ds = Ldv2StreamingDataset(repo)
    dlpack_ro = None if _TORCH_FROM_DLPACK_SUPPORTS_COPY else False
    views = ds.read_chunk_columns_dlpack(0, ["bf16", "fp8", "f32", "id"], readonly=dlpack_ro)
    if dlpack_ro is None:
        # Uncompressed unencrypted local chunks export directly as zero-copy read-only mmap slices.
        assert views["bf16"].readonly is True
        assert views["f32"].readonly is True
    assert torch.equal(torch.from_dlpack(views["bf16"]), bf16_rows)
    if _TORCH_SUPPORTS_FP8_DLPACK:
        assert torch.equal(torch.from_dlpack(views["fp8"]).view(torch.uint8), fp8_rows.view(torch.uint8))
    np.testing.assert_array_equal(np.from_dlpack(views["f32"]), f32_rows)
    np.testing.assert_array_equal(np.from_dlpack(views["id"]), i64_col)

    # Explicit readonly=False returns writable owned DLPack views (and matches exact values).
    rw_views = ds.read_chunk_columns_dlpack(0, ["f32", "id"], readonly=False)
    assert rw_views["f32"].readonly is False
    arr_rw = np.from_dlpack(rw_views["f32"])
    if _NUMPY_DLPACK_WRITABLE:
        assert arr_rw.flags.writeable is True
    np.testing.assert_array_equal(arr_rw, f32_rows)

    # Subset row_indices via read_chunk_columns_dlpack
    sub_views = ds.read_chunk_columns_dlpack(0, ["bf16", "id"], row_indices=[3, 1], readonly=dlpack_ro)
    assert torch.equal(torch.from_dlpack(sub_views["bf16"]), bf16_rows[[3, 1]])
    np.testing.assert_array_equal(np.from_dlpack(sub_views["id"]), np.array([40, 20], dtype=np.int64))


def test_read_chunk_columns_dlpack_dynamic_tokens_row_validation_and_prevalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = DatasetRepo(str(tmp_path / "dlpack_edge"))
    rows = [{"tokens": np.arange(i * 4, (i + 1) * 4, dtype=np.int32), "id": i, "text": f"row-{i}"} for i in range(4)]
    repo.optimize(None, rows, chunk_size=4)
    repo.branch("main").create_view("evens", where=(col("id") % 2) == 0)

    # 1. Explicit row_indices validation (negative and out-of-range -> IndexError) on unfiltered & filtered chunks
    ds_plain = Ldv2StreamingDataset(repo)
    with pytest.raises(IndexError, match="row_index"):
        ds_plain.read_chunk_columns_dlpack(0, ["id"], row_indices=[-1])
    with pytest.raises(IndexError, match="row_index"):
        ds_plain.read_chunk_columns_dlpack(0, ["id"], row_indices=[4])

    ds_view = Ldv2StreamingDataset(repo, view="evens")
    with pytest.raises(IndexError, match="row_index"):
        ds_view.read_chunk_columns_dlpack(0, ["id"], row_indices=[-1])
    with pytest.raises(IndexError, match="row_index"):
        ds_view.read_chunk_columns_dlpack(0, ["id"], row_indices=[2])
    sub_view_cols = ds_view.read_chunk_columns_dlpack(0, ["id"], row_indices=[1, 0])
    np.testing.assert_array_equal(np.from_dlpack(sub_view_cols["id"]), np.array([2, 0], dtype=np.int64))

    # 2. dynamic_tokens mode: respects snapshot view filter when no block subselection,
    #    and raises ValueError when block re-chunking subselection is active.
    ds_dyn_view = Ldv2StreamingDataset(
        repo,
        columns=["tokens"],
        view="evens",
        item_loader=TokensLoader(block_size=2),
    )
    dyn_meta = ds_dyn_view._ensure_chunk_index()
    assert dyn_meta.get("dynamic_tokens") is not None
    dyn_cols = ds_dyn_view.read_chunk_columns_dlpack(0, ["tokens"])
    np.testing.assert_array_equal(
        np.from_dlpack(dyn_cols["tokens"]),
        np.array([[0, 1, 2, 3], [8, 9, 10, 11]], dtype=np.int32),
    )
    with pytest.raises(IndexError, match="row_index"):
        ds_dyn_view.read_chunk_columns_dlpack(0, ["tokens"], row_indices=[-1])
    with pytest.raises(IndexError, match="row_index"):
        ds_dyn_view.read_chunk_columns_dlpack(0, ["tokens"], row_indices=[2])

    ds_dyn_sub = Ldv2StreamingDataset(
        repo,
        columns=["tokens"],
        item_loader=TokensLoader(block_size=2),
        subsample=0.5,
    )
    with pytest.raises(ValueError, match="dynamic_tokens block re-chunking mode"):
        ds_dyn_sub.read_chunk_columns_dlpack(0, ["tokens"])

    # 3. Pre-validation rejects unsupported columns BEFORE opening or invoking reader,
    #    and valid reads pass fast_py=False.
    ds_pre = Ldv2StreamingDataset(repo)
    called_open = False

    def _forbid_open(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called_open
        called_open = True
        raise AssertionError("reader should not be opened for unsupported DLPack columns")

    monkeypatch.setattr(ds_pre, "_get_open_reader_for_chunk", _forbid_open)
    with pytest.raises(ValueError, match="unsupported logical_type_id"):
        ds_pre.read_chunk_columns_dlpack(0, ["text"])
    assert not called_open

    # Also check TYPE_FIXED_TENSOR with unsupported elem_dtype_id (e.g. TYPE_FP4_E2M1)
    pre_meta = ds_pre._ensure_chunk_index()
    orig_tokens_schema = dict(pre_meta["schema_by_name"]["tokens"])
    monkeypatch.setitem(
        pre_meta["schema_by_name"],
        "tokens",
        {**orig_tokens_schema, "logical_type_id": TYPE_FIXED_TENSOR, "elem_dtype_id": TYPE_FP4_E2M1},
    )
    with pytest.raises(ValueError, match="unsupported elem_dtype_id"):
        ds_pre.read_chunk_columns_dlpack(0, ["tokens"])
    assert not called_open

    # Verify fast_py=False is passed on both read_columns and take_columns_rows
    seen_fast_py: list[tuple[str, bool]] = []
    ds_spy = Ldv2StreamingDataset(repo)
    real_get_reader = ds_spy._get_open_reader_for_chunk

    class _SpyReader:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def column_id_to_name(self) -> Any:
            return self._inner.column_id_to_name()

        def read_columns(self, names: Any, fast_py: bool = False) -> Any:
            seen_fast_py.append(("read_columns", fast_py))
            return self._inner.read_columns(names, fast_py=fast_py)

        def take_columns_rows(self, names: Any, rows_arg: Any, fast_py: bool = False) -> Any:
            seen_fast_py.append(("take_columns_rows", fast_py))
            return self._inner.take_columns_rows(names, rows_arg, fast_py=fast_py)

    monkeypatch.setattr(
        ds_spy,
        "_get_open_reader_for_chunk",
        lambda *a, **kw: _SpyReader(real_get_reader(*a, **kw)),
    )
    ds_spy.read_chunk_columns_dlpack(0, ["id"])
    ds_spy.read_chunk_columns_dlpack(0, ["id"], row_indices=[0, 2])
    assert seen_fast_py == [("read_columns", False), ("take_columns_rows", False)]


def test_wrap_token_block_dlpack_and_torch_tensor_handling() -> None:
    # 1. Existing torch.Tensor with torch_dtype=None MUST NOT be passed to np.from_dlpack()
    t_bf16 = torch.tensor([1.0, -2.5, 3.25], dtype=torch.bfloat16)
    wrapped_same = _Ldv2StreamingDatasetBase._wrap_token_block(t_bf16, None)
    assert wrapped_same is t_bf16

    # 2. Existing torch.Tensor with target torch_dtype respects bitcast vs .to()
    raw_bf16_i16 = t_bf16.view(torch.int16)
    wrapped_bitcast = _Ldv2StreamingDatasetBase._wrap_token_block(raw_bf16_i16, "bfloat16")
    assert wrapped_bitcast.dtype == torch.bfloat16
    assert wrapped_bitcast.data_ptr() == raw_bf16_i16.data_ptr()
    assert torch.equal(wrapped_bitcast, t_bf16)

    t_f32 = torch.tensor([1.0, -2.5, 3.25], dtype=torch.float32)
    wrapped_cast = _Ldv2StreamingDatasetBase._wrap_token_block(t_f32, "bfloat16")
    assert wrapped_cast.dtype == torch.bfloat16
    assert torch.equal(wrapped_cast, t_bf16)

    # 3. Ldv2DlpackView with torch_dtype=None yields zero-copy NumPy array
    arr_f32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    buf_f32 = _make_owned_buffer(arr_f32.tobytes())
    view_f32 = buf_f32.view(TYPE_F32, (3,))
    wrapped_np = _Ldv2StreamingDatasetBase._wrap_token_block(view_f32, None)
    assert isinstance(wrapped_np, np.ndarray)
    assert wrapped_np.ctypes.data == _buffer_base_ptr(buf_f32)
    np.testing.assert_array_equal(wrapped_np, arr_f32)
    del wrapped_np

    # 4. Ldv2DlpackView (uint16 raw bf16 bits) + torch_dtype="bfloat16" -> zero-copy view(bfloat16)
    raw_bf16_bytes = bytes(t_bf16.view(torch.uint8).tolist())
    buf_u16 = _make_owned_buffer(raw_bf16_bytes)
    u16_ptr = _buffer_base_ptr(buf_u16)
    wrapped_v_bf16 = _Ldv2StreamingDatasetBase._wrap_token_block(buf_u16.view(TYPE_U16, (3,)), "bfloat16")
    assert wrapped_v_bf16.dtype == torch.bfloat16
    assert wrapped_v_bf16.data_ptr() == u16_ptr
    assert torch.equal(wrapped_v_bf16, t_bf16)

    # 5. Ldv2DlpackView (float16) + torch_dtype="bfloat16" -> value cast .to(bfloat16), NOT bitcast
    arr_f16 = np.array([1.0, -2.5, 3.25], dtype=np.float16)
    buf_f16 = _make_owned_buffer(arr_f16.tobytes())
    wrapped_f16_to_bf16 = _Ldv2StreamingDatasetBase._wrap_token_block(buf_f16.view(TYPE_F16, (3,)), "bfloat16")
    assert wrapped_f16_to_bf16.dtype == torch.bfloat16
    assert torch.equal(wrapped_f16_to_bf16, t_bf16)

    # 6. Ldv2DlpackView (int32) + torch_dtype="int64" -> value cast .to(int64)
    arr_i32 = np.array([7, 8, 9], dtype=np.int32)
    buf_i32 = _make_owned_buffer(arr_i32.tobytes())
    wrapped_i64 = _Ldv2StreamingDatasetBase._wrap_token_block(buf_i32.view(TYPE_I32, (3,)), "int64")
    assert wrapped_i64.dtype == torch.int64
    assert torch.equal(wrapped_i64, torch.tensor([7, 8, 9], dtype=torch.int64))

    # 7. Ldv2DlpackView (native bf16) + torch_dtype="bfloat16" -> zero-copy unchanged dtype
    buf_bf16 = _make_owned_buffer(raw_bf16_bytes)
    bf16_ptr = _buffer_base_ptr(buf_bf16)
    wrapped_native_bf16 = _Ldv2StreamingDatasetBase._wrap_token_block(buf_bf16.view(TYPE_BF16, (3,)), "bfloat16")
    assert wrapped_native_bf16.dtype == torch.bfloat16
    assert wrapped_native_bf16.data_ptr() == bf16_ptr
    assert torch.equal(wrapped_native_bf16, t_bf16)


def test_to_dlpack_view_rejects_non_ldv2_buffers() -> None:
    class _FakeViewObj:
        def view(self, *_args: Any) -> Any:
            return None

    with pytest.raises(TypeError, match="Ldv2OwnedBuffer or Ldv2BufferSlice"):
        to_dlpack_view(np.zeros(4, dtype=np.float32), TYPE_F32)
    with pytest.raises(TypeError, match="Ldv2OwnedBuffer or Ldv2BufferSlice"):
        to_dlpack_view(torch.zeros(4, dtype=torch.float32), TYPE_F32)
    with pytest.raises(TypeError, match="Ldv2OwnedBuffer or Ldv2BufferSlice"):
        to_dlpack_view(b"0123", TYPE_U8)
    with pytest.raises(TypeError, match="Ldv2OwnedBuffer or Ldv2BufferSlice"):
        to_dlpack_view(_FakeViewObj(), TYPE_U8, shape=(1,))


def test_zero_eager_torch_import_on_dlpack_modules() -> None:
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    script = (
        "import sys; "
        "import litdata.ldv2.types; "
        "import litdata.ldv2.stream; "
        "assert 'torch' not in sys.modules, 'torch must not be imported eagerly'"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
