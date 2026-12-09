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
"""Zero-copy shared-memory IPC transport for LitData powered by ``iceoryx2``.

This module bypasses Python pickle + POSIX pipe copies in ``multiprocessing.Queue`` by
packing PyTree batches directly into 64-byte-aligned ``iceoryx2`` shared-memory slices:

* **Producer (worker process)**: single-pass tree walk computes exact byte size, loans an
  ``iceoryx2`` slice of that size, and writes compact metadata plus raw buffer leaves
  (``bytes``, ``bytearray``, ``memoryview``, ``numpy.ndarray``, CPU ``torch.Tensor``)
  directly into shared memory with a single C-level copy and zero intermediate buffer
  concatenation.
* **Consumer (main process)**:
  - ``zero_copy=False``: drop-in 100% compatible standard Python ``bytes``, owned
    ``np.ndarray``, and owned ``torch.Tensor`` copies, immediately releasing the SHM loan.
  - ``zero_copy=True``: returns zero-copy ``memoryview`` / ``np.ndarray`` /
    ``torch.Tensor`` views backed directly by the ``iceoryx2`` ``Sample``. Ownership is
    tracked automatically via Python's buffer protocol (PEP 688 ``__buffer__``) so the
    underlying SHM slot is released deterministically once all derived views are dropped.

Fork-safety note:
    ``iceoryx2`` Rust nodes are **not** fork-safe once initialized. Always construct
    :class:`Iceoryx2WorkerTransport` / :class:`ChannelConfig` (pure Python configs) before
    starting workers, and call ``open_consumer()`` / ``Iceoryx2SPSCChannel.from_config()``
    strictly **after** ``fork()`` (or use the ``'spawn'`` multiprocessing start method).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import os
import struct
import sys
import threading
import time
import traceback
import uuid
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

try:
    import msgpack
except ImportError:  # pragma: no cover
    msgpack = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import iceoryx2 as iox2
except ImportError:  # pragma: no cover
    iox2 = None

__all__ = [
    "ChannelClosedError",
    "ChannelConfig",
    "EndOfStream",
    "Iceoryx2RolloutChannel",
    "Iceoryx2RolloutPublisher",
    "Iceoryx2RolloutSubscriber",
    "Iceoryx2SPSCChannel",
    "Iceoryx2WorkerTransport",
    "ShmSampleLease",
    "WorkerRemoteError",
    "is_iceoryx2_available",
    "pack_pytree_into_buffer",
    "pack_pytree_into_shm",
    "unpack_pytree_from_buffer",
    "unpack_pytree_from_sample",
]

# ---------------------------------------------------------------------------
# Frame wire format constants
# ---------------------------------------------------------------------------

_FRAME_MAGIC = b"LDX2"
_FRAME_VERSION = 1
_ALIGN = 64
_ALIGN_MASK = _ALIGN - 1

# Frame kinds (uint8)
_FRAME_PYTREE = 0
_FRAME_FAST_TORCH = 1
_FRAME_FAST_NDARRAY = 2
_FRAME_FAST_BYTES = 3
_FRAME_FAST_BYTEARRAY = 4
_FRAME_FAST_MEMORYVIEW = 5
_FRAME_EOF = 6
_FRAME_ERROR = 7

# 24-byte fixed header: magic(4s), version(B), kind(B), flags(H), meta_len(I), data_offset(I), data_len(Q)
_HEADER_STRUCT = struct.Struct("<4sBBHIIQ")
_HEADER_SIZE = _HEADER_STRUCT.size  # 24 bytes

# Fast-path tensor/ndarray sub-header: dtype_id(B), ndim(B), dtype_str_len(H) + dtype_str + ndim * uint64 shape
_ARRAY_META_STRUCT = struct.Struct("<BBH")

# Msgpack ExtType codes
_EXT_BYTES = 1
_EXT_BYTEARRAY = 2
_EXT_MEMORYVIEW = 3
_EXT_NDARRAY = 4
_EXT_TORCH = 5
_EXT_TUPLE = 6
_EXT_BIGINT = 7

_PACK_QQ = struct.Struct("<QQ").pack
_UNPACK_QQ = struct.Struct("<QQ").unpack
_PACK_QQBBH = struct.Struct("<QQBBH").pack
_UNPACK_QQBBH = struct.Struct("<QQBBH").unpack_from

# Event IDs for notification / reverse ACK channels
_EVENT_SPACE_AVAILABLE = 1
_EVENT_EOF_ACK = 2
_EVENT_CONSUMER_CLOSED = 3

# ---------------------------------------------------------------------------
# Low-level CPython buffer & memory helpers
# ---------------------------------------------------------------------------

_PyBUF_READ = 0x100
_PyBUF_WRITE = 0x200

_PyMemoryView_FromMemory_fn = getattr(ctypes.pythonapi, "PyMemoryView_FromMemory", None)
if _PyMemoryView_FromMemory_fn is not None:
    _PyMemoryView_FromMemory_fn.restype = ctypes.py_object
    _PyMemoryView_FromMemory_fn.argtypes = (ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int)


def _PyMemoryView_FromMemory(ptr: int, size: int, flags: int) -> memoryview:
    if _PyMemoryView_FromMemory_fn is None:
        raise RuntimeError("CPython PyMemoryView_FromMemory C API is unavailable on this Python runtime.")
    return _PyMemoryView_FromMemory_fn(ptr, size, flags)


_MEMMOVE = ctypes.memmove
_STRING_AT = ctypes.string_at

# Process-level fork-safety tracking (guarded for free-threaded Python 3.14t)
_IOX2_INIT_LOCK = threading.Lock()
_FIRST_NODE_PID: int | None = None
_LOG_LEVEL_CONFIGURED: bool = False

# ---------------------------------------------------------------------------
# Compact dtype tables (NumPy & PyTorch)
# ---------------------------------------------------------------------------

_NP_DTYPE_LIST: tuple[np.dtype[Any], ...] = (
    np.dtype("uint8"),
    np.dtype("int8"),
    np.dtype("uint16"),
    np.dtype("int16"),
    np.dtype("uint32"),
    np.dtype("int32"),
    np.dtype("uint64"),
    np.dtype("int64"),
    np.dtype("float16"),
    np.dtype("float32"),
    np.dtype("float64"),
    np.dtype("bool"),
    np.dtype("complex64"),
    np.dtype("complex128"),
)
_NP_DTYPE_TO_ID: dict[np.dtype[Any], int] = {dt: i for i, dt in enumerate(_NP_DTYPE_LIST)}
_NP_DTYPE_CUSTOM_ID = 255

# Permanent wire IDs for PyTorch dtypes (independent of torch version feature set).
_TORCH_WIRE_DTYPES: tuple[tuple[int, str], ...] = (
    (0, "uint8"),
    (1, "int8"),
    (2, "uint16"),
    (3, "int16"),
    (4, "uint32"),
    (5, "int32"),
    (6, "uint64"),
    (7, "int64"),
    (8, "float16"),
    (9, "bfloat16"),
    (10, "float32"),
    (11, "float64"),
    (12, "bool"),
    (13, "complex64"),
    (14, "complex128"),
    (15, "float8_e4m3fn"),
    (16, "float8_e5m2"),
)
_TORCH_ID_TO_DTYPE: dict[int, Any] = {}
_TORCH_DTYPE_TO_ID: dict[Any, int] = {}
if torch is not None:
    for _wire_id, _dtype_name in _TORCH_WIRE_DTYPES:
        _dt = getattr(torch, _dtype_name, None)
        if _dt is not None:
            _TORCH_ID_TO_DTYPE[_wire_id] = _dt
            _TORCH_DTYPE_TO_ID[_dt] = _wire_id

_PRIMITIVE_TYPES = frozenset((str, int, float, bool, type(None)))

# ---------------------------------------------------------------------------
# Exceptions & sentinels
# ---------------------------------------------------------------------------


class _EndOfStreamType:
    """Singleton sentinel returned when a channel has cleanly reached EOF."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "EndOfStream"


EndOfStream = _EndOfStreamType()


class ChannelClosedError(RuntimeError):
    """Raised when an operation targets a closed or disconnected iceoryx2 channel."""


class WorkerRemoteError(RuntimeError):
    """Raised on the consumer when a remote producer sends an error control frame."""


# ---------------------------------------------------------------------------
# Availability & iceoryx2 node helpers
# ---------------------------------------------------------------------------


def is_iceoryx2_available() -> bool:
    """Return ``True`` if both ``iceoryx2`` and ``msgpack`` are importable."""
    return iox2 is not None and msgpack is not None


def _require_msgpack() -> Any:
    if msgpack is None:
        raise ImportError("msgpack is required for LitData iceoryx2 PyTree encoding (`pip install msgpack`).")
    return msgpack


def _require_iox2() -> Any:
    if iox2 is None:
        raise ImportError("iceoryx2 is required for Iceoryx2 transport (`pip install iceoryx2`).")
    return iox2


def _configure_iox2_logging() -> None:
    global _LOG_LEVEL_CONFIGURED
    if _LOG_LEVEL_CONFIGURED or iox2 is None:
        return
    with _IOX2_INIT_LOCK:
        if _LOG_LEVEL_CONFIGURED or iox2 is None:
            return
        level_name = os.environ.get("LITDATA_IOX2_LOG_LEVEL", "Error").lower()
        level_map = {
            "trace": iox2.LogLevel.Trace,
            "debug": iox2.LogLevel.Debug,
            "info": iox2.LogLevel.Info,
            "warn": iox2.LogLevel.Warn,
            "warning": iox2.LogLevel.Warn,
            "error": iox2.LogLevel.Error,
            "fatal": iox2.LogLevel.Fatal,
        }
        iox2.set_log_level(level_map.get(level_name, iox2.LogLevel.Error))
        _LOG_LEVEL_CONFIGURED = True


def _create_iox2_node() -> Any:
    """Create a fresh ``iceoryx2`` IPC node with signal handling disabled and fork-safety check."""
    global _FIRST_NODE_PID
    mod = _require_iox2()
    _configure_iox2_logging()
    pid = os.getpid()
    with _IOX2_INIT_LOCK:
        if _FIRST_NODE_PID is None:
            _FIRST_NODE_PID = pid
        elif pid != _FIRST_NODE_PID:
            raise RuntimeError(
                "Detected iceoryx2 Node creation in a forked child process after the parent process "
                f"(pid={_FIRST_NODE_PID}) already initialized iceoryx2. iceoryx2 is NOT fork-safe once "
                "a Node has been created. Start worker processes BEFORE calling open_consumer(), or use "
                "the 'spawn' multiprocessing start method."
            )
    cfg = mod.config.default()
    return (
        mod.NodeBuilder.new()
        .config(cfg)
        .signal_handling_mode(mod.SignalHandlingMode.Disabled)
        .create(mod.ServiceType.Ipc)
    )


def _resolve_allocation_strategy(strategy: str) -> Any:
    mod = _require_iox2()
    key = strategy.lower().replace("-", "_")
    mapping = {
        "power_of_two": mod.AllocationStrategy.PowerOfTwo,
        "poweroftwo": mod.AllocationStrategy.PowerOfTwo,
        "best_fit": mod.AllocationStrategy.BestFit,
        "bestfit": mod.AllocationStrategy.BestFit,
        "static": mod.AllocationStrategy.Static,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported allocation_strategy={strategy!r}; expected 'power_of_two', 'best_fit', or 'static'."
        )
    return mapping[key]


def _align_up(value: int) -> int:
    return (value + _ALIGN_MASK) & ~_ALIGN_MASK


def _generate_run_id() -> str:
    return f"p{os.getpid():x}_{uuid.uuid4().hex[:10]}"


def _open_or_create_retry(fn: Callable[[], Any], attempts: int = 8, delay_s: float = 0.002) -> Any:
    """Retry transient concurrent ``open_or_create`` races when workers start simultaneously."""
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(delay_s * (attempt + 1))
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Zero-copy SHM Sample ownership via PEP 688 (__buffer__)
# ---------------------------------------------------------------------------


class ShmSampleLease:
    """Refcounted owner keeping an ``iceoryx2`` ``Sample`` alive while zero-copy views exist.

    Implements Python's PEP 688 ``__buffer__`` / ``__release_buffer__`` protocol on
    Python 3.12+ (and an ``__array_interface__`` bridge on Python 3.10–3.11) so any
    ``memoryview``, slice, ``np.frombuffer`` array, or ``torch.frombuffer`` tensor
    created from this lease holds a strong reference to ``self`` and releases the
    underlying SHM sample deterministically once the last derived view is dropped.
    """

    __slots__ = ("_sample", "_ptr", "_nbytes", "_allow_writable", "_owner_pid", "_lock", "_exports", "__weakref__")

    def __init__(self, sample: Any, ptr: int, nbytes: int, *, allow_writable: bool = True) -> None:
        self._sample: Any = sample
        self._ptr: int = ptr
        self._nbytes: int = nbytes
        self._allow_writable: bool = bool(allow_writable)
        self._owner_pid: int = os.getpid()
        self._lock = threading.Lock()
        self._exports: int = 0

    @property
    def released(self) -> bool:
        return self._sample is None

    def _acquire_export(self, *, writable: bool) -> memoryview:
        with self._lock:
            if self._sample is None:
                raise ValueError("Cannot acquire buffer from an already-released ShmSampleLease.")
            if writable and not self._allow_writable:
                raise ValueError("Cannot acquire writable view on a shared multi-subscriber ShmSampleLease.")
            if self._nbytes == 0:
                mv = memoryview(b"")
            else:
                mv = _PyMemoryView_FromMemory(self._ptr, self._nbytes, _PyBUF_WRITE if writable else _PyBUF_READ)
            self._exports += 1
            return mv

    def _release_export(self) -> None:
        with self._lock:
            if self._exports > 0:
                self._exports -= 1

    def __buffer__(self, flags: int) -> memoryview:
        return self._acquire_export(writable=False)

    def __release_buffer__(self, view: memoryview) -> None:
        view.release()
        self._release_export()

    def as_memoryview(self, *, writable: bool = False) -> memoryview:
        """Return a read-only or writable ``memoryview`` backed by this lease across Python 3.10–3.14t."""
        if writable and not self._allow_writable:
            writable = False
        if sys.version_info >= (3, 12):
            return memoryview(_WritableLeaseProxy(self)) if writable else memoryview(self)
        # Python 3.10 / 3.11 fallback: NumPy's __array_interface__ retains arr.base -> proxy -> lease.
        if self._nbytes == 0:
            with self._lock:
                if self._sample is None:
                    raise ValueError("Cannot acquire buffer from an already-released ShmSampleLease.")
            return memoryview(b"")
        proxy = _LeaseArrayInterface(self, writable=writable)
        arr: Any = np.asarray(proxy)
        return memoryview(arr)

    def writable_view(self) -> memoryview:
        """Return a writable (or read-only if multi-subscriber) ``memoryview`` tied to this lease."""
        return self.as_memoryview(writable=self._allow_writable)

    def release(self) -> None:
        """Explicitly return the loaned ``iceoryx2`` ``Sample`` to the publisher pool."""
        if os.getpid() != self._owner_pid:
            self._sample = None
            return
        with self._lock:
            if self._exports > 0:
                raise BufferError(
                    f"Cannot release ShmSampleLease while {self._exports} zero-copy view(s) are still exported."
                )
            sample = self._sample
            self._sample = None
        if sample is not None:
            sample.delete()

    def __enter__(self) -> ShmSampleLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def __del__(self) -> None:
        if os.getpid() != getattr(self, "_owner_pid", -1):
            self._sample = None
            return
        sample = getattr(self, "_sample", None)
        self._sample = None
        if sample is not None:
            with contextlib.suppress(Exception):
                sample.delete()


class _WritableLeaseProxy:
    """Internal PEP 688 writable buffer proxy retaining a strong ref to :class:`ShmSampleLease`."""

    __slots__ = ("_lease",)

    def __init__(self, lease: ShmSampleLease) -> None:
        self._lease = lease

    def __buffer__(self, flags: int) -> memoryview:
        return self._lease._acquire_export(writable=True)

    def __release_buffer__(self, view: memoryview) -> None:
        view.release()
        self._lease._release_export()


class _LeaseArrayInterface:
    """Python 3.10–3.11 zero-copy buffer owner via NumPy's ``__array_interface__``."""

    __slots__ = ("_lease", "_writable", "_acquired")

    def __init__(self, lease: ShmSampleLease, *, writable: bool) -> None:
        self._lease = lease
        self._writable = writable
        self._acquired = False
        with lease._lock:
            if lease._sample is None:
                raise ValueError("Cannot acquire buffer from an already-released ShmSampleLease.")
            lease._exports += 1
            self._acquired = True

    @property
    def __array_interface__(self) -> dict[str, Any]:
        return {
            "shape": (self._lease._nbytes,),
            "typestr": "|u1",
            "data": (self._lease._ptr, not self._writable),
            "version": 3,
        }

    def __del__(self) -> None:
        if getattr(self, "_acquired", False):
            self._acquired = False
            self._lease._release_export()


# ---------------------------------------------------------------------------
# Single-pass PyTree binary encoder / decoder
# ---------------------------------------------------------------------------

# Leaf entry: (kind_tag, source_obj_or_ptr_pair, rel_offset, nbytes)
# kind_tag: 0 = Python buffer (bytes/bytearray/memoryview), 1 = (raw_ptr, keepalive_obj)
_LEAF_PYBUF = 0
_LEAF_PTR = 1


def _encode_shape_meta(dtype_id: int, shape: tuple[int, ...], dtype_str: bytes = b"") -> bytes:
    header = _ARRAY_META_STRUCT.pack(dtype_id, len(shape), len(dtype_str))
    if not shape and not dtype_str:
        return header
    shape_bytes = struct.pack(f"<{len(shape)}Q", *shape) if shape else b""
    return header + dtype_str + shape_bytes


def _validate_numpy_dtype(dt: np.dtype[Any]) -> None:
    if dt.hasobject or dt.kind == "T" or dt.fields is not None or dt.subdtype is not None:
        raise TypeError(
            f"Unsupported numpy.ndarray dtype for iceoryx2 shared-memory packing: {dt!r} "
            "(object, StringDType, structured, and subarray dtypes cannot be shared as raw bytes)."
        )


def _decode_shape_meta(
    buf: bytes | memoryview, offset: int = 0, limit: int | None = None
) -> tuple[int, tuple[int, ...], bytes]:
    end = len(buf) if limit is None else limit
    if offset < 0 or offset + _ARRAY_META_STRUCT.size > end:
        raise ValueError("Corrupted frame: truncated array metadata header.")
    dtype_id, ndim, dtype_str_len = _ARRAY_META_STRUCT.unpack_from(buf, offset)
    pos = offset + _ARRAY_META_STRUCT.size
    if pos + dtype_str_len + ndim * 8 > end:
        raise ValueError("Corrupted frame: truncated array dtype/shape metadata.")
    dtype_str = bytes(buf[pos : pos + dtype_str_len]) if dtype_str_len else b""
    pos += dtype_str_len
    shape = struct.unpack_from(f"<{ndim}Q", buf, pos) if ndim else ()
    return dtype_id, shape, dtype_str


def _encode_ndarray_ext(arr: np.ndarray[Any, Any], leaves: list[tuple[int, Any, int, int]], cur_off: list[int]) -> Any:
    mp = _require_msgpack()
    _validate_numpy_dtype(arr.dtype)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    nbytes = arr.nbytes
    off = cur_off[0]
    if nbytes:
        cur_off[0] = _align_up(off + nbytes)
        src_ptr = int(arr.__array_interface__["data"][0])
        leaves.append((_LEAF_PTR, (src_ptr, arr), off, nbytes))
    dt_id = _NP_DTYPE_TO_ID.get(arr.dtype, _NP_DTYPE_CUSTOM_ID)
    dt_str = b"" if dt_id != _NP_DTYPE_CUSTOM_ID else arr.dtype.str.encode("ascii")
    shape = arr.shape
    payload = _PACK_QQBBH(off, nbytes, dt_id, len(shape), len(dt_str))
    if dt_str:
        payload += dt_str
    if shape:
        payload += struct.pack(f"<{len(shape)}Q", *shape)
    return mp.ExtType(_EXT_NDARRAY, payload)


def _prepare_cpu_tensor(ten: Any) -> Any:
    if ten.device.type != "cpu":
        raise TypeError(f"Only CPU torch.Tensor objects can be packed into CPU shared memory (got {ten.device}).")
    if torch is not None and ten.layout != torch.strided:
        raise TypeError(f"Only strided CPU torch.Tensor objects can be packed into shared memory (got {ten.layout}).")
    if ten.is_conj():
        ten = ten.resolve_conj()
    if ten.is_neg():
        ten = ten.resolve_neg()
    if not ten.is_contiguous():
        ten = ten.contiguous()
    return ten


def _encode_torch_ext(ten: Any, leaves: list[tuple[int, Any, int, int]], cur_off: list[int]) -> Any:
    mp = _require_msgpack()
    ten = _prepare_cpu_tensor(ten)
    dt_id = _TORCH_DTYPE_TO_ID.get(ten.dtype)
    if dt_id is None:
        raise TypeError(f"Unsupported torch.Tensor dtype for iceoryx2 packing: {ten.dtype}")
    nbytes = ten.numel() * ten.element_size()
    off = cur_off[0]
    if nbytes:
        cur_off[0] = _align_up(off + nbytes)
        leaves.append((_LEAF_PTR, (int(ten.data_ptr()), ten), off, nbytes))
    shape = tuple(ten.shape)
    payload = _PACK_QQBBH(off, nbytes, dt_id, len(shape), 0)
    if shape:
        payload += struct.pack(f"<{len(shape)}Q", *shape)
    return mp.ExtType(_EXT_TORCH, payload)


def _normalize_memoryview(mv: memoryview) -> memoryview:
    if mv.nbytes == 0:
        return memoryview(b"")
    if mv.c_contiguous and mv.format == "B" and mv.ndim == 1:
        return mv
    if mv.c_contiguous:
        return mv.cast("B")
    return memoryview(mv.tobytes())


def _walk_pytree(obj: Any, leaves: list[tuple[int, Any, int, int]], cur_off: list[int]) -> Any:
    """Single-pass recursive encoder: builds msgpack skeleton while collecting raw buffer leaves."""
    t = type(obj)
    if t in _PRIMITIVE_TYPES:
        if t is int and (obj < -(1 << 63) or obj >= (1 << 64)):
            mp = _require_msgpack()
            byte_len = (obj.bit_length() + 8) // 8
            return mp.ExtType(_EXT_BIGINT, obj.to_bytes(byte_len, "little", signed=True))
        return obj

    if t is list:
        return [_walk_pytree(x, leaves, cur_off) for x in obj]

    if t is dict:
        return {_walk_pytree(k, leaves, cur_off): _walk_pytree(v, leaves, cur_off) for k, v in obj.items()}

    mp = _require_msgpack()

    if t is bytes:
        n = len(obj)
        off = cur_off[0]
        if n:
            cur_off[0] = _align_up(off + n)
            leaves.append((_LEAF_PYBUF, obj, off, n))
        return mp.ExtType(_EXT_BYTES, _PACK_QQ(off, n))

    if t is bytearray:
        n = len(obj)
        off = cur_off[0]
        if n:
            cur_off[0] = _align_up(off + n)
            leaves.append((_LEAF_PYBUF, obj, off, n))
        return mp.ExtType(_EXT_BYTEARRAY, _PACK_QQ(off, n))

    if t is memoryview:
        mv = _normalize_memoryview(obj)
        n = mv.nbytes
        off = cur_off[0]
        if n:
            cur_off[0] = _align_up(off + n)
            leaves.append((_LEAF_PYBUF, mv, off, n))
        return mp.ExtType(_EXT_MEMORYVIEW, _PACK_QQ(off, n))

    if t is tuple:
        items = [_walk_pytree(x, leaves, cur_off) for x in obj]
        return mp.ExtType(_EXT_TUPLE, mp.packb(items, use_bin_type=True))

    if isinstance(obj, np.ndarray):
        return _encode_ndarray_ext(obj, leaves, cur_off)

    if torch is not None and isinstance(obj, torch.Tensor):
        return _encode_torch_ext(obj, leaves, cur_off)

    return _walk_fallback(obj, leaves, cur_off)


def _walk_fallback(obj: Any, leaves: list[tuple[int, Any, int, int]], cur_off: list[int]) -> Any:
    if isinstance(obj, np.generic):
        return _walk_pytree(obj.item(), leaves, cur_off)
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return _walk_pytree(int(obj), leaves, cur_off)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, bytes):
        return _walk_pytree(bytes(obj), leaves, cur_off)
    if isinstance(obj, bytearray):
        return _walk_pytree(bytearray(obj), leaves, cur_off)
    if isinstance(obj, memoryview):
        return _walk_pytree(_normalize_memoryview(obj), leaves, cur_off)
    if isinstance(obj, list):
        return _walk_pytree(list(obj), leaves, cur_off)
    if isinstance(obj, tuple):
        return _walk_pytree(tuple(obj), leaves, cur_off)
    if isinstance(obj, dict):
        return _walk_pytree(dict(obj), leaves, cur_off)
    raise TypeError(f"Unsupported object type for iceoryx2 PyTree packing: {type(obj)!r}")


@dataclass(slots=True)
class _PackPlan:
    frame_kind: int
    meta_bytes: bytes
    data_len: int
    leaves: list[tuple[int, Any, int, int]]


def _build_pack_plan(obj: Any) -> _PackPlan:
    """Compute a single-pass packing plan (with zero-msgpack fast paths for single-leaf batches)."""
    t = type(obj)

    # Fast path 1: single CPU torch.Tensor (e.g. Text-4096 [B, 4096] uint32 batch)
    if torch is not None and t is torch.Tensor:
        ten = _prepare_cpu_tensor(obj)
        dt_id = _TORCH_DTYPE_TO_ID.get(ten.dtype)
        if dt_id is None:
            raise TypeError(f"Unsupported torch.Tensor dtype: {ten.dtype}")
        nbytes = ten.numel() * ten.element_size()
        meta = _encode_shape_meta(dt_id, tuple(ten.shape))
        leaves = [(_LEAF_PTR, (int(ten.data_ptr()), ten), 0, nbytes)] if nbytes else []
        return _PackPlan(_FRAME_FAST_TORCH, meta, nbytes, leaves)

    # Fast path 2: single np.ndarray
    if t is np.ndarray:
        _validate_numpy_dtype(obj.dtype)
        arr = obj if obj.flags.c_contiguous else np.ascontiguousarray(obj)
        nbytes = arr.nbytes
        dt_id = _NP_DTYPE_TO_ID.get(arr.dtype, _NP_DTYPE_CUSTOM_ID)
        dt_str = b"" if dt_id != _NP_DTYPE_CUSTOM_ID else arr.dtype.str.encode("ascii")
        meta = _encode_shape_meta(dt_id, arr.shape, dt_str)
        leaves = [(_LEAF_PTR, (int(arr.__array_interface__["data"][0]), arr), 0, nbytes)] if nbytes else []
        return _PackPlan(_FRAME_FAST_NDARRAY, meta, nbytes, leaves)

    # Fast path 3: single raw bytes / bytearray / memoryview
    if t is bytes:
        n = len(obj)
        return _PackPlan(_FRAME_FAST_BYTES, b"", n, [(_LEAF_PYBUF, obj, 0, n)] if n else [])
    if t is bytearray:
        n = len(obj)
        return _PackPlan(_FRAME_FAST_BYTEARRAY, b"", n, [(_LEAF_PYBUF, obj, 0, n)] if n else [])
    if t is memoryview:
        mv = _normalize_memoryview(obj)
        n = mv.nbytes
        return _PackPlan(_FRAME_FAST_MEMORYVIEW, b"", n, [(_LEAF_PYBUF, mv, 0, n)] if n else [])

    # General PyTree path
    mp = _require_msgpack()
    pytree_leaves: list[tuple[int, Any, int, int]] = []
    cur_off = [0]
    skeleton = _walk_pytree(obj, pytree_leaves, cur_off)
    meta_bytes = mp.packb(skeleton, use_bin_type=True)
    return _PackPlan(_FRAME_PYTREE, meta_bytes, cur_off[0], pytree_leaves)


def _write_plan_to_ptr(plan: _PackPlan, base_ptr: int, total_capacity: int, *, align_to_ptr: bool) -> int:
    """Write a :class:`_PackPlan` directly into memory at ``base_ptr`` with single C-level copies."""
    meta = plan.meta_bytes
    meta_len = len(meta)
    header_end = _HEADER_SIZE + meta_len
    if align_to_ptr:
        aligned_addr = _align_up(base_ptr + header_end)
        data_offset = aligned_addr - base_ptr
    else:
        data_offset = _align_up(header_end)

    total_written = data_offset + plan.data_len
    if total_written > total_capacity:
        raise BufferError(f"Destination buffer too small: need {total_written} bytes, got {total_capacity}.")

    dst_mv = _PyMemoryView_FromMemory(base_ptr, total_written, _PyBUF_WRITE)
    try:
        dst_mv[0:_HEADER_SIZE] = _HEADER_STRUCT.pack(
            _FRAME_MAGIC,
            _FRAME_VERSION,
            plan.frame_kind,
            0,
            meta_len,
            data_offset,
            plan.data_len,
        )
        if meta_len:
            dst_mv[_HEADER_SIZE : _HEADER_SIZE + meta_len] = meta

        data_base_ptr = base_ptr + data_offset
        for leaf_kind, src, rel_off, nbytes in plan.leaves:
            if leaf_kind == _LEAF_PYBUF:
                pos = data_offset + rel_off
                dst_mv[pos : pos + nbytes] = src
            else:
                src_ptr, _keepalive = src
                _MEMMOVE(data_base_ptr + rel_off, src_ptr, nbytes)
    finally:
        dst_mv.release()
    return total_written


def _pack_plan_into_shm(plan: _PackPlan, publisher: Any) -> Any:
    """Loan an exact ``iceoryx2`` SHM slice for a pre-built ``_PackPlan`` and write directly."""
    max_needed = _HEADER_SIZE + len(plan.meta_bytes) + _ALIGN_MASK + plan.data_len
    sample_uninit = publisher.loan_slice_uninit(max_needed)
    try:
        _write_plan_to_ptr(plan, sample_uninit.payload_ptr, max_needed, align_to_ptr=True)
    except BaseException:
        sample_uninit.delete()
        raise
    return sample_uninit.assume_init()


def pack_pytree_into_buffer(obj: Any) -> bytearray:
    """Encode an arbitrary PyTree into a single contiguous binary frame.

    Raw buffers (``bytes``, ``bytearray``, ``memoryview``, ``np.ndarray``, CPU
    ``torch.Tensor``) are placed into a 64-byte-aligned raw data region so that
    :func:`unpack_pytree_from_buffer` can expose them zero-copy.
    """
    plan = _build_pack_plan(obj)
    data_offset = _align_up(_HEADER_SIZE + len(plan.meta_bytes))
    total_bytes = data_offset + plan.data_len
    out = bytearray(total_bytes)
    if total_bytes:
        base_ptr = ctypes.addressof(ctypes.c_uint8.from_buffer(out))
        _write_plan_to_ptr(plan, base_ptr, total_bytes, align_to_ptr=False)
    return out


def pack_pytree_into_shm(obj: Any, publisher: Any) -> Any:
    """Loan an exact ``iceoryx2`` SHM slice and pack ``obj`` directly into it in a single copy.

    Returns an initialized ``iceoryx2.SampleMut`` ready for ``sample_mut.send()``.
    """
    return _pack_plan_into_shm(_build_pack_plan(obj), publisher)


def _reconstruct_ndarray(
    base_mv: memoryview,
    base_ptr: int,
    abs_off: int,
    nbytes: int,
    dt_id: int,
    shape: tuple[int, ...],
    dt_str: bytes,
    *,
    zero_copy: bool,
    frame_len: int,
) -> np.ndarray[Any, Any]:
    if dt_id != _NP_DTYPE_CUSTOM_ID:
        if dt_id >= len(_NP_DTYPE_LIST):
            raise ValueError(f"Corrupted frame: invalid numpy dtype_id {dt_id}.")
        dtype = _NP_DTYPE_LIST[dt_id]
    else:
        dtype = np.dtype(dt_str.decode("ascii"))
        _validate_numpy_dtype(dtype)
    expected_nbytes = math.prod(shape) * dtype.itemsize
    if expected_nbytes != nbytes:
        raise ValueError(
            f"Corrupted frame: ndarray shape {shape} with dtype {dtype} requires {expected_nbytes} bytes, got {nbytes}."
        )
    if abs_off < 0 or nbytes < 0 or abs_off > frame_len or nbytes > frame_len - abs_off:
        raise ValueError(
            f"Corrupted frame: ndarray slice [{abs_off}:{abs_off + nbytes}] exceeds frame_len={frame_len}."
        )
    if nbytes == 0:
        return np.empty(shape, dtype=dtype)
    count = nbytes // dtype.itemsize
    if zero_copy:
        return np.frombuffer(base_mv, dtype=dtype, count=count, offset=abs_off).reshape(shape)
    if base_ptr == 0:
        raise ValueError("Corrupted frame: null source buffer pointer for non-empty ndarray.")
    out = np.empty(shape, dtype=dtype)
    _MEMMOVE(int(out.__array_interface__["data"][0]), base_ptr + abs_off, nbytes)
    return out


def _reconstruct_torch(
    torch_mv: memoryview | None,
    base_ptr: int,
    abs_off: int,
    nbytes: int,
    dt_id: int,
    shape: tuple[int, ...],
    *,
    zero_copy: bool,
    frame_len: int,
) -> Any:
    if torch is None:
        raise ImportError("PyTorch is required to unpack torch.Tensor leaves.")
    dtype = _TORCH_ID_TO_DTYPE.get(dt_id)
    if dtype is None:
        raise ValueError(f"Corrupted frame: unsupported torch dtype_id {dt_id}.")
    numel = math.prod(shape)
    expected_nbytes = numel * dtype.itemsize
    if expected_nbytes != nbytes:
        raise ValueError(
            f"Corrupted frame: torch.Tensor shape {shape} with dtype {dtype} requires "
            f"{expected_nbytes} bytes, got {nbytes}."
        )
    if abs_off < 0 or nbytes < 0 or abs_off > frame_len or nbytes > frame_len - abs_off:
        raise ValueError(f"Corrupted frame: tensor slice [{abs_off}:{abs_off + nbytes}] exceeds frame_len={frame_len}.")
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    if zero_copy:
        assert torch_mv is not None
        if torch_mv.readonly:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return torch.frombuffer(torch_mv, dtype=dtype, count=numel, offset=abs_off).reshape(shape)
        return torch.frombuffer(torch_mv, dtype=dtype, count=numel, offset=abs_off).reshape(shape)
    if base_ptr == 0:
        raise ValueError("Corrupted frame: null source buffer pointer for non-empty torch.Tensor.")
    out = torch.empty(shape, dtype=dtype)
    _MEMMOVE(int(out.data_ptr()), base_ptr + abs_off, nbytes)
    return out


def _decode_fast_frame(
    frame_kind: int,
    base_mv: memoryview,
    lease: ShmSampleLease | None,
    base_ptr: int,
    meta_len: int,
    data_offset: int,
    data_len: int,
    frame_len: int,
    *,
    zero_copy: bool,
) -> Any:
    meta_end = _HEADER_SIZE + meta_len
    if frame_kind == _FRAME_FAST_TORCH:
        dt_id, shape, _ = _decode_shape_meta(base_mv, _HEADER_SIZE, meta_end)
        torch_mv = (lease.writable_view() if lease is not None else base_mv) if zero_copy else None
        return _reconstruct_torch(
            torch_mv, base_ptr, data_offset, data_len, dt_id, shape, zero_copy=zero_copy, frame_len=frame_len
        )
    if frame_kind == _FRAME_FAST_NDARRAY:
        dt_id, shape, dt_str = _decode_shape_meta(base_mv, _HEADER_SIZE, meta_end)
        ro_mv = base_mv.toreadonly() if zero_copy and not base_mv.readonly else base_mv
        return _reconstruct_ndarray(
            ro_mv, base_ptr, data_offset, data_len, dt_id, shape, dt_str, zero_copy=zero_copy, frame_len=frame_len
        )
    if frame_kind == _FRAME_FAST_BYTES:
        if data_len == 0:
            return memoryview(b"") if zero_copy else b""
        if zero_copy:
            ro_mv = base_mv.toreadonly() if not base_mv.readonly else base_mv
            return ro_mv[data_offset : data_offset + data_len]
        return _STRING_AT(base_ptr + data_offset, data_len)
    if frame_kind == _FRAME_FAST_BYTEARRAY:
        if data_len == 0:
            return memoryview(b"") if zero_copy else bytearray()
        if zero_copy:
            ro_mv = base_mv.toreadonly() if not base_mv.readonly else base_mv
            return ro_mv[data_offset : data_offset + data_len]
        return bytearray(_STRING_AT(base_ptr + data_offset, data_len))
    if frame_kind == _FRAME_FAST_MEMORYVIEW:
        if data_len == 0:
            return memoryview(b"")
        if zero_copy:
            ro_mv = base_mv.toreadonly() if not base_mv.readonly else base_mv
            return ro_mv[data_offset : data_offset + data_len]
        return memoryview(_STRING_AT(base_ptr + data_offset, data_len))
    raise ValueError(f"Unknown frame kind: {frame_kind}")


def _validate_leaf_slice(off: int, n: int, data_len: int) -> None:
    if off < 0 or n < 0 or off > data_len or n > data_len - off:
        raise ValueError(f"Corrupted frame: leaf slice [{off}:{off + n}] exceeds data_len={data_len}.")


def _unpack_array_ext(payload: bytes) -> tuple[int, int, int, tuple[int, ...], bytes]:
    if len(payload) < 20:
        raise ValueError(f"Corrupted frame: array ext payload too short ({len(payload)} bytes).")
    off, n, dt_id, ndim, dt_str_len = _UNPACK_QQBBH(payload, 0)
    expected_len = 20 + dt_str_len + ndim * 8
    if len(payload) != expected_len:
        raise ValueError(f"Corrupted frame: array ext payload length {len(payload)} != expected {expected_len}.")
    pos = 20
    dt_str = payload[pos : pos + dt_str_len] if dt_str_len else b""
    pos += dt_str_len
    shape = struct.unpack_from(f"<{ndim}Q", payload, pos) if ndim else ()
    return off, n, dt_id, shape, dt_str


class _ZeroCopyExtHook:
    """Cycle-free msgpack ``ext_hook`` for zero-copy SHM leaf reconstruction.

    Using a ``__slots__`` callable class instead of a self-referencing closure avoids
    creating a Python reference cycle on every decoded batch, ensuring ``ShmSampleLease``
    is released deterministically by refcounting with zero GC pauses (critical on Python
    3.14t where ``gc.collect(0)`` is a stop-the-world pass).
    """

    __slots__ = (
        "_mp",
        "_base_mv",
        "_ro_mv",
        "_data_mv",
        "_lease",
        "_torch_mv",
        "_base_ptr",
        "_data_offset",
        "_data_len",
        "_frame_len",
    )

    def __init__(
        self,
        mp: Any,
        base_mv: memoryview,
        lease: ShmSampleLease | None,
        base_ptr: int,
        data_offset: int,
        data_len: int,
        frame_len: int,
    ) -> None:
        self._mp = mp
        self._base_mv = base_mv
        self._ro_mv = base_mv.toreadonly() if not base_mv.readonly else base_mv
        self._data_mv = self._ro_mv[data_offset : data_offset + data_len]
        self._lease = lease
        self._torch_mv: memoryview | None = None
        self._base_ptr = base_ptr
        self._data_offset = data_offset
        self._data_len = data_len
        self._frame_len = frame_len

    def __call__(self, code: int, payload: bytes) -> Any:
        if code in (_EXT_BYTES, _EXT_MEMORYVIEW, _EXT_BYTEARRAY):
            if len(payload) != 16:
                raise ValueError(f"Corrupted frame: buffer ext payload length {len(payload)} != 16.")
            off, n = _UNPACK_QQ(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return self._data_mv[off : off + n] if n else memoryview(b"")
        if code == _EXT_NDARRAY:
            off, n, dt_id, shape, dt_str = _unpack_array_ext(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return _reconstruct_ndarray(
                self._ro_mv,
                self._base_ptr,
                self._data_offset + off,
                n,
                dt_id,
                shape,
                dt_str,
                zero_copy=True,
                frame_len=self._frame_len,
            )
        if code == _EXT_TORCH:
            off, n, dt_id, shape, _ = _unpack_array_ext(payload)
            _validate_leaf_slice(off, n, self._data_len)
            torch_mv = self._torch_mv
            if torch_mv is None:
                torch_mv = self._lease.writable_view() if self._lease is not None else self._base_mv
                self._torch_mv = torch_mv
            return _reconstruct_torch(
                torch_mv,
                self._base_ptr,
                self._data_offset + off,
                n,
                dt_id,
                shape,
                zero_copy=True,
                frame_len=self._frame_len,
            )
        if code == _EXT_TUPLE:
            return tuple(self._mp.unpackb(payload, raw=False, strict_map_key=False, ext_hook=self))
        if code == _EXT_BIGINT:
            return int.from_bytes(payload, "little", signed=True)
        raise ValueError(f"Unknown msgpack ExtType code: {code}")


class _CopyExtHook:
    """Cycle-free msgpack ``ext_hook`` that materializes owned leaf copies."""

    __slots__ = ("_mp", "_base_mv", "_base_ptr", "_data_offset", "_data_base_ptr", "_data_len", "_frame_len")

    def __init__(
        self,
        mp: Any,
        base_mv: memoryview,
        base_ptr: int,
        data_offset: int,
        data_len: int,
        frame_len: int,
    ) -> None:
        self._mp = mp
        self._base_mv = base_mv
        self._base_ptr = base_ptr
        self._data_offset = data_offset
        self._data_base_ptr = base_ptr + data_offset
        self._data_len = data_len
        self._frame_len = frame_len

    def __call__(self, code: int, payload: bytes) -> Any:
        if code == _EXT_BYTES:
            if len(payload) != 16:
                raise ValueError(f"Corrupted frame: bytes ext payload length {len(payload)} != 16.")
            off, n = _UNPACK_QQ(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return _STRING_AT(self._data_base_ptr + off, n) if n else b""
        if code == _EXT_BYTEARRAY:
            if len(payload) != 16:
                raise ValueError(f"Corrupted frame: bytearray ext payload length {len(payload)} != 16.")
            off, n = _UNPACK_QQ(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return bytearray(_STRING_AT(self._data_base_ptr + off, n)) if n else bytearray()
        if code == _EXT_MEMORYVIEW:
            if len(payload) != 16:
                raise ValueError(f"Corrupted frame: memoryview ext payload length {len(payload)} != 16.")
            off, n = _UNPACK_QQ(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return memoryview(_STRING_AT(self._data_base_ptr + off, n)) if n else memoryview(b"")
        if code == _EXT_NDARRAY:
            off, n, dt_id, shape, dt_str = _unpack_array_ext(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return _reconstruct_ndarray(
                self._base_mv,
                self._base_ptr,
                self._data_offset + off,
                n,
                dt_id,
                shape,
                dt_str,
                zero_copy=False,
                frame_len=self._frame_len,
            )
        if code == _EXT_TORCH:
            off, n, dt_id, shape, _ = _unpack_array_ext(payload)
            _validate_leaf_slice(off, n, self._data_len)
            return _reconstruct_torch(
                None,
                self._base_ptr,
                self._data_offset + off,
                n,
                dt_id,
                shape,
                zero_copy=False,
                frame_len=self._frame_len,
            )
        if code == _EXT_TUPLE:
            return tuple(self._mp.unpackb(payload, raw=False, strict_map_key=False, ext_hook=self))
        if code == _EXT_BIGINT:
            return int.from_bytes(payload, "little", signed=True)
        raise ValueError(f"Unknown msgpack ExtType code: {code}")


def _unpack_from_views(
    base_mv: memoryview,
    lease: ShmSampleLease | None,
    base_ptr: int,
    frame_len: int,
    *,
    zero_copy: bool,
) -> tuple[int, Any]:
    """Core decoder returning ``(frame_kind, decoded_obj)`` from raw buffer views."""
    if frame_len < _HEADER_SIZE:
        raise ValueError(f"Truncated frame: expected >= {_HEADER_SIZE} bytes, got {frame_len}.")

    magic, version, frame_kind, _flags, meta_len, data_offset, data_len = _HEADER_STRUCT.unpack_from(base_mv, 0)
    if magic != _FRAME_MAGIC:
        raise ValueError(f"Invalid iceoryx2 LitData frame magic: {magic!r}")
    if version != _FRAME_VERSION:
        raise ValueError(f"Unsupported iceoryx2 LitData frame version: {version}")
    if data_offset < _HEADER_SIZE or data_offset > frame_len:
        raise ValueError(f"Corrupted frame: invalid data_offset({data_offset}) for frame_len({frame_len}).")
    if meta_len > data_offset - _HEADER_SIZE:
        raise ValueError(
            f"Corrupted frame: _HEADER_SIZE({_HEADER_SIZE}) + meta_len({meta_len}) > data_offset({data_offset})."
        )
    if data_len > frame_len - data_offset:
        raise ValueError(
            f"Corrupted frame: data_offset({data_offset}) + data_len({data_len}) > frame_len({frame_len})."
        )

    if frame_kind == _FRAME_EOF:
        return _FRAME_EOF, EndOfStream

    if frame_kind == _FRAME_ERROR:
        msg = _STRING_AT(base_ptr + _HEADER_SIZE, meta_len).decode("utf-8", errors="replace") if meta_len else ""
        return _FRAME_ERROR, msg

    if frame_kind != _FRAME_PYTREE:
        return frame_kind, _decode_fast_frame(
            frame_kind, base_mv, lease, base_ptr, meta_len, data_offset, data_len, frame_len, zero_copy=zero_copy
        )

    mp = _require_msgpack()
    ext_hook: Any = (
        _ZeroCopyExtHook(mp, base_mv, lease, base_ptr, data_offset, data_len, frame_len)
        if zero_copy
        else _CopyExtHook(mp, base_mv, base_ptr, data_offset, data_len, frame_len)
    )
    meta_slice = base_mv[_HEADER_SIZE : _HEADER_SIZE + meta_len]
    try:
        decoded = mp.unpackb(meta_slice, raw=False, strict_map_key=False, ext_hook=ext_hook)
    finally:
        meta_slice.release()
    return _FRAME_PYTREE, decoded


def _buffer_address(mv: memoryview) -> int:
    """Obtain the raw C memory address of a contiguous 1-D byte ``memoryview``."""
    arr = np.frombuffer(mv, dtype=np.uint8, count=1)
    return int(arr.__array_interface__["data"][0])


def unpack_pytree_from_buffer(buf: bytes | bytearray | memoryview, *, zero_copy: bool = False) -> Any:
    """Decode a binary frame produced by :func:`pack_pytree_into_buffer`.

    Args:
        buf: Contiguous buffer holding the packed frame.
        zero_copy: If ``False`` (default), returns owned ``bytes``, ``np.ndarray``, and
            ``torch.Tensor`` copies. If ``True``, returns zero-copy ``memoryview``,
            ``np.ndarray``, and ``torch.Tensor`` views backed directly by ``buf``.
    """
    mv = memoryview(buf)
    if mv.format != "B" or mv.ndim != 1:
        mv = mv.cast("B")
    frame_len = mv.nbytes
    base_ptr = _buffer_address(mv) if frame_len else 0
    kind, obj = _unpack_from_views(mv, None, base_ptr, frame_len, zero_copy=zero_copy)
    if kind == _FRAME_ERROR:
        raise WorkerRemoteError(obj)
    return obj


def unpack_pytree_from_sample(
    sample: Any,
    *,
    zero_copy: bool = False,
    return_lease: bool = False,
    allow_writable: bool = True,
) -> Any:
    """Decode an ``iceoryx2.Sample`` directly from shared memory.

    * When ``zero_copy=False``, the ``Sample`` is unconditionally deleted before returning.
    * When ``zero_copy=True``, the ``Sample`` is wrapped in a :class:`ShmSampleLease` that
      stays alive automatically via buffer refcounts until every returned view is dropped
      (or ``lease.release()`` is called once views are released).
    """
    ptr = int(sample.payload_ptr)
    nbytes = int(sample.header.number_of_elements)

    if not zero_copy:
        raw_mv = _PyMemoryView_FromMemory(ptr, nbytes, _PyBUF_READ)
        try:
            kind, obj = _unpack_from_views(raw_mv, None, ptr, nbytes, zero_copy=False)
        finally:
            raw_mv.release()
            sample.delete()
        if kind == _FRAME_ERROR:
            raise WorkerRemoteError(obj)
        return (obj, None) if return_lease else obj

    lease = ShmSampleLease(sample, ptr, nbytes, allow_writable=allow_writable)
    base_mv: memoryview | None = None
    try:
        base_mv = lease.as_memoryview(writable=False)
        kind, obj = _unpack_from_views(base_mv, lease, ptr, nbytes, zero_copy=True)
    except BaseException:
        if base_mv is not None:
            with contextlib.suppress(BufferError):
                base_mv.release()
        with contextlib.suppress(BufferError):
            lease.release()
        raise

    if kind == _FRAME_EOF:
        base_mv.release()
        lease.release()
        return (EndOfStream, None) if return_lease else EndOfStream
    if kind == _FRAME_ERROR:
        base_mv.release()
        lease.release()
        raise WorkerRemoteError(obj)

    if return_lease:
        return obj, lease
    return obj


# ---------------------------------------------------------------------------
# SPSC Channel (worker -> main)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelConfig:
    """Picklable configuration for a single :class:`Iceoryx2SPSCChannel`.

    Safe to construct and pass into ``fork`` or ``spawn`` workers before any ``iceoryx2``
    ``Node`` has been created.
    """

    channel_name: str
    run_id: str
    namespace: str = "litdata"
    buffer_size: int = 4
    max_borrowed_samples: int = 16
    initial_max_slice_len: int = 4 * 1024 * 1024
    allocation_strategy: str = "power_of_two"
    use_events: bool = True
    zero_copy: bool = False
    connect_timeout_s: float = 30.0

    @property
    def data_service_name(self) -> str:
        return f"{self.namespace}/{self.run_id}/{self.channel_name}"

    @property
    def event_service_name(self) -> str:
        return f"{self.namespace}/{self.run_id}/{self.channel_name}/ev"

    @property
    def ack_service_name(self) -> str:
        return f"{self.namespace}/{self.run_id}/{self.channel_name}/ack"


class Iceoryx2SPSCChannel:
    """Single-producer, single-consumer zero-copy ``iceoryx2`` channel.

    Uses ``BackpressureStrategy.RetryUntilDelivered`` with ``enable_safe_overflow(False)``
    plus reverse-event retry handling (guarding against an ``iceoryx2==0.10.1`` edge case
    where ``send()`` returns ``0`` instead of blocking when a pre-created subscriber's
    buffer fills before its first ``receive()``), optional ``Event``/``Listener`` channels
    for microsecond wakeup latency, and an EOF ACK handshake so dynamically resized SHM
    segments are never unlinked before the consumer maps them.
    """

    def __init__(
        self,
        channel_name: str = "w_0",
        *,
        role: Literal["producer", "consumer", "both"] = "both",
        run_id: str | None = None,
        namespace: str = "litdata",
        buffer_size: int = 4,
        max_borrowed_samples: int = 16,
        initial_max_slice_len: int = 4 * 1024 * 1024,
        allocation_strategy: str = "power_of_two",
        use_events: bool = True,
        zero_copy: bool = False,
        connect_timeout_s: float = 30.0,
        _node: Any = None,
    ) -> None:
        if role not in ("producer", "consumer", "both"):
            raise ValueError(f"role must be 'producer', 'consumer', or 'both' (got {role!r}).")
        self._closed = True
        self._owner_pid = os.getpid()
        self._owns_node = False
        self._node: Any = None
        self._data_svc: Any = None
        self._pub: Any = None
        self._sub: Any = None
        self._ev_svc: Any = None
        self._data_notifier: Any = None
        self._data_listener: Any = None
        self._ack_svc: Any = None
        self._ack_notifier: Any = None
        self._ack_listener: Any = None
        self._connected = False
        self._saw_producer = False
        self._eof_received = False
        self._recv_count = 0
        self._ev_ids: dict[int, Any] = {}

        self.config = ChannelConfig(
            channel_name=channel_name,
            run_id=run_id or _generate_run_id(),
            namespace=namespace,
            buffer_size=buffer_size,
            max_borrowed_samples=max_borrowed_samples,
            initial_max_slice_len=initial_max_slice_len,
            allocation_strategy=allocation_strategy,
            use_events=use_events,
            zero_copy=zero_copy,
            connect_timeout_s=connect_timeout_s,
        )
        self.role = role
        self._owns_node = _node is None
        try:
            self._node = _node if _node is not None else _create_iox2_node()
            self._closed = False
            self._open_ports()
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_config(
        cls,
        config: ChannelConfig,
        *,
        role: Literal["producer", "consumer", "both"],
        _node: Any = None,
    ) -> Iceoryx2SPSCChannel:
        """Open one end (or both ends) of a channel described by a :class:`ChannelConfig`."""
        return cls(
            channel_name=config.channel_name,
            role=role,
            run_id=config.run_id,
            namespace=config.namespace,
            buffer_size=config.buffer_size,
            max_borrowed_samples=config.max_borrowed_samples,
            initial_max_slice_len=config.initial_max_slice_len,
            allocation_strategy=config.allocation_strategy,
            use_events=config.use_events,
            zero_copy=config.zero_copy,
            connect_timeout_s=config.connect_timeout_s,
            _node=_node,
        )

    def _open_ports(self) -> None:
        mod = _require_iox2()
        cfg = self.config

        def _open_data() -> Any:
            return (
                self._node.service_builder(mod.ServiceName.new(cfg.data_service_name))
                .publish_subscribe(mod.Slice[ctypes.c_uint8])
                .max_publishers(1)
                .max_subscribers(1)
                .max_nodes(2)
                .history_size(0)
                .subscriber_max_buffer_size(cfg.buffer_size)
                .subscriber_max_borrowed_samples(cfg.max_borrowed_samples)
                .enable_safe_overflow(False)
                .open_or_create()
            )

        self._data_svc = _open_or_create_retry(_open_data)

        if self.role in ("producer", "both"):
            self._pub = (
                self._data_svc.publisher_builder()
                .initial_max_slice_len(cfg.initial_max_slice_len)
                .allocation_strategy(_resolve_allocation_strategy(cfg.allocation_strategy))
                .max_loaned_samples(1)
                .backpressure_strategy(mod.BackpressureStrategy.RetryUntilDelivered)
                .create()
            )

        if self.role in ("consumer", "both"):
            self._sub = self._data_svc.subscriber_builder().buffer_size(cfg.buffer_size).create()

        if cfg.use_events:
            self._ev_svc = _open_or_create_retry(
                lambda: (
                    self._node.service_builder(mod.ServiceName.new(cfg.event_service_name))
                    .event()
                    .max_notifiers(1)
                    .max_listeners(1)
                    .max_nodes(2)
                    .open_or_create()
                )
            )
            self._ack_svc = _open_or_create_retry(
                lambda: (
                    self._node.service_builder(mod.ServiceName.new(cfg.ack_service_name))
                    .event()
                    .max_notifiers(1)
                    .max_listeners(1)
                    .max_nodes(2)
                    .open_or_create()
                )
            )
            if self.role in ("producer", "both"):
                self._data_notifier = self._ev_svc.notifier_builder().create()
                self._ack_listener = self._ack_svc.listener_builder().create()
            if self.role in ("consumer", "both"):
                self._data_listener = self._ev_svc.listener_builder().create()
                self._ack_notifier = self._ack_svc.notifier_builder().create()
                self._ev_ids = {
                    _EVENT_EOF_ACK: mod.EventId.new(_EVENT_EOF_ACK),
                    _EVENT_CONSUMER_CLOSED: mod.EventId.new(_EVENT_CONSUMER_CLOSED),
                    _EVENT_SPACE_AVAILABLE: mod.EventId.new(_EVENT_SPACE_AVAILABLE),
                }

        if self.role == "both" and self._pub is not None:
            self._pub.update_connections()
            self._connected = True
            self._saw_producer = True

    @property
    def data_listener(self) -> Any:
        """Underlying ``iceoryx2.Listener`` for attaching to an external ``WaitSet``."""
        return self._data_listener

    @property
    def eof_received(self) -> bool:
        return self._eof_received

    def wait_for_consumer(self, timeout_s: float | None = None) -> bool:
        """Wait until the consumer subscriber attaches, then refresh publisher connections."""
        if self._pub is None:
            raise RuntimeError("wait_for_consumer() can only be called on a producer channel.")
        if self._connected:
            return True
        deadline = time.perf_counter() + (self.config.connect_timeout_s if timeout_s is None else timeout_s)
        while self._data_svc.dynamic_config.number_of_subscribers == 0:
            if self._closed or time.perf_counter() >= deadline:
                return False
            time.sleep(0.0005)
        self._pub.update_connections()
        self._connected = True
        return True

    def _wait_for_space_or_close(self) -> bool:
        """Wait briefly for consumer space notification; return ``False`` if consumer closed."""
        if self._closed or self._data_svc.dynamic_config.number_of_subscribers == 0:
            return False
        if self._data_notifier is not None:
            with contextlib.suppress(Exception):
                self._data_notifier.notify()
        if self._ack_listener is not None:
            mod = _require_iox2()
            events = self._ack_listener.timed_wait(mod.Duration.from_millis(2))
            for ev in events:
                if ev.id.as_value == _EVENT_CONSUMER_CLOSED:
                    return False
        else:
            time.sleep(0.0005)
        if self._closed or self._data_svc.dynamic_config.number_of_subscribers == 0:
            return False
        self._pub.update_connections()
        return True

    def send(self, obj: Any, *, raise_on_close: bool = False) -> bool:
        """Pack and transmit ``obj`` over shared memory with strictly lossless backpressure.

        Blocks when the consumer buffer is full. Returns ``True`` if delivered, or
        ``False`` if the consumer disconnected (or raises :class:`ChannelClosedError` when
        ``raise_on_close=True``).
        """
        if self._closed or self._pub is None:
            raise ChannelClosedError("Producer channel is closed.")
        if not self._connected and not self.wait_for_consumer():
            if raise_on_close:
                raise ChannelClosedError("Timed out waiting for consumer to attach.")
            return False

        plan = _build_pack_plan(obj)
        while True:
            sample_mut = _pack_plan_into_shm(plan, self._pub)
            n_recv = sample_mut.send()
            if n_recv > 0:
                if self._data_notifier is not None:
                    with contextlib.suppress(Exception):
                        self._data_notifier.notify()
                return True
            # n_recv == 0: either consumer closed OR iceoryx2 0.10.1 sub-first full-buffer quirk.
            if not self._wait_for_space_or_close():
                if raise_on_close:
                    raise ChannelClosedError("Consumer disconnected during send().")
                return False

    def _send_control(self, frame_kind: int, payload: bytes = b"") -> int:
        if self._closed or self._pub is None:
            return 0
        if not self._connected and not self.wait_for_consumer(timeout_s=self.config.connect_timeout_s):
            return 0
        if (
            self.config.allocation_strategy.lower().replace("-", "_") == "static"
            and len(payload) + _HEADER_SIZE > self.config.initial_max_slice_len
        ):
            max_payload = max(0, self.config.initial_max_slice_len - _HEADER_SIZE)
            payload = payload[:max_payload]
        meta_len = len(payload)
        total = _HEADER_SIZE + meta_len
        while True:
            u = self._pub.loan_slice_uninit(total)
            try:
                dst = _PyMemoryView_FromMemory(u.payload_ptr, total, _PyBUF_WRITE)
                try:
                    dst[0:_HEADER_SIZE] = _HEADER_STRUCT.pack(
                        _FRAME_MAGIC, _FRAME_VERSION, frame_kind, 0, meta_len, total, 0
                    )
                    if meta_len:
                        dst[_HEADER_SIZE:total] = payload
                finally:
                    dst.release()
                sample_init = u.assume_init()
            except BaseException:
                with contextlib.suppress(Exception):
                    u.delete()
                raise
            n_recv = int(sample_init.send())
            if n_recv > 0:
                if self._data_notifier is not None:
                    with contextlib.suppress(Exception):
                        self._data_notifier.notify()
                return n_recv
            if not self._wait_for_space_or_close():
                return 0

    def send_error(self, exc: BaseException | str, *, wait_ack: bool = True, ack_timeout_s: float = 2.0) -> None:
        """Propagate a worker exception to the consumer process."""
        msg = (
            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            if isinstance(exc, BaseException)
            else str(exc)
        )
        n_recv = self._send_control(_FRAME_ERROR, msg.encode("utf-8", errors="replace"))
        if n_recv > 0 and wait_ack and self.role != "both":
            self._wait_for_eof_ack(ack_timeout_s)

    def send_eof(self, *, wait_ack: bool = True, ack_timeout_s: float = 5.0) -> None:
        """Send an EOF control frame and optionally wait until the consumer drains & ACKs it.

        Waiting for the EOF ACK guarantees that any dynamically reallocated SHM segments
        remain mapped until the consumer has received every preceding batch (preventing
        ``iceoryx2`` dynamic-reallocation lost chunks on producer exit).
        """
        if self._closed or self._pub is None:
            return
        if not self._connected and not self.wait_for_consumer(timeout_s=self.config.connect_timeout_s):
            return
        if self._data_svc.dynamic_config.number_of_subscribers == 0:
            return
        n_recv = self._send_control(_FRAME_EOF)
        if n_recv > 0 and wait_ack and self.role != "both":
            self._wait_for_eof_ack(ack_timeout_s)

    def _wait_for_eof_ack(self, timeout_s: float) -> None:
        mod = _require_iox2()
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self._closed or self._data_svc.dynamic_config.number_of_subscribers == 0:
                return
            if self._ack_listener is not None:
                rem_ms = max(1, min(5, int((deadline - time.perf_counter()) * 1000)))
                events = self._ack_listener.timed_wait(mod.Duration.from_millis(rem_ms))
                for ev in events:
                    if ev.id.as_value in (_EVENT_EOF_ACK, _EVENT_CONSUMER_CLOSED):
                        return
            else:
                time.sleep(0.001)

    def _notify_ack(self, event_id: int) -> None:
        if self._ack_notifier is not None:
            ev_id = self._ev_ids.get(event_id)
            if ev_id is None:
                ev_id = _require_iox2().EventId.new(event_id)
                self._ev_ids[event_id] = ev_id
            with contextlib.suppress(Exception):
                self._ack_notifier.notify_with_custom_event_id(ev_id)

    def _try_receive_sample(self) -> Any:
        if self._sub is None:
            raise RuntimeError("receive can only be called on a consumer channel.")
        try:
            return self._sub.receive()
        except Exception as exc:
            # Handle deferred refcounting (e.g. Python 3.14t) or cyclic views hitting ExceedsMaxBorrows
            if "ExceedsMaxBorrows" in str(exc):
                gc.collect()
                return self._sub.receive()
            raise

    def try_recv(
        self,
        *,
        zero_copy: bool | None = None,
        return_lease: bool = False,
    ) -> tuple[bool, Any]:
        """Non-blocking receive. Returns ``(has_item, item_or_EndOfStream)``."""
        if getattr(self, "_closed", True):
            raise ChannelClosedError("Consumer channel is closed.")
        if self._eof_received:
            return (True, (EndOfStream, None) if return_lease else EndOfStream)
        sample = self._try_receive_sample()
        if sample is None:
            return False, None
        self._saw_producer = True
        zc = self.config.zero_copy if zero_copy is None else zero_copy
        try:
            res = unpack_pytree_from_sample(sample, zero_copy=zc, return_lease=return_lease)
        except WorkerRemoteError:
            self._eof_received = True
            self._notify_ack(_EVENT_EOF_ACK)
            raise
        item = res[0] if return_lease else res
        if item is EndOfStream:
            self._eof_received = True
            self._notify_ack(_EVENT_EOF_ACK)
        else:
            self._recv_count += 1
            if self._recv_count <= self.config.buffer_size + 1:
                self._notify_ack(_EVENT_SPACE_AVAILABLE)
        return True, res

    def recv(
        self,
        *,
        timeout_s: float | None = None,
        zero_copy: bool | None = None,
        return_lease: bool = False,
    ) -> Any:
        """Blocking receive with microsecond ``Event`` wakeup when the queue is empty.

        Returns the decoded batch, :data:`EndOfStream` on EOF, or raises ``TimeoutError``
        if ``timeout_s`` expires.
        """
        if getattr(self, "_closed", True):
            raise ChannelClosedError("Consumer channel is closed.")
        if self._eof_received:
            return (EndOfStream, None) if return_lease else EndOfStream

        ok, res = self.try_recv(zero_copy=zero_copy, return_lease=return_lease)
        if ok:
            return res

        mod = _require_iox2()
        deadline = None if timeout_s is None else (time.perf_counter() + timeout_s)

        while not self._closed:
            if self._data_svc.dynamic_config.number_of_publishers > 0:
                self._saw_producer = True

            if self._data_listener is not None:
                wait_ms = 5
                if deadline is not None:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        raise TimeoutError(f"Timed out waiting for sample on channel {self.config.channel_name!r}.")
                    wait_ms = max(1, min(5, int(rem * 1000) + 1))
                self._data_listener.timed_wait(mod.Duration.from_millis(wait_ms))
            else:
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError(f"Timed out waiting for sample on channel {self.config.channel_name!r}.")
                time.sleep(0.0002)

            ok, res = self.try_recv(zero_copy=zero_copy, return_lease=return_lease)
            if ok:
                return res

            # If the producer previously connected and has now exited without EOF, avoid hanging.
            if self._saw_producer and self._data_svc.dynamic_config.number_of_publishers == 0:
                ok, res = self.try_recv(zero_copy=zero_copy, return_lease=return_lease)
                if ok:
                    return res
                self._eof_received = True
                return (EndOfStream, None) if return_lease else EndOfStream

        raise ChannelClosedError("Consumer channel was closed while waiting.")

    def close(self) -> None:
        """Deterministically release all ``iceoryx2`` ports, services, and SHM handles."""
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if os.getpid() != getattr(self, "_owner_pid", -1):
            # Never touch parent iceoryx2 handles from a forked child process.
            for attr in (
                "_sub",
                "_pub",
                "_data_listener",
                "_data_notifier",
                "_ack_listener",
                "_ack_notifier",
                "_data_svc",
                "_ev_svc",
                "_ack_svc",
                "_node",
            ):
                setattr(self, attr, None)
            return

        # Signal consumer close to wake any producer waiting on ACK / space.
        if getattr(self, "role", None) in ("consumer", "both"):
            self._notify_ack(_EVENT_CONSUMER_CLOSED)

        # Delete subscriber first so any producer blocked in RetryUntilDelivered unblocks immediately.
        for attr in (
            "_sub",
            "_pub",
            "_data_listener",
            "_data_notifier",
            "_ack_listener",
            "_ack_notifier",
        ):
            obj = getattr(self, attr, None)
            setattr(self, attr, None)
            if obj is not None:
                with contextlib.suppress(Exception):
                    obj.delete()

        self._data_svc = None
        self._ev_svc = None
        self._ack_svc = None
        if self._owns_node:
            self._node = None

    def __enter__(self) -> Iceoryx2SPSCChannel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Multi-worker Transport (drop-in StreamingDataLoader worker -> main batch queue)
# ---------------------------------------------------------------------------


class Iceoryx2WorkerTransport:
    """Multi-worker ``iceoryx2`` transport with deterministic round-robin or WaitSet delivery.

    Creates one SPSC channel per worker (``{namespace}/{run_id}/w_{i}``). Instantiate this
    object **before** launching worker processes, pass ``transport.worker_config(i)`` into
    each worker, and call :meth:`open_consumer` in the main process **after** starting
    workers so both ``fork`` and ``spawn`` start methods are 100% fork-safe.
    """

    def __init__(
        self,
        num_workers: int,
        *,
        run_id: str | None = None,
        namespace: str = "litdata",
        buffer_size: int = 4,
        max_borrowed_samples: int = 16,
        initial_max_slice_len: int = 4 * 1024 * 1024,
        allocation_strategy: str = "power_of_two",
        use_events: bool = True,
        zero_copy: bool = False,
        deterministic: bool = True,
        connect_timeout_s: float = 30.0,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}.")
        self.num_workers = num_workers
        self.run_id = run_id or _generate_run_id()
        self.namespace = namespace
        self.buffer_size = buffer_size
        self.max_borrowed_samples = max_borrowed_samples
        self.initial_max_slice_len = initial_max_slice_len
        self.allocation_strategy = allocation_strategy
        self.use_events = use_events
        self.zero_copy = zero_copy
        self.deterministic = deterministic
        self.connect_timeout_s = connect_timeout_s

        self._configs: tuple[ChannelConfig, ...] = tuple(
            ChannelConfig(
                channel_name=f"w_{i}",
                run_id=self.run_id,
                namespace=namespace,
                buffer_size=buffer_size,
                max_borrowed_samples=max_borrowed_samples,
                initial_max_slice_len=initial_max_slice_len,
                allocation_strategy=allocation_strategy,
                use_events=use_events,
                zero_copy=zero_copy,
                connect_timeout_s=connect_timeout_s,
            )
            for i in range(num_workers)
        )

        self._owner_pid: int = os.getpid()
        self._node: Any = None
        self._channels: list[Iceoryx2SPSCChannel] = []
        self._active_workers: list[int] = []
        self._cursor: int = 0
        self._last_worker_id: int | None = None
        self._waitset: Any = None
        self._waitset_guards: dict[int, Any] = {}
        self._opened = False
        self._closed = False

    @property
    def last_worker_id(self) -> int | None:
        """Worker index that produced the most recently received batch."""
        return self._last_worker_id

    def worker_config(self, worker_id: int) -> ChannelConfig:
        """Return the picklable :class:`ChannelConfig` for ``worker_id``."""
        return self._configs[worker_id]

    @property
    def worker_configs(self) -> tuple[ChannelConfig, ...]:
        """Tuple of all worker :class:`ChannelConfig` objects."""
        return self._configs

    def open_consumer(self) -> Iceoryx2WorkerTransport:
        """Open all worker consumer channels in the main process (call AFTER fork/spawn)."""
        if self._opened:
            return self
        if getattr(self, "_closed", True):
            raise ChannelClosedError("Iceoryx2WorkerTransport is already closed.")

        mod = _require_iox2()
        try:
            self._node = _create_iox2_node()
            self._channels = []
            for cfg in self._configs:
                self._channels.append(Iceoryx2SPSCChannel.from_config(cfg, role="consumer", _node=self._node))
            self._active_workers = list(range(self.num_workers))
            self._cursor = 0

            if not self.deterministic and self.use_events:
                self._waitset = (
                    mod.WaitSetBuilder.new()
                    .signal_handling_mode(mod.SignalHandlingMode.Disabled)
                    .create(mod.ServiceType.Ipc)
                )
                for wid, ch in enumerate(self._channels):
                    if ch.data_listener is not None:
                        self._waitset_guards[wid] = self._waitset.attach_notification(ch.data_listener)
        except Exception:
            for guard in self._waitset_guards.values():
                with contextlib.suppress(Exception):
                    guard.delete()
            self._waitset_guards.clear()
            if self._waitset is not None:
                with contextlib.suppress(Exception):
                    self._waitset.delete()
                self._waitset = None
            for ch in self._channels:
                ch.close()
            self._channels.clear()
            self._active_workers.clear()
            self._node = None
            raise

        self._owner_pid = os.getpid()
        self._opened = True
        return self

    def _retire_worker(self, idx: int) -> None:
        wid = self._active_workers.pop(idx)
        guard = self._waitset_guards.pop(wid, None)
        if guard is not None:
            with contextlib.suppress(Exception):
                guard.delete()
        if self._active_workers:
            self._cursor = idx % len(self._active_workers)

    def _recv_deterministic(self, *, zero_copy: bool, timeout_s: float | None) -> Any:
        deadline = None if timeout_s is None else (time.perf_counter() + timeout_s)
        while self._active_workers:
            idx = self._cursor % len(self._active_workers)
            wid = self._active_workers[idx]
            ch = self._channels[wid]

            ok, item = ch.try_recv(zero_copy=zero_copy)
            if not ok:
                rem = None if deadline is None else max(0.0, deadline - time.perf_counter())
                if rem is not None and rem <= 0.0:
                    raise TimeoutError(f"Timed out waiting for sample on channel {ch.config.channel_name!r}.")
                item = ch.recv(timeout_s=rem, zero_copy=zero_copy)

            if item is EndOfStream:
                self._retire_worker(idx)
                continue

            self._last_worker_id = wid
            self._cursor = (idx + 1) % len(self._active_workers)
            return item
        return EndOfStream

    def _check_disconnected_workers(self, *, zero_copy: bool) -> tuple[bool, Any, int | None]:
        for idx in range(len(self._active_workers) - 1, -1, -1):
            wid = self._active_workers[idx]
            ch = self._channels[wid]
            if ch._data_svc.dynamic_config.number_of_publishers > 0:
                ch._saw_producer = True
            elif ch._saw_producer:
                ok, item = ch.try_recv(zero_copy=zero_copy)
                if ok and item is not EndOfStream:
                    return True, item, wid
                ch._eof_received = True
                self._retire_worker(idx)
        return False, None, None

    def _recv_any_ready(self, *, zero_copy: bool, timeout_s: float | None) -> Any:
        mod = _require_iox2()
        deadline = None if timeout_s is None else (time.perf_counter() + timeout_s)

        while self._active_workers:
            n_active = len(self._active_workers)
            for offset in range(n_active):
                idx = (self._cursor + offset) % n_active
                wid = self._active_workers[idx]
                ch = self._channels[wid]
                ok, item = ch.try_recv(zero_copy=zero_copy)
                if ok:
                    if item is EndOfStream:
                        self._retire_worker(idx)
                        break
                    self._last_worker_id = wid
                    self._cursor = (idx + 1) % n_active
                    return item
            else:
                found, late_item, late_wid = self._check_disconnected_workers(zero_copy=zero_copy)
                if found:
                    self._last_worker_id = late_wid
                    return late_item
                if not self._active_workers:
                    return EndOfStream

                if self._waitset is not None:
                    wait_ms = 5
                    if deadline is not None:
                        rem = deadline - time.perf_counter()
                        if rem <= 0:
                            raise TimeoutError("Timed out waiting for batch from any worker.")
                        wait_ms = max(1, min(5, int(rem * 1000) + 1))
                    attachments, _ = self._waitset.wait_and_process_with_timeout(mod.Duration.from_millis(wait_ms))
                    if attachments:
                        for wid in self._active_workers:
                            lst = self._channels[wid].data_listener
                            if lst is not None:
                                lst.try_wait()
                else:
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise TimeoutError("Timed out waiting for batch from any worker.")
                    time.sleep(0.0002)

        return EndOfStream

    def recv_next(self, *, zero_copy: bool | None = None, timeout_s: float | None = None) -> Any:
        """Receive the next batch from the worker pool (returns :data:`EndOfStream` when done)."""
        if not self._opened:
            self.open_consumer()
        if getattr(self, "_closed", True):
            raise ChannelClosedError("Iceoryx2WorkerTransport is closed.")
        zc = self.zero_copy if zero_copy is None else zero_copy
        if self.deterministic:
            return self._recv_deterministic(zero_copy=zc, timeout_s=timeout_s)
        return self._recv_any_ready(zero_copy=zc, timeout_s=timeout_s)

    def __iter__(self) -> Iterator[Any]:
        if not self._opened:
            self.open_consumer()
        return self

    def __next__(self) -> Any:
        item = self.recv_next()
        if item is EndOfStream:
            raise StopIteration
        return item

    def close(self) -> None:
        """Close all worker channels, WaitSet guards, and shared ``iceoryx2`` node."""
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if os.getpid() != getattr(self, "_owner_pid", -1):
            self._waitset_guards.clear()
            self._waitset = None
            self._channels.clear()
            self._active_workers.clear()
            self._node = None
            return

        for guard in self._waitset_guards.values():
            with contextlib.suppress(Exception):
                guard.delete()
        self._waitset_guards.clear()

        if self._waitset is not None:
            with contextlib.suppress(Exception):
                self._waitset.delete()
            self._waitset = None

        for ch in self._channels:
            ch.close()
        self._channels.clear()
        self._active_workers.clear()
        self._node = None

    def __enter__(self) -> Iceoryx2WorkerTransport:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Decoupled Multi-Publisher RL Rollout Channel
# ---------------------------------------------------------------------------


class Iceoryx2RolloutPublisher:
    """Independent rollout actor publisher for :class:`Iceoryx2RolloutChannel`."""

    def __init__(
        self,
        service_name: str,
        event_service_name: str | None,
        *,
        max_publishers: int,
        max_subscribers: int,
        buffer_size: int,
        max_borrowed_samples: int,
        initial_max_slice_len: int,
        allocation_strategy: str,
        drop_on_full: bool,
    ) -> None:
        mod = _require_iox2()
        self._closed = True
        self._owner_pid = os.getpid()
        self._drop_on_full = drop_on_full
        self._node: Any = None
        self._data_svc: Any = None
        self._pub: Any = None
        self._ev_svc: Any = None
        self._notifier: Any = None
        try:
            self._node = _create_iox2_node()
            self._closed = False

            def _open_data() -> Any:
                return (
                    self._node.service_builder(mod.ServiceName.new(service_name))
                    .publish_subscribe(mod.Slice[ctypes.c_uint8])
                    .max_publishers(max_publishers)
                    .max_subscribers(max_subscribers)
                    .max_nodes(max_publishers + max_subscribers + 4)
                    .history_size(0)
                    .subscriber_max_buffer_size(buffer_size)
                    .subscriber_max_borrowed_samples(max_borrowed_samples)
                    .enable_safe_overflow(drop_on_full)
                    .open_or_create()
                )

            self._data_svc = _open_or_create_retry(_open_data)
            strategy = (
                mod.BackpressureStrategy.DiscardData if drop_on_full else mod.BackpressureStrategy.RetryUntilDelivered
            )
            self._pub = (
                self._data_svc.publisher_builder()
                .initial_max_slice_len(initial_max_slice_len)
                .allocation_strategy(_resolve_allocation_strategy(allocation_strategy))
                .max_loaned_samples(1)
                .backpressure_strategy(strategy)
                .create()
            )
            if event_service_name is not None:
                self._ev_svc = _open_or_create_retry(
                    lambda: (
                        self._node.service_builder(mod.ServiceName.new(event_service_name))
                        .event()
                        .max_notifiers(max_publishers)
                        .max_listeners(max_subscribers)
                        .max_nodes(max_publishers + max_subscribers + 4)
                        .open_or_create()
                    )
                )
                self._notifier = self._ev_svc.notifier_builder().create()
        except BaseException:
            self.close()
            raise

    def wait_for_subscriber(self, timeout_s: float = 30.0) -> bool:
        """Wait until at least one trainer/replay subscriber is connected."""
        deadline = time.perf_counter() + timeout_s
        while self._data_svc.dynamic_config.number_of_subscribers == 0:
            if self._closed or time.perf_counter() >= deadline:
                return False
            time.sleep(0.001)
        self._pub.update_connections()
        return True

    def publish(self, rollout_batch: Any) -> int:
        """Publish a variable-size RL rollout PyTree zero-copy; returns subscriber delivery count."""
        if getattr(self, "_closed", True):
            raise ChannelClosedError("Iceoryx2RolloutPublisher is closed.")
        plan = _build_pack_plan(rollout_batch)
        while True:
            self._pub.update_connections()
            sample_mut = _pack_plan_into_shm(plan, self._pub)
            n_recv = int(sample_mut.send())
            if n_recv > 0:
                if self._notifier is not None:
                    with contextlib.suppress(Exception):
                        self._notifier.notify()
                return n_recv
            if self._drop_on_full or self._closed or self._data_svc.dynamic_config.number_of_subscribers == 0:
                return 0
            if self._notifier is not None:
                with contextlib.suppress(Exception):
                    self._notifier.notify()
            time.sleep(0.0005)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if os.getpid() != getattr(self, "_owner_pid", -1):
            self._notifier = None
            self._pub = None
            self._ev_svc = None
            self._data_svc = None
            self._node = None
            return
        for attr in ("_notifier", "_pub"):
            obj = getattr(self, attr, None)
            setattr(self, attr, None)
            if obj is not None:
                with contextlib.suppress(Exception):
                    obj.delete()
        self._ev_svc = None
        self._data_svc = None
        self._node = None

    def __enter__(self) -> Iceoryx2RolloutPublisher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Iceoryx2RolloutSubscriber:
    """Trainer / replay-buffer consumer for :class:`Iceoryx2RolloutChannel`."""

    def __init__(
        self,
        service_name: str,
        event_service_name: str | None,
        *,
        max_publishers: int,
        max_subscribers: int,
        buffer_size: int,
        max_borrowed_samples: int,
        drop_on_full: bool,
        zero_copy: bool,
    ) -> None:
        mod = _require_iox2()
        self._closed = True
        self._owner_pid = os.getpid()
        self._allow_writable = max_subscribers <= 1
        self.zero_copy = zero_copy
        self._node: Any = None
        self._data_svc: Any = None
        self._sub: Any = None
        self._ev_svc: Any = None
        self._listener: Any = None
        try:
            self._node = _create_iox2_node()
            self._closed = False

            def _open_data() -> Any:
                return (
                    self._node.service_builder(mod.ServiceName.new(service_name))
                    .publish_subscribe(mod.Slice[ctypes.c_uint8])
                    .max_publishers(max_publishers)
                    .max_subscribers(max_subscribers)
                    .max_nodes(max_publishers + max_subscribers + 4)
                    .history_size(0)
                    .subscriber_max_buffer_size(buffer_size)
                    .subscriber_max_borrowed_samples(max_borrowed_samples)
                    .enable_safe_overflow(drop_on_full)
                    .open_or_create()
                )

            self._data_svc = _open_or_create_retry(_open_data)
            self._sub = self._data_svc.subscriber_builder().buffer_size(buffer_size).create()

            if event_service_name is not None:
                self._ev_svc = _open_or_create_retry(
                    lambda: (
                        self._node.service_builder(mod.ServiceName.new(event_service_name))
                        .event()
                        .max_notifiers(max_publishers)
                        .max_listeners(max_subscribers)
                        .max_nodes(max_publishers + max_subscribers + 4)
                        .open_or_create()
                    )
                )
                self._listener = self._ev_svc.listener_builder().create()
        except BaseException:
            self.close()
            raise

    def try_receive(self, *, zero_copy: bool | None = None) -> tuple[bool, Any]:
        """Non-blocking receive. Returns ``(has_rollout, rollout_batch)``."""
        if getattr(self, "_closed", True):
            raise ChannelClosedError("Iceoryx2RolloutSubscriber is closed.")
        try:
            sample = self._sub.receive()
        except Exception as exc:
            if "ExceedsMaxBorrows" in str(exc):
                gc.collect()
                sample = self._sub.receive()
            else:
                raise
        if sample is None:
            return False, None
        zc = self.zero_copy if zero_copy is None else zero_copy
        return True, unpack_pytree_from_sample(sample, zero_copy=zc, allow_writable=self._allow_writable)

    def receive(self, *, timeout_s: float | None = None, zero_copy: bool | None = None) -> Any:
        """Receive one rollout batch, waiting up to ``timeout_s`` (or indefinitely if ``None``)."""
        ok, item = self.try_receive(zero_copy=zero_copy)
        if ok:
            return item

        mod = _require_iox2()
        deadline = None if timeout_s is None else (time.perf_counter() + timeout_s)
        while not self._closed:
            if self._listener is not None:
                wait_ms = 5
                if deadline is not None:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        raise TimeoutError("Timed out waiting for RL rollout batch.")
                    wait_ms = max(1, min(5, int(rem * 1000) + 1))
                self._listener.timed_wait(mod.Duration.from_millis(wait_ms))
            else:
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError("Timed out waiting for RL rollout batch.")
                time.sleep(0.0005)
            ok, item = self.try_receive(zero_copy=zero_copy)
            if ok:
                return item
        raise ChannelClosedError("Iceoryx2RolloutSubscriber was closed while waiting.")

    def receive_batch(
        self,
        max_items: int,
        *,
        timeout_s: float | None = None,
        zero_copy: bool | None = None,
    ) -> list[Any]:
        """Collect up to ``max_items`` rollout batches (waits for at least 1, then drains ready)."""
        if max_items <= 0:
            return []
        items = [self.receive(timeout_s=timeout_s, zero_copy=zero_copy)]
        while len(items) < max_items:
            try:
                ok, item = self.try_receive(zero_copy=zero_copy)
            except Exception as exc:
                if "ExceedsMaxBorrows" in str(exc):
                    break
                raise
            if not ok:
                break
            items.append(item)
        return items

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if os.getpid() != getattr(self, "_owner_pid", -1):
            self._sub = None
            self._listener = None
            self._ev_svc = None
            self._data_svc = None
            self._node = None
            return
        for attr in ("_sub", "_listener"):
            obj = getattr(self, attr, None)
            setattr(self, attr, None)
            if obj is not None:
                with contextlib.suppress(Exception):
                    obj.delete()
        self._ev_svc = None
        self._data_svc = None
        self._node = None

    def __enter__(self) -> Iceoryx2RolloutSubscriber:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class Iceoryx2RolloutChannel:
    """Decoupled pub-sub channel descriptor for RL rollout actors -> trainer/replay streaming.

    Independent rollout processes (e.g. vLLM / SGLang actors) call :meth:`open_publisher`
    while trainer / replay-buffer processes call :meth:`open_subscriber` using the same
    ``topic`` / ``run_id``. Supports variable-size PyTrees (``prompt_ids``,
    ``completion_ids``, ``rewards``, ``logprobs``, multimodal ``images``) with zero-copy SHM.
    """

    topic: str = "rollouts"
    run_id: str = ""
    namespace: str = "litdata/rl"
    max_publishers: int = 32
    max_subscribers: int = 4
    buffer_size: int = 32
    max_borrowed_samples: int = 32
    initial_max_slice_len: int = 2 * 1024 * 1024
    allocation_strategy: str = "power_of_two"
    use_events: bool = True
    drop_on_full: bool = False
    zero_copy: bool = True

    def __post_init__(self) -> None:
        if not self.run_id:
            object.__setattr__(self, "run_id", _generate_run_id())

    @property
    def service_name(self) -> str:
        return f"{self.namespace}/{self.run_id}/{self.topic}"

    @property
    def event_service_name(self) -> str | None:
        return f"{self.namespace}/{self.run_id}/{self.topic}/ev" if self.use_events else None

    def open_publisher(self) -> Iceoryx2RolloutPublisher:
        """Open a publisher endpoint in a rollout worker process."""
        return Iceoryx2RolloutPublisher(
            self.service_name,
            self.event_service_name,
            max_publishers=self.max_publishers,
            max_subscribers=self.max_subscribers,
            buffer_size=self.buffer_size,
            max_borrowed_samples=self.max_borrowed_samples,
            initial_max_slice_len=self.initial_max_slice_len,
            allocation_strategy=self.allocation_strategy,
            drop_on_full=self.drop_on_full,
        )

    def open_subscriber(self, *, zero_copy: bool | None = None) -> Iceoryx2RolloutSubscriber:
        """Open a subscriber endpoint in a trainer / replay-buffer process."""
        return Iceoryx2RolloutSubscriber(
            self.service_name,
            self.event_service_name,
            max_publishers=self.max_publishers,
            max_subscribers=self.max_subscribers,
            buffer_size=self.buffer_size,
            max_borrowed_samples=self.max_borrowed_samples,
            drop_on_full=self.drop_on_full,
            zero_copy=self.zero_copy if zero_copy is None else zero_copy,
        )
