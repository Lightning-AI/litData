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
import contextlib
import copy
import functools
import logging
import math
import mmap
import os
import struct
import threading
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections import OrderedDict, defaultdict, namedtuple
from collections.abc import Callable, Sequence
from copy import deepcopy
from datetime import datetime
from io import BytesIO, FileIO
from multiprocessing import Queue
from threading import Event
from time import sleep, time
from typing import Any

import numpy as np
import torch

from litdata._rust import get_rust_module
from litdata.constants import (
    _DEBUG,
    _FORCE_DOWNLOAD_TIME,
    _MAX_WAIT_TIME,
    _NUMPY_DTYPES_MAPPING,
    _POLARS_AVAILABLE,
    _PYARROW_AVAILABLE,
    _TORCH_DTYPES_MAPPING,
)
from litdata.debugger import CAT_DELETE, trace_span
from litdata.exceptions import ChunkWaitTimeoutError
from litdata.streaming.framed_zstd import (
    _FRAME_STRUCT,
    _FRAMED_VERSION,
    _PREFIX_STRUCT,
    FramedHeader,
    FrameSpec,
    frame_index_for_item,
    inflate_frame,
    is_framed_chunk,
    make_zstd_codec,
    parse_compression_level,
    parse_framed_header,
)
from litdata.streaming.posix_fast import advise_willneed, madvise_mmap, posix_page_bytes
from litdata.streaming.serializers import (
    _SERIALIZERS,
    BooleanSerializer,
    BytesSerializer,
    FloatSerializer,
    IntegerSerializer,
    JsonLeaf,
    NoHeaderNumpySerializer,
    NoHeaderTensorSerializer,
    NumpySerializer,
    Serializer,
    StringSerializer,
    TensorSerializer,
)
from litdata.utilities._pytree import SUPPORTED_NODES, PyTree, TreeSpec, tree_flatten, tree_unflatten
from litdata.utilities.encryption import Encryption, EncryptionLevel

Interval = namedtuple("Interval", ["chunk_start", "roi_start_idx", "roi_end_idx", "chunk_end"])

logger = logging.getLogger("litdata.streaming.item_loader")

_BATCH_SKIP = object()
_UNSET = object()
_HAS_PREAD = hasattr(os, "pread")
_DEFAULT_OFFSET_CACHE_MAX = 64

_NUMPY_TO_TORCH_DTYPE: dict[np.dtype, torch.dtype] = {}
for _np_name, _torch_name in (
    ("bool", "bool"),
    ("uint8", "uint8"),
    ("int8", "int8"),
    ("int16", "int16"),
    ("int32", "int32"),
    ("int64", "int64"),
    ("uint16", "uint16"),
    ("uint32", "uint32"),
    ("uint64", "uint64"),
    ("float16", "float16"),
    ("float32", "float32"),
    ("float64", "float64"),
    ("complex64", "complex64"),
    ("complex128", "complex128"),
):
    _tdt = getattr(torch, _torch_name, None)
    if _tdt is not None:
        _NUMPY_TO_TORCH_DTYPE[np.dtype(_np_name)] = _tdt

_TORCH_DTYPE_TO_RUST_ID: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float64: 2,
    torch.complex64: 4,
    torch.complex128: 6,
    torch.float16: 8,
    torch.bfloat16: 10,
    torch.uint8: 11,
    torch.int8: 12,
    torch.int16: 13,
    torch.int32: 15,
    torch.int64: 17,
    torch.bool: 19,
}
_rust_u16 = getattr(torch, "uint16", None)
if _rust_u16 is not None:
    _TORCH_DTYPE_TO_RUST_ID[_rust_u16] = 20


def _tensor_to_writable_buf(t: torch.Tensor) -> np.ndarray:
    """Return a zero-copy writable C-contiguous uint8 NumPy view of a CPU tensor (bfloat16 & 0-elem safe)."""
    return t.reshape(-1).view(torch.uint8).numpy()


_RUST_BUILTIN_DESER: dict[type, Any] = {
    NoHeaderTensorSerializer: NoHeaderTensorSerializer.deserialize,
    TensorSerializer: TensorSerializer.deserialize,
    NoHeaderNumpySerializer: NoHeaderNumpySerializer.deserialize,
    NumpySerializer: NumpySerializer.deserialize,
    IntegerSerializer: IntegerSerializer.deserialize,
    FloatSerializer: FloatSerializer.deserialize,
    BooleanSerializer: BooleanSerializer.deserialize,
    BytesSerializer: BytesSerializer.deserialize,
    StringSerializer: StringSerializer.deserialize,
}


_MEMORYVIEW_SAFE_SERIALIZER_NAMES = frozenset(
    {
        "IntegerSerializer",
        "FloatSerializer",
        "StringSerializer",
        "BooleanSerializer",
        "JsonSerializer",
        "NumpyScalarSerializer",
        "PickleSerializer",
        "FusedJPEGDecoder",
    }
)
_ARROW_ACCESSOR_CACHE_MAX = 4
_TENSOR_HEADER_STRUCT = struct.Struct(">II")
_NUMPY_HEADER_STRUCT = struct.Struct("=II")
_I64_STRUCT = struct.Struct("<q")
_F64_STRUCT = struct.Struct("<d")
_U8_STRUCT = struct.Struct("<B")
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def _is_custom_serializer(ser: Serializer, default_ser: Serializer | None) -> bool:
    """True when ``ser`` differs from the built-in default (subclass or modified public config)."""
    if default_ser is None or type(ser) is not type(default_ser):
        return True
    ser_dict = getattr(ser, "__dict__", None)
    def_dict = getattr(default_ser, "__dict__", None)
    if ser_dict is None and def_dict is None:
        return False
    if ser_dict is None or def_dict is None:
        return True
    ser_cfg = {k: v for k, v in ser_dict.items() if not k.startswith("_")}
    def_cfg = {k: v for k, v in def_dict.items() if not k.startswith("_")}
    return ser_cfg != def_cfg


def _treespec_leaf_paths(spec: TreeSpec) -> list[tuple[Any, ...]] | None:
    """Return key/index paths from root to each leaf for dict/list/tuple specs, else ``None``."""
    if spec.is_leaf():
        return [()]
    paths: list[tuple[Any, ...]] = []
    if spec.type is dict:
        for key, child in zip(spec.context, spec.children_specs):
            sub = _treespec_leaf_paths(child)
            if sub is None:
                return None
            for tail in sub:
                paths.append((key, *tail))
        return paths
    if spec.type in (list, tuple):
        for idx, child in enumerate(spec.children_specs):
            sub = _treespec_leaf_paths(child)
            if sub is None:
                return None
            for tail in sub:
                paths.append((idx, *tail))
        return paths
    return None


def _deserialize_arrow_leaf_value(ser: Serializer, val: Any) -> Any:
    """Apply a custom serializer to a value extracted from an Arrow-only IPC column."""
    if isinstance(val, bytes):
        return ser.deserialize(val)
    if isinstance(val, bytearray):
        return ser.deserialize(bytes(val))
    if isinstance(val, memoryview):
        raw: Any = val if type(ser).__name__ in _MEMORYVIEW_SAFE_SERIALIZER_NAMES else bytes(val)
        return ser.deserialize(raw)
    if isinstance(val, str):
        return ser.deserialize(val.encode("utf-8"))
    if isinstance(val, bool):
        return ser.deserialize(b"\x01" if val else b"\x00")
    if isinstance(val, int) and _I64_MIN <= val <= _I64_MAX:
        return ser.deserialize(_I64_STRUCT.pack(val))
    if isinstance(val, float):
        return ser.deserialize(_F64_STRUCT.pack(val))
    return val


def _pread_exact(fd: int, size: int, offset: int, handle: FileIO | None = None) -> bytes:
    """Read ``size`` bytes at ``offset`` using lock-free ``os.pread`` on POSIX."""
    if size <= 0:
        return b""
    if _HAS_PREAD and fd >= 0:
        data = os.pread(fd, size, offset)
        if len(data) == size or not data:
            return data
        parts = [data]
        total = len(data)
        while total < size:
            part = os.pread(fd, size - total, offset + total)
            if not part:
                break
            parts.append(part)
            total += len(part)
        return b"".join(parts)
    if handle is None:
        raise OSError("Neither a valid file descriptor nor file handle is open.")
    handle.seek(offset)
    data = handle.read(size)
    if len(data) == size or not data:
        return data
    parts = [data]
    total = len(data)
    while total < size:
        part = handle.read(size - total)
        if not part:
            break
        parts.append(part)
        total += len(part)
    return b"".join(parts)


def _clone_serializer(serializer: Serializer) -> Serializer:
    """Clone a serializer so per-worker/per-thread mutable state is never shared."""
    try:
        return copy.copy(serializer)
    except Exception:
        try:
            return deepcopy(serializer)
        except Exception:
            return serializer


# Cap for cheap leaves (text / nested JSON). Images/video scale down from avg bytes.
_DEFAULT_BATCH_ROWS = 256
_AUTO_WINDOW_BYTES = 16 << 20  # ~16MB of on-disk samples per decode window
# C++ / per-row deserialize is not amortizable. A window smaller than
# ``item_shuffle_window`` (default 256) re-decodes the same JPEG ~16×.
_PER_ITEM_LEAF = frozenset(
    {
        "jpeg",
        "pil",
        "image",
        "video",
        "audio",
        "file",
        "mesh",
        "pdf",
        "nifti",
        "tiff",
        "jpeg_array",
    }
)
_HEAVY_LEAF = frozenset(
    {
        *_PER_ITEM_LEAF,
        "tensor",
        "no_header_tensor",
        "graph",
    }
)
# Trailing Arrow IPC of the original rows. Nested Python decode is ~5–15× slower than
# Arrow ``to_pylist``; old readers ignore bytes past the last item offset.
_ARROW_FOOTER_MAGIC = b"LDARW01\0"
# Arrow IPC *file* magic (uncompressed directory + per-batch bodies). Stream
# footers from older writers start with a continuation / schema message instead.
_ARROW_IPC_FILE_MAGIC = b"ARROW1"


def _parse_batch_decode(value: Any) -> int | None:
    """``None`` means ``auto``. ``0`` = per item, ``-1`` = whole chunk, ``N`` = window."""
    if value is None:
        return None
    if isinstance(value, bool):
        return -1 if value else 0
    if isinstance(value, int):
        return -1 if value < 0 else value
    key = str(value).strip().lower()
    if key in {"auto", ""}:
        return None
    if key in {"0", "false", "no", "off", "item"}:
        return 0
    if key in {"all", "chunk", "true", "yes", "on"}:
        return -1
    try:
        parsed = int(key)
    except ValueError:
        return None
    return -1 if parsed < 0 else parsed


def _avg_sample_bytes(chunks: Sequence[Any] | None) -> int:
    if not chunks:
        return 0
    total_b = 0
    total_n = 0
    for chunk in chunks[:16]:
        nbytes = int(chunk.get("chunk_bytes") or 0)
        n_items = int(chunk.get("chunk_size") or 0)
        if nbytes > 0 and n_items > 0:
            total_b += nbytes
            total_n += n_items
    return total_b // total_n if total_n else 0


def _leaf_key(name: str) -> str:
    return name.split(":", 1)[0].lower()


def _item_only_batch(batch_rows: int | None) -> bool:
    """``0`` / ``1`` decode the requested row; ``-1`` / ``N>1`` keep a window."""
    return batch_rows is not None and 0 <= batch_rows <= 1


def _auto_batch_rows(data_format: list[str] | None, chunks: Sequence[Any] | None = None) -> int:
    """Pick a window from leaf types and mean on-disk sample size.

    Text/nested stay at 256 (measured winner). JPEG / image / audio always use
    1 (decode only the requested row) so shuffle cannot re-decode a dropped
    window. Large tensors still scale toward 1 from mean on-disk bytes.
    """
    avg = _avg_sample_bytes(chunks)
    keys = [_leaf_key(name) for name in (data_format or [])]
    if any(key in _PER_ITEM_LEAF for key in keys):
        return 1
    heavy = any(key in _HEAVY_LEAF for key in keys)
    if avg >= 1 << 20:
        return 1
    if heavy:
        if avg >= 256 << 10:
            return 8
        if avg >= 64 << 10:
            return 16
        return 32
    if avg >= 64 << 10:
        return max(1, min(_DEFAULT_BATCH_ROWS, _AUTO_WINDOW_BYTES // avg))
    return _DEFAULT_BATCH_ROWS


def _batch_rows_for_format(
    data_format: list[str] | None,
    chunks: Sequence[Any] | None = None,
    batch_decode: Any = "auto",
) -> int:
    """How many items to deserialize together. ``0`` = per item, ``-1`` = whole chunk.

    Default is ``auto`` (format + sample size). ``StreamingDataset(batch_decode=...)``
    wins; ``LITDATA_BATCH_DECODE`` / ``LITDATA_BATCH_ROWS`` apply only when the
    dataset is still ``auto``.
    """
    parsed = _parse_batch_decode(batch_decode)
    if parsed is None:
        raw = os.getenv("LITDATA_BATCH_DECODE")
        if raw is not None and raw.strip():
            env_parsed = _parse_batch_decode(raw)
            if env_parsed is not None:
                return env_parsed
        raw_n = os.getenv("LITDATA_BATCH_ROWS")
        if raw_n is not None and raw_n.strip():
            with contextlib.suppress(ValueError):
                return max(0, int(raw_n))
        return _auto_batch_rows(data_format, chunks)
    return parsed


def _unwrap_arrow_sample(value: Any) -> Any:
    """Drop :class:`JsonLeaf` wrappers so Arrow sees plain Python values."""
    if isinstance(value, JsonLeaf):
        return _unwrap_arrow_sample(value.value)
    if isinstance(value, dict):
        return {key: _unwrap_arrow_sample(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unwrap_arrow_sample(item) for item in value]
    return value


def _arrow_ipc_write_options(compression: str | None = "zstd") -> Any:
    """Arrow IPC compression (C++ inflate on ``get_batch`` / ``open_file``), or ``None``."""
    if not compression or not _PYARROW_AVAILABLE:
        return None
    import pyarrow as pa

    try:
        return pa.ipc.IpcWriteOptions(compression=compression)
    except (TypeError, ValueError, pa.ArrowInvalid, pa.ArrowNotImplementedError):
        return None


def append_arrow_row_footer(data: bytes, samples: list[Any], ipc_compression: str | None = None) -> bytes:
    """Append a trailing Arrow IPC *file* when every sample is a dict (nested HF rows).

    Record batches are ``_DEFAULT_BATCH_ROWS`` (256) so the reader can
    ``open_file`` + ``get_batch(i)`` without inflating the whole chunk.
    ``ipc_compression`` (e.g. ``"zstd"``) is Arrow ``IpcWriteOptions`` — C++ inflate
    per batch. It is off unless the writer asked for compression. LitData whole-file
    ``compression="zstd"`` is a different wrap and is skipped for nested chunks.
    """
    if not samples or not _PYARROW_AVAILABLE:
        return data
    if any(sample is None or not isinstance(sample, dict) for sample in samples):
        return data
    import pyarrow as pa

    try:
        rows = [_unwrap_arrow_sample(sample) for sample in samples]
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                return data
            for key in row:
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        unified = [{key: row.get(key) for key in keys} for row in rows]
        table = pa.Table.from_pylist(unified)
    except (TypeError, pa.ArrowInvalid, pa.ArrowTypeError, ValueError):
        return data
    sink = pa.BufferOutputStream()
    options = _arrow_ipc_write_options(ipc_compression)
    write_kw: dict[str, Any] = {"options": options} if options is not None else {}
    n_rows = table.num_rows
    batch_rows = _DEFAULT_BATCH_ROWS
    with pa.ipc.new_file(sink, table.schema, **write_kw) as writer:
        for start in range(0, n_rows, batch_rows):
            writer.write_table(table.slice(start, min(batch_rows, n_rows - start)))
    ipc = sink.getvalue().to_pybytes()
    return data + ipc + struct.pack("<I", len(ipc)) + _ARROW_FOOTER_MAGIC


def _arrow_footer_span(view: bytes | bytearray | memoryview) -> tuple[int, int] | None:
    """Return ``(start, ipc_len)`` for a trailing Arrow IPC blob, or ``None``."""
    raw = view if isinstance(view, (bytes, bytearray, memoryview)) else memoryview(view)
    if len(raw) < 12:
        return None
    if bytes(raw[-8:]) != _ARROW_FOOTER_MAGIC:
        return None
    ipc_len = struct.unpack_from("<I", raw, len(raw) - 12)[0]
    start = len(raw) - 12 - ipc_len
    if start < 0 or ipc_len <= 0:
        return None
    return start, ipc_len


def _ipc_is_file(ipc: bytes | bytearray | memoryview) -> bool:
    """True when the blob is Arrow IPC file format (``ARROW1``), not a stream."""
    if len(ipc) < 6:
        return False
    return bytes(ipc[:6]) == _ARROW_IPC_FILE_MAGIC


def open_arrow_footer_reader(view: bytes | bytearray | memoryview) -> tuple[Any, bool] | None:
    """Return ``(reader, is_file)`` for a trailing Arrow IPC blob, or ``None``.

    New chunks are IPC *files* (``open_file``). Older stream footers keep
    ``open_stream``.
    """
    if not _PYARROW_AVAILABLE:
        return None
    span = _arrow_footer_span(view)
    if span is None:
        return None
    start, ipc_len = span
    import pyarrow as pa

    ipc = memoryview(view)[start : start + ipc_len]
    try:
        is_file = _ipc_is_file(ipc)
        source = pa.py_buffer(ipc)
        reader = pa.ipc.open_file(source) if is_file else pa.ipc.open_stream(source)
        return reader, is_file
    except (pa.ArrowInvalid, pa.ArrowTypeError, OSError, ValueError, TypeError):
        return None


def load_arrow_footer_table(view: bytes | bytearray | memoryview) -> Any | None:
    """Return the trailing Arrow ``Table``, or ``None`` if the chunk has no footer."""
    opened = open_arrow_footer_reader(view)
    if opened is None:
        return None
    reader, _is_file = opened
    import pyarrow as pa

    try:
        return reader.read_all()
    except (pa.ArrowInvalid, pa.ArrowTypeError, OSError, ValueError):
        return None


def load_arrow_row_footer(view: bytes | bytearray | memoryview) -> list[Any] | None:
    """Return rows from a trailing Arrow IPC table, or ``None`` if the chunk has no footer."""
    table = load_arrow_footer_table(view)
    if table is None:
        return None
    return table.to_pylist()


class _ArrowBatchAccessor:
    """Zero-copy single-row extractor over a PyArrow ``RecordBatch``.

    Reads directly from Arrow buffers via ``memoryview`` for common non-null
    types (primitives, bool, string/large_string, binary/large_binary, and
    list/large_list of binary/string/primitives), falling back to
    ``arr[row].as_py()`` for any nullable or complex column. Eliminates
    whole-batch ``to_pylist()`` heap blowups and batch-eviction thrashing.
    """

    __slots__ = ("_batch", "_extractors", "_views", "_zero_copy_cols", "num_rows")

    def __init__(self, batch: Any) -> None:
        import pyarrow as pa

        self._batch = batch
        self.num_rows = int(batch.num_rows)
        views: list[memoryview] = []
        extractors: list[tuple[str, Callable[[int], Any]]] = []
        zero_copy_cols: dict[str, tuple[str, Any]] = {}
        schema = batch.schema
        names = schema.names

        prim_fmts = (
            (pa.types.is_int64, "q"),
            (pa.types.is_int32, "i"),
            (pa.types.is_int16, "h"),
            (pa.types.is_int8, "b"),
            (pa.types.is_uint64, "Q"),
            (pa.types.is_uint32, "I"),
            (pa.types.is_uint16, "H"),
            (pa.types.is_uint8, "B"),
            (pa.types.is_float64, "d"),
            (pa.types.is_float32, "f"),
        )

        def _prim_fmt(t: Any) -> str | None:
            for pred, fmt in prim_fmts:
                if pred(t):
                    return fmt
            return None

        for col_i, field in enumerate(schema):
            name = names[col_i]
            arr = batch.column(col_i)
            t = field.type
            if arr.null_count == 0:
                bufs = arr.buffers()
                off = int(arr.offset)
                pfmt = _prim_fmt(t)
                if pfmt is not None and len(bufs) >= 2 and bufs[1] is not None:
                    raw_mv = memoryview(bufs[1])
                    mv = raw_mv.cast(pfmt)
                    views.append(mv)
                    views.append(raw_mv)
                    zero_copy_cols[name] = ("float" if pfmt in ("d", "f") else "int", (mv, off))
                    extractors.append((name, lambda r, mv=mv, off=off: mv[off + r]))
                    continue
                if pa.types.is_boolean(t) and len(bufs) >= 2 and bufs[1] is not None:
                    bmv = memoryview(bufs[1])
                    views.append(bmv)
                    zero_copy_cols[name] = ("bool", (bmv, off))
                    extractors.append(
                        (name, lambda r, bmv=bmv, off=off: bool((bmv[(off + r) >> 3] >> ((off + r) & 7)) & 1))
                    )
                    continue
                if (
                    (pa.types.is_string(t) or pa.types.is_large_string(t))
                    and len(bufs) >= 3
                    and bufs[1] is not None
                    and bufs[2] is not None
                ):
                    ofmt = "q" if pa.types.is_large_string(t) else "i"
                    raw_omv = memoryview(bufs[1])
                    omv = raw_omv.cast(ofmt)
                    dmv = memoryview(bufs[2])
                    views.extend((omv, raw_omv, dmv))
                    extractors.append(
                        (
                            name,
                            lambda r, omv=omv, dmv=dmv, off=off: bytes(dmv[omv[off + r] : omv[off + r + 1]]).decode(
                                "utf-8"
                            ),
                        )
                    )
                    continue
                if (
                    (pa.types.is_binary(t) or pa.types.is_large_binary(t))
                    and len(bufs) >= 3
                    and bufs[1] is not None
                    and bufs[2] is not None
                ):
                    ofmt = "q" if pa.types.is_large_binary(t) else "i"
                    raw_omv = memoryview(bufs[1])
                    omv = raw_omv.cast(ofmt)
                    dmv = memoryview(bufs[2])
                    views.extend((omv, raw_omv, dmv))
                    zero_copy_cols[name] = ("binary", (omv, dmv, off))
                    extractors.append(
                        (name, lambda r, omv=omv, dmv=dmv, off=off: bytes(dmv[omv[off + r] : omv[off + r + 1]]))
                    )
                    continue
                if (pa.types.is_list(t) or pa.types.is_large_list(t)) and len(bufs) >= 2 and bufs[1] is not None:
                    val_arr = arr.values
                    vt = t.value_type
                    if val_arr.null_count == 0:
                        lofmt = "q" if pa.types.is_large_list(t) else "i"
                        vbufs = val_arr.buffers()
                        voff = int(val_arr.offset)
                        if (
                            (pa.types.is_binary(vt) or pa.types.is_large_binary(vt))
                            and len(vbufs) >= 3
                            and vbufs[1] is not None
                            and vbufs[2] is not None
                        ):
                            bofmt = "q" if pa.types.is_large_binary(vt) else "i"
                            raw_lomv = memoryview(bufs[1])
                            lomv = raw_lomv.cast(lofmt)
                            raw_bomv = memoryview(vbufs[1])
                            bomv = raw_bomv.cast(bofmt)
                            bdmv = memoryview(vbufs[2])
                            views.extend((lomv, raw_lomv, bomv, raw_bomv, bdmv))

                            def _get_bin_list(
                                r: int, lomv=lomv, bomv=bomv, bdmv=bdmv, off=off, voff=voff
                            ) -> list[bytes]:
                                s = lomv[off + r] + voff
                                e = lomv[off + r + 1] + voff
                                return [bytes(bdmv[bomv[k] : bomv[k + 1]]) for k in range(s, e)]

                            extractors.append((name, _get_bin_list))
                            continue
                        if (
                            (pa.types.is_string(vt) or pa.types.is_large_string(vt))
                            and len(vbufs) >= 3
                            and vbufs[1] is not None
                            and vbufs[2] is not None
                        ):
                            bofmt = "q" if pa.types.is_large_string(vt) else "i"
                            raw_lomv = memoryview(bufs[1])
                            lomv = raw_lomv.cast(lofmt)
                            raw_bomv = memoryview(vbufs[1])
                            bomv = raw_bomv.cast(bofmt)
                            bdmv = memoryview(vbufs[2])
                            views.extend((lomv, raw_lomv, bomv, raw_bomv, bdmv))

                            def _get_str_list(r: int, lomv=lomv, bomv=bomv, bdmv=bdmv, off=off, voff=voff) -> list[str]:
                                s = lomv[off + r] + voff
                                e = lomv[off + r + 1] + voff
                                return [bytes(bdmv[bomv[k] : bomv[k + 1]]).decode("utf-8") for k in range(s, e)]

                            extractors.append((name, _get_str_list))
                            continue
                        vpfmt = _prim_fmt(vt)
                        if vpfmt is not None and len(vbufs) >= 2 and vbufs[1] is not None:
                            raw_lomv = memoryview(bufs[1])
                            lomv = raw_lomv.cast(lofmt)
                            raw_vmv = memoryview(vbufs[1])
                            vmv = raw_vmv.cast(vpfmt)
                            views.extend((lomv, raw_lomv, vmv, raw_vmv))

                            def _get_prim_list(r: int, lomv=lomv, vmv=vmv, off=off, voff=voff) -> list[Any]:
                                s = lomv[off + r] + voff
                                e = lomv[off + r + 1] + voff
                                return vmv[s:e].tolist()

                            extractors.append((name, _get_prim_list))
                            continue
            extractors.append((name, lambda r, arr=arr: arr[r].as_py()))

        self._views = views
        self._extractors = tuple(extractors)
        self._zero_copy_cols = zero_copy_cols

    def get_row(self, rel_idx: int) -> dict[str, Any]:
        return {name: fn(rel_idx) for name, fn in self._extractors}

    def close(self) -> None:
        self._extractors = ()
        self._zero_copy_cols = {}
        for mv in self._views:
            with contextlib.suppress(BufferError, ValueError):
                mv.release()
        self._views.clear()
        self._batch = None


def _as_chunk_index(chunk_index: int) -> int:
    """Normalize sampler / numpy indexes so mmap dict keys stay hash-stable."""
    return int(chunk_index)


def _open_chunk_file(chunk_filepath: str) -> FileIO:
    """Open a chunk for reading, retrying Windows ``PermissionError`` races.

    On Windows, antivirus / ``os.replace`` from decompression can briefly deny
    ``open()`` even after the file exists at the expected size. Retry with a short
    backoff instead of failing the read.
    """
    last_err: PermissionError | None = None
    for attempt in range(20):
        try:
            return open(chunk_filepath, "rb", 0)
        except PermissionError as e:
            last_err = e
            sleep(0.05)
    assert last_err is not None
    raise last_err


# Module-level unflatten callables (not nested closures) so item loaders remain picklable for
# DataLoader workers under the ``spawn`` start method.


class _LeafUnflatten:
    __slots__ = ()

    def __call__(self, leaves: list[Any]) -> Any:
        return leaves[0]


class _DictOfLeavesUnflatten:
    __slots__ = ("keys",)

    def __init__(self, keys: tuple[Any, ...]) -> None:
        self.keys = keys

    def __call__(self, leaves: list[Any]) -> dict[Any, Any]:
        return dict(zip(self.keys, leaves))


class _ListOfLeavesUnflatten:
    __slots__ = ()

    def __call__(self, leaves: list[Any]) -> list[Any]:
        return list(leaves)


class _TupleOfLeavesUnflatten:
    __slots__ = ()

    def __call__(self, leaves: list[Any]) -> tuple[Any, ...]:
        return tuple(leaves)


class _NestedUnflatten:
    __slots__ = ("child_leaf_counts", "child_runners", "context", "unflatten_fn")

    def __init__(
        self,
        unflatten_fn: Any,
        child_runners: list[Any],
        child_leaf_counts: list[int],
        context: Any,
    ) -> None:
        self.unflatten_fn = unflatten_fn
        self.child_runners = child_runners
        self.child_leaf_counts = child_leaf_counts
        self.context = context

    def __call__(self, leaves: list[Any]) -> Any:
        values = []
        start = 0
        for runner, count in zip(self.child_runners, self.child_leaf_counts):
            end = start + count
            # Children that are themselves leaves can index directly; nested children get a slice.
            if count == 1 and isinstance(runner, _LeafUnflatten):
                values.append(leaves[start])
            else:
                values.append(runner(leaves[start:end]))
            start = end
        return self.unflatten_fn(values, self.context)


_LEAF_UNFLATTEN = _LeafUnflatten()
_LIST_OF_LEAVES_UNFLATTEN = _ListOfLeavesUnflatten()
_TUPLE_OF_LEAVES_UNFLATTEN = _TupleOfLeavesUnflatten()


def _compile_treespec_unflatten(spec: TreeSpec) -> Any:
    """Compile a ``TreeSpec`` into a fast, picklable ``leaves -> tree`` callable.

    The stock ``tree_unflatten`` is recursive and slices the leaves list at every node, which
    dominates the per-item cost for typical nested samples. Compiling once per dataset replaces
    that with a tight index walk over the flat leaf list.
    """
    if spec.is_leaf():
        return _LEAF_UNFLATTEN

    # Fast paths for the shapes that dominate StreamingDataset workloads.
    children = spec.children_specs
    if all(child.is_leaf() for child in children):
        if spec.type is dict:
            return _DictOfLeavesUnflatten(tuple(spec.context))
        if spec.type is list:
            return _LIST_OF_LEAVES_UNFLATTEN
        if spec.type is tuple:
            return _TUPLE_OF_LEAVES_UNFLATTEN

    return _NestedUnflatten(
        SUPPORTED_NODES[spec.type].unflatten_fn,
        [_compile_treespec_unflatten(child) for child in children],
        [child.num_leaves for child in children],
        spec.context,
    )


class BaseItemLoader(ABC):
    """The base item loader is responsible to decide how the items within a chunk are loaded."""

    def setup(
        self,
        config: dict,
        chunks: Sequence[Any],
        serializers: dict[str, Serializer],
        region_of_interest: list[tuple[int, int]] | None = None,
        force_download_queue: "Queue | None" = None,
    ) -> None:
        self._config = config
        self._chunks = chunks
        self._serializers = {**serializers}
        self._data_format = self._config["data_format"]
        self._shift_idx = len(self._data_format) * 4  # each item takes 4 bytes
        self.region_of_interest = region_of_interest
        self._force_download_queue = force_download_queue
        # Optional provider of per-chunk readiness Events from PrepareChunksThread.
        self._chunk_ready_provider: Callable[[int], Event] | None = getattr(self, "_chunk_ready_provider", None)
        # Optional provider of a crash from PrepareChunksThread (so waiters fail fast).
        self._prefetch_error_provider: Callable[[], BaseException | None] | None = getattr(
            self, "_prefetch_error_provider", None
        )

        # setup the serializers on restart (fast shallow clone instead of deepcopy)
        custom_indices: list[int] = []
        for idx, data_format in enumerate(self._data_format):
            key = self._data_format_to_key(data_format)
            base = self._serializers[key]
            if _is_custom_serializer(base, _SERIALIZERS.get(key)):
                custom_indices.append(idx)
            serializer = _clone_serializer(base)
            serializer.setup(data_format)
            self._serializers[data_format] = serializer

        # Precompute the per-leaf serializer list and the data spec so the per-item `deserialize`
        # hot path avoids a dict lookup per leaf and a config lookup per item.
        self._serializers_list = [self._serializers[data_format] for data_format in self._data_format]
        self._rust_field_specs: list[str] | None = None
        self._rust_ring_compatible: bool = False
        if hasattr(self, "_rust_ready_paths"):
            self._rust_ready_paths.clear()
        self._custom_serializer_indices = tuple(custom_indices)
        self._has_custom_serializers = bool(self._custom_serializer_indices)
        self._data_spec = self._config["data_spec"]
        self._custom_arrow_paths: tuple[tuple[tuple[Any, ...], int], ...] | None = None
        if self._has_custom_serializers and isinstance(self._data_spec, TreeSpec):
            all_paths = _treespec_leaf_paths(self._data_spec)
            if all_paths is not None and len(all_paths) == len(self._serializers_list):
                self._custom_arrow_paths = tuple((all_paths[i], i) for i in self._custom_serializer_indices)
        is_cfg_dict = isinstance(self._config, dict)
        raw_level = self._config.get("compression_level") if is_cfg_dict else None
        self._compression_level = parse_compression_level(raw_level)
        self._sample_compression = self._compression_level == "sample"
        self._is_encrypted = bool(self._config.get("encryption")) if is_cfg_dict else False
        self._is_mds = is_cfg_dict and self._config.get("format") == "mds"
        self._bytes_leaf_mask = tuple(
            type(s).__name__ not in _MEMORYVIEW_SAFE_SERIALIZER_NAMES for s in self._serializers_list
        )
        self._any_bytes_leaf = any(self._bytes_leaf_mask)
        self._needs_owned_slice = self._any_bytes_leaf
        # Compile a specialized unflatten for this dataset's fixed treespec. Falls back to the
        # stock pytree path only when there is no data_spec (e.g. some parquet/MDS shapes).
        self._unflatten = (
            _compile_treespec_unflatten(self._data_spec) if isinstance(self._data_spec, TreeSpec) else None
        )
        # Fixed size-header layout: one little-endian uint32 per leaf.
        # Keep a format string (pickle-friendly) rather than a ``struct.Struct`` instance.
        self._sizes_fmt = "<" + "I" * len(self._data_format) if self._data_format else None
        self._sizes_struct = struct.Struct(self._sizes_fmt) if self._sizes_fmt else None
        self._batch_rows = _batch_rows_for_format(
            list(self._data_format) if self._data_format else None,
            chunks,
            getattr(self, "_batch_decode", "auto"),
        )

    def set_batch_decode(self, batch_decode: Any) -> None:
        """``auto`` / ``0`` / ``N`` / ``all``. Default loaders ignore this."""
        del batch_decode

    def force_download(self, chunk_index: int) -> None:
        force_download_queue = getattr(self, "_force_download_queue", None)
        if force_download_queue:
            force_download_queue.put(chunk_index)

    def set_posix_fast(self, enabled: bool, keep: int = 4, *, willneed: bool = True) -> None:
        """Enable in-place parallel-FS reads (Vast/NFS). Default loaders ignore this."""
        del keep, willneed

    def warm_posix_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        """Advise and mmap ``chunk_filepath`` without making it the current item (POSIX-fast)."""
        self.pre_load_chunk(chunk_index, chunk_filepath)

    def set_mmap_allowed_chunks(self, chunk_indexes: set[int]) -> None:
        """Declare which chunks are safe to memory-map (i.e. not shared with another worker).

        Only ``PyTreeLoader`` acts on this; other loaders ignore it. Memory-mapping a chunk that a
        co-worker may delete/replace while it is mapped can crash with SIGSEGV (see issues #459,
        #756), so only non-shared chunks are mapped.
        """

    def set_chunk_ready_provider(self, provider: Callable[[int], Event] | None) -> None:
        """Install a provider of per-chunk readiness Events from the prefetch thread."""
        self._chunk_ready_provider = provider

    def set_prefetch_error_provider(self, provider: Callable[[], BaseException | None] | None) -> None:
        """Install a provider that returns a prefetch-thread crash, if any."""
        self._prefetch_error_provider = provider

    def _raise_if_prefetch_crashed(self, chunk_filepath: str) -> None:
        """Re-raise a PrepareChunksThread crash so waiters do not time out as FileNotFoundError."""
        prefetch_error_provider = getattr(self, "_prefetch_error_provider", None)
        if prefetch_error_provider is None:
            return
        err = prefetch_error_provider()
        if err is None:
            return
        raise RuntimeError(
            f"Chunk prefetch thread crashed while waiting for {chunk_filepath}. "
            f"Original error: {type(err).__name__}: {err}"
        ) from err

    def _wait_until_chunk_ready(self, chunk_index: int, chunk_filepath: str, filesize_bytes: int) -> None:
        """Block until ``chunk_filepath`` exists and is at least ``filesize_bytes``.

        Prefers the in-process readiness Event (set by ``PrepareChunksThread`` after download /
        decompress) and falls back to a short filesystem poll so co-worker downloads still work.

        If a readiness Event is already set but the file is missing (e.g. the chunk was deleted
        after a prior download), clear the Event and sleep so we do not busy-spin and starve the
        prefetch thread under the GIL.

        Without a prefetch thread / force-download queue (local uncompressed caches), the chunk
        should already be on disk — fail fast instead of polling for ``_MAX_WAIT_TIME`` (often the
        same as the test timeout), which otherwise looks like a DataLoader worker hang.

        Attributes are read via ``getattr`` because some loaders (e.g. ``ParquetLoader``) do not
        call ``BaseItemLoader.setup``, and unit tests may invoke this helper before setup.
        """
        start_time = time()
        requested_force_download = False
        chunk_ready_provider = getattr(self, "_chunk_ready_provider", None)
        force_download_queue = getattr(self, "_force_download_queue", None)
        # Remote/prefetch path keeps the long timeout; local-only missing files fail quickly.
        max_wait = (
            _MAX_WAIT_TIME
            if chunk_ready_provider is not None or force_download_queue is not None
            else min(2.0, float(_MAX_WAIT_TIME))
        )

        while True:
            self._raise_if_prefetch_crashed(chunk_filepath)
            if os.path.exists(chunk_filepath) and os.stat(chunk_filepath).st_size >= filesize_bytes:
                return

            if chunk_ready_provider is not None:
                remaining = max_wait - (time() - start_time)
                if remaining <= 0:
                    raise ChunkWaitTimeoutError(chunk_filepath, time() - start_time)
                event = chunk_ready_provider(chunk_index)
                # Wait for prefetch to publish. Force-download is a last resort after
                # ``_FORCE_DOWNLOAD_TIME`` (default 30s) — not on the first wait.
                signaled = event.wait(timeout=min(1.0, remaining))
                if signaled and not (
                    os.path.exists(chunk_filepath) and os.stat(chunk_filepath).st_size >= filesize_bytes
                ):
                    # Stale signal after delete (clear_chunk_ready may have been skipped).
                    # Chunk-ready is set only after decompress/finalize, so this is safe.
                    event.clear()
                    sleep(0.05)
            else:
                sleep(0.1)

            # Retry force-download after the grace period if the first request was deferred.
            # Tests override ``force_download`` to assert this path is reached.
            if not requested_force_download and (time() - start_time) > _FORCE_DOWNLOAD_TIME:
                if _DEBUG:
                    print(f"[ItemLoader] Requested force download for {chunk_filepath} at {datetime.now().isoformat()}")
                self.force_download(chunk_index)
                requested_force_download = True

            if (time() - start_time) > max_wait:
                raise ChunkWaitTimeoutError(chunk_filepath, time() - start_time)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Prefetch-thread handles are process-local and reattached after worker spawn.
        state["_chunk_ready_provider"] = None
        state["_force_download_queue"] = None
        state["_prefetch_error_provider"] = None
        # ``struct.Struct`` is not picklable; rebuild from ``_sizes_fmt`` after unpickle.
        state["_sizes_struct"] = None
        return state

    @functools.lru_cache(maxsize=128)
    def _data_format_to_key(self, data_format: str) -> str:
        if ":" in data_format:
            serialier, serializer_sub_type = data_format.split(":")
            if serializer_sub_type in self._serializers:
                return serializer_sub_type
            return serialier
        return data_format

    def shallow_clone_for_thread(self) -> "BaseItemLoader":
        """Return an independent loader sharing read-only schema/config for threaded workers."""
        return deepcopy(self)

    def state_dict(self) -> dict:
        return {}

    @abstractmethod
    def generate_intervals(self) -> list[Interval]:
        """Returns a list of intervals.

        The structure is: [chunk_start, region_of_interest_start, region_of_interest_end, chunk_end]

        region_of_interest: indicates the indexes a chunk our StreamingDataset is allowed to read.
        """

    @abstractmethod
    def pre_load_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        """Logic to load the chunk in background to gain some time."""

    @abstractmethod
    def load_item_from_chunk(
        self,
        index: int,
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
    ) -> Any:
        """Returns an item loaded from a chunk."""

    def load_item_from_bytes(
        self,
        raw_bytes: bytes,
        chunk_index: int,
    ) -> Any:
        """Returns an item loaded from bytes."""
        raise NotImplementedError("The `load_item_from_bytes` method is not implemented for this item loader.")

    @abstractmethod
    def delete(self, chunk_index: int, chunk_filepath: str) -> None:
        """Delete a chunk from the local filesystem."""

    @abstractmethod
    def encode_data(self, data: list[bytes], sizes: list[int], flattened: list[Any]) -> Any:
        pass


class PyTreeLoader(BaseItemLoader):
    """The Pytree Loader is the default loader of the Cache object."""

    def __init__(self, batch_decode: Any = "auto") -> None:
        super().__init__()
        self._batch_decode: Any = batch_decode
        self._chunk_filepath: str | None = None
        self._decrypted_chunks: dict[int, bytes] = {}
        self._open_handle: FileIO | None = None
        # Memory-map + cached offset table for the current chunk, used only for chunks that are
        # safe to map (non-shared, unencrypted). Per-item reads then become one mmap slice instead
        # of two `seek`+`read` syscalls on the unbuffered handle.
        self._mmap: mmap.mmap | None = None
        # Owned copy of the chunk offset table as plain ints (not a view into the mmap).
        self._offsets: list[int] | None = None
        self._mmap_allowed_chunks: set[int] = set()
        self._posix_fast = False
        self._mmap_keep = 1
        self._mapped: OrderedDict[int, tuple[mmap.mmap, list[int], str]] = OrderedDict()
        self._mmap_handles: dict[int, FileIO] = {}
        self._page: memoryview | bytes | None = None
        self._page_chunk: int | None = None
        self._page_start = 0
        self._page_end = 0
        self._page_byte0 = 0
        self._page_bytes = 0
        self._mmap_view: memoryview | None = None
        self._posix_willneed = True
        # Optional decode window (parquet row-group style). Sized from data_format.
        self._mmap_chunk_index: int | None = None
        self._chunk_rows: list[Any] | None = None
        self._chunk_rows_index: int | None = None
        self._batch_rows: int | None = None
        self._win_start = 0
        self._arrow_table: Any | None = None
        self._arrow_table_index: int | None = None
        self._arrow_reader: Any | None = None
        self._arrow_reader_index: int | None = None
        self._arrow_reader_is_file = False
        self._arrow_accessors: dict[int, _ArrowBatchAccessor] | None = None
        self._arrow_stream_ends: list[int] | None = None
        self._arrow_mm_source: Any = None
        self._framed_meta: dict[int, FramedHeader | None] = {}
        self._framed_decompressor: Any | None = None
        self._framed_inflate_buf: bytes | memoryview | None = None
        self._framed_inflate_key: tuple[int, int] | None = None
        self._compression_level = "chunk"
        self._sample_compression = False
        self._open_fd: int = -1
        self._offset_cache: OrderedDict[tuple[int, str], list[int]] = OrderedDict()
        self._offset_cache_max: int = _DEFAULT_OFFSET_CACHE_MAX
        self._offset_cache_lock: threading.Lock = threading.Lock()
        self._no_arrow_chunks: set[int] = set()
        self._skip_batched_chunk: int | None = None
        self._is_encrypted: bool = False
        self._is_mds: bool = False
        self._bytes_leaf_mask: tuple[bool, ...] = ()
        self._any_bytes_leaf: bool = False
        self._needs_owned_slice: bool = False
        self._rust_field_specs: list[str] | None = None
        self._rust_ring_compatible: bool = False
        self._rust_ready_paths: set[str] = set()

    def set_batch_decode(self, batch_decode: Any) -> None:
        self._batch_decode = batch_decode
        data_format = getattr(self, "_data_format", None)
        chunks = getattr(self, "_chunks", None)
        if data_format is not None:
            self._batch_rows = _batch_rows_for_format(list(data_format), chunks, batch_decode)

    def set_posix_fast(self, enabled: bool, keep: int = 4, *, willneed: bool = True) -> None:
        self._posix_fast = enabled
        self._posix_willneed = willneed
        self._mmap_keep = max(1, keep) if enabled else 1
        self._page_bytes = posix_page_bytes() if enabled else 0
        self._clear_item_page()

    def _clear_item_page(self) -> None:
        self._page = None
        self._page_chunk = None
        self._page_start = 0
        self._page_end = 0
        self._page_byte0 = 0

    def set_mmap_allowed_chunks(self, chunk_indexes: set[int]) -> None:
        self._mmap_allowed_chunks = chunk_indexes

    def generate_intervals(self) -> list[Interval]:
        prefix_fn = getattr(self._chunks, "prefix_items_array", None)
        if callable(prefix_fn):
            prefix_arr = prefix_fn()
            if prefix_arr is not None:
                prefix = prefix_arr.tolist()
                roi = self.region_of_interest
                if roi is None:
                    return [Interval(b, b, e, e) for b, e in zip(prefix[:-1], prefix[1:])]
                if len(roi) < len(prefix) - 1:
                    raise IndexError("region_of_interest length is smaller than the number of chunks")
                return [Interval(b, b + r[0], b + r[1], e) for b, e, r in zip(prefix[:-1], prefix[1:], roi)]

        intervals = []
        begin = 0
        end = 0
        for idx, curr_chunk in enumerate(self._chunks):
            end += curr_chunk["chunk_size"]
            start_idx, end_idx = begin, end
            if self.region_of_interest is not None:
                start_idx = begin + self.region_of_interest[idx][0]
                end_idx = begin + self.region_of_interest[idx][1]

            intervals.append(Interval(begin, start_idx, end_idx, end))
            begin += curr_chunk["chunk_size"]
        return intervals

    def pre_load_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        # Called from PrepareChunksThread. Only advise the page cache — do not
        # mutate mmap state here (the reader thread owns ``_mapped``).
        del chunk_index
        if os.path.isfile(chunk_filepath) and (self._posix_willneed or not self._posix_fast):
            advise_willneed(chunk_filepath)

    def warm_posix_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        if chunk_index in self._mapped and self._mapped[chunk_index][2] == chunk_filepath:
            return
        if not self._posix_fast:
            self.pre_load_chunk(chunk_index, chunk_filepath)
            return
        if self._is_encrypted or chunk_index not in self._mmap_allowed_chunks:
            self.pre_load_chunk(chunk_index, chunk_filepath)
            return
        # _ensure_chunk_mmap maps and runs madvise_mmap(MADV_WILLNEED) in a single open.
        self._ensure_chunk_mmap(chunk_filepath, chunk_index, make_current=False)

    def load_item_from_bytes(
        self,
        raw_bytes: bytes,
        chunk_index: int,
    ) -> bytes:
        if self._config.get("encryption"):
            raise ValueError("The `load_item_from_bytes` method does not support encrypted data loading currently.")

        # check for mosaic mds format
        if "format" in self._config and self._config["format"] == "mds":
            item_data = self.mds_deserialize(raw_bytes, chunk_index)
        else:
            item_data = self.deserialize(raw_bytes)

        return item_data

    def load_item_from_chunk(
        self,
        index: int,
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
        encryption: Encryption | None = None,
    ) -> bytes:
        #
        # Let's say, a chunk contains items from [5,9] index.
        # And the index of the item we want to load is 7.
        # begin = 5
        # index = 7
        #
        # The chunk's binary format is structured as follows:
        #
        # +------------+---------------+-------------+
        # | num_items  | offset_array  | item_data   |
        # +------------+---------------+-------------+
        # | uint32     | uint32[N+1]   | bytes       |
        # | 4 bytes    | 4*(N+1) bytes | variable    |
        # +------------+---------------+-------------+
        #
        # To get to the offset index of the item we want to load, we need to jumpy by:
        #       => 1 + (index - begin) # 1 is added since first 4 bytes store `num_items` (1 uint32)
        #       => 1 + (7 - 5) = 3
        #       => 3 * 4 = 12          # each takes 4 bytes
        #       => offset = 12
        #
        offset = (1 + (index - begin) if index >= begin else index + 1) * 4

        if chunk_filepath != self._chunk_filepath:
            start_time = time()
            self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)

            if _DEBUG and time() - start_time > 5:
                print("WAIT TIME", time() - start_time)

            self._skip_batched_chunk = None
            cached = self._mapped.get(chunk_index)
            if cached is not None and cached[2] == chunk_filepath:
                self._close_non_mmap_handle()
                self._apply_mapped_chunk(chunk_index, cached)
            else:
                self._chunk_filepath = None
                if not self._posix_fast:
                    self._close_open_chunk()
                else:
                    self._close_non_mmap_handle()
                    self._clear_arrow_footer()
                    self._chunk_rows = None
                    self._chunk_rows_index = None
                    self._win_start = 0
                if self._is_encrypted or chunk_index not in self._mmap_allowed_chunks:
                    self._clear_item_page()
                    self._mmap_view = None
                    self._open_handle = _open_chunk_file(chunk_filepath)
                    self._open_fd = self._open_handle.fileno()
                    self._mmap = None
                    self._offsets = None
                    self._chunk_filepath = chunk_filepath
                else:
                    self._ensure_chunk_mmap(chunk_filepath, chunk_index, make_current=True)

        table_idx = offset // 4 - 1
        if self._is_encrypted:
            data = self._load_encrypted_data(chunk_filepath, chunk_index, offset, encryption)
        else:
            if self._skip_batched_chunk != chunk_index:
                batched = self._load_batched_item(chunk_index, chunk_filepath, table_idx)
                if batched is not _BATCH_SKIP:
                    return batched
            if self._mmap is not None:
                data = self._slice_item_bytes(table_idx, chunk_index)
            else:
                data = self._load_item_pread(chunk_index, chunk_filepath, table_idx, offset)
            if self._sample_compression:
                data = self._maybe_inflate_sample(data)

        if self._is_mds:
            return self.mds_deserialize(data, chunk_index)
        return self.deserialize(data)

    def _framed_compressor(self) -> Any:
        """Reused Arrow C++ zstd codec (python-zstd if pyarrow is missing)."""
        if self._framed_decompressor is None:
            name = (self._config or {}).get("compression") or "zstd"
            self._framed_decompressor = make_zstd_codec(name)
        return self._framed_decompressor

    def _maybe_inflate_sample(self, raw: bytes | bytearray | memoryview) -> bytes | bytearray | memoryview:
        if not getattr(self, "_sample_compression", False):
            return raw
        payload = raw if isinstance(raw, (bytes, bytearray)) else bytes(raw)
        return self._framed_compressor().decompress(payload)

    def _missing_framed_magic_error(self, chunk_filepath: str) -> RuntimeError:
        return RuntimeError(
            f"Chunk {chunk_filepath} is indexed as compression_level='batch' but missing LDFZ01 magic. "
            "Refusing to unpack item bytes."
        )

    def _close_non_mmap_handle(self) -> None:
        handle = self._open_handle
        self._open_handle = None
        self._open_fd = -1
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.close()

    def _get_cached_offsets(self, chunk_index: int, chunk_filepath: str) -> list[int] | None:
        key = (chunk_index, chunk_filepath)
        with self._offset_cache_lock:
            offsets = self._offset_cache.get(key)
            if offsets is not None:
                self._offset_cache.move_to_end(key)
            return offsets

    def _put_cached_offsets(self, chunk_index: int, chunk_filepath: str, offsets: list[int]) -> None:
        key = (chunk_index, chunk_filepath)
        with self._offset_cache_lock:
            self._offset_cache[key] = offsets
            self._offset_cache.move_to_end(key)
            while len(self._offset_cache) > self._offset_cache_max:
                self._offset_cache.popitem(last=False)

    def _probe_non_mmap_chunk(
        self, chunk_index: int, chunk_filepath: str
    ) -> tuple[FramedHeader | None, list[int] | None]:
        """Inspect only the small header of a non-mmap chunk and cache framed meta & offsets."""
        cached_framed = self._framed_meta.get(chunk_index, _UNSET)
        if cached_framed is not _UNSET:
            if cached_framed is not None:
                return cached_framed, cached_framed.offsets
            cached_offsets = self._get_cached_offsets(chunk_index, chunk_filepath)
            if cached_offsets is not None:
                return None, cached_offsets

        handle = self._open_handle
        fd = self._open_fd
        owned_handle: FileIO | None = None
        if handle is None or self._chunk_filepath != chunk_filepath:
            owned_handle = _open_chunk_file(chunk_filepath)
            handle = owned_handle
            fd = handle.fileno()

        try:
            file_size = os.fstat(fd).st_size
            prefix = _pread_exact(fd, _PREFIX_STRUCT.size, 0, handle)
            if is_framed_chunk(prefix):
                if len(prefix) < _PREFIX_STRUCT.size:
                    raise RuntimeError("truncated framed zstd header")
                _magic, version, flags, n, k, n_frames = _PREFIX_STRUCT.unpack_from(prefix, 0)
                if version != _FRAMED_VERSION:
                    raise RuntimeError(f"unsupported framed zstd version {version}")
                if n <= 0 or n_frames <= 0 or k <= 0:
                    raise RuntimeError(f"invalid framed zstd header n={n} frames={n_frames} k={k}")
                offsets_off = _PREFIX_STRUCT.size
                offsets_end = offsets_off + 4 * (n + 1)
                table_end = offsets_end + _FRAME_STRUCT.size * n_frames
                if table_end > file_size:
                    raise RuntimeError("truncated framed zstd offset/frame table")
                dir_bytes = _pread_exact(fd, table_end, 0, handle)
                if len(dir_bytes) < table_end:
                    raise RuntimeError("truncated framed zstd offset/frame table")
                f_offsets = list(struct.unpack_from("<" + "I" * (n + 1), dir_bytes, offsets_off))
                frames: list[FrameSpec] = []
                pos = offsets_end
                for _ in range(n_frames):
                    first, n_items, coff, compressed_len, uncompressed_len = _FRAME_STRUCT.unpack_from(dir_bytes, pos)
                    if (
                        n_items <= 0
                        or compressed_len <= 0
                        or uncompressed_len <= 0
                        or coff < table_end
                        or coff + compressed_len > file_size
                    ):
                        raise RuntimeError("framed zstd frame table is invalid or truncated")
                    frames.append(FrameSpec(first, n_items, coff, compressed_len, uncompressed_len))
                    pos += _FRAME_STRUCT.size
                header = FramedHeader(
                    version=version,
                    flags=flags,
                    num_items=n,
                    frame_rows=k,
                    offsets=f_offsets,
                    frames=frames,
                )
                self._framed_meta[chunk_index] = header
                return header, header.offsets

            if self._compression_level == "batch":
                raise self._missing_framed_magic_error(chunk_filepath)

            self._framed_meta[chunk_index] = None
            if len(prefix) < 4:
                return None, None
            n = struct.unpack_from("<I", prefix, 0)[0]
            table_size = 4 * (n + 1)
            if 4 + table_size > file_size:
                return None, None
            table_bytes = _pread_exact(fd, table_size, 4, handle)
            if len(table_bytes) < table_size:
                return None, None
            offsets = list(struct.unpack("<" + "I" * (n + 1), table_bytes))
            self._put_cached_offsets(chunk_index, chunk_filepath, offsets)
            return None, offsets
        finally:
            if owned_handle is not None:
                with contextlib.suppress(OSError):
                    owned_handle.close()

    def _load_item_pread(self, chunk_index: int, chunk_filepath: str, table_idx: int, offset: int) -> bytes:
        """Read one non-mmap item in a single lock-free ``os.pread`` using cached offsets."""
        offsets = self._get_cached_offsets(chunk_index, chunk_filepath)
        if offsets is None:
            _header, offsets = self._probe_non_mmap_chunk(chunk_index, chunk_filepath)
        if offsets is not None and 0 <= table_idx < len(offsets) - 1:
            begin = offsets[table_idx]
            end = offsets[table_idx + 1]
            if 0 <= begin <= end:
                nbytes = end - begin
                data = _pread_exact(self._open_fd, nbytes, begin, self._open_handle)
                if len(data) == nbytes:
                    return data
        assert self._open_handle is not None
        return self._load_data(self._open_handle, offset)

    def _resolve_framed_header(self, chunk_index: int, view: bytes | bytearray | memoryview) -> FramedHeader | None:
        cached = self._framed_meta.get(chunk_index, _UNSET)
        if cached is not _UNSET:
            return cached
        if is_framed_chunk(view):
            header = parse_framed_header(view)
            self._framed_meta[chunk_index] = header
            return header
        if self._compression_level == "batch":
            raise self._missing_framed_magic_error(self._chunk_filepath or "")
        self._framed_meta[chunk_index] = None
        return None

    def _fill_framed_window(
        self,
        view: bytes | bytearray | memoryview,
        chunk_index: int,
        table_idx: int,
        header: FramedHeader,
    ) -> Any:
        frame_i = frame_index_for_item(header, table_idx)
        frame = header.frames[frame_i]
        first = frame.first_item
        n_items = frame.n_items
        rows = self._chunk_rows
        if (
            rows is not None
            and self._chunk_rows_index == chunk_index
            and self._win_start == first
            and len(rows) == n_items
        ):
            return rows[table_idx - first]
        inflate_key = (chunk_index, frame_i)
        if self._framed_inflate_key == inflate_key and self._framed_inflate_buf is not None:
            raw = self._framed_inflate_buf
        else:
            raw = inflate_frame(view, header, frame_i, self._framed_compressor())
            self._framed_inflate_buf = raw
            self._framed_inflate_key = inflate_key
        base = header.offsets[first]
        local_offsets = [int(off) - base for off in header.offsets[first : first + n_items + 1]]
        if _item_only_batch(self._batch_rows):
            local_i = table_idx - first
            decoded = self._batch_deserialize_payload(raw, local_offsets, chunk_index, local_i, local_i + 1)
            return decoded[0]
        decoded = self._batch_deserialize_payload(raw, local_offsets, chunk_index, 0, n_items)
        return self._store_decode_window(chunk_index, first, decoded, table_idx)

    def _fill_framed_window_fd(
        self,
        chunk_index: int,
        chunk_filepath: str,
        table_idx: int,
        header: FramedHeader,
    ) -> Any:
        """Inflate only the single zstd frame containing ``table_idx`` via ``os.pread``."""
        frame_i = frame_index_for_item(header, table_idx)
        frame = header.frames[frame_i]
        first = frame.first_item
        n_items = frame.n_items
        rows = self._chunk_rows
        if (
            rows is not None
            and self._chunk_rows_index == chunk_index
            and self._win_start == first
            and len(rows) == n_items
        ):
            return rows[table_idx - first]
        inflate_key = (chunk_index, frame_i)
        if self._framed_inflate_key == inflate_key and self._framed_inflate_buf is not None:
            raw = self._framed_inflate_buf
        else:
            handle = self._open_handle
            fd = self._open_fd
            owned_handle: FileIO | None = None
            if handle is None or self._chunk_filepath != chunk_filepath:
                owned_handle = _open_chunk_file(chunk_filepath)
                handle = owned_handle
                fd = handle.fileno()
            try:
                compressed = _pread_exact(fd, frame.compressed_len, frame.compressed_off, handle)
            finally:
                if owned_handle is not None:
                    with contextlib.suppress(OSError):
                        owned_handle.close()
            if len(compressed) != frame.compressed_len:
                raise RuntimeError(
                    f"truncated framed zstd frame {frame_i}: read {len(compressed)} bytes, "
                    f"expected {frame.compressed_len}"
                )
            decompress = self._framed_compressor().decompress
            try:
                raw = decompress(compressed, decompressed_size=frame.uncompressed_len)
            except TypeError:
                raw = decompress(compressed)
            if len(raw) != frame.uncompressed_len:
                raise RuntimeError(
                    f"framed zstd frame {frame_i} inflated to {len(raw)} bytes, expected {frame.uncompressed_len}"
                )
            self._framed_inflate_buf = raw
            self._framed_inflate_key = inflate_key
        base = header.offsets[first]
        local_offsets = [int(off) - base for off in header.offsets[first : first + n_items + 1]]
        if _item_only_batch(self._batch_rows):
            local_i = table_idx - first
            decoded = self._batch_deserialize_payload(raw, local_offsets, chunk_index, local_i, local_i + 1)
            return decoded[0]
        decoded = self._batch_deserialize_payload(raw, local_offsets, chunk_index, 0, n_items)
        return self._store_decode_window(chunk_index, first, decoded, table_idx)

    def _load_batched_item(self, chunk_index: int, chunk_filepath: str, table_idx: int) -> Any:
        """Return a cached/windowed row, or ``_BATCH_SKIP`` to decode this item alone."""
        # Ultra-fast path: active Arrow IPC chunk with direct zero-copy buffer extractors.
        if self._arrow_reader_index == chunk_index and self._arrow_accessors is not None:
            row = self._extract_arrow_row(table_idx)
            if row is not _BATCH_SKIP:
                return row
        batch_rows = self._batch_rows
        if batch_rows is None:
            batch_rows = _batch_rows_for_format(
                list(self._data_format) if self._data_format else None,
                getattr(self, "_chunks", None),
                getattr(self, "_batch_decode", "auto"),
            )
            self._batch_rows = batch_rows
        rows = self._chunk_rows
        if (
            rows is not None
            and self._chunk_rows_index == chunk_index
            and self._win_start <= table_idx < self._win_start + len(rows)
        ):
            return rows[table_idx - self._win_start]
        if self._mmap is not None:
            view = self._mmap_view
            if view is None:
                assert self._mmap is not None
                view = memoryview(self._mmap)
                self._mmap_view = view
            header = self._resolve_framed_header(chunk_index, view)
            if header is not None:
                return self._fill_framed_window(view, chunk_index, table_idx, header)
            arrow = self._try_arrow_footer_rows(view, chunk_index, table_idx)
            if arrow is not _BATCH_SKIP:
                return arrow
            if _item_only_batch(batch_rows):
                self._skip_batched_chunk = chunk_index
                return _BATCH_SKIP
            return self._fill_decode_window_mmap(chunk_index, table_idx, batch_rows)

        # Non-mmap path: inspect only the 24-byte header + offset table once per chunk, never full 64 MiB.
        header, offsets = self._probe_non_mmap_chunk(chunk_index, chunk_filepath)
        if header is not None:
            return self._fill_framed_window_fd(chunk_index, chunk_filepath, table_idx, header)
        arrow = self._try_arrow_footer_fd(chunk_index, chunk_filepath, table_idx, offsets=offsets)
        if arrow is not _BATCH_SKIP:
            return arrow
        if _item_only_batch(batch_rows):
            self._skip_batched_chunk = chunk_index
            return _BATCH_SKIP
        return self._fill_decode_window_path(chunk_index, chunk_filepath, table_idx, batch_rows, offsets=offsets)

    def _clear_arrow_footer(self) -> None:
        accessors = self._arrow_accessors
        if accessors is not None:
            for acc in accessors.values():
                acc.close()
            accessors.clear()
        self._arrow_accessors = None
        self._arrow_stream_ends = None
        self._arrow_table = None
        self._arrow_table_index = None
        self._arrow_reader = None
        self._arrow_reader_index = None
        self._arrow_reader_is_file = False
        mm_src = self._arrow_mm_source
        if mm_src is not None:
            self._arrow_mm_source = None
            with contextlib.suppress(OSError, ValueError):
                mm_src.close()

    def _apply_custom_serializers_to_arrow_row(self, row: Any) -> Any:
        if not getattr(self, "_has_custom_serializers", False):
            return row
        slist = self._serializers_list
        custom_paths = getattr(self, "_custom_arrow_paths", None)
        if custom_paths is not None and isinstance(row, dict):
            for path, leaf_idx in custom_paths:
                ser = slist[leaf_idx]
                if len(path) == 1:
                    col = path[0]
                    if col in row:
                        row[col] = _deserialize_arrow_leaf_value(ser, row[col])
                    continue
                cur: Any = row
                found = True
                for key in path[:-1]:
                    if (isinstance(cur, dict) and key in cur) or (
                        isinstance(cur, list) and isinstance(key, int) and 0 <= key < len(cur)
                    ):
                        cur = cur[key]
                    else:
                        found = False
                        break
                if not found:
                    continue
                last_key = path[-1]
                if (isinstance(cur, dict) and last_key in cur) or (
                    isinstance(cur, list) and isinstance(last_key, int) and 0 <= last_key < len(cur)
                ):
                    cur[last_key] = _deserialize_arrow_leaf_value(ser, cur[last_key])
            return row

        leaves, spec = tree_flatten(row)
        if spec != self._data_spec or len(leaves) != len(slist):
            return row
        for idx in self._custom_serializer_indices:
            leaves[idx] = _deserialize_arrow_leaf_value(slist[idx], leaves[idx])
        return self._unflatten(leaves) if self._unflatten is not None else tree_unflatten(leaves, spec)

    def _locate_arrow_batch_row(self, table_idx: int) -> tuple[_ArrowBatchAccessor, int] | None:
        accessors = self._arrow_accessors
        if accessors is None:
            return None
        if self._arrow_reader_is_file:
            batch_i, rel = divmod(table_idx, _DEFAULT_BATCH_ROWS)
            acc = accessors.get(batch_i)
            if acc is None:
                reader = self._arrow_reader
                if reader is None or batch_i < 0 or batch_i >= int(reader.num_record_batches):
                    return None
                acc = _ArrowBatchAccessor(reader.get_batch(batch_i))
                if len(accessors) >= _ARROW_ACCESSOR_CACHE_MAX:
                    oldest_key = next(iter(accessors))
                    accessors.pop(oldest_key).close()
                accessors[batch_i] = acc
            if rel < 0 or rel >= acc.num_rows:
                # Non-uniform batch sizes: scan batches to locate exact row.
                reader = self._arrow_reader
                if reader is None:
                    return None
                running = 0
                for bi in range(int(reader.num_record_batches)):
                    b_acc = accessors.get(bi)
                    if b_acc is None:
                        b_acc = _ArrowBatchAccessor(reader.get_batch(bi))
                        if len(accessors) >= _ARROW_ACCESSOR_CACHE_MAX:
                            oldest_key = next(iter(accessors))
                            accessors.pop(oldest_key).close()
                        accessors[bi] = b_acc
                    if running <= table_idx < running + b_acc.num_rows:
                        return b_acc, table_idx - running
                    running += b_acc.num_rows
                return None
            return acc, rel
        ends = self._arrow_stream_ends
        if not ends or table_idx < 0 or table_idx >= ends[-1]:
            return None
        batch_i = bisect_right(ends, table_idx)
        acc = accessors.get(batch_i)
        if acc is None:
            return None
        base = ends[batch_i - 1] if batch_i > 0 else 0
        return acc, table_idx - base

    def _extract_arrow_row(self, table_idx: int) -> Any:
        located = self._locate_arrow_batch_row(table_idx)
        if located is None:
            return _BATCH_SKIP
        acc, rel = located
        return self._apply_custom_serializers_to_arrow_row(acc.get_row(rel))

    def _setup_arrow_accessors(self, reader: Any, is_file: bool, chunk_index: int) -> None:
        self._arrow_reader = reader
        self._arrow_reader_is_file = is_file
        self._arrow_reader_index = chunk_index
        self._arrow_table = None
        self._arrow_table_index = None
        if is_file:
            self._arrow_accessors = {}
            self._arrow_stream_ends = None
        else:
            table = reader.read_all()
            self._arrow_table = table
            self._arrow_table_index = chunk_index
            batches = table.to_batches()
            acc_map: dict[int, _ArrowBatchAccessor] = {}
            ends: list[int] = []
            running = 0
            for b in batches:
                if b.num_rows <= 0:
                    continue
                acc_map[len(ends)] = _ArrowBatchAccessor(b)
                running += int(b.num_rows)
                ends.append(running)
            self._arrow_accessors = acc_map
            self._arrow_stream_ends = ends

    def _try_arrow_footer_rows(self, view: bytes | memoryview, chunk_index: int, table_idx: int) -> Any:
        """Serve a single row directly from zero-copy Arrow IPC buffers (file or legacy stream)."""
        if chunk_index in self._no_arrow_chunks:
            return _BATCH_SKIP
        has_custom = getattr(self, "_has_custom_serializers", False)
        is_arrow_only = self._offsets is not None and len(self._offsets) >= 2 and self._offsets[0] == self._offsets[-1]
        if has_custom and not is_arrow_only:
            self._no_arrow_chunks.add(chunk_index)
            return _BATCH_SKIP
        if self._arrow_reader is None or self._arrow_reader_index != chunk_index:
            self._clear_arrow_footer()
            if not _PYARROW_AVAILABLE:
                if _arrow_footer_span(view) is not None and is_arrow_only:
                    raise ModuleNotFoundError(
                        "Chunk contains an Arrow-only IPC payload (LDARW01) that requires 'pyarrow'. "
                        "Install it with: pip install pyarrow"
                    )
                self._no_arrow_chunks.add(chunk_index)
                return _BATCH_SKIP
            opened = open_arrow_footer_reader(view)
            if opened is None:
                self._no_arrow_chunks.add(chunk_index)
                return _BATCH_SKIP
            reader, is_file = opened
            self._setup_arrow_accessors(reader, is_file, chunk_index)
        return self._extract_arrow_row(table_idx)

    def _batch_deserialize_payload(
        self,
        view: bytes | memoryview,
        offsets: list[int],
        chunk_index: int,
        start: int,
        end: int,
    ) -> list[Any]:
        """Decode ``offsets[start:end]`` from a local chunk buffer."""
        n = end - start
        rows: list[Any] = [None] * n
        inflate = self._maybe_inflate_sample
        if self._config.get("format") == "mds":
            for i in range(n):
                idx = start + i
                rows[i] = self.mds_deserialize(inflate(view[offsets[idx] : offsets[idx + 1]]), chunk_index)
            return rows
        shift = self._shift_idx
        sizes_struct = self._sizes_struct
        serializers = self._serializers_list
        unflatten = self._unflatten
        n_leaves = len(serializers)
        if sizes_struct is not None and unflatten is not None:
            needs_bytes_fix = self._needs_owned_slice and isinstance(view, memoryview)
            bytes_mask = self._bytes_leaf_mask
            for i in range(n):
                idx = start + i
                raw = inflate(view[offsets[idx] : offsets[idx + 1]])
                sizes = sizes_struct.unpack_from(raw, 0)
                leaves: list[Any] = [None] * n_leaves
                cursor = shift
                if needs_bytes_fix and isinstance(raw, memoryview):
                    for j, (size, serializer) in enumerate(zip(sizes, serializers)):
                        leaf_slice = raw[cursor : cursor + size]
                        if bytes_mask[j] or isinstance(serializer, (TensorSerializer, NoHeaderTensorSerializer)):
                            leaf_slice = bytes(leaf_slice)
                        leaves[j] = serializer.deserialize(leaf_slice)
                        cursor += size
                else:
                    for j, (size, serializer) in enumerate(zip(sizes, serializers)):
                        leaves[j] = serializer.deserialize(raw[cursor : cursor + size])
                        cursor += size
                rows[i] = unflatten(leaves)
            return rows
        deserialize = self.deserialize
        for i in range(n):
            idx = start + i
            rows[i] = deserialize(inflate(view[offsets[idx] : offsets[idx + 1]]))
        return rows

    def _store_decode_window(self, chunk_index: int, start: int, rows: list[Any], table_idx: int | None = None) -> Any:
        self._chunk_rows = rows
        self._chunk_rows_index = chunk_index
        self._win_start = start
        idx = 0 if table_idx is None else table_idx - start
        return rows[idx]

    def _window_bounds(self, table_idx: int, n_items: int, batch_rows: int) -> tuple[int, int]:
        """Aligned window so random hits in the same block share one decode.

        Sequential ``0..n`` already reused a forward window. A full in-chunk
        shuffle does not: starting at the requested index re-decoded overlapping
        ranges. Fixed blocks ``[kW, (k+1)W)`` decode each item once per visit.
        """
        if batch_rows < 0:
            return 0, n_items
        if batch_rows <= 1:
            end = min(n_items, table_idx + max(batch_rows, 1))
            return table_idx, end
        start = (table_idx // batch_rows) * batch_rows
        return start, min(n_items, start + batch_rows)

    def _fill_decode_window_mmap(self, chunk_index: int, table_idx: int, batch_rows: int) -> Any:
        offsets = self._offsets
        view = self._mmap_view
        assert offsets is not None
        if view is None:
            assert self._mmap is not None
            view = memoryview(self._mmap)
            self._mmap_view = view
        start, end = self._window_bounds(table_idx, len(offsets) - 1, batch_rows)
        rows = self._batch_deserialize_payload(view, offsets, chunk_index, start, end)
        return self._store_decode_window(chunk_index, start, rows, table_idx)

    def _try_arrow_footer_fd(
        self,
        chunk_index: int,
        chunk_filepath: str,
        table_idx: int,
        *,
        offsets: list[int] | None = None,
    ) -> Any:
        """Probe only the 12-byte trailer for an Arrow IPC footer on a non-mmap chunk."""
        if chunk_index in self._no_arrow_chunks:
            return _BATCH_SKIP
        has_custom = getattr(self, "_has_custom_serializers", False)
        arrow_only_offsets = offsets is not None and len(offsets) >= 2 and offsets[0] == offsets[-1]
        if has_custom and not arrow_only_offsets:
            self._no_arrow_chunks.add(chunk_index)
            return _BATCH_SKIP
        if self._arrow_reader is not None and self._arrow_reader_index == chunk_index:
            return self._extract_arrow_row(table_idx)
        if not _PYARROW_AVAILABLE and not arrow_only_offsets:
            self._no_arrow_chunks.add(chunk_index)
            return _BATCH_SKIP

        handle = self._open_handle
        fd = self._open_fd
        owned_handle: FileIO | None = None
        if handle is None or self._chunk_filepath != chunk_filepath:
            owned_handle = _open_chunk_file(chunk_filepath)
            handle = owned_handle
            fd = handle.fileno()
        ipc_bytes: bytes | None = None
        try:
            file_size = os.fstat(fd).st_size
            if file_size < 12:
                self._no_arrow_chunks.add(chunk_index)
                return _BATCH_SKIP
            trailer = _pread_exact(fd, 12, file_size - 12, handle)
            if len(trailer) < 12 or trailer[4:] != _ARROW_FOOTER_MAGIC:
                self._no_arrow_chunks.add(chunk_index)
                return _BATCH_SKIP
            ipc_len = struct.unpack_from("<I", trailer, 0)[0]
            start = file_size - 12 - ipc_len
            if start < 0 or ipc_len <= 0:
                self._no_arrow_chunks.add(chunk_index)
                return _BATCH_SKIP
            if not _PYARROW_AVAILABLE:
                raise ModuleNotFoundError(
                    "Chunk contains an Arrow-only IPC payload (LDARW01) that requires 'pyarrow'. "
                    "Install it with: pip install pyarrow"
                )
            # Read footer into owned bytes via pread instead of pa.memory_map so shared chunks
            # that a co-worker may unlink/replace never cause SIGSEGV.
            ipc_bytes = _pread_exact(fd, ipc_len, start, handle)
            if len(ipc_bytes) != ipc_len:
                self._no_arrow_chunks.add(chunk_index)
                return _BATCH_SKIP
        finally:
            if owned_handle is not None:
                with contextlib.suppress(OSError):
                    owned_handle.close()

        import pyarrow as pa

        self._clear_arrow_footer()
        try:
            assert ipc_bytes is not None
            ipc_buf = pa.py_buffer(ipc_bytes)
            is_file = len(ipc_bytes) >= 6 and ipc_bytes[:6] == _ARROW_IPC_FILE_MAGIC
            reader = pa.ipc.open_file(ipc_buf) if is_file else pa.ipc.open_stream(ipc_buf)
            self._arrow_mm_source = None
            self._setup_arrow_accessors(reader, is_file, chunk_index)
        except Exception:
            self._clear_arrow_footer()
            self._no_arrow_chunks.add(chunk_index)
            return _BATCH_SKIP
        return self._extract_arrow_row(table_idx)

    def _fill_decode_window_path(
        self,
        chunk_index: int,
        chunk_filepath: str,
        table_idx: int,
        batch_rows: int,
        *,
        offsets: list[int] | None = None,
    ) -> Any:
        if offsets is None:
            header, offsets = self._probe_non_mmap_chunk(chunk_index, chunk_filepath)
            if header is not None:
                return self._fill_framed_window_fd(chunk_index, chunk_filepath, table_idx, header)
        arrow = self._try_arrow_footer_fd(chunk_index, chunk_filepath, table_idx, offsets=offsets)
        if arrow is not _BATCH_SKIP:
            return arrow
        if offsets is None:
            return _BATCH_SKIP
        n = len(offsets) - 1
        start, end = self._window_bounds(table_idx, n, batch_rows)
        byte0 = offsets[start]
        byte1 = offsets[end]
        handle = self._open_handle
        fd = self._open_fd
        owned_handle: FileIO | None = None
        if handle is None or self._chunk_filepath != chunk_filepath:
            owned_handle = _open_chunk_file(chunk_filepath)
            handle = owned_handle
            fd = handle.fileno()
        try:
            window_bytes = _pread_exact(fd, byte1 - byte0, byte0, handle)
        finally:
            if owned_handle is not None:
                with contextlib.suppress(OSError):
                    owned_handle.close()
        rel_offsets = [off - byte0 for off in offsets[start : end + 1]]
        rows = self._batch_deserialize_payload(window_bytes, rel_offsets, chunk_index, 0, end - start)
        return self._store_decode_window(chunk_index, start, rows, table_idx)

    def _load_encrypted_data(
        self, chunk_filepath: str, chunk_index: int, offset: int, encryption: Encryption | None
    ) -> bytes:
        """Load and decrypt data from chunk based on the encryption configuration."""
        # Validate the provided encryption object against the expected configuration.
        self._validate_encryption(encryption)

        # chunk-level decryption
        if self._config["encryption"]["level"] == EncryptionLevel.CHUNK:
            decrypted_data = self._decrypted_chunks.get(chunk_index, None)
            if decrypted_data is None:
                with open(chunk_filepath, "rb", 0) as fp:
                    encrypted_data = fp.read()
                    decrypted_data = encryption.decrypt(encrypted_data)  # type: ignore
                    # Store the decrypted chunk to avoid re-decryption,
                    # also allows to free the previous chunk from the memory
                    self._decrypted_chunks = {chunk_index: decrypted_data}
            data = self._load_data(BytesIO(decrypted_data), offset)

        # sample-level decryption
        elif self._config["encryption"]["level"] == EncryptionLevel.SAMPLE:
            with open(chunk_filepath, "rb", 0) as fp:
                data = self._load_data(fp, offset)
                data = encryption.decrypt(data)  # type: ignore

        else:
            raise ValueError("Invalid encryption level.")

        return data

    def _load_data(self, fp: FileIO | BytesIO, offset: int) -> bytes:
        """Load the data from the file pointer."""
        fp.seek(offset)  # move the file pointer to the offset

        # Refer to `writer.py::_create_chunk` for more details on the chunk's binary format
        # We want to read the `offset_start` and `offset_end` for the item we want to load
        # 2 uint32 (4 bytes each) => 8 bytes; are read to get the offset_start and offset_end
        pair = fp.read(8)
        begin, end = struct.unpack("<II", pair)

        fp.seek(begin)  # move the file pointer to the offset_start where the item starts
        return fp.read(end - begin)  # read the item

    def _slice_item_bytes(self, table_idx: int, chunk_index: int) -> bytes | memoryview:
        """Return one item as a view into the mapped page when POSIX-fast."""
        assert self._mmap is not None
        assert self._offsets is not None
        start = self._offsets[table_idx]
        end = self._offsets[table_idx + 1]
        if self._posix_fast and self._page_bytes > 0:
            if (
                self._page is None
                or self._page_chunk != chunk_index
                or table_idx < self._page_start
                or table_idx >= self._page_end
            ):
                self._fill_item_page(table_idx, chunk_index)
            assert self._page is not None
            rel0 = start - self._page_byte0
            rel1 = end - self._page_byte0
            sliced = self._page[rel0:rel1]
            return bytes(sliced) if self._needs_owned_slice else sliced
        if self._needs_owned_slice:
            return self._mmap[start:end]
        if self._mmap_view is not None:
            return self._mmap_view[start:end]
        return self._mmap[start:end]

    def _fill_item_page(self, table_idx: int, chunk_index: int) -> None:
        """Remember a contiguous span of the mapping (no extra ``bytes`` copy)."""
        assert self._mmap is not None
        assert self._offsets is not None
        n_items = len(self._offsets) - 1
        byte0 = self._offsets[table_idx]
        limit = byte0 + self._page_bytes
        end_idx = table_idx + 1
        while end_idx < n_items and self._offsets[end_idx] <= limit:
            end_idx += 1
        byte1 = self._offsets[end_idx]
        view = self._mmap_view if self._mmap_view is not None else memoryview(self._mmap)
        self._page = view[byte0:byte1]
        self._page_chunk = chunk_index
        self._page_start = table_idx
        self._page_end = end_idx
        self._page_byte0 = byte0

    def mds_deserialize(self, raw_item_data: bytes | memoryview, chunk_index: int) -> "PyTree":
        """Deserialize the mds raw bytes into their python equivalent."""
        idx = 0
        sizes = []
        column_sizes = self._chunks[chunk_index]["column_sizes"]
        # adapted from: MDSReader.deserialize : https://github.com/mosaicml/streaming/blob/main/streaming/base/format/mds/reader.py
        for size in column_sizes:
            if size:
                sizes.append(size)
            else:
                (size,) = np.frombuffer(raw_item_data[idx : idx + 4], np.uint32)
                sizes.append(size)
                idx += 4
        data = []
        for size, data_format in zip(sizes, self._data_format):
            serializer = self._serializers[data_format]
            data_bytes = raw_item_data[idx : idx + size]
            if not isinstance(data_bytes, (bytes, bytearray)):
                data_bytes = bytes(data_bytes)
            data.append(serializer.deserialize(data_bytes))
            idx += size
        return tree_unflatten(data, self._config["data_spec"])

    def deserialize(self, raw_item_data: bytes | memoryview) -> "PyTree":
        """Deserialize the raw bytes into their python equivalent."""
        idx = self._shift_idx
        sizes_struct = getattr(self, "_sizes_struct", None)
        if sizes_struct is not None:
            sizes = sizes_struct.unpack_from(raw_item_data, 0)
        elif self._sizes_fmt is not None:
            sizes = struct.unpack_from(self._sizes_fmt, raw_item_data, 0)
        else:
            sizes = ()
        data = [None] * len(sizes)
        if self._needs_owned_slice and isinstance(raw_item_data, memoryview):
            bytes_mask = self._bytes_leaf_mask
            for i, (size, serializer) in enumerate(zip(sizes, self._serializers_list)):
                leaf_slice = raw_item_data[idx : idx + size]
                if bytes_mask[i] or isinstance(serializer, (TensorSerializer, NoHeaderTensorSerializer)):
                    leaf_slice = bytes(leaf_slice)
                data[i] = serializer.deserialize(leaf_slice)
                idx += size
        else:
            for i, (size, serializer) in enumerate(zip(sizes, self._serializers_list)):
                data[i] = serializer.deserialize(raw_item_data[idx : idx + size])
                idx += size
        if self._unflatten is not None:
            return self._unflatten(data)
        return tree_unflatten(data, self._data_spec)

    def _load_arrow_item_into(self, slot: Any, row_idx: int, chunk_index: int, table_idx: int) -> bool:
        """Zero-copy direct decode of one Arrow-only IPC row into ``slot`` at ``row_idx``."""
        if chunk_index in self._no_arrow_chunks or not _PYARROW_AVAILABLE:
            return False
        data_spec = self._data_spec
        if (
            not isinstance(slot, dict)
            or not isinstance(data_spec, TreeSpec)
            or data_spec.type is not dict
            or not all(c.is_leaf() for c in data_spec.children_specs)
        ):
            return False
        keys = data_spec.context
        slist = self._serializers_list
        if len(slot) != len(keys) or len(keys) != len(slist):
            return False
        for col_name in keys:
            if col_name not in slot:
                return False

        if self._arrow_reader is None or self._arrow_reader_index != chunk_index:
            self._clear_arrow_footer()
            view = self._mmap_view
            if view is None:
                if self._mmap is None:
                    return False
                view = memoryview(self._mmap)
                self._mmap_view = view
            opened = open_arrow_footer_reader(view)
            if opened is None:
                self._no_arrow_chunks.add(chunk_index)
                return False
            reader, is_file = opened
            self._setup_arrow_accessors(reader, is_file, chunk_index)

        located = self._locate_arrow_batch_row(table_idx)
        if located is None:
            return False
        acc, rel = located
        zero_copy_cols = acc._zero_copy_cols

        # Pass 1: pre-validate every column BEFORE mutating any slot tensor or invoking decoders.
        deser_ops: list[tuple[Callable[[Any, torch.Tensor], bool], torch.Tensor, Any, Any, int]] = []
        scalar_ops: list[tuple[str, torch.Tensor, Any, int]] = []
        for col_name, serializer in zip(keys, slist):
            leaf_tensor = slot[col_name]
            if (
                not isinstance(leaf_tensor, torch.Tensor)
                or leaf_tensor.device.type != "cpu"
                or leaf_tensor.ndim < 1
                or row_idx < 0
                or row_idx >= leaf_tensor.shape[0]
            ):
                return False
            col_info = zero_copy_cols.get(col_name)
            if col_info is None:
                return False
            kind, payload = col_info
            dst = leaf_tensor[row_idx]

            deser_into = getattr(serializer, "deserialize_into", None)
            if callable(deser_into):
                if kind != "binary" or dst.dtype != torch.uint8 or not dst.is_contiguous():
                    return False
                expected_shape = getattr(serializer, "output_shape", None)
                if expected_shape is not None and tuple(dst.shape) != tuple(expected_shape):
                    return False
                omv, dmv, off = payload
                deser_ops.append((deser_into, dst, omv, dmv, off))
                continue

            ser_type = type(serializer)
            if ser_type is IntegerSerializer:
                if kind != "int" or leaf_tensor.ndim != 1 or leaf_tensor.dtype != torch.int64:
                    return False
                mv, off = payload
                scalar_ops.append(("int", leaf_tensor, mv, off))
                continue

            if ser_type is FloatSerializer:
                if kind != "float" or leaf_tensor.ndim != 1 or leaf_tensor.dtype != torch.float64:
                    return False
                mv, off = payload
                scalar_ops.append(("float", leaf_tensor, mv, off))
                continue

            if ser_type is BooleanSerializer:
                if kind != "bool" or leaf_tensor.ndim != 1 or leaf_tensor.dtype != torch.bool:
                    return False
                bmv, off = payload
                scalar_ops.append(("bool", leaf_tensor, bmv, off))
                continue

            return False

        # Pass 2: write directly into slot (decoders first so a False return avoids partial scalar writes).
        for deser_into, dst, omv, dmv, off in deser_ops:
            b_start = omv[off + rel]
            b_end = omv[off + rel + 1]
            with dmv[b_start:b_end] as leaf_mv:
                if not deser_into(leaf_mv, dst):
                    return False
        for kind, leaf_tensor, mv, off in scalar_ops:
            pos = off + rel
            if kind == "int":
                leaf_tensor[row_idx] = mv[pos]
            elif kind == "float":
                leaf_tensor[row_idx] = float(mv[pos])
            else:
                leaf_tensor[row_idx] = bool((mv[pos >> 3] >> (pos & 7)) & 1)
        return True

    def load_item_into(
        self,
        slot: Any,
        row_idx: int,
        index: int,
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
        encryption: Encryption | None = None,
    ) -> bool:
        """Decode one item directly from mmap into preallocated batch ``slot`` at ``row_idx``.

        Returns ``True`` on success, or ``False`` (leaving ``slot`` untouched / signaling the
        caller to fall back to ``load_item_from_chunk`` + ``copy_items_into_slot``) when the
        chunk or schema requires buffered deserialization (e.g. encryption, framed zstd, MDS,
        or variable-shape fields).
        """
        if self._is_encrypted or self._is_mds or self._sample_compression or encryption is not None:
            return False

        offset = (1 + (index - begin) if index >= begin else index + 1) * 4
        if chunk_filepath != self._chunk_filepath:
            self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
            self._skip_batched_chunk = None
            cached = self._mapped.get(chunk_index)
            if cached is not None and cached[2] == chunk_filepath:
                self._close_non_mmap_handle()
                self._apply_mapped_chunk(chunk_index, cached)
            elif chunk_index in self._mmap_allowed_chunks:
                self._chunk_filepath = None
                if not self._posix_fast:
                    self._close_open_chunk()
                else:
                    self._close_non_mmap_handle()
                    self._clear_arrow_footer()
                    self._chunk_rows = None
                    self._chunk_rows_index = None
                    self._win_start = 0
                self._ensure_chunk_mmap(chunk_filepath, chunk_index, make_current=True)
            else:
                return False

        if self._mmap is None or self._offsets is None:
            return False
        if chunk_index in self._framed_meta and self._framed_meta[chunk_index] is not None:
            return False

        table_idx = offset // 4 - 1
        start = self._offsets[table_idx]
        end = self._offsets[table_idx + 1]
        if start == end:
            if len(self._offsets) >= 2 and self._offsets[0] == self._offsets[-1]:
                return self._load_arrow_item_into(slot, row_idx, chunk_index, table_idx)
            return False

        leaves, spec = tree_flatten(slot)
        slist = self._serializers_list
        if spec != self._data_spec or len(leaves) != len(slist):
            return False

        view = self._mmap_view
        if view is None:
            view = memoryview(self._mmap)
            self._mmap_view = view

        with view[start:end] as raw_item_data:
            raw_len = len(raw_item_data)
            if raw_len < self._shift_idx:
                return False

            sizes_struct = getattr(self, "_sizes_struct", None)
            if sizes_struct is not None:
                sizes = sizes_struct.unpack_from(raw_item_data, 0)
            elif self._sizes_fmt is not None:
                sizes = struct.unpack_from(self._sizes_fmt, raw_item_data, 0)
            else:
                return False

            if len(sizes) != len(leaves):
                return False

            # Pass 1: pre-validate EVERY leaf BEFORE mutating ANY slot tensor or invoking decoders.
            deser_ops: list[tuple[Callable[[Any, torch.Tensor], bool], torch.Tensor, int, int]] = []
            copy_ops: list[tuple[torch.Tensor, int, int]] = []
            scalar_ops: list[tuple[int, torch.Tensor, int]] = []
            idx = self._shift_idx

            for size, serializer, leaf_tensor in zip(sizes, slist, leaves):
                leaf_start = idx
                leaf_end = idx + size
                if leaf_end > raw_len:
                    return False
                idx = leaf_end

                if (
                    not isinstance(leaf_tensor, torch.Tensor)
                    or leaf_tensor.device.type != "cpu"
                    or leaf_tensor.ndim < 1
                    or row_idx < 0
                    or row_idx >= leaf_tensor.shape[0]
                ):
                    return False

                dst = leaf_tensor[row_idx]
                deser_into = getattr(serializer, "deserialize_into", None)
                if callable(deser_into):
                    if dst.dtype != torch.uint8 or not dst.is_contiguous():
                        return False
                    expected_shape = getattr(serializer, "output_shape", None)
                    if expected_shape is not None and tuple(dst.shape) != tuple(expected_shape):
                        return False
                    deser_ops.append((deser_into, dst, leaf_start, leaf_end))
                    continue

                ser_type = type(serializer)
                if ser_type is NoHeaderTensorSerializer:
                    dt = serializer._dtype
                    if (
                        dt is None
                        or dst.ndim != 1
                        or dst.dtype != dt
                        or not dst.is_contiguous()
                        or dst.numel() * dst.element_size() != size
                    ):
                        return False
                    copy_ops.append((dst, leaf_start, size))
                    continue

                if ser_type is NoHeaderNumpySerializer:
                    np_dt = serializer._dtype
                    if np_dt is None:
                        return False
                    expected_torch_dt = _NUMPY_TO_TORCH_DTYPE.get(np.dtype(np_dt))
                    if (
                        expected_torch_dt is None
                        or dst.ndim != 1
                        or dst.dtype != expected_torch_dt
                        or not dst.is_contiguous()
                        or dst.numel() * dst.element_size() != size
                    ):
                        return False
                    copy_ops.append((dst, leaf_start, size))
                    continue

                if ser_type is TensorSerializer:
                    if size < 8:
                        return False
                    dtype_idx, rank = _TENSOR_HEADER_STRUCT.unpack_from(raw_item_data, leaf_start)
                    dt = _TORCH_DTYPES_MAPPING.get(dtype_idx)
                    data_offset = 8 + rank * 4
                    if (
                        dt is None
                        or rank != dst.ndim
                        or data_offset > size
                        or dst.dtype != dt
                        or not dst.is_contiguous()
                    ):
                        return False
                    shape = struct.unpack_from(f">{rank}I", raw_item_data, leaf_start + 8) if rank > 0 else ()
                    payload_size = size - data_offset
                    if shape != tuple(dst.shape) or dst.numel() * dst.element_size() != payload_size:
                        return False
                    copy_ops.append((dst, leaf_start + data_offset, payload_size))
                    continue

                if ser_type is NumpySerializer:
                    if size < 8:
                        return False
                    dtype_idx, rank = _NUMPY_HEADER_STRUCT.unpack_from(raw_item_data, leaf_start)
                    np_dt = _NUMPY_DTYPES_MAPPING.get(dtype_idx)
                    if np_dt is None:
                        return False
                    expected_torch_dt = _NUMPY_TO_TORCH_DTYPE.get(np.dtype(np_dt))
                    data_offset = 8 + rank * 4
                    if (
                        expected_torch_dt is None
                        or rank != dst.ndim
                        or data_offset > size
                        or dst.dtype != expected_torch_dt
                        or not dst.is_contiguous()
                    ):
                        return False
                    shape = struct.unpack_from(f"={rank}I", raw_item_data, leaf_start + 8) if rank > 0 else ()
                    payload_size = size - data_offset
                    if shape != tuple(dst.shape) or dst.numel() * dst.element_size() != payload_size:
                        return False
                    copy_ops.append((dst, leaf_start + data_offset, payload_size))
                    continue

                if ser_type is IntegerSerializer:
                    if leaf_tensor.ndim != 1 or leaf_tensor.dtype != torch.int64 or size != 8:
                        return False
                    scalar_ops.append((0, leaf_tensor, leaf_start))
                    continue

                if ser_type is FloatSerializer:
                    if leaf_tensor.ndim != 1 or leaf_tensor.dtype != torch.float64 or size != 8:
                        return False
                    scalar_ops.append((1, leaf_tensor, leaf_start))
                    continue

                if ser_type is BooleanSerializer:
                    if leaf_tensor.ndim != 1 or leaf_tensor.dtype != torch.bool or size != 1:
                        return False
                    scalar_ops.append((2, leaf_tensor, leaf_start))
                    continue

                return False

            # Pass 2: execute validated writes (zero warnings on read-only mmap, 0-D safe).
            for deser_into, dst, leaf_start, leaf_end in deser_ops:
                with raw_item_data[leaf_start:leaf_end] as leaf_mv:
                    if not deser_into(leaf_mv, dst):
                        return False

            for dst, p_start, nbytes in copy_ops:
                if nbytes > 0:
                    dst.reshape(-1).view(torch.uint8).numpy()[:] = np.frombuffer(
                        raw_item_data, dtype=np.uint8, count=nbytes, offset=p_start
                    )

            for kind, leaf_tensor, leaf_start in scalar_ops:
                if kind == 0:
                    leaf_tensor[row_idx] = _I64_STRUCT.unpack_from(raw_item_data, leaf_start)[0]
                elif kind == 1:
                    leaf_tensor[row_idx] = _F64_STRUCT.unpack_from(raw_item_data, leaf_start)[0]
                else:
                    leaf_tensor[row_idx] = _U8_STRUCT.unpack_from(raw_item_data, leaf_start)[0] != 0

        return True

    def _get_rust_field_specs(self) -> tuple[list[str], bool]:
        """Classify each PyTree leaf for Rust batch decoding (respects runtime monkeypatches)."""
        custom_set = set(getattr(self, "_custom_serializer_indices", ()))
        slist = self._serializers_list
        # Re-check builtin `deserialize` identity so monkeypatched spies/hooks are never bypassed.
        any_patched = any(
            (type(ser) in _RUST_BUILTIN_DESER and type(ser).deserialize is not _RUST_BUILTIN_DESER[type(ser)])
            or "deserialize" in ser.__dict__
            for ser in slist
        )
        specs = getattr(self, "_rust_field_specs", None)
        if specs is not None and not any_patched:
            return specs, bool(getattr(self, "_rust_ring_compatible", False))

        out: list[str] = []
        ring_ok = True
        for i, (fmt, ser) in enumerate(zip(self._data_format, slist)):
            ser_type = type(ser)
            if (
                i in custom_set
                or callable(getattr(ser, "deserialize_into", None))
                or (ser_type in _RUST_BUILTIN_DESER and ser_type.deserialize is not _RUST_BUILTIN_DESER[ser_type])
                or "deserialize" in ser.__dict__
            ):
                out.append("raw")
                ring_ok = False
                continue
            if ser_type is NoHeaderTensorSerializer and fmt.startswith("no_header_tensor:"):
                out.append(fmt)
            elif ser_type is TensorSerializer:
                out.append("tensor")
            elif ser_type is NoHeaderNumpySerializer and fmt.startswith("no_header_numpy:"):
                try:
                    dt_idx = int(fmt.split(":", 1)[1])
                except (ValueError, IndexError):
                    dt_idx = 999
                if dt_idx < 14:
                    out.append(fmt)
                else:
                    out.append("raw")
                    ring_ok = False
            elif ser_type is NumpySerializer:
                out.append("numpy")
            elif ser_type is IntegerSerializer:
                out.append("int")
            elif ser_type is FloatSerializer:
                out.append("float")
            elif ser_type is BooleanSerializer:
                out.append("bool")
            elif ser_type is BytesSerializer:
                out.append("bytes")
                ring_ok = False
            elif ser_type is StringSerializer:
                out.append("str")
                ring_ok = False
            else:
                out.append("raw")
                ring_ok = False

        if not any_patched:
            self._rust_field_specs = out
            self._rust_ring_compatible = ring_ok and len(out) > 0
        return out, (ring_ok and len(out) > 0)

    def _ensure_rust_chunk_ready(self, chunk_index: int, chunk_filepath: str, filesize_bytes: int) -> None:
        ready = getattr(self, "_rust_ready_paths", None)
        if ready is None:
            ready = set()
            self._rust_ready_paths = ready
        if chunk_filepath not in ready:
            self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
            ready.add(chunk_filepath)

    def load_batch_into(
        self,
        slot: Any,
        start_row: int,
        indices: list[int],
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
        encryption: Encryption | None = None,
    ) -> bool:
        """GIL-free Rust direct-into-slot batch decode (supports classic, LDFZ01 framed zstd, & sample zstd)."""
        if self._is_encrypted or self._is_mds or encryption is not None or chunk_index not in self._mmap_allowed_chunks:
            return False
        if self._sample_compression and not str(self._config.get("compression") or "").lower().startswith("zstd"):
            return False
        rs = get_rust_module()
        if rs is None or not indices:
            return False

        field_specs, ring_ok = self._get_rust_field_specs()
        if not ring_ok:
            return False

        leaves, spec = tree_flatten(slot)
        if spec != self._data_spec or len(leaves) != len(field_specs):
            return False

        expected_dtypes: list[int] = []
        expected_shapes: list[list[int]] = []
        row_bytes: list[int] = []
        dst_bufs: list[np.ndarray] = []
        n_rows = len(indices)

        for f_spec, leaf in zip(field_specs, leaves):
            if (
                not isinstance(leaf, torch.Tensor)
                or leaf.device.type != "cpu"
                or not leaf.is_contiguous()
                or leaf.ndim < 1
                or start_row < 0
                or start_row + n_rows > leaf.shape[0]
            ):
                return False
            dt_id = _TORCH_DTYPE_TO_RUST_ID.get(leaf.dtype)
            if dt_id is None:
                return False
            if f_spec == "int" and (leaf.ndim != 1 or leaf.dtype != torch.int64):
                return False
            if f_spec == "float" and (leaf.ndim != 1 or leaf.dtype != torch.float64):
                return False
            if f_spec == "bool" and (leaf.ndim != 1 or leaf.dtype != torch.bool):
                return False
            if f_spec.startswith(("no_header_tensor:", "no_header_numpy:")) and leaf.ndim != 2:
                return False

            shape = list(leaf.shape[1:])
            rb = (math.prod(shape) if shape else 1) * leaf.element_size()
            expected_dtypes.append(dt_id)
            expected_shapes.append(shape)
            row_bytes.append(rb)
            dst_bufs.append(_tensor_to_writable_buf(leaf))

        self._ensure_rust_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
        table_indices = [idx - begin if idx >= begin else idx for idx in indices]
        if any(t < 0 for t in table_indices):
            return False
        expected_num_items = int(self._chunks[chunk_index]["chunk_size"])
        return bool(
            rs.read_pytree_batch_into(
                chunk_filepath,
                table_indices,
                field_specs,
                expected_dtypes,
                expected_shapes,
                row_bytes,
                dst_bufs,
                int(start_row),
                bool(self._sample_compression),
                self._compression_level == "batch",
                expected_num_items,
            )
        )

    def load_batch(
        self,
        indices: list[int],
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
        encryption: Encryption | None = None,
    ) -> list[Any] | None:
        """GIL-free Rust parallel batch decode for PyTree chunks (returns ``None`` to fall back to Python)."""
        if (
            self._is_encrypted
            or self._is_mds
            or encryption is not None
            or chunk_index not in self._mmap_allowed_chunks
            or self._unflatten is None
        ):
            return None
        if self._sample_compression and not str(self._config.get("compression") or "").lower().startswith("zstd"):
            return None
        rs = get_rust_module()
        if rs is None or not indices:
            return None

        field_specs, _ = self._get_rust_field_specs()
        self._ensure_rust_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
        table_indices = [idx - begin if idx >= begin else idx for idx in indices]
        if any(t < 0 for t in table_indices):
            return None
        expected_num_items = int(self._chunks[chunk_index]["chunk_size"])

        cols = rs.read_pytree_items(
            chunk_filepath,
            table_indices,
            field_specs,
            sample_zstd=bool(self._sample_compression),
            expect_framed=(self._compression_level == "batch"),
            expected_num_items=expected_num_items,
        )
        if cols is None:
            return None

        batch_len = len(indices)
        slist = self._serializers_list
        materialized: list[Any] = []
        for f, col in enumerate(cols):
            tag = col[0]
            if tag in ("int", "float", "bool", "bytes", "str"):
                materialized.append(col[1])
            elif tag == "raw":
                ser = slist[f]
                materialized.append([ser.deserialize(b) for b in col[1]])
            elif tag == "uniform_tensor":
                _, dt_idx, shape, ba = col
                tdt = _TORCH_DTYPES_MAPPING[dt_idx]
                if len(ba) == 0:
                    materialized.append(torch.empty((batch_len, *shape), dtype=tdt))
                else:
                    materialized.append(torch.frombuffer(ba, dtype=tdt).reshape(batch_len, *shape))
            elif tag == "ragged_tensor":
                materialized.append(
                    [
                        torch.empty(shape, dtype=_TORCH_DTYPES_MAPPING[dt_idx])
                        if len(ba) == 0
                        else torch.frombuffer(ba, dtype=_TORCH_DTYPES_MAPPING[dt_idx]).reshape(shape)
                        for dt_idx, shape, ba in col[1]
                    ]
                )
            elif tag == "uniform_numpy":
                _, dt_idx, shape, ba = col
                ndt = _NUMPY_DTYPES_MAPPING[dt_idx]
                arr = np.frombuffer(ba, dtype=ndt).reshape(batch_len, *shape)
                materialized.append([arr[i : i + 1].reshape(()) for i in range(batch_len)] if not shape else arr)
            elif tag == "ragged_numpy":
                materialized.append(
                    [
                        np.frombuffer(ba, dtype=_NUMPY_DTYPES_MAPPING[dt_idx]).reshape(shape)
                        for dt_idx, shape, ba in col[1]
                    ]
                )
            else:
                return None

        unflatten = self._unflatten
        if len(materialized) == 1:
            col0 = materialized[0]
            if unflatten is _LEAF_UNFLATTEN:
                return [col0[i] for i in range(batch_len)]
            return [unflatten([col0[i]]) for i in range(batch_len)]
        return [unflatten([col[i] for col in materialized]) for i in range(batch_len)]

    def _ensure_chunk_mmap(self, chunk_filepath: str, chunk_index: int, *, make_current: bool) -> None:
        """Map ``chunk_filepath`` into the LRU; optionally make it the active item mapping."""
        cached = self._mapped.get(chunk_index)
        if cached is not None and cached[2] == chunk_filepath:
            if make_current:
                self._apply_mapped_chunk(chunk_index, cached)
            else:
                self._mapped.move_to_end(chunk_index)
            return
        handle = _open_chunk_file(chunk_filepath)
        chunk_mmap = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        if os.name == "nt":
            self._mmap_handles[chunk_index] = handle
        else:
            handle.close()
        index_num_items = int(self._chunks[chunk_index]["chunk_size"])
        if is_framed_chunk(chunk_mmap):
            header = parse_framed_header(chunk_mmap)
            if header.num_items != index_num_items:
                chunk_mmap.close()
                handle = self._mmap_handles.pop(chunk_index, None)
                if handle is not None:
                    handle.close()
                raise RuntimeError(
                    f"Chunk {chunk_index} framed item count ({header.num_items}) does not match "
                    f"index.json chunk_size ({index_num_items}) for {chunk_filepath}."
                )
            self._framed_meta[chunk_index] = header
            offsets = header.offsets
        else:
            if self._compression_level == "batch":
                chunk_mmap.close()
                handle = self._mmap_handles.pop(chunk_index, None)
                if handle is not None:
                    handle.close()
                raise self._missing_framed_magic_error(chunk_filepath)
            self._framed_meta[chunk_index] = None
            header_num_items = int(np.frombuffer(chunk_mmap, dtype=np.uint32, count=1, offset=0)[0])
            if header_num_items != index_num_items:
                chunk_mmap.close()
                handle = self._mmap_handles.pop(chunk_index, None)
                if handle is not None:
                    handle.close()
                raise RuntimeError(
                    f"Chunk {chunk_index} header item count ({header_num_items}) does not match "
                    f"index.json chunk_size ({index_num_items}) for {chunk_filepath}."
                )
            offsets = np.frombuffer(chunk_mmap, dtype=np.uint32, count=header_num_items + 1, offset=4).tolist()
        madvise_mmap(chunk_mmap, willneed=self._posix_willneed)
        self._mapped[chunk_index] = (chunk_mmap, offsets, chunk_filepath)
        self._mapped.move_to_end(chunk_index)
        if make_current:
            self._apply_mapped_chunk(chunk_index, self._mapped[chunk_index])
        self._evict_mapped_chunks(protect=chunk_index)

    def _apply_mapped_chunk(self, chunk_index: int, cached: tuple[mmap.mmap, list[int], str]) -> None:
        self._clear_item_page()
        if self._mmap_chunk_index != chunk_index:
            self._chunk_rows = None
            self._chunk_rows_index = None
            self._win_start = 0
            self._clear_arrow_footer()
        if self._mmap_view is not None:
            with contextlib.suppress(BufferError, ValueError):
                self._mmap_view.release()
        chunk_mmap, offsets, chunk_filepath = cached
        self._mmap = chunk_mmap
        self._open_handle = None
        self._offsets = offsets
        self._chunk_filepath = chunk_filepath
        self._mmap_chunk_index = chunk_index
        self._mmap_view = memoryview(chunk_mmap)
        self._mapped.move_to_end(chunk_index)

    def _close_mapping(self, chunk_index: int, chunk_mmap: mmap.mmap) -> None:
        """Drop views into ``chunk_mmap`` then close it so the fd is released."""
        if self._arrow_table_index == chunk_index or self._arrow_reader_index == chunk_index:
            self._clear_arrow_footer()
        if self._mmap is chunk_mmap:
            if self._mmap_view is not None:
                with contextlib.suppress(BufferError, ValueError):
                    self._mmap_view.release()
            self._mmap = None
            self._mmap_view = None
            self._offsets = None
            self._open_handle = None
            self._mmap_chunk_index = None
            if self._chunk_rows_index == chunk_index:
                self._chunk_rows = None
                self._chunk_rows_index = None
                self._win_start = 0
        if self._page_chunk == chunk_index:
            self._clear_item_page()
        handle = self._mmap_handles.pop(chunk_index, None)
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.close()
        self._framed_meta.pop(chunk_index, None)
        with contextlib.suppress(BufferError, ValueError, OSError):
            chunk_mmap.close()

    def _evict_mapped_chunks(self, protect: int | None = None) -> None:
        for old_idx in list(self._mapped):
            if len(self._mapped) <= self._mmap_keep:
                break
            if old_idx == protect:
                continue
            old_mmap, _, _ = self._mapped[old_idx]
            if old_mmap is self._mmap:
                continue
            self._mapped.pop(old_idx)
            self._close_mapping(old_idx, old_mmap)

    def _close_open_chunk(self) -> None:
        """Release every memory-map / file handle this loader still holds."""
        self._clear_arrow_footer()
        self._clear_item_page()
        if self._mmap_view is not None:
            with contextlib.suppress(BufferError, ValueError):
                self._mmap_view.release()
        self._mmap_view = None
        self._offsets = None
        self._mmap = None
        self._close_non_mmap_handle()
        self._mmap_chunk_index = None
        self._chunk_rows = None
        self._chunk_rows_index = None
        self._win_start = 0
        self._framed_meta.clear()
        self._no_arrow_chunks.clear()
        self._skip_batched_chunk = None
        self._framed_inflate_buf = None
        self._framed_inflate_key = None
        for idx in list(self._mapped):
            cached = self._mapped.pop(idx, None)
            if cached is not None:
                self._close_mapping(idx, cached[0])

    def close(self, chunk_index: int) -> None:
        """Close the open file handle / memory-map for the current chunk."""
        del chunk_index
        self._close_open_chunk()
        self._chunk_filepath = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._close_open_chunk()

    def delete(self, chunk_index: int, chunk_filepath: str) -> None:
        if getattr(self, "_posix_fast", False):
            return
        if getattr(self, "_open_chunk_index", None) == chunk_index or self._chunk_filepath == chunk_filepath:
            self._close_open_chunk()
            self._chunk_filepath = None
        with self._offset_cache_lock:
            self._offset_cache.pop((chunk_index, chunk_filepath), None)
        self._framed_meta.pop(chunk_index, None)
        self._no_arrow_chunks.discard(chunk_index)
        ready = getattr(self, "_rust_ready_paths", None)
        if ready is not None:
            ready.discard(chunk_filepath)
        rs = get_rust_module()
        if rs is not None:
            rs.evict_chunk(chunk_filepath)
        with trace_span("delete", CAT_DELETE, chunk=chunk_index):
            if os.path.exists(chunk_filepath):
                if _DEBUG:
                    print(f"delete_chunk_{chunk_index}")
                os.remove(chunk_filepath)

    def _validate_encryption(self, encryption: Encryption | None) -> None:
        """Validate the encryption object."""
        if not encryption:
            raise ValueError("Data is encrypted but no encryption object was provided.")
        if encryption.algorithm != self._config["encryption"]["algorithm"]:
            raise ValueError("Encryption algorithm mismatch.")
        if encryption.level != self._config["encryption"]["level"]:
            raise ValueError("Encryption level mismatch.")

    @classmethod
    def encode_data(cls, data: list[bytes], sizes: list[int], flattened: list[Any]) -> tuple[bytes, int | None]:
        """Encodes multiple serialized objects into a single binary format with size metadata.

        This method combines multiple serialized objects into a single byte array, prefixed with their sizes.
        The resulting format is: [size_header][concatenated_data], where size_header contains the byte sizes
        of each object encoded as uint32.

        Args:
            data: List of serialized objects as bytes
            sizes: List of integers representing the byte size of each object
            flattened: List of flattened pytree leaves

        Returns:
            Tuple containing:
                - bytes: Combined binary data with header
                - Optional[int]: dimension of the item (None for PyTreeLoader)

        Example:
            For a row containing [int, image, tensor]:
            - sizes might be [4, 100000, 1000] (number of bytes for each object)
            - data would be their respective serialized bytes
            The method combines these into:

                [size_bytes][int_bytes][image_bytes][tensor_bytes]
        """
        n = len(sizes)
        body_len = 0
        for size in sizes:
            body_len += size
        header_len = 4 * n
        out = bytearray(header_len + body_len)
        if n:
            out[0:header_len] = struct.pack("<" + "I" * n, *sizes)
        cursor = header_len
        for chunk, size in zip(data, sizes):
            out[cursor : cursor + size] = chunk
            cursor += size
        return bytes(out), None

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        # File handle / memory-map are per-process and not picklable; lazily re-created on the
        # first read in the receiving process.
        state["_open_handle"] = None
        state["_chunk_filepath"] = None
        state["_mmap"] = None
        state["_offsets"] = None
        state["_mapped"] = OrderedDict()
        state["_mmap_handles"] = {}
        state["_page"] = None
        state["_page_chunk"] = None
        state["_mmap_view"] = None
        state["_mmap_chunk_index"] = None
        state["_chunk_rows"] = None
        state["_chunk_rows_index"] = None
        state["_win_start"] = 0
        state["_batch_rows"] = None
        state["_arrow_table"] = None
        state["_arrow_table_index"] = None
        state["_arrow_reader"] = None
        state["_arrow_reader_index"] = None
        state["_arrow_reader_is_file"] = False
        state["_arrow_accessors"] = None
        state["_arrow_stream_ends"] = None
        state["_arrow_mm_source"] = None
        state["_framed_meta"] = {}
        state["_framed_decompressor"] = None
        state["_framed_inflate_buf"] = None
        state["_framed_inflate_key"] = None
        state["_open_fd"] = -1
        state["_offset_cache"] = OrderedDict()
        state["_offset_cache_lock"] = None
        state["_no_arrow_chunks"] = set()
        state["_skip_batched_chunk"] = None
        # Compiled unflatten closures aren't picklable; rebuild after unpickle.
        state["_unflatten"] = None
        state["_sizes_struct"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "_page"):
            self._page = None
            self._page_chunk = None
            self._page_start = 0
            self._page_end = 0
            self._page_byte0 = 0
            self._page_bytes = 0
        if not hasattr(self, "_mmap_view"):
            self._mmap_view = None
        if not hasattr(self, "_posix_willneed"):
            self._posix_willneed = True
        if not hasattr(self, "_chunk_rows"):
            self._chunk_rows = None
            self._chunk_rows_index = None
            self._mmap_chunk_index = None
            self._win_start = 0
            self._batch_rows = None
        if not hasattr(self, "_arrow_table"):
            self._arrow_table = None
            self._arrow_table_index = None
        if not hasattr(self, "_arrow_reader"):
            self._arrow_reader = None
            self._arrow_reader_index = None
            self._arrow_reader_is_file = False
        if not hasattr(self, "_framed_meta"):
            self._framed_meta = {}
            self._framed_decompressor = None
            self._framed_inflate_buf = None
        if not hasattr(self, "_framed_inflate_key"):
            self._framed_inflate_key = None
        self._open_fd = -1
        if not hasattr(self, "_offset_cache") or self._offset_cache is None:
            self._offset_cache = OrderedDict()
        if not hasattr(self, "_offset_cache_max"):
            self._offset_cache_max = _DEFAULT_OFFSET_CACHE_MAX
        self._offset_cache_lock = threading.Lock()
        self._no_arrow_chunks = set()
        self._skip_batched_chunk = None
        cfg = getattr(self, "_config", None)
        is_cfg_dict = isinstance(cfg, dict)
        self._is_encrypted = bool(cfg.get("encryption")) if is_cfg_dict else False
        self._is_mds = is_cfg_dict and cfg.get("format") == "mds"
        slist = getattr(self, "_serializers_list", ())
        self._bytes_leaf_mask = tuple(type(s).__name__ not in _MEMORYVIEW_SAFE_SERIALIZER_NAMES for s in slist)
        self._any_bytes_leaf = any(self._bytes_leaf_mask)
        self._needs_owned_slice = self._any_bytes_leaf
        data_spec = getattr(self, "_data_spec", None)
        if isinstance(data_spec, TreeSpec):
            self._unflatten = _compile_treespec_unflatten(data_spec)
        if not hasattr(self, "_custom_arrow_paths"):
            self._custom_arrow_paths = None
            if getattr(self, "_has_custom_serializers", False) and isinstance(data_spec, TreeSpec):
                all_paths = _treespec_leaf_paths(data_spec)
                if all_paths is not None and len(all_paths) == len(slist):
                    self._custom_arrow_paths = tuple((all_paths[i], i) for i in self._custom_serializer_indices)
        sizes_fmt = getattr(self, "_sizes_fmt", None)
        self._sizes_struct = struct.Struct(sizes_fmt) if sizes_fmt else None

    def shallow_clone_for_thread(self) -> "PyTreeLoader":
        """Create a thread-private PyTreeLoader sharing immutable schema & thread-safe offset cache."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        # Private per-thread I/O handles, prefetch providers, serializers, mmap LRU, decode windows, and cursors.
        clone._force_download_queue = None
        clone._chunk_ready_provider = None
        clone._prefetch_error_provider = None
        clone._batch_rows = None
        if hasattr(self, "_serializers") and self._serializers is not None:
            clone._serializers = {k: _clone_serializer(v) for k, v in self._serializers.items()}
            if hasattr(self, "_data_format") and self._data_format is not None:
                clone._serializers_list = [clone._serializers[df] for df in self._data_format]
        clone._chunk_filepath = None
        clone._decrypted_chunks = {}
        clone._open_handle = None
        clone._open_fd = -1
        clone._mmap = None
        clone._offsets = None
        clone._mmap_allowed_chunks = set(self._mmap_allowed_chunks)
        clone._mapped = OrderedDict()
        clone._mmap_handles = {}
        clone._page = None
        clone._page_chunk = None
        clone._page_start = 0
        clone._page_end = 0
        clone._page_byte0 = 0
        clone._mmap_view = None
        clone._mmap_chunk_index = None
        clone._chunk_rows = None
        clone._chunk_rows_index = None
        clone._win_start = 0
        clone._arrow_table = None
        clone._arrow_table_index = None
        clone._arrow_reader = None
        clone._arrow_reader_index = None
        clone._arrow_reader_is_file = False
        clone._arrow_accessors = None
        clone._arrow_stream_ends = None
        clone._arrow_mm_source = None
        clone._rust_ready_paths = set()
        clone._rust_field_specs = None
        clone._rust_ring_compatible = False
        clone._framed_meta = {}
        clone._framed_decompressor = None
        clone._framed_inflate_buf = None
        clone._framed_inflate_key = None
        clone._no_arrow_chunks = set()
        clone._skip_batched_chunk = None
        # Share the thread-safe offset cache across worker threads so each chunk header is read once.
        clone._offset_cache = self._offset_cache
        clone._offset_cache_lock = self._offset_cache_lock
        return clone


class TokensLoader(BaseItemLoader):
    def __init__(self, block_size: int | None = None, *, stride: int | None = None):
        """The Tokens Loader is an optimizer item loader for NLP.

        Args:
            block_size: The context length to use during training.
            stride: Distance in tokens between window starts within a chunk. Defaults to the block size.

        """
        super().__init__()
        if stride is not None and (not isinstance(stride, int) or isinstance(stride, bool) or stride < 1):
            raise ValueError("stride must be a positive integer")
        self._block_size = block_size
        self._stride = block_size if stride is None else stride
        self._mmaps: dict[int, np.memmap] = {}
        self._buffers: dict[int, bytes] = {}
        # keeps track of number of readers for each chunk (can be more than 1 if multiple workers are reading)
        self._counter = defaultdict(int)
        self._posix_fast = False
        self._posix_willneed = True
        self._mmap_keep = 1
        self._dtype: torch.dtype | None = None
        self._chunk_filepaths: dict[str, bool] = {}

    def state_dict(self) -> dict:
        assert self._block_size
        state = {"block_size": self._block_size}
        if self._stride != self._block_size:
            state["stride"] = self._stride
        return state

    def _num_blocks(self, num_tokens: int) -> int:
        assert self._block_size
        assert self._stride
        return max(0, 1 + (num_tokens - self._block_size) // self._stride)

    def setup(
        self,
        config: dict,
        chunks: Sequence[Any],
        serializers: dict[str, Serializer],
        region_of_interest: list[tuple[int, int]] | None = None,
    ) -> None:
        super().setup(config, chunks, serializers, region_of_interest)

        serializer_name, dtype_index = self._data_format[0].split(":")
        if serializer_name not in ["no_header_numpy", "no_header_tensor"]:
            raise ValueError("The provided data format isn't supported.")

        self._serializer_name = serializer_name
        self._dtype = (
            _TORCH_DTYPES_MAPPING[int(dtype_index)]  # type: ignore
            if serializer_name == "no_header_tensor"
            else _NUMPY_DTYPES_MAPPING[int(dtype_index)]
        )
        has_any_dim = getattr(self._chunks, "has_any_dim", None)
        if isinstance(has_any_dim, bool):
            if not has_any_dim:
                raise ValueError("The provided chunks isn't properly setup.")
        elif all(chunk["dim"] is None for chunk in self._chunks):
            raise ValueError("The provided chunks isn't properly setup.")

    def generate_intervals(self) -> list[Interval]:
        assert self._block_size
        assert self._stride
        dims_fn = getattr(self._chunks, "dims_array", None)
        if callable(dims_fn):
            dims_arr = dims_fn()
            if dims_arr is not None and not np.any(dims_arr < 0):
                dims_arr = dims_arr.astype(np.int64, copy=False)
                blocks = np.maximum(0, 1 + (dims_arr - self._block_size) // self._stride)
                prefix_arr = np.empty(len(blocks) + 1, dtype=np.int64)
                prefix_arr[0] = 0
                np.cumsum(blocks, out=prefix_arr[1:])
                prefix = prefix_arr.tolist()
                roi = self.region_of_interest
                if roi is None:
                    return [Interval(b, b, e, e) for b, e in zip(prefix[:-1], prefix[1:])]
                if len(roi) < len(prefix) - 1:
                    raise IndexError("region_of_interest length is smaller than the number of chunks")
                return [Interval(b, b + r[0], b + r[1], e) for b, e, r in zip(prefix[:-1], prefix[1:], roi)]

        intervals = []
        begin = 0
        end = 0
        for idx, chunk in enumerate(self._chunks):
            dim = chunk["dim"]  # number of tokens in the chunk
            num_blocks = self._num_blocks(dim)
            end += num_blocks
            start_idx, end_idx = begin, end
            if self.region_of_interest is not None:
                start_idx = begin + self.region_of_interest[idx][0]
                end_idx = begin + self.region_of_interest[idx][1]
            intervals.append(Interval(begin, start_idx, end_idx, end))
            begin += num_blocks
        return intervals

    def set_posix_fast(self, enabled: bool, keep: int = 4, *, willneed: bool = True) -> None:
        self._posix_fast = enabled
        self._posix_willneed = willneed
        self._mmap_keep = max(1, keep) if enabled else 1

    def warm_posix_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        """Page-cache hint only. Mapping every upcoming chunk leaked fds (CI EMFILE)."""
        del chunk_index
        if self._posix_willneed:
            advise_willneed(chunk_filepath)

    def _evict_token_mmaps(self, protect: int | None = None) -> None:
        if not self._posix_fast or self._mmap_keep <= 0:
            return
        for old_idx in list(self._mmaps):
            if len(self._mmaps) <= self._mmap_keep:
                break
            if old_idx == protect:
                continue
            buf = self._buffers.pop(old_idx, None)
            del buf
            mm = self._mmaps.pop(old_idx)
            with contextlib.suppress(BufferError, ValueError, OSError):
                mm._mmap.close()
            self._counter.pop(old_idx, None)

    def _load_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        chunk_index = _as_chunk_index(chunk_index)
        if chunk_index in self._mmaps and chunk_index in self._buffers:
            return
        if chunk_index in self._mmaps and chunk_index not in self._buffers:
            mm = self._mmaps.pop(chunk_index)
            with contextlib.suppress(BufferError, ValueError, OSError):
                mm._mmap.close()
            self._counter.pop(chunk_index, None)
        chunk = self._chunks[chunk_index]

        # Skip the header
        # [number of items] + [number of offsets (number of items in the chunk + 1)] {since offset starts at 0}
        # multiplied by the header encoding dtype (np.uint32)
        # for more details on the chunk's binary format, see `writer.py::_create_chunk`
        offset = (1 + chunk["chunk_size"] + 1) * 4
        mmap = np.memmap(chunk_filepath, mode="r", order="C", offset=offset)
        self._mmaps[chunk_index] = mmap
        self._buffers[chunk_index] = memoryview(mmap)  # type: ignore
        self._counter[chunk_index] += 1
        self._evict_token_mmaps(protect=chunk_index)

    def pre_load_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        # This is called within the prepare chunks thread, so we overlap data loading with data reading.
        if chunk_filepath not in self._chunk_filepaths:
            self._chunk_filepaths[chunk_filepath] = True

        if os.path.exists(chunk_filepath) and os.stat(chunk_filepath).st_size > 0:
            self._load_chunk(_as_chunk_index(chunk_index), chunk_filepath)

    def shallow_clone_for_thread(self) -> "TokensLoader":
        """Create a thread-private TokensLoader sharing immutable schema."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone._force_download_queue = None
        clone._chunk_ready_provider = None
        clone._prefetch_error_provider = None
        clone._mmaps = {}
        clone._buffers = {}
        clone._counter = defaultdict(int)
        clone._chunk_filepaths = {}
        return clone

    def load_item_from_chunk(
        self,
        index: int,
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
    ) -> torch.Tensor:
        assert self._block_size
        chunk_index = _as_chunk_index(chunk_index)

        # Hot-path hit: buffer is already mapped in memory (skip per-sample os.path.isfile stat!).
        buffer = self._buffers.get(chunk_index)
        if buffer is None:
            if chunk_filepath in self._chunk_filepaths and not os.path.isfile(chunk_filepath):
                del self._chunk_filepaths[chunk_filepath]

            if chunk_filepath not in self._chunk_filepaths:
                self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
                self._chunk_filepaths[chunk_filepath] = True

            self._load_chunk(chunk_index, chunk_filepath)
            buffer = self._buffers.get(chunk_index)
            if buffer is None:
                self._mmaps.pop(chunk_index, None)
                self._load_chunk(chunk_index, chunk_filepath)
                buffer = self._buffers[chunk_index]

        assert self._dtype

        # The window index is relative to the start of this chunk.
        assert self._stride
        offset = self._dtype.itemsize * (index - begin) * self._stride

        # Copy out of the memmap. ``close()`` unmaps the previous chunk on the next sample, and
        # DataLoader may still be pickling the last items — a view into a closed mmap is SIGSEGV.
        if self._serializer_name == "no_header_tensor":
            data = torch.frombuffer(buffer, dtype=self._dtype, count=self._block_size, offset=offset).clone()
        else:
            data = np.frombuffer(buffer, dtype=self._dtype, count=self._block_size, offset=offset).copy()  # type: ignore

        return data

    def _tokens_dtype_matches(self, tensor_dtype: torch.dtype) -> bool:
        dtype: Any = self._dtype
        assert dtype is not None
        if self._serializer_name == "no_header_tensor":
            return bool(tensor_dtype == dtype)
        expected = _NUMPY_TO_TORCH_DTYPE.get(dtype if isinstance(dtype, np.dtype) else np.dtype(dtype))
        return expected is not None and tensor_dtype == expected

    def _ensure_chunk_memmap(self, chunk_index: int, chunk_filepath: str, filesize_bytes: int) -> np.memmap:
        mm = self._mmaps.get(chunk_index)
        if mm is None or chunk_index not in self._buffers:
            if chunk_filepath in self._chunk_filepaths and not os.path.isfile(chunk_filepath):
                del self._chunk_filepaths[chunk_filepath]

            if chunk_filepath not in self._chunk_filepaths:
                self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
                self._chunk_filepaths[chunk_filepath] = True

            self._load_chunk(chunk_index, chunk_filepath)
            mm = self._mmaps.get(chunk_index)
            if mm is None:
                self._mmaps.pop(chunk_index, None)
                self._load_chunk(chunk_index, chunk_filepath)
                mm = self._mmaps[chunk_index]
        return mm

    def load_item_into(
        self,
        dst: torch.Tensor,
        index: int,
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
    ) -> bool:
        """Copy one token block directly from the chunk memmap into preallocated ``dst``."""
        assert self._block_size
        assert self._dtype is not None
        # The contiguous-block fast path cannot represent non-default strides.
        if self._stride != self._block_size:
            return False
        if (
            not isinstance(dst, torch.Tensor)
            or dst.device.type != "cpu"
            or not dst.is_contiguous()
            or dst.shape != (self._block_size,)
            or not self._tokens_dtype_matches(dst.dtype)
        ):
            return False

        chunk_index = _as_chunk_index(chunk_index)
        rs = get_rust_module()
        if rs is not None:
            if index < begin:
                return False
            if chunk_filepath not in self._chunk_filepaths:
                self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
                self._chunk_filepaths[chunk_filepath] = True
            header_offset = (1 + self._chunks[chunk_index]["chunk_size"] + 1) * 4
            block_bytes = self._dtype.itemsize * self._block_size
            rs.read_tokens_batch_into(
                chunk_filepath, header_offset, block_bytes, [index - begin], _tensor_to_writable_buf(dst), 0
            )
            return True

        mm = self._ensure_chunk_memmap(chunk_index, chunk_filepath, filesize_bytes)
        block_bytes = self._dtype.itemsize * self._block_size
        offset = (index - begin) * block_bytes
        dst.view(torch.uint8).numpy().reshape(-1)[:] = mm[offset : offset + block_bytes]
        return True

    def load_batch_into(
        self,
        dst_slot: torch.Tensor,
        start_row: int,
        indices: list[int],
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
    ) -> bool:
        """Copy multiple token blocks from one chunk directly into ``dst_slot[start_row:]`` in C/Rust."""
        assert self._block_size
        assert self._dtype is not None
        # The contiguous-block fast path cannot represent non-default strides.
        if self._stride != self._block_size:
            return False
        if (
            not isinstance(dst_slot, torch.Tensor)
            or dst_slot.device.type != "cpu"
            or not dst_slot.is_contiguous()
            or dst_slot.ndim != 2
            or dst_slot.shape[1] != self._block_size
            or start_row < 0
            or start_row + len(indices) > dst_slot.shape[0]
            or not self._tokens_dtype_matches(dst_slot.dtype)
        ):
            return False

        chunk_index = _as_chunk_index(chunk_index)
        rs = get_rust_module()
        if rs is not None:
            if any(idx < begin for idx in indices):
                return False
            if chunk_filepath not in self._chunk_filepaths:
                self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
                self._chunk_filepaths[chunk_filepath] = True
            header_offset = (1 + self._chunks[chunk_index]["chunk_size"] + 1) * 4
            block_bytes = self._dtype.itemsize * self._block_size
            rel_indices = [idx - begin for idx in indices]
            rs.read_tokens_batch_into(
                chunk_filepath, header_offset, block_bytes, rel_indices, _tensor_to_writable_buf(dst_slot), start_row
            )
            return True

        mm = self._ensure_chunk_memmap(chunk_index, chunk_filepath, filesize_bytes)
        block_bytes = self._dtype.itemsize * self._block_size
        n_blocks = mm.size // block_bytes
        src_2d = mm[: n_blocks * block_bytes].reshape(n_blocks, block_bytes)
        dst_2d = dst_slot.view(torch.uint8).numpy().reshape(dst_slot.shape[0], block_bytes)
        row = start_row
        for idx in indices:
            dst_2d[row] = src_2d[idx - begin]
            row += 1
        return True

    def load_batch(
        self,
        indices: list[int],
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
    ) -> list[Any] | None:
        """GIL-free Rust batch read for TokensLoader (used when ``pinned_ring_size=0``)."""
        if self._stride != self._block_size:
            return None
        rs = get_rust_module()
        if rs is None or not indices or self._block_size is None or self._dtype is None:
            return None
        if any(idx < begin for idx in indices):
            return None
        chunk_index = _as_chunk_index(chunk_index)
        if chunk_filepath not in self._chunk_filepaths:
            self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
            self._chunk_filepaths[chunk_filepath] = True
        header_offset = (1 + self._chunks[chunk_index]["chunk_size"] + 1) * 4
        block_bytes = self._dtype.itemsize * self._block_size
        rel_indices = [idx - begin for idx in indices]
        ba = rs.read_tokens_batch(chunk_filepath, header_offset, block_bytes, rel_indices)
        n = len(indices)
        if self._serializer_name == "no_header_tensor":
            batch_t = torch.frombuffer(ba, dtype=self._dtype).reshape(n, self._block_size)
            return [batch_t[i] for i in range(n)]
        batch_arr = np.frombuffer(ba, dtype=self._dtype).reshape(n, self._block_size)
        return [batch_arr[i] for i in range(n)]

    def delete(self, chunk_index: int, chunk_filepath: str) -> None:
        chunk_index = _as_chunk_index(chunk_index)
        self._chunk_filepaths.pop(chunk_filepath, None)
        rs = get_rust_module()
        if rs is not None:
            rs.evict_chunk(chunk_filepath)
        with trace_span("delete", CAT_DELETE, chunk=chunk_index):
            if os.path.exists(chunk_filepath):
                if chunk_index in self._buffers:
                    del self._buffers[chunk_index]
                if chunk_index in self._mmaps:
                    # explicitly close before deleting. Won't raise error if already closed.
                    self._mmaps[chunk_index]._mmap.close()
                    del self._mmaps[chunk_index]
                    del self._counter[chunk_index]
                os.remove(chunk_filepath)

    def close(self, chunk_index: int) -> None:
        """Release the memory-mapped file for a specific chunk index."""
        chunk_index = _as_chunk_index(chunk_index)
        self._counter[chunk_index] -= 1

        if self._posix_fast:
            # Keep mappings in the LRU; unmapping here races DataLoader IPC (SIGSEGV in CI).
            if self._counter[chunk_index] <= 0:
                self._counter.pop(chunk_index, None)
            self._evict_token_mmaps()
            return

        if self._counter[chunk_index] <= 0:
            if chunk_index in self._buffers:
                del self._buffers[chunk_index]
            if chunk_index in self._mmaps:
                self._mmaps[chunk_index]._mmap.close()
                del self._mmaps[chunk_index]
            self._counter.pop(chunk_index, None)

    def _close_open_chunk(self) -> None:
        for idx in list(self._mmaps):
            self._buffers.pop(idx, None)
            mm = self._mmaps.pop(idx)
            with contextlib.suppress(BufferError, ValueError, OSError):
                mm._mmap.close()
        self._counter.clear()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._close_open_chunk()

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        # ``np.memmap`` / ``memoryview`` are not picklable. POSIX-fast warms these in the parent
        # before DataLoader workers spawn; drop them and remap after unpickle.
        state["_mmaps"] = {}
        state["_buffers"] = {}
        return state

    @classmethod
    def encode_data(cls, data: list[bytes], _: list[int], flattened: list[Any]) -> tuple[bytes, int | None]:
        r"""Encodes tokenized data into a raw byte format while preserving dimensional information.

        Parameters:
        - data (List[bytes]): A list containing a single element, which is the raw byte
          representation of tokenized data.
        - _ (List[int]): A list containing sizes of each PyTree leaf in the item.
          Since only one item (tokens) is present, this argument is ignored.
        - flattened (List[Any]): A list containing a single element, which is the list of tokens.

        Example:
            - Original data: "hello world"
            - Tokenized data: [1, 2] (word tokenizer)
            - Data (raw bytes): [b'\x01\x00\x00\x00\x02\x00\x00\x00']
              (raw bytes representing the tokenized data)
            - Flattened data: [[1, 2]] (returned by PyTree's `flatten` function)

        Returns:
        - Tuple[bytes, Optional[int]]:
            - bytes: The raw byte representation of tokenized data.
            - dimension: The number of tokens in the data (extracted from `flattened[0].shape[0]`).
        """
        leaf = flattened[0]
        shape = getattr(leaf, "shape", None)
        if shape is not None and len(shape) > 0:
            return data[0], int(shape[0])
        return data[0], len(leaf)


class ParquetLoader(BaseItemLoader):
    def __init__(
        self,
        pre_load_chunk: bool = False,
        low_memory: bool = True,
        columns: list[str] | None = None,
    ) -> None:
        if not _POLARS_AVAILABLE:
            raise ModuleNotFoundError(
                "You are using the Parquet item loader, which depends on `Polars > 1.0.0`.",
                "Please, run: `pip install polars>1.0.0`",
            )
        if not _PYARROW_AVAILABLE:
            raise ModuleNotFoundError("Please, run: `pip install pyarrow`")

        self._chunk_filepaths: dict[str, bool] = {}
        self._pre_load_chunk = pre_load_chunk
        self._low_memory = low_memory
        self._columns = columns

        if not self._low_memory:
            logger.warning(
                "You have set low_memory=False in ParquetLoader. "
                "This may result in high memory usage when processing large Parquet chunk files. "
                "Consider setting low_memory=True to reduce memory consumption."
            )

        self._remote_dir: str | None = None
        self._storage_options: dict | None = None

    def setup(
        self,
        config: dict,
        chunks: Sequence[Any],
        serializers: dict[str, Serializer],
        region_of_interest: list[tuple[int, int]] | None = None,
    ) -> None:
        self._config = config
        self._chunks = chunks
        self._serializers = {**serializers}
        self._data_format = self._config["data_format"]
        self._shift_idx = len(self._data_format) * 4
        self.region_of_interest = region_of_interest
        # ParquetLoader does not call ``BaseItemLoader.setup``; keep wait/force-download attrs defined.
        self._force_download_queue = None
        self._chunk_ready_provider = getattr(self, "_chunk_ready_provider", None)
        self._prefetch_error_provider = getattr(self, "_prefetch_error_provider", None)
        self._df: dict[int, Any] = {}
        self._chunk_row_groups: dict[int, Any] = {}
        self._chunk_row_group_item_read_count: dict[int, Any] = {}
        self._chunk_row_group_offsets: dict[int, list[int]] = {}

    def set_remote_source(self, remote_dir: str | None, storage_options: dict | None = None) -> None:
        self._remote_dir = remote_dir
        self._storage_options = storage_options or {}

    def _open_parquet_file(self, chunk_index: int, chunk_filepath: str) -> Any:
        del chunk_index
        import pyarrow.parquet as pq

        return pq.ParquetFile(chunk_filepath)

    def generate_intervals(self) -> list[Interval]:
        prefix_fn = getattr(self._chunks, "prefix_items_array", None)
        if callable(prefix_fn):
            prefix_arr = prefix_fn()
            if prefix_arr is not None:
                prefix = prefix_arr.tolist()
                roi = self.region_of_interest
                if roi is None:
                    return [Interval(b, b, e, e) for b, e in zip(prefix[:-1], prefix[1:])]
                if len(roi) < len(prefix) - 1:
                    raise IndexError("region_of_interest length is smaller than the number of chunks")
                return [Interval(b, b + r[0], b + r[1], e) for b, e, r in zip(prefix[:-1], prefix[1:], roi)]

        intervals = []
        begin = 0
        end = 0
        for idx, curr_chunk in enumerate(self._chunks):
            end += curr_chunk["chunk_size"]
            start_idx, end_idx = begin, end
            if self.region_of_interest is not None:
                start_idx = begin + self.region_of_interest[idx][0]
                end_idx = begin + self.region_of_interest[idx][1]

            intervals.append(Interval(begin, start_idx, end_idx, end))
            begin += curr_chunk["chunk_size"]
        return intervals

    def pre_load_chunk(self, chunk_index: int, chunk_filepath: str) -> None:
        """Preload the chunk in the background to gain some time."""
        if not self._pre_load_chunk or self._low_memory:
            return

        import polars as pl

        if chunk_index not in self._df and os.path.exists(chunk_filepath):
            scan = pl.scan_parquet(chunk_filepath, low_memory=True)
            if self._columns:
                scan = scan.select(self._columns)
            self._df[chunk_index] = scan.collect()

    def load_item_from_chunk(
        self,
        index: int,
        chunk_index: int,
        chunk_filepath: str,
        begin: int,
        filesize_bytes: int,
    ) -> Any:
        """Returns an item loaded from a parquet chunk."""
        if chunk_filepath in self._chunk_filepaths and not os.path.isfile(chunk_filepath):
            del self._chunk_filepaths[chunk_filepath]

        if chunk_filepath not in self._chunk_filepaths:
            self._wait_until_chunk_ready(chunk_index, chunk_filepath, filesize_bytes)
            self._chunk_filepaths[chunk_filepath] = True

        # relative index of the desired row within the chunk.
        relative_index = index - begin
        if self._low_memory:
            item_data = self._get_item_with_low_memory(chunk_index, chunk_filepath, relative_index)
        else:
            item_data = self._get_item(chunk_index, chunk_filepath, relative_index)

        return item_data

    def _get_item_with_low_memory(self, chunk_index: int, chunk_filepath: str, row_index: int) -> Any:
        """Retrieve a dataframe row from a parquet chunk in low memory mode.

        This method reads only the necessary row group from the parquet file using PyArrow
        and materializes it once with ``to_pylist()`` (Hugging Face / Arrow batch conversion).

        Args:
            chunk_index (int): The index of the chunk to be accessed.
            chunk_filepath (str): The file path of the parquet chunk.
            row_index (int): The relative row index within the loaded chunk.

        Returns:
            Any: The dataframe row corresponding to the specified index.
        """
        import bisect

        # Load the Parquet file metadata if not already loaded
        if chunk_index not in self._df:
            parquet_file = self._open_parquet_file(chunk_index, chunk_filepath)
            self._df[chunk_index] = parquet_file
            # Precompute cumulative row offsets as a prefix-sum so lookup works for row groups of any size.
            offsets = [0]
            num_row_groups = parquet_file.metadata.num_row_groups
            for i in range(num_row_groups):
                num_rows = parquet_file.metadata.row_group(i).num_rows
                offsets.append(offsets[-1] + num_rows)
            self._chunk_row_group_offsets[chunk_index] = offsets

        # Locate the row group containing row_index and the offset inside it.
        offsets = self._chunk_row_group_offsets[chunk_index]
        row_group_index = bisect.bisect_right(offsets, row_index) - 1
        row_index_within_group = row_index - offsets[row_group_index]
        row_group_size = offsets[row_group_index + 1] - offsets[row_group_index]

        # Cache the row group as a Python list of dicts. Hugging Face datasets / PyArrow
        # convert a whole RecordBatch at once (``to_pylist``); per-cell ``as_py()`` is ~2× slower.
        if chunk_index in self._chunk_row_groups and row_group_index in self._chunk_row_groups[chunk_index]:
            rows = self._chunk_row_groups[chunk_index][row_group_index]
            self._chunk_row_group_item_read_count[chunk_index][row_group_index] += 1
        else:
            table = self._df[chunk_index].read_row_group(row_group_index, columns=self._columns)
            rows = table.to_pylist()
            if chunk_index not in self._chunk_row_groups:
                self._chunk_row_groups[chunk_index] = {}
                self._chunk_row_group_item_read_count[chunk_index] = {}

            self._chunk_row_groups[chunk_index][row_group_index] = rows
            self._chunk_row_group_item_read_count[chunk_index][row_group_index] = 1

        read_count = self._chunk_row_group_item_read_count[chunk_index][row_group_index]
        if read_count >= row_group_size:
            del self._chunk_row_groups[chunk_index][row_group_index]
            del self._chunk_row_group_item_read_count[chunk_index][row_group_index]

        return rows[row_index_within_group]

    def _get_item(self, chunk_index: int, chunk_filepath: str, index: int) -> Any:
        """Retrieve a dataframe row from a parquet chunk by loading the entire chunk into memory.

        Note:
            This method reads the complete parquet file using Polars. Exercise caution with large files as it
            may significantly increase memory usage.

        Args:
            chunk_index (int): The index of the chunk to be accessed.
            chunk_filepath (str): The file path of the parquet chunk.
            index (int): The relative row index within the loaded chunk.

        Returns:
            Any: The dataframe row corresponding to the specified index.
        """
        import polars as pl

        if chunk_index not in self._df:
            scan = pl.scan_parquet(chunk_filepath, low_memory=True)
            if self._columns:
                scan = scan.select(self._columns)
            self._df[chunk_index] = scan.collect()

        # Retrieve the specific row from the dataframe
        # Note: The `named=True` argument is used to return the row as a dictionary
        return self._df[chunk_index].row(index, named=True)

    def delete(self, chunk_index: int, chunk_filepath: str) -> None:
        """Delete a chunk from the local filesystem."""
        with trace_span("delete", CAT_DELETE, chunk=chunk_index):
            self.close(chunk_index)
            if os.path.exists(chunk_filepath):
                os.remove(chunk_filepath)

    def close(self, chunk_index: int) -> None:
        """Release the memory-mapped file for a specific chunk index."""
        if chunk_index in self._df:
            del self._df[chunk_index]

        if chunk_index in self._chunk_row_groups:
            del self._chunk_row_groups[chunk_index]

        if chunk_index in self._chunk_row_group_item_read_count:
            del self._chunk_row_group_item_read_count[chunk_index]

        if chunk_index in self._chunk_row_group_offsets:
            del self._chunk_row_group_offsets[chunk_index]

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_df"] = {}
        state["_chunk_row_groups"] = {}
        state["_chunk_row_group_item_read_count"] = {}
        state["_chunk_row_group_offsets"] = {}
        return state

    def encode_data(self, data: list[bytes], sizes: list[int], flattened: list[Any]) -> Any:
        pass
