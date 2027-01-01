# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Universal data-source normalization, byte-size/compression parsing, and auto-media tagging for LDV2 ingest."""

from __future__ import annotations

import io
import json
import math
import re
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from litdata.ldv2.exceptions import SchemaEvolutionError
from litdata.ldv2.types import (
    CODEC_ADAPTIVE,
    CODEC_BITPACK,
    CODEC_LZ4,
    CODEC_NONE,
    CODEC_ZSTD,
    SAFE_WIDENINGS,
    TYPE_BF16,
    TYPE_FP8_E4M3FN,
    TYPE_FP8_E4M3FNUZ,
    TYPE_FP8_E5M2,
    TYPE_FP8_E5M2FNUZ,
    TYPE_NAME_TO_ID,
    RawTypedTensor,
)

_BYTE_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_BYTE_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


def parse_byte_size(val: int | str) -> int:
    """Parse an integer byte count or human-readable size string like ``'64MB'`` or ``'1.5GB'``."""
    if isinstance(val, bool):
        raise TypeError("Byte size cannot be a bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv <= 0:
            raise ValueError(f"Byte size must be > 0, got {iv}")
        return iv
    if not isinstance(val, str):
        raise TypeError(f"Expected int or str for byte size, got {type(val).__name__}")
    m = _BYTE_SIZE_RE.match(val)
    if not m:
        raise ValueError(f"Invalid byte size string {val!r}; expected e.g. '64MB', '128MiB', '1GB'")
    num = float(m.group(1))
    if not math.isfinite(num):
        raise ValueError(f"Invalid byte size string {val!r}: non-finite number")
    unit = m.group(2).lower()
    if unit not in _BYTE_UNITS:
        raise ValueError(f"Unknown byte size unit {m.group(2)!r} in {val!r}")
    out = int(num * _BYTE_UNITS[unit])
    if out <= 0:
        raise ValueError(f"Byte size must be > 0, got {val!r}")
    return out


_VALID_CODEC_IDS = frozenset({CODEC_NONE, CODEC_LZ4, CODEC_ZSTD, CODEC_BITPACK, CODEC_ADAPTIVE})


def parse_compression(compression: str | tuple[int, int] | None) -> tuple[int, int] | None:
    """Parse ``compression`` shorthand (``'lz4'``, ``'zstd'``, ``'zstd:6'``, ``'none'``, ``'bitpack'``)."""
    if compression is None:
        return None
    if isinstance(compression, tuple) and len(compression) == 2:
        c0, c1 = compression
        if (
            isinstance(c0, bool)
            or isinstance(c1, bool)
            or not isinstance(c0, (int, np.integer))
            or not isinstance(c1, (int, np.integer))
        ):
            raise TypeError(f"compression tuple elements must be ints, got ({type(c0).__name__}, {type(c1).__name__})")
        cid, cparam = int(c0), int(c1)
        if cid not in _VALID_CODEC_IDS:
            raise ValueError(f"Unknown codec_id {cid} in compression tuple {compression!r}")
        if cid == CODEC_ZSTD:
            if not (1 <= cparam <= 22):
                raise ValueError(f"zstd compression level must be in [1, 22], got {cparam}")
        elif cparam != 0:
            raise ValueError(f"compression parameter must be 0 for codec_id={cid}, got {cparam}")
        return (cid, cparam)
    if not isinstance(compression, str):
        raise TypeError(f"compression must be str, (codec_id, param), or None; got {type(compression).__name__}")
    spec = compression.strip().lower()
    if spec in ("", "adaptive", "auto"):
        return (CODEC_ADAPTIVE, 0)
    if spec in ("none", "raw", "uncompressed"):
        return (CODEC_NONE, 0)
    if spec == "lz4":
        return (CODEC_LZ4, 0)
    if spec == "bitpack":
        return (CODEC_BITPACK, 0)
    if spec == "zstd":
        return (CODEC_ZSTD, 3)
    if spec.startswith("zstd:"):
        lvl_str = spec.split(":", 1)[1].strip()
        try:
            lvl = int(lvl_str)
        except ValueError as exc:
            raise ValueError(f"Invalid zstd compression level in {compression!r}") from exc
        if not (1 <= lvl <= 22):
            raise ValueError(f"zstd compression level must be in [1, 22], got {lvl}")
        return (CODEC_ZSTD, lvl)
    raise ValueError(
        f"Unknown compression {compression!r}; expected 'none', 'lz4', 'zstd', 'zstd:<1..22>', 'bitpack', or 'adaptive'"
    )


def _is_pil_image(val: Any) -> bool:
    cls = type(val)
    mod = getattr(cls, "__module__", "")
    return mod.startswith("PIL.") and hasattr(val, "save") and hasattr(val, "mode") and hasattr(val, "size")


def _is_torch_tensor(val: Any) -> bool:
    return (
        type(val).__module__ == "torch" and hasattr(val, "detach") and hasattr(val, "dtype") and hasattr(val, "shape")
    )


def _is_litdata_media(val: Any) -> bool:
    return type(val).__module__.startswith("litdata.types")


def _encode_pil_image(img: Any) -> tuple[bytes, dict[str, Any]]:
    """Encode a PIL Image as JPEG (RGB/L) or PNG (alpha/transparency) + media codec metadata."""
    mode = str(img.mode)
    has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in getattr(img, "info", {}))
    buf = io.BytesIO()
    if has_alpha:
        out_img = img.convert("RGBA") if mode == "PA" else img
        out_img.save(buf, format="PNG")
        return buf.getvalue(), {"kind": "media", "format": "image:png"}
    rgb = img if mode in ("RGB", "L") else img.convert("RGB")
    rgb.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), {"kind": "media", "format": "jpeg"}


def _encode_torch_tensor(t: Any) -> tuple[Any, dict[str, Any]]:
    """Convert a ``torch.Tensor`` into a numpy array or ``RawTypedTensor`` + torch codec metadata."""
    import torch

    tc = t.detach().cpu().contiguous()
    dt_name = str(tc.dtype).removeprefix("torch.")
    codec = {"kind": "torch", "dtype": dt_name}
    if dt_name == "bfloat16":
        raw_b = b"" if tc.numel() == 0 else tc.reshape(-1).view(torch.uint8).numpy().tobytes()
        return RawTypedTensor(elem_dtype_id=TYPE_BF16, shape=tuple(int(d) for d in tc.shape), raw_bytes=raw_b), codec
    if dt_name == "float8_e4m3fn":
        raw_b = b"" if tc.numel() == 0 else tc.reshape(-1).view(torch.uint8).numpy().tobytes()
        return (
            RawTypedTensor(elem_dtype_id=TYPE_FP8_E4M3FN, shape=tuple(int(d) for d in tc.shape), raw_bytes=raw_b),
            codec,
        )
    if dt_name == "float8_e5m2":
        raw_b = b"" if tc.numel() == 0 else tc.reshape(-1).view(torch.uint8).numpy().tobytes()
        return (
            RawTypedTensor(elem_dtype_id=TYPE_FP8_E5M2, shape=tuple(int(d) for d in tc.shape), raw_bytes=raw_b),
            codec,
        )
    if dt_name == "float8_e4m3fnuz":
        raw_b = b"" if tc.numel() == 0 else tc.reshape(-1).view(torch.uint8).numpy().tobytes()
        return (
            RawTypedTensor(elem_dtype_id=TYPE_FP8_E4M3FNUZ, shape=tuple(int(d) for d in tc.shape), raw_bytes=raw_b),
            codec,
        )
    if dt_name == "float8_e5m2fnuz":
        raw_b = b"" if tc.numel() == 0 else tc.reshape(-1).view(torch.uint8).numpy().tobytes()
        return (
            RawTypedTensor(elem_dtype_id=TYPE_FP8_E5M2FNUZ, shape=tuple(int(d) for d in tc.shape), raw_bytes=raw_b),
            codec,
        )
    return tc.numpy(), codec


def _encode_litdata_media(val: Any) -> tuple[Any, dict[str, Any]]:
    """Serialize a ``litdata.types`` media wrapper (e.g. ``Jpeg``, ``Image``, ``Pil``, ``Tensor``) + codec tag."""
    cls_name = type(val).__name__.lower()
    if cls_name == "tensor":
        inner = getattr(val, "data", None)
        if inner is None:
            inner = getattr(val, "tensor", None)
        if inner is None:
            inner = getattr(val, "array", None)
        if inner is not None:
            if _is_torch_tensor(inner):
                return _encode_torch_tensor(inner)
            if isinstance(inner, np.ndarray):
                return inner, {"kind": "torch", "dtype": str(inner.dtype)}
    if cls_name == "jpeg":
        raw = bytes(val) if isinstance(val, (bytes, bytearray, memoryview)) else getattr(val, "data", None)
        if raw is None and hasattr(val, "to_bytes"):
            raw = val.to_bytes()
        if raw is not None:
            return bytes(raw), {"kind": "media", "format": "jpeg"}
    from litdata.streaming.serializers import _get_serializers

    for s_name, ser in _get_serializers(None, allow_pickle=False).items():
        if s_name == "pickle":
            continue
        if ser.can_serialize(val):
            raw_b, fmt = ser.serialize(val)
            tag = "jpeg" if s_name in ("jpeg", "jpg") else (fmt or s_name)
            return bytes(raw_b), {"kind": "media", "format": tag}
    raise TypeError(f"Unsupported litdata media type {type(val).__name__}")


def _normalize_single_val(val: Any) -> tuple[Any, dict[str, Any] | None]:
    if val is None or isinstance(val, (int, float, str, bool, bytes, np.ndarray, np.generic, RawTypedTensor)):
        return val, None
    if _is_pil_image(val):
        return _encode_pil_image(val)
    if _is_torch_tensor(val):
        return _encode_torch_tensor(val)
    if _is_litdata_media(val):
        return _encode_litdata_media(val)
    return val, None


def _needs_row_normalization(row: Mapping[str, Any]) -> bool:
    for v in row.values():
        if v is None or isinstance(v, (int, float, str, bool, bytes, np.ndarray, np.generic, RawTypedTensor)):
            continue
        if _is_pil_image(v) or _is_torch_tensor(v) or _is_litdata_media(v):
            return True
    return False


def _arrow_batch_to_dict(rb: Any) -> dict[str, Any]:
    """Convert a ``pyarrow.RecordBatch`` or ``pyarrow.Table`` to a columnar dict preserving numeric/timestamp dtypes."""
    import pyarrow as pa
    import pyarrow.types as pat

    out: dict[str, Any] = {}
    for name in rb.column_names:
        col_arr = rb[name]
        t = col_arr.type
        if pat.is_timestamp(t):
            # Normalize any timestamp unit/tz cleanly into tz-naive us/ns np.datetime64 (or nullable int64/None).
            target_unit = "ns" if t.unit == "ns" else "us"
            if t.tz is not None:
                col_arr = col_arr.cast(pa.timestamp(target_unit, tz="UTC")).cast(pa.timestamp(target_unit))
            elif t.unit != target_unit:
                col_arr = col_arr.cast(pa.timestamp(target_unit))
            if col_arr.null_count == 0:
                out[name] = col_arr.to_numpy(zero_copy_only=False)
            elif target_unit == "ns":
                out[name] = [
                    None if v is None else np.datetime64(int(v), "ns") for v in col_arr.cast(pa.int64()).to_pylist()
                ]
            else:
                out[name] = [
                    None if v is None else np.datetime64(int(v), "us") for v in col_arr.cast(pa.int64()).to_pylist()
                ]
            continue
        if col_arr.null_count == 0 and (pat.is_integer(t) or pat.is_floating(t) or pat.is_boolean(t)):
            out[name] = col_arr.to_numpy(zero_copy_only=False)
        elif pat.is_integer(t) or pat.is_floating(t):
            # Preserve narrow nullable Arrow dtypes (int8..uint64, float16, float32) via typed NumPy scalars!
            scalar_cls = np.float16 if pat.is_float16(t) else np.dtype(t.to_pandas_dtype()).type
            out[name] = [None if v is None else scalar_cls(v) for v in col_arr.to_pylist()]
        else:
            out[name] = col_arr.to_pylist()
    return out


def _is_arrow_table_or_batch(data: Any) -> bool:
    mod = type(data).__module__
    cls = type(data).__name__
    return mod.startswith("pyarrow") and cls in ("Table", "RecordBatch", "RecordBatchReader")


def _is_pandas_dataframe(data: Any) -> bool:
    return type(data).__module__.startswith("pandas") and type(data).__name__ == "DataFrame"


def _is_polars_dataframe(data: Any) -> bool:
    return type(data).__module__.startswith("polars") and type(data).__name__ == "DataFrame"


def _is_columnar_dict(data: Mapping[Any, Any]) -> bool:
    """Return True if ``data`` looks like a columnar mapping (``{col: sequence_or_array}``), not a single record."""
    if not data:
        return False
    for k, v in data.items():
        if not isinstance(k, str):
            return False
        if isinstance(v, (np.ndarray,)) or _is_torch_tensor(v):
            continue
        if isinstance(v, (str, bytes, bytearray, memoryview, Mapping)):
            return False
        if _is_pil_image(v) or _is_litdata_media(v):
            return False
        if isinstance(v, Iterable) and hasattr(v, "__len__"):
            continue
        return False
    return True


def _is_indexable_dataset(data: Any) -> bool:
    """Detect PyTorch ``Dataset`` or indexable sequence objects that may not define ``__iter__``."""
    return (
        hasattr(data, "__len__")
        and hasattr(data, "__getitem__")
        and not isinstance(data, (list, tuple, str, bytes, bytearray, Mapping, np.ndarray))
    )


def _iter_raw_items(data: Any) -> Iterator[Any]:
    if _is_indexable_dataset(data) and not isinstance(data, Iterable):
        for i in range(len(data)):
            yield data[i]
    else:
        yield from data


def _apply_fn_stream(
    items: Iterable[Any],
    fn: Callable[[Any], Any],
    num_workers: int | None,
) -> Iterator[Any]:
    workers = 1 if num_workers is None else max(1, int(num_workers))
    if workers <= 1:
        for item in items:
            res = fn(item)
            if res is not None:
                yield res
        return

    max_inflight = workers * 4
    pool = ThreadPoolExecutor(max_workers=workers)
    inflight: deque[Any] = deque()
    try:
        for item in items:
            inflight.append(pool.submit(fn, item))
            if len(inflight) >= max_inflight:
                res = inflight.popleft().result()
                if res is not None:
                    yield res
        while inflight:
            res = inflight.popleft().result()
            if res is not None:
                yield res
    finally:
        for fut in inflight:
            fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def _merge_ingest_codec(col_name: str, existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    if existing == incoming:
        return existing
    if existing.get("kind") == "media" and incoming.get("kind") == "media":
        from litdata.ldv2.pytree_codec import _merge_media_codecs

        widened = _merge_media_codecs(existing, incoming)
        if widened is not None:
            return widened
        raise SchemaEvolutionError(
            f"Incompatible media formats in column {col_name!r}: "
            f"{existing.get('format')!r} vs {incoming.get('format')!r}"
        )
    if existing.get("kind") == "torch" and incoming.get("kind") == "torch":
        e_dt = str(existing.get("dtype", "")).lower()
        i_dt = str(incoming.get("dtype", "")).lower()
        e_tid = TYPE_NAME_TO_ID.get(e_dt)
        i_tid = TYPE_NAME_TO_ID.get(i_dt)
        if e_tid is not None and i_tid is not None:
            if i_tid in SAFE_WIDENINGS.get(e_tid, set()):
                return incoming
            if e_tid in SAFE_WIDENINGS.get(i_tid, set()):
                return existing
        raise SchemaEvolutionError(
            f"Incompatible torch.Tensor dtypes in column {col_name!r}: "
            f"{existing.get('dtype')!r} vs {incoming.get('dtype')!r}"
        )
    raise SchemaEvolutionError(f"Incompatible codecs in column {col_name!r}: {existing!r} vs {incoming!r}")


class _IngestState:
    """Tracks auto-discovered PyTree/media codecs while streaming records into ``DatasetRepo``."""

    def __init__(self, initial_pytree_json: str = "{}") -> None:
        self._base: dict[str, Any] = {}
        if initial_pytree_json and initial_pytree_json != "{}":
            parsed = json.loads(initial_pytree_json)
            if isinstance(parsed, dict):
                self._base = parsed
        self.kind: str = str(self._base.get("kind", "dict"))
        self.col_codecs: dict[str, dict[str, Any]] = dict(self._base.get("col_codecs") or {})
        self.tuple_arity: int | None = None

    def record_codec(self, col_name: str, codec: dict[str, Any]) -> None:
        existing = self.col_codecs.get(col_name)
        if existing is None:
            self.col_codecs[col_name] = codec
        elif existing != codec:
            self.col_codecs[col_name] = _merge_ingest_codec(col_name, existing, codec)

    def build_pytree_spec_json(self, base_spec_json: str = "{}") -> str:
        base_doc = dict(self._base)
        if base_spec_json and base_spec_json != "{}":
            parsed = json.loads(base_spec_json)
            if isinstance(parsed, dict):
                base_codecs = dict(parsed.get("col_codecs") or {})
                merged_b = dict(parsed)
                merged_b.update(base_doc)
                if base_codecs or merged_b.get("col_codecs"):
                    combined = dict(base_codecs)
                    for cname, codec in (merged_b.get("col_codecs") or {}).items():
                        combined[cname] = (
                            _merge_ingest_codec(cname, combined[cname], codec) if cname in combined else codec
                        )
                    merged_b["col_codecs"] = combined
                base_doc = merged_b
        if not base_doc and not self.col_codecs and self.tuple_arity is None:
            return "{}"
        doc = dict(base_doc)
        doc.setdefault("v", 1)
        if self.tuple_arity is not None:
            from litdata.utilities._pytree import tree_flatten, treespec_dumps

            _, tspec = tree_flatten(tuple(range(self.tuple_arity)))
            doc["kind"] = "pytree"
            doc["tree_spec"] = treespec_dumps(tspec)
            doc["leaf_cols"] = [f"col_{i}" for i in range(self.tuple_arity)]
        else:
            doc.setdefault("kind", self.kind)
        if self.col_codecs:
            merged = dict(doc.get("col_codecs") or {})
            for cname, codec in self.col_codecs.items():
                merged[cname] = _merge_ingest_codec(cname, merged[cname], codec) if cname in merged else codec
            doc["col_codecs"] = merged
        return json.dumps(doc, separators=(",", ":"), sort_keys=True)


def normalize_ingest_source(
    data: Any,
    *,
    fn: Callable[[Any], Any] | None = None,
    num_workers: int | None = None,
    columnar_batches: bool = False,
    column_types: dict[str, Any] | None = None,
    pytree_spec_json: str = "{}",
) -> tuple[Iterable[dict[str, Any]], bool, _IngestState]:
    """Normalize any ML data source into an iterable of row dicts or columnar batches + auto-codec state.

    Supports:
    - Row iterables / generators of dicts or tuples (e.g. ``[(PIL.Image, label), ...]``)
    - Columnar dicts (``{"id": [1, 2], "score": [0.5, 0.9]}``)
    - ``pyarrow.Table``, ``pyarrow.RecordBatch``, ``pyarrow.RecordBatchReader``
    - ``pandas.DataFrame``, ``polars.DataFrame``
    - HuggingFace ``datasets.Dataset`` & PyTorch ``Dataset``
    - Auto-encoding of ``PIL.Image.Image`` (tagged as JPEG/PNG media codec so ``FusedJPEGDecoder`` runs by default),
      ``torch.Tensor`` (including ``bfloat16`` / ``float8_*``), and ``litdata.types`` media wrappers.
    """
    init_pt = pytree_spec_json
    if column_types:
        from litdata.ldv2.pytree_codec import make_column_types_pytree_spec, merge_pytree_specs

        ct_spec = make_column_types_pytree_spec(column_types)
        init_pt = merge_pytree_specs(init_pt, ct_spec) if (init_pt and init_pt != "{}") else ct_spec
    state = _IngestState(init_pt)

    # 1. Explicit columnar batches iterator (legacy fast path)
    if columnar_batches:
        return data, True, state

    # 2. Arrow Table / RecordBatch / RecordBatchReader (when no row-wise fn transform)
    if fn is None and _is_arrow_table_or_batch(data):
        cls_name = type(data).__name__
        if cls_name == "Table":

            def _iter_arrow_table() -> Iterator[dict[str, Any]]:
                for rb in data.to_batches():
                    if rb.num_rows > 0:
                        yield _arrow_batch_to_dict(rb)

            return _iter_arrow_table(), True, state
        if cls_name == "RecordBatch":
            return ([_arrow_batch_to_dict(data)] if data.num_rows > 0 else []), True, state

        def _iter_arrow_reader() -> Iterator[dict[str, Any]]:
            for rb in data:
                if rb.num_rows > 0:
                    yield _arrow_batch_to_dict(rb)

        return _iter_arrow_reader(), True, state

    # 3. Pandas DataFrame
    if fn is None and _is_pandas_dataframe(data):
        if len(data) == 0:
            return [], True, state

        def _iter_pandas() -> Iterator[dict[str, Any]]:
            import pandas as pd

            col_dict: dict[str, Any] = {}
            for cname in data.columns:
                ser = data[cname]
                name_s = str(cname)
                dt = ser.dtype
                if isinstance(dt, np.dtype) and dt.kind in ("i", "u", "f", "b", "c"):
                    # Standard NumPy float/complex columns preserve IEEE-754 NaN faithfully (never rewrite NaN to None).
                    col_dict[name_s] = ser.to_numpy(copy=False)
                elif isinstance(dt, pd.DatetimeTZDtype):
                    utc_arr = ser.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(copy=False)
                    unit, _ = np.datetime_data(utc_arr.dtype)
                    target_arr = utc_arr if unit in ("us", "ns") else utc_arr.astype("datetime64[us]")
                    if not bool(np.isnat(target_arr).any()):
                        col_dict[name_s] = target_arr
                    else:
                        col_dict[name_s] = [None if np.isnat(v) else v for v in target_arr]
                elif isinstance(dt, np.dtype) and dt.kind == "M":
                    arr = ser.to_numpy(copy=False)
                    unit, _ = np.datetime_data(arr.dtype)
                    target_arr = arr if unit in ("us", "ns") else arr.astype("datetime64[us]")
                    if not bool(np.isnat(target_arr).any()):
                        col_dict[name_s] = target_arr
                    else:
                        col_dict[name_s] = [None if np.isnat(v) else v for v in target_arr]
                elif getattr(dt, "_is_numeric", False) or getattr(dt, "_is_boolean", False):
                    # Pandas nullable extension dtypes (Int64, Float32, boolean, etc.): map pd.NA -> None.
                    np_base = getattr(dt, "numpy_dtype", None)
                    scalar_cls = np.dtype(np_base).type if np_base is not None else None
                    raw_vals = [
                        None if pd.isna(v) else (scalar_cls(v) if scalar_cls is not None else v) for v in ser.tolist()
                    ]
                    col_dict[name_s] = raw_vals
                else:
                    vals = [
                        None
                        if (v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and np.isnan(v)))
                        else v
                        for v in ser.tolist()
                    ]
                    col_dict[name_s] = _normalize_col_seq(name_s, vals, state)
            yield col_dict

        return _iter_pandas(), True, state

    # 4. Polars DataFrame
    if fn is None and _is_polars_dataframe(data):
        if len(data) == 0:
            return [], True, state

        def _iter_polars() -> Iterator[dict[str, Any]]:
            try:
                arrow_tbl = data.to_arrow()
            except Exception:
                arrow_tbl = None
            if arrow_tbl is not None:
                for rb in arrow_tbl.to_batches():
                    if rb.num_rows > 0:
                        yield _arrow_batch_to_dict(rb)
                return
            col_dict: dict[str, Any] = {}
            for cname in data.columns:
                ser = data[cname]
                if ser.null_count() == 0 and ser.dtype.is_numeric():
                    col_dict[cname] = ser.to_numpy()
                else:
                    col_dict[cname] = _normalize_col_seq(cname, ser.to_list(), state)
            yield col_dict

        return _iter_polars(), True, state

    # 5. Single columnar dict: {"id": [1, 2, 3], "img": [pil0, pil1, pil2]}
    if fn is None and isinstance(data, Mapping):
        if not data:
            return [], True, state
        if _is_columnar_dict(data):

            def _iter_col_dict() -> Iterator[dict[str, Any]]:
                norm_dict: dict[str, Any] = {}
                for k, v in data.items():
                    ks = str(k)
                    if isinstance(v, (str, bytes, bytearray, memoryview)):
                        raise TypeError(
                            f"Columnar dict value for {ks!r} must be a sequence or array, "
                            f"got scalar {type(v).__name__!r}"
                        )
                    if _is_torch_tensor(v):
                        if v.ndim == 0:
                            raise ValueError(f"Columnar tensor for {ks!r} must be at least 1-D (got 0-D scalar)")
                        arr_or_raw, codec = _encode_torch_tensor(v)
                        state.record_codec(ks, codec)
                        if isinstance(arr_or_raw, RawTypedTensor):
                            # Split leading batch dim into per-row RawTypedTensor cells
                            n_rows = int(v.shape[0])
                            row_shape = tuple(int(d) for d in v.shape[1:])
                            elem_b = len(arr_or_raw.raw_bytes) // max(1, n_rows)
                            norm_dict[ks] = [
                                RawTypedTensor(
                                    elem_dtype_id=arr_or_raw.elem_dtype_id,
                                    shape=row_shape,
                                    raw_bytes=arr_or_raw.raw_bytes[i * elem_b : (i + 1) * elem_b],
                                )
                                for i in range(n_rows)
                            ]
                        else:
                            norm_dict[ks] = arr_or_raw
                    elif isinstance(v, np.ndarray):
                        if v.ndim == 0:
                            raise ValueError(f"Columnar array for {ks!r} must be at least 1-D (got 0-D scalar)")
                        norm_dict[ks] = v
                    elif isinstance(v, Iterable):
                        norm_dict[ks] = _normalize_col_seq(ks, list(v), state)
                    else:
                        raise TypeError(
                            f"Columnar dict value for {ks!r} must be a sequence or array, got {type(v).__name__!r}"
                        )
                yield norm_dict

            return _iter_col_dict(), True, state

        # Non-columnar mapping (e.g. a single record dict such as {"m": {"img": pil}} or {"id": 1, "x": "a"}):
        # ingest as a single row instead of iterating nested dict keys as column values.
        data = [dict(data)]

    # 6. General row iterable / generator / Dataset (+ optional fn & num_workers)
    raw_stream = _iter_raw_items(data)
    mapped_stream = _apply_fn_stream(raw_stream, fn, num_workers) if fn is not None else raw_stream

    def _iter_normalized_rows() -> Iterator[dict[str, Any]]:
        seen_kind: str | None = None
        for item in mapped_stream:
            if isinstance(item, Mapping):
                if seen_kind == "tuple":
                    raise TypeError("Cannot mix dict and tuple records in the same dataset")
                seen_kind = "dict"
                if not _needs_row_normalization(item):
                    yield item if isinstance(item, dict) else dict(item)
                else:
                    out_row: dict[str, Any] = {}
                    for k, v in item.items():
                        ks = str(k)
                        nv, codec = _normalize_single_val(v)
                        if codec is not None:
                            state.record_codec(ks, codec)
                        out_row[ks] = nv
                    yield out_row
            elif isinstance(item, tuple):
                if seen_kind == "dict":
                    raise TypeError("Cannot mix dict and tuple records in the same dataset")
                seen_kind = "tuple"
                if state.tuple_arity is None:
                    state.tuple_arity = len(item)
                elif len(item) != state.tuple_arity:
                    raise ValueError(f"Inconsistent tuple length {len(item)} != {state.tuple_arity}")
                out_row = {}
                for idx, v in enumerate(item):
                    ks = f"col_{idx}"
                    nv, codec = _normalize_single_val(v)
                    if codec is not None:
                        state.record_codec(ks, codec)
                    out_row[ks] = nv
                yield out_row
            else:
                raise TypeError(f"Expected each dataset record to be a dict or tuple, got {type(item).__name__}")

    return _iter_normalized_rows(), False, state


def _normalize_col_seq(col_name: str, vals: Sequence[Any], state: _IngestState) -> Any:
    needs = False
    for v in vals:
        if v is None or isinstance(v, (int, float, str, bool, bytes, np.ndarray, np.generic, RawTypedTensor)):
            continue
        if _is_pil_image(v) or _is_torch_tensor(v) or _is_litdata_media(v):
            needs = True
            break
    if not needs:
        return vals
    out: list[Any] = []
    for v in vals:
        nv, codec = _normalize_single_val(v)
        if codec is not None:
            state.record_codec(col_name, codec)
        out.append(nv)
    return out
