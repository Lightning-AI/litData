# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""LDV2 wire constants, ref/slug validation, column expression AST, and Python<->Rust codecs."""

from __future__ import annotations

import base64
import contextvars
import functools
import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def extract_v2_dek_map(encryption: Any) -> tuple[dict[int, bytes] | None, int | None]:
    """Derive a deterministic 32-byte AES-256-GCM DEK from a v1 ``Encryption`` object if supplied."""
    if encryption is None:
        return None, None
    key_material = getattr(encryption, "password", None) or getattr(encryption, "key", None)
    if key_material is None:
        raise ValueError(
            "format='v2' encryption requires an Encryption object with a symmetric password/key "
            "(or pass dek_map directly to DatasetRepo)."
        )
    raw = key_material.encode("utf-8") if isinstance(key_material, str) else bytes(key_material)
    dek = raw if len(raw) == 32 else hashlib.sha256(raw).digest()
    return {1: dek}, 1


# Wire logical_type_id constants (exact 1:1 match with format.rs)
TYPE_BOOL = 1
TYPE_I8 = 2
TYPE_I16 = 3
TYPE_I32 = 4
TYPE_I64 = 5
TYPE_U8 = 6
TYPE_U16 = 7
TYPE_U32 = 8
TYPE_U64 = 9
TYPE_F16 = 10
TYPE_BF16 = 11
TYPE_F32 = 12
TYPE_F64 = 13
TYPE_FP8_E4M3FN = 14
TYPE_FP8_E5M2 = 15
TYPE_TIMESTAMP_US = 16
TYPE_TIMESTAMP_NS = 17
TYPE_UTF8 = 18
TYPE_BINARY = 19
TYPE_FIXED_TENSOR = 20
TYPE_VAR_TENSOR = 21
TYPE_LIST = 22
TYPE_BLOB_REF = 23
TYPE_VIDEO_SEGMENT = 24
TYPE_TEMPORAL_ARRAY = 25
TYPE_ARROW_PASSTHROUGH = 26
# Extended AI / scientific numeric dtypes
TYPE_FP8_E4M3FNUZ = 27
TYPE_FP8_E5M2FNUZ = 28
TYPE_FP8_E8M0 = 29
TYPE_FP4_E2M1 = 30
TYPE_INT4 = 31
TYPE_UINT4 = 32
TYPE_COMPLEX64 = 33
TYPE_COMPLEX128 = 34

# Wire codec_id constants
CODEC_NONE = 0
CODEC_BITPACK = 1
CODEC_LZ4 = 2
CODEC_ZSTD = 3
CODEC_ADAPTIVE = 255

# Column flags in LDSM LOGICAL_SCHEMA
COL_SCHEMA_FLAG_NULLABLE = 1 << 0
COL_SCHEMA_FLAG_TOMBSTONED = 1 << 1
COL_SCHEMA_FLAG_HAS_DEFAULT = 1 << 2
COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL = 1 << 3
COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST = 1 << 4

# ColumnResolution.flags bitmask constants
COL_RES_FLAG_FALLBACK_TO_BASE = 1 << 0

# FileHeader.flags bitmask constant for sparse row-patch `.col.ld2` overlays
FLAG_SPARSE_PATCH = 1 << 3

# LDSV weights_codec constants
LDSV_WEIGHTS_F32 = 0
LDSV_WEIGHTS_F16 = 1
LDSV_WEIGHTS_UNIFORM_F32 = 2
LDSV_WEIGHTS_ZSTD_F32 = 3

# Allowed zero-rewrite widening transitions (source_type -> allowed target_types).
# FP8 formats require dedicated OCP exponent/mantissa LUT decoding (not raw uint8 -> float cast).
SAFE_WIDENINGS: dict[int, set[int]] = {
    TYPE_I8: {TYPE_I16, TYPE_I32, TYPE_I64, TYPE_F32, TYPE_F64},
    TYPE_I16: {TYPE_I32, TYPE_I64, TYPE_F32, TYPE_F64},
    TYPE_I32: {TYPE_I64, TYPE_F64},
    TYPE_U8: {TYPE_U16, TYPE_U32, TYPE_U64, TYPE_I16, TYPE_I32, TYPE_I64, TYPE_F32, TYPE_F64},
    TYPE_U16: {TYPE_U32, TYPE_U64, TYPE_I32, TYPE_I64, TYPE_F32, TYPE_F64},
    TYPE_U32: {TYPE_U64, TYPE_I64, TYPE_F64},
    TYPE_F16: {TYPE_F32, TYPE_F64},
    TYPE_BF16: {TYPE_F32, TYPE_F64},
    TYPE_F32: {TYPE_F64},
}

TYPE_NAME_TO_ID: dict[str, int] = {
    "bool": TYPE_BOOL,
    "int8": TYPE_I8,
    "i8": TYPE_I8,
    "uint8": TYPE_U8,
    "u8": TYPE_U8,
    "int16": TYPE_I16,
    "i16": TYPE_I16,
    "uint16": TYPE_U16,
    "u16": TYPE_U16,
    "int32": TYPE_I32,
    "i32": TYPE_I32,
    "uint32": TYPE_U32,
    "u32": TYPE_U32,
    "int64": TYPE_I64,
    "i64": TYPE_I64,
    "uint64": TYPE_U64,
    "u64": TYPE_U64,
    "float16": TYPE_F16,
    "f16": TYPE_F16,
    "bfloat16": TYPE_BF16,
    "bf16": TYPE_BF16,
    "float32": TYPE_F32,
    "f32": TYPE_F32,
    "float64": TYPE_F64,
    "f64": TYPE_F64,
    "fp8_e4m3fn": TYPE_FP8_E4M3FN,
    "fp8_e5m2": TYPE_FP8_E5M2,
    "fp8_e4m3fnuz": TYPE_FP8_E4M3FNUZ,
    "fp8_e5m2fnuz": TYPE_FP8_E5M2FNUZ,
    "fp8_e8m0": TYPE_FP8_E8M0,
    "fp4_e2m1": TYPE_FP4_E2M1,
    "int4": TYPE_INT4,
    "uint4": TYPE_UINT4,
    "complex64": TYPE_COMPLEX64,
    "complex128": TYPE_COMPLEX128,
    "timestamp_us": TYPE_TIMESTAMP_US,
    "timestamp_ns": TYPE_TIMESTAMP_NS,
    "utf8": TYPE_UTF8,
    "str": TYPE_UTF8,
    "binary": TYPE_BINARY,
    "bytes": TYPE_BINARY,
}

NP_DTYPE_TO_TYPE_ID: dict[np.dtype, int] = {
    np.dtype("bool"): TYPE_BOOL,
    np.dtype("int8"): TYPE_I8,
    np.dtype("uint8"): TYPE_U8,
    np.dtype("int16"): TYPE_I16,
    np.dtype("uint16"): TYPE_U16,
    np.dtype("int32"): TYPE_I32,
    np.dtype("uint32"): TYPE_U32,
    np.dtype("int64"): TYPE_I64,
    np.dtype("uint64"): TYPE_U64,
    np.dtype("float16"): TYPE_F16,
    np.dtype("float32"): TYPE_F32,
    np.dtype("float64"): TYPE_F64,
    np.dtype("complex64"): TYPE_COMPLEX64,
    np.dtype("complex128"): TYPE_COMPLEX128,
}

TYPE_ID_TO_NP_DTYPE: dict[int, np.dtype] = {
    TYPE_BOOL: np.dtype("bool"),
    TYPE_I8: np.dtype("<i1"),
    TYPE_U8: np.dtype("<u1"),
    TYPE_I16: np.dtype("<i2"),
    TYPE_U16: np.dtype("<u2"),
    TYPE_I32: np.dtype("<i4"),
    TYPE_U32: np.dtype("<u4"),
    TYPE_I64: np.dtype("<i8"),
    TYPE_U64: np.dtype("<u8"),
    TYPE_F16: np.dtype("<f2"),
    TYPE_F32: np.dtype("<f4"),
    TYPE_F64: np.dtype("<f8"),
    TYPE_COMPLEX64: np.dtype("<c8"),
    TYPE_COMPLEX128: np.dtype("<c16"),
    TYPE_TIMESTAMP_US: np.dtype("<i8"),
    TYPE_TIMESTAMP_NS: np.dtype("<i8"),
}

TYPE_ID_TO_TORCH_DTYPE: dict[int, str] = {
    TYPE_BOOL: "bool",
    TYPE_I8: "int8",
    TYPE_I16: "int16",
    TYPE_I32: "int32",
    TYPE_I64: "int64",
    TYPE_U8: "uint8",
    TYPE_U16: "uint16",
    TYPE_U32: "uint32",
    TYPE_U64: "uint64",
    TYPE_F16: "float16",
    TYPE_BF16: "bfloat16",
    TYPE_F32: "float32",
    TYPE_F64: "float64",
    TYPE_FP8_E4M3FN: "float8_e4m3fn",
    TYPE_FP8_E5M2: "float8_e5m2",
    TYPE_FP8_E4M3FNUZ: "float8_e4m3fnuz",
    TYPE_FP8_E5M2FNUZ: "float8_e5m2fnuz",
    TYPE_COMPLEX64: "complex64",
    TYPE_COMPLEX128: "complex128",
}

# Canonical physical byte width per fixed-width primitive logical_type_id.
PRIM_BYTE_WIDTH: dict[int, int] = {
    TYPE_BOOL: 1,
    TYPE_I8: 1,
    TYPE_I16: 2,
    TYPE_I32: 4,
    TYPE_I64: 8,
    TYPE_U8: 1,
    TYPE_U16: 2,
    TYPE_U32: 4,
    TYPE_U64: 8,
    TYPE_F16: 2,
    TYPE_BF16: 2,
    TYPE_F32: 4,
    TYPE_F64: 8,
    TYPE_FP8_E4M3FN: 1,
    TYPE_FP8_E5M2: 1,
    TYPE_TIMESTAMP_US: 8,
    TYPE_TIMESTAMP_NS: 8,
    TYPE_FP8_E4M3FNUZ: 1,
    TYPE_FP8_E5M2FNUZ: 1,
    TYPE_FP8_E8M0: 1,
    TYPE_COMPLEX64: 8,
    TYPE_COMPLEX128: 16,
}

_SUB_BYTE_4BIT_TYPES = frozenset({TYPE_FP4_E2M1, TYPE_INT4, TYPE_UINT4})
_FP8_RAW_BYTE_TYPES = frozenset({TYPE_FP8_E4M3FN, TYPE_FP8_E5M2, TYPE_FP8_E4M3FNUZ, TYPE_FP8_E5M2FNUZ, TYPE_FP8_E8M0})

# All Contract 1 primitive logical_type_ids supported for zero-copy DLPack export
# (matches `ldv2::dlpack::ldv2_dtype_to_dlpack` in Rust).
DLPACK_SUPPORTED_TYPE_IDS: frozenset[int] = frozenset(PRIM_BYTE_WIDTH.keys())


@dataclass(frozen=True)
class RawTypedTensor:
    """Native non-NumPy tensor cell (e.g. ``torch.bfloat16`` / ``torch.float8_*``) preserving exact LDV2 dtype ID."""

    elem_dtype_id: int
    shape: tuple[int, ...]
    raw_bytes: bytes


_REF_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
SNAPSHOT_ID_RE = re.compile(r"\Av[0-9]{8,}-[0-9a-f]{32}\Z")
_SNAPSHOT_ID_RE = SNAPSHOT_ID_RE


def validate_ref_name(name: str, kind: str = "ref") -> str:
    """Enforces LDV2 ref/slug naming rules (no /, .., ~, ^, .lock, HEAD, or snapshot-ID pattern)."""
    if not isinstance(name, str) or not _REF_NAME_RE.match(name):
        raise ValueError(f"Invalid {kind} name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$")
    if ".." in name or name.endswith(".lock") or name == "HEAD" or _SNAPSHOT_ID_RE.match(name):
        raise ValueError(f"Reserved or unsafe {kind} name: {name!r}")
    return name


def parse_ref_expr(ref: str) -> tuple[str | None, str, int]:
    """Parses `ref` into `(qualifier, base_name, ancestry_steps)`.

    Supports:
    - `branch:<name>[~N]`
    - `tag:<name>[~N]`
    - `snapshot:<id>[~N]`
    - `<name>[~N]` (unqualified)
    """
    if not isinstance(ref, str) or not ref:
        raise ValueError(f"Empty ref expression: {ref!r}")
    steps = 0
    base = ref
    if "~" in ref:
        left, right = ref.rsplit("~", 1)
        if not right.isdigit():
            raise ValueError(f"Invalid ancestry expression in ref {ref!r}: expected ~<non-negative int>")
        steps = int(right)
        base = left
    qualifier: str | None = None
    for q in ("branch", "tag", "snapshot"):
        prefix = f"{q}:"
        if base.startswith(prefix):
            qualifier = q
            base = base[len(prefix) :]
            break
    if not base:
        raise ValueError(f"Invalid ref expression: {ref!r}")
    return qualifier, base, steps


# =============================================================================
# Column Predicate & Weight Expressions (`ld.col("aesthetic_score") > 6.5`)
# =============================================================================


class ColumnExpr:
    """Composable expression AST supporting ZoneMap pruning and vectorized NumPy evaluation."""

    def __and__(self, other: ColumnExpr) -> ColumnExpr:
        return BinaryExpr("&", self, other)

    def __or__(self, other: ColumnExpr) -> ColumnExpr:
        return BinaryExpr("|", self, other)

    def __invert__(self) -> ColumnExpr:
        return UnaryExpr("~", self)

    def __eq__(self, other: Any) -> ColumnExpr:  # type: ignore[override]
        return BinaryExpr("==", self, _wrap_expr(other))

    def __ne__(self, other: Any) -> ColumnExpr:  # type: ignore[override]
        return BinaryExpr("!=", self, _wrap_expr(other))

    def __lt__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("<", self, _wrap_expr(other))

    def __le__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("<=", self, _wrap_expr(other))

    def __gt__(self, other: Any) -> ColumnExpr:
        return BinaryExpr(">", self, _wrap_expr(other))

    def __ge__(self, other: Any) -> ColumnExpr:
        return BinaryExpr(">=", self, _wrap_expr(other))

    def __add__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("+", self, _wrap_expr(other))

    def __radd__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("+", _wrap_expr(other), self)

    def __sub__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("-", self, _wrap_expr(other))

    def __rsub__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("-", _wrap_expr(other), self)

    def __mul__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("*", self, _wrap_expr(other))

    def __rmul__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("*", _wrap_expr(other), self)

    def __truediv__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("/", self, _wrap_expr(other))

    def __rtruediv__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("/", _wrap_expr(other), self)

    def __mod__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("%", self, _wrap_expr(other))

    def __rmod__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("%", _wrap_expr(other), self)

    def __neg__(self) -> ColumnExpr:
        return UnaryExpr("-", self)

    def __bool__(self) -> bool:
        raise TypeError(
            "Cannot evaluate ColumnExpr in a boolean context; use '&', '|', '~' instead of "
            "'and', 'or', 'not', or col('x').between(lo, hi) for range comparisons."
        )

    def __repr__(self) -> str:
        return self.describe()

    def isin(self, values: Sequence[Any] | set[Any] | frozenset[Any]) -> ColumnExpr:
        return IsInExpr(self, tuple(values))

    def is_in(self, values: Sequence[Any] | set[Any] | frozenset[Any]) -> ColumnExpr:
        """Alias for ``isin(...)`` (Polars-style naming)."""
        return IsInExpr(self, tuple(values))

    def between(self, low: Any, high: Any, *, inclusive: str = "both") -> ColumnExpr:
        """Range predicate ``low <= col <= high`` (compiles to ZoneMap-pruned native Rust)."""
        if inclusive == "both":
            return (self >= low) & (self <= high)
        if inclusive == "left":
            return (self >= low) & (self < high)
        if inclusive == "right":
            return (self > low) & (self <= high)
        if inclusive == "neither":
            return (self > low) & (self < high)
        raise ValueError(f"inclusive must be 'both', 'left', 'right', or 'neither'; got {inclusive!r}")

    def abs(self) -> ColumnExpr:
        """Element-wise absolute value."""
        return FuncExpr("abs", self)

    def clip(self, low: Any = None, high: Any = None) -> ColumnExpr:
        """Clamp numeric values into ``[low, high]``."""
        if low is None and high is None:
            raise ValueError("clip() requires at least one of `low` or `high`")
        return FuncExpr("clip", self, (low, high))

    def fill_null(self, value: Any) -> ColumnExpr:
        """Replace ``None`` / null entries with ``value``."""
        return FuncExpr("fill_null", self, (value,))

    def fillna(self, value: Any) -> ColumnExpr:
        """Alias for ``fill_null(value)``."""
        return self.fill_null(value)

    def is_null(self) -> ColumnExpr:
        return NullCheckExpr(self, check_null=True)

    def is_not_null(self) -> ColumnExpr:
        return NullCheckExpr(self, check_null=False)

    def referenced_columns(self) -> set[str]:
        raise NotImplementedError

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    def zone_map_can_prune(
        self,
        zone_maps_by_col_name: dict[str, dict[str, Any]],
        rust_prune_fn: Any,
        negated: bool = False,
    ) -> bool:
        """Conservative ZoneMap pruning check (returns True ONLY if chunk is guaranteed 0 matches)."""
        return False

    @property
    def str(self) -> _StrAccessor:
        """String accessor (``contains``, ``startswith``, ``endswith``, ``len``, ``lower``, ``upper``, ``strip``)."""
        return _StrAccessor(self)


@dataclass(frozen=True, eq=False, repr=False)
class ColRef(ColumnExpr):
    name: str

    def referenced_columns(self) -> set[str]:
        return {self.name}

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        vals = batch[self.name]
        if isinstance(vals, np.ndarray):
            return vals
        try:
            return np.asarray(vals)
        except ValueError:
            seq = list(vals)
            arr = np.empty(len(seq), dtype=object)
            arr[:] = seq
            return arr

    def describe(self) -> str:
        return f"col({self.name!r})"


@dataclass(frozen=True, eq=False, repr=False)
class LiteralExpr(ColumnExpr):
    value: Any

    def referenced_columns(self) -> set[str]:
        return set()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        try:
            return np.asarray(self.value)
        except ValueError:
            arr = np.empty((), dtype=object)
            arr[()] = self.value
            return arr

    def describe(self) -> str:
        return repr(self.value)


_EVAL_COL_TYPES: contextvars.ContextVar[Mapping[str, int] | None] = contextvars.ContextVar(
    "_ldv2_eval_col_types", default=None
)


def eval_column_expr(
    expr: ColumnExpr,
    batch: dict[str, Any],
    active_cols: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Evaluate ``expr`` on ``batch`` with optional column logical-type context (e.g. BF16/F16/F32)."""
    if not active_cols:
        return expr.evaluate(batch)
    col_types: dict[str, int] = {}
    for cname, meta in active_cols.items():
        if isinstance(meta, Mapping) and "logical_type_id" in meta:
            col_types[cname] = int(meta["logical_type_id"])
        elif isinstance(meta, int):
            col_types[cname] = meta
    if not col_types:
        return expr.evaluate(batch)
    token = _EVAL_COL_TYPES.set(col_types)
    try:
        return expr.evaluate(batch)
    finally:
        _EVAL_COL_TYPES.reset(token)


def _f64_to_bf16_rne_f32(v: float) -> float | None:
    """Single-rounding IEEE-754 RNE quantization from f64 to bfloat16 (as exact f32 value).

    Returns ``None`` when finite ``v`` overflows bfloat16 to ±Inf so callers compare in f64
    without aliasing finite literals to ±Inf (matching Rust ``eval_cmp_scalar`` / ``f64_to_bf16_rne``).
    """
    if not math.isfinite(v):
        return v
    bits = struct.unpack("<Q", struct.pack("<d", v))[0]
    sign = (bits >> 48) & 0x8000
    exp64 = (bits >> 52) & 0x7FF
    mant64 = bits & 0x000F_FFFF_FFFF_FFFF
    if exp64 == 0:
        return -0.0 if sign else 0.0
    exp_bf = (exp64 - 1023) + 127
    if exp_bf >= 255:
        return None
    if exp_bf <= 0:
        shift = 46 - exp_bf
        if shift > 54:
            return -0.0 if sign else 0.0
        sig = (1 << 52) | mant64
        q = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        qbits = sign | (0x0080 if q >= 0x80 else q)
    else:
        top7 = mant64 >> 45
        rem = mant64 & ((1 << 45) - 1)
        half = 1 << 44
        if rem > half or (rem == half and (top7 & 1) == 1):
            top7 += 1
            if top7 >= 0x80:
                top7 = 0
                exp_bf += 1
                if exp_bf >= 255:
                    return None
        qbits = sign | (exp_bf << 7) | top7
    return float(struct.unpack("<f", struct.pack("<I", qbits << 16))[0])


@functools.lru_cache(maxsize=8)
def _fp8_lut(type_id: int) -> np.ndarray:
    """256-entry float32 LUT matching Rust OCP FP8 decoders bit-for-bit."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        if type_id == TYPE_FP8_E4M3FN:
            sign = -1.0 if (b & 0x80) else 1.0
            exp = (b >> 3) & 0x0F
            mant = b & 0x07
            if exp == 0x0F and mant == 0x07:
                lut[b] = np.float32(np.nan)
            elif exp == 0:
                lut[b] = np.float32(sign * mant * (2.0**-9))
            else:
                lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
        elif type_id == TYPE_FP8_E5M2:
            lut[b] = np.float32(np.frombuffer(struct.pack("<H", b << 8), dtype="<f2")[0])
        elif type_id == TYPE_FP8_E4M3FNUZ:
            if b == 0x80:
                lut[b] = np.float32(np.nan)
            elif b == 0x00:
                lut[b] = np.float32(0.0)
            else:
                sign = -1.0 if (b & 0x80) else 1.0
                exp = (b >> 3) & 0x0F
                mant = b & 0x07
                if exp == 0:
                    lut[b] = np.float32(sign * mant * (2.0**-10))
                else:
                    lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 8)))
        elif type_id == TYPE_FP8_E5M2FNUZ:
            if b == 0x80:
                lut[b] = np.float32(np.nan)
            elif b == 0x00:
                lut[b] = np.float32(0.0)
            else:
                sign = -1.0 if (b & 0x80) else 1.0
                exp = (b >> 2) & 0x1F
                mant = b & 0x03
                if exp == 0:
                    lut[b] = np.float32(sign * mant * (2.0**-17))
                else:
                    lut[b] = np.float32(sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 16)))
        elif type_id == TYPE_FP8_E8M0:
            if b == 0xFF:
                lut[b] = np.float32(np.nan)
            elif b == 0:
                lut[b] = np.frombuffer(struct.pack("<I", 1 << 22), dtype="<f4")[0]
            else:
                lut[b] = np.frombuffer(struct.pack("<I", b << 23), dtype="<f4")[0]
        else:
            raise ValueError(f"Unsupported FP8 type_id {type_id}")
    return lut


def _decode_fp8_array(type_id: int, raw_u8: np.ndarray) -> np.ndarray:
    return _fp8_lut(type_id)[raw_u8]


def _is_nan_val(v: Any) -> bool:
    if isinstance(v, (float, np.floating)):
        return math.isnan(float(v))
    if isinstance(v, (complex, np.complexfloating)):
        return math.isnan(float(v.real)) or math.isnan(float(v.imag))
    return False


def _exact_row_composite_eq(a: Any, b: Any) -> bool:
    """IEEE-754 aware equality for per-row arrays/lists (shape-safe, NaN != NaN)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            aa = a if isinstance(a, np.ndarray) else np.asarray(a)
            bb = b if isinstance(b, np.ndarray) else np.asarray(b)
        except Exception:
            return False
        if aa.shape != bb.shape:
            return False
        if aa.dtype != object and bb.dtype != object:
            return bool(np.array_equal(aa, bb))
        return all(_exact_row_composite_eq(x, y) for x, y in zip(aa.ravel(), bb.ravel()))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_exact_row_composite_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return False
    if a is None or b is None:
        return a is b
    if _is_nan_val(a) or _is_nan_val(b):
        return False
    return _exact_py_compare("==", a, b)


def _quantize_lit_for_narrow(lit: float, narrow_tid: int | None, arr_scalar: Any) -> float | None:
    """Quantize a Python ``float`` literal to f16/f32/bf16 when finite and in range; else return None."""
    if not math.isfinite(lit):
        return None
    if narrow_tid == TYPE_BF16:
        return _f64_to_bf16_rne_f32(lit)
    if narrow_tid == TYPE_F16 or isinstance(arr_scalar, np.float16):
        with np.errstate(over="ignore"):
            q = np.asarray(lit, dtype=np.float16)
        return float(q) if np.isfinite(q) else None
    if narrow_tid == TYPE_F32 or isinstance(arr_scalar, np.float32):
        with np.errstate(over="ignore"):
            q = np.asarray(lit, dtype=np.float32)
        return float(q) if np.isfinite(q) else None
    return None


def _exact_py_compare(
    op: str,
    x: Any,
    y: Any,
    *,
    left_is_lit: bool = False,
    right_is_lit: bool = False,
    left_narrow_tid: int | None = None,
    right_narrow_tid: int | None = None,
) -> bool:
    if isinstance(x, (np.ndarray, list, tuple)) or isinstance(y, (np.ndarray, list, tuple)):
        if op == "==":
            return _exact_row_composite_eq(x, y)
        if op == "!=":
            return not _exact_row_composite_eq(x, y)
        raise TypeError(f"Ordering comparison {op!r} is unsupported for array/list values")
    if isinstance(x, (complex, np.complexfloating)) or isinstance(y, (complex, np.complexfloating)):
        if op not in ("==", "!="):
            raise TypeError(f"Ordering comparison {op!r} is unsupported for complex values")
        if _is_nan_val(x) or _is_nan_val(y):
            return op == "!="
        cx = (
            complex(x.item() if isinstance(x, np.generic) else x)
            if isinstance(x, (int, float, complex, np.number))
            else x
        )
        cy = (
            complex(y.item() if isinstance(y, np.generic) else y)
            if isinstance(y, (int, float, complex, np.number))
            else y
        )
        if isinstance(cx, complex) and isinstance(cy, complex):
            # Preserve exact >2^53 int vs complex comparison on real part when imag == 0.
            if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
                eq = (cy.imag == 0.0) and (int(x) == cy.real)
            elif isinstance(y, (int, np.integer)) and not isinstance(y, (bool, np.bool_)):
                eq = (cx.imag == 0.0) and (cx.real == int(y))
            else:
                eq = cx == cy
            return eq if op == "==" else not eq
        return op == "!="
    if (
        right_is_lit
        and type(y) is float
        and (left_narrow_tid in (TYPE_F16, TYPE_BF16, TYPE_F32) or isinstance(x, (np.float16, np.float32)))
    ):
        qy = _quantize_lit_for_narrow(y, left_narrow_tid, x)
        x = float(x)
        if qy is not None:
            y = qy
    elif (
        left_is_lit
        and type(x) is float
        and (right_narrow_tid in (TYPE_F16, TYPE_BF16, TYPE_F32) or isinstance(y, (np.float16, np.float32)))
    ):
        qx = _quantize_lit_for_narrow(x, right_narrow_tid, y)
        y = float(y)
        if qx is not None:
            x = qx
    else:
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(y, np.generic):
            y = y.item()
    if op == "==":
        return bool(x == y)
    if op == "!=":
        return bool(x != y)
    if op == "<":
        return bool(x < y)
    if op == "<=":
        return bool(x <= y)
    if op == ">":
        return bool(x > y)
    return bool(x >= y)


def _null_safe_compare(
    op: str,
    lv: np.ndarray,
    rv: np.ndarray,
    *,
    left_is_lit: bool = False,
    right_is_lit: bool = False,
    left_narrow_tid: int | None = None,
    right_narrow_tid: int | None = None,
) -> np.ndarray:
    a, b = np.broadcast_arrays(lv, rv)
    out = np.zeros(a.shape, dtype=np.bool_)
    flat_a, flat_b, flat_out = a.ravel(), b.ravel(), out.ravel()
    for i in range(flat_a.size):
        x, y = flat_a[i], flat_b[i]
        if x is None or y is None:
            continue
        flat_out[i] = _exact_py_compare(
            op,
            x,
            y,
            left_is_lit=left_is_lit,
            right_is_lit=right_is_lit,
            left_narrow_tid=left_narrow_tid,
            right_narrow_tid=right_narrow_tid,
        )
    return out


def _null_safe_arith(op: str, lv: np.ndarray, rv: np.ndarray) -> np.ndarray:
    a, b = np.broadcast_arrays(lv, rv)
    out = np.empty(a.shape, dtype=object)
    flat_a, flat_b, flat_out = a.ravel(), b.ravel(), out.ravel()
    for i in range(flat_a.size):
        x, y = flat_a[i], flat_b[i]
        if x is None or y is None:
            flat_out[i] = None
        elif op == "+":
            flat_out[i] = x + y
        elif op == "-":
            flat_out[i] = x - y
        elif op == "*":
            flat_out[i] = x * y
        elif op == "/":
            flat_out[i] = x / y
        elif op == "%":
            flat_out[i] = x % y
    return out


@dataclass(frozen=True, eq=False, repr=False)
class UnaryExpr(ColumnExpr):
    op: str
    inner: ColumnExpr

    def referenced_columns(self) -> set[str]:
        return self.inner.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        val = self.inner.evaluate(batch)
        if self.op == "~":
            if val.dtype == object:
                return np.asarray([False if v is None else not bool(v) for v in val.ravel()], dtype=np.bool_).reshape(
                    val.shape
                )
            return np.logical_not(val)
        if self.op == "-":
            if val.dtype == object:
                return np.asarray([None if v is None else -v for v in val.ravel()], dtype=object).reshape(val.shape)
            return np.negative(val)
        raise ValueError(f"Unsupported unary op {self.op!r}")

    def describe(self) -> str:
        return f"({self.op}{self.inner.describe()})"

    def zone_map_can_prune(
        self,
        zone_maps_by_col_name: dict[str, dict[str, Any]],
        rust_prune_fn: Any,
        negated: bool = False,
    ) -> bool:
        if self.op == "~":
            return self.inner.zone_map_can_prune(zone_maps_by_col_name, rust_prune_fn, negated=not negated)
        return False


@dataclass(frozen=True, eq=False, repr=False)
class BinaryExpr(ColumnExpr):
    op: str
    left: ColumnExpr
    right: ColumnExpr

    def referenced_columns(self) -> set[str]:
        return self.left.referenced_columns() | self.right.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        lv = self.left.evaluate(batch)
        rv = self.right.evaluate(batch)
        has_obj = lv.dtype == object or rv.dtype == object
        if self.op == "&":
            if has_obj:
                lb = np.asarray([False if v is None else bool(v) for v in lv.ravel()], dtype=np.bool_).reshape(lv.shape)
                rb = np.asarray([False if v is None else bool(v) for v in rv.ravel()], dtype=np.bool_).reshape(rv.shape)
                return np.logical_and(lb, rb)
            return np.logical_and(lv, rv)
        if self.op == "|":
            if has_obj:
                lb = np.asarray([False if v is None else bool(v) for v in lv.ravel()], dtype=np.bool_).reshape(lv.shape)
                rb = np.asarray([False if v is None else bool(v) for v in rv.ravel()], dtype=np.bool_).reshape(rv.shape)
                return np.logical_or(lb, rb)
            return np.logical_or(lv, rv)
        if self.op in ("==", "!=", "<", "<=", ">", ">="):
            col_types = _EVAL_COL_TYPES.get()
            l_is_lit = isinstance(self.left, LiteralExpr)
            r_is_lit = isinstance(self.right, LiteralExpr)
            l_lit = self.left.value if l_is_lit else None
            r_lit = self.right.value if r_is_lit else None
            l_tid = col_types.get(self.left.name) if (col_types and isinstance(self.left, ColRef)) else None
            r_tid = col_types.get(self.right.name) if (col_types and isinstance(self.right, ColRef)) else None

            # Handle per-row composite literal (list/tuple/ndarray) against object or multi-D columns
            # without broadcasting the literal's inner dimensions across the row axis.
            if (
                r_is_lit
                and isinstance(r_lit, (list, tuple, np.ndarray))
                and (not isinstance(r_lit, np.ndarray) or r_lit.ndim >= 1)
            ):
                if self.op not in ("==", "!="):
                    raise TypeError(f"Ordering comparison {self.op!r} is unsupported for array/list literals")
                if lv.dtype == object and lv.ndim == 1:
                    out = np.zeros(lv.shape, dtype=np.bool_)
                    for i in range(len(lv)):
                        if lv[i] is None:
                            continue
                        eq = _exact_row_composite_eq(lv[i], r_lit)
                        out[i] = eq if self.op == "==" else not eq
                    return out
                if lv.ndim >= 1:
                    try:
                        lit_arr = r_lit if isinstance(r_lit, np.ndarray) else np.asarray(r_lit)
                    except ValueError:
                        return (
                            np.zeros((lv.shape[0],), dtype=np.bool_)
                            if self.op == "=="
                            else np.ones((lv.shape[0],), dtype=np.bool_)
                        )
                    row_shape = lv.shape[1:]
                    if lit_arr.shape != row_shape or lit_arr.dtype == object:
                        if lit_arr.shape != row_shape:
                            return (
                                np.zeros((lv.shape[0],), dtype=np.bool_)
                                if self.op == "=="
                                else np.ones((lv.shape[0],), dtype=np.bool_)
                            )
                        out = np.zeros((lv.shape[0],), dtype=np.bool_)
                        for i in range(lv.shape[0]):
                            eq = _exact_row_composite_eq(lv[i], r_lit)
                            out[i] = eq if self.op == "==" else not eq
                        return out
            if (
                l_is_lit
                and isinstance(l_lit, (list, tuple, np.ndarray))
                and (not isinstance(l_lit, np.ndarray) or l_lit.ndim >= 1)
            ):
                if self.op not in ("==", "!="):
                    raise TypeError(f"Ordering comparison {self.op!r} is unsupported for array/list literals")
                if rv.dtype == object and rv.ndim == 1:
                    out = np.zeros(rv.shape, dtype=np.bool_)
                    for i in range(len(rv)):
                        if rv[i] is None:
                            continue
                        eq = _exact_row_composite_eq(l_lit, rv[i])
                        out[i] = eq if self.op == "==" else not eq
                    return out
                if rv.ndim >= 1:
                    try:
                        lit_arr = l_lit if isinstance(l_lit, np.ndarray) else np.asarray(l_lit)
                    except ValueError:
                        return (
                            np.zeros((rv.shape[0],), dtype=np.bool_)
                            if self.op == "=="
                            else np.ones((rv.shape[0],), dtype=np.bool_)
                        )
                    row_shape = rv.shape[1:]
                    if lit_arr.shape != row_shape or lit_arr.dtype == object:
                        if lit_arr.shape != row_shape:
                            return (
                                np.zeros((rv.shape[0],), dtype=np.bool_)
                                if self.op == "=="
                                else np.ones((rv.shape[0],), dtype=np.bool_)
                            )
                        out = np.zeros((rv.shape[0],), dtype=np.bool_)
                        for i in range(rv.shape[0]):
                            eq = _exact_row_composite_eq(l_lit, rv[i])
                            out[i] = eq if self.op == "==" else not eq
                        return out

            if has_obj:
                res = _null_safe_compare(
                    self.op,
                    lv,
                    rv,
                    left_is_lit=l_is_lit,
                    right_is_lit=r_is_lit,
                    left_narrow_tid=l_tid,
                    right_narrow_tid=r_tid,
                )
                if res.ndim > 1:
                    axes = tuple(range(1, res.ndim))
                    if self.op == "==":
                        return np.asarray(res.all(axis=axes), dtype=np.bool_)
                    if self.op == "!=":
                        return np.asarray(res.any(axis=axes), dtype=np.bool_)
                    raise TypeError(
                        f"Ordering comparison {self.op!r} is unsupported for multi-dimensional tensor columns"
                    )
                return res

            l_is_num = lv.dtype.kind in ("b", "i", "u", "f", "c")
            r_is_num = rv.dtype.kind in ("b", "i", "u", "f", "c")
            if l_is_num != r_is_num or (not l_is_num and not r_is_num and lv.dtype.kind != rv.dtype.kind):
                bshape = np.broadcast_shapes(lv.shape, rv.shape)
                out_shape = (bshape[0],) if len(bshape) >= 1 else ()
                if self.op == "==":
                    return np.zeros(out_shape, dtype=np.bool_)
                if self.op == "!=":
                    return np.ones(out_shape, dtype=np.bool_)
                raise TypeError(f"Cannot order-compare incompatible dtypes {lv.dtype} and {rv.dtype}")
            if (lv.dtype.kind == "c" or rv.dtype.kind == "c") and self.op not in ("==", "!="):
                raise TypeError(f"Ordering comparison {self.op!r} is unsupported for complex values")

            # Exact comparison when mixing 64-bit signed/unsigned integers or big ints with floats/complex
            # (never allow NumPy to promote int64+uint64 or int64+float64 with >2^53 precision loss).
            l_big_int = lv.dtype in (np.int64, np.uint64) or (
                isinstance(l_lit, (int, np.integer))
                and not isinstance(l_lit, (bool, np.bool_))
                and abs(int(l_lit)) > (1 << 53)
            )
            r_big_int = rv.dtype in (np.int64, np.uint64) or (
                isinstance(r_lit, (int, np.integer))
                and not isinstance(r_lit, (bool, np.bool_))
                and abs(int(r_lit)) > (1 << 53)
            )
            l_signed_int = lv.dtype.kind == "i" or (
                isinstance(l_lit, (int, np.integer)) and not isinstance(l_lit, (bool, np.bool_)) and int(l_lit) < 0
            )
            r_signed_int = rv.dtype.kind == "i" or (
                isinstance(r_lit, (int, np.integer)) and not isinstance(r_lit, (bool, np.bool_)) and int(r_lit) < 0
            )
            l_u64_or_huge = lv.dtype == np.uint64 or (
                isinstance(l_lit, (int, np.integer))
                and not isinstance(l_lit, (bool, np.bool_))
                and int(l_lit) >= (1 << 63)
            )
            r_u64_or_huge = rv.dtype == np.uint64 or (
                isinstance(r_lit, (int, np.integer))
                and not isinstance(r_lit, (bool, np.bool_))
                and int(r_lit) >= (1 << 63)
            )
            mixed_i64_u64 = (l_signed_int and r_u64_or_huge) or (r_signed_int and l_u64_or_huge)
            big_int_vs_fc = (l_big_int and rv.dtype.kind in ("f", "c")) or (r_big_int and lv.dtype.kind in ("f", "c"))
            if mixed_i64_u64 or big_int_vs_fc:
                la = lv if not l_is_lit else np.asarray(l_lit, dtype=object)
                ra = rv if not r_is_lit else np.asarray(r_lit, dtype=object)
                res = _null_safe_compare(
                    self.op,
                    la,
                    ra,
                    left_is_lit=l_is_lit,
                    right_is_lit=r_is_lit,
                    left_narrow_tid=l_tid,
                    right_narrow_tid=r_tid,
                )
                if res.ndim > 1:
                    axes = tuple(range(1, res.ndim))
                    if self.op == "==":
                        return np.asarray(res.all(axis=axes), dtype=np.bool_)
                    if self.op == "!=":
                        return np.asarray(res.any(axis=axes), dtype=np.bool_)
                    raise TypeError(
                        f"Ordering comparison {self.op!r} is unsupported for multi-dimensional tensor columns"
                    )
                return res

            # Narrow-float (BF16 / F16 / F32) literal handling matching Rust `eval_cmp_scalar`:
            # - Python `float` literals quantize to BF16/F16/F32 iff finite & in-range (no overflow -> +inf aliasing)
            # - Python `int` literals (<= 2^53) compare at exact float64 precision (never rounded to f16/f32/bf16)
            def _quantize_narrow_lit(lit: Any, dt: np.dtype[Any]) -> Any | None:
                if type(lit) is not float:
                    return None
                if not math.isfinite(lit):
                    return np.asarray(lit, dtype=dt)
                with np.errstate(over="ignore"):
                    q = np.asarray(lit, dtype=dt)
                return q if np.isfinite(q) else None

            l_arg: Any = lv
            r_arg: Any = rv
            if r_is_lit and l_tid == TYPE_BF16 and type(r_lit) is float:
                q_bf = _f64_to_bf16_rne_f32(r_lit)
                if q_bf is not None:
                    r_arg = np.float32(q_bf)
                else:
                    l_arg = lv.astype(np.float64)
                    r_arg = np.float64(r_lit)
            elif l_is_lit and r_tid == TYPE_BF16 and type(l_lit) is float:
                q_bf = _f64_to_bf16_rne_f32(l_lit)
                if q_bf is not None:
                    l_arg = np.float32(q_bf)
                else:
                    r_arg = rv.astype(np.float64)
                    l_arg = np.float64(l_lit)
            elif r_is_lit and lv.dtype in (np.float16, np.float32) and type(r_lit) is float:
                q_r = _quantize_narrow_lit(r_lit, lv.dtype)
                if q_r is not None:
                    r_arg = q_r
                else:
                    l_arg = lv.astype(np.float64)
                    r_arg = np.float64(r_lit)
            elif l_is_lit and rv.dtype in (np.float16, np.float32) and type(l_lit) is float:
                q_l = _quantize_narrow_lit(l_lit, rv.dtype)
                if q_l is not None:
                    l_arg = q_l
                else:
                    r_arg = rv.astype(np.float64)
                    l_arg = np.float64(l_lit)
            elif (
                r_is_lit
                and isinstance(r_lit, (int, np.integer))
                and not isinstance(r_lit, (bool, np.bool_))
                and lv.dtype in (np.float16, np.float32)
            ):
                l_arg = lv.astype(np.float64)
                r_arg = np.float64(int(r_lit))
            elif (
                l_is_lit
                and isinstance(l_lit, (int, np.integer))
                and not isinstance(l_lit, (bool, np.bool_))
                and rv.dtype in (np.float16, np.float32)
            ):
                r_arg = rv.astype(np.float64)
                l_arg = np.float64(int(l_lit))

            if self.op == "==":
                res = np.equal(l_arg, r_arg)
            elif self.op == "!=":
                res = np.not_equal(l_arg, r_arg)
            elif self.op == "<":
                res = np.less(l_arg, r_arg)
            elif self.op == "<=":
                res = np.less_equal(l_arg, r_arg)
            elif self.op == ">":
                res = np.greater(l_arg, r_arg)
            else:
                res = np.greater_equal(l_arg, r_arg)
            if res.ndim > 1:
                axes = tuple(range(1, res.ndim))
                if self.op == "==":
                    return res.all(axis=axes)
                if self.op == "!=":
                    return res.any(axis=axes)
                raise TypeError(f"Ordering comparison {self.op!r} is unsupported for multi-dimensional tensor columns")
            return res
        if self.op in ("+", "-", "*", "/", "%"):
            if has_obj:
                return _null_safe_arith(self.op, lv, rv)
            if self.op == "+":
                return np.add(lv, rv)
            if self.op == "-":
                return np.subtract(lv, rv)
            if self.op == "*":
                return np.multiply(lv, rv)
            if self.op == "/":
                return np.divide(lv, rv)
            return np.mod(lv, rv)
        raise ValueError(f"Unsupported binary op {self.op!r}")

    def describe(self) -> str:
        return f"({self.left.describe()} {self.op} {self.right.describe()})"

    def zone_map_can_prune(
        self,
        zone_maps_by_col_name: dict[str, dict[str, Any]],
        rust_prune_fn: Any,
        negated: bool = False,
    ) -> bool:
        if self.op == "&" and not negated:
            return self.left.zone_map_can_prune(zone_maps_by_col_name, rust_prune_fn, False) or (
                self.right.zone_map_can_prune(zone_maps_by_col_name, rust_prune_fn, False)
            )
        if self.op == "|" and not negated:
            return self.left.zone_map_can_prune(zone_maps_by_col_name, rust_prune_fn, False) and (
                self.right.zone_map_can_prune(zone_maps_by_col_name, rust_prune_fn, False)
            )
        if (
            self.op in ("==", "!=", "<", "<=", ">", ">=")
            and isinstance(self.left, ColRef)
            and isinstance(self.right, LiteralExpr)
        ):
            raw_v = self.right.value
            if isinstance(raw_v, (bool, np.bool_)):
                val: int | float = 1 if bool(raw_v) else 0
            elif isinstance(raw_v, (int, np.integer)):
                iv = int(raw_v)
                # Rust ZoneValue supports exact lossless i64 and u64 comparisons (even > 2^53!).
                if iv < -(1 << 63) or iv >= (1 << 64):
                    return False
                val = iv
            elif isinstance(raw_v, (float, np.floating)):
                val = float(raw_v)
            else:
                return False
            zm = zone_maps_by_col_name.get(self.left.name)
            if zm is None:
                return False
            return bool(
                rust_prune_fn(
                    zm["physical_type_id"],
                    zm["flags"],
                    bytes(zm["min"]),
                    bytes(zm["max"]),
                    self.op,
                    val,
                    negated,
                )
            )
        return False


@dataclass(frozen=True, eq=False, repr=False)
class IsInExpr(ColumnExpr):
    inner: ColumnExpr
    values: tuple[Any, ...]

    def __post_init__(self) -> None:
        non_null = [
            v for v in self.values if v is not None and not (isinstance(v, (float, np.floating)) and np.isnan(v))
        ]
        is_numeric = bool(non_null) and all(isinstance(v, (bool, int, float, np.number, np.bool_)) for v in non_null)
        num_sorted: list[Any] | None = None
        lo: Any = None
        hi: Any = None
        if is_numeric:
            try:
                num_sorted = sorted(set(non_null))
                lo = num_sorted[0]
                hi = num_sorted[-1]
            except TypeError:
                is_numeric = False
                num_sorted = None
        object.__setattr__(self, "_zm_cache", (non_null, is_numeric, lo, hi, num_sorted))

    def referenced_columns(self) -> set[str]:
        return self.inner.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        vals = self.inner.evaluate(batch)
        col_types = _EVAL_COL_TYPES.get()
        col_tid = col_types.get(self.inner.name) if (col_types and isinstance(self.inner, ColRef)) else None
        # Exclude None and IEEE-754 NaN up front (NaN never equals anything, including itself by identity!).
        non_null = [v for v in self.values if v is not None and not _is_nan_val(v)]
        if not non_null:
            return np.zeros(vals.shape, dtype=np.bool_)
        if vals.dtype != object and vals.dtype.kind in ("b", "i", "u", "f", "c"):
            numeric_cands = [v for v in non_null if isinstance(v, (bool, int, float, complex, np.number, np.bool_))]
            if not numeric_cands:
                return np.zeros(vals.shape, dtype=np.bool_)
            if vals.dtype.kind in ("i", "u"):
                # Keep exact integer comparison (never promote int64/uint64 > 2^53 to float64!).
                info = np.iinfo(vals.dtype)
                lo_i, hi_i = int(info.min), int(info.max)
                int_cands: list[int] = []
                for v in numeric_cands:
                    if isinstance(v, (complex, np.complexfloating)):
                        if float(v.imag) != 0.0:
                            continue
                        fv = float(v.real)
                        if not np.isfinite(fv) or fv != int(fv):
                            continue
                        iv = int(fv)
                    elif isinstance(v, (bool, np.bool_)):
                        iv = 1 if bool(v) else 0
                    elif isinstance(v, (int, np.integer)):
                        iv = int(v)
                    else:
                        fv = float(v)
                        if not np.isfinite(fv) or fv != int(fv):
                            continue
                        iv = int(fv)
                    if lo_i <= iv <= hi_i:
                        int_cands.append(iv)
                if not int_cands:
                    return np.zeros(vals.shape, dtype=np.bool_)
                return np.isin(vals, np.asarray(int_cands, dtype=vals.dtype))
            if vals.dtype.kind == "f":
                # IEEE-754 NaN never matches anything; quantize finite float literals to narrow float
                # dtypes (bf16/f16/f32) and check integers exactly (matching Rust `eval_isin`).
                finfo = np.finfo(vals.dtype)
                f_cands: list[Any] = []
                for v in numeric_cands:
                    if isinstance(v, (complex, np.complexfloating)):
                        if float(v.imag) != 0.0:
                            continue
                        v = float(v.real)
                    if isinstance(v, (bool, np.bool_)):
                        fv = 1.0 if bool(v) else 0.0
                    elif isinstance(v, (int, np.integer)):
                        iv = int(v)
                        try:
                            fv_test = float(iv)
                        except OverflowError:
                            continue
                        if not math.isfinite(fv_test):
                            continue
                        if col_tid == TYPE_BF16:
                            q_bf = _f64_to_bf16_rne_f32(fv_test)
                            if q_bf is not None and int(q_bf) == iv:
                                f_cands.append(q_bf)
                        elif vals.dtype in (np.float16, np.float32):
                            with np.errstate(over="ignore"):
                                q_test = np.asarray(fv_test, dtype=vals.dtype)
                            if np.isfinite(q_test) and int(float(q_test)) == iv:
                                f_cands.append(q_test.item())
                        elif abs(iv) <= (1 << 53) or int(fv_test) == iv:
                            f_cands.append(fv_test)
                        continue
                    else:
                        fv = float(v)
                    if math.isnan(fv):
                        continue
                    if col_tid == TYPE_BF16:
                        q_bf = _f64_to_bf16_rne_f32(fv)
                        if q_bf is not None:
                            f_cands.append(q_bf)
                    elif vals.dtype in (np.float16, np.float32):
                        with np.errstate(over="ignore"):
                            q = np.asarray(fv, dtype=vals.dtype)
                        if math.isfinite(fv) and not np.isfinite(q):
                            continue
                        f_cands.append(q.item())
                    else:
                        if (math.isfinite(fv) and abs(fv) <= float(finfo.max)) or math.isinf(fv):
                            f_cands.append(fv)
                if not f_cands:
                    return np.zeros(vals.shape, dtype=np.bool_)
                return np.isin(vals, np.asarray(f_cands, dtype=vals.dtype))
            if vals.dtype.kind == "c":
                out = np.zeros(vals.shape, dtype=np.bool_)
                flat_v, flat_o = vals.ravel(), out.ravel()
                for i in range(flat_v.size):
                    if _is_nan_val(flat_v[i]):
                        continue
                    flat_o[i] = any(_exact_py_compare("==", flat_v[i], c, right_is_lit=True) for c in numeric_cands)
                return out
            if vals.dtype == np.bool_:
                bool_cands: list[bool] = []
                for v in numeric_cands:
                    if isinstance(v, (bool, np.bool_)):
                        bool_cands.append(bool(v))
                    elif isinstance(v, (complex, np.complexfloating, int, np.integer, float, np.floating)):
                        if v == 0:
                            bool_cands.append(False)
                        elif v == 1:
                            bool_cands.append(True)
                if not bool_cands:
                    return np.zeros(vals.shape, dtype=np.bool_)
                return np.isin(vals, np.asarray(bool_cands, dtype=np.bool_))
            return np.isin(vals, np.asarray(numeric_cands, dtype=vals.dtype))

        # Object / string / nullable / composite columns:
        # Never match NaN by object identity, preserve narrow-float literal quantization,
        # and handle unhashable list/ndarray values gracefully.
        flat_vals = vals.ravel()
        needs_exact_loop = (
            col_tid in (TYPE_F16, TYPE_BF16, TYPE_F32)
            or any(isinstance(c, (list, tuple, np.ndarray)) for c in non_null)
            or any(isinstance(v, (np.float16, np.float32, list, tuple, np.ndarray)) for v in flat_vals)
        )
        if needs_exact_loop:
            out = np.zeros(vals.shape, dtype=np.bool_)
            flat_o = out.ravel()
            for i in range(flat_vals.size):
                v = flat_vals[i]
                if v is None or _is_nan_val(v):
                    continue
                flat_o[i] = any(
                    _exact_py_compare("==", v, c, right_is_lit=True, left_narrow_tid=col_tid) for c in non_null
                )
            return out
        allowed = set(non_null)
        return np.asarray(
            [False if (v is None or _is_nan_val(v)) else (v in allowed) for v in flat_vals],
            dtype=np.bool_,
        ).reshape(vals.shape)

    def describe(self) -> str:
        return f"({self.inner.describe()}.isin({len(self.values)} values))"

    def zone_map_can_prune(
        self,
        zone_maps_by_col_name: dict[str, dict[str, Any]],
        rust_prune_fn: Any,
        negated: bool = False,
    ) -> bool:
        if negated:
            return False
        if not isinstance(self.inner, ColRef):
            return False
        zm = zone_maps_by_col_name.get(self.inner.name)
        if zm is None:
            return False
        # Memoize parsed non-null, non-NaN bounds & sorted values per IsInExpr instance (eliminates
        # O(|chunks| * |values|) = 900k+ PyO3 calls on large upsert/delete batches!).
        cache = self.__dict__.get("_zm_cache")
        if cache is None:
            non_null = [
                v for v in self.values if v is not None and not (isinstance(v, (float, np.floating)) and np.isnan(v))
            ]
            is_numeric = bool(non_null) and all(
                isinstance(v, (bool, int, float, np.number, np.bool_)) for v in non_null
            )
            num_sorted: list[Any] | None = None
            lo: Any = None
            hi: Any = None
            if is_numeric:
                try:
                    num_sorted = sorted(set(non_null))
                    lo = num_sorted[0]
                    hi = num_sorted[-1]
                except TypeError:
                    is_numeric = False
                    num_sorted = None
            cache = (non_null, is_numeric, lo, hi, num_sorted)
            object.__setattr__(self, "_zm_cache", cache)
        non_null, is_numeric, lo, hi, num_sorted = cache
        if not non_null:
            return True
        if is_numeric and num_sorted is not None:
            # 1. O(1) range-bound check: if chunk max < lo or chunk min > hi -> guaranteed 0 matches!
            if BinaryExpr(">=", self.inner, LiteralExpr(lo)).zone_map_can_prune(
                zone_maps_by_col_name, rust_prune_fn, False
            ) or BinaryExpr("<=", self.inner, LiteralExpr(hi)).zone_map_can_prune(
                zone_maps_by_col_name, rust_prune_fn, False
            ):
                return True
            # 2. For small sets (<= 64), exact per-value check catches interior gaps cheaply.
            if len(num_sorted) <= 64:
                return all(
                    BinaryExpr("==", self.inner, LiteralExpr(v)).zone_map_can_prune(
                        zone_maps_by_col_name, rust_prune_fn, False
                    )
                    for v in num_sorted
                )
            # 3. For larger sorted numeric sets, O(log K) binary search using decoded chunk [min, max]!
            # Check via bisect if the chunk's [min, max] falls strictly inside a gap between consecutive keys.
            import bisect

            c_tid = int(zm.get("physical_type_id", zm.get("logical_type_id", 0)))
            min_b = bytes(zm.get("min", zm.get("min_bytes", ())))
            max_b = bytes(zm.get("max", zm.get("max_bytes", ())))
            if min_b and max_b and (int(zm.get("flags", 0)) & 2) == 0:
                c_min = _decode_zone_scalar(c_tid, min_b)
                c_max = _decode_zone_scalar(c_tid, max_b)
                if (
                    c_min is not None
                    and c_max is not None
                    and not (
                        (isinstance(c_min, float) and np.isnan(c_min)) or (isinstance(c_max, float) and np.isnan(c_max))
                    )
                ):
                    # First key >= c_min; if it is strictly > c_max (and also checked via rust_prune_fn
                    # for exact float32/f16/bf16 rounding safety), the entire chunk lies in a gap!
                    idx = bisect.bisect_left(num_sorted, c_min)
                    if idx >= len(num_sorted):
                        return BinaryExpr("<=", self.inner, LiteralExpr(num_sorted[-1])).zone_map_can_prune(
                            zone_maps_by_col_name, rust_prune_fn, False
                        )
                    cand_hi = num_sorted[idx]
                    if cand_hi > c_max:
                        hi_pruned = BinaryExpr(">=", self.inner, LiteralExpr(cand_hi)).zone_map_can_prune(
                            zone_maps_by_col_name, rust_prune_fn, False
                        )
                        if hi_pruned and (
                            idx == 0
                            or BinaryExpr("<=", self.inner, LiteralExpr(num_sorted[idx - 1])).zone_map_can_prune(
                                zone_maps_by_col_name, rust_prune_fn, False
                            )
                        ):
                            return True
            return False
        if len(non_null) > 64:
            return False
        return all(
            BinaryExpr("==", self.inner, LiteralExpr(v)).zone_map_can_prune(zone_maps_by_col_name, rust_prune_fn, False)
            for v in non_null
        )


@dataclass(frozen=True, eq=False, repr=False)
class NullCheckExpr(ColumnExpr):
    inner: ColumnExpr
    check_null: bool = True

    def referenced_columns(self) -> set[str]:
        return self.inner.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        vals = self.inner.evaluate(batch)
        if vals.dtype == object:
            return np.asarray(
                [(v is None) if self.check_null else (v is not None) for v in vals.ravel()], dtype=np.bool_
            ).reshape(vals.shape)
        out_shape = (vals.shape[0],) if vals.ndim >= 1 else ()
        return np.zeros(out_shape, dtype=np.bool_) if self.check_null else np.ones(out_shape, dtype=np.bool_)

    def describe(self) -> str:
        return f"({self.inner.describe()}.{'is_null' if self.check_null else 'is_not_null'}())"

    def zone_map_can_prune(
        self,
        zone_maps_by_col_name: dict[str, dict[str, Any]],
        rust_prune_fn: Any,
        negated: bool = False,
    ) -> bool:
        if not isinstance(self.inner, ColRef):
            return False
        zm = zone_maps_by_col_name.get(self.inner.name)
        if zm is None:
            return False
        flags = int(zm.get("flags", 0))
        want_null = self.check_null ^ negated
        if want_null:
            return (flags & 3) == 0  # Neither HAS_NULLS nor ALL_NULL -> guaranteed no nulls
        return (flags & 2) != 0  # ALL_NULL != 0 -> guaranteed no non-nulls


@dataclass(frozen=True, eq=False, repr=False)
class FuncExpr(ColumnExpr):
    """Element-wise function expression (``abs``, ``clip``, ``fill_null``)."""

    func: str
    inner: ColumnExpr
    args: tuple[Any, ...] = ()

    def referenced_columns(self) -> set[str]:
        return self.inner.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        vals = self.inner.evaluate(batch)
        if self.func == "abs":
            if vals.dtype == object:
                return np.asarray([None if v is None else abs(v) for v in vals.ravel()], dtype=object).reshape(
                    vals.shape
                )
            return np.abs(vals)
        if self.func == "clip":
            lo, hi = self.args
            if vals.dtype == object:
                out = []
                for v in vals.ravel():
                    if v is None:
                        out.append(None)
                    else:
                        if lo is not None and v < lo:
                            v = lo
                        if hi is not None and v > hi:
                            v = hi
                        out.append(v)
                return np.asarray(out, dtype=object).reshape(vals.shape)
            return np.clip(vals, lo, hi)
        if self.func == "fill_null":
            fill_v = self.args[0]
            if vals.dtype == object:
                replaced = [fill_v if v is None else v for v in vals.ravel()]
                if any(isinstance(x, (list, tuple, dict, np.ndarray)) for x in replaced):
                    out = np.empty(len(replaced), dtype=object)
                    out[:] = replaced
                    return out.reshape(vals.shape)
                try:
                    return np.asarray(replaced).reshape(vals.shape)
                except Exception:
                    out = np.empty(len(replaced), dtype=object)
                    out[:] = replaced
                    return out.reshape(vals.shape)
            return vals
        raise ValueError(f"Unsupported FuncExpr {self.func!r}")

    def describe(self) -> str:
        if not self.args:
            return f"{self.inner.describe()}.{self.func}()"
        arg_s = ", ".join(repr(a) for a in self.args)
        return f"{self.inner.describe()}.{self.func}({arg_s})"


@dataclass(frozen=True, eq=False, repr=False)
class StrExpr(ColumnExpr):
    """String operation expression (``contains``, ``startswith``, ``endswith``, ``len``, ``lower``, ``upper``)."""

    op: str
    inner: ColumnExpr
    args: tuple[Any, ...] = ()

    def referenced_columns(self) -> set[str]:
        return self.inner.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        vals = self.inner.evaluate(batch)
        flat = vals.ravel().tolist()
        if self.op == "contains":
            pat, case, use_regex = self.args
            if use_regex:
                flags = 0 if case else re.IGNORECASE
                rx = re.compile(str(pat), flags)
                out_b = [False if v is None else bool(rx.search(str(v))) for v in flat]
            else:
                needle = str(pat) if case else str(pat).lower()
                out_b = [False if v is None else (needle in (str(v) if case else str(v).lower())) for v in flat]
            return np.asarray(out_b, dtype=np.bool_).reshape(vals.shape)
        if self.op == "startswith":
            prefix = str(self.args[0])
            return np.asarray(
                [False if v is None else str(v).startswith(prefix) for v in flat], dtype=np.bool_
            ).reshape(vals.shape)
        if self.op == "endswith":
            suffix = str(self.args[0])
            return np.asarray([False if v is None else str(v).endswith(suffix) for v in flat], dtype=np.bool_).reshape(
                vals.shape
            )
        if self.op == "len":
            if any(v is None for v in flat):
                return np.asarray([None if v is None else len(str(v)) for v in flat], dtype=object).reshape(vals.shape)
            return np.asarray([len(str(v)) for v in flat], dtype=np.int64).reshape(vals.shape)
        if self.op == "lower":
            return np.asarray([None if v is None else str(v).lower() for v in flat], dtype=object).reshape(vals.shape)
        if self.op == "upper":
            return np.asarray([None if v is None else str(v).upper() for v in flat], dtype=object).reshape(vals.shape)
        if self.op == "strip":
            chars = self.args[0]
            return np.asarray([None if v is None else str(v).strip(chars) for v in flat], dtype=object).reshape(
                vals.shape
            )
        raise ValueError(f"Unsupported StrExpr {self.op!r}")

    def describe(self) -> str:
        arg_s = ", ".join(repr(a) for a in self.args)
        return f"{self.inner.describe()}.str.{self.op}({arg_s})"


class _StrAccessor:
    """Namespace returned by ``col('text').str``."""

    def __init__(self, expr: ColumnExpr) -> None:
        self._expr = expr

    def contains(self, pat: str, *, case: bool = True, regex: bool = False) -> ColumnExpr:
        return StrExpr("contains", self._expr, (pat, case, regex))

    def startswith(self, prefix: str) -> ColumnExpr:
        return StrExpr("startswith", self._expr, (prefix,))

    def endswith(self, suffix: str) -> ColumnExpr:
        return StrExpr("endswith", self._expr, (suffix,))

    def len(self) -> ColumnExpr:
        return StrExpr("len", self._expr)

    def lower(self) -> ColumnExpr:
        return StrExpr("lower", self._expr)

    def upper(self) -> ColumnExpr:
        return StrExpr("upper", self._expr)

    def strip(self, chars: str | None = None) -> ColumnExpr:
        return StrExpr("strip", self._expr, (chars,))


def _encode_expr_literal(val: Any) -> Any:
    if isinstance(val, np.generic):
        val = val.item()
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return {"__ldv2_f": "nan"}
        if math.isinf(val):
            return {"__ldv2_f": "inf" if val > 0 else "-inf"}
        return val
    if isinstance(val, (bytes, bytearray, memoryview)):
        return {"__ldv2_b": base64.b64encode(bytes(val)).decode("ascii")}
    if isinstance(val, complex):
        return {"__ldv2_c": [_encode_expr_literal(val.real), _encode_expr_literal(val.imag)]}
    if isinstance(val, tuple):
        return {"__ldv2_t": [_encode_expr_literal(v) for v in val]}
    if isinstance(val, list):
        return [_encode_expr_literal(v) for v in val]
    if isinstance(val, np.ndarray):
        return {
            "__ldv2_nd": {
                "dtype": str(val.dtype),
                "shape": list(val.shape),
                "data": base64.b64encode(np.ascontiguousarray(val).tobytes()).decode("ascii"),
            }
        }
    if isinstance(val, dict):
        return {"__ldv2_d": [[str(k), _encode_expr_literal(v)] for k, v in val.items()]}
    raise TypeError(f"Unsupported ColumnExpr literal value type: {type(val).__name__}")


def _decode_expr_literal(raw: Any) -> Any:
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [_decode_expr_literal(v) for v in raw]
    if isinstance(raw, dict):
        if "__ldv2_f" in raw:
            tag = raw["__ldv2_f"]
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
        if "__ldv2_b" in raw:
            return base64.b64decode(raw["__ldv2_b"])
        if "__ldv2_c" in raw:
            re_v, im_v = raw["__ldv2_c"]
            return complex(_decode_expr_literal(re_v), _decode_expr_literal(im_v))
        if "__ldv2_t" in raw:
            return tuple(_decode_expr_literal(v) for v in raw["__ldv2_t"])
        if "__ldv2_nd" in raw:
            nd = raw["__ldv2_nd"]
            arr_b = base64.b64decode(nd["data"])
            return np.frombuffer(arr_b, dtype=np.dtype(nd["dtype"])).reshape(tuple(int(d) for d in nd["shape"])).copy()
        if "__ldv2_d" in raw:
            return {str(k): _decode_expr_literal(v) for k, v in raw["__ldv2_d"]}
    return raw


def _column_expr_to_dict(expr: ColumnExpr) -> dict[str, Any]:
    if isinstance(expr, ColRef):
        return {"k": "col", "n": expr.name}
    if isinstance(expr, LiteralExpr):
        return {"k": "lit", "v": _encode_expr_literal(expr.value)}
    if isinstance(expr, UnaryExpr):
        return {"k": "un", "op": expr.op, "x": _column_expr_to_dict(expr.inner)}
    if isinstance(expr, BinaryExpr):
        return {
            "k": "bin",
            "op": expr.op,
            "l": _column_expr_to_dict(expr.left),
            "r": _column_expr_to_dict(expr.right),
        }
    if isinstance(expr, IsInExpr):
        return {
            "k": "isin",
            "x": _column_expr_to_dict(expr.inner),
            "vs": [_encode_expr_literal(v) for v in expr.values],
        }
    if isinstance(expr, NullCheckExpr):
        return {"k": "null", "x": _column_expr_to_dict(expr.inner), "c": bool(expr.check_null)}
    if isinstance(expr, FuncExpr):
        return {
            "k": "fn",
            "f": expr.func,
            "x": _column_expr_to_dict(expr.inner),
            "a": [_encode_expr_literal(a) for a in expr.args],
        }
    if isinstance(expr, StrExpr):
        return {
            "k": "str",
            "op": expr.op,
            "x": _column_expr_to_dict(expr.inner),
            "a": [_encode_expr_literal(a) for a in expr.args],
        }
    raise TypeError(f"Unsupported ColumnExpr subclass for serialization: {type(expr).__name__}")


def _column_expr_from_dict(doc: Mapping[str, Any]) -> ColumnExpr:
    kind = doc["k"]
    if kind == "col":
        return ColRef(str(doc["n"]))
    if kind == "lit":
        return LiteralExpr(_decode_expr_literal(doc["v"]))
    if kind == "un":
        return UnaryExpr(str(doc["op"]), _column_expr_from_dict(doc["x"]))
    if kind == "bin":
        return BinaryExpr(str(doc["op"]), _column_expr_from_dict(doc["l"]), _column_expr_from_dict(doc["r"]))
    if kind == "isin":
        return IsInExpr(_column_expr_from_dict(doc["x"]), tuple(_decode_expr_literal(v) for v in doc["vs"]))
    if kind == "null":
        return NullCheckExpr(_column_expr_from_dict(doc["x"]), check_null=bool(doc["c"]))
    if kind == "fn":
        return FuncExpr(
            str(doc["f"]),
            _column_expr_from_dict(doc["x"]),
            tuple(_decode_expr_literal(a) for a in doc["a"]),
        )
    if kind == "str":
        return StrExpr(
            str(doc["op"]),
            _column_expr_from_dict(doc["x"]),
            tuple(_decode_expr_literal(a) for a in doc["a"]),
        )
    raise ValueError(f"Unknown ColumnExpr node kind: {kind!r}")


def column_expr_to_json(expr: ColumnExpr) -> str:
    """Serialize a ``ColumnExpr`` AST to compact deterministic JSON for LDSM view persistence."""
    return json.dumps(_column_expr_to_dict(expr), separators=(",", ":"), sort_keys=True)


def column_expr_from_json(raw: str) -> ColumnExpr:
    """Deserialize a ``ColumnExpr`` AST from JSON produced by :func:`column_expr_to_json`."""
    return _column_expr_from_dict(json.loads(raw))


def rename_column_expr(expr: ColumnExpr, rename_map: Mapping[str, str]) -> ColumnExpr:
    """Return a ``ColumnExpr`` with ``ColRef`` names rewritten according to ``rename_map``."""
    if isinstance(expr, ColRef):
        return ColRef(rename_map.get(expr.name, expr.name))
    if isinstance(expr, LiteralExpr):
        return expr
    if isinstance(expr, UnaryExpr):
        return UnaryExpr(expr.op, rename_column_expr(expr.inner, rename_map))
    if isinstance(expr, BinaryExpr):
        return BinaryExpr(
            expr.op,
            rename_column_expr(expr.left, rename_map),
            rename_column_expr(expr.right, rename_map),
        )
    if isinstance(expr, IsInExpr):
        return IsInExpr(rename_column_expr(expr.inner, rename_map), expr.values)
    if isinstance(expr, NullCheckExpr):
        return NullCheckExpr(rename_column_expr(expr.inner, rename_map), check_null=expr.check_null)
    if isinstance(expr, FuncExpr):
        return FuncExpr(expr.func, rename_column_expr(expr.inner, rename_map), expr.args)
    if isinstance(expr, StrExpr):
        return StrExpr(expr.op, rename_column_expr(expr.inner, rename_map), expr.args)
    return expr


TYPE_ID_TO_NAME: dict[int, str] = {
    TYPE_BOOL: "bool",
    TYPE_I8: "int8",
    TYPE_I16: "int16",
    TYPE_I32: "int32",
    TYPE_I64: "int64",
    TYPE_U8: "uint8",
    TYPE_U16: "uint16",
    TYPE_U32: "uint32",
    TYPE_U64: "uint64",
    TYPE_F16: "float16",
    TYPE_BF16: "bfloat16",
    TYPE_F32: "float32",
    TYPE_F64: "float64",
    TYPE_FP8_E4M3FN: "fp8_e4m3fn",
    TYPE_FP8_E5M2: "fp8_e5m2",
    TYPE_TIMESTAMP_US: "timestamp_us",
    TYPE_TIMESTAMP_NS: "timestamp_ns",
    TYPE_UTF8: "string",
    TYPE_BINARY: "binary",
    TYPE_FIXED_TENSOR: "tensor",
    TYPE_VAR_TENSOR: "var_tensor",
    TYPE_LIST: "list",
    TYPE_BLOB_REF: "blob_ref",
    TYPE_VIDEO_SEGMENT: "video_segment",
    TYPE_TEMPORAL_ARRAY: "temporal_array",
    TYPE_ARROW_PASSTHROUGH: "arrow",
    TYPE_FP8_E4M3FNUZ: "fp8_e4m3fnuz",
    TYPE_FP8_E5M2FNUZ: "fp8_e5m2fnuz",
    TYPE_FP8_E8M0: "fp8_e8m0",
    TYPE_FP4_E2M1: "fp4_e2m1",
    TYPE_INT4: "int4",
    TYPE_UINT4: "uint4",
    TYPE_COMPLEX64: "complex64",
    TYPE_COMPLEX128: "complex128",
}


def format_column_dtype(cmeta: dict[str, Any]) -> str:
    """Format a manifest column schema entry into a clean human-readable dtype string."""
    tid = int(cmeta["logical_type_id"])
    ed = int(cmeta.get("elem_dtype_id", 0))
    shape = [int(d) for d in (cmeta.get("shape") or [])]
    depth = int(cmeta.get("list_depth", 0))
    if tid == TYPE_FIXED_TENSOR:
        ed_s = TYPE_ID_TO_NAME.get(ed, f"type({ed})")
        sh_s = ", ".join(str(d) for d in shape)
        return f"tensor<{ed_s}>[{sh_s}]"
    if tid == TYPE_VAR_TENSOR:
        ed_s = TYPE_ID_TO_NAME.get(ed, f"type({ed})")
        sh_s = ", ".join("?" if d == 0 else str(d) for d in shape)
        return f"var_tensor<{ed_s}>[{sh_s}]"
    if tid == TYPE_LIST:
        ed_s = TYPE_ID_TO_NAME.get(ed, f"type({ed})")
        out = ed_s
        for _ in range(max(1, depth)):
            out = f"list<{out}>"
        return out
    return TYPE_ID_TO_NAME.get(tid, f"type({tid})")


@dataclass(frozen=True)
class ColumnSchema:
    """Human-friendly metadata for one active column in an LDV2 ``Schema``."""

    name: str
    dtype: str
    type_id: int
    elem_dtype_id: int = 0
    shape: tuple[int, ...] = ()
    list_depth: int = 0
    nullable: bool = False
    has_default: bool = False
    default: Any = None
    layer: str = "base"
    codec: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "layer": self.layer,
        }
        if self.shape:
            d["shape"] = list(self.shape)
        if self.has_default:
            d["default"] = self.default
        if self.codec:
            d["codec"] = self.codec
        return d


class Schema:
    """Inspectable column schema for a ``DatasetRepo``, ``Branch``, ``Snapshot``, or ``Tag``."""

    def __init__(self, columns: Sequence[ColumnSchema]) -> None:
        self._columns: tuple[ColumnSchema, ...] = tuple(columns)
        self._by_name: dict[str, ColumnSchema] = {c.name: c for c in self._columns}

    @property
    def names(self) -> list[str]:
        return [c.name for c in self._columns]

    @property
    def dtypes(self) -> dict[str, str]:
        return {c.name: c.dtype for c in self._columns}

    def __len__(self) -> int:
        return len(self._columns)

    def __iter__(self) -> Any:
        return iter(self._columns)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __getitem__(self, name: str) -> ColumnSchema:
        return self._by_name[name]

    def get(self, name: str, default: Any = None) -> Any:
        return self._by_name.get(name, default)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {c.name: c.to_dict() for c in self._columns}

    def to_table(self) -> str:
        if not self._columns:
            return "(empty schema)"
        headers = ("Column", "Dtype", "Nullable", "Layer", "Codec")
        rows = [
            (
                c.name,
                c.dtype,
                "yes" if c.nullable else "no",
                c.layer,
                c.codec or "-",
            )
            for c in self._columns
        ]
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        sep = "  ".join("-" * w for w in widths)
        lines = [
            "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
            sep,
            *("  ".join(r[i].ljust(widths[i]) for i, _ in enumerate(headers)) for r in rows),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        inner = ", ".join(f"{c.name}: {c.dtype}{'?' if c.nullable else ''}" for c in self._columns)
        return f"Schema({inner})"

    def __str__(self) -> str:
        return self.to_table()


def build_schema_from_root(root: dict[str, Any]) -> Schema:
    """Build a human-readable ``Schema`` from an LDSM snapshot root document."""
    from litdata.ldv2._helpers import _uuid_list_to_hex
    from litdata.ldv2.pytree_codec import resolve_column_codecs

    res_by_lcid = {int(r["logical_column_id"]): r for r in root.get("resolution", [])}
    layers_by_id = {int(layer["layer_id"]): str(layer["layer_name"]) for layer in root.get("sidecar_layers", [])}
    pt_json = str(root.get("schema", {}).get("pytree_spec_json", "") or "")
    pt_meta: dict[str, Any] | None = None
    if pt_json and pt_json != "{}":
        try:
            parsed_pt = json.loads(pt_json)
            if isinstance(parsed_pt, dict) and parsed_pt.get("kind"):
                pt_meta = parsed_pt
        except (ValueError, TypeError):
            pt_meta = None
    raw_cols = root.get("schema", {}).get("columns", [])
    active_names = [str(c["name"]) for c in raw_cols if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) == 0]
    uuid_by_name = {
        str(c["name"]): _uuid_list_to_hex(c["column_uuid"])
        for c in raw_cols
        if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c.get("column_uuid")
    }
    col_codecs = resolve_column_codecs(pt_meta, active_names, uuid_by_name) if pt_meta else {}

    out: list[ColumnSchema] = []
    for c_doc in root.get("schema", {}).get("columns", []):
        flags = int(c_doc.get("flags", 0))
        if (flags & COL_SCHEMA_FLAG_TOMBSTONED) != 0:
            continue
        name = str(c_doc["name"])
        lcid = int(c_doc["logical_column_id"])
        res = res_by_lcid.get(lcid)
        lid = int(res["layer_id"]) if res is not None else 0
        layer_name = "base" if lid == 0 else layers_by_id.get(lid, f"layer_{lid}")
        has_def = (flags & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0
        def_val: Any = None
        if has_def:
            try:
                dv0 = decode_default_value_bytes(c_doc, 1)[0]
                def_val = dv0.item() if isinstance(dv0, np.generic) else dv0
            except Exception:
                def_val = None
        codec_desc: str | None = None
        c_ent = col_codecs.get(name)
        if c_ent is None and "column_uuid" in c_doc:
            # Check UUID-keyed codecs fallback if rename happened
            cu_hex = _uuid_list_to_hex(c_doc["column_uuid"])
            if pt_json and pt_json != "{}":
                try:
                    c_ent = (json.loads(pt_json).get("col_codecs_by_uuid") or {}).get(cu_hex)
                except Exception:
                    c_ent = None
        if isinstance(c_ent, dict):
            kind = c_ent.get("kind")
            if kind == "media":
                codec_desc = str(c_ent.get("format") or c_ent.get("tag") or "media")
            elif kind == "torch":
                codec_desc = f"torch.{c_ent.get('dtype', 'tensor')}"
            elif kind:
                codec_desc = str(kind)
        out.append(
            ColumnSchema(
                name=name,
                dtype=format_column_dtype(c_doc),
                type_id=int(c_doc["logical_type_id"]),
                elem_dtype_id=int(c_doc.get("elem_dtype_id", 0)),
                shape=tuple(int(d) for d in (c_doc.get("shape") or [])),
                list_depth=int(c_doc.get("list_depth", 0)),
                nullable=bool(flags & COL_SCHEMA_FLAG_NULLABLE),
                has_default=has_def,
                default=def_val,
                layer=layer_name,
                codec=codec_desc,
            )
        )
    return Schema(out)


def _decode_zone_scalar(logical_type_id: int, raw: bytes) -> int | float | None:
    """Decodes 8-byte little-endian ZoneMap min/max slot into a Python scalar for O(log K) bisect."""
    import struct

    if len(raw) < 8:
        return None
    if logical_type_id == TYPE_BOOL:
        return int(raw[0] != 0)
    if logical_type_id == TYPE_I8:
        return struct.unpack_from("<b", raw, 0)[0]
    if logical_type_id == TYPE_I16:
        return struct.unpack_from("<h", raw, 0)[0]
    if logical_type_id == TYPE_I32:
        return struct.unpack_from("<i", raw, 0)[0]
    if logical_type_id in (TYPE_I64, TYPE_TIMESTAMP_US, TYPE_TIMESTAMP_NS):
        return struct.unpack_from("<q", raw, 0)[0]
    if logical_type_id == TYPE_U8:
        return raw[0]
    if logical_type_id == TYPE_U16:
        return struct.unpack_from("<H", raw, 0)[0]
    if logical_type_id == TYPE_U32:
        return struct.unpack_from("<I", raw, 0)[0]
    if logical_type_id == TYPE_U64:
        return struct.unpack_from("<Q", raw, 0)[0]
    if logical_type_id == TYPE_F16:
        return float(struct.unpack_from("<e", raw, 0)[0])
    if logical_type_id == TYPE_BF16:
        u16 = struct.unpack_from("<H", raw, 0)[0]
        return float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    if logical_type_id == TYPE_F32:
        return float(struct.unpack_from("<f", raw, 0)[0])
    if logical_type_id == TYPE_F64:
        return float(struct.unpack_from("<d", raw, 0)[0])
    return None


def _wrap_expr(v: Any) -> ColumnExpr:
    return v if isinstance(v, ColumnExpr) else LiteralExpr(v)


def col(name: str) -> ColRef:
    """Creates a column reference for `create_view(where=..., weights=...)`."""
    return ColRef(name)


def encode_scalar_for_rust(val: Any, logical_type_id: int | None = None) -> dict[str, Any] | None:
    """Encodes a Python/NumPy scalar or fixed tensor into Rust `ScalarValue` JSON dict.

    Returns ``None`` for values that require Python-side packing (e.g. ragged lists, var tensors).
    """
    import base64

    if val is None:
        return {"kind": "Null"}
    if isinstance(val, (bool, np.bool_)):
        return {"kind": "Bool", "val": bool(val)}
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        # Preserve exact i64/u64 representation even on float columns so Rust `eval_cmp_scalar`
        # can compare >2^53 integers losslessly via `cmp_i128_f64`.
        if -(1 << 63) <= iv < (1 << 63):
            return {"kind": "I64", "val": iv}
        if 0 <= iv < (1 << 64):
            return {"kind": "U64", "val": iv}
        return None
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if np.isnan(fv) or np.isinf(fv):
            return None
        return {"kind": "F64", "val": fv}
    if isinstance(val, str):
        return {"kind": "Utf8", "val": val}
    if isinstance(val, (bytes, bytearray, memoryview)):
        b = bytes(val)
        b64 = base64.b64encode(b).decode("ascii")
        if logical_type_id == TYPE_FIXED_TENSOR:
            return {"kind": "RawFixed", "val": b64}
        return {"kind": "Binary", "val": b64}
    if isinstance(val, np.ndarray) and logical_type_id == TYPE_FIXED_TENSOR:
        b64 = base64.b64encode(np.ascontiguousarray(val).tobytes()).decode("ascii")
        return {"kind": "RawFixed", "val": b64}
    return None


_CMP_TO_RUST = {
    "==": "Eq",
    "!=": "Ne",
    "<": "Lt",
    "<=": "Le",
    ">": "Gt",
    ">=": "Ge",
}
_CMP_FLIP = {
    "==": "==",
    "!=": "!=",
    "<": ">",
    "<=": ">=",
    ">": "<",
    ">=": "<=",
}


_RUST_NUMERIC_SCALAR_TYPES = frozenset(
    {
        TYPE_BOOL,
        TYPE_I8,
        TYPE_I16,
        TYPE_I32,
        TYPE_I64,
        TYPE_U8,
        TYPE_U16,
        TYPE_U32,
        TYPE_U64,
        TYPE_F16,
        TYPE_BF16,
        TYPE_F32,
        TYPE_F64,
    }
)
_TS_TYPES = frozenset({TYPE_TIMESTAMP_US, TYPE_TIMESTAMP_NS})
_RUST_SCALAR_CMP_TYPES = _RUST_NUMERIC_SCALAR_TYPES | _TS_TYPES | {TYPE_UTF8, TYPE_BINARY}
_RUST_CMP_COLS_TYPES = _RUST_SCALAR_CMP_TYPES | {TYPE_FIXED_TENSOR}


def try_compile_pred_to_rust(
    expr: ColumnExpr,
    active_cols: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compiles a declarative `ColumnExpr` AST into Rust `CrudPred` JSON.

    Returns ``None`` if `expr` contains arithmetic ops, non-scalar literals, or column types
    unsupported by the Rust CRUD predicate evaluator so callers seamlessly fall back to Python.
    """
    if isinstance(expr, UnaryExpr):
        if expr.op == "~":
            inner = try_compile_pred_to_rust(expr.inner, active_cols)
            if inner is None:
                return None
            return {"op": "Not", "inner": inner}
        return None
    if isinstance(expr, NullCheckExpr):
        if isinstance(expr.inner, ColRef):
            return {"op": "IsNull" if expr.check_null else "IsNotNull", "col": expr.inner.name}
        return None
    if isinstance(expr, IsInExpr):
        if not isinstance(expr.inner, ColRef):
            return None
        if active_cols is not None:
            cmeta = active_cols.get(expr.inner.name)
            if cmeta is not None and int(cmeta["logical_type_id"]) not in _RUST_SCALAR_CMP_TYPES:
                return None
        enc_vals: list[dict[str, Any]] = []
        for v in expr.values:
            if v is None:
                continue
            ev = encode_scalar_for_rust(v)
            if ev is None:
                return None
            enc_vals.append(ev)
        return {"op": "IsIn", "col": expr.inner.name, "vals": enc_vals}
    if isinstance(expr, BinaryExpr):
        if expr.op == "&":
            l_rust = try_compile_pred_to_rust(expr.left, active_cols)
            r_rust = try_compile_pred_to_rust(expr.right, active_cols)
            if l_rust is None or r_rust is None:
                return None
            return {"op": "And", "left": l_rust, "right": r_rust}
        if expr.op == "|":
            l_rust = try_compile_pred_to_rust(expr.left, active_cols)
            r_rust = try_compile_pred_to_rust(expr.right, active_cols)
            if l_rust is None or r_rust is None:
                return None
            return {"op": "Or", "left": l_rust, "right": r_rust}
        if expr.op in _CMP_TO_RUST:
            if isinstance(expr.left, ColRef) and isinstance(expr.right, LiteralExpr):
                if active_cols is not None:
                    cmeta = active_cols.get(expr.left.name)
                    if cmeta is not None:
                        ctid = int(cmeta["logical_type_id"])
                        if ctid not in _RUST_SCALAR_CMP_TYPES:
                            return None
                        if expr.op not in ("==", "!="):
                            lit_v = expr.right.value
                            if ctid == TYPE_UTF8 and not isinstance(lit_v, str):
                                return None
                            if ctid == TYPE_BINARY and not isinstance(lit_v, (bytes, bytearray, memoryview)):
                                return None
                            if ctid in _RUST_NUMERIC_SCALAR_TYPES and not isinstance(
                                lit_v, (bool, int, float, np.number, np.bool_)
                            ):
                                return None
                ev = encode_scalar_for_rust(expr.right.value)
                if ev is None:
                    return None
                return {"op": "Cmp", "col": expr.left.name, "cmp": _CMP_TO_RUST[expr.op], "val": ev}
            if isinstance(expr.left, LiteralExpr) and isinstance(expr.right, ColRef):
                if active_cols is not None:
                    cmeta = active_cols.get(expr.right.name)
                    if cmeta is not None:
                        ctid = int(cmeta["logical_type_id"])
                        if ctid not in _RUST_SCALAR_CMP_TYPES:
                            return None
                        if expr.op not in ("==", "!="):
                            lit_v = expr.left.value
                            if ctid == TYPE_UTF8 and not isinstance(lit_v, str):
                                return None
                            if ctid == TYPE_BINARY and not isinstance(lit_v, (bytes, bytearray, memoryview)):
                                return None
                            if ctid in _RUST_NUMERIC_SCALAR_TYPES and not isinstance(
                                lit_v, (bool, int, float, np.number, np.bool_)
                            ):
                                return None
                ev = encode_scalar_for_rust(expr.left.value)
                if ev is None:
                    return None
                return {"op": "Cmp", "col": expr.right.name, "cmp": _CMP_TO_RUST[_CMP_FLIP[expr.op]], "val": ev}
            if isinstance(expr.left, ColRef) and isinstance(expr.right, ColRef):
                if active_cols is not None:
                    lm = active_cols.get(expr.left.name)
                    rm = active_cols.get(expr.right.name)
                    if lm is None or rm is None:
                        return None
                    ltid = int(lm["logical_type_id"])
                    rtid = int(rm["logical_type_id"])
                    if ltid not in _RUST_CMP_COLS_TYPES or rtid not in _RUST_CMP_COLS_TYPES:
                        return None
                    if ltid == TYPE_FIXED_TENSOR or rtid == TYPE_FIXED_TENSOR:
                        if expr.op not in ("==", "!=") or ltid != rtid:
                            return None
                        if int(lm.get("elem_dtype_id", 0)) != int(rm.get("elem_dtype_id", 0)):
                            return None
                    if (ltid in _TS_TYPES or rtid in _TS_TYPES) and ltid != rtid:
                        return None
                    if (
                        expr.op not in ("==", "!=")
                        and ltid != rtid
                        and not (ltid in _RUST_NUMERIC_SCALAR_TYPES and rtid in _RUST_NUMERIC_SCALAR_TYPES)
                    ):
                        return None
                return {"op": "CmpCols", "left": expr.left.name, "cmp": _CMP_TO_RUST[expr.op], "right": expr.right.name}
        return None
    if isinstance(expr, LiteralExpr) and isinstance(expr.value, (bool, np.bool_)):
        return {"op": "AlwaysTrue" if bool(expr.value) else "AlwaysFalse"}
    return None


# =============================================================================
# Python / NumPy Column Packing & Unpacking (for Rust `ldv2_write_chunk` / `ChunkReaderV2`)
# =============================================================================


def _pack_validity_bitmap(flags: list[bool]) -> bytes:
    n = len(flags)
    out = bytearray((n + 7) // 8)
    for i, valid in enumerate(flags):
        if valid:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def infer_and_pack_columns(
    rows_or_cols: list[dict[str, Any]] | dict[str, Any],
    column_ids: dict[str, int],
    codecs: dict[str, tuple[int, int]] | None = None,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Converts a batch (list of row dicts OR dict of column sequences/arrays) into:
    `(num_rows, rust_col_inputs, schema_descriptors)`.
    """
    codecs = codecs or {}
    if isinstance(rows_or_cols, dict):
        col_data: dict[str, list[Any] | np.ndarray] = rows_or_cols
        col_names = list(col_data.keys())
        if not col_names:
            return 0, [], []
        lengths: dict[str, int] = {}
        for k in col_names:
            v = col_data[k]
            if isinstance(v, np.ndarray) and v.ndim == 0:
                raise ValueError(f"Column {k!r} ndarray must be at least 1-D (got 0-D scalar)")
            lengths[k] = len(v)
        num_rows = lengths[col_names[0]]
        if any(n != num_rows for n in lengths.values()):
            raise ValueError(f"Columnar batch has mismatched column lengths: {lengths}")
        if num_rows == 0:
            return 0, [], []
    else:
        num_rows = len(rows_or_cols)
        if num_rows == 0:
            return 0, [], []
        # Union keys across ALL rows in first-seen order so optional keys absent in row 0 are preserved.
        col_names = list(dict.fromkeys(k for r in rows_or_cols for k in r))
        col_data = {k: [r.get(k) for r in rows_or_cols] for k in col_names}

    rust_inputs: list[dict[str, Any]] = []
    schema_descs: list[dict[str, Any]] = []

    for name in col_names:
        raw = col_data[name]
        cid = column_ids[name]
        codec_id, codec_param = codecs.get(name, (CODEC_NONE, 0))

        # 1. NumPy ndarray (numeric scalar or fixed tensor; string/object arrays fall through to list inference)
        if isinstance(raw, np.ndarray) and raw.dtype.kind not in ("U", "S", "O"):
            if raw.ndim == 0:
                raise ValueError(f"Column {name!r} ndarray must be at least 1-D (got 0-D scalar)")
            if (
                raw.dtype.kind == "M"
                and raw.ndim == 1
                and raw.dtype in (np.dtype("datetime64[us]"), np.dtype("datetime64[ns]"))
            ):
                tid = TYPE_TIMESTAMP_US if raw.dtype == np.dtype("datetime64[us]") else TYPE_TIMESTAMP_NS
                nat_mask = np.isnat(raw)
                has_nat = bool(np.any(nat_mask))
                if has_nat:
                    arr = np.where(nat_mask, np.int64(0), raw.view(np.int64)).astype("<i8", copy=False)
                    ts_validity = _pack_validity_bitmap((~nat_mask).tolist())
                    ts_flags = COL_SCHEMA_FLAG_NULLABLE
                else:
                    arr = np.ascontiguousarray(raw.view(np.int64), dtype="<i8")
                    ts_validity = None
                    ts_flags = 0
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "scalar",
                        "logical_type_id": tid,
                        "data": arr,
                        "validity": ts_validity,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": tid,
                        "elem_dtype_id": 0,
                        "flags": ts_flags,
                        "list_depth": 0,
                        "shape": [],
                    }
                )
                continue
            tid = NP_DTYPE_TO_TYPE_ID.get(raw.dtype.newbyteorder("="))
            if tid is None:
                raise ValueError(f"Unsupported NumPy dtype {raw.dtype} for column {name!r}")
            le_dtype = TYPE_ID_TO_NP_DTYPE[tid]
            arr = np.ascontiguousarray(raw, dtype=le_dtype)
            if arr.ndim == 1:
                data_bytes = arr.view(np.uint8) if tid == TYPE_BOOL else arr
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "scalar",
                        "logical_type_id": tid,
                        "data": data_bytes,
                        "validity": None,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": tid,
                        "elem_dtype_id": 0,
                        "flags": 0,
                        "list_depth": 0,
                        "shape": [],
                    }
                )
            else:
                shape = [int(d) for d in arr.shape[1:]]
                data_bytes = arr.view(np.uint8) if tid == TYPE_BOOL else arr
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "fixed_tensor",
                        "elem_dtype_id": tid,
                        "shape": shape,
                        "data": data_bytes,
                        "validity": None,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_FIXED_TENSOR,
                        "elem_dtype_id": tid,
                        "flags": 0,
                        "list_depth": 0,
                        "shape": shape,
                    }
                )
            continue

        # 2. Python list / object-ndarray inference (recomputes nullability cleanly for object arrays)
        raw_list = raw.tolist() if isinstance(raw, np.ndarray) else (raw if isinstance(raw, list) else list(raw))
        has_nulls = any(v is None for v in raw_list)
        validity_flags = [v is not None for v in raw_list] if has_nulls else None
        validity_bmp = _pack_validity_bitmap(validity_flags) if validity_flags is not None else None
        schema_flags = COL_SCHEMA_FLAG_NULLABLE if has_nulls else 0
        non_null = [v for v in raw_list if v is not None]
        sample = non_null[0] if non_null else None

        if sample is None:
            # All-null column -> placeholder marked `_all_null` so cross-chunk schema merge upgrades safely.
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "varlen",
                    "is_utf8": True,
                    "offsets": [0] * (num_rows + 1),
                    "data": b"",
                    "validity": _pack_validity_bitmap([False] * num_rows),
                    "codec_id": CODEC_NONE,
                    "codec_param": 0,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_UTF8,
                    "elem_dtype_id": 0,
                    "flags": COL_SCHEMA_FLAG_NULLABLE | COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL,
                    "list_depth": 0,
                    "shape": [],
                    "_all_null": True,
                }
            )
        elif isinstance(sample, np.datetime64):
            if not all(isinstance(v, np.datetime64) for v in non_null):
                raise ValueError(
                    f"Mixed types in timestamp column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            unit = np.datetime_data(sample.dtype)[0]
            if unit not in ("us", "ns"):
                raise ValueError(
                    f"Unsupported numpy datetime64 unit {unit!r} in column {name!r} (supported: 'us', 'ns')"
                )
            target_dt = np.dtype(f"datetime64[{unit}]")
            if any(np.datetime_data(v.dtype)[0] != unit for v in non_null):
                raise ValueError(f"Mixed datetime64 units in column {name!r}")
            tid = TYPE_TIMESTAMP_US if unit == "us" else TYPE_TIMESTAMP_NS
            ts_valid = [v is not None and not bool(np.isnat(v)) for v in raw_list]
            ts_has_nulls = not all(ts_valid)
            ts_vals = np.array(
                [0 if (v is None or bool(np.isnat(v))) else int(v.astype(target_dt).view(np.int64)) for v in raw_list],
                dtype="<i8",
            )
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": tid,
                    "data": ts_vals,
                    "validity": _pack_validity_bitmap(ts_valid) if ts_has_nulls else None,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": tid,
                    "elem_dtype_id": 0,
                    "flags": COL_SCHEMA_FLAG_NULLABLE if ts_has_nulls else 0,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (bool, np.bool_)):
            if not all(isinstance(v, (bool, np.bool_)) for v in non_null):
                raise ValueError(
                    f"Mixed types in boolean column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            data_bytes = bytes(1 if bool(v) else 0 for v in raw_list)
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": TYPE_BOOL,
                    "data": data_bytes,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_BOOL,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (int, np.integer)) and not any(
            isinstance(v, (float, np.floating, complex, np.complexfloating)) for v in non_null
        ):
            if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in non_null):
                raise ValueError(
                    f"Mixed types in integer column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            int_type_map = {
                np.int8: (TYPE_I8, "<i1"),
                np.int16: (TYPE_I16, "<i2"),
                np.int32: (TYPE_I32, "<i4"),
                np.int64: (TYPE_I64, "<i8"),
                np.uint8: (TYPE_U8, "<u1"),
                np.uint16: (TYPE_U16, "<u2"),
                np.uint32: (TYPE_U32, "<u4"),
                np.uint64: (TYPE_U64, "<u8"),
            }
            sample_cls = type(sample)
            if sample_cls in int_type_map and all(type(v) is sample_cls for v in non_null):
                tid, np_dt = int_type_map[sample_cls]
            else:
                iv_vals = [int(v) for v in non_null]
                min_iv, max_iv = min(iv_vals), max(iv_vals)
                if min_iv >= 0 and max_iv > (1 << 63) - 1 and max_iv <= (1 << 64) - 1:
                    tid, np_dt = TYPE_U64, "<u8"
                else:
                    tid, np_dt = TYPE_I64, "<i8"
            arr = np.asarray([0 if v is None else int(v) for v in raw_list], dtype=np_dt)
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": tid,
                    "data": arr,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": tid,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (int, np.integer, float, np.floating, complex, np.complexfloating)) and any(
            isinstance(v, (complex, np.complexfloating)) for v in non_null
        ):
            if not all(
                isinstance(v, (int, np.integer, float, np.floating, complex, np.complexfloating))
                and not isinstance(v, (bool, np.bool_))
                for v in non_null
            ):
                raise ValueError(
                    f"Mixed types in complex column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            is_c64 = all(isinstance(v, np.complex64) for v in non_null)
            tid = TYPE_COMPLEX64 if is_c64 else TYPE_COMPLEX128
            arr_dtype = "<c8" if is_c64 else "<c16"
            arr = np.asarray([0j if v is None else complex(v) for v in raw_list], dtype=arr_dtype)
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": tid,
                    "data": arr,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": tid,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (int, np.integer, float, np.floating)):
            if not all(
                isinstance(v, (int, np.integer, float, np.floating)) and not isinstance(v, (bool, np.bool_))
                for v in non_null
            ):
                raise ValueError(
                    f"Mixed types in numeric column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            is_f16 = all(isinstance(v, np.float16) for v in non_null)
            is_f32 = not is_f16 and all(isinstance(v, np.float32) for v in non_null)
            tid = TYPE_F16 if is_f16 else (TYPE_F32 if is_f32 else TYPE_F64)
            arr_dtype = "<f2" if is_f16 else ("<f4" if is_f32 else "<f8")
            arr = np.asarray([0.0 if v is None else float(v) for v in raw_list], dtype=arr_dtype)
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": tid,
                    "data": arr,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": tid,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, str):
            if not all(isinstance(v, str) for v in non_null):
                raise ValueError(
                    f"Mixed types in string column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            offsets = [0]
            buf = bytearray()
            for v in raw_list:
                b = b"" if v is None else v.encode("utf-8")
                buf.extend(b)
                offsets.append(len(buf))
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "varlen",
                    "is_utf8": True,
                    "offsets": offsets,
                    "data": buf,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_UTF8,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (bytes, bytearray, memoryview)):
            if not all(isinstance(v, (bytes, bytearray, memoryview)) for v in non_null):
                raise ValueError(
                    f"Mixed types in binary column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            offsets = [0]
            buf = bytearray()
            for v in raw_list:
                b = b"" if v is None else bytes(v)
                buf.extend(b)
                offsets.append(len(buf))
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "varlen",
                    "is_utf8": False,
                    "offsets": offsets,
                    "data": buf,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_BINARY,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, RawTypedTensor):
            if not all(isinstance(v, RawTypedTensor) for v in non_null):
                raise ValueError(
                    f"Mixed types in raw tensor column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            elem_tid = int(sample.elem_dtype_id)
            if any(int(v.elem_dtype_id) != elem_tid for v in non_null):
                raise ValueError(
                    f"Mixed elem_dtype_id in raw tensor column {name!r}: "
                    f"{sorted({int(v.elem_dtype_id) for v in non_null})}"
                )
            shapes = [v.shape for v in non_null]
            if all(len(s) == 0 for s in shapes):
                # 0-D BF16 / FP8 per-row scalars -> pack natively as scalar column!
                row_nbytes = len(sample.raw_bytes)
                if any(len(v.raw_bytes) != row_nbytes for v in non_null):
                    raise ValueError(f"Inconsistent raw_bytes lengths in scalar column {name!r}")
                zero_row = b"\x00" * row_nbytes
                buf = bytearray(row_nbytes * num_rows)
                for i, v in enumerate(raw_list):
                    chunk = zero_row if v is None else v.raw_bytes
                    buf[i * row_nbytes : (i + 1) * row_nbytes] = chunk
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "scalar",
                        "logical_type_id": elem_tid,
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": elem_tid,
                        "elem_dtype_id": 0,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": [],
                    }
                )
                continue
            if any(len(s) == 0 for s in shapes):
                raise ValueError(f"Mixed 0-D and multi-D shapes in RawTypedTensor column {name!r}")
            if len(set(shapes)) == 1 and bool(shapes[0]) and all(d > 0 for d in shapes[0]):
                fixed_shape = [int(d) for d in shapes[0]]
                row_nbytes = len(sample.raw_bytes)
                if any(len(v.raw_bytes) != row_nbytes for v in non_null):
                    raise ValueError(f"Inconsistent raw_bytes lengths in fixed tensor column {name!r}")
                zero_row = b"\x00" * row_nbytes
                buf = bytearray(row_nbytes * num_rows)
                for i, v in enumerate(raw_list):
                    chunk = zero_row if v is None else v.raw_bytes
                    buf[i * row_nbytes : (i + 1) * row_nbytes] = chunk
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "fixed_tensor",
                        "elem_dtype_id": elem_tid,
                        "shape": fixed_shape,
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_FIXED_TENSOR,
                        "elem_dtype_id": elem_tid,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": fixed_shape,
                    }
                )
            else:
                ndim = len(shapes[0])
                if any(len(s) != ndim for s in shapes):
                    raise ValueError(f"Mixed tensor ranks in column {name!r}: {sorted(set(shapes))}")
                shape_dims = [0] * ndim
                row_offsets = [0]
                row_shapes = []
                buf = bytearray()
                for v in raw_list:
                    if v is None:
                        row_shapes.extend([0] * ndim)
                        row_offsets.append(row_offsets[-1])
                    else:
                        row_shapes.extend(int(d) for d in v.shape)
                        buf.extend(v.raw_bytes)
                        nelems = 1
                        for d in v.shape:
                            nelems *= int(d)
                        row_offsets.append(row_offsets[-1] + nelems)
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "var_tensor",
                        "elem_dtype_id": elem_tid,
                        "shape_dims": shape_dims,
                        "row_offsets": row_offsets,
                        "row_shapes": row_shapes,
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_VAR_TENSOR,
                        "elem_dtype_id": elem_tid,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": shape_dims,
                    }
                )
        elif isinstance(sample, np.ndarray):
            if not all(isinstance(v, np.ndarray) for v in non_null):
                raise ValueError(
                    f"Mixed types in ndarray column {name!r}: {sorted({type(v).__name__ for v in non_null})}"
                )
            # Check if 0-D scalar ndarrays, fixed shape across all non-null rows, or variable shape
            shapes = [v.shape for v in non_null]
            first_dtype = sample.dtype.newbyteorder("=")
            if any(v.dtype.newbyteorder("=") != first_dtype for v in non_null):
                raise ValueError(
                    f"Mixed ndarray dtypes in column {name!r}: "
                    f"{sorted({str(v.dtype.newbyteorder('=')) for v in non_null})}"
                )
            tid = NP_DTYPE_TO_TYPE_ID.get(first_dtype)
            if tid is None:
                raise ValueError(f"Unsupported tensor dtype {first_dtype} for column {name!r}")
            le_dtype = TYPE_ID_TO_NP_DTYPE[tid]
            if len(set(shapes)) == 1 and shapes[0] == ():
                zero_val = np.zeros((), dtype=le_dtype).item()
                arr = np.asarray([zero_val if v is None else v.item() for v in raw_list], dtype=le_dtype)
                data_bytes = arr.view(np.uint8) if tid == TYPE_BOOL else arr
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "scalar",
                        "logical_type_id": tid,
                        "data": data_bytes,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": tid,
                        "elem_dtype_id": 0,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": [],
                    }
                )
            elif len(set(shapes)) == 1 and all(d > 0 for d in shapes[0]):
                fixed_shape = [int(d) for d in shapes[0]]
                zero_elem = np.zeros(fixed_shape, dtype=le_dtype)
                stacked = np.stack(
                    [zero_elem if v is None else np.ascontiguousarray(v, dtype=le_dtype) for v in raw_list]
                )
                data_bytes = stacked.view(np.uint8) if tid == TYPE_BOOL else stacked
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "fixed_tensor",
                        "elem_dtype_id": tid,
                        "shape": fixed_shape,
                        "data": data_bytes,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_FIXED_TENSOR,
                        "elem_dtype_id": tid,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": fixed_shape,
                    }
                )
            else:
                ndim = len(shapes[0])
                if any(len(s) != ndim for s in shapes):
                    raise ValueError(f"Mixed tensor ranks in column {name!r}: {sorted(set(shapes))}")
                shape_dims = [0] * ndim
                row_offsets = [0]
                row_shapes = []
                buf = bytearray()
                for v in raw_list:
                    if v is None:
                        row_shapes.extend([0] * ndim)
                        row_offsets.append(row_offsets[-1])
                    else:
                        a = np.ascontiguousarray(v, dtype=le_dtype)
                        row_shapes.extend(int(d) for d in a.shape)
                        buf.extend(a.view(np.uint8).tobytes() if tid == TYPE_BOOL else a.tobytes())
                        row_offsets.append(row_offsets[-1] + int(a.size))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "var_tensor",
                        "elem_dtype_id": tid,
                        "shape_dims": shape_dims,
                        "row_offsets": row_offsets,
                        "row_shapes": row_shapes,
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_VAR_TENSOR,
                        "elem_dtype_id": tid,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": shape_dims,
                    }
                )
        elif isinstance(sample, list):
            if not all(isinstance(v, list) for v in non_null):
                raise ValueError(f"Mixed types in list column {name!r}: {sorted({type(v).__name__ for v in non_null})}")
            # Inspect all elements across rows to pick the exact safe element type (never truncating floats or int64!).
            all_elems = [x for v in non_null for x in v]
            has_none_elem = any(x is None for x in all_elems)
            non_none_elems = [x for x in all_elems if x is not None]
            if has_none_elem or any(isinstance(x, (dict, list, tuple)) for x in non_none_elems):
                # Nullable or nested list elements -> lossless JSON UTF-8 fallback
                offsets = [0]
                buf = bytearray()
                for v in raw_list:
                    b = b"" if v is None else json.dumps(v).encode("utf-8")
                    buf.extend(b)
                    offsets.append(len(buf))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "varlen",
                        "is_utf8": True,
                        "offsets": offsets,
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_UTF8,
                        "elem_dtype_id": 0,
                        "flags": schema_flags,
                        "list_depth": 0,
                        "shape": [],
                    }
                )
            elif non_none_elems and all(isinstance(x, str) for x in non_none_elems):
                lvl0 = [0]
                lvl1 = [0]
                buf = bytearray()
                for v in raw_list:
                    items = [] if v is None else v
                    for x in items:
                        buf.extend(x.encode("utf-8"))
                        lvl1.append(len(buf))
                    lvl0.append(lvl0[-1] + len(items))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": TYPE_UTF8,
                        "list_depth": 1,
                        "offset_levels": [lvl0, lvl1],
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_LIST,
                        "elem_dtype_id": TYPE_UTF8,
                        "flags": schema_flags,
                        "list_depth": 1,
                        "shape": [],
                    }
                )
            elif non_none_elems and all(isinstance(x, (bytes, bytearray, memoryview)) for x in non_none_elems):
                lvl0 = [0]
                lvl1 = [0]
                buf = bytearray()
                for v in raw_list:
                    items = [] if v is None else v
                    for x in items:
                        buf.extend(bytes(x))
                        lvl1.append(len(buf))
                    lvl0.append(lvl0[-1] + len(items))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": TYPE_BINARY,
                        "list_depth": 1,
                        "offset_levels": [lvl0, lvl1],
                        "data": buf,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_LIST,
                        "elem_dtype_id": TYPE_BINARY,
                        "flags": schema_flags,
                        "list_depth": 1,
                        "shape": [],
                    }
                )
            elif non_none_elems and all(isinstance(x, (bool, np.bool_)) for x in non_none_elems):
                offsets = [0]
                flat_bools: list[int] = []
                for v in raw_list:
                    items = [] if v is None else v
                    flat_bools.extend(1 if x else 0 for x in items)
                    offsets.append(offsets[-1] + len(items))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": TYPE_BOOL,
                        "list_depth": 1,
                        "offset_levels": [offsets],
                        "data": bytes(flat_bools),
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_LIST,
                        "elem_dtype_id": TYPE_BOOL,
                        "flags": schema_flags,
                        "list_depth": 1,
                        "shape": [],
                    }
                )
            elif (
                non_none_elems
                and all(
                    isinstance(x, (int, np.integer, float, np.floating, complex, np.complexfloating))
                    and not isinstance(x, (bool, np.bool_))
                    for x in non_none_elems
                )
                and any(isinstance(x, (complex, np.complexfloating)) for x in non_none_elems)
            ):
                all_c64 = all(isinstance(x, np.complex64) for x in non_none_elems)
                elem_tid = TYPE_COMPLEX64 if all_c64 else TYPE_COMPLEX128
                np_dt = "<c8" if all_c64 else "<c16"
                offsets = [0]
                flat_complex: list[complex] = []
                for v in raw_list:
                    items = [] if v is None else v
                    flat_complex.extend(complex(x) for x in items)
                    offsets.append(offsets[-1] + len(items))
                data_bytes = np.asarray(flat_complex, dtype=np_dt).tobytes()
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": elem_tid,
                        "list_depth": 1,
                        "offset_levels": [offsets],
                        "data": data_bytes,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_LIST,
                        "elem_dtype_id": elem_tid,
                        "flags": schema_flags,
                        "list_depth": 1,
                        "shape": [],
                    }
                )
            elif (
                non_none_elems
                and all(
                    isinstance(x, (int, np.integer, float, np.floating)) and not isinstance(x, (bool, np.bool_))
                    for x in non_none_elems
                )
                and any(isinstance(x, (float, np.floating)) for x in non_none_elems)
            ):
                all_f32 = all(isinstance(x, np.float32) for x in non_none_elems)
                elem_tid = TYPE_F32 if all_f32 else TYPE_F64
                np_dt = "<f4" if all_f32 else "<f8"
                offsets = [0]
                flat_floats: list[float] = []
                for v in raw_list:
                    items = [] if v is None else v
                    flat_floats.extend(float(x) for x in items)
                    offsets.append(offsets[-1] + len(items))
                data_bytes = np.asarray(flat_floats, dtype=np_dt).tobytes()
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": elem_tid,
                        "list_depth": 1,
                        "offset_levels": [offsets],
                        "data": data_bytes,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                schema_descs.append(
                    {
                        "name": name,
                        "logical_column_id": cid,
                        "logical_type_id": TYPE_LIST,
                        "elem_dtype_id": elem_tid,
                        "flags": schema_flags,
                        "list_depth": 1,
                        "shape": [],
                    }
                )
            elif not non_none_elems or all(
                isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in non_none_elems
            ):
                # Default ragged 1D list[int] to TYPE_I64 (consistent with scalar int across chunks).
                elem_tid = TYPE_I64
                np_dt = "<i8"
                offsets = [0]
                flat_ints: list[int] = []
                for v in raw_list:
                    items = [] if v is None else v
                    flat_ints.extend(int(x) for x in items)
                    offsets.append(offsets[-1] + len(items))
                data_bytes = np.asarray(flat_ints, dtype=np_dt).tobytes()
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": elem_tid,
                        "list_depth": 1,
                        "offset_levels": [offsets],
                        "data": data_bytes,
                        "validity": validity_bmp,
                        "codec_id": codec_id,
                        "codec_param": codec_param,
                    }
                )
                sd_entry: dict[str, Any] = {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_LIST,
                    "elem_dtype_id": elem_tid,
                    "flags": schema_flags,
                    "list_depth": 1,
                    "shape": [],
                }
                if not non_none_elems:
                    # All rows had empty lists `[]` — allow subsequent list chunks to lock the real element type.
                    sd_entry["_empty_list"] = True
                    sd_entry["flags"] = int(sd_entry["flags"]) | COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                schema_descs.append(sd_entry)
            else:
                raise ValueError(
                    f"Mixed element types in list column {name!r}: {sorted({type(x).__name__ for x in non_none_elems})}"
                )
        else:
            # Fallback: JSON-encoded UTF-8
            offsets = [0]
            buf = bytearray()
            for v in raw_list:
                b = b"" if v is None else json.dumps(v).encode("utf-8")
                buf.extend(b)
                offsets.append(len(buf))
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "varlen",
                    "is_utf8": True,
                    "offsets": offsets,
                    "data": buf,
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_UTF8,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )

    return num_rows, rust_inputs, schema_descs


def _decode_fixed_array(type_id: int, data: Any) -> np.ndarray:
    """Decode raw bytes or writable Rust buffer for any fixed-width primitive type (including BF16 & FP8 views)."""
    is_ro_bytes = isinstance(data, bytes)
    if type_id == TYPE_BOOL:
        arr = np.frombuffer(data, dtype=np.bool_)
        return arr.copy() if is_ro_bytes else arr
    if type_id == TYPE_BF16:
        u16 = np.frombuffer(data, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if type_id in _FP8_RAW_BYTE_TYPES or type_id in _SUB_BYTE_4BIT_TYPES:
        arr = np.frombuffer(data, dtype=np.uint8)
        return arr.copy() if is_ro_bytes else arr
    np_dt = TYPE_ID_TO_NP_DTYPE[type_id]
    arr = np.frombuffer(data, dtype=np_dt)
    return arr.copy() if is_ro_bytes else arr


def decode_default_value_bytes(col_meta: dict[str, Any], num_rows: int) -> Any:
    """Materialize ``num_rows`` copies of a column's ``default_value_bytes``."""
    raw = bytes(col_meta.get("default_value_bytes") or b"")
    ltype = int(col_meta["logical_type_id"])
    if "flags" in col_meta and (int(col_meta["flags"]) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0:
        return [None] * num_rows
    if not raw and ltype not in (TYPE_UTF8, TYPE_BINARY):
        return [None] * num_rows
    if ltype == TYPE_UTF8:
        val_str = raw.decode("utf-8")
        return [val_str] * num_rows
    if ltype == TYPE_BINARY:
        return [raw] * num_rows
    if ltype == TYPE_FIXED_TENSOR:
        edtype = int(col_meta.get("elem_dtype_id", 0))
        shape = [int(d) for d in col_meta.get("shape", [])]
        one = _decode_fixed_array(edtype, raw)
        if edtype not in _SUB_BYTE_4BIT_TYPES:
            expected_elems = 1
            for d in shape:
                expected_elems *= d
            if len(one) != expected_elems:
                raise ValueError(
                    f"default_value_bytes length mismatch for fixed tensor column {col_meta.get('name')!r}: "
                    f"decoded {len(one)} elements, expected {expected_elems} for shape {shape}"
                )
            one = one.reshape(shape)
        return np.repeat(one[np.newaxis, ...], num_rows, axis=0)
    if ltype in _FP8_RAW_BYTE_TYPES:
        one_u8 = _decode_fixed_array(ltype, raw)
        if len(one_u8) != 1:
            raise ValueError(
                f"default_value_bytes length mismatch for scalar column {col_meta.get('name')!r}: "
                f"decoded {len(one_u8)} elements, expected 1"
            )
        one_f32 = _decode_fp8_array(ltype, one_u8)
        return np.repeat(one_f32, num_rows)
    if ltype in TYPE_ID_TO_NP_DTYPE or ltype == TYPE_BF16:
        one = _decode_fixed_array(ltype, raw)
        if len(one) != 1:
            raise ValueError(
                f"default_value_bytes length mismatch for scalar column {col_meta.get('name')!r}: "
                f"decoded {len(one)} elements, expected 1"
            )
        return np.repeat(one, num_rows)
    return [None] * num_rows


def _default_float_is_nan(ltype: int, raw: bytes) -> bool:
    if ltype == TYPE_F16:
        return bool(np.isnan(np.frombuffer(raw, dtype="<f2")[0]))
    if ltype == TYPE_BF16:
        return (int.from_bytes(raw, "little") & 0x7FFF) > 0x7F80
    if ltype == TYPE_F32:
        return bool(np.isnan(np.frombuffer(raw, dtype="<f4")[0]))
    if ltype == TYPE_F64:
        return bool(np.isnan(np.frombuffer(raw, dtype="<f8")[0]))
    if ltype == TYPE_FP8_E4M3FN:
        return (raw[0] & 0x7F) == 0x7F
    if ltype == TYPE_FP8_E5M2:
        return (raw[0] & 0x7F) > 0x7C
    return False


def default_value_to_zone_map(col_meta: dict[str, Any]) -> dict[str, Any] | None:
    """Build a synthetic constant ZoneMap ``[default, default]`` for pruning missing sidecar columns with defaults."""
    if (int(col_meta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0:
        return None
    raw = bytes(col_meta.get("default_value_bytes") or b"")
    ltype = int(col_meta["logical_type_id"])
    if ltype not in (
        TYPE_BOOL,
        TYPE_I8,
        TYPE_I16,
        TYPE_I32,
        TYPE_I64,
        TYPE_U8,
        TYPE_U16,
        TYPE_U32,
        TYPE_U64,
        TYPE_F16,
        TYPE_BF16,
        TYPE_F32,
        TYPE_F64,
        TYPE_FP8_E4M3FN,
        TYPE_FP8_E5M2,
        TYPE_TIMESTAMP_US,
        TYPE_TIMESTAMP_NS,
    ):
        return None
    if ltype not in PRIM_BYTE_WIDTH or len(raw) != PRIM_BYTE_WIDTH[ltype]:
        return None
    if _default_float_is_nan(ltype, raw):
        return None
    padded = raw.ljust(8, b"\x00")
    return {
        "column_id": int(col_meta.get("logical_column_id", 0)),
        "physical_type_id": ltype,
        "flags": 0,
        "min": list(padded),
        "max": list(padded),
    }


def decode_rust_column(
    raw_col: dict[str, Any],
    target_logical_type_id: int | None = None,
    target_elem_dtype_id: int | None = None,
) -> list[Any] | np.ndarray:
    """Converts a decoded column dict returned by `_litdata_rs.ChunkReaderV2` into Python/NumPy values,
    applying zero-rewrite dtype widening when `target_logical_type_id` differs from stored type.
    """
    kind = raw_col["kind"]
    validity = raw_col["validity"]
    num_rows = raw_col["num_rows"]

    if kind == "fixed":
        ltype = raw_col["logical_type_id"]
        data = raw_col["data"]
        shape = raw_col["shape"]
        if ltype == TYPE_FIXED_TENSOR:
            edtype = raw_col["elem_dtype_id"]
            if edtype in _SUB_BYTE_4BIT_TYPES:
                row_b = int(raw_col.get("row_byte_width", 0))
                arr = _decode_fixed_array(edtype, data).reshape((num_rows, row_b))
            else:
                arr = _decode_fixed_array(edtype, data).reshape((num_rows, *shape))
            if target_elem_dtype_id and target_elem_dtype_id != edtype and target_elem_dtype_id in TYPE_ID_TO_NP_DTYPE:
                arr = arr.astype(TYPE_ID_TO_NP_DTYPE[target_elem_dtype_id])
            if validity is not None:
                return [arr[i] if validity[i] else None for i in range(num_rows)]
            return arr
        arr = _decode_fixed_array(ltype, data)
        if ltype in _FP8_RAW_BYTE_TYPES:
            arr = _decode_fp8_array(ltype, arr)
        if target_logical_type_id and target_logical_type_id != ltype and target_logical_type_id in TYPE_ID_TO_NP_DTYPE:
            arr = arr.astype(TYPE_ID_TO_NP_DTYPE[target_logical_type_id])
        if validity is not None:
            # Preserve narrow float scalar dtypes (float16/float32) so nullable narrow-float columns
            # keep exact NEP-50 / Rust predicate parity and round-trip dtype without widening to f64.
            if arr.dtype in (np.float16, np.float32):
                return [arr[i] if validity[i] else None for i in range(num_rows)]
            return [arr[i].item() if validity[i] else None for i in range(num_rows)]
        return arr

    if kind == "varlen":
        if "py_values" in raw_col:
            return raw_col["py_values"]
        offsets = raw_col["offsets"]
        data = raw_col["data"]
        is_utf8 = raw_col["is_utf8"]
        out: list[Any] = []
        for i in range(num_rows):
            if validity is not None and not validity[i]:
                out.append(None)
                continue
            chunk = data[offsets[i] : offsets[i + 1]]
            out.append(chunk.decode("utf-8") if is_utf8 else chunk)
        return out

    if kind == "list_varlen":
        if "py_values" in raw_col:
            out_list = raw_col["py_values"]
            if target_logical_type_id == TYPE_UTF8:
                return [None if v is None else json.dumps(v) for v in out_list]
            return out_list
        edtype = raw_col["elem_dtype_id"]
        levels = raw_col["offset_levels"]
        data = raw_col["data"]
        if edtype in (TYPE_BINARY, TYPE_UTF8) and len(levels) >= 2:
            byte_offs = levels[-1]
            is_utf8 = edtype == TYPE_UTF8
            cur: list[Any] = [
                data[byte_offs[j] : byte_offs[j + 1]].decode("utf-8")
                if is_utf8
                else data[byte_offs[j] : byte_offs[j + 1]]
                for j in range(len(byte_offs) - 1)
            ]
            for offs in reversed(levels[:-1]):
                cur = [cur[offs[k] : offs[k + 1]] for k in range(len(offs) - 1)]
        else:
            elem_arr = _decode_fixed_array(edtype, data)
            if edtype in _FP8_RAW_BYTE_TYPES:
                elem_arr = _decode_fp8_array(edtype, elem_arr)
            cur = elem_arr.tolist()
            for offs in reversed(levels):
                cur = [cur[offs[k] : offs[k + 1]] for k in range(len(offs) - 1)]
        if validity is not None:
            cur = [cur[i] if validity[i] else None for i in range(num_rows)]
        if target_logical_type_id == TYPE_UTF8:
            return [None if v is None else json.dumps(v) for v in cur]
        return cur

    if kind == "var_tensor":
        edtype = raw_col["elem_dtype_id"]
        ndim = len(raw_col["shape_dims"])
        row_offsets = raw_col["row_offsets"]
        row_shapes = raw_col["row_shapes"]
        flat = _decode_fixed_array(edtype, raw_col["data"])
        if target_elem_dtype_id and target_elem_dtype_id != edtype and target_elem_dtype_id in TYPE_ID_TO_NP_DTYPE:
            flat = flat.astype(TYPE_ID_TO_NP_DTYPE[target_elem_dtype_id])
        out = []
        for i in range(num_rows):
            if validity is not None and not validity[i]:
                out.append(None)
            elif edtype in _SUB_BYTE_4BIT_TYPES:
                out.append(flat[row_offsets[i] // 2 : row_offsets[i + 1] // 2].copy())
            else:
                s = tuple(row_shapes[i * ndim : (i + 1) * ndim])
                out.append(flat[row_offsets[i] : row_offsets[i + 1]].reshape(s).copy())
        return out

    if kind == "blob_ref":
        return json.loads(raw_col["rows_json"])

    if kind == "video_segment":
        return json.loads(raw_col["rows_json"])

    if kind == "temporal_array":
        clip_offs = raw_col["clip_offsets"]
        frame_offs = raw_col["frame_offsets"]
        data = raw_col["data"]
        out = []
        for i in range(num_rows):
            if validity is not None and not validity[i]:
                out.append(None)
                continue
            frames = []
            for f in range(clip_offs[i], clip_offs[i + 1]):
                frames.append(data[frame_offs[f] : frame_offs[f + 1]])
            out.append(frames)
        return out

    if kind == "arrow_passthrough":
        return raw_col["frames"]

    raise ValueError(f"Unknown decoded column kind: {kind!r}")


def to_dlpack_view(
    buf: Any,
    logical_type_id: int,
    shape: Sequence[int] | None = None,
    byte_offset: int = 0,
    *,
    readonly: bool | None = None,
) -> Any:
    """Wrap an ``Ldv2OwnedBuffer`` or ``Ldv2BufferSlice`` in a typed zero-copy ``Ldv2DlpackView``.

    Supports all byte-aligned LDV2 primitive types — including ``TYPE_BF16``, ``TYPE_FP8_E4M3FN``,
    ``TYPE_FP8_E5M2``, ``TYPE_FP8_E4M3FNUZ``, ``TYPE_FP8_E5M2FNUZ``, ``TYPE_FP8_E8M0``,
    ``TYPE_F16``, ``TYPE_F32``, ``TYPE_F64``, ``TYPE_I8``..``TYPE_I64``, ``TYPE_U8``..``TYPE_U64``,
    ``TYPE_BOOL``, ``TYPE_COMPLEX64``, and ``TYPE_COMPLEX128`` — without copying bytes or
    importing ``torch``. The returned view can be passed straight to ``torch.from_dlpack(view)``
    or ``np.from_dlpack(view)``.
    """
    tid = int(logical_type_id)
    if tid not in DLPACK_SUPPORTED_TYPE_IDS:
        raise ValueError(f"Unsupported LDV2 logical_type_id {tid} for zero-copy DLPack view")
    buf_type_name = type(buf).__name__
    if buf_type_name not in ("Ldv2OwnedBuffer", "Ldv2BufferSlice"):
        raise TypeError(f"Expected an Ldv2OwnedBuffer or Ldv2BufferSlice, got {buf_type_name}")
    view_fn = getattr(buf, "view", None)
    if not callable(view_fn):
        raise TypeError(f"Expected an Ldv2OwnedBuffer or Ldv2BufferSlice with .view(), got {buf_type_name}")
    if byte_offset < 0:
        raise ValueError(f"byte_offset must be non-negative (got {byte_offset})")
    itemsize = PRIM_BYTE_WIDTH[tid]
    if shape is None:
        buf_len = len(buf)
        if byte_offset > buf_len:
            raise ValueError(f"byte_offset {byte_offset} exceeds buffer length {buf_len}")
        avail = buf_len - byte_offset
        if avail % itemsize != 0:
            raise ValueError(
                f"Buffer tail length {avail} is not divisible by itemsize {itemsize} for logical_type_id {tid}"
            )
        resolved_shape = [avail // itemsize]
    else:
        resolved_shape = [int(d) for d in shape]

    # ``Ldv2OwnedBuffer.view`` accepts ``(dtype_id, shape, byte_offset, readonly)`` while
    # ``Ldv2BufferSlice.view`` is always read-only and accepts ``(dtype_id, shape, byte_offset)``.
    if buf_type_name == "Ldv2BufferSlice":
        if readonly is False:
            raise ValueError("Cannot create a writable DLPack view over a read-only Ldv2BufferSlice")
        return view_fn(tid, resolved_shape, byte_offset)
    if readonly is None:
        return view_fn(tid, resolved_shape, byte_offset)
    return view_fn(tid, resolved_shape, byte_offset, readonly)


def decode_dlpack_view(
    raw_col: dict[str, Any],
    *,
    readonly: bool | None = None,
) -> Any:
    """Convert a non-nullable fixed-width decoded ``ChunkReaderV2`` column dict to a zero-copy ``Ldv2DlpackView``.

    Pass the returned view directly to ``torch.from_dlpack(...)`` (including native ``torch.bfloat16``
    and ``torch.float8_*`` tensors) or ``np.from_dlpack(...)`` with zero byte copies and zero eager
    ``torch`` imports.
    """
    kind = raw_col.get("kind")
    if kind != "fixed":
        raise ValueError(f"DLPack zero-copy view requires kind='fixed', got {kind!r}")
    if raw_col.get("validity") is not None:
        raise ValueError("Cannot expose a nullable column as a dense zero-copy DLPack tensor")
    num_rows = int(raw_col["num_rows"])
    ltype = int(raw_col["logical_type_id"])
    data = raw_col["data"]
    if ltype == TYPE_FIXED_TENSOR:
        edtype = int(raw_col["elem_dtype_id"])
        shape = [num_rows, *(int(d) for d in raw_col["shape"])]
        return to_dlpack_view(data, edtype, shape, readonly=readonly)
    return to_dlpack_view(data, ltype, [num_rows], readonly=readonly)
