# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""LDV2 wire constants, ref/slug validation, column expression AST, and Python<->Rust codecs."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

# Contract 1 logical_type_id constants (exact 1:1 match with format.rs)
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

# Contract 1 codec_id constants
CODEC_NONE = 0
CODEC_BITPACK = 1
CODEC_LZ4 = 2
CODEC_ZSTD = 3

# Column flags in LDSM LOGICAL_SCHEMA
COL_SCHEMA_FLAG_NULLABLE = 1 << 0
COL_SCHEMA_FLAG_TOMBSTONED = 1 << 1
COL_SCHEMA_FLAG_HAS_DEFAULT = 1 << 2

# Allowed zero-rewrite widening transitions (source_type -> allowed target_types)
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
    TYPE_FP8_E4M3FN: {TYPE_F16, TYPE_F32, TYPE_F64},
    TYPE_FP8_E5M2: {TYPE_F16, TYPE_F32, TYPE_F64},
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
    TYPE_TIMESTAMP_US: np.dtype("<i8"),
    TYPE_TIMESTAMP_NS: np.dtype("<i8"),
}

_REF_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SNAPSHOT_ID_RE = re.compile(r"^v[0-9]{8,}-[0-9a-f]{32}$")


def validate_ref_name(name: str, kind: str = "ref") -> str:
    """Enforces Contract 2 §1 slug rules (no /, .., ~, ^, .lock, HEAD, or snapshot-ID pattern)."""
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

    def __sub__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("-", self, _wrap_expr(other))

    def __mul__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("*", self, _wrap_expr(other))

    def __truediv__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("/", self, _wrap_expr(other))

    def __mod__(self, other: Any) -> ColumnExpr:
        return BinaryExpr("%", self, _wrap_expr(other))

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


@dataclass(frozen=True, eq=False)
class ColRef(ColumnExpr):
    name: str

    def referenced_columns(self) -> set[str]:
        return {self.name}

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        return np.asarray(batch[self.name])

    def describe(self) -> str:
        return f"col({self.name!r})"


@dataclass(frozen=True, eq=False)
class LiteralExpr(ColumnExpr):
    value: Any

    def referenced_columns(self) -> set[str]:
        return set()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        return np.asarray(self.value)

    def describe(self) -> str:
        return repr(self.value)


@dataclass(frozen=True, eq=False)
class UnaryExpr(ColumnExpr):
    op: str
    inner: ColumnExpr

    def referenced_columns(self) -> set[str]:
        return self.inner.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        val = self.inner.evaluate(batch)
        if self.op == "~":
            return np.logical_not(val)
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


@dataclass(frozen=True, eq=False)
class BinaryExpr(ColumnExpr):
    op: str
    left: ColumnExpr
    right: ColumnExpr

    def referenced_columns(self) -> set[str]:
        return self.left.referenced_columns() | self.right.referenced_columns()

    def evaluate(self, batch: dict[str, Any]) -> np.ndarray:
        lv = self.left.evaluate(batch)
        rv = self.right.evaluate(batch)
        if self.op == "&":
            return np.logical_and(lv, rv)
        if self.op == "|":
            return np.logical_or(lv, rv)
        if self.op == "==":
            return np.equal(lv, rv)
        if self.op == "!=":
            return np.not_equal(lv, rv)
        if self.op == "<":
            return np.less(lv, rv)
        if self.op == "<=":
            return np.less_equal(lv, rv)
        if self.op == ">":
            return np.greater(lv, rv)
        if self.op == ">=":
            return np.greater_equal(lv, rv)
        if self.op == "+":
            return np.add(lv, rv)
        if self.op == "-":
            return np.subtract(lv, rv)
        if self.op == "*":
            return np.multiply(lv, rv)
        if self.op == "/":
            return np.divide(lv, rv)
        if self.op == "%":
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
            if not isinstance(self.right.value, (int, float)):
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
                    float(self.right.value),
                    negated,
                )
            )
        return False


def _wrap_expr(v: Any) -> ColumnExpr:
    return v if isinstance(v, ColumnExpr) else LiteralExpr(v)


def col(name: str) -> ColRef:
    """Creates a column reference for `create_view(where=..., weights=...)`."""
    return ColRef(name)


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
        num_rows = len(col_data[col_names[0]]) if col_names else 0
    else:
        num_rows = len(rows_or_cols)
        if num_rows == 0:
            return 0, [], []
        col_names = list(rows_or_cols[0].keys())
        col_data = {k: [r.get(k) for r in rows_or_cols] for k in col_names}

    rust_inputs: list[dict[str, Any]] = []
    schema_descs: list[dict[str, Any]] = []

    for name in col_names:
        raw = col_data[name]
        cid = column_ids[name]
        codec_id, codec_param = codecs.get(name, (CODEC_NONE, 0))

        # Check for nulls
        if isinstance(raw, np.ndarray):
            validity_flags = None
            has_nulls = False
        else:
            raw_list = list(raw)
            has_nulls = any(v is None for v in raw_list)
            validity_flags = [v is not None for v in raw_list] if has_nulls else None
            [v for v in raw_list if v is not None]

        validity_bmp = _pack_validity_bitmap(validity_flags) if validity_flags is not None else None
        schema_flags = COL_SCHEMA_FLAG_NULLABLE if has_nulls else 0

        # 1. NumPy ndarray (scalar or fixed tensor)
        if isinstance(raw, np.ndarray):
            if raw.dtype.kind in ("U", "S", "O"):
                raw_list = raw.tolist()
            else:
                tid = NP_DTYPE_TO_TYPE_ID.get(raw.dtype.newbyteorder("="))
                if tid is None:
                    raise ValueError(f"Unsupported NumPy dtype {raw.dtype} for column {name!r}")
                le_dtype = TYPE_ID_TO_NP_DTYPE[tid]
                arr = np.ascontiguousarray(raw, dtype=le_dtype)
                if arr.ndim == 1:
                    data_bytes = arr.view(np.uint8).tobytes() if tid == TYPE_BOOL else arr.tobytes()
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
                else:
                    shape = [int(d) for d in arr.shape[1:]]
                    data_bytes = arr.view(np.uint8).tobytes() if tid == TYPE_BOOL else arr.tobytes()
                    rust_inputs.append(
                        {
                            "column_id": cid,
                            "name": name,
                            "kind": "fixed_tensor",
                            "elem_dtype_id": tid,
                            "shape": shape,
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
                            "shape": shape,
                        }
                    )
                continue

        # 2. Python list inference
        raw_list = list(raw) if not isinstance(raw, list) else raw
        sample = next((v for v in raw_list if v is not None), None)

        if sample is None:
            # All-null column -> default to nullable UTF8
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "varlen",
                    "is_utf8": True,
                    "offsets": [0] * (num_rows + 1),
                    "data": b"",
                    "validity": _pack_validity_bitmap([False] * num_rows),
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
                    "flags": COL_SCHEMA_FLAG_NULLABLE,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (bool, np.bool_)):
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
        elif isinstance(sample, (int, np.integer)):
            arr = np.asarray([0 if v is None else int(v) for v in raw_list], dtype="<i8")
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": TYPE_I64,
                    "data": arr.tobytes(),
                    "validity": validity_bmp,
                    "codec_id": codec_id,
                    "codec_param": codec_param,
                }
            )
            schema_descs.append(
                {
                    "name": name,
                    "logical_column_id": cid,
                    "logical_type_id": TYPE_I64,
                    "elem_dtype_id": 0,
                    "flags": schema_flags,
                    "list_depth": 0,
                    "shape": [],
                }
            )
        elif isinstance(sample, (float, np.floating)):
            is_f32 = isinstance(sample, np.float32)
            tid = TYPE_F32 if is_f32 else TYPE_F64
            arr = np.asarray([0.0 if v is None else float(v) for v in raw_list], dtype="<f4" if is_f32 else "<f8")
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "scalar",
                    "logical_type_id": tid,
                    "data": arr.tobytes(),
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
            offsets = [0]
            buf = bytearray()
            for v in raw_list:
                b = b"" if v is None else str(v).encode("utf-8")
                buf.extend(b)
                offsets.append(len(buf))
            rust_inputs.append(
                {
                    "column_id": cid,
                    "name": name,
                    "kind": "varlen",
                    "is_utf8": True,
                    "offsets": offsets,
                    "data": bytes(buf),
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
                    "data": bytes(buf),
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
        elif isinstance(sample, np.ndarray):
            # Check if fixed shape across all non-null rows or variable shape
            shapes = [v.shape for v in raw_list if v is not None]
            first_dtype = sample.dtype.newbyteorder("=")
            tid = NP_DTYPE_TO_TYPE_ID.get(first_dtype)
            if tid is None:
                raise ValueError(f"Unsupported tensor dtype {first_dtype} for column {name!r}")
            le_dtype = TYPE_ID_TO_NP_DTYPE[tid]
            if len(set(shapes)) == 1 and all(d > 0 for d in shapes[0]):
                fixed_shape = [int(d) for d in shapes[0]]
                zero_elem = np.zeros(fixed_shape, dtype=le_dtype)
                stacked = np.stack(
                    [zero_elem if v is None else np.ascontiguousarray(v, dtype=le_dtype) for v in raw_list]
                )
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "fixed_tensor",
                        "elem_dtype_id": tid,
                        "shape": fixed_shape,
                        "data": stacked.tobytes(),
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
                shape_dims = [0] * ndim
                row_offsets = [0]
                row_shapes: list[int] = []
                buf = bytearray()
                for v in raw_list:
                    if v is None:
                        row_shapes.extend([0] * ndim)
                        row_offsets.append(row_offsets[-1])
                    else:
                        a = np.ascontiguousarray(v, dtype=le_dtype)
                        row_shapes.extend(int(d) for d in a.shape)
                        buf.extend(a.tobytes())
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
                        "data": bytes(buf),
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
            # Inspect first non-empty element across rows to distinguish list[bytes] / list[str] / list[int].
            elem_sample: Any = None
            for v in raw_list:
                if v:
                    elem_sample = v[0]
                    break
            if isinstance(elem_sample, (bytes, bytearray, memoryview, str)):
                is_str_elem = isinstance(elem_sample, str)
                elem_tid = TYPE_UTF8 if is_str_elem else TYPE_BINARY
                lvl0 = [0]
                lvl1 = [0]
                buf = bytearray()
                for v in raw_list:
                    items = [] if v is None else v
                    for x in items:
                        b = x.encode("utf-8") if is_str_elem else bytes(x)
                        buf.extend(b)
                        lvl1.append(len(buf))
                    lvl0.append(lvl0[-1] + len(items))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": elem_tid,
                        "list_depth": 1,
                        "offset_levels": [lvl0, lvl1],
                        "data": bytes(buf),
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
            else:
                # Ragged 1D list of ints (e.g. token IDs)
                offsets = [0]
                buf = bytearray()
                for v in raw_list:
                    items = [] if v is None else v
                    for x in items:
                        buf.extend(struct.pack("<i", int(x)))
                    offsets.append(offsets[-1] + len(items))
                rust_inputs.append(
                    {
                        "column_id": cid,
                        "name": name,
                        "kind": "list_varlen",
                        "elem_dtype_id": TYPE_I32,
                        "list_depth": 1,
                        "offset_levels": [offsets],
                        "data": bytes(buf),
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
                        "elem_dtype_id": TYPE_I32,
                        "flags": schema_flags,
                        "list_depth": 1,
                        "shape": [],
                    }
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
                    "data": bytes(buf),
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
            np_dt = TYPE_ID_TO_NP_DTYPE[edtype]
            arr = np.frombuffer(data, dtype=np_dt).reshape((num_rows, *shape)).copy()
            if target_elem_dtype_id and target_elem_dtype_id != edtype:
                arr = arr.astype(TYPE_ID_TO_NP_DTYPE[target_elem_dtype_id])
            if validity is not None:
                return [arr[i] if validity[i] else None for i in range(num_rows)]
            return arr
        if ltype == TYPE_BOOL:
            arr = np.frombuffer(data, dtype=np.uint8).astype(np.bool_).copy()
        else:
            np_dt = TYPE_ID_TO_NP_DTYPE[ltype]
            arr = np.frombuffer(data, dtype=np_dt).copy()
            if target_logical_type_id and target_logical_type_id != ltype:
                arr = arr.astype(TYPE_ID_TO_NP_DTYPE[target_logical_type_id])
        if validity is not None:
            return [arr[i].item() if validity[i] else None for i in range(num_rows)]
        return arr

    if kind == "varlen":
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
        edtype = raw_col["elem_dtype_id"]
        levels = raw_col["offset_levels"]
        offsets = levels[0]
        data = raw_col["data"]
        if edtype in (TYPE_BINARY, TYPE_UTF8) and len(levels) >= 2:
            byte_offs = levels[1]
            is_utf8 = edtype == TYPE_UTF8
            out = []
            for i in range(num_rows):
                if validity is not None and not validity[i]:
                    out.append(None)
                else:
                    row_items = []
                    for j in range(offsets[i], offsets[i + 1]):
                        raw_item = data[byte_offs[j] : byte_offs[j + 1]]
                        row_items.append(raw_item.decode("utf-8") if is_utf8 else raw_item)
                    out.append(row_items)
            return out
        np_dt = TYPE_ID_TO_NP_DTYPE[edtype]
        flat = np.frombuffer(data, dtype=np_dt)
        out = []
        for i in range(num_rows):
            if validity is not None and not validity[i]:
                out.append(None)
            else:
                out.append(flat[offsets[i] : offsets[i + 1]].tolist())
        return out

    if kind == "var_tensor":
        edtype = raw_col["elem_dtype_id"]
        ndim = len(raw_col["shape_dims"])
        row_offsets = raw_col["row_offsets"]
        row_shapes = raw_col["row_shapes"]
        np_dt = TYPE_ID_TO_NP_DTYPE[edtype]
        flat = np.frombuffer(raw_col["data"], dtype=np_dt)
        out = []
        for i in range(num_rows):
            if validity is not None and not validity[i]:
                out.append(None)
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
