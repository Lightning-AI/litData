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
"""Cloud-native MVCC data-curation operations (`update`, `delete`, `upsert`, `compact`) for LDV2 `Branch`."""

from __future__ import annotations

import bisect
import functools
import json
import math
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from litdata import _litdata_rs as rs
from litdata.ldv2._crud_rust import (
    try_rust_compact,
    try_rust_delete_dv,
    try_rust_overlay_update,
    try_rust_transform_rewrite,
    try_rust_upsert,
)
from litdata.ldv2._helpers import (
    _ZERO_HASH,
    _ZERO_HASH_HEX,
    _hex_to_uuid_list,
    _merge_group_layouts_json,
    _uuid_list_to_hex,
)
from litdata.ldv2.exceptions import SchemaEvolutionError
from litdata.ldv2.leases import WriterLease
from litdata.ldv2.pytree_codec import (
    _merge_col_codecs,
    _pack_column_values,
    _serialize_one_tagged,
    bind_pytree_spec_column_uuids,
    resolve_column_codecs,
)
from litdata.ldv2.types import (
    _FP8_RAW_BYTE_TYPES,
    _SUB_BYTE_4BIT_TYPES,
    CODEC_BITPACK,
    CODEC_NONE,
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_NULLABLE,
    COL_SCHEMA_FLAG_TOMBSTONED,
    COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL,
    COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST,
    FLAG_SPARSE_PATCH,
    LDSV_WEIGHTS_F32,
    LDSV_WEIGHTS_UNIFORM_F32,
    SAFE_WIDENINGS,
    TYPE_BOOL,
    TYPE_COMPLEX64,
    TYPE_COMPLEX128,
    TYPE_F16,
    TYPE_F32,
    TYPE_F64,
    TYPE_FIXED_TENSOR,
    TYPE_I8,
    TYPE_I16,
    TYPE_I32,
    TYPE_I64,
    TYPE_LIST,
    TYPE_TIMESTAMP_NS,
    TYPE_TIMESTAMP_US,
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UTF8,
    TYPE_VAR_TENSOR,
    ColumnExpr,
    _decode_fixed_array,
    _fp8_lut,
    col,
    decode_default_value_bytes,
    default_value_to_zone_map,
    eval_column_expr,
    infer_and_pack_columns,
)

if TYPE_CHECKING:
    from litdata.ldv2.branch import Branch
    from litdata.ldv2.snapshot import Snapshot

_BITPACK_DTYPES = frozenset({TYPE_U8, TYPE_U16, TYPE_U32, TYPE_U64, TYPE_I8, TYPE_I16, TYPE_I32, TYPE_I64})
_TYPE_ID_TO_NP_DTYPE: dict[int, np.dtype[Any]] = {
    TYPE_BOOL: np.dtype(np.bool_),
    TYPE_I8: np.dtype(np.int8),
    TYPE_I16: np.dtype(np.int16),
    TYPE_I32: np.dtype(np.int32),
    TYPE_I64: np.dtype(np.int64),
    TYPE_U8: np.dtype(np.uint8),
    TYPE_U16: np.dtype(np.uint16),
    TYPE_U32: np.dtype(np.uint32),
    TYPE_U64: np.dtype(np.uint64),
    TYPE_F16: np.dtype(np.float16),
    TYPE_F32: np.dtype(np.float32),
    TYPE_F64: np.dtype(np.float64),
    TYPE_COMPLEX64: np.dtype(np.complex64),
    TYPE_COMPLEX128: np.dtype(np.complex128),
}


def _extract_chunk_codecs(
    entry: dict[str, Any],
    id_to_name: dict[int, str],
    group_layouts_json: str,
) -> dict[str, tuple[int, int]]:
    """Recover per-column codec settings from an existing chunk directory entry."""
    codecs: dict[str, tuple[int, int]] = {}
    group_layouts: dict[str, Any] = {}
    if group_layouts_json and group_layouts_json != "{}":
        try:
            parsed = json.loads(group_layouts_json)
            if isinstance(parsed, dict):
                group_layouts = parsed
        except Exception:
            group_layouts = {}

    fp_str = str(entry.get("schema_fingerprint", ""))
    raw_member_map = group_layouts.get(fp_str)
    member_map = raw_member_map if isinstance(raw_member_map, dict) else {}
    group_to_cols: dict[int, list[str]] = {}
    for gid_str, members in member_map.items():
        try:
            gid = int(gid_str)
        except (TypeError, ValueError):
            continue
        if isinstance(members, list):
            for mem in members:
                if isinstance(mem, list) and mem:
                    cname = id_to_name.get(int(mem[0]))
                    if cname is not None:
                        group_to_cols.setdefault(gid, []).append(cname)

    seen: set[str] = set()
    fallback_codec: tuple[int, int] | None = None
    for sp in entry.get("spans") or []:
        sp_kind = int(sp.get("kind", 0))
        sp_id = int(sp.get("id", -1))
        sp_codec = (int(sp.get("codec_id", 0)), int(sp.get("codec_param", 0)))
        if sp_kind == 0:
            cname = id_to_name.get(sp_id)
            if cname is not None:
                seen.add(cname)
                if sp_codec[0] != 0:
                    codecs[cname] = sp_codec
        elif sp_kind == 1:
            g_cols = group_to_cols.get(sp_id, [])
            for cname in g_cols:
                seen.add(cname)
                if sp_codec[0] != 0:
                    codecs[cname] = sp_codec
            if not g_cols and sp_codec[0] != 0 and fallback_codec is None:
                fallback_codec = sp_codec

    if fallback_codec is not None:
        for cname in id_to_name.values():
            if cname not in seen:
                codecs.setdefault(cname, fallback_codec)
    return codecs


def _sanitize_bitpack_codecs(rust_cols: list[dict[str, Any]]) -> None:
    """Use adaptive BITPACK bit-width on rewritten chunks so wider updated values stay encodable."""
    for rc in rust_cols:
        if int(rc.get("codec_id", CODEC_NONE)) == CODEC_BITPACK:
            kind = rc.get("kind")
            dtype_id = int(rc.get("elem_dtype_id", 0)) if kind == "fixed_tensor" else int(rc.get("logical_type_id", 0))
            if kind in ("scalar", "fixed_tensor") and dtype_id in _BITPACK_DTYPES:
                rc["codec_param"] = 0
            else:
                rc["codec_id"] = CODEC_NONE
                rc["codec_param"] = 0


def _is_native_list_elements(val: list[Any]) -> bool:
    if not val:
        return True
    first = val[0]
    if first is None:
        return False
    if isinstance(first, (bool, np.bool_)):
        return all(isinstance(x, (bool, np.bool_)) for x in val)
    if isinstance(first, (int, np.integer, float, np.floating)):
        return all(
            isinstance(x, (int, np.integer, float, np.floating)) and not isinstance(x, (bool, np.bool_)) for x in val
        )
    if isinstance(first, (complex, np.complexfloating)):
        return all(
            isinstance(x, (int, np.integer, float, np.floating, complex, np.complexfloating))
            and not isinstance(x, (bool, np.bool_))
            for x in val
        )
    if isinstance(first, str):
        return all(isinstance(x, str) for x in val)
    if isinstance(first, (bytes, bytearray, memoryview)):
        return all(isinstance(x, (bytes, bytearray, memoryview)) for x in val)
    from litdata.ldv2.types import RawTypedTensor

    if isinstance(first, (np.ndarray, np.generic, RawTypedTensor)):
        return all(isinstance(x, (np.ndarray, np.generic, RawTypedTensor)) for x in val)
    return False


def _is_native_scalar_or_array(val: Any) -> bool:
    from litdata.ldv2.types import RawTypedTensor

    if val is None or isinstance(
        val, (bool, int, float, complex, str, bytes, bytearray, memoryview, np.ndarray, np.generic, RawTypedTensor)
    ):
        return True
    if isinstance(val, list):
        return _is_native_list_elements(val)
    return False


def _is_plain_json_struct(val: Any) -> bool:
    """Return True if `val` is a JSON-serializable dict or homogeneous/nested list of primitives."""
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_plain_json_leaf_or_struct(v) for k, v in val.items())
    if isinstance(val, list):
        return _is_native_list_elements(val) or all(
            isinstance(v, (dict, list)) and _is_plain_json_struct(v) for v in val
        )
    return False


def _is_plain_json_leaf_or_struct(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, float, str, np.generic)):
        return True
    if isinstance(val, (dict, list, tuple)):
        return _is_plain_json_struct(val)
    return False


def _to_json_plain(val: Any) -> Any:
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, dict):
        return {k: _to_json_plain(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_plain(v) for v in val]
    return val


def _extract_existing_pytree_codecs(
    existing_pytree: str, columns: list[dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    if not existing_pytree or existing_pytree == "{}":
        return {}
    try:
        doc = json.loads(existing_pytree)
    except (ValueError, TypeError):
        return {}
    if not isinstance(doc, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    legacy = doc.get("codecs")
    if isinstance(legacy, dict):
        for k, v in legacy.items():
            if isinstance(v, dict):
                out[str(k)] = v
    if columns is not None:
        active_names: list[str] = []
        uuid_by_name: dict[str, str] = {}
        for c in columns:
            if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) != 0:
                continue
            cname = str(c["name"])
            active_names.append(cname)
            cu = c.get("column_uuid")
            if cu:
                uuid_by_name[cname] = bytes(cu).hex()
        out.update(resolve_column_codecs(doc, active_names, uuid_by_name or None))
    else:
        cdict = doc.get("col_codecs")
        if isinstance(cdict, dict):
            for k, v in cdict.items():
                if isinstance(v, dict):
                    out[str(k)] = v
    return out


def _extract_existing_pytree_codec_names(existing_pytree: str, columns: list[dict[str, Any]] | None = None) -> set[str]:
    return set(_extract_existing_pytree_codecs(existing_pytree, columns).keys())


@functools.lru_cache(maxsize=8)
def _fp8_inverse_tables(
    type_id: int,
) -> tuple[dict[int, int], np.ndarray, np.ndarray, int, int | None, int | None]:
    """Build exact u32->byte inverse map + sorted finite LUT entries for FP8 float32 re-encoding."""
    lut = _fp8_lut(type_id)
    lut_u32 = lut.view(np.uint32)
    exact_u32_to_byte: dict[int, int] = {}
    finite_vals: list[float] = []
    finite_bytes: list[int] = []
    nan_byte = 0x7F
    pos_inf_byte: int | None = None
    neg_inf_byte: int | None = None
    for b in range(256):
        fv = float(lut[b])
        if np.isnan(fv):
            nan_byte = b
        elif np.isposinf(fv):
            if pos_inf_byte is None:
                pos_inf_byte = b
        elif np.isneginf(fv):
            if neg_inf_byte is None:
                neg_inf_byte = b
        else:
            u = int(lut_u32[b])
            if u not in exact_u32_to_byte:
                exact_u32_to_byte[u] = b
            finite_vals.append(fv)
            finite_bytes.append(b)
    return (
        exact_u32_to_byte,
        np.asarray(finite_vals, dtype=np.float32),
        np.asarray(finite_bytes, dtype=np.uint8),
        nan_byte,
        pos_inf_byte,
        neg_inf_byte,
    )


def _f32_to_fp8_bytes(type_id: int, arr: np.ndarray) -> bytes:
    """Encode float32 array to FP8 raw bytes (exact bit-for-bit inverse for decoded values, nearest finite else)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4").ravel()
    u32 = f32.view("<u4")
    exact_map, finite_vals, finite_bytes, nan_byte, pos_inf_byte, neg_inf_byte = _fp8_inverse_tables(type_id)
    out = bytearray(len(f32))
    for i in range(len(f32)):
        u = int(u32[i])
        b = exact_map.get(u)
        if b is not None:
            out[i] = b
            continue
        fv = float(f32[i])
        if np.isnan(fv):
            out[i] = nan_byte
        elif np.isposinf(fv):
            out[i] = pos_inf_byte if pos_inf_byte is not None else int(finite_bytes[int(np.argmax(finite_vals))])
        elif np.isneginf(fv):
            out[i] = neg_inf_byte if neg_inf_byte is not None else int(finite_bytes[int(np.argmin(finite_vals))])
        else:
            idx = int(np.argmin(np.abs(finite_vals - np.float32(fv))))
            out[i] = int(finite_bytes[idx])
    return bytes(out)


def _f32_to_bf16_rne_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    is_nan = (u32 & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    if bool(np.any(is_nan)):
        bf16 = np.where(is_nan, np.uint16(0x7FC0), bf16).astype("<u2")
    return bf16.tobytes()


def _preserve_existing_col_dtypes(
    batch: dict[str, Any],
    active_cols: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Preserve narrow scalar, BF16, and FP8 dtypes when values fit; returns timestamp overrides."""
    from litdata.ldv2.types import (
        TYPE_BF16,
        TYPE_FIXED_TENSOR,
        TYPE_FP8_E4M3FN,
        TYPE_FP8_E4M3FNUZ,
        TYPE_FP8_E5M2,
        TYPE_FP8_E5M2FNUZ,
        TYPE_FP8_E8M0,
        TYPE_VAR_TENSOR,
        RawTypedTensor,
    )

    fp8_raw_types = (
        TYPE_FP8_E4M3FN,
        TYPE_FP8_E5M2,
        TYPE_FP8_E4M3FNUZ,
        TYPE_FP8_E5M2FNUZ,
        TYPE_FP8_E8M0,
    )
    ts_overrides: dict[str, int] = {}
    for cname, vals in list(batch.items()):
        cmeta = active_cols.get(cname)
        if cmeta is None:
            continue
        tid = int(cmeta["logical_type_id"])
        edid = int(cmeta.get("elem_dtype_id", 0))
        if tid in (TYPE_TIMESTAMP_US, TYPE_TIMESTAMP_NS):
            ts_overrides[cname] = tid
            continue
        if tid == TYPE_BF16:
            if isinstance(vals, np.ndarray) and vals.ndim == 1 and vals.dtype == np.float32:
                raw_all = _f32_to_bf16_rne_bytes(vals)
                batch[cname] = [
                    RawTypedTensor(elem_dtype_id=TYPE_BF16, shape=(), raw_bytes=raw_all[i * 2 : (i + 1) * 2])
                    for i in range(len(vals))
                ]
            elif isinstance(vals, list):
                non_null = [v for v in vals if v is not None]
                if non_null and all(
                    isinstance(v, (RawTypedTensor, int, float, np.integer, np.floating))
                    and not isinstance(v, (bool, np.bool_))
                    for v in non_null
                ):
                    out_bf: list[Any] = []
                    for v in vals:
                        if v is None or isinstance(v, RawTypedTensor):
                            out_bf.append(v)
                        else:
                            rb = _f32_to_bf16_rne_bytes(np.array([float(v)], dtype="<f4"))
                            out_bf.append(RawTypedTensor(elem_dtype_id=TYPE_BF16, shape=(), raw_bytes=rb))
                    batch[cname] = out_bf
            continue
        if tid in fp8_raw_types:
            if isinstance(vals, np.ndarray) and vals.ndim == 1 and vals.dtype == np.uint8:
                raw_u8 = np.ascontiguousarray(vals, dtype=np.uint8).tobytes()
                batch[cname] = [
                    RawTypedTensor(elem_dtype_id=tid, shape=(), raw_bytes=raw_u8[i : i + 1]) for i in range(len(vals))
                ]
            elif isinstance(vals, np.ndarray) and vals.ndim == 1 and vals.dtype.kind == "f":
                raw_fp8 = _f32_to_fp8_bytes(tid, vals)
                batch[cname] = [
                    RawTypedTensor(elem_dtype_id=tid, shape=(), raw_bytes=raw_fp8[i : i + 1]) for i in range(len(vals))
                ]
            elif isinstance(vals, list):
                non_null = [v for v in vals if v is not None]
                if non_null and all(
                    isinstance(v, (RawTypedTensor, int, float, np.integer, np.floating))
                    and not isinstance(v, (bool, np.bool_))
                    for v in non_null
                ):
                    has_float = any(isinstance(v, (float, np.floating)) for v in non_null)
                    all_u8_int = not has_float and all(
                        isinstance(v, RawTypedTensor) or (0 <= int(v) <= 255) for v in non_null
                    )
                    out_fp8: list[Any] = []
                    for v in vals:
                        if v is None or isinstance(v, RawTypedTensor):
                            out_fp8.append(v)
                        elif all_u8_int:
                            out_fp8.append(RawTypedTensor(elem_dtype_id=tid, shape=(), raw_bytes=bytes([int(v)])))
                        else:
                            rb = _f32_to_fp8_bytes(tid, np.array([float(v)], dtype="<f4"))
                            out_fp8.append(RawTypedTensor(elem_dtype_id=tid, shape=(), raw_bytes=rb))
                    batch[cname] = out_fp8
            continue
        if tid == TYPE_FIXED_TENSOR and edid in _SUB_BYTE_4BIT_TYPES:
            logical_shape = tuple(int(d) for d in (cmeta.get("shape") or []))
            row_bytes = (int(np.prod(logical_shape)) + 1) // 2 if logical_shape else 1
            if (
                isinstance(vals, np.ndarray)
                and vals.ndim == 2
                and vals.dtype == np.uint8
                and vals.shape[1] == row_bytes
            ):
                raw_all = np.ascontiguousarray(vals, dtype=np.uint8).tobytes()
                batch[cname] = [
                    RawTypedTensor(
                        elem_dtype_id=edid,
                        shape=logical_shape,
                        raw_bytes=raw_all[i * row_bytes : (i + 1) * row_bytes],
                    )
                    for i in range(vals.shape[0])
                ]
            elif isinstance(vals, list):
                non_null = [v for v in vals if v is not None]
                if non_null and all(isinstance(v, (RawTypedTensor, np.ndarray)) for v in non_null):
                    out_sb: list[Any] = []
                    ok = True
                    for v in vals:
                        if v is None or isinstance(v, RawTypedTensor):
                            out_sb.append(v)
                        elif v.dtype == np.uint8 and v.nbytes == row_bytes:
                            out_sb.append(
                                RawTypedTensor(
                                    elem_dtype_id=edid,
                                    shape=logical_shape,
                                    raw_bytes=np.ascontiguousarray(v, dtype=np.uint8).tobytes(),
                                )
                            )
                        else:
                            ok = False
                            break
                    if ok:
                        batch[cname] = out_sb
            continue
        if tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and (edid == TYPE_BF16 or edid in fp8_raw_types):
            if isinstance(vals, np.ndarray) and vals.ndim >= 2:
                if edid == TYPE_BF16 and vals.dtype == np.float32:
                    row_shape = tuple(int(d) for d in vals.shape[1:])
                    row_bytes = int(np.prod(row_shape)) * 2 if row_shape else 2
                    raw_all = _f32_to_bf16_rne_bytes(vals)
                    batch[cname] = [
                        RawTypedTensor(
                            elem_dtype_id=TYPE_BF16,
                            shape=row_shape,
                            raw_bytes=raw_all[i * row_bytes : (i + 1) * row_bytes],
                        )
                        for i in range(vals.shape[0])
                    ]
                elif edid in fp8_raw_types and vals.dtype == np.uint8:
                    row_shape = tuple(int(d) for d in vals.shape[1:])
                    row_bytes = int(np.prod(row_shape)) if row_shape else 1
                    raw_all = np.ascontiguousarray(vals, dtype=np.uint8).tobytes()
                    batch[cname] = [
                        RawTypedTensor(
                            elem_dtype_id=edid,
                            shape=row_shape,
                            raw_bytes=raw_all[i * row_bytes : (i + 1) * row_bytes],
                        )
                        for i in range(vals.shape[0])
                    ]
            elif isinstance(vals, list):
                non_null = [v for v in vals if v is not None]
                if non_null and all(isinstance(v, (RawTypedTensor, np.ndarray)) for v in non_null):
                    out_t: list[Any] = []
                    ok = True
                    for v in vals:
                        if v is None or isinstance(v, RawTypedTensor):
                            out_t.append(v)
                        elif edid == TYPE_BF16 and v.dtype == np.float32:
                            out_t.append(
                                RawTypedTensor(
                                    elem_dtype_id=TYPE_BF16,
                                    shape=tuple(int(d) for d in v.shape),
                                    raw_bytes=_f32_to_bf16_rne_bytes(v),
                                )
                            )
                        elif edid in fp8_raw_types and v.dtype == np.uint8:
                            out_t.append(
                                RawTypedTensor(
                                    elem_dtype_id=edid,
                                    shape=tuple(int(d) for d in v.shape),
                                    raw_bytes=np.ascontiguousarray(v, dtype=np.uint8).tobytes(),
                                )
                            )
                        else:
                            ok = False
                            break
                    if ok:
                        batch[cname] = out_t
            continue
        if tid not in (
            TYPE_I8,
            TYPE_I16,
            TYPE_I32,
            TYPE_U8,
            TYPE_U16,
            TYPE_U32,
            TYPE_U64,
            TYPE_F16,
            TYPE_F32,
            TYPE_COMPLEX64,
        ):
            continue
        if isinstance(vals, np.ndarray):
            continue
        if not isinstance(vals, list):
            continue
        non_null = [v for v in vals if v is not None]
        if not non_null:
            continue
        np_dt = _TYPE_ID_TO_NP_DTYPE.get(tid)
        if np_dt is None:
            continue
        if tid == TYPE_COMPLEX64:
            if all(
                isinstance(v, (int, float, complex, np.integer, np.floating, np.complexfloating))
                and not isinstance(v, (bool, np.bool_))
                for v in non_null
            ):
                fmax = float(np.finfo(np.float32).max)
                fits = True
                for v in non_null:
                    try:
                        cv = complex(v)
                    except OverflowError:
                        fits = False
                        break
                    if (np.isfinite(cv.real) and abs(cv.real) > fmax) or (np.isfinite(cv.imag) and abs(cv.imag) > fmax):
                        fits = False
                        break
                if fits:
                    batch[cname] = [None if v is None else np.complex64(v) for v in vals]
        elif tid in (TYPE_F16, TYPE_F32):
            if all(
                isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
                for v in non_null
            ):
                fmax = float(np.finfo(np_dt).max)
                fits = True
                for v in non_null:
                    try:
                        fv = float(v)
                    except OverflowError:
                        fits = False
                        break
                    if np.isfinite(fv) and abs(fv) > fmax:
                        fits = False
                        break
                if fits:
                    batch[cname] = [None if v is None else np_dt.type(v) for v in vals]
        else:
            if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in non_null):
                iinfo = np.iinfo(np_dt)
                if all(int(iinfo.min) <= int(v) <= int(iinfo.max) for v in non_null):
                    batch[cname] = [None if v is None else np_dt.type(int(v)) for v in vals]
    return ts_overrides


def _apply_ts_overrides(
    rust_cols: list[dict[str, Any]],
    sdescs: list[dict[str, Any]],
    ts_overrides: dict[str, int],
) -> None:
    if not ts_overrides:
        return
    for rc in rust_cols:
        cname = rc.get("name")
        if cname in ts_overrides and rc.get("kind") == "scalar" and int(rc.get("logical_type_id", 0)) == TYPE_I64:
            rc["logical_type_id"] = ts_overrides[cname]
    for sd in sdescs:
        cname = sd.get("name")
        if cname in ts_overrides and int(sd.get("logical_type_id", 0)) == TYPE_I64:
            sd["logical_type_id"] = ts_overrides[cname]


def _normalize_single_value_for_v2(
    col_name: str,
    val: Any,
    *,
    ser_map_cache: list[dict[str, Any] | None],
    pytree_codecs_out: dict[str, dict[str, Any]],
    col_meta: dict[str, Any] | None = None,
    existing_pytree_codecs: set[str] | None = None,
    existing_pytree_codec_map: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Convert a single non-native value (e.g. `torch.Tensor`, `ld.Image`, `PIL.Image`) to LDV2 storage."""
    existing_codec = existing_pytree_codec_map.get(col_name) if existing_pytree_codec_map else None
    if existing_codec is not None and existing_codec.get("kind") == "tagged":
        if val is None:
            return None
        ser_map = ser_map_cache[0]
        if ser_map is None:
            from litdata.streaming.serializers import _get_serializers

            ser_map = _get_serializers(None)
            ser_map_cache[0] = ser_map
        pytree_codecs_out[col_name] = {"kind": "tagged"}
        return _serialize_one_tagged(val, ser_map)

    is_resolved_utf8 = (
        col_meta is not None
        and int(col_meta.get("logical_type_id", 0)) == TYPE_UTF8
        and (int(col_meta.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0
    )
    if (
        isinstance(val, (dict, list, tuple))
        and _is_plain_json_struct(val)
        and is_resolved_utf8
        and (existing_pytree_codecs is None or col_name not in existing_pytree_codecs)
    ):
        return json.dumps(_to_json_plain(val))
    if _is_native_scalar_or_array(val):
        return val
    if (
        isinstance(val, (dict, list, tuple))
        and _is_plain_json_struct(val)
        and col_meta is None
        and (existing_pytree_codecs is None or col_name not in existing_pytree_codecs)
    ):
        return json.dumps(_to_json_plain(val))
    ser_map = ser_map_cache[0]
    if ser_map is None:
        from litdata.streaming.serializers import _get_serializers

        ser_map = _get_serializers(None)
        ser_map_cache[0] = ser_map
    packed, codec_desc = _pack_column_values([val], ser_map=ser_map, custom_serializers=[])
    if codec_desc is not None:
        pytree_codecs_out[col_name] = codec_desc
    return packed[0]


def _normalize_column_for_v2(
    col_name: str,
    values: Any,
    *,
    ser_map_cache: list[dict[str, Any] | None],
    pytree_codecs_out: dict[str, dict[str, Any]],
    col_meta: dict[str, Any] | None = None,
    existing_pytree_codecs: set[str] | None = None,
    existing_pytree_codec_map: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Convert non-native Python values (e.g. `torch.Tensor`, `ld.Image`, `PIL.Image`) into LDV2-native values."""
    existing_codec = existing_pytree_codec_map.get(col_name) if existing_pytree_codec_map else None
    if existing_codec is not None and existing_codec.get("kind") == "tagged":
        val_list = (
            values.tolist()
            if isinstance(values, np.ndarray)
            else (values if isinstance(values, list) else list(values))
        )
        if all(v is None for v in val_list):
            return val_list
        ser_map = ser_map_cache[0]
        if ser_map is None:
            from litdata.streaming.serializers import _get_serializers

            ser_map = _get_serializers(None)
            ser_map_cache[0] = ser_map
        pytree_codecs_out[col_name] = {"kind": "tagged"}
        return [None if v is None else _serialize_one_tagged(v, ser_map) for v in val_list]

    if isinstance(values, np.ndarray):
        return values
    if not isinstance(values, list):
        return values
    is_resolved_utf8 = (
        col_meta is not None
        and int(col_meta.get("logical_type_id", 0)) == TYPE_UTF8
        and (int(col_meta.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0
    )
    if (
        is_resolved_utf8
        and (existing_pytree_codecs is None or col_name not in existing_pytree_codecs)
        and all(
            v is None or isinstance(v, str) or (isinstance(v, (dict, list, tuple)) and _is_plain_json_struct(v))
            for v in values
        )
        and any(isinstance(v, (dict, list, tuple)) for v in values)
    ):
        return [None if v is None else (v if isinstance(v, str) else json.dumps(_to_json_plain(v))) for v in values]
    if all(_is_native_scalar_or_array(v) for v in values):
        return values
    if (
        col_meta is None
        and (existing_pytree_codecs is None or col_name not in existing_pytree_codecs)
        and all(
            v is None or isinstance(v, str) or (isinstance(v, (dict, list, tuple)) and _is_plain_json_struct(v))
            for v in values
        )
        and any(isinstance(v, (dict, list, tuple)) for v in values)
    ):
        return [None if v is None else (v if isinstance(v, str) else json.dumps(_to_json_plain(v))) for v in values]
    ser_map = ser_map_cache[0]
    if ser_map is None:
        from litdata.streaming.serializers import _get_serializers

        ser_map = _get_serializers(None)
        ser_map_cache[0] = ser_map
    packed, codec_desc = _pack_column_values(values, ser_map=ser_map, custom_serializers=[])
    if codec_desc is not None:
        pytree_codecs_out[col_name] = codec_desc
    return packed


def _validate_and_widen_schema(
    new_root: dict[str, Any],
    sdescs: list[dict[str, Any]],
    existing_cols_by_name: dict[str, dict[str, Any]],
) -> None:
    """Validate newly packed column descriptors against snapshot schema and apply safe widenings / nullability."""
    root_cols_by_name = {
        c["name"]: c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }
    widened_pytree_casts: list[tuple[str, str, str, int]] = []
    for sd in sdescs:
        cname = sd["name"]
        existing = existing_cols_by_name.get(cname)
        root_col = root_cols_by_name.get(cname)
        if existing is None or root_col is None:
            continue

        sd_all_null = bool(sd.get("_all_null")) or (int(sd.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) != 0
        sd_empty_list = (
            bool(sd.get("_empty_list")) or (int(sd.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST) != 0
        )
        root_flags = int(root_col["flags"])
        root_all_null = (root_flags & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) != 0
        root_empty_list = (root_flags & COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST) != 0

        if sd_all_null:
            root_col["flags"] = root_flags | COL_SCHEMA_FLAG_NULLABLE
            continue

        if root_all_null:
            # Previously all-null column receives its first concrete chunk -> adopt concrete schema!
            root_col["logical_type_id"] = int(sd["logical_type_id"])
            root_col["elem_dtype_id"] = int(sd.get("elem_dtype_id", 0))
            root_col["list_depth"] = int(sd.get("list_depth", 0))
            root_col["shape"] = list(sd.get("shape", []))
            new_flags = (root_flags & ~COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) | COL_SCHEMA_FLAG_NULLABLE
            if sd_empty_list:
                new_flags |= COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
            else:
                new_flags &= ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
            root_col["flags"] = new_flags
            continue

        if sd_empty_list:
            if int(root_col["logical_type_id"]) != TYPE_LIST or int(root_col.get("list_depth", 0)) != int(
                sd.get("list_depth", 0)
            ):
                raise SchemaEvolutionError(f"Updated column {cname!r} is incompatible with existing schema")
            if int(sd.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE:
                root_col["flags"] = root_flags | COL_SCHEMA_FLAG_NULLABLE
            continue

        b_tid = int(root_col["logical_type_id"])
        i_tid = int(sd["logical_type_id"])
        cu_raw = root_col.get("column_uuid")
        cu_hex = bytes(cu_raw).hex() if cu_raw else ""

        if root_empty_list:
            if i_tid == TYPE_LIST and int(root_col.get("list_depth", 0)) == int(sd.get("list_depth", 0)):
                root_col["elem_dtype_id"] = int(sd.get("elem_dtype_id", 0))
                root_col["shape"] = list(sd.get("shape", []))
                root_flags &= ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                if int(sd.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE:
                    root_flags |= COL_SCHEMA_FLAG_NULLABLE
                root_col["flags"] = root_flags
                continue
            raise SchemaEvolutionError(
                f"Updated column {cname!r} is incompatible with schema (expected list, got type_id={i_tid})"
            )

        def _reencode_default_for_widened_dtype(new_dtype_id: int) -> None:
            if (int(root_col.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0:
                return
            if not root_col.get("default_value_bytes"):
                return
            new_np_dt = _TYPE_ID_TO_NP_DTYPE.get(new_dtype_id)
            if new_np_dt is None:
                return
            old_dv = decode_default_value_bytes(root_col, 1)[0]
            root_col["default_value_bytes"] = list(np.asarray(old_dv, dtype=new_np_dt.newbyteorder("<")).tobytes())

        def _reconcile_elem_dtype(label: str) -> None:
            b_ed = int(root_col.get("elem_dtype_id", 0))
            i_ed = int(sd.get("elem_dtype_id", 0))
            if b_ed == i_ed:
                return
            if b_ed in SAFE_WIDENINGS.get(i_ed, set()):
                return
            if i_ed in SAFE_WIDENINGS.get(b_ed, set()):
                _reencode_default_for_widened_dtype(i_ed)
                root_col["elem_dtype_id"] = i_ed
                widened_pytree_casts.append((cname, cname, cu_hex, i_ed))
                return
            raise SchemaEvolutionError(
                f"Updated {label} column {cname!r} element dtype incompatible with schema "
                f"(expected elem_dtype_id={b_ed}, got {i_ed})"
            )

        if b_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and i_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR):
            b_shape = list(root_col.get("shape", []))
            s_shape = list(sd.get("shape", []))
            if b_shape and s_shape and len(b_shape) != len(s_shape):
                raise SchemaEvolutionError(
                    f"Updated column {cname!r} tensor rank mismatch (expected ndim={len(b_shape)}, got {len(s_shape)})"
                )
            _reconcile_elem_dtype("tensor")
            if b_tid == TYPE_FIXED_TENSOR and (i_tid == TYPE_VAR_TENSOR or b_shape != s_shape):
                if (int(root_col.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and root_col.get(
                    "default_value_bytes"
                ):
                    raise SchemaEvolutionError(
                        f"Cannot widen fixed-shape tensor column {cname!r} with a default value to variable-shape"
                    )
                root_col["logical_type_id"] = TYPE_VAR_TENSOR
                root_col["shape"] = [0] * len(b_shape or s_shape)
        elif b_tid == TYPE_LIST and i_tid == TYPE_LIST:
            b_depth = int(root_col.get("list_depth", 0))
            i_depth = int(sd.get("list_depth", 0))
            if b_depth != i_depth:
                raise SchemaEvolutionError(
                    f"Updated list column {cname!r} nesting depth mismatch (expected {b_depth}, got {i_depth})"
                )
            _reconcile_elem_dtype("list")
        elif b_tid != i_tid:
            if b_tid in SAFE_WIDENINGS.get(i_tid, set()):
                # Incoming chunk has narrower dtype that widens safely into existing schema dtype.
                pass
            elif i_tid in SAFE_WIDENINGS.get(b_tid, set()):
                # Widen schema column safely to accommodate the updated value's type.
                _reencode_default_for_widened_dtype(i_tid)
                root_col["logical_type_id"] = i_tid
                widened_pytree_casts.append((cname, cname, cu_hex, i_tid))
            else:
                raise SchemaEvolutionError(
                    f"Updated column {cname!r} is incompatible with schema (expected type_id={b_tid}, got {i_tid})"
                )

        if int(sd.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE:
            root_col["flags"] = int(root_col["flags"]) | COL_SCHEMA_FLAG_NULLABLE

    if widened_pytree_casts:
        from litdata.ldv2.branch import _apply_pytree_cast_updates

        _apply_pytree_cast_updates(new_root, widened_pytree_casts, set(root_cols_by_name.keys()))


def _write_chunk_to_store(
    store: Any,
    rel_path: str,
    rust_cols: list[dict[str, Any]],
    w_opts: dict[str, Any],
    dek: bytes | None,
    written_local_rels: list[str],
) -> dict[str, Any]:
    """Write a base or sidecar `.ld2` chunk to local or remote store and return its directory entry dict."""
    if hasattr(store, "write_and_put_chunk"):
        opts = dict(w_opts)
        if store.is_local() and hasattr(store, "sync_paths"):
            opts["sync_file"] = False
            written_local_rels.append(rel_path)
        dir_json = store.write_and_put_chunk(rel_path, rust_cols, json.dumps(opts), dek, False)
    else:
        c_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
        store.put(rel_path, c_bytes, False)
    return json.loads(dir_json)


def _write_base_chunk(
    store: Any,
    rust_cols: list[dict[str, Any]],
    nrows: int,
    *,
    enc_key_id: int | None,
    dek: bytes | None,
    pytree_spec: str,
    written_local_rels: list[str],
) -> dict[str, Any]:
    new_uuid = uuid.uuid4().hex
    w_opts: dict[str, Any] = {"num_rows": nrows, "chunk_uuid_hex": new_uuid}
    if enc_key_id is not None:
        w_opts["key_id"] = enc_key_id
    if pytree_spec and pytree_spec != "{}":
        w_opts["pytree_spec"] = pytree_spec
    rel_path = f"chunks/{new_uuid[:2]}/{new_uuid}.ld2"
    return _write_chunk_to_store(store, rel_path, rust_cols, w_opts, dek, written_local_rels)


def _write_sidecar_chunk(
    store: Any,
    rust_cols: list[dict[str, Any]],
    nrows: int,
    *,
    base_ent: dict[str, Any],
    base_snap_hash_hex: str,
    enc_key_id: int | None,
    dek: bytes | None,
    written_local_rels: list[str],
) -> dict[str, Any]:
    sidecar_uuid = uuid.uuid4().hex
    w_opts: dict[str, Any] = {
        "num_rows": nrows,
        "chunk_uuid_hex": sidecar_uuid,
        "sidecar": {
            "base_chunk_uuid_hex": base_ent["chunk_uuid_hex"],
            "base_snapshot_hash_hex": base_snap_hash_hex,
            "base_schema_fp": int(base_ent["schema_fingerprint"]),
            "base_num_rows": nrows,
        },
    }
    if enc_key_id is not None:
        w_opts["key_id"] = enc_key_id
    rel_path = f"sidecars/{sidecar_uuid[:2]}/{sidecar_uuid}.col.ld2"
    dir_obj = _write_chunk_to_store(store, rel_path, rust_cols, w_opts, dek, written_local_rels)
    slot_doc: dict[str, Any] = {
        "sidecar_uuid_hex": sidecar_uuid,
        "base_chunk_uuid_hex": base_ent["chunk_uuid_hex"],
        "footer_auth_or_blake3_hex": dir_obj.get("footer_auth_or_blake3_hex", ""),
        "schema_fingerprint": dir_obj["schema_fingerprint"],
        "chunk_bytes": dir_obj["chunk_bytes"],
        "footer_off": dir_obj["footer_off"],
        "num_rows": dir_obj["num_rows"],
        "key_id": dir_obj["key_id"],
        "footer_len": dir_obj["footer_len"],
        "footer_crc32c": dir_obj.get("footer_crc32c", 0),
        "format_major": dir_obj.get("format_major", 1),
        "file_flags": dir_obj.get("file_flags", 0),
        "spans": dir_obj["spans"],
        "zone_maps": dir_obj["zone_maps"],
    }
    if dir_obj.get("group_layouts"):
        slot_doc["group_layouts"] = dir_obj["group_layouts"]
    return slot_doc


def _encode_and_put_base_page(store: Any, entries: list[dict[str, Any]], new_ca_keys: list[str]) -> list[int]:
    max_spans = max((len(e.get("spans", [])) for e in entries), default=0)
    p_bytes, p_hash_hex = rs.ldv2_encode_base_dir_page(json.dumps(entries), max_spans > 64)
    p_path = f"pages/{p_hash_hex}.ldm"
    store.put(p_path, p_bytes, False)
    new_ca_keys.append(p_path)
    return _hex_to_uuid_list(p_hash_hex)


def _encode_and_put_sidecar_page(
    store: Any,
    layer_name: str,
    slots: list[dict[str, Any] | None],
    new_ca_keys: list[str],
) -> list[int]:
    if not any(s is not None for s in slots):
        return _ZERO_HASH
    max_spans = max((len(s.get("spans", [])) for s in slots if s is not None), default=0)
    sp_bytes, sp_hash_hex = rs.ldv2_encode_sidecar_dir_page(json.dumps(slots), max_spans > 64)
    sp_path = f"sidecar_pages/{layer_name}/{sp_hash_hex}.ldm"
    store.put(sp_path, sp_bytes, False)
    new_ca_keys.append(sp_path)
    return _hex_to_uuid_list(sp_hash_hex)


def _encode_and_put_view_page(
    store: Any,
    view_name: str,
    surviving_chunks: list[dict[str, Any]],
    has_weights: bool,
    new_ca_keys: list[str],
) -> list[int]:
    if not surviving_chunks:
        return _ZERO_HASH
    if not has_weights:
        w_codec = LDSV_WEIGHTS_F32
    else:
        first_w: float | None = None
        all_uniform = True
        for sc in surviving_chunks:
            for wv in sc.get("weights") or []:
                if first_w is None:
                    first_w = wv
                elif wv != first_w:
                    all_uniform = False
                    break
            if not all_uniform:
                break
        w_codec = LDSV_WEIGHTS_UNIFORM_F32 if all_uniform else LDSV_WEIGHTS_F32
    ldsv_bytes, ldsv_hash_hex = rs.ldv2_encode_ldsv_page(json.dumps(surviving_chunks), has_weights, w_codec)
    vp_path = f"selections/{view_name}/{ldsv_hash_hex}.lds"
    store.put(vp_path, ldsv_bytes, False)
    new_ca_keys.append(vp_path)
    return _hex_to_uuid_list(ldsv_hash_hex)


def _build_column_layout(
    snap: Snapshot,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[str, int],
    dict[int, dict[str, int]],
    dict[str, int],
]:
    """Return `(active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer)`."""
    active_cols = snap._active_columns_by_name()
    res_map = snap._resolution_by_logical_id()
    layers_by_id = snap._sidecar_layer_by_id()
    base_col_ids: dict[str, int] = {}
    sidecar_col_ids_by_layer: dict[int, dict[str, int]] = {lid: {} for lid in layers_by_id}
    col_layer: dict[str, int] = {}

    for cname, cmeta in active_cols.items():
        res = res_map[int(cmeta["logical_column_id"])]
        lid = int(res["layer_id"])
        flid = int(res["file_local_column_id"])
        col_layer[cname] = lid
        if lid == 0:
            base_col_ids[cname] = flid
        else:
            sidecar_col_ids_by_layer.setdefault(lid, {})[cname] = flid
            if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                res.get("fallback_layer_id", 0)
            ) == 0:
                base_col_ids.setdefault(cname, int(res.get("fallback_file_local_column_id", 0)))

    return active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer


def _can_prune_chunk_for_expr(
    expr: ColumnExpr,
    p_idx: int,
    slot_idx: int,
    ent: dict[str, Any],
    base_snap: Snapshot,
    active_cols: dict[str, dict[str, Any]],
    res_map: dict[int, dict[str, Any]],
    layers_by_id: dict[int, dict[str, Any]],
    flid_to_base_name: dict[int, str],
    sidecar_flid_to_name: dict[int, dict[int, str]],
    referenced_sidecar_layers: set[int],
    where_ref_cols: set[str],
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> bool:
    zm_by_name: dict[str, dict[str, Any]] = {}
    sparse_fallback_zms: dict[str, dict[str, Any] | None] = {}
    base_zm_by_flid = {int(zm["column_id"]): zm for zm in ent.get("zone_maps", [])}
    for flid, zm in base_zm_by_flid.items():
        bname = flid_to_base_name.get(flid)
        if bname is not None:
            zm_by_name[bname] = zm
    for lid in referenced_sidecar_layers:
        layer = layers_by_id.get(lid)
        if layer is None:
            continue
        ck = (lid, p_idx)
        if ck not in sidecar_cache:
            sidecar_cache[ck] = base_snap._load_sidecar_page(layer, p_idx)
        slots = sidecar_cache[ck]
        slot = slots[slot_idx] if slot_idx < len(slots) else None
        if slot is not None:
            is_sparse = (int(slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0
            s_map = sidecar_flid_to_name.get(lid, {})
            for zm in slot.get("zone_maps", []):
                sname = s_map.get(int(zm["column_id"]))
                if sname is not None:
                    zm_by_name[sname] = zm
                    if is_sparse and sname in where_ref_cols:
                        cmeta = active_cols[sname]
                        res = res_map[int(cmeta["logical_column_id"])]
                        fb_zm = (
                            base_zm_by_flid.get(int(res.get("fallback_file_local_column_id", 0)))
                            if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
                            and int(res.get("fallback_layer_id", 0)) == 0
                            else None
                        )
                        sparse_fallback_zms[sname] = fb_zm
        else:
            for sname in sidecar_flid_to_name.get(lid, {}).values():
                if sname not in where_ref_cols:
                    continue
                cmeta = active_cols[sname]
                res = res_map[int(cmeta["logical_column_id"])]
                if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0:
                    if int(res.get("fallback_layer_id", 0)) == 0:
                        fb_zm = base_zm_by_flid.get(int(res.get("fallback_file_local_column_id", 0)))
                        if fb_zm is not None:
                            zm_by_name[sname] = fb_zm
                elif (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                    def_zm = default_value_to_zone_map(cmeta)
                    if def_zm is not None:
                        zm_by_name[sname] = def_zm

    if not zm_by_name:
        return False
    if not sparse_fallback_zms:
        return bool(expr.zone_map_can_prune(zm_by_name, rs.ldv2_zone_map_can_prune))
    # For a sparse row-patch overlay, rows come from EITHER the sparse patch OR the base fallback;
    # only prune if BOTH the sparse patch ZoneMap and the base fallback ZoneMap prune the predicate.
    if len(sparse_fallback_zms) > 1 or any(fb is None for fb in sparse_fallback_zms.values()):
        return False
    if not expr.zone_map_can_prune(zm_by_name, rs.ldv2_zone_map_can_prune):
        return False
    zm_base_view = dict(zm_by_name)
    for sname, fb_zm in sparse_fallback_zms.items():
        assert fb_zm is not None
        zm_base_view[sname] = fb_zm
    return bool(expr.zone_map_can_prune(zm_base_view, rs.ldv2_zone_map_can_prune))


def _prepare_zonemap_maps(
    active_cols: dict[str, dict[str, Any]],
    res_map: dict[int, dict[str, Any]],
    where_ref_cols: set[str],
) -> tuple[dict[int, str], dict[int, dict[int, str]], set[int]]:
    flid_to_base_name: dict[int, str] = {}
    sidecar_flid_to_name: dict[int, dict[int, str]] = {}
    referenced_sidecar_layers: set[int] = set()
    for cname, cmeta in active_cols.items():
        res = res_map[int(cmeta["logical_column_id"])]
        lid = int(res["layer_id"])
        flid = int(res["file_local_column_id"])
        if lid == 0:
            flid_to_base_name[flid] = cname
        else:
            sidecar_flid_to_name.setdefault(lid, {})[flid] = cname
            if cname in where_ref_cols:
                referenced_sidecar_layers.add(lid)
    return flid_to_base_name, sidecar_flid_to_name, referenced_sidecar_layers


def _locate_global_indices(
    base_snap: Snapshot,
    raw_indices: Iterable[int],
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Map logical global row indices to `{(p_idx, slot_idx): [(physical_local_idx, global_idx), ...]}`."""
    total_rows = base_snap.total_rows
    normalized: list[int] = []
    for raw_idx in raw_indices:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, np.integer)):
            raise TypeError(f"Row index must be an integer, got {type(raw_idx).__name__}")
        g_idx = int(raw_idx)
        if g_idx < 0:
            g_idx += total_rows
        if g_idx < 0 or g_idx >= total_rows:
            raise IndexError(f"Row index {raw_idx} out of range for dataset with {total_rows} rows")
        normalized.append(g_idx)

    if not normalized:
        return {}

    by_chunk: dict[tuple[int, int], list[tuple[int, int]]] = {}
    if base_snap._has_active_deletions():
        dv = base_snap._root["deletion_vector"]
        base_prefix = [int(x) for x in base_snap._root["base_pages"]["page_row_prefix"]]
        del_prefix = [int(x) for x in dv["del_page_row_prefix"]]
        live_prefix = [b - d for b, d in zip(base_prefix, del_prefix)]
        wanted_by_page: dict[int, list[int]] = {}
        for g in normalized:
            p_idx = bisect.bisect_right(live_prefix, g) - 1
            wanted_by_page.setdefault(p_idx, []).append(g)
        for p_idx, page_wanted in wanted_by_page.items():
            entries = base_snap._load_base_page(p_idx)
            base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
            del_page = base_snap._load_deletion_page_native(p_idx, base_rows)
            cursor = live_prefix[p_idx]
            chunk_live_offsets = [cursor]
            chunk_info: list[tuple[int, dict[str, Any], int]] = []
            for slot_idx, ent in enumerate(entries):
                nrows = int(ent["num_rows"])
                del_cnt = del_page.chunk_count(ent["chunk_uuid_hex"]) if del_page is not None else 0
                live_n = nrows - del_cnt
                if live_n <= 0:
                    continue
                chunk_info.append((slot_idx, ent, del_cnt))
                cursor += live_n
                chunk_live_offsets.append(cursor)
            surv_cache: dict[int, np.ndarray] = {}
            for g in page_wanted:
                ci = bisect.bisect_right(chunk_live_offsets, g) - 1
                slot_idx, ent, del_cnt = chunk_info[ci]
                rel = g - chunk_live_offsets[ci]
                if del_cnt == 0 or del_page is None:
                    phys_r = rel
                else:
                    surv = surv_cache.get(ci)
                    if surv is None:
                        nrows = int(ent["num_rows"])
                        del_buf = del_page.chunk_bitmap_rows_u32(ent["chunk_uuid_hex"])
                        mask = np.ones(nrows, dtype=np.bool_)
                        if del_buf is not None:
                            del_arr = np.frombuffer(del_buf, dtype=np.uint32)
                            if del_arr.size > 0:
                                mask[del_arr] = False
                        surv = np.flatnonzero(mask)
                        surv_cache[ci] = surv
                    phys_r = int(surv[rel])
                by_chunk.setdefault((p_idx, slot_idx), []).append((phys_r, g))
        return by_chunk

    prefix = [int(x) for x in base_snap._root["base_pages"]["page_row_prefix"]]
    for g_idx in normalized:
        p_idx = bisect.bisect_right(prefix, g_idx) - 1
        page_local = g_idx - prefix[p_idx]
        _entries, c_offsets = base_snap._base_page_chunk_offsets(p_idx)
        slot_idx = bisect.bisect_right(c_offsets, page_local) - 1
        local_idx = page_local - c_offsets[slot_idx]
        by_chunk.setdefault((p_idx, slot_idx), []).append((local_idx, g_idx))
    return by_chunk


def _slice_column(col_vals: Any, keep_indices: list[int]) -> Any:
    if isinstance(col_vals, np.ndarray):
        return col_vals[keep_indices]
    return [col_vals[i] for i in keep_indices]


def _extract_row_val(col_vals: Any, idx: int) -> Any:
    if isinstance(col_vals, np.ndarray) and col_vals.ndim == 0:
        return col_vals.item()
    v = col_vals[idx]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _patch_column_values(
    col_vals: Any,
    nrows: int,
    row_patches: dict[int, Any],
    *,
    col_meta: dict[str, Any] | None = None,
) -> Any:
    """Apply `{local_idx: new_value}` patches to a column while preserving narrow NumPy & RawTypedTensor dtypes."""
    from litdata.ldv2.types import (
        TYPE_BF16,
        RawTypedTensor,
        _decode_fp8_array,
    )

    col_tid = int(col_meta["logical_type_id"]) if col_meta is not None else 0
    col_edid = int(col_meta.get("elem_dtype_id", 0)) if col_meta is not None else 0
    col_is_tensor = col_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR)
    col_effective_dtype = col_edid if col_is_tensor else col_tid

    raw_patch_sample = next((v for v in row_patches.values() if isinstance(v, RawTypedTensor)), None)
    if raw_patch_sample is not None:
        target_edid = int(raw_patch_sample.elem_dtype_id)
        if col_meta is None or col_effective_dtype == target_edid:
            # Column natively stores `target_edid`: preserve RawTypedTensor homogeneity during Python CoW!
            logical_shape = tuple(int(d) for d in (col_meta.get("shape") or [])) if col_meta is not None else ()
            sb_row_bytes = (int(np.prod(logical_shape)) + 1) // 2 if logical_shape else 1
            out_raw: list[Any] = []
            for i in range(nrows):
                if i in row_patches:
                    out_raw.append(row_patches[i])
                    continue
                cell = col_vals[i]
                if cell is None or isinstance(cell, RawTypedTensor):
                    out_raw.append(cell)
                elif isinstance(cell, np.ndarray):
                    cell_shape = tuple(int(d) for d in cell.shape)
                    if target_edid == TYPE_BF16 and cell.dtype == np.float32:
                        raw_b = _f32_to_bf16_rne_bytes(cell)
                        out_raw.append(RawTypedTensor(elem_dtype_id=target_edid, shape=cell_shape, raw_bytes=raw_b))
                    elif target_edid in _FP8_RAW_BYTE_TYPES and cell.dtype == np.uint8:
                        raw_b = np.ascontiguousarray(cell, dtype=np.uint8).tobytes()
                        out_raw.append(RawTypedTensor(elem_dtype_id=target_edid, shape=cell_shape, raw_bytes=raw_b))
                    elif (
                        target_edid in _SUB_BYTE_4BIT_TYPES
                        and col_tid == TYPE_FIXED_TENSOR
                        and cell.dtype == np.uint8
                        and cell.nbytes == sb_row_bytes
                    ):
                        raw_b = np.ascontiguousarray(cell, dtype=np.uint8).tobytes()
                        out_raw.append(RawTypedTensor(elem_dtype_id=target_edid, shape=logical_shape, raw_bytes=raw_b))
                    else:
                        out_raw.append(cell)
                elif (
                    target_edid == TYPE_BF16
                    and isinstance(cell, (int, float, np.integer, np.floating))
                    and not isinstance(cell, (bool, np.bool_))
                ):
                    rb = _f32_to_bf16_rne_bytes(np.array([float(cell)], dtype="<f4"))
                    out_raw.append(RawTypedTensor(elem_dtype_id=TYPE_BF16, shape=(), raw_bytes=rb))
                elif target_edid in _FP8_RAW_BYTE_TYPES and isinstance(cell, (float, np.floating)):
                    rb = _f32_to_fp8_bytes(target_edid, np.array([float(cell)], dtype="<f4"))
                    out_raw.append(RawTypedTensor(elem_dtype_id=target_edid, shape=(), raw_bytes=rb))
                else:
                    out_raw.append(cell)
            return out_raw
        if col_effective_dtype in SAFE_WIDENINGS.get(target_edid, set()):
            # Column is already a wider dtype (e.g. float32/float64) and patch is narrower RawTypedTensor
            # (e.g. torch.bfloat16): upcast ONLY the patched cell(s) instead of downcasting untouched rows!
            target_np_dt = _TYPE_ID_TO_NP_DTYPE.get(col_effective_dtype)
            if target_np_dt is not None:
                upgraded_patches: dict[int, Any] = {}
                for li, pv in row_patches.items():
                    if isinstance(pv, RawTypedTensor) and col_effective_dtype in SAFE_WIDENINGS.get(
                        int(pv.elem_dtype_id), set()
                    ):
                        dec = _decode_fixed_array(int(pv.elem_dtype_id), pv.raw_bytes)
                        if int(pv.elem_dtype_id) in _FP8_RAW_BYTE_TYPES:
                            dec = _decode_fp8_array(int(pv.elem_dtype_id), dec)
                        dec = dec.astype(target_np_dt, copy=False)
                        if pv.shape:
                            upgraded_patches[li] = dec.reshape(pv.shape)
                        else:
                            upgraded_patches[li] = target_np_dt.type(dec[0])
                    else:
                        upgraded_patches[li] = pv
                row_patches = upgraded_patches

    if isinstance(col_vals, np.ndarray) and col_vals.ndim == 1 and col_vals.dtype.kind in ("i", "u", "f", "c", "b"):
        dt = col_vals.dtype
        can_keep_dtype = True
        if dt.kind in ("i", "u"):
            info = np.iinfo(dt)
            for new_v in row_patches.values():
                if not isinstance(new_v, (int, np.integer)) or isinstance(new_v, bool):
                    can_keep_dtype = False
                    break
                iv = int(new_v)
                if iv < int(info.min) or iv > int(info.max):
                    can_keep_dtype = False
                    break
        elif dt.kind == "f":
            fmax = float(np.finfo(dt).max)
            for new_v in row_patches.values():
                if not isinstance(new_v, (int, float, np.integer, np.floating)) or isinstance(new_v, bool):
                    can_keep_dtype = False
                    break
                try:
                    fv = float(new_v)
                except OverflowError:
                    can_keep_dtype = False
                    break
                if np.isfinite(fv) and abs(fv) > fmax:
                    can_keep_dtype = False
                    break
        elif dt.kind == "c":
            c_fmax = float(np.finfo(np.float32).max) if dt == np.complex64 else float(np.finfo(np.float64).max)
            for new_v in row_patches.values():
                if not isinstance(
                    new_v, (int, float, complex, np.integer, np.floating, np.complexfloating)
                ) or isinstance(new_v, (bool, np.bool_)):
                    can_keep_dtype = False
                    break
                try:
                    cv = complex(new_v)
                except OverflowError:
                    can_keep_dtype = False
                    break
                if (np.isfinite(cv.real) and abs(cv.real) > c_fmax) or (np.isfinite(cv.imag) and abs(cv.imag) > c_fmax):
                    can_keep_dtype = False
                    break
        elif dt.kind == "b":
            for new_v in row_patches.values():
                if not isinstance(new_v, (bool, np.bool_)):
                    can_keep_dtype = False
                    break
        if can_keep_dtype:
            out_arr = np.array(col_vals, copy=True)
            for local_i, new_v in row_patches.items():
                out_arr[local_i] = new_v
            return out_arr

    if isinstance(col_vals, np.ndarray):
        if col_vals.ndim == 1:
            out_list: list[Any] = col_vals.tolist()
        else:
            out_list = [col_vals[i] for i in range(nrows)]
    else:
        out_list = list(col_vals)
    for local_i, new_v in row_patches.items():
        out_list[local_i] = new_v
    return out_list


def _merge_pytree_updates(
    existing_pytree: str,
    new_codecs: dict[str, dict[str, Any]],
    columns: list[dict[str, Any]],
    *,
    pre_existing_resolved_cols: set[str] | None = None,
) -> str:
    if not new_codecs:
        return existing_pytree
    spec: dict[str, Any]
    if existing_pytree and existing_pytree != "{}":
        parsed = json.loads(existing_pytree)
        spec = dict(parsed) if isinstance(parsed, dict) else {"v": 1, "kind": "dict", "col_codecs": {}}
    else:
        spec = {"v": 1, "kind": "dict", "col_codecs": {}}
    spec.setdefault("v", 1)
    spec.setdefault("kind", "dict")
    raw_codecs = spec.get("col_codecs")
    codecs_map: dict[str, Any] = dict(raw_codecs) if isinstance(raw_codecs, Mapping) else {}
    raw_by_uuid = spec.get("col_codecs_by_uuid")
    by_uuid_map: dict[str, Any] | None = dict(raw_by_uuid) if isinstance(raw_by_uuid, Mapping) else None

    existing_resolved = _extract_existing_pytree_codecs(existing_pytree, columns)
    uuid_by_name: dict[str, str] = {}
    for c in columns:
        if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c.get("column_uuid"):
            uuid_by_name[str(c["name"])] = bytes(c["column_uuid"]).hex()

    for cname, new_c in new_codecs.items():
        old_c = existing_resolved.get(cname)
        if old_c is not None:
            merged_c = _merge_col_codecs(old_c, new_c)
            if merged_c is None:
                raise SchemaEvolutionError(
                    f"Incompatible pytree codec update for column {cname!r}: existing={old_c!r}, incoming={new_c!r}"
                )
            final_c = merged_c
        else:
            if (
                pre_existing_resolved_cols is not None
                and cname in pre_existing_resolved_cols
                and new_c.get("kind") in ("media", "tagged")
            ):
                raise SchemaEvolutionError(
                    f"Cannot attach {new_c.get('kind')!r} codec to already-resolved raw column {cname!r}"
                )
            final_c = new_c
        codecs_map[cname] = final_c
        if by_uuid_map is not None:
            cu_hex = uuid_by_name.get(cname)
            if cu_hex:
                by_uuid_map[cu_hex] = final_c

    spec["col_codecs"] = codecs_map
    if by_uuid_map is not None:
        spec["col_codecs_by_uuid"] = by_uuid_map
    spec_json = json.dumps(spec, separators=(",", ":"), sort_keys=True)
    return bind_pytree_spec_column_uuids(spec_json, columns)


def _sync_selection_views_cow(
    store: Any,
    base_snap: Snapshot,
    new_root: dict[str, Any],
    *,
    touched_pages_base_entries: dict[int, list[dict[str, Any]]],
    chunk_remap_by_page: dict[int, dict[str, tuple[str | None, dict[int, int] | None]]],
    dropped_pages: set[int],
    appended_page_count: int,
    new_ca_keys: list[str],
) -> None:
    """Synchronize all selection views (`LDSV`) after CoW updates, deletes, or appended pages."""
    views = new_root.get("selection_views") or []
    if not views:
        return

    old_num_pages = len(base_snap._root["base_pages"]["page_hashes"])
    for v_entry in views:
        vname = str(v_entry["view_name"])
        old_hashes = list(v_entry["view_page_hashes"])
        old_vrp = [int(x) for x in v_entry["view_page_row_prefix"]]
        old_vwp = [float(x) for x in v_entry["view_page_weight_prefix"]]

        new_hashes: list[list[int]] = []
        new_vrp: list[int] = [0]
        new_vwp: list[float] = [0.0]

        for p_idx in range(old_num_pages):
            if p_idx in dropped_pages:
                continue
            h_hex = _uuid_list_to_hex(old_hashes[p_idx])
            if p_idx not in chunk_remap_by_page or h_hex == _ZERO_HASH_HEX:
                page_rows = old_vrp[p_idx + 1] - old_vrp[p_idx]
                page_w = old_vwp[p_idx + 1] - old_vwp[p_idx]
                new_hashes.append(old_hashes[p_idx])
                new_vrp.append(new_vrp[-1] + page_rows)
                new_vwp.append(new_vwp[-1] + page_w)
                continue

            old_entries = base_snap._load_base_page(p_idx)
            old_base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in old_entries}
            v_chunks_by_uuid = base_snap._load_view_page(v_entry, p_idx, old_base_rows)
            remap = chunk_remap_by_page[p_idx]

            # Detect whether this view page carries explicit weights
            has_weights = any(vc.get("weights") is not None for vc in v_chunks_by_uuid.values())
            new_surviving: list[dict[str, Any]] = []
            page_selected = 0
            page_weight_sum = 0.0

            # Preserve chunk ordering matching the updated base page entries
            new_page_entries = touched_pages_base_entries.get(p_idx, old_entries)
            # Map new_uuid -> old_uuid for chunks that survived on this page
            new_to_old: dict[str, str] = {}
            for old_u, (new_u, _row_map) in remap.items():
                if new_u is not None:
                    new_to_old[new_u] = old_u

            for n_ent in new_page_entries:
                n_uuid = str(n_ent["chunk_uuid_hex"])
                o_uuid = new_to_old.get(n_uuid, n_uuid)
                vc = v_chunks_by_uuid.get(o_uuid)
                if vc is None:
                    continue
                old_rows = [int(r) for r in vc.get("rows") or []]
                old_weights = vc.get("weights")
                if o_uuid in remap:
                    _mapped_u, row_map = remap[o_uuid]
                    if row_map is None:
                        # In-place update (row indices unchanged, UUID changed)
                        kept_rows = old_rows
                        kept_weights = [float(w) for w in old_weights] if old_weights is not None else None
                    else:
                        kept_rows = []
                        kept_weights = [] if old_weights is not None else None
                        for pos, old_r in enumerate(old_rows):
                            new_r = row_map.get(old_r)
                            if new_r is not None:
                                kept_rows.append(new_r)
                                if kept_weights is not None and old_weights is not None:
                                    kept_weights.append(float(old_weights[pos]))
                else:
                    kept_rows = old_rows
                    kept_weights = [float(w) for w in old_weights] if old_weights is not None else None

                if not kept_rows:
                    continue
                page_selected += len(kept_rows)
                if kept_weights is not None:
                    page_weight_sum += float(sum(kept_weights))
                else:
                    page_weight_sum += float(len(kept_rows))
                new_surviving.append(
                    {
                        "chunk_uuid_hex": n_uuid,
                        "rows": kept_rows,
                        "weights": kept_weights,
                    }
                )

            v_hash = _encode_and_put_view_page(store, vname, new_surviving, has_weights, new_ca_keys)
            new_hashes.append(v_hash)
            new_vrp.append(new_vrp[-1] + page_selected)
            new_vwp.append(new_vwp[-1] + page_weight_sum)

        for _ in range(appended_page_count):
            new_hashes.append(_ZERO_HASH)
            new_vrp.append(new_vrp[-1])
            new_vwp.append(new_vwp[-1])

        v_entry["view_page_hashes"] = new_hashes
        v_entry["view_page_row_prefix"] = new_vrp
        v_entry["view_page_weight_prefix"] = new_vwp
        v_entry["total_selected_rows"] = int(new_vrp[-1])


def _sync_deletion_vector_cow(
    store: Any,
    base_snap: Snapshot,
    new_root: dict[str, Any],
    *,
    touched_pages_base_entries: dict[int, list[dict[str, Any]]],
    chunk_remap_by_page: dict[int, dict[str, tuple[str | None, dict[int, int] | None]]],
    dropped_pages: set[int],
    appended_page_count: int,
    new_ca_keys: list[str],
) -> None:
    """Remap or pad ``deletion_vector`` pages after Python CoW base-chunk rewrites / deletions / appends."""
    old_dv = base_snap._root.get("deletion_vector")
    if old_dv is None:
        return
    old_hashes = list(old_dv.get("del_page_hashes") or [])
    old_drp = [int(x) for x in (old_dv.get("del_page_row_prefix") or [])]
    num_old_pages = len(old_hashes)

    new_hashes: list[list[int]] = []
    new_drp: list[int] = [0]

    for p_idx in range(num_old_pages):
        if p_idx in dropped_pages:
            continue
        oh = old_hashes[p_idx]
        if p_idx not in touched_pages_base_entries:
            new_hashes.append(oh)
            delta = (old_drp[p_idx + 1] - old_drp[p_idx]) if len(old_drp) == num_old_pages + 1 else 0
            new_drp.append(new_drp[-1] + delta)
            continue
        if _uuid_list_to_hex(oh) == _ZERO_HASH_HEX:
            new_hashes.append(_ZERO_HASH)
            new_drp.append(new_drp[-1])
            continue

        old_entries = base_snap._load_base_page(p_idx)
        base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in old_entries}
        del_map = base_snap._load_deletion_page(p_idx, base_rows)
        remap = chunk_remap_by_page.get(p_idx, {})
        new_to_old = {new_u: old_u for old_u, (new_u, _) in remap.items() if new_u is not None}

        new_del_chunks: list[dict[str, Any]] = []
        page_del = 0
        for n_ent in touched_pages_base_entries[p_idx]:
            n_uuid = str(n_ent["chunk_uuid_hex"])
            o_uuid = new_to_old.get(n_uuid, n_uuid)
            dset = del_map.get(o_uuid)
            if not dset:
                continue
            if o_uuid in remap:
                _mu, row_map = remap[o_uuid]
                kept = sorted(dset) if row_map is None else sorted(row_map[r] for r in dset if r in row_map)
            else:
                kept = sorted(dset)
            if kept:
                page_del += len(kept)
                new_del_chunks.append({"chunk_uuid_hex": n_uuid, "rows": kept, "weights": None})

        if not new_del_chunks:
            new_hashes.append(_ZERO_HASH)
        else:
            ldsv_bytes, ldsv_hash_hex = rs.ldv2_encode_ldsv_page(json.dumps(new_del_chunks), False, LDSV_WEIGHTS_F32)
            dp_path = f"deletions/{ldsv_hash_hex}.ldsv"
            store.put(dp_path, ldsv_bytes, False)
            new_ca_keys.append(dp_path)
            new_hashes.append(_hex_to_uuid_list(ldsv_hash_hex))
        new_drp.append(new_drp[-1] + page_del)

    for _ in range(appended_page_count):
        new_hashes.append(_ZERO_HASH)
        new_drp.append(new_drp[-1])

    total_del = new_drp[-1]
    if total_del > 0:
        new_root["deletion_vector"] = {
            "total_deleted_rows": total_del,
            "del_page_hashes": new_hashes,
            "del_page_row_prefix": new_drp,
        }
    else:
        new_root["deletion_vector"] = None
    new_root["meta"]["total_rows"] = int(new_root["base_pages"]["page_row_prefix"][-1]) - total_del


def _sync_local_paths(store: Any, rel_paths: list[str]) -> None:
    if rel_paths and store.is_local() and hasattr(store, "sync_paths"):
        store.sync_paths(rel_paths)


def _register_new_columns_in_root(
    working_root: dict[str, Any],
    records: Sequence[Mapping[str, Any]],
    new_col_names: Sequence[str],
) -> list[str]:
    """Register new nullable sidecar columns on ``working_root`` with zero-copy null backfill on existing pages."""
    ordered_names = sorted(dict.fromkeys(str(c) for c in new_col_names))
    if not ordered_names:
        return []

    num_pages = len(working_root["base_pages"]["page_hashes"])
    next_lcid = int(working_root["meta"]["next_column_id"])
    next_layer_id = max((int(layer["layer_id"]) for layer in working_root.get("sidecar_layers", [])), default=0) + 1
    layer_name = f"evolve-{uuid.uuid4().hex[:12]}"

    existing_pt = str(working_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
    existing_pt_codec_map = _extract_existing_pytree_codecs(existing_pt, working_root["schema"]["columns"])
    existing_pt_codecs = set(existing_pt_codec_map.keys())
    pre_existing_resolved = {
        str(c["name"])
        for c in working_root["schema"]["columns"]
        if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        and (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0
    }
    ser_map_cache: list[dict[str, Any] | None] = [None]
    pytree_codecs_updates: dict[str, dict[str, Any]] = {}

    sample_batch: dict[str, Any] = {}
    flid_map: dict[str, int] = {}
    for flid, cname in enumerate(ordered_names):
        flid_map[cname] = flid
        col_vals = [rec.get(cname) for rec in records if cname in rec]
        if not col_vals:
            col_vals = [None]
        sample_batch[cname] = _normalize_column_for_v2(
            cname,
            col_vals,
            ser_map_cache=ser_map_cache,
            pytree_codecs_out=pytree_codecs_updates,
            col_meta=None,
            existing_pytree_codecs=existing_pt_codecs,
            existing_pytree_codec_map=existing_pt_codec_map,
        )

    try:
        _, _, sdescs = infer_and_pack_columns(sample_batch, flid_map, codecs=None)
    except ValueError as exc:
        raise SchemaEvolutionError(f"Failed to infer schema for new column(s) {ordered_names!r}: {exc}") from exc

    desc_by_name = {str(sd["name"]): sd for sd in sdescs}
    for flid, cname in enumerate(ordered_names):
        sd = desc_by_name[cname]
        lcid = next_lcid + flid
        working_root["schema"]["columns"].append(
            {
                "column_uuid": list(uuid.uuid4().bytes),
                "logical_column_id": lcid,
                "name": cname,
                "logical_type_id": int(sd["logical_type_id"]),
                "elem_dtype_id": int(sd.get("elem_dtype_id", 0)),
                "flags": int(sd.get("flags", 0)) | COL_SCHEMA_FLAG_NULLABLE,
                "list_depth": int(sd.get("list_depth", 0)),
                "shape": list(sd.get("shape", [])),
                "default_value_bytes": [],
            }
        )
        working_root.setdefault("resolution", []).append(
            {
                "logical_column_id": lcid,
                "layer_id": next_layer_id,
                "file_local_column_id": flid,
                "flags": 0,
                "fallback_layer_id": 0,
                "fallback_file_local_column_id": 0,
            }
        )

    working_root["meta"]["next_column_id"] = next_lcid + len(ordered_names)
    working_root.setdefault("sidecar_layers", []).append(
        {
            "layer_id": next_layer_id,
            "layer_name": layer_name,
            "base_snapshot_id": str(working_root["meta"]["snapshot_id"]),
            "sidecar_page_hashes": [_ZERO_HASH] * num_pages,
            "total_bytes": 0,
        }
    )
    if pytree_codecs_updates:
        merged_pt = _merge_pytree_updates(
            existing_pt,
            pytree_codecs_updates,
            working_root["schema"]["columns"],
            pre_existing_resolved_cols=pre_existing_resolved,
        )
        if merged_pt != existing_pt:
            working_root["schema"]["pytree_spec_json"] = merged_pt
    return ordered_names


def _apply_cow_updates_and_append_to_root(
    branch: Branch,
    *,
    base_snap: Snapshot,
    new_root: dict[str, Any],
    chunk_patches: dict[tuple[int, int], dict[int, dict[str, Any]]],
    new_records: list[dict[str, Any]] | None,
    chunk_size: int | None,
    chunk_bytes: int,
    user_codecs: dict[str, tuple[int, int]] | None,
    enc_key_id: int | None,
    dek: bytes | None,
    new_ca_keys: list[str],
) -> bool:
    """In-place CoW update + optional append mutator on ``new_root`` (``base_snap._root`` must be an immutable copy)."""
    repo = branch._repo
    active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer = _build_column_layout(
        base_snap
    )
    touched_col_names = {cname for row_map in chunk_patches.values() for patch in row_map.values() for cname in patch}
    unknown_cols = touched_col_names - set(active_cols.keys())
    if unknown_cols:
        raise KeyError(f"Unknown column(s) in update: {sorted(unknown_cols)}")

    has_updates = bool(chunk_patches)
    has_appends = bool(new_records)
    if not has_updates and not has_appends:
        return False

    touches_base = any(col_layer[c] == 0 for c in touched_col_names)
    touched_sidecar_layers = {col_layer[c] for c in touched_col_names if col_layer[c] > 0}
    base_only_col_names = [cname for cname, lid in col_layer.items() if lid == 0]

    store = repo._get_store()
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    group_layouts_json = str(base_snap._root.get("schema", {}).get("group_layouts_json", "{}") or "{}")

    ser_map_cache: list[dict[str, Any] | None] = [None]
    pytree_codecs_updates: dict[str, dict[str, Any]] = {}
    pre_existing_resolved_cols = {
        cname
        for cname, cmeta in active_cols.items()
        if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0
    }

    # Bind active_cols directly to new_root["schema"]["columns"] so widenings/resolutions
    # applied on earlier chunks stay visible to subsequent chunks in the same commit!
    active_cols = {
        c["name"]: c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }
    written_local_rels: list[str] = []
    all_new_entries_for_layouts: list[dict[str, Any]] = []

    touched_base_pages: dict[int, list[dict[str, Any]]] = {}
    touched_sidecar_pages: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    sidecar_byte_deltas: dict[int, int] = {}
    chunk_remap_by_page: dict[int, dict[str, tuple[str | None, dict[int, int] | None]]] = {}
    sidecar_read_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

    # Group patched chunks by page index
    patches_by_page: dict[int, dict[int, dict[int, dict[str, Any]]]] = {}
    for (p_idx, slot_idx), row_map in chunk_patches.items():
        patches_by_page.setdefault(p_idx, {})[slot_idx] = row_map

    for p_idx, slots_map in patches_by_page.items():
        base_entries = list(base_snap._load_base_page(p_idx))
        if touches_base:
            touched_base_pages[p_idx] = [dict(e) for e in base_entries]

        for slot_idx, row_map in slots_map.items():
            old_base_ent = base_entries[slot_idx]
            nrows = int(old_base_ent["num_rows"])
            old_base_uuid = str(old_base_ent["chunk_uuid_hex"])
            new_base_ent = old_base_ent

            # Group patches by column -> {local_idx: new_val}
            patches_by_col: dict[str, dict[int, Any]] = {}
            for local_i, pdict in row_map.items():
                for cname, cval in pdict.items():
                    patches_by_col.setdefault(cname, {})[local_i] = cval

            if touches_base:
                # Determine which columns must be written into this base chunk (primary layer 0
                # plus any fallback-to-base columns whose sidecar slot is absent on this chunk).
                chunk_base_cols = list(base_only_col_names)
                for cname, cmeta in active_cols.items():
                    lid = col_layer[cname]
                    if lid == 0:
                        continue
                    res = res_map[int(cmeta["logical_column_id"])]
                    if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                        res.get("fallback_layer_id", 0)
                    ) == 0:
                        sc_slots = base_snap._load_sidecar_page(layers_by_id[lid], p_idx)
                        if slot_idx >= len(sc_slots) or sc_slots[slot_idx] is None:
                            chunk_base_cols.append(cname)

                cur_pytree = str(new_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
                existing_pt_codec_map = _extract_existing_pytree_codecs(cur_pytree, new_root["schema"]["columns"])
                existing_pt_codecs = set(existing_pt_codec_map.keys())
                folded_overlay_lids_for_chunk: set[int] = set()
                if not chunk_base_cols:
                    # Every base-origin column has an active overlay slot on this chunk;
                    # fold base-origin columns into the rewritten base chunk so it is non-empty.
                    for cname, cmeta in active_cols.items():
                        lid = col_layer[cname]
                        if lid == 0:
                            continue
                        res = res_map[int(cmeta["logical_column_id"])]
                        if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                            res.get("fallback_layer_id", 0)
                        ) == 0:
                            chunk_base_cols.append(cname)
                            folded_overlay_lids_for_chunk.add(lid)

                col_data = base_snap._read_chunk_columns(
                    p_idx, slot_idx, old_base_ent, chunk_base_cols, sidecar_page_cache=sidecar_read_cache
                )
                packed_batch: dict[str, Any] = {}
                for cname in chunk_base_cols:
                    vals = col_data[cname]
                    if cname in patches_by_col:
                        norm_patches = {
                            li: _normalize_single_value_for_v2(
                                cname,
                                nv,
                                ser_map_cache=ser_map_cache,
                                pytree_codecs_out=pytree_codecs_updates,
                                col_meta=active_cols.get(cname),
                                existing_pytree_codecs=existing_pt_codecs,
                                existing_pytree_codec_map=existing_pt_codec_map,
                            )
                            for li, nv in patches_by_col[cname].items()
                        }
                        vals = _patch_column_values(vals, nrows, norm_patches, col_meta=active_cols.get(cname))
                    packed_batch[cname] = vals

                ts_overrides = _preserve_existing_col_dtypes(packed_batch, active_cols)
                chunk_col_ids = {c: base_col_ids[c] for c in chunk_base_cols}
                id_to_name = {cid: c for c, cid in chunk_col_ids.items()}
                chunk_codecs = _extract_chunk_codecs(old_base_ent, id_to_name, group_layouts_json)
                if user_codecs:
                    chunk_codecs.update({c: v for c, v in user_codecs.items() if c in chunk_col_ids})

                try:
                    n_packed, rust_cols, sdescs = infer_and_pack_columns(
                        packed_batch, chunk_col_ids, codecs=chunk_codecs or None
                    )
                except ValueError as exc:
                    raise SchemaEvolutionError(f"Incompatible column value in update: {exc}") from exc
                _apply_ts_overrides(rust_cols, sdescs, ts_overrides)
                _sanitize_bitpack_codecs(rust_cols)
                _validate_and_widen_schema(new_root, sdescs, active_cols)

                cur_pytree = str(new_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
                merged_pytree = _merge_pytree_updates(
                    cur_pytree,
                    pytree_codecs_updates,
                    new_root["schema"]["columns"],
                    pre_existing_resolved_cols=pre_existing_resolved_cols,
                )
                if merged_pytree != cur_pytree:
                    new_root["schema"]["pytree_spec_json"] = merged_pytree
                new_base_ent = _write_base_chunk(
                    store,
                    rust_cols,
                    n_packed,
                    enc_key_id=enc_key_id,
                    dek=dek,
                    pytree_spec=merged_pytree,
                    written_local_rels=written_local_rels,
                )
                all_new_entries_for_layouts.append(new_base_ent)
                old_bytes = int(old_base_ent.get("chunk_bytes", 0))
                new_bytes = int(new_base_ent.get("chunk_bytes", 0))
                new_root["meta"]["total_base_bytes"] = max(
                    0, int(new_root["meta"].get("total_base_bytes", 0)) - old_bytes + new_bytes
                )
                touched_base_pages[p_idx][slot_idx] = new_base_ent
                chunk_remap_by_page.setdefault(p_idx, {})[old_base_uuid] = (
                    str(new_base_ent["chunk_uuid_hex"]),
                    None,
                )

            # Rewrite affected sidecar slots:
            # - If touches_base: EVERY sidecar layer with a non-null slot at (p_idx, slot_idx) must
            #   be rebound to new_base_ent["chunk_uuid_hex"] (or cleared if all its cols were dropped/folded).
            # - Any layer in touched_sidecar_layers must also apply column patches (creating a slot
            #   even if previously sparse/null).
            cur_pytree_sc = str(new_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
            existing_pt_codec_map = _extract_existing_pytree_codecs(cur_pytree_sc, new_root["schema"]["columns"])
            existing_pt_codecs = set(existing_pt_codec_map.keys())
            layers_to_rewrite = set(touched_sidecar_layers)
            if touches_base:
                for lid in layers_by_id:
                    sc_slots = base_snap._load_sidecar_page(layers_by_id[lid], p_idx)
                    if slot_idx < len(sc_slots) and sc_slots[slot_idx] is not None:
                        layers_to_rewrite.add(lid)

            for lid in layers_to_rewrite:
                layer_meta = layers_by_id[lid]
                layer_col_ids = sidecar_col_ids_by_layer.get(lid, {})
                pk = (lid, p_idx)
                if pk not in touched_sidecar_pages:
                    loaded = base_snap._load_sidecar_page(layer_meta, p_idx)
                    if not loaded:
                        touched_sidecar_pages[pk] = [None] * len(base_entries)
                    else:
                        touched_sidecar_pages[pk] = [dict(s) if s is not None else None for s in loaded]

                old_slot = touched_sidecar_pages[pk][slot_idx]
                if not layer_col_ids or (touches_base and lid in folded_overlay_lids_for_chunk):
                    # Tombstoned sidecar/overlay layer (all columns dropped) or folded into base:
                    # clear stale slot pointing at the deleted old base_chunk_uuid_hex!
                    if old_slot is not None:
                        sidecar_byte_deltas[lid] = sidecar_byte_deltas.get(lid, 0) - int(old_slot.get("chunk_bytes", 0))
                        touched_sidecar_pages[pk][slot_idx] = None
                    continue

                layer_cols = list(layer_col_ids.keys())
                sc_data = base_snap._read_chunk_columns(
                    p_idx, slot_idx, old_base_ent, layer_cols, sidecar_page_cache=sidecar_read_cache
                )
                sc_batch: dict[str, Any] = {}
                for cname in layer_cols:
                    vals = sc_data[cname]
                    if cname in patches_by_col:
                        norm_patches = {
                            li: _normalize_single_value_for_v2(
                                cname,
                                nv,
                                ser_map_cache=ser_map_cache,
                                pytree_codecs_out=pytree_codecs_updates,
                                col_meta=active_cols.get(cname),
                                existing_pytree_codecs=existing_pt_codecs,
                                existing_pytree_codec_map=existing_pt_codec_map,
                            )
                            for li, nv in patches_by_col[cname].items()
                        }
                        vals = _patch_column_values(vals, nrows, norm_patches, col_meta=active_cols.get(cname))
                    sc_batch[cname] = vals

                sc_ts_overrides = _preserve_existing_col_dtypes(sc_batch, active_cols)
                sc_id_to_name = {cid: c for c, cid in layer_col_ids.items()}
                sc_codecs = (
                    _extract_chunk_codecs(old_slot, sc_id_to_name, group_layouts_json) if old_slot is not None else {}
                )
                if user_codecs:
                    sc_codecs.update({c: v for c, v in user_codecs.items() if c in layer_col_ids})

                try:
                    sc_nrows, sc_rust_cols, sc_sdescs = infer_and_pack_columns(
                        sc_batch, layer_col_ids, codecs=sc_codecs or None
                    )
                except ValueError as exc:
                    raise SchemaEvolutionError(f"Incompatible sidecar column value in update: {exc}") from exc
                _apply_ts_overrides(sc_rust_cols, sc_sdescs, sc_ts_overrides)
                _sanitize_bitpack_codecs(sc_rust_cols)
                _validate_and_widen_schema(new_root, sc_sdescs, active_cols)

                new_slot = _write_sidecar_chunk(
                    store,
                    sc_rust_cols,
                    sc_nrows,
                    base_ent=new_base_ent,
                    base_snap_hash_hex=base_snap_hash_hex,
                    enc_key_id=enc_key_id,
                    dek=dek,
                    written_local_rels=written_local_rels,
                )
                all_new_entries_for_layouts.append(new_slot)
                old_sc_bytes = int(old_slot.get("chunk_bytes", 0)) if old_slot is not None else 0
                new_sc_bytes = int(new_slot.get("chunk_bytes", 0))
                sidecar_byte_deltas[lid] = sidecar_byte_deltas.get(lid, 0) + (new_sc_bytes - old_sc_bytes)
                touched_sidecar_pages[pk][slot_idx] = new_slot

    # Flush updated base directory pages
    for p_idx, page_entries in touched_base_pages.items():
        new_root["base_pages"]["page_hashes"][p_idx] = _encode_and_put_base_page(store, page_entries, new_ca_keys)

    # Flush updated sidecar directory pages
    root_layers_by_id = {int(layer["layer_id"]): layer for layer in new_root.get("sidecar_layers", [])}
    for (lid, p_idx), page_slots in touched_sidecar_pages.items():
        layer_doc = root_layers_by_id[lid]
        layer_doc["sidecar_page_hashes"][p_idx] = _encode_and_put_sidecar_page(
            store, str(layer_doc["layer_name"]), page_slots, new_ca_keys
        )
    for lid, delta in sidecar_byte_deltas.items():
        layer_doc = root_layers_by_id[lid]
        layer_doc["total_bytes"] = max(0, int(layer_doc.get("total_bytes", 0)) + delta)

    # Optional appended rows (used by `Branch.upsert()`)
    appended_page_count = 0
    if new_records:
        # Include both native base columns AND base-overlaid columns (`fallback_layer_id == 0`)
        # so newly appended base chunks always carry all base columns and fallback reads never fail.
        append_base_col_names = list(base_col_ids.keys())
        base_req_cols = [
            cname
            for cname in append_base_col_names
            if (int(active_cols[cname].get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
            and (int(active_cols[cname].get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0
        ]
        # Validate all keys in new_records belong to active schema
        new_rec_keys = {k for r in new_records for k in r}
        unknown_new = new_rec_keys - set(active_cols.keys())
        if unknown_new:
            raise SchemaEvolutionError(f"Upserted records contain unknown column(s): {sorted(unknown_new)}")
        for rec in new_records:
            missing_req = [c for c in base_req_cols if c not in rec]
            if missing_req:
                raise SchemaEvolutionError(f"Upserted record missing required base column(s): {sorted(missing_req)}")

        # Split new_records into chunk slices by chunk_size / chunk_bytes
        new_base_entries: list[dict[str, Any]] = []
        new_sidecar_entries_by_layer: dict[int, list[dict[str, Any] | None]] = {lid: [] for lid in root_layers_by_id}
        from litdata.ldv2.repo import _estimate_row_bytes

        buf: list[dict[str, Any]] = []
        est_bytes = 0

        def _flush_new_chunk(chunk_rows: list[dict[str, Any]]) -> None:
            if not chunk_rows:
                return
            # Base columns (including overlaid base columns) — honor HAS_DEFAULT on omitted cols!
            cur_pt_new = str(new_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
            existing_pt_codec_map_new = _extract_existing_pytree_codecs(cur_pt_new, new_root["schema"]["columns"])
            existing_pt_codecs_new = set(existing_pt_codec_map_new.keys())
            b_batch: dict[str, Any] = {}
            for cname in append_base_col_names:
                cmeta = active_cols[cname]
                if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                    dval = decode_default_value_bytes(cmeta, 1)[0]
                    if isinstance(dval, np.generic):
                        dval = dval.item()
                else:
                    dval = None
                col_vals = [r.get(cname, dval) for r in chunk_rows]
                b_batch[cname] = _normalize_column_for_v2(
                    cname,
                    col_vals,
                    ser_map_cache=ser_map_cache,
                    pytree_codecs_out=pytree_codecs_updates,
                    col_meta=cmeta,
                    existing_pytree_codecs=existing_pt_codecs_new,
                    existing_pytree_codec_map=existing_pt_codec_map_new,
                )
            b_ts_overrides = _preserve_existing_col_dtypes(b_batch, active_cols)
            b_cids = {c: base_col_ids[c] for c in append_base_col_names}
            b_codecs = {c: v for c, v in (user_codecs or {}).items() if c in b_cids}
            n_b, b_rust_cols, b_sdescs = infer_and_pack_columns(b_batch, b_cids, codecs=b_codecs or None)
            _apply_ts_overrides(b_rust_cols, b_sdescs, b_ts_overrides)
            _sanitize_bitpack_codecs(b_rust_cols)
            _validate_and_widen_schema(new_root, b_sdescs, active_cols)

            cur_pt_new = str(new_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
            merged_pt = _merge_pytree_updates(
                cur_pt_new,
                pytree_codecs_updates,
                new_root["schema"]["columns"],
                pre_existing_resolved_cols=pre_existing_resolved_cols,
            )
            if merged_pt != cur_pt_new:
                new_root["schema"]["pytree_spec_json"] = merged_pt
            b_ent = _write_base_chunk(
                store,
                b_rust_cols,
                n_b,
                enc_key_id=enc_key_id,
                dek=dek,
                pytree_spec=merged_pt,
                written_local_rels=written_local_rels,
            )
            new_base_entries.append(b_ent)
            all_new_entries_for_layouts.append(b_ent)

            # Sidecar layers: base-overlay layers fall back cleanly to the new base chunk (`None` slot).
            # Pure sidecar layers write a sidecar chunk if any incoming row supplies columns for that layer,
            # OR if a fallback target layer `fb_lid > 0` writes a sidecar chunk for this chunk (prevents
            # reads from falling back into a partial `fb_lid` chunk that no longer holds the overlaid col!).
            write_lids_for_chunk: set[int] = set()
            fb_targets_for_chunk: dict[int, set[int]] = {}
            for lid, l_cids in sidecar_col_ids_by_layer.items():
                if not l_cids or all(c in base_col_ids for c in l_cids):
                    continue
                if any(any(c in r for c in l_cids) for r in chunk_rows):
                    write_lids_for_chunk.add(lid)
                fb_set: set[int] = set()
                for cn in l_cids:
                    cmeta = active_cols.get(cn)
                    if cmeta is None:
                        continue
                    r_doc = res_map.get(int(cmeta["logical_column_id"]), {})
                    if (int(r_doc.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0:
                        fb_lid = int(r_doc.get("fallback_layer_id", 0))
                        if fb_lid > 0:
                            fb_set.add(fb_lid)
                if fb_set:
                    fb_targets_for_chunk[lid] = fb_set
            fb_changed = True
            while fb_changed:
                fb_changed = False
                for lid, fb_set in fb_targets_for_chunk.items():
                    if lid not in write_lids_for_chunk and (fb_set & write_lids_for_chunk):
                        write_lids_for_chunk.add(lid)
                        fb_changed = True

            for lid, l_cids in sidecar_col_ids_by_layer.items():
                if not l_cids or all(c in base_col_ids for c in l_cids):
                    new_sidecar_entries_by_layer[lid].append(None)
                    continue
                if lid not in write_lids_for_chunk:
                    new_sidecar_entries_by_layer[lid].append(None)
                    # Missing sidecar slot on appended rows reads as None unless column has a default!
                    for c_doc in new_root["schema"]["columns"]:
                        c_fl = int(c_doc.get("flags", 0))
                        if (
                            (c_fl & COL_SCHEMA_FLAG_TOMBSTONED) == 0
                            and c_doc["name"] in l_cids
                            and (c_fl & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0
                        ):
                            c_doc["flags"] = c_fl | COL_SCHEMA_FLAG_NULLABLE
                    continue
                s_batch: dict[str, Any] = {}
                for cname in l_cids:
                    cmeta = active_cols[cname]
                    if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                        dval = decode_default_value_bytes(cmeta, 1)[0]
                        if isinstance(dval, np.generic):
                            dval = dval.item()
                    else:
                        dval = None
                    s_vals = [r.get(cname, dval) for r in chunk_rows]
                    s_batch[cname] = _normalize_column_for_v2(
                        cname,
                        s_vals,
                        ser_map_cache=ser_map_cache,
                        pytree_codecs_out=pytree_codecs_updates,
                        col_meta=cmeta,
                        existing_pytree_codecs=existing_pt_codecs_new,
                        existing_pytree_codec_map=existing_pt_codec_map_new,
                    )
                s_ts_overrides = _preserve_existing_col_dtypes(s_batch, active_cols)
                s_codecs = {c: v for c, v in (user_codecs or {}).items() if c in l_cids}
                n_s, s_rust_cols, s_sdescs = infer_and_pack_columns(s_batch, l_cids, codecs=s_codecs or None)
                _apply_ts_overrides(s_rust_cols, s_sdescs, s_ts_overrides)
                _sanitize_bitpack_codecs(s_rust_cols)
                _validate_and_widen_schema(new_root, s_sdescs, active_cols)
                s_slot = _write_sidecar_chunk(
                    store,
                    s_rust_cols,
                    n_s,
                    base_ent=b_ent,
                    base_snap_hash_hex=base_snap_hash_hex,
                    enc_key_id=enc_key_id,
                    dek=dek,
                    written_local_rels=written_local_rels,
                )
                new_sidecar_entries_by_layer[lid].append(s_slot)
                all_new_entries_for_layouts.append(s_slot)

        for rec in new_records:
            buf.append(rec)
            est_bytes += _estimate_row_bytes(rec)
            if (chunk_size is not None and len(buf) >= chunk_size) or est_bytes >= chunk_bytes:
                _flush_new_chunk(buf)
                buf = []
                est_bytes = 0
        if buf:
            _flush_new_chunk(buf)

        # Pack appended base entries + aligned sidecar entries into fresh LDPG pages
        if new_base_entries:
            sample = new_base_entries[0]
            max_spans = max((len(e.get("spans", [])) for e in new_base_entries), default=0)
            omit_spans = max_spans > 64
            eff_spans = 0 if omit_spans else len(sample.get("spans", []))
            entry_bytes = 104 + 112 * eff_spans + 24 * len(sample.get("zone_maps", []))
            per_page = rs.ldv2_compute_chunks_per_page(entry_bytes)

            row_prefix = [int(x) for x in new_root["base_pages"]["page_row_prefix"]]
            chunk_prefix = [int(x) for x in new_root["base_pages"].get("page_chunk_prefix") or []]
            have_chunk_prefix = len(chunk_prefix) == len(new_root["base_pages"]["page_hashes"]) + 1

            for start_i in range(0, len(new_base_entries), per_page):
                c_slice = new_base_entries[start_i : start_i + per_page]
                p_hash = _encode_and_put_base_page(store, c_slice, new_ca_keys)
                new_root["base_pages"]["page_hashes"].append(p_hash)
                row_prefix.append(row_prefix[-1] + sum(int(e["num_rows"]) for e in c_slice))
                if have_chunk_prefix:
                    chunk_prefix.append(chunk_prefix[-1] + len(c_slice))
                appended_page_count += 1

                for lid, layer_doc in root_layers_by_id.items():
                    s_slice = new_sidecar_entries_by_layer[lid][start_i : start_i + per_page]
                    sp_hash = _encode_and_put_sidecar_page(store, str(layer_doc["layer_name"]), s_slice, new_ca_keys)
                    layer_doc["sidecar_page_hashes"].append(sp_hash)
                    layer_doc["total_bytes"] = int(layer_doc.get("total_bytes", 0)) + sum(
                        int(s.get("chunk_bytes", 0)) for s in s_slice if s is not None
                    )

            new_root["base_pages"]["page_row_prefix"] = row_prefix
            if have_chunk_prefix:
                new_root["base_pages"]["page_chunk_prefix"] = chunk_prefix
            new_root["meta"]["total_rows"] = int(row_prefix[-1])
            new_root["meta"]["total_chunks"] = int(new_root["meta"]["total_chunks"]) + len(new_base_entries)
            new_root["meta"]["total_base_bytes"] = int(new_root["meta"].get("total_base_bytes", 0)) + sum(
                int(e.get("chunk_bytes", 0)) for e in new_base_entries
            )

    # Synchronize selection views & deletion vector (update UUIDs on rewritten base chunks + pad appended pages)
    if chunk_remap_by_page or appended_page_count > 0:
        _sync_selection_views_cow(
            store,
            base_snap,
            new_root,
            touched_pages_base_entries=touched_base_pages,
            chunk_remap_by_page=chunk_remap_by_page,
            dropped_pages=set(),
            appended_page_count=appended_page_count,
            new_ca_keys=new_ca_keys,
        )
        _sync_deletion_vector_cow(
            store,
            base_snap,
            new_root,
            touched_pages_base_entries=touched_base_pages,
            chunk_remap_by_page=chunk_remap_by_page,
            dropped_pages=set(),
            appended_page_count=appended_page_count,
            new_ca_keys=new_ca_keys,
        )

    if all_new_entries_for_layouts:
        new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
            new_root["schema"].get("group_layouts_json", "{}"), all_new_entries_for_layouts
        )
    cur_final_pytree = str(new_root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
    merged_final_pytree = _merge_pytree_updates(
        cur_final_pytree,
        pytree_codecs_updates,
        new_root["schema"]["columns"],
        pre_existing_resolved_cols=pre_existing_resolved_cols,
    )
    if merged_final_pytree != cur_final_pytree:
        new_root["schema"]["pytree_spec_json"] = merged_final_pytree

    _sync_local_paths(store, written_local_rels)
    if new_root.get("selection_views"):
        from litdata.ldv2.branch import _refresh_views_in_root

        old_num_pages = len(base_snap._root["base_pages"]["page_hashes"])
        touched_p_idxs = {p_idx for (p_idx, _slot_idx) in chunk_patches}
        touched_col_names = {
            cname for row_map in chunk_patches.values() for row_p in row_map.values() for cname in row_p
        }
        if touched_p_idxs:
            _refresh_views_in_root(
                repo,
                new_root,
                page_indices=touched_p_idxs,
                modified_cols=touched_col_names or None,
                new_ca_keys=new_ca_keys,
            )
        if appended_page_count > 0:
            _refresh_views_in_root(
                repo,
                new_root,
                page_indices=set(range(old_num_pages, old_num_pages + appended_page_count)),
                modified_cols=None,
                new_ca_keys=new_ca_keys,
            )
    return True


def _apply_cow_updates_and_optionally_append(
    branch: Branch,
    *,
    base_snap: Snapshot,
    ref_doc: dict[str, Any],
    ref_meta: dict[str, Any],
    chunk_patches: dict[tuple[int, int], dict[int, dict[str, Any]]],
    new_records: list[dict[str, Any]] | None,
    chunk_size: int | None,
    chunk_bytes: int,
    user_codecs: dict[str, tuple[int, int]] | None,
    message: str,
    author: str,
    metadata: dict[str, str] | None,
    key_id: int | None,
    pre_mutated_root: dict[str, Any] | None = None,
) -> Snapshot:
    """Shared atomic MVCC commit engine for `Branch.update()` and `Branch.upsert()`."""
    repo = branch._repo
    if not chunk_patches and not new_records and pre_mutated_root is None:
        return base_snap
    enc_key_id, dek = repo._resolve_write_encryption(key_id)
    tx_id = uuid.uuid4().hex
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        new_root = json.loads(json.dumps(pre_mutated_root if pre_mutated_root is not None else base_snap._root))
        new_ca_keys: list[str] = []
        changed = _apply_cow_updates_and_append_to_root(
            branch,
            base_snap=base_snap,
            new_root=new_root,
            chunk_patches=chunk_patches,
            new_records=new_records,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            user_codecs=user_codecs,
            enc_key_id=enc_key_id,
            dek=dek,
            new_ca_keys=new_ca_keys,
        )
        if not changed and pre_mutated_root is None:
            return base_snap
        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message,
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def _has_any_expr_rhs(updates: Any, *, on: str | None) -> bool:
    """Return True if ``updates`` contains any ``ColumnExpr`` RHS (top-level or nested inside per-key/index dicts)."""
    if isinstance(updates, Mapping):
        for v in updates.values():
            if isinstance(v, ColumnExpr):
                return True
            if isinstance(v, Mapping) and any(isinstance(iv, ColumnExpr) for iv in v.values()):
                return True
        return False
    if on is not None and not callable(updates) and isinstance(updates, (list, tuple)):
        return any(
            isinstance(rec, Mapping) and any(isinstance(v, ColumnExpr) for k, v in rec.items() if k != on)
            for rec in updates
        )
    return False


def _materialize_chunk_expr_patches(
    base_snap: Snapshot,
    p_idx: int,
    slot_idx: int,
    ent: dict[str, Any],
    row_patches: dict[int, dict[str, Any]],
    active_cols: dict[str, dict[str, Any]],
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> dict[int, dict[str, Any]]:
    """Evaluate any ``ColumnExpr`` values inside per-row patch dicts for one chunk."""
    ref_cols: set[str] = set()
    for pdict in row_patches.values():
        for v in pdict.values():
            if isinstance(v, ColumnExpr):
                ref_cols |= v.referenced_columns()
    if not ref_cols:
        return row_patches
    missing_ec = ref_cols - set(active_cols.keys())
    if missing_ec:
        raise KeyError(f"Column(s) {sorted(missing_ec)!r} not found in snapshot {base_snap.id!r}")
    local_idxs = sorted(row_patches.keys())
    sub_batch = base_snap._read_chunk_columns(
        p_idx,
        slot_idx,
        ent,
        sorted(ref_cols),
        local_row_indices=local_idxs,
        sidecar_page_cache=sidecar_cache,
    )
    eval_cache: dict[int, Any] = {}
    out: dict[int, dict[str, Any]] = {}
    for pos_i, li in enumerate(local_idxs):
        raw_patch = row_patches[li]
        resolved_patch: dict[str, Any] = {}
        for ck, cv in raw_patch.items():
            if isinstance(cv, ColumnExpr):
                eid = id(cv)
                if eid not in eval_cache:
                    eval_cache[eid] = eval_column_expr(cv, sub_batch, active_cols)
                resolved_patch[ck] = _extract_row_val(eval_cache[eid], pos_i)
            else:
                resolved_patch[ck] = cv
        out[li] = resolved_patch
    return out


def _plan_cow_update_patches(
    base_snap: Snapshot,
    updates: Any,
    *,
    indices_list: list[int] | None,
    where: ColumnExpr | Callable[[dict[str, Any]], Any] | None,
    on: str | None,
    input_columns: list[str] | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> dict[tuple[int, int], dict[int, dict[str, Any]]]:
    """Plan per-chunk ``{local_row: {col: value}}`` patches for CoW updates (all modes incl. ColumnExpr + on=)."""
    has_expr_rhs = isinstance(updates, Mapping) and any(isinstance(v, ColumnExpr) for v in updates.values())
    if indices_list is not None and not has_expr_rhs and isinstance(updates, Mapping):
        if not indices_list or not updates:
            return {}
        updates = {idx: dict(updates) for idx in indices_list}
        indices_list = None

    active_cols, res_map, layers_by_id, _base_cids, _sc_cids, _col_layer = _build_column_layout(base_snap)
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])
    chunk_patches: dict[tuple[int, int], dict[int, dict[str, Any]]] = {}

    if on is not None:
        if on not in active_cols:
            raise KeyError(f"Key column {on!r} not found in snapshot {base_snap.id!r}")
        if callable(updates):
            raise TypeError("`on=` update expects a mapping `{key: patch_dict}` or iterable of record dicts")

        from litdata.ldv2._crud_rust import _canonicalize_key_for_col

        key_meta = active_cols[on]
        key_to_patch: dict[Any, dict[str, Any]] = {}
        if isinstance(updates, Mapping):
            for k, patch in updates.items():
                if not isinstance(patch, Mapping):
                    raise TypeError(f"Update value for key {k!r} must be a dict of column updates")
                if k is None:
                    continue
                if patch:
                    ck = _canonicalize_key_for_col(key_meta, k)
                    if ck is not None:
                        key_to_patch[ck] = dict(patch)
        else:
            for rec in updates:
                if not isinstance(rec, Mapping) or on not in rec:
                    raise KeyError(f"Each record in `update(..., on={on!r})` must contain key column {on!r}")
                k = rec[on]
                if k is None:
                    continue
                patch = {ck: cv for ck, cv in rec.items() if ck != on}
                if patch:
                    ck = _canonicalize_key_for_col(key_meta, k)
                    if ck is not None:
                        key_to_patch[ck] = patch

        if not key_to_patch:
            return {}

        expr = col(on).isin(list(key_to_patch.keys()))
        flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, {on})
        has_dels = base_snap._has_active_deletions()
        for p_idx in range(num_pages):
            page_entries = base_snap._load_base_page(p_idx)
            del_rows_by_chunk = (
                base_snap._load_deletion_page(p_idx, {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries})
                if has_dels
                else {}
            )
            for slot_idx, ent in enumerate(page_entries):
                nrows = int(ent["num_rows"])
                if nrows == 0:
                    continue
                del_set = del_rows_by_chunk.get(str(ent["chunk_uuid_hex"]))
                if del_set and len(del_set) >= nrows:
                    continue
                if _can_prune_chunk_for_expr(
                    expr,
                    p_idx,
                    slot_idx,
                    ent,
                    base_snap,
                    active_cols,
                    res_map,
                    layers_by_id,
                    flid_to_base,
                    sc_flid_to_name,
                    ref_sc_layers,
                    {on},
                    sidecar_cache,
                ):
                    continue
                key_col_vals = base_snap._read_chunk_columns(
                    p_idx, slot_idx, ent, [on], sidecar_page_cache=sidecar_cache
                )[on]
                raw_chunk_patches: dict[int, dict[str, Any]] = {}
                for local_i in range(nrows):
                    if del_set and local_i in del_set:
                        continue
                    kv = _extract_row_val(key_col_vals, local_i)
                    if kv is None:
                        continue
                    ck = _canonicalize_key_for_col(key_meta, kv)
                    patch = key_to_patch.get(ck) if ck is not None else None
                    if patch is not None:
                        raw_chunk_patches[local_i] = patch
                if raw_chunk_patches:
                    chunk_patches[(p_idx, slot_idx)] = _materialize_chunk_expr_patches(
                        base_snap, p_idx, slot_idx, ent, raw_chunk_patches, active_cols, sidecar_cache
                    )

    elif (
        where is None
        and isinstance(updates, Mapping)
        and updates
        and all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in updates)
    ):
        # Index-based update: {global_idx: {"col": new_val_or_expr, ...}}
        idx_map: dict[int, dict[str, Any]] = {}
        total_rows = base_snap.total_rows
        for raw_idx, patch in updates.items():
            if not isinstance(patch, Mapping):
                raise TypeError(f"Update value for index {raw_idx!r} must be a dict of column updates")
            g_idx = int(raw_idx)
            if g_idx < 0:
                g_idx += total_rows
            if g_idx < 0 or g_idx >= total_rows:
                raise IndexError(f"Row index {raw_idx} out of range for dataset with {total_rows} rows")
            if patch:
                idx_map[g_idx] = dict(patch)
            else:
                idx_map.pop(g_idx, None)
        if not idx_map:
            return {}
        located = _locate_global_indices(base_snap, idx_map.keys())
        for (p_idx, slot_idx), pairs in located.items():
            raw_chunk_patches = {local_i: idx_map[g_idx] for local_i, g_idx in pairs}
            ent = base_snap._load_base_page(p_idx)[slot_idx]
            chunk_patches[(p_idx, slot_idx)] = _materialize_chunk_expr_patches(
                base_snap, p_idx, slot_idx, ent, raw_chunk_patches, active_cols, sidecar_cache
            )

    elif indices_list is not None:
        # `indices=` with callable transform or ColumnExpr RHS patches
        if not has_expr_rhs and not callable(updates):
            raise TypeError("`indices=` update expects a callable `updates(row)` or a dict with `ColumnExpr` values")
        total_rows = base_snap.total_rows
        norm_indices: list[int] = []
        for raw_idx in indices_list:
            g_idx = int(raw_idx)
            if g_idx < 0:
                g_idx += total_rows
            if g_idx < 0 or g_idx >= total_rows:
                raise IndexError(f"Row index {raw_idx} out of range for dataset with {total_rows} rows")
            norm_indices.append(g_idx)
        if not norm_indices:
            return {}
        located = _locate_global_indices(base_snap, norm_indices)
        if has_expr_rhs:
            assert isinstance(updates, Mapping)
            expr_ref_cols: set[str] = set()
            for v in updates.values():
                if isinstance(v, ColumnExpr):
                    expr_ref_cols |= v.referenced_columns()
            missing_ec = expr_ref_cols - set(active_cols.keys())
            if missing_ec:
                raise KeyError(f"Column(s) {sorted(missing_ec)!r} not found in snapshot {base_snap.id!r}")
            expr_col_list = sorted(expr_ref_cols)
            for (p_idx, slot_idx), pairs in located.items():
                ent = base_snap._load_base_page(p_idx)[slot_idx]
                local_idxs = [int(li) for li, _ in pairs]
                sub_batch = base_snap._read_chunk_columns(
                    p_idx, slot_idx, ent, expr_col_list, local_row_indices=local_idxs, sidecar_page_cache=sidecar_cache
                )
                eval_vals: dict[str, Any] = {
                    str(col_k): (eval_column_expr(v, sub_batch, active_cols) if isinstance(v, ColumnExpr) else v)
                    for col_k, v in updates.items()
                }
                for pos_i, li in enumerate(local_idxs):
                    row_patch: dict[str, Any] = {}
                    for col_k, v_src in updates.items():
                        ck_str = str(col_k)
                        row_patch[ck_str] = (
                            _extract_row_val(eval_vals[ck_str], pos_i) if isinstance(v_src, ColumnExpr) else v_src
                        )
                    chunk_patches.setdefault((p_idx, slot_idx), {})[li] = row_patch
        else:
            if not callable(updates):
                raise TypeError(
                    "`indices=` update expects a callable `updates(row)` or a dict with `ColumnExpr` values"
                )
            fn_cols = list(input_columns) if input_columns else list(active_cols.keys())
            missing_fc = set(fn_cols) - set(active_cols.keys())
            if missing_fc:
                raise KeyError(f"Column(s) {sorted(missing_fc)!r} not found in snapshot {base_snap.id!r}")
            for (p_idx, slot_idx), pairs in located.items():
                ent = base_snap._load_base_page(p_idx)[slot_idx]
                local_idxs = [int(li) for li, _ in pairs]
                sub_batch = base_snap._read_chunk_columns(
                    p_idx, slot_idx, ent, fn_cols, local_row_indices=local_idxs, sidecar_page_cache=sidecar_cache
                )
                for pos_i, li in enumerate(local_idxs):
                    row_dict = {c: _extract_row_val(sub_batch[c], pos_i) for c in fn_cols}
                    res_patch = updates(row_dict)
                    if res_patch:
                        if not isinstance(res_patch, Mapping):
                            raise TypeError("Callable `updates(row)` must return a dict of column updates or None")
                        chunk_patches.setdefault((p_idx, slot_idx), {})[li] = dict(res_patch)

    else:
        # Predicate (`where=...`) or whole-dataset broadcast dict / ColumnExpr dict / callable transform
        is_fn = callable(updates)
        if not is_fn and not isinstance(updates, Mapping):
            raise TypeError(
                "`updates` must be a dict of column patches, `{index: patch}`, or callable `fn(row) -> dict`"
            )
        if not is_fn and not updates:
            return {}

        where_cols: set[str] = set()
        if isinstance(where, ColumnExpr):
            where_cols = where.referenced_columns()
        elif where is not None:
            if not input_columns:
                raise ValueError("Custom callable `where=` requires explicit `input_columns=[...]`")
            where_cols = set(input_columns)

        missing_wc = where_cols - set(active_cols.keys())
        if missing_wc:
            raise KeyError(f"Column(s) {sorted(missing_wc)!r} not found in snapshot {base_snap.id!r}")

        rhs_expr_cols: set[str] = set()
        if has_expr_rhs:
            assert isinstance(updates, Mapping)
            for v in updates.values():
                if isinstance(v, ColumnExpr):
                    rhs_expr_cols |= v.referenced_columns()
            missing_rc = rhs_expr_cols - set(active_cols.keys())
            if missing_rc:
                raise KeyError(f"Column(s) {sorted(missing_rc)!r} not found in snapshot {base_snap.id!r}")

        fn_cols = list(input_columns) if (is_fn and input_columns) else (list(active_cols.keys()) if is_fn else [])
        missing_fc = set(fn_cols) - set(active_cols.keys())
        if missing_fc:
            raise KeyError(f"Column(s) {sorted(missing_fc)!r} not found in snapshot {base_snap.id!r}")

        flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, where_cols)
        where_col_list = sorted(where_cols)
        rhs_col_list = sorted(rhs_expr_cols)
        patch_dict_static = dict(updates) if (isinstance(updates, Mapping) and not has_expr_rhs) else None

        has_dels = base_snap._has_active_deletions()
        for p_idx in range(num_pages):
            page_entries = base_snap._load_base_page(p_idx)
            del_rows_by_chunk = (
                base_snap._load_deletion_page(p_idx, {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries})
                if has_dels
                else {}
            )
            for slot_idx, ent in enumerate(page_entries):
                nrows = int(ent["num_rows"])
                if nrows == 0:
                    continue
                del_set = del_rows_by_chunk.get(str(ent["chunk_uuid_hex"]))
                if del_set and len(del_set) >= nrows:
                    continue
                if isinstance(where, ColumnExpr) and _can_prune_chunk_for_expr(
                    where,
                    p_idx,
                    slot_idx,
                    ent,
                    base_snap,
                    active_cols,
                    res_map,
                    layers_by_id,
                    flid_to_base,
                    sc_flid_to_name,
                    ref_sc_layers,
                    where_cols,
                    sidecar_cache,
                ):
                    continue

                w_batch: dict[str, Any] | None = None
                if where is not None:
                    read_cols_w = sorted(where_cols | rhs_expr_cols) if has_expr_rhs else where_col_list
                    w_batch = base_snap._read_chunk_columns(
                        p_idx, slot_idx, ent, read_cols_w, sidecar_page_cache=sidecar_cache
                    )
                    mask = (
                        np.asarray(eval_column_expr(where, w_batch, active_cols), dtype=np.bool_)
                        if isinstance(where, ColumnExpr)
                        else np.asarray(where(w_batch), dtype=np.bool_)
                    )
                    if mask.ndim != 1 or len(mask) != nrows:
                        raise ValueError(f"update `where` mask must be 1-D with length {nrows}, got shape {mask.shape}")
                    matched_local = np.flatnonzero(mask).tolist()
                    if del_set:
                        matched_local = [int(r) for r in matched_local if int(r) not in del_set]
                    if not matched_local:
                        continue
                else:
                    matched_local = [r for r in range(nrows) if not del_set or r not in del_set]
                    if not matched_local:
                        continue

                if patch_dict_static is not None:
                    chunk_patches[(p_idx, slot_idx)] = {int(li): patch_dict_static for li in matched_local}
                elif has_expr_rhs:
                    assert isinstance(updates, Mapping)
                    if w_batch is not None:
                        rhs_batch = {c: _slice_column(w_batch[c], matched_local) for c in rhs_col_list}
                    else:
                        rhs_batch = base_snap._read_chunk_columns(
                            p_idx,
                            slot_idx,
                            ent,
                            rhs_col_list,
                            local_row_indices=[int(li) for li in matched_local],
                            sidecar_page_cache=sidecar_cache,
                        )
                    eval_vals = {
                        str(col_k): (eval_column_expr(v, rhs_batch, active_cols) if isinstance(v, ColumnExpr) else v)
                        for col_k, v in updates.items()
                    }
                    per_row: dict[int, dict[str, Any]] = {}
                    for pos_i, li in enumerate(matched_local):
                        rp: dict[str, Any] = {}
                        for col_k, v_src in updates.items():
                            ck_str = str(col_k)
                            rp[ck_str] = (
                                _extract_row_val(eval_vals[ck_str], pos_i) if isinstance(v_src, ColumnExpr) else v_src
                            )
                        per_row[int(li)] = rp
                    chunk_patches[(p_idx, slot_idx)] = per_row
                else:
                    assert callable(updates)
                    row_batch = base_snap._read_chunk_columns(
                        p_idx, slot_idx, ent, fn_cols, sidecar_page_cache=sidecar_cache
                    )
                    for li in matched_local:
                        row_dict = {c: _extract_row_val(row_batch[c], int(li)) for c in fn_cols}
                        res_patch = updates(row_dict)
                        if res_patch:
                            if not isinstance(res_patch, Mapping):
                                raise TypeError("Callable `updates(row)` must return a dict of column updates or None")
                            chunk_patches.setdefault((p_idx, slot_idx), {})[int(li)] = dict(res_patch)

    return chunk_patches


def branch_update(
    branch: Branch,
    updates: Mapping[Any, Any] | Iterable[Mapping[str, Any]] | Callable[[dict[str, Any]], dict[str, Any] | None],
    *,
    indices: Iterable[int] | None = None,
    where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
    on: str | None = None,
    input_columns: list[str] | None = None,
    codecs: dict[str, tuple[int, int]] | None = None,
    strategy: str = "auto",
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot:
    """Copy-on-write MVCC sample update on ``branch`` (by index, key column ``on=``, or predicate ``where=``)."""
    branch._repo._ensure_cas_verified()
    if sum(x is not None for x in (indices, where, on)) > 1:
        raise ValueError("Pass at most one of `indices=`, `where=`, or `on=`.")
    if strategy not in ("auto", "overlay", "rewrite"):
        raise ValueError(f"Unknown update strategy {strategy!r}; expected 'auto', 'overlay', or 'rewrite'")

    if on is not None and not isinstance(updates, Mapping) and not callable(updates):
        updates = list(updates)
    has_expr_rhs = _has_any_expr_rhs(updates, on=on)
    indices_list: list[int] | None = None
    if indices is not None:
        indices_list = []
        for raw_i in indices:
            if isinstance(raw_i, bool) or not isinstance(raw_i, (int, np.integer)):
                raise TypeError(f"Row index must be an integer, got {type(raw_i).__name__}")
            indices_list.append(int(raw_i))

    if indices_list is not None and not has_expr_rhs and isinstance(updates, Mapping):
        if not indices_list or not updates:
            return branch.snapshot()
        updates = {idx: dict(updates) for idx in indices_list}
        indices_list = None

    if not has_expr_rhs and indices_list is None:
        if strategy in ("auto", "overlay"):
            rust_snap = try_rust_overlay_update(
                branch,
                updates,
                where=where,
                on=on,
                codecs=codecs,
                max_workers=max_workers,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
            )
            if rust_snap is not None:
                return rust_snap
        elif strategy == "rewrite":
            rust_snap = try_rust_transform_rewrite(
                branch,
                mode="update",
                updates=updates,
                where=where,
                on=on,
                codecs=codecs,
                max_workers=max_workers,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
            )
            if rust_snap is not None:
                return rust_snap

    ref_doc, ref_meta = branch.head_ref()
    base_snap = branch._repo.snapshot(ref_doc["snapshot_id"])
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    chunk_patches = _plan_cow_update_patches(
        base_snap,
        updates,
        indices_list=indices_list,
        where=where,
        on=on,
        input_columns=input_columns,
        sidecar_cache=sidecar_cache,
    )
    total_updated = sum(len(m) for m in chunk_patches.values())
    if total_updated == 0:
        return base_snap

    return _apply_cow_updates_and_optionally_append(
        branch,
        base_snap=base_snap,
        ref_doc=ref_doc,
        ref_meta=ref_meta,
        chunk_patches=chunk_patches,
        new_records=None,
        chunk_size=None,
        chunk_bytes=64 * 1024 * 1024,
        user_codecs=codecs,
        message=message or f"Update {total_updated} row(s)",
        author=author,
        metadata=metadata,
        key_id=key_id,
    )


def _plan_cow_delete_rows(
    base_snap: Snapshot,
    *,
    indices: Iterable[int] | None = None,
    where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
    on: str | None = None,
    keys: Iterable[Any] | None = None,
    input_columns: list[str] | None = None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> dict[tuple[int, int], set[int]]:
    """Plan per-chunk local row indices to delete for CoW/DV deletion."""
    active_cols, res_map, layers_by_id, _base_cids, _sc_cids, _col_layer = _build_column_layout(base_snap)
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])

    deletions_by_chunk: dict[tuple[int, int], set[int]] = {}
    if indices is not None:
        located = _locate_global_indices(base_snap, indices)
        for ck, pairs in located.items():
            deletions_by_chunk[ck] = {local_i for local_i, _ in pairs}
        return deletions_by_chunk

    if on is not None:
        if on not in active_cols:
            raise KeyError(f"Key column {on!r} not found in snapshot {base_snap.id!r}")
        assert keys is not None
        key_list = list(keys)
        if not key_list:
            return {}
        pred: ColumnExpr | Callable[[dict[str, Any]], Any] = col(on).isin(key_list)
        where_cols = {on}
    else:
        assert where is not None
        pred = where
        if isinstance(pred, ColumnExpr):
            where_cols = pred.referenced_columns()
        else:
            if not input_columns:
                raise ValueError("Custom callable `where=` requires explicit `input_columns=[...]`")
            where_cols = set(input_columns)

    missing_wc = where_cols - set(active_cols.keys())
    if missing_wc:
        raise KeyError(f"Column(s) {sorted(missing_wc)!r} not found in snapshot {base_snap.id!r}")
    flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, where_cols)
    where_col_list = sorted(where_cols)

    has_dels = base_snap._has_active_deletions()
    for p_idx in range(num_pages):
        page_entries = base_snap._load_base_page(p_idx)
        existing_del_map = (
            base_snap._load_deletion_page(p_idx, {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries})
            if has_dels
            else {}
        )
        for slot_idx, ent in enumerate(page_entries):
            nrows = int(ent["num_rows"])
            if nrows == 0:
                continue
            existing_del = existing_del_map.get(str(ent["chunk_uuid_hex"]))
            if existing_del and len(existing_del) >= nrows:
                continue
            if isinstance(pred, ColumnExpr) and _can_prune_chunk_for_expr(
                pred,
                p_idx,
                slot_idx,
                ent,
                base_snap,
                active_cols,
                res_map,
                layers_by_id,
                flid_to_base,
                sc_flid_to_name,
                ref_sc_layers,
                where_cols,
                sidecar_cache,
            ):
                continue
            w_batch = base_snap._read_chunk_columns(
                p_idx, slot_idx, ent, where_col_list, sidecar_page_cache=sidecar_cache
            )
            mask = (
                np.asarray(eval_column_expr(pred, w_batch, active_cols), dtype=np.bool_)
                if isinstance(pred, ColumnExpr)
                else np.asarray(pred(w_batch), dtype=np.bool_)
            )
            if mask.ndim != 1 or len(mask) != nrows:
                raise ValueError(f"delete `where` mask must be 1-D with length {nrows}, got shape {mask.shape}")
            del_idx = np.flatnonzero(mask).tolist()
            if existing_del:
                del_idx = [int(i) for i in del_idx if int(i) not in existing_del]
            if del_idx:
                deletions_by_chunk[(p_idx, slot_idx)] = {int(i) for i in del_idx}
    return deletions_by_chunk


def _apply_cow_delete_to_root(
    branch: Branch,
    *,
    base_snap: Snapshot,
    new_root: dict[str, Any],
    deletions_by_chunk: dict[tuple[int, int], set[int]],
    codecs: dict[str, tuple[int, int]] | None,
    enc_key_id: int | None,
    dek: bytes | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    new_ca_keys: list[str],
) -> int:
    """Apply CoW rewrite deletion directly onto ``new_root`` (``base_snap._root`` must be an immutable copy)."""
    total_deleted = sum(len(s) for s in deletions_by_chunk.values())
    if total_deleted == 0:
        return 0

    repo = branch._repo
    store = repo._get_store()
    _ac_init, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer = _build_column_layout(base_snap)
    active_cols = {
        c["name"]: c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    group_layouts_json = str(base_snap._root.get("schema", {}).get("group_layouts_json", "{}") or "{}")
    existing_pytree = str(base_snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
    base_only_col_names = [cname for cname, lid in col_layer.items() if lid == 0]

    del_by_page: dict[int, dict[int, set[int]]] = {}
    for (p_idx, slot_idx), del_set in deletions_by_chunk.items():
        del_by_page.setdefault(p_idx, {})[slot_idx] = del_set

    written_local_rels: list[str] = []
    all_new_entries_for_layouts: list[dict[str, Any]] = []

    old_row_prefix = [int(x) for x in base_snap._root["base_pages"]["page_row_prefix"]]
    old_chunk_prefix = [int(x) for x in base_snap._root["base_pages"].get("page_chunk_prefix") or []]
    have_chunk_prefix = len(old_chunk_prefix) == num_pages + 1

    new_base_hashes: list[list[int]] = []
    new_row_prefix: list[int] = [0]
    new_chunk_prefix: list[int] = [0]
    dropped_pages: set[int] = set()
    touched_pages_base_entries: dict[int, list[dict[str, Any]]] = {}
    chunk_remap_by_page: dict[int, dict[str, tuple[str | None, dict[int, int] | None]]] = {}

    root_layers = list(new_root.get("sidecar_layers", []))
    new_sidecar_hashes_by_lid: dict[int, list[list[int]]] = {int(layer["layer_id"]): [] for layer in root_layers}
    sidecar_byte_deltas: dict[int, int] = {int(layer["layer_id"]): 0 for layer in root_layers}
    base_byte_delta = 0

    for p_idx in range(num_pages):
        if p_idx not in del_by_page:
            new_base_hashes.append(base_snap._root["base_pages"]["page_hashes"][p_idx])
            new_row_prefix.append(new_row_prefix[-1] + (old_row_prefix[p_idx + 1] - old_row_prefix[p_idx]))
            if have_chunk_prefix:
                new_chunk_prefix.append(new_chunk_prefix[-1] + (old_chunk_prefix[p_idx + 1] - old_chunk_prefix[p_idx]))
            for layer in root_layers:
                lid = int(layer["layer_id"])
                new_sidecar_hashes_by_lid[lid].append(layer["sidecar_page_hashes"][p_idx])
            continue

        old_entries = base_snap._load_base_page(p_idx)
        existing_del_map = (
            base_snap._load_deletion_page(p_idx, {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in old_entries})
            if base_snap._has_active_deletions()
            else {}
        )
        page_del_slots = del_by_page[p_idx]
        old_sc_pages: dict[int, list[dict[str, Any] | None]] = {}
        for layer in root_layers:
            lid = int(layer["layer_id"])
            loaded = base_snap._load_sidecar_page(layers_by_id[lid], p_idx)
            old_sc_pages[lid] = list(loaded) if loaded else [None] * len(old_entries)

        surv_base_entries: list[dict[str, Any]] = []
        surv_sc_slots_by_lid: dict[int, list[dict[str, Any] | None]] = {
            int(layer["layer_id"]): [] for layer in root_layers
        }
        page_remap: dict[str, tuple[str | None, dict[int, int] | None]] = {}

        for slot_idx, old_ent in enumerate(old_entries):
            old_uuid = str(old_ent["chunk_uuid_hex"])
            if slot_idx not in page_del_slots:
                surv_base_entries.append(dict(old_ent))
                for lid in surv_sc_slots_by_lid:
                    sc_s = old_sc_pages[lid][slot_idx]
                    surv_sc_slots_by_lid[lid].append(dict(sc_s) if sc_s is not None else None)
                continue

            nrows = int(old_ent["num_rows"])
            del_set = page_del_slots[slot_idx] | existing_del_map.get(old_uuid, set())
            keep_indices = [r for r in range(nrows) if r not in del_set]
            if not keep_indices:
                base_byte_delta -= int(old_ent.get("chunk_bytes", 0))
                for lid in surv_sc_slots_by_lid:
                    sc_s = old_sc_pages[lid][slot_idx]
                    if sc_s is not None:
                        sidecar_byte_deltas[lid] -= int(sc_s.get("chunk_bytes", 0))
                page_remap[old_uuid] = (None, None)
                continue

            chunk_base_cols = list(base_only_col_names)
            for cname, cmeta in active_cols.items():
                lid = col_layer[cname]
                if lid == 0:
                    continue
                res = res_map[int(cmeta["logical_column_id"])]
                if (
                    (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
                    and int(res.get("fallback_layer_id", 0)) == 0
                    and old_sc_pages[lid][slot_idx] is None
                ):
                    chunk_base_cols.append(cname)

            folded_overlay_lids_del: set[int] = set()
            if not chunk_base_cols:
                for cname, cmeta in active_cols.items():
                    lid = col_layer[cname]
                    if lid == 0:
                        continue
                    res = res_map[int(cmeta["logical_column_id"])]
                    if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                        res.get("fallback_layer_id", 0)
                    ) == 0:
                        chunk_base_cols.append(cname)
                        folded_overlay_lids_del.add(lid)

            col_data = base_snap._read_chunk_columns(
                p_idx, slot_idx, old_ent, chunk_base_cols, sidecar_page_cache=sidecar_cache
            )
            sliced_base = {c: _slice_column(col_data[c], keep_indices) for c in chunk_base_cols}
            del_ts_overrides = _preserve_existing_col_dtypes(sliced_base, active_cols)
            chunk_cids = {c: base_col_ids[c] for c in chunk_base_cols}
            id_to_name = {cid: c for c, cid in chunk_cids.items()}
            chunk_codecs = _extract_chunk_codecs(old_ent, id_to_name, group_layouts_json)
            if codecs:
                chunk_codecs.update({c: v for c, v in codecs.items() if c in chunk_cids})

            n_kept, rust_cols, sdescs = infer_and_pack_columns(sliced_base, chunk_cids, codecs=chunk_codecs or None)
            _apply_ts_overrides(rust_cols, sdescs, del_ts_overrides)
            _sanitize_bitpack_codecs(rust_cols)
            _validate_and_widen_schema(new_root, sdescs, active_cols)

            new_ent = _write_base_chunk(
                store,
                rust_cols,
                n_kept,
                enc_key_id=enc_key_id,
                dek=dek,
                pytree_spec=existing_pytree,
                written_local_rels=written_local_rels,
            )
            all_new_entries_for_layouts.append(new_ent)
            base_byte_delta += int(new_ent.get("chunk_bytes", 0)) - int(old_ent.get("chunk_bytes", 0))
            surv_base_entries.append(new_ent)

            old_to_new = {old_r: new_r for new_r, old_r in enumerate(keep_indices)}
            page_remap[old_uuid] = (str(new_ent["chunk_uuid_hex"]), old_to_new)

            for layer in root_layers:
                lid = int(layer["layer_id"])
                old_slot = old_sc_pages[lid][slot_idx]
                if old_slot is None:
                    surv_sc_slots_by_lid[lid].append(None)
                    continue
                l_cids = sidecar_col_ids_by_layer.get(lid, {})
                if not l_cids or lid in folded_overlay_lids_del:
                    sidecar_byte_deltas[lid] -= int(old_slot.get("chunk_bytes", 0))
                    surv_sc_slots_by_lid[lid].append(None)
                    continue
                layer_cols = list(l_cids.keys())
                sc_data = base_snap._read_chunk_columns(
                    p_idx, slot_idx, old_ent, layer_cols, sidecar_page_cache=sidecar_cache
                )
                sliced_sc = {c: _slice_column(sc_data[c], keep_indices) for c in layer_cols}
                sc_del_ts_overrides = _preserve_existing_col_dtypes(sliced_sc, active_cols)
                sc_id_to_name = {cid: c for c, cid in l_cids.items()}
                sc_codecs = _extract_chunk_codecs(old_slot, sc_id_to_name, group_layouts_json)
                if codecs:
                    sc_codecs.update({c: v for c, v in codecs.items() if c in l_cids})
                n_sc, sc_rust_cols, sc_sdescs = infer_and_pack_columns(sliced_sc, l_cids, codecs=sc_codecs or None)
                _apply_ts_overrides(sc_rust_cols, sc_sdescs, sc_del_ts_overrides)
                _sanitize_bitpack_codecs(sc_rust_cols)
                _validate_and_widen_schema(new_root, sc_sdescs, active_cols)
                new_slot = _write_sidecar_chunk(
                    store,
                    sc_rust_cols,
                    n_sc,
                    base_ent=new_ent,
                    base_snap_hash_hex=base_snap_hash_hex,
                    enc_key_id=enc_key_id,
                    dek=dek,
                    written_local_rels=written_local_rels,
                )
                all_new_entries_for_layouts.append(new_slot)
                sidecar_byte_deltas[lid] += int(new_slot.get("chunk_bytes", 0)) - int(old_slot.get("chunk_bytes", 0))
                surv_sc_slots_by_lid[lid].append(new_slot)

        if not surv_base_entries:
            dropped_pages.add(p_idx)
            continue

        touched_pages_base_entries[p_idx] = surv_base_entries
        chunk_remap_by_page[p_idx] = page_remap
        new_base_hashes.append(_encode_and_put_base_page(store, surv_base_entries, new_ca_keys))
        new_row_prefix.append(new_row_prefix[-1] + sum(int(e["num_rows"]) for e in surv_base_entries))
        if have_chunk_prefix:
            new_chunk_prefix.append(new_chunk_prefix[-1] + len(surv_base_entries))
        for layer in root_layers:
            lid = int(layer["layer_id"])
            new_sidecar_hashes_by_lid[lid].append(
                _encode_and_put_sidecar_page(store, str(layer["layer_name"]), surv_sc_slots_by_lid[lid], new_ca_keys)
            )

    new_root["base_pages"]["page_hashes"] = new_base_hashes
    new_root["base_pages"]["page_row_prefix"] = new_row_prefix
    if have_chunk_prefix:
        new_root["base_pages"]["page_chunk_prefix"] = new_chunk_prefix
    new_root["meta"]["total_rows"] = int(new_row_prefix[-1])
    if have_chunk_prefix:
        new_root["meta"]["total_chunks"] = int(new_chunk_prefix[-1])
    else:
        surv_chunks = 0
        for p_idx in range(num_pages):
            if p_idx in dropped_pages:
                continue
            if p_idx in touched_pages_base_entries:
                surv_chunks += len(touched_pages_base_entries[p_idx])
            else:
                surv_chunks += len(base_snap._load_base_page(p_idx))
        new_root["meta"]["total_chunks"] = surv_chunks
    new_root["meta"]["total_base_bytes"] = max(0, int(new_root["meta"].get("total_base_bytes", 0)) + base_byte_delta)

    for layer in root_layers:
        lid = int(layer["layer_id"])
        layer["sidecar_page_hashes"] = new_sidecar_hashes_by_lid[lid]
        layer["total_bytes"] = max(0, int(layer.get("total_bytes", 0)) + sidecar_byte_deltas[lid])

    _sync_selection_views_cow(
        store,
        base_snap,
        new_root,
        touched_pages_base_entries=touched_pages_base_entries,
        chunk_remap_by_page=chunk_remap_by_page,
        dropped_pages=dropped_pages,
        appended_page_count=0,
        new_ca_keys=new_ca_keys,
    )
    _sync_deletion_vector_cow(
        store,
        base_snap,
        new_root,
        touched_pages_base_entries=touched_pages_base_entries,
        chunk_remap_by_page=chunk_remap_by_page,
        dropped_pages=dropped_pages,
        appended_page_count=0,
        new_ca_keys=new_ca_keys,
    )

    if all_new_entries_for_layouts:
        new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
            new_root["schema"].get("group_layouts_json", "{}"), all_new_entries_for_layouts
        )

    _sync_local_paths(store, written_local_rels)
    return total_deleted


def branch_delete(
    branch: Branch,
    *,
    indices: Iterable[int] | None = None,
    where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
    on: str | None = None,
    keys: Iterable[Any] | None = None,
    input_columns: list[str] | None = None,
    codecs: dict[str, tuple[int, int]] | None = None,
    strategy: str = "auto",
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot:
    """Copy-on-write MVCC row deletion on ``branch`` (by ``indices=``, ``where=``, or ``on=`` + ``keys=``)."""
    branch._repo._ensure_cas_verified()
    modes = int(indices is not None) + int(where is not None) + int(on is not None)
    if modes != 1:
        raise ValueError("Pass exactly one of `indices=`, `where=`, or `on=` + `keys=`.")
    if on is not None and keys is None:
        raise ValueError("`delete(on=...)` requires `keys=[...]`.")
    if strategy not in ("auto", "dv", "rewrite"):
        raise ValueError(f"Unknown delete strategy {strategy!r}; expected 'auto', 'dv', or 'rewrite'")

    if strategy in ("auto", "dv"):
        idx_arg = list(indices) if indices is not None else None
        keys_arg = list(keys) if keys is not None else None
        rust_snap = try_rust_delete_dv(
            branch,
            indices=idx_arg,
            where=where,
            on=on,
            keys=keys_arg,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )
        if rust_snap is not None:
            return rust_snap
        indices = idx_arg
        keys = keys_arg
    elif strategy == "rewrite":
        idx_arg = list(indices) if indices is not None else None
        keys_arg = list(keys) if keys is not None else None
        rust_snap = try_rust_transform_rewrite(
            branch,
            mode="delete",
            indices=idx_arg,
            where=where,
            on=on,
            keys=keys_arg,
            codecs=codecs,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )
        if rust_snap is not None:
            return rust_snap
        indices = idx_arg
        keys = keys_arg

    repo = branch._repo
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    deletions_by_chunk = _plan_cow_delete_rows(
        base_snap,
        indices=indices,
        where=where,
        on=on,
        keys=keys,
        input_columns=input_columns,
        sidecar_cache=sidecar_cache,
    )
    total_deleted = sum(len(s) for s in deletions_by_chunk.values())
    if total_deleted == 0:
        return base_snap

    enc_key_id, dek = repo._resolve_write_encryption(key_id)
    tx_id = uuid.uuid4().hex

    # Honor strategy="dv"/"auto" even when predicate evaluation ran in Python (callable where / .str.*)!
    if strategy in ("auto", "dv"):
        from litdata.ldv2._crud_rust import _apply_delete_dv_to_root

        candidate_chunks_dv = [
            (p_idx, slot_idx, base_snap._load_base_page(p_idx)[slot_idx])
            for (p_idx, slot_idx) in sorted(deletions_by_chunk.keys())
        ]
        explicit_rows_dv = {ck: sorted(s) for ck, s in deletions_by_chunk.items()}
        with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            new_root_dv = json.loads(json.dumps(base_snap._root))
            new_ca_keys_dv: list[str] = []
            applied = _apply_delete_dv_to_root(
                base_snap,
                new_root_dv,
                candidate_chunks=candidate_chunks_dv,
                explicit_rows_by_chunk=explicit_rows_dv,
                rust_pred=None,
                pred_cols=set(),
                max_workers=max_workers,
                sidecar_cache=sidecar_cache,
                new_ca_keys=new_ca_keys_dv,
            )
            if applied is not None:
                if applied == 0:
                    return base_snap
                return repo._commit_new_snapshot(
                    branch_name=branch.name,
                    parent_ref_doc=ref_doc,
                    parent_ref_meta=ref_meta,
                    new_root=new_root_dv,
                    tx_id=tx_id,
                    lease=lease,
                    newly_written_ca_keys=new_ca_keys_dv,
                    message=message or f"Delete {applied} row(s) via deletion vector",
                    author=author,
                    metadata=metadata,
                    key_id=enc_key_id,
                )

    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        new_root = json.loads(json.dumps(base_snap._root))
        new_ca_keys: list[str] = []
        _apply_cow_delete_to_root(
            branch,
            base_snap=base_snap,
            new_root=new_root,
            deletions_by_chunk=deletions_by_chunk,
            codecs=codecs,
            enc_key_id=enc_key_id,
            dek=dek,
            sidecar_cache=sidecar_cache,
            new_ca_keys=new_ca_keys,
        )
        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or f"Delete {total_deleted} row(s)",
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def _dedupe_empty_schema_upsert_records(records: Iterable[dict[str, Any]], *, on: str) -> list[dict[str, Any]]:
    """Validate and deduplicate upsert records (last-write-wins on non-null non-NaN keys) for an empty repo."""
    incoming_by_key: dict[Any, dict[str, Any]] = {}
    unmatchable: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping) or on not in rec:
            raise KeyError(f"Each record in `upsert(..., on={on!r})` must contain key column {on!r}")
        raw_k = rec[on]
        if isinstance(raw_k, np.generic):
            raw_k = raw_k.item()
        if raw_k is None or (isinstance(raw_k, float) and math.isnan(raw_k)):
            unmatchable.append(dict(rec))
            continue
        incoming_by_key[raw_k] = dict(rec)
    return list(incoming_by_key.values()) + unmatchable


def _plan_cow_upsert_patches_and_inserts(
    base_snap: Snapshot,
    records: Iterable[dict[str, Any]],
    *,
    on: str,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> tuple[dict[tuple[int, int], dict[int, dict[str, Any]]], list[dict[str, Any]]]:
    """Plan matched per-chunk patches and unmatched insert records for CoW upsert."""
    active_cols, res_map, layers_by_id, _base_cids, _sc_cids, _col_layer = _build_column_layout(base_snap)
    if on not in active_cols:
        raise KeyError(f"Key column {on!r} not found in snapshot {base_snap.id!r}")

    from litdata.ldv2._crud_rust import _canonicalize_key_for_col

    key_meta = active_cols[on]
    # Preserve insertion order; last-write-wins for duplicate non-null keys within the same upsert batch.
    # SQL NULL != NULL: records with `rec[on] is None` (or NaN) never match existing rows and are inserted.
    incoming_by_key: dict[Any, dict[str, Any]] = {}
    unmatchable_key_records: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping) or on not in rec:
            raise KeyError(f"Each record in `upsert(..., on={on!r})` must contain key column {on!r}")
        raw_k = rec[on]
        if raw_k is None:
            unmatchable_key_records.append(dict(rec))
            continue
        ck = _canonicalize_key_for_col(key_meta, raw_k)
        if ck is None:
            unmatchable_key_records.append(dict(rec))
            continue
        incoming_by_key[ck] = dict(rec)
    if not incoming_by_key and not unmatchable_key_records:
        return {}, []

    chunk_patches: dict[tuple[int, int], dict[int, dict[str, Any]]] = {}
    matched_keys: set[Any] = set()

    if incoming_by_key:
        expr = col(on).isin(list(incoming_by_key.keys()))
        flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, {on})
        num_pages = len(base_snap._root["base_pages"]["page_hashes"])

        has_dels = base_snap._has_active_deletions()
        for p_idx in range(num_pages):
            page_entries = base_snap._load_base_page(p_idx)
            del_rows_by_chunk = (
                base_snap._load_deletion_page(p_idx, {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries})
                if has_dels
                else {}
            )
            for slot_idx, ent in enumerate(page_entries):
                nrows = int(ent["num_rows"])
                if nrows == 0:
                    continue
                del_set = del_rows_by_chunk.get(str(ent["chunk_uuid_hex"]))
                if del_set and len(del_set) >= nrows:
                    continue
                if _can_prune_chunk_for_expr(
                    expr,
                    p_idx,
                    slot_idx,
                    ent,
                    base_snap,
                    active_cols,
                    res_map,
                    layers_by_id,
                    flid_to_base,
                    sc_flid_to_name,
                    ref_sc_layers,
                    {on},
                    sidecar_cache,
                ):
                    continue
                key_vals = base_snap._read_chunk_columns(p_idx, slot_idx, ent, [on], sidecar_page_cache=sidecar_cache)[
                    on
                ]
                for local_i in range(nrows):
                    if del_set and local_i in del_set:
                        continue
                    kv = _extract_row_val(key_vals, local_i)
                    if kv is None:
                        continue
                    ck = _canonicalize_key_for_col(key_meta, kv)
                    rec = incoming_by_key.get(ck) if ck is not None else None
                    if rec is not None:
                        matched_keys.add(ck)
                        patch = {c_k: c_v for c_k, c_v in rec.items() if c_k != on}
                        if patch:
                            chunk_patches.setdefault((p_idx, slot_idx), {})[local_i] = patch

    new_records = [rec for k, rec in incoming_by_key.items() if k not in matched_keys] + unmatchable_key_records
    return chunk_patches, new_records


def branch_upsert(
    branch: Branch,
    records: Iterable[dict[str, Any]],
    *,
    on: str,
    chunk_size: int | None = None,
    chunk_bytes: int = 64 * 1024 * 1024,
    codecs: dict[str, tuple[int, int]] | None = None,
    strategy: str = "auto",
    allow_new_columns: bool = False,
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot:
    """Atomically update existing rows matching key column ``on=`` and append unmatched new rows in one MVCC commit."""
    branch._repo._ensure_cas_verified()
    if strategy not in ("auto", "overlay", "rewrite"):
        raise ValueError(f"Unknown upsert strategy {strategy!r}; expected 'auto', 'overlay', or 'rewrite'")
    records_list = [dict(r) if isinstance(r, Mapping) else r for r in records]
    if not records_list:
        return branch.snapshot()

    ref_doc, ref_meta = branch.head_ref()
    base_snap = branch._repo.snapshot(ref_doc["snapshot_id"])
    active_cols_initial = base_snap._active_columns_by_name()

    # Empty initial repository (0 rows, 0 columns): every record is an insert establishing the initial base schema.
    if not active_cols_initial and base_snap.total_rows == 0:
        from litdata.ldv2._crud_rust import _append_records_to_root

        dedup_recs = _dedupe_empty_schema_upsert_records(records_list, on=on)
        if not dedup_recs:
            return base_snap
        repo = branch._repo
        enc_key_id, _ = repo._resolve_write_encryption(key_id)
        tx_id = uuid.uuid4().hex
        with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            new_root = json.loads(json.dumps(base_snap._root))
            new_ca_keys: list[str] = []
            n_ins = _append_records_to_root(
                branch,
                base_snap,
                new_root,
                records=dedup_recs,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                user_codecs=codecs,
                enc_key_id=enc_key_id,
                new_ca_keys=new_ca_keys,
            )
            if n_ins == 0:
                return base_snap
            return repo._commit_new_snapshot(
                branch_name=branch.name,
                parent_ref_doc=ref_doc,
                parent_ref_meta=ref_meta,
                new_root=new_root,
                tx_id=tx_id,
                lease=lease,
                newly_written_ca_keys=new_ca_keys,
                message=message or f"Upsert (0 updated, {n_ins} inserted)",
                author=author,
                metadata=metadata,
                key_id=enc_key_id,
            )

    new_col_names = sorted(
        {k for r in records_list if isinstance(r, Mapping) for k in r} - set(active_cols_initial.keys())
    )
    if new_col_names and not allow_new_columns:
        raise SchemaEvolutionError(
            f"Upserted records contain unknown column(s): {new_col_names} (pass allow_new_columns=True to widen schema)"
        )

    if not new_col_names and strategy in ("auto", "overlay"):
        rust_snap = try_rust_upsert(
            branch,
            records_list,
            on=on,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            codecs=codecs,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )
        if rust_snap is not None:
            return rust_snap

    plan_snap = base_snap
    pre_mutated_root: dict[str, Any] | None = None
    if new_col_names and allow_new_columns:
        from litdata.ldv2.snapshot import Snapshot as SnapshotCls

        pre_mutated_root = json.loads(json.dumps(base_snap._root))
        _register_new_columns_in_root(pre_mutated_root, records_list, new_col_names)
        plan_snap = SnapshotCls(branch._repo, json.loads(json.dumps(pre_mutated_root)))

    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    chunk_patches, new_records = _plan_cow_upsert_patches_and_inserts(
        plan_snap, records_list, on=on, sidecar_cache=sidecar_cache
    )
    n_upd = sum(len(m) for m in chunk_patches.values())
    n_ins = len(new_records)
    if n_upd == 0 and n_ins == 0 and pre_mutated_root is None:
        return base_snap

    return _apply_cow_updates_and_optionally_append(
        branch,
        base_snap=plan_snap,
        ref_doc=ref_doc,
        ref_meta=ref_meta,
        chunk_patches=chunk_patches,
        new_records=new_records or None,
        chunk_size=chunk_size,
        chunk_bytes=chunk_bytes,
        user_codecs=codecs,
        message=message or f"Upsert ({n_upd} updated, {n_ins} inserted)",
        author=author,
        metadata=metadata,
        key_id=key_id,
        pre_mutated_root=pre_mutated_root,
    )


def branch_compact(
    branch: Branch,
    *,
    target_chunk_bytes: int = 64 * 1024 * 1024,
    chunk_size: int | None = None,
    fold_sidecars: bool = False,
    view: str | None = None,
    codecs: dict[str, tuple[int, int]] | None = None,
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot:
    """Re-pack fragmented chunks cleanly into target-sized `.ld2` shards, optionally folding sidecars or a view."""
    branch._repo._ensure_cas_verified()
    if target_chunk_bytes <= 0:
        raise ValueError("`target_chunk_bytes` must be positive")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("`chunk_size` must be positive")

    rust_snap = try_rust_compact(
        branch,
        target_chunk_bytes=target_chunk_bytes,
        chunk_size=chunk_size,
        fold_sidecars=fold_sidecars,
        view=view,
        codecs=codecs,
        max_workers=max_workers,
        message=message,
        author=author,
        metadata=metadata,
        key_id=key_id,
    )
    if rust_snap is not None:
        return rust_snap

    repo = branch._repo
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer = _build_column_layout(
        base_snap
    )
    if view is not None:
        base_snap._view_entry(view)  # validate existence upfront

    enc_key_id, dek = repo._resolve_write_encryption(key_id)
    store = repo._get_store()
    tx_id = uuid.uuid4().hex
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    existing_pytree = str(base_snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")

    all_active_col_names = list(active_cols.keys())
    base_only_col_names = [c for c, lid in col_layer.items() if lid == 0]
    preserve_views = base_snap._root.get("selection_views", []) if view is None else []

    from litdata.ldv2.repo import _estimate_row_bytes

    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        new_root = json.loads(json.dumps(base_snap._root))
        new_ca_keys: list[str] = []
        written_local_rels: list[str] = []
        all_new_entries_for_layouts: list[dict[str, Any]] = []

        if fold_sidecars:
            # Fold all active columns into base layer 0 with clean 0..K-1 file-local IDs
            target_base_col_ids = {cname: idx for idx, cname in enumerate(all_active_col_names)}
            active_res_by_lcid = {int(r["logical_column_id"]): r for r in new_root["resolution"]}
            for cname, flid in target_base_col_ids.items():
                lcid = int(active_cols[cname]["logical_column_id"])
                res_doc = active_res_by_lcid.get(lcid)
                if res_doc is not None:
                    res_doc["layer_id"] = 0
                    res_doc["file_local_column_id"] = flid
                    res_doc["flags"] = 0
                    res_doc["fallback_layer_id"] = 0
                    res_doc["fallback_file_local_column_id"] = 0
            # Prune tombstoned columns' dangling resolution.layer_id references!
            for res_doc in new_root["resolution"]:
                if int(res_doc.get("layer_id", 0)) != 0 or int(res_doc.get("fallback_layer_id", 0)) != 0:
                    res_doc["layer_id"] = 0
                    res_doc["flags"] = 0
                    res_doc["fallback_layer_id"] = 0
                    res_doc["fallback_file_local_column_id"] = 0
            new_root["sidecar_layers"] = []
            kept_layers: list[dict[str, Any]] = []
        else:
            # Always fold base-overlay layers (created by `update`/`upsert`) into base even when fold_sidecars=False!
            from litdata.ldv2._crud_rust import is_base_overlay_layer

            overlay_lids: set[int] = set()
            for layer in new_root.get("sidecar_layers", []):
                lid = int(layer["layer_id"])
                l_cids = sidecar_col_ids_by_layer.get(lid, {})
                if is_base_overlay_layer(layer, active_cols, res_map) or not l_cids:
                    overlay_lids.add(lid)
            target_base_col_ids = {c: base_col_ids[c] for c in base_only_col_names}
            next_base_flid = (max(target_base_col_ids.values()) + 1) if target_base_col_ids else 0
            for cname, cmeta in active_cols.items():
                lcid = int(cmeta["logical_column_id"])
                res_doc = next((r for r in new_root.get("resolution", []) if int(r["logical_column_id"]) == lcid), None)
                if res_doc is not None and int(res_doc["layer_id"]) in overlay_lids:
                    fb_flid = (
                        int(res_doc["fallback_file_local_column_id"])
                        if (int(res_doc.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
                        and int(res_doc.get("fallback_layer_id", 0)) == 0
                        else next_base_flid
                    )
                    if fb_flid in target_base_col_ids.values():
                        fb_flid = next_base_flid
                    next_base_flid = max(next_base_flid, fb_flid + 1)
                    target_base_col_ids[cname] = fb_flid
                    res_doc["layer_id"] = 0
                    res_doc["file_local_column_id"] = fb_flid
                    res_doc["flags"] = 0
                    res_doc["fallback_layer_id"] = 0
                    res_doc["fallback_file_local_column_id"] = 0
            # Also clear any tombstoned/dangling column resolution referencing a removed overlay layer
            # without clobbering `layer_id` on active columns whose fallback pointed to a removed overlay.
            for res_doc in new_root.get("resolution", []):
                if int(res_doc.get("layer_id", 0)) in overlay_lids:
                    res_doc["layer_id"] = 0
                    res_doc["flags"] = 0
                    res_doc["fallback_layer_id"] = 0
                    res_doc["fallback_file_local_column_id"] = 0
                elif int(res_doc.get("fallback_layer_id", 0)) in overlay_lids:
                    res_doc["flags"] = 0
                    res_doc["fallback_layer_id"] = 0
                    res_doc["fallback_file_local_column_id"] = 0
            kept_layers = [
                layer for layer in new_root.get("sidecar_layers", []) if int(layer["layer_id"]) not in overlay_lids
            ]
            new_root["sidecar_layers"] = kept_layers

        new_base_entries: list[dict[str, Any]] = []
        new_sidecar_entries_by_lid: dict[int, list[dict[str, Any] | None]] = {
            int(layer["layer_id"]): [] for layer in kept_layers
        }
        # Track per-view surviving chunk memberships across compacted chunks when view is None
        view_has_weights: dict[str, bool] = {}
        view_chunks_per_new_chunk: dict[str, list[dict[str, Any] | None]] = {
            str(v["view_name"]): [] for v in preserve_views
        }

        buf_rows: dict[str, list[Any]] = {c: [] for c in all_active_col_names}
        # Per-view buffered flags & optional weights aligned 1:1 with buf_rows
        buf_view_selected: dict[str, list[bool]] = {str(v["view_name"]): [] for v in preserve_views}
        buf_view_weights: dict[str, list[float | None]] = {str(v["view_name"]): [] for v in preserve_views}
        buf_len = 0
        buf_est_bytes = 0

        def _coerce_buf_col(cname: str, vals: list[Any]) -> Any:
            cmeta = active_cols.get(cname)
            if cmeta is None or any(v is None for v in vals):
                return vals
            np_dt = _TYPE_ID_TO_NP_DTYPE.get(int(cmeta["logical_type_id"]))
            if np_dt is None:
                return vals
            try:
                return np.asarray(vals, dtype=np_dt)
            except (OverflowError, TypeError, ValueError):
                return vals

        def _flush_compacted_chunk() -> None:
            nonlocal buf_len, buf_est_bytes
            if buf_len == 0:
                return
            if fold_sidecars:
                b_batch = {c: _coerce_buf_col(c, buf_rows[c]) for c in all_active_col_names}
                b_cids = target_base_col_ids
            else:
                b_batch = {c: _coerce_buf_col(c, buf_rows[c]) for c in target_base_col_ids}
                b_cids = target_base_col_ids

            b_ts = _preserve_existing_col_dtypes(b_batch, active_cols)
            b_codecs = {c: v for c, v in (codecs or {}).items() if c in b_cids}
            n_b, b_rust_cols, b_sdescs = infer_and_pack_columns(b_batch, b_cids, codecs=b_codecs or None)
            _apply_ts_overrides(b_rust_cols, b_sdescs, b_ts)
            _sanitize_bitpack_codecs(b_rust_cols)
            _validate_and_widen_schema(new_root, b_sdescs, active_cols)

            b_ent = _write_base_chunk(
                store,
                b_rust_cols,
                n_b,
                enc_key_id=enc_key_id,
                dek=dek,
                pytree_spec=existing_pytree,
                written_local_rels=written_local_rels,
            )
            new_base_entries.append(b_ent)
            all_new_entries_for_layouts.append(b_ent)

            if not fold_sidecars:
                for layer in kept_layers:
                    lid = int(layer["layer_id"])
                    l_cids = sidecar_col_ids_by_layer.get(lid, {})
                    if not l_cids:
                        new_sidecar_entries_by_lid[lid].append(None)
                        continue
                    s_batch = {c: _coerce_buf_col(c, buf_rows[c]) for c in l_cids}
                    s_ts = _preserve_existing_col_dtypes(s_batch, active_cols)
                    s_codecs = {c: v for c, v in (codecs or {}).items() if c in l_cids}
                    n_s, s_rust_cols, s_sdescs = infer_and_pack_columns(s_batch, l_cids, codecs=s_codecs or None)
                    _apply_ts_overrides(s_rust_cols, s_sdescs, s_ts)
                    _sanitize_bitpack_codecs(s_rust_cols)
                    _validate_and_widen_schema(new_root, s_sdescs, active_cols)
                    s_slot = _write_sidecar_chunk(
                        store,
                        s_rust_cols,
                        n_s,
                        base_ent=b_ent,
                        base_snap_hash_hex=base_snap_hash_hex,
                        enc_key_id=enc_key_id,
                        dek=dek,
                        written_local_rels=written_local_rels,
                    )
                    new_sidecar_entries_by_lid[lid].append(s_slot)
                    all_new_entries_for_layouts.append(s_slot)

            for v_doc in preserve_views:
                vname = str(v_doc["view_name"])
                sel_flags = buf_view_selected[vname]
                w_list = buf_view_weights[vname]
                kept_r = [i for i, keep in enumerate(sel_flags) if keep]
                if not kept_r:
                    view_chunks_per_new_chunk[vname].append(None)
                else:
                    has_w = view_has_weights.get(vname, False)
                    w_vals = [float(w) if (w := w_list[i]) is not None else 1.0 for i in kept_r] if has_w else None
                    view_chunks_per_new_chunk[vname].append(
                        {
                            "chunk_uuid_hex": str(b_ent["chunk_uuid_hex"]),
                            "rows": kept_r,
                            "weights": w_vals,
                        }
                    )

            for c in all_active_col_names:
                buf_rows[c] = []
            for v_doc in preserve_views:
                vname = str(v_doc["view_name"])
                buf_view_selected[vname] = []
                buf_view_weights[vname] = []
            buf_len = 0
            buf_est_bytes = 0

        # Stream every source chunk (filtered by `view` if requested) into compacted chunk buffers
        num_pages = len(base_snap._root["base_pages"]["page_hashes"])
        sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
        target_v_entry = base_snap._view_entry(view) if view is not None else None

        for p_idx in range(num_pages):
            if (
                target_v_entry is not None
                and _uuid_list_to_hex(target_v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX
            ):
                continue
            entries = base_snap._load_base_page(p_idx)
            base_rows_map = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}

            target_v_chunks: dict[str, dict[str, Any]] | None = None
            if target_v_entry is not None:
                target_v_chunks = base_snap._load_view_page(target_v_entry, p_idx, base_rows_map)
            del_rows_by_chunk = (
                base_snap._load_deletion_page(p_idx, base_rows_map) if base_snap._has_active_deletions() else {}
            )

            preserved_v_pages: dict[str, dict[str, dict[str, Any]]] = {}
            for v_doc in preserve_views:
                vname = str(v_doc["view_name"])
                v_map = base_snap._load_view_page(v_doc, p_idx, base_rows_map)
                preserved_v_pages[vname] = v_map
                if not view_has_weights.get(vname, False) and any(
                    vc.get("weights") is not None for vc in v_map.values()
                ):
                    view_has_weights[vname] = True

            for slot_idx, ent in enumerate(entries):
                nrows = int(ent["num_rows"])
                if nrows == 0:
                    continue
                cu = str(ent["chunk_uuid_hex"])
                del_set = del_rows_by_chunk.get(cu)
                local_rows: list[int] | None = None
                if target_v_chunks is not None:
                    vc = target_v_chunks.get(cu)
                    if vc is None or not vc.get("rows"):
                        continue
                    local_rows = [int(r) for r in vc["rows"] if not del_set or int(r) not in del_set]
                    if not local_rows:
                        continue
                elif del_set:
                    if len(del_set) >= nrows:
                        continue
                    local_rows = [r for r in range(nrows) if r not in del_set]

                batch = base_snap._read_chunk_columns(
                    p_idx,
                    slot_idx,
                    ent,
                    all_active_col_names,
                    local_row_indices=local_rows,
                    sidecar_page_cache=sidecar_cache,
                )
                n_batch = len(local_rows) if local_rows is not None else nrows
                if n_batch == 0:
                    continue

                # Precompute per-row view memberships for preserved views on this source chunk
                chunk_view_row_maps: dict[str, dict[int, float | None]] = {}
                for v_doc in preserve_views:
                    vname = str(v_doc["view_name"])
                    vc_p = preserved_v_pages[vname].get(cu)
                    if vc_p is None:
                        chunk_view_row_maps[vname] = {}
                    else:
                        v_rows = [int(r) for r in vc_p.get("rows") or []]
                        v_ws = vc_p.get("weights")
                        if v_ws is not None:
                            chunk_view_row_maps[vname] = {r: float(v_ws[k]) for k, r in enumerate(v_rows)}
                        else:
                            chunk_view_row_maps[vname] = dict.fromkeys(v_rows)

                for i in range(n_batch):
                    src_row = local_rows[i] if local_rows is not None else i
                    row_sample: dict[str, Any] = {}
                    for cname in all_active_col_names:
                        val = _extract_row_val(batch[cname], i)
                        buf_rows[cname].append(val)
                        row_sample[cname] = val
                    for v_doc in preserve_views:
                        vname = str(v_doc["view_name"])
                        rmap = chunk_view_row_maps[vname]
                        if src_row in rmap:
                            buf_view_selected[vname].append(True)
                            buf_view_weights[vname].append(rmap[src_row])
                        else:
                            buf_view_selected[vname].append(False)
                            buf_view_weights[vname].append(None)
                    buf_len += 1
                    buf_est_bytes += _estimate_row_bytes(row_sample)
                    if (chunk_size is not None and buf_len >= chunk_size) or buf_est_bytes >= target_chunk_bytes:
                        _flush_compacted_chunk()

        _flush_compacted_chunk()

        # Any kept sidecar layer whose compacted output chunks are all materialized (dense)
        # no longer needs a fallback chain to another layer!
        if not fold_sidecars and kept_layers:
            dense_kept_lids = {
                int(layer["layer_id"])
                for layer in kept_layers
                if all(s is not None for s in new_sidecar_entries_by_lid.get(int(layer["layer_id"]), []))
            }
            for res_doc in new_root.get("resolution", []):
                if int(res_doc.get("layer_id", 0)) in dense_kept_lids and int(res_doc.get("fallback_layer_id", 0)) != 0:
                    res_doc["flags"] = 0
                    res_doc["fallback_layer_id"] = 0
                    res_doc["fallback_file_local_column_id"] = 0

        # Pack compacted base chunks + sidecar chunks + preserved views into fresh LDPG / LDSV pages
        new_base_hashes: list[list[int]] = []
        new_row_prefix: list[int] = [0]
        new_chunk_prefix: list[int] = [0]
        new_sc_hashes: dict[int, list[list[int]]] = {int(layer["layer_id"]): [] for layer in kept_layers}
        new_sc_bytes: dict[int, int] = {int(layer["layer_id"]): 0 for layer in kept_layers}
        new_view_docs: list[dict[str, Any]] = []

        if new_base_entries:
            sample = new_base_entries[0]
            max_spans = max((len(e.get("spans", [])) for e in new_base_entries), default=0)
            omit_spans = max_spans > 64
            eff_spans = 0 if omit_spans else len(sample.get("spans", []))
            entry_bytes = 104 + 112 * eff_spans + 24 * len(sample.get("zone_maps", []))
            per_page = rs.ldv2_compute_chunks_per_page(entry_bytes)

            view_hashes_acc: dict[str, list[list[int]]] = {str(v["view_name"]): [] for v in preserve_views}
            view_vrp_acc: dict[str, list[int]] = {str(v["view_name"]): [0] for v in preserve_views}
            view_vwp_acc: dict[str, list[float]] = {str(v["view_name"]): [0.0] for v in preserve_views}

            for start_i in range(0, len(new_base_entries), per_page):
                c_slice = new_base_entries[start_i : start_i + per_page]
                new_base_hashes.append(_encode_and_put_base_page(store, c_slice, new_ca_keys))
                new_row_prefix.append(new_row_prefix[-1] + sum(int(e["num_rows"]) for e in c_slice))
                new_chunk_prefix.append(new_chunk_prefix[-1] + len(c_slice))

                for layer in kept_layers:
                    lid = int(layer["layer_id"])
                    s_slice = new_sidecar_entries_by_lid[lid][start_i : start_i + per_page]
                    new_sc_hashes[lid].append(
                        _encode_and_put_sidecar_page(store, str(layer["layer_name"]), s_slice, new_ca_keys)
                    )
                    new_sc_bytes[lid] += sum(int(s.get("chunk_bytes", 0)) for s in s_slice if s is not None)

                for v_doc in preserve_views:
                    vname = str(v_doc["view_name"])
                    v_slice = [
                        c for c in view_chunks_per_new_chunk[vname][start_i : start_i + per_page] if c is not None
                    ]
                    has_w = view_has_weights.get(vname, False)
                    view_hashes_acc[vname].append(_encode_and_put_view_page(store, vname, v_slice, has_w, new_ca_keys))
                    p_rows = sum(len(c["rows"]) for c in v_slice)
                    p_w = (
                        sum(float(sum(c["weights"])) for c in v_slice if c.get("weights") is not None)
                        if has_w
                        else float(p_rows)
                    )
                    view_vrp_acc[vname].append(view_vrp_acc[vname][-1] + p_rows)
                    view_vwp_acc[vname].append(view_vwp_acc[vname][-1] + p_w)

            for v_doc in preserve_views:
                vname = str(v_doc["view_name"])
                v_copy = dict(v_doc)
                v_copy["view_page_hashes"] = view_hashes_acc[vname]
                v_copy["view_page_row_prefix"] = view_vrp_acc[vname]
                v_copy["view_page_weight_prefix"] = view_vwp_acc[vname]
                v_copy["total_selected_rows"] = int(view_vrp_acc[vname][-1])
                new_view_docs.append(v_copy)
        elif preserve_views:
            for v_doc in preserve_views:
                v_copy = dict(v_doc)
                v_copy["view_page_hashes"] = []
                v_copy["view_page_row_prefix"] = [0]
                v_copy["view_page_weight_prefix"] = [0.0]
                v_copy["total_selected_rows"] = 0
                new_view_docs.append(v_copy)

        new_root["base_pages"]["page_hashes"] = new_base_hashes
        new_root["base_pages"]["page_row_prefix"] = new_row_prefix
        new_root["base_pages"]["page_chunk_prefix"] = new_chunk_prefix
        new_root["deletion_vector"] = None
        new_root["meta"]["total_rows"] = int(new_row_prefix[-1])
        new_root["meta"]["total_chunks"] = len(new_base_entries)
        new_root["meta"]["total_base_bytes"] = sum(int(e.get("chunk_bytes", 0)) for e in new_base_entries)

        for layer in kept_layers:
            lid = int(layer["layer_id"])
            layer["sidecar_page_hashes"] = new_sc_hashes[lid]
            layer["total_bytes"] = new_sc_bytes[lid]
        new_root["meta"]["total_sidecar_bytes"] = sum(new_sc_bytes.values())

        new_root["selection_views"] = new_view_docs
        new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json("{}", all_new_entries_for_layouts)
        if existing_pytree and existing_pytree != "{}":
            new_root["schema"]["pytree_spec_json"] = bind_pytree_spec_column_uuids(
                existing_pytree, new_root["schema"]["columns"]
            )

        _sync_local_paths(store, written_local_rels)
        if view is None and new_root.get("selection_views"):
            stale_declarative = {
                str(v["view_name"])
                for v in new_root["selection_views"]
                if bool(v.get("stale", False)) and bool(v.get("predicate_expr_json"))
            }
            if stale_declarative:
                from litdata.ldv2.branch import _refresh_views_in_root

                _refresh_views_in_root(
                    repo,
                    new_root,
                    page_indices=None,
                    modified_cols=None,
                    new_ca_keys=new_ca_keys,
                    max_workers=max_workers,
                    view_names=stale_declarative,
                    force_all_pages=True,
                )
        desc_parts = [f"{len(new_base_entries)} chunk(s)", f"{new_root['meta']['total_rows']} rows"]
        if fold_sidecars:
            desc_parts.append("sidecars folded")
        if view is not None:
            desc_parts.append(f"view={view!r}")
        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or f"Compact ({', '.join(desc_parts)})",
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )
