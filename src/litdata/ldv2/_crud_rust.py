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
"""Native Rust CRUD fast-path orchestration (Sparse/Dense Overlays, Deletion Vectors, Compaction, Transactions)."""

from __future__ import annotations

import base64
import json
import math
import uuid
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from litdata import _litdata_rs as rs
from litdata.ldv2._helpers import (
    _ZERO_HASH,
    _ZERO_HASH_HEX,
    _hex_to_uuid_list,
    _merge_group_layouts_json,
    _uuid_list_to_hex,
)
from litdata.ldv2.exceptions import SchemaEvolutionError
from litdata.ldv2.leases import WriterLease
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_NULLABLE,
    COL_SCHEMA_FLAG_TOMBSTONED,
    COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL,
    COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST,
    TYPE_BF16,
    TYPE_BINARY,
    TYPE_BOOL,
    TYPE_F16,
    TYPE_F32,
    TYPE_F64,
    TYPE_FIXED_TENSOR,
    TYPE_FP8_E4M3FN,
    TYPE_FP8_E5M2,
    TYPE_I8,
    TYPE_I16,
    TYPE_I32,
    TYPE_I64,
    TYPE_TIMESTAMP_NS,
    TYPE_TIMESTAMP_US,
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UTF8,
    ColumnExpr,
    RawTypedTensor,
    _f64_to_bf16_rne_f32,
    col,
    decode_default_value_bytes,
    eval_column_expr,
    try_compile_pred_to_rust,
)

if TYPE_CHECKING:
    from litdata.ldv2.branch import Branch
    from litdata.ldv2.snapshot import Snapshot

_INT_BOUNDS: dict[int, tuple[int, int, str]] = {
    TYPE_I8: (-128, 127, "I64"),
    TYPE_I16: (-32768, 32767, "I64"),
    TYPE_I32: (-(1 << 31), (1 << 31) - 1, "I64"),
    TYPE_I64: (-(1 << 63), (1 << 63) - 1, "I64"),
    TYPE_TIMESTAMP_US: (-(1 << 63), (1 << 63) - 1, "I64"),
    TYPE_TIMESTAMP_NS: (-(1 << 63), (1 << 63) - 1, "I64"),
    TYPE_U8: (0, 255, "U64"),
    TYPE_U16: (0, 65535, "U64"),
    TYPE_U32: (0, (1 << 32) - 1, "U64"),
    TYPE_U64: (0, (1 << 64) - 1, "U64"),
}
_FLOAT_TYPES = frozenset({TYPE_F16, TYPE_BF16, TYPE_F32, TYPE_F64})
_ELEM_DTYPE_TO_NP: dict[int, np.dtype[Any]] = {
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
}
_TORCH_DTYPE_NAME_TO_LDV2: dict[str, int] = {
    "bool": TYPE_BOOL,
    "int8": TYPE_I8,
    "int16": TYPE_I16,
    "int32": TYPE_I32,
    "int64": TYPE_I64,
    "uint8": TYPE_U8,
    "uint16": TYPE_U16,
    "uint32": TYPE_U32,
    "uint64": TYPE_U64,
    "float16": TYPE_F16,
    "bfloat16": TYPE_BF16,
    "float32": TYPE_F32,
    "float64": TYPE_F64,
    "float8_e4m3fn": TYPE_FP8_E4M3FN,
    "float8_e5m2": TYPE_FP8_E5M2,
}


def _base_hint_fields(ent: dict[str, Any]) -> dict[str, Any]:
    """Extract manifest-pinned identity + byte-span hints for verified 1-RTT Rust chunk reads."""
    return {
        "base_footer_auth_hex": ent.get("footer_auth_or_blake3_hex") or None,
        "chunk_bytes": int(ent.get("chunk_bytes", 0)),
        "footer_off": int(ent.get("footer_off", 0)),
        "footer_len": int(ent.get("footer_len", 0)),
        "spans": ent.get("spans") or None,
    }


def overlay_layer_name(cmeta: dict[str, Any]) -> str:
    """Deterministic per-column overlay layer name (valid under `validate_ref_name`)."""
    return f"overlay-{_uuid_list_to_hex(cmeta['column_uuid'])[:12]}"


def is_base_overlay_layer(
    layer: dict[str, Any],
    active_cols: dict[str, dict[str, Any]],
    res_map: dict[int, dict[str, Any]],
) -> bool:
    """True if `layer` is an internal per-column overlay layer falling back to base layer 0."""
    lid = int(layer["layer_id"])
    lname = str(layer.get("layer_name", ""))
    if not lname.startswith("overlay-"):
        return False
    layer_cols = [
        res_map[int(c["logical_column_id"])]
        for c in active_cols.values()
        if int(res_map[int(c["logical_column_id"])]["layer_id"]) == lid
    ]
    if not layer_cols:
        return True
    return all(
        (int(r.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(r.get("fallback_layer_id", 0)) == 0
        for r in layer_cols
    )


_RUST_PATCH_TYPES = frozenset(
    {
        TYPE_BOOL,
        *_INT_BOUNDS.keys(),
        *_FLOAT_TYPES,
        TYPE_UTF8,
        TYPE_BINARY,
        TYPE_FIXED_TENSOR,
    }
)


_F16_MAX = float(np.finfo(np.float16).max)
_F32_MAX = float(np.finfo(np.float32).max)
_BF16_MAX = 3.3895313892515355e38


def _float_fits_narrow_dtype(tid: int, fv: float) -> bool:
    if not np.isfinite(fv):
        return False
    if tid == TYPE_F32:
        with np.errstate(over="ignore"):
            return bool(np.isfinite(np.asarray(fv, dtype=np.float32)))
    if tid == TYPE_F16:
        with np.errstate(over="ignore"):
            return bool(np.isfinite(np.asarray(fv, dtype=np.float16)))
    if tid == TYPE_BF16:
        return _f64_to_bf16_rne_f32(fv) is not None
    return True


def _canonicalize_key_for_col(cmeta: dict[str, Any], val: Any) -> Any:
    """Canonicalize narrow-float / numpy scalar keys so colliding keys deduplicate cleanly.

    Returns ``None`` for unmatchable keys (``None``, IEEE-754 ``NaN``, or bool-vs-numeric type
    mismatches) so they never match existing rows or collide with unrelated keys in Python dicts.
    """
    if val is None:
        return None
    tid = int(cmeta["logical_type_id"])
    if isinstance(val, np.generic):
        val = val.item()
    if tid == TYPE_BOOL:
        return bool(val) if isinstance(val, bool) else None
    if (tid in _INT_BOUNDS or tid in _FLOAT_TYPES) and isinstance(val, bool):
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    if tid in (TYPE_F16, TYPE_F32, TYPE_BF16):
        if isinstance(val, int):
            try:
                fv = float(val)
            except OverflowError:
                return val
            if not math.isfinite(fv):
                return val
            if tid == TYPE_BF16:
                q_bf = _f64_to_bf16_rne_f32(fv)
                if q_bf is not None and int(q_bf) == val:
                    return 0.0 if q_bf == 0.0 else q_bf
                return val
            dt = np.float16 if tid == TYPE_F16 else np.float32
            with np.errstate(over="ignore"):
                q_arr = np.asarray(fv, dtype=dt)
            if np.isfinite(q_arr) and int(float(q_arr)) == val:
                qf = float(q_arr)
                return 0.0 if qf == 0.0 else qf
            return val
        if isinstance(val, float):
            if not math.isfinite(val):
                return val
            if tid == TYPE_BF16:
                q_bf = _f64_to_bf16_rne_f32(val)
                if q_bf is not None:
                    return 0.0 if q_bf == 0.0 else q_bf
                return val
            dt = np.float16 if tid == TYPE_F16 else np.float32
            with np.errstate(over="ignore"):
                q_arr = np.asarray(val, dtype=dt)
            if np.isfinite(q_arr):
                qf = float(q_arr)
                return 0.0 if qf == 0.0 else qf
            return val
    if tid == TYPE_F64 and isinstance(val, float) and val == 0.0:
        return 0.0
    return val


def encode_key_value_for_col(cmeta: dict[str, Any], val: Any) -> dict[str, Any] | None:
    """Encodes a lookup key for `rust_find_keys`, keeping exact `I64`/`U64` on float columns."""
    tid = int(cmeta["logical_type_id"])
    if tid in _FLOAT_TYPES and isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)):
        iv = int(val)
        if -(1 << 63) <= iv <= (1 << 63) - 1:
            return {"kind": "I64", "val": iv}
        if 0 <= iv <= (1 << 64) - 1:
            return {"kind": "U64", "val": iv}
        return None
    if tid in _FLOAT_TYPES and isinstance(val, (float, np.floating)):
        fv = float(val)
        if np.isnan(fv):
            return {"kind": "Null"}
        if not np.isfinite(fv):
            return None
        return {"kind": "F64", "val": fv}
    return encode_patch_value_for_col(cmeta, val)


def encode_patch_value_for_col(cmeta: dict[str, Any], val: Any) -> dict[str, Any] | None:
    """Encodes a patch value strictly matching `cmeta`'s existing dtype (returns `None` if widening/Python needed)."""
    tid = int(cmeta["logical_type_id"])
    if val is None:
        return {"kind": "Null"} if tid in _RUST_PATCH_TYPES else None
    if tid == TYPE_BOOL:
        if isinstance(val, (bool, np.bool_)):
            return {"kind": "Bool", "val": bool(val)}
        return None
    if tid in _INT_BOUNDS:
        if isinstance(val, (bool, np.bool_)):
            return None
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            lo, hi, kind = _INT_BOUNDS[tid]
            if lo <= iv <= hi:
                return {"kind": kind, "val": iv}
        return None
    if tid in _FLOAT_TYPES:
        if isinstance(val, (bool, np.bool_)):
            return None
        if isinstance(val, (int, float, np.integer, np.floating)):
            fv = float(val)
            if _float_fits_narrow_dtype(tid, fv):
                return {"kind": "F64", "val": fv}
        return None
    if tid == TYPE_UTF8:
        if isinstance(val, str):
            return {"kind": "Utf8", "val": val}
        return None
    if tid == TYPE_BINARY:
        if isinstance(val, (bytes, bytearray, memoryview)):
            return {"kind": "Binary", "val": base64.b64encode(bytes(val)).decode("ascii")}
        return None
    if tid == TYPE_FIXED_TENSOR:
        edid = int(cmeta.get("elem_dtype_id", 0))
        expected_shape = [int(d) for d in cmeta.get("shape", [])]
        if isinstance(val, RawTypedTensor):
            if val.elem_dtype_id == edid and list(val.shape) == expected_shape:
                return {"kind": "RawFixed", "val": base64.b64encode(bytes(val.raw_bytes)).decode("ascii")}
            return None
        # Support torch.Tensor (including bfloat16, float8_e4m3fn, float8_e5m2!) natively in Rust CRUD!
        if type(val).__module__ == "torch" and hasattr(val, "detach") and hasattr(val, "dtype"):
            t = val.detach().cpu().contiguous()
            dt_name = str(t.dtype).removeprefix("torch.")
            if _TORCH_DTYPE_NAME_TO_LDV2.get(dt_name) == edid and list(t.shape) == expected_shape:
                import torch

                raw_b = b"" if t.numel() == 0 else t.reshape(-1).view(torch.uint8).numpy().tobytes()
                return {"kind": "RawFixed", "val": base64.b64encode(raw_b).decode("ascii")}
            return None
        np_dt = _ELEM_DTYPE_TO_NP.get(edid)
        if (
            np_dt is not None
            and isinstance(val, np.ndarray)
            and list(val.shape) == expected_shape
            and val.dtype == np_dt
        ):
            return {"kind": "RawFixed", "val": base64.b64encode(np.ascontiguousarray(val).tobytes()).decode("ascii")}
        return None
    return None


def col_schema_spec_for_rust(
    cmeta: dict[str, Any],
    flid: int,
    *,
    user_codecs: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any] | None:
    """Builds a Rust `ColSchemaSpec` dict from a manifest column schema entry."""
    flags = int(cmeta.get("flags", 0))
    default_val: dict[str, Any] | None = None
    if (flags & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
        try:
            dv_arr = decode_default_value_bytes(cmeta, 1)
            dv0 = dv_arr[0]
            if isinstance(dv0, np.generic):
                dv0 = dv0.item()
            default_val = encode_patch_value_for_col(cmeta, dv0)
            if default_val is None:
                return None
        except Exception:
            return None

    spec: dict[str, Any] = {
        "name": str(cmeta["name"]),
        "file_local_column_id": int(flid),
        "logical_type_id": int(cmeta["logical_type_id"]),
        "elem_dtype_id": int(cmeta.get("elem_dtype_id", 0)),
        "list_depth": int(cmeta.get("list_depth", 0)),
        "shape": [int(d) for d in cmeta.get("shape", [])],
        "nullable": bool(flags & COL_SCHEMA_FLAG_NULLABLE),
    }
    if default_val is not None:
        spec["default_val"] = default_val
    if user_codecs and cmeta["name"] in user_codecs:
        cid, cparam = user_codecs[cmeta["name"]]
        spec["codec_id"] = int(cid)
        spec["codec_param"] = int(cparam)
    return spec


def _del_page_rel_for_page(base_snap: Snapshot, p_idx: int) -> str | None:
    dv = base_snap._root.get("deletion_vector")
    if dv is None or int(dv.get("total_deleted_rows", 0)) == 0:
        return None
    hashes = dv.get("del_page_hashes") or []
    if p_idx >= len(hashes):
        return None
    h_hex = _uuid_list_to_hex(hashes[p_idx])
    if h_hex == _ZERO_HASH_HEX:
        return None
    return f"deletions/{h_hex}.ldsv"


def col_read_source_for_chunk(
    cname: str,
    p_idx: int,
    slot_idx: int,
    base_snap: Snapshot,
    active_cols: dict[str, dict[str, Any]],
    res_map: dict[int, dict[str, Any]],
    layers_by_id: dict[int, dict[str, Any]],
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    base_ent: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolves a Rust `ColReadSource` dict for `(cname, p_idx, slot_idx)`. Returns `None` if unsupported."""
    from litdata.ldv2.exceptions import VerificationError

    cmeta = active_cols[cname]
    res = res_map[int(cmeta["logical_column_id"])]
    lid = int(res["layer_id"])
    flid = int(res["file_local_column_id"])
    if lid == 0:
        return {"src": "Base", "file_local_column_id": flid}

    layer = layers_by_id.get(lid)
    if layer is None:
        return {"src": "Default"}
    ck = (lid, p_idx)
    if ck not in sidecar_cache:
        sidecar_cache[ck] = base_snap._load_sidecar_page(layer, p_idx)
    slots = sidecar_cache[ck]
    slot = slots[slot_idx] if slot_idx < len(slots) else None

    if base_ent is None:
        base_entries = base_snap._load_base_page(p_idx)
        base_ent = base_entries[slot_idx] if slot_idx < len(base_entries) else None
    base_uuid = str(base_ent["chunk_uuid_hex"]) if base_ent is not None else None
    base_nrows = int(base_ent["num_rows"]) if base_ent is not None else None

    has_fb = (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
    fb_lid = int(res.get("fallback_layer_id", 0)) if has_fb else 0
    fb_flid = int(res.get("fallback_file_local_column_id", 0)) if has_fb else 0

    if slot is not None:
        if base_uuid is not None and (
            slot.get("base_chunk_uuid_hex") != base_uuid or int(slot.get("num_rows", -1)) != base_nrows
        ):
            raise VerificationError(
                f"Sidecar layer {lid} slot ({p_idx}, {slot_idx}) binding mismatch against base chunk {base_uuid}"
            )
        su = slot["sidecar_uuid_hex"]
        rel = f"sidecars/{su[:2]}/{su}.col.ld2"
        if (int(slot.get("file_flags", 0)) & 8) != 0 and not (has_fb and fb_lid == 0):
            # Sparse sidecar without direct base fallback is not supported in Rust ColReadSource
            return None
        return {
            "src": "Sidecar",
            "layer_id": lid,
            "rel_path": rel,
            "file_local_column_id": flid,
            "fallback_base_flid": fb_flid if (has_fb and fb_lid == 0) else None,
            "expected_uuid_hex": su,
            "expected_footer_auth_hex": slot.get("footer_auth_or_blake3_hex") or None,
            "chunk_bytes": int(slot.get("chunk_bytes", 0)),
        }

    # Slot is None -> follow fallback chain
    if has_fb:
        if fb_lid == 0:
            return {"src": "Base", "file_local_column_id": fb_flid}
        fb_layer = layers_by_id.get(fb_lid)
        if fb_layer is not None:
            fck = (fb_lid, p_idx)
            if fck not in sidecar_cache:
                sidecar_cache[fck] = base_snap._load_sidecar_page(fb_layer, p_idx)
            fslots = sidecar_cache[fck]
            fslot = fslots[slot_idx] if slot_idx < len(fslots) else None
            if fslot is not None:
                if base_uuid is not None and (
                    fslot.get("base_chunk_uuid_hex") != base_uuid or int(fslot.get("num_rows", -1)) != base_nrows
                ):
                    raise VerificationError(
                        f"Fallback sidecar layer {fb_lid} slot ({p_idx}, {slot_idx}) "
                        f"binding mismatch against base chunk {base_uuid}"
                    )
                if (int(fslot.get("file_flags", 0)) & 8) != 0:
                    return None
                fsu = fslot["sidecar_uuid_hex"]
                return {
                    "src": "Sidecar",
                    "layer_id": fb_lid,
                    "rel_path": f"sidecars/{fsu[:2]}/{fsu}.col.ld2",
                    "file_local_column_id": fb_flid,
                    "fallback_base_flid": None,
                    "expected_uuid_hex": fsu,
                    "expected_footer_auth_hex": fslot.get("footer_auth_or_blake3_hex") or None,
                    "chunk_bytes": int(fslot.get("chunk_bytes", 0)),
                }
    return {"src": "Default"}


def rust_find_keys(
    base_snap: Snapshot,
    on: str,
    target_keys: list[Any],
    *,
    active_cols: dict[str, dict[str, Any]],
    res_map: dict[int, dict[str, Any]],
    layers_by_id: dict[int, dict[str, Any]],
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    max_workers: int | None = None,
) -> list[dict[str, Any]] | None:
    """Runs parallel Rust `ldv2_crud_find_keys` across ZoneMap-surviving chunks. Returns `None` if unsupported."""
    from litdata.ldv2.crud import _can_prune_chunk_for_expr, _prepare_zonemap_maps

    if not target_keys:
        return []
    key_meta = active_cols[on]
    enc_keys: list[dict[str, Any]] = []
    for k in target_keys:
        ek = encode_key_value_for_col(key_meta, k)
        if ek is None:
            return None
        enc_keys.append(ek)

    key_flid = int(res_map[int(key_meta["logical_column_id"])]["file_local_column_id"])
    key_spec = col_schema_spec_for_rust(key_meta, key_flid)
    if key_spec is None:
        return None

    expr = col(on).isin(target_keys)
    flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, {on})
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])

    tasks: list[dict[str, Any]] = []
    for p_idx in range(num_pages):
        del_rel = _del_page_rel_for_page(base_snap, p_idx)
        for slot_idx, ent in enumerate(base_snap._load_base_page(p_idx)):
            nrows = int(ent["num_rows"])
            if nrows == 0:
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
            ksrc = col_read_source_for_chunk(
                on, p_idx, slot_idx, base_snap, active_cols, res_map, layers_by_id, sidecar_cache
            )
            if ksrc is None:
                return None
            cu = ent["chunk_uuid_hex"]
            tasks.append(
                {
                    "page_idx": p_idx,
                    "slot_idx": slot_idx,
                    "base_rel": f"chunks/{cu[:2]}/{cu}.ld2",
                    "base_uuid_hex": cu,
                    "num_rows": nrows,
                    **_base_hint_fields(ent),
                    "del_page_rel": del_rel,
                    "key_source": ksrc,
                }
            )

    if not tasks:
        return []

    plan = {
        "chunks": tasks,
        "key_spec": key_spec,
        "target_keys": enc_keys,
        "max_workers": max_workers,
    }
    repo = base_snap._repo
    res_json = rs.ldv2_crud_find_keys(
        repo._get_store(),
        json.dumps(plan),
        repo._dek_map,
        repo._require_encryption,
    )
    return json.loads(res_json)


def _apply_overlay_update_to_root(
    base_snap: Snapshot,
    new_root: dict[str, Any],
    *,
    modified_cols: list[str],
    candidate_chunks: list[tuple[int, int, dict[str, Any]]],
    global_ops: list[dict[str, Any]],
    chunk_sparse_ops: dict[tuple[int, int], list[dict[str, Any]]],
    pred_cols: set[str],
    null_written_cols: set[str],
    user_codecs: dict[str, tuple[int, int]] | None,
    enc_key_id: int | None,
    max_workers: int | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    new_ca_keys: list[str],
) -> int | None:
    """Executes `rs.ldv2_crud_overlay_update` and mutates `new_root` in-place.

    Returns:
      - `None` if any modified column cannot use Rust overlay (caller should fall back).
      - `int` total rows updated (0 means no changes were made to `new_root`).
    """
    from litdata.ldv2.crud import _build_column_layout

    active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer = _build_column_layout(
        base_snap
    )
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])

    # Validate every modified column is eligible for per-column overlay or single-col sidecar update
    col_target_plan: dict[str, tuple[str, int | None, bool, int, int | None, int]] = {}
    # col -> (target_layer_name, existing_layer_id_or_None, force_dense, fb_lid, fb_flid, target_flid)
    for cname in modified_cols:
        if cname not in active_cols:
            raise KeyError(f"Column {cname!r} not found in snapshot {base_snap.id!r}")
        cmeta = active_cols[cname]
        res = res_map[int(cmeta["logical_column_id"])]
        lid = int(res["layer_id"])
        flid = int(res["file_local_column_id"])
        if lid == 0:
            col_target_plan[cname] = (overlay_layer_name(cmeta), None, False, 0, flid, 0)
        else:
            layer_cols = sidecar_col_ids_by_layer.get(lid, {})
            has_fb = (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
            fb_lid = int(res.get("fallback_layer_id", 0)) if has_fb else 0
            fb_flid = int(res.get("fallback_file_local_column_id", 0)) if has_fb else 0
            if len(layer_cols) > 1:
                if has_fb:
                    return None  # Multi-column layer already has a fallback chain -> Python CoW rewrite
                # Create a per-column dense overlay falling back to this multi-column sidecar layer
                # so untouched chunks & sibling columns require zero rewrite (enables tx.update/tx.upsert!).
                col_target_plan[cname] = (overlay_layer_name(cmeta), None, True, lid, flid, 0)
            else:
                force_dense = not (has_fb and fb_lid == 0)
                col_target_plan[cname] = (
                    str(layers_by_id[lid]["layer_name"]),
                    lid,
                    force_dense,
                    fb_lid if has_fb else 0,
                    fb_flid if has_fb else None,
                    flid,
                )

    # Build ColSchemaSpecs for predicate cols and modified cols
    col_specs: dict[str, dict[str, Any]] = {}
    for pc in pred_cols:
        cmeta = active_cols[pc]
        r = res_map[int(cmeta["logical_column_id"])]
        sp = col_schema_spec_for_rust(cmeta, int(r["file_local_column_id"]), user_codecs=user_codecs)
        if sp is None:
            return None
        col_specs[pc] = sp

    target_specs: dict[str, dict[str, Any]] = {}
    for cname in modified_cols:
        _, _, _, _, _, target_flid = col_target_plan[cname]
        sp = col_schema_spec_for_rust(active_cols[cname], target_flid, user_codecs=user_codecs)
        if sp is None:
            return None
        if cname in null_written_cols:
            sp["nullable"] = True
        target_specs[cname] = sp

    needed_read_cols = set(pred_cols) | set(modified_cols)
    # Build per-chunk Rust tasks
    chunk_tasks: list[dict[str, Any]] = []
    for p_idx, slot_idx, ent in candidate_chunks:
        nrows = int(ent["num_rows"])
        if nrows == 0:
            continue
        cu = ent["chunk_uuid_hex"]
        del_rel = _del_page_rel_for_page(base_snap, p_idx)
        col_sources: dict[str, dict[str, Any]] = {}
        for rc in needed_read_cols:
            src = col_read_source_for_chunk(
                rc, p_idx, slot_idx, base_snap, active_cols, res_map, layers_by_id, sidecar_cache
            )
            if src is None:
                return None
            col_sources[rc] = src

        targets: list[dict[str, Any]] = []
        for cname in modified_cols:
            _, existing_lid, force_dense, fb_lid, fb_flid, target_flid = col_target_plan[cname]
            existing_ov_rel: str | None = None
            existing_ov_flid: int | None = None
            existing_ov_uuid: str | None = None
            existing_ov_auth: str | None = None
            existing_ov_bytes = 0
            if existing_lid is not None:
                ck = (existing_lid, p_idx)
                if ck not in sidecar_cache:
                    sidecar_cache[ck] = base_snap._load_sidecar_page(layers_by_id[existing_lid], p_idx)
                slots = sidecar_cache[ck]
                slot = slots[slot_idx] if slot_idx < len(slots) else None
                if slot is not None:
                    if slot.get("base_chunk_uuid_hex") != ent["chunk_uuid_hex"] or int(slot.get("num_rows", -1)) != int(
                        ent["num_rows"]
                    ):
                        from litdata.ldv2.exceptions import VerificationError

                        raise VerificationError(
                            f"Overlay layer {existing_lid} slot ({p_idx}, {slot_idx}) "
                            f"binding mismatch against base chunk {ent['chunk_uuid_hex']}"
                        )
                    su = slot["sidecar_uuid_hex"]
                    existing_ov_rel = f"sidecars/{su[:2]}/{su}.col.ld2"
                    existing_ov_flid = target_flid
                    existing_ov_uuid = su
                    existing_ov_auth = slot.get("footer_auth_or_blake3_hex") or None
                    existing_ov_bytes = int(slot.get("chunk_bytes", 0))
            targets.append(
                {
                    "spec": target_specs[cname],
                    "existing_overlay_rel": existing_ov_rel,
                    "existing_overlay_flid": existing_ov_flid,
                    "existing_overlay_uuid_hex": existing_ov_uuid,
                    "existing_overlay_footer_auth_hex": existing_ov_auth,
                    "existing_overlay_chunk_bytes": existing_ov_bytes,
                    "fallback_base_flid": fb_flid if (fb_lid == 0) else None,
                    "force_dense": force_dense,
                }
            )

        chunk_tasks.append(
            {
                "page_idx": p_idx,
                "slot_idx": slot_idx,
                "base_rel": f"chunks/{cu[:2]}/{cu}.ld2",
                "base_uuid_hex": cu,
                "base_schema_fp": int(ent["schema_fingerprint"]),
                "num_rows": nrows,
                **_base_hint_fields(ent),
                "del_page_rel": del_rel,
                "col_sources": col_sources,
                "targets": targets,
                "chunk_sparse_ops": chunk_sparse_ops.get((p_idx, slot_idx), []),
            }
        )

    if not chunk_tasks:
        return 0

    repo = base_snap._repo
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    plan = {
        "chunks": chunk_tasks,
        "ops": global_ops,
        "col_specs": col_specs,
        "base_snap_hash_hex": base_snap_hash_hex,
        "key_id": enc_key_id,
        "max_workers": max_workers,
    }
    res = json.loads(
        rs.ldv2_crud_overlay_update(
            repo._get_store(),
            json.dumps(plan),
            repo._dek_map,
            repo._require_encryption,
        )
    )
    total_updated = int(res["total_rows_updated"])
    if total_updated == 0:
        return 0

    # Group written sidecar slots by (col_name, page_idx) -> {slot_idx: sidecar_entry}
    outcomes_by_col_page: dict[str, dict[int, dict[int, dict[str, Any]]]] = {}
    all_new_entries: list[dict[str, Any]] = []
    for co in res["chunk_outcomes"]:
        p_idx = int(co["page_idx"])
        slot_idx = int(co["slot_idx"])
        for col_out in co["col_outcomes"]:
            cn = str(col_out["col_name"])
            se = col_out["sidecar_entry"]
            outcomes_by_col_page.setdefault(cn, {}).setdefault(p_idx, {})[slot_idx] = se
            all_new_entries.append(se)

    store = repo._get_store()
    root_layers = new_root.setdefault("sidecar_layers", [])
    existing_layer_by_id = {int(layer["layer_id"]): layer for layer in root_layers}
    max_lid = max((int(layer["layer_id"]) for layer in root_layers), default=0)
    res_by_lcid = {int(r["logical_column_id"]): r for r in new_root["resolution"]}
    cols_by_name = {
        c["name"]: c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }

    non_null_written_cols: set[str] = set()
    non_empty_list_written_cols: set[str] = set()
    for op in global_ops:
        for cn, ev in (op.get("patches") or op.get("updates") or {}).items():
            if isinstance(ev, dict) and ev.get("kind") != "Null":
                non_null_written_cols.add(cn)
                non_empty_list_written_cols.add(cn)
    for ops_list in chunk_sparse_ops.values():
        for op in ops_list:
            for cn, pairs in (op.get("patches_by_col") or {}).items():
                for _, ev in pairs:
                    if isinstance(ev, dict) and ev.get("kind") != "Null":
                        non_null_written_cols.add(cn)
                        non_empty_list_written_cols.add(cn)

    sidecar_bytes_delta = 0
    existing_layer_names = {str(layer["layer_name"]) for layer in root_layers}
    pending_sc_puts: list[tuple[str, bytes, bool]] = []
    for cname, page_map in outcomes_by_col_page.items():
        layer_name, existing_lid, _force_dense, fb_lid, fb_flid, target_flid = col_target_plan[cname]
        if existing_lid is None:
            max_lid += 1
            target_lid = max_lid
            if layer_name in existing_layer_names:
                layer_name = f"{layer_name}-{target_lid}"
            existing_layer_names.add(layer_name)
            target_layer_doc: dict[str, Any] = {
                "layer_id": target_lid,
                "layer_name": layer_name,
                "base_snapshot_id": base_snap.id,
                "sidecar_page_hashes": [_ZERO_HASH] * num_pages,
                "total_bytes": 0,
            }
            root_layers.append(target_layer_doc)
            existing_layer_by_id[target_lid] = target_layer_doc
            lcid = int(active_cols[cname]["logical_column_id"])
            res_doc = res_by_lcid[lcid]
            res_doc["layer_id"] = target_lid
            res_doc["file_local_column_id"] = target_flid
            res_doc["flags"] = int(res_doc.get("flags", 0)) | COL_RES_FLAG_FALLBACK_TO_BASE
            res_doc["fallback_layer_id"] = fb_lid
            res_doc["fallback_file_local_column_id"] = int(fb_flid or 0)
        else:
            target_lid = existing_lid
            target_layer_doc = existing_layer_by_id[target_lid]

        if cname in cols_by_name:
            if cname in null_written_cols:
                cols_by_name[cname]["flags"] = int(cols_by_name[cname]["flags"]) | COL_SCHEMA_FLAG_NULLABLE
            if cname in non_null_written_cols:
                cols_by_name[cname]["flags"] = int(cols_by_name[cname]["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL
            if cname in non_empty_list_written_cols:
                cols_by_name[cname]["flags"] = (
                    int(cols_by_name[cname]["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                )

        for p_idx, slot_updates in page_map.items():
            page_entries = base_snap._load_base_page(p_idx)
            new_slots: list[dict[str, Any] | None]
            if existing_lid is not None:
                ck = (existing_lid, p_idx)
                if ck not in sidecar_cache:
                    sidecar_cache[ck] = base_snap._load_sidecar_page(layers_by_id[existing_lid], p_idx)
                old_slots = sidecar_cache[ck]
                new_slots = [dict(s) if s is not None else None for s in old_slots]
                if len(new_slots) < len(page_entries):
                    new_slots.extend([None] * (len(page_entries) - len(new_slots)))
            else:
                new_slots = [None] * len(page_entries)

            layer_delta = 0
            for s_idx, new_se in slot_updates.items():
                old_se = new_slots[s_idx]
                old_b = int(old_se.get("chunk_bytes", 0)) if old_se is not None else 0
                new_b = int(new_se.get("chunk_bytes", 0))
                layer_delta += new_b - old_b
                new_slots[s_idx] = new_se

            sidecar_bytes_delta += layer_delta
            target_layer_doc["total_bytes"] = max(0, int(target_layer_doc.get("total_bytes", 0)) + layer_delta)
            if not any(s is not None for s in new_slots):
                target_layer_doc["sidecar_page_hashes"][p_idx] = _ZERO_HASH
            else:
                max_spans = max((len(s.get("spans", [])) for s in new_slots if s is not None), default=0)
                sp_bytes, sp_hash_hex = rs.ldv2_encode_sidecar_dir_page(json.dumps(new_slots), max_spans > 64)
                sp_path = f"sidecar_pages/{layer_name}/{sp_hash_hex}.ldm"
                pending_sc_puts.append((sp_path, sp_bytes, False))
                target_layer_doc["sidecar_page_hashes"][p_idx] = _hex_to_uuid_list(sp_hash_hex)
            sidecar_cache[(target_lid, p_idx)] = new_slots

    if pending_sc_puts:
        if len(pending_sc_puts) > 1 and hasattr(store, "put_many"):
            store.put_many(pending_sc_puts, 32)
        else:
            for sp_path, sp_bytes, sp_no_cache in pending_sc_puts:
                store.put(sp_path, sp_bytes, sp_no_cache)
        new_ca_keys.extend(sp_path for sp_path, _, _ in pending_sc_puts)

    new_root["meta"]["total_sidecar_bytes"] = max(
        0, int(new_root["meta"].get("total_sidecar_bytes", 0)) + sidecar_bytes_delta
    )
    if all_new_entries:
        new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
            new_root["schema"].get("group_layouts_json", "{}"), all_new_entries
        )
    if total_updated > 0 and new_root.get("selection_views"):
        from litdata.ldv2.branch import _refresh_views_in_root

        touched_pages = {int(co["page_idx"]) for co in res["chunk_outcomes"]}
        _refresh_views_in_root(
            repo,
            new_root,
            page_indices=touched_pages,
            modified_cols=set(modified_cols),
            new_ca_keys=new_ca_keys,
            max_workers=max_workers,
        )
    return total_updated


def _apply_delete_dv_to_root(
    base_snap: Snapshot,
    new_root: dict[str, Any],
    *,
    candidate_chunks: list[tuple[int, int, dict[str, Any]]],
    explicit_rows_by_chunk: dict[tuple[int, int], list[int]],
    rust_pred: dict[str, Any] | None,
    pred_cols: set[str],
    max_workers: int | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    new_ca_keys: list[str],
) -> int | None:
    """Executes `rs.ldv2_crud_delete_dv` and updates `new_root["deletion_vector"]` & selection views in-place."""
    from litdata.ldv2.crud import _build_column_layout

    active_cols, res_map, layers_by_id, _, _, _ = _build_column_layout(base_snap)
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])

    col_specs: dict[str, dict[str, Any]] = {}
    for pc in pred_cols:
        cmeta = active_cols[pc]
        r = res_map[int(cmeta["logical_column_id"])]
        sp = col_schema_spec_for_rust(cmeta, int(r["file_local_column_id"]))
        if sp is None:
            return None
        col_specs[pc] = sp

    chunk_tasks: list[dict[str, Any]] = []
    candidate_pages: set[int] = set()
    for p_idx, slot_idx, ent in candidate_chunks:
        nrows = int(ent["num_rows"])
        if nrows == 0:
            continue
        col_sources: dict[str, dict[str, Any]] = {}
        for pc in pred_cols:
            src = col_read_source_for_chunk(
                pc, p_idx, slot_idx, base_snap, active_cols, res_map, layers_by_id, sidecar_cache
            )
            if src is None:
                return None
            col_sources[pc] = src
        cu = ent["chunk_uuid_hex"]
        candidate_pages.add(p_idx)
        chunk_tasks.append(
            {
                "page_idx": p_idx,
                "slot_idx": slot_idx,
                "base_rel": f"chunks/{cu[:2]}/{cu}.ld2",
                "base_uuid_hex": cu,
                "num_rows": nrows,
                **_base_hint_fields(ent),
                "col_sources": col_sources,
                "explicit_local_rows": [int(r) for r in explicit_rows_by_chunk.get((p_idx, slot_idx), [])],
            }
        )

    if not chunk_tasks:
        return 0

    existing_del_pages: dict[int, str] = {}
    for p_idx in candidate_pages:
        drel = _del_page_rel_for_page(base_snap, p_idx)
        if drel is not None:
            existing_del_pages[p_idx] = drel

    view_pages: list[dict[str, Any]] = []
    for v_doc in base_snap._root.get("selection_views", []):
        vname = str(v_doc["view_name"])
        vhashes = v_doc.get("view_page_hashes") or []
        for p_idx in sorted(candidate_pages):
            if p_idx < len(vhashes):
                vh_hex = _uuid_list_to_hex(vhashes[p_idx])
                if vh_hex != _ZERO_HASH_HEX:
                    view_pages.append(
                        {
                            "view_name": vname,
                            "page_idx": p_idx,
                            "old_view_page_rel": f"selections/{vname}/{vh_hex}.lds",
                        }
                    )

    plan = {
        "chunks": chunk_tasks,
        "pred": rust_pred,
        "col_specs": col_specs,
        "existing_del_pages": existing_del_pages,
        "view_pages": view_pages,
        "max_workers": max_workers,
    }
    repo = base_snap._repo
    res = json.loads(
        rs.ldv2_crud_delete_dv(
            repo._get_store(),
            json.dumps(plan),
            repo._dek_map,
            repo._require_encryption,
        )
    )
    newly_deleted = int(res["total_newly_deleted"])
    if newly_deleted == 0:
        return 0

    old_dv = new_root.get("deletion_vector")
    if old_dv is not None:
        del_hashes = list(old_dv["del_page_hashes"])
        old_del_prefix = [int(x) for x in old_dv["del_page_row_prefix"]]
        page_del_counts = [old_del_prefix[i + 1] - old_del_prefix[i] for i in range(num_pages)]
    else:
        del_hashes = [_ZERO_HASH] * num_pages
        page_del_counts = [0] * num_pages

    for po in res["page_outcomes"]:
        p_idx = int(po["page_idx"])
        h_hex = str(po["new_del_page_hash_hex"])
        del_hashes[p_idx] = _hex_to_uuid_list(h_hex)
        page_del_counts[p_idx] = int(po["page_total_deleted"])
        new_ca_keys.append(f"deletions/{h_hex}.ldsv")

    new_del_prefix = [0]
    for c in page_del_counts:
        new_del_prefix.append(new_del_prefix[-1] + c)
    total_del = new_del_prefix[-1]

    new_root["deletion_vector"] = {
        "total_deleted_rows": total_del,
        "del_page_hashes": del_hashes,
        "del_page_row_prefix": new_del_prefix,
    }
    physical_rows = int(new_root["base_pages"]["page_row_prefix"][-1])
    new_root["meta"]["total_rows"] = physical_rows - total_del

    # Apply Rust-computed view updates
    if res.get("view_updates"):
        v_by_name = {str(v["view_name"]): v for v in new_root.get("selection_views", [])}
        updates_by_view: dict[str, dict[int, dict[str, Any]]] = {}
        for vu in res["view_updates"]:
            updates_by_view.setdefault(str(vu["view_name"]), {})[int(vu["page_idx"])] = vu
        for vname, pmap in updates_by_view.items():
            v_doc = v_by_name.get(vname)
            if v_doc is None:
                continue
            old_rp = [int(x) for x in (v_doc.get("view_page_row_prefix") or [])]
            has_rp = len(old_rp) == num_pages + 1
            old_wp = [float(x) for x in (v_doc.get("view_page_weight_prefix") or [])]
            has_wp = len(old_wp) == num_pages + 1
            rp_deltas = [old_rp[i + 1] - old_rp[i] for i in range(num_pages)] if has_rp else [0] * num_pages
            wp_deltas = [old_wp[i + 1] - old_wp[i] for i in range(num_pages)] if has_wp else [0.0] * num_pages

            for p_idx, vu in pmap.items():
                nh = str(vu["new_page_hash_hex"])
                if nh == _ZERO_HASH_HEX:
                    v_doc["view_page_hashes"][p_idx] = _ZERO_HASH
                else:
                    v_doc["view_page_hashes"][p_idx] = _hex_to_uuid_list(nh)
                    new_ca_keys.append(f"selections/{vname}/{nh}.lds")
                rp_deltas[p_idx] = int(vu["page_selected_rows"])
                wp_deltas[p_idx] = float(vu["page_weight_sum"])

            if has_rp:
                nrp = [0]
                for d in rp_deltas:
                    nrp.append(nrp[-1] + d)
                v_doc["view_page_row_prefix"] = nrp
                v_doc["total_selected_rows"] = nrp[-1]
            else:
                total_sel = 0
                for p_i in range(num_pages):
                    if p_i in pmap:
                        total_sel += int(pmap[p_i]["page_selected_rows"])
                    else:
                        ents_i = base_snap._load_base_page(p_i)
                        bmap_i = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in ents_i}
                        vp_i = base_snap._load_view_page_native(v_doc, p_i, bmap_i)
                        if vp_i is not None:
                            total_sel += int(vp_i.total_rows)
                v_doc["total_selected_rows"] = total_sel
            if has_wp:
                nwp = [0.0]
                for d in wp_deltas:
                    nwp.append(nwp[-1] + d)
                v_doc["view_page_weight_prefix"] = nwp

    return newly_deleted


def _plan_overlay_update_inputs(
    base_snap: Snapshot,
    updates: Any,
    *,
    where: ColumnExpr | Any | None,
    on: str | None,
    max_workers: int | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> (
    tuple[
        list[str],
        list[tuple[int, int, dict[str, Any]]],
        list[dict[str, Any]],
        dict[tuple[int, int], list[dict[str, Any]]],
        set[str],
        set[str],
    ]
    | None
):
    """Attempts to compile a `branch.update(...)` call into Rust `OverlayUpdatePlan` inputs.

    Returns `None` if Python fallback is needed (callables, unsupported dtypes, schema widening).
    """
    from litdata.ldv2.crud import (
        _build_column_layout,
        _can_prune_chunk_for_expr,
        _locate_global_indices,
        _prepare_zonemap_maps,
    )

    if callable(updates) or (where is not None and not isinstance(where, ColumnExpr)):
        return None

    active_cols, res_map, layers_by_id, _, _, _ = _build_column_layout(base_snap)
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])

    modified_cols_set: set[str] = set()
    null_written_cols: set[str] = set()

    if on is not None:
        if on not in active_cols:
            raise KeyError(f"Key column {on!r} not found in snapshot {base_snap.id!r}")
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
            return ([], [], [], {}, set(), set())

        keys_list = list(key_to_patch.keys())
        # Pre-encode patches
        enc_patches_by_tidx: list[dict[str, dict[str, Any]]] = []
        for k in keys_list:
            ep: dict[str, dict[str, Any]] = {}
            for cname, val in key_to_patch[k].items():
                if cname not in active_cols:
                    raise KeyError(f"Column {cname!r} not found in snapshot {base_snap.id!r}")
                ev = encode_patch_value_for_col(active_cols[cname], val)
                if ev is None:
                    return None
                ep[cname] = ev
            enc_patches_by_tidx.append(ep)

        hits = rust_find_keys(
            base_snap,
            on,
            keys_list,
            active_cols=active_cols,
            res_map=res_map,
            layers_by_id=layers_by_id,
            sidecar_cache=sidecar_cache,
            max_workers=max_workers,
        )
        if hits is None:
            return None
        if not hits:
            return ([], [], [], {}, set(), set())

        # Deduplicate per (chunk_key, local_row) with last-wins semantics on target_idx so narrow-float
        # key collisions apply deterministically instead of emitting duplicate row entries!
        last_hit_by_row: dict[tuple[tuple[int, int], int], int] = {}
        for h in hits:
            tidx = int(h["target_idx"])
            rk = ((int(h["page_idx"]), int(h["slot_idx"])), int(h["local_row"]))
            prev = last_hit_by_row.get(rk)
            if prev is None or tidx > prev:
                last_hit_by_row[rk] = tidx

        chunk_patches_by_col: dict[tuple[int, int], dict[str, list[tuple[int, dict[str, Any]]]]] = {}
        for (ck, lr), tidx in last_hit_by_row.items():
            ep = enc_patches_by_tidx[tidx]
            for cname, ev in ep.items():
                modified_cols_set.add(cname)
                if ev["kind"] == "Null":
                    null_written_cols.add(cname)
                chunk_patches_by_col.setdefault(ck, {}).setdefault(cname, []).append((lr, ev))

        candidate_chunks: list[tuple[int, int, dict[str, Any]]] = []
        chunk_sparse_ops: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for (p_idx, slot_idx), pbc in sorted(chunk_patches_by_col.items()):
            ent = base_snap._load_base_page(p_idx)[slot_idx]
            candidate_chunks.append((p_idx, slot_idx, ent))
            chunk_sparse_ops[(p_idx, slot_idx)] = [{"op": "UpdateSparse", "patches_by_col": pbc}]
        return (sorted(modified_cols_set), candidate_chunks, [], chunk_sparse_ops, set(), null_written_cols)

    if (
        where is None
        and isinstance(updates, Mapping)
        and updates
        and all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in updates)
    ):
        raw_idx_map: dict[int, Mapping[str, Any]] = {}
        total_rows = base_snap.total_rows
        for raw_idx, patch in updates.items():
            if not isinstance(patch, Mapping):
                raise TypeError(f"Update value for index {raw_idx!r} must be a dict of column updates")
            g_idx = int(raw_idx)
            if g_idx < 0:
                g_idx += total_rows
            if g_idx < 0 or g_idx >= total_rows:
                raise IndexError(f"Row index {raw_idx} out of range for dataset with {total_rows} rows")
            if not patch:
                raw_idx_map.pop(g_idx, None)
                continue
            raw_idx_map[g_idx] = patch

        idx_map: dict[int, dict[str, dict[str, Any]]] = {}
        for g_idx, patch in raw_idx_map.items():
            ep = {}
            for cname, val in patch.items():
                if cname not in active_cols:
                    raise KeyError(f"Column {cname!r} not found in snapshot {base_snap.id!r}")
                ev = encode_patch_value_for_col(active_cols[cname], val)
                if ev is None:
                    return None
                if ev["kind"] == "Null":
                    null_written_cols.add(cname)
                ep[cname] = ev
                modified_cols_set.add(cname)
            idx_map[g_idx] = ep

        if not idx_map:
            return ([], [], [], {}, set(), set())

        located = _locate_global_indices(base_snap, idx_map.keys())
        candidate_chunks = []
        chunk_sparse_ops = {}
        for (p_idx, slot_idx), pairs in sorted(located.items()):
            ent = base_snap._load_base_page(p_idx)[slot_idx]
            idx_pbc: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for local_i, g_idx in pairs:
                for cname, ev in idx_map[g_idx].items():
                    idx_pbc.setdefault(cname, []).append((int(local_i), ev))
            candidate_chunks.append((p_idx, slot_idx, ent))
            chunk_sparse_ops[(p_idx, slot_idx)] = [{"op": "UpdateSparse", "patches_by_col": idx_pbc}]
        return (sorted(modified_cols_set), candidate_chunks, [], chunk_sparse_ops, set(), null_written_cols)

    # Broadcast patch dict with optional ColumnExpr `where=`
    if not isinstance(updates, Mapping):
        return None
    if not updates:
        return ([], [], [], {}, set(), set())

    enc_broadcast: dict[str, dict[str, Any]] = {}
    for cname, val in updates.items():
        if cname not in active_cols:
            raise KeyError(f"Column {cname!r} not found in snapshot {base_snap.id!r}")
        ev = encode_patch_value_for_col(active_cols[cname], val)
        if ev is None:
            return None
        if ev["kind"] == "Null":
            null_written_cols.add(cname)
        enc_broadcast[cname] = ev
        modified_cols_set.add(cname)

    if where is None:
        rust_pred: dict[str, Any] = {"op": "AlwaysTrue"}
        where_cols: set[str] = set()
    else:
        assert isinstance(where, ColumnExpr)
        where_cols = where.referenced_columns()
        missing_wc = where_cols - set(active_cols.keys())
        if missing_wc:
            raise KeyError(f"Column(s) {sorted(missing_wc)!r} not found in snapshot {base_snap.id!r}")
        compiled = try_compile_pred_to_rust(where, active_cols)
        if compiled is None:
            return None
        rust_pred = compiled

    flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, where_cols)
    candidate_chunks = []
    for p_idx in range(num_pages):
        for slot_idx, ent in enumerate(base_snap._load_base_page(p_idx)):
            if int(ent["num_rows"]) == 0:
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
            candidate_chunks.append((p_idx, slot_idx, ent))

    global_ops = [{"op": "UpdateBroadcast", "pred": rust_pred, "patches": enc_broadcast}]
    return (sorted(modified_cols_set), candidate_chunks, global_ops, {}, where_cols, null_written_cols)


def try_rust_overlay_update(
    branch: Branch,
    updates: Any,
    *,
    where: ColumnExpr | Any | None = None,
    on: str | None = None,
    codecs: dict[str, tuple[int, int]] | None = None,
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot | None:
    """Fast-path native Rust sparse/dense column overlay update. Returns `None` to fall back to Python."""
    repo = branch._repo
    enc_key_id, _ = repo._resolve_write_encryption(key_id)
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

    planned = _plan_overlay_update_inputs(
        base_snap,
        updates,
        where=where,
        on=on,
        max_workers=max_workers,
        sidecar_cache=sidecar_cache,
    )
    if planned is None:
        return None
    modified_cols, candidate_chunks, global_ops, chunk_sparse_ops, pred_cols, null_written_cols = planned
    if not modified_cols or not candidate_chunks:
        return base_snap

    tx_id = uuid.uuid4().hex
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        new_root = json.loads(json.dumps(base_snap._root))
        new_ca_keys: list[str] = []
        total_updated = _apply_overlay_update_to_root(
            base_snap,
            new_root,
            modified_cols=modified_cols,
            candidate_chunks=candidate_chunks,
            global_ops=global_ops,
            chunk_sparse_ops=chunk_sparse_ops,
            pred_cols=pred_cols,
            null_written_cols=null_written_cols,
            user_codecs=codecs,
            enc_key_id=enc_key_id,
            max_workers=max_workers,
            sidecar_cache=sidecar_cache,
            new_ca_keys=new_ca_keys,
        )
        if total_updated is None:
            return None
        if total_updated == 0:
            return base_snap

        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or f"Update {total_updated} row(s)",
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def _plan_delete_dv_inputs(
    base_snap: Snapshot,
    *,
    indices: Iterable[int] | None,
    where: ColumnExpr | Any | None,
    on: str | None,
    keys: Iterable[Any] | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> (
    tuple[
        list[tuple[int, int, dict[str, Any]]],
        dict[tuple[int, int], list[int]],
        dict[str, Any] | None,
        set[str],
    ]
    | None
):
    """Compiles a `branch.delete(...)` call into Rust `DeleteDvPlan` inputs (returns `None` for Python callables)."""
    from litdata.ldv2.crud import (
        _build_column_layout,
        _can_prune_chunk_for_expr,
        _locate_global_indices,
        _prepare_zonemap_maps,
    )

    active_cols, res_map, layers_by_id, _, _, _ = _build_column_layout(base_snap)
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])

    if indices is not None:
        located = _locate_global_indices(base_snap, indices)
        if not located:
            return ([], {}, None, set())
        candidate_chunks: list[tuple[int, int, dict[str, Any]]] = []
        explicit_rows: dict[tuple[int, int], list[int]] = {}
        for (p_idx, slot_idx), pairs in sorted(located.items()):
            ent = base_snap._load_base_page(p_idx)[slot_idx]
            candidate_chunks.append((p_idx, slot_idx, ent))
            explicit_rows[(p_idx, slot_idx)] = sorted({int(li) for li, _ in pairs})
        return (candidate_chunks, explicit_rows, None, set())

    if on is not None:
        if on not in active_cols:
            raise KeyError(f"Key column {on!r} not found in snapshot {base_snap.id!r}")
        assert keys is not None
        key_list = list(keys)
        if not key_list:
            return ([], {}, None, set())
        pred_expr: ColumnExpr = col(on).isin(key_list)
        where_cols = {on}
    else:
        if not isinstance(where, ColumnExpr):
            return None
        pred_expr = where
        where_cols = pred_expr.referenced_columns()

    missing_wc = where_cols - set(active_cols.keys())
    if missing_wc:
        raise KeyError(f"Column(s) {sorted(missing_wc)!r} not found in snapshot {base_snap.id!r}")
    rust_pred = try_compile_pred_to_rust(pred_expr, active_cols)
    if rust_pred is None:
        return None

    flid_to_base, sc_flid_to_name, ref_sc_layers = _prepare_zonemap_maps(active_cols, res_map, where_cols)
    candidate_chunks = []
    for p_idx in range(num_pages):
        for slot_idx, ent in enumerate(base_snap._load_base_page(p_idx)):
            if int(ent["num_rows"]) == 0:
                continue
            if _can_prune_chunk_for_expr(
                pred_expr,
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
            candidate_chunks.append((p_idx, slot_idx, ent))

    return (candidate_chunks, {}, rust_pred, where_cols)


def try_rust_delete_dv(
    branch: Branch,
    *,
    indices: Iterable[int] | None = None,
    where: ColumnExpr | Any | None = None,
    on: str | None = None,
    keys: Iterable[Any] | None = None,
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot | None:
    """Fast-path native Rust RoaringBitmap Deletion Vector delete. Returns `None` to fall back to Python."""
    repo = branch._repo
    enc_key_id, _ = repo._resolve_write_encryption(key_id)
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

    planned = _plan_delete_dv_inputs(
        base_snap,
        indices=indices,
        where=where,
        on=on,
        keys=keys,
        sidecar_cache=sidecar_cache,
    )
    if planned is None:
        return None
    candidate_chunks, explicit_rows, rust_pred, pred_cols = planned
    if not candidate_chunks:
        return base_snap

    tx_id = uuid.uuid4().hex
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        new_root = json.loads(json.dumps(base_snap._root))
        new_ca_keys: list[str] = []
        newly_deleted = _apply_delete_dv_to_root(
            base_snap,
            new_root,
            candidate_chunks=candidate_chunks,
            explicit_rows_by_chunk=explicit_rows,
            rust_pred=rust_pred,
            pred_cols=pred_cols,
            max_workers=max_workers,
            sidecar_cache=sidecar_cache,
            new_ca_keys=new_ca_keys,
        )
        if newly_deleted is None:
            return None
        if newly_deleted == 0:
            return base_snap

        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or f"Delete {newly_deleted} row(s)",
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def try_rust_transform_rewrite(
    branch: Branch,
    *,
    mode: str,
    updates: Any = None,
    indices: Iterable[int] | None = None,
    where: ColumnExpr | Any | None = None,
    on: str | None = None,
    keys: Iterable[Any] | None = None,
    codecs: dict[str, tuple[int, int]] | None = None,
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot | None:
    """Parallel Rust CoW physical rewrite for `strategy="rewrite"` (`update` or `delete`).

    Automatically folds `overlay-*` base overlays into rewritten base chunks (clearing those overlay slots)
    and strips Deletion Vector tombstones on any rewritten chunk.
    """
    from litdata.ldv2.crud import (
        _build_column_layout,
        _encode_and_put_base_page,
        _encode_and_put_sidecar_page,
    )

    repo = branch._repo
    enc_key_id, _ = repo._resolve_write_encryption(key_id)
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer = _build_column_layout(
        base_snap
    )
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

    global_ops: list[dict[str, Any]] = []
    chunk_ops_map: dict[tuple[int, int], list[dict[str, Any]]] = {}
    null_written_cols: set[str] = set()

    if mode == "update":
        planned = _plan_overlay_update_inputs(
            base_snap,
            updates,
            where=where,
            on=on,
            max_workers=max_workers,
            sidecar_cache=sidecar_cache,
        )
        if planned is None:
            return None
        mod_cols, candidate_chunks, g_ops, c_ops, _p_cols, null_written_cols = planned
        if not mod_cols or not candidate_chunks:
            return base_snap
        global_ops = g_ops
        chunk_ops_map = c_ops
    elif mode == "delete":
        planned_d = _plan_delete_dv_inputs(
            base_snap,
            indices=indices,
            where=where,
            on=on,
            keys=keys,
            sidecar_cache=sidecar_cache,
        )
        if planned_d is None:
            return None
        candidate_chunks, explicit_rows, rust_pred, _p_cols = planned_d
        if not candidate_chunks:
            return base_snap
        if rust_pred is not None:
            global_ops = [{"op": "DeletePred", "pred": rust_pred}]
        for ck, rows_list in explicit_rows.items():
            if rows_list:
                chunk_ops_map.setdefault(ck, []).append({"op": "DeleteRows", "local_rows": rows_list})
    else:
        return None

    # Build base_cols (including overlaid base columns so overlays fold back into rewritten base chunks!)
    overlay_layer_ids = {
        int(layer["layer_id"])
        for layer in base_snap._root.get("sidecar_layers", [])
        if is_base_overlay_layer(layer, active_cols, res_map)
    }
    base_col_specs: list[dict[str, Any]] = []
    for cname, flid in base_col_ids.items():
        sp = col_schema_spec_for_rust(active_cols[cname], flid, user_codecs=codecs)
        if sp is None:
            return None
        if cname in null_written_cols:
            sp["nullable"] = True
        base_col_specs.append(sp)

    sidecar_layer_specs: list[dict[str, Any]] = []
    for layer in base_snap._root.get("sidecar_layers", []):
        lid = int(layer["layer_id"])
        is_ov = lid in overlay_layer_ids
        l_specs: list[dict[str, Any]] = []
        if not is_ov:
            for cname, flid in sidecar_col_ids_by_layer.get(lid, {}).items():
                sp = col_schema_spec_for_rust(active_cols[cname], flid, user_codecs=codecs)
                if sp is None:
                    return None
                if cname in null_written_cols:
                    sp["nullable"] = True
                l_specs.append(sp)
        sidecar_layer_specs.append({"layer_id": lid, "cols": l_specs, "is_base_overlay": is_ov})

    all_active_names = list(active_cols.keys())
    chunk_tasks: list[dict[str, Any]] = []
    candidate_pages: set[int] = set()
    for p_idx, slot_idx, ent in candidate_chunks:
        nrows = int(ent["num_rows"])
        if nrows == 0:
            continue
        col_sources: dict[str, dict[str, Any]] = {}
        for cname in all_active_names:
            src = col_read_source_for_chunk(
                cname, p_idx, slot_idx, base_snap, active_cols, res_map, layers_by_id, sidecar_cache
            )
            if src is None:
                return None
            col_sources[cname] = src
        present_sc: list[int] = []
        for layer in base_snap._root.get("sidecar_layers", []):
            lid = int(layer["layer_id"])
            if lid in overlay_layer_ids:
                continue
            ck = (lid, p_idx)
            if ck not in sidecar_cache:
                sidecar_cache[ck] = base_snap._load_sidecar_page(layers_by_id[lid], p_idx)
            slots = sidecar_cache[ck]
            if slot_idx < len(slots) and slots[slot_idx] is not None:
                present_sc.append(lid)
        cu = ent["chunk_uuid_hex"]
        candidate_pages.add(p_idx)
        chunk_tasks.append(
            {
                "page_idx": p_idx,
                "slot_idx": slot_idx,
                "base_rel": f"chunks/{cu[:2]}/{cu}.ld2",
                "base_uuid_hex": cu,
                "num_rows": nrows,
                **_base_hint_fields(ent),
                "del_page_rel": _del_page_rel_for_page(base_snap, p_idx),
                "col_sources": col_sources,
                "present_sidecar_layers": present_sc,
                "chunk_ops": chunk_ops_map.get((p_idx, slot_idx), []),
            }
        )

    if not chunk_tasks:
        return base_snap

    view_pages: list[dict[str, Any]] = []
    for v_doc in base_snap._root.get("selection_views", []):
        vname = str(v_doc["view_name"])
        vhashes = v_doc.get("view_page_hashes") or []
        for p_idx in sorted(candidate_pages):
            if p_idx < len(vhashes):
                vh = _uuid_list_to_hex(vhashes[p_idx])
                if vh != _ZERO_HASH_HEX:
                    view_pages.append(
                        {"view_name": vname, "page_idx": p_idx, "old_view_page_rel": f"selections/{vname}/{vh}.lds"}
                    )

    existing_pytree = str(base_snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    plan = {
        "chunks": chunk_tasks,
        "ops": global_ops,
        "base_cols": base_col_specs,
        "sidecar_layers": sidecar_layer_specs,
        "base_snap_hash_hex": base_snap_hash_hex,
        "pytree_spec": existing_pytree if existing_pytree != "{}" else None,
        "key_id": enc_key_id,
        "max_workers": max_workers,
        "view_pages": view_pages,
    }

    tx_id = uuid.uuid4().hex
    store = repo._get_store()
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        res = json.loads(
            rs.ldv2_crud_transform_chunks(
                store,
                json.dumps(plan),
                repo._dek_map,
                repo._require_encryption,
            )
        )
        outcomes_by_page: dict[int, dict[int, dict[str, Any]]] = {}
        for co in res["chunk_outcomes"]:
            if co["status"] != "unchanged":
                outcomes_by_page.setdefault(int(co["page_idx"]), {})[int(co["slot_idx"])] = co
        if not outcomes_by_page:
            return base_snap

        new_root = json.loads(json.dumps(base_snap._root))
        new_ca_keys: list[str] = []
        all_new_entries: list[dict[str, Any]] = []
        cols_by_name = {
            c["name"]: c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        }
        non_null_rw_cols: set[str] = set()
        non_empty_list_rw_cols: set[str] = set()
        for op in global_ops:
            for cn, ev in (op.get("patches") or op.get("updates") or {}).items():
                if isinstance(ev, dict) and ev.get("kind") != "Null":
                    non_null_rw_cols.add(cn)
                    non_empty_list_rw_cols.add(cn)
        for p_idx_rw, slot_map_rw in outcomes_by_page.items():
            for slot_idx_rw in slot_map_rw:
                for op in chunk_ops_map.get((p_idx_rw, slot_idx_rw), ()):
                    for cn, pairs in (op.get("patches_by_col") or {}).items():
                        for _, ev in pairs:
                            if isinstance(ev, dict) and ev.get("kind") != "Null":
                                non_null_rw_cols.add(cn)
                                non_empty_list_rw_cols.add(cn)
        for cname in null_written_cols:
            if cname in cols_by_name:
                cols_by_name[cname]["flags"] = int(cols_by_name[cname]["flags"]) | COL_SCHEMA_FLAG_NULLABLE
        for cname in non_null_rw_cols:
            if cname in cols_by_name:
                cols_by_name[cname]["flags"] = int(cols_by_name[cname]["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL
        for cname in non_empty_list_rw_cols:
            if cname in cols_by_name:
                cols_by_name[cname]["flags"] = (
                    int(cols_by_name[cname]["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                )

        old_row_prefix = [int(x) for x in base_snap._root["base_pages"]["page_row_prefix"]]
        old_chunk_prefix = [int(x) for x in (base_snap._root["base_pages"].get("page_chunk_prefix") or [])]
        have_chunk_prefix = len(old_chunk_prefix) == num_pages + 1

        root_layers = list(new_root.get("sidecar_layers", []))
        new_base_hashes: list[list[int]] = []
        new_row_prefix = [0]
        new_chunk_prefix = [0]
        new_sc_hashes: dict[int, list[list[int]]] = {int(layer["layer_id"]): [] for layer in root_layers}
        sc_byte_deltas: dict[int, int] = {int(layer["layer_id"]): 0 for layer in root_layers}
        base_byte_delta = 0
        dropped_pages: set[int] = set()
        touched_pages_surv_entries: dict[int, list[dict[str, Any]]] = {}
        chunk_remap_for_dv: dict[int, dict[str, tuple[str | None, dict[int, int] | None]]] = {}

        for p_idx in range(num_pages):
            if p_idx not in outcomes_by_page:
                new_base_hashes.append(base_snap._root["base_pages"]["page_hashes"][p_idx])
                new_row_prefix.append(new_row_prefix[-1] + (old_row_prefix[p_idx + 1] - old_row_prefix[p_idx]))
                if have_chunk_prefix:
                    new_chunk_prefix.append(
                        new_chunk_prefix[-1] + (old_chunk_prefix[p_idx + 1] - old_chunk_prefix[p_idx])
                    )
                for layer in root_layers:
                    lid = int(layer["layer_id"])
                    new_sc_hashes[lid].append(layer["sidecar_page_hashes"][p_idx])
                continue

            old_entries = base_snap._load_base_page(p_idx)
            old_sc_pages: dict[int, list[dict[str, Any] | None]] = {}
            for layer in root_layers:
                lid = int(layer["layer_id"])
                loaded = base_snap._load_sidecar_page(layers_by_id[lid], p_idx)
                old_sc_pages[lid] = list(loaded) if loaded else [None] * len(old_entries)

            surv_base: list[dict[str, Any]] = []
            surv_sc: dict[int, list[dict[str, Any] | None]] = {int(layer["layer_id"]): [] for layer in root_layers}
            p_outcomes = outcomes_by_page[p_idx]
            p_dv_remap: dict[str, tuple[str | None, dict[int, int] | None]] = {}

            for s_idx, old_ent in enumerate(old_entries):
                old_u = str(old_ent["chunk_uuid_hex"])
                co = p_outcomes.get(s_idx)
                if co is None:
                    surv_base.append(dict(old_ent))
                    for lid in surv_sc:
                        sc_s = old_sc_pages[lid][s_idx]
                        surv_sc[lid].append(dict(sc_s) if sc_s is not None else None)
                    continue
                if co["status"] == "dropped":
                    base_byte_delta -= int(old_ent.get("chunk_bytes", 0))
                    for lid in surv_sc:
                        sc_s = old_sc_pages[lid][s_idx]
                        if sc_s is not None:
                            sc_byte_deltas[lid] -= int(sc_s.get("chunk_bytes", 0))
                    p_dv_remap[old_u] = (None, None)
                    continue
                # Rewritten chunk (tombstones already stripped by Rust!)
                new_be = co["new_base_entry"]
                assert new_be is not None
                all_new_entries.append(new_be)
                base_byte_delta += int(new_be.get("chunk_bytes", 0)) - int(old_ent.get("chunk_bytes", 0))
                surv_base.append(new_be)
                # Empty row_map strips any prior DV tombstones for this rewritten chunk
                p_dv_remap[old_u] = (str(new_be["chunk_uuid_hex"]), {})
                new_sc_map = co.get("new_sidecar_entries") or {}
                for lid in surv_sc:
                    old_s = old_sc_pages[lid][s_idx]
                    old_b = int(old_s.get("chunk_bytes", 0)) if old_s is not None else 0
                    if str(lid) in new_sc_map:
                        new_s = new_sc_map[str(lid)]
                        new_b = int(new_s.get("chunk_bytes", 0)) if new_s is not None else 0
                        sc_byte_deltas[lid] += new_b - old_b
                        if new_s is not None:
                            all_new_entries.append(new_s)
                        surv_sc[lid].append(new_s)
                    elif lid in overlay_layer_ids:
                        # Folded into base chunk -> clear overlay slot!
                        sc_byte_deltas[lid] -= old_b
                        surv_sc[lid].append(None)
                    else:
                        surv_sc[lid].append(dict(old_s) if old_s is not None else None)

            if not surv_base:
                dropped_pages.add(p_idx)
                continue

            touched_pages_surv_entries[p_idx] = surv_base
            chunk_remap_for_dv[p_idx] = p_dv_remap
            new_base_hashes.append(_encode_and_put_base_page(store, surv_base, new_ca_keys))
            new_row_prefix.append(new_row_prefix[-1] + sum(int(e["num_rows"]) for e in surv_base))
            if have_chunk_prefix:
                new_chunk_prefix.append(new_chunk_prefix[-1] + len(surv_base))
            for layer in root_layers:
                lid = int(layer["layer_id"])
                new_sc_hashes[lid].append(
                    _encode_and_put_sidecar_page(store, str(layer["layer_name"]), surv_sc[lid], new_ca_keys)
                )

        new_root["base_pages"]["page_hashes"] = new_base_hashes
        new_root["base_pages"]["page_row_prefix"] = new_row_prefix
        if have_chunk_prefix:
            new_root["base_pages"]["page_chunk_prefix"] = new_chunk_prefix
            new_root["meta"]["total_chunks"] = new_chunk_prefix[-1]
        else:
            new_root["meta"]["total_chunks"] = sum(
                len(touched_pages_surv_entries[p])
                if p in touched_pages_surv_entries
                else len(base_snap._load_base_page(p))
                for p in range(num_pages)
                if p not in dropped_pages
            )
        new_root["meta"]["total_base_bytes"] = max(
            0, int(new_root["meta"].get("total_base_bytes", 0)) + base_byte_delta
        )

        total_sc_delta = 0
        for layer in root_layers:
            lid = int(layer["layer_id"])
            layer["sidecar_page_hashes"] = new_sc_hashes[lid]
            layer["total_bytes"] = max(0, int(layer.get("total_bytes", 0)) + sc_byte_deltas[lid])
            total_sc_delta += sc_byte_deltas[lid]
        new_root["meta"]["total_sidecar_bytes"] = max(
            0, int(new_root["meta"].get("total_sidecar_bytes", 0)) + total_sc_delta
        )

        # Update Deletion Vector (stripping rewritten chunks, dropping dropped pages)
        from litdata.ldv2.crud import _sync_deletion_vector_cow

        if base_snap._has_active_deletions():
            _sync_deletion_vector_cow(
                store,
                base_snap,
                new_root,
                touched_pages_base_entries=touched_pages_surv_entries,
                chunk_remap_by_page=chunk_remap_for_dv,
                dropped_pages=dropped_pages,
                appended_page_count=0,
                new_ca_keys=new_ca_keys,
            )
        else:
            new_root["meta"]["total_rows"] = new_row_prefix[-1]

        # Apply Rust-computed view updates (respecting dropped pages!)
        vu_by_view: dict[str, dict[int, dict[str, Any]]] = {}
        for vu in res.get("view_updates") or []:
            vu_by_view.setdefault(str(vu["view_name"]), {})[int(vu["page_idx"])] = vu
        for v_doc in new_root.get("selection_views", []):
            vname = str(v_doc["view_name"])
            pmap = vu_by_view.get(vname, {})
            old_vh = list(v_doc.get("view_page_hashes") or [])
            old_rp = [int(x) for x in (v_doc.get("view_page_row_prefix") or [])]
            has_rp = len(old_rp) == num_pages + 1
            old_wp = [float(x) for x in (v_doc.get("view_page_weight_prefix") or [])]
            has_wp = len(old_wp) == num_pages + 1
            n_vh: list[list[int]] = []
            n_rp = [0]
            n_wp = [0.0]
            for p_idx in range(num_pages):
                if p_idx in dropped_pages:
                    continue
                if p_idx in pmap:
                    vu = pmap[p_idx]
                    nh = str(vu["new_page_hash_hex"])
                    if nh == _ZERO_HASH_HEX:
                        n_vh.append(_ZERO_HASH)
                    else:
                        n_vh.append(_hex_to_uuid_list(nh))
                        new_ca_keys.append(f"selections/{vname}/{nh}.lds")
                    n_rp.append(n_rp[-1] + int(vu["page_selected_rows"]))
                    n_wp.append(n_wp[-1] + float(vu["page_weight_sum"]))
                else:
                    n_vh.append(old_vh[p_idx])
                    n_rp.append(n_rp[-1] + (old_rp[p_idx + 1] - old_rp[p_idx]) if has_rp else n_rp[-1])
                    n_wp.append(n_wp[-1] + (old_wp[p_idx + 1] - old_wp[p_idx]) if has_wp else n_wp[-1])
            if has_rp:
                v_doc["view_page_row_prefix"] = n_rp
                v_doc["total_selected_rows"] = n_rp[-1]
            else:
                total_sel = 0
                for p_i in range(num_pages):
                    if p_i in dropped_pages:
                        continue
                    if p_i in pmap:
                        total_sel += int(pmap[p_i]["page_selected_rows"])
                    else:
                        ents_i = base_snap._load_base_page(p_i)
                        bmap_i = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in ents_i}
                        vp_i = base_snap._load_view_page_native(v_doc, p_i, bmap_i)
                        if vp_i is not None:
                            total_sel += int(vp_i.total_rows)
                v_doc["total_selected_rows"] = total_sel
            v_doc["view_page_hashes"] = n_vh
            if has_wp:
                v_doc["view_page_weight_prefix"] = n_wp

        if all_new_entries:
            new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
                new_root["schema"].get("group_layouts_json", "{}"), all_new_entries
            )

        if mode == "update" and int(res["total_rows_updated"]) > 0 and new_root.get("selection_views"):
            from litdata.ldv2.branch import _refresh_views_in_root

            old_to_new_page: dict[int, int] = {}
            new_p_cursor = 0
            for old_p in range(num_pages):
                if old_p not in dropped_pages:
                    old_to_new_page[old_p] = new_p_cursor
                    new_p_cursor += 1
            touched_old_pages = {int(co["page_idx"]) for co in res.get("chunk_outcomes") or []}
            touched_new_pages = {old_to_new_page[p] for p in touched_old_pages if p in old_to_new_page}
            _refresh_views_in_root(
                repo,
                new_root,
                page_indices=touched_new_pages,
                modified_cols=set(mod_cols),
                new_ca_keys=new_ca_keys,
                max_workers=max_workers,
            )

        default_msg = (
            f"Update {res['total_rows_updated']} row(s)"
            if mode == "update"
            else f"Delete {res['total_rows_deleted']} row(s)"
        )
        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or default_msg,
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def _append_records_to_root(
    branch: Branch,
    base_snap: Snapshot,
    new_root: dict[str, Any],
    *,
    records: list[dict[str, Any]],
    chunk_size: int | None,
    chunk_bytes: int,
    user_codecs: dict[str, tuple[int, int]] | None,
    enc_key_id: int | None,
    new_ca_keys: list[str],
    ingest_state: Any = None,
) -> int:
    """Appends `records` as fresh base page(s) directly onto `new_root` (padding layers, views, DV)."""
    from litdata.ldv2.branch import _base_column_layout
    from litdata.ldv2.crud import (
        _merge_pytree_updates,
        _normalize_column_for_v2,
        _validate_and_widen_schema,
    )
    from litdata.ldv2.exceptions import SchemaEvolutionError

    if not records:
        return 0

    repo = branch._repo
    active_cols = {
        c["name"]: c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }
    res_map = {int(r["logical_column_id"]): r for r in new_root["resolution"]}
    base_schema_by_name, base_col_ids = _base_column_layout(active_cols, res_map)
    is_empty_initial_schema = len(active_cols) == 0

    if not is_empty_initial_schema:
        unknown_keys = {k for r in records for k in r} - set(active_cols.keys())
        if unknown_keys:
            raise SchemaEvolutionError(f"Appended/upserted records contain unknown column(s): {sorted(unknown_keys)}")

        required_base = [
            name
            for name, c in base_schema_by_name.items()
            if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
            and (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0
        ]
        for rec in records:
            missing_req = [c for c in required_base if c not in rec]
            if missing_req:
                raise SchemaEvolutionError(
                    f"Appended/upserted record missing required non-nullable column(s): {sorted(missing_req)}"
                )

    base_defaults: dict[str, Any] = {}
    for name, c in base_schema_by_name.items():
        if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
            dv0 = decode_default_value_bytes(c, 1)[0]
            base_defaults[name] = dv0.item() if isinstance(dv0, np.generic) else dv0

    nullable_base = {
        name for name, c in base_schema_by_name.items() if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) != 0
    }
    ser_map_cache: list[dict[str, Any] | None] = [None]
    pytree_codecs_updates: dict[str, dict[str, Any]] = {}
    _NATIVE_TYPES = (
        int,
        float,
        bool,
        str,
        bytes,
        bytearray,
        memoryview,
        np.ndarray,
        np.generic,
        type(None),
    )
    from litdata.ldv2.crud import (
        _apply_ts_overrides,
        _extract_existing_pytree_codecs,
        _is_native_scalar_or_array,
        _is_plain_json_struct,
        _preserve_existing_col_dtypes,
        _to_json_plain,
    )

    existing_pt_json = new_root.get("schema", {}).get("pytree_spec_json") or "{}"
    existing_col_codec_map = _extract_existing_pytree_codecs(existing_pt_json, new_root["schema"]["columns"])
    existing_col_codec_names = set(existing_col_codec_map.keys())
    pre_existing_resolved_cols = {
        cname
        for cname, cmeta in active_cols.items()
        if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0
    }

    def _is_json_utf8_col(cname: str) -> bool:
        cmeta = active_cols.get(cname)
        return (
            cmeta is not None
            and int(cmeta.get("logical_type_id", 0)) == TYPE_UTF8
            and (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0
            and cname not in existing_col_codec_names
        )

    has_tagged_cols = any(isinstance(cd, dict) and cd.get("kind") == "tagged" for cd in existing_col_codec_map.values())
    has_non_native = has_tagged_cols or any(
        not _is_native_scalar_or_array(v) and not (_is_plain_json_struct(v) and _is_json_utf8_col(k))
        for rec in records
        for k, v in rec.items()
    )
    has_json_utf8 = any(
        isinstance(v, (dict, list, tuple)) and _is_json_utf8_col(k) for rec in records for k, v in rec.items()
    )

    def _encode_json_utf8_col(cname: str, col_vals: list[Any]) -> Any:
        if all(
            v is None or isinstance(v, str) or (isinstance(v, (dict, list, tuple)) and _is_plain_json_struct(v))
            for v in col_vals
        ):
            return [
                None if v is None else (v if isinstance(v, str) else json.dumps(_to_json_plain(v))) for v in col_vals
            ]
        return _normalize_column_for_v2(
            cname,
            col_vals,
            ser_map_cache=ser_map_cache,
            pytree_codecs_out=pytree_codecs_updates,
            col_meta=active_cols.get(cname),
            existing_pytree_codecs=existing_col_codec_names,
            existing_pytree_codec_map=existing_col_codec_map,
        )

    if is_empty_initial_schema:
        inferred_keys = list(dict.fromkeys(k for rec in records for k in rec))
        if has_non_native:
            norm_init_cols: dict[str, Any] = {}
            for cname in inferred_keys:
                col_vals = [rec.get(cname) for rec in records]
                norm_init_cols[cname] = _normalize_column_for_v2(
                    cname,
                    col_vals,
                    ser_map_cache=ser_map_cache,
                    pytree_codecs_out=pytree_codecs_updates,
                )
            base_only_recs = [{cname: norm_init_cols[cname][i] for cname in inferred_keys} for i in range(len(records))]
        else:
            base_only_recs = list(records)
    elif has_non_native or has_json_utf8:
        norm_base_cols: dict[str, Any] = {}
        for cname in base_col_ids:
            col_vals = [rec.get(cname, base_defaults.get(cname)) for rec in records]
            if _is_json_utf8_col(cname):
                norm_base_cols[cname] = _encode_json_utf8_col(cname, col_vals)
            elif has_non_native:
                norm_base_cols[cname] = _normalize_column_for_v2(
                    cname,
                    col_vals,
                    ser_map_cache=ser_map_cache,
                    pytree_codecs_out=pytree_codecs_updates,
                    col_meta=active_cols.get(cname),
                    existing_pytree_codecs=existing_col_codec_names,
                    existing_pytree_codec_map=existing_col_codec_map,
                )
            else:
                norm_base_cols[cname] = col_vals
        _preserve_existing_col_dtypes(norm_base_cols, active_cols)
        base_only_recs = [{cname: norm_base_cols[cname][i] for cname in base_col_ids} for i in range(len(records))]
    else:
        col_dict: dict[str, Any] = {
            cname: [rec.get(cname, base_defaults.get(cname)) for rec in records] for cname in base_col_ids
        }
        _preserve_existing_col_dtypes(col_dict, active_cols)
        base_only_recs = [
            {cname: col_dict[cname][i] for cname in base_col_ids if cname in rec or cname in base_defaults}
            for i, rec in enumerate(records)
        ]
    # Preserve sidecar column values if provided on appended records
    non_overlay_layers: dict[int, tuple[str, dict[str, int]]] = {}
    for layer in new_root.get("sidecar_layers", []):
        if is_base_overlay_layer(layer, active_cols, res_map):
            continue
        lid = int(layer["layer_id"])
        l_cids = {
            cname: int(res_map[int(c["logical_column_id"])]["file_local_column_id"])
            for cname, c in active_cols.items()
            if int(res_map[int(c["logical_column_id"])]["layer_id"]) == lid
        }
        if l_cids:
            non_overlay_layers[lid] = (str(layer["layer_name"]), l_cids)

    dir_entries, appended_schemas, added_rows, written_ca = repo._write_chunks_and_pages(
        records=base_only_recs,
        col_ids=base_col_ids or None,
        chunk_size=chunk_size,
        chunk_bytes=chunk_bytes,
        codecs=user_codecs,
        key_id=enc_key_id,
        nullable_cols=nullable_base,
        existing_col_schemas=active_cols or None,
    )
    if not dir_entries:
        return 0
    if is_empty_initial_schema:
        next_cid = int(new_root["meta"].get("next_column_id", 0))
        for sd in appended_schemas:
            lcid = int(sd["logical_column_id"])
            next_cid = max(next_cid, lcid + 1)
            new_root["schema"]["columns"].append(
                {
                    "column_uuid": list(uuid.uuid4().bytes),
                    "logical_column_id": lcid,
                    "name": sd["name"],
                    "logical_type_id": int(sd["logical_type_id"]),
                    "elem_dtype_id": int(sd.get("elem_dtype_id", 0)),
                    "flags": int(sd.get("flags", 0)),
                    "list_depth": int(sd.get("list_depth", 0)),
                    "shape": list(sd.get("shape", [])),
                    "default_value_bytes": [],
                }
            )
            new_root.setdefault("resolution", []).append(
                {
                    "logical_column_id": lcid,
                    "layer_id": 0,
                    "file_local_column_id": lcid,
                    "flags": 0,
                    "fallback_layer_id": 0,
                    "fallback_file_local_column_id": 0,
                }
            )
        new_root["meta"]["next_column_id"] = next_cid
    else:
        _validate_and_widen_schema(new_root, appended_schemas, active_cols)

    new_page_hashes, new_page_rows, new_page_chunks, page_ca = repo._pack_and_upload_base_pages(dir_entries)
    new_ca_keys.extend(written_ca)
    new_ca_keys.extend(page_ca)

    old_num_pages = len(new_root["base_pages"]["page_hashes"])
    prefix = [int(x) for x in new_root["base_pages"]["page_row_prefix"]]
    acc = prefix[-1]
    for pr in new_page_rows:
        acc += pr
        prefix.append(acc)
    new_root["base_pages"]["page_row_prefix"] = prefix
    c_prefix = [int(x) for x in (new_root["base_pages"].get("page_chunk_prefix") or [])]
    if len(c_prefix) == len(new_root["base_pages"]["page_hashes"]) + 1:
        c_acc = c_prefix[-1]
        for pc in new_page_chunks:
            c_acc += pc
            c_prefix.append(c_acc)
        new_root["base_pages"]["page_chunk_prefix"] = c_prefix
    new_root["base_pages"]["page_hashes"].extend(new_page_hashes)

    n_new_pages = len(new_page_hashes)
    # Write sidecar chunks for non-overlay sidecar layers if incoming records supplied those columns
    store = repo._get_store()
    dek = repo._dek_map[enc_key_id] if (enc_key_id and repo._dek_map) else None
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    written_local_rels: list[str] = []
    extra_layout_entries: list[dict[str, Any]] = list(dir_entries)
    sidecar_added_bytes = 0

    from litdata.ldv2.crud import (
        _encode_and_put_sidecar_page,
        _sanitize_bitpack_codecs,
        _sync_local_paths,
        _write_sidecar_chunk,
    )
    from litdata.ldv2.types import infer_and_pack_columns

    # Precompute per-chunk record slices and which non-overlay sidecar layers must write a slot for
    # each appended chunk. If a fallback target layer `fb_lid > 0` writes a new sidecar chunk (for
    # sibling columns still hosted in `fb_lid`), any overlay layer `lid` whose columns fall back to
    # `fb_lid` MUST also materialize a sidecar slot for that chunk (with defaults/None); otherwise
    # reads would fall back into the new `fb_lid` chunk that no longer contains the overlaid column!
    chunk_rec_slices: list[list[dict[str, Any]]] = []
    rec_cursor = 0
    for ent in dir_entries:
        nr = int(ent["num_rows"])
        chunk_rec_slices.append(records[rec_cursor : rec_cursor + nr])
        rec_cursor += nr

    chunks_to_write_by_lid: dict[int, set[int]] = {}
    fb_targets_by_lid: dict[int, set[int]] = {}
    for lid, (_, l_cids) in non_overlay_layers.items():
        chunks_to_write_by_lid[lid] = {
            c_idx
            for c_idx, chunk_recs in enumerate(chunk_rec_slices)
            if any(any(cn in r for cn in l_cids) for r in chunk_recs)
        }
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
            fb_targets_by_lid[lid] = fb_set

    changed = True
    while changed:
        changed = False
        for lid, fb_set in fb_targets_by_lid.items():
            cur = chunks_to_write_by_lid[lid]
            for fb_lid in fb_set:
                fb_chunks = chunks_to_write_by_lid.get(fb_lid)
                if fb_chunks and not fb_chunks.issubset(cur):
                    cur.update(fb_chunks)
                    changed = True

    for layer in new_root.get("sidecar_layers", []):
        lid = int(layer["layer_id"])
        info = non_overlay_layers.get(lid)
        write_chunks = chunks_to_write_by_lid.get(lid, set())
        if info is None or not write_chunks:
            layer["sidecar_page_hashes"].extend([_ZERO_HASH] * n_new_pages)
            if info is not None:
                for cn in info[1]:
                    cmeta = active_cols.get(cn)
                    if cmeta is None:
                        continue
                    r_doc = res_map.get(int(cmeta["logical_column_id"]), {})
                    is_base_fb = (int(r_doc.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                        r_doc.get("fallback_layer_id", 0)
                    ) == 0
                    if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0 and not is_base_fb:
                        cmeta["flags"] = int(cmeta["flags"]) | COL_SCHEMA_FLAG_NULLABLE
            continue
        lname, l_cids = info
        new_slots_all: list[dict[str, Any] | None] = []
        layer_added_bytes = 0
        for c_idx, ent in enumerate(dir_entries):
            chunk_recs = chunk_rec_slices[c_idx]
            if c_idx in write_chunks:
                sc_batch: dict[str, Any] = {}
                for cn in l_cids:
                    cmeta = active_cols[cn]
                    if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                        dval = decode_default_value_bytes(cmeta, 1)[0]
                        if isinstance(dval, np.generic):
                            dval = dval.item()
                    else:
                        dval = None
                    raw_vals = [r.get(cn, dval) for r in chunk_recs]
                    if _is_json_utf8_col(cn):
                        sc_batch[cn] = _encode_json_utf8_col(cn, raw_vals)
                    elif has_non_native:
                        sc_batch[cn] = _normalize_column_for_v2(
                            cn,
                            raw_vals,
                            ser_map_cache=ser_map_cache,
                            pytree_codecs_out=pytree_codecs_updates,
                            col_meta=active_cols.get(cn),
                            existing_pytree_codecs=existing_col_codec_names,
                            existing_pytree_codec_map=existing_col_codec_map,
                        )
                    else:
                        sc_batch[cn] = raw_vals
                sc_ts = _preserve_existing_col_dtypes(sc_batch, active_cols)
                sc_codecs = {c: v for c, v in (user_codecs or {}).items() if c in l_cids}
                n_sc, sc_rust, sc_sdescs = infer_and_pack_columns(sc_batch, l_cids, codecs=sc_codecs or None)
                _apply_ts_overrides(sc_rust, sc_sdescs, sc_ts)
                _sanitize_bitpack_codecs(sc_rust)
                _validate_and_widen_schema(new_root, sc_sdescs, active_cols)
                slot = _write_sidecar_chunk(
                    store,
                    sc_rust,
                    n_sc,
                    base_ent=ent,
                    base_snap_hash_hex=base_snap_hash_hex,
                    enc_key_id=enc_key_id,
                    dek=dek,
                    written_local_rels=written_local_rels,
                )
                extra_layout_entries.append(slot)
                slot_bytes = int(slot.get("chunk_bytes", 0))
                layer_added_bytes += slot_bytes
                sidecar_added_bytes += slot_bytes
                new_slots_all.append(slot)
            else:
                new_slots_all.append(None)
                for cn in l_cids:
                    cmeta = active_cols.get(cn)
                    if cmeta is None:
                        continue
                    r_doc = res_map.get(int(cmeta["logical_column_id"]), {})
                    is_base_fb = (int(r_doc.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                        r_doc.get("fallback_layer_id", 0)
                    ) == 0
                    if (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) == 0 and not is_base_fb:
                        cmeta["flags"] = int(cmeta["flags"]) | COL_SCHEMA_FLAG_NULLABLE

        slot_cursor = 0
        for p_count in new_page_chunks:
            p_slots = new_slots_all[slot_cursor : slot_cursor + p_count]
            slot_cursor += p_count
            layer["sidecar_page_hashes"].append(_encode_and_put_sidecar_page(store, lname, p_slots, new_ca_keys))
        layer["total_bytes"] = int(layer.get("total_bytes", 0)) + layer_added_bytes

    if ingest_state is not None:
        from litdata.ldv2.pytree_codec import bind_pytree_spec_column_uuids, merge_pytree_specs

        existing_pt = str(new_root["schema"].get("pytree_spec_json", "{}") or "{}")
        incoming_pt = ingest_state.build_pytree_spec_json(existing_pt)
        if existing_pt != "{}" or incoming_pt != "{}":
            merged_spec = merge_pytree_specs(existing_pt, incoming_pt)
            new_root["schema"]["pytree_spec_json"] = bind_pytree_spec_column_uuids(
                merged_spec, new_root["schema"]["columns"]
            )

    if pytree_codecs_updates:
        existing_pt = str(new_root["schema"].get("pytree_spec_json", "") or "")
        new_root["schema"]["pytree_spec_json"] = _merge_pytree_updates(
            existing_pt,
            pytree_codecs_updates,
            new_root["schema"]["columns"],
            pre_existing_resolved_cols=pre_existing_resolved_cols,
        )

    _sync_local_paths(store, written_local_rels)

    for view in new_root.get("selection_views", []):
        view["view_page_hashes"].extend([_ZERO_HASH] * n_new_pages)
        vrp = view.get("view_page_row_prefix")
        if vrp:
            vrp.extend([int(vrp[-1])] * n_new_pages)
        vwp = view.get("view_page_weight_prefix")
        if vwp:
            vwp.extend([float(vwp[-1])] * n_new_pages)
    dv = new_root.get("deletion_vector")
    if dv is not None:
        dv["del_page_hashes"].extend([_ZERO_HASH] * n_new_pages)
        drp = dv.get("del_page_row_prefix")
        if drp:
            drp.extend([int(drp[-1])] * n_new_pages)

    added_bytes = sum(int(e.get("chunk_bytes", 0)) for e in dir_entries)
    new_root["meta"]["total_rows"] = int(new_root["meta"]["total_rows"]) + added_rows
    new_root["meta"]["total_chunks"] = int(new_root["meta"]["total_chunks"]) + len(dir_entries)
    new_root["meta"]["total_base_bytes"] = int(new_root["meta"].get("total_base_bytes", 0)) + added_bytes
    new_root["meta"]["total_sidecar_bytes"] = int(new_root["meta"].get("total_sidecar_bytes", 0)) + sidecar_added_bytes
    new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
        new_root["schema"].get("group_layouts_json", "{}"), extra_layout_entries
    )
    if added_rows > 0 and new_root.get("selection_views"):
        from litdata.ldv2.branch import _refresh_views_in_root

        _refresh_views_in_root(
            repo,
            new_root,
            page_indices=set(range(old_num_pages, old_num_pages + n_new_pages)),
            modified_cols=None,
            new_ca_keys=new_ca_keys,
        )
    return added_rows


def _apply_upsert_to_root(
    branch: Branch,
    base_snap: Snapshot,
    new_root: dict[str, Any],
    *,
    records: Iterable[dict[str, Any]],
    on: str,
    chunk_size: int | None,
    chunk_bytes: int,
    user_codecs: dict[str, tuple[int, int]] | None,
    enc_key_id: int | None,
    max_workers: int | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    new_ca_keys: list[str],
) -> tuple[int, int] | None:
    """Applies Rust parallel key-lookup + overlay update + append directly onto `new_root`."""
    from litdata.ldv2.crud import _build_column_layout, _dedupe_empty_schema_upsert_records

    active_cols, res_map, layers_by_id, _, _, _ = _build_column_layout(base_snap)
    if not active_cols and base_snap.total_rows == 0:
        dedup_recs = _dedupe_empty_schema_upsert_records(records, on=on)
        if not dedup_recs:
            return (0, 0)
        n_ins = _append_records_to_root(
            branch,
            base_snap,
            new_root,
            records=dedup_recs,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            user_codecs=user_codecs,
            enc_key_id=enc_key_id,
            new_ca_keys=new_ca_keys,
        )
        return (0, n_ins)
    if on not in active_cols:
        raise KeyError(f"Key column {on!r} not found in snapshot {base_snap.id!r}")

    key_meta = active_cols[on]
    incoming_by_key: dict[Any, dict[str, Any]] = {}
    null_key_records: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping) or on not in rec:
            raise KeyError(f"Each record in `upsert(..., on={on!r})` must contain key column {on!r}")
        raw_k = rec[on]
        if raw_k is None:
            null_key_records.append(dict(rec))
            continue
        ckey = _canonicalize_key_for_col(key_meta, raw_k)
        if ckey is None:
            null_key_records.append(dict(rec))
            continue
        incoming_by_key[ckey] = dict(rec)
    if not incoming_by_key and not null_key_records:
        return (0, 0)

    keys_list = list(incoming_by_key.keys())
    hits: list[dict[str, Any]] = []
    if keys_list:
        found = rust_find_keys(
            base_snap,
            on,
            keys_list,
            active_cols=active_cols,
            res_map=res_map,
            layers_by_id=layers_by_id,
            sidecar_cache=sidecar_cache,
            max_workers=max_workers,
        )
        if found is None:
            return None
        hits = found

    matched_tidx: set[int] = set()
    # Keep last-wins target_idx per (chunk_key, local_row) while marking ALL colliding target_idx
    # matched (e.g. two distinct Python floats quantizing to the same float32 key).
    last_hit_by_row: dict[tuple[tuple[int, int], int], int] = {}
    for h in hits:
        tidx = int(h["target_idx"])
        matched_tidx.add(tidx)
        rk = ((int(h["page_idx"]), int(h["slot_idx"])), int(h["local_row"]))
        prev = last_hit_by_row.get(rk)
        if prev is None or tidx > prev:
            last_hit_by_row[rk] = tidx

    modified_cols_set: set[str] = set()
    null_written_cols: set[str] = set()
    chunk_patches_by_col: dict[tuple[int, int], dict[str, list[tuple[int, dict[str, Any]]]]] = {}

    for (ck, lr), tidx in last_hit_by_row.items():
        rec = incoming_by_key[keys_list[tidx]]
        for cname, val in rec.items():
            if cname == on:
                continue
            if cname not in active_cols:
                raise KeyError(f"Column {cname!r} not found in snapshot {base_snap.id!r}")
            ev = encode_patch_value_for_col(active_cols[cname], val)
            if ev is None:
                return None
            if ev["kind"] == "Null":
                null_written_cols.add(cname)
            modified_cols_set.add(cname)
            chunk_patches_by_col.setdefault(ck, {}).setdefault(cname, []).append((lr, ev))

    n_upd = 0
    if chunk_patches_by_col:
        candidate_chunks: list[tuple[int, int, dict[str, Any]]] = []
        chunk_sparse_ops: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for (p_idx, slot_idx), pbc in sorted(chunk_patches_by_col.items()):
            ent = base_snap._load_base_page(p_idx)[slot_idx]
            candidate_chunks.append((p_idx, slot_idx, ent))
            chunk_sparse_ops[(p_idx, slot_idx)] = [{"op": "UpdateSparse", "patches_by_col": pbc}]

        upd_res = _apply_overlay_update_to_root(
            base_snap,
            new_root,
            modified_cols=sorted(modified_cols_set),
            candidate_chunks=candidate_chunks,
            global_ops=[],
            chunk_sparse_ops=chunk_sparse_ops,
            pred_cols=set(),
            null_written_cols=null_written_cols,
            user_codecs=user_codecs,
            enc_key_id=enc_key_id,
            max_workers=max_workers,
            sidecar_cache=sidecar_cache,
            new_ca_keys=new_ca_keys,
        )
        if upd_res is None:
            return None
        n_upd = upd_res

    new_records = [incoming_by_key[k] for idx, k in enumerate(keys_list) if idx not in matched_tidx] + null_key_records
    n_ins = 0
    if new_records:
        n_ins = _append_records_to_root(
            branch,
            base_snap,
            new_root,
            records=new_records,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            user_codecs=user_codecs,
            enc_key_id=enc_key_id,
            new_ca_keys=new_ca_keys,
        )
    return (n_upd, n_ins)


def try_rust_upsert(
    branch: Branch,
    records: Iterable[dict[str, Any]],
    *,
    on: str,
    chunk_size: int | None = None,
    chunk_bytes: int = 64 * 1024 * 1024,
    codecs: dict[str, tuple[int, int]] | None = None,
    max_workers: int | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
) -> Snapshot | None:
    """Fast-path native Rust parallel upsert (overlay updates + zero-copy append in ONE atomic commit)."""
    repo = branch._repo
    enc_key_id, _ = repo._resolve_write_encryption(key_id)
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    tx_id = uuid.uuid4().hex

    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        new_root = json.loads(json.dumps(base_snap._root))
        new_ca_keys: list[str] = []
        res = _apply_upsert_to_root(
            branch,
            base_snap,
            new_root,
            records=records,
            on=on,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            user_codecs=codecs,
            enc_key_id=enc_key_id,
            max_workers=max_workers,
            sidecar_cache=sidecar_cache,
            new_ca_keys=new_ca_keys,
        )
        if res is None:
            return None
        n_upd, n_ins = res
        if n_upd == 0 and n_ins == 0:
            return base_snap

        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or f"Upsert ({n_upd} updated, {n_ins} inserted)",
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def try_rust_compact(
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
) -> Snapshot | None:
    """Fast-path parallel Rust compaction: strips DVs, folds base overlays (or all sidecars), remaps views."""
    from litdata.ldv2.crud import (
        _build_column_layout,
        _encode_and_put_base_page,
        _encode_and_put_sidecar_page,
        _encode_and_put_view_page,
    )

    repo = branch._repo
    enc_key_id, _ = repo._resolve_write_encryption(key_id)
    ref_doc, ref_meta = branch.head_ref()
    base_snap = repo.snapshot(ref_doc["snapshot_id"])
    active_cols, res_map, layers_by_id, base_col_ids, sidecar_col_ids_by_layer, col_layer = _build_column_layout(
        base_snap
    )
    if view is not None:
        base_snap._view_entry(view)

    num_pages = len(base_snap._root["base_pages"]["page_hashes"])
    existing_pytree = str(base_snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}")
    base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]
    all_active_col_names = list(active_cols.keys())

    # Identify overlay layers that should always fold back into base chunks on compact()
    overlay_layer_ids: set[int] = set()
    for layer in base_snap._root.get("sidecar_layers", []):
        if is_base_overlay_layer(layer, active_cols, res_map):
            overlay_layer_ids.add(int(layer["layer_id"]))

    if fold_sidecars:
        base_target_col_names = list(all_active_col_names)
        base_target_flids = {cname: idx for idx, cname in enumerate(base_target_col_names)}
        kept_layer_docs: list[dict[str, Any]] = []
    else:
        base_target_col_names = [
            cname for cname in all_active_col_names if col_layer[cname] == 0 or col_layer[cname] in overlay_layer_ids
        ]
        base_target_flids = {cname: int(base_col_ids[cname]) for cname in base_target_col_names}
        kept_layer_docs = [
            json.loads(json.dumps(layer))
            for layer in base_snap._root.get("sidecar_layers", [])
            if int(layer["layer_id"]) not in overlay_layer_ids
            and bool(sidecar_col_ids_by_layer.get(int(layer["layer_id"])))
        ]

    base_col_specs: list[dict[str, Any]] = []
    for cname in base_target_col_names:
        sp = col_schema_spec_for_rust(active_cols[cname], base_target_flids[cname], user_codecs=codecs)
        if sp is None:
            return None
        base_col_specs.append(sp)

    sidecar_layer_specs: list[dict[str, Any]] = []
    for layer in kept_layer_docs:
        lid = int(layer["layer_id"])
        l_cids = sidecar_col_ids_by_layer.get(lid, {})
        l_specs: list[dict[str, Any]] = []
        for cname, flid in l_cids.items():
            sp = col_schema_spec_for_rust(active_cols[cname], flid, user_codecs=codecs)
            if sp is None:
                return None
            l_specs.append(sp)
        sidecar_layer_specs.append({"layer_id": lid, "cols": l_specs, "is_base_overlay": False})

    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    input_chunks: list[dict[str, Any]] = []
    for p_idx in range(num_pages):
        del_rel = _del_page_rel_for_page(base_snap, p_idx)
        for slot_idx, ent in enumerate(base_snap._load_base_page(p_idx)):
            nrows = int(ent["num_rows"])
            if nrows == 0:
                continue
            col_sources: dict[str, dict[str, Any]] = {}
            for cname in all_active_col_names:
                src = col_read_source_for_chunk(
                    cname, p_idx, slot_idx, base_snap, active_cols, res_map, layers_by_id, sidecar_cache
                )
                if src is None:
                    return None
                col_sources[cname] = src
            cu = ent["chunk_uuid_hex"]
            input_chunks.append(
                {
                    "page_idx": p_idx,
                    "base_rel": f"chunks/{cu[:2]}/{cu}.ld2",
                    "base_uuid_hex": cu,
                    "num_rows": nrows,
                    **_base_hint_fields(ent),
                    "del_page_rel": del_rel,
                    "col_sources": col_sources,
                }
            )

    def _build_view_spec(v_doc: dict[str, Any]) -> dict[str, Any]:
        vname = str(v_doc["view_name"])
        page_rels: list[str | None] = []
        for h in v_doc.get("view_page_hashes") or []:
            hx = _uuid_list_to_hex(h)
            page_rels.append(None if hx == _ZERO_HASH_HEX else f"selections/{vname}/{hx}.lds")
        # Rust `execute_compact` inspects the actual `.lds` page header flags (`LDSV_FLAG_HAS_WEIGHTS`);
        # default to False for empty views with no non-zero pages so unweighted views stay unweighted.
        has_w = False
        return {"view_name": vname, "has_weights": has_w, "page_rels": page_rels}

    filter_view_spec = _build_view_spec(base_snap._view_entry(view)) if view is not None else None
    preserved_views_docs = base_snap._root.get("selection_views", []) if view is None else []
    preserved_view_specs = [_build_view_spec(v_doc) for v_doc in preserved_views_docs]

    # Precompute conservative page size so Rust can encode `.lds` preserved view pages directly
    # without round-tripping millions of row IDs through JSON!
    n_base_cols = len(base_col_specs)
    est_spans = 0 if n_base_cols > 64 else n_base_cols
    est_entry_bytes = 104 + 112 * est_spans + 24 * n_base_cols
    planned_per_page = max(1, int(rs.ldv2_compute_chunks_per_page(est_entry_bytes))) if preserved_view_specs else 0

    plan = {
        "input_chunks": input_chunks,
        "base_cols": base_col_specs,
        "sidecar_layers": sidecar_layer_specs,
        "fold_sidecars": bool(fold_sidecars),
        "target_chunk_size": chunk_size,
        "target_chunk_bytes": int(target_chunk_bytes),
        "filter_view": filter_view_spec,
        "preserved_views": preserved_view_specs,
        "chunks_per_page": planned_per_page,
        "base_snap_hash_hex": base_snap_hash_hex,
        "pytree_spec": existing_pytree if existing_pytree != "{}" else None,
        "key_id": enc_key_id,
        "max_workers": max_workers,
    }

    tx_id = uuid.uuid4().hex
    store = repo._get_store()
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
        res = json.loads(
            rs.ldv2_crud_compact(
                store,
                json.dumps(plan),
                repo._dek_map,
                repo._require_encryption,
            )
        )
        new_root = json.loads(json.dumps(base_snap._root))
        new_root["deletion_vector"] = None
        new_ca_keys: list[str] = []

        # Update column resolution (fold overlays & optionally all sidecars) and prune dangling
        # tombstoned resolution.layer_id references to removed sidecar layers!
        kept_layer_ids = {int(layer["layer_id"]) for layer in kept_layer_docs}
        active_res_by_lcid = {int(r["logical_column_id"]): r for r in new_root["resolution"]}
        for cname, flid in base_target_flids.items():
            lcid = int(active_cols[cname]["logical_column_id"])
            res_doc = active_res_by_lcid.get(lcid)
            if res_doc is not None:
                res_doc["layer_id"] = 0
                res_doc["file_local_column_id"] = flid
                res_doc["flags"] = 0
                res_doc["fallback_layer_id"] = 0
                res_doc["fallback_file_local_column_id"] = 0
        sc_entries_raw: dict[str, list[dict[str, Any] | None]] = res.get("sidecar_entries_by_layer") or {}
        dense_kept_lids = {
            lid for lid in kept_layer_ids if all(s is not None for s in (sc_entries_raw.get(str(lid)) or []))
        }
        for res_doc in new_root["resolution"]:
            lid_r = int(res_doc.get("layer_id", 0))
            if lid_r != 0 and lid_r not in kept_layer_ids:
                res_doc["layer_id"] = 0
                res_doc["flags"] = 0
                res_doc["fallback_layer_id"] = 0
                res_doc["fallback_file_local_column_id"] = 0
            elif lid_r in dense_kept_lids and int(res_doc.get("fallback_layer_id", 0)) != 0:
                res_doc["fallback_layer_id"] = 0
                res_doc["fallback_file_local_column_id"] = 0
                res_doc["flags"] = 0
            fb_r = int(res_doc.get("fallback_layer_id", 0))
            if fb_r != 0 and fb_r not in kept_layer_ids:
                res_doc["fallback_layer_id"] = 0
                res_doc["fallback_file_local_column_id"] = 0
                res_doc["flags"] = 0

        # Propagate observed nullability from compacted output columns.
        nullable_names = set(res.get("nullable_col_names") or [])
        if nullable_names:
            for c_doc in new_root["schema"]["columns"]:
                if (int(c_doc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c_doc["name"] in nullable_names:
                    c_doc["flags"] = int(c_doc["flags"]) | COL_SCHEMA_FLAG_NULLABLE

        new_base_entries: list[dict[str, Any]] = res["base_entries"]
        pv_chunks_raw: dict[str, list[dict[str, Any] | None]] = res.get("preserved_view_chunks") or {}
        pv_pages_raw: dict[str, list[dict[str, Any]]] = res.get("preserved_view_pages") or {}

        all_new_entries: list[dict[str, Any]] = list(new_base_entries)
        new_base_hashes: list[list[int]] = []
        new_row_prefix = [0]
        new_chunk_prefix = [0]
        new_sc_hashes: dict[int, list[list[int]]] = {int(layer["layer_id"]): [] for layer in kept_layer_docs}
        new_view_hashes: dict[str, list[list[int]]] = {str(v["view_name"]): [] for v in preserved_views_docs}
        new_view_rp: dict[str, list[int]] = {str(v["view_name"]): [0] for v in preserved_views_docs}
        new_view_wp: dict[str, list[float]] = {str(v["view_name"]): [0.0] for v in preserved_views_docs}

        n_out = len(new_base_entries)
        if planned_per_page > 0:
            per_page = planned_per_page
        elif n_out > 0:
            sample = new_base_entries[0]
            max_spans = max((len(e.get("spans", [])) for e in new_base_entries), default=0)
            eff_spans = 0 if max_spans > 64 else len(sample.get("spans", []))
            entry_bytes = 104 + 112 * eff_spans + 24 * len(sample.get("zone_maps", []))
            per_page = max(1, int(rs.ldv2_compute_chunks_per_page(entry_bytes)))
        else:
            per_page = 1

        use_native_vp = planned_per_page > 0 and bool(pv_pages_raw)
        for p_start in range(0, n_out, per_page):
            p_end = min(p_start + per_page, n_out)
            p_entries = new_base_entries[p_start:p_end]
            new_base_hashes.append(_encode_and_put_base_page(store, p_entries, new_ca_keys))
            new_row_prefix.append(new_row_prefix[-1] + sum(int(e["num_rows"]) for e in p_entries))
            new_chunk_prefix.append(new_chunk_prefix[-1] + len(p_entries))

            for layer in kept_layer_docs:
                lid = int(layer["layer_id"])
                layer_list = sc_entries_raw.get(str(lid), [None] * n_out)
                p_slots = layer_list[p_start:p_end]
                for s in p_slots:
                    if s is not None:
                        all_new_entries.append(s)
                new_sc_hashes[lid].append(
                    _encode_and_put_sidecar_page(store, str(layer["layer_name"]), p_slots, new_ca_keys)
                )

            if not use_native_vp:
                for v_doc in preserved_views_docs:
                    vname = str(v_doc["view_name"])
                    v_list = pv_chunks_raw.get(vname, [None] * n_out)
                    raw_surv = [c for c in v_list[p_start:p_end] if c is not None]
                    has_w = any(
                        c.get("weights") is not None and len(c["weights"]) == len(c["rows"]) and len(c["rows"]) > 0
                        for c in raw_surv
                    )
                    surv = [
                        (c if has_w else {"chunk_uuid_hex": c["chunk_uuid_hex"], "rows": c["rows"], "weights": None})
                        for c in raw_surv
                    ]
                    new_view_hashes[vname].append(_encode_and_put_view_page(store, vname, surv, has_w, new_ca_keys))
                    new_view_rp[vname].append(new_view_rp[vname][-1] + sum(len(c["rows"]) for c in surv))
                    if has_w:
                        w_sum = sum(sum(float(w) for w in (c.get("weights") or [])) for c in surv)
                        new_view_wp[vname].append(new_view_wp[vname][-1] + w_sum)
                    else:
                        new_view_wp[vname].append(new_view_wp[vname][-1] + sum(len(c["rows"]) for c in surv))

        if use_native_vp:
            for v_doc in preserved_views_docs:
                vname = str(v_doc["view_name"])
                for vp_out in pv_pages_raw.get(vname, []):
                    h_hex = str(vp_out["page_hash_hex"])
                    if h_hex == _ZERO_HASH_HEX:
                        new_view_hashes[vname].append(_ZERO_HASH)
                    else:
                        new_view_hashes[vname].append(_hex_to_uuid_list(h_hex))
                        new_ca_keys.append(f"selections/{vname}/{h_hex}.lds")
                    new_view_rp[vname].append(new_view_rp[vname][-1] + int(vp_out["page_selected_rows"]))
                    new_view_wp[vname].append(new_view_wp[vname][-1] + float(vp_out["page_weight_sum"]))

        new_root["base_pages"]["page_hashes"] = new_base_hashes
        new_root["base_pages"]["page_row_prefix"] = new_row_prefix
        new_root["base_pages"]["page_chunk_prefix"] = new_chunk_prefix

        for layer in kept_layer_docs:
            lid = int(layer["layer_id"])
            layer["sidecar_page_hashes"] = new_sc_hashes[lid]
            layer["total_bytes"] = sum(
                int(s.get("chunk_bytes", 0)) for s in sc_entries_raw.get(str(lid), []) if s is not None
            )
        new_root["sidecar_layers"] = kept_layer_docs

        if view is not None:
            new_root["selection_views"] = []
        else:
            updated_views: list[dict[str, Any]] = []
            for v_doc in preserved_views_docs:
                vname = str(v_doc["view_name"])
                v_copy = json.loads(json.dumps(v_doc))
                v_copy["view_page_hashes"] = new_view_hashes[vname]
                v_copy["view_page_row_prefix"] = new_view_rp[vname]
                v_copy["total_selected_rows"] = new_view_rp[vname][-1]
                if len(new_view_wp[vname]) == len(new_view_hashes[vname]) + 1 and (
                    v_doc.get("view_page_weight_prefix")
                ):
                    v_copy["view_page_weight_prefix"] = new_view_wp[vname]
                else:
                    v_copy["view_page_weight_prefix"] = []
                updated_views.append(v_copy)
            new_root["selection_views"] = updated_views

        total_base_bytes = sum(int(e.get("chunk_bytes", 0)) for e in new_base_entries)
        total_sidecar_bytes = sum(
            int(s.get("chunk_bytes", 0))
            for layer in kept_layer_docs
            for s in sc_entries_raw.get(str(int(layer["layer_id"])), [])
            if s is not None
        )
        new_root["meta"]["total_rows"] = new_row_prefix[-1]
        new_root["meta"]["total_chunks"] = n_out
        new_root["meta"]["total_base_bytes"] = total_base_bytes
        new_root["meta"]["total_sidecar_bytes"] = total_sidecar_bytes
        if all_new_entries:
            new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
                new_root["schema"].get("group_layouts_json", "{}"), all_new_entries
            )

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

        desc = f"Compact into {n_out} chunk(s)"
        if view is not None:
            desc += f" (materialized view {view!r})"
        if fold_sidecars:
            desc += " (folded sidecars)"

        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or desc,
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )


def _plan_expr_rhs_overlay_inputs(
    base_snap: Snapshot,
    updates: Mapping[str, Any],
    *,
    where: ColumnExpr | None,
    indices: Iterable[int] | None,
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
) -> (
    tuple[
        list[str],
        list[tuple[int, int, dict[str, Any]]],
        list[dict[str, Any]],
        dict[tuple[int, int], list[dict[str, Any]]],
        set[str],
        set[str],
    ]
    | None
):
    """Evaluates declarative ``ColumnExpr`` RHS updates per candidate chunk into overlay sparse ops."""
    from litdata.ldv2.crud import (
        _build_column_layout,
        _can_prune_chunk_for_expr,
        _locate_global_indices,
        _prepare_zonemap_maps,
    )

    if not isinstance(updates, Mapping) or not updates:
        return None
    if not any(isinstance(v, ColumnExpr) for v in updates.values()):
        return None
    if where is not None and not isinstance(where, ColumnExpr):
        return None

    active_cols, res_map, layers_by_id, _, _, _ = _build_column_layout(base_snap)
    for cname in updates:
        if cname not in active_cols:
            raise KeyError(f"Column {cname!r} not found in snapshot {base_snap.id!r}")

    ref_cols: set[str] = set()
    for val in updates.values():
        if isinstance(val, ColumnExpr):
            ref_cols |= val.referenced_columns()
    if where is not None:
        ref_cols |= where.referenced_columns()
    missing_rc = ref_cols - set(active_cols.keys())
    if missing_rc:
        raise KeyError(f"Column(s) {sorted(missing_rc)!r} not found in snapshot {base_snap.id!r}")

    located_by_chunk: dict[tuple[int, int], list[int]] | None = None
    if indices is not None:
        total_rows = base_snap.total_rows
        norm_idxs: list[int] = []
        for raw_i in indices:
            if isinstance(raw_i, (bool, np.bool_)) or not isinstance(raw_i, (int, np.integer)):
                raise TypeError(f"Row index must be an integer, got {type(raw_i).__name__}")
            gi = int(raw_i)
            if gi < 0:
                gi += total_rows
            if gi < 0 or gi >= total_rows:
                raise IndexError(f"Row index {raw_i} out of range for dataset with {total_rows} rows")
            norm_idxs.append(gi)
        if not norm_idxs:
            return ([], [], [], {}, set(), set())
        loc = _locate_global_indices(base_snap, norm_idxs)
        located_by_chunk = {ck: [int(li) for li, _ in pairs] for ck, pairs in loc.items()}

    flid_to_base, sc_flid_to_name, ref_sc_layers = (
        _prepare_zonemap_maps(active_cols, res_map, where.referenced_columns())
        if where is not None
        else ({}, {}, set())
    )
    num_pages = len(base_snap._root["base_pages"]["page_hashes"])
    needed_cols = sorted(ref_cols)

    candidate_chunks: list[tuple[int, int, dict[str, Any]]] = []
    chunk_sparse_ops: dict[tuple[int, int], list[dict[str, Any]]] = {}
    modified_cols_set: set[str] = set()
    null_written_cols: set[str] = set()

    has_dels = base_snap._has_active_deletions()
    for p_idx in range(num_pages):
        base_entries = base_snap._load_base_page(p_idx)
        del_map_page = (
            base_snap._load_deletion_page(p_idx, {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in base_entries})
            if has_dels
            else {}
        )
        for slot_idx, ent in enumerate(base_entries):
            nrows = int(ent["num_rows"])
            if nrows == 0:
                continue
            ck = (p_idx, slot_idx)
            if located_by_chunk is not None and ck not in located_by_chunk:
                continue
            if where is not None and _can_prune_chunk_for_expr(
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
                where.referenced_columns(),
                sidecar_cache,
            ):
                continue

            del_set = del_map_page.get(str(ent["chunk_uuid_hex"]))
            if located_by_chunk is not None:
                local_mask = np.zeros(nrows, dtype=bool)
                for li in located_by_chunk[ck]:
                    local_mask[li] = True
            else:
                local_mask = np.ones(nrows, dtype=bool)
            if del_set:
                for dr in del_set:
                    if 0 <= dr < nrows:
                        local_mask[dr] = False
            if not np.any(local_mask):
                continue

            batch = (
                base_snap._read_chunk_columns(p_idx, slot_idx, ent, needed_cols, sidecar_page_cache=sidecar_cache)
                if needed_cols
                else {}
            )
            if where is not None:
                wmask = np.asarray(eval_column_expr(where, batch, active_cols), dtype=bool)
                local_mask &= wmask
            hit_rows = np.flatnonzero(local_mask)
            if hit_rows.size == 0:
                continue

            pbc: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for cname, rhs in updates.items():
                cmeta = active_cols[cname]
                if isinstance(rhs, ColumnExpr):
                    eval_vals = eval_column_expr(rhs, batch, active_cols)
                    is_scalar = isinstance(eval_vals, np.ndarray) and eval_vals.ndim == 0
                    scalar_val = eval_vals.item() if is_scalar else None
                    pairs: list[tuple[int, dict[str, Any]]] = []
                    for r_idx in hit_rows.tolist():
                        v = scalar_val if is_scalar else eval_vals[r_idx]
                        if isinstance(v, np.generic):
                            v = v.item()
                        ev = encode_patch_value_for_col(cmeta, v)
                        if ev is None:
                            return None
                        if ev["kind"] == "Null":
                            null_written_cols.add(cname)
                        pairs.append((int(r_idx), ev))
                    pbc[cname] = pairs
                else:
                    ev = encode_patch_value_for_col(cmeta, rhs)
                    if ev is None:
                        return None
                    if ev["kind"] == "Null":
                        null_written_cols.add(cname)
                    pbc[cname] = [(int(r_idx), ev) for r_idx in hit_rows.tolist()]
                modified_cols_set.add(cname)

            candidate_chunks.append((p_idx, slot_idx, ent))
            chunk_sparse_ops[ck] = [{"op": "UpdateSparse", "patches_by_col": pbc}]

    return (sorted(modified_cols_set), candidate_chunks, [], chunk_sparse_ops, set(), null_written_cols)


def execute_transaction(
    branch: Branch,
    ops: list[tuple[str, Any]],
    *,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
    strategy: str = "auto",
    max_workers: int | None = None,
) -> Snapshot:
    """Executes a batch of CRUD + metadata operations as ONE single atomic MVCC snapshot commit.

    Maintains an in-memory staging `Snapshot(repo, working_root)` between operations so chained
    operations observe exact sequential semantics without writing intermediate `LDSM` manifests
    or moving the branch ref until all ops succeed.
    """
    from litdata.ldv2.crud import (
        _apply_cow_delete_to_root,
        _apply_cow_updates_and_append_to_root,
        _dedupe_empty_schema_upsert_records,
        _has_any_expr_rhs,
        _plan_cow_delete_rows,
        _plan_cow_update_patches,
        _plan_cow_upsert_patches_and_inserts,
        _register_new_columns_in_root,
    )
    from litdata.ldv2.snapshot import Snapshot as SnapshotCls

    repo = branch._repo
    repo._ensure_cas_verified()
    enc_key_id, dek = repo._resolve_write_encryption(key_id)
    ref_doc, ref_meta = branch.head_ref()
    initial_snap = repo.snapshot(ref_doc["snapshot_id"])
    tx_id = uuid.uuid4().hex

    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=initial_snap.id) as lease:
        from litdata.ldv2.branch import _apply_metadata_op_to_root, _apply_pytree_cast_updates

        working_root = json.loads(json.dumps(initial_snap._root))
        orig_name_by_uuid = {
            _uuid_list_to_hex(c["column_uuid"]): str(c["name"])
            for c in initial_snap._root["schema"]["columns"]
            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and "column_uuid" in c
        }
        orig_active_names = set(orig_name_by_uuid.values())
        cast_updates: list[tuple[str, str, str, int]] = []
        new_ca_keys: list[str] = []
        any_change = False
        summary_parts: list[str] = []
        # Reuse decoded base/sidecar page caches keyed by content-addressed page hash across ops.
        shared_base_pages_by_hash: dict[str, list[dict[str, Any]]] = {}
        shared_sidecar_pages_by_hash: dict[tuple[str, str], list[dict[str, Any] | None]] = {}

        for op_kind, payload in ops:
            pre_base_hashes = [_uuid_list_to_hex(h) for h in working_root["base_pages"]["page_hashes"]]
            cur_snap = SnapshotCls(repo, working_root)
            for p_idx, hx in enumerate(pre_base_hashes):
                if hx in shared_base_pages_by_hash:
                    cur_snap._base_page_cache[p_idx] = shared_base_pages_by_hash[hx]
            sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
            pre_sidecar_state: dict[tuple[int, int], tuple[str, list[dict[str, Any] | None] | None]] = {}
            for layer in working_root.get("sidecar_layers", []):
                lid = int(layer["layer_id"])
                lname = str(layer["layer_name"])
                for p_idx, h_bytes in enumerate(layer.get("sidecar_page_hashes") or []):
                    hx = _uuid_list_to_hex(h_bytes)
                    cached_slots = shared_sidecar_pages_by_hash.get((lname, hx))
                    if cached_slots is not None:
                        sidecar_cache[(lid, p_idx)] = cached_slots
                    pre_sidecar_state[(lid, p_idx)] = (hx, cached_slots)

            if op_kind == "update":
                p_strat = payload.get("strategy") or strategy
                if p_strat not in ("auto", "overlay", "rewrite"):
                    raise ValueError(f"Unknown update strategy {p_strat!r}; expected 'auto', 'overlay', or 'rewrite'")
                upd_payload = payload["updates"]
                raw_indices = payload.get("indices")
                on_col = payload.get("on")
                has_top_expr_rhs = isinstance(upd_payload, Mapping) and any(
                    isinstance(v, ColumnExpr) for v in upd_payload.values()
                )
                has_any_expr_rhs = _has_any_expr_rhs(upd_payload, on=on_col)

                used_rust_overlay = False
                if (
                    p_strat in ("auto", "overlay")
                    and not (has_any_expr_rhs and on_col is not None)
                    and not (has_any_expr_rhs and not has_top_expr_rhs)
                ):
                    if has_top_expr_rhs:
                        planned = _plan_expr_rhs_overlay_inputs(
                            cur_snap,
                            upd_payload,
                            where=payload.get("where"),
                            indices=raw_indices,
                            sidecar_cache=sidecar_cache,
                        )
                    else:
                        effective_payload: Any = upd_payload
                        if raw_indices is not None and isinstance(upd_payload, Mapping):
                            row_patch = dict(upd_payload)
                            idx_dict: dict[int, dict[str, Any]] = {}
                            for raw_i in raw_indices:
                                if isinstance(raw_i, (bool, np.bool_)) or not isinstance(raw_i, (int, np.integer)):
                                    raise TypeError(f"Row index must be an integer, got {type(raw_i).__name__}")
                                idx_dict[int(raw_i)] = dict(row_patch)
                            effective_payload = idx_dict
                        planned = _plan_overlay_update_inputs(
                            cur_snap,
                            effective_payload,
                            where=payload.get("where"),
                            on=on_col,
                            max_workers=max_workers,
                            sidecar_cache=sidecar_cache,
                        )
                    if planned is not None:
                        mod_cols, cand_chunks, g_ops, c_ops, p_cols, null_cols = planned
                        if not mod_cols or not cand_chunks:
                            used_rust_overlay = True
                        else:
                            pre_op_root = json.loads(json.dumps(working_root))
                            n_u = _apply_overlay_update_to_root(
                                cur_snap,
                                working_root,
                                modified_cols=mod_cols,
                                candidate_chunks=cand_chunks,
                                global_ops=g_ops,
                                chunk_sparse_ops=c_ops,
                                pred_cols=p_cols,
                                null_written_cols=null_cols,
                                user_codecs=payload.get("codecs"),
                                enc_key_id=enc_key_id,
                                max_workers=max_workers,
                                sidecar_cache=sidecar_cache,
                                new_ca_keys=new_ca_keys,
                            )
                            if n_u is not None:
                                used_rust_overlay = True
                                if n_u > 0:
                                    any_change = True
                                    summary_parts.append(f"update {n_u}")
                            else:
                                working_root.clear()
                                working_root.update(pre_op_root)

                if not used_rust_overlay:
                    indices_list: list[int] | None = None
                    if raw_indices is not None:
                        indices_list = []
                        for raw_i in raw_indices:
                            if isinstance(raw_i, (bool, np.bool_)) or not isinstance(raw_i, (int, np.integer)):
                                raise TypeError(f"Row index must be an integer, got {type(raw_i).__name__}")
                            indices_list.append(int(raw_i))
                    prev_snap = SnapshotCls(repo, json.loads(json.dumps(working_root)))
                    prev_snap._base_page_cache = dict(cur_snap._base_page_cache)
                    chunk_patches = _plan_cow_update_patches(
                        prev_snap,
                        upd_payload,
                        indices_list=indices_list,
                        where=payload.get("where"),
                        on=on_col,
                        input_columns=payload.get("input_columns"),
                        sidecar_cache=sidecar_cache,
                    )
                    n_u_cow = sum(len(m) for m in chunk_patches.values())
                    if n_u_cow > 0:
                        _apply_cow_updates_and_append_to_root(
                            branch,
                            base_snap=prev_snap,
                            new_root=working_root,
                            chunk_patches=chunk_patches,
                            new_records=None,
                            chunk_size=None,
                            chunk_bytes=64 * 1024 * 1024,
                            user_codecs=payload.get("codecs"),
                            enc_key_id=enc_key_id,
                            dek=dek,
                            new_ca_keys=new_ca_keys,
                        )
                        any_change = True
                        summary_parts.append(f"update {n_u_cow}")

            elif op_kind == "delete":
                p_strat = payload.get("strategy") or strategy
                if p_strat not in ("auto", "dv", "rewrite"):
                    raise ValueError(f"Unknown delete strategy {p_strat!r}; expected 'auto', 'dv', or 'rewrite'")
                used_dv = False
                if p_strat in ("auto", "dv"):
                    planned_del = _plan_delete_dv_inputs(
                        cur_snap,
                        indices=payload.get("indices"),
                        where=payload.get("where"),
                        on=payload.get("on"),
                        keys=payload.get("keys"),
                        sidecar_cache=sidecar_cache,
                    )
                    if planned_del is not None:
                        cand_chunks, exp_rows, r_pred, p_cols = planned_del
                        if not cand_chunks:
                            used_dv = True
                        else:
                            n_d = _apply_delete_dv_to_root(
                                cur_snap,
                                working_root,
                                candidate_chunks=cand_chunks,
                                explicit_rows_by_chunk=exp_rows,
                                rust_pred=r_pred,
                                pred_cols=p_cols,
                                max_workers=max_workers,
                                sidecar_cache=sidecar_cache,
                                new_ca_keys=new_ca_keys,
                            )
                            if n_d is not None:
                                used_dv = True
                                if n_d > 0:
                                    any_change = True
                                    summary_parts.append(f"delete {n_d}")
                    else:
                        # Python-evaluated predicate (callable `where=` / `.str.*`): still honor zero-rewrite DV!
                        deletions_by_chunk = _plan_cow_delete_rows(
                            cur_snap,
                            indices=payload.get("indices"),
                            where=payload.get("where"),
                            on=payload.get("on"),
                            keys=payload.get("keys"),
                            input_columns=payload.get("input_columns"),
                            sidecar_cache=sidecar_cache,
                        )
                        if not deletions_by_chunk:
                            used_dv = True
                        else:
                            cand_chunks_dv = [
                                (p_idx, slot_idx, cur_snap._load_base_page(p_idx)[slot_idx])
                                for (p_idx, slot_idx) in sorted(deletions_by_chunk.keys())
                            ]
                            exp_rows_dv = {ck: sorted(s) for ck, s in deletions_by_chunk.items()}
                            n_d = _apply_delete_dv_to_root(
                                cur_snap,
                                working_root,
                                candidate_chunks=cand_chunks_dv,
                                explicit_rows_by_chunk=exp_rows_dv,
                                rust_pred=None,
                                pred_cols=set(),
                                max_workers=max_workers,
                                sidecar_cache=sidecar_cache,
                                new_ca_keys=new_ca_keys,
                            )
                            if n_d is not None:
                                used_dv = True
                                if n_d > 0:
                                    any_change = True
                                    summary_parts.append(f"delete {n_d}")

                if not used_dv:
                    prev_snap = SnapshotCls(repo, json.loads(json.dumps(working_root)))
                    prev_snap._base_page_cache = dict(cur_snap._base_page_cache)
                    deletions_by_chunk = _plan_cow_delete_rows(
                        prev_snap,
                        indices=payload.get("indices"),
                        where=payload.get("where"),
                        on=payload.get("on"),
                        keys=payload.get("keys"),
                        input_columns=payload.get("input_columns"),
                        sidecar_cache=sidecar_cache,
                    )
                    if deletions_by_chunk:
                        n_d_cow = _apply_cow_delete_to_root(
                            branch,
                            base_snap=prev_snap,
                            new_root=working_root,
                            deletions_by_chunk=deletions_by_chunk,
                            codecs=payload.get("codecs"),
                            enc_key_id=enc_key_id,
                            dek=dek,
                            sidecar_cache=sidecar_cache,
                            new_ca_keys=new_ca_keys,
                        )
                        if n_d_cow > 0:
                            any_change = True
                            summary_parts.append(f"delete {n_d_cow}")

            elif op_kind == "upsert":
                p_strat = payload.get("strategy") or strategy
                if p_strat not in ("auto", "overlay", "rewrite"):
                    raise ValueError(f"Unknown upsert strategy {p_strat!r}; expected 'auto', 'overlay', or 'rewrite'")
                up_records = payload["records"]
                if not up_records:
                    continue
                up_on = payload["on"]
                up_allow_new = bool(payload.get("allow_new_columns", False))
                up_chunk_size = payload.get("chunk_size")
                up_chunk_bytes = int(payload.get("chunk_bytes", 64 * 1024 * 1024))
                up_codecs = payload.get("codecs")

                cur_active_cols = cur_snap._active_columns_by_name()
                if not cur_active_cols and cur_snap.total_rows == 0:
                    dedup_recs = _dedupe_empty_schema_upsert_records(up_records, on=up_on)
                    if dedup_recs:
                        n_i = _append_records_to_root(
                            branch,
                            cur_snap,
                            working_root,
                            records=dedup_recs,
                            chunk_size=up_chunk_size,
                            chunk_bytes=up_chunk_bytes,
                            user_codecs=up_codecs,
                            enc_key_id=enc_key_id,
                            new_ca_keys=new_ca_keys,
                        )
                        if n_i > 0:
                            any_change = True
                            summary_parts.append(f"upsert (0u/{n_i}i)")
                else:
                    new_col_names = sorted(
                        {k for r in up_records if isinstance(r, Mapping) for k in r} - set(cur_active_cols.keys())
                    )
                    if new_col_names and not up_allow_new:
                        raise SchemaEvolutionError(
                            f"Upserted records contain unknown column(s): {new_col_names} "
                            "(pass allow_new_columns=True to widen schema)"
                        )
                    added_new_cols = False
                    if new_col_names and up_allow_new:
                        _register_new_columns_in_root(working_root, up_records, new_col_names)
                        added_new_cols = True
                        any_change = True

                    used_rust_upsert = False
                    if not added_new_cols and p_strat in ("auto", "overlay"):
                        pre_op_root = json.loads(json.dumps(working_root))
                        up_res = _apply_upsert_to_root(
                            branch,
                            cur_snap,
                            working_root,
                            records=up_records,
                            on=up_on,
                            chunk_size=up_chunk_size,
                            chunk_bytes=up_chunk_bytes,
                            user_codecs=up_codecs,
                            enc_key_id=enc_key_id,
                            max_workers=max_workers,
                            sidecar_cache=sidecar_cache,
                            new_ca_keys=new_ca_keys,
                        )
                        if up_res is not None:
                            used_rust_upsert = True
                            n_u, n_i = up_res
                            if n_u > 0 or n_i > 0:
                                any_change = True
                                summary_parts.append(f"upsert ({n_u}u/{n_i}i)")
                        else:
                            working_root.clear()
                            working_root.update(pre_op_root)

                    if not used_rust_upsert:
                        prev_snap = SnapshotCls(repo, json.loads(json.dumps(working_root)))
                        prev_snap._base_page_cache = dict(cur_snap._base_page_cache)
                        chunk_patches, new_records = _plan_cow_upsert_patches_and_inserts(
                            prev_snap,
                            up_records,
                            on=up_on,
                            sidecar_cache=sidecar_cache,
                        )
                        n_u = sum(len(m) for m in chunk_patches.values())
                        n_i = len(new_records)
                        if n_u > 0 or n_i > 0:
                            _apply_cow_updates_and_append_to_root(
                                branch,
                                base_snap=prev_snap,
                                new_root=working_root,
                                chunk_patches=chunk_patches,
                                new_records=new_records or None,
                                chunk_size=up_chunk_size,
                                chunk_bytes=up_chunk_bytes,
                                user_codecs=up_codecs,
                                enc_key_id=enc_key_id,
                                dek=dek,
                                new_ca_keys=new_ca_keys,
                            )
                            any_change = True
                            summary_parts.append(f"upsert ({n_u}u/{n_i}i)")

            elif op_kind == "append":
                app_records = payload["records"]
                app_allow_new = bool(payload.get("allow_new_columns", False))
                cur_active_cols = cur_snap._active_columns_by_name()
                if app_records and cur_active_cols and app_allow_new:
                    new_col_names = sorted(
                        {k for r in app_records if isinstance(r, Mapping) for k in r} - set(cur_active_cols.keys())
                    )
                    if new_col_names:
                        _register_new_columns_in_root(working_root, app_records, new_col_names)
                        any_change = True
                        cur_snap = SnapshotCls(repo, working_root)
                n_a = _append_records_to_root(
                    branch,
                    cur_snap,
                    working_root,
                    records=app_records,
                    chunk_size=payload.get("chunk_size"),
                    chunk_bytes=int(payload.get("chunk_bytes", 64 * 1024 * 1024)),
                    user_codecs=payload.get("codecs"),
                    enc_key_id=enc_key_id,
                    new_ca_keys=new_ca_keys,
                    ingest_state=payload.get("ingest_state"),
                )
                if n_a > 0:
                    any_change = True
                    summary_parts.append(f"append {n_a}")

            elif op_kind in ("rename", "drop", "cast", "drop_view"):
                if _apply_metadata_op_to_root(working_root, op_kind, payload, orig_name_by_uuid, cast_updates):
                    any_change = True
                summary_parts.append(op_kind)
            else:
                raise ValueError(f"Unknown transaction operation {op_kind!r}")

            # Harvest newly loaded/written base & sidecar pages into content-addressed cache.
            # Never bind an un-updated pre-op base or sidecar cache list to a rewritten page hash!
            cur_bp = working_root["base_pages"]["page_hashes"]
            for p_idx, ents in cur_snap._base_page_cache.items():
                if p_idx < len(cur_bp) and p_idx < len(pre_base_hashes):
                    cur_hx = _uuid_list_to_hex(cur_bp[p_idx])
                    if cur_hx == pre_base_hashes[p_idx]:
                        shared_base_pages_by_hash[cur_hx] = ents
            cur_layers_map = {int(layer["layer_id"]): layer for layer in working_root.get("sidecar_layers", [])}
            for (lid, p_idx), slots in sidecar_cache.items():
                layer_doc = cur_layers_map.get(lid)
                if layer_doc is not None and p_idx < len(layer_doc.get("sidecar_page_hashes") or []):
                    hx = _uuid_list_to_hex(layer_doc["sidecar_page_hashes"][p_idx])
                    if hx != _ZERO_HASH_HEX:
                        pre_hx, pre_slots = pre_sidecar_state.get((lid, p_idx), (None, None))
                        if pre_hx is None or hx == pre_hx or slots is not pre_slots:
                            shared_sidecar_pages_by_hash[(str(layer_doc["layer_name"]), hx)] = slots

        if not any_change:
            return initial_snap

        _apply_pytree_cast_updates(working_root, cast_updates, orig_active_names)

        return repo._commit_new_snapshot(
            branch_name=branch.name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=working_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=new_ca_keys,
            message=message or f"Transaction: {', '.join(summary_parts)}",
            author=author,
            metadata=metadata,
            key_id=enc_key_id,
        )
