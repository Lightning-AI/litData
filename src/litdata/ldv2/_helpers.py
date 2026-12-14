# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Shared wire helpers, schema merging, and report dataclasses for LDV2."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from litdata._rust import require_ldv2_rs
from litdata.ldv2.exceptions import SchemaEvolutionError, VerificationError
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL,
    COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST,
    SAFE_WIDENINGS,
    SNAPSHOT_ID_RE,
    TYPE_FIXED_TENSOR,
    TYPE_LIST,
    TYPE_UTF8,
    TYPE_VAR_TENSOR,
)


class _LazyLdv2Rs:
    """Defer ``require_ldv2_rs()`` until first attribute access.

    Keeps ``import litdata.ldv2`` working under ``LITDATA_USE_RUST=0`` and in pure-Python installs.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(require_ldv2_rs(), name)


rs: Any = _LazyLdv2Rs()

_SNAPSHOT_ID_RE = SNAPSHOT_ID_RE
_ZERO_HASH = [0] * 32
_ZERO_HASH_HEX = "0" * 64


def _merge_group_layouts_json(existing_json: str | None, dir_entries: list[dict[str, Any]]) -> str:
    """Merge per-chunk ``group_layouts`` maps keyed by ``str(schema_fingerprint)`` into LDSM ``group_layouts_json``."""
    try:
        merged: dict[str, Any] = json.loads(existing_json) if existing_json and existing_json != "{}" else {}
        if not isinstance(merged, dict):
            merged = {}
    except Exception:
        merged = {}
    changed = False
    for ent in dir_entries:
        gl = ent.get("group_layouts")
        fp = ent.get("schema_fingerprint")
        if gl and fp is not None:
            fp_key = str(int(fp))
            if fp_key not in merged:
                merged[fp_key] = gl
                changed = True
    if not changed:
        return existing_json or "{}"
    return json.dumps(merged, separators=(",", ":"), sort_keys=True)


def _merge_schema_descs(
    accumulated: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge inferred column schemas across chunks (ORing nullability and validating non-null type compatibility)."""
    if accumulated is None:
        return [dict(sd) for sd in incoming]
    by_name = {sd["name"]: sd for sd in accumulated}
    for sd in incoming:
        cur = by_name.get(sd["name"])
        if cur is None:
            new_sd = dict(sd)
            accumulated.append(new_sd)
            by_name[sd["name"]] = new_sd
            continue
        cur_flags_before = int(cur["flags"])
        inc_flags = int(sd["flags"])
        cur_all_null = bool(cur.get("_all_null")) or (cur_flags_before & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) != 0
        inc_all_null = bool(sd.get("_all_null")) or (inc_flags & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) != 0
        cur_empty_list = bool(cur.get("_empty_list")) or (cur_flags_before & COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST) != 0
        inc_empty_list = bool(sd.get("_empty_list")) or (inc_flags & COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST) != 0
        cur["flags"] = cur_flags_before | inc_flags
        # If an earlier chunk was all-null and a later chunk has concrete non-null values, upgrade cleanly.
        if cur_all_null and not inc_all_null:
            cur["logical_type_id"] = sd["logical_type_id"]
            cur["elem_dtype_id"] = sd["elem_dtype_id"]
            cur["list_depth"] = sd["list_depth"]
            cur["shape"] = list(sd.get("shape", []))
            cur.pop("_all_null", None)
            cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL
            if inc_empty_list:
                cur["_empty_list"] = True
                cur["flags"] = int(cur["flags"]) | COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
            else:
                cur.pop("_empty_list", None)
                cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
            continue
        if inc_all_null:
            if not cur_all_null:
                cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL
            if not cur_empty_list:
                cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
            continue
        cur_tid = int(cur["logical_type_id"])
        inc_tid = int(sd["logical_type_id"])
        cur_ed = int(cur["elem_dtype_id"])
        inc_ed = int(sd["elem_dtype_id"])
        cur_ld = int(cur.get("list_depth", 0))
        inc_ld = int(sd.get("list_depth", 0))
        cur_shape = list(cur.get("shape", []))
        inc_shape = list(sd.get("shape", []))
        # All-empty list chunks can match/upgrade against TYPE_LIST (same list_depth) or JSON-encoded TYPE_UTF8.
        if cur_empty_list and not inc_empty_list:
            if inc_tid == TYPE_LIST and cur_ld == inc_ld:
                cur["elem_dtype_id"] = inc_ed
                cur["shape"] = inc_shape
                cur.pop("_empty_list", None)
                cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                continue
            if inc_tid == TYPE_UTF8 and inc_ld == 0:
                cur["logical_type_id"] = TYPE_UTF8
                cur["elem_dtype_id"] = 0
                cur["list_depth"] = 0
                cur["shape"] = []
                cur.pop("_empty_list", None)
                cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                continue
            raise SchemaEvolutionError(
                f"Incompatible column schema across chunks for {sd['name']!r}: "
                f"(type={cur_tid}, elem={cur_ed}, list_depth={cur_ld}, shape={cur_shape}) vs "
                f"(type={inc_tid}, elem={inc_ed}, list_depth={inc_ld}, shape={inc_shape})"
            )
        if inc_empty_list and not cur_empty_list:
            if (cur_tid == TYPE_LIST and cur_ld == inc_ld) or (cur_tid == TYPE_UTF8 and cur_ld == 0):
                cur["flags"] = int(cur["flags"]) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                continue
            raise SchemaEvolutionError(
                f"Incompatible column schema across chunks for {sd['name']!r}: "
                f"(type={cur_tid}, elem={cur_ed}, list_depth={cur_ld}, shape={cur_shape}) vs "
                f"(type={inc_tid}, elem={inc_ed}, list_depth={inc_ld}, shape={inc_shape})"
            )
        if cur_empty_list and inc_empty_list:
            if cur_tid == TYPE_LIST and inc_tid == TYPE_LIST and cur_ld == inc_ld:
                continue
            raise SchemaEvolutionError(
                f"Incompatible column schema across chunks for {sd['name']!r}: "
                f"(type={cur_tid}, elem={cur_ed}, list_depth={cur_ld}, shape={cur_shape}) vs "
                f"(type={inc_tid}, elem={inc_ed}, list_depth={inc_ld}, shape={inc_shape})"
            )
        if cur_tid != inc_tid or cur_ed != inc_ed or cur_ld != inc_ld or cur_shape != inc_shape:
            # Allow safe lossless scalar widening across chunks (e.g. int32 -> int64, float32 -> float64).
            if cur_ld == 0 and inc_ld == 0 and not cur_shape and not inc_shape and cur_ed == 0 and inc_ed == 0:
                if inc_tid in SAFE_WIDENINGS.get(cur_tid, set()):
                    cur["logical_type_id"] = inc_tid
                    continue
                if cur_tid in SAFE_WIDENINGS.get(inc_tid, set()):
                    continue
            # Allow TYPE_LIST with matching depth and safely widenable element dtype.
            if cur_tid == TYPE_LIST and inc_tid == TYPE_LIST and cur_ld == inc_ld and cur_shape == inc_shape:
                if inc_ed in SAFE_WIDENINGS.get(cur_ed, set()):
                    cur["elem_dtype_id"] = inc_ed
                    continue
                if cur_ed in SAFE_WIDENINGS.get(inc_ed, set()):
                    continue
            # Allow FIXED_TENSOR/VAR_TENSOR of same rank with equal or safely widenable elem_dtype.
            if (
                cur_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR)
                and inc_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR)
                and cur_ld == inc_ld
                and len(cur_shape) == len(inc_shape)
                and len(cur_shape) > 0
                and (
                    cur_ed == inc_ed
                    or inc_ed in SAFE_WIDENINGS.get(cur_ed, set())
                    or cur_ed in SAFE_WIDENINGS.get(inc_ed, set())
                )
            ):
                if inc_ed in SAFE_WIDENINGS.get(cur_ed, set()):
                    cur["elem_dtype_id"] = inc_ed
                if cur_shape != inc_shape or cur_tid == TYPE_VAR_TENSOR or inc_tid == TYPE_VAR_TENSOR:
                    cur["logical_type_id"] = TYPE_VAR_TENSOR
                    cur["shape"] = [0] * len(cur_shape)
                continue
            raise SchemaEvolutionError(
                f"Incompatible column schema across chunks for {sd['name']!r}: "
                f"(type={cur_tid}, elem={cur_ed}, list_depth={cur_ld}, shape={cur_shape}) vs "
                f"(type={inc_tid}, elem={inc_ed}, list_depth={inc_ld}, shape={inc_shape})"
            )
    return accumulated


def _now_unix_ms() -> int:
    return int(time.time() * 1000)


def _uuid_list_to_hex(u: list[int]) -> str:
    return bytes(u).hex()


def _hex_to_uuid_list(h: str) -> list[int]:
    return list(bytes.fromhex(h))


def _make_snapshot_id(seq: int, tx_id_hex: str) -> str:
    return f"v{seq:08d}-{tx_id_hex}"


def _build_ref_json(
    ref_kind: str,
    ref_name: str,
    snapshot_id: str,
    seq: int,
    parent_snapshot_ids: list[str],
    tx_id_hex: str,
    snapshot_bytes: bytes,
    committed_at_unix_ms: int,
    message: str = "",
    author: str = "",
) -> bytes:
    # Use true Castagnoli CRC32C via Rust (`dataset-snapshot-spec.md`), matching LDSM.
    crc32c_val = int(rs.ldv2_crc32c(snapshot_bytes)) & 0xFFFFFFFF

    doc: dict[str, Any] = {
        "format_version": 1,
        "ref_kind": ref_kind,
        "ref_name": ref_name,
        "snapshot_id": snapshot_id,
        "seq": seq,
        "parent_snapshot_ids": parent_snapshot_ids,
        "tx_id": tx_id_hex,
        "snapshot_uri": f"snapshots/{snapshot_id}.ldm",
        "snapshot_crc32c": crc32c_val,
        "committed_at_unix_ms": committed_at_unix_ms,
    }
    if message:
        doc["message"] = message[:1024]
    if author:
        doc["author"] = author[:256]
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    if len(raw) > 4096:
        doc.pop("message", None)
        raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    return raw


def _validate_ref_doc(doc: dict[str, Any], expected_kind: str, expected_name: str) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise VerificationError(f"Ref {expected_name!r} is not a JSON object")
    if doc.get("ref_kind") != expected_kind or doc.get("ref_name") != expected_name:
        raise VerificationError(
            f"Ref mismatch: expected ({expected_kind!r}, {expected_name!r}), "
            f"got ({doc.get('ref_kind')!r}, {doc.get('ref_name')!r})"
        )
    sid = doc.get("snapshot_id", "")
    expected_uri = f"snapshots/{sid}.ldm"
    if not isinstance(sid, str) or not _SNAPSHOT_ID_RE.match(sid) or doc.get("snapshot_uri") != expected_uri:
        raise VerificationError(f"Unsafe snapshot_uri in ref {expected_name!r}: {doc.get('snapshot_uri')!r}")
    crc = doc.get("snapshot_crc32c")
    if not isinstance(crc, int) or isinstance(crc, bool) or crc < 0 or crc > 0xFFFFFFFF:
        raise VerificationError(f"Missing or invalid snapshot_crc32c in ref {expected_name!r}: {crc!r}")
    seq = doc.get("seq")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        raise VerificationError(f"Missing or invalid seq in ref {expected_name!r}: {seq!r}")
    parents = doc.get("parent_snapshot_ids")
    if not isinstance(parents, list) or not all(isinstance(p, str) and bool(_SNAPSHOT_ID_RE.match(p)) for p in parents):
        raise VerificationError(f"Missing or invalid parent_snapshot_ids in ref {expected_name!r}")
    return doc


@dataclass
class DiffReport:
    ref_a: str
    ref_b: str
    snapshot_a: str
    snapshot_b: str
    columns_added: list[str] = field(default_factory=list)
    columns_removed: list[str] = field(default_factory=list)
    columns_renamed: list[tuple[str, str]] = field(default_factory=list)
    columns_cast: list[tuple[str, int, int]] = field(default_factory=list)
    chunks_added: list[str] = field(default_factory=list)
    chunks_removed: list[str] = field(default_factory=list)
    sidecar_layers_added: list[str] = field(default_factory=list)
    sidecar_layers_removed: list[str] = field(default_factory=list)
    views_added: list[str] = field(default_factory=list)
    views_removed: list[str] = field(default_factory=list)
    view_row_deltas: dict[str, int] = field(default_factory=dict)


@dataclass
class VerifyReport:
    snapshot_id: str
    deep: bool
    pages_checked: int = 0
    sidecar_pages_checked: int = 0
    view_pages_checked: int = 0
    deletion_pages_checked: int = 0
    chunks_checked: int = 0
    sidecar_chunks_checked: int = 0
    ok: bool = True


def _estimate_row_bytes(rec: dict[str, Any]) -> int:
    total = 0
    for v in rec.values():
        if isinstance(v, (bytes, bytearray, str)):
            total += len(v)
        elif isinstance(v, np.ndarray):
            total += int(v.nbytes)
        elif isinstance(v, list):
            total += len(v) * 8
        else:
            total += 8
    return max(total, 16)
