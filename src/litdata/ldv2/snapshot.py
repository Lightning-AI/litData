# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Immutable ``Snapshot`` and ``Tag`` handles for LDV2 repositories."""

from __future__ import annotations

import bisect
import json
import os
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from litdata.ldv2._helpers import _ZERO_HASH_HEX, _uuid_list_to_hex, rs
from litdata.ldv2.exceptions import VerificationError
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_TOMBSTONED,
    FLAG_SPARSE_PATCH,
    PRIM_BYTE_WIDTH,
    TYPE_BINARY,
    TYPE_BOOL,
    TYPE_F16,
    TYPE_F32,
    TYPE_F64,
    TYPE_FIXED_TENSOR,
    TYPE_I8,
    TYPE_I16,
    TYPE_I32,
    TYPE_I64,
    TYPE_LIST,
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UTF8,
    TYPE_VAR_TENSOR,
    decode_default_value_bytes,
    decode_rust_column,
)

if TYPE_CHECKING:
    from litdata.ldv2.repo import DatasetRepo
    from litdata.ldv2.stream import Ldv2StreamingDataset


class Snapshot:
    """Immutable view of a single committed LDV2 `LDSM` snapshot."""

    def __init__(self, repo: DatasetRepo, root: dict[str, Any]) -> None:
        self._repo = repo
        self._root = root
        self._active_cols_cache: dict[str, dict[str, Any]] = {
            c["name"]: c for c in root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        }
        self._resolution_by_lcid_cache: dict[int, dict[str, Any]] = {
            int(r["logical_column_id"]): r for r in root["resolution"]
        }
        self._sidecar_layer_by_id_cache: dict[int, dict[str, Any]] = {
            int(layer["layer_id"]): layer for layer in root.get("sidecar_layers", [])
        }
        self._cache_lock = threading.Lock()
        self._cache_pid = os.getpid()
        self._base_page_cache: dict[int, list[dict[str, Any]]] = {}
        self._base_page_row_offsets_cache: dict[int, list[int]] = {}
        self._sidecar_page_cache: dict[tuple[str, int], list[dict[str, Any] | None]] = {}
        self._view_page_cache: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
        self._deletion_page_cache: dict[int, dict[str, set[int]]] = {}
        self._group_layouts_cache: dict[int, dict[int, tuple[int, int, int, int]]] | None = None
        self._total_bytes_cache: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache_lock"] = None
        state["_cache_pid"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()
        self._cache_pid = os.getpid()

    def _lock(self) -> threading.Lock:
        pid = os.getpid()
        if getattr(self, "_cache_pid", None) != pid or self._cache_lock is None:
            self._cache_lock = threading.Lock()
            self._cache_pid = pid
        return self._cache_lock

    @property
    def id(self) -> str:
        return str(self._root["meta"]["snapshot_id"])

    @property
    def seq(self) -> int:
        return int(self._root["meta"]["seq"])

    @property
    def parent_ids(self) -> list[str]:
        return list(self._root["meta"].get("parent_snapshot_ids", []))

    @property
    def rollback_of(self) -> str | None:
        return self._root["meta"].get("rollback_of_snapshot_id")

    @property
    def created_at_unix_ms(self) -> int:
        return int(self._root["meta"]["created_at_unix_ms"])

    @property
    def total_rows(self) -> int:
        return int(self._root["meta"]["total_rows"])

    @property
    def total_chunks(self) -> int:
        return int(self._root["meta"]["total_chunks"])

    @property
    def total_bytes(self) -> int:
        """O(1) total stored base + sidecar chunk bytes from LDSM metadata (zero page fetches)."""
        with self._lock():
            cached = self._total_bytes_cache
        if cached is not None:
            return int(cached)
        meta_base = int(self._root["meta"].get("total_base_bytes", 0))
        sidecar_sum = sum(int(layer.get("total_bytes", 0)) for layer in self._root.get("sidecar_layers", []))
        if meta_base > 0 or self.total_chunks == 0:
            total = meta_base + sidecar_sum
            with self._lock():
                self._total_bytes_cache = total
            return total
        # Fallback for snapshots whose total_base_bytes was not precomputed
        total = 0
        num_pages = len(self._root["base_pages"]["page_hashes"])
        for p_idx in range(num_pages):
            for ent in self._load_base_page(p_idx):
                total += int(ent.get("chunk_bytes", 0))
        for layer in self._root.get("sidecar_layers", []):
            for p_idx in range(num_pages):
                for slot in self._load_sidecar_page(layer, p_idx):
                    if slot is not None:
                        total += int(slot.get("chunk_bytes", 0))
        with self._lock():
            self._total_bytes_cache = total
        return total

    @property
    def message(self) -> str:
        cm = self._root.get("commit_meta")
        return str(cm["message"]) if cm else ""

    @property
    def author(self) -> str:
        cm = self._root.get("commit_meta")
        return str(cm["author"]) if cm else ""

    @property
    def metadata(self) -> dict[str, str]:
        cm = self._root.get("commit_meta")
        return dict(cm.get("metadata", [])) if cm else {}

    @property
    def columns(self) -> list[str]:
        return [
            c["name"] for c in self._root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        ]

    @property
    def views(self) -> list[str]:
        return [v["view_name"] for v in self._root.get("selection_views", [])]

    @property
    def sidecar_layers(self) -> list[str]:
        return [layer["layer_name"] for layer in self._root.get("sidecar_layers", [])]

    def _active_columns_by_name(self) -> dict[str, dict[str, Any]]:
        return self._active_cols_cache

    def _resolution_by_logical_id(self) -> dict[int, dict[str, Any]]:
        return self._resolution_by_lcid_cache

    def _sidecar_layer_by_id(self) -> dict[int, dict[str, Any]]:
        return self._sidecar_layer_by_id_cache

    def _view_entry(self, view_name: str) -> dict[str, Any]:
        for v in self._root.get("selection_views", []):
            if v["view_name"] == view_name:
                return v
        raise KeyError(f"Selection view {view_name!r} not found in snapshot {self.id!r}")

    def _load_base_page(self, page_idx: int) -> list[dict[str, Any]]:
        with self._lock():
            cached = self._base_page_cache.get(page_idx)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(self._root["base_pages"]["page_hashes"][page_idx])
        raw = self._repo._get_immutable(f"pages/{h_hex}.ldm", f"page:{h_hex}")
        actual = rs.ldv2_blake3_256_hex(raw)
        if actual != h_hex:
            raise VerificationError(f"BLAKE3-256 mismatch for pages/{h_hex}.ldm (got {actual})")
        kind, entries_json = rs.ldv2_decode_dir_page(raw)
        if kind != "base":
            raise VerificationError(f"Expected base LDPG at pages/{h_hex}.ldm")
        entries: list[dict[str, Any]] = json.loads(entries_json)
        with self._lock():
            existing = self._base_page_cache.get(page_idx)
            if existing is not None:
                return existing
            self._base_page_cache[page_idx] = entries
        return entries

    def _base_page_chunk_offsets(self, page_idx: int) -> tuple[list[dict[str, Any]], list[int]]:
        entries = self._load_base_page(page_idx)
        with self._lock():
            offsets = self._base_page_row_offsets_cache.get(page_idx)
        if offsets is not None:
            return entries, offsets
        offsets = [0]
        acc = 0
        for ent in entries:
            acc += int(ent["num_rows"])
            offsets.append(acc)
        with self._lock():
            existing = self._base_page_row_offsets_cache.get(page_idx)
            if existing is not None:
                return entries, existing
            self._base_page_row_offsets_cache[page_idx] = offsets
        return entries, offsets

    def iter_base_entries(self) -> Iterator[tuple[int, int, dict[str, Any]]]:
        """Yield ``(page_idx, slot_idx, entry)`` across every base directory page in snapshot order."""
        num_pages = len(self._root["base_pages"]["page_hashes"])
        for page_idx in range(num_pages):
            for slot_idx, entry in enumerate(self._load_base_page(page_idx)):
                yield page_idx, slot_idx, entry

    def _load_sidecar_page(self, layer: dict[str, Any], page_idx: int) -> list[dict[str, Any] | None]:
        cache_key = (str(layer["layer_name"]), page_idx)
        with self._lock():
            cached = self._sidecar_page_cache.get(cache_key)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(layer["sidecar_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            with self._lock():
                self._sidecar_page_cache.setdefault(cache_key, [])
                return self._sidecar_page_cache[cache_key]
        raw = self._repo._get_immutable(
            f"sidecar_pages/{layer['layer_name']}/{h_hex}.ldm",
            f"spage:{layer['layer_name']}:{h_hex}",
        )
        actual = rs.ldv2_blake3_256_hex(raw)
        if actual != h_hex:
            raise VerificationError(
                f"BLAKE3-256 mismatch for sidecar_pages/{layer['layer_name']}/{h_hex}.ldm (got {actual})"
            )
        kind, slots_json = rs.ldv2_decode_dir_page(raw)
        if kind != "sidecar":
            raise VerificationError(f"Expected sidecar LDPG at sidecar_pages/{layer['layer_name']}/{h_hex}.ldm")
        slots: list[dict[str, Any] | None] = json.loads(slots_json)
        with self._lock():
            existing = self._sidecar_page_cache.get(cache_key)
            if existing is not None:
                return existing
            self._sidecar_page_cache[cache_key] = slots
        return slots

    def _load_view_page(
        self, view: dict[str, Any], page_idx: int, base_rows: dict[str, int]
    ) -> dict[str, dict[str, Any]]:
        cache_key = (str(view["view_name"]), page_idx)
        with self._lock():
            cached = self._view_page_cache.get(cache_key)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(view["view_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            with self._lock():
                self._view_page_cache.setdefault(cache_key, {})
                return self._view_page_cache[cache_key]
        raw = self._repo._get_immutable(
            f"selections/{view['view_name']}/{h_hex}.lds",
            f"vpage:{view['view_name']}:{h_hex}",
        )
        actual = rs.ldv2_blake3_256_hex(raw)
        if actual != h_hex:
            raise VerificationError(
                f"BLAKE3-256 mismatch for selections/{view['view_name']}/{h_hex}.lds (got {actual})"
            )
        chunks = json.loads(rs.ldv2_decode_ldsv_page(raw, base_rows))
        by_uuid: dict[str, dict[str, Any]] = {c["chunk_uuid_hex"]: c for c in chunks}
        with self._lock():
            existing = self._view_page_cache.get(cache_key)
            if existing is not None:
                return existing
            self._view_page_cache[cache_key] = by_uuid
        return by_uuid

    def _has_active_deletions(self) -> bool:
        dv = self._root.get("deletion_vector")
        return dv is not None and int(dv.get("total_deleted_rows", 0)) > 0

    def _load_deletion_page(self, page_idx: int, base_rows: dict[str, int]) -> dict[str, set[int]]:
        """Loads and decodes the ``LDSV`` deletion vector page as ``{chunk_uuid_hex: set(deleted_rows)}``."""
        dv = self._root.get("deletion_vector")
        if dv is None:
            return {}
        hashes = dv.get("del_page_hashes") or []
        if page_idx >= len(hashes):
            return {}
        with self._lock():
            cached = self._deletion_page_cache.get(page_idx)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(hashes[page_idx])
        if h_hex == _ZERO_HASH_HEX:
            with self._lock():
                self._deletion_page_cache.setdefault(page_idx, {})
                return self._deletion_page_cache[page_idx]
        raw = self._repo._get_immutable(
            f"deletions/{h_hex}.ldsv",
            f"dpage:{h_hex}",
        )
        actual = rs.ldv2_blake3_256_hex(raw)
        if actual != h_hex:
            raise VerificationError(f"BLAKE3-256 mismatch for deletions/{h_hex}.ldsv (got {actual})")
        chunks = json.loads(rs.ldv2_decode_ldsv_page(raw, base_rows))
        by_uuid: dict[str, set[int]] = {c["chunk_uuid_hex"]: {int(r) for r in c["rows"]} for c in chunks}
        with self._lock():
            existing = self._deletion_page_cache.get(page_idx)
            if existing is not None:
                return existing
            self._deletion_page_cache[page_idx] = by_uuid
        return by_uuid

    def _prefetch_base_pages(self, page_indices: Iterable[int], *, concurrency: int = 32) -> None:
        """Concurrently fetch & decode uncached base ``LDPG`` pages on remote stores in one batch."""
        store = self._repo._get_store()
        if store.is_local() or not hasattr(store, "get_many"):
            return
        hashes = self._root["base_pages"]["page_hashes"]
        missing: list[tuple[int, str, str]] = []
        with self._lock():
            for p_idx in page_indices:
                if p_idx in self._base_page_cache:
                    continue
                h_hex = _uuid_list_to_hex(hashes[p_idx])
                missing.append((p_idx, h_hex, f"pages/{h_hex}.ldm"))
        if len(missing) <= 1:
            return
        fetched = store.get_many([rel for _, _, rel in missing], concurrency=concurrency)
        decoded: list[tuple[int, list[dict[str, Any]]]] = []
        for (p_idx, h_hex, rel), raw in zip(missing, fetched):
            raw_b = bytes(raw)
            actual = rs.ldv2_blake3_256_hex(raw_b)
            if actual != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
            kind, entries_json = rs.ldv2_decode_dir_page(raw_b)
            if kind != "base":
                raise VerificationError(f"Expected base LDPG at {rel}")
            decoded.append((p_idx, json.loads(entries_json)))
        with self._lock():
            for p_idx, entries in decoded:
                self._base_page_cache.setdefault(p_idx, entries)

    def _prefetch_view_pages(
        self,
        view: dict[str, Any],
        page_indices: Iterable[int],
        base_rows_by_page: dict[int, dict[str, int]],
        *,
        concurrency: int = 32,
    ) -> None:
        """Concurrently fetch & decode uncached ``LDSV`` selection view pages on remote stores."""
        store = self._repo._get_store()
        if store.is_local() or not hasattr(store, "get_many"):
            return
        vname = str(view["view_name"])
        vhashes = view["view_page_hashes"]
        missing: list[tuple[int, str, str]] = []
        with self._lock():
            for p_idx in page_indices:
                cache_key = (vname, p_idx)
                if cache_key in self._view_page_cache:
                    continue
                h_hex = _uuid_list_to_hex(vhashes[p_idx])
                if h_hex == _ZERO_HASH_HEX:
                    self._view_page_cache[cache_key] = {}
                    continue
                missing.append((p_idx, h_hex, f"selections/{vname}/{h_hex}.lds"))
        if len(missing) <= 1:
            return
        fetched = store.get_many([rel for _, _, rel in missing], concurrency=concurrency)
        decoded: list[tuple[tuple[str, int], dict[str, dict[str, Any]]]] = []
        for (p_idx, h_hex, rel), raw in zip(missing, fetched):
            raw_b = bytes(raw)
            actual = rs.ldv2_blake3_256_hex(raw_b)
            if actual != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
            chunks = json.loads(rs.ldv2_decode_ldsv_page(raw_b, base_rows_by_page[p_idx]))
            decoded.append(((vname, p_idx), {c["chunk_uuid_hex"]: c for c in chunks}))
        with self._lock():
            for cache_key, by_uuid in decoded:
                self._view_page_cache.setdefault(cache_key, by_uuid)

    def _open_chunk_reader(
        self,
        rel_path: str,
        cache_key: str,
        *,
        expected_uuid_hex: str | None = None,
        expected_footer_auth_hex: str | None = None,
    ) -> Any:
        store = self._repo._get_store()
        if store.is_local():
            local_root = self._repo._local_root()
            reader = rs.ChunkReaderV2.open_file(
                os.path.join(local_root, rel_path),
                self._repo._dek_map,
                self._repo._require_encryption,
            )
        else:
            raw = self._repo._get_immutable(rel_path, cache_key)
            reader = rs.ChunkReaderV2.from_bytes(raw, self._repo._dek_map, self._repo._require_encryption)
        if expected_uuid_hex and expected_footer_auth_hex:
            reader.verify_manifest_identity(expected_uuid_hex, expected_footer_auth_hex)
        return reader

    def _group_layouts_for_fp(self, schema_fp: int) -> dict[int, tuple[int, int, int, int]]:
        """Returns `{file_local_column_id: (group_id, group_field_off, phys_dtype, byte_width)}` for `schema_fp`."""
        with self._lock():
            cache = self._group_layouts_cache
        if cache is None:
            raw_json = self._root.get("schema", {}).get("group_layouts_json") or "{}"
            try:
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    parsed = {}
            except Exception:
                parsed = {}
            built: dict[int, dict[int, tuple[int, int, int, int]]] = {}
            for fp_key, gmap in parsed.items():
                if not isinstance(gmap, dict):
                    continue
                member_map: dict[int, tuple[int, int, int, int]] = {}
                for gid_str, members in gmap.items():
                    gid = int(gid_str)
                    for entry in members:
                        if len(entry) >= 4:
                            col_id, field_off, phys_dt, byte_w = entry[0], entry[1], entry[2], entry[3]
                            member_map[int(col_id)] = (gid, int(field_off), int(phys_dt), int(byte_w))
                built[int(fp_key)] = member_map
            with self._lock():
                if self._group_layouts_cache is None:
                    self._group_layouts_cache = built
                cache = self._group_layouts_cache
        return cache.get(int(schema_fp), {})

    def _read_remote_entry_columns(
        self,
        store: Any,
        rel_path: str,
        cache_key: str,
        entry: dict[str, Any],
        col_specs: list[tuple[str, dict[str, Any], int]],
        local_row_indices: list[int] | None,
        *,
        is_sidecar: bool,
    ) -> list[Any]:
        """Reads columns from a remote chunk via TRUE zero-Footer 1-RTT/2-RTT when spans are present, else fallback."""
        spans = entry.get("spans") or []
        uuid_hex = entry["sidecar_uuid_hex"] if is_sidecar else entry["chunk_uuid_hex"]
        if spans and hasattr(store, "read_chunk_columns_zero_footer"):
            schema_fp = int(entry.get("schema_fingerprint", 0))
            member_map = self._group_layouts_for_fp(schema_fp)
            span_by_key = {(int(sp["kind"]), int(sp["id"])): sp for sp in spans}
            nrows_chunk = int(entry.get("num_rows", 0))
            can_zero_footer = True
            col_specs_payload: list[dict[str, Any]] = []
            for logical_name, c_meta, flid in col_specs:
                ltid = int(c_meta["logical_type_id"])
                edid = int(c_meta.get("elem_dtype_id", 0))
                shape = [int(d) for d in c_meta.get("shape", [])]
                mem = member_map.get(flid)
                if mem is not None:
                    gid, field_off, phys_dt, byte_w = mem
                    gsp = span_by_key.get((1, gid))
                    if gsp is None:
                        can_zero_footer = False
                        break
                    # Grouped chunks cannot safely zero-footer decode promoted FIXED_TENSOR -> VAR_TENSOR,
                    # zero-dim shapes, or empty (_all_null) spans.
                    if ltid == TYPE_VAR_TENSOR:
                        can_zero_footer = False
                        break
                    if ltid == TYPE_FIXED_TENSOR and (not shape or any(d <= 0 for d in shape)):
                        can_zero_footer = False
                        break
                    if nrows_chunk > 0 and int(gsp.get("uncompressed_bytes", 0)) == 0:
                        can_zero_footer = False
                        break
                    # Use the physical dtype from group_layouts so cast_columns widening still decodes cleanly!
                    phys_ltid = ltid if ltid == TYPE_FIXED_TENSOR else phys_dt
                    phys_edid = phys_dt if ltid == TYPE_FIXED_TENSOR else edid
                    col_specs_payload.append(
                        {
                            "file_local_column_id": flid,
                            "name": logical_name,
                            "logical_type_id": phys_ltid,
                            "elem_dtype_id": phys_edid,
                            "list_depth": int(c_meta.get("list_depth", 0)),
                            "shape": shape,
                            "group_id": gid,
                            "group_field_off": field_off,
                            "byte_width": byte_w,
                        }
                    )
                else:
                    csp = span_by_key.get((0, flid))
                    if csp is None:
                        can_zero_footer = False
                        break
                    unc = int(csp.get("uncompressed_bytes", 0))
                    # Fall back on _all_null chunks (written physically as empty varlen with unc == 0).
                    if nrows_chunk > 0 and unc == 0:
                        can_zero_footer = False
                        break
                    # Check recorded physical dtype against logical dtype (covers cast scalar, FIXED_TENSOR,
                    # VAR_TENSOR, and LIST columns).
                    phys_ed = int(csp.get("physical_elem_dtype_id", 0))
                    if ltid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR, TYPE_LIST):
                        if phys_ed != 0 and edid != 0 and phys_ed != edid:
                            can_zero_footer = False
                            break
                    elif ltid in PRIM_BYTE_WIDTH and phys_ed != 0 and phys_ed != ltid:
                        can_zero_footer = False
                        break
                    # Detect promoted FIXED_TENSOR -> VAR_TENSOR (older chunks lack var-tensor
                    # offsets / have fixed row_stride).
                    row_stride = int(csp.get("row_stride", 0))
                    offsets_len = int(csp.get("offsets_len", 0))
                    if ltid == TYPE_VAR_TENSOR and (offsets_len == 0 or row_stride > 0):
                        can_zero_footer = False
                        break
                    if row_stride > 0 and shape and (0 in shape or all(d == 0 for d in shape)):
                        can_zero_footer = False
                        break
                    # Detect cast-widened or malformed non-grouped fixed/tensor column via byte-width check.
                    if nrows_chunk > 0:
                        if ltid in PRIM_BYTE_WIDTH:
                            expected_unc = (
                                (nrows_chunk + 7) // 8 if ltid == TYPE_BOOL else PRIM_BYTE_WIDTH[ltid] * nrows_chunk
                            )
                            if unc != expected_unc:
                                can_zero_footer = False
                                break
                        if ltid == TYPE_FIXED_TENSOR:
                            if not shape or any(d <= 0 for d in shape) or offsets_len > 0:
                                can_zero_footer = False
                                break
                            if edid in PRIM_BYTE_WIDTH:
                                prod = 1
                                for d in shape:
                                    prod *= d
                                if unc != PRIM_BYTE_WIDTH[edid] * prod * nrows_chunk:
                                    can_zero_footer = False
                                    break
                    col_specs_payload.append(
                        {
                            "file_local_column_id": flid,
                            "name": logical_name,
                            "logical_type_id": ltid,
                            "elem_dtype_id": edid,
                            "list_depth": int(c_meta.get("list_depth", 0)),
                            "shape": shape,
                            "group_id": None,
                            "group_field_off": 0,
                            "byte_width": 0,
                        }
                    )
            if can_zero_footer:
                chunk_meta_payload = {
                    "chunk_uuid_hex": uuid_hex,
                    "footer_auth_or_blake3_hex": entry.get("footer_auth_or_blake3_hex") or "",
                    "schema_fingerprint": schema_fp,
                    "chunk_bytes": int(entry.get("chunk_bytes", 0)),
                    "footer_off": int(entry.get("footer_off", 0)),
                    "footer_len": int(entry.get("footer_len", 0)),
                    "footer_crc32c": int(entry.get("footer_crc32c", 0)),
                    "num_rows": int(entry.get("num_rows", 0)),
                    "key_id": int(entry.get("key_id", 0)),
                    "format_major": int(entry.get("format_major", 1)),
                    "file_flags": int(entry.get("file_flags", 0)),
                    "is_sidecar": is_sidecar,
                }
                raw_cols, _, _ = store.read_chunk_columns_zero_footer(
                    rel_path,
                    cache_key,
                    json.dumps(chunk_meta_payload),
                    json.dumps(spans),
                    json.dumps(col_specs_payload),
                    row_indices=local_row_indices,
                    dek_map=self._repo._dek_map,
                    require_encryption=self._repo._require_encryption,
                    fast_py=True,
                )
                return list(raw_cols)

        raw_cols, _, _ = store.read_chunk_columns_remote(
            rel_path,
            cache_key,
            int(entry.get("chunk_bytes", 0)),
            [flid for _, _, flid in col_specs],
            [logical_name for logical_name, _, _ in col_specs],
            row_indices=local_row_indices,
            dek_map=self._repo._dek_map,
            require_encryption=self._repo._require_encryption,
            dir_spans_json=json.dumps(spans) if spans else None,
            footer_off=int(entry.get("footer_off", 0)),
            footer_len=int(entry.get("footer_len", 0)),
        )
        return list(raw_cols)

    def _read_chunk_columns(
        self,
        page_idx: int,
        chunk_slot: int,
        base_entry: dict[str, Any],
        col_names: list[str],
        local_row_indices: list[int] | None = None,
        sidecar_page_cache: dict[tuple[int, int], list[dict[str, Any] | None]] | None = None,
    ) -> dict[str, Any]:
        """Reads requested `col_names` (and optional `local_row_indices`) across base + sidecar layers."""
        active = self._active_columns_by_name()
        res_map = self._resolution_by_logical_id()
        layers_by_id = self._sidecar_layer_by_id()
        sidecar_page_cache = sidecar_page_cache if sidecar_page_cache is not None else {}

        base_cols_to_read: list[tuple[str, dict[str, Any], int]] = []
        sidecar_cols_by_layer: dict[int, list[tuple[str, dict[str, Any], int, dict[str, Any]]]] = {}

        for name in col_names:
            if name not in active:
                raise KeyError(f"Column {name!r} not found in snapshot {self.id!r}")
            c_meta = active[name]
            lcid = int(c_meta["logical_column_id"])
            res = res_map[lcid]
            layer_id = int(res["layer_id"])
            flid = int(res["file_local_column_id"])
            if layer_id == 0:
                base_cols_to_read.append((name, c_meta, flid))
            else:
                sidecar_cols_by_layer.setdefault(layer_id, []).append((name, c_meta, flid, res))

        out: dict[str, Any] = {}
        cu = base_entry["chunk_uuid_hex"]
        n_expected = int(base_entry["num_rows"]) if local_row_indices is None else len(local_row_indices)

        # Resolve sidecar slots up front so COL_RES_FLAG_FALLBACK_TO_BASE (layer 0) coalesces into the base read!
        resolved_sidecar_reads: list[tuple[dict[str, Any], list[tuple[str, dict[str, Any], int]]]] = []
        resolved_sparse_reads: list[tuple[dict[str, Any], list[tuple[str, dict[str, Any], int, dict[str, Any]]]]] = []
        fallback_sidecar_layers: dict[int, list[tuple[str, dict[str, Any], int]]] = {}

        def _fill_missing_col(logical_name: str, c_meta: dict[str, Any]) -> None:
            if (int(c_meta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                out[logical_name] = decode_default_value_bytes(c_meta, n_expected)
            else:
                out[logical_name] = [None] * n_expected

        for layer_id, col_specs_with_res in sidecar_cols_by_layer.items():
            layer = layers_by_id[layer_id]
            cache_k = (layer_id, page_idx)
            if cache_k not in sidecar_page_cache:
                sidecar_page_cache[cache_k] = self._load_sidecar_page(layer, page_idx)
            slots = sidecar_page_cache[cache_k]
            slot = slots[chunk_slot] if chunk_slot < len(slots) else None
            if slot is None:
                for logical_name, c_meta, _flid, res in col_specs_with_res:
                    if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0:
                        fb_layer = int(res.get("fallback_layer_id", 0))
                        fb_flid = int(res.get("fallback_file_local_column_id", 0))
                        if fb_layer == 0:
                            base_cols_to_read.append((logical_name, c_meta, fb_flid))
                        elif fb_layer in layers_by_id:
                            fallback_sidecar_layers.setdefault(fb_layer, []).append((logical_name, c_meta, fb_flid))
                        else:
                            _fill_missing_col(logical_name, c_meta)
                    else:
                        _fill_missing_col(logical_name, c_meta)
                continue
            if slot["base_chunk_uuid_hex"] != cu or int(slot["num_rows"]) != int(base_entry["num_rows"]):
                raise VerificationError(f"Sidecar {slot['sidecar_uuid_hex']} binding mismatch against base chunk {cu}")
            if (int(slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                resolved_sparse_reads.append((slot, col_specs_with_res))
            else:
                resolved_sidecar_reads.append(
                    (slot, [(logical_name, c_meta, flid) for logical_name, c_meta, flid, _ in col_specs_with_res])
                )

        for fb_layer_id, fb_specs in fallback_sidecar_layers.items():
            fb_layer = layers_by_id[fb_layer_id]
            cache_k = (fb_layer_id, page_idx)
            if cache_k not in sidecar_page_cache:
                sidecar_page_cache[cache_k] = self._load_sidecar_page(fb_layer, page_idx)
            slots = sidecar_page_cache[cache_k]
            slot = slots[chunk_slot] if chunk_slot < len(slots) else None
            if slot is None:
                for logical_name, c_meta, _ in fb_specs:
                    _fill_missing_col(logical_name, c_meta)
                continue
            if slot["base_chunk_uuid_hex"] != cu or int(slot["num_rows"]) != int(base_entry["num_rows"]):
                raise VerificationError(f"Sidecar {slot['sidecar_uuid_hex']} binding mismatch against base chunk {cu}")
            resolved_sidecar_reads.append((slot, fb_specs))

        # 1. Read base chunk columns (local mmap or zero-footer 1-RTT/2-RTT remote projection)
        store = self._repo._get_store()
        if base_cols_to_read:
            base_rel = f"chunks/{cu[:2]}/{cu}.ld2"
            if store.is_local():
                reader = self._open_chunk_reader(
                    base_rel,
                    f"chunk:{cu}",
                    expected_uuid_hex=cu,
                    expected_footer_auth_hex=base_entry.get("footer_auth_or_blake3_hex") or None,
                )
                id_to_name = reader.column_id_to_name()
                phys_names = [id_to_name.get(flid, logical_name) for logical_name, _, flid in base_cols_to_read]
                raw_cols = (
                    reader.read_columns(phys_names, fast_py=True)
                    if local_row_indices is None
                    else reader.take_columns_rows(phys_names, local_row_indices, fast_py=True)
                )
            else:
                raw_cols = self._read_remote_entry_columns(
                    store,
                    base_rel,
                    f"chunk:{cu}",
                    base_entry,
                    base_cols_to_read,
                    local_row_indices,
                    is_sidecar=False,
                )
            for (logical_name, c_meta, _), raw_col in zip(base_cols_to_read, raw_cols):
                target_tid = int(c_meta["logical_type_id"])
                target_ed = int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
                out[logical_name] = decode_rust_column(raw_col, target_tid, target_ed)

        # 2. Read resolved sidecar chunks
        for slot, col_specs in resolved_sidecar_reads:
            su = slot["sidecar_uuid_hex"]
            sidecar_rel = f"sidecars/{su[:2]}/{su}.col.ld2"
            if store.is_local():
                s_reader = self._open_chunk_reader(
                    sidecar_rel,
                    f"sidecar:{su}",
                    expected_uuid_hex=su,
                    expected_footer_auth_hex=slot.get("footer_auth_or_blake3_hex") or None,
                )
                s_id_to_name = s_reader.column_id_to_name()
                s_phys_names = [s_id_to_name.get(flid, logical_name) for logical_name, _, flid in col_specs]
                s_raw_cols = (
                    s_reader.read_columns(s_phys_names, fast_py=True)
                    if local_row_indices is None
                    else s_reader.take_columns_rows(s_phys_names, local_row_indices, fast_py=True)
                )
            else:
                s_raw_cols = self._read_remote_entry_columns(
                    store,
                    sidecar_rel,
                    f"sidecar:{su}",
                    slot,
                    col_specs,
                    local_row_indices,
                    is_sidecar=True,
                )
            for (logical_name, c_meta, _), raw_col in zip(col_specs, s_raw_cols):
                target_tid = int(c_meta["logical_type_id"])
                target_ed = int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
                out[logical_name] = decode_rust_column(raw_col, target_tid, target_ed)

        # 2b. Read sparse row-patch overlay sidecar chunks (FLAG_SPARSE_PATCH)
        if resolved_sparse_reads:
            base_reader_cached: Any = None
            fb_sidecar_readers: dict[int, Any] = {}
            base_rel = f"chunks/{cu[:2]}/{cu}.ld2"
            for slot, col_specs_with_res in resolved_sparse_reads:
                su = slot["sidecar_uuid_hex"]
                sidecar_rel = f"sidecars/{su[:2]}/{su}.col.ld2"
                s_reader = self._open_chunk_reader(
                    sidecar_rel,
                    f"sidecar:{su}",
                    expected_uuid_hex=su,
                    expected_footer_auth_hex=slot.get("footer_auth_or_blake3_hex") or None,
                )
                sparse_rows_set: set[int] | None = None
                sparse_rank_map: dict[int, int] | None = None
                if not store.is_local() and s_reader.is_sparse_patch():
                    s_idxs = s_reader.sparse_row_indices() or []
                    sparse_rows_set = set(s_idxs)
                    sparse_rank_map = {int(r): pos for pos, r in enumerate(s_idxs)}

                for logical_name, c_meta, flid, res in col_specs_with_res:
                    fb_layer = int(res.get("fallback_layer_id", 0))
                    fb_flid = int(res.get("fallback_file_local_column_id", 0))
                    target_tid = int(c_meta["logical_type_id"])
                    target_ed = (
                        int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
                    )
                    # Remote zero-amplification fast path: inspect sparse_row_map FIRST!
                    # - If all requested rows are patched -> 0 base HTTP requests!
                    # - Otherwise range-fetch ONLY the single fallback column via `_read_remote_entry_columns`
                    #   instead of downloading the entire 64 MB base chunk!
                    if not store.is_local() and sparse_rows_set is not None and sparse_rank_map is not None:
                        req_rows = (
                            list(range(int(base_entry["num_rows"])))
                            if local_row_indices is None
                            else [int(r) for r in local_row_indices]
                        )
                        if not req_rows:
                            col_file_name = s_reader.column_id_to_name().get(flid, logical_name)
                            out[logical_name] = decode_rust_column(
                                s_reader.take_column_rows(col_file_name, [], fast_py=True),
                                target_tid,
                                target_ed,
                            )
                            continue
                        patch_pos_req: list[int] = []
                        base_row_req: list[int] = []
                        from_patch: list[bool] = []
                        for r in req_rows:
                            ppos = sparse_rank_map.get(r)
                            if ppos is not None:
                                patch_pos_req.append(ppos)
                                from_patch.append(True)
                            else:
                                base_row_req.append(r)
                                from_patch.append(False)
                        s_cname = s_reader.column_id_to_name().get(flid, logical_name)
                        if not base_row_req:
                            raw_col = s_reader.take_column_rows(s_cname, patch_pos_req, fast_py=True)
                            out[logical_name] = decode_rust_column(raw_col, target_tid, target_ed)
                            continue
                        # Fetch only the unpatched rows from the fallback column via remote range projection!
                        fb_entry: dict[str, Any] | None = None
                        fb_rel = base_rel
                        fb_ckey = f"chunk:{cu}"
                        fb_is_sc = False
                        if fb_layer == 0:
                            fb_entry = base_entry
                        elif fb_layer in layers_by_id:
                            fbl = layers_by_id[fb_layer]
                            fb_ck = (fb_layer, page_idx)
                            if fb_ck not in sidecar_page_cache:
                                sidecar_page_cache[fb_ck] = self._load_sidecar_page(fbl, page_idx)
                            fb_slots = sidecar_page_cache[fb_ck]
                            fb_slot = fb_slots[chunk_slot] if chunk_slot < len(fb_slots) else None
                            if fb_slot is not None:
                                fsu = fb_slot["sidecar_uuid_hex"]
                                fb_entry = fb_slot
                                fb_rel = f"sidecars/{fsu[:2]}/{fsu}.col.ld2"
                                fb_ckey = f"sidecar:{fsu}"
                                fb_is_sc = True
                        if fb_entry is None:
                            _fill_missing_col(logical_name, c_meta)
                            continue
                        need_row_subset = local_row_indices is not None or len(base_row_req) < int(
                            base_entry["num_rows"]
                        )
                        fb_raw_cols = self._read_remote_entry_columns(
                            store,
                            fb_rel,
                            fb_ckey,
                            fb_entry,
                            [(logical_name, c_meta, fb_flid)],
                            base_row_req if need_row_subset else None,
                            is_sidecar=fb_is_sc,
                        )
                        fb_dec = decode_rust_column(fb_raw_cols[0], target_tid, target_ed)
                        if not patch_pos_req:
                            out[logical_name] = fb_dec
                            continue
                        p_raw = s_reader.take_column_rows(s_cname, patch_pos_req, fast_py=True)
                        p_dec = decode_rust_column(p_raw, target_tid, target_ed)
                        if (
                            isinstance(fb_dec, np.ndarray)
                            and isinstance(p_dec, np.ndarray)
                            and fb_dec.dtype == p_dec.dtype
                            and fb_dec.shape[1:] == p_dec.shape[1:]
                        ):
                            merged_arr = np.empty((len(req_rows), *fb_dec.shape[1:]), dtype=fb_dec.dtype)
                            mask_p = np.asarray(from_patch, dtype=np.bool_)
                            merged_arr[mask_p] = p_dec
                            merged_arr[~mask_p] = fb_dec
                            out[logical_name] = merged_arr
                        else:
                            bi = pi = 0
                            merged_list: list[Any] = []
                            for is_p in from_patch:
                                if is_p:
                                    merged_list.append(p_dec[pi])
                                    pi += 1
                                else:
                                    merged_list.append(fb_dec[bi])
                                    bi += 1
                            out[logical_name] = merged_list
                        continue

                    if fb_layer == 0:
                        if base_reader_cached is None:
                            base_reader_cached = self._open_chunk_reader(
                                base_rel,
                                f"chunk:{cu}",
                                expected_uuid_hex=cu,
                                expected_footer_auth_hex=base_entry.get("footer_auth_or_blake3_hex") or None,
                            )
                        fb_reader = base_reader_cached
                    elif fb_layer in layers_by_id:
                        fb_reader = fb_sidecar_readers.get(fb_layer)
                        if fb_reader is None:
                            fbl = layers_by_id[fb_layer]
                            fb_ck = (fb_layer, page_idx)
                            if fb_ck not in sidecar_page_cache:
                                sidecar_page_cache[fb_ck] = self._load_sidecar_page(fbl, page_idx)
                            fb_slots = sidecar_page_cache[fb_ck]
                            fb_slot = fb_slots[chunk_slot] if chunk_slot < len(fb_slots) else None
                            if fb_slot is None:
                                _fill_missing_col(logical_name, c_meta)
                                continue
                            fsu = fb_slot["sidecar_uuid_hex"]
                            fb_reader = self._open_chunk_reader(
                                f"sidecars/{fsu[:2]}/{fsu}.col.ld2",
                                f"sidecar:{fsu}",
                                expected_uuid_hex=fsu,
                                expected_footer_auth_hex=fb_slot.get("footer_auth_or_blake3_hex") or None,
                            )
                            fb_sidecar_readers[fb_layer] = fb_reader
                    else:
                        _fill_missing_col(logical_name, c_meta)
                        continue
                    raw_col = rs.ldv2_read_column_with_sparse_overlay(
                        fb_reader,
                        fb_flid,
                        s_reader,
                        flid,
                        local_row_indices,
                        fast_py=True,
                    )
                    out[logical_name] = decode_rust_column(raw_col, target_tid, target_ed)

        return out

    def take(
        self,
        indices: list[int] | Iterable[int],
        *,
        columns: list[str] | None = None,
        view: str | None = None,
    ) -> dict[str, list[Any]]:
        """Spot-fetches exact global row indices (returning a columnar dict in requested index order)."""
        idx_list = [int(i) for i in indices]
        col_names = list(columns) if columns is not None else self.columns
        if not idx_list:
            return {c: [] for c in col_names}

        if view is not None:
            # Map view-relative indices to (page_idx, chunk_slot, local_row_idx)
            v_entry = self._view_entry(view)
            total_v = int(v_entry["total_selected_rows"])
            for g in idx_list:
                if g < 0 or g >= total_v:
                    raise IndexError(f"View row index {g} out of range [0, {total_v})")
            num_pages = len(self._root["base_pages"]["page_hashes"])
            v_prefix = [int(x) for x in v_entry.get("view_page_row_prefix") or []]
            pos_to_loc: dict[int, tuple[int, int, dict[str, Any], int]] = {}
            if len(v_prefix) == num_pages + 1 and v_prefix[-1] == total_v:
                # O(log P) page lookup via view_page_row_prefix, O(log C) chunk lookup via bisect
                wanted_by_page: dict[int, list[int]] = {}
                for g in set(idx_list):
                    p_idx = bisect.bisect_right(v_prefix, g) - 1
                    wanted_by_page.setdefault(p_idx, []).append(g)
                for p_idx, page_wanted in wanted_by_page.items():
                    entries = self._load_base_page(p_idx)
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
                    cursor = v_prefix[p_idx]
                    chunk_offsets = [cursor]
                    chunk_meta: list[tuple[int, dict[str, Any], list[Any]]] = []
                    for slot_idx, ent in enumerate(entries):
                        vc = v_chunks.get(ent["chunk_uuid_hex"])
                        if vc is None:
                            continue
                        rows = vc["rows"]
                        if not rows:
                            continue
                        chunk_meta.append((slot_idx, ent, rows))
                        cursor += len(rows)
                        chunk_offsets.append(cursor)
                    for g in page_wanted:
                        ci = bisect.bisect_right(chunk_offsets, g) - 1
                        slot_idx, ent, rows = chunk_meta[ci]
                        pos_to_loc[g] = (p_idx, slot_idx, ent, int(rows[g - chunk_offsets[ci]]))
            else:
                sorted_wanted = sorted(set(idx_list))
                w_pos = 0
                n_wanted = len(sorted_wanted)
                cursor = 0
                for p_idx in range(num_pages):
                    if w_pos >= n_wanted:
                        break
                    if _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                        continue
                    entries = self._load_base_page(p_idx)
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
                    for slot_idx, ent in enumerate(entries):
                        if w_pos >= n_wanted:
                            break
                        vc = v_chunks.get(ent["chunk_uuid_hex"])
                        if vc is None:
                            continue
                        rows = vc["rows"]
                        n = len(rows)
                        chunk_end = cursor + n
                        while w_pos < n_wanted and sorted_wanted[w_pos] < chunk_end:
                            g = sorted_wanted[w_pos]
                            pos_to_loc[g] = (p_idx, slot_idx, ent, int(rows[g - cursor]))
                            w_pos += 1
                        cursor = chunk_end
            grouped: dict[tuple[int, int], list[tuple[int, int, dict[str, Any]]]] = {}
            for out_pos, g in enumerate(idx_list):
                p_idx, slot_idx, ent, local_r = pos_to_loc[g]
                grouped.setdefault((p_idx, slot_idx), []).append((out_pos, local_r, ent))
        elif self._has_active_deletions():
            dv = self._root["deletion_vector"]
            base_prefix = [int(x) for x in self._root["base_pages"]["page_row_prefix"]]
            del_prefix = [int(x) for x in dv["del_page_row_prefix"]]
            live_prefix = [b - d for b, d in zip(base_prefix, del_prefix)]
            total = live_prefix[-1]
            for g in idx_list:
                if g < 0 or g >= total:
                    raise IndexError(f"Row index {g} out of range [0, {total})")
            wanted_by_page_dv: dict[int, list[int]] = {}
            for g in set(idx_list):
                p_idx = bisect.bisect_right(live_prefix, g) - 1
                wanted_by_page_dv.setdefault(p_idx, []).append(g)
            pos_to_loc_dv: dict[int, tuple[int, int, dict[str, Any], int]] = {}
            for p_idx, page_wanted in wanted_by_page_dv.items():
                entries = self._load_base_page(p_idx)
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                del_map = self._load_deletion_page(p_idx, base_rows)
                cursor = live_prefix[p_idx]
                chunk_live_offsets = [cursor]
                chunk_info: list[tuple[int, dict[str, Any], set[int] | None]] = []
                for slot_idx, ent in enumerate(entries):
                    nrows = int(ent["num_rows"])
                    dset = del_map.get(ent["chunk_uuid_hex"])
                    live_n = nrows - (len(dset) if dset else 0)
                    if live_n <= 0:
                        continue
                    chunk_info.append((slot_idx, ent, dset))
                    cursor += live_n
                    chunk_live_offsets.append(cursor)
                surviving_cache: dict[int, list[int]] = {}
                for g in page_wanted:
                    ci = bisect.bisect_right(chunk_live_offsets, g) - 1
                    slot_idx, ent, dset = chunk_info[ci]
                    rel = g - chunk_live_offsets[ci]
                    if not dset:
                        phys_r = rel
                    else:
                        surv = surviving_cache.get(ci)
                        if surv is None:
                            surv = [r for r in range(int(ent["num_rows"])) if r not in dset]
                            surviving_cache[ci] = surv
                        phys_r = surv[rel]
                    pos_to_loc_dv[g] = (p_idx, slot_idx, ent, phys_r)
            grouped = {}
            for out_pos, g in enumerate(idx_list):
                p_idx, slot_idx, ent, local_r = pos_to_loc_dv[g]
                grouped.setdefault((p_idx, slot_idx), []).append((out_pos, local_r, ent))
        else:
            prefix = [int(x) for x in self._root["base_pages"]["page_row_prefix"]]
            total = prefix[-1]
            for g in idx_list:
                if g < 0 or g >= total:
                    raise IndexError(f"Row index {g} out of range [0, {total})")
            # O(log P) page lookup + O(log C) chunk lookup via cached cumulative chunk row offsets.
            grouped = {}
            for out_pos, g in enumerate(idx_list):
                p_idx = bisect.bisect_right(prefix, g) - 1
                entries, chunk_offsets = self._base_page_chunk_offsets(p_idx)
                rel = g - prefix[p_idx]
                slot_idx = bisect.bisect_right(chunk_offsets, rel) - 1
                ent = entries[slot_idx]
                grouped.setdefault((p_idx, slot_idx), []).append((out_pos, rel - chunk_offsets[slot_idx], ent))

        result: dict[str, list[Any]] = {c: [None] * len(idx_list) for c in col_names}
        sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
        if len(grouped) <= 1:
            for (p_idx, slot_idx), reqs in grouped.items():
                ent = reqs[0][2]
                local_rows = [r[1] for r in reqs]
                cols_chunk = self._read_chunk_columns(
                    p_idx, slot_idx, ent, col_names, local_row_indices=local_rows, sidecar_page_cache=sidecar_cache
                )
                for cname in col_names:
                    vals = cols_chunk[cname]
                    for i, (out_pos, _, _) in enumerate(reqs):
                        v = vals[i]
                        result[cname][out_pos] = v.item() if isinstance(v, np.generic) else v
            return result

        # Multi-chunk take(): pre-warm sidecar pages and fan out chunk reads concurrently
        # (releases GIL in Rust for parallel NVMe pread / HTTP/2 S3/R2 range GETs).
        touched_pages = {p_idx for (p_idx, _) in grouped}
        self._prewarm_sidecar_pages(col_names, touched_pages, sidecar_cache)
        store = self._repo._get_store()
        max_w = 16 if not store.is_local() else min(8, max(2, os.cpu_count() or 4))
        workers = min(len(grouped), max_w)
        grouped_items = list(grouped.items())

        def _fetch_one(
            item: tuple[tuple[int, int], list[tuple[int, int, dict[str, Any]]]],
        ) -> tuple[list[tuple[int, int, dict[str, Any]]], dict[str, Any]]:
            (p_idx, slot_idx), reqs = item
            ent = reqs[0][2]
            local_rows = [r[1] for r in reqs]
            cols_chunk = self._read_chunk_columns(
                p_idx, slot_idx, ent, col_names, local_row_indices=local_rows, sidecar_page_cache=sidecar_cache
            )
            return reqs, cols_chunk

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for reqs, cols_chunk in pool.map(_fetch_one, grouped_items):
                for cname in col_names:
                    vals = cols_chunk[cname]
                    for i, (out_pos, _, _) in enumerate(reqs):
                        v = vals[i]
                        result[cname][out_pos] = v.item() if isinstance(v, np.generic) else v
        return result

    def _prewarm_sidecar_pages(
        self,
        col_names: list[str],
        page_indices: Iterable[int],
        sidecar_page_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    ) -> None:
        """Pre-loads touched sidecar directory pages on the calling thread before parallel chunk reads."""
        active = self._active_columns_by_name()
        res_map = self._resolution_by_logical_id()
        layers_by_id = self._sidecar_layer_by_id()
        if not layers_by_id:
            return
        needed_layers: set[int] = set()
        for name in col_names:
            c_meta = active.get(name)
            if c_meta is None:
                continue
            res = res_map.get(int(c_meta["logical_column_id"]))
            if res is None:
                continue
            lid = int(res["layer_id"])
            if lid > 0 and lid in layers_by_id:
                needed_layers.add(lid)
                fb_lid = int(res.get("fallback_layer_id", 0))
                if fb_lid > 0 and fb_lid in layers_by_id:
                    needed_layers.add(fb_lid)
        for lid in needed_layers:
            layer = layers_by_id[lid]
            for p_idx in page_indices:
                k = (lid, p_idx)
                if k not in sidecar_page_cache:
                    sidecar_page_cache[k] = self._load_sidecar_page(layer, p_idx)

    def head(
        self,
        n: int = 5,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
    ) -> dict[str, list[Any]]:
        limit = min(n, int(self._view_entry(view)["total_selected_rows"]) if view is not None else self.total_rows)
        return self.take(list(range(limit)), columns=columns, view=view)

    def iter_batches(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yields columnar batches `{col_name: np.ndarray | list}` per chunk (zero per-row dict overhead).

        Uses bounded deterministic sliding-window prefetching across chunks so NVMe page faults,
        decompression, and cloud S3/R2 range GETs overlap in parallel while always yielding chunks
        in exact manifest order.
        """
        col_names = list(columns) if columns is not None else self.columns
        num_pages = len(self._root["base_pages"]["page_hashes"])
        v_entry = self._view_entry(view) if view is not None else None
        store = self._repo._get_store()

        if prefetch is not None:
            prefetch_workers = max(0, int(prefetch))
        else:
            env_pf = os.environ.get("LITDATA_V2_ITER_PREFETCH")
            from litdata.utilities.resources import default_snapshot_prefetch

            avg_chunk_bytes = (
                int(self.total_bytes // self.total_chunks)
                if self.total_chunks > 0 and self.total_bytes > 0
                else 64 * 1024 * 1024
            )
            default_pf = default_snapshot_prefetch(is_local=store.is_local(), avg_chunk_bytes=avg_chunk_bytes)
            if env_pf is not None and env_pf.strip():
                try:
                    prefetch_workers = max(0, int(env_pf))
                except ValueError:
                    prefetch_workers = default_pf
            else:
                prefetch_workers = default_pf

        has_dv = self._has_active_deletions()

        def _iter_chunk_tasks() -> Iterator[
            tuple[int, int, dict[str, Any], list[int] | None, dict[tuple[int, int], list[dict[str, Any] | None]]]
        ]:
            for p_idx in range(num_pages):
                if v_entry is not None and _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                    continue
                entries = self._load_base_page(p_idx)
                v_chunks: dict[str, dict[str, Any]] | None = None
                del_map: dict[str, set[int]] | None = None
                if v_entry is not None:
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
                elif has_dv:
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    del_map = self._load_deletion_page(p_idx, base_rows)
                sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                self._prewarm_sidecar_pages(col_names, (p_idx,), sidecar_cache)
                for slot_idx, ent in enumerate(entries):
                    if v_chunks is not None:
                        vc = v_chunks.get(ent["chunk_uuid_hex"])
                        if vc is None:
                            continue
                        surviving = [int(r) for r in vc["rows"]]
                        yield (p_idx, slot_idx, ent, surviving, sidecar_cache)
                    else:
                        nrows = int(ent["num_rows"])
                        if nrows == 0:
                            continue
                        dset = del_map.get(ent["chunk_uuid_hex"]) if del_map else None
                        if dset:
                            surviving = [r for r in range(nrows) if r not in dset]
                            if not surviving:
                                continue
                            yield (p_idx, slot_idx, ent, surviving, sidecar_cache)
                        else:
                            yield (p_idx, slot_idx, ent, None, sidecar_cache)

        if prefetch_workers <= 1 or self.total_chunks <= 1:
            for p_idx, slot_idx, ent, local_rows, sidecar_cache in _iter_chunk_tasks():
                yield self._read_chunk_columns(
                    p_idx,
                    slot_idx,
                    ent,
                    col_names,
                    local_row_indices=local_rows,
                    sidecar_page_cache=sidecar_cache,
                )
            return

        workers = min(prefetch_workers, max(1, self.total_chunks))
        pool = ThreadPoolExecutor(max_workers=workers)
        inflight: deque[Any] = deque()
        # Progressive slow-start avoids head-of-line NIC contention on chunk 0 (cutting remote
        # TTFB by ~10-20x) and prevents over-fetching when callers stop early, then ramps up to
        # full concurrency (1 -> 4 -> 16 -> workers) to saturate cloud bandwidth on full scans.
        window = 1 if not store.is_local() else min(4, workers)
        try:
            for p_idx, slot_idx, ent, local_rows, sidecar_cache in _iter_chunk_tasks():
                inflight.append(
                    pool.submit(
                        self._read_chunk_columns,
                        p_idx,
                        slot_idx,
                        ent,
                        col_names,
                        local_row_indices=local_rows,
                        sidecar_page_cache=sidecar_cache,
                    )
                )
                if len(inflight) >= window:
                    yield inflight.popleft().result()
                    if window < workers:
                        window = min(workers, window * 4)
            while inflight:
                yield inflight.popleft().result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def to_arrow(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        prefetch: int | None = None,
    ) -> Any:
        """Reads projected columns into a zero-copy ``pyarrow.Table`` (avoiding per-row Python string/bytes objects)."""
        import pyarrow as pa

        col_names = list(columns) if columns is not None else self.columns
        store = self._repo._get_store()
        active = self._active_columns_by_name()
        res_map = self._resolution_by_logical_id()
        all_base_only = all(
            cname in active and int(res_map[int(active[cname]["logical_column_id"])]["layer_id"]) == 0
            for cname in col_names
        )

        def _raw_col_to_arrow(raw_col: dict[str, Any], c_meta: dict[str, Any]) -> Any:
            if raw_col.get("kind") == "varlen_buf":
                n = int(raw_col["num_rows"])
                dt = pa.large_string() if raw_col.get("is_utf8") else pa.large_binary()
                v_raw = raw_col.get("validity_bitmap")
                v_buf = pa.py_buffer(v_raw) if v_raw is not None else None
                o_buf = pa.py_buffer(raw_col["offsets_buf"])
                d_buf = pa.py_buffer(raw_col["data_buf"])
                return pa.Array.from_buffers(dt, n, [v_buf, o_buf, d_buf], null_count=int(raw_col.get("null_count", 0)))
            target_tid = int(c_meta["logical_type_id"])
            target_ed = int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
            val = decode_rust_column(raw_col, target_tid, target_ed)
            if isinstance(val, np.ndarray) and val.ndim > 1:
                flat = pa.array(val.reshape(-1))
                stride = int(np.prod(val.shape[1:]))
                return pa.FixedSizeListArray.from_arrays(flat, stride)
            return pa.array(val)

        if store.is_local() and view is None and all_base_only and not self._has_active_deletions():
            base_specs = [
                (cname, active[cname], int(res_map[int(active[cname]["logical_column_id"])]["file_local_column_id"]))
                for cname in col_names
            ]
            num_pages = len(self._root["base_pages"]["page_hashes"])
            chunk_entries: list[dict[str, Any]] = []
            for p_idx in range(num_pages):
                for ent in self._load_base_page(p_idx):
                    if int(ent["num_rows"]) > 0:
                        chunk_entries.append(ent)
            if not chunk_entries:
                return pa.table({c: pa.array([]) for c in col_names})

            def _read_chunk_arrow(ent: dict[str, Any]) -> list[Any]:
                cu = ent["chunk_uuid_hex"]
                reader = self._open_chunk_reader(
                    f"chunks/{cu[:2]}/{cu}.ld2",
                    f"chunk:{cu}",
                    expected_uuid_hex=cu,
                    expected_footer_auth_hex=ent.get("footer_auth_or_blake3_hex") or None,
                )
                id_to_name = reader.column_id_to_name()
                phys_names = [id_to_name.get(flid, lname) for lname, _, flid in base_specs]
                raw_cols = reader.read_columns_arrow_buffers(phys_names)
                return [_raw_col_to_arrow(rc, c_meta) for (_, c_meta, _), rc in zip(base_specs, raw_cols)]

            workers = (
                max(1, int(prefetch))
                if prefetch is not None
                else min(8, max(2, os.cpu_count() or 4), len(chunk_entries))
            )
            if workers <= 1 or len(chunk_entries) <= 1:
                per_chunk = [_read_chunk_arrow(e) for e in chunk_entries]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    per_chunk = list(pool.map(_read_chunk_arrow, chunk_entries))
            return pa.table(
                {
                    cname: pa.chunked_array([chunk_cols[i] for chunk_cols in per_chunk])
                    for i, cname in enumerate(col_names)
                }
            )

        # Fallback for remote / sidecar / view / DV snapshots via concurrent iter_batches
        def _pa_type_for_col(c_meta: dict[str, Any]) -> Any:
            tid = int(c_meta["logical_type_id"])
            if tid == TYPE_BOOL:
                return pa.bool_()
            if tid == TYPE_I8:
                return pa.int8()
            if tid == TYPE_I16:
                return pa.int16()
            if tid == TYPE_I32:
                return pa.int32()
            if tid == TYPE_I64:
                return pa.int64()
            if tid == TYPE_U8:
                return pa.uint8()
            if tid == TYPE_U16:
                return pa.uint16()
            if tid == TYPE_U32:
                return pa.uint32()
            if tid == TYPE_U64:
                return pa.uint64()
            if tid == TYPE_F16:
                return pa.float16()
            if tid == TYPE_F32:
                return pa.float32()
            if tid == TYPE_F64:
                return pa.float64()
            if tid == TYPE_UTF8:
                return pa.string()
            if tid == TYPE_BINARY:
                return pa.binary()
            return None

        col_pa_types = {c: _pa_type_for_col(active[c]) for c in col_names}
        col_chunks: dict[str, list[Any]] = {c: [] for c in col_names}
        for batch in self.iter_batches(columns=col_names, view=view, prefetch=prefetch):
            for c in col_names:
                val = batch[c]
                pt = col_pa_types[c]
                if isinstance(val, np.ndarray) and val.ndim > 1:
                    flat = pa.array(val.reshape(-1))
                    col_chunks[c].append(pa.FixedSizeListArray.from_arrays(flat, int(np.prod(val.shape[1:]))))
                elif pt is not None:
                    try:
                        col_chunks[c].append(pa.array(val, type=pt))
                    except Exception:
                        col_chunks[c].append(pa.array(val))
                else:
                    col_chunks[c].append(pa.array(val))
        return pa.table(
            {
                c: pa.chunked_array(
                    col_chunks[c],
                    type=col_pa_types[c] if not col_chunks[c] and col_pa_types[c] is not None else None,
                )
                if col_chunks[c] or col_pa_types[c] is not None
                else pa.array([])
                for c in col_names
            }
        )

    def stream(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
    ) -> Ldv2StreamingDataset:
        from litdata.ldv2.stream import _build_ldv2_streaming_dataset_cls

        cls = _build_ldv2_streaming_dataset_cls()
        return cls(
            self._repo,
            snapshot_id=self.id,
            columns=columns,
            view=view,
            shuffle=shuffle,
            seed=seed,
            leases=leases,
        )

    def __repr__(self) -> str:
        return f"Snapshot(id={self.id!r}, seq={self.seq}, rows={self.total_rows}, chunks={self.total_chunks})"


# =============================================================================
# Tag (Immutable, Read-Only)
# =============================================================================


class Tag:
    """Immutable release tag handle (permanent GC root, strictly read-only)."""

    def __init__(self, repo: DatasetRepo, name: str, ref_doc: dict[str, Any]) -> None:
        self._repo = repo
        self.name = name
        self._ref_doc = ref_doc

    @property
    def snapshot_id(self) -> str:
        return str(self._ref_doc["snapshot_id"])

    @property
    def message(self) -> str:
        return str(self._ref_doc.get("message", ""))

    @property
    def author(self) -> str:
        return str(self._ref_doc.get("author", ""))

    def snapshot(self) -> Snapshot:
        return self._repo.snapshot(self.snapshot_id)

    def take(
        self,
        indices: list[int] | Iterable[int],
        *,
        columns: list[str] | None = None,
        view: str | None = None,
    ) -> dict[str, list[Any]]:
        return self.snapshot().take(indices, columns=columns, view=view)

    def head(
        self,
        n: int = 5,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
    ) -> dict[str, list[Any]]:
        return self.snapshot().head(n, columns=columns, view=view)

    def stream(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
    ) -> Ldv2StreamingDataset:
        return self.snapshot().stream(columns=columns, view=view, shuffle=shuffle, seed=seed, leases=leases)

    def __repr__(self) -> str:
        return f"Tag(name={self.name!r}, snapshot_id={self.snapshot_id!r})"
