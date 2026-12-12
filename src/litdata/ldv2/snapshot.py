# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Immutable ``Snapshot`` and ``Tag`` handles for LDV2 repositories."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from litdata.ldv2._helpers import _ZERO_HASH_HEX, _uuid_list_to_hex, rs
from litdata.ldv2.exceptions import VerificationError
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_TOMBSTONED,
    TYPE_FIXED_TENSOR,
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
        self._base_page_cache: dict[int, list[dict[str, Any]]] = {}
        self._sidecar_page_cache: dict[tuple[str, int], list[dict[str, Any] | None]] = {}
        self._view_page_cache: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}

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
        """O(1) total stored base + sidecar chunk bytes from LDSM Rev 10 metadata (zero page fetches)."""
        cached = getattr(self, "_total_bytes_cache", None)
        if cached is not None:
            return int(cached)
        meta_base = int(self._root["meta"].get("total_base_bytes", 0))
        sidecar_sum = sum(int(layer.get("total_bytes", 0)) for layer in self._root.get("sidecar_layers", []))
        if meta_base > 0 or self.total_chunks == 0:
            total = meta_base + sidecar_sum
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
        entries = json.loads(entries_json)
        self._base_page_cache[page_idx] = entries
        return entries

    def _load_sidecar_page(self, layer: dict[str, Any], page_idx: int) -> list[dict[str, Any] | None]:
        cache_key = (str(layer["layer_name"]), page_idx)
        cached = self._sidecar_page_cache.get(cache_key)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(layer["sidecar_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            self._sidecar_page_cache[cache_key] = []
            return []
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
        slots = json.loads(slots_json)
        self._sidecar_page_cache[cache_key] = slots
        return slots

    def _load_view_page(
        self, view: dict[str, Any], page_idx: int, base_rows: dict[str, int]
    ) -> dict[str, dict[str, Any]]:
        cache_key = (str(view["view_name"]), page_idx)
        cached = self._view_page_cache.get(cache_key)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(view["view_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            self._view_page_cache[cache_key] = {}
            return {}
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
        by_uuid = {c["chunk_uuid_hex"]: c for c in chunks}
        self._view_page_cache[cache_key] = by_uuid
        return by_uuid

    def _prefetch_base_pages(self, page_indices: Iterable[int], *, concurrency: int = 32) -> None:
        """Concurrently fetch & decode uncached base ``LDPG`` pages on remote stores in one batch."""
        store = self._repo._get_store()
        if store.is_local() or not hasattr(store, "get_many"):
            return
        hashes = self._root["base_pages"]["page_hashes"]
        missing: list[tuple[int, str, str]] = []
        for p_idx in page_indices:
            if p_idx in self._base_page_cache:
                continue
            h_hex = _uuid_list_to_hex(hashes[p_idx])
            missing.append((p_idx, h_hex, f"pages/{h_hex}.ldm"))
        if len(missing) <= 1:
            return
        fetched = store.get_many([rel for _, _, rel in missing], concurrency=concurrency)
        for (p_idx, h_hex, rel), raw in zip(missing, fetched):
            raw_b = bytes(raw)
            actual = rs.ldv2_blake3_256_hex(raw_b)
            if actual != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
            kind, entries_json = rs.ldv2_decode_dir_page(raw_b)
            if kind != "base":
                raise VerificationError(f"Expected base LDPG at {rel}")
            self._base_page_cache[p_idx] = json.loads(entries_json)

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
        for (p_idx, h_hex, rel), raw in zip(missing, fetched):
            raw_b = bytes(raw)
            actual = rs.ldv2_blake3_256_hex(raw_b)
            if actual != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
            chunks = json.loads(rs.ldv2_decode_ldsv_page(raw_b, base_rows_by_page[p_idx]))
            self._view_page_cache[(vname, p_idx)] = {c["chunk_uuid_hex"]: c for c in chunks}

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
        cache = getattr(self, "_group_layouts_cache", None)
        if cache is None:
            raw_json = self._root.get("schema", {}).get("group_layouts_json") or "{}"
            try:
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    parsed = {}
            except Exception:
                parsed = {}
            cache = {}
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
                cache[int(fp_key)] = member_map
            self._group_layouts_cache = cache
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
            # Physical primitive byte widths for cast-widening detection on non-grouped columns
            _PRIM_BW = {
                1: 1,
                2: 1,
                3: 2,
                4: 4,
                5: 8,
                6: 1,
                7: 2,
                8: 4,
                9: 8,
                10: 2,
                11: 4,
                12: 8,
                13: 2,
                14: 1,
                15: 1,
                16: 8,
                27: 1,
                28: 1,
                33: 8,
                34: 16,
            }
            for logical_name, c_meta, flid in col_specs:
                ltid = int(c_meta["logical_type_id"])
                edid = int(c_meta.get("elem_dtype_id", 0))
                shape = [int(d) for d in c_meta.get("shape", [])]
                mem = member_map.get(flid)
                if mem is not None:
                    gid, field_off, phys_dt, byte_w = mem
                    if (1, gid) not in span_by_key:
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
                    # Detect cast-widened non-grouped fixed/tensor column (uncompressed_bytes won't match widened dtype)
                    unc = int(csp.get("uncompressed_bytes", 0))
                    if nrows_chunk > 0 and unc > 0:
                        if ltid in _PRIM_BW and unc != _PRIM_BW[ltid] * nrows_chunk:
                            can_zero_footer = False
                            break
                        if ltid == TYPE_FIXED_TENSOR and edid in _PRIM_BW and shape:
                            prod = 1
                            for d in shape:
                                prod *= d
                            if unc != _PRIM_BW[edid] * prod * nrows_chunk:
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
        fallback_sidecar_layers: dict[int, list[tuple[str, dict[str, Any], int]]] = {}

        def _fill_missing_col(logical_name: str, c_meta: dict[str, Any]) -> None:
            if (int(c_meta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and c_meta.get("default_value_bytes"):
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

        # 1. Read base chunk columns (local mmap OR Contract 3 zero-Footer 1-RTT/2-RTT remote projection!)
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
            import bisect

            v_entry = self._view_entry(view)
            total_v = int(v_entry["total_selected_rows"])
            for g in idx_list:
                if g < 0 or g >= total_v:
                    raise IndexError(f"View row index {g} out of range [0, {total_v})")
            num_pages = len(self._root["base_pages"]["page_hashes"])
            v_prefix = [int(x) for x in v_entry.get("view_page_row_prefix") or []]
            pos_to_loc: dict[int, tuple[int, int, dict[str, Any], int]] = {}
            if len(v_prefix) == num_pages + 1 and v_prefix[-1] == total_v:
                # O(log P) page lookup via Rev 10 view_page_row_prefix (M7)!
                wanted_by_page: dict[int, list[int]] = {}
                for g in set(idx_list):
                    p_idx = bisect.bisect_right(v_prefix, g) - 1
                    wanted_by_page.setdefault(p_idx, []).append(g)
                for p_idx, page_wanted in wanted_by_page.items():
                    entries = self._load_base_page(p_idx)
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
                    cursor = v_prefix[p_idx]
                    rem = set(page_wanted)
                    for slot_idx, ent in enumerate(entries):
                        if not rem:
                            break
                        vc = v_chunks.get(ent["chunk_uuid_hex"])
                        if vc is None:
                            continue
                        rows = vc["rows"]
                        n = len(rows)
                        for g in list(rem):
                            if cursor <= g < cursor + n:
                                pos_to_loc[g] = (p_idx, slot_idx, ent, int(rows[g - cursor]))
                                rem.remove(g)
                        cursor += n
            else:
                wanted = set(idx_list)
                cursor = 0
                for p_idx in range(num_pages):
                    if not wanted:
                        break
                    if _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                        continue
                    entries = self._load_base_page(p_idx)
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
                    for slot_idx, ent in enumerate(entries):
                        vc = v_chunks.get(ent["chunk_uuid_hex"])
                        if vc is None:
                            continue
                        rows = vc["rows"]
                        n = len(rows)
                        for g in list(wanted):
                            if cursor <= g < cursor + n:
                                pos_to_loc[g] = (p_idx, slot_idx, ent, int(rows[g - cursor]))
                                wanted.remove(g)
                        cursor += n
            grouped: dict[tuple[int, int], list[tuple[int, int, dict[str, Any]]]] = {}
            for out_pos, g in enumerate(idx_list):
                p_idx, slot_idx, ent, local_r = pos_to_loc[g]
                grouped.setdefault((p_idx, slot_idx), []).append((out_pos, local_r, ent))
        else:
            prefix = [int(x) for x in self._root["base_pages"]["page_row_prefix"]]
            total = prefix[-1]
            for g in idx_list:
                if g < 0 or g >= total:
                    raise IndexError(f"Row index {g} out of range [0, {total})")
            # Binary search page_row_prefix per index
            import bisect

            page_cache: dict[int, list[dict[str, Any]]] = {}
            grouped = {}
            for out_pos, g in enumerate(idx_list):
                p_idx = bisect.bisect_right(prefix, g) - 1
                if p_idx not in page_cache:
                    page_cache[p_idx] = self._load_base_page(p_idx)
                entries = page_cache[p_idx]
                rel = g - prefix[p_idx]
                acc = 0
                for slot_idx, ent in enumerate(entries):
                    nr = int(ent["num_rows"])
                    if rel < acc + nr:
                        grouped.setdefault((p_idx, slot_idx), []).append((out_pos, rel - acc, ent))
                        break
                    acc += nr

        result: dict[str, list[Any]] = {c: [None] * len(idx_list) for c in col_names}
        sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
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

    def head(
        self,
        n: int = 5,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
    ) -> dict[str, list[Any]]:
        limit = min(n, int(self._view_entry(view)["total_selected_rows"]) if view else self.total_rows)
        return self.take(list(range(limit)), columns=columns, view=view)

    def iter_batches(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yields columnar batches `{col_name: np.ndarray | list}` per chunk (zero per-row dict overhead)."""
        col_names = list(columns) if columns is not None else self.columns
        num_pages = len(self._root["base_pages"]["page_hashes"])
        v_entry = self._view_entry(view) if view is not None else None

        for p_idx in range(num_pages):
            if v_entry is not None and _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                continue
            entries = self._load_base_page(p_idx)
            v_chunks: dict[str, dict[str, Any]] | None = None
            if v_entry is not None:
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
            sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

            for slot_idx, ent in enumerate(entries):
                if v_chunks is not None:
                    vc = v_chunks.get(ent["chunk_uuid_hex"])
                    if vc is None:
                        continue
                    surviving = [int(r) for r in vc["rows"]]
                    yield self._read_chunk_columns(
                        p_idx,
                        slot_idx,
                        ent,
                        col_names,
                        local_row_indices=surviving,
                        sidecar_page_cache=sidecar_cache,
                    )
                else:
                    if int(ent["num_rows"]) == 0:
                        continue
                    yield self._read_chunk_columns(p_idx, slot_idx, ent, col_names, sidecar_page_cache=sidecar_cache)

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
