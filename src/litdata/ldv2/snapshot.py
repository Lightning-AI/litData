# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Immutable ``Snapshot`` and ``Tag`` handles for LDV2 repositories."""

from __future__ import annotations

import bisect
import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from litdata.ldv2._helpers import _ZERO_HASH_HEX, _uuid_list_to_hex, rs
from litdata.ldv2.exceptions import VerificationError
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_TOMBSTONED,
    FLAG_SPARSE_PATCH,
    PRIM_BYTE_WIDTH,
    TYPE_BF16,
    TYPE_BINARY,
    TYPE_BLOB_REF,
    TYPE_BOOL,
    TYPE_F16,
    TYPE_F32,
    TYPE_F64,
    TYPE_FIXED_TENSOR,
    TYPE_FP4_E2M1,
    TYPE_FP8_E4M3FN,
    TYPE_FP8_E4M3FNUZ,
    TYPE_FP8_E5M2,
    TYPE_FP8_E5M2FNUZ,
    TYPE_FP8_E8M0,
    TYPE_I8,
    TYPE_I16,
    TYPE_I32,
    TYPE_I64,
    TYPE_ID_TO_NP_DTYPE,
    TYPE_INT4,
    TYPE_LIST,
    TYPE_TEMPORAL_ARRAY,
    TYPE_TIMESTAMP_NS,
    TYPE_TIMESTAMP_US,
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UINT4,
    TYPE_UTF8,
    TYPE_VAR_TENSOR,
    TYPE_VIDEO_SEGMENT,
    ColumnExpr,
    Schema,
    _decode_zone_scalar,
    build_schema_from_root,
    decode_default_value_bytes,
    decode_rust_column,
    eval_column_expr,
)

if TYPE_CHECKING:
    from litdata.ldv2.repo import DatasetRepo
    from litdata.ldv2.stream import Ldv2StreamingDataset


_SNAPSHOT_LOCK_INIT_GUARD = threading.RLock()


def _reset_snapshot_init_guard_in_child() -> None:
    global _SNAPSHOT_LOCK_INIT_GUARD
    _SNAPSHOT_LOCK_INIT_GUARD = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_snapshot_init_guard_in_child)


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
        self._cache_lock_state: tuple[int, Any] = (os.getpid(), threading.RLock())
        self._base_page_cache: dict[int, list[dict[str, Any]]] = {}
        self._base_page_row_offsets_cache: dict[int, list[int]] = {}
        self._sidecar_page_cache: dict[tuple[str, int], list[dict[str, Any] | None]] = {}
        self._view_page_cache: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
        self._view_page_native_cache: dict[tuple[str, int], Any] = {}
        self._deletion_page_cache: dict[int, dict[str, set[int]]] = {}
        self._deletion_native_cache: dict[int, Any] = {}
        self._local_reader_cache: OrderedDict[tuple[str, str, str], Any] = OrderedDict()
        self._group_layouts_cache: dict[int, dict[int, tuple[int, int, int, int]]] | None = None
        self._total_bytes_cache: int | None = None
        self._schema_cache: Schema | None = None
        reg = getattr(repo, "_register_snapshot", None)
        if callable(reg):
            reg(self)

    _MAX_LOCAL_READER_CACHE = 128

    def __getstate__(self) -> dict[str, Any]:
        with self._lock():
            state = self.__dict__.copy()
        state["_cache_lock_state"] = None
        state["_base_page_cache"] = {}
        state["_base_page_row_offsets_cache"] = {}
        state["_sidecar_page_cache"] = {}
        state["_view_page_cache"] = {}
        state["_view_page_native_cache"] = {}
        state["_deletion_page_cache"] = {}
        state["_deletion_native_cache"] = {}
        state["_local_reader_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_lock_state = (os.getpid(), threading.RLock())
        if not hasattr(self, "_base_page_cache") or self._base_page_cache is None:
            self._base_page_cache = {}
        if not hasattr(self, "_base_page_row_offsets_cache") or self._base_page_row_offsets_cache is None:
            self._base_page_row_offsets_cache = {}
        if not hasattr(self, "_sidecar_page_cache") or self._sidecar_page_cache is None:
            self._sidecar_page_cache = {}
        if not hasattr(self, "_view_page_cache") or self._view_page_cache is None:
            self._view_page_cache = {}
        if not hasattr(self, "_view_page_native_cache") or self._view_page_native_cache is None:
            self._view_page_native_cache = {}
        if not hasattr(self, "_deletion_page_cache") or self._deletion_page_cache is None:
            self._deletion_page_cache = {}
        if not hasattr(self, "_deletion_native_cache") or self._deletion_native_cache is None:
            self._deletion_native_cache = {}
        if not hasattr(self, "_local_reader_cache") or self._local_reader_cache is None:
            self._local_reader_cache = OrderedDict()
        reg = getattr(self._repo, "_register_snapshot", None)
        if callable(reg):
            reg(self)

    def _lock(self) -> Any:
        pid = os.getpid()
        state = getattr(self, "_cache_lock_state", None)
        if state is not None and state[0] == pid:
            return state[1]
        with _SNAPSHOT_LOCK_INIT_GUARD:
            state = getattr(self, "_cache_lock_state", None)
            if state is None or state[0] != pid:
                lock = threading.RLock()
                # Drop inherited mmap readers after fork so child workers open fresh mappings.
                self._local_reader_cache = OrderedDict()
                self._cache_lock_state = (pid, lock)
                return lock
            return state[1]

    def close(self) -> None:
        """Release cached local mmap chunk readers held by this snapshot."""
        with self._lock():
            self._local_reader_cache.clear()

    def __enter__(self) -> Snapshot:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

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
    def deleted_rows(self) -> int:
        """Total rows soft-deleted by the active deletion vector."""
        dv = self._root.get("deletion_vector")
        return int(dv.get("total_deleted_rows", 0)) if dv else 0

    @property
    def physical_rows(self) -> int:
        """Total physical rows stored across all base chunks (live + deleted)."""
        prefix = self._root["base_pages"].get("page_row_prefix") or []
        return int(prefix[-1]) if prefix else self.total_rows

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
    def schema(self) -> Schema:
        """Typed column schema for this snapshot."""
        if self._schema_cache is None:
            self._schema_cache = build_schema_from_root(self._root)
        return self._schema_cache

    @property
    def views(self) -> list[str]:
        return [v["view_name"] for v in self._root.get("selection_views", [])]

    def view_info(self, name: str) -> dict[str, Any]:
        """Return metadata for a named selection view (`rows`, `has_weights`, `total_weight`, `description`)."""
        v = self._view_entry(name)
        w_prefix = v.get("view_page_weight_prefix") or []
        has_weights = bool(v.get("has_weights", False))
        if not has_weights:
            for p_idx, vh in enumerate(v.get("view_page_hashes") or []):
                if _uuid_list_to_hex(vh) == _ZERO_HASH_HEX:
                    continue
                entries = self._load_base_page(p_idx)
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                v_page = self._load_view_page_native(v, p_idx, base_rows)
                if v_page is not None and v_page.has_weights:
                    has_weights = True
                break
        return {
            "name": str(v["view_name"]),
            "rows": int(v["total_selected_rows"]),
            "has_weights": has_weights,
            "total_weight": float(w_prefix[-1]) if w_prefix else float(v["total_selected_rows"]),
            "description": str(v.get("predicate_desc") or v.get("description") or ""),
            "stale": bool(v.get("stale", False)),
            "refreshable": bool(v.get("predicate_expr_json")),
        }

    def view_rows(self, name: str) -> int:
        """O(1) row count for a named selection view."""
        return int(self._view_entry(name)["total_selected_rows"])

    def view(self, name: str, *, columns: Sequence[str] | None = None) -> SnapshotView:
        """Return a lightweight handle bound to selection view ``name`` on this snapshot."""
        self._view_entry(name)
        proj = _normalize_view_columns(self.columns, columns)
        return SnapshotView(self, name, columns=proj)

    def __len__(self) -> int:
        return self.total_rows

    def __getitem__(self, key: Any) -> Any:
        """Data-first indexing for rows, slices, and columns.

        - ``snap[0]`` / ``snap[-1]`` -> single row ``dict``
        - ``snap[10:20]`` -> ``list[dict]`` of rows
        - ``snap[[0, 5, 9]]`` -> ``list[dict]`` of rows
        - ``snap["col"]`` -> ``list`` of all values in column ``"col"``
        - ``snap[["col1", "col2"]]`` -> columnar ``dict[str, list]`` projection
        """
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self.take(int(key))
        if isinstance(key, slice):
            start, stop, step = key.indices(self.total_rows)
            return self.take(range(start, stop, step), orient="rows")
        if isinstance(key, str):
            if key not in self._active_cols_cache:
                raise KeyError(f"Column {key!r} not found in snapshot {self.id!r} (available: {self.columns})")
            out: list[Any] = []
            for batch in self.iter_batches(columns=[key]):
                vals = batch[key]
                if isinstance(vals, np.ndarray):
                    out.extend(v.item() if isinstance(v, np.generic) else v for v in vals)
                else:
                    out.extend(vals)
            return out
        if isinstance(key, (list, tuple, np.ndarray)):
            items = list(key)
            if not items:
                return []
            if all(isinstance(x, str) for x in items):
                cols = list(dict.fromkeys(items))
                missing = [c for c in cols if c not in self._active_cols_cache]
                if missing:
                    raise KeyError(f"Columns {missing!r} not found in snapshot {self.id!r}")
                proj: dict[str, list[Any]] = {c: [] for c in cols}
                for batch in self.iter_batches(columns=cols):
                    for c in cols:
                        vals = batch[c]
                        if isinstance(vals, np.ndarray):
                            proj[c].extend(v.item() if isinstance(v, np.generic) else v for v in vals)
                        else:
                            proj[c].extend(vals)
                return proj
            if all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in items):
                return self.take([int(x) for x in items], orient="rows")
        raise TypeError(
            f"Unsupported index key type {type(key).__name__!r}; expected int, slice, str, list[int], or list[str]"
        )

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
        repo_key = ("base", h_hex)
        repo_cached = self._repo._get_cached_page(repo_key)
        if repo_cached is not None:
            entries = repo_cached
        else:
            raw = self._repo._get_immutable_blake3(f"pages/{h_hex}.ldm", f"page:{h_hex}", h_hex)
            kind, entries_json = rs.ldv2_decode_dir_page(raw)
            if kind != "base":
                raise VerificationError(f"Expected base LDPG at pages/{h_hex}.ldm")
            entries = self._repo._put_cached_page(repo_key, json.loads(entries_json))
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
        repo_key = ("sidecar", str(layer["layer_name"]), h_hex)
        repo_cached = self._repo._get_cached_page(repo_key)
        if repo_cached is not None:
            slots = repo_cached
        else:
            raw = self._repo._get_immutable_blake3(
                f"sidecar_pages/{layer['layer_name']}/{h_hex}.ldm",
                f"spage:{layer['layer_name']}:{h_hex}",
                h_hex,
            )
            kind, slots_json = rs.ldv2_decode_dir_page(raw)
            if kind != "sidecar":
                raise VerificationError(f"Expected sidecar LDPG at sidecar_pages/{layer['layer_name']}/{h_hex}.ldm")
            slots = self._repo._put_cached_page(repo_key, json.loads(slots_json))
        with self._lock():
            existing = self._sidecar_page_cache.get(cache_key)
            if existing is not None:
                return existing
            self._sidecar_page_cache[cache_key] = slots
        return slots

    @staticmethod
    def _ldsv_page_to_dict(page: Any) -> dict[str, dict[str, Any]]:
        by_uuid: dict[str, dict[str, Any]] = {}
        for cu in page.chunk_uuids():
            pair = page.chunk_view_rows_and_weights(cu)
            if pair is None:
                by_uuid[cu] = {"chunk_uuid_hex": cu, "rows": [], "weights": None}
            else:
                rbuf, wbuf = pair
                rows_list = np.frombuffer(rbuf, dtype="<u4").tolist()
                weights_list = np.frombuffer(wbuf, dtype="<f4").tolist() if wbuf is not None else None
                by_uuid[cu] = {"chunk_uuid_hex": cu, "rows": rows_list, "weights": weights_list}
        return by_uuid

    def _load_view_page_native(self, view: dict[str, Any], page_idx: int, base_rows: dict[str, int]) -> Any | None:
        cache_key = (str(view["view_name"]), page_idx)
        with self._lock():
            cached = self._view_page_native_cache.get(cache_key)
        if cached is not None:
            return cached
        h_hex = _uuid_list_to_hex(view["view_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            return None
        raw = self._repo._get_immutable_blake3(
            f"selections/{view['view_name']}/{h_hex}.lds",
            f"vpage:{view['view_name']}:{h_hex}",
            h_hex,
        )
        page = rs.Ldv2LdsvPage.decode(raw, base_rows)
        with self._lock():
            existing = self._view_page_native_cache.get(cache_key)
            if existing is not None:
                return existing
            self._view_page_native_cache[cache_key] = page
        return page

    def _load_view_page(
        self, view: dict[str, Any], page_idx: int, base_rows: dict[str, int]
    ) -> dict[str, dict[str, Any]]:
        cache_key = (str(view["view_name"]), page_idx)
        with self._lock():
            cached = self._view_page_cache.get(cache_key)
        if cached is not None:
            return cached
        page = self._load_view_page_native(view, page_idx, base_rows)
        if page is None:
            with self._lock():
                self._view_page_cache.setdefault(cache_key, {})
                return self._view_page_cache[cache_key]
        by_uuid = self._ldsv_page_to_dict(page)
        with self._lock():
            existing = self._view_page_cache.get(cache_key)
            if existing is not None:
                return existing
            self._view_page_cache[cache_key] = by_uuid
        return by_uuid

    def _has_active_deletions(self) -> bool:
        dv = self._root.get("deletion_vector")
        return dv is not None and int(dv.get("total_deleted_rows", 0)) > 0

    def _load_deletion_page_native(self, page_idx: int, base_rows: dict[str, int]) -> Any | None:
        """Loads and caches a native Rust ``Ldv2LdsvPage`` RoaringBitmap wrapper (zero JSON, zero Python sets)."""
        dv = self._root.get("deletion_vector")
        if dv is None:
            return None
        hashes = dv.get("del_page_hashes") or []
        if page_idx >= len(hashes):
            return None
        with self._lock():
            native_cache = getattr(self, "_deletion_native_cache", None)
            if native_cache is None:
                native_cache = {}
                self._deletion_native_cache = native_cache
            if page_idx in native_cache:
                return native_cache[page_idx]
        h_hex = _uuid_list_to_hex(hashes[page_idx])
        if h_hex == _ZERO_HASH_HEX:
            with self._lock():
                native_cache.setdefault(page_idx, None)
                return native_cache[page_idx]
        raw = self._repo._get_immutable_blake3(
            f"deletions/{h_hex}.ldsv",
            f"dpage:{h_hex}",
            h_hex,
        )
        page_obj = rs.Ldv2LdsvPage.decode(raw, base_rows)
        with self._lock():
            if page_idx in native_cache:
                return native_cache[page_idx]
            native_cache[page_idx] = page_obj
        return page_obj

    def _prefetch_deletion_pages(
        self,
        page_indices: Iterable[int],
        base_rows_by_page: dict[int, dict[str, int]],
        *,
        concurrency: int = 32,
    ) -> None:
        """Concurrently fetch & decode uncached ``LDSV`` deletion pages on remote stores."""
        dv = self._root.get("deletion_vector")
        if dv is None:
            return
        store = self._repo._get_store()
        if store.is_local() or not hasattr(store, "get_many"):
            return
        hashes = dv.get("del_page_hashes") or []
        missing: list[tuple[int, str, str]] = []
        with self._lock():
            native_cache = getattr(self, "_deletion_native_cache", None)
            if native_cache is None:
                native_cache = {}
                self._deletion_native_cache = native_cache
            for p_idx in page_indices:
                if p_idx in native_cache or p_idx >= len(hashes):
                    continue
                h_hex = _uuid_list_to_hex(hashes[p_idx])
                if h_hex == _ZERO_HASH_HEX:
                    native_cache[p_idx] = None
                    continue
                missing.append((p_idx, h_hex, f"deletions/{h_hex}.ldsv"))
        if len(missing) <= 1:
            return
        fetched = store.get_many([rel for _, _, rel in missing], concurrency=concurrency)
        decoded: list[tuple[int, Any]] = []
        for (p_idx, h_hex, rel), raw in zip(missing, fetched):
            raw_b = bytes(raw)
            actual = rs.ldv2_blake3_256_hex(raw_b)
            if actual != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
            decoded.append((p_idx, rs.Ldv2LdsvPage.decode(raw_b, base_rows_by_page[p_idx])))
        with self._lock():
            for p_idx, page_obj in decoded:
                native_cache.setdefault(p_idx, page_obj)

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
        page_obj = self._load_deletion_page_native(page_idx, base_rows)
        if page_obj is None:
            by_uuid: dict[str, set[int]] = {}
        else:
            by_uuid = {}
            for cu in page_obj.chunk_uuids():
                buf = page_obj.chunk_bitmap_rows_u32(cu)
                if buf is not None:
                    by_uuid[cu] = set(np.frombuffer(buf, dtype=np.uint32).tolist())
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
        decoded: list[tuple[tuple[str, int], Any, dict[str, dict[str, Any]]]] = []
        for (p_idx, h_hex, rel), raw in zip(missing, fetched):
            raw_b = bytes(raw)
            actual = rs.ldv2_blake3_256_hex(raw_b)
            if actual != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
            page = rs.Ldv2LdsvPage.decode(raw_b, base_rows_by_page[p_idx])
            decoded.append(((vname, p_idx), page, self._ldsv_page_to_dict(page)))
        with self._lock():
            for cache_key, page, by_uuid in decoded:
                self._view_page_native_cache.setdefault(cache_key, page)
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
            full_path = os.path.join(self._repo._local_root(), rel_path)
            lru_key = (full_path, expected_uuid_hex or "", expected_footer_auth_hex or "")
            with self._lock():
                cached = self._local_reader_cache.get(lru_key)
                if cached is not None:
                    self._local_reader_cache.move_to_end(lru_key)
                    return cached
            reader = rs.ChunkReaderV2.open_file(
                full_path,
                self._repo._dek_map,
                self._repo._require_encryption,
            )
            if expected_uuid_hex and expected_footer_auth_hex:
                reader.verify_manifest_identity(expected_uuid_hex, expected_footer_auth_hex)
            with self._lock():
                existing = self._local_reader_cache.get(lru_key)
                if existing is not None:
                    self._local_reader_cache.move_to_end(lru_key)
                    return existing
                self._local_reader_cache[lru_key] = reader
                while len(self._local_reader_cache) > self._MAX_LOCAL_READER_CACHE:
                    self._local_reader_cache.popitem(last=False)
            return reader
        if hasattr(store, "open_chunk_reader_remote_verified"):
            return store.open_chunk_reader_remote_verified(
                rel_path,
                cache_key,
                self._repo._dek_map,
                self._repo._require_encryption,
                expected_uuid_hex,
                expected_footer_auth_hex,
            )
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
            expected_uuid_hex=uuid_hex or None,
            expected_footer_auth_hex=entry.get("footer_auth_or_blake3_hex") or None,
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

        col_names = list(dict.fromkeys(col_names))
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
            if (int(slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                raise VerificationError(
                    f"Fallback sidecar {slot['sidecar_uuid_hex']} has FLAG_SPARSE_PATCH set; "
                    "chained sparse fallback layers are not supported"
                )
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

            def _merge_sparse_onto_fill(
                s_rdr: Any,
                s_flid: int,
                l_name: str,
                meta: dict[str, Any],
                t_tid: int,
                t_ed: int | None,
                req_rows_in: list[int],
            ) -> Any:
                fill_col: Any = (
                    decode_default_value_bytes(meta, len(req_rows_in))
                    if (int(meta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0
                    else [None] * len(req_rows_in)
                )
                if not req_rows_in:
                    return fill_col
                s_idxs_local = s_rdr.sparse_row_indices() or []
                rank_map_local = {int(r): pos for pos, r in enumerate(s_idxs_local)}
                p_pos: list[int] = []
                p_flags: list[bool] = []
                for r in req_rows_in:
                    ppos = rank_map_local.get(r)
                    if ppos is not None:
                        p_pos.append(ppos)
                        p_flags.append(True)
                    else:
                        p_flags.append(False)
                if not p_pos:
                    return fill_col
                col_fname = s_rdr.column_id_to_name().get(s_flid, l_name)
                p_raw_local = s_rdr.take_column_rows(col_fname, p_pos, fast_py=True)
                p_dec_local = decode_rust_column(p_raw_local, t_tid, t_ed)
                if (
                    isinstance(fill_col, np.ndarray)
                    and isinstance(p_dec_local, np.ndarray)
                    and fill_col.dtype == p_dec_local.dtype
                    and fill_col.shape[1:] == p_dec_local.shape[1:]
                ):
                    merged_arr_local = fill_col.copy() if not fill_col.flags.writeable else fill_col
                    merged_arr_local[np.asarray(p_flags, dtype=np.bool_)] = p_dec_local
                    return merged_arr_local
                merged_list_local = list(fill_col)
                pi_local = 0
                for idx_out, is_p_local in enumerate(p_flags):
                    if is_p_local:
                        merged_list_local[idx_out] = p_dec_local[pi_local]
                        pi_local += 1
                return merged_list_local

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
                    has_fb = (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
                    fb_layer = int(res.get("fallback_layer_id", 0))
                    fb_flid = int(res.get("fallback_file_local_column_id", 0))
                    target_tid = int(c_meta["logical_type_id"])
                    target_ed = (
                        int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
                    )
                    req_rows = (
                        list(range(int(base_entry["num_rows"])))
                        if local_row_indices is None
                        else [int(r) for r in local_row_indices]
                    )
                    if not has_fb:
                        out[logical_name] = _merge_sparse_onto_fill(
                            s_reader, flid, logical_name, c_meta, target_tid, target_ed, req_rows
                        )
                        continue
                    # Remote zero-amplification fast path: inspect sparse_row_map FIRST!
                    # - If all requested rows are patched -> 0 base HTTP requests!
                    # - Otherwise range-fetch ONLY the single fallback column via `_read_remote_entry_columns`
                    #   instead of downloading the entire 64 MB base chunk!
                    if not store.is_local() and sparse_rows_set is not None and sparse_rank_map is not None:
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
                                if fb_slot["base_chunk_uuid_hex"] != cu or int(fb_slot["num_rows"]) != int(
                                    base_entry["num_rows"]
                                ):
                                    raise VerificationError(
                                        f"Fallback sidecar {fb_slot['sidecar_uuid_hex']} binding mismatch "
                                        f"against base chunk {cu}"
                                    )
                                if (int(fb_slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                                    raise VerificationError(
                                        f"Fallback sidecar {fb_slot['sidecar_uuid_hex']} has FLAG_SPARSE_PATCH set; "
                                        "chained sparse fallback layers are not supported"
                                    )
                                fsu = fb_slot["sidecar_uuid_hex"]
                                fb_entry = fb_slot
                                fb_rel = f"sidecars/{fsu[:2]}/{fsu}.col.ld2"
                                fb_ckey = f"sidecar:{fsu}"
                                fb_is_sc = True
                        if fb_entry is None:
                            out[logical_name] = _merge_sparse_onto_fill(
                                s_reader, flid, logical_name, c_meta, target_tid, target_ed, req_rows
                            )
                            continue
                        chunk_nrows = int(base_entry["num_rows"])
                        # Coalesce dense/full-scan sparse merges: fetching `row_indices=None` (1 contiguous
                        # column range GET) and scatter-overwriting patched rows is dramatically faster than
                        # passing 99,999 individual indices into sparse range planning.
                        use_full_base_fetch = local_row_indices is None or (len(base_row_req) * 4 >= chunk_nrows)
                        if use_full_base_fetch:
                            fb_raw_cols = self._read_remote_entry_columns(
                                store,
                                fb_rel,
                                fb_ckey,
                                fb_entry,
                                [(logical_name, c_meta, fb_flid)],
                                None,
                                is_sidecar=fb_is_sc,
                            )
                            fb_full = decode_rust_column(fb_raw_cols[0], target_tid, target_ed)
                            if local_row_indices is None and not patch_pos_req:
                                out[logical_name] = fb_full
                                continue
                            if not patch_pos_req:
                                if isinstance(fb_full, np.ndarray):
                                    out[logical_name] = fb_full[np.asarray(req_rows, dtype=np.intp)]
                                else:
                                    out[logical_name] = [fb_full[r] for r in req_rows]
                                continue
                            p_raw = s_reader.take_column_rows(s_cname, patch_pos_req, fast_py=True)
                            p_dec = decode_rust_column(p_raw, target_tid, target_ed)
                            if local_row_indices is None:
                                # In-place scatter-overwrite onto the full decoded base column!
                                if (
                                    isinstance(fb_full, np.ndarray)
                                    and isinstance(p_dec, np.ndarray)
                                    and fb_full.dtype == p_dec.dtype
                                    and fb_full.shape[1:] == p_dec.shape[1:]
                                ):
                                    merged_arr = fb_full.copy() if not fb_full.flags.writeable else fb_full
                                    patch_row_idxs = np.asarray(
                                        [r for r, is_p in zip(req_rows, from_patch) if is_p], dtype=np.intp
                                    )
                                    merged_arr[patch_row_idxs] = p_dec
                                    out[logical_name] = merged_arr
                                else:
                                    merged_list = list(fb_full)
                                    pi = 0
                                    for r, is_p in zip(req_rows, from_patch):
                                        if is_p:
                                            merged_list[r] = p_dec[pi]
                                            pi += 1
                                    out[logical_name] = merged_list
                            else:
                                if (
                                    isinstance(fb_full, np.ndarray)
                                    and isinstance(p_dec, np.ndarray)
                                    and fb_full.dtype == p_dec.dtype
                                    and fb_full.shape[1:] == p_dec.shape[1:]
                                ):
                                    merged_arr = fb_full[np.asarray(req_rows, dtype=np.intp)].copy()
                                    mask_p = np.asarray(from_patch, dtype=np.bool_)
                                    merged_arr[mask_p] = p_dec
                                    out[logical_name] = merged_arr
                                else:
                                    pi = 0
                                    merged_list = []
                                    for r, is_p in zip(req_rows, from_patch):
                                        if is_p:
                                            merged_list.append(p_dec[pi])
                                            pi += 1
                                        else:
                                            merged_list.append(fb_full[r])
                                    out[logical_name] = merged_list
                            continue

                        fb_raw_cols = self._read_remote_entry_columns(
                            store,
                            fb_rel,
                            fb_ckey,
                            fb_entry,
                            [(logical_name, c_meta, fb_flid)],
                            base_row_req,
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
                            merged_list = []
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
                                out[logical_name] = _merge_sparse_onto_fill(
                                    s_reader, flid, logical_name, c_meta, target_tid, target_ed, req_rows
                                )
                                continue
                            if fb_slot["base_chunk_uuid_hex"] != cu or int(fb_slot["num_rows"]) != int(
                                base_entry["num_rows"]
                            ):
                                raise VerificationError(
                                    f"Fallback sidecar {fb_slot['sidecar_uuid_hex']} binding mismatch "
                                    f"against base chunk {cu}"
                                )
                            if (int(fb_slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                                raise VerificationError(
                                    f"Fallback sidecar {fb_slot['sidecar_uuid_hex']} has FLAG_SPARSE_PATCH set; "
                                    "chained sparse fallback layers are not supported"
                                )
                            fsu = fb_slot["sidecar_uuid_hex"]
                            fb_reader = self._open_chunk_reader(
                                f"sidecars/{fsu[:2]}/{fsu}.col.ld2",
                                f"sidecar:{fsu}",
                                expected_uuid_hex=fsu,
                                expected_footer_auth_hex=fb_slot.get("footer_auth_or_blake3_hex") or None,
                            )
                            fb_sidecar_readers[fb_layer] = fb_reader
                    else:
                        out[logical_name] = _merge_sparse_onto_fill(
                            s_reader, flid, logical_name, c_meta, target_tid, target_ed, req_rows
                        )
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
        indices: int | slice | Iterable[int],
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        orient: str = "columns",
    ) -> Any:
        """Spot-fetches exact global row indices.

        - Pass a single ``int`` (supports negative indices) to return a single row ``dict``.
        - Pass a ``slice`` or ``Iterable[int]`` (supports negative indices) to return either:
          - ``orient="columns"`` (default): ``dict[str, list[Any]]``
          - ``orient="rows"``: ``list[dict[str, Any]]``
        """
        if orient not in ("columns", "rows"):
            raise ValueError(f"orient must be 'columns' or 'rows', got {orient!r}")

        col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
        if columns is not None:
            active_names = self._active_columns_by_name()
            missing_cols = [c for c in col_names if c not in active_names]
            if missing_cols:
                raise KeyError(f"Column(s) {missing_cols!r} not found in snapshot {self.id!r}")
        total_len = int(self._view_entry(view)["total_selected_rows"]) if view is not None else self.total_rows

        single_scalar = isinstance(indices, (int, np.integer)) and not isinstance(indices, bool)
        if isinstance(indices, bool):
            raise TypeError(f"Row index must be an integer, got {type(indices).__name__}")
        if single_scalar:
            raw_i = int(indices)  # type: ignore[arg-type]
            idx_val = raw_i + total_len if raw_i < 0 else raw_i
            if idx_val < 0 or idx_val >= total_len:
                raise IndexError(f"Row index {raw_i} out of range [0, {total_len})")
            idx_list = [idx_val]
        elif isinstance(indices, slice):
            start, stop, step = indices.indices(total_len)
            idx_list = list(range(start, stop, step))
        else:
            idx_list = []
            for raw_i in indices:  # type: ignore[union-attr]
                if isinstance(raw_i, bool) or not isinstance(raw_i, (int, np.integer)):
                    raise TypeError(f"Row index must be an integer, got {type(raw_i).__name__}")
                iv = int(raw_i)
                if iv < 0:
                    iv += total_len
                if iv < 0 or iv >= total_len:
                    raise IndexError(f"Row index {raw_i} out of range [0, {total_len})")
                idx_list.append(iv)

        if not idx_list:
            return [] if orient == "rows" else {c: [] for c in col_names}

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
            self._prefetch_base_pages(wanted_by_page_dv.keys())
            base_rows_by_page_dv: dict[int, dict[str, int]] = {}
            entries_by_page_dv: dict[int, list[dict[str, Any]]] = {}
            for p_idx in wanted_by_page_dv:
                ents = self._load_base_page(p_idx)
                entries_by_page_dv[p_idx] = ents
                base_rows_by_page_dv[p_idx] = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in ents}
            self._prefetch_deletion_pages(wanted_by_page_dv.keys(), base_rows_by_page_dv)
            for p_idx, page_wanted in wanted_by_page_dv.items():
                entries = entries_by_page_dv[p_idx]
                dv_page = self._load_deletion_page_native(p_idx, base_rows_by_page_dv[p_idx])
                cursor = live_prefix[p_idx]
                chunk_live_offsets = [cursor]
                chunk_info: list[tuple[int, dict[str, Any], int]] = []
                for slot_idx, ent in enumerate(entries):
                    nrows = int(ent["num_rows"])
                    del_n = int(dv_page.chunk_count(ent["chunk_uuid_hex"])) if dv_page is not None else 0
                    live_n = nrows - del_n
                    if live_n <= 0:
                        continue
                    chunk_info.append((slot_idx, ent, del_n))
                    cursor += live_n
                    chunk_live_offsets.append(cursor)
                by_chunk_req: dict[int, list[tuple[int, int]]] = {}
                for g in page_wanted:
                    ci = bisect.bisect_right(chunk_live_offsets, g) - 1
                    by_chunk_req.setdefault(ci, []).append((g, g - chunk_live_offsets[ci]))
                for ci, pairs in by_chunk_req.items():
                    slot_idx, ent, del_n = chunk_info[ci]
                    if del_n == 0 or dv_page is None:
                        for g, rel in pairs:
                            pos_to_loc_dv[g] = (p_idx, slot_idx, ent, rel)
                    else:
                        # O(log N) RoaringBitmap::rank binary search per index — zero full bitmap materialization!
                        rel_arr = np.asarray([rel for _, rel in pairs], dtype=np.uint32)
                        phys_buf = dv_page.select_surviving_indices(
                            ent["chunk_uuid_hex"], int(ent["num_rows"]), rel_arr
                        )
                        phys_arr = np.frombuffer(phys_buf, dtype=np.uint32)
                        for (g, _), phys_r in zip(pairs, phys_arr):
                            pos_to_loc_dv[g] = (p_idx, slot_idx, ent, int(phys_r))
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
            # O(log P) page lookup + O(log C) chunk lookup via locally memoized cumulative offsets.
            grouped = {}
            page_offsets_local: dict[int, tuple[list[dict[str, Any]], list[int]]] = {}
            for out_pos, g in enumerate(idx_list):
                p_idx = bisect.bisect_right(prefix, g) - 1
                cached_po = page_offsets_local.get(p_idx)
                if cached_po is None:
                    cached_po = self._base_page_chunk_offsets(p_idx)
                    page_offsets_local[p_idx] = cached_po
                entries, chunk_offsets = cached_po
                rel = g - prefix[p_idx]
                slot_idx = bisect.bisect_right(chunk_offsets, rel) - 1
                ent = entries[slot_idx]
                grouped.setdefault((p_idx, slot_idx), []).append((out_pos, rel - chunk_offsets[slot_idx], ent))

        n_total = len(idx_list)
        result: dict[str, list[Any]] = {c: [None] * n_total for c in col_names}
        # Fast C-level scatter buffers for 1-D fixed-width NumPy columns; spilled to `result`
        # lazily if a later chunk produces a nullable list or mismatched dtype.
        np_accum: dict[str, np.ndarray] = {}
        np_disabled: set[str] = set()

        def _scatter_chunk(reqs: list[tuple[int, int, dict[str, Any]]], cols_chunk: dict[str, Any]) -> None:
            out_positions = [r[0] for r in reqs]
            out_pos_arr: np.ndarray | None = None
            for cname in col_names:
                vals = cols_chunk[cname]
                if isinstance(vals, np.ndarray):
                    if vals.ndim == 1 and vals.dtype != object and cname not in np_disabled:
                        acc = np_accum.get(cname)
                        if acc is None:
                            acc = np.empty(n_total, dtype=vals.dtype)
                            np_accum[cname] = acc
                        if acc.dtype == vals.dtype:
                            if out_pos_arr is None:
                                out_pos_arr = np.asarray(out_positions, dtype=np.intp)
                            acc[out_pos_arr] = vals
                            continue
                        # Rare dtype mismatch across chunks: spill existing values into result list.
                        result[cname] = acc.tolist()
                        del np_accum[cname]
                    elif cname in np_accum:
                        # Spill previously accumulated 1-D values before mixing with ndim != 1 / object array.
                        result[cname] = np_accum.pop(cname).tolist()
                    np_disabled.add(cname)
                    out_col = result[cname]
                    if vals.ndim == 1:
                        for out_pos, v in zip(out_positions, vals.tolist()):
                            out_col[out_pos] = v
                    else:
                        for out_pos, v in zip(out_positions, vals):
                            out_col[out_pos] = v
                else:
                    if cname in np_accum:
                        # Spill previously accumulated 1-D values before mixing with nullable list.
                        result[cname] = np_accum.pop(cname).tolist()
                    np_disabled.add(cname)
                    out_col = result[cname]
                    for out_pos, v in zip(out_positions, vals):
                        out_col[out_pos] = v.item() if isinstance(v, np.generic) else v

        def _finalize_result() -> dict[str, Any] | list[dict[str, Any]]:
            for cname, acc in np_accum.items():
                result[cname] = acc.tolist()
            if single_scalar:
                return {c: result[c][0] for c in col_names}
            if orient == "rows":
                return [{c: result[c][i] for c in col_names} for i in range(n_total)]
            return result

        sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
        if len(grouped) <= 1:
            for (p_idx, slot_idx), reqs in grouped.items():
                ent = reqs[0][2]
                local_rows = [r[1] for r in reqs]
                cols_chunk = self._read_chunk_columns(
                    p_idx, slot_idx, ent, col_names, local_row_indices=local_rows, sidecar_page_cache=sidecar_cache
                )
                _scatter_chunk(reqs, cols_chunk)
            return _finalize_result()

        # Multi-chunk take(): pre-warm sidecar pages and fan out chunk reads concurrently
        # (releases GIL in Rust for parallel NVMe pread / HTTP/2 S3/R2 range GETs).
        touched_pages = {p_idx for (p_idx, _) in grouped}
        self._prewarm_sidecar_pages(col_names, touched_pages, sidecar_cache)
        store = self._repo._get_store()
        max_w = 16 if not store.is_local() else min(16, max(4, os.cpu_count() or 4))
        workers = min(len(grouped), max_w)
        grouped_items = list(grouped.items())

        def _fetch_one(
            item: tuple[tuple[int, int], list[tuple[int, int, dict[str, Any]]]],
        ) -> tuple[list[tuple[int, int, dict[str, Any]]], dict[str, Any]]:
            (p_idx, slot_idx), reqs = item
            ent = reqs[0][2]
            local_rows = [r[1] for r in reqs]
            cols_chunk = self._read_chunk_columns(
                p_idx, slot_idx, ent, col_names, local_row_indices=local_rows, sidecar_page_cache=dict(sidecar_cache)
            )
            return reqs, cols_chunk

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for reqs, cols_chunk in pool.map(_fetch_one, grouped_items):
                _scatter_chunk(reqs, cols_chunk)
        return _finalize_result()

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
        pages = tuple(dict.fromkeys(page_indices))
        if not pages:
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
        store = self._repo._get_store()
        if not store.is_local() and hasattr(store, "get_many"):
            missing_sc: list[tuple[int, int, str, str, str]] = []
            for lid in needed_layers:
                layer = layers_by_id[lid]
                lname = str(layer["layer_name"])
                shashes = layer["sidecar_page_hashes"]
                for p_idx in pages:
                    k = (lid, p_idx)
                    if k in sidecar_page_cache:
                        continue
                    with self._lock():
                        cached = self._sidecar_page_cache.get((lname, p_idx))
                    if cached is not None:
                        sidecar_page_cache[k] = cached
                        continue
                    if p_idx >= len(shashes):
                        sidecar_page_cache[k] = []
                        continue
                    h_hex = _uuid_list_to_hex(shashes[p_idx])
                    if h_hex == _ZERO_HASH_HEX:
                        with self._lock():
                            self._sidecar_page_cache.setdefault((lname, p_idx), [])
                        sidecar_page_cache[k] = []
                        continue
                    missing_sc.append((lid, p_idx, lname, h_hex, f"sidecar_pages/{lname}/{h_hex}.ldm"))
            if len(missing_sc) > 1:
                fetched = store.get_many([rel for _, _, _, _, rel in missing_sc], 32)
                for (lid, p_idx, lname, h_hex, rel), raw in zip(missing_sc, fetched):
                    raw_b = bytes(raw)
                    actual = rs.ldv2_blake3_256_hex(raw_b)
                    if actual != h_hex:
                        raise VerificationError(f"BLAKE3-256 mismatch for {rel} (got {actual})")
                    kind, entries_json = rs.ldv2_decode_dir_page(raw_b)
                    if kind != "sidecar":
                        raise VerificationError(f"Expected sidecar LDPG at {rel}")
                    slots = json.loads(entries_json)
                    with self._lock():
                        slots = self._sidecar_page_cache.setdefault((lname, p_idx), slots)
                    sidecar_page_cache[(lid, p_idx)] = slots
        for lid in needed_layers:
            layer = layers_by_id[lid]
            for p_idx in pages:
                k = (lid, p_idx)
                if k not in sidecar_page_cache:
                    sidecar_page_cache[k] = self._load_sidecar_page(layer, p_idx)

    def head(
        self,
        n: int = 5,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        orient: str = "columns",
    ) -> Any:
        """Return the first ``n`` rows (supports optional ZoneMap-pruned ``where=`` and ``orient``)."""
        if orient not in ("columns", "rows"):
            raise ValueError(f"orient must be 'columns' or 'rows', got {orient!r}")
        n = max(0, int(n))
        col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
        active = self._active_columns_by_name()
        if columns is not None:
            missing_cols = [c for c in col_names if c not in active]
            if missing_cols:
                raise KeyError(f"Column(s) {missing_cols!r} not found in snapshot {self.id!r}")
        if view is not None:
            self._view_entry(view)
        if where is None:
            limit = min(n, int(self._view_entry(view)["total_selected_rows"]) if view is not None else self.total_rows)
            return self.take(list(range(limit)), columns=col_names, view=view, orient=orient)
        if not isinstance(where, ColumnExpr) and not callable(where):
            raise TypeError(f"where must be a ColumnExpr or callable, got {type(where).__name__!r}")
        if isinstance(where, ColumnExpr):
            missing_pred = [c for c in sorted(where.referenced_columns()) if c not in active]
            if missing_pred:
                raise KeyError(f"Column(s) {missing_pred!r} not found in snapshot {self.id!r}")
        if n == 0:
            return [] if orient == "rows" else {c: [] for c in col_names}
        if not col_names:
            if orient == "columns":
                return {}
            matched = 0
            probe_cols = self.columns[:1]
            if probe_cols:
                for batch in self.iter_batches(columns=probe_cols, view=view, where=where):
                    matched += len(batch[probe_cols[0]])
                    if matched >= n:
                        matched = n
                        break
            return [{} for _ in range(matched)]
        collected: dict[str, list[Any]] = {c: [] for c in col_names}
        remaining = n
        for batch in self.iter_batches(columns=col_names, view=view, where=where):
            b_len = len(batch[col_names[0]])
            take_k = min(remaining, b_len)
            for c in col_names:
                vals = batch[c]
                for i in range(take_k):
                    v = vals[i]
                    collected[c].append(v.item() if isinstance(v, np.generic) else v)
            remaining -= take_k
            if remaining <= 0:
                break
        if orient == "rows":
            nrows = len(collected[col_names[0]]) if col_names else 0
            return [{c: collected[c][i] for c in col_names} for i in range(nrows)]
        return collected

    def count(
        self,
        *,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
    ) -> int:
        """O(1) row count when ``where=None``, or ZoneMap-pruned predicate count when ``where`` is given."""
        if where is None:
            return int(self._view_entry(view)["total_selected_rows"]) if view is not None else self.total_rows
        if isinstance(where, ColumnExpr):
            pred_cols = sorted(where.referenced_columns())
            read_cols = pred_cols if pred_cols else (self.columns[:1] if self.columns else [])
        else:
            read_cols = self.columns
        if not read_cols:
            return 0
        total = 0
        first_c = read_cols[0]
        for batch in self.iter_batches(columns=read_cols, view=view, where=where):
            total += len(batch[first_c])
        return total

    def iter_batches(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        batch_size: int | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yields columnar batches `{col_name: np.ndarray | list}` per chunk (zero per-row dict overhead).

        Supports optional ZoneMap-pruned ``where=`` filtering (``ColumnExpr`` or callable) and
        fixed-size ``batch_size`` re-batching. Uses bounded deterministic sliding-window prefetching
        across chunks so NVMe page faults, decompression, and cloud S3/R2 range GETs overlap in parallel
        while always yielding chunks in exact manifest order.
        """
        if batch_size is not None and int(batch_size) <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size!r}")

        col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
        active = self._active_columns_by_name()
        if columns is not None:
            missing_cols = [c for c in col_names if c not in active]
            if missing_cols:
                raise KeyError(f"Column(s) {missing_cols!r} not found in snapshot {self.id!r}")
        if view is not None:
            self._view_entry(view)
        pred_is_expr = isinstance(where, ColumnExpr)
        if where is not None and not pred_is_expr and not callable(where):
            raise TypeError(f"where must be a ColumnExpr or callable, got {type(where).__name__!r}")
        if pred_is_expr:
            missing_pred = [c for c in sorted(where.referenced_columns()) if c not in active]  # type: ignore[union-attr]
            if missing_pred:
                raise KeyError(f"Column(s) {missing_pred!r} not found in snapshot {self.id!r}")

        read_cols = list(col_names)
        if pred_is_expr:
            for pc in sorted(where.referenced_columns()):  # type: ignore[union-attr]
                if pc not in read_cols:
                    read_cols.append(pc)
        elif where is not None and columns is not None:
            # Callable `where(batch)` may reference columns outside projected `columns=`.
            for c_all in self.columns:
                if c_all not in read_cols:
                    read_cols.append(c_all)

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
        zm_prune_fn: Any = None
        zm_active_cols: dict[str, dict[str, Any]] | None = None
        zm_res_map: dict[int, dict[str, Any]] | None = None
        zm_layers_by_id: dict[int, dict[str, Any]] | None = None
        zm_flid_to_base: dict[int, str] = {}
        zm_sc_flid_to_name: dict[int, dict[int, str]] = {}
        zm_ref_sc_layers: set[int] = set()
        zm_ref_cols: set[str] = set()
        if pred_is_expr:
            from litdata.ldv2.crud import _can_prune_chunk_for_expr, _prepare_zonemap_maps

            zm_prune_fn = _can_prune_chunk_for_expr
            zm_active_cols = self._active_columns_by_name()
            zm_res_map = self._resolution_by_logical_id()
            zm_layers_by_id = self._sidecar_layer_by_id()
            zm_ref_cols = where.referenced_columns()  # type: ignore[union-attr]
            zm_flid_to_base, zm_sc_flid_to_name, zm_ref_sc_layers = _prepare_zonemap_maps(
                zm_active_cols, zm_res_map, zm_ref_cols
            )

        def _iter_chunk_tasks() -> Iterator[
            tuple[
                int,
                int,
                dict[str, Any],
                list[int] | None,
                np.ndarray | None,
                dict[tuple[int, int], list[dict[str, Any] | None]],
            ]
        ]:
            for p_idx in range(num_pages):
                if v_entry is not None and _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                    continue
                entries = self._load_base_page(p_idx)
                v_chunks: dict[str, dict[str, Any]] | None = None
                dv_page: Any = None
                if v_entry is not None:
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    v_chunks = self._load_view_page(v_entry, p_idx, base_rows)
                elif has_dv:
                    base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    dv_page = self._load_deletion_page_native(p_idx, base_rows)
                sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                self._prewarm_sidecar_pages(read_cols, (p_idx,), sidecar_cache)
                # Copy prewarmed sidecar_cache per task so ThreadPoolExecutor workers never share a mutable dict.
                frozen_sc = dict(sidecar_cache)
                for slot_idx, ent in enumerate(entries):
                    if (
                        pred_is_expr
                        and zm_prune_fn is not None
                        and zm_prune_fn(
                            where,
                            p_idx,
                            slot_idx,
                            ent,
                            self,
                            zm_active_cols,
                            zm_res_map,
                            zm_layers_by_id,
                            zm_flid_to_base,
                            zm_sc_flid_to_name,
                            zm_ref_sc_layers,
                            zm_ref_cols,
                            sidecar_cache,
                        )
                    ):
                        continue
                    if v_chunks is not None:
                        vc = v_chunks.get(ent["chunk_uuid_hex"])
                        if vc is None:
                            continue
                        surviving = [int(r) for r in vc["rows"]]
                        if not surviving:
                            continue
                        nrows_v = int(ent["num_rows"])
                        if nrows_v > 0 and len(surviving) > nrows_v // 4:
                            yield (p_idx, slot_idx, ent, None, np.asarray(surviving, dtype=np.intp), dict(frozen_sc))
                        else:
                            yield (p_idx, slot_idx, ent, surviving, None, dict(frozen_sc))
                    else:
                        nrows = int(ent["num_rows"])
                        if nrows == 0:
                            continue
                        if dv_page is not None:
                            surv_buf = dv_page.chunk_surviving_rows_u32(ent["chunk_uuid_hex"], nrows)
                            if surv_buf is not None:
                                surv_arr = np.frombuffer(surv_buf, dtype=np.uint32)
                                if surv_arr.size == 0:
                                    continue
                                if surv_arr.size > nrows // 4:
                                    # Dense survival (>25%): full chunk read + NumPy slice beats random gather.
                                    yield (
                                        p_idx,
                                        slot_idx,
                                        ent,
                                        None,
                                        surv_arr.astype(np.intp, copy=True),
                                        dict(frozen_sc),
                                    )
                                else:
                                    yield (p_idx, slot_idx, ent, surv_arr.tolist(), None, dict(frozen_sc))
                                continue
                        yield (p_idx, slot_idx, ent, None, None, dict(frozen_sc))

        def _read_and_slice_chunk(
            p_idx: int,
            slot_idx: int,
            ent: dict[str, Any],
            local_rows: list[int] | None,
            post_slice: np.ndarray | None,
            sc_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
        ) -> dict[str, Any]:
            b = self._read_chunk_columns(
                p_idx,
                slot_idx,
                ent,
                read_cols,
                local_row_indices=local_rows,
                sidecar_page_cache=sc_cache,
            )
            if post_slice is not None:
                sliced: dict[str, Any] = {}
                for c, vals in b.items():
                    if isinstance(vals, np.ndarray):
                        sliced[c] = vals[post_slice]
                    else:
                        sliced[c] = [vals[int(i)] for i in post_slice]
                return sliced
            return b

        def _filter_chunk(batch: dict[str, Any]) -> dict[str, Any] | None:
            if where is None:
                return batch
            chunk_rows = len(next(iter(batch.values()))) if batch else 0
            if isinstance(where, ColumnExpr):
                raw_mask = eval_column_expr(where, batch, self._active_columns_by_name())
                mask = np.asarray(raw_mask, dtype=np.bool_)
            else:
                raw_mask = where(batch)
                mask = np.asarray(raw_mask, dtype=np.bool_)
            if mask.ndim != 1 or mask.shape[0] != chunk_rows:
                raise ValueError(
                    f"`where` predicate must return a 1-D boolean mask of length {chunk_rows}, got shape {mask.shape}"
                )
            if mask.size == 0 or not bool(mask.any()):
                return None
            if bool(mask.all()):
                return {c: batch[c] for c in col_names}
            idx_keep = np.flatnonzero(mask)
            filtered: dict[str, Any] = {}
            for c in col_names:
                vals = batch[c]
                if isinstance(vals, np.ndarray):
                    filtered[c] = vals[idx_keep]
                else:
                    filtered[c] = [vals[int(i)] for i in idx_keep]
            return filtered

        def _raw_batches() -> Iterator[dict[str, Any]]:
            if prefetch_workers <= 1 or self.total_chunks <= 1:
                for p_idx, slot_idx, ent, local_rows, post_slice, sidecar_cache in _iter_chunk_tasks():
                    b = _read_and_slice_chunk(p_idx, slot_idx, ent, local_rows, post_slice, sidecar_cache)
                    fb = _filter_chunk(b)
                    if fb is not None:
                        yield fb
                return

            task_iter = iter(_iter_chunk_tasks())
            if store.is_local():
                try:
                    first_task = next(task_iter)
                except StopIteration:
                    return
                t0 = time.perf_counter()
                b0 = _read_and_slice_chunk(*first_task)
                dt0 = time.perf_counter() - t0
                fb0 = _filter_chunk(b0)
                if fb0 is not None:
                    yield fb0
                # Hot tiny local projections (e.g. single scalar column < 150 us/chunk) run much
                # faster inline without spawning and joining an OS ThreadPoolExecutor; cold NVMe
                # faults or wide multi-MiB chunks (> 150 us) immediately fan out across workers.
                if dt0 < 0.00015 and self.total_chunks <= 256:
                    for p_idx, slot_idx, ent, local_rows, post_slice, sidecar_cache in task_iter:
                        b = _read_and_slice_chunk(p_idx, slot_idx, ent, local_rows, post_slice, sidecar_cache)
                        fb = _filter_chunk(b)
                        if fb is not None:
                            yield fb
                    return

            workers = min(prefetch_workers, max(1, self.total_chunks))
            pool = ThreadPoolExecutor(max_workers=workers)
            inflight: deque[Any] = deque()
            # Progressive slow-start avoids head-of-line NIC contention on chunk 0 (cutting remote
            # TTFB by ~10-20x) and prevents over-fetching when callers stop early, then ramps up to
            # full concurrency (1 -> 4 -> 16 -> workers) to saturate cloud bandwidth on full scans.
            window = 1 if not store.is_local() else min(4, workers)
            try:
                for p_idx, slot_idx, ent, local_rows, post_slice, sidecar_cache in task_iter:
                    inflight.append(
                        pool.submit(
                            _read_and_slice_chunk,
                            p_idx,
                            slot_idx,
                            ent,
                            local_rows,
                            post_slice,
                            sidecar_cache,
                        )
                    )
                    if len(inflight) >= window:
                        fb = _filter_chunk(inflight.popleft().result())
                        if fb is not None:
                            yield fb
                        if window < workers:
                            window = min(workers, window * 4)
                while inflight:
                    fb = _filter_chunk(inflight.popleft().result())
                    if fb is not None:
                        yield fb
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

        if batch_size is None:
            yield from _raw_batches()
            return

        bs = int(batch_size)
        buf_cols: dict[str, list[Any]] = {c: [] for c in col_names}
        buf_len = 0

        def _concat_col(parts: list[Any]) -> Any:
            if len(parts) == 1:
                return parts[0]
            if all(isinstance(p, np.ndarray) for p in parts):
                try:
                    return np.concatenate(parts, axis=0)
                except ValueError:
                    pass
            flat: list[Any] = []
            for p in parts:
                if isinstance(p, np.ndarray):
                    if p.ndim > 1:
                        flat.extend(p[i] for i in range(len(p)))
                    else:
                        flat.extend(p.tolist())
                else:
                    flat.extend(p)
            return flat

        for b in _raw_batches():
            if not col_names:
                continue
            b_n = len(b[col_names[0]])
            if b_n == 0:
                continue
            for c in col_names:
                buf_cols[c].append(b[c])
            buf_len += b_n
            if buf_len >= bs:
                merged = {c: _concat_col(buf_cols[c]) for c in col_names}
                pos = 0
                while pos + bs <= buf_len:
                    yield {c: merged[c][pos : pos + bs] for c in col_names}
                    pos += bs
                if pos < buf_len:
                    buf_cols = {c: [merged[c][pos:]] for c in col_names}
                    buf_len -= pos
                else:
                    buf_cols = {c: [] for c in col_names}
                    buf_len = 0
        if buf_len > 0:
            yield {c: _concat_col(buf_cols[c]) for c in col_names}

    def iter_rows(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield individual row dicts ``{col_name: value}`` with optional column projection and ``where=`` filtering."""
        col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
        active = self._active_columns_by_name()
        if columns is not None:
            missing_cols = [c for c in col_names if c not in active]
            if missing_cols:
                raise KeyError(f"Column(s) {missing_cols!r} not found in snapshot {self.id!r}")
        if view is not None:
            self._view_entry(view)
        if not col_names:
            n_empty = self.count(view=view, where=where)
            for _ in range(n_empty):
                yield {}
            return
        first_c = col_names[0]
        for batch in self.iter_batches(columns=col_names, view=view, where=where, prefetch=prefetch):
            n = len(batch[first_c])
            for i in range(n):
                row: dict[str, Any] = {}
                for c in col_names:
                    v = batch[c][i]
                    row[c] = v.item() if isinstance(v, np.generic) else v
                yield row

    def to_list(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Materialize rows as ``list[dict[str, Any]]`` (optionally filtered and capped by ``limit``)."""
        if limit is not None:
            return self.head(limit, columns=columns, view=view, where=where, orient="rows")
        return list(self.iter_rows(columns=columns, view=view, where=where))

    def to_arrow(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        """Reads projected columns into a zero-copy ``pyarrow.Table`` (avoiding per-row Python string/bytes objects)."""
        import pyarrow as pa

        col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
        store = self._repo._get_store()
        active = self._active_columns_by_name()
        if columns is not None:
            missing_cols = [c for c in col_names if c not in active]
            if missing_cols:
                raise KeyError(f"Column(s) {missing_cols!r} not found in snapshot {self.id!r}")
        res_map = self._resolution_by_logical_id()
        all_base_only = all(
            cname in active and int(res_map[int(active[cname]["logical_column_id"])]["layer_id"]) == 0
            for cname in col_names
        )

        def _pa_type_for_elem(tid: int) -> Any:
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
            if tid in (
                TYPE_FP8_E4M3FN,
                TYPE_FP8_E5M2,
                TYPE_FP8_E4M3FNUZ,
                TYPE_FP8_E5M2FNUZ,
                TYPE_FP8_E8M0,
                TYPE_INT4,
                TYPE_UINT4,
                TYPE_FP4_E2M1,
            ):
                return pa.uint8()
            if tid == TYPE_BLOB_REF:
                return pa.struct(
                    [
                        ("uri_id", pa.uint32()),
                        ("version_id_idx", pa.uint32()),
                        ("byte_off", pa.uint64()),
                        ("byte_len", pa.uint64()),
                        ("etag_hint64", pa.uint64()),
                        ("media_flags", pa.uint16()),
                        ("content_type_id", pa.uint16()),
                        ("blake3_64", pa.uint64()),
                    ]
                )
            if tid == TYPE_VIDEO_SEGMENT:
                return pa.struct(
                    [
                        ("uri_id", pa.uint32()),
                        ("init_segment_id", pa.uint32()),
                        ("media_byte_off", pa.uint64()),
                        ("media_byte_len", pa.uint32()),
                        ("flags", pa.uint16()),
                        ("decode_start_dts_us", pa.int64()),
                        ("requested_pts_start_us", pa.int64()),
                        ("requested_pts_end_us", pa.int64()),
                        ("codec_fourcc", pa.list_(pa.uint8(), 4)),
                        ("version_id_idx", pa.uint32()),
                        ("etag_hint64", pa.uint64()),
                    ]
                )
            if tid == TYPE_U16:
                return pa.uint16()
            if tid == TYPE_U32:
                return pa.uint32()
            if tid == TYPE_U64:
                return pa.uint64()
            if tid == TYPE_F16:
                return pa.float16()
            if tid in (TYPE_F32, TYPE_BF16):
                return pa.float32()
            if tid == TYPE_F64:
                return pa.float64()
            if tid == TYPE_UTF8:
                return pa.large_string()
            if tid == TYPE_BINARY:
                return pa.large_binary()
            if tid == TYPE_TIMESTAMP_US:
                return pa.timestamp("us")
            if tid == TYPE_TIMESTAMP_NS:
                return pa.timestamp("ns")
            return None

        def _pa_type_for_col(c_meta: dict[str, Any]) -> Any:
            tid = int(c_meta["logical_type_id"])
            if tid == TYPE_FIXED_TENSOR:
                ed = int(c_meta.get("elem_dtype_id", 0))
                et = _pa_type_for_elem(ed)
                shape = [int(d) for d in (c_meta.get("shape") or [])]
                if et is not None and shape:
                    stride = 1
                    for d in shape:
                        stride *= d
                    if ed in (TYPE_INT4, TYPE_UINT4, TYPE_FP4_E2M1):
                        stride = (stride + 1) // 2
                    return pa.list_(et, stride)
                return None
            if tid == TYPE_VAR_TENSOR:
                ed = int(c_meta.get("elem_dtype_id", 0))
                et = _pa_type_for_elem(ed)
                shape = [int(d) for d in (c_meta.get("shape") or [])]
                depth = 1 if ed in (TYPE_INT4, TYPE_UINT4, TYPE_FP4_E2M1) else max(1, len(shape))
                if et is not None:
                    t: Any = et
                    for _ in range(depth):
                        t = pa.list_(t)
                    return t
                return None
            if tid == TYPE_LIST:
                ed = int(c_meta.get("elem_dtype_id", 0))
                et = _pa_type_for_elem(ed)
                depth = max(1, int(c_meta.get("list_depth", 1) or 1))
                if et is not None:
                    t = et
                    for _ in range(depth):
                        t = pa.list_(t)
                    return t
                return None
            if tid == TYPE_TEMPORAL_ARRAY:
                return pa.list_(pa.large_binary())
            if tid in (
                TYPE_FP8_E4M3FN,
                TYPE_FP8_E5M2,
                TYPE_FP8_E4M3FNUZ,
                TYPE_FP8_E5M2FNUZ,
                TYPE_FP8_E8M0,
            ):
                return pa.float32()
            return _pa_type_for_elem(tid)

        def _col_val_to_arrow(val: Any, c_meta: dict[str, Any]) -> Any:
            tid = int(c_meta["logical_type_id"])
            pt = _pa_type_for_col(c_meta)
            if tid == TYPE_VAR_TENSOR:
                # Never emit FixedSizeListArray for VarTensor (even on 1-row/uniform chunks);
                # convert 1-D and N-D arrays to nested variable-length Arrow lists!
                elems = [None if x is None else (x.tolist() if isinstance(x, np.ndarray) else x) for x in val]
                if pt is not None:
                    return pa.array(elems, type=pt)
                return pa.array(elems)
            if tid == TYPE_FIXED_TENSOR:
                shape = [int(d) for d in (c_meta.get("shape") or [])]
                stride = 1
                for d in shape:
                    stride *= d
                ed = int(c_meta.get("elem_dtype_id", 0))
                if ed in (TYPE_INT4, TYPE_UINT4, TYPE_FP4_E2M1) and stride > 0:
                    stride = (stride + 1) // 2
                if isinstance(val, np.ndarray) and val.ndim > 1 and val.dtype != object:
                    et = _pa_type_for_elem(ed)
                    flat = pa.array(val.reshape(-1), type=et) if et is not None else pa.array(val.reshape(-1))
                    return pa.FixedSizeListArray.from_arrays(flat, int(np.prod(val.shape[1:])))
                # Nullable FixedTensor (list of ndarrays / None, or object array): build FixedSizeListArray with mask!
                elems = list(val)
                n_rows = len(elems)
                et = _pa_type_for_elem(ed)
                if stride > 0 and et is not None:
                    np_dt = TYPE_ID_TO_NP_DTYPE.get(ed)
                    if np_dt is None and ed == TYPE_BF16:
                        np_dt = np.dtype(np.float32)
                    elif np_dt is None and ed in (
                        TYPE_FP8_E4M3FN,
                        TYPE_FP8_E5M2,
                        TYPE_FP8_E4M3FNUZ,
                        TYPE_FP8_E5M2FNUZ,
                        TYPE_FP8_E8M0,
                        TYPE_INT4,
                        TYPE_UINT4,
                        TYPE_FP4_E2M1,
                    ):
                        np_dt = np.dtype(np.uint8)
                    if np_dt is not None:
                        flat_arr = np.zeros((n_rows, stride), dtype=np_dt)
                        null_mask = np.zeros(n_rows, dtype=np.bool_)
                        for idx_r, cell in enumerate(elems):
                            if cell is None:
                                null_mask[idx_r] = True
                            else:
                                flat_arr[idx_r] = np.asarray(cell, dtype=np_dt).reshape(-1)
                        flat_pa = pa.array(flat_arr.reshape(-1), type=et)
                        mask_pa = pa.array(null_mask, type=pa.bool_()) if bool(null_mask.any()) else None
                        return pa.FixedSizeListArray.from_arrays(flat_pa, stride, mask=mask_pa)
            if isinstance(val, np.ndarray) and val.ndim > 1 and val.dtype != object:
                flat = pa.array(val.reshape(-1))
                return pa.FixedSizeListArray.from_arrays(flat, int(np.prod(val.shape[1:])))
            if isinstance(val, list) and pt is not None and all(x is None for x in val):
                return pa.nulls(len(val), type=pt)
            if pt is not None:
                try:
                    return pa.array(val, type=pt)
                except Exception:  # noqa: S110
                    pass
            return pa.array(val)

        def _raw_col_to_arrow(raw_col: dict[str, Any], c_meta: dict[str, Any]) -> Any:
            target_tid = int(c_meta["logical_type_id"])
            if raw_col.get("kind") == "varlen_buf":
                n = int(raw_col["num_rows"])
                if target_tid in (TYPE_UTF8, TYPE_BINARY):
                    dt = pa.large_string() if target_tid == TYPE_UTF8 else pa.large_binary()
                    v_raw = raw_col.get("validity_bitmap")
                    v_buf = pa.py_buffer(v_raw) if v_raw is not None else None
                    o_buf = pa.py_buffer(raw_col["offsets_buf"])
                    d_buf = pa.py_buffer(raw_col["data_buf"])
                    return pa.Array.from_buffers(
                        dt, n, [v_buf, o_buf, d_buf], null_count=int(raw_col.get("null_count", 0))
                    )
                # All-null placeholder chunk packed as empty varlen -> emit typed Arrow nulls matching schema!
                if int(raw_col.get("null_count", 0)) == n:
                    pt = _pa_type_for_col(c_meta)
                    if pt is not None:
                        return pa.nulls(n, type=pt)
                    return _col_val_to_arrow([None] * n, c_meta)
                target_ed = int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
                return _col_val_to_arrow(decode_rust_column(raw_col, target_tid, target_ed), c_meta)
            target_ed = int(c_meta["elem_dtype_id"]) if target_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
            val = decode_rust_column(raw_col, target_tid, target_ed)
            return _col_val_to_arrow(val, c_meta)

        col_pa_types = {c: _pa_type_for_col(active[c]) for c in col_names}

        if store.is_local() and view is None and where is None and all_base_only and not self._has_active_deletions():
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
                return pa.table(
                    {
                        c: pa.array([], type=col_pa_types[c]) if col_pa_types[c] is not None else pa.array([])
                        for c in col_names
                    }
                )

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

        # Fallback for remote / sidecar / view / DV / filtered snapshots via concurrent iter_batches
        col_chunks: dict[str, list[Any]] = {c: [] for c in col_names}
        for batch in self.iter_batches(columns=col_names, view=view, where=where, prefetch=prefetch):
            for c in col_names:
                col_chunks[c].append(_col_val_to_arrow(batch[c], active[c]))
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

    def to_pandas(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        """Materialize the snapshot (or a filtered/projected slice) as a ``pandas.DataFrame``."""
        import pandas as pd

        try:
            return self.to_arrow(columns=columns, view=view, where=where, prefetch=prefetch).to_pandas()
        except ImportError:
            col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
            rows = list(self.iter_rows(columns=col_names, view=view, where=where, prefetch=prefetch))
            return pd.DataFrame(rows, columns=col_names)

    def to_polars(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        """Materialize the snapshot (or a filtered/projected slice) as a ``polars.DataFrame``."""
        import polars as pl

        try:
            return pl.from_arrow(self.to_arrow(columns=columns, view=view, where=where, prefetch=prefetch))
        except ImportError:
            col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
            cols_acc: dict[str, list[Any]] = {c: [] for c in col_names}
            for batch in self.iter_batches(columns=col_names, view=view, where=where, prefetch=prefetch):
                for c in col_names:
                    vals = batch[c]
                    cols_acc[c].extend(vals.tolist() if isinstance(vals, np.ndarray) else vals)
            return pl.DataFrame(cols_acc)

    def stats(self, *, columns: list[str] | None = None) -> dict[str, dict[str, Any]]:
        """O(page-metadata) per-column min/max/null statistics from LDV2 directory ZoneMaps (zero chunk reads)."""
        col_names = list(dict.fromkeys(columns)) if columns is not None else self.columns
        active = self._active_columns_by_name()
        res_map = self._resolution_by_logical_id()
        schema = self.schema
        num_pages = len(self._root["base_pages"]["page_hashes"])

        # Pre-load base pages, sidecar pages (including fallback layers), and deletion bitmaps once
        base_pages = [self._load_base_page(p) for p in range(num_pages)]
        sc_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
        self._prewarm_sidecar_pages(col_names, range(num_pages), sc_cache)
        del_by_chunk: dict[str, set[int]] = {}
        if self._has_active_deletions():
            for p_idx in range(num_pages):
                base_rows = {ent["chunk_uuid_hex"]: int(ent.get("num_rows", 0)) for ent in base_pages[p_idx]}
                del_by_chunk.update(self._load_deletion_page(p_idx, base_rows))

        out: dict[str, dict[str, Any]] = {}
        for cname in col_names:
            c_meta = active.get(cname)
            if c_meta is None:
                raise KeyError(f"Column {cname!r} not found in snapshot {self.id!r}")
            lcid = int(c_meta["logical_column_id"])
            tid = int(c_meta["logical_type_id"])
            res = res_map.get(lcid, {})
            lid = int(res.get("layer_id", 0))
            flid = int(res.get("file_local_column_id", lcid))
            has_fb = (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
            fb_lid = int(res.get("fallback_layer_id", 0))
            fb_flid = int(res.get("fallback_file_local_column_id", flid))
            has_def = (int(c_meta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0
            col_schema = schema[cname]

            min_val: Any = None
            max_val: Any = None
            has_nulls = False
            saw_sparse = False
            saw_missing_zm = False

            for p_idx in range(num_pages):
                entries = base_pages[p_idx]
                sc_slots = sc_cache.get((lid, p_idx), []) if lid > 0 else []
                fb_slots = sc_cache.get((fb_lid, p_idx), []) if (has_fb and fb_lid > 0) else []
                for slot_idx, ent in enumerate(entries):
                    nrows = int(ent.get("num_rows", 0))
                    if nrows == 0:
                        continue
                    del_bm = del_by_chunk.get(ent["chunk_uuid_hex"])
                    if del_bm is not None and len(del_bm) >= nrows:
                        # Entire chunk is soft-deleted — skip its ZoneMap contribution!
                        continue
                    zm_list: list[dict[str, Any]] | None = None
                    target_flid = flid
                    if lid == 0:
                        zm_list = ent.get("zone_maps") or []
                    elif slot_idx < len(sc_slots) and sc_slots[slot_idx] is not None:
                        slot = sc_slots[slot_idx]
                        assert slot is not None
                        if (int(slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                            saw_sparse = True
                            continue
                        zm_list = slot.get("zone_maps") or []
                    elif has_fb and fb_lid == 0:
                        # Fallback to base layer ZoneMap!
                        zm_list = ent.get("zone_maps") or []
                        target_flid = fb_flid
                    elif has_fb and fb_lid > 0:
                        if slot_idx < len(fb_slots) and fb_slots[slot_idx] is not None:
                            fb_slot = fb_slots[slot_idx]
                            assert fb_slot is not None
                            if (int(fb_slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                                saw_sparse = True
                                continue
                            zm_list = fb_slot.get("zone_maps") or []
                            target_flid = fb_flid
                        else:
                            saw_missing_zm = True
                            continue
                    elif has_def:
                        # Missing sidecar slot with schema default -> fold default scalar into min/max!
                        dv = decode_default_value_bytes(c_meta, 1)[0]
                        if isinstance(dv, np.generic):
                            dv = dv.item()
                        if dv is None:
                            has_nulls = True
                        elif tid == TYPE_BOOL or isinstance(dv, bool):
                            bval = bool(dv)
                            if min_val is None or bval < bool(min_val):
                                min_val = bval
                            if max_val is None or bval > bool(max_val):
                                max_val = bval
                        elif isinstance(dv, (int, float)) and not (isinstance(dv, float) and math.isnan(dv)):
                            if min_val is None or dv < min_val:
                                min_val = dv
                            if max_val is None or dv > max_val:
                                max_val = dv
                        continue
                    else:
                        # Non-overlay sidecar missing slot without default -> rows read as None!
                        has_nulls = True
                        continue

                    found_zm = False
                    for zm in zm_list:
                        if int(zm.get("column_id", -1)) != target_flid:
                            continue
                        found_zm = True
                        zflags = int(zm.get("flags", 0))
                        if bool(zm.get("has_nulls", False)) or (zflags & 3) != 0:
                            has_nulls = True
                        if (zflags & 2) != 0:
                            # ZM_FLAG_ALL_NULL: min/max bytes are zero placeholders.
                            break
                        min_b = bytes(zm.get("min", zm.get("min_bytes", ())) or b"")
                        max_b = bytes(zm.get("max", zm.get("max_bytes", ())) or b"")
                        phys_tid = int(zm.get("physical_type_id", tid))
                        if min_b and max_b:
                            lo = _decode_zone_scalar(phys_tid, min_b)
                            hi = _decode_zone_scalar(phys_tid, max_b)
                            if lo is None or hi is None:
                                saw_missing_zm = True
                            else:
                                if tid == TYPE_BOOL:
                                    lo = bool(lo)
                                    hi = bool(hi)
                                if not (isinstance(lo, float) and math.isnan(lo)) and (min_val is None or lo < min_val):
                                    min_val = lo
                                if not (isinstance(hi, float) and math.isnan(hi)) and (max_val is None or hi > max_val):
                                    max_val = hi
                        else:
                            saw_missing_zm = True
                        break
                    if not found_zm:
                        saw_missing_zm = True

            # Conservative null-presence bound when sparse overlays or non-ZoneMapped types (varlen/list/tensor) exist.
            if (saw_sparse or saw_missing_zm) and col_schema.nullable:
                has_nulls = True

            out[cname] = {
                "dtype": col_schema.dtype,
                "nullable": col_schema.nullable,
                "layer": col_schema.layer,
                "min": None if (saw_sparse or saw_missing_zm) else min_val,
                "max": None if (saw_sparse or saw_missing_zm) else max_val,
                "has_nulls": has_nulls,
            }
        return out

    def info(self) -> str:
        """Return a human-readable summary of this snapshot (rows, chunks, size, views, schema)."""
        b = self.total_bytes
        if b >= 1024**3:
            size_s = f"{b / (1024**3):.2f} GB"
        elif b >= 1024**2:
            size_s = f"{b / (1024**2):.2f} MB"
        elif b >= 1024:
            size_s = f"{b / 1024:.1f} KB"
        else:
            size_s = f"{b} B"

        row_line = f"{self.total_rows:,}"
        if self.deleted_rows > 0:
            row_line += f" ({self.deleted_rows:,} soft-deleted, {self.physical_rows:,} physical)"

        lines = [
            f"Snapshot: {self.id} (seq={self.seq})",
            f"Rows:     {row_line}",
            f"Chunks:   {self.total_chunks:,} ({size_s})",
        ]
        if self.views:
            view_summaries = [f"{v} ({self.view_rows(v):,} rows)" for v in self.views]
            lines.append(f"Views:    {', '.join(view_summaries)}")
        if self.sidecar_layers:
            lines.append(f"Sidecars: {', '.join(self.sidecar_layers)}")
        if self.message:
            lines.append(f"Message:  {self.message}")
        lines.append("Schema:")
        for line in self.schema.to_table().splitlines():
            lines.append(f"  {line}")
        return "\n".join(lines)

    @staticmethod
    def _merge_image_decoder_serializers(
        serializers: dict[str, Any] | None,
        *,
        image_size: int | tuple[int, int] | None,
        image_mode: Literal["rrc", "center", "full"] | None,
        image_layout: Literal["HWC", "CHW"] | None,
    ) -> dict[str, Any] | None:
        eff_serializers = dict(serializers) if serializers is not None else None
        if image_size is not None or image_mode is not None or image_layout is not None:
            from litdata.streaming.decoders import FusedJPEGDecoder

            dec = FusedJPEGDecoder(
                output_size=image_size,
                mode=image_mode or "full",
                layout=image_layout or "CHW",
            )
            if eff_serializers is None:
                eff_serializers = {}
            if "jpeg" not in eff_serializers and "jpg" not in eff_serializers:
                eff_serializers["jpeg"] = dec
            eff_serializers.setdefault("image", dec)
        return eff_serializers

    def stream(
        self,
        *,
        columns: Sequence[str] | None = None,
        view: str | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        subsample: float = 1.0,
        allow_pickle: bool = False,
        image_size: int | tuple[int, int] | None = None,
        image_mode: Literal["rrc", "center", "full"] | None = None,
        image_layout: Literal["HWC", "CHW"] | None = None,
    ) -> Ldv2StreamingDataset:
        """Create a PyTorch-ready ``Ldv2StreamingDataset`` over this snapshot.

        JPEG columns decode automatically via ``FusedJPEGDecoder`` (native full resolution by default).
        Pass ``image_size=(H, W)`` (or ``image_size=224``) and optionally ``image_mode="full"`` /
        ``"center"`` / ``"rrc"`` and ``image_layout="CHW"`` / ``"HWC"`` to enable fused
        libjpeg-turbo DCT-scale + resize decoding without manually constructing a decoder.
        """
        eff_serializers = self._merge_image_decoder_serializers(
            serializers, image_size=image_size, image_mode=image_mode, image_layout=image_layout
        )

        from litdata.ldv2.stream import _build_ldv2_streaming_dataset_cls

        cls = _build_ldv2_streaming_dataset_cls()
        return cls(
            self._repo,
            snapshot_id=self.id,
            columns=list(columns) if columns is not None else None,
            view=view,
            shuffle=shuffle,
            seed=seed,
            leases=leases,
            subsample=subsample,
            item_loader=item_loader,
            allow_pickle=allow_pickle,
            transform=transform,
            serializers=eff_serializers,
        )

    def dataloader(
        self,
        *,
        batch_size: int = 32,
        num_workers: int = 0,
        shuffle: bool = False,
        columns: list[str] | None = None,
        view: str | None = None,
        seed: int = 42,
        leases: str | bool = "auto",
        drop_last: bool = False,
        collate_fn: Any = None,
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        subsample: float = 1.0,
        allow_pickle: bool = False,
        image_size: int | tuple[int, int] | None = None,
        image_mode: Literal["rrc", "center", "full"] | None = None,
        image_layout: Literal["HWC", "CHW"] | None = None,
        **dataloader_kwargs: Any,
    ) -> Any:
        """Create a ``StreamingDataLoader`` directly from this snapshot in one call."""
        from litdata.streaming.dataloader import StreamingDataLoader
        from litdata.streaming.dataset import StreamingDataset

        eff_serializers = self._merge_image_decoder_serializers(
            serializers, image_size=image_size, image_mode=image_mode, image_layout=image_layout
        )

        ds = StreamingDataset(
            self,
            columns=columns,
            view=view,
            shuffle=shuffle,
            seed=seed,
            leases=leases,
            subsample=subsample,
            item_loader=item_loader,
            allow_pickle=allow_pickle,
            transform=transform,
            serializers=eff_serializers,
        )
        return StreamingDataLoader(
            ds,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=drop_last,
            collate_fn=collate_fn,
            **dataloader_kwargs,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Snapshot):
            return NotImplemented
        return self.id == other.id and self.seq == other.seq and self._repo.uri == other._repo.uri

    def __hash__(self) -> int:
        return hash((self._repo.uri, self.id, self.seq))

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

    @property
    def schema(self) -> Schema:
        return self.snapshot().schema

    @property
    def columns(self) -> list[str]:
        return self.snapshot().columns

    @property
    def total_rows(self) -> int:
        return self.snapshot().total_rows

    @property
    def deleted_rows(self) -> int:
        return self.snapshot().deleted_rows

    @property
    def physical_rows(self) -> int:
        return self.snapshot().physical_rows

    @property
    def total_chunks(self) -> int:
        return self.snapshot().total_chunks

    @property
    def total_bytes(self) -> int:
        return self.snapshot().total_bytes

    @property
    def views(self) -> list[str]:
        return self.snapshot().views

    @property
    def sidecar_layers(self) -> list[str]:
        return self.snapshot().sidecar_layers

    def view_info(self, name: str) -> dict[str, Any]:
        return self.snapshot().view_info(name)

    def view_rows(self, name: str) -> int:
        return self.snapshot().view_rows(name)

    def view(self, name: str, *, columns: Sequence[str] | None = None) -> SnapshotView:
        return self.snapshot().view(name, columns=columns)

    def __len__(self) -> int:
        return self.total_rows

    def __getitem__(self, key: Any) -> Any:
        return self.snapshot()[key]

    def take(
        self,
        indices: int | slice | Iterable[int],
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        orient: str = "columns",
    ) -> Any:
        return self.snapshot().take(indices, columns=columns, view=view, orient=orient)

    def head(
        self,
        n: int = 5,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        orient: str = "columns",
    ) -> Any:
        return self.snapshot().head(n, columns=columns, view=view, where=where, orient=orient)

    def count(
        self,
        *,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
    ) -> int:
        return self.snapshot().count(view=view, where=where)

    def iter_batches(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        batch_size: int | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        return self.snapshot().iter_batches(
            columns=columns, view=view, where=where, batch_size=batch_size, prefetch=prefetch
        )

    def iter_rows(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        return self.snapshot().iter_rows(columns=columns, view=view, where=where, prefetch=prefetch)

    def to_list(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.snapshot().to_list(columns=columns, view=view, where=where, limit=limit)

    def to_arrow(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        return self.snapshot().to_arrow(columns=columns, view=view, where=where, prefetch=prefetch)

    def to_pandas(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        return self.snapshot().to_pandas(columns=columns, view=view, where=where, prefetch=prefetch)

    def to_polars(
        self,
        *,
        columns: list[str] | None = None,
        view: str | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        return self.snapshot().to_polars(columns=columns, view=view, where=where, prefetch=prefetch)

    def stats(self, *, columns: list[str] | None = None) -> dict[str, dict[str, Any]]:
        return self.snapshot().stats(columns=columns)

    def info(self) -> str:
        return f"Tag:      {self.name}\n" + self.snapshot().info()

    def stream(
        self,
        *,
        columns: Sequence[str] | None = None,
        view: str | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        subsample: float = 1.0,
        allow_pickle: bool = False,
        image_size: int | tuple[int, int] | None = None,
        image_mode: Literal["rrc", "center", "full"] | None = None,
        image_layout: Literal["HWC", "CHW"] | None = None,
    ) -> Ldv2StreamingDataset:
        return self.snapshot().stream(
            columns=columns,
            view=view,
            shuffle=shuffle,
            seed=seed,
            leases=leases,
            transform=transform,
            serializers=serializers,
            item_loader=item_loader,
            subsample=subsample,
            allow_pickle=allow_pickle,
            image_size=image_size,
            image_mode=image_mode,
            image_layout=image_layout,
        )

    def dataloader(
        self,
        *,
        batch_size: int = 32,
        num_workers: int = 0,
        shuffle: bool = False,
        columns: list[str] | None = None,
        view: str | None = None,
        seed: int = 42,
        leases: str | bool = "auto",
        drop_last: bool = False,
        collate_fn: Any = None,
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        subsample: float = 1.0,
        allow_pickle: bool = False,
        image_size: int | tuple[int, int] | None = None,
        image_mode: Literal["rrc", "center", "full"] | None = None,
        image_layout: Literal["HWC", "CHW"] | None = None,
        **dataloader_kwargs: Any,
    ) -> Any:
        return self.snapshot().dataloader(
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            columns=columns,
            view=view,
            seed=seed,
            leases=leases,
            drop_last=drop_last,
            collate_fn=collate_fn,
            transform=transform,
            serializers=serializers,
            item_loader=item_loader,
            subsample=subsample,
            allow_pickle=allow_pickle,
            image_size=image_size,
            image_mode=image_mode,
            image_layout=image_layout,
            **dataloader_kwargs,
        )

    def __repr__(self) -> str:
        return f"Tag(name={self.name!r}, snapshot_id={self.snapshot_id!r})"


def _normalize_view_columns(
    available: Sequence[str],
    columns: Sequence[str] | str | None,
) -> list[str] | None:
    if columns is None:
        return None
    col_list = [columns] if isinstance(columns, str) else [str(c) for c in columns]
    if not col_list:
        raise ValueError("columns must be a non-empty sequence of column names")
    col_list = list(dict.fromkeys(col_list))
    available_set = set(available)
    missing = [c for c in col_list if c not in available_set]
    if missing:
        raise KeyError(f"Column(s) {missing!r} not found (available: {list(available)})")
    return col_list


class DatasetView:
    """Base handle for a named LDV2 selection view usable directly in ``Pipeline.from_dataset`` / ``from_mixture``."""

    name: str
    _columns: list[str] | None = None

    def snapshot(self) -> Snapshot:
        raise NotImplementedError

    def _resolve_columns(self, columns: Sequence[str] | None) -> list[str] | None:
        if columns is not None:
            return list(columns)
        if self._columns is not None:
            return list(self._columns)
        return None

    @property
    def schema(self) -> Schema:
        full = self.snapshot().schema
        if self._columns is None:
            return full
        return Schema([full[c] for c in self._columns if c in full])

    @property
    def columns(self) -> list[str]:
        if self._columns is not None:
            return list(self._columns)
        return self.snapshot().columns

    def select(self, columns: Sequence[str] | str) -> DatasetView:
        """Return a new view handle projected to ``columns``."""
        raise NotImplementedError

    @property
    def total_rows(self) -> int:
        return self.snapshot().view_rows(self.name)

    def info(self) -> dict[str, Any]:
        return self.snapshot().view_info(self.name)

    def __len__(self) -> int:
        return self.total_rows

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self.iter_rows()

    def __getitem__(self, key: Any) -> Any:
        """Data-first indexing for view rows, slices, and projected columns.

        - ``view[0]`` / ``view[-1]`` -> single row ``dict``
        - ``view[10:20]`` -> ``list[dict]`` of rows
        - ``view[[0, 5, 9]]`` -> ``list[dict]`` of rows
        - ``view["col"]`` -> ``list`` of all values in column ``"col"``
        - ``view[["col1", "col2"]]`` -> columnar ``dict[str, list]`` projection
        """
        snap = self.snapshot()
        proj_cols = self._resolve_columns(None)
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return snap.take(int(key), columns=proj_cols, view=self.name)
        if isinstance(key, slice):
            start, stop, step = key.indices(snap.view_rows(self.name))
            return snap.take(range(start, stop, step), columns=proj_cols, view=self.name, orient="rows")
        available = list(self._columns) if self._columns is not None else snap.columns
        if isinstance(key, str):
            if key not in available:
                raise KeyError(f"Column {key!r} not found in view {self.name!r} (available: {available})")
            out: list[Any] = []
            for batch in snap.iter_batches(columns=[key], view=self.name):
                vals = batch[key]
                if isinstance(vals, np.ndarray):
                    out.extend(v.item() if isinstance(v, np.generic) else v for v in vals)
                else:
                    out.extend(vals)
            return out
        if isinstance(key, (list, tuple, np.ndarray)):
            items = list(key)
            if not items:
                return []
            if all(isinstance(x, str) for x in items):
                cols = list(dict.fromkeys(items))
                missing = [c for c in cols if c not in available]
                if missing:
                    raise KeyError(f"Columns {missing!r} not found in view {self.name!r}")
                proj: dict[str, list[Any]] = {c: [] for c in cols}
                for batch in snap.iter_batches(columns=cols, view=self.name):
                    for c in cols:
                        vals = batch[c]
                        if isinstance(vals, np.ndarray):
                            proj[c].extend(v.item() if isinstance(v, np.generic) else v for v in vals)
                        else:
                            proj[c].extend(vals)
                return proj
            if all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in items):
                return snap.take([int(x) for x in items], columns=proj_cols, view=self.name, orient="rows")
        raise TypeError(
            f"Unsupported index key type {type(key).__name__!r}; expected int, slice, str, list[int], or list[str]"
        )

    def take(
        self,
        indices: int | slice | Iterable[int],
        *,
        columns: Sequence[str] | None = None,
        orient: str = "columns",
    ) -> Any:
        return self.snapshot().take(indices, columns=self._resolve_columns(columns), view=self.name, orient=orient)

    def head(
        self,
        n: int = 5,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        orient: str = "columns",
    ) -> Any:
        return self.snapshot().head(
            n, columns=self._resolve_columns(columns), view=self.name, where=where, orient=orient
        )

    def count(
        self,
        *,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
    ) -> int:
        return self.snapshot().count(view=self.name, where=where)

    def iter_batches(
        self,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        batch_size: int | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        return self.snapshot().iter_batches(
            columns=self._resolve_columns(columns),
            view=self.name,
            where=where,
            batch_size=batch_size,
            prefetch=prefetch,
        )

    def iter_rows(
        self,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        return self.snapshot().iter_rows(
            columns=self._resolve_columns(columns), view=self.name, where=where, prefetch=prefetch
        )

    def to_list(
        self,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.snapshot().to_list(columns=self._resolve_columns(columns), view=self.name, where=where, limit=limit)

    def to_arrow(
        self,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        return self.snapshot().to_arrow(
            columns=self._resolve_columns(columns), view=self.name, where=where, prefetch=prefetch
        )

    def to_pandas(
        self,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        return self.snapshot().to_pandas(
            columns=self._resolve_columns(columns), view=self.name, where=where, prefetch=prefetch
        )

    def to_polars(
        self,
        *,
        columns: Sequence[str] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        prefetch: int | None = None,
    ) -> Any:
        return self.snapshot().to_polars(
            columns=self._resolve_columns(columns), view=self.name, where=where, prefetch=prefetch
        )

    def stream(
        self,
        *,
        columns: Sequence[str] | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        subsample: float = 1.0,
        allow_pickle: bool = False,
        image_size: int | tuple[int, int] | None = None,
        image_mode: Literal["rrc", "center", "full"] | None = None,
        image_layout: Literal["HWC", "CHW"] | None = None,
    ) -> Ldv2StreamingDataset:
        return self.snapshot().stream(
            columns=self._resolve_columns(columns),
            view=self.name,
            shuffle=shuffle,
            seed=seed,
            leases=leases,
            transform=transform,
            serializers=serializers,
            item_loader=item_loader,
            subsample=subsample,
            allow_pickle=allow_pickle,
            image_size=image_size,
            image_mode=image_mode,
            image_layout=image_layout,
        )

    def dataloader(
        self,
        *,
        batch_size: int = 32,
        num_workers: int = 0,
        shuffle: bool = False,
        columns: Sequence[str] | None = None,
        seed: int = 42,
        leases: str | bool = "auto",
        drop_last: bool = False,
        collate_fn: Any = None,
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        subsample: float = 1.0,
        allow_pickle: bool = False,
        image_size: int | tuple[int, int] | None = None,
        image_mode: Literal["rrc", "center", "full"] | None = None,
        image_layout: Literal["HWC", "CHW"] | None = None,
        **dataloader_kwargs: Any,
    ) -> Any:
        return self.snapshot().dataloader(
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            columns=self._resolve_columns(columns),
            view=self.name,
            seed=seed,
            leases=leases,
            drop_last=drop_last,
            collate_fn=collate_fn,
            transform=transform,
            serializers=serializers,
            item_loader=item_loader,
            subsample=subsample,
            allow_pickle=allow_pickle,
            image_size=image_size,
            image_mode=image_mode,
            image_layout=image_layout,
            **dataloader_kwargs,
        )


class SnapshotView(DatasetView):
    """Lightweight immutable handle bound to one selection view on a pinned :class:`Snapshot`."""

    def __init__(
        self,
        snapshot: Snapshot,
        name: str,
        *,
        columns: Sequence[str] | None = None,
    ) -> None:
        self._snapshot = snapshot
        self.name = str(name)
        self._columns = _normalize_view_columns(snapshot.columns, columns) if columns is not None else None

    def snapshot(self) -> Snapshot:
        return self._snapshot

    def select(self, columns: Sequence[str] | str) -> SnapshotView:
        """Return a new :class:`SnapshotView` projected to ``columns``."""
        proj = _normalize_view_columns(self.columns, columns)
        return SnapshotView(self._snapshot, self.name, columns=proj)

    def __repr__(self) -> str:
        if self._columns is not None:
            return f"SnapshotView(name={self.name!r}, snapshot_id={self._snapshot.id!r}, columns={self._columns!r})"
        return f"SnapshotView(name={self.name!r}, snapshot_id={self._snapshot.id!r})"
