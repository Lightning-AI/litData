# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Mutable ``Branch`` and atomic metadata ``Transaction`` handles for LDV2 repositories."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from litdata.ldv2._helpers import (
    _ZERO_HASH,
    _ZERO_HASH_HEX,
    _hex_to_uuid_list,
    _merge_group_layouts_json,
    _merge_schema_descs,
    _uuid_list_to_hex,
    rs,
)
from litdata.ldv2._ingest import normalize_ingest_source, parse_byte_size, parse_compression
from litdata.ldv2.exceptions import (
    ConcurrentCommitConflictError,
    SchemaEvolutionError,
    ViewExistsError,
)
from litdata.ldv2.leases import ReaderLease, WriterLease
from litdata.ldv2.merge import _compute_three_way_merge
from litdata.ldv2.snapshot import DatasetView, Snapshot, Tag, _normalize_view_columns
from litdata.ldv2.types import (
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
    TYPE_FIXED_TENSOR,
    TYPE_ID_TO_NP_DTYPE,
    TYPE_ID_TO_TORCH_DTYPE,
    TYPE_LIST,
    TYPE_NAME_TO_ID,
    TYPE_VAR_TENSOR,
    ColumnExpr,
    Schema,
    column_expr_from_json,
    column_expr_to_json,
    default_value_to_zone_map,
    eval_column_expr,
    infer_and_pack_columns,
    rename_column_expr,
    validate_ref_name,
)

if TYPE_CHECKING:
    from litdata.ldv2.repo import DatasetRepo
    from litdata.ldv2.stream import Ldv2StreamingDataset


class Transaction:
    """Batches multiple metadata and/or CRUD mutations into ONE atomic `LDSM` snapshot commit on `__exit__`.

    Supports both zero-copy metadata ops (``rename_columns``, ``drop_columns``, ``cast_columns``)
    and data mutations (``update``, ``delete``, ``upsert``, ``append``). If an exception is raised
    inside the ``with`` block, nothing is committed.
    """

    def __init__(
        self,
        branch: Branch,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        *,
        key_id: int | None = None,
        strategy: str = "auto",
        max_workers: int | None = None,
    ) -> None:
        if strategy not in ("auto", "overlay", "dv", "rewrite"):
            raise ValueError(
                f"Unknown transaction strategy {strategy!r}; expected 'auto', 'overlay', 'dv', or 'rewrite'"
            )
        self._branch = branch
        self._message = message
        self._author = author
        self._metadata = metadata or {}
        self._key_id = key_id
        self._strategy = strategy
        self._max_workers = max_workers
        self._ops: list[tuple[str, Any]] = []
        self._has_data_ops = False
        self.committed_snapshot: Snapshot | None = None

    @property
    def snapshot(self) -> Snapshot | None:
        """The committed ``Snapshot`` after the transaction exits cleanly (``None`` before exit or on abort)."""
        return self.committed_snapshot

    def rename_columns(self, mapping: dict[str, str]) -> Transaction:
        self._ops.append(("rename", dict(mapping)))
        return self

    def drop_columns(self, names: list[str] | Iterable[str]) -> Transaction:
        self._ops.append(("drop", list(names)))
        return self

    def cast_columns(self, mapping: dict[str, str | int]) -> Transaction:
        self._ops.append(("cast", dict(mapping)))
        return self

    def drop_view(self, name: str, *, missing_ok: bool = False) -> Transaction:
        self._ops.append(("drop_view", {"name": str(name), "missing_ok": bool(missing_ok)}))
        return self

    def update(
        self,
        updates: Any,
        *,
        indices: Iterable[int] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        on: str | None = None,
        input_columns: list[str] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str | None = None,
    ) -> Transaction:
        if sum(x is not None for x in (indices, where, on)) > 1:
            raise ValueError("Cannot specify more than one of `indices=`, `on=`, and `where=` in transaction.update()")
        eff_strategy = strategy if strategy is not None else ("auto" if self._strategy == "dv" else self._strategy)
        if eff_strategy not in ("auto", "overlay", "rewrite"):
            raise ValueError(f"Unknown update strategy {eff_strategy!r}; expected 'auto', 'overlay', or 'rewrite'")
        eff_updates: Any = (
            list(updates)
            if (on is not None and not isinstance(updates, Mapping) and not callable(updates))
            else updates
        )
        self._has_data_ops = True
        self._ops.append(
            (
                "update",
                {
                    "updates": eff_updates,
                    "indices": list(indices) if indices is not None else None,
                    "where": where,
                    "on": on,
                    "input_columns": input_columns,
                    "codecs": codecs,
                    "strategy": eff_strategy,
                },
            )
        )
        return self

    def delete(
        self,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        *,
        indices: Iterable[int] | None = None,
        on: str | None = None,
        keys: Iterable[Any] | None = None,
        input_columns: list[str] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str | None = None,
    ) -> Transaction:
        if where is not None and not isinstance(where, ColumnExpr) and not callable(where):
            raise TypeError(
                f"transaction.delete() `where` must be a ColumnExpr or callable, got {type(where).__name__!r} "
                "(pass row positions via `indices=...`)"
            )
        modes = sum(x is not None for x in (indices, where, on))
        if modes != 1:
            raise ValueError("transaction.delete() requires exactly one of `where`, `indices=`, or `on=`")
        if on is not None and keys is None:
            raise ValueError("transaction.delete(on=...) requires `keys=...`")
        if on is None and keys is not None:
            raise ValueError("transaction.delete(keys=...) requires `on=...`")
        eff_strategy = strategy if strategy is not None else ("auto" if self._strategy == "overlay" else self._strategy)
        if eff_strategy not in ("auto", "dv", "rewrite"):
            raise ValueError(f"Unknown delete strategy {eff_strategy!r}; expected 'auto', 'dv', or 'rewrite'")
        self._has_data_ops = True
        self._ops.append(
            (
                "delete",
                {
                    "indices": list(indices) if indices is not None else None,
                    "where": where,
                    "on": on,
                    "keys": list(keys) if keys is not None else None,
                    "input_columns": input_columns,
                    "codecs": codecs,
                    "strategy": eff_strategy,
                },
            )
        )
        return self

    def upsert(
        self,
        records: Iterable[dict[str, Any]],
        *,
        on: str,
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str | None = None,
        allow_new_columns: bool = False,
    ) -> Transaction:
        eff_strategy = strategy if strategy is not None else ("auto" if self._strategy == "dv" else self._strategy)
        if eff_strategy not in ("auto", "overlay", "rewrite"):
            raise ValueError(f"Unknown upsert strategy {eff_strategy!r}; expected 'auto', 'overlay', or 'rewrite'")
        self._has_data_ops = True
        self._ops.append(
            (
                "upsert",
                {
                    "records": [dict(r) if isinstance(r, Mapping) else r for r in records],
                    "on": on,
                    "chunk_size": chunk_size,
                    "chunk_bytes": parse_byte_size(chunk_bytes),
                    "codecs": codecs,
                    "strategy": eff_strategy,
                    "allow_new_columns": bool(allow_new_columns),
                },
            )
        )
        return self

    def append(
        self,
        records: Any,
        *,
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        allow_new_columns: bool = False,
    ) -> Transaction:
        default_codec = parse_compression(compression)
        eff_recs_iter, is_col, ingest_state = normalize_ingest_source(records)
        if is_col:
            mat_recs: list[dict[str, Any]] = []
            for batch in eff_recs_iter:
                if not batch:
                    continue
                if not isinstance(batch, Mapping):
                    raise TypeError(f"Columnar batch must be a mapping, got {type(batch).__name__}")
                keys = list(batch.keys())
                lengths: dict[str, int] = {}
                for bk in keys:
                    bv = batch[bk]
                    if isinstance(bv, np.ndarray) and bv.ndim == 0:
                        raise ValueError(f"Column {bk!r} in columnar batch cannot be a 0-D array")
                    if isinstance(bv, (str, bytes, bytearray, memoryview)) or not hasattr(bv, "__len__"):
                        raise TypeError(f"Column {bk!r} in columnar batch must be a sized sequence/array")
                    lengths[bk] = len(bv)
                if len(set(lengths.values())) > 1:
                    raise ValueError(f"Columnar batch columns have mismatched lengths: {lengths}")
                n_b = lengths[keys[0]]
                for i in range(n_b):
                    mat_recs.append({k: batch[k][i] for k in keys})
        else:
            mat_recs = [dict(r) if isinstance(r, Mapping) else r for r in eff_recs_iter]
        eff_codecs = dict(codecs) if codecs is not None else None
        if default_codec is not None:
            col_names = {k for r in mat_recs if isinstance(r, Mapping) for k in r}
            eff_codecs = {c: (eff_codecs or {}).get(c, default_codec) for c in col_names}
        self._has_data_ops = True
        self._ops.append(
            (
                "append",
                {
                    "records": mat_recs,
                    "chunk_size": chunk_size,
                    "chunk_bytes": parse_byte_size(chunk_bytes),
                    "codecs": eff_codecs,
                    "ingest_state": ingest_state,
                    "allow_new_columns": bool(allow_new_columns),
                },
            )
        )
        return self

    def __enter__(self) -> Transaction:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None or not self._ops:
            return
        if not self._has_data_ops:
            self.committed_snapshot = self._branch._apply_metadata_ops(
                self._ops,
                message=self._message,
                author=self._author,
                metadata=self._metadata,
                key_id=self._key_id,
            )
            return
        from litdata.ldv2._crud_rust import execute_transaction

        self.committed_snapshot = execute_transaction(
            self._branch,
            self._ops,
            message=self._message,
            author=self._author,
            metadata=self._metadata,
            key_id=self._key_id,
            strategy=self._strategy,
            max_workers=self._max_workers,
        )


def _apply_metadata_op_to_root(
    new_root: dict[str, Any],
    op_kind: str,
    arg: Any,
    orig_name_by_uuid: dict[str, str],
    cast_updates: list[tuple[str, str, str, int]],
) -> bool:
    """Applies a single metadata op (`rename`, `drop`, `cast`) directly to `new_root`.

    Shared by both `Branch._apply_metadata_ops` and mixed data+metadata `Transaction`s so
    simultaneous rename swaps, tensor `elem_dtype_id` casts, missing-column checks, and
    `pytree_spec_json` torch dtype updates behave identically everywhere.
    """
    cols = new_root["schema"]["columns"]
    changed = False
    if op_kind == "rename":
        active_names = {c["name"] for c in cols if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0}
        if len(set(arg.values())) != len(arg):
            raise SchemaEvolutionError(f"Duplicate rename target column names in {arg!r}")
        remaining_active = active_names - set(arg.keys())
        for old_n, new_n in arg.items():
            if old_n not in active_names:
                raise SchemaEvolutionError(f"Cannot rename missing column {old_n!r}")
            if new_n in remaining_active:
                raise SchemaEvolutionError(f"Rename target {new_n!r} already exists")
        for c in cols:
            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] in arg and c["name"] != arg[c["name"]]:
                c["name"] = arg[c["name"]]
                changed = True
        if changed:
            for v in new_root.get("selection_views", []):
                p_json = str(v.get("predicate_expr_json") or "")
                if p_json:
                    try:
                        renamed_expr = rename_column_expr(column_expr_from_json(p_json), arg)
                        new_p_json = column_expr_to_json(renamed_expr)
                        if new_p_json != p_json:
                            v["predicate_expr_json"] = new_p_json
                            v["predicate_desc"] = repr(renamed_expr)
                    except (KeyError, TypeError, ValueError):
                        v["stale"] = True
                w_json = str(v.get("weights_expr_json") or "")
                if w_json:
                    try:
                        renamed_w = rename_column_expr(column_expr_from_json(w_json), arg)
                        v["weights_expr_json"] = column_expr_to_json(renamed_w)
                    except (KeyError, TypeError, ValueError):
                        v["stale"] = True
    elif op_kind == "drop":
        for target in arg:
            found = False
            for c in cols:
                if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] == target:
                    c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
                    found = True
                    changed = True
                    break
            if not found:
                raise SchemaEvolutionError(f"Cannot drop missing column {target!r}")
        remaining_active_cols = {c["name"]: c for c in cols if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0}
        if not remaining_active_cols:
            raise SchemaEvolutionError("Cannot drop all active columns from a dataset")
        res_by_lcid = {int(r["logical_column_id"]): r for r in new_root.get("resolution", [])}
        remaining_base, _ = _base_column_layout(remaining_active_cols, res_by_lcid)
        if not remaining_base:
            raise SchemaEvolutionError(
                "Cannot drop the last base-layer column while sidecar columns remain; "
                "run compact(fold_sidecars=True) first"
            )
        dropped_set = set(arg)
        for v in new_root.get("selection_views", []):
            for expr_key in ("predicate_expr_json", "weights_expr_json"):
                e_json = str(v.get(expr_key) or "")
                if e_json:
                    try:
                        if column_expr_from_json(e_json).referenced_columns() & dropped_set:
                            v["stale"] = True
                    except (KeyError, TypeError, ValueError):
                        v["stale"] = True
    elif op_kind == "cast":
        for col_name, target_spec in arg.items():
            if isinstance(target_spec, str):
                key = target_spec.lower()
                if key not in TYPE_NAME_TO_ID:
                    raise SchemaEvolutionError(f"Unknown target type {target_spec!r} for column {col_name!r}")
                target_tid = TYPE_NAME_TO_ID[key]
            else:
                target_tid = int(target_spec)
            found = False
            for c in cols:
                if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] == col_name:
                    found = True
                    cur_tid = int(c["logical_type_id"])
                    if cur_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR):
                        cur_ed = int(c["elem_dtype_id"])
                        if target_tid != cur_ed and target_tid not in SAFE_WIDENINGS.get(cur_ed, set()):
                            raise SchemaEvolutionError(
                                f"Unsafe/narrowing cast on tensor column {col_name!r}: {cur_ed} -> {target_tid}"
                            )
                        if cur_ed != target_tid:
                            if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and c.get(
                                "default_value_bytes"
                            ):
                                from litdata.ldv2.types import decode_default_value_bytes

                                old_dv = decode_default_value_bytes(c, 1)[0]
                                c["elem_dtype_id"] = target_tid
                                new_dt = TYPE_ID_TO_NP_DTYPE.get(target_tid)
                                if new_dt is not None:
                                    c["default_value_bytes"] = list(np.asarray(old_dv, dtype=new_dt).tobytes())
                            else:
                                c["elem_dtype_id"] = target_tid
                            changed = True
                    else:
                        if target_tid != cur_tid and target_tid not in SAFE_WIDENINGS.get(cur_tid, set()):
                            raise SchemaEvolutionError(
                                f"Unsafe/narrowing cast on column {col_name!r}: {cur_tid} -> {target_tid}"
                            )
                        if cur_tid != target_tid:
                            if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and c.get(
                                "default_value_bytes"
                            ):
                                from litdata.ldv2.types import decode_default_value_bytes

                                old_dv = decode_default_value_bytes(c, 1)[0]
                                c["logical_type_id"] = target_tid
                                new_dt = TYPE_ID_TO_NP_DTYPE.get(target_tid)
                                if new_dt is not None:
                                    c["default_value_bytes"] = list(np.asarray(old_dv, dtype=new_dt).tobytes())
                            else:
                                c["logical_type_id"] = target_tid
                            changed = True
                    cu_hex = _uuid_list_to_hex(c["column_uuid"]) if "column_uuid" in c else ""
                    orig_cname = orig_name_by_uuid.get(cu_hex, col_name)
                    cast_updates.append((col_name, orig_cname, cu_hex, target_tid))
                    break
            if not found:
                raise SchemaEvolutionError(f"Cannot cast missing column {col_name!r}")
    elif op_kind == "drop_view":
        vname = str(arg["name"])
        missing_ok = bool(arg.get("missing_ok", False))
        views_list = list(new_root.get("selection_views", []))
        kept = [v for v in views_list if v.get("view_name") != vname]
        if len(kept) == len(views_list):
            if not missing_ok:
                raise KeyError(f"Selection view {vname!r} not found")
        else:
            new_root["selection_views"] = kept
            changed = True
    return changed


def _apply_pytree_cast_updates(
    new_root: dict[str, Any],
    cast_updates: list[tuple[str, str, str, int]],
    orig_active_names: set[str],
) -> None:
    pt_raw = new_root["schema"].get("pytree_spec_json", "") or ""
    if not (cast_updates and pt_raw and pt_raw != "{}"):
        return
    pt_doc = json.loads(pt_raw)
    if not isinstance(pt_doc, dict):
        return
    pt_changed = False
    col_codecs = pt_doc.get("col_codecs")
    col_codecs_by_uuid = pt_doc.get("col_codecs_by_uuid")
    for cname, orig_cname, cu_hex, new_tid in cast_updates:
        torch_dt = TYPE_ID_TO_TORCH_DTYPE.get(new_tid)
        if torch_dt is None:
            continue
        if isinstance(col_codecs_by_uuid, dict) and cu_hex and cu_hex in col_codecs_by_uuid:
            c_ent = col_codecs_by_uuid[cu_hex]
            if isinstance(c_ent, dict) and c_ent.get("kind") == "torch" and c_ent.get("dtype") != torch_dt:
                col_codecs_by_uuid[cu_hex] = {**c_ent, "dtype": torch_dt}
                pt_changed = True
        if isinstance(col_codecs, dict):
            if orig_cname in col_codecs:
                c_ent = col_codecs[orig_cname]
                if isinstance(c_ent, dict) and c_ent.get("kind") == "torch" and c_ent.get("dtype") != torch_dt:
                    col_codecs[orig_cname] = {**c_ent, "dtype": torch_dt}
                    pt_changed = True
            elif cname != orig_cname and cname in col_codecs and cname not in orig_active_names:
                c_ent = col_codecs[cname]
                if isinstance(c_ent, dict) and c_ent.get("kind") == "torch" and c_ent.get("dtype") != torch_dt:
                    col_codecs[cname] = {**c_ent, "dtype": torch_dt}
                    pt_changed = True
    if pt_changed:
        new_root["schema"]["pytree_spec_json"] = json.dumps(pt_doc, separators=(",", ":"), sort_keys=True)


def _base_column_layout(
    active_cols: dict[str, dict[str, Any]], res_map: dict[int, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Returns ``(base_schema_by_name, col_ids)`` including base columns currently overlaid by a sidecar."""
    base_schema_by_name: dict[str, dict[str, Any]] = {}
    col_ids: dict[str, int] = {}
    for name, c in active_cols.items():
        r = res_map[int(c["logical_column_id"])]
        lid = int(r["layer_id"])
        if lid == 0:
            base_schema_by_name[name] = c
            col_ids[name] = int(r["file_local_column_id"])
        elif (int(r.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(r.get("fallback_layer_id", 0)) == 0:
            base_schema_by_name[name] = c
            col_ids[name] = int(r.get("fallback_file_local_column_id", 0))
    return base_schema_by_name, col_ids


def _topo_sort_views(views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Topologically orders selection views so every ``parent_view`` precedes its children."""
    by_name = {str(v["view_name"]): v for v in views}
    ordered: list[dict[str, Any]] = []
    state: dict[str, int] = {}

    def _visit(name: str) -> None:
        st = state.get(name, 0)
        if st == 2 or st == 1:
            return
        state[name] = 1
        v = by_name[name]
        parent = str(v.get("parent_view") or "")
        if parent and parent in by_name:
            _visit(parent)
        state[name] = 2
        ordered.append(v)

    for v in views:
        _visit(str(v["view_name"]))
    return ordered


def _evaluate_view_page(
    snap: Snapshot,
    view_name: str,
    p_idx: int,
    *,
    where: ColumnExpr | Callable[[dict[str, Any]], Any],
    weights: ColumnExpr | Callable[[dict[str, Any]], Any] | None,
    req_col_list: list[str],
    parent_v_entry: dict[str, Any] | None,
    has_dels: bool,
    flid_to_base: dict[int, str],
    sc_flid_to_name: dict[tuple[int, int], str],
    ref_sc_layers: set[int],
    layers_by_id: dict[int, dict[str, Any]],
    active_cols: dict[str, dict[str, Any]],
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]],
    max_workers: int | None,
    new_ca_keys: list[str],
    input_columns: list[str] | None = None,
    pending_puts: list[tuple[str, bytes, bool]] | None = None,
) -> tuple[list[int], int, float]:
    """Evaluates one page of a selection view and writes its `.lds` page (or returns `_ZERO_HASH`)."""
    page_entries = snap._load_base_page(p_idx)
    bmap = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries}
    del_map_page = snap._load_deletion_page(p_idx, bmap) if has_dels else {}
    res_by_lcid = {int(r["logical_column_id"]): r for r in snap._root.get("resolution", [])}
    for cname in req_col_list:
        cmeta = active_cols.get(cname)
        if cmeta is None:
            continue
        r_ent = res_by_lcid.get(int(cmeta["logical_column_id"]))
        if r_ent is None:
            continue
        for r_lid in (int(r_ent["layer_id"]), int(r_ent.get("fallback_layer_id", 0))):
            if r_lid > 0 and (r_lid, p_idx) not in sidecar_cache:
                layer = layers_by_id.get(r_lid)
                if layer is not None:
                    sidecar_cache[(r_lid, p_idx)] = snap._load_sidecar_page(layer, p_idx)
    parent_rows_by_chunk: dict[str, set[int]] | None = None
    if parent_v_entry is not None:
        p_chunks = snap._load_view_page(parent_v_entry, p_idx, bmap)
        if not p_chunks:
            return _ZERO_HASH, 0, 0.0
        parent_rows_by_chunk = {c_uuid: {int(r) for r in info.get("rows") or []} for c_uuid, info in p_chunks.items()}

    eval_tasks: list[tuple[int, dict[str, Any], set[int] | None, set[int] | None]] = []
    for slot_idx, ent in enumerate(page_entries):
        nrows = int(ent["num_rows"])
        if nrows == 0:
            continue
        c_uuid = str(ent["chunk_uuid_hex"])
        del_rows_set = del_map_page.get(c_uuid)
        if del_rows_set and len(del_rows_set) >= nrows:
            continue
        parent_rows_set = None
        if parent_rows_by_chunk is not None:
            parent_rows_set = parent_rows_by_chunk.get(c_uuid)
            if not parent_rows_set:
                continue
        if isinstance(where, ColumnExpr):
            zm_by_name: dict[str, dict[str, Any]] = {}
            for zm in ent.get("zone_maps", []):
                cname = flid_to_base.get(int(zm["column_id"]))
                if cname is not None:
                    zm_by_name[cname] = zm
            for sc_lid in ref_sc_layers:
                ck = (sc_lid, p_idx)
                if ck not in sidecar_cache:
                    sidecar_cache[ck] = snap._load_sidecar_page(layers_by_id[sc_lid], p_idx)
                sc_slots = sidecar_cache[ck]
                sc_ent = sc_slots[slot_idx] if slot_idx < len(sc_slots) else None
                if sc_ent is not None:
                    if (int(sc_ent.get("file_flags", 0)) & FLAG_SPARSE_PATCH) == 0:
                        for zm in sc_ent.get("zone_maps", []):
                            sname = sc_flid_to_name.get((sc_lid, int(zm["column_id"])))
                            if sname is not None:
                                zm_by_name[sname] = zm
                else:
                    for (lid_k, _flid_k), sname in sc_flid_to_name.items():
                        if lid_k == sc_lid:
                            cmeta = active_cols[sname]
                            if (int(cmeta["flags"]) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and cmeta.get(
                                "default_value_bytes"
                            ):
                                def_zm = default_value_to_zone_map(cmeta)
                                if def_zm is not None:
                                    zm_by_name[sname] = def_zm
            if zm_by_name and where.zone_map_can_prune(zm_by_name, rs.ldv2_zone_map_can_prune):
                continue
        eval_tasks.append((slot_idx, ent, del_rows_set, parent_rows_set))

    has_weights = weights is not None

    def _eval_view_chunk(
        task: tuple[int, dict[str, Any], set[int] | None, set[int] | None],
    ) -> tuple[dict[str, Any], float] | None:
        t_slot, t_ent, t_del, t_par = task
        t_nrows = int(t_ent["num_rows"])
        batch = snap._read_chunk_columns(p_idx, t_slot, t_ent, req_col_list, sidecar_page_cache=sidecar_cache)
        mask = (
            np.asarray(eval_column_expr(where, batch, active_cols), dtype=np.bool_)
            if isinstance(where, ColumnExpr)
            else np.asarray(where(batch), dtype=np.bool_)
        )
        if mask.ndim != 1 or len(mask) != t_nrows:
            raise ValueError(f"create_view `where` mask must be 1-D with length {t_nrows}, got shape {mask.shape}")
        surv_idx = np.flatnonzero(mask).astype(np.uint32).tolist()
        if t_del:
            surv_idx = [r for r in surv_idx if r not in t_del]
        if t_par is not None:
            surv_idx = [r for r in surv_idx if r in t_par]
        if not surv_idx:
            return None
        chunk_w: list[float] | None = None
        w_sum_local = float(len(surv_idx))
        if weights is not None:
            if isinstance(weights, ColumnExpr):
                w_raw = eval_column_expr(weights, batch, active_cols)
            else:
                try:
                    w_raw = weights(batch)
                except KeyError as exc:
                    if not input_columns:
                        raise ValueError(
                            f"Custom callable `weights=` accessed column {exc} not referenced by "
                            "`where=`; pass explicit `input_columns=[...]`"
                        ) from exc
                    raise
            w_arr = np.asarray(w_raw, dtype=np.float32)
            if w_arr.ndim != 1 or len(w_arr) != t_nrows:
                raise ValueError(f"create_view `weights` must be 1-D with length {t_nrows}, got shape {w_arr.shape}")
            w_sel = w_arr[surv_idx]
            if np.any(~np.isfinite(w_sel)) or np.any(w_sel < 0.0):
                raise ValueError("LDSV weights must be finite and >= 0.0")
            chunk_w = [float(x) for x in w_sel.tolist()]
            w_sum_local = float(np.sum(w_sel, dtype=np.float64))
        return ({"chunk_uuid_hex": t_ent["chunk_uuid_hex"], "rows": surv_idx, "weights": chunk_w}, w_sum_local)

    surviving_chunks: list[dict[str, Any]] = []
    page_selected = 0
    page_weight_sum = 0.0
    view_workers = max(1, int(max_workers)) if max_workers is not None else min(8, max(1, os.cpu_count() or 1))
    if (
        len(eval_tasks) > 1
        and view_workers > 1
        and isinstance(where, ColumnExpr)
        and (weights is None or isinstance(weights, ColumnExpr))
    ):
        with ThreadPoolExecutor(max_workers=min(view_workers, len(eval_tasks))) as vpool:
            eval_results = list(vpool.map(_eval_view_chunk, eval_tasks))
    else:
        eval_results = [_eval_view_chunk(t) for t in eval_tasks]
    for res_item in eval_results:
        if res_item is None:
            continue
        sc_doc, w_sum_local = res_item
        page_selected += len(sc_doc["rows"])
        page_weight_sum += w_sum_local
        surviving_chunks.append(sc_doc)

    if not surviving_chunks:
        return _ZERO_HASH, 0, 0.0
    if not has_weights:
        w_codec = LDSV_WEIGHTS_F32
    else:
        first_w: float | None = None
        all_uniform = True
        for sc in surviving_chunks:
            for wv in sc["weights"] or []:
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
    if pending_puts is not None:
        pending_puts.append((vp_path, ldsv_bytes, False))
    else:
        snap._repo._get_store().put(vp_path, ldsv_bytes, False)
        new_ca_keys.append(vp_path)
    return _hex_to_uuid_list(ldsv_hash_hex), page_selected, page_weight_sum


def _refresh_views_in_root(
    repo: DatasetRepo,
    new_root: dict[str, Any],
    *,
    page_indices: set[int] | None,
    modified_cols: set[str] | None,
    new_ca_keys: list[str],
    max_workers: int | None = None,
    view_names: set[str] | None = None,
    force_all_pages: bool = False,
    strict_named: bool = False,
    mark_callable_stale: bool = True,
) -> bool:
    """Incrementally refreshes declarative selection views on `new_root` in-place.

    - Views backed by a serialized :class:`ColumnExpr` (``predicate_expr_json``) are re-evaluated
      only on ``page_indices`` (or all pages when ``force_all_pages``/``stale``/``page_indices is None``)
      and skipped in O(1) when ``modified_cols`` is disjoint from their referenced columns.
    - Custom-callable views (no ``predicate_expr_json``) are flagged ``stale = True`` whenever
      data changes rather than silently hiding new/updated rows.
    """
    views_list: list[dict[str, Any]] = new_root.get("selection_views") or []
    if not views_list:
        return False

    num_pages = len(new_root["base_pages"]["page_hashes"])
    ordered_views = _topo_sort_views(views_list)
    active_cols = {
        str(c["name"]): c for c in new_root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }
    res_map = {int(r["logical_column_id"]): r for r in new_root.get("resolution", [])}
    layers_by_id = {int(layer["layer_id"]): layer for layer in new_root.get("sidecar_layers", [])}
    views_by_name = {str(v["view_name"]): v for v in views_list}

    tmp_snap: Snapshot | None = None
    sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    refreshed_pages_by_view: dict[str, set[int]] = {}
    any_changed = False

    for v in ordered_views:
        vname = str(v["view_name"])
        if view_names is not None and vname not in view_names:
            continue

        p_json = str(v.get("predicate_expr_json") or "")
        w_json = str(v.get("weights_expr_json") or "")
        parent_name = str(v.get("parent_view") or "")
        was_stale = bool(v.get("stale", False))

        if not p_json:
            if strict_named:
                raise ValueError(
                    f"Selection view {vname!r} was created with a custom Python callable and cannot be "
                    "auto-refreshed; recreate it with create_view(..., overwrite=True)"
                )
            if mark_callable_stale and (page_indices is None or len(page_indices) > 0) and not was_stale:
                v["stale"] = True
                any_changed = True
            continue

        where = column_expr_from_json(p_json)
        weights = column_expr_from_json(w_json) if w_json else None
        req_cols = set(where.referenced_columns())
        if weights is not None:
            req_cols |= weights.referenced_columns()

        missing_cols = req_cols - set(active_cols.keys())
        if missing_cols:
            if strict_named:
                raise SchemaEvolutionError(
                    f"Cannot refresh selection view {vname!r}: referenced column(s) {sorted(missing_cols)!r} "
                    "are no longer active"
                )
            if not was_stale:
                v["stale"] = True
                any_changed = True
            continue

        parent_refreshed_pages = refreshed_pages_by_view.get(parent_name, set()) if parent_name else set()
        if not force_all_pages and not was_stale and not parent_refreshed_pages:
            if modified_cols is not None and not (req_cols & modified_cols):
                continue
            if page_indices is not None and len(page_indices) == 0:
                continue

        if force_all_pages or was_stale or page_indices is None:
            target_pages = set(range(num_pages))
        else:
            target_pages = {p for p in page_indices if 0 <= p < num_pages} | {
                p for p in parent_refreshed_pages if 0 <= p < num_pages
            }

        old_hashes = list(v.get("view_page_hashes") or [])
        old_vrp = [int(x) for x in (v.get("view_page_row_prefix") or [])]
        old_vwp = [float(x) for x in (v.get("view_page_weight_prefix") or [])]
        if len(old_hashes) < num_pages:
            old_hashes.extend([_ZERO_HASH] * (num_pages - len(old_hashes)))
        elif len(old_hashes) > num_pages:
            old_hashes = old_hashes[:num_pages]

        has_old_vrp = len(old_vrp) >= num_pages + 1
        has_old_vwp = len(old_vwp) >= num_pages + 1
        page_rows = [0] * num_pages
        page_weights = [0.0] * num_pages
        new_hashes = list(old_hashes)

        if tmp_snap is None:
            tmp_snap = Snapshot(repo, new_root)

        has_dels = tmp_snap._has_active_deletions()
        parent_v_entry = views_by_name.get(parent_name) if parent_name else None
        flid_to_base: dict[int, str] = {}
        sc_flid_to_name: dict[tuple[int, int], str] = {}
        ref_sc_layers: set[int] = set()
        for cname in req_cols:
            cmeta = active_cols[cname]
            r = res_map[int(cmeta["logical_column_id"])]
            lid = int(r["layer_id"])
            if lid == 0:
                flid_to_base[int(r["file_local_column_id"])] = cname
            else:
                ref_sc_layers.add(lid)
                sc_flid_to_name[(lid, int(r["file_local_column_id"]))] = cname

        req_col_list = sorted(req_cols)
        eval_failed = False
        pending_view_puts: list[tuple[str, bytes, bool]] = []
        for p_idx in range(num_pages):
            if p_idx in target_pages:
                try:
                    h_list, p_sel, p_w = _evaluate_view_page(
                        tmp_snap,
                        vname,
                        p_idx,
                        where=where,
                        weights=weights,
                        req_col_list=req_col_list,
                        parent_v_entry=parent_v_entry,
                        has_dels=has_dels,
                        flid_to_base=flid_to_base,
                        sc_flid_to_name=sc_flid_to_name,
                        ref_sc_layers=ref_sc_layers,
                        layers_by_id=layers_by_id,
                        active_cols=active_cols,
                        sidecar_cache=sidecar_cache,
                        max_workers=max_workers,
                        new_ca_keys=new_ca_keys,
                        pending_puts=pending_view_puts,
                    )
                except ValueError:
                    if strict_named:
                        raise
                    eval_failed = True
                    break
                new_hashes[p_idx] = h_list
                page_rows[p_idx] = p_sel
                page_weights[p_idx] = p_w
            else:
                if has_old_vrp:
                    page_rows[p_idx] = old_vrp[p_idx + 1] - old_vrp[p_idx]
                    page_weights[p_idx] = (
                        old_vwp[p_idx + 1] - old_vwp[p_idx] if has_old_vwp else float(page_rows[p_idx])
                    )
                else:
                    ents_i = tmp_snap._load_base_page(p_idx)
                    bmap_i = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in ents_i}
                    vp_i = tmp_snap._load_view_page_native(v, p_idx, bmap_i)
                    if vp_i is not None:
                        page_rows[p_idx] = int(vp_i.total_rows)
                        page_weights[p_idx] = float(vp_i.total_weight)

        if not eval_failed and pending_view_puts:
            vstore = repo._get_store()
            if len(pending_view_puts) > 1 and hasattr(vstore, "put_many"):
                vstore.put_many(pending_view_puts, 32)
            else:
                for vp_path, vp_bytes, vp_no_cache in pending_view_puts:
                    vstore.put(vp_path, vp_bytes, vp_no_cache)
            new_ca_keys.extend(vp_path for vp_path, _, _ in pending_view_puts)

        if eval_failed:
            if not was_stale:
                v["stale"] = True
                any_changed = True
            continue

        new_vrp = [0]
        new_vwp = [0.0]
        for p_idx in range(num_pages):
            new_vrp.append(new_vrp[-1] + page_rows[p_idx])
            new_vwp.append(new_vwp[-1] + page_weights[p_idx])

        v["view_page_hashes"] = new_hashes
        v["view_page_row_prefix"] = new_vrp
        v["view_page_weight_prefix"] = new_vwp
        v["total_selected_rows"] = int(new_vrp[-1])
        v["stale"] = False

        tmp_snap._view_page_cache.clear()
        tmp_snap._view_page_native_cache.clear()
        refreshed_pages_by_view[vname] = target_pages
        any_changed = True

    return any_changed


# =============================================================================
# Branch (Mutable Ref Cursor)
# =============================================================================


class Branch:
    """Mutable branch cursor supporting atomic CAS commits, auto-rebase, sidecars, views, merge, & rollback."""

    def __init__(self, repo: DatasetRepo, name: str) -> None:
        self._repo = repo
        self.name = validate_ref_name(name, kind="branch")

    def head_ref(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._repo._read_branch_ref_or_deleted(self.name)

    def snapshot(self) -> Snapshot:
        ref_doc, _ = self.head_ref()
        return self._repo.snapshot(ref_doc["snapshot_id"])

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

    def view(self, name: str, *, columns: Sequence[str] | None = None) -> BranchView:
        """Return a live handle bound to selection view ``name`` on this branch."""
        snap = self.snapshot()
        snap._view_entry(name)
        proj = _normalize_view_columns(snap.columns, columns)
        return BranchView(self, name, columns=proj)

    def refresh_views(
        self,
        views: str | Sequence[str] | None = None,
        *,
        max_workers: int | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Re-evaluate declarative selection views against this branch's current HEAD and commit if changed.

        Args:
            views: Optional view name or list of view names to refresh. When ``None``, refreshes all
                declarative views (skipping non-refreshable custom-callable views).
            max_workers: Optional worker concurrency for parallel page evaluation.
            message: Optional commit message override.
            author: Optional commit author string.
            metadata: Optional commit metadata dictionary.
            key_id: Optional encryption key ID override.
        """
        self._repo._ensure_cas_verified()
        enc_key_id, _ = self._repo._resolve_write_encryption(key_id)
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        existing_views = base_snap._root.get("selection_views") or []
        if not existing_views:
            if views is not None:
                names = [views] if isinstance(views, str) else list(views)
                if names:
                    raise KeyError(f"Selection view {names[0]!r} not found")
            return base_snap

        existing_names = {str(v["view_name"]) for v in existing_views}
        target_names: set[str] | None = None
        if views is not None:
            names_list = [views] if isinstance(views, str) else [str(v) for v in views]
            missing = [n for n in names_list if n not in existing_names]
            if missing:
                raise KeyError(f"Selection view {missing[0]!r} not found")
            target_names = set(names_list)

        tx_id = uuid.uuid4().hex
        new_ca_keys: list[str] = []
        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            new_root = json.loads(json.dumps(base_snap._root))
            changed = _refresh_views_in_root(
                self._repo,
                new_root,
                page_indices=None,
                modified_cols=None,
                new_ca_keys=new_ca_keys,
                max_workers=max_workers,
                view_names=target_names,
                force_all_pages=True,
                strict_named=target_names is not None,
                mark_callable_stale=False,
            )
            if not changed:
                return base_snap
            label = (
                ", ".join(sorted(target_names))
                if target_names is not None
                else f"{len(new_root.get('selection_views', []))} view(s)"
            )
            return self._repo._commit_new_snapshot(
                branch_name=self.name,
                parent_ref_doc=ref_doc,
                parent_ref_meta=ref_meta,
                new_root=new_root,
                tx_id=tx_id,
                lease=lease,
                newly_written_ca_keys=new_ca_keys,
                message=message or f"Refresh selection views ({label})",
                author=author,
                metadata=metadata,
                key_id=enc_key_id,
            )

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
        return f"Branch:   {self.name}\n" + self.snapshot().info()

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

    def drop_view(
        self,
        name: str,
        *,
        missing_ok: bool = False,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Remove a named selection view in a single zero-copy metadata commit."""
        return self._apply_metadata_ops(
            [("drop_view", {"name": str(name), "missing_ok": bool(missing_ok)})],
            message=message or f"Drop view {name!r}",
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def transaction(
        self,
        message: str = "",
        *,
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        strategy: str = "auto",
        max_workers: int | None = None,
    ) -> Transaction:
        return Transaction(
            self,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
            strategy=strategy,
            max_workers=max_workers,
        )

    def rename_columns(
        self,
        mapping: dict[str, str],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        return self._apply_metadata_ops(
            [("rename", dict(mapping))],
            message=message or f"Rename columns {mapping}",
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def drop_columns(
        self,
        names: list[str] | Iterable[str],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        name_list = list(names)
        return self._apply_metadata_ops(
            [("drop", name_list)],
            message=message or f"Drop columns {name_list}",
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def cast_columns(
        self,
        mapping: dict[str, str | int],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        return self._apply_metadata_ops(
            [("cast", dict(mapping))],
            message=message or f"Cast columns {mapping}",
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def _apply_metadata_ops(
        self,
        ops: list[tuple[str, Any]],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        self._repo._ensure_cas_verified()
        enc_key_id, _ = self._repo._resolve_write_encryption(key_id)
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        tx_id = uuid.uuid4().hex

        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            new_root = json.loads(json.dumps(base_snap._root))
            cols = new_root["schema"]["columns"]
            orig_name_by_uuid: dict[str, str] = {
                _uuid_list_to_hex(c["column_uuid"]): str(c["name"])
                for c in cols
                if "column_uuid" in c and (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
            }
            orig_active_names: set[str] = set(orig_name_by_uuid.values())
            cast_updates: list[tuple[str, str, str, int]] = []

            for op_kind, arg in ops:
                _apply_metadata_op_to_root(new_root, op_kind, arg, orig_name_by_uuid, cast_updates)

            _apply_pytree_cast_updates(new_root, cast_updates, orig_active_names)

            return self._repo._commit_new_snapshot(
                branch_name=self.name,
                parent_ref_doc=ref_doc,
                parent_ref_meta=ref_meta,
                new_root=new_root,
                tx_id=tx_id,
                lease=lease,
                newly_written_ca_keys=[],
                message=message,
                author=author,
                metadata=metadata,
                key_id=enc_key_id,
            )

    def _is_append_only_descendant(self, base_snap: Snapshot, cur_snap: Snapshot) -> bool:
        """Return True iff ``cur_snap`` is a strict append-only descendant of ``base_snap``.

        Rejects force-resets, ``rollback()``, and ``optimize(mode='overwrite')`` where
        ``base_pages.page_hashes`` was rewritten or truncated even if ``base_snap`` remains an ancestor.
        """
        if not self._repo._is_ancestor(base_snap.id, cur_snap.id):
            return False
        base_pages = base_snap._root["base_pages"]["page_hashes"]
        cur_pages = cur_snap._root["base_pages"]["page_hashes"]
        return len(cur_pages) >= len(base_pages) and cur_pages[: len(base_pages)] == base_pages

    def _referenced_columns_unchanged(self, base_snap: Snapshot, cur_snap: Snapshot, col_names: Iterable[str]) -> bool:
        """Return True iff every referenced column retains identical identity, type, and physical binding."""
        base_active = base_snap._active_columns_by_name()
        cur_active = cur_snap._active_columns_by_name()
        base_res = base_snap._resolution_by_logical_id()
        cur_res = cur_snap._resolution_by_logical_id()
        base_layers = base_snap._sidecar_layer_by_id()
        cur_layers = cur_snap._sidecar_layer_by_id()
        n_base_pages = len(base_snap._root["base_pages"]["page_hashes"])
        for name in col_names:
            bc = base_active.get(name)
            cc = cur_active.get(name)
            if bc is None or cc is None:
                return False
            if (
                list(bc["column_uuid"]) != list(cc["column_uuid"])
                or int(bc["logical_type_id"]) != int(cc["logical_type_id"])
                or int(bc.get("elem_dtype_id", 0)) != int(cc.get("elem_dtype_id", 0))
                or int(bc.get("list_depth", 0)) != int(cc.get("list_depth", 0))
                or list(bc.get("shape", [])) != list(cc.get("shape", []))
                or (int(bc.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT)
                != (int(cc.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT)
                or list(bc.get("default_value_bytes", [])) != list(cc.get("default_value_bytes", []))
            ):
                return False
            br = base_res.get(int(bc["logical_column_id"]))
            cr = cur_res.get(int(cc["logical_column_id"]))
            if br is None or cr is None:
                return False
            b_fb_lid = int(br.get("fallback_layer_id", 0))
            c_fb_lid = int(cr.get("fallback_layer_id", 0))
            if (
                int(br.get("flags", 0)) != int(cr.get("flags", 0))
                or b_fb_lid != c_fb_lid
                or int(br.get("fallback_file_local_column_id", 0)) != int(cr.get("fallback_file_local_column_id", 0))
            ):
                return False
            if b_fb_lid > 0:
                b_fbl = base_layers.get(b_fb_lid)
                c_fbl = cur_layers.get(c_fb_lid)
                if (
                    b_fbl is None
                    or c_fbl is None
                    or b_fbl["layer_name"] != c_fbl["layer_name"]
                    or c_fbl["sidecar_page_hashes"][:n_base_pages] != b_fbl["sidecar_page_hashes"][:n_base_pages]
                ):
                    return False
            b_lid = int(br["layer_id"])
            c_lid = int(cr["layer_id"])
            if (b_lid == 0) != (c_lid == 0):
                return False
            if b_lid == 0:
                if int(br["file_local_column_id"]) != int(cr["file_local_column_id"]):
                    return False
            else:
                bl = base_layers.get(b_lid)
                cl = cur_layers.get(c_lid)
                if bl is None or cl is None:
                    return False
                if (
                    bl["layer_name"] != cl["layer_name"]
                    or int(br["file_local_column_id"]) != int(cr["file_local_column_id"])
                    or cl["sidecar_page_hashes"][:n_base_pages] != bl["sidecar_page_hashes"][:n_base_pages]
                ):
                    return False
        return True

    def append(
        self,
        records: Any,
        *,
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        allow_new_columns: bool = False,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        pytree_spec_json: str = "{}",
        _ingest_state: Any = None,
    ) -> Snapshot:
        """Appends new base chunks onto this branch as fresh position-independent `LDPG` page(s).

        Accepts lists/generators of dicts, columnar dicts, PyArrow Tables/RecordBatches,
        Pandas/Polars DataFrames, HuggingFace/PyTorch Datasets, PIL images, and PyTorch tensors.
        Supports automatic zero-rewrite CAS rebase if another writer concurrently appended or added
        disjoint sidecars/views! Pass ``allow_new_columns=True`` to register previously unseen columns
        as nullable sidecar columns in the same atomic commit.
        """
        if allow_new_columns:
            with self.transaction(
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
            ) as tx:
                tx.append(
                    records,
                    chunk_size=chunk_size,
                    chunk_bytes=chunk_bytes,
                    compression=compression,
                    codecs=codecs,
                    allow_new_columns=True,
                )
            return tx.committed_snapshot if tx.committed_snapshot is not None else self.snapshot()
        self._repo._ensure_cas_verified()
        enc_key_id, _ = self._repo._resolve_write_encryption(key_id)
        chunk_bytes_int = parse_byte_size(chunk_bytes)
        default_codec = parse_compression(compression)
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        tx_id = uuid.uuid4().hex

        from litdata.ldv2.types import decode_default_value_bytes

        active_cols = base_snap._active_columns_by_name()
        res_map = base_snap._resolution_by_logical_id()
        base_schema_by_name, col_ids = _base_column_layout(active_cols, res_map)
        nullable_base_cols = {
            name for name, c in base_schema_by_name.items() if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) != 0
        }
        default_base_vals: dict[str, Any] = {}
        for name, c in base_schema_by_name.items():
            if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                dv0 = decode_default_value_bytes(c, 1)[0]
                if isinstance(dv0, np.generic):
                    dv0 = dv0.item()
                default_base_vals[name] = dv0

        eff_records = records
        eff_columnar = columnar_batches
        ingest_state: Any = _ingest_state
        if not columnar_batches and ingest_state is None:
            eff_records, eff_columnar, ingest_state = normalize_ingest_source(records)

        from litdata.ldv2.crud import _extract_existing_pytree_codecs

        existing_pt_json = base_snap._root.get("schema", {}).get("pytree_spec_json") or "{}"
        existing_col_codecs = _extract_existing_pytree_codecs(existing_pt_json, base_snap._root["schema"]["columns"])

        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            append_codecs: dict[str, dict[str, Any]] = {}
            dir_entries, appended_schemas, added_rows, new_ca_keys = self._repo._write_chunks_and_pages(
                records=eff_records,
                col_ids=col_ids or None,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes_int,
                codecs=codecs,
                default_codec=default_codec,
                key_id=enc_key_id,
                columnar_batches=eff_columnar,
                nullable_cols=nullable_base_cols,
                default_values=default_base_vals or None,
                existing_col_schemas=base_schema_by_name or None,
                existing_pytree_codecs=existing_col_codecs or None,
                pytree_codecs_out=append_codecs,
            )
            if not dir_entries:
                return base_snap

            eff_pytree = pytree_spec_json
            if ingest_state is not None or append_codecs:
                base_pt = (
                    eff_pytree
                    if eff_pytree and eff_pytree != "{}"
                    else base_snap._root["schema"].get("pytree_spec_json", "")
                )
                if append_codecs:
                    if ingest_state is None:
                        from litdata.ldv2._ingest import _IngestState

                        ingest_state = _IngestState(eff_pytree)
                    for cname, codec in append_codecs.items():
                        ingest_state.record_codec(cname, codec)
                assert ingest_state is not None
                eff_pytree = ingest_state.build_pytree_spec_json(base_pt)

            return self._commit_appended_dir_entries(
                ref_doc=ref_doc,
                ref_meta=ref_meta,
                base_snap=base_snap,
                base_schema_by_name=base_schema_by_name,
                col_ids=col_ids,
                dir_entries=dir_entries,
                appended_schemas=appended_schemas,
                added_rows=added_rows,
                new_ca_keys=new_ca_keys,
                tx_id=tx_id,
                lease=lease,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
                pytree_spec_json=eff_pytree,
            )

    def append_prewritten_chunks(
        self,
        dir_entries: list[dict[str, Any]],
        schema_descs: list[dict[str, Any]],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        """Atomically append pre-written `.ld2` shards onto this branch with schema validation & CAS rebase."""
        self._repo._ensure_cas_verified()
        self._repo._resolve_write_encryption(key_id)
        self._repo._validate_prewritten_entries_encryption(dir_entries)
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        if not dir_entries:
            return base_snap
        tx_id = uuid.uuid4().hex

        active_cols = base_snap._active_columns_by_name()
        res_map = base_snap._resolution_by_logical_id()
        base_schema_by_name, col_ids = _base_column_layout(active_cols, res_map)
        added_rows = sum(int(e["num_rows"]) for e in dir_entries)
        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            return self._commit_appended_dir_entries(
                ref_doc=ref_doc,
                ref_meta=ref_meta,
                base_snap=base_snap,
                base_schema_by_name=base_schema_by_name,
                col_ids=col_ids,
                dir_entries=dir_entries,
                appended_schemas=schema_descs,
                added_rows=added_rows,
                new_ca_keys=[],
                tx_id=tx_id,
                lease=lease,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
                pytree_spec_json=pytree_spec_json,
            )

    def _commit_appended_dir_entries(
        self,
        *,
        ref_doc: dict[str, Any],
        ref_meta: dict[str, Any],
        base_snap: Snapshot,
        base_schema_by_name: dict[str, dict[str, Any]],
        col_ids: dict[str, int],
        dir_entries: list[dict[str, Any]],
        appended_schemas: list[dict[str, Any]],
        added_rows: int,
        new_ca_keys: list[str],
        tx_id: str,
        lease: WriterLease,
        message: str,
        author: str,
        metadata: dict[str, str] | None,
        key_id: int | None,
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        from litdata.ldv2.pytree_codec import merge_pytree_specs

        # Validate appended schema against active base columns of base_snap
        app_by_name = {sd["name"]: sd for sd in appended_schemas}
        missing_cols = set(base_schema_by_name.keys()) - set(app_by_name.keys())
        from litdata.ldv2.crud import _validate_and_widen_schema

        is_empty_initial_schema = len(base_schema_by_name) == 0
        if not is_empty_initial_schema:
            missing_cols = set(base_schema_by_name.keys()) - set(app_by_name.keys())
            if missing_cols:
                raise SchemaEvolutionError(
                    f"Appended records are missing required base column(s): {sorted(missing_cols)}"
                )
            extra_cols = set(app_by_name.keys()) - set(base_schema_by_name.keys())
            if extra_cols:
                raise SchemaEvolutionError(f"Appended records contain unknown column(s): {sorted(extra_cols)}")
            # Dry-run validate & widen against a scratch copy of base_snap's schema before writing pages
            _probe_root = {"schema": {"columns": json.loads(json.dumps(base_snap._root["schema"]["columns"]))}}
            _validate_and_widen_schema(_probe_root, appended_schemas, base_schema_by_name)

        # Pack fresh LDPG page(s) (NEVER mutating prior pages -> zero-copy 3-way merge!)
        new_page_hashes, new_page_rows, new_page_chunks, page_ca_keys = self._repo._pack_and_upload_base_pages(
            dir_entries
        )
        new_ca_keys = list(new_ca_keys) + page_ca_keys
        added_chunks = len(dir_entries)
        added_bytes = sum(int(e.get("chunk_bytes", 0)) for e in dir_entries)

        # CAS commit loop with safe auto-rebase for concurrent append/disjoint mutations
        cur_ref_doc, cur_ref_meta = ref_doc, ref_meta
        cur_snap = base_snap
        for _attempt in range(8):
            new_root = json.loads(json.dumps(cur_snap._root))
            # Merge group layouts for zero-footer 1-RTT/2-RTT remote reads
            new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
                new_root["schema"].get("group_layouts_json", "{}"), dir_entries
            )
            if is_empty_initial_schema:
                if new_root["schema"]["columns"]:
                    raise ConcurrentCommitConflictError(
                        "Empty dataset schema was initialized concurrently; retry append"
                    )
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
                cur_active = {
                    c["name"]: c
                    for c in new_root["schema"]["columns"]
                    if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
                }
                _validate_and_widen_schema(new_root, appended_schemas, cur_active)
            # Reconcile pytree_spec_json across existing + appended chunks and bind column_uuids
            existing_pt = new_root["schema"].get("pytree_spec_json", "{}") or "{}"
            incoming_pt = pytree_spec_json or "{}"
            if existing_pt != "{}" or incoming_pt != "{}":
                from litdata.ldv2.pytree_codec import bind_pytree_spec_column_uuids

                merged_spec = merge_pytree_specs(existing_pt, incoming_pt)
                new_root["schema"]["pytree_spec_json"] = bind_pytree_spec_column_uuids(
                    merged_spec, new_root["schema"]["columns"]
                )
            # Append new pages to BASE_PAGE_TABLE
            old_num_pages = len(new_root["base_pages"]["page_hashes"])
            prefix = [int(x) for x in new_root["base_pages"]["page_row_prefix"]]
            acc = prefix[-1]
            for pr in new_page_rows:
                acc += pr
                prefix.append(acc)
            new_root["base_pages"]["page_row_prefix"] = prefix
            chunk_prefix = [int(x) for x in new_root["base_pages"].get("page_chunk_prefix") or []]
            if len(chunk_prefix) == len(new_root["base_pages"]["page_hashes"]) + 1:
                c_acc = chunk_prefix[-1]
                for pc in new_page_chunks:
                    c_acc += pc
                    chunk_prefix.append(c_acc)
                new_root["base_pages"]["page_chunk_prefix"] = chunk_prefix
            new_root["base_pages"]["page_hashes"].extend(new_page_hashes)

            # Pad [0;32] sentinel in existing sidecar_layers and selection_views (plus view prefixes!)
            n_new_pages = len(new_page_hashes)
            res_by_lcid = {int(r["logical_column_id"]): r for r in new_root.get("resolution", [])}
            padded_sc_lids: set[int] = set()
            for layer in new_root.get("sidecar_layers", []):
                layer["sidecar_page_hashes"].extend([_ZERO_HASH] * n_new_pages)
                padded_sc_lids.add(int(layer["layer_id"]))
            # Appended chunks have no sidecar slots; active non-overlay sidecar cols without default read as None!
            if padded_sc_lids and added_rows > 0:
                for c in new_root["schema"]["columns"]:
                    c_flags = int(c.get("flags", 0))
                    if (c_flags & COL_SCHEMA_FLAG_TOMBSTONED) != 0:
                        continue
                    r = res_by_lcid.get(int(c["logical_column_id"]))
                    if r is not None and int(r["layer_id"]) in padded_sc_lids:
                        has_base_fb = (int(r.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0 and int(
                            r.get("fallback_layer_id", 0)
                        ) == 0
                        has_def = (c_flags & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0
                        if not has_base_fb and not has_def:
                            c["flags"] = c_flags | COL_SCHEMA_FLAG_NULLABLE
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

            new_root["meta"]["total_rows"] = int(new_root["meta"]["total_rows"]) + added_rows
            new_root["meta"]["total_chunks"] = int(new_root["meta"]["total_chunks"]) + added_chunks
            new_root["meta"]["total_base_bytes"] = int(new_root["meta"].get("total_base_bytes", 0)) + added_bytes

            if added_rows > 0 and new_root.get("selection_views"):
                _refresh_views_in_root(
                    self._repo,
                    new_root,
                    page_indices=set(range(old_num_pages, old_num_pages + n_new_pages)),
                    modified_cols=None,
                    new_ca_keys=new_ca_keys,
                )

            try:
                return self._repo._commit_new_snapshot(
                    branch_name=self.name,
                    parent_ref_doc=cur_ref_doc,
                    parent_ref_meta=cur_ref_meta,
                    new_root=new_root,
                    tx_id=tx_id,
                    lease=lease,
                    newly_written_ca_keys=new_ca_keys,
                    message=message or f"Append {added_rows} rows ({added_chunks} chunks)",
                    author=author,
                    metadata=metadata,
                    key_id=key_id,
                )
            except ConcurrentCommitConflictError:
                # Re-read branch head & check safe rebase eligibility
                cur_ref_doc, cur_ref_meta = self._repo._read_branch_ref_or_deleted(self.name)
                cur_snap = self._repo.snapshot(cur_ref_doc["snapshot_id"])
                if not self._is_append_only_descendant(base_snap, cur_snap):
                    raise ConcurrentCommitConflictError(
                        f"Branch {self.name!r} was force-reset, rolled back, or overwritten; cannot auto-rebase"
                    )
                # Verify base schema column identities, physical column_ids, and dtypes did not change
                base_active = base_snap._active_columns_by_name()
                base_res = base_snap._resolution_by_logical_id()
                cur_active = cur_snap._active_columns_by_name()
                cur_res = cur_snap._resolution_by_logical_id()

                def _base_sig(
                    active_map: dict[str, dict[str, Any]], res_map: dict[int, dict[str, Any]]
                ) -> dict[str, tuple[Any, ...]]:
                    sig: dict[str, tuple[Any, ...]] = {}
                    base_map, base_ids = _base_column_layout(active_map, res_map)
                    for n, c in base_map.items():
                        sig[n] = (
                            tuple(c["column_uuid"]),
                            int(base_ids[n]),
                            int(c["logical_type_id"]),
                            int(c.get("elem_dtype_id", 0)),
                        )
                    return sig

                if _base_sig(base_active, base_res) != _base_sig(cur_active, cur_res):
                    raise ConcurrentCommitConflictError(
                        "Concurrent base schema change prevents safe auto-rebase of append"
                    )
                # Mint fresh tx_id for the rebased LDSM filename
                tx_id = uuid.uuid4().hex
        raise ConcurrentCommitConflictError(f"Exceeded CAS rebase retries on branch {self.name!r}")

    def add_columns(
        self,
        fn_or_cls: Callable[[dict[str, Any]], dict[str, Any]] | type | Mapping[str, Any],
        *,
        input_columns: list[str] | None = None,
        layer: str | None = None,
        batch_size: int = 256,
        replace: bool = False,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        max_workers: int = 1,
        chunk_indices: Sequence[int] | None = None,
    ) -> Snapshot:
        """Zero-rewrite ``.col.ld2`` sidecar enrichment.

        Accepts three ergonomic forms:
        1. **Declarative expressions**: ``branch.add_columns({"score_norm": col("score") / 100.0})``
        2. **Precomputed arrays/lists**: ``branch.add_columns({"embedding": emb_array})`` (zero read I/O)
        3. **Batch callable or class**: ``branch.add_columns(fn, input_columns=["text"])``
           (``input_columns`` is optional and defaults to all active columns).

        Supports parallel chunk enrichment via ``max_workers`` and subset backfills via ``chunk_indices``
        (untouched chunks retain existing slots when ``replace=True``, or empty slots otherwise).
        """
        self._repo._ensure_cas_verified()
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        tx_id = uuid.uuid4().hex
        layer_name = validate_ref_name(layer or f"layer-{tx_id[:12]}", kind="sidecar layer")

        existing_layer_meta: dict[str, Any] | None = None
        for existing_layer in base_snap._root.get("sidecar_layers", []):
            if existing_layer["layer_name"] == layer_name:
                existing_layer_meta = existing_layer
                break
        if existing_layer_meta is not None and not replace:
            raise ConcurrentCommitConflictError(f"Sidecar layer {layer_name!r} already exists (pass replace=True)")

        precomputed_cols: dict[str, Any] | None = None
        mixed_precomputed_cols: dict[str, Any] = {}
        eff_input_columns: list[str]
        if isinstance(fn_or_cls, Mapping):
            if not fn_or_cls:
                return base_snap
            spec_map = dict(fn_or_cls)
            expected_n = base_snap.total_rows
            if any(isinstance(v, ColumnExpr) for v in spec_map.values()):
                ref_cols: set[str] = set()
                expr_only_map: dict[str, Any] = {}
                for k_col, v in spec_map.items():
                    if isinstance(v, ColumnExpr):
                        ref_cols |= v.referenced_columns()
                        expr_only_map[k_col] = v
                    elif (
                        not isinstance(v, (str, bytes, bytearray, memoryview, Mapping, set, frozenset))
                        and hasattr(v, "__len__")
                        and not (isinstance(v, np.ndarray) and v.ndim == 0)
                    ):
                        if len(v) != expected_n:
                            raise ValueError(
                                f"Precomputed column {k_col!r} has length {len(v)}, expected {expected_n} live rows"
                            )
                        mixed_precomputed_cols[k_col] = v
                    else:
                        expr_only_map[k_col] = v
                if input_columns is not None:
                    ref_cols |= set(input_columns)
                eff_input_columns = (
                    sorted(ref_cols) if ref_cols else (base_snap.columns[:1] if base_snap.columns else [])
                )

                base_active_cols = base_snap._active_columns_by_name()

                def _expr_enricher(sub_batch: dict[str, Any]) -> dict[str, Any]:
                    n_b = len(next(iter(sub_batch.values()))) if sub_batch else 0
                    out_d: dict[str, Any] = {}
                    for out_k, expr_or_val in expr_only_map.items():
                        if isinstance(expr_or_val, ColumnExpr):
                            out_d[out_k] = eval_column_expr(expr_or_val, sub_batch, base_active_cols)
                        else:
                            out_d[out_k] = [expr_or_val] * n_b
                    return out_d

                fn_or_cls_callable: Callable[[dict[str, Any]], dict[str, Any]] | type = _expr_enricher
            else:
                for col_k, col_v in spec_map.items():
                    if (
                        not hasattr(col_v, "__len__")
                        or isinstance(col_v, (str, bytes, bytearray, memoryview, Mapping, set, frozenset))
                        or (isinstance(col_v, np.ndarray) and col_v.ndim == 0)
                    ):
                        raise TypeError(
                            f"Precomputed column {col_k!r} must be a sequence/array or ColumnExpr, "
                            f"got {type(col_v).__name__!r}"
                        )
                    if len(col_v) != expected_n:
                        raise ValueError(
                            f"Precomputed column {col_k!r} has length {len(col_v)}, expected {expected_n} live rows"
                        )
                precomputed_cols = spec_map
                eff_input_columns = []
                fn_or_cls_callable = lambda _b: {}
        else:
            eff_input_columns = list(input_columns) if input_columns is not None else list(base_snap.columns)
            fn_or_cls_callable = fn_or_cls

        is_cls_enricher = isinstance(fn_or_cls_callable, type)
        tls_enricher = threading.local()

        def _get_callable() -> Callable[[dict[str, Any]], dict[str, Any]]:
            if not is_cls_enricher:
                assert not isinstance(fn_or_cls_callable, type)
                return fn_or_cls_callable
            inst: Any = getattr(tls_enricher, "fn", None)
            if inst is None:
                cls_ctor: Any = fn_or_cls_callable
                inst = cls_ctor()
                tls_enricher.fn = inst
            return inst

        enc_key_id, dek = self._repo._resolve_write_encryption(key_id)
        target_chunks: set[int] | None = set(chunk_indices) if chunk_indices is not None else None
        workers = max(1, int(max_workers))

        # Capture existing layer's active column schemas and full column signature when doing replace=True
        existing_layer_cols_by_name: dict[str, dict[str, Any]] = {}
        existing_layer_orig_hashes: list[list[int]] | None = None
        existing_layer_col_sig: dict[int, tuple[Any, ...]] | None = None
        if existing_layer_meta is not None:
            existing_layer_orig_hashes = [list(h) for h in existing_layer_meta["sidecar_page_hashes"]]
            old_lid = int(existing_layer_meta["layer_id"])
            res_map = base_snap._resolution_by_logical_id()
            existing_layer_col_sig = {}
            for c in base_snap._root["schema"]["columns"]:
                r_ent = res_map.get(int(c["logical_column_id"]))
                if r_ent is not None and int(r_ent["layer_id"]) == old_lid:
                    existing_layer_col_sig[int(c["logical_column_id"])] = (
                        str(c["name"]),
                        list(c["column_uuid"]),
                        int(c["logical_type_id"]),
                        int(c.get("elem_dtype_id", 0)),
                        int(c.get("flags", 0)),
                        int(c.get("list_depth", 0)),
                        list(c.get("shape", [])),
                    )
                    if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0:
                        existing_layer_cols_by_name[c["name"]] = c

        def _merge_batches(acc_parts: dict[str, list[Any]]) -> dict[str, Any]:
            merged: dict[str, Any] = {}
            for out_k, parts in acc_parts.items():
                if not parts:
                    merged[out_k] = []
                elif all(isinstance(p, np.ndarray) for p in parts):
                    # Preserve exact NumPy dtype (e.g. float32 stays TYPE_F32 instead of widening to float64).
                    merged[out_k] = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
                else:
                    flat: list[Any] = []
                    for p in parts:
                        flat.extend(p.tolist() if isinstance(p, np.ndarray) else list(p))
                    merged[out_k] = flat
            return merged

        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            num_pages = len(base_snap._root["base_pages"]["page_hashes"])
            sidecar_page_hashes: list[list[int]] = []
            new_ca_keys: list[str] = []
            new_col_schemas: list[dict[str, Any]] | None = None
            sidecar_col_ids: dict[str, int] | None = None
            sidecar_col_uuids: dict[str, list[int]] = {}
            schema_lock = threading.Lock()
            written_local_rels: list[str] = []
            written_local_lock = threading.Lock()
            base_snap_hash_hex = rs.ldv2_blake3_256_hex(base_snap.id.encode("utf-8"))[:32]

            # Preload base pages (and existing sidecar pages if doing subset replace; pad zero-hash pages!)
            all_page_entries: list[list[dict[str, Any]]] = [base_snap._load_base_page(p) for p in range(num_pages)]
            existing_slots_by_page: list[list[dict[str, Any] | None]] = []
            if existing_layer_meta is not None and target_chunks is not None:
                for p_idx in range(num_pages):
                    loaded = base_snap._load_sidecar_page(existing_layer_meta, p_idx)
                    n_base = len(all_page_entries[p_idx])
                    if not loaded:
                        existing_slots_by_page.append([None] * n_base)
                    elif len(loaded) < n_base:
                        existing_slots_by_page.append(list(loaded) + [None] * (n_base - len(loaded)))
                    else:
                        existing_slots_by_page.append(list(loaded))
            else:
                existing_slots_by_page = [[None] * len(all_page_entries[p_idx]) for p_idx in range(num_pages)]

            # Build flat task list of (p_idx, slot_idx, ent)
            has_dels = base_snap._has_active_deletions()
            del_rows_by_page: dict[int, dict[str, set[int]]] = {}
            if has_dels:
                for p_idx, entries in enumerate(all_page_entries):
                    base_rows_map = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                    del_rows_by_page[p_idx] = base_snap._load_deletion_page(p_idx, base_rows_map)

            total_live_chunks = 0
            tasks: list[tuple[int, int, dict[str, Any], int, int]] = []
            g_idx = 0
            live_cursor = 0
            for p_idx, entries in enumerate(all_page_entries):
                for slot_idx, ent in enumerate(entries):
                    nrows_ent = int(ent["num_rows"])
                    del_set = del_rows_by_page.get(p_idx, {}).get(str(ent["chunk_uuid_hex"]))
                    n_live_ent = nrows_ent - len(del_set) if del_set else nrows_ent
                    live_start = live_cursor
                    live_cursor += max(0, n_live_ent)
                    if nrows_ent > 0 and n_live_ent > 0:
                        total_live_chunks += 1
                        if target_chunks is None or g_idx in target_chunks:
                            tasks.append((p_idx, slot_idx, ent, live_start, live_cursor))
                    g_idx += 1
            is_partial_new_layer = (
                target_chunks is not None and existing_layer_meta is None and len(tasks) < total_live_chunks
            )
            add_cols_pytree_updates: dict[str, dict[str, Any]] = {}
            ser_map_cache: list[dict[str, Any] | None] = [None]

            if not tasks:
                return base_snap

            results_by_page: list[list[dict[str, Any] | None]] = [list(s) for s in existing_slots_by_page]

            def _enrich_one(task: tuple[int, int, dict[str, Any], int, int]) -> tuple[int, int, dict[str, Any]]:
                nonlocal new_col_schemas, sidecar_col_ids
                p_idx, slot_idx, ent, live_start, live_end = task
                nrows = int(ent["num_rows"])
                del_set = del_rows_by_page.get(p_idx, {}).get(str(ent["chunk_uuid_hex"]))
                surviving_rows = [r for r in range(nrows) if r not in del_set] if del_set else None
                if precomputed_cols is not None:
                    acc_out: dict[str, Any] = {k: v[live_start:live_end] for k, v in precomputed_cols.items()}
                else:
                    local_sc_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                    in_cols = base_snap._read_chunk_columns(
                        p_idx,
                        slot_idx,
                        ent,
                        eff_input_columns,
                        local_row_indices=surviving_rows,
                        sidecar_page_cache=local_sc_cache,
                    )
                    n_live = len(surviving_rows) if surviving_rows is not None else nrows
                    fn = _get_callable()
                    acc_parts: dict[str, list[Any]] = {}
                    for b_start in range(0, n_live, max(1, batch_size)):
                        b_end = min(n_live, b_start + max(1, batch_size))
                        sub_batch = {k: v[b_start:b_end] for k, v in in_cols.items()}
                        res_batch = fn(sub_batch)
                        for out_k, out_v in res_batch.items():
                            acc_parts.setdefault(out_k, []).append(out_v)
                    acc_out = _merge_batches(acc_parts)
                    if mixed_precomputed_cols:
                        for mk, mv in mixed_precomputed_cols.items():
                            acc_out[mk] = mv[live_start:live_end]
                # Normalize non-native column values (e.g. torch.Tensor, PIL.Image, ld.Image)
                from litdata.ldv2.crud import _normalize_column_for_v2

                for out_k in list(acc_out.keys()):
                    ov = acc_out[out_k]
                    if not isinstance(ov, np.ndarray) and hasattr(ov, "detach") and hasattr(ov, "cpu"):
                        # torch.Tensor column -> convert cleanly via _normalize_column_for_v2
                        ov = [ov[i] for i in range(len(ov))]
                    local_pt_updates: dict[str, dict[str, Any]] = {}
                    acc_out[out_k] = _normalize_column_for_v2(
                        out_k,
                        ov,
                        ser_map_cache=ser_map_cache,
                        pytree_codecs_out=local_pt_updates,
                    )
                    if local_pt_updates:
                        with schema_lock:
                            add_cols_pytree_updates.update(local_pt_updates)
                # Re-expand to physical chunk length `nrows` when DV tombstones exist (deleted slots are never read).
                if surviving_rows is not None:
                    n_surv = len(surviving_rows)
                    expanded_out: dict[str, Any] = {}
                    for out_k, out_v in acc_out.items():
                        if len(out_v) != n_surv:
                            raise ValueError(
                                f"Enricher returned {len(out_v)} rows for column {out_k!r}, "
                                f"expected {n_surv} surviving rows"
                            )
                        if isinstance(out_v, np.ndarray) and out_v.dtype != np.dtype(object):
                            full_arr = np.empty((nrows, *out_v.shape[1:]), dtype=out_v.dtype)
                            full_arr[:] = out_v[0]
                            full_arr[surviving_rows] = out_v
                            expanded_out[out_k] = full_arr
                        else:
                            # Safe for Python lists AND object-dtype ndarrays holding nested arrays/lists!
                            seq = list(out_v)
                            fill_v = seq[0]
                            full_list = [fill_v] * nrows
                            for pos, phys_r in enumerate(surviving_rows):
                                full_list[phys_r] = seq[pos]
                            expanded_out[out_k] = full_list
                    acc_out = expanded_out

                with schema_lock:
                    if sidecar_col_ids is None:
                        # Layer-local column_ids = 0..K-1 (enables zero-rewrite CAS rebase & 3-way merge!)
                        if existing_layer_meta is not None and target_chunks is not None:
                            # Preserve original file_local_column_id order for untouched existing sidecars!
                            res_map = base_snap._resolution_by_logical_id()
                            preserved_ids = {
                                cname: int(res_map[int(c["logical_column_id"])]["file_local_column_id"])
                                for cname, c in existing_layer_cols_by_name.items()
                            }
                            if set(acc_out.keys()) != set(preserved_ids.keys()):
                                raise SchemaEvolutionError(
                                    f"Subset replace=True on layer {layer_name!r} must emit identical columns "
                                    f"{sorted(preserved_ids.keys())}, got {sorted(acc_out.keys())}"
                                )
                            sidecar_col_ids = preserved_ids
                        else:
                            sidecar_col_ids = {k: idx for idx, k in enumerate(acc_out.keys())}
                        for k in sidecar_col_ids:
                            prev_col = existing_layer_cols_by_name.get(k) if replace else None
                            sidecar_col_uuids[k] = (
                                list(prev_col["column_uuid"]) if prev_col is not None else list(uuid.uuid4().bytes)
                            )
                    local_col_ids = sidecar_col_ids

                n_packed, rust_cols, schema_descs = infer_and_pack_columns(acc_out, local_col_ids, codecs=codecs)
                if n_packed != nrows:
                    raise ValueError(f"Enricher returned {n_packed} rows for chunk with {nrows} rows")
                if existing_layer_meta is not None and target_chunks is not None:
                    for sd in schema_descs:
                        prev_c = existing_layer_cols_by_name[sd["name"]]
                        prev_flags = int(prev_c.get("flags", 0))
                        prev_all_null = (prev_flags & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) != 0
                        prev_empty_list = (prev_flags & COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST) != 0
                        if sd.get("_all_null"):
                            # Subset chunk had all nulls -> adopt existing column schema + nullability.
                            sd["logical_type_id"] = int(prev_c["logical_type_id"])
                            sd["elem_dtype_id"] = int(prev_c.get("elem_dtype_id", 0))
                            sd["list_depth"] = int(prev_c.get("list_depth", 0))
                            sd["shape"] = list(prev_c.get("shape", []))
                            sd["flags"] = prev_flags | COL_SCHEMA_FLAG_NULLABLE
                            sd.pop("_all_null", None)
                        elif sd.get("_empty_list"):
                            if prev_all_null:
                                prev_null = prev_flags & COL_SCHEMA_FLAG_NULLABLE
                                sd["flags"] = int(sd.get("flags", 0)) | prev_null
                                continue
                            if int(prev_c["logical_type_id"]) != TYPE_LIST or int(prev_c.get("list_depth", 0)) != int(
                                sd.get("list_depth", 0)
                            ):
                                raise SchemaEvolutionError(
                                    f"Subset replace=True on layer {layer_name!r} "
                                    f"changed schema of column {sd['name']!r}"
                                )
                            sd["elem_dtype_id"] = int(prev_c.get("elem_dtype_id", 0))
                            sd["shape"] = list(prev_c.get("shape", []))
                            prev_null = prev_flags & COL_SCHEMA_FLAG_NULLABLE
                            sd_flags = int(sd.get("flags", 0)) | prev_null
                            if not prev_empty_list:
                                sd_flags &= ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                            sd["flags"] = sd_flags
                            sd.pop("_empty_list", None)
                        elif prev_all_null:
                            # Resolving a previously all-null column to a concrete type!
                            prev_null = prev_flags & COL_SCHEMA_FLAG_NULLABLE
                            sd["flags"] = (int(sd.get("flags", 0)) | prev_null) & ~COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL
                        elif (
                            prev_empty_list
                            and int(sd["logical_type_id"]) == TYPE_LIST
                            and int(sd.get("list_depth", 0)) == int(prev_c.get("list_depth", 0))
                        ):
                            prev_null = prev_flags & COL_SCHEMA_FLAG_NULLABLE
                            sd["flags"] = (int(sd.get("flags", 0)) | prev_null) & ~COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                        elif (
                            int(sd["logical_type_id"]) != int(prev_c["logical_type_id"])
                            or int(sd["elem_dtype_id"]) != int(prev_c["elem_dtype_id"])
                            or int(sd.get("list_depth", 0)) != int(prev_c.get("list_depth", 0))
                            or list(sd.get("shape", [])) != list(prev_c.get("shape", []))
                        ):
                            raise SchemaEvolutionError(
                                f"Subset replace=True on layer {layer_name!r} changed schema of column {sd['name']!r}"
                            )
                        else:
                            # Untouched existing sidecars may still contain nulls -> preserve NULLABLE flag.
                            prev_null = prev_flags & COL_SCHEMA_FLAG_NULLABLE
                            sd["flags"] = int(sd.get("flags", 0)) | prev_null
                with schema_lock:
                    new_col_schemas = _merge_schema_descs(new_col_schemas, schema_descs)

                sidecar_uuid = uuid.uuid4().hex
                w_opts: dict[str, Any] = {
                    "num_rows": nrows,
                    "chunk_uuid_hex": sidecar_uuid,
                    "sidecar": {
                        "base_chunk_uuid_hex": ent["chunk_uuid_hex"],
                        "base_snapshot_hash_hex": base_snap_hash_hex,
                        "base_schema_fp": int(ent["schema_fingerprint"]),
                        "base_num_rows": nrows,
                    },
                }
                if enc_key_id is not None:
                    w_opts["key_id"] = enc_key_id

                sc_rel = f"sidecars/{sidecar_uuid[:2]}/{sidecar_uuid}.col.ld2"
                cur_st = self._repo._get_store()
                if hasattr(cur_st, "write_and_put_chunk"):
                    if cur_st.is_local() and hasattr(cur_st, "sync_paths"):
                        w_opts["sync_file"] = False
                        with written_local_lock:
                            written_local_rels.append(sc_rel)
                    dir_json = cur_st.write_and_put_chunk(sc_rel, rust_cols, json.dumps(w_opts), dek, False)
                else:
                    chunk_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
                    cur_st.put(sc_rel, chunk_bytes, False)

                dir_obj = json.loads(dir_json)
                slot_doc: dict[str, Any] = {
                    "sidecar_uuid_hex": sidecar_uuid,
                    "base_chunk_uuid_hex": ent["chunk_uuid_hex"],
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
                return p_idx, slot_idx, slot_doc

            # Seed schema/column_ids deterministically on task 0, then fan out remaining tasks.
            p0, s0, doc0 = _enrich_one(tasks[0])
            results_by_page[p0][s0] = doc0
            if len(tasks) > 1:
                if workers > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for p_idx, slot_idx, slot_doc in pool.map(_enrich_one, tasks[1:]):
                            results_by_page[p_idx][slot_idx] = slot_doc
                else:
                    for t in tasks[1:]:
                        p_idx, slot_idx, slot_doc = _enrich_one(t)
                        results_by_page[p_idx][slot_idx] = slot_doc

            # Batch-sync written local sidecar files once before publishing manifest pages.
            if written_local_rels:
                sync_store = self._repo._get_store()
                if hasattr(sync_store, "sync_paths"):
                    sync_store.sync_paths(written_local_rels)

            cur_store = self._repo._get_store()
            layer_total_bytes = 0
            all_sidecar_entries_for_layouts: list[dict[str, Any]] = []
            for p_idx in range(num_pages):
                page_slots = results_by_page[p_idx]
                if not any(s is not None for s in page_slots):
                    sidecar_page_hashes.append(_ZERO_HASH)
                    continue
                max_spans = max((len(s.get("spans", [])) for s in page_slots if s is not None), default=0)
                omit_spans = max_spans > 64
                for s in page_slots:
                    if s is not None:
                        layer_total_bytes += int(s.get("chunk_bytes", 0))
                        if s.get("group_layouts"):
                            all_sidecar_entries_for_layouts.append(s)
                sp_bytes, sp_hash_hex = rs.ldv2_encode_sidecar_dir_page(json.dumps(page_slots), omit_spans)
                sp_path = f"sidecar_pages/{layer_name}/{sp_hash_hex}.ldm"
                cur_store.put(sp_path, sp_bytes, False)  # Always unconditional PutObject (resurrection guard!)
                new_ca_keys.append(sp_path)
                sidecar_page_hashes.append(_hex_to_uuid_list(sp_hash_hex))

            if new_col_schemas is None or sidecar_col_ids is None:
                return base_snap

            # CAS commit with safe auto-rebase for disjoint sidecar layers!
            cur_ref_doc, cur_ref_meta = ref_doc, ref_meta
            cur_snap = base_snap
            for _attempt in range(8):
                new_root = json.loads(json.dumps(cur_snap._root))
                cur_layers = new_root.get("sidecar_layers", [])
                cur_same_layer = next((layer for layer in cur_layers if layer["layer_name"] == layer_name), None)
                if not replace and cur_same_layer is not None:
                    raise ConcurrentCommitConflictError(f"Sidecar layer {layer_name!r} added concurrently")
                if replace:
                    if existing_layer_orig_hashes is None and cur_same_layer is not None:
                        raise ConcurrentCommitConflictError(
                            f"Sidecar layer {layer_name!r} was created concurrently during replace=True"
                        )
                    if existing_layer_orig_hashes is not None and cur_same_layer is None:
                        raise ConcurrentCommitConflictError(
                            f"Sidecar layer {layer_name!r} was removed concurrently during replace=True"
                        )
                    if cur_same_layer is not None and existing_layer_orig_hashes is not None:
                        n_orig = len(existing_layer_orig_hashes)
                        cur_hashes = cur_same_layer["sidecar_page_hashes"]
                        if cur_hashes[:n_orig] != existing_layer_orig_hashes or any(
                            h != _ZERO_HASH for h in cur_hashes[n_orig:]
                        ):
                            raise ConcurrentCommitConflictError(
                                f"Sidecar layer {layer_name!r} was modified concurrently during replace=True"
                            )
                        cur_lid = int(cur_same_layer["layer_id"])
                        cur_res_by_lcid = {int(r["logical_column_id"]): r for r in new_root.get("resolution", [])}
                        cur_layer_col_sig = {
                            int(c["logical_column_id"]): (
                                str(c["name"]),
                                list(c["column_uuid"]),
                                int(c["logical_type_id"]),
                                int(c.get("elem_dtype_id", 0)),
                                int(c.get("flags", 0)),
                                int(c.get("list_depth", 0)),
                                list(c.get("shape", [])),
                            )
                            for c in new_root["schema"]["columns"]
                            if int(cur_res_by_lcid.get(int(c["logical_column_id"]), {}).get("layer_id", -1)) == cur_lid
                        }
                        if cur_layer_col_sig != existing_layer_col_sig:
                            raise ConcurrentCommitConflictError(
                                f"Columns in sidecar layer {layer_name!r} were modified concurrently "
                                "during replace=True"
                            )

                replaced_layer_ids = (
                    {int(cur_same_layer["layer_id"])} if (replace and cur_same_layer is not None) else set()
                )
                replaced_lcids = (
                    {
                        int(r["logical_column_id"])
                        for r in new_root.get("resolution", [])
                        if int(r["layer_id"]) in replaced_layer_ids
                    }
                    if replaced_layer_ids
                    else set()
                )
                other_active_names = {
                    c["name"]
                    for c in new_root["schema"]["columns"]
                    if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
                    and int(c["logical_column_id"]) not in replaced_lcids
                }
                overlap = other_active_names & set(sidecar_col_ids.keys())
                if overlap:
                    raise ConcurrentCommitConflictError(f"Column name collision during add_columns: {overlap}")

                next_cid = int(new_root["meta"]["next_column_id"])
                next_layer_id = max((int(layer["layer_id"]) for layer in cur_layers), default=0) + 1

                # Pad if concurrent append added pages beyond num_pages
                cur_num_pages = len(new_root["base_pages"]["page_hashes"])
                padded_hashes = list(sidecar_page_hashes)
                padded_for_concurrent_append = cur_num_pages > len(padded_hashes)
                if padded_for_concurrent_append:
                    padded_hashes.extend([_ZERO_HASH] * (cur_num_pages - len(padded_hashes)))

                # Reject replace=True if any active non-replaced column still depends on the
                # replaced layer as its fallback_layer_id (would silently turn live rows into None!).
                if replace and replaced_layer_ids:
                    active_lcids = {
                        int(c["logical_column_id"]): str(c["name"])
                        for c in new_root["schema"]["columns"]
                        if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
                    }
                    dependent_cols = [
                        active_lcids[int(r_doc["logical_column_id"])]
                        for r_doc in new_root.get("resolution", [])
                        if int(r_doc["logical_column_id"]) in active_lcids
                        and int(r_doc["logical_column_id"]) not in replaced_lcids
                        and (int(r_doc.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0
                        and int(r_doc.get("fallback_layer_id", 0)) in replaced_layer_ids
                    ]
                    if dependent_cols:
                        raise ValueError(
                            f"Cannot replace sidecar layer {layer_name!r}: active column(s) {dependent_cols} "
                            "depend on it via overlay fallback; run compact() first."
                        )

                # Remove old layer, tombstone ONLY columns that resolved to the replaced layer,
                # and clear dangling resolution references to replaced_layer_ids!
                if replace and replaced_layer_ids:
                    for c in new_root["schema"]["columns"]:
                        if int(c["logical_column_id"]) in replaced_lcids:
                            c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
                    for r_doc in new_root.get("resolution", []):
                        if int(r_doc.get("layer_id", 0)) in replaced_layer_ids:
                            r_doc["layer_id"] = 0
                            r_doc["flags"] = 0
                            r_doc["fallback_layer_id"] = 0
                            r_doc["fallback_file_local_column_id"] = 0
                        elif int(r_doc.get("fallback_layer_id", 0)) in replaced_layer_ids:
                            r_doc["fallback_layer_id"] = 0
                            r_doc["fallback_file_local_column_id"] = 0
                            r_doc["flags"] = int(r_doc.get("flags", 0)) & ~COL_RES_FLAG_FALLBACK_TO_BASE
                    new_root["sidecar_layers"] = [layer for layer in cur_layers if layer["layer_name"] != layer_name]

                new_root["sidecar_layers"].append(
                    {
                        "layer_id": next_layer_id,
                        "layer_name": layer_name,
                        "base_snapshot_id": base_snap.id,
                        "sidecar_page_hashes": padded_hashes,
                        "total_bytes": layer_total_bytes,
                    }
                )
                if all_sidecar_entries_for_layouts:
                    new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
                        new_root["schema"].get("group_layouts_json", "{}"),
                        all_sidecar_entries_for_layouts,
                    )

                for sd in new_col_schemas:
                    cname = sd["name"]
                    target_uuid = sidecar_col_uuids[cname]
                    preserved_flags = int(sd["flags"])
                    if is_partial_new_layer or padded_for_concurrent_append:
                        preserved_flags |= COL_SCHEMA_FLAG_NULLABLE
                    if replace and replaced_lcids:
                        # Remove superseded entries from the replaced layer sharing this column_uuid
                        # (keeps column_uuid unique + stable without touching base or other sidecar layers).
                        kept_cols = []
                        removed_uu_lcids: set[int] = set()
                        for c in new_root["schema"]["columns"]:
                            c_lcid = int(c["logical_column_id"])
                            if c_lcid in replaced_lcids and list(c["column_uuid"]) == target_uuid:
                                removed_uu_lcids.add(c_lcid)
                                if target_chunks is not None:
                                    preserved_flags |= int(c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE
                                continue
                            kept_cols.append(c)
                        new_root["schema"]["columns"] = kept_cols
                        if removed_uu_lcids:
                            new_root["resolution"] = [
                                r
                                for r in new_root.get("resolution", [])
                                if int(r["logical_column_id"]) not in removed_uu_lcids
                            ]
                    if any(list(c["column_uuid"]) == target_uuid for c in new_root["schema"]["columns"]):
                        raise ConcurrentCommitConflictError(
                            f"Column UUID collision for {cname!r} during add_columns rebase"
                        )
                    lcid = next_cid
                    next_cid += 1
                    new_root["schema"]["columns"].append(
                        {
                            "column_uuid": target_uuid,
                            "logical_column_id": lcid,
                            "name": cname,
                            "logical_type_id": sd["logical_type_id"],
                            "elem_dtype_id": sd["elem_dtype_id"],
                            "flags": preserved_flags,
                            "list_depth": sd["list_depth"],
                            "shape": sd["shape"],
                            "default_value_bytes": [],
                        }
                    )
                    new_root["resolution"].append(
                        {
                            "logical_column_id": lcid,
                            "layer_id": next_layer_id,
                            "file_local_column_id": sidecar_col_ids[cname],
                            "flags": 0,
                            "fallback_layer_id": 0,
                            "fallback_file_local_column_id": 0,
                        }
                    )
                new_root["meta"]["next_column_id"] = next_cid
                if add_cols_pytree_updates:
                    from litdata.ldv2.crud import _merge_pytree_updates

                    existing_pt = str(new_root["schema"].get("pytree_spec_json", "{}") or "{}")
                    new_root["schema"]["pytree_spec_json"] = _merge_pytree_updates(
                        existing_pt, add_cols_pytree_updates, new_root["schema"]["columns"]
                    )

                if new_root.get("selection_views"):
                    _refresh_views_in_root(
                        self._repo,
                        new_root,
                        page_indices=None,
                        modified_cols=set(sidecar_col_ids.keys()),
                        new_ca_keys=new_ca_keys,
                        max_workers=max_workers,
                        mark_callable_stale=bool(replace),
                    )

                try:
                    return self._repo._commit_new_snapshot(
                        branch_name=self.name,
                        parent_ref_doc=cur_ref_doc,
                        parent_ref_meta=cur_ref_meta,
                        new_root=new_root,
                        tx_id=tx_id,
                        lease=lease,
                        newly_written_ca_keys=new_ca_keys,
                        message=message or f"Add sidecar layer {layer_name!r} ({list(sidecar_col_ids.keys())})",
                        author=author,
                        metadata=metadata,
                        key_id=key_id,
                    )
                except ConcurrentCommitConflictError:
                    cur_ref_doc, cur_ref_meta = self._repo._read_branch_ref_or_deleted(self.name)
                    cur_snap = self._repo.snapshot(cur_ref_doc["snapshot_id"])
                    if not self._is_append_only_descendant(base_snap, cur_snap):
                        raise ConcurrentCommitConflictError("Branch rewritten; cannot rebase add_columns")
                    base_dv_h = list((base_snap._root.get("deletion_vector") or {}).get("del_page_hashes") or [])
                    cur_dv_h = list((cur_snap._root.get("deletion_vector") or {}).get("del_page_hashes") or [])
                    if len(base_dv_h) < num_pages:
                        base_dv_h.extend([_ZERO_HASH] * (num_pages - len(base_dv_h)))
                    if len(cur_dv_h) < num_pages:
                        cur_dv_h.extend([_ZERO_HASH] * (num_pages - len(cur_dv_h)))
                    if cur_dv_h[:num_pages] != base_dv_h[:num_pages]:
                        raise ConcurrentCommitConflictError(
                            "Deletion vector changed concurrently on existing pages; cannot rebase add_columns"
                        )
                    if not self._referenced_columns_unchanged(base_snap, cur_snap, eff_input_columns):
                        raise ConcurrentCommitConflictError(
                            "Referenced input_columns changed concurrently; cannot rebase add_columns"
                        )
                    tx_id = uuid.uuid4().hex
            raise ConcurrentCommitConflictError(f"Exceeded CAS rebase retries on branch {self.name!r}")

    def create_view(
        self,
        name: str,
        *,
        where: ColumnExpr | Callable[[dict[str, Any]], Any],
        weights: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        input_columns: list[str] | None = None,
        parent_view: str = "",
        overwrite: bool = False,
        exist_ok: bool = False,
        max_workers: int | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Creates a zero-copy pre-materialized Roaring `LDSV` selection view with ZoneMap pruning.

        - Pass ``exist_ok=True`` to return the current head snapshot untouched (zero new MVCC
          commits) when a view with ``name`` already exists and ``overwrite=False``.
        - On an empty 0-row / 0-column repository (e.g. immediately after
          :func:`open_or_create_dataset`), declarative :class:`ColumnExpr` views are registered
          with 0 selected rows and automatically materialize as soon as rows arrive.
        """
        self._repo._ensure_cas_verified()
        enc_key_id, _ = self._repo._resolve_write_encryption(key_id)
        view_name = validate_ref_name(name, kind="view")
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])

        if not overwrite and view_name in base_snap.views:
            if exist_ok:
                return base_snap
            raise ViewExistsError(f"Selection view {view_name!r} already exists (pass overwrite=True or exist_ok=True)")

        orig_view_entry = next(
            (v for v in base_snap._root.get("selection_views", []) if v["view_name"] == view_name),
            None,
        )
        parent_v_entry = base_snap._view_entry(parent_view) if parent_view else None

        if isinstance(where, ColumnExpr):
            req_cols = set(where.referenced_columns()) | set(input_columns or [])
            pred_desc = where.describe()
        else:
            if not input_columns:
                raise ValueError("Custom callable `where=` requires explicit `input_columns=[...]`")
            req_cols = set(input_columns)
            pred_desc = getattr(where, "__name__", "custom_predicate")

        if isinstance(weights, ColumnExpr):
            req_cols |= weights.referenced_columns()
        elif weights is not None and not req_cols:
            raise ValueError("Custom callable `weights=` requires explicit `input_columns=[...]`")
        req_col_list = sorted(req_cols)

        # Map (layer_id, file-local column_id) -> logical column name for base and sidecar ZoneMap pruning
        active = base_snap._active_columns_by_name()
        is_empty_repo = (
            not active and base_snap.total_rows == 0 and len(base_snap._root["base_pages"]["page_hashes"]) == 0
        )
        missing_req = [c for c in req_col_list if c not in active]
        if missing_req and not is_empty_repo:
            raise KeyError(f"Column(s) {missing_req!r} not found in snapshot {base_snap.id!r}")
        res_map = base_snap._resolution_by_logical_id()
        layers_by_id = base_snap._sidecar_layer_by_id()
        flid_to_base_name: dict[int, str] = {}
        sidecar_flid_to_name: dict[int, dict[int, str]] = {}
        referenced_sidecar_layers: set[int] = set()
        where_ref_cols: set[str] = where.referenced_columns() if isinstance(where, ColumnExpr) else set()
        for cname, cmeta in active.items():
            res = res_map[int(cmeta["logical_column_id"])]
            lid = int(res["layer_id"])
            flid = int(res["file_local_column_id"])
            if lid == 0:
                flid_to_base_name[flid] = cname
            else:
                sidecar_flid_to_name.setdefault(lid, {})[flid] = cname
                if cname in where_ref_cols:
                    referenced_sidecar_layers.add(lid)

        tx_id = uuid.uuid4().hex
        has_weights = weights is not None

        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            num_pages = len(base_snap._root["base_pages"]["page_hashes"])
            view_page_hashes: list[list[int]] = []
            view_page_row_prefix: list[int] = [0]
            view_page_weight_prefix: list[float] = [0.0]
            total_selected = 0
            new_ca_keys: list[str] = []

            for p_idx in range(num_pages):
                if (
                    parent_v_entry is not None
                    and _uuid_list_to_hex(parent_v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX
                ):
                    view_page_hashes.append(_ZERO_HASH)
                    view_page_row_prefix.append(view_page_row_prefix[-1])
                    view_page_weight_prefix.append(view_page_weight_prefix[-1])
                    continue
                entries = base_snap._load_base_page(p_idx)
                base_rows_map = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                parent_v_chunks: dict[str, dict[str, Any]] | None = None
                if parent_v_entry is not None:
                    parent_v_chunks = base_snap._load_view_page(parent_v_entry, p_idx, base_rows_map)
                del_rows_by_chunk: dict[str, set[int]] = (
                    base_snap._load_deletion_page(p_idx, base_rows_map) if base_snap._has_active_deletions() else {}
                )
                sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                # Preload referenced sidecar pages once per page so parallel chunk workers don't race on sidecar_cache!
                if isinstance(where, ColumnExpr) and referenced_sidecar_layers:
                    for lid in referenced_sidecar_layers:
                        layer = layers_by_id.get(lid)
                        if layer is not None:
                            sidecar_cache[(lid, p_idx)] = base_snap._load_sidecar_page(layer, p_idx)
                for cname in req_col_list:
                    r_ent = res_map[int(active[cname]["logical_column_id"])]
                    for r_lid in (int(r_ent["layer_id"]), int(r_ent.get("fallback_layer_id", 0))):
                        if r_lid > 0 and (r_lid, p_idx) not in sidecar_cache:
                            layer = layers_by_id.get(r_lid)
                            if layer is not None:
                                sidecar_cache[(r_lid, p_idx)] = base_snap._load_sidecar_page(layer, p_idx)

                eval_tasks: list[tuple[int, dict[str, Any], set[int] | None, set[int] | None]] = []
                for slot_idx, ent in enumerate(entries):
                    nrows = int(ent["num_rows"])
                    if nrows == 0:
                        continue
                    del_rows_set = del_rows_by_chunk.get(ent["chunk_uuid_hex"])
                    if del_rows_set is not None and len(del_rows_set) >= nrows:
                        continue
                    parent_rows_set: set[int] | None = None
                    if parent_v_chunks is not None:
                        pvc = parent_v_chunks.get(ent["chunk_uuid_hex"])
                        if pvc is None or not pvc.get("rows"):
                            continue
                        parent_rows_set = {int(r) for r in pvc["rows"]}
                    # ZoneMap pruning fast path across base + sidecar + default values (skips chunk reads!)
                    if isinstance(where, ColumnExpr):
                        zm_by_name: dict[str, dict[str, Any]] = {}
                        base_zm_by_flid = {int(zm["column_id"]): zm for zm in ent.get("zone_maps", [])}
                        for flid, zm in base_zm_by_flid.items():
                            bname = flid_to_base_name.get(flid)
                            if bname is not None:
                                zm_by_name[bname] = zm
                        for lid in referenced_sidecar_layers:
                            slots = sidecar_cache.get((lid, p_idx), [])
                            slot = slots[slot_idx] if slot_idx < len(slots) else None
                            if slot is not None:
                                if (int(slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0:
                                    continue
                                s_map = sidecar_flid_to_name.get(lid, {})
                                for zm in slot.get("zone_maps", []):
                                    sname = s_map.get(int(zm["column_id"]))
                                    if sname is not None:
                                        zm_by_name[sname] = zm
                            else:
                                for _flid, sname in sidecar_flid_to_name.get(lid, {}).items():
                                    if sname not in where_ref_cols:
                                        continue
                                    cmeta = active[sname]
                                    res = res_map[int(cmeta["logical_column_id"])]
                                    if (int(res.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0:
                                        if int(res.get("fallback_layer_id", 0)) == 0:
                                            fb_zm = base_zm_by_flid.get(
                                                int(res.get("fallback_file_local_column_id", 0))
                                            )
                                            if fb_zm is not None:
                                                zm_by_name[sname] = fb_zm
                                    elif (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and cmeta.get(
                                        "default_value_bytes"
                                    ):
                                        def_zm = default_value_to_zone_map(cmeta)
                                        if def_zm is not None:
                                            zm_by_name[sname] = def_zm
                        if zm_by_name and where.zone_map_can_prune(zm_by_name, rs.ldv2_zone_map_can_prune):
                            continue
                    eval_tasks.append((slot_idx, ent, del_rows_set, parent_rows_set))

                def _eval_view_chunk(
                    task: tuple[int, dict[str, Any], set[int] | None, set[int] | None],
                ) -> tuple[dict[str, Any], float] | None:
                    t_slot, t_ent, t_del, t_par = task
                    t_nrows = int(t_ent["num_rows"])
                    batch = base_snap._read_chunk_columns(
                        p_idx, t_slot, t_ent, req_col_list, sidecar_page_cache=sidecar_cache
                    )
                    mask = (
                        np.asarray(eval_column_expr(where, batch, base_snap._active_columns_by_name()), dtype=np.bool_)
                        if isinstance(where, ColumnExpr)
                        else np.asarray(where(batch), dtype=np.bool_)
                    )
                    if mask.ndim != 1 or len(mask) != t_nrows:
                        raise ValueError(
                            f"create_view `where` mask must be 1-D with length {t_nrows}, got shape {mask.shape}"
                        )
                    surv_idx = np.flatnonzero(mask).astype(np.uint32).tolist()
                    if t_del:
                        surv_idx = [r for r in surv_idx if r not in t_del]
                    if t_par is not None:
                        surv_idx = [r for r in surv_idx if r in t_par]
                    if not surv_idx:
                        return None
                    chunk_w: list[float] | None = None
                    w_sum_local = float(len(surv_idx))
                    if weights is not None:
                        if isinstance(weights, ColumnExpr):
                            w_raw = eval_column_expr(weights, batch, base_snap._active_columns_by_name())
                        else:
                            try:
                                w_raw = weights(batch)
                            except KeyError as exc:
                                if not input_columns:
                                    raise ValueError(
                                        f"Custom callable `weights=` accessed column {exc} not referenced by "
                                        "`where=`; pass explicit `input_columns=[...]`"
                                    ) from exc
                                raise
                        w_arr = np.asarray(w_raw, dtype=np.float32)
                        if w_arr.ndim != 1 or len(w_arr) != t_nrows:
                            raise ValueError(
                                f"create_view `weights` must be 1-D with length {t_nrows}, got shape {w_arr.shape}"
                            )
                        w_sel = w_arr[surv_idx]
                        if np.any(~np.isfinite(w_sel)) or np.any(w_sel < 0.0):
                            raise ValueError("LDSV weights must be finite and >= 0.0")
                        chunk_w = [float(x) for x in w_sel.tolist()]
                        w_sum_local = float(np.sum(w_sel, dtype=np.float64))
                    return (
                        {"chunk_uuid_hex": t_ent["chunk_uuid_hex"], "rows": surv_idx, "weights": chunk_w},
                        w_sum_local,
                    )

                surviving_chunks: list[dict[str, Any]] = []
                page_selected = 0
                page_weight_sum = 0.0
                view_workers = (
                    max(1, int(max_workers)) if max_workers is not None else min(8, max(1, os.cpu_count() or 1))
                )
                if (
                    len(eval_tasks) > 1
                    and view_workers > 1
                    and isinstance(where, ColumnExpr)
                    and (weights is None or isinstance(weights, ColumnExpr))
                ):
                    with ThreadPoolExecutor(max_workers=min(view_workers, len(eval_tasks))) as vpool:
                        eval_results = list(vpool.map(_eval_view_chunk, eval_tasks))
                else:
                    eval_results = [_eval_view_chunk(t) for t in eval_tasks]
                for res_item in eval_results:
                    if res_item is None:
                        continue
                    sc_doc, w_sum_local = res_item
                    total_selected += len(sc_doc["rows"])
                    page_selected += len(sc_doc["rows"])
                    page_weight_sum += w_sum_local
                    surviving_chunks.append(sc_doc)

                view_page_row_prefix.append(view_page_row_prefix[-1] + page_selected)
                view_page_weight_prefix.append(view_page_weight_prefix[-1] + page_weight_sum)
                if not surviving_chunks:
                    # 0 surviving rows across entire page -> [0u8; 32] sentinel!
                    view_page_hashes.append(_ZERO_HASH)
                else:
                    if not has_weights:
                        w_codec = LDSV_WEIGHTS_F32
                    else:
                        first_w: float | None = None
                        all_uniform = True
                        for sc in surviving_chunks:
                            for wv in sc["weights"] or []:
                                if first_w is None:
                                    first_w = wv
                                elif wv != first_w:
                                    all_uniform = False
                                    break
                            if not all_uniform:
                                break
                        w_codec = LDSV_WEIGHTS_UNIFORM_F32 if all_uniform else LDSV_WEIGHTS_F32
                    ldsv_bytes, ldsv_hash_hex = rs.ldv2_encode_ldsv_page(
                        json.dumps(surviving_chunks), has_weights, w_codec
                    )
                    vp_path = f"selections/{view_name}/{ldsv_hash_hex}.lds"
                    self._repo._get_store().put(vp_path, ldsv_bytes, False)
                    new_ca_keys.append(vp_path)
                    view_page_hashes.append(_hex_to_uuid_list(ldsv_hash_hex))

            # CAS commit with safe auto-rebase for disjoint view names!
            cur_ref_doc, cur_ref_meta = ref_doc, ref_meta
            cur_snap = base_snap
            for _attempt in range(8):
                new_root = json.loads(json.dumps(cur_snap._root))
                views_list = new_root.get("selection_views", [])
                cur_same_view = next((v for v in views_list if v["view_name"] == view_name), None)
                if not overwrite and cur_same_view is not None:
                    if exist_ok:
                        return cur_snap
                    raise ViewExistsError(f"Selection view {view_name!r} added concurrently")
                if overwrite:
                    if cur_snap.id != base_snap.id and cur_same_view != orig_view_entry:
                        cur_v_hashes = (
                            list(cur_same_view.get("view_page_hashes") or []) if cur_same_view is not None else []
                        )
                        orig_v_hashes = (
                            list(orig_view_entry.get("view_page_hashes") or []) if orig_view_entry is not None else []
                        )
                        same_unchanged = (
                            orig_view_entry is not None
                            and cur_same_view is not None
                            and cur_same_view.get("parent_view") == orig_view_entry.get("parent_view")
                            and cur_same_view.get("predicate_desc") == orig_view_entry.get("predicate_desc")
                            and cur_same_view.get("predicate_expr_json", "")
                            == orig_view_entry.get("predicate_expr_json", "")
                            and cur_same_view.get("weights_expr_json", "")
                            == orig_view_entry.get("weights_expr_json", "")
                            and cur_v_hashes[:num_pages] == orig_v_hashes[:num_pages]
                        )
                        if not same_unchanged:
                            raise ConcurrentCommitConflictError(
                                f"Selection view {view_name!r} was modified concurrently during overwrite=True"
                            )
                    views_list = [v for v in views_list if v["view_name"] != view_name]

                cur_num_pages = len(new_root["base_pages"]["page_hashes"])
                padded = list(view_page_hashes)
                padded_vrp = list(view_page_row_prefix)
                padded_vwp = list(view_page_weight_prefix)
                if cur_num_pages > len(padded):
                    extra = cur_num_pages - len(padded)
                    padded.extend([_ZERO_HASH] * extra)
                    padded_vrp.extend([int(padded_vrp[-1])] * extra)
                    padded_vwp.extend([float(padded_vwp[-1])] * extra)

                pred_expr_json = column_expr_to_json(where) if isinstance(where, ColumnExpr) else ""
                weights_expr_json = (
                    column_expr_to_json(weights)
                    if (isinstance(where, ColumnExpr) and isinstance(weights, ColumnExpr))
                    else ""
                )
                # If weights is a custom callable, view cannot be auto-refreshed without it.
                if weights is not None and not isinstance(weights, ColumnExpr):
                    pred_expr_json = ""
                    weights_expr_json = ""
                rebased_extra = cur_num_pages > num_pages

                views_list.append(
                    {
                        "view_name": view_name,
                        "parent_view": parent_view,
                        "total_selected_rows": total_selected,
                        "predicate_desc": pred_desc,
                        "predicate_expr_json": pred_expr_json,
                        "weights_expr_json": weights_expr_json,
                        "stale": bool(rebased_extra and not pred_expr_json),
                        "view_page_hashes": padded,
                        "view_page_row_prefix": padded_vrp,
                        "view_page_weight_prefix": padded_vwp,
                    }
                )
                new_root["selection_views"] = views_list
                if rebased_extra and pred_expr_json:
                    _refresh_views_in_root(
                        self._repo,
                        new_root,
                        page_indices=set(range(num_pages, cur_num_pages)),
                        modified_cols=None,
                        new_ca_keys=new_ca_keys,
                        max_workers=max_workers,
                        view_names={view_name},
                    )

                try:
                    return self._repo._commit_new_snapshot(
                        branch_name=self.name,
                        parent_ref_doc=cur_ref_doc,
                        parent_ref_meta=cur_ref_meta,
                        new_root=new_root,
                        tx_id=tx_id,
                        lease=lease,
                        newly_written_ca_keys=new_ca_keys,
                        message=message or f"Create selection view {view_name!r} ({total_selected} rows)",
                        author=author,
                        metadata=metadata,
                        key_id=enc_key_id,
                    )
                except ConcurrentCommitConflictError:
                    cur_ref_doc, cur_ref_meta = self._repo._read_branch_ref_or_deleted(self.name)
                    cur_snap = self._repo.snapshot(cur_ref_doc["snapshot_id"])
                    if not self._is_append_only_descendant(base_snap, cur_snap):
                        raise ConcurrentCommitConflictError("Branch rewritten; cannot rebase create_view")
                    if cur_snap._root.get("deletion_vector") != base_snap._root.get("deletion_vector"):
                        raise ConcurrentCommitConflictError(
                            "Deletion vector changed concurrently; cannot rebase create_view"
                        )
                    empty_expr_view = (
                        is_empty_repo
                        and isinstance(where, ColumnExpr)
                        and (weights is None or isinstance(weights, ColumnExpr))
                    )
                    if not empty_expr_view and not self._referenced_columns_unchanged(
                        base_snap, cur_snap, req_col_list
                    ):
                        raise ConcurrentCommitConflictError(
                            "Referenced columns changed concurrently; cannot rebase create_view"
                        )
                    if parent_view:
                        cur_pv = next(
                            (v for v in cur_snap._root.get("selection_views", []) if v["view_name"] == parent_view),
                            None,
                        )
                        if (
                            cur_pv is None
                            or parent_v_entry is None
                            or cur_pv["view_page_hashes"][:num_pages] != parent_v_entry["view_page_hashes"][:num_pages]
                        ):
                            raise ConcurrentCommitConflictError(
                                f"Parent view {parent_view!r} changed concurrently; cannot rebase create_view"
                            )
                    tx_id = uuid.uuid4().hex
            raise ConcurrentCommitConflictError(f"Exceeded CAS rebase retries on branch {self.name!r}")

    def rollback(
        self,
        target_ref: str | Snapshot | Branch | Tag,
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Auditable non-destructive forward rollback commit.

        Preserves `next_column_id = max(head.next_column_id, target.next_column_id)` and tombstones
        for any column IDs allocated after `target` so dropped IDs are NEVER reused!
        """
        self._repo._ensure_cas_verified()
        enc_key_id, _ = self._repo._resolve_write_encryption(key_id)
        target_snap = (
            target_ref
            if isinstance(target_ref, Snapshot)
            else target_ref.snapshot()
            if isinstance(target_ref, (Tag, Branch))
            else self._repo.ref(target_ref)
        )
        ref_doc, ref_meta = self.head_ref()
        head_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        tx_id = uuid.uuid4().hex

        # Peterson-checked temporary ReaderLease on target snapshot!
        with (
            ReaderLease(self._repo._get_store, target_snap.id) as target_lease,
            WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=head_snap.id) as w_lease,
        ):
            target_lease.assert_valid_before_mutation()
            new_root = json.loads(json.dumps(target_snap._root))
            new_root["meta"]["rollback_of_snapshot_id"] = target_snap.id
            next_cid = max(
                int(head_snap._root["meta"]["next_column_id"]),
                int(target_snap._root["meta"]["next_column_id"]),
            )
            # Preserve tombstones for any columns created after `target` (remapping colliding logical_column_ids!)
            target_uuids = {_uuid_list_to_hex(c["column_uuid"]) for c in new_root["schema"]["columns"]}
            used_lcids = {int(c["logical_column_id"]) for c in new_root["schema"]["columns"]}
            for c in head_snap._root["schema"]["columns"]:
                cu = _uuid_list_to_hex(c["column_uuid"])
                if cu not in target_uuids:
                    tomb = json.loads(json.dumps(c))
                    tomb["flags"] = int(tomb["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
                    if int(tomb["logical_column_id"]) in used_lcids:
                        tomb["logical_column_id"] = next_cid
                        next_cid += 1
                    used_lcids.add(int(tomb["logical_column_id"]))
                    new_root["schema"]["columns"].append(tomb)
            new_root["meta"]["next_column_id"] = next_cid

            return self._repo._commit_new_snapshot(
                branch_name=self.name,
                parent_ref_doc=ref_doc,
                parent_ref_meta=ref_meta,
                new_root=new_root,
                tx_id=tx_id,
                lease=w_lease,
                newly_written_ca_keys=[],
                message=message or f"Rollback {self.name!r} to {target_snap.id}",
                author=author,
                metadata=metadata,
                key_id=enc_key_id,
                rollback_of_snapshot_id=target_snap.id,
            )

    def merge(
        self,
        other: Branch | Snapshot | Tag | str,
        *,
        base: str | Snapshot | Branch | Tag | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Zero-copy 3-way merge of ``other`` into ``self``.

        Matches columns strictly by `column_uuid` and sidecar layers by `layer_name`.
        Always places `self`'s previous head at `parent_snapshot_ids[0]` for first-parent `~N`.
        """
        self._repo._ensure_cas_verified()
        enc_key_id, _ = self._repo._resolve_write_encryption(key_id)
        if isinstance(other, (Branch, Tag)):
            src_label = other.name
            src_snap = other.snapshot()
        elif isinstance(other, Snapshot):
            src_label = other.id
            src_snap = other
        else:
            src_label = str(other)
            src_snap = self._repo.ref(src_label)
        dst_ref_doc, dst_ref_meta = self.head_ref()
        dst_snap = self._repo.snapshot(dst_ref_doc["snapshot_id"])

        if dst_snap.id == src_snap.id or self._repo._is_ancestor(src_snap.id, dst_snap.id):
            return dst_snap

        lca_snap = (
            (
                base
                if isinstance(base, Snapshot)
                else base.snapshot()
                if isinstance(base, (Branch, Tag))
                else self._repo.ref(base)
            )
            if base is not None
            else self._repo._find_unique_lca(dst_snap, src_snap)
        )

        tx_id = uuid.uuid4().hex

        with (
            ReaderLease(self._repo._get_store, src_snap.id) as src_lease,
            WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=dst_snap.id) as w_lease,
        ):
            src_lease.assert_valid_before_mutation()
            merged_root = _compute_three_way_merge(lca_snap._root, dst_snap._root, src_snap._root)
            merge_ca_keys: list[str] = []
            if merged_root.get("selection_views"):
                n_lca_pages = len(lca_snap._root["base_pages"]["page_hashes"])
                n_merged_pages = len(merged_root["base_pages"]["page_hashes"])
                if n_merged_pages > n_lca_pages:
                    _refresh_views_in_root(
                        self._repo,
                        merged_root,
                        page_indices=set(range(n_lca_pages, n_merged_pages)),
                        modified_cols=None,
                        new_ca_keys=merge_ca_keys,
                    )
            return self._repo._commit_new_snapshot(
                branch_name=self.name,
                parent_ref_doc=dst_ref_doc,
                parent_ref_meta=dst_ref_meta,
                new_root=merged_root,
                tx_id=tx_id,
                lease=w_lease,
                newly_written_ca_keys=merge_ca_keys,
                extra_parent_ids=[src_snap.id],
                message=message or f"Merge {src_label!r} into {self.name!r}",
                author=author,
                metadata=metadata,
                key_id=enc_key_id,
            )

    def update(
        self,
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
        """Modify samples on this branch via copy-on-write MVCC commit.

        Supports:
        - Row index mapping or list: ``branch.update({0: {"label": 7}})`` or
          ``branch.update({"label": 7}, indices=[0, 5])``
        - Key column lookup: ``branch.update({"img_42": {"label": 7}}, on="id")`` or
          ``branch.update([{"id": "img_42", "label": 7}], on="id")``
        - Predicate patch / expressions / transform: ``branch.update({"label": -1}, where=ld.col("score") < 0.2)`` or
          ``branch.update({"score": ld.col("score") * 1.1}, where=ld.col("split") == "train")`` or
          ``branch.update(lambda row: {"caption": row["caption"].strip()}, where=ld.col("source") == "web")``

        With ``strategy="auto"`` (default) or ``"overlay"``, narrow updates write lightweight sparse
        row-patch or dense column overlays in Rust without rewriting untouched columns.
        Pass ``strategy="rewrite"`` to physically rewrite touched base chunks in place.
        """
        from litdata.ldv2.crud import branch_update

        return branch_update(
            self,
            updates,
            indices=indices,
            where=where,
            on=on,
            input_columns=input_columns,
            codecs=codecs,
            strategy=strategy,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def delete(
        self,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        *,
        indices: Iterable[int] | None = None,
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
        """Delete samples on this branch via copy-on-write MVCC commit.

        Pass a predicate positionally or via keyword (``branch.delete(col("x") < 0.2)`` / ``where=...``),
        or ``indices=[...]``, or ``on="id", keys=[...]``.
        With ``strategy="auto"`` (default) or ``"dv"``, deletes write compact RoaringBitmap Deletion Vectors
        (``deletions/<blake3>.ldsv``) without rewriting base chunks; call ``branch.compact()`` to physically
        reclaim tombstoned rows and ``repo.gc(...)`` to reclaim unreferenced storage.
        Pass ``strategy="rewrite"`` to physically rewrite touched chunks immediately.
        """
        if isinstance(where, (list, tuple, set, range, np.ndarray)):
            raise TypeError("Pass row indices via `delete(indices=[...])`, not positionally.")
        from litdata.ldv2.crud import branch_delete

        return branch_delete(
            self,
            indices=indices,
            where=where,
            on=on,
            keys=keys,
            input_columns=input_columns,
            codecs=codecs,
            strategy=strategy,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def upsert(
        self,
        records: Iterable[dict[str, Any]],
        *,
        on: str,
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str = "auto",
        allow_new_columns: bool = False,
        max_workers: int | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Atomically update rows matching key column ``on=`` and append new rows in one MVCC snapshot."""
        from litdata.ldv2.crud import branch_upsert

        return branch_upsert(
            self,
            records,
            on=on,
            chunk_size=chunk_size,
            chunk_bytes=parse_byte_size(chunk_bytes),
            codecs=codecs,
            strategy=strategy,
            allow_new_columns=allow_new_columns,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def compact(
        self,
        *,
        chunk_bytes: int | str | None = None,
        target_chunk_bytes: int | str | None = None,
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
        """Re-pack fragmented chunks into evenly sized ``.ld2`` shards in one atomic MVCC commit.

        Physically strips Deletion Vector tombstones and resolves sparse/dense column overlays.
        Pass ``fold_sidecars=True`` to merge sidecar columns into base chunks, or ``view="name"``
        to physically materialize a filtered selection view as the new base dataset.
        """
        from litdata.ldv2.crud import branch_compact

        if chunk_bytes is not None and target_chunk_bytes is not None:
            raise ValueError("Pass either `chunk_bytes=` or `target_chunk_bytes=`, not both.")
        raw_bytes = (
            chunk_bytes
            if chunk_bytes is not None
            else (target_chunk_bytes if target_chunk_bytes is not None else "64MB")
        )
        eff_bytes = parse_byte_size(raw_bytes)

        return branch_compact(
            self,
            target_chunk_bytes=eff_bytes,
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

    def __repr__(self) -> str:
        return f"Branch(name={self.name!r})"


class BranchView(DatasetView):
    """Lightweight handle bound to one selection view on a live :class:`Branch`."""

    def __init__(
        self,
        branch: Branch,
        name: str,
        *,
        columns: Sequence[str] | None = None,
    ) -> None:
        self._branch = branch
        self.name = str(name)
        self._columns = _normalize_view_columns(branch.columns, columns) if columns is not None else None

    @property
    def branch(self) -> Branch:
        return self._branch

    def snapshot(self) -> Snapshot:
        return self._branch.snapshot()

    def select(self, columns: Sequence[str] | str) -> BranchView:
        """Return a new live :class:`BranchView` projected to ``columns``."""
        proj = _normalize_view_columns(self.columns, columns)
        return BranchView(self._branch, self.name, columns=proj)

    def refresh(
        self,
        *,
        max_workers: int | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Re-evaluate this declarative view against the branch HEAD."""
        return self._branch.refresh_views(
            self.name,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def __repr__(self) -> str:
        if self._columns is not None:
            return f"BranchView(branch={self._branch.name!r}, name={self.name!r}, columns={self._columns!r})"
        return f"BranchView(branch={self._branch.name!r}, name={self.name!r})"
