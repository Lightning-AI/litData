# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Mutable ``Branch`` and atomic metadata ``Transaction`` handles for LDV2 repositories."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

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
from litdata.ldv2.exceptions import (
    ConcurrentCommitConflictError,
    SchemaEvolutionError,
    ViewExistsError,
)
from litdata.ldv2.leases import ReaderLease, WriterLease
from litdata.ldv2.merge import _compute_three_way_merge
from litdata.ldv2.snapshot import Snapshot, Tag
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_NULLABLE,
    COL_SCHEMA_FLAG_TOMBSTONED,
    FLAG_SPARSE_PATCH,
    LDSV_WEIGHTS_F32,
    LDSV_WEIGHTS_UNIFORM_F32,
    SAFE_WIDENINGS,
    TYPE_FIXED_TENSOR,
    TYPE_ID_TO_TORCH_DTYPE,
    TYPE_LIST,
    TYPE_NAME_TO_ID,
    TYPE_VAR_TENSOR,
    ColumnExpr,
    default_value_to_zone_map,
    infer_and_pack_columns,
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

    def update(
        self,
        updates: Any,
        *,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        on: str | None = None,
        input_columns: list[str] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str | None = None,
    ) -> Transaction:
        if on is not None and where is not None:
            raise ValueError("Cannot specify both `on=` and `where=` in transaction.update()")
        eff_strategy = strategy or self._strategy
        if eff_strategy not in ("auto", "overlay", "rewrite"):
            raise ValueError(f"Unknown update strategy {eff_strategy!r}; expected 'auto', 'overlay', or 'rewrite'")
        self._has_data_ops = True
        self._ops.append(
            (
                "update",
                {
                    "updates": updates,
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
        *,
        indices: Iterable[int] | None = None,
        where: ColumnExpr | Callable[[dict[str, Any]], Any] | None = None,
        on: str | None = None,
        keys: Iterable[Any] | None = None,
        input_columns: list[str] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str | None = None,
    ) -> Transaction:
        modes = sum(x is not None for x in (indices, where, on))
        if modes != 1:
            raise ValueError("transaction.delete() requires exactly one of `indices=`, `where=`, or `on=`")
        if on is not None and keys is None:
            raise ValueError("transaction.delete(on=...) requires `keys=...`")
        if on is None and keys is not None:
            raise ValueError("transaction.delete(keys=...) requires `on=...`")
        eff_strategy = strategy or self._strategy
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
        chunk_bytes: int = 64 * 1024 * 1024,
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str | None = None,
    ) -> Transaction:
        self._has_data_ops = True
        self._ops.append(
            (
                "upsert",
                {
                    "records": list(records),
                    "on": on,
                    "chunk_size": chunk_size,
                    "chunk_bytes": chunk_bytes,
                    "codecs": codecs,
                    "strategy": strategy or self._strategy,
                },
            )
        )
        return self

    def append(
        self,
        records: Iterable[dict[str, Any]],
        *,
        chunk_size: int | None = None,
        chunk_bytes: int = 64 * 1024 * 1024,
        codecs: dict[str, tuple[int, int]] | None = None,
    ) -> Transaction:
        self._has_data_ops = True
        self._ops.append(
            (
                "append",
                {
                    "records": list(records),
                    "chunk_size": chunk_size,
                    "chunk_bytes": chunk_bytes,
                    "codecs": codecs,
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
                self._ops, message=self._message, author=self._author, metadata=self._metadata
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
                            c["elem_dtype_id"] = target_tid
                            changed = True
                    else:
                        if target_tid != cur_tid and target_tid not in SAFE_WIDENINGS.get(cur_tid, set()):
                            raise SchemaEvolutionError(
                                f"Unsafe/narrowing cast on column {col_name!r}: {cur_tid} -> {target_tid}"
                            )
                        if cur_tid != target_tid:
                            c["logical_type_id"] = target_tid
                            changed = True
                    cu_hex = _uuid_list_to_hex(c["column_uuid"]) if "column_uuid" in c else ""
                    orig_cname = orig_name_by_uuid.get(cu_hex, col_name)
                    cast_updates.append((col_name, orig_cname, cu_hex, target_tid))
                    break
            if not found:
                raise SchemaEvolutionError(f"Cannot cast missing column {col_name!r}")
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
    ) -> Snapshot:
        return self._apply_metadata_ops(
            [("rename", dict(mapping))],
            message=message or f"Rename columns {mapping}",
            author=author,
            metadata=metadata,
        )

    def drop_columns(
        self,
        names: list[str] | Iterable[str],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        name_list = list(names)
        return self._apply_metadata_ops(
            [("drop", name_list)],
            message=message or f"Drop columns {name_list}",
            author=author,
            metadata=metadata,
        )

    def cast_columns(
        self,
        mapping: dict[str, str | int],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        return self._apply_metadata_ops(
            [("cast", dict(mapping))],
            message=message or f"Cast columns {mapping}",
            author=author,
            metadata=metadata,
        )

    def _apply_metadata_ops(
        self,
        ops: list[tuple[str, Any]],
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        self._repo._ensure_cas_verified()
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
        records: Iterable[dict[str, Any]],
        *,
        chunk_size: int | None = None,
        chunk_bytes: int = 64 * 1024 * 1024,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        """Appends new base chunks onto this branch as fresh position-independent `LDPG` page(s).

        Supports automatic zero-rewrite CAS rebase if another writer concurrently appended or added
        disjoint sidecars/views!
        """
        self._repo._ensure_cas_verified()
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])
        tx_id = uuid.uuid4().hex

        active_cols = base_snap._active_columns_by_name()
        res_map = base_snap._resolution_by_logical_id()
        base_schema_by_name, col_ids = _base_column_layout(active_cols, res_map)
        nullable_base_cols = {
            name for name, c in base_schema_by_name.items() if (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) != 0
        }

        with WriterLease(self._repo._get_store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            dir_entries, appended_schemas, added_rows, new_ca_keys = self._repo._write_chunks_and_pages(
                records=records,
                col_ids=col_ids,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                codecs=codecs,
                key_id=key_id,
                columnar_batches=columnar_batches,
                nullable_cols=nullable_base_cols,
            )
            if not dir_entries:
                return base_snap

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
                pytree_spec_json=pytree_spec_json,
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
        if missing_cols:
            raise SchemaEvolutionError(f"Appended records are missing required base column(s): {sorted(missing_cols)}")
        extra_cols = set(app_by_name.keys()) - set(base_schema_by_name.keys())
        if extra_cols:
            raise SchemaEvolutionError(f"Appended records contain unknown column(s): {sorted(extra_cols)}")
        promote_to_var_tensor: set[str] = set()
        for cname, base_c in base_schema_by_name.items():
            inc = app_by_name[cname]
            if inc.get("_all_null"):
                continue
            b_tid = int(base_c["logical_type_id"])
            i_tid = int(inc["logical_type_id"])
            if inc.get("_empty_list"):
                if b_tid != TYPE_LIST or int(base_c.get("list_depth", 0)) != int(inc.get("list_depth", 0)):
                    raise SchemaEvolutionError(
                        f"Incompatible dtype for appended column {cname!r}: "
                        f"empty list (list_depth={int(inc.get('list_depth', 0))}) vs "
                        f"(type_id={b_tid}, list_depth={int(base_c.get('list_depth', 0))})"
                    )
                continue
            if b_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and i_tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR):
                b_ed = int(base_c.get("elem_dtype_id", 0))
                i_ed = int(inc.get("elem_dtype_id", 0))
                if b_ed != i_ed and b_ed not in SAFE_WIDENINGS.get(i_ed, set()):
                    raise SchemaEvolutionError(
                        f"Incompatible tensor element dtype for appended column {cname!r}: {i_ed} vs {b_ed}"
                    )
                b_shape = list(base_c.get("shape", []))
                i_shape = list(inc.get("shape", []))
                if b_tid == TYPE_FIXED_TENSOR and i_tid == TYPE_FIXED_TENSOR and b_shape != i_shape:
                    if len(b_shape) == len(i_shape) and len(b_shape) > 0:
                        promote_to_var_tensor.add(cname)
                    else:
                        raise SchemaEvolutionError(
                            f"Incompatible tensor shape for appended column {cname!r}: {i_shape} vs {b_shape}"
                        )
                elif len(b_shape) != len(i_shape):
                    raise SchemaEvolutionError(
                        f"Incompatible tensor rank for appended column {cname!r}: {i_shape} vs {b_shape}"
                    )
                elif b_tid == TYPE_FIXED_TENSOR and i_tid == TYPE_VAR_TENSOR:
                    promote_to_var_tensor.add(cname)
            elif b_tid == TYPE_LIST and i_tid == TYPE_LIST:
                b_ed = int(base_c.get("elem_dtype_id", 0))
                i_ed = int(inc.get("elem_dtype_id", 0))
                b_ld = int(base_c.get("list_depth", 0))
                i_ld = int(inc.get("list_depth", 0))
                if b_ld != i_ld:
                    raise SchemaEvolutionError(
                        f"Incompatible list_depth for appended column {cname!r}: {i_ld} vs {b_ld}"
                    )
                if b_ed != i_ed and b_ed not in SAFE_WIDENINGS.get(i_ed, set()):
                    raise SchemaEvolutionError(
                        f"Incompatible list element dtype for appended column {cname!r}: {i_ed} vs {b_ed}"
                    )
            elif b_tid != i_tid and b_tid not in SAFE_WIDENINGS.get(i_tid, set()):
                raise SchemaEvolutionError(
                    f"Incompatible dtype for appended column {cname!r}: got type_id={i_tid}, expected {b_tid}"
                )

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
            # Reconcile pytree_spec_json across existing + appended chunks and bind column_uuids
            existing_pt = new_root["schema"].get("pytree_spec_json", "{}") or "{}"
            incoming_pt = pytree_spec_json or "{}"
            if existing_pt != "{}" or incoming_pt != "{}":
                from litdata.ldv2.pytree_codec import bind_pytree_spec_column_uuids

                merged_spec = merge_pytree_specs(existing_pt, incoming_pt)
                new_root["schema"]["pytree_spec_json"] = bind_pytree_spec_column_uuids(
                    merged_spec, new_root["schema"]["columns"]
                )
            # Promote FIXED_TENSOR -> VAR_TENSOR if appended chunks had different shapes of same rank+dtype
            if promote_to_var_tensor:
                for c in new_root["schema"]["columns"]:
                    if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] in promote_to_var_tensor:
                        c["logical_type_id"] = TYPE_VAR_TENSOR
                        c["shape"] = [0] * len(c.get("shape", []))
            # Append new pages to BASE_PAGE_TABLE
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
            for layer in new_root.get("sidecar_layers", []):
                layer["sidecar_page_hashes"].extend([_ZERO_HASH] * n_new_pages)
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

            # Propagate COL_SCHEMA_FLAG_NULLABLE if appended rows introduced nulls on any base column
            for c in new_root["schema"]["columns"]:
                if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0:
                    inc_c = app_by_name.get(c["name"])
                    if inc_c is not None and (int(inc_c["flags"]) & COL_SCHEMA_FLAG_NULLABLE) != 0:
                        c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_NULLABLE

            new_root["meta"]["total_rows"] = int(new_root["meta"]["total_rows"]) + added_rows
            new_root["meta"]["total_chunks"] = int(new_root["meta"]["total_chunks"]) + added_chunks
            new_root["meta"]["total_base_bytes"] = int(new_root["meta"].get("total_base_bytes", 0)) + added_bytes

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
        fn_or_cls: Callable[[dict[str, Any]], dict[str, Any]] | type,
        *,
        input_columns: list[str],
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

        is_cls_enricher = isinstance(fn_or_cls, type)
        tls_enricher = threading.local()

        def _get_callable() -> Callable[[dict[str, Any]], dict[str, Any]]:
            if not is_cls_enricher:
                return fn_or_cls
            inst: Any = getattr(tls_enricher, "fn", None)
            if inst is None:
                cls_ctor: Any = fn_or_cls
                inst = cls_ctor()
                tls_enricher.fn = inst
            return inst

        store = self._repo._get_store()
        is_local = store.is_local()
        local_root = self._repo._local_root() if is_local else ""
        enc_key_id = key_id if key_id is not None else self._repo._default_key_id
        dek = self._repo._dek_map[enc_key_id] if (enc_key_id and self._repo._dek_map) else None
        target_chunks: set[int] | None = set(chunk_indices) if chunk_indices is not None else None
        workers = max(1, int(max_workers))

        # Capture existing layer's active column schemas when doing subset replace=True
        existing_layer_cols_by_name: dict[str, dict[str, Any]] = {}
        existing_layer_orig_hashes: list[list[int]] | None = None
        if existing_layer_meta is not None:
            existing_layer_orig_hashes = [list(h) for h in existing_layer_meta["sidecar_page_hashes"]]
            old_lid = int(existing_layer_meta["layer_id"])
            res_map = base_snap._resolution_by_logical_id()
            for c in base_snap._root["schema"]["columns"]:
                if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0:
                    r_ent = res_map.get(int(c["logical_column_id"]))
                    if r_ent is not None and int(r_ent["layer_id"]) == old_lid:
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
            touched_sidecar_dirs: set[str] = set()
            touched_dirs_lock = threading.Lock()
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

            tasks: list[tuple[int, int, dict[str, Any]]] = []
            g_idx = 0
            for p_idx, entries in enumerate(all_page_entries):
                for slot_idx, ent in enumerate(entries):
                    nrows_ent = int(ent["num_rows"])
                    if nrows_ent > 0 and (target_chunks is None or g_idx in target_chunks):
                        del_set = del_rows_by_page.get(p_idx, {}).get(str(ent["chunk_uuid_hex"]))
                        if not del_set or len(del_set) < nrows_ent:
                            tasks.append((p_idx, slot_idx, ent))
                    g_idx += 1

            if not tasks:
                return base_snap

            results_by_page: list[list[dict[str, Any] | None]] = [list(s) for s in existing_slots_by_page]

            def _enrich_one(task: tuple[int, int, dict[str, Any]]) -> tuple[int, int, dict[str, Any]]:
                nonlocal new_col_schemas, sidecar_col_ids
                p_idx, slot_idx, ent = task
                nrows = int(ent["num_rows"])
                del_set = del_rows_by_page.get(p_idx, {}).get(str(ent["chunk_uuid_hex"]))
                surviving_rows = [r for r in range(nrows) if r not in del_set] if del_set else None
                local_sc_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                in_cols = base_snap._read_chunk_columns(
                    p_idx,
                    slot_idx,
                    ent,
                    input_columns,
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
                # Re-expand to physical chunk length `nrows` when DV tombstones exist (deleted slots are never read).
                if surviving_rows is not None:
                    expanded_out: dict[str, Any] = {}
                    for out_k, out_v in acc_out.items():
                        if isinstance(out_v, np.ndarray):
                            full_arr = np.empty((nrows, *out_v.shape[1:]), dtype=out_v.dtype)
                            full_arr[:] = out_v[0]
                            full_arr[surviving_rows] = out_v
                            expanded_out[out_k] = full_arr
                        else:
                            fill_v = out_v[0]
                            full_list = [fill_v] * nrows
                            for pos, phys_r in enumerate(surviving_rows):
                                full_list[phys_r] = out_v[pos]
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
                        if sd.get("_all_null"):
                            # Subset chunk had all nulls -> adopt existing column schema + nullability.
                            sd["logical_type_id"] = int(prev_c["logical_type_id"])
                            sd["elem_dtype_id"] = int(prev_c.get("elem_dtype_id", 0))
                            sd["list_depth"] = int(prev_c.get("list_depth", 0))
                            sd["shape"] = list(prev_c.get("shape", []))
                            sd["flags"] = int(prev_c.get("flags", 0)) | COL_SCHEMA_FLAG_NULLABLE
                            sd.pop("_all_null", None)
                        elif sd.get("_empty_list"):
                            if int(prev_c["logical_type_id"]) != TYPE_LIST or int(prev_c.get("list_depth", 0)) != int(
                                sd.get("list_depth", 0)
                            ):
                                raise SchemaEvolutionError(
                                    f"Subset replace=True on layer {layer_name!r} "
                                    f"changed schema of column {sd['name']!r}"
                                )
                            sd["elem_dtype_id"] = int(prev_c.get("elem_dtype_id", 0))
                            sd["shape"] = list(prev_c.get("shape", []))
                            prev_null = int(prev_c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE
                            sd["flags"] = int(sd.get("flags", 0)) | prev_null
                            sd.pop("_empty_list", None)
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
                            prev_null = int(prev_c.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE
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

                if is_local:
                    w_opts["sync_file"] = True
                    sc_dir = os.path.join(local_root, "sidecars", sidecar_uuid[:2])
                    os.makedirs(sc_dir, exist_ok=True)
                    sc_abs = os.path.join(sc_dir, f"{sidecar_uuid}.col.ld2")
                    dir_json = rs.ldv2_write_chunk_file(sc_abs, rust_cols, json.dumps(w_opts), dek)
                    with touched_dirs_lock:
                        touched_sidecar_dirs.add(sc_dir)
                else:
                    chunk_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
                    self._repo._get_store().put(
                        f"sidecars/{sidecar_uuid[:2]}/{sidecar_uuid}.col.ld2", chunk_bytes, False
                    )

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

            # Batch-sync touched local sidecar directories once before publishing manifest pages.
            if is_local and touched_sidecar_dirs:
                for dpath in touched_sidecar_dirs:
                    with contextlib.suppress(OSError):
                        dfd = os.open(dpath, os.O_RDONLY)
                        try:
                            os.fsync(dfd)
                        finally:
                            os.close(dfd)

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
                    if cur_same_layer is not None and existing_layer_orig_hashes is not None:
                        n_orig = len(existing_layer_orig_hashes)
                        cur_hashes = cur_same_layer["sidecar_page_hashes"]
                        if cur_hashes[:n_orig] != existing_layer_orig_hashes or any(
                            h != _ZERO_HASH for h in cur_hashes[n_orig:]
                        ):
                            raise ConcurrentCommitConflictError(
                                f"Sidecar layer {layer_name!r} was modified concurrently during replace=True"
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
                if cur_num_pages > len(padded_hashes):
                    padded_hashes.extend([_ZERO_HASH] * (cur_num_pages - len(padded_hashes)))

                # Remove old layer and tombstone ONLY columns that resolved to the replaced layer
                if replace and replaced_layer_ids:
                    for c in new_root["schema"]["columns"]:
                        if int(c["logical_column_id"]) in replaced_lcids:
                            c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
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
                    if not self._referenced_columns_unchanged(base_snap, cur_snap, input_columns):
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
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        """Creates a zero-copy pre-materialized Roaring `LDSV` selection view with ZoneMap pruning."""
        self._repo._ensure_cas_verified()
        view_name = validate_ref_name(name, kind="view")
        ref_doc, ref_meta = self.head_ref()
        base_snap = self._repo.snapshot(ref_doc["snapshot_id"])

        if not overwrite and view_name in base_snap.views:
            raise ViewExistsError(f"Selection view {view_name!r} already exists (pass overwrite=True)")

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
        missing_req = [c for c in req_col_list if c not in active]
        if missing_req:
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
                surviving_chunks: list[dict[str, Any]] = []
                page_selected = 0
                page_weight_sum = 0.0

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
                            layer = layers_by_id.get(lid)
                            if layer is None:
                                continue
                            ck = (lid, p_idx)
                            if ck not in sidecar_cache:
                                sidecar_cache[ck] = base_snap._load_sidecar_page(layer, p_idx)
                            slots = sidecar_cache[ck]
                            slot = slots[slot_idx] if slot_idx < len(slots) else None
                            if slot is not None:
                                # Sparse row patches only bound patched rows, NOT unpatched base rows!
                                # Never populate zm_by_name from a sparse patch (avoids false pruning).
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
                                        # fallback_layer_id > 0: conservatively omit from zm_by_name so pruning skips.
                                    elif (int(cmeta.get("flags", 0)) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0 and cmeta.get(
                                        "default_value_bytes"
                                    ):
                                        def_zm = default_value_to_zone_map(cmeta)
                                        if def_zm is not None:
                                            zm_by_name[sname] = def_zm
                        if zm_by_name and where.zone_map_can_prune(zm_by_name, rs.ldv2_zone_map_can_prune):
                            continue

                    batch = base_snap._read_chunk_columns(
                        p_idx, slot_idx, ent, req_col_list, sidecar_page_cache=sidecar_cache
                    )
                    mask = (
                        np.asarray(where.evaluate(batch), dtype=np.bool_)
                        if isinstance(where, ColumnExpr)
                        else np.asarray(where(batch), dtype=np.bool_)
                    )
                    if mask.ndim != 1 or len(mask) != nrows:
                        raise ValueError(
                            f"create_view `where` mask must be 1-D with length {nrows}, got shape {mask.shape}"
                        )
                    surv_idx = np.flatnonzero(mask).astype(np.uint32).tolist()
                    if del_rows_set:
                        surv_idx = [r for r in surv_idx if r not in del_rows_set]
                    if parent_rows_set is not None:
                        surv_idx = [r for r in surv_idx if r in parent_rows_set]
                    if not surv_idx:
                        continue

                    chunk_w: list[float] | None = None
                    if weights is not None:
                        if isinstance(weights, ColumnExpr):
                            w_raw = weights.evaluate(batch)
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
                        if w_arr.ndim != 1 or len(w_arr) != nrows:
                            raise ValueError(
                                f"create_view `weights` must be 1-D with length {nrows}, got shape {w_arr.shape}"
                            )
                        w_sel = w_arr[surv_idx]
                        if np.any(~np.isfinite(w_sel)) or np.any(w_sel < 0.0):
                            raise ValueError("LDSV weights must be finite and >= 0.0")
                        chunk_w = [float(x) for x in w_sel.tolist()]
                        page_weight_sum += float(np.sum(w_sel, dtype=np.float64))
                    else:
                        page_weight_sum += float(len(surv_idx))

                    total_selected += len(surv_idx)
                    page_selected += len(surv_idx)
                    surviving_chunks.append(
                        {
                            "chunk_uuid_hex": ent["chunk_uuid_hex"],
                            "rows": surv_idx,
                            "weights": chunk_w,
                        }
                    )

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
                if not overwrite and any(v["view_name"] == view_name for v in views_list):
                    raise ViewExistsError(f"Selection view {view_name!r} added concurrently")
                if overwrite:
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

                views_list.append(
                    {
                        "view_name": view_name,
                        "parent_view": parent_view,
                        "total_selected_rows": total_selected,
                        "predicate_desc": pred_desc,
                        "view_page_hashes": padded,
                        "view_page_row_prefix": padded_vrp,
                        "view_page_weight_prefix": padded_vwp,
                    }
                )
                new_root["selection_views"] = views_list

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
                    if not self._referenced_columns_unchanged(base_snap, cur_snap, req_col_list):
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
        target_ref: str | Snapshot | Tag,
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        """Auditable non-destructive forward rollback commit.

        Preserves `next_column_id = max(head.next_column_id, target.next_column_id)` and tombstones
        for any column IDs allocated after `target` so dropped IDs are NEVER reused!
        """
        self._repo._ensure_cas_verified()
        target_snap = (
            target_ref
            if isinstance(target_ref, Snapshot)
            else target_ref.snapshot()
            if isinstance(target_ref, Tag)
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
            )

    def merge(
        self,
        other: Branch | str,
        *,
        base: str | Snapshot | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        """Zero-copy 3-way merge of ``other`` into ``self``.

        Matches columns strictly by `column_uuid` and sidecar layers by `layer_name`.
        Always places `self`'s previous head at `parent_snapshot_ids[0]` for first-parent `~N`.
        """
        self._repo._ensure_cas_verified()
        if isinstance(other, Branch):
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
            (base if isinstance(base, Snapshot) else self._repo.ref(base))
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
            return self._repo._commit_new_snapshot(
                branch_name=self.name,
                parent_ref_doc=dst_ref_doc,
                parent_ref_meta=dst_ref_meta,
                new_root=merged_root,
                tx_id=tx_id,
                lease=w_lease,
                newly_written_ca_keys=[],
                extra_parent_ids=[src_snap.id],
                message=message or f"Merge {src_label!r} into {self.name!r}",
                author=author,
                metadata=metadata,
            )

    def update(
        self,
        updates: Mapping[Any, Any] | Iterable[Mapping[str, Any]] | Callable[[dict[str, Any]], dict[str, Any] | None],
        *,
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
        - Row index mapping: ``branch.update({0: {"label": 7}, 42: {"caption": "fixed"}})``
        - Key column lookup: ``branch.update({"img_42": {"label": 7}}, on="id")`` or
          ``branch.update([{"id": "img_42", "label": 7}], on="id")``
        - Predicate patch or transform: ``branch.update({"label": -1}, where=ld.col("score") < 0.2)`` or
          ``branch.update(lambda row: {"caption": row["caption"].strip()}, where=ld.col("source") == "web")``

        With ``strategy="auto"`` (default) or ``"overlay"``, narrow updates write lightweight sparse
        row-patch or dense column overlays in Rust without rewriting untouched columns.
        Pass ``strategy="rewrite"`` to physically rewrite touched base chunks in place.
        """
        from litdata.ldv2.crud import branch_update

        return branch_update(
            self,
            updates,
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
        """Delete samples on this branch via copy-on-write MVCC commit.

        Pass exactly one of ``indices=[...]``, ``where=ld.col(...)``, or ``on="id", keys=[...]``.
        With ``strategy="auto"`` (default) or ``"dv"``, deletes write compact RoaringBitmap Deletion Vectors
        (``deletions/<blake3>.ldsv``) without rewriting base chunks; call ``branch.compact()`` to physically
        reclaim tombstoned rows and ``repo.gc(...)`` to reclaim unreferenced storage.
        Pass ``strategy="rewrite"`` to physically rewrite touched chunks immediately.
        """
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
        chunk_bytes: int = 64 * 1024 * 1024,
        codecs: dict[str, tuple[int, int]] | None = None,
        strategy: str = "auto",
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
            chunk_bytes=chunk_bytes,
            codecs=codecs,
            strategy=strategy,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

    def compact(
        self,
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
        """Re-pack fragmented chunks into evenly sized ``.ld2`` shards in one atomic MVCC commit.

        Physically strips Deletion Vector tombstones and resolves sparse/dense column overlays.
        Pass ``fold_sidecars=True`` to merge sidecar columns into base chunks, or ``view="name"``
        to physically materialize a filtered selection view as the new base dataset.
        """
        from litdata.ldv2.crud import branch_compact

        return branch_compact(
            self,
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

    def __repr__(self) -> str:
        return f"Branch(name={self.name!r})"
