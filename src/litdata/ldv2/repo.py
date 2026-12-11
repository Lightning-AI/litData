# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""LDV2 Repository, Branch, Tag, Snapshot, Transaction, & StreamingDataset API (`ld.DatasetRepo`).

Built directly on top of Rust `_litdata_rs` (`Ldv2Store` powered by Apache Arrow `object_store`,
`ChunkReaderV2`, `LDSM`/`LDPG`/`LDSV` binary codecs, Range Planner, and crash-safe `NodeCache`).
Zero Python cloud-networking dependencies required.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import os
import threading
import time
import uuid
import warnings
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import _litdata_rs as rs
except ImportError:  # pragma: no cover - optional native extension

    class _MissingLitdataRs:
        def __getattr__(self, name: str) -> Any:
            raise ImportError(
                f"LDV2 requires the optional `litdata-rs` native extension (missing `_litdata_rs.{name}`). "
                "Install it with `pip install litdata-rs`."
            )

    rs = _MissingLitdataRs()
import numpy as np

from litdata.ldv2.exceptions import (
    AmbiguousMergeBaseError,
    AmbiguousRefError,
    BranchDeletedError,
    BranchExistsError,
    BranchNotFoundError,
    CasUnsupportedError,
    ConcurrentCommitConflictError,
    MergeConflictError,
    RefNotFoundError,
    SchemaEvolutionError,
    SnapshotGarbageCollectedError,
    SnapshotNotFoundError,
    TagExistsError,
    TagNotFoundError,
    VerificationError,
    ViewExistsError,
)
from litdata.ldv2.gc import GcReport, run_gc
from litdata.ldv2.leases import ReaderLease, WriterLease
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_TOMBSTONED,
    SAFE_WIDENINGS,
    TYPE_BINARY,
    TYPE_F16,
    TYPE_F32,
    TYPE_F64,
    TYPE_FIXED_TENSOR,
    TYPE_I8,
    TYPE_I16,
    TYPE_I32,
    TYPE_I64,
    TYPE_LIST,
    TYPE_NAME_TO_ID,
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UTF8,
    ColumnExpr,
    decode_rust_column,
    infer_and_pack_columns,
    parse_ref_expr,
    validate_ref_name,
)

_ZERO_HASH = [0] * 16
_ZERO_HASH_HEX = "0" * 32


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
    import zlib  # fallback checksum only for informational ref summary; LDSM has CRC32C

    doc: dict[str, Any] = {
        "format_version": 1,
        "ref_kind": ref_kind,
        "ref_name": ref_name,
        "snapshot_id": snapshot_id,
        "seq": seq,
        "parent_snapshot_ids": parent_snapshot_ids,
        "tx_id": tx_id_hex,
        "snapshot_uri": f"snapshots/{snapshot_id}.ldm",
        "snapshot_crc32c": zlib.crc32(snapshot_bytes) & 0xFFFFFFFF,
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
    if doc.get("ref_kind") != expected_kind or doc.get("ref_name") != expected_name:
        raise VerificationError(
            f"Ref mismatch: expected ({expected_kind!r}, {expected_name!r}), "
            f"got ({doc.get('ref_kind')!r}, {doc.get('ref_name')!r})"
        )
    sid = doc.get("snapshot_id", "")
    expected_uri = f"snapshots/{sid}.ldm"
    if doc.get("snapshot_uri") != expected_uri or ".." in sid or "/" in sid:
        raise VerificationError(f"Unsafe snapshot_uri in ref {expected_name!r}: {doc.get('snapshot_uri')!r}")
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
    chunks_checked: int = 0
    sidecar_chunks_checked: int = 0
    ok: bool = True


# =============================================================================
# Snapshot (Immutable, Read-Only)
# =============================================================================


class Snapshot:
    """Immutable view of a single committed LDV2 `LDSM` snapshot."""

    def __init__(self, repo: DatasetRepo, root: dict[str, Any]) -> None:
        self._repo = repo
        self._root = root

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
        return {
            c["name"]: c for c in self._root["schema"]["columns"] if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        }

    def _resolution_by_logical_id(self) -> dict[int, dict[str, Any]]:
        return {int(r["logical_column_id"]): r for r in self._root["resolution"]}

    def _sidecar_layer_by_id(self) -> dict[int, dict[str, Any]]:
        return {int(layer["layer_id"]): layer for layer in self._root.get("sidecar_layers", [])}

    def _view_entry(self, view_name: str) -> dict[str, Any]:
        for v in self._root.get("selection_views", []):
            if v["view_name"] == view_name:
                return v
        raise KeyError(f"Selection view {view_name!r} not found in snapshot {self.id!r}")

    def _load_base_page(self, page_idx: int) -> list[dict[str, Any]]:
        h_hex = _uuid_list_to_hex(self._root["base_pages"]["page_hashes"][page_idx])
        raw = self._repo._get_immutable(f"pages/{h_hex}.ldm", f"page:{h_hex}")
        kind, entries_json = rs.ldv2_decode_dir_page(raw)
        if kind != "base":
            raise VerificationError(f"Expected base LDPG at pages/{h_hex}.ldm")
        return json.loads(entries_json)

    def _load_sidecar_page(self, layer: dict[str, Any], page_idx: int) -> list[dict[str, Any] | None]:
        h_hex = _uuid_list_to_hex(layer["sidecar_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            return []
        raw = self._repo._get_immutable(
            f"sidecar_pages/{layer['layer_name']}/{h_hex}.ldm",
            f"spage:{layer['layer_name']}:{h_hex}",
        )
        kind, slots_json = rs.ldv2_decode_dir_page(raw)
        if kind != "sidecar":
            raise VerificationError(f"Expected sidecar LDPG at sidecar_pages/{layer['layer_name']}/{h_hex}.ldm")
        return json.loads(slots_json)

    def _load_view_page(
        self, view: dict[str, Any], page_idx: int, base_rows: dict[str, int]
    ) -> dict[str, dict[str, Any]]:
        h_hex = _uuid_list_to_hex(view["view_page_hashes"][page_idx])
        if h_hex == _ZERO_HASH_HEX:
            return {}
        raw = self._repo._get_immutable(
            f"selections/{view['view_name']}/{h_hex}.lds",
            f"vpage:{view['view_name']}:{h_hex}",
        )
        chunks = json.loads(rs.ldv2_decode_ldsv_page(raw, base_rows))
        return {c["chunk_uuid_hex"]: c for c in chunks}

    def _open_chunk_reader(self, rel_path: str, cache_key: str) -> rs.ChunkReaderV2:
        store = self._repo._get_store()
        if store.is_local():
            local_root = self._repo._local_root()
            return rs.ChunkReaderV2.open_file(os.path.join(local_root, rel_path), self._repo._dek_map)
        raw = self._repo._get_immutable(rel_path, cache_key)
        return rs.ChunkReaderV2.from_bytes(raw, self._repo._dek_map)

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
        sidecar_cols_by_layer: dict[int, list[tuple[str, dict[str, Any], int]]] = {}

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
                sidecar_cols_by_layer.setdefault(layer_id, []).append((name, c_meta, flid))

        out: dict[str, Any] = {}
        cu = base_entry["chunk_uuid_hex"]

        # 1. Read base chunk columns (local mmap OR Contract 3 remote HTTP Range-Request projection!)
        store = self._repo._get_store()
        if base_cols_to_read:
            base_rel = f"chunks/{cu[:2]}/{cu}.ld2"
            total_base_cols = sum(1 for r in res_map.values() if int(r["layer_id"]) == 0)
            if store.is_local() or len(base_cols_to_read) >= total_base_cols:
                reader = self._open_chunk_reader(base_rel, f"chunk:{cu}")
                file_names = reader.column_names()
                phys_names = [
                    file_names[flid] if flid < len(file_names) else logical_name
                    for logical_name, _, flid in base_cols_to_read
                ]
                raw_cols = (
                    reader.read_columns(phys_names)
                    if local_row_indices is None
                    else reader.take_columns_rows(phys_names, local_row_indices)
                )
            else:
                raw_cols, _, _ = store.read_chunk_columns_remote(
                    base_rel,
                    f"chunk:{cu}",
                    int(base_entry.get("chunk_bytes", 0)),
                    [flid for _, _, flid in base_cols_to_read],
                    [logical_name for logical_name, _, _ in base_cols_to_read],
                    row_indices=local_row_indices,
                    dek_map=self._repo._dek_map,
                )
            for (logical_name, c_meta, _), raw_col in zip(base_cols_to_read, raw_cols):
                target_tid = int(c_meta["logical_type_id"])
                target_ed = int(c_meta["elem_dtype_id"]) if target_tid == TYPE_FIXED_TENSOR else None
                out[logical_name] = decode_rust_column(raw_col, target_tid, target_ed)

        # 2. Read sidecar layer columns (verifying base_chunk_uuid + num_rows on EVERY read!)
        for layer_id, col_specs in sidecar_cols_by_layer.items():
            layer = layers_by_id[layer_id]
            cache_k = (layer_id, page_idx)
            if cache_k not in sidecar_page_cache:
                sidecar_page_cache[cache_k] = self._load_sidecar_page(layer, page_idx)
            slots = sidecar_page_cache[cache_k]
            slot = slots[chunk_slot] if chunk_slot < len(slots) else None
            if slot is None:
                n = int(base_entry["num_rows"]) if local_row_indices is None else len(local_row_indices)
                for logical_name, _, _ in col_specs:
                    out[logical_name] = [None] * n
                continue
            if slot["base_chunk_uuid_hex"] != cu or int(slot["num_rows"]) != int(base_entry["num_rows"]):
                raise VerificationError(f"Sidecar {slot['sidecar_uuid_hex']} binding mismatch against base chunk {cu}")
            su = slot["sidecar_uuid_hex"]
            sidecar_rel = f"sidecars/{su[:2]}/{su}.col.ld2"
            if store.is_local():
                s_reader = self._open_chunk_reader(sidecar_rel, f"sidecar:{su}")
                s_names = s_reader.column_names()
                s_phys_names = [
                    s_names[flid] if flid < len(s_names) else logical_name for logical_name, _, flid in col_specs
                ]
                s_raw_cols = (
                    s_reader.read_columns(s_phys_names)
                    if local_row_indices is None
                    else s_reader.take_columns_rows(s_phys_names, local_row_indices)
                )
            else:
                s_raw_cols, _, _ = store.read_chunk_columns_remote(
                    sidecar_rel,
                    f"sidecar:{su}",
                    int(slot.get("sidecar_bytes", 0)),
                    [flid for _, _, flid in col_specs],
                    [logical_name for logical_name, _, _ in col_specs],
                    row_indices=local_row_indices,
                    dek_map=self._repo._dek_map,
                )
            for (logical_name, c_meta, _), raw_col in zip(col_specs, s_raw_cols):
                target_tid = int(c_meta["logical_type_id"])
                target_ed = int(c_meta["elem_dtype_id"]) if target_tid == TYPE_FIXED_TENSOR else None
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
            pos_to_loc: dict[int, tuple[int, int, dict[str, Any], int]] = {}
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
        cls = globals().get("Ldv2StreamingDataset") or _build_ldv2_streaming_dataset_cls()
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


# =============================================================================
# Transaction (Atomic Multi-Op Metadata Commit)
# =============================================================================


class Transaction:
    """Batches multiple metadata mutations (`rename_columns`, `drop_columns`, `cast_columns`)
    into ONE atomic `LDSM` snapshot commit on `__exit__`.
    """

    def __init__(
        self, branch: Branch, message: str = "", author: str = "", metadata: dict[str, str] | None = None
    ) -> None:
        self._branch = branch
        self._message = message
        self._author = author
        self._metadata = metadata or {}
        self._ops: list[tuple[str, Any]] = []
        self.committed_snapshot: Snapshot | None = None

    def rename_columns(self, mapping: dict[str, str]) -> Transaction:
        self._ops.append(("rename", dict(mapping)))
        return self

    def drop_columns(self, names: list[str] | Iterable[str]) -> Transaction:
        self._ops.append(("drop", list(names)))
        return self

    def cast_columns(self, mapping: dict[str, str | int]) -> Transaction:
        self._ops.append(("cast", dict(mapping)))
        return self

    def __enter__(self) -> Transaction:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None or not self._ops:
            return
        self.committed_snapshot = self._branch._apply_metadata_ops(
            self._ops, message=self._message, author=self._author, metadata=self._metadata
        )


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
    ) -> Transaction:
        return Transaction(self, message=message, author=author, metadata=metadata)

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

        with WriterLease(self._repo._get_store(), tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            new_root = json.loads(json.dumps(base_snap._root))
            cols = new_root["schema"]["columns"]

            for op_kind, arg in ops:
                if op_kind == "rename":
                    active_names = {c["name"] for c in cols if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0}
                    for old_n, new_n in arg.items():
                        if old_n not in active_names:
                            raise SchemaEvolutionError(f"Cannot rename missing column {old_n!r}")
                        if new_n in active_names and new_n != old_n and new_n not in arg:
                            raise SchemaEvolutionError(f"Rename target {new_n!r} already exists")
                    for c in cols:
                        if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] in arg:
                            c["name"] = arg[c["name"]]
                elif op_kind == "drop":
                    for target in arg:
                        found = False
                        for c in cols:
                            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] == target:
                                c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
                                found = True
                                break
                        if not found:
                            raise SchemaEvolutionError(f"Cannot drop missing column {target!r}")
                elif op_kind == "cast":
                    for col_name, target_spec in arg.items():
                        target_tid = (
                            TYPE_NAME_TO_ID[target_spec.lower()] if isinstance(target_spec, str) else int(target_spec)
                        )
                        found = False
                        for c in cols:
                            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] == col_name:
                                found = True
                                cur_tid = int(c["logical_type_id"])
                                if cur_tid == TYPE_FIXED_TENSOR:
                                    cur_ed = int(c["elem_dtype_id"])
                                    if target_tid != cur_ed and target_tid not in SAFE_WIDENINGS.get(cur_ed, set()):
                                        raise SchemaEvolutionError(
                                            f"Unsafe/narrowing cast on tensor column {col_name!r}: "
                                            f"{cur_ed} -> {target_tid}"
                                        )
                                    c["elem_dtype_id"] = target_tid
                                else:
                                    if target_tid != cur_tid and target_tid not in SAFE_WIDENINGS.get(cur_tid, set()):
                                        raise SchemaEvolutionError(
                                            f"Unsafe/narrowing cast on column {col_name!r}: {cur_tid} -> {target_tid}"
                                        )
                                    c["logical_type_id"] = target_tid
                                break
                        if not found:
                            raise SchemaEvolutionError(f"Cannot cast missing column {col_name!r}")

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
        col_ids = {
            name: int(res_map[int(c["logical_column_id"])]["file_local_column_id"])
            for name, c in active_cols.items()
            if int(res_map[int(c["logical_column_id"])]["layer_id"]) == 0
        }

        with WriterLease(self._repo._get_store(), tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            dir_entries, _, added_rows, new_ca_keys = self._repo._write_chunks_and_pages(
                records=records,
                col_ids=col_ids,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                codecs=codecs,
                key_id=key_id,
            )
            if not dir_entries:
                return base_snap

            # Pack fresh LDPG page(s) (NEVER mutating prior pages -> zero-copy 3-way merge!)
            new_page_hashes, new_page_rows, page_ca_keys = self._repo._pack_and_upload_base_pages(dir_entries)
            new_ca_keys.extend(page_ca_keys)
            added_chunks = len(dir_entries)

            # CAS commit loop with safe auto-rebase (Contract 2 §2.3 step 5)
            cur_ref_doc, cur_ref_meta = ref_doc, ref_meta
            cur_snap = base_snap
            for _attempt in range(8):
                new_root = json.loads(json.dumps(cur_snap._root))
                # Append new pages to BASE_PAGE_TABLE
                prefix = [int(x) for x in new_root["base_pages"]["page_row_prefix"]]
                acc = prefix[-1]
                for pr in new_page_rows:
                    acc += pr
                    prefix.append(acc)
                new_root["base_pages"]["page_row_prefix"] = prefix
                new_root["base_pages"]["page_hashes"].extend(new_page_hashes)

                # Pad [0;16] sentinel in existing sidecar_layers and selection_views
                for layer in new_root.get("sidecar_layers", []):
                    layer["sidecar_page_hashes"].extend([_ZERO_HASH] * len(new_page_hashes))
                for view in new_root.get("selection_views", []):
                    view["view_page_hashes"].extend([_ZERO_HASH] * len(new_page_hashes))

                new_root["meta"]["total_rows"] = int(new_root["meta"]["total_rows"]) + added_rows
                new_root["meta"]["total_chunks"] = int(new_root["meta"]["total_chunks"]) + added_chunks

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
                    )
                except ConcurrentCommitConflictError:
                    # Re-read branch head & check safe rebase eligibility
                    cur_ref_doc, cur_ref_meta = self._repo._read_branch_ref_or_deleted(self.name)
                    cur_snap = self._repo.snapshot(cur_ref_doc["snapshot_id"])
                    if not self._repo._is_ancestor(base_snap.id, cur_snap.id):
                        raise ConcurrentCommitConflictError(
                            f"Branch {self.name!r} was force-reset or recreated; cannot auto-rebase"
                        )
                    # Verify base schema column_ids did not conflict
                    new_active = cur_snap._active_columns_by_name()
                    if set(col_ids.keys()) != {
                        n
                        for n, c in new_active.items()
                        if int(cur_snap._resolution_by_logical_id()[int(c["logical_column_id"])]["layer_id"]) == 0
                    }:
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
        """Zero-rewrite `.col.ld2` sidecar enrichment (Contract 2 §2.3 & §4.2).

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

        callable_fn = fn_or_cls() if isinstance(fn_or_cls, type) else fn_or_cls
        store = self._repo._get_store()
        is_local = store.is_local()
        local_root = self._repo._local_root() if is_local else ""
        enc_key_id = key_id if key_id is not None else self._repo._default_key_id
        dek = self._repo._dek_map[enc_key_id] if (enc_key_id and self._repo._dek_map) else None
        target_chunks: set[int] | None = set(chunk_indices) if chunk_indices is not None else None
        workers = max(1, int(max_workers))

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

        with WriterLease(store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            num_pages = len(base_snap._root["base_pages"]["page_hashes"])
            sidecar_page_hashes: list[list[int]] = []
            new_ca_keys: list[str] = []
            new_col_schemas: list[dict[str, Any]] | None = None
            sidecar_col_ids: dict[str, int] | None = None
            sidecar_col_uuids: dict[str, list[int]] = {}
            schema_lock = threading.Lock()
            touched_sidecar_dirs: set[str] = set()
            touched_dirs_lock = threading.Lock()
            base_snap_hash_hex = rs.ldv2_blake3_128_hex(base_snap.id.encode("utf-8"))

            # Preload base pages (and existing sidecar pages if doing subset replace)
            all_page_entries: list[list[dict[str, Any]]] = [base_snap._load_base_page(p) for p in range(num_pages)]
            existing_slots_by_page: list[list[dict[str, Any] | None]] = []
            if existing_layer_meta is not None and target_chunks is not None:
                existing_slots_by_page = [
                    base_snap._load_sidecar_page(existing_layer_meta, p_idx) for p_idx in range(num_pages)
                ]
            else:
                existing_slots_by_page = [[None] * len(all_page_entries[p_idx]) for p_idx in range(num_pages)]

            # Build flat task list of (p_idx, slot_idx, ent)
            tasks: list[tuple[int, int, dict[str, Any]]] = []
            g_idx = 0
            for p_idx, entries in enumerate(all_page_entries):
                for slot_idx, ent in enumerate(entries):
                    if int(ent["num_rows"]) > 0 and (target_chunks is None or g_idx in target_chunks):
                        tasks.append((p_idx, slot_idx, ent))
                    g_idx += 1

            if not tasks:
                return base_snap

            results_by_page: list[list[dict[str, Any] | None]] = [list(s) for s in existing_slots_by_page]

            def _enrich_one(task: tuple[int, int, dict[str, Any]]) -> tuple[int, int, dict[str, Any]]:
                nonlocal new_col_schemas, sidecar_col_ids
                p_idx, slot_idx, ent = task
                nrows = int(ent["num_rows"])
                local_sc_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                in_cols = base_snap._read_chunk_columns(
                    p_idx, slot_idx, ent, input_columns, sidecar_page_cache=local_sc_cache
                )
                acc_parts: dict[str, list[Any]] = {}
                for b_start in range(0, nrows, max(1, batch_size)):
                    b_end = min(nrows, b_start + max(1, batch_size))
                    sub_batch = {k: v[b_start:b_end] for k, v in in_cols.items()}
                    res_batch = callable_fn(sub_batch)
                    for out_k, out_v in res_batch.items():
                        acc_parts.setdefault(out_k, []).append(out_v)
                acc_out = _merge_batches(acc_parts)

                with schema_lock:
                    if sidecar_col_ids is None:
                        # Layer-local column_ids = 0..K-1 (enables zero-rewrite CAS rebase & 3-way merge!)
                        sidecar_col_ids = {k: idx for idx, k in enumerate(acc_out.keys())}
                        for k in acc_out:
                            sidecar_col_uuids[k] = list(uuid.uuid4().bytes)
                    local_col_ids = sidecar_col_ids

                n_packed, rust_cols, schema_descs = infer_and_pack_columns(acc_out, local_col_ids, codecs=codecs)
                if n_packed != nrows:
                    raise ValueError(f"Enricher returned {n_packed} rows for chunk with {nrows} rows")
                with schema_lock:
                    if new_col_schemas is None:
                        new_col_schemas = schema_descs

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
                    # Direct local write without per-chunk fsync (eliminates O(N) ext4 journal stalls);
                    # directories are synced once before the atomic manifest CAS commit.
                    w_opts["sync_file"] = False
                    sc_dir = os.path.join(local_root, "sidecars", sidecar_uuid[:2])
                    os.makedirs(sc_dir, exist_ok=True)
                    sc_abs = os.path.join(sc_dir, f"{sidecar_uuid}.col.ld2")
                    dir_json = rs.ldv2_write_chunk_file(sc_abs, rust_cols, json.dumps(w_opts), dek)
                    with touched_dirs_lock:
                        touched_sidecar_dirs.add(sc_dir)
                else:
                    chunk_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
                    store.put(f"sidecars/{sidecar_uuid[:2]}/{sidecar_uuid}.col.ld2", chunk_bytes, False)

                dir_obj = json.loads(dir_json)
                slot_doc = {
                    "sidecar_uuid_hex": sidecar_uuid,
                    "base_chunk_uuid_hex": ent["chunk_uuid_hex"],
                    "schema_fingerprint": dir_obj["schema_fingerprint"],
                    "chunk_bytes": dir_obj["chunk_bytes"],
                    "footer_off": dir_obj["footer_off"],
                    "num_rows": dir_obj["num_rows"],
                    "key_id": dir_obj["key_id"],
                    "footer_len": dir_obj["footer_len"],
                    "spans": dir_obj["spans"],
                    "zone_maps": dir_obj["zone_maps"],
                }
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

            for p_idx in range(num_pages):
                sp_bytes, sp_hash_hex = rs.ldv2_encode_sidecar_dir_page(json.dumps(results_by_page[p_idx]))
                sp_path = f"sidecar_pages/{layer_name}/{sp_hash_hex}.ldm"
                store.put(sp_path, sp_bytes, False)  # Always unconditional PutObject (resurrection guard!)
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
                if not replace and any(layer["layer_name"] == layer_name for layer in cur_layers):
                    raise ConcurrentCommitConflictError(f"Sidecar layer {layer_name!r} added concurrently")

                cur_active_names = {
                    c["name"]
                    for c in new_root["schema"]["columns"]
                    if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
                }
                if not replace:
                    overlap = cur_active_names & set(sidecar_col_ids.keys())
                    if overlap:
                        raise ConcurrentCommitConflictError(f"Column name collision during add_columns: {overlap}")

                next_cid = int(new_root["meta"]["next_column_id"])
                next_layer_id = max((int(layer["layer_id"]) for layer in cur_layers), default=0) + 1

                # Pad if concurrent append added pages beyond num_pages
                cur_num_pages = len(new_root["base_pages"]["page_hashes"])
                padded_hashes = list(sidecar_page_hashes)
                if cur_num_pages > len(padded_hashes):
                    padded_hashes.extend([_ZERO_HASH] * (cur_num_pages - len(padded_hashes)))

                # Remove old layer if replace=True
                if replace:
                    new_root["sidecar_layers"] = [layer for layer in cur_layers if layer["layer_name"] != layer_name]

                new_root["sidecar_layers"].append(
                    {
                        "layer_id": next_layer_id,
                        "layer_name": layer_name,
                        "base_snapshot_id": base_snap.id,
                        "sidecar_page_hashes": padded_hashes,
                    }
                )

                for sd in new_col_schemas:
                    cname = sd["name"]
                    if replace:
                        # Tombstone prior active column of same name
                        for c in new_root["schema"]["columns"]:
                            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0 and c["name"] == cname:
                                c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
                    lcid = next_cid
                    next_cid += 1
                    new_root["schema"]["columns"].append(
                        {
                            "column_uuid": sidecar_col_uuids[cname],
                            "logical_column_id": lcid,
                            "name": cname,
                            "logical_type_id": sd["logical_type_id"],
                            "elem_dtype_id": sd["elem_dtype_id"],
                            "flags": sd["flags"],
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
                    )
                except ConcurrentCommitConflictError:
                    cur_ref_doc, cur_ref_meta = self._repo._read_branch_ref_or_deleted(self.name)
                    cur_snap = self._repo.snapshot(cur_ref_doc["snapshot_id"])
                    if not self._repo._is_ancestor(base_snap.id, cur_snap.id):
                        raise ConcurrentCommitConflictError("Branch rewritten; cannot rebase add_columns")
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

        if isinstance(where, ColumnExpr):
            req_cols = set(where.referenced_columns())
            pred_desc = where.describe()
        else:
            if not input_columns:
                raise ValueError("Custom callable `where=` requires explicit `input_columns=[...]`")
            req_cols = set(input_columns)
            pred_desc = getattr(where, "__name__", "custom_predicate")

        if isinstance(weights, ColumnExpr):
            req_cols |= weights.referenced_columns()
        req_col_list = sorted(req_cols)

        # Map file-local column_id -> logical column name for base ZoneMap pruning
        active = base_snap._active_columns_by_name()
        res_map = base_snap._resolution_by_logical_id()
        flid_to_base_name: dict[int, str] = {}
        for cname, cmeta in active.items():
            res = res_map[int(cmeta["logical_column_id"])]
            if int(res["layer_id"]) == 0:
                flid_to_base_name[int(res["file_local_column_id"])] = cname

        store = self._repo._get_store()
        tx_id = uuid.uuid4().hex
        has_weights = weights is not None

        with WriterLease(store, tx_id=tx_id, base_snapshot_id=base_snap.id) as lease:
            num_pages = len(base_snap._root["base_pages"]["page_hashes"])
            view_page_hashes: list[list[int]] = []
            total_selected = 0
            new_ca_keys: list[str] = []

            for p_idx in range(num_pages):
                entries = base_snap._load_base_page(p_idx)
                sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
                surviving_chunks: list[dict[str, Any]] = []

                for slot_idx, ent in enumerate(entries):
                    nrows = int(ent["num_rows"])
                    if nrows == 0:
                        continue
                    # ZoneMap pruning fast path (skips reading chunk bytes completely!)
                    if isinstance(where, ColumnExpr):
                        zm_by_name: dict[str, dict[str, Any]] = {}
                        for zm in ent.get("zone_maps", []):
                            bname = flid_to_base_name.get(int(zm["column_id"]))
                            if bname is not None:
                                zm_by_name[bname] = zm
                        if zm_by_name and where.zone_map_can_prune(zm_by_name, rs.ldv2_zone_map_can_prune):
                            continue

                    batch = base_snap._read_chunk_columns(
                        p_idx, slot_idx, ent, req_col_list, sidecar_page_cache=sidecar_cache
                    )
                    mask = (
                        where.evaluate(batch)
                        if isinstance(where, ColumnExpr)
                        else np.asarray(where(batch), dtype=np.bool_)
                    )
                    surv_idx = np.flatnonzero(mask).astype(np.uint32).tolist()
                    if not surv_idx:
                        continue

                    chunk_w: list[float] | None = None
                    if weights is not None:
                        w_arr = (
                            weights.evaluate(batch)
                            if isinstance(weights, ColumnExpr)
                            else np.asarray(weights(batch), dtype=np.float32)
                        )
                        w_sel = np.asarray(w_arr, dtype=np.float32)[surv_idx]
                        if np.any(~np.isfinite(w_sel)) or np.any(w_sel < 0.0):
                            raise ValueError("LDSV weights must be finite and >= 0.0")
                        chunk_w = [float(x) for x in w_sel.tolist()]

                    total_selected += len(surv_idx)
                    surviving_chunks.append(
                        {
                            "chunk_uuid_hex": ent["chunk_uuid_hex"],
                            "rows": surv_idx,
                            "weights": chunk_w,
                        }
                    )

                if not surviving_chunks:
                    # 0 surviving rows across entire page -> [0u8; 16] sentinel!
                    view_page_hashes.append(_ZERO_HASH)
                else:
                    ldsv_bytes, ldsv_hash_hex = rs.ldv2_encode_ldsv_page(json.dumps(surviving_chunks), has_weights)
                    vp_path = f"selections/{view_name}/{ldsv_hash_hex}.lds"
                    store.put(vp_path, ldsv_bytes, False)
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
                if cur_num_pages > len(padded):
                    padded.extend([_ZERO_HASH] * (cur_num_pages - len(padded)))

                views_list.append(
                    {
                        "view_name": view_name,
                        "parent_view": parent_view,
                        "total_selected_rows": total_selected,
                        "predicate_desc": pred_desc,
                        "view_page_hashes": padded,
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
                    if not self._repo._is_ancestor(base_snap.id, cur_snap.id):
                        raise ConcurrentCommitConflictError("Branch rewritten; cannot rebase create_view")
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
        """Auditable non-destructive forward rollback commit (Contract 2 §2.4).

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
        store = self._repo._get_store()

        # Peterson-checked temporary ReaderLease on target snapshot!
        with (
            ReaderLease(store, target_snap.id) as target_lease,
            WriterLease(store, tx_id=tx_id, base_snapshot_id=head_snap.id) as w_lease,
        ):
            target_lease.assert_valid_before_mutation()
            new_root = json.loads(json.dumps(target_snap._root))
            new_root["meta"]["rollback_of_snapshot_id"] = target_snap.id
            new_root["meta"]["next_column_id"] = max(
                int(head_snap._root["meta"]["next_column_id"]),
                int(target_snap._root["meta"]["next_column_id"]),
            )
            # Preserve tombstones for any columns created after `target`
            target_uuids = {_uuid_list_to_hex(c["column_uuid"]) for c in new_root["schema"]["columns"]}
            for c in head_snap._root["schema"]["columns"]:
                cu = _uuid_list_to_hex(c["column_uuid"])
                if cu not in target_uuids:
                    tomb = json.loads(json.dumps(c))
                    tomb["flags"] = int(tomb["flags"]) | COL_SCHEMA_FLAG_TOMBSTONED
                    new_root["schema"]["columns"].append(tomb)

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
        """Zero-copy 3-way merge of `other` into `self` (Contract 2 §2.4).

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

        store = self._repo._get_store()
        tx_id = uuid.uuid4().hex

        with (
            ReaderLease(store, src_snap.id) as src_lease,
            WriterLease(store, tx_id=tx_id, base_snapshot_id=dst_snap.id) as w_lease,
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

    def __repr__(self) -> str:
        return f"Branch(name={self.name!r})"


# =============================================================================
# 3-Way Merge Engine (Keyed strictly by column_uuid & layer_name)
# =============================================================================


def _compute_three_way_merge(
    lca: dict[str, Any],
    dst: dict[str, Any],
    src: dict[str, Any],
) -> dict[str, Any]:
    merged = json.loads(json.dumps(dst))

    # 1. Base page appends: check whether both sides only appended pages after LCA
    lca_pages = [bytes(h).hex() for h in lca["base_pages"]["page_hashes"]]
    dst_pages = [bytes(h).hex() for h in dst["base_pages"]["page_hashes"]]
    src_pages = [bytes(h).hex() for h in src["base_pages"]["page_hashes"]]

    if dst_pages[: len(lca_pages)] != lca_pages or src_pages[: len(lca_pages)] != lca_pages:
        if dst_pages != src_pages:
            raise MergeConflictError("Conflicting CoW page modifications across branches")
        src_added_pages: list[list[int]] = []
        src_added_page_rows: list[int] = []
    else:
        src_added_pages = src["base_pages"]["page_hashes"][len(lca_pages) :]
        src_prefix = [int(x) for x in src["base_pages"]["page_row_prefix"]]
        src_added_page_rows = [src_prefix[i + 1] - src_prefix[i] for i in range(len(lca_pages), len(src_pages))]

    if src_added_pages:
        dst_prefix = [int(x) for x in merged["base_pages"]["page_row_prefix"]]
        acc = dst_prefix[-1]
        for r in src_added_page_rows:
            acc += r
            dst_prefix.append(acc)
        merged["base_pages"]["page_row_prefix"] = dst_prefix
        merged["base_pages"]["page_hashes"].extend(src_added_pages)
        merged["meta"]["total_rows"] = int(merged["meta"]["total_rows"]) + sum(src_added_page_rows)
        merged["meta"]["total_chunks"] = int(merged["meta"]["total_chunks"]) + (
            int(src["meta"]["total_chunks"]) - int(lca["meta"]["total_chunks"])
        )

    total_pages = len(merged["base_pages"]["page_hashes"])

    # 2. Merge sidecar layers strictly by `layer_name`
    lca_layers = {layer["layer_name"]: layer for layer in lca.get("sidecar_layers", [])}
    dst_layers = {layer["layer_name"]: layer for layer in merged.get("sidecar_layers", [])}
    src_layers = {layer["layer_name"]: layer for layer in src.get("sidecar_layers", [])}

    # Pad existing dst layers to cover src's appended pages
    for dl in merged.get("sidecar_layers", []):
        while len(dl["sidecar_page_hashes"]) < total_pages:
            dl["sidecar_page_hashes"].append(_ZERO_HASH)

    next_layer_id = max((int(layer["layer_id"]) for layer in merged.get("sidecar_layers", [])), default=0) + 1
    src_layer_id_remap: dict[int, int] = {0: 0}
    for lname, sl in src_layers.items():
        if lname in dst_layers:
            if sl["sidecar_page_hashes"] != dst_layers[lname]["sidecar_page_hashes"]:
                if (
                    lname in lca_layers
                    and dst_layers[lname]["sidecar_page_hashes"] == lca_layers[lname]["sidecar_page_hashes"]
                ):
                    # Only src modified this layer -> fast-forward layer
                    dst_layers[lname]["sidecar_page_hashes"] = list(sl["sidecar_page_hashes"])
                    while len(dst_layers[lname]["sidecar_page_hashes"]) < total_pages:
                        dst_layers[lname]["sidecar_page_hashes"].append(_ZERO_HASH)
                elif lname not in lca_layers:
                    raise MergeConflictError(f"Both branches created sidecar layer {lname!r}")
                elif sl["sidecar_page_hashes"] != lca_layers[lname]["sidecar_page_hashes"]:
                    raise MergeConflictError(f"Both branches modified sidecar layer {lname!r}")
            src_layer_id_remap[int(sl["layer_id"])] = int(dst_layers[lname]["layer_id"])
        else:
            new_l = json.loads(json.dumps(sl))
            new_l["layer_id"] = next_layer_id
            # Align hashes: LCA pages stay in place, dst's added pages get [0;16], src's added pages follow
            n_lca = len(lca_pages)
            n_dst_added = len(dst_pages) - n_lca
            aligned = list(sl["sidecar_page_hashes"][:n_lca])
            aligned.extend([_ZERO_HASH] * n_dst_added)
            aligned.extend(sl["sidecar_page_hashes"][n_lca:])
            while len(aligned) < total_pages:
                aligned.append(_ZERO_HASH)
            new_l["sidecar_page_hashes"] = aligned
            merged["sidecar_layers"].append(new_l)
            src_layer_id_remap[int(sl["layer_id"])] = next_layer_id
            next_layer_id += 1

    # 3. Merge selection views strictly by `view_name`
    lca_views = {v["view_name"]: v for v in lca.get("selection_views", [])}
    dst_views = {v["view_name"]: v for v in merged.get("selection_views", [])}
    src_views = {v["view_name"]: v for v in src.get("selection_views", [])}

    for dv in merged.get("selection_views", []):
        while len(dv["view_page_hashes"]) < total_pages:
            dv["view_page_hashes"].append(_ZERO_HASH)

    for vname, sv in src_views.items():
        if vname in dst_views:
            if sv["view_page_hashes"] != dst_views[vname]["view_page_hashes"]:
                if vname in lca_views and dst_views[vname]["view_page_hashes"] == lca_views[vname]["view_page_hashes"]:
                    dst_views[vname]["view_page_hashes"] = list(sv["view_page_hashes"])
                    dst_views[vname]["total_selected_rows"] = sv["total_selected_rows"]
                elif vname not in lca_views or sv["view_page_hashes"] != lca_views[vname]["view_page_hashes"]:
                    raise MergeConflictError(f"Both branches modified selection view {vname!r}")
        else:
            new_v = json.loads(json.dumps(sv))
            n_lca = len(lca_pages)
            n_dst_added = len(dst_pages) - n_lca
            aligned = list(sv["view_page_hashes"][:n_lca])
            aligned.extend([_ZERO_HASH] * n_dst_added)
            aligned.extend(sv["view_page_hashes"][n_lca:])
            while len(aligned) < total_pages:
                aligned.append(_ZERO_HASH)
            new_v["view_page_hashes"] = aligned
            merged["selection_views"].append(new_v)

    # 4. Merge logical columns strictly by immutable `column_uuid`!
    lca_cols = {_uuid_list_to_hex(c["column_uuid"]): c for c in lca["schema"]["columns"]}
    dst_cols = {_uuid_list_to_hex(c["column_uuid"]): c for c in merged["schema"]["columns"]}
    src_cols = {_uuid_list_to_hex(c["column_uuid"]): c for c in src["schema"]["columns"]}
    src_res_by_id = {int(r["logical_column_id"]): r for r in src["resolution"]}

    next_cid = max(int(dst["meta"]["next_column_id"]), int(src["meta"]["next_column_id"]))

    for cu, sc in src_cols.items():
        if cu not in dst_cols:
            # New column added on src! Remap logical_column_id cleanly if sidecar, check conflict if base.
            sres = src_res_by_id[int(sc["logical_column_id"])]
            if int(sres["layer_id"]) == 0:
                # Base column added on src -> conflict if dst also added base columns
                dst_new_base = [
                    u
                    for u in dst_cols
                    if u not in lca_cols
                    and any(
                        int(r["logical_column_id"]) == int(dst_cols[u]["logical_column_id"]) and int(r["layer_id"]) == 0
                        for r in dst["resolution"]
                    )
                ]
                if dst_new_base:
                    raise MergeConflictError("Both branches added new base-chunk columns")
            new_c = json.loads(json.dumps(sc))
            new_lcid = next_cid
            next_cid += 1
            new_c["logical_column_id"] = new_lcid
            merged["schema"]["columns"].append(new_c)
            new_res = json.loads(json.dumps(sres))
            new_res["logical_column_id"] = new_lcid
            new_res["layer_id"] = src_layer_id_remap[int(sres["layer_id"])]
            merged["resolution"].append(new_res)
        else:
            dc = dst_cols[cu]
            lc = lca_cols.get(cu)
            if lc is not None:
                # Check concurrent rename / drop / cast conflicts
                src_tomb = (int(sc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0
                dst_tomb = (int(dc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0
                lca_tomb = (int(lc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0

                if src_tomb != dst_tomb:
                    if dst_tomb == lca_tomb:
                        # Only src changed tombstone state
                        if dc["name"] != lc["name"] or dc["logical_type_id"] != lc["logical_type_id"]:
                            raise MergeConflictError(f"Concurrent drop vs modify on column {dc['name']!r}")
                        dc["flags"] = sc["flags"]
                    elif src_tomb != lca_tomb:
                        raise MergeConflictError(f"Concurrent drop conflict on column {dc['name']!r}")
                # Rename merge
                if sc["name"] != lc["name"] and dc["name"] == lc["name"]:
                    dc["name"] = sc["name"]
                elif sc["name"] != lc["name"] and dc["name"] != lc["name"] and sc["name"] != dc["name"]:
                    raise MergeConflictError(
                        f"Conflicting renames on column_uuid {cu}: {dc['name']!r} vs {sc['name']!r}"
                    )
                # Widening cast merge
                if sc["logical_type_id"] != lc["logical_type_id"] and dc["logical_type_id"] == lc["logical_type_id"]:
                    dc["logical_type_id"] = sc["logical_type_id"]
                elif (
                    sc["logical_type_id"] != lc["logical_type_id"]
                    and dc["logical_type_id"] != lc["logical_type_id"]
                    and sc["logical_type_id"] != dc["logical_type_id"]
                ):
                    raise MergeConflictError(f"Conflicting dtype casts on column {dc['name']!r}")

    # Verify post-merge active column name uniqueness (catches rename vs add collisions!)
    seen_active_names: set[str] = set()
    for c in merged["schema"]["columns"]:
        if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0:
            if c["name"] in seen_active_names:
                raise MergeConflictError(f"Post-merge duplicate active column name: {c['name']!r}")
            seen_active_names.add(c["name"])

    # Storage namespaces conflict check
    dst_ns = {int(n["ns_id"]): (n["uri_prefix"], n["credential_scope"]) for n in merged.get("storage_namespaces", [])}
    for sn in src.get("storage_namespaces", []):
        nid = int(sn["ns_id"])
        val = (sn["uri_prefix"], sn["credential_scope"])
        if nid in dst_ns and dst_ns[nid] != val:
            raise MergeConflictError(f"Conflicting STORAGE_NAMESPACES ns_id={nid}")
        if nid not in dst_ns:
            merged.setdefault("storage_namespaces", []).append(sn)

    merged["meta"]["next_column_id"] = next_cid
    return merged


# =============================================================================
# Ldv2StreamingDataset (PyTorch IterableDataset w/ Rank-0 Pinning & Leases)
# =============================================================================


class _Ldv2StreamingDatasetBase:
    """PyTorch-compatible streaming dataset over a pinned LDV2 snapshot & optional Roaring view."""

    def __init__(
        self,
        repo: DatasetRepo,
        *,
        snapshot_id: str | None = None,
        branch: str | None = None,
        tag: str | None = None,
        ref: str | None = None,
        columns: list[str] | None = None,
        view: str | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
        subsample: float = 1.0,
        chunk_row_selection: list[tuple[int, list[int] | None]] | None = None,
    ) -> None:
        super().__init__()
        self._repo = repo
        self._columns = list(columns) if columns is not None else None
        self._view = view
        self._shuffle = shuffle
        self._seed = int(seed)
        self._leases_mode = leases
        self._subsample = float(subsample)
        self._chunk_row_selection = chunk_row_selection
        self._epoch = 0
        self._rows_yielded = 0
        self._resume_skip = 0

        # Resolve & pin concrete snapshot_id (rank-0 broadcast under torch.distributed!)
        if snapshot_id is not None:
            self._snapshot_id = snapshot_id
        else:
            self._snapshot_id = self._resolve_distributed_snapshot(branch=branch, tag=tag, ref=ref)

        self._reader_lease: ReaderLease | None = None
        self._owner_pid = os.getpid()
        self._chunk_index_cache: tuple[str, str | None, dict[str, Any]] | None = None
        self._row_reader_lru: OrderedDict[int, Any] = OrderedDict()
        self._row_decoded_lru: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._sidecar_page_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
        self._maybe_acquire_reader_lease()

    def _resolve_distributed_snapshot(self, *, branch: str | None, tag: str | None, ref: str | None) -> str:
        rank = 0
        dist_init = False
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist_init = True
                rank = dist.get_rank()
        except ImportError:
            pass

        resolved: list[str | None] = [None]
        if rank == 0:
            if tag is not None:
                resolved[0] = self._repo.tag(tag).snapshot_id
            elif ref is not None:
                resolved[0] = self._repo.ref(ref).id
            else:
                resolved[0] = self._repo.branch(branch or "main").snapshot().id

        if dist_init:
            import torch.distributed as dist

            dist.broadcast_object_list(resolved, src=0)
        assert resolved[0] is not None
        return resolved[0]

    def _maybe_acquire_reader_lease(self) -> None:
        if self._leases_mode is False:
            return
        # Only rank 0 main process acquires reader leases (Contract 2 §3!)
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return
        except ImportError:
            pass

        store = self._repo._get_store()
        if self._leases_mode == "auto" and store.is_local():
            return  # Disabled automatically on local POSIX mounts per Contract 2 §3

        job_id = (
            os.environ.get("TORCHELASTIC_RUN_ID") or os.environ.get("SLURM_JOB_ID") or f"ds-{uuid.uuid4().hex[:12]}"
        )
        try:
            self._reader_lease = ReaderLease(
                store, self._snapshot_id, job_id=job_id, background_heartbeat=True
            ).acquire()
        except Exception as exc:
            if self._leases_mode is True:
                raise
            warnings.warn(
                f"LDV2 reader lease unavailable ({exc}); downgrading to read-only pinned-snapshot mode",
                UserWarning,
                stacklevel=2,
            )

    @property
    def snapshot_id(self) -> str:
        return self._snapshot_id

    def state_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self._snapshot_id,
            "view": self._view,
            "epoch": self._epoch,
            "rows_yielded": self._rows_yielded,
            "seed": self._seed,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._snapshot_id = str(state["snapshot_id"])
        self._view = state.get("view")
        self._epoch = int(state.get("epoch", 0))
        self._rows_yielded = int(state.get("rows_yielded", 0))
        self._resume_skip = self._rows_yielded
        self._seed = int(state.get("seed", self._seed))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def close_readers(self) -> None:
        self._row_reader_lru.clear()
        self._row_decoded_lru.clear()
        self._sidecar_page_cache.clear()

    def close(self) -> None:
        self.close_readers()
        if self._reader_lease is not None and os.getpid() == self._owner_pid:
            self._reader_lease.release()
            self._reader_lease = None

    def __enter__(self) -> _Ldv2StreamingDatasetBase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def __getstate__(self) -> dict[str, Any]:
        # PyTorch DataLoader spawn/fork pickling: workers NEVER own reader leases or open mmaps!
        state = self.__dict__.copy()
        state["_reader_lease"] = None
        state["_row_reader_lru"] = OrderedDict()
        state["_row_decoded_lru"] = OrderedDict()
        state["_sidecar_page_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reader_lease = None
        self._owner_pid = os.getpid()
        if not hasattr(self, "_chunk_index_cache"):
            self._chunk_index_cache = None
        if not hasattr(self, "_row_reader_lru"):
            self._row_reader_lru = OrderedDict()
        if not hasattr(self, "_row_decoded_lru"):
            self._row_decoded_lru = OrderedDict()
        if not hasattr(self, "_sidecar_page_cache"):
            self._sidecar_page_cache = {}

    def clone_for_worker(self) -> _Ldv2StreamingDatasetBase:
        """Create a lightweight thread-private clone sharing immutable chunk metadata."""
        self._ensure_chunk_index()
        clone = type(self).__new__(type(self))
        clone._repo = self._repo
        clone._columns = list(self._columns) if self._columns is not None else None
        clone._view = self._view
        clone._shuffle = self._shuffle
        clone._seed = self._seed
        clone._leases_mode = False
        clone._subsample = getattr(self, "_subsample", 1.0)
        clone._chunk_row_selection = getattr(self, "_chunk_row_selection", None)
        clone._epoch = self._epoch
        clone._rows_yielded = self._rows_yielded
        clone._resume_skip = self._resume_skip
        clone._snapshot_id = self._snapshot_id
        clone._reader_lease = None
        clone._owner_pid = os.getpid()
        clone._chunk_index_cache = self._chunk_index_cache
        clone._row_reader_lru = OrderedDict()
        clone._row_decoded_lru = OrderedDict()
        clone._sidecar_page_cache = {}
        return clone

    def _ensure_chunk_index(self) -> dict[str, Any]:
        cached = self._chunk_index_cache
        if cached is not None and cached[0] == self._snapshot_id and cached[1] == self._view:
            return cached[2]

        snap = self._repo.snapshot(self._snapshot_id)
        col_names = self._columns if self._columns is not None else snap.columns
        num_pages = len(snap._root["base_pages"]["page_hashes"])
        v_entry = snap._view_entry(self._view) if self._view is not None else None
        store = self._repo._get_store()
        is_local = store.is_local()
        local_root = self._repo._local_root() if is_local else ""
        has_sidecars = bool(snap._root.get("sidecar_groups"))
        is_encrypted = bool(self._repo._dek_map)

        schema_by_name: dict[str, dict[str, Any]] = {}
        for c in snap._root.get("schema", {}).get("columns", []):
            if not (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED):
                schema_by_name[c["name"]] = c

        intervals: list[list[int]] = []
        begins: list[int] = []
        raw_entries: list[tuple[int, int, dict[str, Any], list[int] | None, str | None]] = []
        for p_idx in range(num_pages):
            if v_entry is not None and _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                continue
            page_entries = snap._load_base_page(p_idx)
            v_chunks: dict[str, dict[str, Any]] | None = None
            if v_entry is not None:
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries}
                v_chunks = snap._load_view_page(v_entry, p_idx, base_rows)
            for slot_idx, ent in enumerate(page_entries):
                nrows = int(ent["num_rows"])
                if nrows <= 0:
                    continue
                surviving: list[int] | None = None
                if v_chunks is not None:
                    vc = v_chunks.get(ent["chunk_uuid_hex"])
                    if vc is None:
                        continue
                    surviving = list(vc["rows"])
                    if not surviving:
                        continue
                cu = ent["chunk_uuid_hex"]
                local_path = os.path.join(local_root, f"chunks/{cu[:2]}/{cu}.ld2") if is_local else None
                raw_entries.append((p_idx, slot_idx, ent, surviving, local_path))

        # Apply explicit chunk_row_selection (train_test_split / subset_dataset) or subsample < 1.0
        selection = getattr(self, "_chunk_row_selection", None)
        subsample = float(getattr(self, "_subsample", 1.0))
        if selection is None and 0.0 < subsample < 1.0 and raw_entries:
            total_avail = sum(len(s) if s is not None else int(e["num_rows"]) for _, _, e, s, _ in raw_entries)
            target = int(total_avail * subsample)
            order = list(range(len(raw_entries)))
            if self._shuffle and len(order) > 1:
                rng = np.random.RandomState([self._seed])
                rng.shuffle(order)
            sel: list[tuple[int, list[int] | None]] = []
            rem = target
            for idx in order:
                if rem <= 0:
                    break
                _, _, e, s, _ = raw_entries[idx]
                c_len = len(s) if s is not None else int(e["num_rows"])
                if c_len <= rem:
                    sel.append((idx, None))
                    rem -= c_len
                else:
                    sel.append((idx, list(range(rem))))
                    rem = 0
            selection = sel

        entries: list[tuple[int, int, dict[str, Any], list[int] | None, str | None]] = []
        cursor = 0
        if selection is not None:
            for base_idx, sub_rows in selection:
                p_idx, slot_idx, ent, surviving, local_path = raw_entries[base_idx]
                if sub_rows is None:
                    eff_surv = surviving
                    eff_rows = len(surviving) if surviving is not None else int(ent["num_rows"])
                else:
                    eff_surv = [surviving[r] for r in sub_rows] if surviving is not None else list(sub_rows)
                    eff_rows = len(eff_surv)
                if eff_rows <= 0:
                    continue
                begins.append(cursor)
                intervals.append([cursor, cursor, cursor + eff_rows, cursor + eff_rows])
                entries.append((p_idx, slot_idx, ent, eff_surv, local_path))
                cursor += eff_rows
        else:
            for p_idx, slot_idx, ent, surviving, local_path in raw_entries:
                eff_rows = len(surviving) if surviving is not None else int(ent["num_rows"])
                begins.append(cursor)
                intervals.append([cursor, cursor, cursor + eff_rows, cursor + eff_rows])
                entries.append((p_idx, slot_idx, ent, surviving, local_path))
                cursor += eff_rows

        meta = {
            "snap": snap,
            "col_names": list(col_names),
            "schema_by_name": schema_by_name,
            "is_local": is_local,
            "has_sidecars": has_sidecars,
            "is_encrypted": is_encrypted,
            "intervals": intervals,
            "begins": begins,
            "entries": entries,
            "total_rows": cursor,
        }
        self._chunk_index_cache = (self._snapshot_id, self._view, meta)
        return meta

    def get_chunk_intervals(self) -> list[list[int]]:
        """Return ``[[begin, begin, end, end], ...]`` intervals compatible with ``LogicalLanePlan``."""
        return [list(iv) for iv in self._ensure_chunk_index()["intervals"]]

    def _get_open_reader_for_chunk(self, chunk_index: int, local_path: str) -> Any:
        lru = self._row_reader_lru
        reader = lru.get(chunk_index)
        if reader is not None:
            lru.move_to_end(chunk_index)
            return reader
        reader = rs.ChunkReaderV2.open_file(local_path, self._repo._dek_map)
        lru[chunk_index] = reader
        if len(lru) > 8:
            lru.popitem(last=False)
        return reader

    def _get_decoded_cols_for_chunk(self, chunk_index: int, meta: dict[str, Any]) -> dict[str, Any]:
        lru = self._row_decoded_lru
        cols = lru.get(chunk_index)
        if cols is not None:
            lru.move_to_end(chunk_index)
            return cols
        p_idx, slot_idx, ent, _, _ = meta["entries"][chunk_index]
        cols = meta["snap"]._read_chunk_columns(
            p_idx,
            slot_idx,
            ent,
            meta["col_names"],
            sidecar_page_cache=self._sidecar_page_cache,
        )
        lru[chunk_index] = cols
        if len(lru) > 4:
            lru.popitem(last=False)
        return cols

    def read_chunk_row(
        self,
        chunk_index: int,
        item_index: int,
        *,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
    ) -> Any:
        """O(1) chunk-addressed sample read for ``Pipeline``, ``CombinedStreamingDataset``, and random indexing."""
        meta = self._ensure_chunk_index()
        entries = meta["entries"]
        if chunk_index < 0 or chunk_index >= len(entries):
            raise IndexError(f"chunk_index {chunk_index} out of range (0..{len(entries)})")
        begin = meta["begins"][chunk_index]
        _, _, ent, surviving, local_path = entries[chunk_index]
        rel = item_index - begin if item_index >= begin else item_index
        eff_len = len(surviving) if surviving is not None else int(ent["num_rows"])
        if rel < 0 or rel >= eff_len:
            raise IndexError(
                f"item_index {item_index} (rel={rel}) out of range for chunk {chunk_index} (len={eff_len})"
            )
        local_row = surviving[rel] if surviving is not None else rel

        col_names = meta["col_names"]
        schema_by_name = meta["schema_by_name"]

        # Detect specialized payload shapes matching StreamingDataset fast-path conventions
        is_tokens = (
            len(col_names) == 1
            and item_loader is not None
            and col_names[0] in schema_by_name
            and int(schema_by_name[col_names[0]]["logical_type_id"]) == TYPE_FIXED_TENSOR
        )
        is_image_label = (
            set(col_names) == {"image", "label"}
            and bool(serializers)
            and ("jpeg" in (serializers or {}) or "jpg" in (serializers or {}))
            and "image" in schema_by_name
            and "label" in schema_by_name
            and int(schema_by_name["image"]["logical_type_id"]) == TYPE_BINARY
            and int(schema_by_name["label"]["logical_type_id"]) in (TYPE_I32, TYPE_I64)
        )
        is_vlm = (
            set(col_names) == {"id", "text", "images"}
            and "id" in schema_by_name
            and "text" in schema_by_name
            and "images" in schema_by_name
            and int(schema_by_name["id"]["logical_type_id"]) == TYPE_I64
            and int(schema_by_name["text"]["logical_type_id"]) == TYPE_UTF8
            and int(schema_by_name["images"]["logical_type_id"]) == TYPE_LIST
            and int(schema_by_name["images"].get("elem_dtype_id", 0)) == TYPE_BINARY
            and int(schema_by_name["images"].get("list_depth", 0)) == 1
        )

        # Fast zero-copy single-row mmap read when local, unencrypted, and no sidecars
        if local_path is not None and not meta["has_sidecars"] and not meta["is_encrypted"]:
            reader = self._get_open_reader_for_chunk(chunk_index, local_path)
            if is_tokens:
                c0 = schema_by_name[col_names[0]]
                np_dt = _LDV2_ELEM_DTYPE_TO_NP.get(int(c0.get("elem_dtype_id", 0)))
                ba = reader.take_fixed_bytes_batch(col_names[0], [local_row])
                if ba is not None and np_dt is not None:
                    return np.frombuffer(ba, dtype=np_dt).copy()
            elif is_image_label:
                pair = reader.take_bytes_slices_and_i32("image", "label", [local_row])
                if pair is not None:
                    slices, labels = pair
                    assert serializers is not None
                    dec = serializers.get("jpeg") or serializers.get("jpg")
                    assert dec is not None
                    return (dec.deserialize(memoryview(slices[0])), int(labels[0]))
            elif is_vlm:
                batch = reader.take_vlm_batch_fast("id", "text", "images", [local_row])
                if batch is not None:
                    return batch[0]

        # General path (supports Zstd, dict, AES-256-GCM encryption, sidecars, remote stores, arbitrary schemas)
        cols = self._get_decoded_cols_for_chunk(chunk_index, meta)
        if is_tokens:
            return cols[col_names[0]][local_row]
        if is_image_label:
            assert serializers is not None
            dec = serializers.get("jpeg") or serializers.get("jpg")
            assert dec is not None
            return (dec.deserialize(memoryview(cols["image"][local_row])), int(cols["label"][local_row]))
        return {c: _unwrap_scalar(cols[c][local_row]) for c in col_names}

    def read_global_index(
        self,
        index: int,
        *,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
    ) -> Any:
        """O(log N_chunks) global integer sample lookup."""
        meta = self._ensure_chunk_index()
        total = int(meta["total_rows"])
        if index < 0:
            index += total
        if index < 0 or index >= total:
            raise IndexError(f"index {index} out of range (0..{total})")
        chunk_index = bisect.bisect_right(meta["begins"], index) - 1
        return self.read_chunk_row(chunk_index, index, serializers=serializers, item_loader=item_loader)

    def __getitem__(self, index: int) -> Any:
        return self.read_global_index(index)

    def __len__(self) -> int:
        if getattr(self, "_chunk_row_selection", None) is not None or float(getattr(self, "_subsample", 1.0)) < 1.0:
            return int(self._ensure_chunk_index()["total_rows"])
        snap = self._repo.snapshot(self._snapshot_id)
        if self._view is not None:
            return int(snap._view_entry(self._view)["total_selected_rows"])
        return snap.total_rows

    def build_shared_plan(
        self,
        *,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
        transform: Any = None,
    ) -> Ldv2SharedPlan:
        """Load the immutable LDSM chunk directory ONCE for zero-TTFB multi-worker streaming."""
        snap = self._repo.snapshot(self._snapshot_id)
        col_names = self._columns if self._columns is not None else snap.columns
        store = self._repo._get_store()
        is_local = store.is_local()
        local_root = self._repo.uri[len("file://") :] if self._repo.uri.startswith("file://") else self._repo.uri
        if local_root.startswith("local:"):
            local_root = local_root[len("local:") :]

        has_sidecars = bool(snap._root.get("sidecar_groups"))

        schema_by_name: dict[str, dict[str, Any]] = {}
        for c in snap._root.get("schema", {}).get("columns", []):
            if not (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED):
                schema_by_name[c["name"]] = c

        meta = self._ensure_chunk_index()
        chunks: list[tuple[str, str | None, int]] = []
        chunk_row_maps_list: list[list[int] | None] = []
        any_row_map = False
        for _, _, ent, surviving, local_path in meta["entries"]:
            cu = ent["chunk_uuid_hex"]
            rel = f"chunks/{cu[:2]}/{cu}.ld2"
            eff_rows = len(surviving) if surviving is not None else int(ent["num_rows"])
            if eff_rows <= 0:
                continue
            chunks.append((rel, local_path, eff_rows))
            chunk_row_maps_list.append(surviving)
            if surviving is not None:
                any_row_map = True

        # Auto-detect zero-copy fast-path mode for local base chunks (encrypted/compressed fall back per shard).
        mode = "generic"
        token_col: str | None = None
        token_np_dtype: Any = None
        token_block_size: int = 0
        jpeg_decoder: Any = None
        str_cols: list[str] = []
        i64_cols: list[str] = []

        if is_local and not has_sidecars and chunks:
            if len(col_names) == 1 and item_loader is not None:
                c0 = schema_by_name.get(col_names[0])
                if c0 is not None and int(c0["logical_type_id"]) == TYPE_FIXED_TENSOR:
                    np_dt = _LDV2_ELEM_DTYPE_TO_NP.get(int(c0.get("elem_dtype_id", 0)))
                    shape = c0.get("shape") or []
                    if np_dt is not None and shape:
                        block = 1
                        for d in shape:
                            block *= int(d)
                        mode = "tokens"
                        token_col = col_names[0]
                        token_np_dtype = np_dt
                        token_block_size = block
            elif (
                set(col_names) == {"image", "label"} and serializers and ("jpeg" in serializers or "jpg" in serializers)
            ):
                ci = schema_by_name.get("image")
                cl = schema_by_name.get("label")
                if (
                    ci is not None
                    and cl is not None
                    and int(ci["logical_type_id"]) == TYPE_BINARY
                    and int(cl["logical_type_id"]) in (TYPE_I32, TYPE_I64)
                ):
                    mode = "image_label"
                    jpeg_decoder = serializers.get("jpeg") or serializers.get("jpg")
            elif set(col_names) == {"id", "text", "images"}:
                cid = schema_by_name.get("id")
                ct = schema_by_name.get("text")
                cim = schema_by_name.get("images")
                if (
                    cid is not None
                    and ct is not None
                    and cim is not None
                    and int(cid["logical_type_id"]) == TYPE_I64
                    and int(ct["logical_type_id"]) == TYPE_UTF8
                    and int(cim["logical_type_id"]) == TYPE_LIST
                    and int(cim.get("elem_dtype_id", 0)) == TYPE_BINARY
                    and int(cim.get("list_depth", 0)) == 1
                ):
                    mode = "vlm"
            elif not (len(col_names) == 1 and item_loader is None):
                all_tm = True
                for cname in col_names:
                    cd = schema_by_name.get(cname)
                    if cd is None:
                        all_tm = False
                        break
                    lt = int(cd["logical_type_id"])
                    if lt == TYPE_UTF8:
                        str_cols.append(cname)
                    elif lt == TYPE_I64:
                        i64_cols.append(cname)
                    else:
                        all_tm = False
                        break
                if all_tm and (str_cols or i64_cols):
                    mode = "text_meta"

        col_types: dict[str, tuple[int, int | None]] = {}
        for cname in col_names:
            cd = schema_by_name.get(cname)
            if cd is not None:
                tid = int(cd["logical_type_id"])
                ed = int(cd["elem_dtype_id"]) if tid == TYPE_FIXED_TENSOR else None
                col_types[cname] = (tid, ed)

        return Ldv2SharedPlan(
            snapshot_id=self._snapshot_id,
            chunks=chunks,
            col_names=list(col_names),
            col_types=col_types,
            mode=mode,
            shuffle=self._shuffle,
            seed=self._seed,
            dek_map=dict(self._repo._dek_map) if self._repo._dek_map else None,
            token_col=token_col,
            token_np_dtype=token_np_dtype,
            token_block_size=token_block_size,
            jpeg_decoder=jpeg_decoder,
            str_cols=str_cols,
            i64_cols=i64_cols,
            transform=transform,
            item_loader=item_loader,
            chunk_row_maps=chunk_row_maps_list if any_row_map else None,
            use_delegate_cols=bool(has_sidecars or not is_local),
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        snap = self._repo.snapshot(self._snapshot_id)
        col_names = self._columns if self._columns is not None else snap.columns
        num_pages = len(snap._root["base_pages"]["page_hashes"])
        v_entry = snap._view_entry(self._view) if self._view is not None else None

        # Multi-worker PyTorch DataLoader sharding (chunk-level locality-preserving)
        worker_id, num_workers = 0, 1
        try:
            import torch.utils.data

            wi = torch.utils.data.get_worker_info()
            if wi is not None:
                worker_id, num_workers = wi.id, wi.num_workers
        except ImportError:
            pass

        chunk_counter = 0
        skip_remaining = self._resume_skip
        self._resume_skip = 0
        self._rows_yielded = skip_remaining
        epoch_seed = self._seed + self._epoch * 0x9E37_79B9

        for p_idx in range(num_pages):
            if v_entry is not None and _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX:
                continue
            entries = snap._load_base_page(p_idx)
            v_chunks: dict[str, dict[str, Any]] | None = None
            if v_entry is not None:
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in entries}
                v_chunks = snap._load_view_page(v_entry, p_idx, base_rows)
            sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

            for slot_idx, ent in enumerate(entries):
                if v_chunks is not None:
                    vc = v_chunks.get(ent["chunk_uuid_hex"])
                    if vc is None:
                        continue
                    surviving = [int(r) for r in vc["rows"]]
                else:
                    nrows = int(ent["num_rows"])
                    if nrows == 0:
                        continue
                    surviving = list(range(nrows))

                my_turn = (chunk_counter % num_workers) == worker_id
                chunk_counter += 1
                if not my_turn:
                    continue

                # Skip entire chunk immediately if mid-epoch resume already consumed it
                if skip_remaining >= len(surviving):
                    skip_remaining -= len(surviving)
                    continue

                # Locality-preserving per-chunk Feistel permutation (Contract 2 §6.1!)
                if self._shuffle and len(surviving) > 1:
                    perm = np.empty(len(surviving), dtype=np.int64)
                    rs.feistel_permute_range(0, len(surviving), len(surviving), epoch_seed + chunk_counter, out=perm)
                    order = [surviving[int(i)] for i in perm]
                else:
                    order = surviving

                if skip_remaining > 0:
                    order = order[skip_remaining:]
                    skip_remaining = 0

                if (v_chunks is not None or len(order) < int(ent["num_rows"])) and len(order) < int(ent["num_rows"]):
                    cols = snap._read_chunk_columns(
                        p_idx, slot_idx, ent, col_names, local_row_indices=order, sidecar_page_cache=sidecar_cache
                    )
                    n_out = len(order)
                    for i in range(n_out):
                        self._rows_yielded += 1
                        yield {c: _unwrap_scalar(cols[c][i]) for c in col_names}
                else:
                    cols = snap._read_chunk_columns(p_idx, slot_idx, ent, col_names, sidecar_page_cache=sidecar_cache)
                    for r in order:
                        self._rows_yielded += 1
                        yield {c: _unwrap_scalar(cols[c][r]) for c in col_names}


def _unwrap_scalar(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


_LDV2_ELEM_DTYPE_TO_NP: dict[int, Any] = {
    TYPE_I8: np.int8,
    TYPE_I16: np.int16,
    TYPE_I32: np.int32,
    TYPE_I64: np.int64,
    TYPE_U8: np.uint8,
    TYPE_U16: np.uint16,
    TYPE_U32: np.uint32,
    TYPE_U64: np.uint64,
    TYPE_F16: np.float16,
    TYPE_F32: np.float32,
    TYPE_F64: np.float64,
}


@dataclass(frozen=True)
class Ldv2SharedPlan:
    """Immutable parent-built LDV2 shard plan shared across all threaded/process workers."""

    snapshot_id: str
    chunks: list[tuple[str, str | None, int]]
    col_names: list[str]
    col_types: dict[str, tuple[int, int | None]]
    mode: str
    shuffle: bool
    seed: int
    dek_map: dict[int, bytes] | None = None
    token_col: str | None = None
    token_np_dtype: Any = None
    token_block_size: int = 0
    jpeg_decoder: Any = None
    str_cols: list[str] = field(default_factory=list)
    i64_cols: list[str] = field(default_factory=list)
    transform: Any = None
    item_loader: Any = None
    chunk_row_maps: list[list[int] | None] | None = None
    use_delegate_cols: bool = False


def _ldv2_shard_order(n_chunks: int, shuffle: bool, epoch_seed: int) -> list[int]:
    if shuffle and n_chunks > 1:
        shard_order = np.empty(n_chunks, dtype=np.int64)
        rs.feistel_permute_range(0, n_chunks, n_chunks, epoch_seed, out=shard_order)
        return [int(x) for x in shard_order]
    return list(range(n_chunks))


def _ldv2_chunk_rows(nrows: int, s_idx: int, shuffle: bool, epoch_seed: int) -> list[int]:
    if shuffle and nrows > 1:
        order = np.empty(nrows, dtype=np.int64)
        rs.feistel_permute_range(0, nrows, nrows, epoch_seed + s_idx + 1, out=order)
        return [int(x) for x in order]
    return list(range(nrows))


def build_ldv2_canonical_visits(
    plan: Ldv2SharedPlan,
    *,
    epoch: int,
    state: dict[str, Any],
    world_size: int,
    global_rank: int,
    num_workers: int,
    worker_id: int,
    batch_size: int,
    drop_last: bool,
    elastic_drop_first: int | None = None,
    replay_workers: bool = False,
) -> tuple[list[tuple[int, list[int]]], int]:
    """Compute exact elastic-resume ``[(chunk_idx, local_rows), ...]`` for this worker.

    Mirrors ``StreamingDataset._setup_elastic_resume`` so resizing ``world_size``,
    ``num_workers``, or ``batch_size`` mid-epoch yields every remaining sample of the
    epoch exactly once with zero duplicates and zero skips.
    """
    from litdata.streaming.dataset import _replay_sampling
    from litdata.streaming.elastic import (
        _round_down_drop_first,
        lockstep_stream_from_worker_seqs,
        restripe_items,
        sample_in_epoch_from_state,
        worker_plan_to_chunks,
    )

    ws = max(1, int(world_size))
    nw = max(1, int(num_workers))
    bs = max(1, int(batch_size))
    local_yielded = int(state.get("num_samples_yielded", 0)) if state else 0
    if replay_workers and state:
        drop_first = max(0, sample_in_epoch_from_state(state) - local_yielded * ws)
    elif state:
        drop_first = sample_in_epoch_from_state(state)
    else:
        drop_first = int(elastic_drop_first or 0)
    drop_first = _round_down_drop_first(drop_first, ws, bs)

    init_world = max(1, int(state.get("initial_world_size", state.get("world_size", ws))))
    init_nw = max(1, int(state.get("initial_num_workers", state.get("num_workers", nw))))
    init_bs = max(1, int(state.get("initial_batch_size", state.get("batch_size", bs))))

    epoch_seed = plan.seed + int(epoch) * 0x9E37_79B9
    n_chunks = len(plan.chunks)
    shard_order = _ldv2_shard_order(n_chunks, plan.shuffle, epoch_seed)
    init_total_workers = init_world * init_nw
    seqs: list[list[tuple[int, int]]] = []
    for gw in range(init_total_workers):
        seq: list[tuple[int, int]] = []
        for s_idx in shard_order[gw::init_total_workers]:
            _, _, nrows = plan.chunks[s_idx]
            if nrows <= 0:
                continue
            rows = _ldv2_chunk_rows(nrows, s_idx, plan.shuffle, epoch_seed)
            seq.extend((s_idx, r) for r in rows)
        seqs.append(seq)

    stream = lockstep_stream_from_worker_seqs(seqs, world_size=init_world, num_workers=init_nw, batch_size=init_bs)
    plans = restripe_items(
        stream,
        world_size=ws,
        num_workers=nw,
        batch_size=bs,
        drop_first=drop_first,
        drop_last=drop_last,
        granularity="item",
    )
    worker_rank = global_rank * nw + worker_id
    chunks, _, item_lists = worker_plan_to_chunks(plans[worker_rank])
    visits: list[tuple[int, list[int]]] = [(int(c), [int(r) for r in items]) for c, items in zip(chunks, item_lists)]

    if replay_workers and state and local_yielded > 0:
        indexes = _replay_sampling(local_yielded, int(state.get("batch_size", bs)), nw)
        skip = int(indexes.get(worker_id, 0))
        if skip > 0:
            trimmed: list[tuple[int, list[int]]] = []
            rem = skip
            for c_idx, rows in visits:
                if rem >= len(rows):
                    rem -= len(rows)
                elif rem > 0:
                    trimmed.append((c_idx, rows[rem:]))
                    rem = 0
                else:
                    trimmed.append((c_idx, rows))
            visits = trimmed

    return visits, drop_first


class Ldv2FastWorkerIter:
    """Per-worker zero-copy `.ld2` mmap batch reader for `StreamingDataLoader`."""

    def __init__(
        self,
        plan: Ldv2SharedPlan,
        *,
        worker_id: int,
        num_workers: int,
        epoch: int,
        world_size: int = 1,
        global_rank: int = 0,
        skip_samples: int = 0,
        elastic_visits: list[tuple[int, list[int]]] | None = None,
        delegate: Ldv2StreamingDataset | None = None,
    ) -> None:
        self._plan = plan
        self._delegate = delegate
        self._worker_id = worker_id
        self._num_workers = max(1, num_workers)
        self._world_size = max(1, world_size)
        self._global_rank = max(0, global_rank)
        self._epoch = epoch
        self._epoch_seed = plan.seed + epoch * 0x9E37_79B9
        self._elastic_visits = elastic_visits
        self._skip_pending = max(0, int(skip_samples)) if elastic_visits is None else 0

        if elastic_visits is None:
            n_chunks = len(plan.chunks)
            total_workers = self._world_size * self._num_workers
            global_worker_rank = self._global_rank * self._num_workers + worker_id
            shard_order = _ldv2_shard_order(n_chunks, plan.shuffle, self._epoch_seed)
            self._my_shards = shard_order[global_worker_rank::total_workers]
        else:
            self._my_shards = []

        self._shard_cursor = 0
        self._open_s_idx: int = -1
        self._reader: Any = None
        self._decoded_cols: dict[str, Any] | None = None
        self._row_order: np.ndarray | None = None
        self._row_pos = 0
        self._row_len = 0
        self._micro_buf: list[Any] = []
        self._micro_pos = 0
        self._copy_vlm_bytes = False
        if plan.mode == "vlm":
            try:
                from torch.utils.data import get_worker_info

                self._copy_vlm_bytes = get_worker_info() is not None
            except Exception:
                self._copy_vlm_bytes = False

    def close(self) -> None:
        self._reader = None
        self._open_s_idx = -1
        self._decoded_cols = None
        self._row_order = None
        self._row_pos = 0
        self._row_len = 0

    def _advance_shard(self) -> bool:
        row_maps = self._plan.chunk_row_maps
        use_del = self._plan.use_delegate_cols
        if self._elastic_visits is not None:
            while self._shard_cursor < len(self._elastic_visits):
                s_idx, local_rows = self._elastic_visits[self._shard_cursor]
                self._shard_cursor += 1
                if not local_rows:
                    continue
                _, local_path, _ = self._plan.chunks[s_idx]
                if not use_del:
                    if local_path is None:
                        continue
                    if self._open_s_idx != s_idx or self._reader is None:
                        self._reader = rs.ChunkReaderV2.open_file(local_path, self._plan.dek_map)
                        self._open_s_idx = s_idx
                        self._decoded_cols = None
                elif self._open_s_idx != s_idx:
                    self._open_s_idx = s_idx
                    self._decoded_cols = None
                rmap = row_maps[s_idx] if row_maps is not None else None
                if rmap is not None:
                    self._row_order = np.asarray([rmap[r] for r in local_rows], dtype=np.int64)
                else:
                    self._row_order = np.asarray(local_rows, dtype=np.int64)
                self._row_pos = 0
                self._row_len = len(local_rows)
                return True
            self._reader = None
            self._open_s_idx = -1
            self._decoded_cols = None
            return False

        self._reader = None
        self._open_s_idx = -1
        self._decoded_cols = None
        while self._shard_cursor < len(self._my_shards):
            s_idx = self._my_shards[self._shard_cursor]
            self._shard_cursor += 1
            _, local_path, nrows = self._plan.chunks[s_idx]
            if nrows <= 0 or (not use_del and local_path is None):
                continue
            if self._skip_pending >= nrows:
                self._skip_pending -= nrows
                continue
            if not use_del:
                assert local_path is not None
                self._reader = rs.ChunkReaderV2.open_file(local_path, self._plan.dek_map)
            self._open_s_idx = s_idx
            rmap = row_maps[s_idx] if row_maps is not None else None
            if self._plan.shuffle and nrows > 1:
                order = np.empty(nrows, dtype=np.int64)
                rs.feistel_permute_range(0, nrows, nrows, self._epoch_seed + s_idx + 1, out=order)
                if rmap is not None:
                    self._row_order = np.asarray([rmap[int(r)] for r in order], dtype=np.int64)
                else:
                    self._row_order = order
            elif rmap is not None:
                self._row_order = np.asarray(rmap, dtype=np.int64)
            else:
                self._row_order = None
            self._row_pos = self._skip_pending
            self._skip_pending = 0
            self._row_len = nrows
            return True
        return False

    def _get_decoded_cols(self) -> dict[str, Any]:
        if self._decoded_cols is None:
            plan = self._plan
            if plan.use_delegate_cols and self._delegate is not None:
                meta = self._delegate._ensure_chunk_index()
                self._decoded_cols = self._delegate._get_decoded_cols_for_chunk(self._open_s_idx, meta)
            else:
                raw_cols = self._reader.read_columns(plan.col_names)
                out: dict[str, Any] = {}
                for cname, raw_col in zip(plan.col_names, raw_cols):
                    tid, ed = plan.col_types[cname]
                    out[cname] = decode_rust_column(raw_col, tid, ed)
                self._decoded_cols = out
        return self._decoded_cols

    def _take_row_indices(self, take: int) -> list[int]:
        pos = self._row_pos
        end = pos + take
        self._row_pos = end
        if self._row_order is not None:
            return self._row_order[pos:end].tolist()
        return list(range(pos, end))

    def _apply_transform(self, item: Any) -> Any:
        t = self._plan.transform
        if t is None:
            return item
        if isinstance(t, list):
            for fn in t:
                item = fn(item)
            return item
        return t(item)

    def next_batch(self, batch_size: int, drop_last: bool) -> list[Any]:
        plan = self._plan
        mode = plan.mode
        items: list[Any] = []
        remaining = batch_size

        while remaining > 0:
            avail = self._row_len - self._row_pos
            if avail <= 0:
                if not self._advance_shard():
                    if not items or (drop_last and len(items) < batch_size):
                        raise StopIteration
                    return items
                avail = self._row_len - self._row_pos

            take = remaining if avail >= remaining else avail
            rows = self._take_row_indices(take)
            reader = self._reader

            if mode == "tokens":
                ba = reader.take_fixed_bytes_batch(plan.token_col, rows) if reader is not None else None
                if ba is not None:
                    arr = np.frombuffer(ba, dtype=plan.token_np_dtype).reshape(take, plan.token_block_size)
                    if plan.transform is None:
                        items.extend(arr[i] for i in range(take))
                    else:
                        for i in range(take):
                            items.append(self._apply_transform(arr[i]))
                else:
                    assert plan.token_col is not None
                    col_arr = self._get_decoded_cols()[plan.token_col]
                    for r in rows:
                        items.append(self._apply_transform(col_arr[r]))
            elif mode == "image_label":
                pair = reader.take_bytes_slices_and_i32("image", "label", rows) if reader is not None else None
                dec = plan.jpeg_decoder
                if pair is not None:
                    slices, labels = pair
                    if dec is not None:
                        deser = dec.deserialize
                        if plan.transform is None:
                            items.extend((deser(memoryview(s)), int(lbl)) for s, lbl in zip(slices, labels))
                        else:
                            for s, lbl in zip(slices, labels):
                                items.append(self._apply_transform((deser(memoryview(s)), int(lbl))))
                    else:
                        import io

                        from PIL import Image

                        for s, lbl in zip(slices, labels):
                            img = Image.open(io.BytesIO(s.tobytes()))
                            items.append(self._apply_transform((img, int(lbl))))
                else:
                    cols = self._get_decoded_cols()
                    imgs_col = cols["image"]
                    lbls_col = cols["label"]
                    if dec is not None:
                        deser = dec.deserialize
                        for r in rows:
                            items.append(self._apply_transform((deser(memoryview(imgs_col[r])), int(lbls_col[r]))))
                    else:
                        import io

                        from PIL import Image

                        for r in rows:
                            img = Image.open(io.BytesIO(imgs_col[r]))
                            items.append(self._apply_transform((img, int(lbls_col[r]))))
            elif mode == "vlm":
                batch = (
                    reader.take_vlm_batch_fast("id", "text", "images", rows, self._copy_vlm_bytes)
                    if reader is not None
                    else None
                )
                if batch is not None:
                    if plan.transform is None:
                        items.extend(batch)
                    else:
                        for row in batch:
                            items.append(self._apply_transform(row))
                else:
                    cols = self._get_decoded_cols()
                    for r in rows:
                        row_d = {c: _unwrap_scalar(cols[c][r]) for c in plan.col_names}
                        items.append(self._apply_transform(row_d))
            elif mode == "text_meta":
                batch = reader.take_text_meta_batch(plan.str_cols, plan.i64_cols, rows) if reader is not None else None
                if batch is not None:
                    if plan.transform is None:
                        items.extend(batch)
                    else:
                        for row in batch:
                            items.append(self._apply_transform(row))
                else:
                    cols = self._get_decoded_cols()
                    for r in rows:
                        row_d = {c: _unwrap_scalar(cols[c][r]) for c in plan.col_names}
                        items.append(self._apply_transform(row_d))
            else:
                cols = self._get_decoded_cols()
                for r in rows:
                    row_d = {c: _unwrap_scalar(cols[c][r]) for c in plan.col_names}
                    items.append(self._apply_transform(row_d))

            remaining -= take

        return items

    def next_batch_into(self, slot: Any, batch_size: int, drop_last: bool) -> int:
        plan = self._plan
        if plan.transform is not None:
            return -1
        mode = plan.mode
        if mode == "image_label":
            dec = plan.jpeg_decoder
            if dec is None or not hasattr(dec, "decode_into"):
                return -1
            if not (isinstance(slot, (list, tuple)) and len(slot) == 2):
                return -1
            import torch

            img_slot, lbl_slot = slot[0], slot[1]
            if not (isinstance(img_slot, torch.Tensor) and isinstance(lbl_slot, torch.Tensor)):
                return -1
            decode_into = dec.decode_into
            written = 0
            while written < batch_size:
                avail = self._row_len - self._row_pos
                if avail <= 0:
                    if not self._advance_shard():
                        if written == 0 or (drop_last and written < batch_size):
                            raise StopIteration
                        return written
                    avail = self._row_len - self._row_pos
                take = min(batch_size - written, avail)
                rows = self._take_row_indices(take)
                pair = (
                    self._reader.take_bytes_slices_and_i32("image", "label", rows) if self._reader is not None else None
                )
                if pair is not None:
                    slices, labels = pair
                    for i in range(take):
                        decode_into(memoryview(slices[i]), img_slot[written + i])
                    lbl_slot[written : written + take] = torch.as_tensor(labels, dtype=lbl_slot.dtype)
                else:
                    cols = self._get_decoded_cols()
                    imgs_col = cols["image"]
                    lbls_col = cols["label"]
                    for i, r in enumerate(rows):
                        decode_into(memoryview(imgs_col[r]), img_slot[written + i])
                        lbl_slot[written + i] = int(lbls_col[r])
                written += take
            return written

        if mode == "tokens":
            import torch

            if (
                not isinstance(slot, torch.Tensor)
                or slot.device.type != "cpu"
                or not slot.is_contiguous()
                or slot.ndim != 2
                or slot.shape[1] != plan.token_block_size
            ):
                return -1
            dst_u8 = slot.view(torch.uint8).numpy().reshape(-1)
            written = 0
            while written < batch_size:
                avail = self._row_len - self._row_pos
                if avail <= 0:
                    if not self._advance_shard():
                        if written == 0 or (drop_last and written < batch_size):
                            raise StopIteration
                        return written
                    avail = self._row_len - self._row_pos
                take = min(batch_size - written, avail)
                rows = self._take_row_indices(take)
                ok = (
                    self._reader.take_fixed_bytes_into(plan.token_col, rows, dst_u8, written)
                    if self._reader is not None
                    else False
                )
                if not ok:
                    return -1 if written == 0 else -2 - written
                written += take
            return written

        return -1

    def can_direct_tensor(self) -> bool:
        plan = self._plan
        return plan.mode == "tokens" and plan.transform is None and plan.token_col is not None

    def next_batch_tensor(self, batch_size: int, drop_last: bool) -> Any:
        import torch

        plan = self._plan
        arr = np.empty((batch_size, plan.token_block_size), dtype=plan.token_np_dtype)
        dst_u8 = arr.view(np.uint8).reshape(-1)
        written = 0
        while written < batch_size:
            avail = self._row_len - self._row_pos
            if avail <= 0:
                if not self._advance_shard():
                    if written == 0 or (drop_last and written < batch_size):
                        raise StopIteration
                    return torch.from_numpy(arr[:written])
                avail = self._row_len - self._row_pos
            take = min(batch_size - written, avail)
            rows = self._take_row_indices(take)
            ok = (
                self._reader.take_fixed_bytes_into(plan.token_col, rows, dst_u8, written)
                if self._reader is not None
                else False
            )
            if not ok:
                assert plan.token_col is not None
                col_arr = self._get_decoded_cols()[plan.token_col]
                for i, r in enumerate(rows):
                    arr[written + i] = col_arr[r]
            written += take
        return torch.from_numpy(arr)

    def __iter__(self) -> Ldv2FastWorkerIter:
        return self

    def __next__(self) -> Any:
        if self._micro_pos >= len(self._micro_buf):
            self._micro_buf = self.next_batch(64, False)
            self._micro_pos = 0
        item = self._micro_buf[self._micro_pos]
        self._micro_pos += 1
        if self._delegate is not None:
            self._delegate._rows_yielded += 1
        return item


# =============================================================================
# DatasetRepo (Root Handle — Lazy, Zero __init__ Network I/O!)
# =============================================================================


class DatasetRepo:
    """Lazy handle to a versioned LDV2 dataset repository (zero `__init__` network I/O!).

    Backed directly by Rust `_litdata_rs.Ldv2Store` (`object_store` for S3/R2/GCS/Azure/HTTP/Memory
    and hardened POSIX `flock`/`fsync`/NFS-guard locally).
    """

    def __init__(
        self,
        uri: str | Any,
        *,
        storage_options: dict[str, str] | None = None,
        dek_map: dict[int, bytes] | None = None,
        default_key_id: int | None = None,
        require_encryption: bool | None = None,
        cache_dir: str | None = None,
        cache_block_size: int | None = None,
        cache_max_bytes: int | None = None,
        allow_unsafe_local_fs: bool = False,
        single_writer: bool = False,
    ) -> None:
        self._storage_options = dict(storage_options) if storage_options else {}
        self._data_connection_id: str | None = self._storage_options.pop("data_connection_id", None)
        resolved_uri = self._resolve_input_uri(uri)
        self.uri = resolved_uri
        self._dek_map = dict(dek_map) if dek_map else None
        self._default_key_id = default_key_id
        self._require_encryption = (
            bool(require_encryption) if require_encryption is not None else (self._dek_map is not None)
        )
        self._cache_dir = cache_dir
        self._cache_block_size = cache_block_size
        self._cache_max_bytes = cache_max_bytes
        self._allow_unsafe_local_fs = allow_unsafe_local_fs
        self._single_writer = single_writer

        # Lazily created per-PID so DatasetRepo is 100% fork-safe!
        self._store: rs.Ldv2Store | None = None
        self._store_pid: int | None = None
        self._store_creds_refresh_at: float | None = None
        self._cas_verified = False

    def _resolve_input_uri(self, uri: Any) -> str:
        """Resolve Lightning `/teamspace/...` mounts or `Dir` objects to direct cloud URIs.

        Never writes through FUSE when a remote object-store URL (`r2://`, `s3://`, `gs://`)
        backs the mount; handles `Dir`, `PathLike`, `file://`, relative paths, symlinks, and
        `{%strftime}` templates while keeping local NVMe paths (`/cache/...`,
        `/teamspace/studios/this_studio/...`) free of heavy imports.
        """
        if not isinstance(uri, (str, os.PathLike)):
            url = getattr(uri, "url", None)
            dc_id = getattr(uri, "data_connection_id", None)
            if dc_id and not self._data_connection_id:
                self._data_connection_id = str(dc_id)
            if url:
                return str(url)
            path = getattr(uri, "path", None)
            if not path:
                return str(uri)
            uri_str = str(path)
        else:
            uri_str = os.fspath(uri)

        if uri_str.startswith(
            ("s3://", "r2://", "gs://", "azure://", "hf://", "memory://", "http://", "https://", "local:")
        ):
            return uri_str

        local_candidate = uri_str[len("file://") :] if uri_str.startswith("file://") else uri_str
        has_time_tpl = "{%" in local_candidate and "}" in local_candidate
        abs_candidate = str(Path(local_candidate).absolute().resolve())
        if abs_candidate.startswith("/.project"):
            abs_candidate = local_candidate

        is_this_studio = local_candidate.startswith("/teamspace/studios/this_studio") or abs_candidate.startswith(
            "/teamspace/studios/this_studio"
        )
        needs_teamspace_resolve = not is_this_studio and (
            local_candidate.startswith("/teamspace/") or abs_candidate.startswith("/teamspace/")
        )

        if needs_teamspace_resolve or has_time_tpl:
            from litdata.streaming.resolver import _resolve_dir

            resolved = _resolve_dir(local_candidate)
            if resolved.data_connection_id and not self._data_connection_id:
                self._data_connection_id = resolved.data_connection_id
            if resolved.url:
                return str(resolved.url)
            if resolved.path:
                return str(resolved.path)
        return uri_str

    def _build_store_options(self) -> tuple[dict[str, str], float | None]:
        opts: dict[str, str] = {
            str(k): str(v) for k, v in self._storage_options.items() if k != "data_connection_id" and v is not None
        }
        if self._data_connection_id:
            from litdata.streaming.client import (
                _DEFAULT_REFETCH_INTERVAL,
                _credentials_expiry,
                _login_and_get_temp_bucket_credentials,
                _refetch_interval_for,
            )

            force_refresh = self._store_creds_refresh_at is not None and time.time() >= self._store_creds_refresh_at
            creds = _login_and_get_temp_bucket_credentials(self._data_connection_id, force_refresh=force_refresh)
            now = time.time()
            expires_at = _credentials_expiry(creds)
            refresh_at = now + _refetch_interval_for(expires_at, now, _DEFAULT_REFETCH_INTERVAL)

            opts.setdefault("aws_access_key_id", str(creds["accessKeyId"]))
            opts.setdefault("aws_secret_access_key", str(creds["secretAccessKey"]))
            if creds.get("sessionToken"):
                opts.setdefault("aws_session_token", str(creds["sessionToken"]))
            if self.uri.startswith("r2://") or creds.get("accountId"):
                ep = str(creds.get("endpoint") or f"https://{creds['accountId']}.r2.cloudflarestorage.com")
                opts.setdefault("endpoint", ep)
                opts.setdefault("region", str(creds.get("region") or "auto"))
                opts.setdefault("virtual_hosted_style_request", "false")
            else:
                if creds.get("endpoint"):
                    ep = str(creds["endpoint"])
                    opts.setdefault("endpoint", ep)
                    if "amazonaws.com" not in ep:
                        opts.setdefault("virtual_hosted_style_request", "false")
                    if ep.startswith("http://"):
                        opts.setdefault("allow_http", "true")
                if creds.get("region"):
                    opts.setdefault("region", str(creds["region"]))
            return opts, refresh_at

        if (
            self.uri.startswith(("s3://", "r2://"))
            and "aws_access_key_id" not in opts
            and "aws_skip_signature" not in opts
            and not os.environ.get("AWS_ACCESS_KEY_ID")
            and not os.environ.get("R2_ACCESS_KEY_ID")
        ):
            with contextlib.suppress(Exception):
                import botocore.session

                session = botocore.session.get_session()
                bcreds = session.get_credentials()
                if bcreds is not None:
                    frozen = bcreds.get_frozen_credentials()
                    if frozen.access_key and frozen.secret_key:
                        opts["aws_access_key_id"] = frozen.access_key
                        opts["aws_secret_access_key"] = frozen.secret_key
                        if frozen.token:
                            opts["aws_session_token"] = frozen.token
                if "region" not in opts and "aws_region" not in opts:
                    reg = session.get_config_variable("region")
                    if reg:
                        opts["region"] = str(reg)
                if "endpoint" not in opts and "aws_endpoint" not in opts:
                    ep = (
                        os.environ.get("S3_ENDPOINT")
                        or os.environ.get("AWS_ENDPOINT_URL_S3")
                        or os.environ.get("AWS_ENDPOINT_URL")
                        or session.get_config_variable("endpoint_url")
                    )
                    if ep:
                        ep_s = str(ep)
                        opts["endpoint"] = ep_s
                        if "amazonaws.com" not in ep_s:
                            opts.setdefault("virtual_hosted_style_request", "false")
                        if ep_s.startswith("http://"):
                            opts.setdefault("allow_http", "true")
        return opts, None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_store"] = None
        state["_store_pid"] = None
        state["_store_creds_refresh_at"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._store = None
        self._store_pid = None
        self._store_creds_refresh_at = None

    def _get_store(self) -> rs.Ldv2Store:
        pid = os.getpid()
        needs_refresh = self._store_creds_refresh_at is not None and time.time() >= self._store_creds_refresh_at
        if self._store is None or self._store_pid != pid or needs_refresh:
            store_opts, refresh_at = self._build_store_options()
            self._store = rs.Ldv2Store(
                self.uri,
                storage_options=store_opts or None,
                allow_unsafe_local_fs=self._allow_unsafe_local_fs,
                cache_dir=self._cache_dir,
                cache_block_size=self._cache_block_size,
                cache_max_bytes=self._cache_max_bytes,
            )
            self._store_pid = pid
            self._store_creds_refresh_at = refresh_at
        return self._store

    def _ensure_cas_verified(self) -> None:
        store = self._get_store()
        if store.is_local():
            # Always refuse FUSE writes unconditionally and NFS writes unless allow_unsafe_local_fs=True,
            # BEFORE any chunk, sidecar, or lease file is created (even when single_writer=True).
            store.check_write_safety()
            self._cas_verified = True
            return
        if self._cas_verified or self._single_writer:
            return
        try:
            store.verify_cas_support()
            self._cas_verified = True
        except Exception as exc:
            raise CasUnsupportedError(
                f"Startup dual CAS probe failed on {self.uri!r} (pass single_writer=True to override): {exc}"
            ) from exc

    def _local_root(self) -> str:
        if self.uri.startswith("file://"):
            return self.uri[len("file://") :]
        return self.uri

    def cache_stats(self) -> dict[str, int] | None:
        raw = self._get_store().cache_stats_json()
        return json.loads(raw) if raw is not None else None

    def _get_immutable(self, rel_path: str, cache_key: str) -> bytes:
        store = self._get_store()
        if self._cache_dir is not None:
            return store.get_immutable_cached(rel_path, cache_key)
        data, _ = store.get(rel_path)
        return data

    # -------------------------------------------------------------------------
    # CQS Getters (`branch`, `tag`, `snapshot`, `ref`, `list_branches`, `list_tags`)
    # -------------------------------------------------------------------------

    def _read_branch_ref(self, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        name = validate_ref_name(name, kind="branch")
        try:
            raw, meta_json = self._get_store().get(f"refs/branches/{name}")
        except FileNotFoundError as exc:
            raise BranchNotFoundError(f"Branch {name!r} not found in {self.uri!r}") from exc
        doc = _validate_ref_doc(json.loads(raw.decode("utf-8")), "branch", name)
        return doc, json.loads(meta_json)

    def _read_branch_ref_or_deleted(self, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            return self._read_branch_ref(name)
        except BranchNotFoundError as exc:
            raise BranchDeletedError(f"Branch {name!r} was deleted mid-transaction") from exc

    def _read_tag_ref(self, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        name = validate_ref_name(name, kind="tag")
        try:
            raw, meta_json = self._get_store().get(f"refs/tags/{name}")
        except FileNotFoundError as exc:
            raise TagNotFoundError(f"Tag {name!r} not found in {self.uri!r}") from exc
        doc = _validate_ref_doc(json.loads(raw.decode("utf-8")), "tag", name)
        return doc, json.loads(meta_json)

    def branch(self, name: str = "main") -> Branch:
        self._read_branch_ref(name)
        return Branch(self, name)

    def tag(self, name: str) -> Tag:
        doc, _ = self._read_tag_ref(name)
        return Tag(self, name, doc)

    def snapshot(self, snapshot_id: str) -> Snapshot:
        if "/" in snapshot_id or ".." in snapshot_id:
            raise SnapshotNotFoundError(f"Invalid snapshot_id {snapshot_id!r}")
        try:
            raw = self._get_immutable(f"snapshots/{snapshot_id}.ldm", f"ldsm:{snapshot_id}")
        except FileNotFoundError as exc:
            raise SnapshotNotFoundError(f"Snapshot {snapshot_id!r} not found") from exc
        snap_json = rs.ldv2_decode_ldsm(raw, self._dek_map, self._require_encryption)
        return Snapshot(self, json.loads(snap_json))

    def ref(self, expr: str) -> Snapshot:
        """Resolves `branch:<name>[~N]`, `tag:<name>[~N]`, `snapshot:<id>[~N]`, or unqualified `<name>[~N]`."""
        qualifier, base, steps = parse_ref_expr(expr)
        if qualifier == "branch":
            snap = self.branch(base).snapshot()
        elif qualifier == "tag":
            snap = self.tag(base).snapshot()
        elif qualifier == "snapshot":
            snap = self.snapshot(base)
        else:
            # Unqualified ref: probe branches/<base> and tags/<base> IN PARALLEL (1 RTT)!
            store = self._get_store()

            def _probe(path: str) -> bytes | None:
                try:
                    data, _ = store.get(path)
                    return data
                except FileNotFoundError:
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                f_br = pool.submit(_probe, f"refs/branches/{base}")
                f_tg = pool.submit(_probe, f"refs/tags/{base}")
                b_raw, t_raw = f_br.result(), f_tg.result()

            if b_raw is not None and t_raw is not None:
                raise AmbiguousRefError(
                    f"Ref {base!r} matches both a branch and a tag; disambiguate with 'branch:{base}' or 'tag:{base}'"
                )
            if b_raw is not None:
                doc = _validate_ref_doc(json.loads(b_raw.decode("utf-8")), "branch", base)
                snap = self.snapshot(doc["snapshot_id"])
            elif t_raw is not None:
                doc = _validate_ref_doc(json.loads(t_raw.decode("utf-8")), "tag", base)
                snap = self.snapshot(doc["snapshot_id"])
            else:
                # Fallback: check if `base` is a concrete snapshot ID (`v00000001-<32hex>`)
                try:
                    snap = self.snapshot(base)
                except SnapshotNotFoundError as exc:
                    raise RefNotFoundError(f"Ref {expr!r} not found in {self.uri!r}") from exc

        # Walk first-parent lineage (`parent_snapshot_ids[0]`) `steps` times
        for _ in range(steps):
            parents = snap.parent_ids
            if not parents:
                raise SnapshotNotFoundError(f"Ancestry expression {expr!r} walks past root snapshot {snap.id!r}")
            parent_id = parents[0]
            try:
                snap = self.snapshot(parent_id)
            except SnapshotNotFoundError as exc:
                raise SnapshotGarbageCollectedError(
                    f"Ancestor snapshot {parent_id!r} referenced by {expr!r} was pruned by GC"
                ) from exc
        return snap

    def list_branches(self) -> list[str]:
        items = json.loads(self._get_store().list_prefix("refs/branches/"))
        return sorted(it["path"][len("refs/branches/") :] for it in items if it["path"].startswith("refs/branches/"))

    def list_tags(self) -> list[str]:
        items = json.loads(self._get_store().list_prefix("refs/tags/"))
        return sorted(it["path"][len("refs/tags/") :] for it in items if it["path"].startswith("refs/tags/"))

    def is_initialized(self) -> bool:
        """Detects an LDV2 repo using `refs/branches/main` as the canonical atomic activation marker."""
        try:
            self._get_store().head("refs/branches/main")
            return True
        except FileNotFoundError:
            return False

    # -------------------------------------------------------------------------
    # CQS Mutators (`create_branch`, `create_tag`, `delete_branch`, `delete_tag`)
    # -------------------------------------------------------------------------

    def create_branch(
        self,
        name: str,
        *,
        source: str | Snapshot | Branch | Tag = "main",
        message: str = "",
        author: str = "",
    ) -> Branch:
        self._ensure_cas_verified()
        bname = validate_ref_name(name, kind="branch")
        src_snap = (
            source
            if isinstance(source, Snapshot)
            else source.snapshot()
            if isinstance(source, (Branch, Tag))
            else self.ref(source)
        )
        store = self._get_store()
        snap_bytes, _ = store.get(f"snapshots/{src_snap.id}.ldm")
        tx_id = uuid.uuid4().hex

        # Peterson barrier: invisible ReaderLease FIRST -> verify not tombstoned -> CAS create branch!
        with ReaderLease(store, src_snap.id) as lease:
            lease.assert_valid_before_mutation()
            ref_bytes = _build_ref_json(
                "branch",
                bname,
                src_snap.id,
                src_snap.seq,
                src_snap.parent_ids,
                tx_id,
                snap_bytes,
                _now_unix_ms(),
                message=message or f"Branch {bname!r} from {src_snap.id}",
                author=author,
            )
            try:
                store.put_if_not_exists(f"refs/branches/{bname}", ref_bytes, True)
            except rs.Ldv2CasConflictError as exc:
                raise BranchExistsError(f"Branch {bname!r} already exists") from exc
        return Branch(self, bname)

    def create_tag(
        self,
        name: str,
        *,
        ref: str | Snapshot | Branch | Tag = "main",
        message: str = "",
        author: str = "",
    ) -> Tag:
        self._ensure_cas_verified()
        tname = validate_ref_name(name, kind="tag")
        target_snap = (
            ref if isinstance(ref, Snapshot) else ref.snapshot() if isinstance(ref, (Branch, Tag)) else self.ref(ref)
        )
        store = self._get_store()
        snap_bytes, _ = store.get(f"snapshots/{target_snap.id}.ldm")
        tx_id = uuid.uuid4().hex

        with ReaderLease(store, target_snap.id) as lease:
            lease.assert_valid_before_mutation()
            ref_bytes = _build_ref_json(
                "tag",
                tname,
                target_snap.id,
                target_snap.seq,
                target_snap.parent_ids,
                tx_id,
                snap_bytes,
                _now_unix_ms(),
                message=message,
                author=author,
            )
            try:
                store.put_if_not_exists(f"refs/tags/{tname}", ref_bytes, True)
            except rs.Ldv2CasConflictError as exc:
                raise TagExistsError(f"Tag {tname!r} already exists") from exc
        return Tag(self, tname, json.loads(ref_bytes.decode("utf-8")))

    def delete_branch(self, name: str) -> None:
        bname = validate_ref_name(name, kind="branch")
        default_branch = "main"
        try:
            head_raw, _ = self._get_store().get("HEAD")
            default_branch = json.loads(head_raw.decode("utf-8")).get("default_branch", "main")
        except FileNotFoundError:
            pass
        if bname == default_branch or bname == "main":
            raise ValueError(f"Cannot delete default branch {bname!r} referenced by HEAD")
        self._read_branch_ref(bname)
        self._get_store().delete(f"refs/branches/{bname}")

    def delete_tag(self, name: str, *, force: bool = False) -> None:
        if not force:
            raise ValueError("Tags are permanent GC roots; pass force=True to delete a tag")
        tname = validate_ref_name(name, kind="tag")
        self._read_tag_ref(tname)
        self._get_store().delete(f"refs/tags/{tname}")

    # -------------------------------------------------------------------------
    # Initial Ingest (`repo.optimize`)
    # -------------------------------------------------------------------------

    def optimize(
        self,
        fn: Callable[[Any], dict[str, Any]] | None,
        inputs: Iterable[Any],
        *,
        branch: str = "main",
        mode: str = "create",
        chunk_size: int | None = None,
        chunk_bytes: int = 64 * 1024 * 1024,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
    ) -> Snapshot:
        """Ingests `inputs` (optionally transformed by `fn`) into `.ld2` chunks & commits onto `branch`."""
        self._ensure_cas_verified()
        bname = validate_ref_name(branch, kind="branch")
        if mode not in ("create", "overwrite", "append"):
            raise ValueError(f"mode must be 'create', 'overwrite', or 'append'; got {mode!r}")

        records: Iterable[dict[str, Any]] = (fn(x) for x in inputs) if fn is not None else inputs

        if mode == "append":
            return self.branch(bname).append(
                records,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                codecs=codecs,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
            )

        store = self._get_store()
        existing_ref: tuple[dict[str, Any], dict[str, Any]] | None = None
        try:
            existing_ref = self._read_branch_ref(bname)
            if mode == "create":
                raise BranchExistsError(f"Branch {bname!r} already exists (use mode='overwrite' or 'append')")
        except BranchNotFoundError:
            existing_ref = None

        tx_id = uuid.uuid4().hex
        with WriterLease(store, tx_id=tx_id) as lease:
            dir_entries, schema_descs, total_rows, new_ca_keys = self._write_chunks_and_pages(
                records=records,
                col_ids=None,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                codecs=codecs,
                key_id=key_id,
                columnar_batches=columnar_batches,
            )
            return self._finalize_initial_commit(
                store=store,
                lease=lease,
                tx_id=tx_id,
                bname=bname,
                existing_ref=existing_ref,
                dir_entries=dir_entries,
                schema_descs=schema_descs,
                total_rows=total_rows,
                new_ca_keys=new_ca_keys,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
            )

    def commit_prewritten_chunks(
        self,
        dir_entries: list[dict[str, Any]],
        schema_descs: list[dict[str, Any]],
        *,
        branch: str = "main",
        mode: str = "create",
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        """Commits `.ld2` shards already written to `chunks/{uuid[:2]}/{uuid}.ld2` into a Snapshot."""
        self._ensure_cas_verified()
        bname = validate_ref_name(branch, kind="branch")
        store = self._get_store()
        existing_ref: tuple[dict[str, Any], dict[str, Any]] | None = None
        try:
            existing_ref = self._read_branch_ref(bname)
            if mode == "create":
                raise BranchExistsError(f"Branch {bname!r} already exists (use mode='overwrite')")
        except BranchNotFoundError:
            existing_ref = None
        total_rows = sum(int(e["num_rows"]) for e in dir_entries)
        tx_id = uuid.uuid4().hex
        with WriterLease(store, tx_id=tx_id) as lease:
            return self._finalize_initial_commit(
                store=store,
                lease=lease,
                tx_id=tx_id,
                bname=bname,
                existing_ref=existing_ref,
                dir_entries=dir_entries,
                schema_descs=schema_descs,
                total_rows=total_rows,
                new_ca_keys=[],
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
            )

    def _finalize_initial_commit(
        self,
        *,
        store: Any,
        lease: WriterLease,
        tx_id: str,
        bname: str,
        existing_ref: tuple[dict[str, Any], dict[str, Any]] | None,
        dir_entries: list[dict[str, Any]],
        schema_descs: list[dict[str, Any]],
        total_rows: int,
        new_ca_keys: list[str],
        message: str,
        author: str,
        metadata: dict[str, str] | None,
        key_id: int | None,
    ) -> Snapshot:
        page_hashes, page_rows, page_ca_keys = self._pack_and_upload_base_pages(dir_entries)
        new_ca_keys.extend(page_ca_keys)

        prefix = [0]
        for pr in page_rows:
            prefix.append(prefix[-1] + pr)

        logical_cols = []
        resolutions = []
        for sd in schema_descs:
            lcid = int(sd["logical_column_id"])
            logical_cols.append(
                {
                    "column_uuid": list(uuid.uuid4().bytes),
                    "logical_column_id": lcid,
                    "name": sd["name"],
                    "logical_type_id": sd["logical_type_id"],
                    "elem_dtype_id": sd["elem_dtype_id"],
                    "flags": sd["flags"],
                    "list_depth": sd["list_depth"],
                    "shape": sd["shape"],
                    "default_value_bytes": [],
                }
            )
            resolutions.append(
                {
                    "logical_column_id": lcid,
                    "layer_id": 0,
                    "file_local_column_id": lcid,
                    "flags": 0,
                    "fallback_layer_id": 0,
                    "fallback_file_local_column_id": 0,
                }
            )

        seq = (int(existing_ref[0]["seq"]) + 1) if existing_ref is not None else 1
        parents = [existing_ref[0]["snapshot_id"]] if existing_ref is not None else []
        snap_id = _make_snapshot_id(seq, tx_id)

        root_dict: dict[str, Any] = {
            "tx_id": _hex_to_uuid_list(tx_id),
            "meta": {
                "snapshot_id": snap_id,
                "seq": seq,
                "parent_snapshot_ids": parents,
                "rollback_of_snapshot_id": None,
                "created_at_unix_ms": _now_unix_ms(),
                "total_rows": total_rows,
                "total_chunks": len(dir_entries),
                "next_column_id": len(logical_cols),
            },
            "schema": {
                "columns": logical_cols,
                "group_layouts_json": "{}",
                "pytree_spec_json": "{}",
            },
            "resolution": resolutions,
            "base_pages": {
                "page_row_prefix": prefix,
                "page_hashes": page_hashes,
            },
            "sidecar_layers": [],
            "selection_views": [],
            "storage_namespaces": [],
            "commit_meta": {
                "message": message or "Initial ingest",
                "author": author,
                "metadata": list((metadata or {}).items()),
            },
        }

        enc_key_id = key_id if key_id is not None else self._default_key_id
        dek = self._dek_map[enc_key_id] if (enc_key_id and self._dek_map) else None
        ldsm_bytes = rs.ldv2_encode_ldsm(json.dumps(root_dict), enc_key_id, dek)
        store.put(f"snapshots/{snap_id}.ldm", ldsm_bytes, False)

        lease.assert_and_renew_before_commit(new_ca_keys)
        ref_bytes = _build_ref_json(
            "branch",
            bname,
            snap_id,
            seq,
            parents,
            tx_id,
            ldsm_bytes,
            root_dict["meta"]["created_at_unix_ms"],
            message=message or "Initial ingest",
            author=author,
        )

        if existing_ref is None:
            try:
                store.put_if_not_exists(f"refs/branches/{bname}", ref_bytes, True)
            except rs.Ldv2CasConflictError as exc:
                raise BranchExistsError(f"Branch {bname!r} was created concurrently") from exc
            # Write HEAD marker AFTER refs/branches/main (Contract 2 §1!)
            if bname == "main":
                head_bytes = json.dumps({"format": "ldv2", "format_version": 1, "default_branch": "main"}).encode(
                    "utf-8"
                )
                with contextlib.suppress(rs.Ldv2CasConflictError):
                    store.put_if_not_exists("HEAD", head_bytes, False)
        else:
            try:
                store.put_if_match(
                    f"refs/branches/{bname}",
                    ref_bytes,
                    existing_ref[1].get("e_tag"),
                    existing_ref[1].get("version"),
                    True,
                )
            except rs.Ldv2CasConflictError as exc:
                raise ConcurrentCommitConflictError(f"Concurrent overwrite on branch {bname!r}") from exc

        return Snapshot(self, root_dict)

    # -------------------------------------------------------------------------
    # History, Diff, Verify, & GC (`log`, `diff`, `verify`, `gc`)
    # -------------------------------------------------------------------------

    def log(self, ref: str = "main", *, limit: int = 20) -> list[Snapshot]:
        """Walks first-parent lineage (`parent_snapshot_ids[0]`) from `ref`."""
        cur = self.ref(ref)
        out = [cur]
        while len(out) < limit and cur.parent_ids:
            try:
                cur = self.snapshot(cur.parent_ids[0])
                out.append(cur)
            except SnapshotNotFoundError:
                break
        return out

    def diff(self, ref_a: str | Snapshot | Branch | Tag, ref_b: str | Snapshot | Branch | Tag) -> DiffReport:
        """Structural diff comparing two `LDSM` roots (`<1 ms`), fetching ONLY differing pages."""
        sa = (
            ref_a
            if isinstance(ref_a, Snapshot)
            else ref_a.snapshot()
            if isinstance(ref_a, (Branch, Tag))
            else self.ref(ref_a)
        )
        sb = (
            ref_b
            if isinstance(ref_b, Snapshot)
            else ref_b.snapshot()
            if isinstance(ref_b, (Branch, Tag))
            else self.ref(ref_b)
        )
        rep = DiffReport(
            ref_a=str(ref_a),
            ref_b=str(ref_b),
            snapshot_a=sa.id,
            snapshot_b=sb.id,
        )

        # Columns matched strictly by immutable column_uuid!
        cols_a = {
            _uuid_list_to_hex(c["column_uuid"]): c
            for c in sa._root["schema"]["columns"]
            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        }
        cols_b = {
            _uuid_list_to_hex(c["column_uuid"]): c
            for c in sb._root["schema"]["columns"]
            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
        }
        for cu, cb in cols_b.items():
            if cu not in cols_a:
                rep.columns_added.append(cb["name"])
            else:
                ca = cols_a[cu]
                if ca["name"] != cb["name"]:
                    rep.columns_renamed.append((ca["name"], cb["name"]))
                if int(ca["logical_type_id"]) != int(cb["logical_type_id"]):
                    rep.columns_cast.append((cb["name"], int(ca["logical_type_id"]), int(cb["logical_type_id"])))
        for cu, ca in cols_a.items():
            if cu not in cols_b:
                rep.columns_removed.append(ca["name"])

        # Base chunks: skip identical LDPG page hashes!
        hashes_a = {_uuid_list_to_hex(h) for h in sa._root["base_pages"]["page_hashes"]}
        hashes_b = {_uuid_list_to_hex(h) for h in sb._root["base_pages"]["page_hashes"]}
        only_a_chunks: set[str] = set()
        only_b_chunks: set[str] = set()
        for h in hashes_a - hashes_b:
            if h == _ZERO_HASH_HEX:
                continue
            _, ej = rs.ldv2_decode_dir_page(self._get_immutable(f"pages/{h}.ldm", f"page:{h}"))
            only_a_chunks.update(e["chunk_uuid_hex"] for e in json.loads(ej))
        for h in hashes_b - hashes_a:
            if h == _ZERO_HASH_HEX:
                continue
            _, ej = rs.ldv2_decode_dir_page(self._get_immutable(f"pages/{h}.ldm", f"page:{h}"))
            only_b_chunks.update(e["chunk_uuid_hex"] for e in json.loads(ej))
        rep.chunks_added = sorted(only_b_chunks - only_a_chunks)
        rep.chunks_removed = sorted(only_a_chunks - only_b_chunks)

        # Sidecar layers & views
        la = {layer["layer_name"] for layer in sa._root.get("sidecar_layers", [])}
        lb = {layer["layer_name"] for layer in sb._root.get("sidecar_layers", [])}
        rep.sidecar_layers_added = sorted(lb - la)
        rep.sidecar_layers_removed = sorted(la - lb)

        va = {v["view_name"]: int(v["total_selected_rows"]) for v in sa._root.get("selection_views", [])}
        vb = {v["view_name"]: int(v["total_selected_rows"]) for v in sb._root.get("selection_views", [])}
        rep.views_added = sorted(set(vb) - set(va))
        rep.views_removed = sorted(set(va) - set(vb))
        for vn in sorted(set(va) & set(vb)):
            if va[vn] != vb[vn]:
                rep.view_row_deltas[vn] = vb[vn] - va[vn]

        return rep

    def verify(self, ref: str = "main", *, deep: bool = False) -> VerifyReport:
        """Verifies LDSM integrity/auth, BLAKE3-128 page hashes, sidecar bindings, and optionally every chunk."""
        snap = self.ref(ref)
        rep = VerifyReport(snapshot_id=snap.id, deep=deep)
        store = self._get_store()

        num_pages = len(snap._root["base_pages"]["page_hashes"])
        base_entries_by_page: list[list[dict[str, Any]]] = []
        for p_idx in range(num_pages):
            h_hex = _uuid_list_to_hex(snap._root["base_pages"]["page_hashes"][p_idx])
            raw, _ = store.get(f"pages/{h_hex}.ldm")
            if rs.ldv2_blake3_128_hex(raw) != h_hex:
                raise VerificationError(f"BLAKE3-128 mismatch on pages/{h_hex}.ldm")
            kind, ej = rs.ldv2_decode_dir_page(raw)
            if kind != "base":
                raise VerificationError(f"Expected base page at pages/{h_hex}.ldm")
            entries = json.loads(ej)
            base_entries_by_page.append(entries)
            rep.pages_checked += 1
            for ent in entries:
                cu = ent["chunk_uuid_hex"]
                c_path = f"chunks/{cu[:2]}/{cu}.ld2"
                if deep:
                    c_bytes, _ = store.get(c_path)
                    reader = rs.ChunkReaderV2.from_bytes(c_bytes, self._dek_map)
                    reader.verify(True)
                else:
                    store.head(c_path)
                rep.chunks_checked += 1

        for layer in snap._root.get("sidecar_layers", []):
            lname = layer["layer_name"]
            for p_idx, h_bytes in enumerate(layer["sidecar_page_hashes"]):
                h_hex = _uuid_list_to_hex(h_bytes)
                if h_hex == _ZERO_HASH_HEX:
                    continue
                raw, _ = store.get(f"sidecar_pages/{lname}/{h_hex}.ldm")
                if rs.ldv2_blake3_128_hex(raw) != h_hex:
                    raise VerificationError(f"BLAKE3-128 mismatch on sidecar_pages/{lname}/{h_hex}.ldm")
                kind, sj = rs.ldv2_decode_dir_page(raw)
                if kind != "sidecar":
                    raise VerificationError(f"Expected sidecar page at sidecar_pages/{lname}/{h_hex}.ldm")
                slots = json.loads(sj)
                rep.sidecar_pages_checked += 1
                base_entries = base_entries_by_page[p_idx]
                for slot_idx, slot in enumerate(slots):
                    if slot is None:
                        continue
                    b_ent = base_entries[slot_idx]
                    if slot["base_chunk_uuid_hex"] != b_ent["chunk_uuid_hex"] or int(slot["num_rows"]) != int(
                        b_ent["num_rows"]
                    ):
                        raise VerificationError(
                            f"Sidecar {slot['sidecar_uuid_hex']} does not match base chunk {b_ent['chunk_uuid_hex']}"
                        )
                    su = slot["sidecar_uuid_hex"]
                    s_path = f"sidecars/{su[:2]}/{su}.col.ld2"
                    if deep:
                        s_bytes, _ = store.get(s_path)
                        rs.ChunkReaderV2.from_bytes(s_bytes, self._dek_map).verify(True)
                    else:
                        store.head(s_path)
                    rep.sidecar_chunks_checked += 1

        for view in snap._root.get("selection_views", []):
            vname = view["view_name"]
            for p_idx, h_bytes in enumerate(view["view_page_hashes"]):
                h_hex = _uuid_list_to_hex(h_bytes)
                if h_hex == _ZERO_HASH_HEX:
                    continue
                raw, _ = store.get(f"selections/{vname}/{h_hex}.lds")
                if rs.ldv2_blake3_128_hex(raw) != h_hex:
                    raise VerificationError(f"BLAKE3-128 mismatch on selections/{vname}/{h_hex}.lds")
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in base_entries_by_page[p_idx]}
                rs.ldv2_decode_ldsv_page(raw, base_rows)
                rep.view_pages_checked += 1

        return rep

    def gc(
        self,
        *,
        retention_hours: float = 24.0,
        min_retained_snapshots: int = 5,
        orphan_grace_hours: float = 6.0,
        dry_run: bool = False,
        cooldown_secs: float = 900.0,
    ) -> GcReport:
        """Runs Contract 2 §3 two-phase server-timestamp GC with strict-order Peterson barrier."""
        return run_gc(
            self._get_store(),
            retention_hours=retention_hours,
            min_retained_snapshots=min_retained_snapshots,
            orphan_grace_hours=orphan_grace_hours,
            dry_run=dry_run,
            dek_map=self._dek_map,
            require_encryption=self._require_encryption,
            cooldown_secs=cooldown_secs,
        )

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------

    def _write_chunks_and_pages(
        self,
        *,
        records: Iterable[dict[str, Any]],
        col_ids: dict[str, int] | None,
        chunk_size: int | None,
        chunk_bytes: int,
        codecs: dict[str, tuple[int, int]] | None,
        key_id: int | None,
        columnar_batches: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[str]]:
        store = self._get_store()
        enc_key_id = key_id if key_id is not None else self._default_key_id
        dek = self._dek_map[enc_key_id] if (enc_key_id and self._dek_map) else None

        buf: list[dict[str, Any]] = []
        est_bytes = 0
        dir_entries: list[dict[str, Any]] = []
        schema_descs: list[dict[str, Any]] = []
        total_rows = 0
        inferred_col_ids = dict(col_ids) if col_ids is not None else None
        max_rows = chunk_size if chunk_size is not None else 100_000

        def _write_packed(batch_or_rows: Any) -> None:
            nonlocal inferred_col_ids, schema_descs, total_rows
            if inferred_col_ids is None:
                sample_keys = batch_or_rows.keys() if isinstance(batch_or_rows, dict) else batch_or_rows[0].keys()
                inferred_col_ids = {k: i for i, k in enumerate(sample_keys)}
            nrows, rust_cols, sdescs = infer_and_pack_columns(batch_or_rows, inferred_col_ids, codecs=codecs)
            if not schema_descs:
                schema_descs = sdescs
            chunk_uuid = uuid.uuid4().hex
            w_opts: dict[str, Any] = {"num_rows": nrows, "chunk_uuid_hex": chunk_uuid}
            if enc_key_id is not None:
                w_opts["key_id"] = enc_key_id
            c_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
            store.put(f"chunks/{chunk_uuid[:2]}/{chunk_uuid}.ld2", c_bytes, False)
            dir_entries.append(json.loads(dir_json))
            total_rows += nrows

        if columnar_batches:
            for batch in records:
                _write_packed(batch)
            return dir_entries, schema_descs, total_rows, []

        def _flush() -> None:
            nonlocal est_bytes
            if not buf:
                return
            _write_packed(buf)
            buf.clear()
            est_bytes = 0

        for rec in records:
            buf.append(rec)
            est_bytes += _estimate_row_bytes(rec)
            if len(buf) >= max_rows or (chunk_bytes > 0 and est_bytes >= chunk_bytes):
                _flush()
        _flush()
        return dir_entries, schema_descs, total_rows, []

    def _pack_and_upload_base_pages(
        self, dir_entries: list[dict[str, Any]]
    ) -> tuple[list[list[int]], list[int], list[str]]:
        if not dir_entries:
            return [], [], []
        store = self._get_store()
        # Estimate entry bytes using Contract 2 §4.2 exact sizes: 56 + 48*spans + 24*zone_maps
        sample = dir_entries[0]
        entry_bytes = 56 + 48 * len(sample.get("spans", [])) + 24 * len(sample.get("zone_maps", []))
        per_page = rs.ldv2_compute_chunks_per_page(entry_bytes)

        page_hashes: list[list[int]] = []
        page_rows: list[int] = []
        ca_keys: list[str] = []
        for i in range(0, len(dir_entries), per_page):
            chunk_slice = dir_entries[i : i + per_page]
            p_bytes, p_hash_hex = rs.ldv2_encode_base_dir_page(json.dumps(chunk_slice))
            p_path = f"pages/{p_hash_hex}.ldm"
            store.put(p_path, p_bytes, False)  # Always unconditional PutObject (resurrection guard!)
            ca_keys.append(p_path)
            page_hashes.append(_hex_to_uuid_list(p_hash_hex))
            page_rows.append(sum(int(e["num_rows"]) for e in chunk_slice))
        return page_hashes, page_rows, ca_keys

    def _commit_new_snapshot(
        self,
        *,
        branch_name: str,
        parent_ref_doc: dict[str, Any],
        parent_ref_meta: dict[str, Any],
        new_root: dict[str, Any],
        tx_id: str,
        lease: WriterLease,
        newly_written_ca_keys: list[str],
        extra_parent_ids: list[str] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
    ) -> Snapshot:
        store = self._get_store()
        parent_ids = [parent_ref_doc["snapshot_id"]]
        max_parent_seq = int(parent_ref_doc["seq"])
        if extra_parent_ids:
            for ep in extra_parent_ids:
                parent_ids.append(ep)
                max_parent_seq = max(max_parent_seq, self.snapshot(ep).seq)

        seq = max_parent_seq + 1
        snap_id = _make_snapshot_id(seq, tx_id)
        now_ms = _now_unix_ms()

        new_root["tx_id"] = _hex_to_uuid_list(tx_id)
        new_root["meta"]["snapshot_id"] = snap_id
        new_root["meta"]["seq"] = seq
        new_root["meta"]["parent_snapshot_ids"] = parent_ids
        new_root["meta"]["created_at_unix_ms"] = now_ms
        new_root["commit_meta"] = {
            "message": message,
            "author": author,
            "metadata": list((metadata or {}).items()),
        }

        enc_key_id = self._default_key_id
        dek = self._dek_map[enc_key_id] if (enc_key_id and self._dek_map) else None
        ldsm_bytes = rs.ldv2_encode_ldsm(json.dumps(new_root), enc_key_id, dek)
        store.put(f"snapshots/{snap_id}.ldm", ldsm_bytes, False)

        # Zombie-writer fence + content-addressed resurrection guard BEFORE CAS flip!
        lease.assert_and_renew_before_commit(newly_written_ca_keys)

        ref_bytes = _build_ref_json(
            "branch",
            branch_name,
            snap_id,
            seq,
            parent_ids,
            tx_id,
            ldsm_bytes,
            now_ms,
            message=message,
            author=author,
        )
        try:
            store.put_if_match(
                f"refs/branches/{branch_name}",
                ref_bytes,
                parent_ref_meta.get("e_tag"),
                parent_ref_meta.get("version"),
                True,
            )
        except rs.Ldv2CasConflictError as exc:
            raise ConcurrentCommitConflictError(
                f"CAS conflict committing {snap_id} onto branch {branch_name!r}"
            ) from exc

        return Snapshot(self, new_root)

    def _is_ancestor(self, ancestor_id: str, descendant_id: str) -> bool:
        if ancestor_id == descendant_id:
            return True
        visited: set[str] = set()
        queue = deque([descendant_id])
        while queue:
            cur_id = queue.popleft()
            if cur_id in visited:
                continue
            visited.add(cur_id)
            try:
                s = self.snapshot(cur_id)
            except SnapshotNotFoundError:
                continue
            for p in s.parent_ids:
                if p == ancestor_id:
                    return True
                if p not in visited:
                    queue.append(p)
        return False

    def _ancestors_with_depth(self, start: Snapshot) -> dict[str, tuple[int, Snapshot]]:
        out: dict[str, tuple[int, Snapshot]] = {}
        queue = deque([(start, 0)])
        while queue:
            s, d = queue.popleft()
            if s.id in out:
                continue
            out[s.id] = (d, s)
            for pid in s.parent_ids:
                try:
                    ps = self.snapshot(pid)
                    if ps.seq >= s.seq:
                        raise VerificationError(f"Snapshot DAG cycle: {s.id} (seq={s.seq}) -> {pid} (seq={ps.seq})")
                    if pid not in out:
                        queue.append((ps, d + 1))
                except SnapshotNotFoundError:
                    continue
        return out

    def _find_unique_lca(self, a: Snapshot, b: Snapshot) -> Snapshot:
        anc_a = self._ancestors_with_depth(a)
        anc_b = self._ancestors_with_depth(b)
        common = set(anc_a.keys()) & set(anc_b.keys())
        if not common:
            raise MergeConflictError(f"Snapshots {a.id!r} and {b.id!r} share no common ancestor")

        # Keep only maximal common ancestors (no other common ancestor has it as a strict ancestor)
        lcas: list[str] = []
        for cand in common:
            if not any(other != cand and self._is_ancestor(cand, other) for other in common):
                lcas.append(cand)
        if len(lcas) > 1:
            raise AmbiguousMergeBaseError(
                f"Criss-cross merge history has multiple incomparable LCAs: {sorted(lcas)}; pass explicit base="
            )
        return anc_a[lcas[0]][1]

    def __repr__(self) -> str:
        return f"DatasetRepo(uri={self.uri!r})"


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


def _build_ldv2_streaming_dataset_cls() -> type:
    """Lazily mix in ``torch.utils.data.IterableDataset`` only when streaming is used."""
    existing = globals().get("Ldv2StreamingDataset")
    if isinstance(existing, type):
        return existing
    try:
        from torch.utils.data import IterableDataset as _TorchIterableDataset
    except ImportError:  # pragma: no cover

        class Ldv2StreamingDataset(_Ldv2StreamingDatasetBase):
            pass

    else:

        class Ldv2StreamingDataset(_Ldv2StreamingDatasetBase, _TorchIterableDataset):  # type: ignore[no-redef]
            pass

    Ldv2StreamingDataset.__module__ = __name__
    Ldv2StreamingDataset.__qualname__ = "Ldv2StreamingDataset"
    globals()["Ldv2StreamingDataset"] = Ldv2StreamingDataset
    return Ldv2StreamingDataset


if TYPE_CHECKING:
    from torch.utils.data import IterableDataset as _TorchIterableDataset

    class Ldv2StreamingDataset(_Ldv2StreamingDatasetBase, _TorchIterableDataset):
        pass


def __getattr__(name: str) -> Any:
    if name == "Ldv2StreamingDataset":
        return _build_ldv2_streaming_dataset_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
