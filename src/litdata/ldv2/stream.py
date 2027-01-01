# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""High-throughput streaming dataset, shared worker plan, and zero-copy fast iterator for LDV2."""

from __future__ import annotations

import bisect
import contextlib
import json
import os
import sys
import threading
import uuid
import warnings
from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from litdata.ldv2._helpers import _ZERO_HASH_HEX, _uuid_list_to_hex, rs
from litdata.ldv2.leases import ReaderLease
from litdata.ldv2.pytree_codec import PyTreeRowDecoder, parse_pytree_spec, resolve_column_codecs
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_NULLABLE,
    COL_SCHEMA_FLAG_TOMBSTONED,
    DLPACK_SUPPORTED_TYPE_IDS,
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
    TYPE_U8,
    TYPE_U16,
    TYPE_U32,
    TYPE_U64,
    TYPE_UTF8,
    TYPE_VAR_TENSOR,
    decode_dlpack_view,
    decode_rust_column,
)

if TYPE_CHECKING:
    from litdata.ldv2.repo import DatasetRepo

_STREAM_LOCK_INIT_GUARD = threading.RLock()
_BUILD_DATASET_CLS_LOCK = threading.Lock()


def _reset_stream_init_guard_in_child() -> None:
    global _STREAM_LOCK_INIT_GUARD
    _STREAM_LOCK_INIT_GUARD = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_stream_init_guard_in_child)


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
        columns: Sequence[str] | None = None,
        view: str | None = None,
        shuffle: bool = False,
        seed: int = 42,
        leases: str | bool = "auto",
        subsample: float = 1.0,
        chunk_row_selection: list[tuple[int, list[int] | None]] | None = None,
        item_loader: Any = None,
        allow_pickle: bool = False,
        transform: Any = None,
        serializers: dict[str, Any] | None = None,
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
        self._item_loader = item_loader
        self._allow_pickle = bool(allow_pickle)
        self._transform = transform
        self._serializers = dict(serializers) if serializers is not None else None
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
        self._reader_lru_lock = threading.RLock()
        self._reader_lru_pid = os.getpid()
        self._owns_snapshot = True
        self._chunk_index_cache: tuple[str, str | None, dict[str, Any]] | None = None
        self._row_reader_lru: OrderedDict[int, Any] = OrderedDict()
        self._row_decoded_lru: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._flat_tokens_lru: OrderedDict[int, np.ndarray] = OrderedDict()
        self._sidecar_page_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
        self._pytree_decoders: dict[int, PyTreeRowDecoder] = {}
        self._phys_matches_cache: dict[tuple[int, tuple[str, ...]], bool] = {}
        self._maybe_acquire_reader_lease()

    def _lru_lock(self) -> Any:
        pid = os.getpid()
        lock = getattr(self, "_reader_lru_lock", None)
        if getattr(self, "_reader_lru_pid", None) == pid and lock is not None:
            return lock
        with _STREAM_LOCK_INIT_GUARD:
            lock = getattr(self, "_reader_lru_lock", None)
            if getattr(self, "_reader_lru_pid", None) != pid or lock is None:
                lock = threading.RLock()
                # Drop inherited mmap readers after fork so child workers open fresh mappings.
                self._row_reader_lru = OrderedDict()
                self._row_decoded_lru = OrderedDict()
                if hasattr(self, "_flat_tokens_lru"):
                    self._flat_tokens_lru = OrderedDict()
                self._reader_lru_lock = lock
                self._reader_lru_pid = pid
            return lock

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
        # Only the rank-0 main process acquires reader leases
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return
        except ImportError:
            pass

        store = self._repo._get_store()
        if self._leases_mode == "auto" and store.is_local():
            return  # Disabled automatically on local POSIX mounts

        env_job = os.environ.get("TORCHELASTIC_RUN_ID") or os.environ.get("SLURM_JOB_ID")
        job_id = f"{env_job}-{uuid.uuid4().hex[:8]}" if env_job else f"ds-{uuid.uuid4().hex[:12]}"
        try:
            self._reader_lease = ReaderLease(
                self._repo._get_store, self._snapshot_id, job_id=job_id, background_heartbeat=True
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
        new_snapshot_id = str(state["snapshot_id"])
        new_view = state.get("view")
        new_seed = int(state.get("seed", self._seed))
        snap_changed = new_snapshot_id != self._snapshot_id
        view_changed = new_view != self._view
        seed_changed = new_seed != self._seed
        self._snapshot_id = new_snapshot_id
        self._view = new_view
        self._epoch = int(state.get("epoch", 0))
        self._rows_yielded = int(state.get("rows_yielded", 0))
        self._resume_skip = self._rows_yielded
        self._seed = new_seed
        if snap_changed or view_changed:
            self.close_readers()
            self._pytree_decoders.clear()
            self._phys_matches_cache.clear()
            self._chunk_index_cache = None
        elif seed_changed and 0.0 < float(getattr(self, "_subsample", 1.0)) < 1.0 and self._shuffle:
            self.close_readers()
            self._chunk_index_cache = None
        if snap_changed:
            if self._reader_lease is not None and os.getpid() == self._owner_pid:
                self._reader_lease.release()
                self._reader_lease = None
            self._maybe_acquire_reader_lease()

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def close_readers(self, *, _from_del: bool = False) -> None:
        pid = os.getpid()
        lock = getattr(self, "_reader_lru_lock", None)
        if _from_del and (lock is None or getattr(self, "_reader_lru_pid", None) != pid):
            # Finalizing an unreachable (or partially initialized / post-fork) instance:
            # clear caches directly without acquiring `_STREAM_LOCK_INIT_GUARD` or allocating during GC.
            for attr in (
                "_row_reader_lru",
                "_row_decoded_lru",
                "_flat_tokens_lru",
                "_sidecar_page_cache",
                "_phys_matches_cache",
            ):
                d = getattr(self, attr, None)
                if d is not None:
                    d.clear()
        else:
            with self._lru_lock():
                self._row_reader_lru.clear()
                self._row_decoded_lru.clear()
                if hasattr(self, "_flat_tokens_lru"):
                    self._flat_tokens_lru.clear()
                self._sidecar_page_cache.clear()
                if hasattr(self, "_phys_matches_cache"):
                    self._phys_matches_cache.clear()
        if getattr(self, "_owns_snapshot", True):
            cached = getattr(self, "_chunk_index_cache", None)
            if cached is not None:
                snap = cached[2].get("snap") if isinstance(cached[2], dict) else None
                if snap is not None and hasattr(snap, "close"):
                    snap.close()

    def close(self, *, _from_del: bool = False) -> None:
        self.close_readers(_from_del=_from_del)
        lease = getattr(self, "_reader_lease", None)
        if lease is not None and os.getpid() == getattr(self, "_owner_pid", None):
            lease.release()
            self._reader_lease = None

    def __enter__(self) -> _Ldv2StreamingDatasetBase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close(_from_del=True)

    def __getstate__(self) -> dict[str, Any]:
        # PyTorch DataLoader spawn/fork pickling: workers NEVER own reader leases or open mmaps!
        state = self.__dict__.copy()
        state["_reader_lease"] = None
        state["_reader_lru_lock"] = None
        state["_reader_lru_pid"] = None
        state["_row_reader_lru"] = OrderedDict()
        state["_row_decoded_lru"] = OrderedDict()
        state["_flat_tokens_lru"] = OrderedDict()
        state["_sidecar_page_cache"] = {}
        state["_pytree_decoders"] = {}
        state["_phys_matches_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reader_lease = None
        self._owner_pid = os.getpid()
        self._reader_lru_lock = threading.RLock()
        self._reader_lru_pid = os.getpid()
        if not hasattr(self, "_owns_snapshot"):
            self._owns_snapshot = True
        if not hasattr(self, "_chunk_index_cache"):
            self._chunk_index_cache = None
        if not hasattr(self, "_row_reader_lru"):
            self._row_reader_lru = OrderedDict()
        if not hasattr(self, "_row_decoded_lru"):
            self._row_decoded_lru = OrderedDict()
        if not hasattr(self, "_flat_tokens_lru"):
            self._flat_tokens_lru = OrderedDict()
        if not hasattr(self, "_sidecar_page_cache"):
            self._sidecar_page_cache = {}
        if not hasattr(self, "_pytree_decoders"):
            self._pytree_decoders = {}
        if not hasattr(self, "_phys_matches_cache"):
            self._phys_matches_cache = {}
        if not hasattr(self, "_item_loader"):
            self._item_loader = None
        if not hasattr(self, "_allow_pickle"):
            self._allow_pickle = False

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
        clone._item_loader = getattr(self, "_item_loader", None)
        clone._allow_pickle = getattr(self, "_allow_pickle", False)
        clone._transform = getattr(self, "_transform", None)
        s = getattr(self, "_serializers", None)
        clone._serializers = dict(s) if s is not None else None
        clone._epoch = self._epoch
        clone._rows_yielded = self._rows_yielded
        clone._resume_skip = self._resume_skip
        clone._snapshot_id = self._snapshot_id
        clone._reader_lease = None
        clone._owner_pid = os.getpid()
        clone._reader_lru_lock = threading.RLock()
        clone._reader_lru_pid = clone._owner_pid
        clone._owns_snapshot = False
        clone._chunk_index_cache = self._chunk_index_cache
        clone._row_reader_lru = OrderedDict()
        clone._row_decoded_lru = OrderedDict()
        clone._flat_tokens_lru = OrderedDict()
        clone._sidecar_page_cache = {}
        clone._pytree_decoders = {}
        clone._phys_matches_cache = {}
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
        has_sidecars = bool(snap._root.get("sidecar_layers"))
        is_encrypted = bool(self._repo._dek_map)

        schema_by_name: dict[str, dict[str, Any]] = {}
        for c in snap._root.get("schema", {}).get("columns", []):
            if not (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED):
                schema_by_name[c["name"]] = c

        pytree_spec_json = snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}"
        pytree_meta = parse_pytree_spec(pytree_spec_json, allow_pickle=bool(getattr(self, "_allow_pickle", False)))
        has_pytree = pytree_meta is not None

        # Detect dynamic TokensLoader(block_size=B, stride=S) over variable-length or non-matching fixed token tensors.
        dyn_tokens_cfg: dict[str, Any] | None = None
        tok_torch_dtype: str | None = None
        il = getattr(self, "_item_loader", None)
        is_tokens_loader = il is not None and type(il).__name__ == "TokensLoader"
        il_block = getattr(il, "_block_size", None) if is_tokens_loader else None
        il_stride = getattr(il, "_stride", il_block) if is_tokens_loader else None
        if len(col_names) == 1 and col_names[0] in schema_by_name:
            c0 = schema_by_name[col_names[0]]
            tid0 = int(c0["logical_type_id"])
            if pytree_meta is not None:
                c0_codec = None
                by_uuid = pytree_meta.get("col_codecs_by_uuid")
                if by_uuid and c0.get("column_uuid"):
                    c0_codec = by_uuid.get(_uuid_list_to_hex(c0["column_uuid"]))
                if c0_codec is None:
                    c0_codec = pytree_meta.get("col_codecs", {}).get(col_names[0])
                if c0_codec and c0_codec.get("kind") == "torch":
                    tok_torch_dtype = str(c0_codec["dtype"])
            if (
                il_block is not None
                and int(il_block) > 0
                and il_stride is not None
                and int(il_stride) > 0
                and tid0 in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR)
            ):
                bs_tok = int(il_block)
                st_tok = int(il_stride)
                shape0 = tuple(int(d) for d in (c0.get("shape") or []))
                fixed_elems = 1
                for d in shape0:
                    fixed_elems *= d
                if tid0 == TYPE_VAR_TENSOR or not shape0 or fixed_elems != bs_tok or st_tok != bs_tok:
                    dyn_tokens_cfg = {
                        "col": col_names[0],
                        "block_size": bs_tok,
                        "stride": st_tok,
                        "tid": tid0,
                        "fixed_elems": fixed_elems if (tid0 == TYPE_FIXED_TENSOR and shape0) else 0,
                        "elem_dtype_id": int(c0.get("elem_dtype_id", 0)),
                        "torch_dtype": tok_torch_dtype,
                    }

        intervals: list[list[int]] = []
        begins: list[int] = []
        raw_entries: list[tuple[int, int, dict[str, Any], list[int] | None, str | None]] = []
        raw_eff_lens: list[int] = []
        needed_pages = [
            p_idx
            for p_idx in range(num_pages)
            if not (v_entry is not None and _uuid_list_to_hex(v_entry["view_page_hashes"][p_idx]) == _ZERO_HASH_HEX)
        ]
        if not is_local and len(needed_pages) > 1:
            snap._prefetch_base_pages(needed_pages)
            if v_entry is not None:
                base_rows_by_page = {
                    p_idx: {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in snap._load_base_page(p_idx)}
                    for p_idx in needed_pages
                }
                snap._prefetch_view_pages(v_entry, needed_pages, base_rows_by_page)

        dyn_tok_layer_id = -1
        dyn_tok_flid = -1
        if dyn_tokens_cfg is not None:
            c_meta = schema_by_name.get(dyn_tokens_cfg["col"])
            if c_meta is not None:
                res_entry = snap._resolution_by_logical_id().get(int(c_meta["logical_column_id"]))
                if res_entry is not None:
                    dyn_tok_layer_id = int(res_entry["layer_id"])
                    dyn_tok_flid = int(res_entry["file_local_column_id"])

        has_dv = snap._has_active_deletions()
        for p_idx in needed_pages:
            page_entries = snap._load_base_page(p_idx)
            v_chunks: dict[str, dict[str, Any]] | None = None
            del_map: dict[str, set[int]] | None = None
            if v_entry is not None:
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries}
                v_chunks = snap._load_view_page(v_entry, p_idx, base_rows)
            elif has_dv:
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in page_entries}
                del_map = snap._load_deletion_page(p_idx, base_rows)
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
                elif del_map:
                    dset = del_map.get(ent["chunk_uuid_hex"])
                    if dset:
                        surviving = [r for r in range(nrows) if r not in dset]
                        if not surviving:
                            continue
                cu = ent["chunk_uuid_hex"]
                local_path = os.path.join(local_root, "chunks", cu[:2], f"{cu}.ld2") if is_local else None
                if dyn_tokens_cfg is not None:
                    bs_tok = dyn_tokens_cfg["block_size"]
                    if dyn_tokens_cfg["fixed_elems"] > 0:
                        total_toks = (len(surviving) if surviving is not None else nrows) * dyn_tokens_cfg[
                            "fixed_elems"
                        ]
                    else:
                        fast_count: int | None = None
                        if dyn_tok_layer_id == 0 and surviving is None:
                            # O(1) fast path: read DirSpanEntry.total_elements from LDPG without opening the chunk.
                            for sp in ent.get("spans", []):
                                if int(sp.get("kind", -1)) == 0 and int(sp.get("id", -1)) == dyn_tok_flid:
                                    te = int(sp.get("total_elements", 0))
                                    if te > 0:
                                        fast_count = te
                                    break
                        if fast_count is None and is_local and local_path is not None and dyn_tok_layer_id == 0:
                            try:
                                rdr = rs.ChunkReaderV2.open_file(
                                    local_path,
                                    self._repo._dek_map,
                                    self._repo._require_encryption,
                                )
                                fa_hex = ent.get("footer_auth_or_blake3_hex") or ""
                                if fa_hex:
                                    rdr.verify_manifest_identity(cu, fa_hex)
                                phys = rdr.column_id_to_name().get(dyn_tok_flid, dyn_tokens_cfg["col"])
                                if surviving is None:
                                    fast_count = rdr.column_total_elements(phys)
                                else:
                                    fast_count = rdr.column_rows_elements(phys, surviving)
                            except Exception:
                                fast_count = None
                        if fast_count is not None:
                            total_toks = int(fast_count)
                        else:
                            cvals = snap._read_chunk_columns(
                                p_idx,
                                slot_idx,
                                ent,
                                [dyn_tokens_cfg["col"]],
                                local_row_indices=surviving,
                                sidecar_page_cache=self._sidecar_page_cache,
                            )[dyn_tokens_cfg["col"]]
                            if isinstance(cvals, np.ndarray):
                                total_toks = int(cvals.size)
                            else:
                                total_toks = sum(int(np.asarray(x).size) for x in cvals if x is not None)
                    st_tok = int(dyn_tokens_cfg.get("stride", bs_tok))
                    n_blocks = 0 if total_toks < bs_tok else 1 + (total_toks - bs_tok) // st_tok
                    if n_blocks <= 0:
                        continue
                    raw_entries.append((p_idx, slot_idx, ent, surviving, local_path))
                    raw_eff_lens.append(n_blocks)
                else:
                    raw_entries.append((p_idx, slot_idx, ent, surviving, local_path))
                    raw_eff_lens.append(len(surviving) if surviving is not None else nrows)

        # Apply explicit chunk_row_selection (train_test_split / subset_dataset) or subsample < 1.0
        selection = getattr(self, "_chunk_row_selection", None)
        subsample = float(getattr(self, "_subsample", 1.0))
        if selection is None and 0.0 < subsample < 1.0 and raw_entries:
            total_avail = sum(raw_eff_lens)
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
                c_len = raw_eff_lens[idx]
                if c_len <= rem:
                    sel.append((idx, None))
                    rem -= c_len
                else:
                    sel.append((idx, list(range(rem))))
                    rem = 0
            selection = sel

        entries: list[tuple[int, int, dict[str, Any], list[int] | None, str | None]] = []
        entry_view_rows: list[list[int] | None] = []
        entry_eff_lens: list[int] = []
        # Track canonical (raw_entry_idx, raw_local_rows_into_raw_entry_surviving) for every entry
        # so nested train_test_split / subset_dataset on subsampled/split datasets never mis-indexes!
        canonical_sources: list[tuple[int, list[int] | None]] = []
        cursor = 0
        if selection is not None:
            for base_idx, sub_rows in selection:
                p_idx, slot_idx, ent, surviving, local_path = raw_entries[base_idx]
                if dyn_tokens_cfg is not None:
                    eff_surv = list(sub_rows) if sub_rows is not None else None
                    eff_rows = len(eff_surv) if eff_surv is not None else raw_eff_lens[base_idx]
                    view_rows = surviving
                elif sub_rows is None:
                    eff_surv = surviving
                    eff_rows = raw_eff_lens[base_idx]
                    view_rows = surviving
                else:
                    eff_surv = [surviving[r] for r in sub_rows] if surviving is not None else list(sub_rows)
                    eff_rows = len(eff_surv)
                    view_rows = eff_surv
                if eff_rows <= 0:
                    continue
                begins.append(cursor)
                intervals.append([cursor, cursor, cursor + eff_rows, cursor + eff_rows])
                entries.append((p_idx, slot_idx, ent, eff_surv, local_path))
                entry_view_rows.append(view_rows)
                entry_eff_lens.append(eff_rows)
                canonical_sources.append((base_idx, list(sub_rows) if sub_rows is not None else None))
                cursor += eff_rows
        else:
            for raw_idx, (p_idx, slot_idx, ent, surviving, local_path) in enumerate(raw_entries):
                eff_rows = raw_eff_lens[raw_idx]
                if eff_rows <= 0:
                    continue
                begins.append(cursor)
                intervals.append([cursor, cursor, cursor + eff_rows, cursor + eff_rows])
                entries.append((p_idx, slot_idx, ent, None if dyn_tokens_cfg is not None else surviving, local_path))
                entry_view_rows.append(surviving)
                entry_eff_lens.append(eff_rows)
                canonical_sources.append((raw_idx, None))
                cursor += eff_rows

        meta = {
            "snap": snap,
            "col_names": list(col_names),
            "schema_by_name": schema_by_name,
            "is_local": is_local,
            "has_sidecars": has_sidecars,
            "is_encrypted": is_encrypted,
            "pytree_spec_json": pytree_spec_json,
            "has_pytree": has_pytree,
            "dynamic_tokens": dyn_tokens_cfg,
            "tok_torch_dtype": tok_torch_dtype,
            "intervals": intervals,
            "begins": begins,
            "entries": entries,
            "entry_view_rows": entry_view_rows,
            "entry_eff_lens": entry_eff_lens,
            "canonical_sources": canonical_sources,
            "total_rows": cursor,
        }
        self._chunk_index_cache = (self._snapshot_id, self._view, meta)
        self._owns_snapshot = True
        return meta

    def get_chunk_intervals(self) -> list[list[int]]:
        """Return ``[[begin, begin, end, end], ...]`` intervals compatible with ``LogicalLanePlan``."""
        return [list(iv) for iv in self._ensure_chunk_index()["intervals"]]

    def _get_open_reader_for_chunk(
        self,
        chunk_index: int,
        local_path: str,
        *,
        expected_uuid_hex: str | None = None,
        expected_footer_auth_hex: str | None = None,
    ) -> Any:
        with self._lru_lock():
            lru = self._row_reader_lru
            reader = lru.get(chunk_index)
            if reader is not None:
                lru.move_to_end(chunk_index)
                return reader
        reader = rs.ChunkReaderV2.open_file(local_path, self._repo._dek_map, self._repo._require_encryption)
        if expected_uuid_hex and expected_footer_auth_hex:
            reader.verify_manifest_identity(expected_uuid_hex, expected_footer_auth_hex)
        with self._lru_lock():
            lru = self._row_reader_lru
            existing = lru.get(chunk_index)
            if existing is not None:
                lru.move_to_end(chunk_index)
                return existing
            lru[chunk_index] = reader
            if len(lru) > 64:
                lru.popitem(last=False)
        return reader

    def _get_decoded_cols_for_chunk(self, chunk_index: int, meta: dict[str, Any]) -> dict[str, Any]:
        with self._lru_lock():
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
        with self._lru_lock():
            lru = self._row_decoded_lru
            lru[chunk_index] = cols
            if len(lru) > 4:
                lru.popitem(last=False)
        return cols

    def _get_flat_tokens_for_chunk(self, chunk_index: int, meta: dict[str, Any]) -> np.ndarray:
        lock = self._lru_lock()
        with lock:
            lru = self._flat_tokens_lru
            flat = lru.get(chunk_index)
            if flat is not None:
                lru.move_to_end(chunk_index)
                return flat
        dyn = meta["dynamic_tokens"]
        assert dyn is not None
        p_idx, slot_idx, ent, _, _ = meta["entries"][chunk_index]
        view_rows = meta["entry_view_rows"][chunk_index]
        cvals = meta["snap"]._read_chunk_columns(
            p_idx,
            slot_idx,
            ent,
            [dyn["col"]],
            local_row_indices=view_rows,
            sidecar_page_cache=self._sidecar_page_cache,
        )[dyn["col"]]
        if isinstance(cvals, np.ndarray):
            flat = np.ascontiguousarray(cvals.reshape(-1))
        else:
            parts = [np.asarray(x).reshape(-1) for x in cvals if x is not None]
            flat = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        with lock:
            lru = self._flat_tokens_lru
            lru[chunk_index] = flat
            lru.move_to_end(chunk_index)
            if len(lru) > 4:
                lru.popitem(last=False)
        return flat

    def _get_pytree_decoder(self, meta: dict[str, Any], serializers: dict[str, Any] | None = None) -> PyTreeRowDecoder:
        key = id(serializers) if serializers is not None else 0
        dec = self._pytree_decoders.get(key)
        if dec is None:
            col_uuid_by_name = {
                cname: _uuid_list_to_hex(cmeta["column_uuid"])
                for cname, cmeta in meta.get("schema_by_name", {}).items()
                if cmeta.get("column_uuid")
            }
            dec = PyTreeRowDecoder(
                meta.get("pytree_spec_json"),
                serializers=serializers,
                allow_pickle=bool(getattr(self, "_allow_pickle", False)),
                col_uuid_by_name=col_uuid_by_name,
            )
            self._pytree_decoders[key] = dec
        return dec

    @staticmethod
    def _wrap_token_block(arr: Any, torch_dtype: str | None) -> Any:
        torch_mod = sys.modules.get("torch")
        is_torch_tensor = torch_mod is not None and isinstance(arr, torch_mod.Tensor)
        if not isinstance(arr, np.ndarray) and (is_torch_tensor or hasattr(arr, "__dlpack__")):
            if torch_dtype is None:
                return arr if is_torch_tensor else np.from_dlpack(arr)
            import torch

            t = arr if is_torch_tensor else torch.from_dlpack(arr)
            target = getattr(torch, torch_dtype, None)
            if isinstance(target, torch.dtype) and t.dtype != target:
                if target == torch.bfloat16 and t.element_size() == 2 and not t.is_floating_point():
                    return t.view(torch.bfloat16)
                return t.to(target)
            return t
        if torch_dtype is None:
            return arr
        import torch

        writable = arr if arr.flags.writeable else arr.copy()
        if torch_dtype == "bfloat16":
            if writable.dtype == np.float32:
                return torch.from_numpy(writable).to(torch.bfloat16)
            if writable.dtype.itemsize == 2:
                # PyTorch < 2.3 does not support torch.from_numpy on uint16; reinterpret via int16 then view(bfloat16).
                return torch.from_numpy(writable.view(np.int16)).view(torch.bfloat16)
            return torch.from_numpy(writable).to(torch.bfloat16)
        return torch.from_numpy(writable)

    def read_chunk_columns_dlpack(
        self,
        chunk_index: int,
        columns: Sequence[str] | None = None,
        *,
        row_indices: Sequence[int] | None = None,
        readonly: bool | None = None,
    ) -> dict[str, Any]:
        """Read non-nullable fixed-width columns from a local chunk as zero-copy ``Ldv2DlpackView`` objects.

        Pass each returned view directly to ``torch.from_dlpack(...)`` or ``np.from_dlpack(...)``
        for zero-copy tensor ingestion (including native ``bfloat16`` and ``float8_*`` dtypes)
        without eagerly importing ``torch``.
        """
        meta = self._ensure_chunk_index()
        entries = meta["entries"]
        if chunk_index < 0 or chunk_index >= len(entries):
            raise IndexError(f"chunk_index {chunk_index} out of range (0..{len(entries)})")
        _, _, ent, surviving, local_path = entries[chunk_index]
        if local_path is None:
            raise ValueError(f"Chunk {chunk_index} is not locally available for direct DLPack read")
        if meta["has_sidecars"]:
            raise ValueError("read_chunk_columns_dlpack does not support chunks with sidecar column overlays")
        if meta.get("dynamic_tokens") is not None:
            if surviving is not None:
                raise ValueError("read_chunk_columns_dlpack does not support dynamic_tokens block re-chunking mode")
            entry_view_rows = meta.get("entry_view_rows")
            if entry_view_rows is not None and chunk_index < len(entry_view_rows):
                surviving = entry_view_rows[chunk_index]

        req_cols = list(columns) if columns is not None else list(meta["col_names"])
        schema_by_name = meta["schema_by_name"]
        for cn in req_cols:
            lc = schema_by_name.get(cn)
            if lc is None:
                raise KeyError(f"Unknown column {cn!r} in snapshot schema")
            expected_ltype = int(lc["logical_type_id"])
            if expected_ltype == TYPE_FIXED_TENSOR:
                expected_edtype = int(lc.get("elem_dtype_id", 0))
                if expected_edtype not in DLPACK_SUPPORTED_TYPE_IDS:
                    raise ValueError(
                        f"Tensor column {cn!r} has unsupported elem_dtype_id {expected_edtype} for zero-copy DLPack"
                    )
            elif expected_ltype not in DLPACK_SUPPORTED_TYPE_IDS:
                raise ValueError(f"Column {cn!r} has unsupported logical_type_id {expected_ltype} for zero-copy DLPack")

        row_limit = len(surviving) if surviving is not None else int(ent["num_rows"])
        effective_rows: Any
        if row_indices is not None:
            resolved_rows: list[int] = []
            for raw_idx in row_indices:
                idx = int(raw_idx)
                if idx < 0 or idx >= row_limit:
                    raise IndexError(f"row_index {idx} out of range for chunk {chunk_index} (0..{row_limit})")
                resolved_rows.append(int(surviving[idx]) if surviving is not None else idx)
            effective_rows = resolved_rows
        else:
            effective_rows = surviving

        if not req_cols:
            return {}

        res_map = meta["snap"]._resolution_by_logical_id()
        reader = self._get_open_reader_for_chunk(
            chunk_index,
            local_path,
            expected_uuid_hex=ent.get("chunk_uuid_hex") or None,
            expected_footer_auth_hex=ent.get("footer_auth_or_blake3_hex") or None,
        )
        id_to_name = reader.column_id_to_name()
        phys_names: list[str] = []
        for cn in req_cols:
            lc = schema_by_name[cn]
            flid = int(res_map[int(lc["logical_column_id"])]["file_local_column_id"])
            phys_names.append(id_to_name.get(flid, cn))

        if effective_rows is None and hasattr(reader, "read_columns_dlpack"):
            expected_ltypes = [int(schema_by_name[cn]["logical_type_id"]) for cn in req_cols]
            views = reader.read_columns_dlpack(phys_names, readonly=readonly, expected_ltypes=expected_ltypes)
            out: dict[str, Any] = {}
            for cn, view in zip(req_cols, views):
                lc = schema_by_name[cn]
                expected_ltype = int(lc["logical_type_id"])
                if expected_ltype == TYPE_FIXED_TENSOR and int(view.dtype_id) != int(lc.get("elem_dtype_id", 0)):
                    raise ValueError(
                        f"Tensor column {cn!r} requires elem_dtype conversion "
                        f"({view.dtype_id} -> {lc.get('elem_dtype_id', 0)}) and cannot be zero-copy DLPack"
                    )
                out[cn] = view
            return out

        raw_cols = (
            reader.read_columns(phys_names, fast_py=False)
            if effective_rows is None
            else reader.take_columns_rows(phys_names, effective_rows, fast_py=False)
        )
        out = {}
        for cn, raw_col in zip(req_cols, raw_cols):
            lc = schema_by_name[cn]
            expected_ltype = int(lc["logical_type_id"])
            actual_ltype = int(raw_col["logical_type_id"])
            if actual_ltype != expected_ltype:
                raise ValueError(
                    f"Column {cn!r} requires dtype conversion ({actual_ltype} -> {expected_ltype}) "
                    "and cannot be exposed zero-copy via DLPack"
                )
            if expected_ltype == TYPE_FIXED_TENSOR and int(raw_col["elem_dtype_id"]) != int(lc.get("elem_dtype_id", 0)):
                raise ValueError(
                    f"Tensor column {cn!r} requires elem_dtype conversion "
                    f"({raw_col['elem_dtype_id']} -> {lc.get('elem_dtype_id', 0)}) and cannot be zero-copy DLPack"
                )
            out[cn] = decode_dlpack_view(raw_col, readonly=readonly)
        return out

    def read_chunk_row(
        self,
        chunk_index: int,
        item_index: int,
        *,
        is_global: bool | None = None,
        serializers: dict[str, Any] | None = None,
        item_loader: Any = None,
    ) -> Any:
        """O(1) chunk-addressed sample read for ``Pipeline``, ``CombinedStreamingDataset``, and random indexing."""
        if serializers is None:
            serializers = getattr(self, "_serializers", None)
        meta = self._ensure_chunk_index()
        entries = meta["entries"]
        if chunk_index < 0 or chunk_index >= len(entries):
            raise IndexError(f"chunk_index {chunk_index} out of range (0..{len(entries)})")
        begin = meta["begins"][chunk_index]
        _, _, ent, surviving, local_path = entries[chunk_index]
        if is_global is True:
            rel = item_index - begin
        elif is_global is False:
            rel = item_index
        else:
            rel = item_index - begin if item_index >= begin else item_index
        eff_len = int(meta["entry_eff_lens"][chunk_index])
        if rel < 0 or rel >= eff_len:
            raise IndexError(
                f"item_index {item_index} (rel={rel}) out of range for chunk {chunk_index} (len={eff_len})"
            )

        # Dynamic TokensLoader(block_size=B, stride=S) slicing over variable-length or non-matching fixed chunks
        dyn = meta.get("dynamic_tokens")
        if dyn is not None:
            block_idx = surviving[rel] if surviving is not None else rel
            bs_tok = int(dyn["block_size"])
            st_tok = int(dyn.get("stride", bs_tok))
            start = block_idx * st_tok
            flat = self._get_flat_tokens_for_chunk(chunk_index, meta)
            block = flat[start : start + bs_tok].copy()
            return self._wrap_token_block(block, dyn.get("torch_dtype"))

        local_row = surviving[rel] if surviving is not None else rel

        col_names = meta["col_names"]
        schema_by_name = meta["schema_by_name"]
        has_pytree = bool(meta.get("has_pytree"))
        tok_torch_dtype = meta.get("tok_torch_dtype")

        eff_item_loader = item_loader if item_loader is not None else getattr(self, "_item_loader", None)
        # Detect specialized payload shapes matching StreamingDataset fast-path conventions.
        # Guard against nullable columns: raw fixed-byte / image_label
        # fast paths cannot represent NULL values and must fall back to the general decoder!
        is_tokens = (
            len(col_names) == 1
            and eff_item_loader is not None
            and type(eff_item_loader).__name__ == "TokensLoader"
            and col_names[0] in schema_by_name
            and int(schema_by_name[col_names[0]]["logical_type_id"]) == TYPE_FIXED_TENSOR
            and (int(schema_by_name[col_names[0]].get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
        )
        is_image_label = (
            not has_pytree
            and set(col_names) == {"image", "label"}
            and bool(serializers)
            and ("jpeg" in (serializers or {}) or "jpg" in (serializers or {}))
            and "image" in schema_by_name
            and "label" in schema_by_name
            and int(schema_by_name["image"]["logical_type_id"]) == TYPE_BINARY
            and int(schema_by_name["label"]["logical_type_id"]) in (TYPE_I32, TYPE_I64)
            and (int(schema_by_name["image"].get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
            and (int(schema_by_name["label"].get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
        )
        is_vlm = (
            not has_pytree
            and set(col_names) == {"id", "text", "images"}
            and "id" in schema_by_name
            and "text" in schema_by_name
            and "images" in schema_by_name
            and int(schema_by_name["id"]["logical_type_id"]) == TYPE_I64
            and int(schema_by_name["text"]["logical_type_id"]) == TYPE_UTF8
            and int(schema_by_name["images"]["logical_type_id"]) == TYPE_LIST
            and int(schema_by_name["images"].get("elem_dtype_id", 0)) == TYPE_BINARY
            and int(schema_by_name["images"].get("list_depth", 0)) == 1
        )

        # Fast zero-copy single-row mmap read ONLY when local, unencrypted, no sidecars,
        # and the physical chunk schema (name, file_local_column_id, logical_type_id, elem_dtype_id)
        # matches the requested logical schema (no rename, column swap, or cast)!
        if local_path is not None and not meta["has_sidecars"] and not meta["is_encrypted"]:
            reader = self._get_open_reader_for_chunk(
                chunk_index,
                local_path,
                expected_uuid_hex=ent.get("chunk_uuid_hex") or None,
                expected_footer_auth_hex=ent.get("footer_auth_or_blake3_hex") or None,
            )
            res_map = meta["snap"]._resolution_by_logical_id()
            pm_cache = self._phys_matches_cache

            def _phys_matches(names: Sequence[str]) -> bool:
                key = (chunk_index, tuple(names))
                cached = pm_cache.get(key)
                if cached is not None:
                    return cached
                schema_json_fn = getattr(reader, "schema_json", None)
                if not callable(schema_json_fn):
                    pm_cache[key] = False
                    return False
                phys_cols = {c["name"]: c for c in json.loads(schema_json_fn())}
                ok = True
                for cn in names:
                    lc = schema_by_name.get(cn)
                    pc = phys_cols.get(cn)
                    if lc is None or pc is None:
                        ok = False
                        break
                    lcid = int(lc["logical_column_id"])
                    if int(pc["column_id"]) != int(res_map[lcid]["file_local_column_id"]):
                        ok = False
                        break
                    if int(lc["logical_type_id"]) != int(pc.get("logical_type_id", pc.get("type_id", -1))):
                        ok = False
                        break
                    if int(lc["logical_type_id"]) in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and int(
                        lc.get("elem_dtype_id", 0)
                    ) != int(pc.get("elem_dtype_id", 0)):
                        ok = False
                        break
                pm_cache[key] = ok
                return ok

            if is_tokens:
                c0 = schema_by_name[col_names[0]]
                np_dt = _LDV2_ELEM_DTYPE_TO_NP.get(int(c0.get("elem_dtype_id", 0)))
                shape = tuple(int(d) for d in (c0.get("shape") or []))
                if np_dt is not None and shape and _phys_matches([col_names[0]]):
                    expected_row_bytes = int(np.dtype(np_dt).itemsize)
                    for d in shape:
                        expected_row_bytes *= d
                    ba = reader.take_fixed_bytes_batch(col_names[0], [local_row])
                    if ba is not None and len(ba) == expected_row_bytes:
                        return self._wrap_token_block(
                            np.frombuffer(ba, dtype=np_dt).reshape(shape).copy(), tok_torch_dtype
                        )
            elif is_image_label:
                if _phys_matches(["image", "label"]):
                    assert serializers is not None
                    dec = serializers.get("jpeg") or serializers.get("jpg")
                    assert dec is not None
                    is_passthrough = _is_passthrough_bytes_decoder(dec)
                    wants_bytes = not (
                        type(dec).__name__ == "FusedJPEGDecoder" or getattr(dec, "accepts_memoryview", False)
                    )
                    if hasattr(reader, "take_bytes_views_and_i64"):
                        pair = reader.take_bytes_views_and_i64(
                            "image", "label", [local_row], is_passthrough or wants_bytes, None
                        )
                        if pair is not None:
                            views, labels = pair
                            return (views[0] if is_passthrough else dec.deserialize(views[0]), labels[0])
                    else:
                        pair = reader.take_bytes_slices_and_i32("image", "label", [local_row])
                        if pair is not None:
                            slices, labels = pair
                            raw_in: Any = (
                                slices[0].tobytes() if (is_passthrough or wants_bytes) else memoryview(slices[0])
                            )
                            val = raw_in if is_passthrough else dec.deserialize(raw_in)
                            return (val, int(labels[0]))
            elif is_vlm and _phys_matches(["id", "text", "images"]):
                batch = reader.take_vlm_batch_fast("id", "text", "images", [local_row])
                if batch is not None:
                    return batch[0]

        # General path (supports Zstd, dict, AES-256-GCM encryption, sidecars, remote stores, arbitrary schemas)
        cols = self._get_decoded_cols_for_chunk(chunk_index, meta)
        if is_tokens:
            return self._wrap_token_block(np.asarray(cols[col_names[0]][local_row]), tok_torch_dtype)
        if is_image_label:
            assert serializers is not None
            dec = serializers.get("jpeg") or serializers.get("jpg")
            assert dec is not None
            raw_val = cols["image"][local_row]
            wants_bytes = not (type(dec).__name__ == "FusedJPEGDecoder" or getattr(dec, "accepts_memoryview", False))
            if _is_passthrough_bytes_decoder(dec):
                val = bytes(raw_val)
            else:
                val = dec.deserialize(bytes(raw_val) if wants_bytes else memoryview(raw_val))
            return (val, int(cols["label"][local_row]))
        row_d = {c: _unwrap_scalar(cols[c][local_row]) for c in col_names}
        if has_pytree:
            return self._get_pytree_decoder(meta, serializers).decode_row(row_d, projected_columns=self._columns)
        return row_d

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
        return self.read_chunk_row(chunk_index, index, is_global=True, serializers=serializers, item_loader=item_loader)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[i] for i in range(start, stop, step)]
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"Index must be int or slice, got {type(index).__name__}")
        return self._apply_user_transform(self.read_global_index(int(index)))

    def __len__(self) -> int:
        il = getattr(self, "_item_loader", None)
        if (
            getattr(self, "_chunk_row_selection", None) is not None
            or float(getattr(self, "_subsample", 1.0)) < 1.0
            or (il is not None and type(il).__name__ == "TokensLoader")
        ):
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
        num_workers: int = 1,
    ) -> Ldv2SharedPlan:
        """Load the immutable LDSM chunk directory ONCE for zero-TTFB multi-worker streaming."""
        if serializers is None:
            serializers = getattr(self, "_serializers", None)
        if transform is None:
            transform = getattr(self, "_transform", None)
        eff_item_loader = item_loader if item_loader is not None else getattr(self, "_item_loader", None)
        if item_loader is not None and self._item_loader is None:
            self._item_loader = item_loader
            self._chunk_index_cache = None
        snap = self._repo.snapshot(self._snapshot_id)
        col_names = self._columns if self._columns is not None else snap.columns
        store = self._repo._get_store()
        is_local = store.is_local()

        has_sidecars = bool(snap._root.get("sidecar_layers"))

        schema_by_name: dict[str, dict[str, Any]] = {}
        for c in snap._root.get("schema", {}).get("columns", []):
            if not (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED):
                schema_by_name[c["name"]] = c

        meta = self._ensure_chunk_index()
        has_pytree = bool(meta.get("has_pytree"))
        pytree_spec_json = str(meta.get("pytree_spec_json") or "{}")
        dyn_tokens = meta.get("dynamic_tokens")
        tok_torch_dtype = meta.get("tok_torch_dtype")

        chunks: list[tuple[str, str | None, int]] = []
        chunk_identities: list[tuple[str, str]] = []
        chunk_row_maps_list: list[list[int] | None] = []
        meta_indices: list[int] = []
        any_row_map = False
        for m_idx, (_, _, ent, surviving, local_path) in enumerate(meta["entries"]):
            cu = ent["chunk_uuid_hex"]
            rel = f"chunks/{cu[:2]}/{cu}.ld2"
            eff_rows = int(meta["entry_eff_lens"][m_idx])
            if eff_rows <= 0:
                continue
            chunks.append((rel, local_path, eff_rows))
            chunk_identities.append((cu, ent.get("footer_auth_or_blake3_hex") or ""))
            chunk_row_maps_list.append(surviving)
            meta_indices.append(m_idx)
            if surviving is not None:
                any_row_map = True

        # Detect whether any requested column was renamed, swapped, or widened via cast_columns relative to
        # the physical chunk schema across ALL distinct schema_fingerprints (if so, route through
        # the delegate decoder which resolves file_local_column_id and applies logical widening safely).
        has_schema_evolution = False
        if is_local and not has_sidecars and chunks:
            res_map = snap._resolution_by_logical_id()
            probed_fps: set[int] = set()
            for m_idx in meta_indices:
                _, _, ent, _, lp = meta["entries"][m_idx]
                if lp is None:
                    continue
                fp = int(ent.get("schema_fingerprint", 0))
                if fp in probed_fps:
                    continue
                probed_fps.add(fp)
                try:
                    probe_reader = rs.ChunkReaderV2.open_file(lp, self._repo._dek_map, self._repo._require_encryption)
                    fa_hex = ent.get("footer_auth_or_blake3_hex") or ""
                    if fa_hex:
                        probe_reader.verify_manifest_identity(ent["chunk_uuid_hex"], fa_hex)
                    phys_names = set(probe_reader.column_names())
                    if any(cn not in phys_names for cn in col_names):
                        has_schema_evolution = True
                        break
                    schema_json_fn = getattr(probe_reader, "schema_json", None)
                    if callable(schema_json_fn):
                        phys_cols = {c["name"]: c for c in json.loads(schema_json_fn())}
                        for cn in col_names:
                            lc = schema_by_name.get(cn)
                            pc = phys_cols.get(cn)
                            if lc is not None and pc is not None:
                                lcid = int(lc["logical_column_id"])
                                if int(pc["column_id"]) != int(res_map[lcid]["file_local_column_id"]):
                                    has_schema_evolution = True
                                    break
                                if int(lc["logical_type_id"]) != int(pc.get("logical_type_id", pc.get("type_id", -1))):
                                    has_schema_evolution = True
                                    break
                                if int(lc["logical_type_id"]) in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and int(
                                    lc.get("elem_dtype_id", 0)
                                ) != int(pc.get("elem_dtype_id", 0)):
                                    has_schema_evolution = True
                                    break
                        if has_schema_evolution:
                            break
                except Exception:
                    has_schema_evolution = True
                    break

        # Auto-detect zero-copy fast-path mode for local & remote/cached base chunks
        # (encrypted/compressed shards fall back per shard).
        col_uuid_by_name = {
            cname: _uuid_list_to_hex(cmeta["column_uuid"])
            for cname, cmeta in schema_by_name.items()
            if cmeta.get("column_uuid")
        }
        pytree_meta = (
            parse_pytree_spec(pytree_spec_json, allow_pickle=bool(getattr(self, "_allow_pickle", False)))
            if has_pytree
            else None
        )
        resolved_codecs = resolve_column_codecs(pytree_meta, list(col_names), col_uuid_by_name) if pytree_meta else {}
        col_media_formats: dict[str, str] = {
            cn: str(cd["format"])
            for cn, cd in resolved_codecs.items()
            if cd.get("kind") == "media" and cd.get("format")
        }
        has_only_native_codecs = (
            pytree_meta is not None
            and pytree_meta.get("kind") in ("dict", "pytree")
            and all(
                cd.get("kind") == "media"
                or (
                    cd.get("kind") == "torch"
                    and str(cd.get("dtype", ""))
                    not in ("bfloat16", "float8_e4m3fn", "float8_e5m2", "complex64", "complex128")
                )
                for cd in resolved_codecs.values()
            )
        )

        mode = "generic"
        token_col: str | None = None
        token_np_dtype: Any = None
        token_block_size: int = 0
        token_stride: int = 0
        token_shape: tuple[int, ...] = ()
        token_torch_dtype: str | None = tok_torch_dtype
        jpeg_decoder: Any = None
        image_label_cols: tuple[str, str] = ("image", "label")
        str_cols: list[str] = []
        i64_cols: list[str] = []

        if dyn_tokens is not None and chunks:
            mode = "dynamic_tokens"
            token_col = str(dyn_tokens["col"])
            token_block_size = int(dyn_tokens["block_size"])
            token_stride = int(dyn_tokens.get("stride", token_block_size))
            token_shape = (token_block_size,)
            token_torch_dtype = dyn_tokens.get("torch_dtype")
        elif (
            len(col_names) == 1
            and eff_item_loader is not None
            and type(eff_item_loader).__name__ == "TokensLoader"
            and chunks
        ):
            c0 = schema_by_name.get(col_names[0])
            if (
                c0 is not None
                and int(c0["logical_type_id"]) == TYPE_FIXED_TENSOR
                and (int(c0.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
            ):
                np_dt = _LDV2_ELEM_DTYPE_TO_NP.get(int(c0.get("elem_dtype_id", 0)))
                shape = tuple(int(d) for d in (c0.get("shape") or []))
                if np_dt is not None and shape:
                    block = 1
                    for d in shape:
                        block *= d
                    mode = "tokens"
                    token_col = col_names[0]
                    token_np_dtype = np_dt
                    token_block_size = block
                    token_shape = shape
        elif not has_sidecars and not has_schema_evolution and chunks:
            if (
                has_pytree
                and has_only_native_codecs
                and pytree_meta is not None
                and pytree_meta.get("kind") == "pytree"
                and len(col_names) == 2
            ):
                leaf_cols = list(pytree_meta.get("leaf_cols") or [])
                if pytree_meta.get("leaf_col_uuids") and col_uuid_by_name:
                    name_by_uuid = {u: n for n, u in col_uuid_by_name.items()}
                    leaf_cols = [name_by_uuid.get(u, c) for u, c in zip(pytree_meta["leaf_col_uuids"], leaf_cols)]
                ts = pytree_meta.get("_parsed_tree_spec")
                children_specs = getattr(ts, "children_specs", None) if ts is not None else None
                is_flat_2tuple = (
                    ts is not None
                    and getattr(ts, "type", None) is tuple
                    and getattr(ts, "num_leaves", 0) == 2
                    and (
                        children_specs is None
                        or (len(children_specs) == 2 and all(c.is_leaf() for c in children_specs))
                    )
                )
                if len(leaf_cols) == 2 and list(col_names) == leaf_cols and is_flat_2tuple:
                    c_img, c_lbl = leaf_cols[0], leaf_cols[1]
                    mfmt = col_media_formats.get(c_img, "")
                    ci = schema_by_name.get(c_img)
                    cl = schema_by_name.get(c_lbl)
                    lbl_codec = resolved_codecs.get(c_lbl)
                    lbl_dtype_ok = lbl_codec is None or (
                        lbl_codec.get("kind") == "torch" and lbl_codec.get("dtype") == "int64"
                    )
                    dec = _resolve_media_serializer(mfmt, serializers) if mfmt else None
                    if (
                        mfmt in ("jpeg", "jpg", "image:jpg", "image:jpeg")
                        and dec is not None
                        and lbl_dtype_ok
                        and ci is not None
                        and cl is not None
                        and int(ci["logical_type_id"]) == TYPE_BINARY
                        and int(cl["logical_type_id"]) in (TYPE_I32, TYPE_I64)
                        and (int(ci.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
                        and (int(cl.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
                    ):
                        mode = "image_label"
                        image_label_cols = (c_img, c_lbl)
                        jpeg_decoder = dec
            elif not has_pytree:
                if (
                    set(col_names) == {"image", "label"}
                    and serializers
                    and ("jpeg" in serializers or "jpg" in serializers)
                ):
                    ci = schema_by_name.get("image")
                    cl = schema_by_name.get("label")
                    if (
                        ci is not None
                        and cl is not None
                        and int(ci["logical_type_id"]) == TYPE_BINARY
                        and int(cl["logical_type_id"]) in (TYPE_I32, TYPE_I64)
                        and (int(ci.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
                        and (int(cl.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
                    ):
                        mode = "image_label"
                        image_label_cols = ("image", "label")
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
                elif not (len(col_names) == 1 and eff_item_loader is None):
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
        col_shapes: dict[str, tuple[int, ...]] = {}
        col_nullable: dict[str, bool] = {}
        for cname in col_names:
            cd = schema_by_name.get(cname)
            if cd is not None:
                tid = int(cd["logical_type_id"])
                ed = int(cd["elem_dtype_id"]) if tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) else None
                col_types[cname] = (tid, ed)
                col_nullable[cname] = bool(int(cd.get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE)
                raw_shape = cd.get("shape")
                if tid == TYPE_FIXED_TENSOR and raw_shape:
                    col_shapes[cname] = tuple(int(d) for d in raw_shape)
                else:
                    col_shapes[cname] = ()

        env_pool = os.environ.get("LITDATA_LDV2_READER_POOL_SIZE", "").strip()
        if env_pool.isdigit() and int(env_pool) >= 1:
            pool_size = int(env_pool)
        else:
            pool_size = min(256, max(128, int(num_workers) * 2))

        return Ldv2SharedPlan(
            snapshot_id=self._snapshot_id,
            chunks=chunks,
            col_names=list(col_names),
            col_types=col_types,
            col_shapes=col_shapes,
            col_nullable=col_nullable,
            mode=mode,
            shuffle=self._shuffle,
            seed=self._seed,
            dek_map=dict(self._repo._dek_map) if self._repo._dek_map else None,
            require_encryption=self._repo._require_encryption,
            token_col=token_col,
            token_np_dtype=token_np_dtype,
            token_block_size=token_block_size,
            token_stride=token_stride,
            token_shape=token_shape,
            token_torch_dtype=token_torch_dtype,
            jpeg_decoder=jpeg_decoder,
            image_label_cols=image_label_cols,
            col_media_formats=col_media_formats,
            has_only_native_dict_codecs=bool(
                has_only_native_codecs and pytree_meta is not None and pytree_meta.get("kind") == "dict"
            ),
            str_cols=str_cols,
            i64_cols=i64_cols,
            transform=transform,
            item_loader=eff_item_loader,
            chunk_row_maps=chunk_row_maps_list if any_row_map else None,
            meta_indices=meta_indices,
            use_delegate_cols=bool(has_sidecars or has_schema_evolution or not is_local or mode == "dynamic_tokens"),
            pytree_spec_json=pytree_spec_json if has_pytree else "{}",
            col_uuid_by_name=col_uuid_by_name,
            serializers=serializers,
            allow_pickle=bool(getattr(self, "_allow_pickle", False)),
            projected_columns=list(self._columns) if self._columns is not None else None,
            reader_pool=_SharedReaderPool(max_entries=pool_size),
            chunk_identities=chunk_identities,
        )

    def _apply_user_transform(self, item: Any) -> Any:
        t = getattr(self, "_transform", None)
        if t is None:
            return item
        if isinstance(t, list):
            for fn in t:
                item = fn(item)
            return item
        return t(item)

    def __iter__(self) -> Iterator[Any]:
        meta = self._ensure_chunk_index()
        snap = meta["snap"]
        col_names = meta["col_names"]
        entries = meta["entries"]
        has_pytree = bool(meta.get("has_pytree"))
        dyn_tokens = meta.get("dynamic_tokens")
        eff_serializers = getattr(self, "_serializers", None)
        pytree_dec = self._get_pytree_decoder(meta, eff_serializers) if has_pytree else None

        # Multi-rank + multi-worker PyTorch DataLoader sharding (balanced across DDP ranks)
        world_size, global_rank = 1, 0
        with contextlib.suppress(Exception):
            from litdata.streaming.dataset import _DistributedEnv

            dist_env = _DistributedEnv.detect()
            world_size = max(1, int(dist_env.world_size))
            global_rank = max(0, int(dist_env.global_rank))

        worker_id, num_workers = 0, 1
        try:
            import torch.utils.data

            wi = torch.utils.data.get_worker_info()
            if wi is not None:
                worker_id, num_workers = wi.id, wi.num_workers
        except ImportError:
            pass

        non_pytree_img_dec: Any = None
        if pytree_dec is None and eff_serializers and set(col_names) == {"image", "label"}:
            non_pytree_img_dec = eff_serializers.get("jpeg") or eff_serializers.get("jpg")

        schema_by_name = meta.get("schema_by_name", {})
        eff_item_loader = getattr(self, "_item_loader", None)
        tok_torch_dtype = meta.get("tok_torch_dtype")
        is_fixed_tokens = (
            dyn_tokens is None
            and len(col_names) == 1
            and eff_item_loader is not None
            and type(eff_item_loader).__name__ == "TokensLoader"
            and col_names[0] in schema_by_name
            and int(schema_by_name[col_names[0]]["logical_type_id"]) == TYPE_FIXED_TENSOR
            and (int(schema_by_name[col_names[0]].get("flags", 0)) & COL_SCHEMA_FLAG_NULLABLE) == 0
        )

        def _decode_row_item(row_d: dict[str, Any]) -> Any:
            if is_fixed_tokens:
                return self._wrap_token_block(np.asarray(row_d[col_names[0]]), tok_torch_dtype)
            if pytree_dec is not None:
                return pytree_dec.decode_row(row_d, projected_columns=self._columns)
            if non_pytree_img_dec is not None and isinstance(row_d.get("image"), (bytes, bytearray, memoryview)):
                raw_img = row_d["image"]
                if _is_passthrough_bytes_decoder(non_pytree_img_dec):
                    img_v: Any = bytes(raw_img)
                else:
                    wants_b = not (
                        type(non_pytree_img_dec).__name__ == "FusedJPEGDecoder"
                        or getattr(non_pytree_img_dec, "accepts_memoryview", False)
                    )
                    img_v = non_pytree_img_dec.deserialize(bytes(raw_img) if wants_b else memoryview(raw_img))
                return (img_v, int(row_d["label"]))
            return row_d

        skip_remaining = self._resume_skip
        self._resume_skip = 0
        if num_workers > 1 and skip_remaining > 0:
            # Distribute total rows already yielded evenly across DataLoader workers instead of
            # letting every worker skip all `skip_remaining` rows.
            base_skip, rem_skip = divmod(skip_remaining, num_workers)
            skip_remaining = base_skip + (1 if worker_id < rem_skip else 0)
        epoch_seed = self._seed + self._epoch * 0x9E37_79B9

        chunk_lengths = list(meta["entry_eff_lens"])
        slices = _ldv2_compute_worker_slices(
            chunk_lengths,
            shuffle=self._shuffle,
            epoch_seed=epoch_seed,
            world_size=world_size,
            global_rank=global_rank,
            num_workers=num_workers,
            worker_id=worker_id,
        )
        worker_total_rows = sum(max(0, e - s) for _, s, e in slices)
        skip_remaining = min(skip_remaining, worker_total_rows)
        self._rows_yielded = skip_remaining
        sidecar_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}

        for s_idx, slice_start, slice_end in slices:
            p_idx, slot_idx, ent, surviving, _ = entries[s_idx]
            n_eff = chunk_lengths[s_idx]
            slice_len = slice_end - slice_start
            if slice_len <= 0:
                continue

            # Skip entire slice immediately if mid-epoch resume already consumed it
            if skip_remaining >= slice_len:
                skip_remaining -= slice_len
                continue

            if self._shuffle and n_eff > 1:
                perm = np.empty(n_eff, dtype=np.int64)
                rs.feistel_permute_range(0, n_eff, n_eff, (epoch_seed + s_idx + 1) & 0xFFFF_FFFF_FFFF_FFFF, out=perm)
                sub_perm = perm[slice_start:slice_end]
                if surviving is not None:
                    order = [int(surviving[int(i)]) for i in sub_perm]
                else:
                    order = [int(i) for i in sub_perm]
            elif surviving is not None:
                order = [int(r) for r in surviving[slice_start:slice_end]]
            else:
                order = list(range(slice_start, slice_end))

            if skip_remaining > 0:
                order = order[skip_remaining:]
                skip_remaining = 0

            if dyn_tokens is not None:
                bs_tok = int(dyn_tokens["block_size"])
                st_tok = int(dyn_tokens.get("stride", bs_tok))
                tok_dt = dyn_tokens.get("torch_dtype")
                flat = self._get_flat_tokens_for_chunk(s_idx, meta)
                for b_idx in order:
                    self._rows_yielded += 1
                    start = b_idx * st_tok
                    block = flat[start : start + bs_tok].copy()
                    yield self._apply_user_transform(self._wrap_token_block(block, tok_dt))
            elif len(order) < int(ent["num_rows"]):
                cols = snap._read_chunk_columns(
                    p_idx, slot_idx, ent, col_names, local_row_indices=order, sidecar_page_cache=sidecar_cache
                )
                for i in range(len(order)):
                    self._rows_yielded += 1
                    row_d = {c: _unwrap_scalar(cols[c][i]) for c in col_names}
                    yield self._apply_user_transform(_decode_row_item(row_d))
            else:
                cols = snap._read_chunk_columns(p_idx, slot_idx, ent, col_names, sidecar_page_cache=sidecar_cache)
                for r in order:
                    self._rows_yielded += 1
                    row_d = {c: _unwrap_scalar(cols[c][r]) for c in col_names}
                    yield self._apply_user_transform(_decode_row_item(row_d))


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


def _default_reader_pool_size() -> int:
    env_pool = os.environ.get("LITDATA_LDV2_READER_POOL_SIZE", "").strip()
    if env_pool.isdigit() and int(env_pool) >= 1:
        return int(env_pool)
    return 128


def _measure_sole_ndarray_refcount() -> int:
    arr = np.empty(1, dtype=np.uint8)
    return sys.getrefcount(arr)


_SOLE_NDARRAY_REFCOUNT: int = _measure_sole_ndarray_refcount()


class _SharedReaderPool:
    """Thread-safe, fork-safe bounded LRU of immutable ``ChunkReaderV2`` handles shared across thread workers."""

    __slots__ = ("_cache", "_lock", "_max_entries", "_pid")

    def __init__(self, max_entries: int | None = None) -> None:
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, bool], Any] = OrderedDict()
        self._max_entries = max(1, int(max_entries)) if max_entries is not None else _default_reader_pool_size()
        self._pid = os.getpid()

    def _reset_if_forked(self) -> None:
        cur_pid = os.getpid()
        if self._pid == cur_pid:
            return
        with _STREAM_LOCK_INIT_GUARD:
            if self._pid != cur_pid:
                # Child process after fork(): discard inherited parent lock & mmap handles without
                # acquiring the potentially-locked parent mutex.
                self._lock = threading.Lock()
                self._cache = OrderedDict()
                self._pid = cur_pid

    def get_or_open(
        self,
        local_path: str,
        dek_map: dict[int, bytes] | None,
        require_encryption: bool,
        *,
        sequential: bool = False,
        expected_uuid_hex: str | None = None,
        expected_footer_auth_hex: str | None = None,
    ) -> Any:
        self._reset_if_forked()
        key = (local_path, sequential)
        with self._lock:
            rdr = self._cache.get(key)
            if rdr is not None:
                self._cache.move_to_end(key)
                return rdr
        rdr = rs.ChunkReaderV2.open_file(local_path, dek_map, require_encryption, sequential=sequential)
        if expected_uuid_hex and expected_footer_auth_hex:
            rdr.verify_manifest_identity(expected_uuid_hex, expected_footer_auth_hex)
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                return existing
            self._cache[key] = rdr
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return rdr

    def clear(self) -> None:
        self._reset_if_forked()
        with self._lock:
            self._cache.clear()

    def __getstate__(self) -> dict[str, Any]:
        return {"_max_entries": self._max_entries}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self._cache = OrderedDict()
        self._max_entries = int(state.get("_max_entries", 16))
        self._pid = os.getpid()


_TORCH_NP_DTYPE_CACHE: dict[str, Any] = {}


def _resolve_torch_dtype_for_np(np_dt: np.dtype[Any]) -> Any:
    """Return the exact ``torch.dtype`` compatible with ``torch.from_numpy`` for ``np_dt``, or ``None``."""
    key = np_dt.str
    if key in _TORCH_NP_DTYPE_CACHE:
        return _TORCH_NP_DTYPE_CACHE[key]
    res: Any = None
    try:
        import torch

        res = torch.from_numpy(np.empty(0, dtype=np_dt)).dtype
    except Exception:
        res = None
    _TORCH_NP_DTYPE_CACHE[key] = res
    return res


def _resolve_media_serializer(fmt: str, serializers: dict[str, Any] | None) -> Any:
    """Resolve an optimization-time media format tag (e.g. ``jpeg``, ``image:jpg``) against caller ``serializers``.

    Defaults JPEG media formats (``jpeg``, ``jpg``, ``image:jpg``, ``image:jpeg``) to our
    native GIL-free ``FusedJPEGDecoder()`` when the caller did not specify an override.
    """
    if not fmt:
        return None
    if serializers:
        if fmt in serializers:
            return serializers[fmt]
        if ":" in fmt:
            prefix, sub_type = fmt.split(":", 1)
            if sub_type in serializers:
                return serializers[sub_type]
            if sub_type in ("jpg", "jpeg"):
                if "jpeg" in serializers:
                    return serializers["jpeg"]
                if "jpg" in serializers:
                    return serializers["jpg"]
            if prefix in serializers:
                return serializers[prefix]
        elif fmt in ("jpg", "jpeg"):
            alt = "jpeg" if fmt == "jpg" else "jpg"
            if alt in serializers:
                return serializers[alt]
            if "image" in serializers:
                return serializers["image"]
    if fmt in ("jpeg", "jpg", "image:jpg", "image:jpeg"):
        from litdata.streaming.decoders import _get_default_jpeg_decoder

        return _get_default_jpeg_decoder()
    return None


def _is_passthrough_bytes_decoder(dec: Any) -> bool:
    """Return ``True`` when ``dec`` is an unmodified ``BytesSerializer`` or marks ``passthrough_bytes=True``."""
    if dec is None:
        return False
    from litdata.streaming.serializers import BytesSerializer

    return type(dec) is BytesSerializer or bool(getattr(dec, "passthrough_bytes", False))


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
    require_encryption: bool = False
    token_col: str | None = None
    token_np_dtype: Any = None
    token_block_size: int = 0
    token_stride: int = 0
    token_shape: tuple[int, ...] = ()
    token_torch_dtype: str | None = None
    jpeg_decoder: Any = None
    image_label_cols: tuple[str, str] = ("image", "label")
    col_media_formats: dict[str, str] = field(default_factory=dict)
    has_only_native_dict_codecs: bool = False
    str_cols: list[str] = field(default_factory=list)
    i64_cols: list[str] = field(default_factory=list)
    transform: Any = None
    item_loader: Any = None
    chunk_row_maps: list[list[int] | None] | None = None
    meta_indices: list[int] | None = None
    use_delegate_cols: bool = False
    pytree_spec_json: str = "{}"
    col_uuid_by_name: dict[str, str] = field(default_factory=dict)
    serializers: dict[str, Any] | None = None
    allow_pickle: bool = False
    projected_columns: list[str] | None = None
    col_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    col_nullable: dict[str, bool] = field(default_factory=dict)
    reader_pool: _SharedReaderPool = field(default_factory=_SharedReaderPool, compare=False, repr=False)
    chunk_identities: list[tuple[str, str]] | None = None


def _ldv2_shard_order(n_chunks: int, shuffle: bool, epoch_seed: int) -> list[int]:
    if shuffle and n_chunks > 1:
        shard_order = np.empty(n_chunks, dtype=np.int64)
        rs.feistel_permute_range(0, n_chunks, n_chunks, epoch_seed & 0xFFFF_FFFF_FFFF_FFFF, out=shard_order)
        return [int(x) for x in shard_order]
    return list(range(n_chunks))


def _ldv2_chunk_rows(nrows: int, s_idx: int, shuffle: bool, epoch_seed: int) -> list[int]:
    if shuffle and nrows > 1:
        order = np.empty(nrows, dtype=np.int64)
        rs.feistel_permute_range(0, nrows, nrows, (epoch_seed + s_idx + 1) & 0xFFFF_FFFF_FFFF_FFFF, out=order)
        return [int(x) for x in order]
    return list(range(nrows))


def _ldv2_compute_worker_slices(
    chunk_lengths: list[int],
    *,
    shuffle: bool,
    epoch_seed: int,
    world_size: int,
    global_rank: int,
    num_workers: int,
    worker_id: int,
    drop_last: bool = False,
) -> list[tuple[int, int, int]]:
    """Assign ``[(chunk_idx, start_in_chunk, end_in_chunk), ...]`` to a worker.

    Single-rank with ``n_chunks >= num_workers`` uses zero-overlap chunk-granularity sharding
    for maximum locality. Multi-rank DDP (``world_size > 1``) or ``n_chunks < total_workers``
    uses balanced row-interval slicing; when ``drop_last=True``, every rank receives identical
    row counts (`total_rows // ws`), and when ``drop_last=False``, any remainder `total_rows % ws`
    is distributed across the first `rem_r` ranks so zero samples are lost.
    """
    n_chunks = len(chunk_lengths)
    if n_chunks == 0:
        return []
    ws = max(1, int(world_size))
    nw = max(1, int(num_workers))
    gr = max(0, int(global_rank))
    wid = max(0, int(worker_id))
    total_workers = ws * nw
    shard_order = _ldv2_shard_order(n_chunks, shuffle, epoch_seed)

    if ws == 1 and n_chunks >= total_workers:
        return [(s_idx, 0, chunk_lengths[s_idx]) for s_idx in shard_order[wid::nw] if chunk_lengths[s_idx] > 0]

    total_rows = sum(chunk_lengths[s_idx] for s_idx in shard_order)
    if total_rows == 0:
        return []
    if ws > 1:
        if drop_last:
            per_rank = total_rows // ws
            rank_start = gr * per_rank
        else:
            base_r, rem_r = divmod(total_rows, ws)
            per_rank = base_r + (1 if gr < rem_r else 0)
            rank_start = gr * base_r + min(gr, rem_r)
    else:
        per_rank = total_rows
        rank_start = 0
    base_w = per_rank // nw
    rem_w = per_rank % nw
    w_offset = wid * base_w + min(wid, rem_w)
    w_count = base_w + (1 if wid < rem_w else 0)
    w_start = rank_start + w_offset
    w_end = w_start + w_count
    if w_count <= 0:
        return []

    out: list[tuple[int, int, int]] = []
    pos = 0
    for s_idx in shard_order:
        nrows = chunk_lengths[s_idx]
        if nrows <= 0:
            continue
        c_end = pos + nrows
        if c_end > w_start and pos < w_end:
            s0 = max(0, w_start - pos)
            s1 = min(nrows, w_end - pos)
            if s1 > s0:
                out.append((s_idx, s0, s1))
        pos = c_end
        if pos >= w_end:
            break
    return out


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
        sample_in_epoch_from_state,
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
    chunk_lengths = [int(c[2]) for c in plan.chunks]
    init_total_workers = init_world * init_nw
    # Build O(num_chunks) per-worker slice tables instead of O(N_samples) row lists.
    w_slices_all: list[list[tuple[int, int, int]]] = []
    w_prefixes: list[list[int]] = []
    seq_lens: list[int] = []
    init_drop_last = bool(state.get("drop_last", False)) if state else bool(drop_last)
    for r in range(init_world):
        for w in range(init_nw):
            w_slices = _ldv2_compute_worker_slices(
                chunk_lengths,
                shuffle=plan.shuffle,
                epoch_seed=epoch_seed,
                world_size=init_world,
                global_rank=r,
                num_workers=init_nw,
                worker_id=w,
                drop_last=init_drop_last,
            )
            w_slices_all.append(w_slices)
            pref = [0]
            acc = 0
            for _, s0, s1 in w_slices:
                acc += s1 - s0
                pref.append(acc)
            w_prefixes.append(pref)
            seq_lens.append(acc)

    total = sum(seq_lens)
    if drop_first >= total:
        return [], drop_first

    stop = total
    if drop_last:
        stride = ws * nw * bs
        remaining_len = total - drop_first
        stop = drop_first + (remaining_len // stride) * stride
    if stop <= drop_first:
        return [], drop_first

    # Phase A: Analytic O(init_total_workers) fast-forward to `drop_first` over complete lockstep cycles.
    # Cycle order matches `lockstep_stream_from_worker_seqs`: rank cycles fastest, then worker.
    cycle_order = [r * init_nw + w for w in range(init_nw) for r in range(init_world)]
    heads = [0] * init_total_workers
    emitted = 0
    while emitted < drop_first:
        active = [gw for gw in cycle_order if heads[gw] < seq_lens[gw]]
        if not active:
            break
        min_rem = min(seq_lens[gw] - heads[gw] for gw in active)
        full_cycles_avail = min_rem // init_bs
        if full_cycles_avail <= 0:
            break
        per_cycle = len(active) * init_bs
        cycles_needed = (drop_first - emitted) // per_cycle
        skip_cycles = min(full_cycles_avail, cycles_needed)
        if skip_cycles <= 0:
            break
        delta = skip_cycles * init_bs
        for gw in active:
            heads[gw] += delta
        emitted += skip_cycles * per_cycle

    # Phase B: Step through lockstep batches in [emitted, stop), recording ONLY ranges landing on `worker_rank`.
    worker_rank = global_rank * nw + worker_id
    my_ranges: list[tuple[int, int, int]] = []  # (src_gw, src_start, src_end)
    cycle_pos = 0
    while emitted < stop:
        src_gw = cycle_order[cycle_pos]
        cycle_pos += 1
        if cycle_pos == init_total_workers:
            cycle_pos = 0
        rem_src = seq_lens[src_gw] - heads[src_gw]
        if rem_src <= 0:
            continue
        take = init_bs if rem_src >= init_bs else rem_src
        src_start = heads[src_gw]
        heads[src_gw] = src_start + take
        run_lo = emitted
        run_hi = emitted + take
        emitted = run_hi
        if run_hi <= drop_first:
            continue
        # Clip run to [drop_first, stop).
        clip_lo = run_lo if run_lo >= drop_first else drop_first
        clip_hi = run_hi if run_hi <= stop else stop
        cur_src = src_start + (clip_lo - run_lo)
        out_pos = clip_lo - drop_first
        out_end = clip_hi - drop_first
        while out_pos < out_end:
            out_batch = out_pos // bs
            dst_gw = (out_batch % ws) * nw + ((out_batch // ws) % nw)
            rem_in_batch = bs - (out_pos % bs)
            step = out_end - out_pos
            if rem_in_batch < step:
                step = rem_in_batch
            if dst_gw == worker_rank:
                if my_ranges and my_ranges[-1][0] == src_gw and my_ranges[-1][2] == cur_src:
                    prev_gw, prev_s, _ = my_ranges[-1]
                    my_ranges[-1] = (prev_gw, prev_s, cur_src + step)
                else:
                    my_ranges.append((src_gw, cur_src, cur_src + step))
            cur_src += step
            out_pos += step

    # Phase C: Materialize ONLY this worker's ranges via sliced `feistel_permute_range`,
    # coalescing adjacent runs belonging to the same chunk (identical to `worker_plan_to_chunks`).
    visits: list[tuple[int, list[int]]] = []
    for src_gw, r_start, r_end in my_ranges:
        pref = w_prefixes[src_gw]
        slices = w_slices_all[src_gw]
        idx = bisect.bisect_right(pref, r_start) - 1
        pos = r_start
        while pos < r_end:
            s_idx, s0, s1 = slices[idx]
            seg_base = pref[idx]
            seg_end = pref[idx + 1]
            sub_end = r_end if r_end < seg_end else seg_end
            local_lo = s0 + (pos - seg_base)
            local_hi = s0 + (sub_end - seg_base)
            nrows = chunk_lengths[s_idx]
            if plan.shuffle and nrows > 1:
                arr = np.empty(local_hi - local_lo, dtype=np.int64)
                rs.feistel_permute_range(
                    local_lo,
                    local_hi - local_lo,
                    nrows,
                    (epoch_seed + s_idx + 1) & 0xFFFF_FFFF_FFFF_FFFF,
                    out=arr,
                )
                rows_list = arr.tolist()
            else:
                rows_list = list(range(local_lo, local_hi))
            if visits and visits[-1][0] == s_idx:
                visits[-1][1].extend(rows_list)
            else:
                visits.append((s_idx, rows_list))
            pos = sub_end
            idx += 1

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
        jpeg_intra_threads: int = 1,
        drop_last: bool = False,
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
        self._jpeg_intra_threads = max(1, int(jpeg_intra_threads))
        self._img_ptrs_buf: np.ndarray | None = None
        self._img_lens_buf: np.ndarray | None = None
        self._chunk_mv: Any = None
        self._token_slab: np.ndarray | None = None
        self._token_slab_cursor: int = 0
        self._token_slab_batches: int = 0
        self._token_slab_key: tuple[int, tuple[int, ...], str] | None = None
        self._token_slab_pool: deque[np.ndarray] = deque(maxlen=4)

        if elastic_visits is None:
            chunk_lengths = [int(c[2]) for c in plan.chunks]
            self._my_shards: list[tuple[int, int, int]] = _ldv2_compute_worker_slices(
                chunk_lengths,
                shuffle=plan.shuffle,
                epoch_seed=self._epoch_seed,
                world_size=self._world_size,
                global_rank=self._global_rank,
                num_workers=self._num_workers,
                worker_id=worker_id,
                drop_last=drop_last,
            )
        else:
            self._my_shards = []

        self._shard_cursor = 0
        self._open_s_idx: int = -1
        self._reader: Any = None
        self._prefetched_reader: Any = None
        self._decoded_cols: dict[str, Any] | None = None
        self._flat_tokens: np.ndarray | None = None
        self._row_order: np.ndarray | None = None
        self._row_pos = 0
        self._row_len = 0
        self._micro_buf: list[Any] = []
        self._micro_pos = 0
        self._prefetcher: Any = None
        self._prefetch_eligible: bool = False
        self._prefetch_lookahead: int = 4
        self._remote_fast_ok_fps: dict[int, bool] = {}
        self._expected_fid_by_name: dict[str, int] | None = None
        if delegate is not None and plan.mode != "dynamic_tokens":
            try:
                store = delegate._repo._get_store()
                if not store.is_local() and hasattr(rs, "Ldv2Prefetcher"):
                    meta = delegate._ensure_chunk_index()
                    active_by_name = meta["snap"]._active_columns_by_name()
                    res_by_id = meta["snap"]._resolution_by_logical_id()
                    total_base_cols = sum(
                        1
                        for c in active_by_name.values()
                        if int(res_by_id.get(int(c["logical_column_id"]), {}).get("layer_id", -1)) == 0
                    )
                    if not meta["has_sidecars"] and (total_base_cols == 0 or len(plan.col_names) >= total_base_cols):
                        from litdata.utilities.resources import default_ldv2_prefetcher_inflight

                        snap = meta["snap"]
                        avg_cb = (
                            int(snap.total_bytes // snap.total_chunks)
                            if snap.total_chunks > 0 and snap.total_bytes > 0
                            else 64 * 1024 * 1024
                        )
                        pf_inflight = default_ldv2_prefetcher_inflight(
                            num_workers=self._num_workers, avg_chunk_bytes=avg_cb
                        )
                        self._prefetcher = rs.Ldv2Prefetcher(
                            store,
                            max_inflight=pf_inflight,
                            dek_map=plan.dek_map,
                            require_encryption=plan.require_encryption,
                        )
                        self._prefetch_eligible = True
                        self._prefetch_lookahead = max(4, pf_inflight)
                        self._expected_fid_by_name = {
                            cn: int(res_by_id[int(active_by_name[cn]["logical_column_id"])]["file_local_column_id"])
                            for cn in plan.col_names
                            if cn in active_by_name and int(active_by_name[cn]["logical_column_id"]) in res_by_id
                        }
            except Exception:
                self._prefetcher = None
                self._prefetch_eligible = False
        self._direct_batch_mode: str = ""
        self._direct_dict_spec: (
            tuple[
                list[tuple[str, np.dtype[Any], tuple[int, ...], int]],
                list[str],
                list[tuple[str, Any, tuple[int, int, int]]],
            ]
            | None
        ) = None
        self._init_direct_batch_mode()
        self._pytree_decoder: PyTreeRowDecoder | None = (
            PyTreeRowDecoder(
                plan.pytree_spec_json,
                serializers=plan.serializers,
                allow_pickle=plan.allow_pickle,
                col_uuid_by_name=plan.col_uuid_by_name,
            )
            if plan.pytree_spec_json and plan.pytree_spec_json != "{}"
            else None
        )
        self._copy_vlm_bytes = False
        if plan.mode == "vlm":
            try:
                from torch.utils.data import get_worker_info

                self._copy_vlm_bytes = get_worker_info() is not None
            except Exception:
                self._copy_vlm_bytes = False

    def _init_direct_batch_mode(self) -> None:
        plan = self._plan
        if plan.transform is not None:
            return
        if plan.mode == "tokens" and plan.token_col is not None:
            if plan.token_torch_dtype == "bfloat16":  # noqa: S105
                if np.dtype(plan.token_np_dtype).itemsize == 2:
                    self._direct_batch_mode = "tokens"
            elif _resolve_torch_dtype_for_np(np.dtype(plan.token_np_dtype)) is not None:
                self._direct_batch_mode = "tokens"
            return
        if plan.mode == "image_label" and plan.jpeg_decoder is not None:
            if (
                hasattr(plan.jpeg_decoder, "decode_batch_ptrs_into")
                and getattr(plan.jpeg_decoder, "out_h", None) is not None
                and getattr(plan.jpeg_decoder, "out_w", None) is not None
            ):
                self._direct_batch_mode = "image_label"
                return
            if _is_passthrough_bytes_decoder(plan.jpeg_decoder):
                self._direct_batch_mode = "image_label_raw"
                return
        is_native_flat_dict = not plan.pytree_spec_json or plan.pytree_spec_json == "{}"
        is_typed_native_dict = plan.has_only_native_dict_codecs
        if (
            plan.mode in ("generic", "text_meta")
            and len(plan.col_names) > 0
            and ((is_native_flat_dict and not plan.serializers) or is_typed_native_dict)
        ):
            from litdata.streaming.serializers import BytesSerializer

            fixed_cols: list[tuple[str, np.dtype[Any], tuple[int, ...], int]] = []
            varlen_cols: list[str] = []
            fused_media_cols: list[tuple[str, Any, tuple[int, int, int]]] = []
            for cname in plan.col_names:
                tid, ed = plan.col_types.get(cname, (-1, None))
                mfmt = plan.col_media_formats.get(cname)
                if mfmt is not None:
                    if tid != TYPE_BINARY:
                        return
                    ser = _resolve_media_serializer(mfmt, plan.serializers)
                    if (
                        ser is not None
                        and hasattr(ser, "decode_batch_ptrs_into")
                        and getattr(ser, "out_h", None) is not None
                        and getattr(ser, "out_w", None) is not None
                        and not plan.col_nullable.get(cname, False)
                        and mfmt
                        in (
                            "jpeg",
                            "jpg",
                            "image:jpg",
                            "image:jpeg",
                        )
                    ):
                        tail = (
                            (int(ser.out_h), int(ser.out_w), 3)
                            if getattr(ser, "layout", "HWC") == "HWC"
                            else (3, int(ser.out_h), int(ser.out_w))
                        )
                        fused_media_cols.append((cname, ser, tail))
                    elif isinstance(ser, BytesSerializer) or bool(getattr(ser, "passthrough_bytes", False)):
                        varlen_cols.append(cname)
                    else:
                        return
                elif tid in (TYPE_BINARY, TYPE_UTF8):
                    varlen_cols.append(cname)
                else:
                    if plan.col_nullable.get(cname, False):
                        # Direct dense tensor buffer cannot represent Python None values!
                        return
                    eff_tid = ed if tid == TYPE_FIXED_TENSOR else tid
                    np_type = _LDV2_ELEM_DTYPE_TO_NP.get(eff_tid) if eff_tid is not None else None
                    if np_type is None:
                        return
                    np_dt = np.dtype(np_type)
                    if _resolve_torch_dtype_for_np(np_dt) is None:
                        return
                    shape = plan.col_shapes.get(cname, ()) if tid == TYPE_FIXED_TENSOR else ()
                    row_elems = 1
                    for dim in shape:
                        row_elems *= int(dim)
                    fixed_cols.append((cname, np_dt, shape, row_elems * int(np_dt.itemsize)))
            self._direct_batch_mode = "dict"
            self._direct_dict_spec = (fixed_cols, varlen_cols, fused_media_cols)

    def close(self) -> None:
        if self._prefetcher is not None:
            with contextlib.suppress(Exception):
                self._prefetcher.cancel_all()
            self._prefetcher = None
        self._reader = None
        self._prefetched_reader = None
        self._chunk_mv = None
        self._open_s_idx = -1
        self._decoded_cols = None
        self._flat_tokens = None
        self._row_order = None
        self._logical_row_order: np.ndarray | None = None
        self._row_pos = 0
        self._row_len = 0
        self._micro_buf.clear()
        self._micro_pos = 0
        self._token_slab = None
        self._token_slab_cursor = 0
        self._token_slab_batches = 0
        self._token_slab_key = None
        self._token_slab_pool.clear()

    def __del__(self) -> None:
        pf = getattr(self, "_prefetcher", None)
        if pf is not None:
            with contextlib.suppress(Exception):
                pf.cancel_all()
            self._prefetcher = None

    def _schedule_prefetch_ahead(self) -> None:
        pf = self._prefetcher
        if pf is None or not self._prefetch_eligible:
            return
        chunks = self._plan.chunks
        lookahead = self._prefetch_lookahead
        if self._elastic_visits is not None:
            end = min(len(self._elastic_visits), self._shard_cursor + lookahead)
            for idx in range(self._shard_cursor, end):
                next_s_idx = self._elastic_visits[idx][0]
                rel, lp, nrows = chunks[next_s_idx]
                if lp is None and nrows > 0:
                    cu = os.path.basename(rel).removesuffix(".ld2") if "/" in rel else rel
                    rel_path = rel if "/" in rel else f"chunks/{cu[:2]}/{cu}.ld2"
                    pf.schedule(next_s_idx, rel_path, f"chunk:{cu}")
        else:
            end = min(len(self._my_shards), self._shard_cursor + lookahead)
            for idx in range(self._shard_cursor, end):
                next_s_idx = self._my_shards[idx][0]
                rel, lp, nrows = chunks[next_s_idx]
                if lp is None and nrows > 0:
                    cu = os.path.basename(rel).removesuffix(".ld2") if "/" in rel else rel
                    rel_path = rel if "/" in rel else f"chunks/{cu[:2]}/{cu}.ld2"
                    pf.schedule(next_s_idx, rel_path, f"chunk:{cu}")

    def _attach_remote_reader(self, s_idx: int) -> None:
        """Attach a zero-copy mmap ChunkReaderV2 from the remote prefetcher or NodeCache."""
        pf = self._prefetcher
        plan = self._plan
        if pf is None or not self._prefetch_eligible or plan.mode == "dynamic_tokens":
            return
        rel, lp, nrows = plan.chunks[s_idx]
        if lp is not None or nrows <= 0:
            return
        rdr = None
        with contextlib.suppress(Exception):
            rdr = pf.take_reader(s_idx)
        if rdr is None and hasattr(pf, "open_now"):
            cu = os.path.basename(rel).removesuffix(".ld2") if "/" in rel else rel
            rel_path = rel if "/" in rel else f"chunks/{cu[:2]}/{cu}.ld2"
            with contextlib.suppress(Exception):
                rdr = pf.open_now(rel_path, f"chunk:{cu}")
        if rdr is None:
            return
        ident = (
            plan.chunk_identities[s_idx]
            if plan.chunk_identities is not None and 0 <= s_idx < len(plan.chunk_identities)
            else None
        )
        if ident is not None and ident[0] and ident[1]:
            rdr.verify_manifest_identity(ident[0], ident[1])
        fp = int(rdr.schema_fingerprint())
        fast_ok = self._remote_fast_ok_fps.get(fp)
        if fast_ok is None:
            fast_ok = True
            expected_fids = self._expected_fid_by_name
            if expected_fids is None or len(expected_fids) != len(plan.col_names):
                fast_ok = False
            else:
                id_to_name = rdr.column_id_to_name()
                for cn in plan.col_names:
                    if id_to_name.get(expected_fids[cn]) != cn:
                        fast_ok = False
                        break
            if fast_ok:
                by_name = {entry["name"]: entry for entry in json.loads(rdr.schema_json())}
                for cn in plan.col_names:
                    entry = by_name.get(cn)
                    if entry is None:
                        fast_ok = False
                        break
                    tid, ed = plan.col_types[cn]
                    if int(entry["logical_type_id"]) != tid:
                        fast_ok = False
                        break
                    if tid in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and int(entry["elem_dtype_id"]) != (ed or 0):
                        fast_ok = False
                        break
                    exp_shape = plan.col_shapes.get(cn, ())
                    if tid == TYPE_FIXED_TENSOR and tuple(int(d) for d in entry.get("shape", ())) != exp_shape:
                        fast_ok = False
                        break
            self._remote_fast_ok_fps[fp] = fast_ok
        if fast_ok:
            self._reader = rdr
            self._prefetched_reader = None
        else:
            self._reader = None
            self._prefetched_reader = rdr

    def _advance_shard(self) -> bool:
        row_maps = self._plan.chunk_row_maps
        use_del: bool = self._plan.use_delegate_cols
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
                        ident = (
                            self._plan.chunk_identities[s_idx]
                            if self._plan.chunk_identities is not None and s_idx < len(self._plan.chunk_identities)
                            else None
                        )
                        self._reader = self._plan.reader_pool.get_or_open(
                            local_path,
                            self._plan.dek_map,
                            self._plan.require_encryption,
                            sequential=False,
                            expected_uuid_hex=ident[0] if ident else None,
                            expected_footer_auth_hex=ident[1] if ident else None,
                        )
                        self._chunk_mv = None
                        self._open_s_idx = s_idx
                        self._decoded_cols = None
                elif self._open_s_idx != s_idx:
                    self._reader = None
                    self._prefetched_reader = None
                    self._chunk_mv = None
                    self._open_s_idx = s_idx
                    self._decoded_cols = None
                    self._flat_tokens = None
                    self._attach_remote_reader(s_idx)
                rmap = row_maps[s_idx] if row_maps is not None else None
                logical_arr = np.asarray(local_rows, dtype=np.int64)
                self._logical_row_order = logical_arr
                if rmap is not None:
                    self._row_order = np.asarray([rmap[r] for r in local_rows], dtype=np.int64)
                else:
                    self._row_order = logical_arr
                self._row_pos = 0
                self._row_len = len(local_rows)
                self._schedule_prefetch_ahead()
                return True
            self._reader = None
            self._prefetched_reader = None
            self._chunk_mv = None
            self._open_s_idx = -1
            self._decoded_cols = None
            self._flat_tokens = None
            self._logical_row_order = None
            return False

        self._reader = None
        self._prefetched_reader = None
        self._chunk_mv = None
        self._open_s_idx = -1
        self._decoded_cols = None
        self._flat_tokens = None
        self._logical_row_order = None
        while self._shard_cursor < len(self._my_shards):
            s_idx, slice_start, slice_end = self._my_shards[self._shard_cursor]
            self._shard_cursor += 1
            _, local_path, nrows = self._plan.chunks[s_idx]
            slice_len = slice_end - slice_start
            if nrows <= 0 or slice_len <= 0 or (not use_del and local_path is None):
                continue
            if self._skip_pending >= slice_len:
                self._skip_pending -= slice_len
                continue
            if not use_del:
                assert local_path is not None
                ident = (
                    self._plan.chunk_identities[s_idx]
                    if self._plan.chunk_identities is not None and s_idx < len(self._plan.chunk_identities)
                    else None
                )
                self._reader = self._plan.reader_pool.get_or_open(
                    local_path,
                    self._plan.dek_map,
                    self._plan.require_encryption,
                    sequential=not self._plan.shuffle,
                    expected_uuid_hex=ident[0] if ident else None,
                    expected_footer_auth_hex=ident[1] if ident else None,
                )
            else:
                self._attach_remote_reader(s_idx)
            self._open_s_idx = s_idx
            rmap = row_maps[s_idx] if row_maps is not None else None
            if self._plan.shuffle and nrows > 1:
                order = np.empty(slice_len, dtype=np.int64)
                rs.feistel_permute_range(
                    slice_start,
                    slice_len,
                    nrows,
                    (self._epoch_seed + s_idx + 1) & 0xFFFF_FFFF_FFFF_FFFF,
                    out=order,
                )
                self._logical_row_order = order
                if rmap is not None:
                    self._row_order = np.asarray(rmap, dtype=np.int64)[order]
                else:
                    self._row_order = order
            elif rmap is not None:
                self._logical_row_order = (
                    np.arange(slice_start, slice_end, dtype=np.int64)
                    if (slice_start > 0 or slice_end < nrows)
                    else None
                )
                self._row_order = np.asarray(rmap[slice_start:slice_end], dtype=np.int64)
            elif slice_start > 0 or slice_end < nrows:
                arr = np.arange(slice_start, slice_end, dtype=np.int64)
                self._logical_row_order = arr
                self._row_order = arr
            else:
                self._logical_row_order = None
                self._row_order = None
            self._row_pos = self._skip_pending
            self._skip_pending = 0
            self._row_len = slice_len
            self._schedule_prefetch_ahead()
            return True
        return False

    def next_chunked_index(self) -> tuple[int, int]:
        """Advance by one logical item and return ``(chunk_idx, global_idx)`` for subclass ``__getitem__``."""
        if self._row_pos >= self._row_len and not self._advance_shard():
            raise StopIteration
        pos = self._row_pos
        self._row_pos = pos + 1
        logical_rel = int(self._logical_row_order[pos]) if self._logical_row_order is not None else pos
        plan = self._plan
        meta_idx = plan.meta_indices[self._open_s_idx] if plan.meta_indices is not None else self._open_s_idx
        assert self._delegate is not None
        meta = self._delegate._ensure_chunk_index()
        global_idx = int(meta["begins"][meta_idx]) + logical_rel
        return meta_idx, global_idx

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        micro_tail = list(state.get("_micro_buf", ()))[int(state.get("_micro_pos", 0)) :]
        if state.get("_plan") is not None and state["_plan"].mode == "vlm" and micro_tail:
            materialized: list[Any] = []
            for item in micro_tail:
                if isinstance(item, dict) and isinstance(item.get("images"), list):
                    imgs = item["images"]
                    if any(isinstance(x, memoryview) for x in imgs):
                        item = dict(item)
                        item["images"] = [bytes(x) if isinstance(x, memoryview) else x for x in imgs]
                materialized.append(item)
            micro_tail = materialized
        if state.get("_open_s_idx", -1) >= 0 and state.get("_row_pos", 0) < state.get("_row_len", 0):
            cur_pos = max(0, int(state.get("_row_pos", 0)))
            if state.get("_elastic_visits") is not None:
                cur_idx = max(0, int(state.get("_shard_cursor", 1)) - 1)
                s_idx, local_rows = state["_elastic_visits"][cur_idx]
                rem_rows = list(local_rows[cur_pos:])
                new_visits = list(state["_elastic_visits"])
                new_visits[cur_idx] = (s_idx, rem_rows)
                state["_elastic_visits"] = new_visits
                state["_shard_cursor"] = cur_idx
            else:
                state["_shard_cursor"] = max(0, int(state.get("_shard_cursor", 1)) - 1)
                state["_skip_pending"] = cur_pos
        state["_row_pos"] = state.get("_row_len", 0)
        state["_micro_buf"] = micro_tail
        state["_micro_pos"] = 0
        state["_reader"] = None
        state["_prefetched_reader"] = None
        state["_chunk_mv"] = None
        state["_decoded_cols"] = None
        state["_flat_tokens"] = None
        state["_open_s_idx"] = -1
        state["_pytree_decoder"] = None
        state["_prefetcher"] = None
        state["_img_ptrs_buf"] = None
        state["_img_lens_buf"] = None
        state["_token_slab"] = None
        state["_token_slab_cursor"] = 0
        state["_token_slab_batches"] = 0
        state["_token_slab_key"] = None
        state["_token_slab_pool"] = deque(maxlen=4)
        return state

    def _get_pytree_decoder(self) -> PyTreeRowDecoder | None:
        if self._pytree_decoder is None and self._plan.pytree_spec_json and self._plan.pytree_spec_json != "{}":
            self._pytree_decoder = PyTreeRowDecoder(
                self._plan.pytree_spec_json,
                serializers=self._plan.serializers,
                allow_pickle=self._plan.allow_pickle,
                col_uuid_by_name=self._plan.col_uuid_by_name,
            )
        return self._pytree_decoder

    def _get_flat_tokens(self) -> np.ndarray:
        if self._flat_tokens is None:
            assert self._delegate is not None
            plan = self._plan
            meta = self._delegate._ensure_chunk_index()
            meta_idx = plan.meta_indices[self._open_s_idx] if plan.meta_indices is not None else self._open_s_idx
            self._flat_tokens = self._delegate._get_flat_tokens_for_chunk(meta_idx, meta)
        return self._flat_tokens

    def _get_decoded_cols(self) -> dict[str, Any]:
        if self._decoded_cols is None:
            plan = self._plan
            if plan.use_delegate_cols and self._delegate is not None:
                prefetched_reader = self._prefetched_reader or self._reader
                if prefetched_reader is None and self._prefetcher is not None:
                    with contextlib.suppress(Exception):
                        prefetched_reader = self._prefetcher.take_reader(self._open_s_idx)
                    if prefetched_reader is not None:
                        ident = (
                            plan.chunk_identities[self._open_s_idx]
                            if plan.chunk_identities is not None and 0 <= self._open_s_idx < len(plan.chunk_identities)
                            else None
                        )
                        if ident is not None and ident[0] and ident[1]:
                            prefetched_reader.verify_manifest_identity(ident[0], ident[1])
                if prefetched_reader is not None:
                    meta = self._delegate._ensure_chunk_index()
                    snap = meta["snap"]
                    active = snap._active_columns_by_name()
                    res_map = snap._resolution_by_logical_id()
                    id_to_name = prefetched_reader.column_id_to_name()
                    phys_names = [
                        id_to_name.get(int(res_map[int(active[cn]["logical_column_id"])]["file_local_column_id"]), cn)
                        for cn in plan.col_names
                    ]
                    raw_cols = prefetched_reader.read_columns(phys_names, fast_py=True)
                    out: dict[str, Any] = {}
                    for cname, raw_col in zip(plan.col_names, raw_cols):
                        tid, ed = plan.col_types[cname]
                        out[cname] = decode_rust_column(raw_col, tid, ed)
                    self._decoded_cols = out
                else:
                    meta = self._delegate._ensure_chunk_index()
                    meta_idx = (
                        plan.meta_indices[self._open_s_idx] if plan.meta_indices is not None else self._open_s_idx
                    )
                    self._decoded_cols = self._delegate._get_decoded_cols_for_chunk(meta_idx, meta)
            else:
                raw_cols = self._reader.read_columns(plan.col_names, fast_py=True)
                out = {}
                for cname, raw_col in zip(plan.col_names, raw_cols):
                    tid, ed = plan.col_types[cname]
                    out[cname] = decode_rust_column(raw_col, tid, ed)
                self._decoded_cols = out
        return self._decoded_cols

    def _take_row_indices(self, take: int) -> Any:
        pos = self._row_pos
        end = pos + take
        self._row_pos = end
        if self._row_order is not None:
            return self._row_order[pos:end]
        return np.arange(pos, end, dtype=np.int64)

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

            if mode == "dynamic_tokens":
                bs_tok = plan.token_block_size
                st_tok = plan.token_stride if plan.token_stride > 0 else bs_tok
                tok_dt = plan.token_torch_dtype
                flat = self._get_flat_tokens()
                for r in rows:
                    start = r * st_tok
                    block = flat[start : start + bs_tok].copy()
                    val = _Ldv2StreamingDatasetBase._wrap_token_block(block, tok_dt)
                    items.append(self._apply_transform(val))
            elif mode == "tokens":
                row_shape = plan.token_shape if plan.token_shape else (plan.token_block_size,)
                expected_bytes = take * plan.token_block_size * int(np.dtype(plan.token_np_dtype).itemsize)
                ba = reader.take_fixed_bytes_batch(plan.token_col, rows) if reader is not None else None
                tok_dt = plan.token_torch_dtype
                if ba is not None and len(ba) == expected_bytes:
                    arr = np.frombuffer(ba, dtype=plan.token_np_dtype).reshape((take, *row_shape))
                    if plan.transform is None and tok_dt is None:
                        items.extend(arr[i] for i in range(take))
                    else:
                        for i in range(take):
                            val = _Ldv2StreamingDatasetBase._wrap_token_block(arr[i], tok_dt)
                            items.append(self._apply_transform(val))
                else:
                    assert plan.token_col is not None
                    col_arr = self._get_decoded_cols()[plan.token_col]
                    for r in rows:
                        val = _Ldv2StreamingDatasetBase._wrap_token_block(np.asarray(col_arr[r]), tok_dt)
                        items.append(self._apply_transform(val))
            elif mode == "image_label":
                img_col, lbl_col = plan.image_label_cols
                dec = plan.jpeg_decoder
                is_passthrough = _is_passthrough_bytes_decoder(dec)
                wants_bytes = dec is not None and getattr(dec, "accepts_memoryview", True) is False
                need_copy_bytes = is_passthrough or wants_bytes
                pair = None
                if reader is not None:
                    if hasattr(reader, "take_bytes_views_and_i64"):
                        if not need_copy_bytes and self._chunk_mv is None and hasattr(reader, "raw_mmap_memoryview"):
                            self._chunk_mv = reader.raw_mmap_memoryview()
                        pair = reader.take_bytes_views_and_i64(
                            img_col,
                            lbl_col,
                            rows,
                            need_copy_bytes,
                            None if need_copy_bytes else self._chunk_mv,
                        )
                    else:
                        raw_pair = reader.take_bytes_slices_and_i32(img_col, lbl_col, rows)
                        if raw_pair is not None:
                            raw_slices, raw_labels = raw_pair
                            pair = (
                                [s.tobytes() if need_copy_bytes else memoryview(s) for s in raw_slices],
                                [int(lbl) for lbl in raw_labels],
                            )
                if pair is not None:
                    views, labels = pair
                    if is_passthrough:
                        if plan.transform is None:
                            items.extend(zip(views, labels))
                        else:
                            for b, lbl in zip(views, labels):
                                items.append(self._apply_transform((b, lbl)))
                    elif dec is not None:
                        deser = dec.deserialize
                        if plan.transform is None:
                            items.extend((deser(mv), lbl) for mv, lbl in zip(views, labels))
                        else:
                            for mv, lbl in zip(views, labels):
                                items.append(self._apply_transform((deser(mv), lbl)))
                    else:
                        import io

                        from PIL import Image

                        for mv, lbl in zip(views, labels):
                            img = Image.open(io.BytesIO(mv))
                            items.append(self._apply_transform((img, lbl)))
                else:
                    cols = self._get_decoded_cols()
                    imgs_col = cols[img_col]
                    lbls_col = cols[lbl_col]
                    if is_passthrough:
                        for r in rows:
                            items.append(self._apply_transform((bytes(imgs_col[r]), int(lbls_col[r]))))
                    elif dec is not None:
                        deser = dec.deserialize
                        for r in rows:
                            raw_img = bytes(imgs_col[r]) if wants_bytes else memoryview(imgs_col[r])
                            items.append(self._apply_transform((deser(raw_img), int(lbls_col[r]))))
                    else:
                        import io

                        from PIL import Image

                        for r in rows:
                            img = Image.open(io.BytesIO(imgs_col[r]))
                            items.append(self._apply_transform((img, int(lbls_col[r]))))
            elif mode == "vlm":
                if reader is not None:
                    if not self._copy_vlm_bytes and self._chunk_mv is None and hasattr(reader, "raw_mmap_memoryview"):
                        self._chunk_mv = reader.raw_mmap_memoryview()
                    batch = reader.take_vlm_batch_fast(
                        "id", "text", "images", rows, self._copy_vlm_bytes, self._chunk_mv
                    )
                else:
                    batch = None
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
                pt_dec = self._get_pytree_decoder()
                if pt_dec is not None and pt_dec.active:
                    proj = plan.projected_columns
                    for r in rows:
                        row_d = {c: _unwrap_scalar(cols[c][r]) for c in plan.col_names}
                        items.append(self._apply_transform(pt_dec.decode_row(row_d, projected_columns=proj)))
                else:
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
            if (
                dec is None
                or not hasattr(dec, "decode_into")
                or getattr(dec, "out_h", None) is None
                or getattr(dec, "out_w", None) is None
            ):
                return -1
            if not (isinstance(slot, (list, tuple)) and len(slot) == 2):
                return -1
            import torch

            img_slot, lbl_slot = slot[0], slot[1]
            if not (isinstance(img_slot, torch.Tensor) and isinstance(lbl_slot, torch.Tensor)):
                return -1
            expected_img_tail = (
                (int(dec.out_h), int(dec.out_w), 3)
                if getattr(dec, "layout", "HWC") == "HWC"
                else (3, int(dec.out_h), int(dec.out_w))
            )
            if (
                img_slot.device.type != "cpu"
                or not img_slot.is_contiguous()
                or img_slot.dtype != torch.uint8
                or img_slot.ndim != 4
                or img_slot.shape[0] < batch_size
                or tuple(img_slot.shape[1:]) != expected_img_tail
                or lbl_slot.ndim != 1
                or lbl_slot.shape[0] < batch_size
            ):
                return -1
            decode_into = dec.decode_into
            decode_batch_into = getattr(dec, "decode_batch_into", None)
            decode_batch_ptrs_into = getattr(dec, "decode_batch_ptrs_into", None)
            jpeg_threads = self._jpeg_intra_threads
            lbl_direct = (
                lbl_slot.device.type == "cpu"
                and lbl_slot.is_contiguous()
                and lbl_slot.dtype in (torch.int64, torch.int32)
            )
            lbl_u8 = lbl_slot.view(torch.uint8).numpy().reshape(-1) if lbl_direct else None
            lbl_itemsize = int(lbl_slot.element_size()) if lbl_direct else 0
            if (
                decode_batch_ptrs_into is not None
                and lbl_u8 is not None
                and (self._img_ptrs_buf is None or self._img_ptrs_buf.size < batch_size)
            ):
                self._img_ptrs_buf = np.empty(batch_size, dtype=np.uintp)
                self._img_lens_buf = np.empty(batch_size, dtype=np.uintp)
            img_col, lbl_col = plan.image_label_cols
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
                if (
                    self._reader is not None
                    and lbl_u8 is not None
                    and decode_batch_ptrs_into is not None
                    and self._img_ptrs_buf is not None
                    and self._img_lens_buf is not None
                    and hasattr(self._reader, "take_bytes_ptrs_and_i32_into")
                ):
                    keepalive = self._reader.take_bytes_ptrs_and_i32_into(
                        img_col,
                        lbl_col,
                        rows,
                        self._img_ptrs_buf,
                        self._img_lens_buf,
                        lbl_u8,
                        written,
                        lbl_itemsize,
                    )
                    if keepalive is not None:
                        try:
                            decode_batch_ptrs_into(
                                self._img_ptrs_buf,
                                self._img_lens_buf,
                                take,
                                img_slot[written : written + take],
                                num_threads=jpeg_threads,
                            )
                        finally:
                            del keepalive
                        written += take
                        continue
                if self._reader is not None and lbl_u8 is not None:
                    slices = self._reader.take_bytes_slices_and_i32_into(
                        img_col, lbl_col, rows, lbl_u8, written, lbl_itemsize
                    )
                    if slices is not None:
                        if decode_batch_into is not None:
                            decode_batch_into(slices, img_slot[written : written + take], num_threads=jpeg_threads)
                        else:
                            for i in range(take):
                                decode_into(memoryview(slices[i]), img_slot[written + i])
                        written += take
                        continue
                pair = (
                    self._reader.take_bytes_slices_and_i32(img_col, lbl_col, rows) if self._reader is not None else None
                )
                if pair is not None:
                    slices, labels = pair
                    if decode_batch_into is not None:
                        decode_batch_into(slices, img_slot[written : written + take], num_threads=jpeg_threads)
                    else:
                        for i in range(take):
                            decode_into(memoryview(slices[i]), img_slot[written + i])
                    lbl_slot[written : written + take] = torch.as_tensor(labels, dtype=lbl_slot.dtype)
                else:
                    cols = self._get_decoded_cols()
                    imgs_col = cols[img_col]
                    lbls_col = cols[lbl_col]
                    if decode_batch_into is not None:
                        decode_batch_into(
                            [imgs_col[r] for r in rows], img_slot[written : written + take], num_threads=jpeg_threads
                        )
                        for i, r in enumerate(rows):
                            lbl_slot[written + i] = int(lbls_col[r])
                    else:
                        for i, r in enumerate(rows):
                            decode_into(memoryview(imgs_col[r]), img_slot[written + i])
                            lbl_slot[written + i] = int(lbls_col[r])
                written += take
            return written

        if mode == "tokens":
            import torch

            row_shape = plan.token_shape if plan.token_shape else (plan.token_block_size,)
            np_dt = np.dtype(plan.token_np_dtype)
            expected_row_bytes = plan.token_block_size * int(np_dt.itemsize)
            if plan.token_torch_dtype:
                expected_torch_dt = getattr(torch, plan.token_torch_dtype, None)
            else:
                expected_torch_dt = _resolve_torch_dtype_for_np(np_dt)
            if (
                expected_torch_dt is None
                or not isinstance(slot, torch.Tensor)
                or slot.device.type != "cpu"
                or not slot.is_contiguous()
                or slot.ndim < 1
                or slot.shape[0] < batch_size
                or tuple(slot.shape[1:]) != row_shape
                or slot.dtype != expected_torch_dt
                or int(slot.element_size()) != int(np_dt.itemsize)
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
                prev_pos = self._row_pos
                rows = self._take_row_indices(take)
                ok = (
                    self._reader.take_fixed_bytes_into(plan.token_col, rows, dst_u8, written, expected_row_bytes)
                    if self._reader is not None
                    else False
                )
                if not ok:
                    # Roll back row cursor so caller fallback does not drop these `take` rows!
                    self._row_pos = prev_pos
                    return -1 if written == 0 else -2 - written
                written += take
            return written

        # Generic multi-column fixed-width dict direct-into-slot fast path (e.g. LLM/tabular dict batches).
        if (
            mode == "generic"
            and isinstance(slot, dict)
            and (not plan.pytree_spec_json or plan.pytree_spec_json == "{}")
            and (not plan.use_delegate_cols or self._prefetcher is not None)
            and len(plan.col_names) > 0
            and set(slot.keys()) == set(plan.col_names)
        ):
            import torch

            col_names = list(plan.col_names)
            dst_u8s: list[Any] = []
            exp_bytes: list[int] = []
            for cn in col_names:
                t = slot[cn]
                if not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_contiguous() or t.ndim < 1:
                    return -1
                if t.shape[0] < batch_size:
                    return -1
                tid, ed = plan.col_types[cn]
                eff_tid = ed if tid == TYPE_FIXED_TENSOR else tid
                np_type = _LDV2_ELEM_DTYPE_TO_NP.get(eff_tid) if eff_tid is not None else None
                expected_dt = _resolve_torch_dtype_for_np(np.dtype(np_type)) if np_type is not None else None
                if expected_dt is None or t.dtype != expected_dt:
                    return -1
                expected_shape = plan.col_shapes.get(cn)
                if expected_shape is not None and tuple(t.shape[1:]) != expected_shape:
                    return -1
                row_elems = 1
                for dim in t.shape[1:]:
                    row_elems *= int(dim)
                exp_bytes.append(row_elems * int(t.element_size()))
                dst_u8s.append(t.view(torch.uint8).numpy().reshape(-1))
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
                prev_pos = self._row_pos
                rows = self._take_row_indices(take)
                ok = (
                    self._reader.take_fixed_columns_into(col_names, rows, dst_u8s, written, exp_bytes)
                    if self._reader is not None
                    else False
                )
                if not ok:
                    self._row_pos = prev_pos
                    return -1 if written == 0 else -2 - written
                written += take
            return written

        return -1

    def can_direct_tensor(self) -> bool:
        return bool(self._direct_batch_mode)

    def _alloc_token_batch_buf(
        self, batch_size: int, row_shape: tuple[int, ...], np_dt: np.dtype[Any], expected_row_bytes: int
    ) -> np.ndarray:
        batch_bytes = batch_size * expected_row_bytes
        if batch_bytes < 256 * 1024:
            return np.empty((batch_size, *row_shape), dtype=np_dt)
        key = (batch_size, row_shape, np_dt.str)
        if self._token_slab_key != key:
            self._token_slab = None
            self._token_slab_cursor = 0
            self._token_slab_batches = max(1, min(8, (8 * 1024 * 1024) // batch_bytes))
            self._token_slab_key = key
            self._token_slab_pool.clear()
        if self._token_slab is None or self._token_slab_cursor >= self._token_slab_batches:
            if self._token_slab is not None:
                self._token_slab_pool.append(self._token_slab)
                self._token_slab = None
            slab: np.ndarray | None = None
            for _ in range(len(self._token_slab_pool)):
                cand = self._token_slab_pool.popleft()
                if sys.getrefcount(cand) == _SOLE_NDARRAY_REFCOUNT:
                    slab = cand
                    break
                self._token_slab_pool.append(cand)
            if slab is None:
                slab = np.empty((self._token_slab_batches * batch_size, *row_shape), dtype=np_dt)
            self._token_slab = slab
            self._token_slab_cursor = 0
        off = self._token_slab_cursor * batch_size
        self._token_slab_cursor += 1
        return self._token_slab[off : off + batch_size]

    def _next_batch_image_label_tensor(self, batch_size: int, drop_last: bool) -> list[Any]:
        import torch

        plan = self._plan
        dec = plan.jpeg_decoder
        img_col, lbl_col = plan.image_label_cols
        tail = (
            (int(dec.out_h), int(dec.out_w), 3)
            if getattr(dec, "layout", "HWC") == "HWC"
            else (3, int(dec.out_h), int(dec.out_w))
        )
        img_out = torch.empty((batch_size, *tail), dtype=torch.uint8)
        lbl_out = torch.empty((batch_size,), dtype=torch.int64)
        lbl_u8 = lbl_out.view(torch.uint8).numpy().reshape(-1)
        decode_batch_ptrs_into = dec.decode_batch_ptrs_into
        decode_batch_into = getattr(dec, "decode_batch_into", None)
        decode_into = getattr(dec, "decode_into", None)
        jpeg_threads = self._jpeg_intra_threads
        if self._img_ptrs_buf is None or self._img_ptrs_buf.size < batch_size:
            self._img_ptrs_buf = np.empty(batch_size, dtype=np.uintp)
            self._img_lens_buf = np.empty(batch_size, dtype=np.uintp)
        written = 0
        while written < batch_size:
            avail = self._row_len - self._row_pos
            if avail <= 0:
                if not self._advance_shard():
                    if written == 0 or (drop_last and written < batch_size):
                        raise StopIteration
                    return [img_out[:written], lbl_out[:written]]
                avail = self._row_len - self._row_pos
            take = min(batch_size - written, avail)
            rows = self._take_row_indices(take)
            if self._reader is not None and hasattr(self._reader, "take_bytes_ptrs_and_i32_into"):
                keepalive = self._reader.take_bytes_ptrs_and_i32_into(
                    img_col,
                    lbl_col,
                    rows,
                    self._img_ptrs_buf,
                    self._img_lens_buf,
                    lbl_u8,
                    written,
                    8,
                )
                if keepalive is not None:
                    try:
                        decode_batch_ptrs_into(
                            self._img_ptrs_buf,
                            self._img_lens_buf,
                            take,
                            img_out[written : written + take],
                            num_threads=jpeg_threads,
                        )
                    finally:
                        del keepalive
                    written += take
                    continue
            if self._reader is not None:
                slices = self._reader.take_bytes_slices_and_i32_into(img_col, lbl_col, rows, lbl_u8, written, 8)
                if slices is not None:
                    if decode_batch_into is not None:
                        decode_batch_into(slices, img_out[written : written + take], num_threads=jpeg_threads)
                    elif decode_into is not None:
                        for i in range(take):
                            decode_into(memoryview(slices[i]), img_out[written + i])
                    written += take
                    continue
            cols = self._get_decoded_cols()
            imgs_col = cols[img_col]
            lbls_col = cols[lbl_col]
            if decode_batch_into is not None:
                decode_batch_into(
                    [imgs_col[r] for r in rows], img_out[written : written + take], num_threads=jpeg_threads
                )
                for i, r in enumerate(rows):
                    lbl_out[written + i] = int(lbls_col[r])
            elif decode_into is not None:
                for i, r in enumerate(rows):
                    decode_into(memoryview(imgs_col[r]), img_out[written + i])
                    lbl_out[written + i] = int(lbls_col[r])
            written += take
        return [img_out, lbl_out]

    def _next_batch_image_label_raw_tensor(self, batch_size: int, drop_last: bool) -> list[Any]:
        import torch

        img_col, lbl_col = self._plan.image_label_cols
        lbl_out = torch.empty((batch_size,), dtype=torch.int64)
        lbl_u8 = lbl_out.view(torch.uint8).numpy().reshape(-1)
        imgs_out: list[bytes] | None = None
        written = 0
        while written < batch_size:
            avail = self._row_len - self._row_pos
            if avail <= 0:
                if not self._advance_shard():
                    if written == 0 or (drop_last and written < batch_size):
                        raise StopIteration
                    return [imgs_out if imgs_out is not None else [], lbl_out[:written]]
                avail = self._row_len - self._row_pos
            take = min(batch_size - written, avail)
            rows = self._take_row_indices(take)
            chunk_imgs: list[bytes] | None = None
            if self._reader is not None and hasattr(self._reader, "take_bytes_and_i64_into"):
                chunk_imgs = self._reader.take_bytes_and_i64_into(img_col, lbl_col, rows, lbl_u8, written, 8)
            if chunk_imgs is not None:
                if imgs_out is None:
                    imgs_out = chunk_imgs
                else:
                    imgs_out.extend(chunk_imgs)
                written += take
                continue
            cols = self._get_decoded_cols()
            imgs_col = cols[img_col]
            lbls_col = cols[lbl_col]
            chunk_list = [bytes(imgs_col[r]) for r in rows]
            if imgs_out is None:
                imgs_out = chunk_list
            else:
                imgs_out.extend(chunk_list)
            for i, r in enumerate(rows):
                lbl_out[written + i] = int(lbls_col[r])
            written += take
        return [imgs_out if imgs_out is not None else [], lbl_out]

    def _next_batch_dict_tensor(self, batch_size: int, drop_last: bool) -> dict[str, Any]:
        import torch

        assert self._direct_dict_spec is not None
        fixed_cols, varlen_cols, fused_media_cols = self._direct_dict_spec
        use_slab = len(fixed_cols) == 1 and not varlen_cols and not fused_media_cols
        fixed_names: list[str] = []
        fixed_arrs: list[np.ndarray] = []
        fixed_u8s: list[np.ndarray] = []
        fixed_row_bytes: list[int] = []
        for cn, np_dt, shape, row_bytes in fixed_cols:
            fixed_names.append(cn)
            arr = (
                self._alloc_token_batch_buf(batch_size, shape, np_dt, row_bytes)
                if use_slab
                else np.empty((batch_size, *shape), dtype=np_dt)
            )
            fixed_arrs.append(arr)
            fixed_u8s.append(arr.view(np.uint8).reshape(-1))
            fixed_row_bytes.append(row_bytes)

        fused_tensors: list[torch.Tensor] = [
            torch.empty((batch_size, *tail), dtype=torch.uint8) for _, _, tail in fused_media_cols
        ]
        if fused_media_cols and (self._img_ptrs_buf is None or self._img_ptrs_buf.size < batch_size):
            self._img_ptrs_buf = np.empty(batch_size, dtype=np.uintp)
            self._img_lens_buf = np.empty(batch_size, dtype=np.uintp)
        jpeg_threads = self._jpeg_intra_threads

        var_lists: list[list[Any] | None] = [None] * len(varlen_cols)
        written = 0
        while written < batch_size:
            avail = self._row_len - self._row_pos
            if avail <= 0:
                if not self._advance_shard():
                    if written == 0 or (drop_last and written < batch_size):
                        raise StopIteration
                    break
                avail = self._row_len - self._row_pos
            take = min(batch_size - written, avail)
            rows = self._take_row_indices(take)
            rdr = self._reader
            decoded_cols: dict[str, Any] | None = None

            if fixed_names:
                ok_fixed = (
                    rdr.take_fixed_columns_into(fixed_names, rows, fixed_u8s, written, fixed_row_bytes)
                    if rdr is not None
                    else False
                )
                if not ok_fixed:
                    decoded_cols = self._get_decoded_cols()
                    for idx_c, cn in enumerate(fixed_names):
                        col_arr = decoded_cols[cn]
                        if isinstance(col_arr, np.ndarray) and col_arr.dtype != object:
                            fixed_arrs[idx_c][written : written + take] = col_arr[rows]
                        else:
                            for i, r in enumerate(rows):
                                fixed_arrs[idx_c][written + i] = col_arr[r]

            if varlen_cols:
                vbatch = (
                    rdr.take_varlen_columns_batch(varlen_cols, rows)
                    if rdr is not None and hasattr(rdr, "take_varlen_columns_batch")
                    else None
                )
                if vbatch is not None:
                    for idx_v, vl in enumerate(vbatch):
                        cur = var_lists[idx_v]
                        if cur is None:
                            var_lists[idx_v] = vl
                        else:
                            cur.extend(vl)
                else:
                    if decoded_cols is None:
                        decoded_cols = self._get_decoded_cols()
                    for idx_v, cn in enumerate(varlen_cols):
                        col_vals = decoded_cols[cn]
                        chunk_slice = [col_vals[r] for r in rows]
                        cur = var_lists[idx_v]
                        if cur is None:
                            var_lists[idx_v] = chunk_slice
                        else:
                            cur.extend(chunk_slice)

            if fused_media_cols:
                for idx_m, (cn, ser, _) in enumerate(fused_media_cols):
                    dst_slice = fused_tensors[idx_m][written : written + take]
                    keepalive = (
                        rdr.take_bytes_ptrs_into(cn, rows, self._img_ptrs_buf, self._img_lens_buf)
                        if rdr is not None and hasattr(rdr, "take_bytes_ptrs_into")
                        else None
                    )
                    if keepalive is not None:
                        try:
                            ser.decode_batch_ptrs_into(
                                self._img_ptrs_buf,
                                self._img_lens_buf,
                                take,
                                dst_slice,
                                num_threads=jpeg_threads,
                            )
                        finally:
                            del keepalive
                    else:
                        if decoded_cols is None:
                            decoded_cols = self._get_decoded_cols()
                        col_vals = decoded_cols[cn]
                        decode_batch_into = getattr(ser, "decode_batch_into", None)
                        if decode_batch_into is not None:
                            decode_batch_into([col_vals[r] for r in rows], dst_slice, num_threads=jpeg_threads)
                        else:
                            for i, r in enumerate(rows):
                                ser.decode_into(memoryview(col_vals[r]), dst_slice[i])

            written += take

        out: dict[str, Any] = {}
        is_partial = written < batch_size
        for idx_c, cn in enumerate(fixed_names):
            arr = fixed_arrs[idx_c]
            out[cn] = torch.from_numpy(arr[:written] if is_partial else arr)
        for idx_v, cn in enumerate(varlen_cols):
            vl = var_lists[idx_v]
            out[cn] = vl if vl is not None else []
        for idx_m, (cn, _, _) in enumerate(fused_media_cols):
            t_img = fused_tensors[idx_m]
            out[cn] = t_img[:written] if is_partial else t_img
        return out

    def next_batch_tensor(self, batch_size: int, drop_last: bool) -> Any:
        import torch

        if self._row_len - self._row_pos <= 0 and not self._advance_shard():
            raise StopIteration
        dmode = self._direct_batch_mode
        if dmode == "image_label":
            return self._next_batch_image_label_tensor(batch_size, drop_last)
        if dmode == "image_label_raw":
            return self._next_batch_image_label_raw_tensor(batch_size, drop_last)
        if dmode == "dict":
            return self._next_batch_dict_tensor(batch_size, drop_last)
        plan = self._plan
        is_bf16 = plan.token_torch_dtype == "bfloat16"  # noqa: S105
        row_shape = plan.token_shape if plan.token_shape else (plan.token_block_size,)
        np_dt = np.dtype(plan.token_np_dtype)
        expected_row_bytes = plan.token_block_size * int(np_dt.itemsize)
        arr = self._alloc_token_batch_buf(batch_size, row_shape, np_dt, expected_row_bytes)
        dst_u8 = arr.view(np.uint8).reshape(-1)
        written = 0
        while written < batch_size:
            avail = self._row_len - self._row_pos
            if avail <= 0:
                if not self._advance_shard():
                    if written == 0 or (drop_last and written < batch_size):
                        raise StopIteration
                    sub = arr[:written]
                    if is_bf16:
                        return _Ldv2StreamingDatasetBase._wrap_token_block(sub, plan.token_torch_dtype)
                    return torch.from_numpy(sub)
                avail = self._row_len - self._row_pos
            take = min(batch_size - written, avail)
            rows = self._take_row_indices(take)
            ok = (
                self._reader.take_fixed_bytes_into(plan.token_col, rows, dst_u8, written, expected_row_bytes)
                if self._reader is not None
                else False
            )
            if not ok:
                assert plan.token_col is not None
                col_arr = self._get_decoded_cols()[plan.token_col]
                for i, r in enumerate(rows):
                    arr[written + i] = col_arr[r]
            written += take
        if is_bf16:
            return _Ldv2StreamingDatasetBase._wrap_token_block(arr, plan.token_torch_dtype)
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


def _build_ldv2_streaming_dataset_cls() -> type:
    """Lazily mix in ``torch.utils.data.IterableDataset`` only when streaming is used."""
    existing = globals().get("Ldv2StreamingDataset")
    if isinstance(existing, type):
        return existing
    with _BUILD_DATASET_CLS_LOCK:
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
