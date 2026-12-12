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

"""In-place keyed updates for optimized LitData datasets (v1 and LDV2).

Requires a ``keys/`` sidecar (``keys/shard-*.parquet``) produced by
``optimize(..., key_fn=...)`` or ``build_keys_index``.
Currently supports local dataset directories (including ``lightning_storage`` FUSE paths).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from time import time
from typing import Any

from litdata.constants import _INDEX_FILENAME, _KEYS_DIRNAME
from litdata.streaming.cache import Cache
from litdata.streaming.resolver import _resolve_dir
from litdata.streaming.writer import BinaryWriter
from litdata.utilities.keys_index import (
    KeyIndex,
    _atomic_replace,
    has_keys_index,
    normalize_key,
)

_CHUNK_NAME_RE = re.compile(
    r"^chunk-(?P<rank>\d+)-(?P<chunk_index>\d+)"
    r"(?:-u(?P<update>\d+))?"
    r"(?:\.(?P<compression>[^.]+))?\.bin$"
)


def dataset_update(
    input_dir: str,
    *,
    encryption: Any | None = None,
    dek_map: dict[int, bytes] | None = None,
    storage_options: dict[str, Any] | None = None,
) -> DatasetUpdate:
    """Open a keyed update session for an optimized dataset.

    Example::

        with dataset_update("optimized_data") as update:
            update["sample-id"] = {"x": 1, "y": 2}
            update.commit()
    """
    return DatasetUpdate(
        input_dir,
        encryption=encryption,
        dek_map=dek_map,
        storage_options=storage_options,
    )


class DatasetUpdate:
    """Session-style context manager for keyed sample replaces.

    Stage changes with ``update[key] = sample``, then call :meth:`commit`.
    Exiting the context without ``commit()`` discards pending changes.
    After a successful commit, the session is closed for further writes.
    """

    def __init__(
        self,
        input_dir: str,
        *,
        encryption: Any | None = None,
        dek_map: dict[int, bytes] | None = None,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        resolved = _resolve_dir(input_dir)
        # Studio ``lightning_storage`` paths often resolve with both a local FUSE
        # ``path`` and a remote ``url``. Prefer the local path so commits write
        # through the mount. Pure remote URLs (no local dir) are not supported yet.
        if resolved.path is None or not os.path.isdir(resolved.path):
            if resolved.url is not None:
                raise NotImplementedError(
                    "dataset_update() requires a local dataset directory "
                    "(or a lightning_storage FUSE path). "
                    f"Got remote-only url={resolved.url!r}."
                )
            raise FileNotFoundError(f"Dataset directory not found: {input_dir}")

        self._dir = resolved.path
        self._encryption = encryption
        self._dek_map = dict(dek_map) if dek_map is not None else None
        self._storage_options = dict(storage_options) if storage_options is not None else None
        from litdata.streaming.backend import detect_dataset_format

        detected_fmt, _ = detect_dataset_format(self._dir, storage_options=self._storage_options)
        self._is_v2 = detected_fmt == "v2"
        self._index: dict[str, Any] = {}
        self._v2_repo: Any = None
        self._v2_snap: Any = None
        self._v2_entries: list[tuple[int, int, dict[str, Any]]] = []

        if not self._is_v2:
            index_path = os.path.join(self._dir, _INDEX_FILENAME)
            if not os.path.isfile(index_path):
                raise FileNotFoundError(f"Missing {_INDEX_FILENAME} in {self._dir}. Did you run optimize()?")
        if not has_keys_index(self._dir, storage_options=self._storage_options):
            raise FileNotFoundError(
                f"Missing {_KEYS_DIRNAME}/ key index in {self._dir}. "
                "Re-run optimize(..., key_fn=...) or call build_keys_index(dir, key_fn)."
            )

        self._key_index = KeyIndex(self._dir, storage_options=self._storage_options)
        self._pending: dict[str | int, Any] = {}
        self._entered = False
        self._committed = False

        # Build global_index → (chunk_list_index, local_offset) and chunk intervals
        self._chunk_starts: list[int] = []
        start = 0
        if self._is_v2:
            from litdata.ldv2.repo import DatasetRepo
            from litdata.ldv2.types import extract_v2_dek_map

            eff_dek_map: dict[int, bytes] | None = dict(self._dek_map) if self._dek_map is not None else None
            default_key_id: int | None = None
            if self._encryption is not None:
                enc_map, enc_key_id = extract_v2_dek_map(self._encryption)
                if enc_map:
                    eff_dek_map = {**enc_map, **(eff_dek_map or {})}
                    default_key_id = enc_key_id
            elif eff_dek_map:
                default_key_id = max(eff_dek_map)

            self._v2_repo = DatasetRepo(
                self._dir,
                storage_options=self._storage_options,
                dek_map=eff_dek_map,
                default_key_id=default_key_id,
            )
            self._v2_snap = self._v2_repo.branch("main").snapshot()
            num_pages = len(self._v2_snap._root["base_pages"]["page_hashes"])
            for p_idx in range(num_pages):
                for slot_idx, ent in enumerate(self._v2_snap._load_base_page(p_idx)):
                    self._v2_entries.append((p_idx, slot_idx, dict(ent)))
                    self._chunk_starts.append(start)
                    start += int(ent["num_rows"])
        else:
            index_path = os.path.join(self._dir, _INDEX_FILENAME)
            with open(index_path, encoding="utf-8") as f:
                self._index = json.load(f)
            for chunk in self._index["chunks"]:
                self._chunk_starts.append(start)
                start += int(chunk["chunk_size"])
        self._length = start

    def __enter__(self) -> DatasetUpdate:
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Like SQLAlchemy Session: no implicit commit — uncommitted work is dropped.
        try:
            self._pending.clear()
        finally:
            self._entered = False
            self._key_index.close()

    def __setitem__(self, key: Any, sample: Any) -> None:
        self.replace(key, sample)

    def replace(self, key: Any, sample: Any) -> None:
        if self._committed:
            raise RuntimeError("Cannot modify dataset_update after commit().")
        # Existence is validated on commit via a single batched parquet scan.
        self._pending[normalize_key(key)] = sample

    def commit(self) -> None:
        """Persist pending keyed replaces. Further modifications are rejected."""
        if self._committed:
            raise RuntimeError("dataset_update session already committed.")
        if not self._pending:
            self._committed = True
            return

        resolved = self._key_index.resolve_many(list(self._pending.keys()))
        missing = [k for k in self._pending if k not in resolved]
        if missing:
            raise KeyError(f"Unknown dataset key: {missing[0]!r}")

        # Group pending updates by chunk index
        updates_by_chunk: dict[int, dict[int, Any]] = defaultdict(dict)
        for key, sample in self._pending.items():
            global_index, chunk_i, _chunk_off = resolved[key]
            if chunk_i < 0:
                chunk_i, local_i = self._locate(global_index)
            else:
                local_i = global_index - self._chunk_starts[chunk_i]
            updates_by_chunk[chunk_i][local_i] = sample

        if self._is_v2:
            self._commit_v2(updates_by_chunk)
            self._pending.clear()
            self._committed = True
            return

        config = self._index["config"]
        compression = config.get("compression")

        for chunk_i, local_updates in updates_by_chunk.items():
            self._rewrite_chunk(chunk_i, local_updates, compression, config)

        self._index["updated_at"] = str(time())
        index_path = os.path.join(self._dir, _INDEX_FILENAME)
        tmp_index = f"{index_path}.tmp"
        with open(tmp_index, "w", encoding="utf-8") as f:
            json.dump(self._index, f, sort_keys=True)
        _atomic_replace(tmp_index, index_path)

        # keys/ store unchanged for whole-sample replace (same key set / indices)
        self._pending.clear()
        self._committed = True
        self._sync_studio_read_cache()

    def _commit_v2(self, updates_by_chunk: dict[int, dict[int, Any]]) -> None:
        """Atomically replace samples in touched LDV2 chunks via MVCC copy-on-write commit."""
        import uuid

        from litdata._rust import require_ldv2_rs
        from litdata.ldv2._helpers import _hex_to_uuid_list
        from litdata.ldv2.leases import WriterLease
        from litdata.ldv2.pytree_codec import merge_pytree_specs, pack_samples_for_v2
        from litdata.ldv2.stream import Ldv2StreamingDataset
        from litdata.ldv2.types import (
            CODEC_BITPACK,
            CODEC_NONE,
            COL_SCHEMA_FLAG_NULLABLE,
            SAFE_WIDENINGS,
            TYPE_FIXED_TENSOR,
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
            TYPE_VAR_TENSOR,
            infer_and_pack_columns,
        )

        bitpack_dtypes = {
            TYPE_I8,
            TYPE_I16,
            TYPE_I32,
            TYPE_I64,
            TYPE_U8,
            TYPE_U16,
            TYPE_U32,
            TYPE_U64,
            TYPE_TIMESTAMP_US,
            TYPE_TIMESTAMP_NS,
        }

        rs = require_ldv2_rs()
        repo = self._v2_repo
        repo._ensure_cas_verified()
        branch = repo.branch("main")
        ref_doc, ref_meta = branch.head_ref()
        snap = self._v2_snap
        if ref_doc.get("snapshot_id") != snap.id:
            from litdata.ldv2.exceptions import ConcurrentCommitConflictError

            raise ConcurrentCommitConflictError(
                f"Branch 'main' moved from snapshot {snap.id!r} to {ref_doc.get('snapshot_id')!r} "
                "while dataset_update() was open."
            )
        if snap._root.get("sidecar_layers"):
            raise NotImplementedError("dataset_update() does not yet support LDV2 datasets with sidecar layers.")
        if snap._root.get("selection_views"):
            raise NotImplementedError("dataset_update() does not yet support LDV2 datasets with selection views.")
        if int(snap._root.get("meta", {}).get("total_deleted_rows", 0)) > 0:
            raise NotImplementedError("dataset_update() does not yet support LDV2 datasets with deleted rows.")

        enc_key_id = repo._default_key_id
        enc_dek = repo._dek_map.get(enc_key_id) if (enc_key_id is not None and repo._dek_map) else None

        active_cols = snap._active_columns_by_name()
        res_map = snap._resolution_by_logical_id()
        base_cols = {
            name: c for name, c in active_cols.items() if int(res_map[int(c["logical_column_id"])]["layer_id"]) == 0
        }
        col_ids = {
            name: int(res_map[int(c["logical_column_id"])]["file_local_column_id"]) for name, c in base_cols.items()
        }
        id_to_name = {cid: name for name, cid in col_ids.items()}
        existing_pytree = snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}"

        ds_reader = Ldv2StreamingDataset(repo, snapshot_id=snap.id, shuffle=False, leases=False)
        store = repo._get_store()
        tx_id = uuid.uuid4().hex
        new_root = json.loads(json.dumps(snap._root))
        touched_pages: dict[int, list[dict[str, Any]]] = {}
        new_ca_keys: list[str] = []
        merged_pytree = existing_pytree

        try:
            with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=snap.id) as lease:
                for chunk_i, local_updates in updates_by_chunk.items():
                    p_idx, slot_idx, old_ent = self._v2_entries[chunk_i]
                    n_rows = int(old_ent["num_rows"])
                    samples = [ds_reader.read_chunk_row(chunk_i, r, is_global=False) for r in range(n_rows)]
                    for local_i, new_sample in local_updates.items():
                        samples[local_i] = new_sample

                    packed_batch, chunk_pytree = pack_samples_for_v2(samples)
                    merged_pytree = merge_pytree_specs(merged_pytree, chunk_pytree)

                    batch_keys = (
                        list(packed_batch.keys())
                        if isinstance(packed_batch, dict)
                        else list(dict.fromkeys(k for r in packed_batch for k in r))
                    )
                    if set(batch_keys) != set(col_ids.keys()):
                        raise ValueError(
                            "Updated sample is incompatible with the dataset data_format. "
                            f"Expected columns {sorted(col_ids.keys())}, got {sorted(batch_keys)}."
                        )

                    # Preserve per-column compression codecs from existing chunk spans.
                    codecs: dict[str, tuple[int, int]] = {}
                    seen_span_cols: set[str] = set()
                    fallback_codec: tuple[int, int] | None = None
                    member_map = snap._group_layouts_for_fp(int(old_ent.get("schema_fingerprint", 0)))
                    group_to_cols: dict[int, list[str]] = {}
                    for flid, mem in member_map.items():
                        cname_m = id_to_name.get(int(flid))
                        if cname_m is not None:
                            group_to_cols.setdefault(int(mem[0]), []).append(cname_m)
                    for sp in old_ent.get("spans") or []:
                        sp_kind = int(sp.get("kind", 0))
                        sp_id = int(sp.get("id", -1))
                        sp_codec = (int(sp.get("codec_id", 0)), int(sp.get("codec_param", 0)))
                        if sp_kind == 0:
                            cname_sp = id_to_name.get(sp_id)
                            if cname_sp is not None:
                                seen_span_cols.add(cname_sp)
                                if sp_codec[0] != 0:
                                    codecs[cname_sp] = sp_codec
                        elif sp_kind == 1:
                            g_cols = group_to_cols.get(sp_id, [])
                            for cname_sp in g_cols:
                                seen_span_cols.add(cname_sp)
                                if sp_codec[0] != 0:
                                    codecs[cname_sp] = sp_codec
                            if not g_cols and sp_codec[0] != 0 and fallback_codec is None:
                                fallback_codec = sp_codec
                    if fallback_codec is not None:
                        for cname in col_ids:
                            if cname not in seen_span_cols:
                                codecs.setdefault(cname, fallback_codec)

                    nrows, rust_cols, sdescs = infer_and_pack_columns(packed_batch, col_ids, codecs=codecs or None)
                    for rc in rust_cols:
                        if int(rc.get("codec_id", CODEC_NONE)) == CODEC_BITPACK:
                            kind = rc.get("kind")
                            dtype_id = (
                                int(rc.get("elem_dtype_id", 0))
                                if kind == "fixed_tensor"
                                else int(rc.get("logical_type_id", 0))
                            )
                            if kind in ("scalar", "fixed_tensor") and dtype_id in bitpack_dtypes:
                                # Use adaptive BITPACK so updated values with wider range stay encodable.
                                rc["codec_param"] = 0
                            else:
                                rc["codec_id"] = CODEC_NONE
                                rc["codec_param"] = 0
                    for sd in sdescs:
                        bc = base_cols[sd["name"]]
                        if not sd.get("_all_null"):
                            b_tid = int(bc["logical_type_id"])
                            i_tid = int(sd["logical_type_id"])
                            if (
                                b_tid == TYPE_FIXED_TENSOR
                                and i_tid == TYPE_FIXED_TENSOR
                                and int(bc["elem_dtype_id"]) == int(sd["elem_dtype_id"])
                                and list(bc.get("shape", [])) != list(sd.get("shape", []))
                            ):
                                b_shape = list(bc.get("shape", []))
                                s_shape = list(sd.get("shape", []))
                                if len(b_shape) != len(s_shape):
                                    raise ValueError(
                                        f"Updated sample column {sd['name']!r} rank mismatch "
                                        f"(expected ndim={len(b_shape)}, got {len(s_shape)})."
                                    )
                                for rc in new_root["schema"]["columns"]:
                                    if rc["name"] == sd["name"]:
                                        rc["logical_type_id"] = TYPE_VAR_TENSOR
                                        rc["shape"] = [0] * len(b_shape)
                            elif {b_tid, i_tid} == {TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR} and int(
                                bc["elem_dtype_id"]
                            ) == int(sd["elem_dtype_id"]):
                                if b_tid == TYPE_FIXED_TENSOR and i_tid == TYPE_VAR_TENSOR:
                                    for rc in new_root["schema"]["columns"]:
                                        if rc["name"] == sd["name"]:
                                            rc["logical_type_id"] = TYPE_VAR_TENSOR
                                            rc["shape"] = [0] * len(rc.get("shape", []))
                            elif b_tid != i_tid and b_tid not in SAFE_WIDENINGS.get(i_tid, set()):
                                raise ValueError(
                                    f"Updated sample column {sd['name']!r} is incompatible with dataset schema "
                                    f"(expected type_id={b_tid}, got {i_tid})."
                                )
                        if int(sd["flags"]) & COL_SCHEMA_FLAG_NULLABLE:
                            for rc in new_root["schema"]["columns"]:
                                if rc["name"] == sd["name"]:
                                    rc["flags"] = int(rc["flags"]) | COL_SCHEMA_FLAG_NULLABLE

                    new_uuid = uuid.uuid4().hex
                    w_opts: dict[str, Any] = {"num_rows": nrows, "chunk_uuid_hex": new_uuid}
                    if enc_key_id is not None:
                        w_opts["key_id"] = enc_key_id
                    if merged_pytree and merged_pytree != "{}":
                        w_opts["pytree_spec"] = merged_pytree
                    c_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), enc_dek)
                    store.put(f"chunks/{new_uuid[:2]}/{new_uuid}.ld2", c_bytes, False)
                    new_ent = json.loads(dir_json)

                    if p_idx not in touched_pages:
                        touched_pages[p_idx] = [dict(e) for e in snap._load_base_page(p_idx)]
                    old_bytes = int(touched_pages[p_idx][slot_idx].get("chunk_bytes", 0))
                    new_bytes = int(new_ent.get("chunk_bytes", 0))
                    new_root["meta"]["total_base_bytes"] = max(
                        0, int(new_root["meta"].get("total_base_bytes", 0)) - old_bytes + new_bytes
                    )
                    touched_pages[p_idx][slot_idx] = new_ent

                from litdata.ldv2._helpers import _merge_group_layouts_json
                from litdata.ldv2.pytree_codec import bind_pytree_spec_column_uuids

                all_new_ents: list[dict[str, Any]] = []
                for p_idx, page_entries in touched_pages.items():
                    all_new_ents.extend(page_entries)
                    max_spans = max((len(e.get("spans", [])) for e in page_entries), default=0)
                    p_bytes, p_hash_hex = rs.ldv2_encode_base_dir_page(json.dumps(page_entries), max_spans > 64)
                    p_path = f"pages/{p_hash_hex}.ldm"
                    store.put(p_path, p_bytes, False)
                    new_ca_keys.append(p_path)
                    new_root["base_pages"]["page_hashes"][p_idx] = _hex_to_uuid_list(p_hash_hex)

                new_root["schema"]["group_layouts_json"] = _merge_group_layouts_json(
                    new_root["schema"].get("group_layouts_json", "{}"), all_new_ents
                )
                new_root["schema"]["pytree_spec_json"] = bind_pytree_spec_column_uuids(
                    merged_pytree, new_root["schema"]["columns"]
                )
                repo._commit_new_snapshot(
                    branch_name="main",
                    parent_ref_doc=ref_doc,
                    parent_ref_meta=ref_meta,
                    new_root=new_root,
                    tx_id=tx_id,
                    lease=lease,
                    newly_written_ca_keys=new_ca_keys,
                    message="litdata.dataset_update",
                    key_id=enc_key_id,
                )
        finally:
            ds_reader.close_readers()

    def _sync_studio_read_cache(self) -> None:
        """Copy the updated dataset into the Studio chunk cache.

        Paths under ``/teamspace/lightning_storage/`` (and similar) are rewritten by
        ``StreamingDataset`` to ``/cache/chunks/...``, which is filled from the remote
        URL. FUSE writes are not always visible on R2 immediately, so without this
        sync a post-commit read can still see stale chunks.
        """
        from litdata.utilities.dataset_utilities import _should_replace_path, _try_create_cache_dir

        if not _should_replace_path(self._dir):
            return
        cache_path = _try_create_cache_dir(self._dir)
        if cache_path is None:
            return

        for name in os.listdir(self._dir):
            src = os.path.join(self._dir, name)
            dst = os.path.join(cache_path, name)
            if name == "keys" and os.path.isdir(src):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            elif os.path.isfile(src):
                shutil.copy2(src, dst)

    def _locate(self, global_index: int) -> tuple[int, int]:
        if global_index < 0 or global_index >= self._length:
            raise IndexError(global_index)
        if self._is_v2:
            for chunk_i, start in enumerate(self._chunk_starts):
                size = int(self._v2_entries[chunk_i][2]["num_rows"])
                if start <= global_index < start + size:
                    return chunk_i, global_index - start
            raise IndexError(global_index)
        # linear scan is fine for typical chunk counts; chunks are contiguous
        for chunk_i, start in enumerate(self._chunk_starts):
            size = int(self._index["chunks"][chunk_i]["chunk_size"])
            if start <= global_index < start + size:
                return chunk_i, global_index - start
        raise IndexError(global_index)

    def _rewrite_chunk(
        self,
        chunk_i: int,
        local_updates: dict[int, Any],
        compression: str | None,
        config: dict[str, Any],
    ) -> None:
        chunk_info = self._index["chunks"][chunk_i]
        filename = chunk_info["filename"]
        match = _CHUNK_NAME_RE.match(filename)
        if not match:
            raise ValueError(f"Unrecognized chunk filename: {filename}")
        rank = int(match.group("rank"))
        chunk_index = int(match.group("chunk_index"))
        chunk_size = int(chunk_info["chunk_size"])
        global_start = self._chunk_starts[chunk_i]

        cache = Cache(
            self._dir,
            chunk_bytes=1,
            encryption=self._encryption,
            storage_options=self._storage_options,
        )
        samples: list[Any]
        try:
            samples = [cache[global_start + i] for i in range(chunk_size)]
        finally:
            # Windows cannot replace a chunk that still has an open mmap/handle.
            item_loader = getattr(cache._reader, "_item_loader", None)
            close_open = getattr(item_loader, "_close_open_chunk", None)
            if callable(close_open):
                close_open()
            elif item_loader is not None and hasattr(item_loader, "close"):
                item_loader.close(chunk_i)
            del cache

        for local_i, sample in local_updates.items():
            samples[local_i] = sample

        tmp_dir = tempfile.mkdtemp(prefix="litdata-update-")
        try:
            # Legacy whole-file wrap stored no compression_level; infer from filename.
            compression_level = config.get("compression_level")
            if not compression_level and compression and filename.endswith(f".{compression}.bin"):
                compression_level = "chunk"
            writer = BinaryWriter(
                tmp_dir,
                chunk_size=len(samples),
                compression=compression,
                compression_level=compression_level,
                compression_batch_size=config.get("compression_batch_size"),
                encryption=self._encryption,
                chunk_index=chunk_index,
            )
            writer._rank = rank

            for i, sample in enumerate(samples):
                writer.add_item(i, sample)
            writer.done()

            # Ensure rewritten samples stay schema-compatible with the dataset.
            new_config = writer.get_config()
            if new_config.get("data_format") != config.get("data_format"):
                raise ValueError(
                    "Updated sample is incompatible with the dataset data_format. "
                    f"Expected {config.get('data_format')}, got {new_config.get('data_format')}."
                )

            new_chunk_path = os.path.join(tmp_dir, filename)
            if not os.path.isfile(new_chunk_path):
                # BinaryWriter may have used a slightly different name if compression unset
                produced = [f for f in os.listdir(tmp_dir) if f.startswith("chunk-") and f.endswith(".bin")]
                if len(produced) != 1:
                    raise RuntimeError(f"Expected one rewritten chunk, found {produced} in {tmp_dir}")
                new_chunk_path = os.path.join(tmp_dir, produced[0])
                filename = produced[0]

            dest = os.path.join(self._dir, filename)
            tmp_dest = dest + ".tmp"
            shutil.copyfile(new_chunk_path, tmp_dest)
            try:
                _atomic_replace(tmp_dest, dest)
            except PermissionError:
                # Destination still locked (e.g. another StreamingDataset mmap on Windows).
                # Publish under a new filename and retarget the index entry.
                compression_part = match.group("compression")
                update_token = int(time() * 1000) % 1_000_000_000
                if compression_part:
                    filename = f"chunk-{rank}-{chunk_index}-u{update_token}.{compression_part}.bin"
                else:
                    filename = f"chunk-{rank}-{chunk_index}-u{update_token}.bin"
                dest = os.path.join(self._dir, filename)
                _atomic_replace(tmp_dest, dest)
                old_path = os.path.join(self._dir, chunk_info["filename"])
                with contextlib.suppress(OSError, PermissionError):
                    if old_path != dest and os.path.isfile(old_path):
                        os.remove(old_path)

            new_size = os.path.getsize(dest)
            chunk_info["filename"] = filename
            chunk_info["chunk_bytes"] = new_size
            chunk_info["chunk_size"] = len(samples)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
