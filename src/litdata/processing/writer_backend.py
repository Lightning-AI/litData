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
"""Pluggable LDV2 chunk-writer sink for ``litdata.optimize(..., format='v2')``.

Integrates directly into ``DataProcessor`` / ``DataChunkRecipe`` so ``format='v2'`` shares
100% of ``optimize()``'s multi-worker execution, queues, ``StreamingDataLoader`` inputs,
``batch_size``, ``fast_dev_run``, ``compression``, ``encryption``, ``key_fn``,
``use_checkpoint``, multi-node execution, and destination guards.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import uuid
from typing import Any

from litdata.ldv2.pytree_codec import (
    materialize_ephemeral_paths,
    merge_pytree_specs,
    pack_samples_for_v2,
)
from litdata.ldv2.types import extract_v2_dek_map as _extract_v2_dek_map
from litdata.streaming.resolver import Dir
from litdata.utilities.format import _convert_bytes_to_int

logger = logging.getLogger(__name__)

_V2_STAGING_PREFIX = "staging"
_V2_MANIFEST_SUFFIX = ".manifest.json"
_V2_CHECKPOINT_SUFFIX = ".checkpoint.json"
_DEFAULT_V2_NODE_WAIT_TIMEOUT_S = 3600.0


def _resolve_node_wait_timeout_s(timeout_s: float | None) -> float:
    """Resolve the timeout (seconds) for waiting on multi-node LDV2 peers."""
    if timeout_s is not None:
        return float(timeout_s)
    raw = os.getenv("LITDATA_V2_NODE_WAIT_TIMEOUT_S")
    if raw is not None and raw.strip():
        return float(raw.strip())
    return _DEFAULT_V2_NODE_WAIT_TIMEOUT_S


def _resolve_v2_compression_codec(
    compression: str | None, compression_level: str | None = None
) -> tuple[int, int] | None:
    """Map LitData ``compression`` / ``compression_level`` strings onto Contract 1 ``(codec_id, param)``."""
    if not compression:
        return None
    raw = compression.lower().strip()
    if ":" in raw:
        name, param_str = raw.split(":", 1)
        name = name.strip()
        try:
            explicit_level = int(param_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid compression level in {compression!r}") from exc
    else:
        name = raw
        explicit_level = None

    if name in ("zstd", "gzip"):
        level = explicit_level if explicit_level is not None else 3
        if (
            explicit_level is None
            and compression_level is not None
            and compression_level not in ("chunk", "batch", "sample")
        ):
            with contextlib.suppress(TypeError, ValueError):
                level = int(compression_level)
        return (3, max(1, min(22, level)))  # CODEC_ZSTD = 3
    if name == "lz4":
        return (2, 0)  # CODEC_LZ4 = 2
    if name == "adaptive":
        return (255, 0)  # CODEC_ADAPTIVE = 255
    raise ValueError(
        f"Unsupported compression {compression!r} for format='v2'. "
        "Expected None, 'zstd[:level]', 'lz4', 'adaptive', or 'gzip'."
    )


def _resolve_v2_target(output_dir: Dir, cache_dir: str | None = None) -> Dir:
    """Resolve destination ``Dir`` for LDV2, falling back to ``cache_dir`` when ``output_dir`` is unset."""
    if output_dir.url or output_dir.path:
        return output_dir
    if cache_dir:
        return Dir(path=cache_dir)
    raise ValueError("Neither output_dir nor cache_dir is set for LDV2 output")


def assert_v2_output_dir_ready(
    output_dir: Dir,
    *,
    mode: str | None,
    storage_options: dict[str, Any] | None = None,
) -> None:
    """Verify LDV2 ``output_dir`` matches ``mode`` (mirroring ``_assert_dir_has_index_file``)."""
    if mode in ("overwrite", "append"):
        return
    from litdata.ldv2.repo import DatasetRepo
    from litdata.streaming.backend import is_complete_dataset_dir

    repo = DatasetRepo(output_dir, storage_options=storage_options)
    if repo.is_initialized() or is_complete_dataset_dir(output_dir, storage_options=storage_options):
        raise RuntimeError(
            f"The provided output directory `{output_dir.url or output_dir.path}` already contains an LDV2 dataset. "
            "HINT: If you want to append/overwrite to the existing dataset, pass `mode='append'` or `mode='overwrite'`."
        )


def _staging_prefix(run_id: str) -> str:
    return f"{_V2_STAGING_PREFIX}/{run_id}/"


class V2ChunkSink:
    """Per-worker LDV2 ``.ld2`` chunk writer compatible with ``DataWorkerProcess``.

    Writes ``.ld2`` shards directly to ``Ldv2Store`` (local NVMe or remote object storage) and
    records per-worker staging manifests under ``staging/<run_id>/`` on the same store so both
    single-node and multi-node ``optimize(..., format='v2')`` commit atomically via ``WriterLease``.
    """

    def __init__(
        self,
        *,
        cache_dir: str,
        output_dir: Dir,
        rank: int,
        chunk_size: int | None,
        chunk_bytes: int | str | None,
        compression: str | None = None,
        compression_level: str | None = None,
        compression_batch_size: int | None = None,
        encryption: Any = None,
        storage_options: dict[str, Any] | None = None,
        mode: str | None = None,
        run_id: str | None = None,
        node_rank: int = 0,
        serializers: dict[str, Any] | None = None,
        allow_pickle: bool = False,
        use_checkpoint: bool = False,
        checkpoint_chunks_info: list[dict[str, Any]] | None = None,
        checkpoint_next_index: int | None = None,
        checkpoint_config: dict[str, Any] | None = None,
    ) -> None:
        self._cache_dir = cache_dir
        self._output_dir = output_dir
        self._rank = int(rank)
        self._node_rank = int(node_rank)
        self._mode = mode
        self._run_id = run_id or uuid.uuid4().hex
        self._chunk_size = int(chunk_size) if chunk_size is not None else 100_000
        if chunk_bytes is None:
            self._chunk_bytes = 64 * 1024 * 1024 if chunk_size is None else 0
        elif isinstance(chunk_bytes, str):
            self._chunk_bytes = _convert_bytes_to_int(chunk_bytes)
        else:
            self._chunk_bytes = int(chunk_bytes)
        if compression_level == "sample" or compression_batch_size is not None:
            logger.warning(
                "format='v2' uses columnar framed compression (not v1 per-sample/batched compression); "
                "compression_level=%r / compression_batch_size=%r will be mapped to columnar codecs.",
                compression_level,
                compression_batch_size,
            )
        self._codec_pair = _resolve_v2_compression_codec(compression, compression_level)
        self._dek_map, self._key_id = _extract_v2_dek_map(encryption)
        self._storage_options = dict(storage_options) if storage_options else None
        self._serializers = serializers
        self._allow_pickle = allow_pickle
        self._use_checkpoint = bool(use_checkpoint)

        from litdata.streaming.serializers import _get_serializers

        self._ser_map = _get_serializers(self._serializers, allow_pickle=self._allow_pickle)

        from litdata.ldv2.repo import DatasetRepo, _estimate_row_bytes

        target_dir = _resolve_v2_target(output_dir, cache_dir)
        self._output_dir = target_dir
        self._estimate_row_bytes = _estimate_row_bytes
        self._repo = DatasetRepo(
            target_dir,
            storage_options=self._storage_options,
            dek_map=self._dek_map,
            default_key_id=self._key_id,
        )
        # Fail fast if the destination store lacks conditional-put CAS support before writing chunks.
        self._repo._ensure_cas_verified()
        self._buf: list[Any] = []
        self._est_bytes = 0
        self._col_ids: dict[str, int] | None = None
        self._fixed_col_ids = False
        self._col_ids_grew = False
        self._pytree_spec_json: str | None = None
        if mode == "append" and self._repo.is_initialized():
            base_snap = self._repo.branch("main").snapshot()
            active_cols = base_snap._active_columns_by_name()
            res_map = base_snap._resolution_by_logical_id()
            self._col_ids = {
                name: int(res_map[int(c["logical_column_id"])]["file_local_column_id"])
                for name, c in active_cols.items()
                if int(res_map[int(c["logical_column_id"])]["layer_id"]) == 0
            }
            self._fixed_col_ids = True
            self._pytree_spec_json = base_snap._root.get("schema", {}).get("pytree_spec_json") or "{}"

        self._dir_entries: list[dict[str, Any]] = []
        self._schema_descs: list[dict[str, Any]] | None = None
        self._items_written = 0
        self._base_inputs_done = 0
        if use_checkpoint and checkpoint_chunks_info:
            self._dir_entries = list(checkpoint_chunks_info)
            self._items_written = sum(int(e.get("num_rows", 0)) for e in self._dir_entries)
            self._base_inputs_done = int(checkpoint_next_index or self._items_written)
            if isinstance(checkpoint_config, dict):
                if checkpoint_config.get("schema_descs"):
                    self._schema_descs = list(checkpoint_config["schema_descs"])
                if checkpoint_config.get("pytree_spec_json"):
                    self._pytree_spec_json = str(checkpoint_config["pytree_spec_json"])
                if checkpoint_config.get("col_ids") and self._col_ids is None:
                    self._col_ids = {str(k): int(v) for k, v in checkpoint_config["col_ids"].items()}
                if checkpoint_config.get("col_ids_grew"):
                    self._col_ids_grew = True
        self._last_checkpoint_chunk_count = len(self._dir_entries)

    def _estimate_sample_bytes(self, item: Any) -> int:
        if isinstance(item, dict):
            return self._estimate_row_bytes(item)
        if isinstance(item, (bytes, bytearray, str)):
            return max(len(item), 16)
        if hasattr(item, "nbytes"):
            return max(int(item.nbytes), 16)
        if hasattr(item, "nelement") and hasattr(item, "element_size"):
            return max(int(item.nelement()) * int(item.element_size()), 16)
        return 256

    def _flush_chunk(self) -> None:
        if not self._buf:
            return
        from litdata._rust import require_ldv2_rs
        from litdata.ldv2.repo import _merge_schema_descs
        from litdata.ldv2.types import infer_and_pack_columns

        rs = require_ldv2_rs()

        packed_batch, chunk_pytree_spec = pack_samples_for_v2(
            self._buf,
            serializers=self._serializers,
            allow_pickle=self._allow_pickle,
        )
        self._pytree_spec_json = merge_pytree_specs(self._pytree_spec_json, chunk_pytree_spec)

        if isinstance(packed_batch, dict):
            batch_keys = list(packed_batch.keys())
        else:
            batch_keys = list(dict.fromkeys(k for r in packed_batch for k in r))

        if self._col_ids is None:
            # Deterministic alphabetical column ID assignment across workers when creating a new dataset
            # (PyTree leaf columns `__pt_0`, `__pt_1`, ... keep exact leaf order).
            ordered_keys = batch_keys if all(k.startswith("__pt_") for k in batch_keys) else sorted(batch_keys)
            self._col_ids = {k: i for i, k in enumerate(ordered_keys)}
        elif self._fixed_col_ids:
            expected_keys = set(self._col_ids.keys())
            actual_keys = set(batch_keys)
            extra_keys = sorted(actual_keys - expected_keys)
            missing_keys = sorted(expected_keys - actual_keys)
            if extra_keys or missing_keys:
                parts: list[str] = []
                if extra_keys:
                    parts.append(f"unexpected columns {extra_keys}")
                if missing_keys:
                    parts.append(f"missing required columns {missing_keys}")
                raise ValueError(
                    f"Cannot append samples with incompatible schema ({'; '.join(parts)}); "
                    f"expected columns {sorted(expected_keys)}."
                )
        else:
            for k in sorted(batch_keys):
                if k not in self._col_ids:
                    self._col_ids[k] = len(self._col_ids)
                    self._col_ids_grew = True

        codecs = dict.fromkeys(self._col_ids, self._codec_pair) if self._codec_pair is not None else None
        nrows, rust_cols, sdescs = infer_and_pack_columns(packed_batch, self._col_ids, codecs=codecs)
        self._schema_descs = _merge_schema_descs(self._schema_descs, sdescs)

        chunk_uuid = uuid.uuid4().hex
        w_opts: dict[str, Any] = {"num_rows": nrows, "chunk_uuid_hex": chunk_uuid}
        dek = self._dek_map[self._key_id] if (self._key_id is not None and self._dek_map) else None
        if self._key_id is not None:
            w_opts["key_id"] = self._key_id
        if self._pytree_spec_json and self._pytree_spec_json != "{}":
            w_opts["pytree_spec"] = self._pytree_spec_json

        store = self._repo._get_store()
        chunk_rel = f"chunks/{chunk_uuid[:2]}/{chunk_uuid}.ld2"
        if hasattr(store, "write_and_put_chunk"):
            dir_json = store.write_and_put_chunk(
                chunk_rel, rust_cols, json.dumps(w_opts), dek, async_upload=not store.is_local()
            )
        else:
            c_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
            store.put(chunk_rel, c_bytes, False)
        self._dir_entries.append(json.loads(dir_json))
        self._items_written += nrows
        self._buf.clear()
        self._est_bytes = 0

    def __setitem__(self, index: int, data: Any) -> None:
        self._add_item(index, data)

    def _add_item(self, index: int, data: Any) -> None:
        # Flush BEFORE appending when the buffer already reached chunk_size/chunk_bytes so
        # `save_checkpoint(inputs_done=self._index_counter)` aligns with the exact flushed boundary.
        if self._buf and (
            len(self._buf) >= self._chunk_size or (self._chunk_bytes > 0 and self._est_bytes >= self._chunk_bytes)
        ):
            self._flush_chunk()
        # Eagerly capture any local media file path strings before background downloaded-input cleanup deletes them.
        item = materialize_ephemeral_paths(
            data,
            serializers=self._serializers,
            allow_pickle=self._allow_pickle,
            _ser_map=self._ser_map,
        )
        self._buf.append(item)
        self._est_bytes += self._estimate_sample_bytes(item)

    def _write_staging_manifest(self, *, suffix: str = _V2_MANIFEST_SUFFIX, inputs_done: int | None = None) -> None:
        payload: dict[str, Any] = {
            "node_rank": self._node_rank,
            "rank": self._rank,
            "dir_entries": self._dir_entries,
            "schema_descs": self._schema_descs or [],
            "pytree_spec_json": self._pytree_spec_json,
            "col_ids": self._col_ids or {},
            "col_ids_grew": self._col_ids_grew,
            "codec_pair": list(self._codec_pair) if self._codec_pair is not None else None,
        }
        if inputs_done is not None:
            payload["inputs_done"] = int(inputs_done)
        rel_key = f"{_staging_prefix(self._run_id)}node-{self._node_rank:04d}-worker-{self._rank:06d}{suffix}"
        self._repo._get_store().put(rel_key, json.dumps(payload).encode("utf-8"), False)

    def save_checkpoint(self, checkpoint_dir: str = ".checkpoints", inputs_done: int | None = None) -> str | None:
        """Persist worker checkpoint state whenever a new ``.ld2`` chunk has been flushed."""
        if len(self._dir_entries) == self._last_checkpoint_chunk_count:
            return None
        resolved_inputs = self._items_written if inputs_done is None else (self._base_inputs_done + int(inputs_done))
        payload = {
            "chunks": self._dir_entries,
            "config": {
                "schema_descs": self._schema_descs or [],
                "pytree_spec_json": self._pytree_spec_json,
                "col_ids": self._col_ids or {},
                "col_ids_grew": self._col_ids_grew,
                "codec_pair": list(self._codec_pair) if self._codec_pair is not None else None,
            },
            "inputs_done": resolved_inputs,
            "samples_written": self._items_written,
            "next_chunk_index": len(self._dir_entries),
            "done_till_index": resolved_inputs,
        }
        rel_key = f"{checkpoint_dir.strip('/')}/checkpoint-{self._rank}.json"
        store = self._repo._get_store()
        if hasattr(store, "flush_uploads"):
            store.flush_uploads()
        store.put(rel_key, json.dumps(payload).encode("utf-8"), False)
        self._write_staging_manifest(suffix=_V2_CHECKPOINT_SUFFIX, inputs_done=resolved_inputs)
        self._last_checkpoint_chunk_count = len(self._dir_entries)
        return None

    def done(self) -> list[str]:
        self._flush_chunk()
        store = self._repo._get_store()
        if hasattr(store, "flush_uploads"):
            store.flush_uploads()
        self._write_staging_manifest(suffix=_V2_MANIFEST_SUFFIX)
        # Chunks & manifests were written directly to Ldv2Store (local or cloud); no v1 uploader work.
        return []


def _reconcile_worker_manifests(
    manifests: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, list[dict[str, Any]]]:
    """Deterministically order worker manifests and reconcile schemas & ``pytree_spec_json``."""
    from litdata.ldv2.repo import _merge_schema_descs

    manifests.sort(key=lambda m: (int(m.get("node_rank", 0)), int(m.get("rank", 0))))
    all_entries: list[dict[str, Any]] = []
    merged_schemas: list[dict[str, Any]] | None = None
    merged_pytree: str | None = None
    non_empty_manifests: list[dict[str, Any]] = []
    for m in manifests:
        entries = m.get("dir_entries") or []
        if not entries:
            continue
        non_empty_manifests.append(m)
        all_entries.extend(entries)
        sdescs = m.get("schema_descs") or []
        if sdescs:
            merged_schemas = _merge_schema_descs(merged_schemas, sdescs)
        merged_pytree = merge_pytree_specs(merged_pytree, m.get("pytree_spec_json"))
    return all_entries, merged_schemas or [], merged_pytree or "{}", non_empty_manifests


def _canonicalize_worker_chunks(
    *,
    manifests: list[dict[str, Any]],
    merged_schemas: list[dict[str, Any]],
    repo: Any,
    key_id: int | None,
    base_col_ids: dict[str, int] | None = None,
    merged_pytree: str = "{}",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ensure every worker `.ld2` chunk uses identical canonical ``file_local_column_id``s & columns.

    Fast path (homogeneous schema across workers): zero I/O, returns unchanged.
    Divergent path (heterogeneous dict keys discovered in different orders across workers, or a
    worker whose schema grew mid-run): rewrites only the chunks whose physical column IDs or
    column set diverge from the canonical schema, preserving codecs and ``pytree_spec``.
    """
    from litdata._rust import require_ldv2_rs
    from litdata.ldv2.types import COL_SCHEMA_FLAG_NULLABLE, decode_rust_column, infer_and_pack_columns

    # Build canonical column name -> file_local_column_id mapping.
    canonical_col_ids: dict[str, int] = dict(base_col_ids) if base_col_ids else {}
    next_id = (max(canonical_col_ids.values()) + 1) if canonical_col_ids else 0
    schema_names = [sd["name"] for sd in merged_schemas]
    ordered_names = schema_names if all(n.startswith("__pt_") for n in schema_names) else sorted(schema_names)
    for name in ordered_names:
        if name not in canonical_col_ids:
            canonical_col_ids[name] = next_id
            next_id += 1

    # Normalize merged_schemas to carry the canonical logical_column_id for every column.
    norm_schemas: list[dict[str, Any]] = []
    schema_by_name: dict[str, dict[str, Any]] = {}
    for sd in merged_schemas:
        c = dict(sd)
        c["logical_column_id"] = canonical_col_ids[c["name"]]
        norm_schemas.append(c)
        schema_by_name[c["name"]] = c

    # Fast check: did every worker already write every canonical column with the exact canonical ID?
    canonical_set = set(canonical_col_ids.keys())
    needs_rewrite = False
    for m in manifests:
        w_col_ids = {str(k): int(v) for k, v in (m.get("col_ids") or {}).items()}
        if not w_col_ids:
            # Older staging manifest without explicit col_ids: derive from schema_descs.
            w_col_ids = {sd["name"]: int(sd["logical_column_id"]) for sd in (m.get("schema_descs") or [])}
        if (
            m.get("col_ids_grew", False)
            or set(w_col_ids.keys()) != canonical_set
            or any(w_col_ids.get(k) != v for k, v in canonical_col_ids.items())
        ):
            needs_rewrite = True
            break

    if not needs_rewrite:
        all_entries: list[dict[str, Any]] = []
        for m in manifests:
            all_entries.extend(m.get("dir_entries") or [])
        return all_entries, norm_schemas

    # Rewrite only chunks belonging to workers whose physical column IDs or column set diverge.
    rs = require_ldv2_rs()
    store = repo._get_store()
    dek = repo._dek_map.get(key_id) if (key_id is not None and repo._dek_map) else None
    all_out_entries: list[dict[str, Any]] = []

    for m in manifests:
        entries = list(m.get("dir_entries") or [])
        w_col_ids = {str(k): int(v) for k, v in (m.get("col_ids") or {}).items()}
        if not w_col_ids:
            w_col_ids = {sd["name"]: int(sd["logical_column_id"]) for sd in (m.get("schema_descs") or [])}
        worker_matches = (
            not m.get("col_ids_grew", False)
            and set(w_col_ids.keys()) == canonical_set
            and all(w_col_ids.get(k) == v for k, v in canonical_col_ids.items())
        )
        if worker_matches:
            all_out_entries.extend(entries)
            continue

        raw_codec_pair = m.get("codec_pair")
        manifest_codec: tuple[int, int] | None = (
            (int(raw_codec_pair[0]), int(raw_codec_pair[1]))
            if isinstance(raw_codec_pair, (list, tuple)) and len(raw_codec_pair) == 2
            else None
        )

        for ent in entries:
            old_hex = str(ent["chunk_uuid_hex"])
            old_rel = f"chunks/{old_hex[:2]}/{old_hex}.ld2"
            raw_bytes, _ = store.get(old_rel)
            reader = rs.ChunkReaderV2.from_bytes(raw_bytes, repo._dek_map, repo._require_encryption)
            present_names = list(reader.column_names())
            id_to_name = {int(cid): name for cid, name in reader.column_id_to_name().items()}
            phys_map = {name: cid for cid, name in id_to_name.items()}
            if set(present_names) == canonical_set and all(phys_map.get(k) == v for k, v in canonical_col_ids.items()):
                all_out_entries.append(ent)
                continue

            nrows = int(reader.num_rows())
            raw_cols = reader.read_columns(present_names) if present_names else []
            col_data: dict[str, Any] = {}
            for cname, rcol in zip(present_names, raw_cols):
                sd = schema_by_name[cname]
                col_data[cname] = decode_rust_column(rcol, int(sd["logical_type_id"]), int(sd["elem_dtype_id"]))
            for cname in canonical_col_ids:
                if cname not in col_data:
                    col_data[cname] = [None] * nrows
                    schema_by_name[cname]["flags"] = int(schema_by_name[cname]["flags"]) | COL_SCHEMA_FLAG_NULLABLE

            # Preserve per-column compression codecs from existing spans (falling back to manifest codec).
            codecs: dict[str, tuple[int, int]] = {}
            fallback_codec = manifest_codec
            for sp in ent.get("spans") or []:
                sp_id = int(sp.get("id", -1))
                sp_codec = (int(sp.get("codec_id", 0)), int(sp.get("codec_param", 0)))
                cname_sp = id_to_name.get(sp_id)
                if cname_sp is not None and sp_codec[0] != 0:
                    codecs[cname_sp] = sp_codec
                    if fallback_codec is None:
                        fallback_codec = sp_codec
            if fallback_codec is not None:
                for cname in canonical_col_ids:
                    codecs.setdefault(cname, fallback_codec)

            _, packed_cols, _ = infer_and_pack_columns(col_data, canonical_col_ids, codecs=codecs or None)
            new_uuid = uuid.uuid4().hex
            w_opts: dict[str, Any] = {"num_rows": nrows, "chunk_uuid_hex": new_uuid}
            if key_id is not None:
                w_opts["key_id"] = key_id
            if merged_pytree and merged_pytree != "{}":
                w_opts["pytree_spec"] = merged_pytree
            c_bytes, dir_json = rs.ldv2_write_chunk(packed_cols, json.dumps(w_opts), dek)
            store.put(f"chunks/{new_uuid[:2]}/{new_uuid}.ld2", c_bytes, False)
            all_out_entries.append(json.loads(dir_json))
            with contextlib.suppress(OSError, FileNotFoundError):
                store.delete(old_rel)

    return all_out_entries, norm_schemas


def cleanup_v2_staging(
    *,
    output_dir: Dir,
    cache_dir: str | None = None,
    run_id: str,
    storage_options: dict[str, Any] | None = None,
    node_rank: int | None = None,
) -> None:
    """Clear stale LDV2 staging artifacts under ``staging/<run_id>/`` before a fresh run starts.

    When ``node_rank`` is set, only removes artifacts owned by that node
    (``staging/<run_id>/node-{node_rank:04d}-*`` and ``staging/<run_id>/node-{node_rank:04d}.ready``)
    so concurrent peer nodes in multi-node runs never wipe each other's files.
    """
    from litdata.ldv2.repo import DatasetRepo

    target_dir = _resolve_v2_target(output_dir, cache_dir)
    repo = DatasetRepo(target_dir, storage_options=storage_options)
    store = repo._get_store()
    prefix = _staging_prefix(run_id)
    try:
        listed = json.loads(store.list_prefix(prefix))
    except FileNotFoundError:
        return
    keys = [str(it["path"]) for it in listed if it.get("path")]
    if node_rank is not None:
        nr = int(node_rank)
        node_worker_prefix = f"{prefix}node-{nr:04d}-"
        node_ready_key = f"{prefix}node-{nr:04d}.ready"
        keys = [k for k in keys if k.startswith(node_worker_prefix) or k == node_ready_key]
    if not keys:
        return
    if len(keys) > 1 and hasattr(store, "delete_many"):
        with contextlib.suppress(OSError, FileNotFoundError):
            store.delete_many(keys, 32)
    else:
        for rel_key in keys:
            with contextlib.suppress(OSError, FileNotFoundError):
                store.delete(rel_key)
    if node_rank is None and store.is_local() and target_dir.path:
        with contextlib.suppress(OSError):
            os.rmdir(os.path.join(target_dir.path, prefix.rstrip("/")))


def mark_v2_node_ready(
    *,
    output_dir: Dir,
    node_rank: int,
    run_id: str,
    storage_options: dict[str, Any] | None = None,
) -> None:
    """Publish a per-node completion sentinel on ``Ldv2Store`` for multi-node ``optimize(..., format='v2')``."""
    from litdata.ldv2.repo import DatasetRepo

    repo = DatasetRepo(output_dir, storage_options=storage_options)
    rel_key = f"{_staging_prefix(run_id)}node-{int(node_rank):04d}.ready"
    repo._get_store().put(rel_key, json.dumps({"node_rank": int(node_rank)}).encode("utf-8"), False)


def wait_for_v2_nodes(
    *,
    output_dir: Dir,
    num_nodes: int,
    run_id: str,
    storage_options: dict[str, Any] | None = None,
    poll_interval_s: float = 1.0,
    timeout_s: float | None = None,
) -> None:
    """Wait until all ``num_nodes`` have published their LDV2 staging ready sentinel."""
    import time

    from litdata.ldv2.repo import DatasetRepo

    eff_timeout = _resolve_node_wait_timeout_s(timeout_s)
    deadline = (time.monotonic() + eff_timeout) if eff_timeout > 0 else None
    repo = DatasetRepo(output_dir, storage_options=storage_options)
    store = repo._get_store()
    expected = {f"{_staging_prefix(run_id)}node-{nr:04d}.ready" for nr in range(num_nodes)}
    while True:
        listed = json.loads(store.list_prefix(_staging_prefix(run_id)))
        found = {it["path"] for it in listed if it["path"].endswith(".ready")}
        if expected.issubset(found):
            break
        if deadline is not None and time.monotonic() >= deadline:
            missing = sorted(expected - found)
            raise TimeoutError(
                f"Timed out after {eff_timeout:.1f}s waiting for LDV2 peer nodes "
                f"(run_id={run_id!r}); missing ready sentinels: {missing}."
            )
        time.sleep(poll_interval_s)


def _select_worker_staging_keys(manifest_keys: list[str], checkpoint_keys: list[str]) -> list[str]:
    """Select one staging file per ``(node_rank, worker_rank)``, preferring final manifests over checkpoints."""
    by_worker: dict[str, str] = {}
    for k in checkpoint_keys:
        stem = k[: -len(_V2_CHECKPOINT_SUFFIX)]
        by_worker[stem] = k
    for k in manifest_keys:
        stem = k[: -len(_V2_MANIFEST_SUFFIX)]
        by_worker[stem] = k
    return sorted(by_worker.values())


def finalize_v2_dataset(
    *,
    output_dir: Dir,
    cache_dir: str,
    mode: str | None,
    storage_options: dict[str, Any] | None = None,
    encryption: Any = None,
    run_id: str | None = None,
    message: str = "",
) -> dict[str, Any]:
    """Commit all staged worker `.ld2` shards atomically into an LDV2 Snapshot on ``main``."""
    target_dir = _resolve_v2_target(output_dir, cache_dir)
    from litdata.ldv2.repo import DatasetRepo

    dek_map, key_id = _extract_v2_dek_map(encryption)
    repo = DatasetRepo(
        target_dir,
        storage_options=storage_options,
        dek_map=dek_map,
        default_key_id=key_id,
    )
    store = repo._get_store()

    prefix = _staging_prefix(run_id) if run_id else f"{_V2_STAGING_PREFIX}/"
    listed = json.loads(store.list_prefix(prefix))
    found_run_ids: list[str] = []
    if run_id is None:
        found_run_ids = sorted(
            {
                parts[1]
                for it in listed
                for parts in (str(it["path"]).split("/"),)
                if len(parts) >= 3 and parts[0] == _V2_STAGING_PREFIX and parts[1]
            }
        )
        if len(found_run_ids) > 1:
            raise RuntimeError(
                f"Ambiguous LDV2 staging directory under `{target_dir.url or target_dir.path}`: "
                f"found multiple run_ids {found_run_ids}. Pass an explicit `run_id` or remove stale "
                f"`{_V2_STAGING_PREFIX}/<run_id>/` directories."
            )
    manifest_keys = sorted(it["path"] for it in listed if it["path"].endswith(_V2_MANIFEST_SUFFIX))
    checkpoint_keys = sorted(it["path"] for it in listed if it["path"].endswith(_V2_CHECKPOINT_SUFFIX))
    ready_keys = sorted(it["path"] for it in listed if it["path"].endswith(".ready"))
    source_keys = _select_worker_staging_keys(manifest_keys, checkpoint_keys)

    manifests: list[dict[str, Any]] = []
    if len(source_keys) > 1 and hasattr(store, "get_many"):
        raw_blobs = store.get_many(source_keys, 32)
        for raw in raw_blobs:
            manifests.append(json.loads(raw.decode("utf-8")))
    else:
        for rel_key in source_keys:
            raw, _ = store.get(rel_key)
            manifests.append(json.loads(raw.decode("utf-8")))

    all_entries, merged_schemas, merged_pytree, non_empty_manifests = _reconcile_worker_manifests(manifests)

    def _cleanup_staging() -> None:
        all_del = manifest_keys + checkpoint_keys + ready_keys
        if len(all_del) > 1 and hasattr(store, "delete_many"):
            with contextlib.suppress(OSError, FileNotFoundError):
                store.delete_many(all_del, 32)
        else:
            for rel_key in all_del:
                with contextlib.suppress(OSError, FileNotFoundError):
                    store.delete(rel_key)
        if store.is_local() and target_dir.path:
            dirs_to_rmdir: list[str] = []
            if run_id:
                dirs_to_rmdir.append(_staging_prefix(run_id).rstrip("/"))
            else:
                dirs_to_rmdir.extend(_staging_prefix(rid).rstrip("/") for rid in found_run_ids)
            dirs_to_rmdir.append(_V2_STAGING_PREFIX)
            for rel_d in dirs_to_rmdir:
                with contextlib.suppress(OSError):
                    os.rmdir(os.path.join(target_dir.path, rel_d))

    if not all_entries:
        _cleanup_staging()
        return {"size": 0, "num_bytes": 0, "num_chunks": 0, "snapshot_id": None}

    base_col_ids: dict[str, int] | None = None
    if mode == "append" and repo.is_initialized():
        base_snap = repo.branch("main").snapshot()
        active_cols = base_snap._active_columns_by_name()
        res_map = base_snap._resolution_by_logical_id()
        base_col_ids = {
            name: int(res_map[int(c["logical_column_id"])]["file_local_column_id"])
            for name, c in active_cols.items()
            if int(res_map[int(c["logical_column_id"])]["layer_id"]) == 0
        }

    all_entries, merged_schemas = _canonicalize_worker_chunks(
        manifests=non_empty_manifests,
        merged_schemas=merged_schemas,
        repo=repo,
        key_id=key_id,
        base_col_ids=base_col_ids,
        merged_pytree=merged_pytree,
    )

    if mode == "append" and repo.is_initialized():
        snap = repo.branch("main").append_prewritten_chunks(
            all_entries,
            merged_schemas,
            message=message or "litdata.optimize append",
            key_id=key_id,
            pytree_spec_json=merged_pytree,
        )
    else:
        commit_mode = "overwrite" if mode == "overwrite" else "create"
        snap = repo.commit_prewritten_chunks(
            all_entries,
            merged_schemas,
            branch="main",
            mode=commit_mode,
            message=message or "litdata.optimize",
            key_id=key_id,
            pytree_spec_json=merged_pytree,
        )
        if commit_mode == "overwrite":
            # Remove any stale v1 index.json so downstream tools never read outdated v1 metadata.
            with contextlib.suppress(OSError, FileNotFoundError):
                store.delete("index.json")

    # Delete staging manifests/checkpoints/ready markers ONLY after snapshot commit succeeds.
    _cleanup_staging()

    return {
        "size": snap.total_rows,
        "num_bytes": snap.total_bytes,
        "num_chunks": snap.total_chunks,
        "snapshot_id": snap.id,
    }


__all__ = [
    "V2ChunkSink",
    "assert_v2_output_dir_ready",
    "cleanup_v2_staging",
    "finalize_v2_dataset",
    "mark_v2_node_ready",
    "wait_for_v2_nodes",
]
