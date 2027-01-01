# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""LDV2 Repository root handle (``DatasetRepo``) and backward-compatible re-exports."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
import uuid
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from litdata.ldv2.stream import Ldv2StreamingDataset

import numpy as np

from litdata.ldv2._helpers import (
    _ZERO_HASH_HEX,
    DiffReport,
    VerifyReport,
    _build_ref_json,
    _estimate_row_bytes,
    _hex_to_uuid_list,
    _make_snapshot_id,
    _merge_group_layouts_json,
    _merge_schema_descs,
    _now_unix_ms,
    _uuid_list_to_hex,
    _validate_ref_doc,
    rs,
)
from litdata.ldv2._ingest import _merge_ingest_codec, normalize_ingest_source, parse_byte_size, parse_compression
from litdata.ldv2.branch import Branch, BranchView, Transaction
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
)
from litdata.ldv2.gc import GcReport, run_gc
from litdata.ldv2.leases import ReaderLease, WriterLease
from litdata.ldv2.merge import _compute_three_way_merge
from litdata.ldv2.snapshot import DatasetView, Snapshot, SnapshotView, Tag
from litdata.ldv2.stream import (
    Ldv2FastWorkerIter,
    Ldv2SharedPlan,
    _build_ldv2_streaming_dataset_cls,
    _ldv2_chunk_rows,
    _ldv2_compute_worker_slices,
    _ldv2_shard_order,
    build_ldv2_canonical_visits,
)
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_TOMBSTONED,
    FLAG_SPARSE_PATCH,
    SNAPSHOT_ID_RE,
    TYPE_FIXED_TENSOR,
    TYPE_VAR_TENSOR,
    ColumnExpr,
    Schema,
    extract_v2_dek_map,
    infer_and_pack_columns,
    parse_ref_expr,
    validate_ref_name,
)
from litdata.utilities.uri import CLOUD_SCHEMES as _CLOUD_SCHEMES
from litdata.utilities.uri import normalize_local_uri as _normalize_local_uri
from litdata.utilities.uri import resolve_teamspace_uri

_LOGGER = logging.getLogger(__name__)
_UNSET: Any = object()
RefLike = str | Snapshot | Branch | Tag

_REPO_LOCK_INIT_GUARD = threading.Lock()


def _reset_repo_fork_guard() -> None:
    global _REPO_LOCK_INIT_GUARD
    _REPO_LOCK_INIT_GUARD = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_repo_fork_guard)


class DatasetRepo:
    """Lazy handle to a versioned LDV2 dataset repository (zero `__init__` network I/O!).

    Backed directly by Rust `_litdata_rs.Ldv2Store` (`object_store` for S3/R2/GCS/Azure/HTTP/Memory
    and hardened POSIX `flock`/`fsync`/NFS-guard locally).
    """

    def __init__(
        self,
        uri: str | Any,
        *,
        branch: str = "main",
        storage_options: dict[str, str] | None = None,
        dek_map: dict[int, bytes] | None = None,
        default_key_id: int | None = None,
        encryption: Any = None,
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
        self._active_branch_name: str = validate_ref_name(branch, kind="branch")

        eff_dek_map = dict(dek_map) if dek_map else None
        eff_default_key_id = default_key_id
        if eff_dek_map is None and encryption is not None:
            ext_map, ext_kid = extract_v2_dek_map(encryption)
            eff_dek_map = ext_map
            if eff_default_key_id is None:
                eff_default_key_id = ext_kid
        self._dek_map = eff_dek_map
        self._default_key_id = eff_default_key_id
        self._require_encryption = (
            bool(require_encryption) if require_encryption is not None else (self._dek_map is not None)
        )
        self._cache_dir = cache_dir
        self._cache_block_size = cache_block_size
        self._cache_max_bytes = cache_max_bytes
        self._allow_unsafe_local_fs = allow_unsafe_local_fs
        self._single_writer = single_writer

        # Lazily created per-PID & thread-safe so DatasetRepo is 100% fork- and free-threading-safe!
        # Single atomic tuple `(store, refresh_at, hard_expiry)` eliminates torn lock-free reads.
        self._store_state: tuple[Any, float | None, float | None] = (None, None, None)
        self._store_pid: int | None = os.getpid()
        self._store_lock: Any = threading.RLock()
        self._cas_verified = False
        self._live_snapshots: weakref.WeakValueDictionary[int, Snapshot] = weakref.WeakValueDictionary()
        self._live_snapshots_lock: Any = threading.RLock()
        self._decoded_page_cache: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._decoded_page_cache_lock: Any = threading.RLock()

    _MAX_DECODED_PAGE_CACHE = 1024

    @classmethod
    def create(
        cls,
        uri: str | Any,
        data: Any = None,
        *,
        fn: Callable[[Any], Any] | None = None,
        branch: str = "main",
        mode: str = "create",
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        num_workers: int = 1,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        column_types: dict[str, Any] | None = None,
        storage_options: dict[str, str] | None = None,
        dek_map: dict[int, bytes] | None = None,
        default_key_id: int | None = None,
        encryption: Any = None,
        require_encryption: bool | None = None,
        cache_dir: str | None = None,
        cache_block_size: int | None = None,
        cache_max_bytes: int | None = None,
        allow_unsafe_local_fs: bool = False,
        single_writer: bool = False,
    ) -> DatasetRepo:
        """Create a new LDV2 dataset repository (optionally ingesting ``data`` in one call)."""
        repo = cls(
            uri,
            branch=branch,
            storage_options=storage_options,
            dek_map=dek_map,
            default_key_id=default_key_id,
            encryption=encryption,
            require_encryption=require_encryption,
            cache_dir=cache_dir,
            cache_block_size=cache_block_size,
            cache_max_bytes=cache_max_bytes,
            allow_unsafe_local_fs=allow_unsafe_local_fs,
            single_writer=single_writer,
        )
        if data is None:
            repo.write(
                [],
                branch=branch,
                mode=mode,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                compression=compression,
                num_workers=num_workers,
                codecs=codecs,
                message=message or "Initialize empty repository",
                author=author,
                metadata=metadata,
                key_id=key_id,
                columnar_batches=False,
                column_types=column_types,
            )
        else:
            repo.write(
                data,
                fn=fn,
                branch=branch,
                mode=mode,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                compression=compression,
                num_workers=num_workers,
                codecs=codecs,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
                columnar_batches=columnar_batches,
                column_types=column_types,
            )
        return repo

    @classmethod
    def open_or_create(
        cls,
        uri: str | Any,
        data: Any = None,
        *,
        fn: Callable[[Any], Any] | None = None,
        branch: str = "main",
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        num_workers: int = 1,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        column_types: dict[str, Any] | None = None,
        storage_options: dict[str, str] | None = None,
        dek_map: dict[int, bytes] | None = None,
        default_key_id: int | None = None,
        encryption: Any = None,
        require_encryption: bool | None = None,
        cache_dir: str | None = None,
        cache_block_size: int | None = None,
        cache_max_bytes: int | None = None,
        allow_unsafe_local_fs: bool = False,
        single_writer: bool = False,
    ) -> DatasetRepo:
        """Open an existing LDV2 repository at ``uri`` or atomically initialize a new one.

        If ``branch`` already exists at ``uri``, it is opened untouched (``data`` is not re-ingested).
        Otherwise a new repository is created (empty when ``data is None``, or seeded with ``data``).
        Concurrent ``open_or_create`` callers race safely via CAS.
        """
        open_kwargs: dict[str, Any] = {
            "branch": branch,
            "storage_options": storage_options,
            "dek_map": dek_map,
            "default_key_id": default_key_id,
            "encryption": encryption,
            "require_encryption": require_encryption,
            "cache_dir": cache_dir,
            "cache_block_size": cache_block_size,
            "cache_max_bytes": cache_max_bytes,
            "allow_unsafe_local_fs": allow_unsafe_local_fs,
            "single_writer": single_writer,
        }
        try:
            return cls.open(uri, **open_kwargs)
        except (BranchNotFoundError, FileNotFoundError):
            pass
        try:
            return cls.create(
                uri,
                data,
                fn=fn,
                mode="create",
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                compression=compression,
                num_workers=num_workers,
                codecs=codecs,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
                columnar_batches=columnar_batches,
                column_types=column_types,
                **open_kwargs,
            )
        except BranchExistsError:
            return cls.open(uri, **open_kwargs)

    @classmethod
    def open(
        cls,
        uri: str | Any,
        *,
        branch: str = "main",
        storage_options: dict[str, str] | None = None,
        dek_map: dict[int, bytes] | None = None,
        default_key_id: int | None = None,
        encryption: Any = None,
        require_encryption: bool | None = None,
        cache_dir: str | None = None,
        cache_block_size: int | None = None,
        cache_max_bytes: int | None = None,
        allow_unsafe_local_fs: bool = False,
        single_writer: bool = False,
    ) -> DatasetRepo:
        """Open an existing LDV2 dataset repository and verify that ``branch`` exists."""
        repo = cls(
            uri,
            branch=branch,
            storage_options=storage_options,
            dek_map=dek_map,
            default_key_id=default_key_id,
            encryption=encryption,
            require_encryption=require_encryption,
            cache_dir=cache_dir,
            cache_block_size=cache_block_size,
            cache_max_bytes=cache_max_bytes,
            allow_unsafe_local_fs=allow_unsafe_local_fs,
            single_writer=single_writer,
        )
        repo.branch(branch)
        return repo

    def _resolve_input_uri(self, uri: Any) -> str:
        """Resolve Lightning `/teamspace/...` mounts or `Dir` objects to direct cloud URIs."""
        if isinstance(uri, str):
            uri = uri.strip()
        resolved_uri, dc_id = resolve_teamspace_uri(uri)
        if isinstance(resolved_uri, str):
            resolved_uri = resolved_uri.strip()
        if dc_id and not self._data_connection_id:
            self._data_connection_id = dc_id
        return resolved_uri

    def _build_store_options(self, *, force_refresh: bool = False) -> tuple[dict[str, str], float | None, float | None]:
        raw_opts = dict(self._storage_options)
        # Unwrap boto3/fsspec-style `client_kwargs` and translate boto3 keys
        # (`endpoint_url`, `region_name`) into `object_store` keys so the same
        # `storage_options` dict works identically for LitData v1 and LDV2.
        client_kwargs = raw_opts.pop("client_kwargs", None)
        if isinstance(client_kwargs, dict):
            for ck, cv in client_kwargs.items():
                raw_opts.setdefault(ck, cv)
        if "endpoint_url" in raw_opts:
            ep_val = raw_opts.pop("endpoint_url")
            if ep_val is not None:
                raw_opts.setdefault("endpoint", ep_val)
        if "region_name" in raw_opts:
            reg_val = raw_opts.pop("region_name")
            if reg_val is not None:
                raw_opts.setdefault("region", reg_val)
        for boto_only in ("config", "verify", "use_ssl", "api_version", "profile_name", "data_connection_id"):
            raw_opts.pop(boto_only, None)

        opts: dict[str, str] = {str(k): str(v) for k, v in raw_opts.items() if v is not None}
        if "endpoint" in opts:
            ep_s = opts["endpoint"]
            if "amazonaws.com" not in ep_s:
                opts.setdefault("virtual_hosted_style_request", "false")
            if ep_s.startswith("http://"):
                opts.setdefault("allow_http", "true")
        if self._data_connection_id:
            from litdata.streaming.client import get_lightning_bucket_credentials

            _, cur_refresh_at, _ = self._store_state
            eff_force = force_refresh or (cur_refresh_at is not None and time.monotonic() >= cur_refresh_at)
            creds, refresh_at, hard_expiry = get_lightning_bucket_credentials(
                self._data_connection_id, force_refresh=eff_force
            )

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
            return opts, refresh_at, hard_expiry

        if (
            self.uri.startswith(("s3://", "r2://"))
            and "aws_access_key_id" not in opts
            and "aws_skip_signature" not in opts
            and not os.environ.get("AWS_ACCESS_KEY_ID")
            and not os.environ.get("R2_ACCESS_KEY_ID")
        ):
            boto_refresh_at: float | None = None
            boto_hard_expiry: float | None = None
            with contextlib.suppress(Exception):
                from datetime import datetime, timezone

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
                            now_mono = time.monotonic()
                            expiry_dt = getattr(bcreds, "_expiry_time", None)
                            if isinstance(expiry_dt, datetime):
                                exp_utc = (
                                    expiry_dt.replace(tzinfo=timezone.utc)
                                    if expiry_dt.tzinfo is None
                                    else expiry_dt.astimezone(timezone.utc)
                                )
                                ttl = (exp_utc - datetime.now(timezone.utc)).total_seconds()
                                boto_hard_expiry = now_mono + max(0.0, ttl)
                                if ttl > 330.0:
                                    boto_refresh_at = now_mono + ttl - 300.0
                                elif ttl > 10.0:
                                    boto_refresh_at = now_mono + ttl * 0.5
                                else:
                                    boto_refresh_at = now_mono + 5.0
                            else:
                                # Temporary STS session token without exposed expiry: refresh periodically.
                                boto_refresh_at = now_mono + 900.0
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
            return opts, boto_refresh_at, boto_hard_expiry
        return opts, None, None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_store_state"] = (None, None, None)
        state["_store_pid"] = None
        state["_store_lock"] = None
        state["_live_snapshots"] = None
        state["_live_snapshots_lock"] = None
        state["_decoded_page_cache"] = None
        state["_decoded_page_cache_lock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._store_state = (None, None, None)
        self._store_pid = os.getpid()
        self._store_lock = threading.RLock()
        self._live_snapshots = weakref.WeakValueDictionary()
        self._live_snapshots_lock = threading.RLock()
        self._decoded_page_cache = OrderedDict()
        self._decoded_page_cache_lock = threading.RLock()

    def _ensure_fork_safe_locks(self) -> None:
        pid = os.getpid()
        if (
            self._store_pid == pid
            and self._store_lock is not None
            and self._live_snapshots_lock is not None
            and self._live_snapshots is not None
            and self._decoded_page_cache_lock is not None
            and self._decoded_page_cache is not None
        ):
            return
        with _REPO_LOCK_INIT_GUARD:
            if (
                self._store_pid != pid
                or self._store_lock is None
                or self._live_snapshots_lock is None
                or self._live_snapshots is None
                or self._decoded_page_cache_lock is None
                or self._decoded_page_cache is None
            ):
                # Post-fork child or unpickled handle: allocate fresh locks so we never deadlock on a
                # parent-held mutex and synchronize concurrent post-fork threads via `_REPO_LOCK_INIT_GUARD`.
                self._store_lock = threading.RLock()
                self._store_state = (None, None, None)
                self._live_snapshots = weakref.WeakValueDictionary()
                self._live_snapshots_lock = threading.RLock()
                self._decoded_page_cache = OrderedDict()
                self._decoded_page_cache_lock = threading.RLock()
                self._store_pid = pid

    def _get_cached_page(self, key: tuple[str, ...]) -> Any:
        self._ensure_fork_safe_locks()
        with self._decoded_page_cache_lock:
            val = self._decoded_page_cache.get(key)
            if val is not None:
                self._decoded_page_cache.move_to_end(key)
            return val

    def _put_cached_page(self, key: tuple[str, ...], val: Any) -> Any:
        self._ensure_fork_safe_locks()
        with self._decoded_page_cache_lock:
            existing = self._decoded_page_cache.get(key)
            if existing is not None:
                self._decoded_page_cache.move_to_end(key)
                return existing
            self._decoded_page_cache[key] = val
            while len(self._decoded_page_cache) > self._MAX_DECODED_PAGE_CACHE:
                self._decoded_page_cache.popitem(last=False)
            return val

    def _register_snapshot(self, snap: Snapshot) -> None:
        self._ensure_fork_safe_locks()
        lock = self._live_snapshots_lock
        live = self._live_snapshots
        with lock:
            live[id(snap)] = snap

    def close_open_readers(self) -> None:
        """Close cached local chunk readers held by live snapshots opened from this repo."""
        self._ensure_fork_safe_locks()
        lock = self._live_snapshots_lock
        live = self._live_snapshots
        with lock:
            snaps = list(live.values())
        for snap in snaps:
            with contextlib.suppress(Exception):
                snap.close()

    def _get_store(self) -> Any:
        self._ensure_fork_safe_locks()
        pid = os.getpid()

        now_mono = time.monotonic()
        store, refresh_at, _ = self._store_state
        if store is not None and (refresh_at is None or now_mono < refresh_at):
            return store

        with self._store_lock:
            now_mono = time.monotonic()
            store, refresh_at, hard_expiry = self._store_state
            needs_refresh = refresh_at is not None and now_mono >= refresh_at
            if store is not None and not needs_refresh:
                return store
            try:
                store_opts, new_refresh_at, new_hard_expiry = self._build_store_options(force_refresh=needs_refresh)
                new_store = rs.Ldv2Store(
                    self.uri,
                    storage_options=store_opts or None,
                    allow_unsafe_local_fs=self._allow_unsafe_local_fs,
                    cache_dir=self._cache_dir,
                    cache_block_size=self._cache_block_size,
                    cache_max_bytes=self._cache_max_bytes,
                )
                self._store_pid = pid
                self._store_state = (new_store, new_refresh_at, new_hard_expiry)
                return new_store
            except Exception as exc:
                # Fall back to the existing store while its credentials are still valid if proactive refresh fails.
                if store is not None and (hard_expiry is None or now_mono < hard_expiry - 30.0):
                    _LOGGER.warning("LDV2 credential refresh failed (%s); keeping active store briefly", exc)
                    self._store_state = (store, now_mono + 30.0, hard_expiry)
                    return store
                raise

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

    def _resolve_write_encryption(self, key_id: int | None) -> tuple[int | None, bytes | None]:
        """Validates write encryption policy & resolves `(enc_key_id, dek)` BEFORE any I/O."""
        eff_kid = key_id if key_id is not None else self._default_key_id
        if eff_kid is None:
            if self._require_encryption:
                raise ValueError(
                    "Encryption is required by repository policy (require_encryption=True) "
                    "but no encryption key_id is configured"
                )
            return None, None
        eff_kid_int = int(eff_kid)
        if eff_kid_int == 0:
            raise ValueError("Invalid encryption key_id=0 (0 is reserved for plaintext; pass None for unencrypted)")
        if not self._dek_map or eff_kid_int not in self._dek_map:
            raise ValueError(f"Encryption key_id={eff_kid_int} not found in repository dek_map")
        dek = self._dek_map[eff_kid_int]
        if not isinstance(dek, (bytes, bytearray)) or len(dek) != 32:
            raise ValueError(f"Encryption DEK for key_id={eff_kid_int} must be 32 bytes")
        return eff_kid_int, bytes(dek)

    def _local_root(self) -> str:
        return _normalize_local_uri(self.uri.strip())

    def cache_stats(self) -> dict[str, int] | None:
        raw = self._get_store().cache_stats_json()
        return json.loads(raw) if raw is not None else None

    def _get_immutable(self, rel_path: str, cache_key: str) -> bytes:
        store = self._get_store()
        if self._cache_dir is not None:
            return store.get_immutable_cached(rel_path, cache_key)
        data, _ = store.get(rel_path)
        return data

    def _get_immutable_blake3(self, rel_path: str, cache_key: str, expected_blake3_hex: str) -> bytes:
        store = self._get_store()
        if self._cache_dir is not None and hasattr(store, "get_immutable_cached_blake3"):
            try:
                return store.get_immutable_cached_blake3(rel_path, cache_key, expected_blake3_hex)
            except ValueError as exc:
                if "BLAKE3-256 mismatch" in str(exc) or "Corruption:" in str(exc):
                    raise VerificationError(str(exc)) from exc
                raise
        data, _ = store.get(rel_path)
        actual = rs.ldv2_blake3_256_hex(data)
        if actual != expected_blake3_hex:
            raise VerificationError(f"BLAKE3-256 mismatch for {rel_path} (got {actual})")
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

    @property
    def active_branch(self) -> str:
        """Currently checked-out branch name (defaults to ``'main'``)."""
        return self._active_branch_name

    @property
    def main(self) -> Branch:
        """Shortcut handle to the ``'main'`` branch."""
        return self.branch("main")

    def checkout(
        self,
        branch: str,
        *,
        create: bool = False,
        source: RefLike | None = None,
        message: str = "",
        author: str = "",
    ) -> DatasetRepo:
        """Switch this handle's active branch (creating it from ``source`` when ``create=True``)."""
        bname = validate_ref_name(branch, kind="branch")
        if create:
            self.create_branch(
                bname,
                source=source if source is not None else self._active_branch_name,
                message=message,
                author=author,
            )
        else:
            self._read_branch_ref(bname)
        self._active_branch_name = bname
        return self

    def branch(self, name: str | None = None) -> Branch:
        bname = self._active_branch_name if name is None else name
        self._read_branch_ref(bname)
        return Branch(self, bname)

    def tag(self, name: str) -> Tag:
        doc, _ = self._read_tag_ref(name)
        return Tag(self, name, doc)

    def _load_snapshot_by_id(self, sid: str) -> Snapshot:
        if not SNAPSHOT_ID_RE.match(sid):
            raise SnapshotNotFoundError(f"Invalid snapshot_id {sid!r}")
        try:
            raw = self._get_immutable(f"snapshots/{sid}.ldm", f"ldsm:{sid}")
        except FileNotFoundError as exc:
            raise SnapshotNotFoundError(f"Snapshot {sid!r} not found") from exc
        snap_json = rs.ldv2_decode_ldsm(raw, self._dek_map, self._require_encryption)
        snap = Snapshot(self, json.loads(snap_json))
        if snap.id != sid:
            raise VerificationError(
                f"Snapshot file snapshots/{sid}.ldm declares mismatched meta.snapshot_id={snap.id!r}"
            )
        return snap

    def snapshot(self, snapshot_id: RefLike | None = None) -> Snapshot:
        """Resolve a snapshot ID, ``Snapshot``, ``Branch``, ``Tag``, or ref expression (e.g. ``"main"``)."""
        if snapshot_id is None:
            return self.branch(self._active_branch_name).snapshot()
        if isinstance(snapshot_id, Snapshot):
            return snapshot_id
        if isinstance(snapshot_id, (Branch, Tag)):
            return snapshot_id.snapshot()
        sid = str(snapshot_id)
        if not SNAPSHOT_ID_RE.match(sid):
            try:
                return self.ref(sid)
            except (RefNotFoundError, BranchNotFoundError, TagNotFoundError) as exc:
                raise SnapshotNotFoundError(f"Snapshot or ref {sid!r} not found in {self.uri!r}") from exc
        return self._load_snapshot_by_id(sid)

    def ref(self, expr: RefLike) -> Snapshot:
        """Resolve a ``Snapshot``, ``Branch``, ``Tag``, or ref expression (e.g. ``main~2``)."""
        if isinstance(expr, Snapshot):
            return expr
        if isinstance(expr, (Branch, Tag)):
            return expr.snapshot()
        qualifier, base, steps = parse_ref_expr(expr)
        if qualifier == "branch":
            snap = self.branch(base).snapshot()
        elif qualifier == "tag":
            snap = self.tag(base).snapshot()
        elif qualifier == "snapshot":
            snap = self._load_snapshot_by_id(base)
        else:
            # Validate unqualified ref name unless it is a raw snapshot ID (`v00000001-<32hex>`).
            is_snap_id = bool(SNAPSHOT_ID_RE.match(base))
            if not is_snap_id:
                validate_ref_name(base, kind="ref")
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
                        f"Ref {base!r} matches both a branch and a tag; "
                        f"disambiguate with 'branch:{base}' or 'tag:{base}'"
                    )
                if b_raw is not None:
                    doc = _validate_ref_doc(json.loads(b_raw.decode("utf-8")), "branch", base)
                    snap = self._load_snapshot_by_id(doc["snapshot_id"])
                elif t_raw is not None:
                    doc = _validate_ref_doc(json.loads(t_raw.decode("utf-8")), "tag", base)
                    snap = self._load_snapshot_by_id(doc["snapshot_id"])
                else:
                    raise RefNotFoundError(f"Ref {expr!r} not found in {self.uri!r}")
            else:
                try:
                    snap = self._load_snapshot_by_id(base)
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
        source: RefLike | None = None,
        exist_ok: bool = False,
        message: str = "",
        author: str = "",
    ) -> Branch:
        self._ensure_cas_verified()
        bname = validate_ref_name(name, kind="branch")
        if exist_ok:
            try:
                self._read_branch_ref(bname)
                return Branch(self, bname)
            except BranchNotFoundError:
                pass
        eff_source: RefLike = self._active_branch_name if source is None else source
        src_snap = (
            eff_source
            if isinstance(eff_source, Snapshot)
            else eff_source.snapshot()
            if isinstance(eff_source, (Branch, Tag))
            else self.ref(eff_source)
        )
        store = self._get_store()
        snap_bytes, _ = store.get(f"snapshots/{src_snap.id}.ldm")
        tx_id = uuid.uuid4().hex

        # Peterson barrier: invisible ReaderLease FIRST -> verify not tombstoned -> CAS create branch!
        with ReaderLease(self._get_store, src_snap.id) as lease:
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
                if exist_ok:
                    return Branch(self, bname)
                raise BranchExistsError(f"Branch {bname!r} already exists") from exc
        return Branch(self, bname)

    def create_tag(
        self,
        name: str,
        *,
        ref: RefLike | None = None,
        exist_ok: bool = False,
        force: bool = False,
        message: str = "",
        author: str = "",
    ) -> Tag:
        self._ensure_cas_verified()
        tname = validate_ref_name(name, kind="tag")
        if exist_ok and not force:
            try:
                existing_doc, _ = self._read_tag_ref(tname)
                return Tag(self, tname, existing_doc)
            except TagNotFoundError:
                pass
        eff_ref: RefLike = self._active_branch_name if ref is None else ref
        target_snap = (
            eff_ref
            if isinstance(eff_ref, Snapshot)
            else eff_ref.snapshot()
            if isinstance(eff_ref, (Branch, Tag))
            else self.ref(eff_ref)
        )
        store = self._get_store()
        snap_bytes, _ = store.get(f"snapshots/{target_snap.id}.ldm")
        tx_id = uuid.uuid4().hex

        with ReaderLease(self._get_store, target_snap.id) as lease:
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
            tag_key = f"refs/tags/{tname}"
            try:
                store.put_if_not_exists(tag_key, ref_bytes, True)
            except rs.Ldv2CasConflictError as exc:
                if force:
                    updated = False
                    for _ in range(4):
                        try:
                            _, existing_meta = self._read_tag_ref(tname)
                        except TagNotFoundError:
                            try:
                                store.put_if_not_exists(tag_key, ref_bytes, True)
                                updated = True
                                break
                            except rs.Ldv2CasConflictError:
                                continue
                        try:
                            store.put_if_match(
                                tag_key,
                                ref_bytes,
                                existing_meta.get("e_tag"),
                                existing_meta.get("version"),
                                True,
                            )
                            updated = True
                            break
                        except (FileNotFoundError, rs.Ldv2CasConflictError):
                            continue
                    if not updated:
                        raise ConcurrentCommitConflictError(f"Concurrent overwrite on tag {tname!r}") from exc
                elif exist_ok:
                    existing_doc, _ = self._read_tag_ref(tname)
                    return Tag(self, tname, existing_doc)
                else:
                    raise TagExistsError(f"Tag {tname!r} already exists") from exc
        return Tag(self, tname, json.loads(ref_bytes.decode("utf-8")))

    def delete_branch(self, name: str) -> None:
        self._ensure_cas_verified()
        bname = validate_ref_name(name, kind="branch")
        default_branch = "main"
        try:
            head_raw, _ = self._get_store().get("HEAD")
            default_branch = json.loads(head_raw.decode("utf-8")).get("default_branch", "main")
        except FileNotFoundError:
            pass
        if bname == default_branch or bname == "main":
            raise ValueError(f"Cannot delete default branch {bname!r} referenced by HEAD")
        if bname == self._active_branch_name:
            raise ValueError(
                f"Cannot delete currently checked-out active branch {bname!r}; call checkout() to another branch first"
            )
        self._read_branch_ref(bname)
        self._get_store().delete(f"refs/branches/{bname}")

    def delete_tag(self, name: str, *, force: bool = False) -> None:
        if not force:
            raise ValueError("Tags are permanent GC roots; pass force=True to delete a tag")
        self._ensure_cas_verified()
        tname = validate_ref_name(name, kind="tag")
        self._read_tag_ref(tname)
        self._get_store().delete(f"refs/tags/{tname}")

    # -------------------------------------------------------------------------
    # Initial Ingest (`repo.optimize`)
    # -------------------------------------------------------------------------

    def write(
        self,
        data: Any,
        *,
        fn: Callable[[Any], Any] | None = None,
        branch: str | None = None,
        mode: str = "overwrite",
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        num_workers: int = 1,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        column_types: dict[str, Any] | None = None,
    ) -> Snapshot:
        """Ingest ``data`` (Arrow, Pandas, Polars, columnar dict, records, PIL/tensors, Dataset) into ``branch``."""
        return self.optimize(
            fn,
            data,
            branch=branch,
            mode=mode,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            compression=compression,
            num_workers=num_workers,
            codecs=codecs,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
            columnar_batches=columnar_batches,
            column_types=column_types,
        )

    def optimize(
        self,
        fn_or_data: Any,
        inputs: Any = _UNSET,
        *,
        fn: Callable[[Any], Any] | None = None,
        branch: str | None = None,
        mode: str = "create",
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        num_workers: int = 1,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        column_types: dict[str, Any] | None = None,
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        """Ingests data into `.ld2` chunks & commits onto `branch`.

        Supports both ergonomic 1-arg ingest and 2-arg transform forms:
        - ``repo.optimize(records)`` / ``repo.optimize(df)`` / ``repo.optimize(arrow_table)``
        - ``repo.optimize(records, fn=transform, num_workers=4)``
        - ``repo.optimize(fn, inputs)`` / ``repo.optimize(None, records)``
        """
        if inputs is _UNSET:
            data = fn_or_data
            transform_fn = fn
        else:
            if fn is not None and fn_or_data is not None:
                raise TypeError("Pass transform function either positionally or via `fn=`, not both.")
            transform_fn = fn_or_data if fn_or_data is not None else fn
            data = inputs

        self._ensure_cas_verified()
        self._resolve_write_encryption(key_id)
        bname = validate_ref_name(self._active_branch_name if branch is None else branch, kind="branch")
        if mode not in ("create", "overwrite", "append"):
            raise ValueError(f"mode must be 'create', 'overwrite', or 'append'; got {mode!r}")

        chunk_bytes_int = parse_byte_size(chunk_bytes)
        default_codec = parse_compression(compression)

        eff_pytree_spec = pytree_spec_json or "{}"
        if column_types:
            from litdata.ldv2.pytree_codec import make_column_types_pytree_spec, merge_pytree_specs

            ct_spec = make_column_types_pytree_spec(column_types)
            eff_pytree_spec = merge_pytree_specs(eff_pytree_spec, ct_spec) if eff_pytree_spec != "{}" else ct_spec
        pytree_spec_json = eff_pytree_spec

        if mode == "append":
            eff_data: Any = data
            eff_col = columnar_batches
            ingest_st: Any = None
            if columnar_batches:
                if transform_fn is not None:
                    eff_data = (transform_fn(x) for x in data)
            elif transform_fn is not None:
                eff_data, eff_col, ingest_st = normalize_ingest_source(data, fn=transform_fn, num_workers=num_workers)
            return self.branch(bname).append(
                eff_data,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes_int,
                compression=compression,
                codecs=codecs,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
                columnar_batches=eff_col,
                pytree_spec_json=pytree_spec_json,
                _ingest_state=ingest_st,
            )

        existing_ref: tuple[dict[str, Any], dict[str, Any]] | None = None
        try:
            existing_ref = self._read_branch_ref(bname)
            if mode == "create":
                raise BranchExistsError(f"Branch {bname!r} already exists (use mode='overwrite' or 'append')")
        except BranchNotFoundError:
            existing_ref = None

        eff_records: Any = data
        eff_columnar = columnar_batches
        ingest_state: Any = None
        if columnar_batches:
            if transform_fn is not None:
                eff_records = (transform_fn(x) for x in data)
        else:
            eff_records, eff_columnar, ingest_state = normalize_ingest_source(
                data, fn=transform_fn, num_workers=num_workers
            )

        tx_id = uuid.uuid4().hex
        with WriterLease(self._get_store, tx_id=tx_id) as lease:
            ingest_codecs: dict[str, dict[str, Any]] = {}
            dir_entries, schema_descs, total_rows, new_ca_keys = self._write_chunks_and_pages(
                records=eff_records,
                col_ids=None,
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes_int,
                codecs=codecs,
                default_codec=default_codec,
                key_id=key_id,
                columnar_batches=eff_columnar,
                pytree_codecs_out=ingest_codecs,
            )
            if ingest_state is not None:
                for cname, codec in ingest_codecs.items():
                    ingest_state.record_codec(cname, codec)
                pytree_spec_json = ingest_state.build_pytree_spec_json(pytree_spec_json)
            return self._finalize_initial_commit(
                store=self._get_store(),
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
                pytree_spec_json=pytree_spec_json,
            )

    def _validate_prewritten_entries_encryption(self, dir_entries: list[dict[str, Any]]) -> None:
        """Reject plaintext or unknown-key prewritten chunk entries when ``require_encryption=True``."""
        if not self._require_encryption:
            return
        for ent in dir_entries:
            ekid = int(ent.get("key_id", 0) or 0)
            if ekid <= 0 or not self._dek_map or ekid not in self._dek_map:
                raise ValueError(
                    f"Prewritten chunk {ent.get('chunk_uuid_hex')!r} has key_id={ekid}, "
                    "which is disallowed when require_encryption=True"
                )
            if not (ent.get("footer_auth_or_blake3_hex") or ""):
                raise ValueError(
                    f"Prewritten chunk {ent.get('chunk_uuid_hex')!r} missing footer_auth_or_blake3_hex "
                    "when require_encryption=True"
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
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        """Commits `.ld2` shards already written to `chunks/{uuid[:2]}/{uuid}.ld2` into a Snapshot."""
        self._ensure_cas_verified()
        self._resolve_write_encryption(key_id)
        self._validate_prewritten_entries_encryption(dir_entries)
        if mode not in ("create", "overwrite"):
            raise ValueError(f"mode must be 'create' or 'overwrite'; got {mode!r}")
        bname = validate_ref_name(branch, kind="branch")
        existing_ref: tuple[dict[str, Any], dict[str, Any]] | None = None
        try:
            existing_ref = self._read_branch_ref(bname)
            if mode == "create":
                raise BranchExistsError(f"Branch {bname!r} already exists (use mode='overwrite')")
        except BranchNotFoundError:
            existing_ref = None
        total_rows = sum(int(e["num_rows"]) for e in dir_entries)
        tx_id = uuid.uuid4().hex
        with WriterLease(self._get_store, tx_id=tx_id) as lease:
            return self._finalize_initial_commit(
                store=self._get_store(),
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
                pytree_spec_json=pytree_spec_json,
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
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        page_hashes, page_rows, page_chunks, page_ca_keys = self._pack_and_upload_base_pages(dir_entries)
        new_ca_keys.extend(page_ca_keys)

        prefix = [0]
        for pr in page_rows:
            prefix.append(prefix[-1] + pr)
        chunk_prefix = [0]
        for pc in page_chunks:
            chunk_prefix.append(chunk_prefix[-1] + pc)
        total_base_bytes = sum(int(e.get("chunk_bytes", 0)) for e in dir_entries)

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

        from litdata.ldv2.pytree_codec import bind_pytree_spec_column_uuids

        bound_pytree_spec = bind_pytree_spec_column_uuids(pytree_spec_json or "{}", logical_cols)
        group_layouts_json = _merge_group_layouts_json("{}", dir_entries)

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
                "next_column_id": max((int(c["logical_column_id"]) for c in logical_cols), default=-1) + 1,
                "total_base_bytes": total_base_bytes,
            },
            "schema": {
                "columns": logical_cols,
                "group_layouts_json": group_layouts_json,
                "pytree_spec_json": bound_pytree_spec,
            },
            "resolution": resolutions,
            "base_pages": {
                "page_row_prefix": prefix,
                "page_chunk_prefix": chunk_prefix,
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

        enc_key_id, dek = self._resolve_write_encryption(key_id)
        ldsm_bytes = rs.ldv2_encode_ldsm(json.dumps(root_dict), enc_key_id, dek)
        store = self._get_store()
        store.put(f"snapshots/{snap_id}.ldm", ldsm_bytes, False)

        lease.assert_and_renew_before_commit(new_ca_keys)
        store = self._get_store()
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
            # Write HEAD marker AFTER the first branch ref activates (no-op if HEAD already exists)
            head_bytes = json.dumps({"format": "ldv2", "format_version": 1, "default_branch": bname}).encode("utf-8")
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
            except FileNotFoundError as exc:
                raise BranchDeletedError(f"Branch {bname!r} was deleted mid-transaction") from exc
            except rs.Ldv2CasConflictError as exc:
                try:
                    store.head(f"refs/branches/{bname}")
                except FileNotFoundError:
                    raise BranchDeletedError(f"Branch {bname!r} was deleted mid-transaction") from exc
                raise ConcurrentCommitConflictError(f"Concurrent overwrite on branch {bname!r}") from exc

        return Snapshot(self, root_dict)

    # -------------------------------------------------------------------------
    # History, Diff, Verify, & GC (`log`, `diff`, `verify`, `gc`)
    # -------------------------------------------------------------------------

    def log(self, ref: RefLike | None = None, *, limit: int = 20) -> list[Snapshot]:
        """Walks first-parent lineage (`parent_snapshot_ids[0]`) from `ref`."""
        if limit <= 0:
            return []
        cur = self.ref(self._active_branch_name if ref is None else ref)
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
                elif int(ca["logical_type_id"]) in (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) and int(
                    ca.get("elem_dtype_id", 0)
                ) != int(cb.get("elem_dtype_id", 0)):
                    rep.columns_cast.append(
                        (cb["name"], int(ca.get("elem_dtype_id", 0)), int(cb.get("elem_dtype_id", 0)))
                    )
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

    def verify(self, ref: RefLike | None = None, *, deep: bool = False) -> VerifyReport:
        """Verifies LDSM integrity/auth, BLAKE3-256 page hashes, sidecar bindings, and optionally every chunk."""
        if ref is None:
            ref_str = self._active_branch_name
        elif isinstance(ref, Snapshot):
            ref_str = f"snapshot:{ref.id}"
        elif isinstance(ref, Branch):
            ref_str = f"branch:{ref.name}"
        elif isinstance(ref, Tag):
            ref_str = f"tag:{ref.name}"
        else:
            ref_str = str(ref)
        qualifier, base, steps = parse_ref_expr(ref_str)
        store = self._get_store()
        expected_crc32c: int | None = None
        verified_ref_doc: dict[str, Any] | None = None
        snap_id: str

        if steps == 0:
            if qualifier == "branch":
                validate_ref_name(base, kind="branch")
                try:
                    ref_doc, _ = self._read_branch_ref(base)
                    if not isinstance(ref_doc, dict) or "snapshot_id" not in ref_doc:
                        raise VerificationError(f"Corrupt branch ref refs/branches/{base}: missing snapshot_id")
                    verified_ref_doc = ref_doc
                    snap_id = str(ref_doc["snapshot_id"])
                    expected_crc32c = ref_doc.get("snapshot_crc32c")
                except (BranchNotFoundError, VerificationError):
                    raise
                except Exception as exc:
                    raise VerificationError(f"Corrupt branch ref refs/branches/{base}: {exc}") from exc
            elif qualifier == "tag":
                validate_ref_name(base, kind="tag")
                try:
                    ref_doc, _ = self._read_tag_ref(base)
                    if not isinstance(ref_doc, dict) or "snapshot_id" not in ref_doc:
                        raise VerificationError(f"Corrupt tag ref refs/tags/{base}: missing snapshot_id")
                    verified_ref_doc = ref_doc
                    snap_id = str(ref_doc["snapshot_id"])
                    expected_crc32c = ref_doc.get("snapshot_crc32c")
                except (TagNotFoundError, VerificationError):
                    raise
                except Exception as exc:
                    raise VerificationError(f"Corrupt tag ref refs/tags/{base}: {exc}") from exc
            elif qualifier == "snapshot" or SNAPSHOT_ID_RE.match(base):
                snap_id = base
            else:
                validate_ref_name(base, kind="ref")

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
                        f"Ref {base!r} matches both a branch and a tag; "
                        f"disambiguate with 'branch:{base}' or 'tag:{base}'"
                    )
                if b_raw is not None:
                    try:
                        ref_doc = _validate_ref_doc(json.loads(b_raw.decode("utf-8")), "branch", base)
                    except VerificationError:
                        raise
                    except Exception as exc:
                        raise VerificationError(f"Corrupt branch ref refs/branches/{base}: {exc}") from exc
                    verified_ref_doc = ref_doc
                    snap_id = str(ref_doc["snapshot_id"])
                    expected_crc32c = ref_doc.get("snapshot_crc32c")
                elif t_raw is not None:
                    try:
                        ref_doc = _validate_ref_doc(json.loads(t_raw.decode("utf-8")), "tag", base)
                    except VerificationError:
                        raise
                    except Exception as exc:
                        raise VerificationError(f"Corrupt tag ref refs/tags/{base}: {exc}") from exc
                    verified_ref_doc = ref_doc
                    snap_id = str(ref_doc["snapshot_id"])
                    expected_crc32c = ref_doc.get("snapshot_crc32c")
                else:
                    if not SNAPSHOT_ID_RE.match(base):
                        raise RefNotFoundError(f"Ref {ref_str!r} not found in {self.uri!r}")
                    try:
                        store.head(f"snapshots/{base}.ldm")
                    except FileNotFoundError as exc:
                        raise RefNotFoundError(f"Ref {ref_str!r} not found in {self.uri!r}") from exc
                    snap_id = base
        else:
            try:
                resolved = self.ref(ref_str)
            except (
                AmbiguousRefError,
                BranchNotFoundError,
                RefNotFoundError,
                SnapshotGarbageCollectedError,
                SnapshotNotFoundError,
                TagNotFoundError,
                VerificationError,
            ):
                raise
            except Exception as exc:
                raise VerificationError(f"Failed to decode snapshot while resolving {ref_str!r}: {exc}") from exc
            snap_id = resolved.id

        if not SNAPSHOT_ID_RE.match(snap_id):
            raise VerificationError(f"Invalid snapshot_id {snap_id!r}")

        store = self._get_store()
        try:
            raw_ldsm, _ = store.get(f"snapshots/{snap_id}.ldm")
        except FileNotFoundError as exc:
            if expected_crc32c is not None:
                raise VerificationError(f"Missing snapshot manifest snapshots/{snap_id}.ldm for ref {ref!r}") from exc
            raise SnapshotNotFoundError(f"Snapshot {snap_id!r} not found") from exc

        if expected_crc32c is not None:
            actual_crc32c = int(rs.ldv2_crc32c(raw_ldsm)) & 0xFFFFFFFF
            if actual_crc32c != (int(expected_crc32c) & 0xFFFFFFFF):
                raise VerificationError(
                    f"CRC32C mismatch on snapshots/{snap_id}.ldm for ref {ref!r}: "
                    f"expected {int(expected_crc32c) & 0xFFFFFFFF}, got {actual_crc32c}"
                )

        try:
            snap_root = json.loads(rs.ldv2_decode_ldsm(raw_ldsm, self._dek_map, self._require_encryption))
        except VerificationError:
            raise
        except Exception as exc:
            raise VerificationError(f"Corrupt snapshot manifest snapshots/{snap_id}.ldm: {exc}") from exc

        snap = Snapshot(self, snap_root)
        if snap.id != snap_id:
            raise VerificationError(
                f"Snapshot file snapshots/{snap_id}.ldm declares mismatched meta.snapshot_id={snap.id!r}"
            )
        if verified_ref_doc is not None:
            if int(snap.seq) != int(verified_ref_doc["seq"]):
                raise VerificationError(
                    f"Ref {ref!r} seq ({verified_ref_doc['seq']}) != snapshot meta.seq ({snap.seq})"
                )
            if list(snap.parent_ids) != list(verified_ref_doc.get("parent_snapshot_ids", [])):
                raise VerificationError(
                    f"Ref {ref!r} parent_snapshot_ids ({verified_ref_doc.get('parent_snapshot_ids')}) != "
                    f"snapshot meta.parent_snapshot_ids ({snap.parent_ids})"
                )
        rep = VerifyReport(snapshot_id=snap.id, deep=deep)

        # Verify LDSM schema/resolution structural invariants.
        seen_lcids: set[int] = set()
        seen_active_names: set[str] = set()
        res_by_lcid = {int(r["logical_column_id"]): r for r in snap._root.get("resolution", [])}
        for c_doc in snap._root.get("schema", {}).get("columns", []):
            lcid = int(c_doc["logical_column_id"])
            if lcid in seen_lcids:
                raise VerificationError(f"Duplicate logical_column_id {lcid} in snapshot schema")
            seen_lcids.add(lcid)
            if (int(c_doc.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) == 0:
                cname = str(c_doc["name"])
                if cname in seen_active_names:
                    raise VerificationError(f"Duplicate active column name {cname!r} in snapshot schema")
                seen_active_names.add(cname)
                if lcid not in res_by_lcid:
                    raise VerificationError(f"Active column {cname!r} (lcid={lcid}) missing resolution entry")

        base_pages_doc = snap._root["base_pages"]
        num_pages = len(base_pages_doc["page_hashes"])
        row_prefix = [int(x) for x in (base_pages_doc.get("page_row_prefix") or [])]
        if len(row_prefix) != num_pages + 1 or row_prefix[0] != 0:
            raise VerificationError(
                f"Invalid base_pages.page_row_prefix (len={len(row_prefix)}, "
                f"expected {num_pages + 1}, start={row_prefix[:1]})"
            )
        chunk_prefix = [int(x) for x in (base_pages_doc.get("page_chunk_prefix") or [])]
        if chunk_prefix and (len(chunk_prefix) != num_pages + 1 or chunk_prefix[0] != 0):
            raise VerificationError(
                f"Invalid base_pages.page_chunk_prefix (len={len(chunk_prefix)}, expected {num_pages + 1})"
            )

        base_entries_by_page: list[list[dict[str, Any]]] = []
        actual_total_rows = 0
        actual_total_chunks = 0
        for p_idx in range(num_pages):
            store = self._get_store()
            h_hex = _uuid_list_to_hex(base_pages_doc["page_hashes"][p_idx])
            try:
                raw, _ = store.get(f"pages/{h_hex}.ldm")
            except FileNotFoundError as exc:
                raise VerificationError(f"Missing base page pages/{h_hex}.ldm") from exc
            if rs.ldv2_blake3_256_hex(raw) != h_hex:
                raise VerificationError(f"BLAKE3-256 mismatch on pages/{h_hex}.ldm")
            try:
                kind, ej = rs.ldv2_decode_dir_page(raw)
                entries = json.loads(ej)
            except VerificationError:
                raise
            except Exception as exc:
                raise VerificationError(f"Corrupt base page pages/{h_hex}.ldm: {exc}") from exc
            if kind != "base":
                raise VerificationError(f"Expected base page at pages/{h_hex}.ldm")
            page_rows = sum(int(e["num_rows"]) for e in entries)
            expected_page_rows = row_prefix[p_idx + 1] - row_prefix[p_idx]
            if page_rows != expected_page_rows:
                raise VerificationError(
                    f"Base page {p_idx} row sum {page_rows} != page_row_prefix delta {expected_page_rows}"
                )
            if chunk_prefix:
                expected_page_chunks = chunk_prefix[p_idx + 1] - chunk_prefix[p_idx]
                if len(entries) != expected_page_chunks:
                    raise VerificationError(
                        f"Base page {p_idx} chunk count {len(entries)} != "
                        f"page_chunk_prefix delta {expected_page_chunks}"
                    )
            actual_total_rows += page_rows
            actual_total_chunks += len(entries)
            base_entries_by_page.append(entries)
            rep.pages_checked += 1
            for ent in entries:
                store = self._get_store()
                cu = ent["chunk_uuid_hex"]
                c_path = f"chunks/{cu[:2]}/{cu}.ld2"
                try:
                    if deep:
                        c_bytes, _ = store.get(c_path)
                        reader = rs.ChunkReaderV2.from_bytes(c_bytes, self._dek_map, self._require_encryption)
                        fa_hex = ent.get("footer_auth_or_blake3_hex") or ""
                        if not fa_hex:
                            raise VerificationError(f"Base chunk {cu} missing footer_auth_or_blake3_hex in manifest")
                        reader.verify_manifest_identity(cu, fa_hex)
                        if int(reader.num_rows()) != int(ent["num_rows"]):
                            raise VerificationError(
                                f"Base chunk {cu} header num_rows {reader.num_rows()} != manifest {ent['num_rows']}"
                            )
                        reader.verify(True)
                    else:
                        store.head(c_path)
                except FileNotFoundError as exc:
                    raise VerificationError(f"Missing chunk file {c_path}") from exc
                except VerificationError:
                    raise
                except Exception as exc:
                    raise VerificationError(f"Corrupt chunk file {c_path}: {exc}") from exc
                rep.chunks_checked += 1

        meta_total_rows = int(snap._root["meta"].get("total_rows", 0))
        meta_total_chunks = int(snap._root["meta"].get("total_chunks", 0))
        dv_doc_for_rows = snap._root.get("deletion_vector")
        dv_deleted_for_rows = int(dv_doc_for_rows.get("total_deleted_rows", 0)) if dv_doc_for_rows else 0
        expected_live_rows = actual_total_rows - dv_deleted_for_rows
        if expected_live_rows < 0 or meta_total_rows != expected_live_rows:
            raise VerificationError(
                f"Snapshot meta.total_rows ({meta_total_rows}) != surviving rows "
                f"(physical {actual_total_rows} - deleted {dv_deleted_for_rows} = {expected_live_rows})"
            )
        if meta_total_chunks != actual_total_chunks:
            raise VerificationError(
                f"Snapshot meta.total_chunks ({meta_total_chunks}) != summed base chunks ({actual_total_chunks})"
            )

        for layer in snap._root.get("sidecar_layers", []):
            lname = layer["layer_name"]
            sp_hashes = layer["sidecar_page_hashes"]
            if len(sp_hashes) != num_pages:
                raise VerificationError(
                    f"Sidecar layer {lname!r} has {len(sp_hashes)} page hashes, expected {num_pages}"
                )
            for p_idx, h_bytes in enumerate(sp_hashes):
                store = self._get_store()
                h_hex = _uuid_list_to_hex(h_bytes)
                if h_hex == _ZERO_HASH_HEX:
                    continue
                try:
                    raw, _ = store.get(f"sidecar_pages/{lname}/{h_hex}.ldm")
                except FileNotFoundError as exc:
                    raise VerificationError(f"Missing sidecar page sidecar_pages/{lname}/{h_hex}.ldm") from exc
                if rs.ldv2_blake3_256_hex(raw) != h_hex:
                    raise VerificationError(f"BLAKE3-256 mismatch on sidecar_pages/{lname}/{h_hex}.ldm")
                try:
                    kind, sj = rs.ldv2_decode_dir_page(raw)
                    slots = json.loads(sj)
                except VerificationError:
                    raise
                except Exception as exc:
                    raise VerificationError(f"Corrupt sidecar page sidecar_pages/{lname}/{h_hex}.ldm: {exc}") from exc
                if kind != "sidecar":
                    raise VerificationError(f"Expected sidecar page at sidecar_pages/{lname}/{h_hex}.ldm")
                rep.sidecar_pages_checked += 1
                base_entries = base_entries_by_page[p_idx]
                if len(slots) != len(base_entries):
                    raise VerificationError(
                        f"Sidecar page {h_hex} slot count ({len(slots)}) != base page chunk count ({len(base_entries)})"
                    )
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
                    store = self._get_store()
                    su = slot["sidecar_uuid_hex"]
                    s_path = f"sidecars/{su[:2]}/{su}.col.ld2"
                    slot_is_sparse = (int(slot.get("file_flags", 0)) & FLAG_SPARSE_PATCH) != 0
                    try:
                        if deep:
                            s_bytes, _ = store.get(s_path)
                            s_reader = rs.ChunkReaderV2.from_bytes(s_bytes, self._dek_map, self._require_encryption)
                            s_fa_hex = slot.get("footer_auth_or_blake3_hex") or ""
                            if not s_fa_hex:
                                raise VerificationError(
                                    f"Sidecar chunk {su} missing footer_auth_or_blake3_hex in manifest"
                                )
                            s_reader.verify_manifest_identity(su, s_fa_hex)
                            if slot_is_sparse != bool(s_reader.is_sparse_patch()):
                                raise VerificationError(
                                    f"Sidecar {s_path} FLAG_SPARSE_PATCH ({slot_is_sparse}) "
                                    f"disagrees with chunk header ({s_reader.is_sparse_patch()})"
                                )
                            s_num_rows = int(s_reader.num_rows())
                            if not slot_is_sparse and s_num_rows != int(b_ent["num_rows"]):
                                raise VerificationError(
                                    f"Dense sidecar {s_path} header num_rows {s_num_rows} != "
                                    f"base chunk {b_ent['num_rows']}"
                                )
                            if slot_is_sparse and s_num_rows > int(b_ent["num_rows"]):
                                raise VerificationError(
                                    f"Sparse sidecar {s_path} header num_rows {s_num_rows} > "
                                    f"base chunk {b_ent['num_rows']}"
                                )
                            if hasattr(s_reader, "sidecar_provenance_json"):
                                prov_raw = s_reader.sidecar_provenance_json()
                                if prov_raw is None:
                                    raise VerificationError(f"Sidecar chunk {s_path} missing on-disk provenance block")
                                prov = json.loads(prov_raw)
                                if prov["base_chunk_uuid_hex"] != b_ent["chunk_uuid_hex"] or int(
                                    prov["base_num_rows"]
                                ) != int(b_ent["num_rows"]):
                                    raise VerificationError(
                                        f"Sidecar {s_path} provenance ({prov['base_chunk_uuid_hex']}, "
                                        f"{prov['base_num_rows']}) != base chunk ({b_ent['chunk_uuid_hex']}, "
                                        f"{b_ent['num_rows']})"
                                    )
                            s_reader.verify(True)
                        else:
                            store.head(s_path)
                    except FileNotFoundError as exc:
                        raise VerificationError(f"Missing sidecar chunk {s_path}") from exc
                    except VerificationError:
                        raise
                    except Exception as exc:
                        raise VerificationError(f"Corrupt sidecar chunk {s_path}: {exc}") from exc
                    rep.sidecar_chunks_checked += 1

        # Validate column resolution layer_id and fallback_layer_id integrity!
        valid_layer_ids = {0} | {int(layer["layer_id"]) for layer in snap._root.get("sidecar_layers", [])}
        for res_doc in snap._root.get("resolution", []):
            lid = int(res_doc.get("layer_id", 0))
            if lid not in valid_layer_ids:
                raise VerificationError(f"Column resolution references missing layer_id {lid}")
            if (int(res_doc.get("flags", 0)) & COL_RES_FLAG_FALLBACK_TO_BASE) != 0:
                fb_lid = int(res_doc.get("fallback_layer_id", 0))
                if fb_lid not in valid_layer_ids:
                    raise VerificationError(f"Column resolution references missing fallback_layer_id {fb_lid}")

        dv = snap._root.get("deletion_vector")
        dv_pages_by_idx: dict[int, Any] = {}
        if dv:
            dv_hashes = dv.get("del_page_hashes", [])
            dv_prefix = [int(x) for x in (dv.get("del_page_row_prefix") or [])]
            if len(dv_hashes) != num_pages:
                raise VerificationError(f"Deletion vector has {len(dv_hashes)} page hashes, expected {num_pages}")
            if len(dv_prefix) != num_pages + 1 or dv_prefix[0] != 0:
                raise VerificationError(
                    f"Deletion vector del_page_row_prefix invalid (len={len(dv_prefix)}, expected {num_pages + 1})"
                )
            for p_idx, h_bytes in enumerate(dv_hashes):
                store = self._get_store()
                h_hex = _uuid_list_to_hex(h_bytes)
                expected_del = dv_prefix[p_idx + 1] - dv_prefix[p_idx]
                if expected_del < 0:
                    raise VerificationError(f"Deletion vector del_page_row_prefix non-monotonic at page {p_idx}")
                if h_hex == _ZERO_HASH_HEX:
                    if expected_del != 0:
                        raise VerificationError(
                            f"Deletion vector page {p_idx} has zero hash but prefix count {expected_del}"
                        )
                    continue
                try:
                    raw, _ = store.get(f"deletions/{h_hex}.ldsv")
                except FileNotFoundError as exc:
                    raise VerificationError(f"Missing deletion vector page deletions/{h_hex}.ldsv") from exc
                if rs.ldv2_blake3_256_hex(raw) != h_hex:
                    raise VerificationError(f"BLAKE3-256 mismatch on deletions/{h_hex}.ldsv")
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in base_entries_by_page[p_idx]}
                try:
                    dv_page = rs.Ldv2LdsvPage.decode(raw, base_rows)
                except VerificationError:
                    raise
                except Exception as exc:
                    raise VerificationError(f"Corrupt deletion vector page deletions/{h_hex}.ldsv: {exc}") from exc
                actual_del = int(dv_page.total_rows)
                if actual_del != expected_del:
                    raise VerificationError(
                        f"Deletion vector page {p_idx} decoded {actual_del} deleted rows != prefix {expected_del}"
                    )
                dv_pages_by_idx[p_idx] = dv_page
                rep.deletion_pages_checked += 1
            if int(dv.get("total_deleted_rows", 0)) != dv_prefix[-1]:
                raise VerificationError(
                    f"Deletion vector total_deleted_rows ({dv.get('total_deleted_rows')}) != "
                    f"prefix end ({dv_prefix[-1]})"
                )

        for view in snap._root.get("selection_views", []):
            vname = view["view_name"]
            vp_hashes = view["view_page_hashes"]
            if len(vp_hashes) != num_pages:
                raise VerificationError(
                    f"Selection view {vname!r} has {len(vp_hashes)} page hashes, expected {num_pages}"
                )
            vrp = [int(x) for x in (view.get("view_page_row_prefix") or [])]
            if len(vrp) != num_pages + 1 or vrp[0] != 0:
                raise VerificationError(
                    f"Selection view {vname!r} has invalid view_page_row_prefix "
                    f"(len={len(vrp)}, expected {num_pages + 1})"
                )
            vwp = [float(x) for x in (view.get("view_page_weight_prefix") or [])]
            if vwp and (len(vwp) != num_pages + 1 or vwp[0] != 0.0):
                raise VerificationError(
                    f"Selection view {vname!r} has invalid view_page_weight_prefix "
                    f"(len={len(vwp)}, expected {num_pages + 1})"
                )
            for p_idx, h_bytes in enumerate(vp_hashes):
                store = self._get_store()
                h_hex = _uuid_list_to_hex(h_bytes)
                expected_vrows = vrp[p_idx + 1] - vrp[p_idx]
                if expected_vrows < 0:
                    raise VerificationError(
                        f"Selection view {vname!r} view_page_row_prefix non-monotonic at page {p_idx}"
                    )
                if h_hex == _ZERO_HASH_HEX:
                    if expected_vrows != 0:
                        raise VerificationError(
                            f"Selection view {vname!r} page {p_idx} has zero hash but row prefix delta {expected_vrows}"
                        )
                    if vwp and abs(vwp[p_idx + 1] - vwp[p_idx]) > 1e-4:
                        raise VerificationError(
                            f"Selection view {vname!r} page {p_idx} has zero hash "
                            f"but weight prefix delta {vwp[p_idx + 1] - vwp[p_idx]}"
                        )
                    continue
                try:
                    raw, _ = store.get(f"selections/{vname}/{h_hex}.lds")
                except FileNotFoundError as exc:
                    raise VerificationError(f"Missing view page selections/{vname}/{h_hex}.lds") from exc
                if rs.ldv2_blake3_256_hex(raw) != h_hex:
                    raise VerificationError(f"BLAKE3-256 mismatch on selections/{vname}/{h_hex}.lds")
                base_rows = {e["chunk_uuid_hex"]: int(e["num_rows"]) for e in base_entries_by_page[p_idx]}
                try:
                    v_page = rs.Ldv2LdsvPage.decode(raw, base_rows)
                except VerificationError:
                    raise
                except Exception as exc:
                    raise VerificationError(f"Corrupt view page selections/{vname}/{h_hex}.lds: {exc}") from exc
                actual_vrows = int(v_page.total_rows)
                actual_vweight = (
                    sum(float(v_page.chunk_weight_sum(cu)) for cu in v_page.chunk_uuids())
                    if v_page.has_weights
                    else float(actual_vrows)
                )
                if actual_vrows != expected_vrows:
                    raise VerificationError(
                        f"Selection view {vname!r} page {p_idx} decoded {actual_vrows} rows != prefix {expected_vrows}"
                    )
                if vwp:
                    expected_vw = vwp[p_idx + 1] - vwp[p_idx]
                    tol = max(1e-3, abs(expected_vw) * 1e-4)
                    if abs(actual_vweight - expected_vw) > tol:
                        raise VerificationError(
                            f"Selection view {vname!r} page {p_idx} weight sum {actual_vweight} != prefix {expected_vw}"
                        )
                if p_idx in dv_pages_by_idx:
                    dv_page = dv_pages_by_idx[p_idx]
                    for cu in v_page.chunk_uuids():
                        if not dv_page.contains_chunk(cu):
                            continue
                        dv_buf = dv_page.chunk_bitmap_rows_u32(cu)
                        v_buf = v_page.chunk_bitmap_rows_u32(cu)
                        if dv_buf is not None and v_buf is not None:
                            dv_arr = np.frombuffer(dv_buf, dtype=np.uint32)
                            v_arr = np.frombuffer(v_buf, dtype=np.uint32)
                            if (
                                dv_arr.size > 0
                                and v_arr.size > 0
                                and np.intersect1d(dv_arr, v_arr, assume_unique=True).size > 0
                            ):
                                raise VerificationError(
                                    f"Selection view {vname!r} page {p_idx} selects DV-deleted row(s) in chunk {cu}"
                                )
                rep.view_pages_checked += 1
            if int(view.get("total_selected_rows", 0)) != vrp[-1]:
                raise VerificationError(
                    f"Selection view {vname!r} total_selected_rows ({view.get('total_selected_rows')}) != "
                    f"prefix end ({vrp[-1]})"
                )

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
        """Runs two-phase server-timestamp GC with a strict-order Peterson barrier."""
        if not dry_run:
            self.close_open_readers()
        return run_gc(
            self._get_store,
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
        default_codec: tuple[int, int] | None = None,
        key_id: int | None,
        columnar_batches: bool = False,
        nullable_cols: set[str] | None = None,
        default_values: dict[str, Any] | None = None,
        existing_col_schemas: dict[str, dict[str, Any]] | None = None,
        existing_pytree_codecs: dict[str, dict[str, Any]] | None = None,
        pytree_codecs_out: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[str]]:
        from litdata.ldv2.crud import _is_native_scalar_or_array, _normalize_column_for_v2

        enc_key_id, dek = self._resolve_write_encryption(key_id)

        buf: list[dict[str, Any]] = []
        est_bytes = 0
        dir_entries: list[dict[str, Any]] = []
        schema_descs: list[dict[str, Any]] = []
        total_rows = 0
        inferred_col_ids = dict(col_ids) if col_ids else None
        fixed_col_ids = bool(col_ids)
        col_defaults: dict[str, Any] = dict(default_values) if default_values is not None else {}
        allowed_missing_cols: set[str] = (set(nullable_cols) if nullable_cols is not None else set()) | set(
            col_defaults.keys()
        )
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size!r}")
        max_rows = chunk_size if chunk_size is not None else 100_000
        env_w = os.environ.get("LITDATA_LDV2_WRITE_WORKERS", "").strip()
        write_workers = int(env_w) if env_w.isdigit() and int(env_w) >= 1 else min(8, max(1, os.cpu_count() or 1))
        used_stores_lock = threading.Lock()
        used_stores: list[Any] = []
        used_store_ids: set[int] = set()
        codecs_lock = threading.Lock()
        known_codecs: dict[str, dict[str, Any]] = dict(existing_pytree_codecs) if existing_pytree_codecs else {}
        ser_map_tls = threading.local()

        def _track_store(st: Any) -> Any:
            sid = id(st)
            with used_stores_lock:
                if sid not in used_store_ids:
                    used_store_ids.add(sid)
                    used_stores.append(st)
            return st

        def _prepare_batch(batch_or_rows: Any) -> tuple[Any, dict[str, int]]:
            nonlocal inferred_col_ids
            is_dict = isinstance(batch_or_rows, dict)
            batch_keys = (
                list(batch_or_rows.keys()) if is_dict else list(dict.fromkeys(k for r in batch_or_rows for k in r))
            )
            if inferred_col_ids is None:
                inferred_col_ids = {k: i for i, k in enumerate(batch_keys)}
            else:
                unknown = set(batch_keys) - set(inferred_col_ids.keys())
                if unknown:
                    if fixed_col_ids:
                        raise SchemaEvolutionError(f"Appended records contain unknown column(s): {sorted(unknown)}")
                    raise SchemaEvolutionError(
                        f"Subsequent chunk introduced column(s) absent from earlier chunks: {sorted(unknown)}"
                    )
                missing = [k for k in inferred_col_ids if k not in batch_keys]
                if missing:
                    if fixed_col_ids:
                        missing_required = [k for k in missing if k not in allowed_missing_cols]
                        if missing_required:
                            raise SchemaEvolutionError(
                                f"Appended records are missing required base column(s): {sorted(missing_required)}"
                            )
                    # Pad missing optional/nullable/defaulted columns (honoring HAS_DEFAULT).
                    if is_dict:
                        nrows_b = len(batch_or_rows[batch_keys[0]]) if batch_keys else 0
                        padded_dict = dict(batch_or_rows)
                        for mk in missing:
                            padded_dict[mk] = [col_defaults.get(mk)] * nrows_b
                        batch_or_rows = padded_dict
                    else:
                        nrows_b = len(batch_or_rows)
                        padded_cols: dict[str, list[Any]] = {
                            k: [r.get(k, col_defaults.get(k)) for r in batch_or_rows] for k in inferred_col_ids
                        }
                        for mk in missing:
                            padded_cols[mk] = [col_defaults.get(mk)] * nrows_b
                        batch_or_rows = padded_cols
                elif not is_dict and col_defaults and any(any(k not in r for k in col_defaults) for r in batch_or_rows):
                    # Per-row omitted defaulted columns when some rows in the chunk have the key and others omit it!
                    batch_or_rows = {
                        k: [r.get(k, col_defaults.get(k)) for r in batch_or_rows] for k in inferred_col_ids
                    }
            return batch_or_rows, dict(inferred_col_ids)

        written_local_rels: list[str] = []
        written_local_lock = threading.Lock()

        def _has_non_native_in_batch(batch_or_rows: Any, tagged_cols: set[str]) -> bool:
            if isinstance(batch_or_rows, dict):
                for cname, v in batch_or_rows.items():
                    if cname in tagged_cols:
                        return True
                    if isinstance(v, np.ndarray):
                        continue
                    if isinstance(v, (list, tuple)):
                        if any(not _is_native_scalar_or_array(x) for x in v):
                            return True
                    elif not _is_native_scalar_or_array(v):
                        return True
                return False
            if tagged_cols:
                return True
            return any(not _is_native_scalar_or_array(v) for r in batch_or_rows for v in r.values())

        def _encode_and_put(
            batch_or_rows: Any, col_ids_snap: dict[str, int]
        ) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
            eff_codecs = (
                {k: (codecs or {}).get(k, default_codec) for k in col_ids_snap} if default_codec is not None else codecs
            )
            ts_overrides: dict[str, int] = {}
            pack_input = batch_or_rows
            with codecs_lock:
                codecs_snap = dict(known_codecs)
            tagged_cols = {k for k, v in codecs_snap.items() if isinstance(v, dict) and v.get("kind") == "tagged"}
            col_batch: dict[str, Any] | None = None
            if _has_non_native_in_batch(batch_or_rows, tagged_cols):
                if isinstance(batch_or_rows, dict):
                    col_batch = dict(batch_or_rows)
                else:
                    col_batch = {k: [r.get(k) for r in batch_or_rows] for k in col_ids_snap}
                ser_cache: list[dict[str, Any] | None] | None = getattr(ser_map_tls, "cache", None)
                if ser_cache is None:
                    ser_cache = [None]
                    ser_map_tls.cache = ser_cache
                local_codecs: dict[str, dict[str, Any]] = {}
                for cname in col_ids_snap:
                    cvals = col_batch[cname]
                    if isinstance(cvals, np.ndarray):
                        continue
                    if isinstance(cvals, tuple):
                        cvals = list(cvals)
                        col_batch[cname] = cvals
                    if (
                        cname in tagged_cols
                        or not isinstance(cvals, list)
                        or any(not _is_native_scalar_or_array(v) for v in cvals)
                    ):
                        col_batch[cname] = _normalize_column_for_v2(
                            cname,
                            cvals,
                            ser_map_cache=ser_cache,
                            pytree_codecs_out=local_codecs,
                            col_meta=(existing_col_schemas or {}).get(cname),
                            existing_pytree_codecs=set(codecs_snap) or None,
                            existing_pytree_codec_map=codecs_snap or None,
                        )
                if local_codecs:
                    with codecs_lock:
                        for cname, codec in local_codecs.items():
                            prev = known_codecs.get(cname)
                            known_codecs[cname] = _merge_ingest_codec(cname, prev, codec) if prev is not None else codec
                            if pytree_codecs_out is not None:
                                prev_out = pytree_codecs_out.get(cname)
                                pytree_codecs_out[cname] = (
                                    _merge_ingest_codec(cname, prev_out, codec) if prev_out is not None else codec
                                )
                pack_input = col_batch
            if existing_col_schemas:
                from litdata.ldv2.crud import _apply_ts_overrides, _preserve_existing_col_dtypes

                if col_batch is None:
                    if isinstance(batch_or_rows, dict):
                        col_batch = dict(batch_or_rows)
                    else:
                        col_batch = {k: [r.get(k) for r in batch_or_rows] for k in col_ids_snap}
                ts_overrides = _preserve_existing_col_dtypes(col_batch, existing_col_schemas)
                pack_input = col_batch
            nrows, rust_cols, sdescs = infer_and_pack_columns(pack_input, col_ids_snap, codecs=eff_codecs)
            if nrows == 0:
                return 0, [], {}
            if ts_overrides:
                _apply_ts_overrides(rust_cols, sdescs, ts_overrides)
            if default_codec is not None:
                from litdata.ldv2.crud import _sanitize_bitpack_codecs

                _sanitize_bitpack_codecs(rust_cols)
            chunk_uuid = uuid.uuid4().hex
            w_opts: dict[str, Any] = {"num_rows": nrows, "chunk_uuid_hex": chunk_uuid}
            if enc_key_id is not None:
                w_opts["key_id"] = enc_key_id
            chunk_rel = f"chunks/{chunk_uuid[:2]}/{chunk_uuid}.ld2"
            cur_store = _track_store(self._get_store())
            is_local = cur_store.is_local()
            if hasattr(cur_store, "write_and_put_chunk"):
                if is_local and hasattr(cur_store, "sync_paths"):
                    # Defer per-chunk fsync to one parallel durability barrier before manifest commit.
                    w_opts["sync_file"] = False
                dir_json = cur_store.write_and_put_chunk(
                    chunk_rel, rust_cols, json.dumps(w_opts), dek, async_upload=not is_local
                )
                if is_local and hasattr(cur_store, "sync_paths"):
                    with written_local_lock:
                        written_local_rels.append(chunk_rel)
            else:
                c_bytes, dir_json = rs.ldv2_write_chunk(rust_cols, json.dumps(w_opts), dek)
                cur_store.put(chunk_rel, c_bytes, False)
            return nrows, sdescs, json.loads(dir_json)

        def _record_result(res: tuple[int, list[dict[str, Any]], dict[str, Any]]) -> None:
            nonlocal schema_descs, total_rows
            nrows, sdescs, entry = res
            if nrows == 0:
                return
            schema_descs = _merge_schema_descs(schema_descs or None, sdescs)
            dir_entries.append(entry)
            total_rows += nrows

        pool: ThreadPoolExecutor | None = None
        inflight: deque[Any] = deque()
        first_pending: tuple[Any, dict[str, int]] | None = None

        def _submit_batch(batch_or_rows: Any) -> None:
            nonlocal pool, first_pending
            if isinstance(batch_or_rows, dict):
                if not batch_or_rows:
                    return
                vals = list(batch_or_rows.values())
                if all(hasattr(v, "__len__") and getattr(v, "ndim", None) != 0 and len(v) == 0 for v in vals):
                    return
            elif not batch_or_rows:
                return
            prepared_batch, col_ids_snap = _prepare_batch(batch_or_rows)
            if write_workers <= 1:
                _record_result(_encode_and_put(prepared_batch, col_ids_snap))
                return
            if pool is None:
                if first_pending is None:
                    first_pending = (prepared_batch, col_ids_snap)
                    return
                pool = ThreadPoolExecutor(max_workers=write_workers)
                b0, c0 = first_pending
                first_pending = None
                inflight.append(pool.submit(_encode_and_put, b0, c0))
            while len(inflight) >= write_workers:
                _record_result(inflight.popleft().result())
            inflight.append(pool.submit(_encode_and_put, prepared_batch, col_ids_snap))

        had_error = False
        try:
            if columnar_batches:
                for batch in records:
                    if not batch:
                        continue
                    if not isinstance(batch, dict):
                        raise TypeError(f"columnar_batches expects dict batches, got {type(batch).__name__}")
                    lengths: dict[str, int] = {}
                    for bk, bv in batch.items():
                        if isinstance(bv, np.ndarray) and bv.ndim == 0:
                            raise ValueError(f"Column {bk!r} in columnar batch cannot be a 0-D array")
                        if isinstance(bv, (str, bytes, bytearray, memoryview)) or not hasattr(bv, "__len__"):
                            raise TypeError(f"Column {bk!r} in columnar batch must be a sized sequence/array")
                        lengths[bk] = len(bv)
                    unique_lens = set(lengths.values())
                    if len(unique_lens) > 1:
                        raise ValueError(f"Columnar batch columns have mismatched lengths: {lengths}")
                    n_b = next(iter(unique_lens))
                    if n_b == 0:
                        continue
                    step = max_rows
                    if chunk_bytes > 0 and n_b > 1:
                        # Estimate average bytes per row so chunk_bytes splits huge columnar batches too.
                        est_batch_bytes = 0
                        for bv in batch.values():
                            if isinstance(bv, np.ndarray):
                                est_batch_bytes += int(bv.nbytes)
                            elif isinstance(bv, (list, tuple)):
                                sample_k = min(len(bv), 64)
                                sample_bytes = sum(
                                    len(x)
                                    if isinstance(x, (bytes, bytearray, memoryview, str))
                                    else (int(x.nbytes) if isinstance(x, np.ndarray) else 8)
                                    for x in bv[:sample_k]
                                )
                                est_batch_bytes += int((sample_bytes / max(sample_k, 1)) * len(bv))
                            else:
                                est_batch_bytes += 8 * n_b
                        if est_batch_bytes > chunk_bytes:
                            rows_per_budget = max(1, int(n_b * (chunk_bytes / est_batch_bytes)))
                            step = min(step, rows_per_budget)
                    if n_b > step:
                        for start in range(0, n_b, step):
                            end = min(n_b, start + step)
                            _submit_batch({k: v[start:end] for k, v in batch.items()})
                    else:
                        _submit_batch(batch)
            else:
                for rec in records:
                    buf.append(rec)
                    est_bytes += _estimate_row_bytes(rec)
                    if len(buf) >= max_rows or (chunk_bytes > 0 and est_bytes >= chunk_bytes):
                        chunk_rows = buf
                        buf = []
                        est_bytes = 0
                        _submit_batch(chunk_rows)
                if buf:
                    chunk_rows = buf
                    buf = []
                    est_bytes = 0
                    _submit_batch(chunk_rows)

            if first_pending is not None:
                b0, c0 = first_pending
                first_pending = None
                _record_result(_encode_and_put(b0, c0))
            while inflight:
                _record_result(inflight.popleft().result())
        except BaseException:
            had_error = True
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            flush_err: Exception | None = None
            for st in used_stores:
                if hasattr(st, "flush_uploads"):
                    try:
                        st.flush_uploads()
                    except Exception as exc:
                        if flush_err is None:
                            flush_err = exc
            if not had_error and flush_err is None and written_local_rels:
                for st in used_stores:
                    if st.is_local() and hasattr(st, "sync_paths"):
                        try:
                            st.sync_paths(written_local_rels)
                        except Exception as exc:
                            if flush_err is None:
                                flush_err = exc
                        break
            if not had_error and flush_err is not None:
                raise flush_err

        return dir_entries, schema_descs, total_rows, []

    def _pack_and_upload_base_pages(
        self, dir_entries: list[dict[str, Any]]
    ) -> tuple[list[list[int]], list[int], list[int], list[str]]:
        if not dir_entries:
            return [], [], [], []
        store = self._get_store()
        # Estimate directory entry bytes using exact wire sizes: 104 + 112*spans + 24*zone_maps
        sample = dir_entries[0]
        max_spans = max((len(e.get("spans", [])) for e in dir_entries), default=0)
        omit_spans = max_spans > 64
        effective_spans = 0 if omit_spans else len(sample.get("spans", []))
        entry_bytes = 104 + 112 * effective_spans + 24 * len(sample.get("zone_maps", []))
        per_page = rs.ldv2_compute_chunks_per_page(entry_bytes)

        page_hashes: list[list[int]] = []
        page_rows: list[int] = []
        page_chunks: list[int] = []
        ca_keys: list[str] = []
        to_upload: list[tuple[str, bytes, bool]] = []
        for i in range(0, len(dir_entries), per_page):
            chunk_slice = dir_entries[i : i + per_page]
            p_bytes, p_hash_hex = rs.ldv2_encode_base_dir_page(json.dumps(chunk_slice), omit_spans)
            p_path = f"pages/{p_hash_hex}.ldm"
            to_upload.append((p_path, p_bytes, False))  # Always unconditional PutObject (resurrection guard!)
            ca_keys.append(p_path)
            page_hashes.append(_hex_to_uuid_list(p_hash_hex))
            page_rows.append(sum(int(e["num_rows"]) for e in chunk_slice))
            page_chunks.append(len(chunk_slice))
        if len(to_upload) > 1 and hasattr(store, "put_many"):
            store.put_many(to_upload, 32)
        else:
            for p_path, p_bytes, no_cache in to_upload:
                store.put(p_path, p_bytes, no_cache)
        return page_hashes, page_rows, page_chunks, ca_keys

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
        key_id: int | None = None,
        rollback_of_snapshot_id: str | None = None,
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
        if rollback_of_snapshot_id:
            new_root["meta"]["rollback_of_snapshot_id"] = rollback_of_snapshot_id
        else:
            new_root["meta"]["rollback_of_snapshot_id"] = None
        new_root["commit_meta"] = {
            "message": message,
            "author": author,
            "metadata": list((metadata or {}).items()),
        }

        enc_key_id, dek = self._resolve_write_encryption(key_id)
        ldsm_bytes = rs.ldv2_encode_ldsm(json.dumps(new_root), enc_key_id, dek)
        store.put(f"snapshots/{snap_id}.ldm", ldsm_bytes, False)

        # Zombie-writer fence + content-addressed resurrection guard BEFORE CAS flip!
        lease.assert_and_renew_before_commit(newly_written_ca_keys)
        store = self._get_store()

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
        except FileNotFoundError as exc:
            raise BranchDeletedError(f"Branch {branch_name!r} was deleted mid-transaction") from exc
        except rs.Ldv2CasConflictError as exc:
            try:
                store.head(f"refs/branches/{branch_name}")
            except FileNotFoundError:
                raise BranchDeletedError(f"Branch {branch_name!r} was deleted mid-transaction") from exc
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
                if pid in out:
                    if out[pid][1].seq >= s.seq:
                        raise VerificationError(
                            f"Snapshot DAG cycle: {s.id} (seq={s.seq}) -> {pid} (seq={out[pid][1].seq})"
                        )
                    continue
                try:
                    ps = self.snapshot(pid)
                    if ps.seq >= s.seq:
                        raise VerificationError(f"Snapshot DAG cycle: {s.id} (seq={s.seq}) -> {pid} (seq={ps.seq})")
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

        # Keep only maximal common ancestors in O(|V| + |E|): if u is a strict ancestor of v
        # where both u, v in common, every node on any v -> ... -> u path is also in common,
        # so u appears as a direct parent of some node in common.
        non_maximal: set[str] = set()
        for cid in common:
            for pid in anc_a[cid][1].parent_ids:
                if pid in common:
                    non_maximal.add(pid)
        lcas = [cid for cid in common if cid not in non_maximal]
        if len(lcas) > 1:
            raise AmbiguousMergeBaseError(
                f"Criss-cross merge history has multiple incomparable LCAs: {sorted(lcas)}; pass explicit base="
            )
        return anc_a[lcas[0]][1]

    # -------------------------------------------------------------------------
    # Data-First Read & Write Delegation (targets `self.active_branch`)
    # -------------------------------------------------------------------------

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

    def view(
        self,
        name: str,
        *,
        branch: str | None = None,
        columns: Sequence[str] | None = None,
    ) -> BranchView:
        """Return a lightweight handle bound to selection view ``name`` on the active (or specified) branch."""
        return self.branch(branch or self._active_branch_name).view(name, columns=columns)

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
        return f"Repo:     {self.uri}\nBranch:   {self._active_branch_name}\n" + self.snapshot().info()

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

    def append(
        self,
        records: Any,
        *,
        chunk_size: int | None = None,
        chunk_bytes: int | str = "64MB",
        compression: str | tuple[int, int] | None = None,
        codecs: dict[str, tuple[int, int]] | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
        columnar_batches: bool = False,
        pytree_spec_json: str = "{}",
    ) -> Snapshot:
        """Append records to the active branch (auto-initializing the repo/branch if it does not exist yet)."""
        try:
            br = self.branch(self._active_branch_name)
        except BranchNotFoundError:
            return self.optimize(
                None,
                records,
                branch=self._active_branch_name,
                mode="create",
                chunk_size=chunk_size,
                chunk_bytes=chunk_bytes,
                compression=compression,
                codecs=codecs,
                message=message,
                author=author,
                metadata=metadata,
                key_id=key_id,
                columnar_batches=columnar_batches,
                pytree_spec_json=pytree_spec_json,
            )
        return br.append(
            records,
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            compression=compression,
            codecs=codecs,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
            columnar_batches=columnar_batches,
            pytree_spec_json=pytree_spec_json,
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
        return self.branch(self._active_branch_name).update(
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
        return self.branch(self._active_branch_name).delete(
            where,
            indices=indices,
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
        max_workers: int | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        return self.branch(self._active_branch_name).upsert(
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
        return self.branch(self._active_branch_name).add_columns(
            fn_or_cls,
            input_columns=input_columns,
            layer=layer,
            batch_size=batch_size,
            replace=replace,
            codecs=codecs,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
            max_workers=max_workers,
            chunk_indices=chunk_indices,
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
        return self.branch(self._active_branch_name).rename_columns(
            mapping, message=message, author=author, metadata=metadata, key_id=key_id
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
        return self.branch(self._active_branch_name).drop_columns(
            names, message=message, author=author, metadata=metadata, key_id=key_id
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
        return self.branch(self._active_branch_name).cast_columns(
            mapping, message=message, author=author, metadata=metadata, key_id=key_id
        )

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
        return self.branch(self._active_branch_name).create_view(
            name,
            where=where,
            weights=weights,
            input_columns=input_columns,
            parent_view=parent_view,
            overwrite=overwrite,
            exist_ok=exist_ok,
            max_workers=max_workers,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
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
        return self.branch(self._active_branch_name).drop_view(
            name,
            missing_ok=missing_ok,
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
        )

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
        return self.branch(self._active_branch_name).refresh_views(
            views=views,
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
        return self.branch(self._active_branch_name).compact(
            chunk_bytes=chunk_bytes,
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

    def rollback(
        self,
        target_ref: RefLike,
        *,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        return self.branch(self._active_branch_name).rollback(
            target_ref, message=message, author=author, metadata=metadata, key_id=key_id
        )

    def merge(
        self,
        other: RefLike,
        *,
        base: RefLike | None = None,
        message: str = "",
        author: str = "",
        metadata: dict[str, str] | None = None,
        key_id: int | None = None,
    ) -> Snapshot:
        return self.branch(self._active_branch_name).merge(
            other, base=base, message=message, author=author, metadata=metadata, key_id=key_id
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
        return self.branch(self._active_branch_name).transaction(
            message=message,
            author=author,
            metadata=metadata,
            key_id=key_id,
            strategy=strategy,
            max_workers=max_workers,
        )

    def __repr__(self) -> str:
        if self._active_branch_name != "main":
            return f"DatasetRepo(uri={self.uri!r}, branch={self._active_branch_name!r})"
        return f"DatasetRepo(uri={self.uri!r})"


def create_dataset(
    uri: str | Any,
    data: Any = None,
    *,
    fn: Callable[[Any], Any] | None = None,
    branch: str = "main",
    mode: str = "create",
    chunk_size: int | None = None,
    chunk_bytes: int | str = "64MB",
    compression: str | tuple[int, int] | None = None,
    num_workers: int = 1,
    codecs: dict[str, tuple[int, int]] | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
    columnar_batches: bool = False,
    column_types: dict[str, Any] | None = None,
    storage_options: dict[str, str] | None = None,
    dek_map: dict[int, bytes] | None = None,
    default_key_id: int | None = None,
    encryption: Any = None,
    require_encryption: bool | None = None,
    cache_dir: str | None = None,
    cache_block_size: int | None = None,
    cache_max_bytes: int | None = None,
    allow_unsafe_local_fs: bool = False,
    single_writer: bool = False,
) -> DatasetRepo:
    """Create a new versioned LDV2 dataset at ``uri`` (alias for ``DatasetRepo.create``)."""
    return DatasetRepo.create(
        uri,
        data,
        fn=fn,
        branch=branch,
        mode=mode,
        chunk_size=chunk_size,
        chunk_bytes=chunk_bytes,
        compression=compression,
        num_workers=num_workers,
        codecs=codecs,
        message=message,
        author=author,
        metadata=metadata,
        key_id=key_id,
        columnar_batches=columnar_batches,
        column_types=column_types,
        storage_options=storage_options,
        dek_map=dek_map,
        default_key_id=default_key_id,
        encryption=encryption,
        require_encryption=require_encryption,
        cache_dir=cache_dir,
        cache_block_size=cache_block_size,
        cache_max_bytes=cache_max_bytes,
        allow_unsafe_local_fs=allow_unsafe_local_fs,
        single_writer=single_writer,
    )


def open_dataset(
    uri: str | Any,
    *,
    branch: str = "main",
    storage_options: dict[str, str] | None = None,
    dek_map: dict[int, bytes] | None = None,
    default_key_id: int | None = None,
    encryption: Any = None,
    require_encryption: bool | None = None,
    cache_dir: str | None = None,
    cache_block_size: int | None = None,
    cache_max_bytes: int | None = None,
    allow_unsafe_local_fs: bool = False,
    single_writer: bool = False,
) -> DatasetRepo:
    """Open an existing versioned LDV2 dataset at ``uri`` (alias for ``DatasetRepo.open``)."""
    return DatasetRepo.open(
        uri,
        branch=branch,
        storage_options=storage_options,
        dek_map=dek_map,
        default_key_id=default_key_id,
        encryption=encryption,
        require_encryption=require_encryption,
        cache_dir=cache_dir,
        cache_block_size=cache_block_size,
        cache_max_bytes=cache_max_bytes,
        allow_unsafe_local_fs=allow_unsafe_local_fs,
        single_writer=single_writer,
    )


def open_or_create_dataset(
    uri: str | Any,
    data: Any = None,
    *,
    fn: Callable[[Any], Any] | None = None,
    branch: str = "main",
    chunk_size: int | None = None,
    chunk_bytes: int | str = "64MB",
    compression: str | tuple[int, int] | None = None,
    num_workers: int = 1,
    codecs: dict[str, tuple[int, int]] | None = None,
    message: str = "",
    author: str = "",
    metadata: dict[str, str] | None = None,
    key_id: int | None = None,
    columnar_batches: bool = False,
    column_types: dict[str, Any] | None = None,
    storage_options: dict[str, str] | None = None,
    dek_map: dict[int, bytes] | None = None,
    default_key_id: int | None = None,
    encryption: Any = None,
    require_encryption: bool | None = None,
    cache_dir: str | None = None,
    cache_block_size: int | None = None,
    cache_max_bytes: int | None = None,
    allow_unsafe_local_fs: bool = False,
    single_writer: bool = False,
) -> DatasetRepo:
    """Open an existing LDV2 dataset at ``uri`` or initialize a new one (alias for ``DatasetRepo.open_or_create``)."""
    return DatasetRepo.open_or_create(
        uri,
        data,
        fn=fn,
        branch=branch,
        chunk_size=chunk_size,
        chunk_bytes=chunk_bytes,
        compression=compression,
        num_workers=num_workers,
        codecs=codecs,
        message=message,
        author=author,
        metadata=metadata,
        key_id=key_id,
        columnar_batches=columnar_batches,
        column_types=column_types,
        storage_options=storage_options,
        dek_map=dek_map,
        default_key_id=default_key_id,
        encryption=encryption,
        require_encryption=require_encryption,
        cache_dir=cache_dir,
        cache_block_size=cache_block_size,
        cache_max_bytes=cache_max_bytes,
        allow_unsafe_local_fs=allow_unsafe_local_fs,
        single_writer=single_writer,
    )


def __getattr__(name: str) -> Any:
    if name == "Ldv2StreamingDataset":
        return _build_ldv2_streaming_dataset_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Branch",
    "BranchView",
    "DatasetRepo",
    "DatasetView",
    "DiffReport",
    "GcReport",
    "Ldv2FastWorkerIter",
    "Ldv2SharedPlan",
    "RefLike",
    "Snapshot",
    "SnapshotView",
    "Tag",
    "Transaction",
    "VerifyReport",
    "_CLOUD_SCHEMES",
    "_compute_three_way_merge",
    "_estimate_row_bytes",
    "_ldv2_chunk_rows",
    "_ldv2_compute_worker_slices",
    "_ldv2_shard_order",
    "_merge_schema_descs",
    "_normalize_local_uri",
    "build_ldv2_canonical_visits",
    "create_dataset",
    "open_dataset",
    "open_or_create_dataset",
]
