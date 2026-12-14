# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Strict-order Peterson-barrier two-phase garbage collector (``repo.gc()``)."""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from litdata.ldv2._helpers import _ZERO_HASH_HEX, rs
from litdata.ldv2.exceptions import GcAbortedError

WRITER_HB_TTL_MS = (2 * 3600 + 15 * 60) * 1000  # 2h + 15m grace
READER_LEASE_GRACE_MS = 15 * 60 * 1000  # 15m grace
DEFAULT_READER_TTL_MS = 4 * 3600 * 1000  # 4h default
BIRTH_WATERMARK_MARGIN_MS = 15 * 60 * 1000  # 15m clock margin
GC_LOCK_TTL_MS = 15 * 60 * 1000  # 15m TTL
GC_LOCK_TAKEOVER_MS = 30 * 60 * 1000  # gc_lock_ttl + max_request_auth_lifetime (30m)
GC_LOCK_ZOMBIE_LIMIT_SECS = 10 * 60.0  # gc_lock_ttl - 5m

# Scoped enumeration: GC ONLY touches these 6 data/metadata prefixes (+ expired leases & probes).
# NEVER enumerates or deletes `profiles/*`, `.commit.lock`, `HEAD`, or legacy v1 files (`index.json`, `chunk-*.bin`).
LDV2_SCOPED_PREFIXES = (
    "snapshots/",
    "pages/",
    "chunks/",
    "sidecars/",
    "sidecar_pages/",
    "selections/",
    "deletions/",
)


@dataclass
class GcReport:
    gc_tx: str
    dry_run: bool
    live_snapshots: set[str] = field(default_factory=set)
    candidate_snapshots: list[str] = field(default_factory=list)
    deleted_snapshots: list[str] = field(default_factory=list)
    deleted_pages: list[str] = field(default_factory=list)
    deleted_chunks: list[str] = field(default_factory=list)
    deleted_leases: list[str] = field(default_factory=list)
    deleted_temp_files: list[str] = field(default_factory=list)
    bytes_reclaimed: int = 0


def _list_prefix(store: Any, prefix: str) -> list[dict[str, Any]]:
    return json.loads(store.list_prefix(prefix))


def _evaluate_paired_writer_leases(
    writer_entries: list[dict[str, Any]],
    server_now_ms: int,
    writer_ttl_ms: int = WRITER_HB_TTL_MS,
    store: Any = None,
) -> tuple[int | None, list[tuple[str, tuple[str, int, str | None] | None, tuple[str, int, str | None] | None]]]:
    """Evaluates paired ``(<tx>.born, <tx>.hb)`` writer leases using server-clock TTLs.

    Returns:
      - `min_active_born_ms`: minimum server `LastModified` across all active writers (or `None`)
      - `expired_pairs`: list of `(tx_id, hb_path_or_none, born_path_or_none)` safe to sweep
        (deleting `.hb` BEFORE `.born`).

    FAIL-CLOSED: Raises `GcAbortedError` if any unexpired `.hb` lacks a matching `.born`!
    """
    borns: dict[str, dict[str, Any]] = {}
    hbs: dict[str, dict[str, Any]] = {}
    for ent in writer_entries:
        p = ent["path"]
        name = p.rsplit("/", 1)[-1]
        if name.endswith(".born"):
            borns[name[: -len(".born")]] = ent
        elif name.endswith(".hb"):
            hbs[name[: -len(".hb")]] = ent

    all_txs = set(borns.keys()) | set(hbs.keys())
    min_active_born_ms: int | None = None
    expired_pairs: list[tuple[str, tuple[str, int, str | None] | None, tuple[str, int, str | None] | None]] = []

    for tx in sorted(all_txs):
        born_ent = borns.get(tx)
        hb_ent = hbs.get(tx)

        eff_ttl_ms = writer_ttl_ms
        hb_mtime_ms = int(hb_ent["last_modified_unix_ms"]) if hb_ent is not None else 0
        hb_etag = hb_ent.get("e_tag") if hb_ent is not None else None
        born_mtime_ms = int(born_ent["last_modified_unix_ms"]) if born_ent is not None else 0
        born_etag = born_ent.get("e_tag") if born_ent is not None else None
        if store is not None:
            for kind, meta_ent in (("hb", hb_ent), ("born", born_ent)):
                if meta_ent is None:
                    continue
                try:
                    raw, meta_json = store.get(meta_ent["path"])
                    obj = json.loads(raw.decode("utf-8"))
                    hb_ttl_secs = obj.get("hb_ttl_secs")
                    if hb_ttl_secs is not None and float(hb_ttl_secs) > 0:
                        eff_ttl_ms = max(eff_ttl_ms, int(float(hb_ttl_secs) * 1000) + READER_LEASE_GRACE_MS)
                    if meta_json:
                        m = json.loads(meta_json)
                        get_mtime_ms = int(m.get("last_modified_unix_ms", 0))
                        if kind == "hb":
                            hb_mtime_ms = max(hb_mtime_ms, get_mtime_ms)
                            hb_etag = m.get("e_tag", hb_etag)
                        else:
                            born_mtime_ms = max(born_mtime_ms, get_mtime_ms)
                            born_etag = m.get("e_tag", born_etag)
                    break
                except FileNotFoundError:
                    # Lease file was cleanly deleted between LIST and GET — do not treat stale listing as live!
                    if kind == "hb":
                        hb_ent = None
                        hb_mtime_ms = 0
                        hb_etag = None
                    else:
                        born_ent = None
                        born_mtime_ms = 0
                        born_etag = None
                    continue
                except Exception as exc:
                    raise GcAbortedError(
                        f"Fail-closed GC abort: unreadable writer lease {meta_ent['path']!r}: {exc}"
                    ) from exc

        hb_unexpired = hb_ent is not None and (server_now_ms - hb_mtime_ms) <= eff_ttl_ms
        born_recent = born_ent is not None and (server_now_ms - born_mtime_ms) <= eff_ttl_ms

        # CRITICAL FAIL-CLOSED INVARIANT:
        # An unexpired .hb without a matching .born in the initial LIST might reflect a concurrent
        # WriterLease.acquire() that created .born then .hb while LIST was paginating. Probe .born
        # directly via HEAD before aborting fail-closed.
        if hb_unexpired and born_ent is None and store is not None:
            born_path = f"leases/writers/{tx}.born"
            try:
                bmeta = json.loads(store.head(born_path))
                born_ent = {
                    "path": born_path,
                    "last_modified_unix_ms": int(bmeta["last_modified_unix_ms"]),
                    "e_tag": bmeta.get("e_tag"),
                }
                born_mtime_ms = int(born_ent["last_modified_unix_ms"])
                born_etag = born_ent.get("e_tag")
                born_recent = (server_now_ms - born_mtime_ms) <= eff_ttl_ms
            except FileNotFoundError:
                pass
            except Exception as exc:
                raise GcAbortedError(
                    f"Fail-closed GC abort: failed probing writer birth marker {born_path!r}: {exc}"
                ) from exc

        if hb_unexpired and born_ent is None:
            assert hb_ent is not None
            raise GcAbortedError(
                f"Fail-closed GC abort: observed unexpired writer heartbeat {hb_ent['path']!r} "
                f"with no matching .born marker"
            )

        if hb_unexpired or born_recent:
            assert born_ent is not None
            b_ms = born_mtime_ms
            min_active_born_ms = b_ms if min_active_born_ms is None else min(min_active_born_ms, b_ms)
        elif hb_ent is not None or born_ent is not None:
            expired_pairs.append(
                (
                    tx,
                    (hb_ent["path"], hb_mtime_ms, hb_etag) if hb_ent is not None else None,
                    (born_ent["path"], born_mtime_ms, born_etag) if born_ent is not None else None,
                )
            )

    return min_active_born_ms, expired_pairs


def _evaluate_reader_leases(
    store: Any,
    reader_entries: list[dict[str, Any]],
    server_now_ms: int,
) -> tuple[set[str], list[tuple[str, int, str | None]]]:
    """Returns `(pinned_snapshot_ids, expired_reader_lease_specs)`."""
    pinned: set[str] = set()
    expired: list[tuple[str, int, str | None]] = []
    valid_entries = [ent for ent in reader_entries if len(ent["path"].split("/")) >= 4]
    if not valid_entries:
        return pinned, expired

    for ent in valid_entries:
        path = ent["path"]
        parts = path.split("/")
        # Expected: leases/readers/<snapshot_id>/<job_id>.json
        snap_id = parts[2]
        ttl_ms = DEFAULT_READER_TTL_MS
        get_mtime_ms = 0
        eff_etag = ent.get("e_tag")
        try:
            # Always read via `store.get` (not `get_many`) so fresh server `last_modified_unix_ms`
            # and `e_tag` metadata are preserved for accurate expiry & Phase-4 resurrection checks.
            raw, meta_json = store.get(path)
            doc = json.loads(raw.decode("utf-8"))
            if "ttl_secs" in doc:
                ttl_ms = int(float(doc["ttl_secs"]) * 1000)
            if meta_json:
                m = json.loads(meta_json)
                get_mtime_ms = int(m.get("last_modified_unix_ms", 0))
                eff_etag = m.get("e_tag", eff_etag)
        except FileNotFoundError:
            continue
        except Exception as exc:
            raise GcAbortedError(f"Fail-closed GC abort: unreadable reader lease {path!r}: {exc}") from exc

        eff_mtime_ms = max(int(ent["last_modified_unix_ms"]), get_mtime_ms)
        if (server_now_ms - eff_mtime_ms) <= (ttl_ms + READER_LEASE_GRACE_MS):
            pinned.add(snap_id)
        else:
            expired.append((path, eff_mtime_ms, eff_etag))
    return pinned, expired


def _read_snapshot_root(
    store: Any,
    snapshot_id: str,
    dek_map: dict[int, bytes] | None,
    require_encryption: bool,
) -> tuple[dict[str, Any], int]:
    """Reads & decodes `snapshots/<snapshot_id>.ldm`, returning `(snapshot_dict, last_modified_unix_ms)`."""
    raw, meta_json = store.get(f"snapshots/{snapshot_id}.ldm")
    meta = json.loads(meta_json)
    snap_json = rs.ldv2_decode_ldsm(raw, dek_map, require_encryption)
    return json.loads(snap_json), int(meta["last_modified_unix_ms"])


def _compute_live_snapshots_and_keys(
    store: Any,
    server_now_ms: int,
    retention_hours: float,
    min_retained_snapshots: int,
    dek_map: dict[int, bytes] | None,
    require_encryption: bool,
    writer_ttl_ms: int = WRITER_HB_TTL_MS,
    heartbeat_cb: Callable[[], None] | None = None,
    orphan_grace_ms: int = 0,
) -> tuple[
    set[str],  # live_snapshots
    set[str],  # live_object_keys
    int | None,  # min_active_writer_born_ms
    list[tuple[str, tuple[str, int, str | None] | None, tuple[str, int, str | None] | None]],  # expired_writer_pairs
    list[tuple[str, int, str | None]],  # expired_reader_specs
]:
    """Executes the mandatory Peterson sequential scan order:
    STEP A: list `leases/writers/*` and `leases/readers/*` FIRST
    STEP B: ONLY AFTER Step A completes, list `refs/branches/*` and `refs/tags/*`
    STEP C: Traverse snapshots & pages to compute the full live object key set!
    """
    # --- STEP A: Leases FIRST (mandatory Peterson scan order!) ---
    writer_entries = _list_prefix(store, "leases/writers/")
    reader_entries = _list_prefix(store, "leases/readers/")
    min_active_born_ms, expired_writer_pairs = _evaluate_paired_writer_leases(
        writer_entries, server_now_ms, writer_ttl_ms=writer_ttl_ms, store=store
    )
    pinned_by_readers, expired_reader_paths = _evaluate_reader_leases(store, reader_entries, server_now_ms)

    # --- STEP B: Refs SECOND (never before or in parallel with leases!) ---
    branch_entries = _list_prefix(store, "refs/branches/")
    tag_entries = _list_prefix(store, "refs/tags/")

    tag_roots: set[str] = set()
    for ent in tag_entries:
        try:
            raw, _ = store.get(ent["path"])
            ref = json.loads(raw.decode("utf-8"))
            tag_roots.add(ref["snapshot_id"])
        except FileNotFoundError:
            continue
        except Exception as exc:
            raise GcAbortedError(f"Fail-closed GC abort: unreadable tag ref {ent['path']!r}: {exc}") from exc

    branch_roots: set[str] = set()
    for ent in branch_entries:
        try:
            raw, _ = store.get(ent["path"])
            ref = json.loads(raw.decode("utf-8"))
            branch_roots.add(ref["snapshot_id"])
        except FileNotFoundError:
            continue
        except Exception as exc:
            raise GcAbortedError(f"Fail-closed GC abort: unreadable branch ref {ent['path']!r}: {exc}") from exc

    # --- STEP C: BFS with visited set to compute live snapshots ---
    retention_ms = int(retention_hours * 3600 * 1000)
    live_snapshots: set[str] = set()
    decoded_cache: dict[str, tuple[dict[str, Any], int]] = {}
    seq_by_sid: dict[str, int] = {}

    def _load(sid: str) -> tuple[dict[str, Any], int] | None:
        if sid in decoded_cache:
            return decoded_cache[sid]
        try:
            snap, mtime_ms = _read_snapshot_root(store, sid, dek_map, require_encryption)
            decoded_cache[sid] = (snap, mtime_ms)
            seq_by_sid[sid] = int(snap["meta"]["seq"])
            return snap, mtime_ms
        except FileNotFoundError:
            return None
        except Exception as exc:
            raise GcAbortedError(f"Fail-closed GC abort: corrupted snapshot {sid!r}: {exc}") from exc

    # 1. Permanent roots: tags & active reader leases (fail-closed if any pinned snapshot is missing)
    for sid in tag_roots | pinned_by_readers:
        res = _load(sid)
        if res is None:
            raise GcAbortedError(
                f"Fail-closed GC abort: tag or active reader lease references missing snapshot {sid!r}"
            )
        live_snapshots.add(sid)

    # 2. Branch heads + ancestors within retention_hours OR shortest-path min_retained_snapshots hops
    for head_sid in branch_roots:
        visited: set[str] = set()
        queue: deque[tuple[str, int, int | None]] = deque([(head_sid, 0, None)])
        while queue:
            sid, depth, expected_lt_seq = queue.popleft()
            res = _load(sid)
            if res is None:
                # Historical ancestor already pruned in an earlier GC cycle -> normal termination
                if depth == 0:
                    raise GcAbortedError(f"Fail-closed GC abort: branch head snapshot {sid!r} is missing")
                continue
            snap, mtime_ms = res
            child_seq = int(snap["meta"]["seq"])
            if expected_lt_seq is not None and child_seq >= expected_lt_seq:
                raise GcAbortedError(
                    f"Fail-closed GC abort: snapshot DAG cycle or non-monotonic seq at {sid!r} "
                    f"(seq={child_seq} >= child_seq={expected_lt_seq})"
                )
            if sid in visited:
                continue
            visited.add(sid)

            within_hops = depth < max(1, min_retained_snapshots)
            within_time = (server_now_ms - mtime_ms) <= retention_ms
            if depth == 0 or within_hops or within_time:
                live_snapshots.add(sid)
                for parent_sid in snap["meta"].get("parent_snapshot_ids", []):
                    # Check parent_seq >= child_seq BEFORE `if parent_sid not in visited:` so
                    # cycles like A -> B -> A are always detected immediately!
                    if parent_sid in seq_by_sid and seq_by_sid[parent_sid] >= child_seq:
                        raise GcAbortedError(f"Fail-closed GC abort: snapshot DAG cycle at {sid!r} -> {parent_sid!r}")
                    if parent_sid not in visited:
                        queue.append((parent_sid, depth + 1, child_seq))

    # 3. Unreferenced grace-period snapshots (`mtime >= watermark`): any snapshot that will survive
    #    GC due to `orphan_grace_ms` or an active writer birth watermark MUST also protect all of
    #    its older pages, chunks, sidecars, selection views, and deletion vectors so GC never leaves
    #    a surviving snapshot dangling or races with a concurrent ReaderLease Peterson barrier.
    watermark_ms = server_now_ms - orphan_grace_ms
    if min_active_born_ms is not None:
        watermark_ms = min(watermark_ms, min_active_born_ms - BIRTH_WATERMARK_MARGIN_MS)
    for ent in _list_prefix(store, "snapshots/"):
        p = ent["path"]
        if not p.endswith(".ldm"):
            continue
        if int(ent["last_modified_unix_ms"]) >= watermark_ms:
            sid = p[len("snapshots/") : -len(".ldm")]
            if sid not in live_snapshots:
                res = _load(sid)
                if res is not None:
                    live_snapshots.add(sid)

    # --- STEP D: Collect all reachable object keys across every live snapshot ---
    live_keys: set[str] = set()
    seen_base_pages: set[str] = set()
    seen_sidecar_pages: set[str] = set()

    for sid in live_snapshots:
        if heartbeat_cb is not None:
            heartbeat_cb()
        live_keys.add(f"snapshots/{sid}.ldm")
        snap, _ = decoded_cache[sid]

        # Base directory pages -> base chunks
        for h_bytes in snap["base_pages"]["page_hashes"]:
            if heartbeat_cb is not None:
                heartbeat_cb()
            h_hex = bytes(h_bytes).hex()
            if h_hex == _ZERO_HASH_HEX:
                continue
            page_path = f"pages/{h_hex}.ldm"
            live_keys.add(page_path)
            if page_path not in seen_base_pages:
                seen_base_pages.add(page_path)
                try:
                    p_raw, _ = store.get(page_path)
                    if rs.ldv2_blake3_256_hex(p_raw) != h_hex:
                        raise GcAbortedError(f"BLAKE3-256 hash mismatch for {page_path!r}")
                    kind, entries_json = rs.ldv2_decode_dir_page(p_raw)
                    if kind != "base":
                        raise GcAbortedError(f"Expected base dir page at {page_path!r}")
                    for ent in json.loads(entries_json):
                        cu = ent["chunk_uuid_hex"]
                        live_keys.add(f"chunks/{cu[:2]}/{cu}.ld2")
                except GcAbortedError:
                    raise
                except Exception as exc:
                    raise GcAbortedError(f"Fail-closed GC abort: unreadable base page {page_path!r}: {exc}") from exc

        # Sidecar directory pages -> sidecar chunks
        for layer in snap.get("sidecar_layers", []):
            lname = layer["layer_name"]
            for h_bytes in layer["sidecar_page_hashes"]:
                if heartbeat_cb is not None:
                    heartbeat_cb()
                h_hex = bytes(h_bytes).hex()
                if h_hex == _ZERO_HASH_HEX:
                    continue
                sp_path = f"sidecar_pages/{lname}/{h_hex}.ldm"
                live_keys.add(sp_path)
                if sp_path not in seen_sidecar_pages:
                    seen_sidecar_pages.add(sp_path)
                    try:
                        p_raw, _ = store.get(sp_path)
                        if rs.ldv2_blake3_256_hex(p_raw) != h_hex:
                            raise GcAbortedError(f"BLAKE3-256 hash mismatch for {sp_path!r}")
                        kind, slots_json = rs.ldv2_decode_dir_page(p_raw)
                        if kind != "sidecar":
                            raise GcAbortedError(f"Expected sidecar dir page at {sp_path!r}")
                        for slot in json.loads(slots_json):
                            if slot is not None:
                                su = slot["sidecar_uuid_hex"]
                                live_keys.add(f"sidecars/{su[:2]}/{su}.col.ld2")
                    except GcAbortedError:
                        raise
                    except Exception as exc:
                        raise GcAbortedError(
                            f"Fail-closed GC abort: unreadable sidecar page {sp_path!r}: {exc}"
                        ) from exc

        # Selection view pages (LDSV)
        for view in snap.get("selection_views", []):
            vname = view["view_name"]
            for h_bytes in view["view_page_hashes"]:
                h_hex = bytes(h_bytes).hex()
                if h_hex == _ZERO_HASH_HEX:
                    continue
                live_keys.add(f"selections/{vname}/{h_hex}.lds")

        # Deletion vector pages (LDSV tombstones)
        dv = snap.get("deletion_vector")
        if dv:
            for h_bytes in dv.get("del_page_hashes", []):
                h_hex = bytes(h_bytes).hex()
                if h_hex == _ZERO_HASH_HEX:
                    continue
                live_keys.add(f"deletions/{h_hex}.ldsv")

    return (
        live_snapshots,
        live_keys,
        min_active_born_ms,
        expired_writer_pairs,
        expired_reader_paths,
    )


def _acquire_or_takeover_gc_lock(store: Any, gc_tx: str, server_now_ms: int) -> tuple[str | None, str | None, float]:
    """Acquires CAS-fenced `gc/lock`, taking over an expired lock ONLY after 30 min (`GC_LOCK_TAKEOVER_MS`)."""
    payload = json.dumps({"gc_tx": gc_tx, "acquired_at_unix_ms": server_now_ms}).encode("utf-8")
    for _attempt in range(2):
        t_start = time.monotonic()
        try:
            res = json.loads(store.put_if_not_exists("gc/lock", payload, True))
            return res.get("e_tag"), res.get("version"), t_start
        except rs.Ldv2CasConflictError:
            # Check if existing lock is expired past gc_lock_ttl + max_request_auth_lifetime (30m)
            try:
                meta = json.loads(store.head("gc/lock"))
            except FileNotFoundError:
                # Previous coordinator released gc/lock right between our PUT and HEAD -> retry acquire once.
                continue
            age_ms = server_now_ms - int(meta["last_modified_unix_ms"])
            if age_ms <= GC_LOCK_TAKEOVER_MS:
                raise GcAbortedError(
                    f"Another GC coordinator holds gc/lock "
                    f"(age={age_ms / 1000:.1f}s <= {GC_LOCK_TAKEOVER_MS / 1000:.0f}s)"
                )
            t_takeover = time.monotonic()
            try:
                res = json.loads(store.put_if_match("gc/lock", payload, meta.get("e_tag"), meta.get("version"), True))
                # Clean up stale tombstones from the abandoned GC after takeover
                for ent in _list_prefix(store, "gc/"):
                    if ent["path"].startswith("gc/tombstone-"):
                        store.delete(ent["path"])
                return res.get("e_tag"), res.get("version"), t_takeover
            except rs.Ldv2CasConflictError as exc:
                raise GcAbortedError("Lost CAS race attempting gc/lock takeover") from exc
    raise GcAbortedError("Lost CAS race acquiring gc/lock")


def _renew_gc_lock(
    store: Any,
    gc_tx: str,
    etag: str | None,
    version: str | None,
    last_ack_mono: float,
) -> tuple[str | None, str | None, float]:
    """Renews `gc/lock` via CAS and enforces the monotonic zombie-GC fence (`<= 10 min`)."""
    t_start = time.monotonic()
    elapsed = t_start - last_ack_mono
    if elapsed > GC_LOCK_ZOMBIE_LIMIT_SECS:
        raise GcAbortedError(
            f"GC monotonic lock fence tripped ({elapsed:.1f}s > {GC_LOCK_ZOMBIE_LIMIT_SECS:.0f}s); aborting"
        )
    payload = json.dumps({"gc_tx": gc_tx, "renewed_at_unix_ms": store.server_time_unix_ms()}).encode("utf-8")
    try:
        res = json.loads(store.put_if_match("gc/lock", payload, etag, version, True))
        return res.get("e_tag"), res.get("version"), t_start
    except rs.Ldv2CasConflictError as exc:
        raise GcAbortedError("Lost gc/lock CAS during renewal; aborting fail-closed") from exc


def run_gc(
    store: Any,
    *,
    retention_hours: float = 24.0,
    min_retained_snapshots: int = 5,
    orphan_grace_hours: float = 6.0,
    dry_run: bool = False,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
    cooldown_secs: float = 900.0,
    writer_ttl_ms: int = WRITER_HB_TTL_MS,
    delete_batch_size: int = 256,
) -> GcReport:
    """Executes two-phase server-timestamp GC with a strict-order Peterson barrier."""
    store_factory = store if callable(store) else (lambda: store)
    cur_store = store_factory()
    gc_tx = uuid.uuid4().hex
    report = GcReport(gc_tx=gc_tx, dry_run=dry_run)
    orphan_grace_ms = int(orphan_grace_hours * 3600 * 1000)

    server_now_ms = cur_store.server_time_unix_ms()

    if dry_run:
        live_snaps, live_keys, min_born_ms, exp_writers, exp_readers = _compute_live_snapshots_and_keys(
            cur_store,
            server_now_ms,
            retention_hours,
            min_retained_snapshots,
            dek_map,
            require_encryption,
            writer_ttl_ms=writer_ttl_ms,
            orphan_grace_ms=orphan_grace_ms,
        )
        watermark_ms = server_now_ms - orphan_grace_ms
        if min_born_ms is not None:
            watermark_ms = min(watermark_ms, min_born_ms - BIRTH_WATERMARK_MARGIN_MS)
        report.live_snapshots = live_snaps
        for prefix in LDV2_SCOPED_PREFIXES:
            for ent in _list_prefix(cur_store, prefix):
                p = ent["path"]
                if p not in live_keys and int(ent["last_modified_unix_ms"]) < watermark_ms:
                    if p.startswith("snapshots/") and p.endswith(".ldm"):
                        report.candidate_snapshots.append(p[len("snapshots/") : -len(".ldm")])
                        report.deleted_snapshots.append(p)
                    elif p.startswith(("pages/", "sidecar_pages/", "selections/", "deletions/")):
                        report.deleted_pages.append(p)
                    else:
                        report.deleted_chunks.append(p)
                    report.bytes_reclaimed += int(ent["size"])
        for _, hb_meta, born_meta in exp_writers:
            if hb_meta:
                report.deleted_leases.append(hb_meta[0])
            if born_meta:
                report.deleted_leases.append(born_meta[0])
        report.deleted_leases.extend(p for p, _, _ in exp_readers)
        for tmp_prefix in (".cas_probe/", "refs/.tmp/"):
            for ent in _list_prefix(cur_store, tmp_prefix):
                if (server_now_ms - int(ent["last_modified_unix_ms"])) > orphan_grace_ms:
                    report.deleted_temp_files.append(ent["path"])
                    report.bytes_reclaimed += int(ent.get("size", 0))
        return report

    # === Full Two-Phase Execution ===
    lock_etag, lock_ver, last_ack_mono = _acquire_or_takeover_gc_lock(cur_store, gc_tx, server_now_ms)
    owns_lock = True
    tombstone_written = False
    tombstone_path = f"gc/tombstone-{gc_tx}.json"

    def _renew() -> None:
        nonlocal lock_etag, lock_ver, last_ack_mono, owns_lock
        try:
            lock_etag, lock_ver, last_ack_mono = _renew_gc_lock(
                store_factory(), gc_tx, lock_etag, lock_ver, last_ack_mono
            )
        except GcAbortedError:
            owns_lock = False
            raise

    def _renew_if_needed() -> None:
        if (time.monotonic() - last_ack_mono) >= 180.0:
            _renew()

    try:
        # --- Phase 1: Strict leases -> refs scan + write tombstone ---
        cur_store = store_factory()
        live_snaps_1, live_keys_1, min_born_1, _, _ = _compute_live_snapshots_and_keys(
            cur_store,
            server_now_ms,
            retention_hours,
            min_retained_snapshots,
            dek_map,
            require_encryption,
            writer_ttl_ms=writer_ttl_ms,
            heartbeat_cb=_renew_if_needed,
            orphan_grace_ms=orphan_grace_ms,
        )
        watermark_1 = server_now_ms - orphan_grace_ms
        if min_born_1 is not None:
            watermark_1 = min(watermark_1, min_born_1 - BIRTH_WATERMARK_MARGIN_MS)

        candidates_meta: dict[str, tuple[int, str | None, int]] = {}  # path -> (mtime_ms, etag, size)
        candidate_snapshots: list[str] = []
        for prefix in LDV2_SCOPED_PREFIXES:
            _renew_if_needed()
            for ent in _list_prefix(cur_store, prefix):
                p = ent["path"]
                mtime = int(ent["last_modified_unix_ms"])
                if p not in live_keys_1 and mtime < watermark_1:
                    candidates_meta[p] = (mtime, ent.get("e_tag"), int(ent["size"]))
                    if p.startswith("snapshots/") and p.endswith(".ldm"):
                        candidate_snapshots.append(p[len("snapshots/") : -len(".ldm")])

        # --- Phase 1b: Short-circuit tombstone + cooldown when there are 0 reclaimable objects! ---
        if candidates_meta:
            tombstone_doc = {
                "gc_tx": gc_tx,
                "created_at_unix_ms": server_now_ms,
                "candidate_snapshots": candidate_snapshots,
                "candidate_keys": sorted(candidates_meta.keys()),
            }
            cur_store.put(tombstone_path, json.dumps(tombstone_doc).encode("utf-8"), True)
            tombstone_written = True

            # --- Phase 2: Cooldown sleep (renewing gc/lock every <= 180s) ---
            remaining = max(0.0, cooldown_secs)
            while remaining > 0.0:
                step = min(remaining, 180.0)
                time.sleep(step)
                remaining -= step
                if remaining > 0.0:
                    _renew()

        # --- Phase 3: Renew gc/lock + re-run STRICT sequential scan (leases -> refs -> pages) ---
        _renew()
        cur_store = store_factory()
        server_now_3 = cur_store.server_time_unix_ms()
        live_snaps_3, live_keys_3, min_born_3, exp_writers_3, exp_readers_3 = _compute_live_snapshots_and_keys(
            cur_store,
            server_now_3,
            retention_hours,
            min_retained_snapshots,
            dek_map,
            require_encryption,
            writer_ttl_ms=writer_ttl_ms,
            heartbeat_cb=_renew_if_needed,
            orphan_grace_ms=orphan_grace_ms,
        )
        report.live_snapshots = live_snaps_3
        watermark_3 = server_now_3 - orphan_grace_ms
        if min_born_3 is not None:
            watermark_3 = min(watermark_3, min_born_3 - BIRTH_WATERMARK_MARGIN_MS)

        # Re-inspect candidate metadata to detect resurrected/re-uploaded content-addressed keys!
        current_meta_by_path: dict[str, dict[str, Any]] = {}
        if candidates_meta:
            for prefix in LDV2_SCOPED_PREFIXES:
                _renew_if_needed()
                for ent in _list_prefix(cur_store, prefix):
                    current_meta_by_path[ent["path"]] = ent

        snaps_to_del: list[tuple[str, int]] = []
        pages_to_del: list[tuple[str, int]] = []
        chunks_to_del: list[tuple[str, int]] = []

        for path, (mtime_1, etag_1, sz_1) in sorted(candidates_meta.items()):
            if path in live_keys_3:
                continue
            cur = current_meta_by_path.get(path)
            if cur is None:
                continue
            cur_mtime = int(cur["last_modified_unix_ms"])
            cur_etag = cur.get("e_tag")
            # Resurrection guard: skip if LastModified >= active watermark OR (LastModified, ETag) changed!
            if cur_mtime >= watermark_3 or cur_mtime != mtime_1 or cur_etag != etag_1:
                continue
            if path.startswith("snapshots/"):
                snaps_to_del.append((path, sz_1))
            elif path.startswith(("pages/", "sidecar_pages/", "selections/", "deletions/")):
                pages_to_del.append((path, sz_1))
            else:
                chunks_to_del.append((path, sz_1))

        # --- Phase 4: Strict TOP-DOWN deletion (snapshots -> pages -> chunks/sidecars) ---
        ordered_batches: list[tuple[str, list[tuple[str, int]]]] = [
            ("snapshots", snaps_to_del),
            ("pages", pages_to_del),
            ("chunks", chunks_to_del),
        ]
        for bucket_kind, items in ordered_batches:
            for i in range(0, len(items), delete_batch_size):
                _renew()
                cur_store = store_factory()
                for path, sz in items[i : i + delete_batch_size]:
                    _renew_if_needed()
                    cur_store.delete(path)
                    report.bytes_reclaimed += sz
                    if bucket_kind == "snapshots":
                        report.deleted_snapshots.append(path)
                        if path.endswith(".ldm"):
                            report.candidate_snapshots.append(path[len("snapshots/") : -len(".ldm")])
                    elif bucket_kind == "pages":
                        report.deleted_pages.append(path)
                    else:
                        report.deleted_chunks.append(path)

        def _lease_unchanged(st: Any, spec: tuple[str, int, str | None]) -> bool:
            lpath, exp_mtime_ms, exp_etag = spec
            try:
                cur_meta = json.loads(st.head(lpath))
            except FileNotFoundError:
                return False
            except Exception:
                return False
            if int(cur_meta["last_modified_unix_ms"]) != exp_mtime_ms:
                return False
            return not (exp_etag is not None and cur_meta.get("e_tag") != exp_etag)

        # Sweep expired paired writer leases (ALWAYS deleting .hb BEFORE .born, guarded by (mtime, etag)!)
        cur_store = store_factory()
        for _, hb_spec, born_spec in exp_writers_3:
            _renew_if_needed()
            hb_ok = True
            if hb_spec is not None:
                if _lease_unchanged(cur_store, hb_spec):
                    cur_store.delete(hb_spec[0])
                    report.deleted_leases.append(hb_spec[0])
                else:
                    hb_ok = False
            if hb_ok and born_spec is not None and _lease_unchanged(cur_store, born_spec):
                cur_store.delete(born_spec[0])
                report.deleted_leases.append(born_spec[0])

        # Sweep expired reader leases (guarded by (mtime, etag) so concurrently renewed leases survive!)
        for rp_spec in exp_readers_3:
            _renew_if_needed()
            if _lease_unchanged(cur_store, rp_spec):
                cur_store.delete(rp_spec[0])
                report.deleted_leases.append(rp_spec[0])

        # Sweep stale .cas_probe/* and refs/.tmp/* older than orphan_grace_hours
        for tmp_prefix in (".cas_probe/", "refs/.tmp/"):
            _renew_if_needed()
            for ent in _list_prefix(cur_store, tmp_prefix):
                _renew_if_needed()
                if (server_now_3 - int(ent["last_modified_unix_ms"])) > orphan_grace_ms:
                    cur_store.delete(ent["path"])
                    report.deleted_temp_files.append(ent["path"])
                    report.bytes_reclaimed += int(ent.get("size", 0))

        return report
    finally:
        if tombstone_written:
            with contextlib.suppress(Exception):
                store_factory().delete(tombstone_path)
        if owns_lock and (time.monotonic() - last_ack_mono) < GC_LOCK_ZOMBIE_LIMIT_SECS:
            with contextlib.suppress(Exception):
                s = store_factory()
                raw_lock, lock_meta_json = s.get("gc/lock")
                lock_meta = json.loads(lock_meta_json) if lock_meta_json else {}
                cur_lock_etag = lock_meta.get("e_tag")
                if (
                    json.loads(raw_lock.decode("utf-8")).get("gc_tx") == gc_tx
                    and (lock_etag is None or cur_lock_etag == lock_etag)
                    and (time.monotonic() - last_ack_mono) < GC_LOCK_ZOMBIE_LIMIT_SECS
                ):
                    s.delete("gc/lock")
