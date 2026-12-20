# Contract 2: LDV2 Dataset, Snapshot, & Incremental Versioning Specification

- **Parent RFC:** [RFC 0001: LDV2 Storage & Data-Delivery Engine](../0001-ldv2-storage-engine.md)
- **Status:** Wire-Format Freeze Candidate (Rev 10 — Implemented & Verified in Rust `_litdata_rs` + Python)

______________________________________________________________________

## 1. Directory Layout & Content-Addressed Write-Once Object Model

Every object beneath `dataset_root/` except mutable branch refs (`refs/branches/*`), lease heartbeats, and GC coordination objects is **immutable and write-once**. There is **no duplicate `CURRENT` pointer** (preventing split-brain dual writes): **`refs/branches/main` is the canonical CAS pointer and atomic LDV2 activation marker** (written before `HEAD` on bootstrap; `HEAD` holds canonical JSON `{"format": "ldv2", "format_version": 1, "default_branch": "main"}`).

All UUIDs in filenames use **32-character lowercase hex without hyphens** (`uuid32`), chunk/sidecar directories use a **2-hex-char fanout prefix (`<ab>`)** to avoid POSIX ext4/xfs 500k-file directory bottlenecks, and **all directory/selection pages are position-independent and purely content-addressed by full 256-bit `BLAKE3` (`BLAKE3(full_page_file_bytes)`, 64 lowercase hex chars)** — no `<tx_id>` or `page_idx` is baked into page paths or headers, enabling true zero-copy CoW edits, empty-page drops, and 3-way merges:

```text
dataset_root/
├── HEAD                                                   # Immutable marker JSON (written after refs/branches/main)
├── refs/
│   ├── branches/
│   │   ├── main                                           # Default branch CAS ptr (versioned JSON, NEVER cached)
│   │   └── <branch_name>                                  # Zero-copy branches (same CAS protocol)
│   ├── tags/
│   │   └── <tag_name>                                     # Immutable write-once release tags (permanent GC roots)
│   └── .tmp/                                              # POSIX atomic-rename staging dir (GC sweeps stale > orphan_grace)
├── snapshots/
│   ├── v00000001-<tx_id_hex32>.ldm                        # Immutable binary TLV root (magic "LDSM")
│   └── v00000002-<tx_id_hex32>.ldm                        # Full 128-bit tx_id prevents cross-branch/orphan collisions
├── pages/
│   └── <blake3_256_hex64>.ldm                             # Position-independent base dir page ("LDPG", ~256 KiB)
├── chunks/
│   └── <ab>/<chunk_uuid32>.ld2                            # Immutable base chunks
├── sidecars/
│   └── <ab>/<sidecar_uuid32>.col.ld2                      # Write-once sidecars (CSPRNG uuid32; shareable across layers!)
├── sidecar_pages/
│   └── <layer_name>/<blake3_256_hex64>.ldm                # Position-independent sidecar dir page ("LDPG")
├── selections/
│   └── <view_name>/<blake3_256_hex64>.lds                 # Position-independent per-chunk Roaring page ("LDSV")
├── leases/
│   ├── writers/
│   │   ├── <tx_id_hex32>.born                             # Write-once birth marker (immutable server LastModified!)
│   │   └── <tx_id_hex32>.hb                               # 15-min liveness heartbeat (2h TTL, separate from .born!)
│   └── readers/<snapshot_id>/<job_id>.json                # Rank-0 reader & writer base-snapshot leases (server TTL)
├── profiles/
│   └── <profile_name>.json                                # Optional reader access profiles (NEVER swept by GC)
├── gc/
│   ├── lock                                               # CAS-fenced single-flight GC coordinator lease (15m TTL)
│   └── tombstone-<gc_tx_hex32>.json                       # Phase-1 candidate barrier (checked by ref/lease/page writers)
├── .commit.lock                                           # POSIX local commit lock (NEVER deleted by GC)
└── .cas_probe/                                            # One-time startup CAS probe prefix (GC sweeps stale > orphan_grace)
```

**Ref & slug naming / ambiguity rules:**

- Branch, tag, sidecar-layer, and view names MUST match `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$` (forbidding `/`, `..`, `~`, `^`, `.lock`, `HEAD`, and snapshot-ID patterns `^v[0-9]{8,}-[0-9a-f]{32}$`).
- APIs accept explicit typed selectors (`branch=`, `tag=`, `snapshot=`) plus optional `ref=` accepting qualified syntax (`branch:<name>`, `tag:<name>`, `snapshot:<id>`) and Git-style first-parent ancestry expressions (`<ref>~N`, e.g., `main~2`, walking `parent_snapshot_ids[0]` `N` times; raising `SnapshotNotFoundError` past root and `SnapshotGarbageCollectedError` if pruned by GC). For unqualified `ref="<name>"`, readers probe `refs/branches/<name>` and `refs/tags/<name>` **in parallel (1 RTT)** and raise `AmbiguousRefError` if both exist.

______________________________________________________________________

## 2. Decoupled Snapshot Publication, Incremental Versioning, & Atomic Commitment

### 2.1 Core Visibility Invariant

> **A snapshot is visible to readers if and only if it is reachable from a committed branch (`refs/branches/*`) or tag (`refs/tags/*`), or explicitly pinned by `snapshot_id`.**

Readers **MUST NEVER** list `snapshots/` to infer head. Uncommitted or orphaned snapshots written by crashed jobs remain completely invisible.

### 2.2 Normative Ref Pointer Schema (`refs/branches/*` & `refs/tags/*`, UTF-8 JSON, `<= 4 KiB`, Uncached)

```json
{
  "format_version": 1,
  "ref_kind": "branch",
  "ref_name": "main",
  "snapshot_id": "v00000002-8b4e2f901c7d5e3a4109f2b1c8d7e6a5",
  "seq": 2,
  "parent_snapshot_ids": ["v00000001-3f9a1c0b8e2d4a7190ab12cd34ef5678"],
  "tx_id": "8b4e2f901c7d5e3a4109f2b1c8d7e6a5",
  "snapshot_uri": "snapshots/v00000002-8b4e2f901c7d5e3a4109f2b1c8d7e6a5.ldm",
  "snapshot_crc32c": 2941837211,
  "committed_at_unix_ms": 1796940000000,
  "message": "Promote SigLIP + high_quality view",
  "author": "alice@example.com"
}
```

Optional `"message"` and `"author"` fields (bounded so the entire ref JSON stays `<= 4 KiB`) enable fast annotated tag & branch summaries without fetching `LDSM`. Readers MUST verify `ref_kind` & `ref_name` match the requested path and `snapshot_uri == f"snapshots/{snapshot_id}.ldm"` (forbidding path traversal).

### 2.3 Commit Protocol, Provider CAS, & Dual Startup Capability Probe

1. **Acquire two-file writer lease (+ base-snapshot reader lease):**
   - Mint a CSPRNG 128-bit `tx_id`, write `leases/writers/<tx_id>.born` once (conditional create — its server `LastModified` is the immutable NTP-free birth timestamp!), and renew `leases/writers/<tx_id>.hb` (**`2 h` TTL**, renewed every `15 min`).
   - **Zombie-writer fence (provider-aware request auth expiry):** Writers MUST abort permanently if monotonic elapsed time since the last confirmed `.hb` ACK exceeds `writer_hb_ttl - 30 min` (`90 min`), and MUST renew `.hb` immediately before signing the final CAS `PutObject` with a `<= 60 s` HTTP timeout. On S3/R2 (SigV4) and Azure Blob Shared Key (`x-ms-date`), request signing enforces a `<= 15 min` cutoff; on **GCS** and **Azure Entra ID** (and any OAuth2 bearer provider where tokens live up to 60 min), writers MUST sign final CAS `PutObject`s with short-lived pre-signed URLs (**GCS V4-signed URL `X-Goog-Expires <= 900`**, **Azure User Delegation SAS `se <= now + 900s`**, ideally `60–300 s`, or raise the safety margin above the token's remaining lifetime), and on POSIX hold `flock(.commit.lock)`.
   - **Base-snapshot protection:** Incremental writers reading or rebasing against `base_snapshot_id` (e.g., multi-day `add_columns` / `create_view` / CoW edit jobs, including 2-phase staged `begin_add_columns()` transactions across Slurm/Ray workers) MUST also hold a Peterson-checked `leases/readers/<base_snapshot_id>/<tx_id>.json` renewed every `15 min` until commit completes.
2. **Upload phase (always `PutObject` content-addressed pages!):**
   - Upload immutable objects (`chunks/`, `sidecars/<ab>/<uuid32>.col.ld2`, content-addressed `pages/<hash>.ldm`, `sidecar_pages/<layer_name>/<hash>.ldm`, `selections/<view>/<hash>.lds`). When `layer=` is omitted in `add_columns(...)`, default `<layer_name>` is collision-free `layer-<tx_id_hex12>`.
   - **Content-addressed resurrection guard:** Writers MUST unconditionally `PutObject` every newly produced content-addressed page (NEVER skip on `HEAD` hit!) so its server `LastModified >= W.born`. Before flipping `refs/branches/*`, writers MUST list `gc/tombstone-*` (if any newly written content-addressed key appears in an active tombstone, wait for that tombstone to clear and re-upload) **and** `HEAD`-verify each newly written content-addressed key!
3. **Read target branch head & write snapshot root:** Read `refs/branches/<branch>` (capturing `old_precondition`, `parent_snapshot_id`, `parent_seq`), set `seq = max(parent_seqs) + 1`, and write `snapshots/v{seq:08d}-{tx_id_hex32}.ldm`.
4. **Atomic branch/tag pointer flip:**
   - **S3 / Cloudflare R2 / Azure Blob:** `PutObject` with `If-Match: <old_etag>` (`If-None-Match: *` for initial branch or immutable tag creation). Treat **both `412 Precondition Failed` and S3 `409 Conflict` (`ConditionalRequestConflict`)** as CAS conflicts.
   - **Google Cloud Storage (GCS):** `If-Generation-Match: <old_generation>` (`If-Generation-Match: 0` for initial creation) — NOT `If-Match`!
   - **One-time dual bucket CAS capability probe:** On first multi-writer commit against an unknown endpoint, probe **BOTH** provider conditional primitives on `.cas_probe/<rand>`: (a) conditional create (`If-None-Match: *` on S3/R2/Azure; `If-Generation-Match: 0` on GCS), repeat conditional create (MUST fail `412`/`409`), (b) conditional overwrite with a syntactically valid mismatched precondition (`If-Match` / mismatched `If-Generation-Match`, MUST fail `412`), then delete `.cas_probe/<rand>`. If either returns `200 OK`, reject multi-writer commits with `CasUnsupportedError` unless `single_writer=True`.
   - **Local POSIX filesystems:** Acquire `flock(.commit.lock)` (for ALL branch updates, branch/tag creations, branch deletions, and `delete_tag`!), re-read `refs/branches/<branch>` inside the lock and verify `current.snapshot_id == expected_parent_snapshot_id` (or non-existence for initial create), write into **`refs/.tmp/<branch>.<tx_id>.tmp`** (never inside `refs/branches/`!), call `fsync(tmp_fd)`, atomically `rename()` into `refs/branches/<branch>` (for tags: `link()` / `O_CREAT|O_EXCL` failing if present), and call **`fsync(refs/branches/)`** (or **`fsync(refs/tags/)`**) **AFTER** the link/rename/unlink. `delete_branch` MUST refuse to delete the default branch referenced by `HEAD` (`main`), so migrated v1+v2 directories never silently fall back to legacy `index.json`. Detect NFS/Lustre/FUSE via `statfs` and require `single_writer=True` or external lock coordinator.
5. **CAS conflict & safe auto-rebase:** On `412`/`409` (or POSIX parent mismatch), re-read `refs/branches/<branch>`:
   - If the branch returns `404`, raise `BranchDeletedError` (never silently resurrect a deleted branch).
   - Verify `expected_parent_snapshot_id` is an ancestor of `new_head` (rejecting unrelated delete+recreate history).
   - **Safe auto-rebase (zero chunk/sidecar rewrite):**
     - *Disjoint new sidecar layer (non-colliding columns):* Sidecar `.col.ld2` files use layer-local `column_id = 0..K-1`, so rebase keeps each column's immutable `column_uuid` and assigns fresh branch-local `logical_column_id`s from `new_head.next_column_id` inside `COLUMN_RESOLUTION_TABLE` with zero file rewrites/re-encryption.
     - *Disjoint new selection view name.*
     - *Independent base-chunk append (with identical schema):* Because `FileHeader` stores no `row_id_start` and pages are position-independent, append new `LDPG` page(s) to `BASE_PAGE_TABLE` in the new `LDSM` root without modifying prior pages!
   - **Hard abort (`ConcurrentCommitConflictError`):** Conflicting schema evolution where **both** sides allocated new base-chunk `column_id`s or conflicting `STORAGE_NAMESPACES` `ns_id`s, same column/sidecar/view name, same CoW-patched `base_chunk_uuid`, or compaction replacing `base_chunk_uuid`s enriched by the writer.
6. **Release writer lease** (delete `.hb`, `.born`, and base-snapshot reader lease) after commit completes.

### 2.4 Incremental Versioning Primitives (Branches, Tags, CoW Edits, 3-Way Merges, Rollback, & Diff)

| Operation (500k chunks / 30 TB)                                | Objects Written                                                                                                                                                                                                                                                            | Shared Unchanged                              |
| -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| **Create branch (`repo.create_branch("exp", source="main")`)** | Temporary reader lease Peterson check -> 1 ref file (`refs/branches/exp`, conditional create) -> delete temp lease                                                                                                                                                         | 100%                                          |
| **Create release tag (`repo.create_tag("v2.1", ref="main")`)** | Temporary reader lease Peterson check -> 1 immutable ref (`refs/tags/v2.1`, conditional create) -> delete temp lease                                                                                                                                                       | 100% (permanent GC root)                      |
| **CoW patch / delete 1 chunk in middle**                       | 0–1 `.ld2` chunk + **1** `pages/<hash>.ldm` (`~256 KiB`) + page `p` of affected sidecars/views + 1 `LDSM` root (`~23 KiB`); deleting the final chunk in page `p` simply drops slot `p` from `LDSM` in O(1) with **zero rewrites of pages `p+1..N-1`**!                     | 499,999 chunks & 847 dir pages (**99.9998%**) |
| **Zero-copy 3-way merge (`main.merge(exp)`)**                  | Temporary reader leases on `src`/`dst` -> 1 merge `LDSM` root (`parent_snapshot_ids = [main_head, exp_head]`, where `[0]` is ALWAYS destination head for `~N`) + only newly padded/realigned pages                                                                         | 100% of unmodified chunks & pages             |
| **Auditable rollback (`main.rollback("tag:v2.1")`)**           | Temporary reader lease on `target` -> 1 forward `LDSM` root (`seq = head.seq + 1`, `parent_snapshot_ids = [head]`, `rollback_of = target`, **`next_column_id = max(head.next_column_id, target.next_column_id)`** + preserved tombstones so dropped IDs are NEVER reused!) | 100% (non-destructive)                        |
| **Structural diff (`repo.diff(ref_a, ref_b)`)**                | Compares two `~23 KiB` `LDSM` roots (`<1 ms`, keyed by **`column_uuid`** & **`layer_name`**); fetches ONLY differing `LDPG`/`LDSV` pages and joins entries strictly by **`base_chunk_uuid`** / **`chunk_uuid`** before XORing per-chunk Roaring bitmaps                    | Skips all identical pages                     |

- **3-way merge rules (`dst.merge(src)`):**
  - Walks `parent_snapshot_ids` via BFS (`visited` set, asserting `parent.seq < child.seq`) to find the unique LCA; if criss-cross merges yield multiple incomparable LCAs, raises `AmbiguousMergeBaseError` (requiring explicit `base=` snapshot or squash). `parent_snapshot_ids[0]` is normatively always `dst`'s previous head so `<ref>~N` follows first-parent lineage.
  - **Identity across repeated merges:** 3-way merge and `repo.diff` match logical columns strictly by immutable CSPRNG **`column_uuid: [u8; 16]`** and sidecar layers strictly by immutable **`layer_name`** — NEVER by branch-local `logical_column_id` or `layer_id` (eliminating cross-merge ID collision bugs when a sidecar column is remapped in Merge 1 and modified/dropped in Merge 2!).
  - **Auto-merges zero-copy:** Disjoint sidecar layers (remapping branch-local `logical_column_id`/`layer_id` in `COLUMN_RESOLUTION_TABLE`), disjoint selection views, disjoint base-chunk appends (branch appends always emit fresh `LDPG` page(s) rather than mutating `LCA`'s partial tail page, so merging places `src`'s appended pages directly after `dst`'s pages without duplicating `LCA`'s tail chunks — padding `[0u8; 16]` sentinels in `sidecar_page_hashes` / `view_page_hashes` for uncovered pages, realigning/dropping indices across dropped empty base pages, and validating non-nullable sidecar coverage), and CoW edits on disjoint `base_chunk_uuid`s.
  - **Hard conflicts (`MergeConflictError`):** Both branches allocated new `column_id`s written into **base** `.ld2` chunks; post-merge duplicate column names (e.g., rename vs add); concurrent drop vs write/sidecar on the same `column_uuid`; conflicting widening targets on the same `column_uuid`; conflicting `STORAGE_NAMESPACES` (`ns_id` mapped to differing `(uri_prefix, credential_scope)`); non-dict positional `PYTREE_SPEC` structural conflict; sidecar/view referencing chunks deleted or rolled back on the other branch; same `base_chunk_uuid`, `layer_name`, or `view_name` modified on both sides.

______________________________________________________________________

## 3. Reader Pinning, Two-File Writer Leases, & Peterson-Barrier Two-Phase GC

- **Reader pinning, distributed ref-pinning, & rank-0 leases (`leases/readers/<snapshot_id>/<job_id>.json`):**
  - **Distributed snapshot pinning:** When `StreamingDataset` opens a mutable ref (`branch="main"`, `ref="main~2"`) under `torch.distributed`, rank 0 resolves the ref to one concrete `snapshot_id` and broadcasts it to all ranks (preventing cross-rank skew if a commit lands during startup), and `StreamingDataset.state_dict()` persists the pinned `snapshot_id` so elastic resume never drifts across snapshots.
  - **Default `leases="auto"` policy:** Owned strictly by the **main process of rank 0** (`TORCHELASTIC_RUN_ID` / `SLURM_JOB_ID` / explicit `job_id`, `fork`-guarded per Contract 3 §4.2, never spawned inside DataLoader workers; heartbeat `15 min`, default TTL **`4 hours`**). On writable cloud object stores (`s3://`, `r2://`, `gs://`), enabled automatically; on `403 AccessDenied` (read-only/public buckets), logs a one-time warning and downgrades cleanly to read-only pinned-snapshot mode; disabled automatically on local / read-only POSIX mounts. Explicit `leases=True` (strict, fails on `403`) and `leases=False` overrides are supported.
- **Two-phase server-timestamp GC with CAS-fenced lock & lease-first Peterson barrier (`repo.gc(retention_hours=24, min_retained_snapshots=5, orphan_grace_hours=6, dry_run=False)`):**
  - **No client wall clocks:** All ages use object-store server `LastModified` vs. HTTP `Date` header (for snapshots, `snapshots/v*.ldm`'s server `LastModified` — never client `created_at_unix_ms`).
  - **Scoped enumeration & paired writer-lease expiry (safe with `profiles/` & legacy v1 migration):** GC ONLY enumerates the 6 LDV2 data/metadata prefixes (`snapshots/`, `pages/`, `chunks/`, `sidecars/`, `sidecar_pages/`, `selections/`), plus expired `leases/*` and stale `.cas_probe/*` / `refs/.tmp/*` objects older than `orphan_grace_hours`. It NEVER enumerates or deletes `profiles/*`, `.commit.lock`, `HEAD`, or legacy v1 files (`index.json`, `chunk-*.bin`). Writer leases `(<tx>.born, <tx>.hb)` MUST be evaluated strictly as a **paired lease** (never expiring `.born` independently by age!): a writer `<tx>` is active whenever `.hb` is unexpired (`<= 2 h + 15 min` grace) **or** `.born` itself is `<= 2 h + 15 min` old (covering the startup window before `.hb` is created). GC may sweep a writer lease **only** when `.hb` is absent or expired (`> 2 h + 15 min`) **and** `.born` is `> 2 h + 15 min` old, deleting `.hb` **before** `.born`; if GC ever observes an unexpired `.hb` with no matching `.born`, GC **MUST abort (fail closed)** rather than proceeding without that writer's birth watermark.
  - **CAS-fenced `gc/lock` (`15 min` TTL, provider-aware auth expiry):** Acquire `gc/lock` via conditional write and renew it via CAS (`If-Match` / `If-Generation-Match` / POSIX `flock`) before Step 3 AND before every Step 4 delete batch (aborting immediately on `412`/`409` or any listing/read/cycle error — **fail closed**). Immediately before signing each Step-4 `DeleteObject` (with `<= 60 s` HTTP timeout; using SigV4 on S3/R2, Shared Key `x-ms-date` or short-lived User Delegation SAS `se <= now + 900s` on Azure Blob, and short-lived **V4-signed URLs with `X-Goog-Expires <= 900`** on **GCS** / other bearer-token providers), GC MUST assert `monotonic_elapsed_since_last_gc_lock_ack <= gc_lock_ttl - 5 min` (`10 min`, aborting on lapse so combined with `<= 15 min` request-auth expiry no stale delete can execute past `25 min`). A successor GC may take over an expired `gc/lock` (via CAS `If-Match`/`If-Generation-Match` on the expired lock) and stale `gc/tombstone-*` files ONLY after **`gc_lock_ttl + max_request_auth_lifetime` (`30 min`)**, re-running Phase 1 -> cooldown -> Step 3 cleanly.
  - **Protected live set (BFS with `visited` set across all refs):**
    1. Every snapshot referenced by `refs/tags/*` (protected permanently until deleted via `repo.delete_tag(..., force=True)`).
    2. Every branch head in `refs/branches/*` + every ancestor reachable within `retention_hours` or shortest-path `min_retained_snapshots` hops per branch.
    3. Every snapshot with an unexpired `leases/readers/<snapshot_id>/*` (`+15 min` grace buffer).
    4. Every object whose `LastModified >= min(server_now - orphan_grace_hours, min_active_writer_born_last_modified - 15 min)` — where active writers are evaluated by the paired `(.born, .hb)` rule above in BOTH Phase 1 and Step 3, and immutable **`.born`** supplies their birth watermark.
  - **Strict scan-order & lease-first Peterson barrier (zero dangling refs on tag/branch/rollback/crash & zero content-addressed resurrection):**
    - **Mandatory sequential scan order (`leases/*` BEFORE `refs/*`):** Both GC Phase 1 and GC Step 3 MUST list **`leases/writers/*` and `leases/readers/*` FIRST**, and **only after** those listings complete, list **`refs/branches/*` and `refs/tags/*`** (NEVER `refs`-first or in parallel!). Because writers and ref mutators always publish `refs/*` **before** deleting their lease, strong read-after-write consistency guarantees that if GC misses a newly deleted lease, it is mathematically guaranteed to observe the newly published ref.
    - **GC:** (1) Run strict `leases/* -> refs/*` scan and write `gc/tombstone-<gc_tx>.json` listing candidate `snapshot_id`s + object keys + Phase-1 `(LastModified, ETag)` -> (2) Sleep cooldown `>= max(15 min, 2 * lease_acquire_timeout)` (renewing `gc/lock` via CAS every `5 min` during the sleep) -> (3) Renew `gc/lock` via CAS, run strict sequential **`leases/{writers,readers}/*` FIRST -> `refs/{branches,tags}/*` SECOND -> `pages/`/`sidecar_pages/`/`selections/` THIRD**, recompute full reachable object-key set for all current refs/leases, and exclude any content-addressed key whose `LastModified >= min_active_writer_born - 15 min` OR whose `(LastModified, ETag)` changed since Phase 1 -> (4) Renew `gc/lock` per batch and delete strictly **top-down (`snapshots/` FIRST, then `pages/`/`sidecar_pages/`/`selections/`, then `chunks/`/`sidecars/`)** -> (5) Delete tombstone and release `gc/lock`.
    - **Readers & Ref mutators (`create_branch`, `create_tag`, `rollback`, `merge`):** NEVER use `refs/branches/*` or `refs/tags/*` as the Peterson flag! Always write an invisible `leases/readers/<S>/<id>.json` **FIRST**, THEN list `gc/tombstone-*` AND `HEAD snapshots/<S>.ldm`. If `S` appears in any active tombstone or `snapshots/<S>.ldm` is `404`, delete the lease and raise `SnapshotBeingGarbageCollectedError`. Ref mutators enforce the same monotonic zombie fence on their temporary lease (renew or abort if `monotonic_elapsed > reader_lease_ttl - 30 min`, `<= 60 s` timeout + short-lived V4-signed URL on GCS for the ref `PutObject`), create/CAS-update the branch or tag ref **after** passing this check, and only then delete their temporary lease.

______________________________________________________________________

## 4. Normative Binary Schemas: `LDSM`, `LDPG`, & `LDSV`

All page hashes across `LDSM` are full 256-bit **`BLAKE3(full_page_file_bytes)`** (`[u8; 32]`, 64-char hex content address; `[0u8; 32]` sentinel denotes an empty/absent page).

### 4.1 Level 1 — Immutable Snapshot Root (`snapshots/v*.ldm`, magic `LDSM`)

```rust
#[repr(C)]
pub struct LdsmHeader {
    pub magic: [u8; 4],        // 0..4   = *b"LDSM"
    pub format_major: u16,     // 4..6   = 1 (LE)
    pub format_minor: u16,     // 6..8   = 0 (LE)
    pub min_reader_ver: u16,   // 8..10  = packed (major << 8) | minor (0x0100 for v1.0)
    pub flags: u16,            // 10..12 = bits 0..8 INCOMPAT (bit 0: HAS_LDSM_AUTH_TAG, MANDATORY if encrypted),
                               //          bits 8..16 COMPAT (unknown compat bits ignored on v1.1+)
    pub key_id: u32,           // 12..16 = 0 iff HAS_LDSM_AUTH_TAG == 0
    pub tlv_count: u32,        // 16..20 = number of sorted canonical TLV records following
    pub payload_len: u32,      // 20..24 = byte length of TLV stream (<= 64 MiB)
    pub payload_crc32c: u32,   // 24..28 = CRC32C of TLV payload bytes [64 .. 64 + payload_len]
    pub tx_id: [u8; 16],       // 28..44 = CSPRNG transaction ID (enables verify-before-parse LDSMAuthTag!)
    pub reserved: [u8; 16],    // 44..60 = must be 0 in v1.0; ignored on v1.1+ when min_reader_ver <= 0x0100
    pub header_crc32c: u32,    // 60..64 = CRC32C of bytes [0..60]
}
// size_of::<LdsmHeader>() == 64
```

- **Verify-before-parse Merkle Tree Authentication (`HAS_LDSM_AUTH_TAG = 1`):**
  - **Mandatory when encrypted:** MUST be `1` whenever any chunk in the snapshot is encrypted; readers configured with `require_encryption=True` (defaulting `True` when a dataset DEK is configured, so a process-wide DEK ring does not block reading public unencrypted datasets) MUST reject `HAS_LDSM_AUTH_TAG == 0`. *(Threat-model note: `LDSMAuthTag` authenticates the full Merkle snapshot tree (`LDSM -> BLAKE3-256 LDPG/LDSV -> ChunkDirHeader.footer_auth_or_blake3 -> .ld2 Footer`) against tampering, chunk swaps, and plaintext downgrades; preventing a compromised bucket writer from rolling back plaintext `refs/branches/*` JSON requires pinning `snapshot_id` externally or in a catalog.)*
  - Appends a 32-byte `LDSMAuthTag = HMAC-SHA256(manifest_mac_key, LdsmHeader[0..60] || payload)` where `manifest_mac_key = HKDF-SHA256(DEK[key_id], salt = LdsmHeader.tx_id, info = b"ldv2-ldsm-mac-v1")[0..32]`. Because `tx_id` sits in `LdsmHeader[28..44]`, readers verify `LDSMAuthTag` in constant time **before parsing a single TLV byte**.
- **Canonical `LDSM` TLV Payload (length-prefixed LE strings `u32 + utf8`, 8B-aligned TLVs):**
  - `TLV 0x0001 SNAPSHOT_META`: `snapshot_id`, `seq: u64`, `parent_count: u8` (`0..=2`), `parent_snapshot_ids[]`, `has_rollback_of: u8`, optional `rollback_of_snapshot_id`, `created_at_unix_ms: u64`, `total_rows: u64`, `total_chunks: u64`, `next_column_id: u32`, `total_base_bytes: u64` (enabling O(1) `Snapshot.total_bytes` without fetching `LDPG` pages!).
  - `TLV 0x0002 LOGICAL_SCHEMA`: `col_count: u32`, per-column `{column_uuid: [u8; 16], logical_column_id: u32, name, logical_type_id: u16, elem_dtype_id: u16, flags: u16 (nullable, tombstoned, has_default), list_depth: u8, ndim: u8, shape: u32[ndim] (0 = dynamic for VAR_TENSOR), default_value_bytes}`, `group_layouts_json` keyed by `schema_fingerprint` (maps each base/sidecar `schema_fingerprint` to `group_id -> [(file_local_column_id, group_field_off, physical_elem_dtype_id, byte_width)]` — enabling true zero-Footer 1-RTT/2-RTT reads even across `cast_columns` widening!), authoritative `PYTREE_SPEC` JSON (binding `column_uuid`s so `rename_columns` preserves PyTree decoding).
  - `TLV 0x0003 COLUMN_RESOLUTION_TABLE`: `count: u32`, `{logical_column_id: u32, layer_id: u32, file_local_column_id: u32, flags: u16 (bit 0: FALLBACK_TO_BASE), fallback_layer_id: u32, fallback_file_local_column_id: u32}` (`layer_id == 0` = base chunks).
  - `TLV 0x0004 BASE_PAGE_TABLE`: `num_pages: u32`, `page_row_prefix: u64[num_pages + 1]`, `page_chunk_prefix: u64[num_pages + 1]` (O(log P) chunk-index lookup), `page_hashes: [u8; 32][num_pages]` -> `pages/<blake3_256_hex64>.ldm`.
  - `TLV 0x0005 SIDECAR_LAYERS`: `count: u32`, per-layer `{layer_id: u32, layer_name, base_snapshot_id, total_bytes: u64, sidecar_page_hashes: [u8; 32][num_pages]}` (`[0u8; 32]` sentinel = no sidecar chunks on page `i`).
  - `TLV 0x0006 SELECTION_VIEWS`: `count: u32`, per-view `{view_name, parent_view (lineage metadata only; views are pre-materialized), total_selected_rows: u64, predicate_desc, view_page_hashes: [u8; 32][num_pages], view_page_row_prefix: u64[num_pages + 1], view_page_weight_prefix: f64[num_pages + 1]}` (`[0u8; 32]` sentinel = 0 surviving rows on page `i`; prefixes enable O(log P) `Snapshot.take(..., view=...)` and O(log P) hierarchical weighted sampling!).
  - `TLV 0x0007 STORAGE_NAMESPACES`: `count: u32`, `{ns_id: u32, uri_prefix, credential_scope}`.
  - `TLV 0x0008 COMMIT_META` (optional, `TLV_REQUIRED = 0`): `message` (UTF-8 `<= 4 KiB`), `author` (UTF-8 `<= 256 B`), `metadata_count: u32` (`<= 64`) of `(key, value)` UTF-8 pairs (surfaces in `repo.log()` & `litdata log`).

### 4.2 Level 2 — Position-Independent Directory Pages (`pages/*.ldm` & `sidecar_pages/*.ldm`, magic `LDPG`)

Dynamic page sizing targets **`~256 KiB` (`262,144 B`, `MAX_DIR_PAGE_BYTES = 16 MiB`)**:
`chunks_per_page = clamp((262_144 - 76) / (chunk_entry_bytes + 4), min=1, max=1000)` (accounting for exact 76 B overhead: 64 B header + 4 B extra offset + 4 B align8 pad + 4 B trailing `page_crc32c`). Wide schemas with `> 64` spans per chunk automatically set `DIR_PAGE_FLAG_OMIT_SPANS` (`bit 1`) so directory pages remain compact while readers fall back transparently to 1-RTT chunk Footer fetches.

```rust
#[repr(C)]
pub struct DirPageHeader {
    pub magic: [u8; 4],           // 0..4   = *b"LDPG"
    pub format_major: u16,        // 4..6   = 1 (LE)
    pub format_minor: u16,        // 6..8   = 0 (LE)
    pub min_reader_ver: u16,      // 8..10  = packed (major << 8) | minor (0x0100 for v1.0)
    pub flags: u16,               // 10..12 = bits 0..8 INCOMPAT (bit 0: IS_SIDECAR_PAGE, bit 1: OMIT_SPANS),
                                  //          bits 8..16 COMPAT
    pub chunk_count: u32,         // 12..16 = base chunk slots in this page (including absent slots if sidecar)
    pub total_rows: u64,          // 16..24 = sum of num_rows across present chunks in page
    pub entry_offsets_off: u64,   // 24..32 = 64 (start of u32[chunk_count + 1] offsets RELATIVE TO entries_off)
    pub entries_off: u64,         // 32..40 = 8B-aligned start of ChunkDirHeader / SidecarChunkDirHeader stream
    pub trailing_tlv_off: u64,    // 40..48 = 0 in v1.0 (optional trailing TLV extension offset for v1.1+)
    pub reserved1: [u8; 12],      // 48..60 = must be 0 in v1.0
    pub header_crc32c: u32,       // 60..64 = CRC32C of [0..60] (trailing u32 page_crc32c = CRC32C([0..EOF-4]))
}
// size_of::<DirPageHeader>() == 64

#[repr(C)]
pub struct ChunkDirHeader {       // 104 bytes — used when IS_SIDECAR_PAGE == 0
    pub chunk_uuid: [u8; 16],            // 0..16   = base chunk: chunks/<ab>/<uuid32>.ld2
    pub footer_auth_or_blake3: [u8; 32], // 16..48  = FooterAuthTag (if encrypted) or BLAKE3-256(Footer) (if plain)
    pub schema_fingerprint: u64,         // 48..56  = .ld2 FooterHeader.schema_fingerprint
    pub chunk_bytes: u64,                // 56..64  = exact .ld2 byte size (for Range Planner R ratio)
    pub footer_off: u64,                 // 64..72  = direct footer byte offset
    pub num_rows: u32,                   // 72..76  = exact row count in chunk
    pub key_id: u32,                     // 76..80  = encryption key ID (0 if unencrypted)
    pub footer_len: u32,                 // 80..84  = footer byte length
    pub footer_crc32c: u32,              // 84..88  = footer CRC32C
    pub span_count: u32,                 // 88..92  = number of DirSpanEntry records following (0 if OMIT_SPANS)
    pub zone_map_count: u32,             // 92..96  = number of ZoneMapEntry records following spans
    pub format_major: u16,               // 96..98  = chunk FileHeader.format_major (for zero-Footer AEAD AAD!)
    pub file_flags: u16,                 // 98..100 = chunk FileHeader.flags
    pub reserved: u32,                   // 100..104 = must be 0 in v1.0
}
// size_of::<ChunkDirHeader>() == 104

#[repr(C)]
pub struct SidecarChunkDirHeader { // 120 bytes — used when IS_SIDECAR_PAGE == 1
    pub sidecar_uuid: [u8; 16],          // 0..16   = sidecar: sidecars/<ab>/<sidecar_uuid32>.col.ld2
    pub base_chunk_uuid: [u8; 16],       // 16..32  = exact bound base chunk UUID (verified on EVERY read & repo.diff!)
    pub footer_auth_or_blake3: [u8; 32], // 32..64  = FooterAuthTag (if encrypted) or BLAKE3-256(Footer) (if plain)
    pub schema_fingerprint: u64,         // 64..72  = sidecar .col.ld2 FooterHeader.schema_fingerprint
    pub chunk_bytes: u64,                // 72..80  = exact .col.ld2 byte size
    pub footer_off: u64,                 // 80..88  = direct footer byte offset
    pub num_rows: u32,                   // 88..92  = exact row count (MUST equal base.num_rows)
    pub key_id: u32,                     // 92..96  = encryption key ID (0 if unencrypted)
    pub footer_len: u32,                 // 96..100 = footer byte length
    pub footer_crc32c: u32,              // 100..104 = footer CRC32C
    pub span_count: u32,                 // 104..108 = number of DirSpanEntry records following (0 if OMIT_SPANS)
    pub zone_map_count: u32,             // 108..112 = number of ZoneMapEntry records following spans
    pub format_major: u16,               // 112..114 = chunk FileHeader.format_major
    pub file_flags: u16,                 // 114..116 = chunk FileHeader.flags
    pub reserved: u32,                   // 116..120 = must be 0 in v1.0
}
// size_of::<SidecarChunkDirHeader>() == 120

#[repr(C)]
pub struct DirSpanEntry {         // 112 bytes — complete self-contained zero-Footer metadata + component CRCs!
    pub id: u32,                  // 0..4     = file-local column_id (kind=0) or group_id (kind=1)
    pub kind: u8,                 // 4..5     = 0 = COLUMN, 1 = GROUP
    pub codec_id: u8,             // 5..6     = 0=NONE, 1=BITPACK, 2=LZ4, 3=ZSTD, 255=ADAPTIVE
    pub codec_param: u8,          // 6..7     = exact codec_param (enables unframed BITPACK stride!)
    pub stripe_shift: u8,         // 7..8     = 0 (inline CRC in frame_table_crc32c) or 12..=26 (default 18 = 256 KiB)
    pub flags: u16,               // 8..10    = bits 0..8 INCOMPAT (bit 0: NULLABLE, bit 1: ENCRYPTED,
                                  //            bit 2: HAS_FRAME_TABLE, bit 3: HAS_GLOBAL_OFFSETS,
                                  //            bit 4: HAS_STRIPE_CRCS, bit 5: ALIGN_4K), bits 8..16 COMPAT
    pub physical_elem_dtype_id: u16, // 10..12 = stored logical_type_id (scalar) or elem_dtype_id (tensor)
    pub encoding_id: u8,          // 12..13   = exact ColumnDescriptor.encoding_id
    pub list_depth: u8,           // 13..14   = exact ColumnDescriptor.list_depth
    pub shape_ndim: u8,           // 14..15   = exact ColumnDescriptor.shape_ndim
    pub reserved0: u8,            // 15..16   = must be 0 in v1.0
    pub row_stride: u32,          // 16..20   = exact bytes/row for GROUP, FIXED_WIDTH, or unframed BITPACK
    pub null_count: u32,          // 20..24   = exact count of NULL rows in this chunk
    pub region_off: u64,          // 24..32   = contiguous region start
    pub region_len: u64,          // 32..40   = contiguous region length
    pub offsets_rel_off: u64,     // 40..48   = offsets_off - region_off (0 if none)
    pub offsets_len: u64,         // 48..56   = exact stored global offsets length (0 if none)
    pub data_rel_off: u64,        // 56..64   = data_off - region_off
    pub data_len: u64,            // 64..72   = exact stored data payload length
    pub frame_table_rel_off: u64, // 72..80   = frame_table_off - region_off if HAS_FRAME_TABLE|HAS_STRIPE_CRCS
    pub total_elements: u64,      // 80..88   = exact total scalar/tensor elements (O(1) TokensLoader sizing!)
    pub uncompressed_bytes: u64,  // 88..96   = exact uncompressed payload bytes
    pub validity_crc32c: u32,     // 96..100  = CRC32C of stored validity bitmap (verified on zero-Footer reads!)
    pub offsets_crc32c: u32,      // 100..104 = CRC32C of stored global offsets (verified on zero-Footer reads!)
    pub frame_table_crc32c: u32,  // 104..108 = CRC32C of frame_table / stripe CRCs (or inline data CRC if shift==0)
    pub frame_count: u32,         // 108..112 = number of FrameDescriptors or stripe CRC entries
}
// size_of::<DirSpanEntry>() == 112

#[repr(C)]
pub struct ZoneMapEntry {         // 24 bytes — safe under zero-rewrite dtype widening, FP8, & NaNs!
    pub column_id: u32,           // 0..4   = file-local column_id
    pub physical_type_id: u16,    // 4..6   = stored logical_type_id
    pub flags: u16,               // 6..8   = bit 0: HAS_NULLS, bit 1: ALL_NULL, bit 2: HAS_NAN
    pub min: [u8; 8],             // 8..16  = LE zero-padded [0..width] non-null non-NaN min
    pub max: [u8; 8],             // 16..24 = LE zero-padded [0..width] non-null non-NaN max
}
// size_of::<ZoneMapEntry>() == 24
```

- **Exact verified byte math (9-col VLM schema: 6 spans × 112 B + 4 zone maps × 24 B + 104 B `ChunkDirHeader` = `872 B/chunk`):**
  - `chunks_per_page = 299` -> exact page size = **`261,996 B` (`255.9 KiB`)** `<= 262,144 B`.
  - At **500,000 chunks** (`1,673` pages): `BASE_PAGE_TABLE` = `1,674×16 + 1,673×32 = 80,320 B` (`78.4 KiB`) + `~3 KiB` schema/registries = **`~81.4 KiB`** (single HTTP GET!).
- **Sidecar Directory Pages (`IS_SIDECAR_PAGE = 1`):** `chunk_count = base_chunk_count`; `entry_offsets: u32[base_chunk_count + 1]` gives O(1) slot lookup where absent slot `j` has `entry_offsets[j] == entry_offsets[j+1]` (zero popcount, zero 404 storms!). Present slots store `SidecarChunkDirHeader`, and readers MUST assert `sidecar.base_chunk_uuid == base.chunk_uuid && sidecar.num_rows == base.num_rows` before reading. ZoneMaps in sidecar directory pages are evaluated alongside base ZoneMaps and `default_value_bytes` synthetic ZoneMaps during `create_view()` pruning!

______________________________________________________________________

## 5. Sidecar Identity & 4-Axis Schema Evolution

### 5.1 Immutable Sidecar Binding (`.col.ld2`)

Sidecars bind strictly via `SIDECAR_PROVENANCE` (`TLV 0x0006`) and `SidecarChunkDirHeader.base_chunk_uuid` on **`(base_chunk_uuid, base_num_rows, base_schema_fingerprint)`** (base `.ld2` `FooterHeader.schema_fingerprint`) — NEVER positional `chunk_id` and NEVER mutable `row_id_start`.

- **Older snapshot base:** Valid on commit iff every `base_chunk_uuid` still exists unchanged at the target branch head with identical `num_rows`; else `StaleSidecarBaseError`.
- **Missing sidecar coverage & chained replacements:** Nullable sidecar columns return `None`; columns with schema `default_value` return the default; `replace=True` sidecars fall back to base chunk ONLY if `COLUMN_RESOLUTION_TABLE` sets `FALLBACK_TO_BASE = 1` (otherwise non-nullable no-default sidecar columns MUST cover 100% of active base chunks at commit time). Because `COLUMN_RESOLUTION_TABLE` holds one fallback slot, chaining `replace=True` over a column already resolved via a partial sidecar layer MUST either cover 100% of active chunks (copying unchanged `SidecarChunkDirHeader` pointers into the new layer's `sidecar_pages`) or enrich the existing layer via `only_missing=True`.
- **Column-name collision:** **Hard error (`ColumnCollisionError`) by default.** Intentional replacement requires `replace=True`, updating `COLUMN_RESOLUTION_TABLE` explicitly.
- **CoW row deletion cost (`branch.delete_rows`):** Because sidecars bind to `(base_chunk_uuid, base_num_rows, base_schema_fingerprint)` and `.lds` bitmaps index local chunk offsets, deleting rows in a chunk CoW-rewrites that base chunk plus all bound sidecars and `.lds` view entries for that chunk (`max_rewrite_fraction=0.1` API guardrail; use `create_view` for zero-copy curation).

### 5.2 Schema Evolution Matrix & Closed Lossless Widening Table

Readers opening via a manifest MUST resolve columns strictly by `(layer_id, file_local_column_id)` from `COLUMN_RESOLUTION_TABLE` — NEVER by `.ld2` `STRING_TABLE` name. Authoritative `PYTREE_SPEC` lives in the snapshot root.

| Schema Operation                          | Rewrite? | Mechanism & Reader Rule                                                                                                                                                                                                     |
| ----------------------------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Add nullable column                       | **No**   | Mint `column_uuid` + `next_column_id`; old chunks lacking ID return `None`                                                                                                                                                  |
| Add non-nullable column with default      | **No**   | Mint `column_uuid` + `next_column_id` + `default_value_bytes` in schema; zone-map pruner evaluates against default when ID absent                                                                                           |
| Drop column                               | **No**   | Set `tombstoned = true` (**never reuse dropped `logical_column_id` or `column_uuid`**)                                                                                                                                      |
| Rename column                             | **No**   | Update logical name alias mapped to the same immutable `column_uuid` / `logical_column_id`                                                                                                                                  |
| Replace column via sidecar                | **No**   | Write `.col.ld2` with `replace=True`; update `COLUMN_RESOLUTION_TABLE`                                                                                                                                                      |
| Change codec on new chunks                | **No**   | Per-chunk `DirSpanEntry.codec_id`; mixed codecs across chunks are natively valid                                                                                                                                            |
| Lossless dtype widening (scalars/tensors) | **No**   | **Closed legal set only:** `I8→I16→I32→I64`, `U8→U16→U32→U64`, `U8→I16..I64`, `U16→I32..I64`, `U32→I64`, `F16→F32→F64`, `BF16→F32→F64`. All narrowing and lossy casts (`I32→F32`, `U32→I32`) are forbidden without rewrite. |
| Incompatible dtype or tensor shape change | **Yes**  | Requires `add_columns(..., replace=True)` or offline `branch.compact()` rewrite                                                                                                                                             |

______________________________________________________________________

## 6. Per-Chunk Roaring Selection Views (`.lds`) & Hardened Video `BLOB_REF`

### 6.1 Normative `.lds` Binary Layout (`LDSV`) & Locality-Preserving Elastic Lanes

```rust
#[repr(C)]
pub struct LdsvHeader {
    pub magic: [u8; 4],            // 0..4   = *b"LDSV"
    pub format_major: u16,         // 4..6   = 1 (LE)
    pub format_minor: u16,         // 6..8   = 0 (LE)
    pub min_reader_ver: u16,       // 8..10  = packed (major << 8) | minor (0x0100 for v1.0)
    pub flags: u16,                // 10..12 = bits 0..8 INCOMPAT (bit 0: HAS_WEIGHTS), bits 8..16 COMPAT
    pub chunk_count: u32,          // 12..16 = number of non-empty ChunkSelEntry records (chunk_surviving_rows > 0)
    pub total_selected_rows: u64,  // 16..24 = sum of chunk_surviving_rows
    pub entries_off: u64,          // 24..32 = 64
    pub total_weight_sum: f64,     // 32..40 = finite >= 0.0 (MUST match sum(chunk_weight_sum) within FP tolerance!)
    pub trailing_tlv_off: u64,     // 40..48 = 0 in v1.0 (optional trailing TLV extension offset for v1.1+)
    pub weights_codec: u8,         // 48..49 = 0=F32, 1=F16, 2=UNIFORM_F32 (4B/chunk), 3=ZSTD_F32
    pub reserved1: [u8; 11],       // 49..60 = must be 0 in v1.0
    pub header_crc32c: u32,        // 60..64 = CRC32C([0..60]) (trailing u32 page_crc32c = CRC32C([0..EOF-4]))
}
// size_of::<LdsvHeader>() == 64

#[repr(C)]
pub struct ChunkSelEntry {
    pub chunk_uuid: [u8; 16],      // 0..16  = exact base chunk UUID (enables chunk_uuid join in readers & repo.diff!)
    pub chunk_surviving_rows: u32, // 16..20 = exact Roaring cardinality (> 0; 0-row chunks are omitted!)
    pub bitmap_len: u32,           // 20..24 = exact portable 32-bit Roaring byte length (bounds-checked!)
    pub chunk_weight_sum: f64,     // 24..32 = finite >= 0.0
    pub bitmap_off: u64,           // 32..40 = file offset of portable 32-bit Roaring bitmap (>4 GiB safe!)
    pub weights_off: u64,          // 40..48 = 4B-aligned offset of encoded weights payload (0 if !HAS_WEIGHTS)
    pub weights_len: u32,          // 48..52 = exact encoded byte length of weights payload (4B for UNIFORM_F32, etc.)
    pub reserved: u32,             // 52..56 = must be 0 in v1.0
}
// size_of::<ChunkSelEntry>() == 56
```

- **Pre-materialized views, anti-DoS validation, & zero-row omission:** Child views (`parent_view` set) are strictly **pre-materialized** at creation time (`parent_view` is lineage metadata only). Readers MUST enforce `page_len <= MAX_LDSV_PAGE_BYTES` (`64 MiB`, accommodating `f32` weights on high-row-count scalar pages), unique `chunk_uuid`s, non-overlapping checked bounds on all `[bitmap_off .. +bitmap_len)` and `[weights_off .. +weights_len)` spans, exact verification of `total_weight_sum` against `sum(chunk_weight_sum)` (rejecting forged weight sums), and per-chunk Roaring invariants (`bitmap.len() == chunk_surviving_rows` and `bitmap.max() < base_chunk.num_rows`) before slicing. Chunks with `0` surviving rows are omitted from `ChunkSelEntry[]` (joined by `chunk_uuid`), and pages where every chunk has `0` surviving rows use the `[0u8; 32]` sentinel in `LDSM` (ensuring `feistel_permute` never receives `n == 0`).
- **Locality-preserving `LogicalLanePlan` sharding (aligning with `elastic.py` + `lanes.rs`):** Surviving chunks are assigned to logical lanes weighted by `chunk_surviving_rows`, and **`feistel_permute` runs within each chunk's surviving set** `0 .. chunk_surviving_rows` -> Roaring `select(local_k)` — preserving sequential chunk I/O, node-cache locality, and `R >= 0.70` whole-GET collapse.
- **Weighted sampling (`f32` weights, rejecting negative/`NaN`/`Inf`):** Two-level hierarchical sampling (alias/CDF over `chunk_weight_sum`, then per-chunk row alias/CDF — separate from uniform Feistel bijection).
- **Automatic reader vs. offline compaction policy:**

| Effective Survival Rate (`S`) | Automatic Reader Strategy (Cloud S3/R2)                            | Offline Compaction Policy                                                                           |
| ----------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| `S >= 0.70`                   | Whole-chunk `GET` + drop filtered rows in memory                   | No compaction needed                                                                                |
| `0.20 <= S < 0.70`            | Coalesced sparse range-GETs via Range Planner (`3.0×–3.5×` faster) | Optional                                                                                            |
| `S < 0.20`                    | Coalesced sparse range-GETs (`7.3×` faster on single epoch)        | **Recommended:** `repo.materialize_view(view, into_branch=...\|into_repo=...)` for multi-epoch runs |

### 6.2 External `BLOB_REF` & Standard / Fragmented MP4 Video Demux Contract

- **External integrity:** Both `BlobRefRow` (32 B) and `InitSegmentEntry` (`TLV 0x0008`) record immutable `version_id_idx` + `etag_hint64 = xxHash3-64(raw_etag_utf8_trimmed_of_quotes)`. Phase 3 v1 `VIDEO_SEGMENT` enforces single-object MP4/fMP4 (`VideoSegmentRow.uri_id == InitSegmentEntry.uri_id`) so `(version_id_idx, etag_hint64)` pins both init and media bytes (multi-file `.m4s` segments deferred to Phase 3b). Missing/mutated objects raise `ExternalBlobMismatchError` by default.
- **Decodable video (`VideoSegmentRow`, 56 B):**
  - Trimming is driven strictly by presentation interval **`[requested_pts_start_us, requested_pts_end_us)`**; on Open-GOP H.265 streams, the indexer backs up `media_byte_off` to the preceding closed-GOP IDR/CRA (`decode_start_dts_us`).
  - **Fragmented MP4 (`FRAGMENTED_MP4 = 1`):** Concatenate cached `init_segment` (`ftyp + moov`) with the single `moof + mdat` range (`1 GET/clip` amortized; `2 GETs` cold).
  - **Standard MP4 (`FRAGMENTED_MP4 = 0`):** `InitSegmentEntry` stores separate `(ftyp_off, ftyp_len)` and `(moov_off, moov_len)` spans (+ optional `extradata_bytes`). Readers feed PyAV/FFmpeg via a **sparse virtual `AVIOContext`** mapping `[0..ftyp_len]`, `[moov_off..moov_end]`, and `[media_byte_off..+len]` at their true file offsets, OR decode `mdat` directly using cached `avcC`/`hvcC` extradata + packet table.
  - **Phase 3 v1 ingest scope:** Single-object standard MP4 (`isom`/`mp42`) and `fMP4` with **H.264/AVC (`avc1`)** and **H.265/HEVC (`hvc1`/`hev1`)** video tracks (multi-file `.m4s`, AV1, Matroska/WebM, audio tracks, and unindexed VFR deferred to Phase 3b). Video benchmarks MUST report both HTTP request count and wire bytes.
