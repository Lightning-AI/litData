# Contract 3: LitData Data Delivery Specification

- **Parent RFC:** [RFC 0001: LDV2 Storage & Data-Delivery Engine](../0001-ldv2-storage-engine.md)
- **Status:** Wire-Format Freeze Candidate (Rev 10 — Implemented & Verified in Rust `_litdata_rs` + Python)

______________________________________________________________________

## 1. Precise Cloud RTT Model & Range Planner

### 1.1 Explicit Request/RTT Scenarios

S3/R2/GCS `GetObject` supports **one contiguous byte range per HTTP request** (no arbitrary multi-range scatter in a single request). LDV2 never promises 1 HTTP GET for arbitrary sparse projections; instead it defines exact request expectations:

| Scenario                                                                   | Remote Object-Store Requests                                                                                                                                            | Wall-Clock RTTs |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------: |
| **Cold dataset open (`branch="main"` / `tag=...` / unqualified `ref=`)**   | `GET refs/{branches,tags}/<name>` (parallel 1 RTT if unqualified, uncached) + `GET snapshots/v*.ldm`                                                                    |               2 |
| **Pinned dataset open (`snapshot=...`)**                                   | `GET snapshots/v*.ldm`                                                                                                                                                  |               1 |
| **Cold directory page (~256 KiB, ~299 chunks)**                            | `GET pages/<blake3_256>.ldm` (amortized across chunks in page)                                                                                                          |              +1 |
| **Warm dir + cold chunk (1 contiguous col/group, e.g. `C3`/`C4`)**         | 1 ranged `GetObject` via `DirSpanEntry.(region_off, region_len)` (`read_chunk_columns_zero_footer`, zero Footer!)                                                       |               1 |
| **Warm dir + cold fixed random rows (`C5b` `clip_emb`, unencrypted)**      | Coalesced ranged `GetObject`s via `region_off + data_rel_off` + `row_stride` (zero Footer; scalar `BOOL` uses `row_idx >> 3`; sparse reads verify touched 256 KiB stripes) |    1 (parallel) |
| **Warm dir + cold varlen/framed/encrypted random rows (`C5a`, enc `C5b`)** | RTT 1: `[region_off .. +data_rel_off]` and/or `frame_table_rel_off` (zero Footer!); RTT 2: ONLY touched frames or 256 KiB stripes (+ per-stripe CRC32C verification)    |               2 |
| **Warm dir + cold chunk (`num_coalesced_ranges > 1` & `R >= 0.70`)**       | 1 full-object `GetObject` (verified against `ChunkDirHeader.footer_auth_or_blake3`)                                                                                     |               1 |
| **Warm node-local cache**                                                  | 0 remote requests                                                                                                                                                       |               0 |

*(Note: `BLOB_REF`/`VIDEO_SEGMENT` columns require `TLV 0x0008` from the `.ld2` Footer [cached after 1 RTT per chunk]; wide schemas with `> 64` spans that set `DIR_PAGE_FLAG_OMIT_SPANS` or evolved `ColumnGroup` chunks whose `ChunkDirHeader.schema_fingerprint` is absent from `LDSM`'s `group_layouts_json` map fall back transparently to 1-RTT Footer fetch. Standalone suffix opens of encrypted chunks fetch `[0..64]` alongside the tail to verify `FooterAuthTag`; warm-dir zero-Footer reads verify `LDSMAuthTag` + per-frame AES-GCM + `DirSpanEntry` component CRCs.)*

### 1.2 Range Planner & Physical-Byte Collapse Ratio (`R`)

The Range Planner runs **in the reader** (never baked into `.ld2`):

1. **Adjacent span coalescing first:** Sort requested byte spans by offset and merge adjacent spans separated by `gap <= gap_coalesce_bytes` (default `256 KiB` on S3/R2, `64 KiB` on NVMe) up to `max_coalesced_range_bytes` (default `16 MiB`).
2. **Physical-byte ratio (`R`):** `R = sum(post_coalescing_wire_bytes) / total_chunk_bytes` (strictly post-coalescing physical wire bytes, never column count).
3. **Whole-object collapse (multi-range only!):** Collapse to **1 full-object `GET`** ONLY when **`num_coalesced_ranges > 1`** AND (`R >= collapse_threshold` \[default `0.70`\] OR `total_chunk_bytes <= min_range_chunk_bytes` \[default `2 MiB`\]) — unless full-chunk cache warming is explicitly requested. When `num_coalesced_ranges == 1`, a ranged GET is already 1 HTTP request, avoiding 375× egress blowup on small chunks!
4. **Bounded parallel fetch:** Dispatch remaining coalesced spans concurrently over HTTP/2 up to `max_concurrent_ranges_per_chunk` (default `8`).

______________________________________________________________________

## 2. Crash-Safe Hybrid Shared 8-GPU Node-Local Cache

### 2.1 Hybrid Span/Block Policy (Eliminating 25×–390× Block-Rounding Amplification)

- **Uncached mutable control files:** `refs/branches/*`, `refs/tags/*`, `leases/*`, and `gc/*` **MUST NEVER** enter the immutable cache and MUST send `Cache-Control: no-cache`.
- **Whole-object immutable metadata cache:** `snapshots/*.ldm`, `pages/*.ldm`, `sidecar_pages/*/*.ldm`, and `selections/*/*.lds` are always cached as single exact whole-object entries (independent of `cache_block_size / 4`), keyed by content address (`snapshot_id` or 256-bit `BLAKE3` hash).
- **Two-tier chunk data caching:**
  1. **Targeted small projections & sparse random slices (`span_len < cache_block_size / 4`):**
     - **Full small-column / group projections** (e.g., `C4` 10 KB scalar group): fetched at their **exact** Range-Planner span (zero 1 MiB rounding amplification!), splitting coalesced multi-span HTTP responses into individual span cache entries keyed by `(namespace_id, object_identity, span_off, span_len)`.
     - **Sparse random row slices** (e.g., `C5a`/`C5b` 64 random rows): cached at exact fetched span boundaries (`span:<chunk_uuid>:<start>:<end>`) with trailing 16B `LDCB` integrity verification so repeated random-row reads hit NVMe with zero HTTP requests and self-heal bit-rot cleanly.
  2. **Large sequential / shared multi-GPU scans (`C1`, multi-epoch `C2`/`C3`, `VIDEO_SEGMENT` ranges):**
     - Cached in fixed aligned object blocks (default **`256 KiB`**, configurable to `1–4 MiB` for media-heavy buckets).
     - `object_identity` MUST include `chunk_uuid` for immutable `.ld2`/`.col.ld2`, `snapshot_id` for snapshots, 256-bit `BLAKE3` hash for `LDPG`/`LDSV` pages, and `(uri_hash, version_id_or_etag)` for external `BLOB_REF`/`VIDEO_SEGMENT` objects so external mutations never return stale blocks.
     - **Trailing 16-byte local integrity footer** (`magic[4] = *b"LDCB"`, `ver_flags: u32`, `xxhash3_64: u64` at EOF-16 — NEVER a prepended header!): preserves offset-0 **64B SIMD & 4 KiB `O_DIRECT` alignment** on `mmap`/direct reads while enabling exact per-block NVMe bit-rot detection & single-retry re-fetch independent of `.ld2` frame boundaries. Readers MUST verify `file_size >= 16 && file_size - 16 == expected_len` (and under opt-in `O_DIRECT`, allocate a 4 KiB-rounded bounce buffer so the trailing 16 B footer reads without `EINVAL`).

### 2.2 Crash-Safe Locking, Pinning, & Multi-Tenant Security

- **Deadlock-free single-flight coalescing (Linux `F_OFD_SETLK`):** Maps cache keys to stripes `0 .. 4095` on a fixed 4,096-byte `flight.lock` file:
  - **Strict `stripe_idx` ordering:** Multi-block fetches deduplicate stripes and acquire locks in **strictly ascending `stripe_idx` order** (NEVER `block_idx` order — eliminating AB-BA stripe-collision deadlocks and self-deadlocks!).
  - **Fresh `fd` per lock guard:** Each thread opens its own file descriptor to `flight.lock` (`open()` — never sharing/duplicating one `fd` across Rayon/Python threads, so `F_OFD_SETLK` excludes threads properly!).
  - **Non-blocking `F_OFD_SETLK` + jittered backoff:** Polls `CancellationToken` cleanly without blocking in kernel wait queues; kernel **automatically releases all locks on `SIGKILL` / OOM kill**. On non-Linux hosts (macOS local dev), falls back to in-process striped mutex + per-stripe `flock`.
- **Crash-safe pinning & eviction:** Active readers hold open file descriptors (`open-fd` semantics — evictors `unlink()` cold files without disturbing live readers, skip `.tmp.<pid>.*` files younger than 1 hour or owned by a live PID, and `SIGKILL` closes all fds automatically with zero leaked pin refcounts!). Atomic publication writes `.tmp.<pid>.<nonce>` -> verifies `Content-Length` + appends trailing 16B `xxHash3-64` footer -> `rename()`.
- **Multi-tenant isolation (`0o700` default):** Defaults to **`0o700` per-UID** directory keyed by **128-bit BLAKE3** of canonical `(endpoint, bucket, prefix, principal_scope)`. Cross-UID sharing on multi-tenant hosts requires an explicit privileged local cache daemon verifying caller IAM authorization before serving hits.

### 2.3 Required Cache & Fetch Telemetry

Exposed via `StreamingDataLoader.stats()`:
`cache_hit_bytes`, `cache_miss_bytes`, `remote_fetch_bytes`, `coalesced_requests`, `duplicate_fetches_prevented`, `eviction_bytes`, `cache_corrupt_evictions`, `cache_wait_time_ms` (p50/p99), `remote_latency_ms` (p50/p99).

______________________________________________________________________

## 3. Adaptive Local I/O Engine

Deterministic low-overhead selector (telemetry-logged, no learned scheduler) taking range count, avg range size, fragmentation, cache residency, storage class, concurrency, and host-vs-GPU destination:

1. **`mmap`:** Warm / sequential scans and packed scalar sweeps (`16 ms` B1 warm, `0.09 ms` B4 warm).
2. **Rayon parallel `pread`:** Cold NVMe, sparse random batch sampling, and cold column projections (`0.48 ms` B4 cold, `1.73 ms` B5 emb, `15.5 ms` B5 full).
3. **Opt-in `O_DIRECT`:** Disabled by default (`0–12%` cold gain vs `11×` warm regression); explicit flag for multi-TB single-pass datasets where page-cache pressure harms host RAM.

______________________________________________________________________

## 4. Decoupled GPU Delivery, NUMA `PinnedBatchRing`, & Runtime Boundary

The `.ld2` storage crate (`rust/litdata-rs/src/ldv2/`) **MUST NOT** depend on CUDA, PyTorch tensors, or GPU buffer lifetimes. It emits decoded columns into a clean `BatchSink` trait owned by the GPU delivery layer:

```text
  LDV2 Reader (Contract 1 & 2)
       │  zero-copy slices / SIMD BITPACK unpack / decompressed spans
       ▼
  Decode & Transform Stage
       ├── Tensor Path: direct copy/unpack into leased NUMA-local pinned slot (retained Py<PyAny> for BF16!)
       └── Media Path:  shared stateless libjpeg-turbo / NVDEC decode pool
       ▼
  BatchSink -> Partial-PyTree PinnedBatchRing (fixed tensors in ring; str/bytes/ragged side-carried)
       ▼
  Async CUDA H2D Stream (cudaMemcpyAsync + cudaEvent_t) -> Target GPU
```

### 4.1 Explicit Integration Requirements With `/tmp/litdata-rust` (PR #992 & PR #993)

1. **Partial-PyTree `PinnedBatchRing` support:** Extend `pinned_ring.py` so fixed-shape tensor leaves occupy pinned ring slots while `str`, `bytes`, and variable-shape `LIST_VARLEN` leaves are side-carried (instead of setting `_ring_unsupported = True`).
2. **Memory-safe `bfloat16` & `FP8` FFI:** Because `pybuf.rs` PEP 3118 export fails on PyTorch `bfloat16`, `float8_e4m3fn`, and `float8_e5m2`, Rust `BatchSink` writes target `tensor.view(torch.uint8)` OR receive `(data_ptr: usize, nbytes: usize)` **strictly paired with a stack-pinned `Py<PyAny>` strong reference** held on the GIL-attached calling frame (asserting `is_contiguous() && is_cpu() && !is_inference() && !requires_grad`). The `Py<PyAny>` MUST NEVER be moved into or dropped inside a GIL-released Rayon task — all worker writes MUST drain before the calling frame releases `Py<PyAny>`.
3. **True PCIe-BDF NUMA pinning (bypassing `CachingHostAllocator`):** On Linux dual-socket 8-GPU nodes, allocate each GPU rank `r`'s ring slabs (strictly **post-fork** in `backend="process"`) via `mmap(MAP_ANONYMOUS|MAP_PRIVATE)` -> `mbind(MPOL_PREFERRED, target_numa_node)` -> first-touch fault -> `cudaHostRegister` (or restore `MPOL_DEFAULT` immediately around fresh `cudaHostAlloc`), avoiding PyTorch's `CachingHostAllocator` cross-socket reuse and avoiding `MPOL_BIND` OOM kills (graceful fallback when containerized/unprivileged).
4. **Process-mode ownership & DMA-safe cancellation/epoch-reset/teardown:**
   - Under `backend="thread"`, workers write directly into rank `r`'s `PinnedBatchRing` slots. Under `backend="process"`, forked workers transfer via `shm_coalesce` -> consumer ring.
   - `CancellationToken` cancels pending range fetches and drops un-enqueued decodes immediately; for any slot already enqueued on `h2d_stream`, **`PinnedBatchRing.reset_for_new_epoch()`** MUST call `h2d_done.synchronize()` before recycling the slot, and teardown (`close()` / `__del__`) MUST execute **`h2d_done.synchronize() -> cudaHostUnregister -> munmap`** in strict order before freeing pinned buffers (zero DMA UAF or PCIe faults!).
   - Credit-based backpressure (`max_inflight_batches`) propagates end-to-end from `PinnedBatchRing` -> decoder -> cache -> remote fetcher, strictly bounding peak host RSS.

### 4.2 Cloud Transport, Global Rayon, Lease Heartbeat, & `fork()`-Safety Contract

Cloud HTTP/2 range-GETs, conditional CAS (`If-Match` / `If-Generation-Match`), and async chunk prefetching (`Ldv2Prefetcher`) live directly inside `_litdata_rs` via **embedded Arrow `object_store` (`rust/litdata-rs/src/ldv2/store.rs`)** paired with a PID-checked Tokio runtime, eliminating Python-side FFI hops while keeping the release wheel self-contained. Because Tokio runtimes, Rayon pools, and live Rank-0 lease heartbeat threads will deadlock forked child processes if shared across POSIX `fork()`:

- **Normative rule:** Under `backend="process"` with POSIX `fork`:
  1. **`Ldv2Store` Tokio runtime (`store.rs`):** Lazily constructs and pins its Tokio runtime to the creating PID; on any post-fork PID change in a child worker, the child transparently creates a fresh isolated Tokio runtime and HTTP connection pool without sharing parent epoll/kqueue file descriptors.
  2. **PID-checked Rayon pool:** LDV2 Rust parallelism (`reader.rs`, `writer.rs`, `store.rs`) NEVER initializes Rayon's global pool pre-fork; instead it uses a **PID-checked dedicated `rayon::ThreadPool`** lazily constructed per PID.
  3. **Rank-0 lease heartbeat thread:** The Rank-0 `leases="auto"` background heartbeat thread runs strictly in the rank-0 parent process and is quiesced / detached on `fork()` via `os.register_at_fork(...)` so child workers never inherit locked lease mutexes or duplicate heartbeats.
  4. `backend="thread"` and `multiprocessing` `spawn` / `forkserver` are natively fork-safe with zero restrictions.

______________________________________________________________________

## 5. Offline Compaction (`branch.compact()`), View Materialization (`repo.materialize_view()`), & Physical Access Profiles (P2)

- **Optional Physical Access Profiles:** Readers may emit lightweight summaries (`column_read_freq`, `co_access_pairs`, `avg_selection_survival`) to `profiles/<profile_name>.json`.
- **Strictly lossless `branch.compact()`** (committed atomically to the target branch as a new snapshot — NEVER drops rows or takes `view=`): repacks frequently co-accessed columns, folds accumulated `.col.ld2` sidecars into fresh base `.ld2` chunks, purges already-tombstoned dropped columns, rebalances skewed chunk sizes & sparse CoW directory pages, remaps all active `.lds` views cleanly, materializes `BLOB_REF` blobs (opt-in), and upgrades legacy codecs.
- **Explicit `repo.materialize_view(view, ref=..., into_branch=...|into_repo=...)`:** Physically compacts a sparse (`S < 0.20`) selection view into a **new branch** or **new standalone repository** (never silently pruning `main` or breaking sibling views), recording source `(snapshot_id, view)` lineage. Followed by two-phase `repo.gc()` (Contract 2, §3).

______________________________________________________________________

## 6. Stage-Separated End-to-End Telemetry & Scale Benchmarks

Phase 2 validation MUST report four separated metrics against LitData v1 on 8× H200 multi-node `torchrun`:

1. **Storage stage:** MB/s from R2/NVMe, remote HTTP request count, wire bytes, cache hit/coalesce/corruption stats.
2. **CPU decode stage:** CPU utilization, SIMD/JPEG decode MB/s, peak host `VmRSS`.
3. **H2D transfer stage:** Pinned ring wait time, PCIe H2D GB/s, p50/p95/p99 batch readiness latency.
4. **End-to-end training stage:** Sustained samples/sec, tokens/sec, and **GPU idle / starvation percentage** across elastic restarts, worker `SIGKILL` crashes, uneven chunk sizes, 10M–100M rows, 100k–500k chunks, skewed variable-length payloads, and 100+ column schemas.
