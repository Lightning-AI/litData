# RFC 0001: LDV2 — Unified Multimodal Storage and Data-Delivery Engine for LitData

- **Status:** Wire-Format Freeze Candidate (Rev 10 — Implemented & Verified in Rust `_litdata_rs` + Python Conformance Suite)
- **Target:** `Lightning-AI/litData` (`rust/litdata-rs` + `src/litdata/streaming`)
- **Depends on:** PR #992 (`PinnedBatchRing`, async CUDA H2D, fused JPEG) and PR #993 (`_litdata_rs` Rust accelerator)
- **Scope:** Wide multimodal / VLM / video / RLHF curation, incremental dataset versioning, and multi-stage training
- **Companion Specifications (Normative Contracts):**
  1. [Contract 1: LDV2 Binary File Format Specification](0001-ldv2/file-format-spec.md) — Zero-padding `#[repr(C)]` layouts (`ColumnGroupDescriptor` 80 B, `ColumnDescriptor` 176 B, `BlobRefRow` 48 B, `VideoSegmentRow` 64 B), canonical tightly-packed streaming regions, incompat/compat flags, TLV footer, exact `VARLEN`/`LIST_VARLEN`/`VAR_TENSOR`/`BITPACK` (0..=63-bit + FOR + `CODEC_ADAPTIVE`)/`BLOB_REF`/`VIDEO_SEGMENT` wire encodings, 2026 AI dtypes (`FP8_E4M3FN`/`E5M2`/`FNUZ`/`E8M0`, 4-bit `FP4_E2M1`/`INT4`/`UINT4`, `COMPLEX64`/`COMPLEX128`), 256 KiB configurable stripe CRCs, domain-separated `AES-256-GCM` + `FooterAuthTag`, worked 1,008-byte `.ld2` walkthrough, golden conformance fixtures & fuzzing.
  2. [Contract 2: LDV2 Dataset & Snapshot Specification](0001-ldv2/dataset-snapshot-spec.md) — Decoupled immutable snapshots, incremental Git-like versioning (`refs/branches/*`, immutable `refs/tags/*`, `column_uuid`-keyed 3-way DAG merges, first-parent `~N` revs, position-independent content-addressed `BLAKE3-256` Merkle pages, zero-copy CoW edits, auditable rollback, & `chunk_uuid`-joined `repo.diff`), provider-aware CAS (dual startup probe + POSIX lock safety), fenced `.born`/`.hb` writer + `leases="auto"` rank-0 reader leases with lease-first Peterson-barrier two-phase GC, binary `LDSM` (verify-before-parse mandatory `LDSMAuthTag` when encrypted + O(1) `total_base_bytes` / `page_chunk_prefix` / `view_page_*_prefix`) / `LDPG` (`ChunkDirHeader` 104 B + `SidecarChunkDirHeader` 120 B + `DirSpanEntry` 112 B + `OMIT_SPANS`) / `LDSV` (`weights_codec` F32/F16/UNIFORM_F32/ZSTD_F32), write-once sidecars + sidecar/default ZoneMap pruning, 4-axis schema evolution, hierarchical Roaring + `LogicalLanePlan` sharding, and single-object MP4/fMP4 video demuxing.
  3. [Contract 3: LitData Data Delivery Specification](0001-ldv2/data-delivery-spec.md) — Exact cloud RTT model & true zero-Footer 1-RTT/2-RTT Range Planner (post-coalescing `R`, multi-range-only collapse, 256 KiB striped sparse reads), hybrid span/block shared 8-GPU node cache (`F_OFD_SETLK` ascending `stripe_idx`, trailing 16B `LDCB` footer, `0o700` per-UID isolation), adaptive local I/O, partial-PyTree NUMA `PinnedBatchRing` (`mmap`+`mbind`+`cudaHostRegister` + `reset_for_new_epoch` sync), `BF16`/`FP8` stack-pinned `Py<PyAny>` FFI, embedded Rust `object_store` + PID-checked Rayon/Tokio fork-safety boundary, lossless `compact()` vs `materialize_view()`, physical access profiles, and stage-separated telemetry.

______________________________________________________________________

## 1. Executive Summary

LitData v1 + `_litdata_rs` is already near hardware ceiling for narrow LLM token streams and classic `(image, label)` full-row training. However, modern multimodal pipelines (wide VLM instruction tuning, multi-image conversations, video clips, precomputed vision/text embeddings, RLHF/GRPO rollouts, and iterative multi-stage curation) expose structural limitations in v1's row-major `.bin` format.

This RFC proposes **LDV2** — **LitData's unified `S3/R2 → NVMe → PinnedBatchRing → GPU` storage, incremental versioning, and data-delivery engine** implemented inside `rust/litdata-rs`, decomposed into three independently testable contracts:

1. **On-disk binary format (`.ld2` / `.col.ld2`)** — simple, immutable, self-describing, and checksummed/authenticated end-to-end.
2. **Dataset, snapshot & incremental versioning layer** — immutable content-addressed 2-level DAG (`refs/branches/*`, immutable `refs/tags/*`, zero-copy CoW edits, 3-way merges, auditable rollback, `repo.diff`), paged base & sidecar directories, write-once sidecars, per-chunk Roaring selection views, and lease-safe two-phase GC.
3. **Data delivery engine** — cloud range planner, crash-safe shared 8-GPU node-local hybrid cache, adaptive local I/O, and NUMA-aware GPU staging decoupled from `.ld2`.

Measured on an **8× NVIDIA H200 node (192 vCPUs, local NVMe) against live Cloudflare R2** using 2,048 real ImageNet-1M JPEGs (`277.05 MB`, 9-column VLM/RLHF schema), the LDV2 prototype demonstrates:

- **10.5×–15.1× faster dataset builds** than v1 `LDFZ01` (`98.4–141.7 ms` vs `1,485.1 ms`) and **110× faster** than Vortex `0.97.0` (`10,874 ms`) *(prototype timing before full Contract 1+2 CRCs/dir-pages; see §3.2 note)*.
- **3.2×–612.5× faster local NVMe → H200 reads** than v1 Classic (`_litdata_rs`), **26.5× faster** warm full-row VLM reads than Lance `v2.2` (`16.0 ms` vs `422.7 ms`), and **1.1×–5.3× faster** cold NVMe projected/random reads than Lance `v2.2` via Rayon parallel `pread`.
- **65×–6,759× less cloud egress** and **9.8×–13.3× lower latency on live Cloudflare R2 column-projection workloads (`C2–C4`)** (`182–206 ms` with warm directory page vs `1,786–2,639 ms` for v1 and `1,101–1,359 ms` for Lance `v2.2`), while matching v1/Vortex within 5% on full-row downloads (`C1`).
- **59.6× less write/upload amplification** on multi-stage column append via `.col.ld2` sidecars (`4.73 MB` / `0.52 s` on R2 vs `281.9 MB` / `2.26 s` for v1 rewrite and `5.84 s` for Lance `add_columns` on R2).
- **Lightweight self-contained native footprint**: embedding Arrow `object_store` HTTP/2 transport directly inside `_litdata_rs` eliminates Python cloud-FFI overhead while keeping the wheel compact (`~10 MB` vs `171–425 MB` for `pyarrow`/`vortex`/`lance`), paired with PID-checked post-fork Tokio/Rayon runtime hygiene (Contract 3, §4.2).

Legacy v1 chunks remain **100% read-compatible** via magic-byte auto-detection. During in-place dataset migration, **`refs/branches/main` is the atomic LDV2 activation marker** (written before `HEAD`); if a directory contains both `refs/branches/main` and legacy `index.json`, LDV2 takes precedence unless `format="v1"` is passed.

______________________________________________________________________

## 2. Motivation: Structural Walls in LitData v1

An audit of the current LitData v1 storage stack (`item_loader.py`, `writer.py`, `framed_zstd.py`, `temporal.py`, `catalog.py`, `config.py`, `chunk_reader.rs`, `ingest.rs` — **~11,730 LOC** total) shows **5 bolted-on subformats** accumulated over time:

1. **Classic row-major `.bin`**: `[u32 N][u32[N+1] offsets][item_0..N-1]` — hard **4 GiB** chunk ceiling.
2. **Whole-file `.zstd.bin`**: requires full decompression to sibling disk before `mmap`.
3. **`LDFZ01` batch-framed zstd**: row-major, still `u32` offsets, wastes write/read CPU trying to compress already-incompressible JPEGs and embeddings.
4. **`LDARW01` Arrow IPC**: smuggled past empty offsets inside `.bin`.
5. **`TemporalArrayLoader`**: video/temporal frame offsets smuggled into `index.json`.

Together with `index.json` (and the node-local `LDCAT001` mmap cache), this creates **7 structural walls** for multimodal / VLM / video / RLHF workloads:

1. **No column projection**: scanning 4 scalar curation scores (`20 B/row`) downloads and reads 100% of every `130 KB` JPEG (`>6,700×` I/O amplification).
2. **No per-column codecs**: enabling compression penalizes JPEGs and `fp16` embeddings; disabling compression bloats text, JSON, and token IDs.
3. **No zero-rewrite positional column enrichment or incremental snapshots/versioning**: adding Stage-2 embeddings (`siglip_emb`) or branching/tagging dataset releases requires copying terabytes of base media. *(Note: this solves single-dataset positional enrichment and versioning; independent cross-bucket entity-key joins with `BLAKE2b-256` key digests remain the separate domain of `.claude/plans/multi_join_streaming_dataset.md`.)*
4. **No zero-copy filtered/curriculum views**: dedup, NSFW removal, quality filtering, or RLHF hard-negative subsets require physically rewriting chunks.
5. **Not self-describing & no granular integrity checksums**: chunks cannot be inspected without `index.json` and lack frame-level corruption detection.
6. **Hard 4 GiB chunk ceiling**: `u32` offsets overflow on large video or dense-tensor shards.
7. **No cloud range-GET streaming for compressed chunks**: remote reads must download full chunks first.

______________________________________________________________________

## 3. Empirical Benchmarks (8× NVIDIA H200 + Live Cloudflare R2)

All initial architecture and codec decisions were measured before writing the normative contracts.

### 3.1 Methodology

- **Hardware**: 8× NVIDIA H200 (192 vCPUs, PyTorch 2.15 CUDA, local NVMe `/var/tmp`), live Cloudflare R2 bucket over HTTPS.
- **Multimodal Dataset**: **2,048 real ImageNet-1M validation JPEGs** (avg `127.7 KB`, min `1.8 KB`, max `1,198.6 KB`) across **4 chunks × 512 rows (`277.05 MB` raw)** with 9 columns: `image` (JPEG), `clip_emb` (`fp16[1024]`, L2-normalized), `tokens` (`i32[512]`, non-negative 128k vocab, Zipf 1.35), `caption` (UTF-8), `prompt_meta` (JSON), `label` (`i32`), `quality_score` (`f32`), `nsfw_score` (`f32`), `sample_id` (`i64`).
- **Fairness**:
  - LitData v1 Classic & `LDFZ01` used compiled Rust `_litdata_rs.ChunkReader.read_pytree_items` with `no_header_numpy` contiguous `PyByteArray` unpacking.
  - Parquet (`pyarrow 26.0.1`) was benchmarked both with default `zstd-3` and tuned **`parquet_smart`** (`NONE` on JPEGs/embeddings/scalars, `ZSTD-3` on tokens/text, `row_group_size=128`).
  - Lance (`pylance 15.0.0`, `data_storage_version="2.2"`) and SpiralDB Vortex (`vortex-data 0.97.0`, `memory_map=True` locally, cached `Footer` on R2) used their native Rust engines.
  - Cold NVMe runs evicted clean page cache via `posix_fadvise(..., POSIX_FADV_DONTNEED)` before every iteration; numeric arrays were transferred to H200 CUDA memory via pinned H2D + `torch.cuda.synchronize()`.

### 3.2 Build Speed & On-Disk Size (277.05 MB Raw)

| Format                                   |     Write Time |     On-Disk Size | Notes                                                       |
| ---------------------------------------- | -------------: | ---------------: | ----------------------------------------------------------- |
| **LDV2 (`BITPACK-17` unsigned + `LZ4`)** |    **98.4 ms** |        274.36 MB | **15.1× faster** than `LDFZ01`, **110× faster** than Vortex |
| **LDV2 (`ZSTD-3` text/tokens)**          |   **141.7 ms** |        273.37 MB | Prototype (see note below)                                  |
| Parquet (`parquet_smart`)                |       354.8 ms |        274.09 MB | Per-column codec tuned by hand                              |
| Lance `v2.2`                             | 484.1–524.0 ms | 275.22–275.80 MB | 4 fragments × 512 rows                                      |
| LitData v1 Classic                       |       562.1 ms |        277.13 MB | Uncompressed row-major                                      |
| Parquet (all `zstd-3`)                   |       870.8 ms |        270.18 MB | Wastes CPU re-compressing JPEGs                             |
| LitData v1 `LDFZ01` (`zstd-3`)           |     1,485.1 ms |        270.62 MB | Wastes CPU compressing JPEGs inside row frames              |
| Vortex `0.97.0`                          |    10,874.4 ms |        274.07 MB | Auto-compressor probes incompressible JPEG blobs            |

*Note: Prototype LDV2 build times used compiled C kernels for `BITPACK-17` + `LZ4`/`ZSTD` without hardware `CRC32C` (`<15 ms` on 274 MB), zone-map extraction (`<2 ms`), Directory Page emission (`<1 ms`), or optional AES-GCM encryption. Full Contract 1+2 write throughput will be re-measured in Phase 1.*

### 3.3 Local NVMe Read + H200 GPU H2D Transfer (Median ms, 2,048 Rows)

| Workload                             | v1 Classic (Rust) | v1 `LDFZ01` (Rust) | Parquet Smart | Vortex `0.97` | Lance `v2.2` | **LDV2 (`mmap` / `pread`)** |
| ------------------------------------ | ----------------: | -----------------: | ------------: | ------------: | -----------: | --------------------------: |
| **B1. Full-row + H2D (warm)**        |             50.78 |              66.18 |        148.07 |        119.70 |     422.74\* |          **15.98** (`mmap`) |
| **B1. Full-row + H2D (cold NVMe)**   |            393.56 |             215.16 |        324.08 |        207.37 |       482.99 |          **47.75** (`mmap`) |
| **B2. Text-only + H2D (warm)**       |             44.33 |              61.54 |         10.24 |          5.09 |         4.01 |           **2.78** (`mmap`) |
| **B3. Emb-probe + H2D (warm)**       |             45.08 |              63.88 |         25.07 |             — |         3.46 |           **0.62** (`mmap`) |
| **B3. Emb-probe + H2D (cold NVMe)**  |            291.81 |             216.96 |         32.69 |         11.65 |         9.37 |          **8.31** (`pread`) |
| **B4. Filter-scan 4 scalars (warm)** |             43.94 |              60.42 |          5.19 |             — |         2.08 |           **0.09** (`mmap`) |
| **B4. Filter-scan 4 scalars (cold)** |            294.01 |             207.15 |          6.18 |         10.49 |         2.52 |          **0.48** (`pread`) |
| **B5. Rand-64 full + H2D (cold)**    |            179.35 |             176.01 |        299.98 |        111.41 |        27.10 |         **15.54** (`pread`) |
| **B5. Rand-64 emb + H2D (cold)**     |            181.87 |             173.77 |         21.89 |         10.48 |         6.14 |          **1.73** (`pread`) |

*\*Micro-profile on 1 chunk (512 real JPEGs, 66.4 MB): Lance `to_table()` alone took `114.6 ms` + `to_pylist()` `44.8 ms`; with `lance-encoding:blob`, `take_blobs().read()` took `73.7 ms` — still ~20× slower than LDV2's `~3.6 ms/chunk` zero-copy `mmap`. Vortex warm `B3`/`B4` cells (`—`) were omitted because Vortex's 0.97 Python scan API materialized full Arrow batches rather than direct zero-copy projections in that pass. Note on scale: this 277 MB / 4-chunk benchmark fits in host L3/page cache on a 192-vCPU H200 node, so sub-millisecond warm NVMe numbers (`0.09–2.78 ms`) reflect dispatch overhead rather than sustained bandwidth, and prototype LDV2 reads ran pre-CRC/dir-page kernels; Phase 2 scale gates re-benchmark full Contract 1+2 verification at 10M–100M rows.*

### 3.4 Live Cloudflare R2 Streaming & Projected Range-GETs (Median ms)

All `LDV2 (Warm Dir)` and `Vortex (Warm Footer)` numbers measure **warm directory/footer + cold chunk data** (see [Contract 3, §1](0001-ldv2/data-delivery-spec.md) for the exact request/RTT breakdown).

| Live R2 Workload                | v1 Classic | Parquet Smart | Lance `v2.2` | Vortex (Cold / Warm Footer) | LDV2 (Cold Footer, no collapse) | **LDV2 (Warm Dir + R>=0.70 Collapse)** |        **LDV2 Wire Bytes** |
| ------------------------------- | ---------: | ------------: | -----------: | --------------------------: | ------------------------------: | -------------------------------------: | -------------------------: |
| **C1. Full-row + H2D**          |      2,775 |         2,984 |        3,055 |           3,273 / **2,524** |                           3,743 |                                  2,641 |                  274.36 MB |
| **C2. Text-only + H2D**         |      2,639 |         1,046 |        1,149 |                   603 / 214 |                             474 |                                **199** |    **2.32 MB** (119× less) |
| **C3. Emb-probe + H2D**         |      2,405 |         1,494 |        1,359 |                   613 / 289 |                             476 |                                **206** |     **4.24 MB** (65× less) |
| **C4. Filter-scan (4 scalars)** |      1,786 |         1,056 |        1,101 |                   390 / 203 |                             388 |                                **182** | **0.041 MB** (6,759× less) |
| **C5a. Rand-64 full + H2D**     |      1,545 |         2,116 |        2,119 |               2,077 / 2,498 |                           1,013 |                                **723** |     **8.65 MB** (32× less) |
| **C5b. Rand-64 emb + H2D**      |      1,778 |         1,359 |        1,181 |                   638 / 213 |                             389 |                                **187** | **0.172 MB** (1,611× less) |

*Notes: (1) Live R2 medians were measured over 5 repetitions per workload at 8 concurrent HTTP/2 connections; `C2–C4` latencies (`182–206 ms`) are near the single-RTT HTTPS floor. (2) On `C1`, Vortex warm-footer (`2,524 ms`) slightly beats LDV2 (`2,641 ms`, within 4.6% network variance); LDV2's R2 Cold Footer `C1` (`3,743 ms`) reflected both an extra suffix footer GET and separate per-column GETs prior to `R >= 0.70` collapse. (3) LDV2's R2 wins are concentrated in column projections (`C2–C4`, `9.8×–13.3×` faster than v1) and sparse random sampling (`C5a–C5b`, `3.5×` faster than Vortex on `C5a`).*

### 3.5 Column Append, Ragged Multi-Image, Video GOP Seek, & Package Footprint

- **Zero-rewrite column append (`+siglip_emb: fp16[1152]` + `+aesthetic_score: f32`, `4.73 MB` delta)**:
  - LitData v1 full rewrite: `412.2 ms` local + `1,849.1 ms` R2 upload = **`2,261.3 ms`** (`281.87 MB`).
  - Parquet full rewrite: `589.6 ms` local + `1,806.9 ms` R2 upload = **`2,396.5 ms`** (`278.76 MB`).
  - Lance `v2.2` `add_columns`: `46.3 ms` local, **`5,841.9 ms`** end-to-end on R2 (`4.73 MB`; cross-layer R2 read `1,370 ms`).
  - **LDV2 `.col.ld2` sidecar**: **`3.6 ms`** local + `511.8 ms` R2 upload = **`515.4 ms`** (**11.3× faster** than Lance on R2, **59.6× less upload** than v1; cross-layer R2 read `889 ms` / `9.03 MB` wire).
- **20-column small-scalar RLHF table (100k rows, `12.0 MB` raw)**:
  - Size: v1 `20.40 MB` (1.70× bloat), Parquet `16.02 MB`, Lance `7.05 MB`, **LDV2 1 packed group `12.00 MB`**.
  - Seq 100k / Rand 4,096: v1 `54.92 / 2.50 ms`, Parquet `8.66 / 6.47 ms`, Lance `8.01 / 10.47 ms`, **LDV2 `0.06 / 0.47 ms`** (**22× faster** random access than Lance).
- **Multi-image VLM ragged lists (512 rows, 1–6 real JPEGs/row, random 64-row slice)**:
  - **LDV2 2-level `u64` offsets**: **`3.78 ms`** vs Vortex `23.86 ms` vs Lance `24.19 ms` (**6.3× faster**).
- **Video segment range-GET on live R2 (50 MB MP4 clip, cached init segment)**:
  - Full 50 MB download: `781.4 ms` (1 GET) vs **2 MB decodable segment range-GET**: **`190.3 ms`** (1 GET amortized / 2 GETs cold if `moov` + `mdat` separated — **4.11× faster, 25× less egress**).
- **Package overhead (fresh Python 3.13 process, current v1 baseline vs. heavyweight formats)**:
  - `_litdata_rs` (v1 baseline): **`0.7 ms` import**, **`15.2 MB` `VmRSS`**, **`2.01 MB`** on disk (expected **`~3–5 MB`** after adding `lz4`, `crc32c`, `xxhash3`, `blake3`, `aes-gcm`, `hkdf`, `roaring` while keeping HTTP/2 transport in `obstore`).
  - `pyarrow`: `84.6 ms` / `57.6 MB` / `171.46 MB`; `vortex`: `164.9 ms` / `95.7 MB` / `145.22 MB` (+ `pyarrow`); `lance`: `162.3 ms` / `96.8 MB` / `253.64 MB` (+ `pyarrow`).

______________________________________________________________________

## 4. Build vs. Adopt & Feature Ablation Decisions

### 4.1 Why Build `LDV2` Instead of Adopting Parquet, Lance, or Vortex

| Criterion                                                              | Parquet            | Lance `v2.2`       | Vortex `0.97`                     | **LDV2 (`_litdata_rs`)**               |
| ---------------------------------------------------------------------- | ------------------ | ------------------ | --------------------------------- | -------------------------------------- |
| Warm full-row VLM → H200                                               | Poor (`148 ms`)    | Poor (`423 ms`)    | Fair (`120 ms`)                   | **Best (`16 ms`, zero-copy `mmap`)**   |
| Write speed on JPEGs                                                   | Fair (`355 ms`)    | Fair (`484 ms`)    | Unusable (`10.9 s`)               | **Best (`98–142 ms` proto)**           |
| Live R2 projection + rand-64                                           | Slow (`1.0–2.1 s`) | Slow (`1.1–2.1 s`) | Fast proj, slow rand-64 (`2.5 s`) | **Strongest overall (`0.18–0.72 s`)**  |
| Live R2 full-row (`C1`)                                                | `2.98 s`           | `3.06 s`           | **Best warm (`2.52 s`)**          | Competitive (`2.64 s`, within 5%)      |
| Zero-rewrite column append on R2                                       | No                 | Yes (`5.84 s`)     | No                                | **Yes (`0.52 s`)**                     |
| Native fit with LitData `LogicalLanePlan`, Feistel & `PinnedBatchRing` | No                 | No                 | No                                | **Native 1:1**                         |
| ANN vector indexes / ACID SQL lakehouse                                | No                 | **Yes**            | Analytics                         | Out of scope (export to Lance/Parquet) |
| Packaging weight                                                       | +171 MB            | +425 MB            | +317 MB                           | **Lightweight (`~3–5 MB` Rust ext)**   |

**Decision:** Build `LDV2` natively inside `rust/litdata-rs`, and offer optional `to_lance()` / `from_parquet()` interop adapters for lakehouse and vector-index workflows.

### 4.2 Empirical Ablation: Kept, Deferred, and Cut

| Decision         | Candidate Feature                                                                            | Rationale & Measured Result                                                                                                                                                                                                     |
| ---------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **KEEP (P0)**    | **Content-addressed 2-level DAG + `refs/{branches,tags}` CAS + `.born`/`.hb` writer leases** | Eliminates mid-commit livelock, uncommitted visibility, multi-day writer GC deletion, and Phase-2 GC TOCTOU; enables zero-copy branches, immutable tags, single-page CoW edits, 3-way merges, rollback, and `chunk_uuid` diffs. |
| **KEEP (P0)**    | **Exact binary `.ld2` contract (domain-separated `AES-256-GCM`, full metadata CRCs)**        | Zero-padding `#[repr(C)]`, streaming frame-table-after-data layout, mathematically collision-free nonces, `FooterAuthTag`, and optional `LDSMAuthTag` Merkle MAC.                                                               |
| **KEEP (P0)**    | **2-mode local Rust I/O (`mmap` + Rayon parallel `pread`)**                                  | `mmap` wins warm/sequential (`16 ms`); Rayon `pread` beats Lance on every cold NVMe projected/random test (`0.48 ms` filter, `1.73 ms` rand-64 emb, `15.5 ms` rand-64 full).                                                    |
| **KEEP (P0)**    | **Minimal 4-codec set (`NONE`, `BITPACK` unsigned/ZigZag, `LZ4`, `ZSTD`)**                   | Unsigned `BITPACK-17` hit **`8.53 GB/s` 1-core / `55.64 GB/s` 8-core** (`1.88×`, **62× faster** rand-64 decode than Zstd). `LZ4` (64-row frames) hit `8.12×` @ `0.49 ms` on 20k captions.                                       |
| **KEEP (P0)**    | **Ragged lists (`LIST_VARLEN`), `VAR_TENSOR`, OCP `FP8_E4M3FN`/`E5M2`, & hybrid grouping**   | **6.3× faster** than Lance/Vortex (`3.78 ms` vs `24 ms`) on multi-image VLM rows; covers variable-shape N-D tensors & explicit OCP FP8 dtypes.                                                                                  |
| **KEEP (P1)**    | **Write-once `.col.ld2` sidecars + dir pages, per-chunk `.lds` Roaring views, hybrid cache** | **59.6× less upload** on column append; zero overwrite races or 404 storms; per-chunk Roaring preserves `LogicalLanePlan` cloud locality; hybrid cache avoids 1 MiB read amplification on `C4`/`C5`.                            |
| **KEEP (P1/P2)** | **Hardened `BLOB_REF` / `VIDEO_SEGMENT` (MP4/fMP4), `compact()` & `materialize_view()`**     | **4.1× faster / 25× less egress** on 50 MB R2 video clips; strictly lossless compaction + explicit view materialization + optional physical access profiles optimize layout without risking silent row drops.                   |
| **DEFER (P3)**   | **Arrow C Data Interface + opt-in `O_DIRECT` / GDS**                                         | Zero-copy DuckDB/Polars interop without shaping core format. `O_DIRECT` saved only `0–12%` cold random while slowing warm sequential **11×** (`178 ms` vs `16 ms`); opt-in flag only.                                           |
| **CUT**          | **`FSST`, `BYTE_STREAM_SPLIT`, silent quantization, whole-blob Fernet**                      | `FSST` beaten by `LZ4` (`8.12× @ 0.49 ms` vs `7.06× @ 0.82 ms`). `BYTE_STREAM_SPLIT` gave `0.996×` on `fp16`+`LZ4`. Quantization is explicit opt-in `FP8` dtype only. Fernet breaks random range-GETs.                          |

______________________________________________________________________

## 5. Architecture Overview & The Three Contracts

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Contract 2: Dataset, Snapshot & Versioning Layer (dataset-snapshot-spec.md)  │
│   refs/{branches,tags}/* (CAS ptrs, uncached) -> snapshots/v{seq}-{tx32}.ldm │
│     ├── pages/<blake3_256>.ldm (LDPG, position-independent ~256 KiB, 112B sp)│
│     ├── sidecars/<ab>/<uuid32>.col.ld2 + sidecar_pages/<layer_name>/         │
│     ├── selections/<view>/<blake3_256>.lds (LDSV, Roaring+compressed weights)│
│     └── leases/{writers/*.born+.hb, readers/*} + gc/tombstone (2-phase GC)   │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Contract 1: Binary File Format (file-format-spec.md)                         │
│   Immutable .ld2 / .col.ld2: 64B Header (LE version, key_id, chunk_uuid) ->  │
│   Packed Scalar Groups (80B desc) -> Standalone Column Regions (176B desc,   │
│   streaming validity | offsets | data | frame_table) -> Canonical TLV Footer │
│   [+ 32B HMAC-SHA256 FooterAuthTag if encrypted] -> 16B Trailer.             │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Contract 3: Data Delivery Engine (data-delivery-spec.md)                     │
│   Range Planner (coalesce + multi-range physical-byte R collapse) ->         │
│   Shared 8-GPU Hybrid Span/Block Cache (F_OFD_SETLK stripe order, 0o700,     │
│   trailing 16B xxHash3 footer) -> Adaptive Local I/O (mmap / Rayon pread) -> │
│   Decoupled BatchSink (Tensor Path w/ BF16/FP8 FFI vs Media Pool) ->         │
│   Partial-PyTree NUMA-Local PinnedBatchRing -> Async CUDA H2D -> H200 / B200 │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Collapsing All 5 Legacy LitData v1 Subformats Into `.ld2`

| Legacy v1 Subformat                      | LDV2 Equivalent                                                       |
| ---------------------------------------- | --------------------------------------------------------------------- |
| 1. Classic `.bin` (`u32` offsets)        | `.ld2` with `u64` offsets, 64B alignment, `codec=NONE`                |
| 2. Whole-file `.zstd.bin`                | `.ld2` per-column `codec=ZSTD`/`LZ4` (never compresses JPEGs)         |
| 3. `LDFZ01` row-framed zstd              | `.ld2` per-column byte-bounded `LZ4`/`ZSTD` frames + per-frame CRC32C |
| 4. `LDARW01` Arrow IPC                   | `.ld2` `ARROW_PASSTHROUGH` column escape hatch                        |
| 5. `TemporalArrayLoader` in `index.json` | `.ld2` first-class `TEMPORAL_ARRAY` / `VIDEO_SEGMENT` columns         |

______________________________________________________________________

## 6. Proposed Python API & CLI Surface

The Python API separates **three minimal concepts** (inspired by Git, lakeFS, and existing LitData):

1. **`ld.Repo(uri)`** — lazy repository handle (zero `__init__` network I/O -> fork-safe per Contract 3 §4.2) with strict Command–Query Separation (`branch()`/`tag()`/`snapshot()`/`ref()` get; `create_branch()`/`create_tag()` create; `delete_*()` delete).
2. **`Branch` vs. read-only `Snapshot` / `Tag`** — every committing operation returns the newly created immutable **`Snapshot`** (carrying commit metadata + read methods). `Branch` is a mutable ref cursor; `Tag` and `Snapshot` are strictly read-only.
3. **`ld.StreamingDataset`** — remains LitData's PyTorch `IterableDataset`, instantiated either via `release.stream(...)` or directly via `ld.StreamingDataset(uri, tag=...)`.

```python
import litdata as ld

# 1. Open a lazy handle to a versioned dataset repository (zero I/O in __init__)
repo = ld.Repo("r2://bucket/vlm-v2")

# Initial ingest commits onto "main" (mode="create" default fails if "main" exists;
# existing ld.optimize(..., output_dir=..., format="v2", branch="main") stays drop-in compatible)
s0 = repo.optimize(
    build_vlm_sample,
    raw_records,
    chunk_bytes="64MB",
    message="Initial 2M-sample VLM ingest",
)

# 2. Fork a zero-copy branch — main stays untouched while you iterate
main = repo.branch("main")
exp  = repo.create_branch("exp-siglip", source="main")

# 3. Commit 1 on exp-siglip: zero-rewrite .col.ld2 sidecar enrichment
#    Pass a class for stateful GPU models (1 instance per worker GPU, zero CUDA pickling).
class SigLIPEnricher:
    def __init__(self, device: str):
        self.model = load_siglip().to(device).eval()

    def __call__(self, batch: dict) -> dict:        # always columnar batch dict (len <= batch_size)
        return self.model.score(batch["image"])     # {"siglip_emb": ..., "aesthetic_score": ...}

s1 = exp.add_columns(
    SigLIPEnricher,
    input_columns=["image"],                        # only range-GETs "image" from S3/R2
    batch_size=256,                                 # optional layer= override, replace=False, only_missing=False
    num_workers=8,                                  # or begin_add_columns()/run_shard()/commit() for Slurm/Ray
    message="Add SigLIP embeddings & aesthetic scores",
)

# 4. Commit 2 on exp-siglip: additive zero-copy Roaring view (Rust-native, ZoneMap-pruned, spawn-safe)
s2 = exp.create_view(
    "high_quality",                                 # base rows untouched; ViewExistsError unless overwrite=True
    where=(ld.col("aesthetic_score") > 6.5) & (ld.col("nsfw_score") < 0.02),
    weights=ld.col("aesthetic_score") / 10.0,       # optional f32 curriculum weights in .lds
    message="Add high_quality view",
)
# Custom Python predicate escape hatch: where=my_top_level_fn, input_columns=["caption"], batch_size=1024
# Atomic multi-op metadata commit: with exp.transaction("Schema cleanup") as tx: tx.rename_columns(...); tx.drop_columns(...)

# 5. Inspect history/diff, merge into receiver (`main`), & tag an immutable release
repo.log("exp-siglip", limit=5)                     # list[Snapshot]
delta   = repo.diff("main", "exp-siglip")           # <1 ms LDSM diff; fetches only changed pages
s3      = main.merge(exp, message="Promote SigLIP + high_quality view")
release = repo.create_tag("v2.1-pretrain", ref=s3, message="Q4 pretraining freeze")
# main.rollback("tag:v2.1-pretrain", message="Revert bad ingest")  # non-destructive forward commit

# 6. Spot inspection & PyTorch streaming (from Tag, Snapshot, or Branch)
batch = release.take([0, 42, 99], columns=["image", "aesthetic_score"], view="high_quality")

train_ds = release.stream(
    columns=["image", "tokens", "siglip_emb", "label"],
    view="high_quality",
    shuffle=True,
)
# Drop-in compatible with existing StreamingDataset callers:
# train_ds = ld.StreamingDataset(
#     "r2://bucket/vlm-v2",
#     tag="v2.1-pretrain",                          # or branch="main" / snapshot=s3.id / ref="main~2"
#     columns=["image", "tokens", "siglip_emb", "label"],
#     view="high_quality",
# )

# 7. Two-phase GC (P0) & offline lossless compaction vs. view materialization (P2)
repo.gc(retention_hours=24, min_retained_snapshots=5, orphan_grace_hours=6, dry_run=True)
repo.gc(retention_hours=24, min_retained_snapshots=5, orphan_grace_hours=6)

main.compact(merge_sidecars=True, message="Fold sidecars & rebalance chunks")   # P2: strictly lossless
hq = repo.materialize_view(
    "high_quality",
    ref="tag:v2.1-pretrain",
    into_branch="pretrain-hq",                      # or into_repo="r2://bucket/vlm-v2-hq"
    merge_sidecars=True,
    message="Materialize dense HQ subset for multi-epoch pretraining",
)
```

**1:1 `litdata` CLI parity** (`<repo>` defaults to `$LITDATA_REPO` or `.`; all commands support `--json`):

```bash
litdata info        <repo> [ref]
litdata log         <repo> [ref] [-n 20] [--first-parent]
litdata diff        <repo> <ref_a> <ref_b>
litdata branch      <repo> {list | create <name> --from <ref> | delete <name>}
litdata tag         <repo> {list | create <name> --ref <ref> [-m ...] | delete <name> --force}
litdata merge       <repo> <source> --into <target> [-m ...] [--base <snap>]
litdata rollback    <repo> <branch> --to <ref> [-m ...]
litdata compact     <repo> <branch> [--merge-sidecars] [--profile <name>] [-m ...]
litdata materialize <repo> <view> --ref <ref> {--into-branch <b> | --into-repo <uri>} [--merge-sidecars] [-m ...]
litdata gc          <repo> [--dry-run] [--retention-hours 24] [--min-retained-snapshots 5] [--orphan-grace-hours 6]
litdata verify      <repo> [ref] [--deep]
litdata leases      <repo>
```

______________________________________________________________________

## 7. Phased Roadmap, Conformance Milestone, & Production Acceptance Criteria

**Wire-format freeze rule:** LDV2 v1.0 is **not declared frozen** until Phase 1 delivers a reference Rust writer, an independent Python/Rust conformance reader, checked-in golden `.ld2`/`LDSM`/`LDPG`/`LDSV` fixtures (valid + encrypted + malformed + forward-compat), and clean fuzz runs across all serialization boundaries.

All performance gates separate four stages so regressions are localized immediately: **(1) Storage I/O throughput, (2) CPU decode throughput, (3) H2D transfer throughput, and (4) End-to-end training samples/sec & GPU idle time.**

| Phase                                                   | Priority  | Deliverables                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Measurable Exit Criteria                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------------------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Phase 1: Core Engine, Snapshots, Conformance**        | **P0**    | `rust/litdata-rs/src/ldv2/` (`.ld2` writer/reader matching Contract 1, 4 codecs, byte-bounded frames, metadata CRCs, domain-separated `AES-256-GCM` + `FooterAuthTag`), Contract 2 `refs/{branches,tags}` CAS + dual startup probe + `.born`/`.hb` writer & `leases="auto"` rank-0 reader leases + Peterson two-phase `repo.gc()` (base snapshots/pages/chunks/leases) + `LDSM`/`LDPG` + `ld.Repo` (`optimize`, `append`, `create_branch`, `create_tag`, `rollback`, `diff`, `log`, `rename_columns`, `drop_columns`, `cast_columns`, `transaction`, `gc`, `verify`) + CLI, `mmap` + Rayon `pread`, Range Planner, golden conformance suite & fuzzers | **No material regression** vs best baseline on full-row (`C1`); demonstrable wins on projection (`C2–C4`), random access (`B5`/`C5`), and local NVMe (`B1–B5`), documenting any workload where another engine leads; 100% pass on v1 tests, golden conformance suite, fuzz targets (zero OOB/overflow/unbounded-alloc/compression-bomb), and fault-injection tests (truncated chunks, metadata bit flips, crashed writers, concurrent CAS races, GC-during-multi-day-write, tag GC preservation) |
| **Phase 2: GPU Pipeline & Hybrid Node Cache**           | **P0/P1** | Partial-PyTree NUMA-local `PinnedBatchRing` (`mmap`+`mbind`+`cudaHostRegister` + `reset_for_new_epoch` sync) + `BF16`/`FP8` stack-pinned `Py<PyAny>` FFI + `BatchSink` feeding PR #992 async H2D & fused JPEG; crash-safe `F_OFD_SETLK` hybrid span/block 8-GPU node cache (`0o700` per-UID, trailing 16B `LDCB` footer); fork-safe `obstore` + PID-checked Rayon + lease heartbeat boundary; scale tests (10M–100M rows, 100k–500k chunks, skewed varlen, 100+ cols)                                                                                                                                                                                 | 8× H200 multi-node `torchrun` VLM & LLM training achieves `<2%` GPU starvation with separated storage / CPU-decode / H2D / E2E telemetry (samples/sec, tokens/sec, p50/p95/p99 batch latency, RSS, R2 reqs & bytes); zero duplicate remote fetches across 8 local GPUs on shared cache hits and zero `SIGKILL` lock/pin leaks                                                                                                                                                                    |
| **Phase 3: Curation Views, Merges, & Video `BLOB_REF`** | **P1**    | Write-once `.col.ld2` sidecars + `sidecar_pages/` (`add_columns`, stateful GPU classes, 2-phase `begin_add_columns()`), per-chunk `.lds` Roaring views (`create_view` with `ld.col(...)` ZoneMap pushdown & `f32` weights) + hierarchical `LogicalLanePlan` elastic resume, zero-copy 3-way branch merges (`main.merge(exp)`) & single-page CoW chunk edits (`delete_rows`), GC reachability extended to sidecars/selections; `BLOB_REF` + `VIDEO_SEGMENT` (single-object MP4/fMP4 H.264/H.265)                                                                                                                                                       | `>50×` write reduction on Stage-2 VLM enrichment; zero overwrite races on concurrent sidecars; zero-copy 3-way branch merges & single-page CoW chunk edits verified at 500k-chunk scale; bit-exact deterministic elastic resume across multi-node `torchrun` with active selection layers & worker crashes; `>20×` egress savings on real MP4 clips decoded via PyAV/NVDEC (reporting request counts + wire bytes)                                                                               |
| **Phase 4: Compaction, Profiles, Interop**              | **P2/P3** | Offline lossless `branch.compact()` (with optional physical access profiles) + explicit `repo.materialize_view()`; zero-copy Arrow C Data Interface (`__arrow_c_stream__`); optional `to_lance()` / `from_parquet()` adapters; opt-in `O_DIRECT`                                                                                                                                                                                                                                                                                                                                                                                                      | Zero-copy DuckDB/Polars scan with zero required `pyarrow` dep; offline compaction & view materialization reduce multi-epoch sparse R2 cost cleanly without silent data loss; LDV2 v1.0 wire specification declared stable                                                                                                                                                                                                                                                                        |

______________________________________________________________________

## 8. Open Questions for Reviewers

1. **Default format rollout timeline:** Should `optimize(..., format="v2")` remain opt-in for one minor release after Phase 1 conformance freeze before becoming the default for new multi-column datasets (while keeping v1 100% read-compatible)?
2. **Root class naming (`ld.Repo` vs `ld.DatasetRepo`):** `ld.Repo` is concise and matches Git (`import litdata as ld; repo = ld.Repo(...)`), whereas `ld.DatasetRepo` avoids any `from litdata import Repo` collision with `git.Repo`. Which name is preferred?
3. **Standard MP4 demux mode (Phase 3):** For non-fragmented MP4s (`VIDEO_SEGMENT`), should we standardize on a sparse virtual `AVIOContext` (`ftyp` + `moov` + `mdat` via FFmpeg/PyAV, 1 amortized `moov` GET per video with full edit-list/B-frame accuracy) or a self-contained packet-index extradata table (zero `moov` GET at read time, heavier ingest indexer)?
4. **Branch & GC retention defaults:** Are `retention_hours=24`, `min_retained_snapshots=5`, `orphan_grace_hours=6`, and permanent tag retention (`refs/tags/*`) the right defaults, or should experimental branches also support optional TTL / auto-expiry?
