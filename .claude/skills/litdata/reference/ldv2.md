# LitData v2 storage engine (default format)

LitData v2 (`format="v2"`, Python module `litdata.ldv2`) is the **default storage format** for `litdata.optimize()`. Legacy `.bin` + `index.json` remains supported via `format="v1"`, and `StreamingDataset` auto-detects both v1 and v2 transparently.

## 1. Quick start

```python
import litdata as ld
from litdata.ldv2 import CODEC_ADAPTIVE

# 1. optimize() writes LitData v2 (.ld2 chunks + BLAKE3-256 versioned manifests) by default
ld.optimize(fn=my_fn, inputs=inputs, output_dir="s3://my-bucket/ds", chunk_bytes="64MB")

# 2. StreamingDataset auto-detects v2 (and supports column projection!)
ds = ld.StreamingDataset("s3://my-bucket/ds", columns=["id", "score"], shuffle=True)
dl = ld.StreamingDataLoader(ds, batch_size=256, num_workers=4, backend="auto")

# 3. Git-like dataset versioning & zero-rewrite sidecars (DatasetRepo & col are lazy top-level exports)
repo = ld.DatasetRepo("s3://my-bucket/ds")
exp = repo.create_branch("exp-features")
exp.add_columns(
    score_chunk,              # writes .col.ld2 sidecars without rewriting base .ld2 chunks
    input_columns=["id"],
    max_workers=16,
)
exp.create_view("high_quality", where=ld.col("score") > 0.8)  # Roaring view + ZoneMap pruning

# Native Rust MVCC data curation (zero base-chunk rewrite by default via sparse/dense overlays + Deletion Vectors)
exp.update({"label": 0}, where=ld.col("score") < 0.2)         # predicate, index map, key col, or callable (strategy="auto"|"overlay"|"rewrite")
exp.delete(where=ld.col("id").isin(bad_ids) | ld.col("score").is_null())  # Roaring Deletion Vectors by default (strategy="auto"|"dv"|"rewrite")
exp.upsert(corrected_and_new_rows, on="id")                   # atomic update + append in one commit
with exp.transaction(message="curate") as tx:                 # batch multiple CRUD ops into ONE atomic MVCC snapshot
    tx.update({"label": 0}, where=ld.col("score") < 0.2)
    tx.delete(where=ld.col("id").isin(bad_ids))
    tx.upsert(corrected_and_new_rows, on="id")
exp.compact(target_chunk_bytes=64 * 1024 * 1024, fold_sidecars=True)  # parallel Rust compaction (folds overlays, strips DVs)

repo.branch("main").merge("exp-features")
repo.create_tag("v1.0", ref="main")
```

To force the legacy v1 format: `ld.optimize(..., format="v1")`.

### CLI (`litdata repo`)

Lightweight CLI (uses lazy `litdata` imports so `torch`/CUDA are never loaded):

```bash
litdata repo info s3://my-bucket/ds --ref main
litdata repo log s3://my-bucket/ds --limit 20
litdata repo diff s3://my-bucket/ds main exp-features
litdata repo branches s3://my-bucket/ds
litdata repo tags s3://my-bucket/ds
litdata repo branch s3://my-bucket/ds exp-features --from main
litdata repo tag s3://my-bucket/ds v1.0 --ref main --message "release"
litdata repo rollback s3://my-bucket/ds v1.0 --branch main
litdata repo compact s3://my-bucket/ds --branch main --fold-sidecars
litdata repo verify s3://my-bucket/ds --ref main --deep
litdata repo gc s3://my-bucket/ds --dry-run
litdata repo inspect s3://my-bucket/ds --ref main --view high_quality --limit 5
```

## 2. Wire format & capabilities

| Capability                                 | Details                                                                                                                                                                                                                                                           |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Wire versioning & forward-compat**       | `min_reader_ver = 0x0100` (`(major<<8)\|minor`) on `FileHeader`, `LdsmHeader`, `DirPageHeader`, `LdsvHeader`; split `incompat`/`compat` flag masks (`0x00FF` / `0xFF00`) and strict `0x00` padding validation                                                     |
| **Content addressing**                     | Full **BLAKE3-256** (64-hex-char digests) for `LDPG` directory pages and `LDSV` Roaring selection pages, plus trailing `page_crc32c`                                                                                                                              |
| **AI & sub-byte dtypes**                   | Native `bf16`, `fp8_e4m3fn`, `fp8_e5m2`, `fp8_e4m3fnuz`, `fp8_e5m2fnuz`, `fp8_e8m0`, packed sub-byte `fp4_e2m1`, `int4`, `uint4`, `complex64`, `complex128`, plus IEEE-754 + FP8 + bool ZoneMaps                                                                  |
| **Codecs**                                 | `CODEC_NONE` (0), `CODEC_BITPACK` (1, SWAR SIMD + Frame-of-Reference / constant / 63-bit), `CODEC_LZ4` (2), `CODEC_ZSTD` (3), and `CODEC_ADAPTIVE` (255 — samples data to pick the smallest fast codec automatically)                                             |
| **Zero-Footer 1-RTT / 2-RTT remote reads** | `LDPG` embeds 112 B `DirSpanEntry` column/group byte spans (auto-omitted via `DIR_PAGE_FLAG_OMIT_SPANS` for wide >64-span schemas), enabling 1-RTT unframed / 2-RTT framed remote column projection without fetching the chunk footer first                       |
| **Per-stripe CRC32C sparse reads**         | Configurable `stripe_shift` (`0` = inline CRC32C, `16..=22` = `64 KiB..4 MiB`, default `18` = `256 KiB` matching `NodeCache` blocks) verifies only the stripes touched by sparse `take()` (up to **1,750× faster** than full-chunk verification on 64 MiB chunks) |
| **Selection views (`LDSV`)**               | Per-chunk Roaring bitmaps with 4 weight codecs (`F32`, `F16`, `UNIFORM_F32`, `ZSTD_F32`), cumulative prefix-sum bounds validation, and ZoneMap chunk skipping                                                                                                     |
| **Authenticated encryption**               | `ring::aead::AES_256_GCM` + domain-separated `HKDF-SHA256` + verify-before-parse `FooterAuthTag` / `LDSMAuthTag`, `require_encryption=True`, and `zeroize` key scrubbing                                                                                          |
| **PyTree & schema identity**               | UUID-bound `pytree_spec_json` survives column renames and sidecar merges without rewriting base chunks                                                                                                                                                            |

## 3. Architecture & module map

| Layer                           | Location                                               | Responsibility                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------- | ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Rust engine (`_litdata_rs`)** | `rust/litdata-rs/src/ldv2/`                            | `.ld2`/`.col.ld2` writer & zero-copy `MADV_RANDOM` mmap / sparse reader (`take_bytes_ptrs_and_i32_into`, `raw_mmap_memoryview`, `fast_py=True`, per-stripe CRC32C), `BITPACK`/`LZ4`/`ZSTD`/`ADAPTIVE` codecs, IEEE-754/FP8/bool ZoneMaps, AES-256-GCM + HKDF-SHA256, `LDSM`/`LDPG`/`LDSV` manifests, HTTP Range planner, fork-safe Arrow `object_store` (`s3://`, `r2://`, `gs://`, `az://`, `https://`, `memory://`, local POSIX/Windows), `NodeCache`, unconditional `check_not_fuse` |
| **Python control plane**        | `src/litdata/ldv2/`                                    | `DatasetRepo` (`repo.py`), `Branch` (`branch.py`), native Rust MVCC CRUD engine (`crud.py`, `_crud_rust.py`: sparse/dense column overlays, Roaring Deletion Vectors, `branch.transaction()`, parallel `compact`), `Snapshot` (`snapshot.py`), 3-way DAG merge (`merge.py`), two-phase GC (`gc.py`), weakref-safe heartbeat leases (`leases.py`), schema/filter expressions (`types.py`), PyTree codec (`pytree_codec.py`), fast worker streaming & direct pinned-ring/C++ JPEG pointer decode (`stream.py`), `litdata repo` CLI (`cli.py`), lazy Rust proxy (`_helpers.py`) |
| **Streaming backends**          | `src/litdata/streaming/v2_backend.py`, `v1_backend.py` | Clean backend split inside `StreamingDataset`; `release_open_handles()` for Windows-safe handle cleanup                                                                                                                                                                                                                                                                                                                                                                                 |
| **URI & FUSE guard**            | `src/litdata/utilities/uri.py`                         | Shared `_resolve_dir` routing `/teamspace/...` connections directly to `r2://`/`s3://`/`gs://` with automatic STS refresh before `expiresAt`                                                                                                                                                                                                                                                                                                                                            |
| **Type stubs**                  | `src/litdata/_litdata_rs.pyi`                          | PEP 561 typed stubs for `_litdata_rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

## 4. Performance fast paths & tuning knobs

- **Cgroup- & topology-aware resource auto-tuning (zero flags):** `ResourceBudget::detect()` (`rust/litdata-rs/src/ldv2/resources.rs`) and `detect_hardware_profile()` (`src/litdata/utilities/resources.py`) inspect Linux cgroup v1/v2 CPU & RAM limits, `/proc/meminfo`, `LOCAL_WORLD_SIZE`, and `LITDATA_DATALOADER_WORKERS` (auto-exported by `StreamingDataLoader` inside process workers) so every machine — from an 8-core container or `1×H200` (24 vCPU) to an `8×H200` (192 vCPU) multi-rank DDP node — hits peak throughput without TCP incast, RAM bloat, or OS thread explosion.
- **AnyBlob cloud I/O & progressive slow-start prefetch:** Large remote reads (`> 16 MiB`, `LITDATA_CLOUD_SPLIT_THRESHOLD_BYTES`) automatically split into parallel `8 MiB` HTTP/2 Range GETs (`LITDATA_CLOUD_SPLIT_PART_BYTES`) bounded by an auto-tuned, fork-safe process-wide concurrency semaphore (`LITDATA_V2_REMOTE_CONCURRENCY`, node budget `24` for ≤8c / `36` for ≤128c / `64` for >128c, divided cleanly across `ranks × workers` and RAM budget) with response-header-only TTFB hedging on small sparse reads (`<= 1 MiB`, `LITDATA_CLOUD_HEDGE_MS`, default `1500` ms). `Snapshot.iter_batches()` auto-sizes its sliding-window prefetch (`LITDATA_V2_ITER_PREFETCH`, `12–16` remote on `1×–4×H200`, `32` on >128c; `4` local on ≤64c, `8` on >64c) with progressive slow-start (`1 -> 4 -> 16 -> N`) for sub-second TTFB and peak NIC saturation.
- **1-RTT stripe-granular remote `take()`:** `read_chunk_rows_remote` computes exact `(stripe_index, byte_range)` spans for requested row indices and fetches ONLY the touched stripes + stripe CRC table in 1 RTT (`100×–1,750×` less remote egress than full-column download).
- **Zero-copy Arrow string/bytes export:** `Snapshot.to_arrow()` exports variable-length UTF-8 and binary columns directly from Rust offset/data buffers into `pyarrow.large_string` / `large_binary` arrays without per-row Python object boxing.
- **Automatic boto3 `storage_options` normalization:** `DatasetRepo` translates boto3/fsspec aliases (`endpoint_url` → `endpoint`, `region_name` → `region`, `client_kwargs` unwrapping, `virtual_hosted_style_request="false"` for non-AWS endpoints like Cloudflare R2 / MinIO) automatically.
- **Zero-copy mmap JPEG → C++17 `FusedJPEGDecoder`:** On v2 vision datasets with `FusedJPEGDecoder` + `pinned_ring_size`, `ChunkReaderV2.take_bytes_ptrs_and_i32_into` extracts raw mmap byte pointers and integer labels in a single GIL-free Rust call and hands them straight to `FusedJPEGDecoder.decode_batch_ptrs_into` (C++17 multi-threaded `libjpeg-turbo` decode pool controlled by `LITDATA_FUSED_JPEG_THREADS`), bypassing the Python GIL and per-sample `bytes` copies.
- **Direct zero-copy token & tensor slicing:** `ChunkReaderV2.raw_mmap_memoryview` + `read_columns(..., fast_py=True)` decode contiguous token/tensor batches directly from mmap without intermediate Python object boxing.
- **Explicit pool overrides (optional):** All pools auto-tune by default; override if needed via `LITDATA_LDV2_READER_POOL_SIZE`, `LITDATA_LDV2_WRITE_WORKERS`, `LITDATA_LDV2_IO_THREADS`, `LITDATA_LDV2_RAYON_THREADS`, `LITDATA_V2_REMOTE_CONCURRENCY`, and `LITDATA_V2_ITER_PREFETCH` (see [env-vars.md](env-vars.md)).

## 5. Feature parity with `format="v1"`

Every `optimize()` and `StreamingDataset` workflow works natively on `format="v2"`:

- **Arbitrary Python PyTrees:** nested dicts/lists/tuples, PIL images, `torch.Tensor`, NumPy arrays, typed media (`Image`, `Jpeg`, `JpegArray`, `Audio`, `Video`, `Graph`, `Text`, `File`, …) preserved via UUID-bound `pytree_spec_json`.
- **Dynamic `TokensLoader(block_size)`:** slices v2 token chunks at any requested `block_size` (and hits the zero-copy `"tokens"` fast path when aligned).
- **Multi-node & checkpoint resume:** `use_checkpoint=True` and multi-node `optimize()` use remote staging manifests (`LITDATA_V2_RUN_ID`); cross-worker schema reconciliation aligns heterogeneous worker schemas cleanly.
- **Keyed lookup & updates:** `optimize(..., key_fn=...)` writes `keys/shard-*.parquet`; `ds["key"]`, `ds.get_by_key(id)`, and local `dataset_update()` work on v2 datasets (requires `polars>1.0`).
- **Compression & encryption:** `compression="zstd"` / `"zstd:N"` and `encryption=` round-trip cleanly; v2 also supports native hardware-accelerated `AES-256-GCM` + `HKDF-SHA256` with `require_encryption=True`.
- **Dataset utilities:** `merge_datasets()` and `complete_dataset()` handle v2 repositories natively.

## 6. Safety & operational invariants

- **Unconditional FUSE write guard (`check_not_fuse`):** Wired across `LocalPosixStore`, `NodeCache::open`, `ldv2_write_chunk_file`, and `ldv2_ingest_image_files`. Blocks Linux `FUSE_SUPER_MAGIC` (`0x65735546`) / `FUSE_CTL` / `AUTOFS` and macOS `*fuse*` / `autofs` unconditionally — **never** bypassable by `allow_unsafe_local_fs=True` or `single_writer=True`. Pass Studio `/teamspace/...` paths through LitData so `_resolve_dir` routes straight to cloud object storage.
- **Remote HTTP Range column projection:** `read_chunk_columns_remote` uses embedded `DirSpanEntry` spans for 1-RTT/2-RTT zero-Footer reads (falling back to cached header+footer when `OMIT_SPANS` is set), plans coalesced ranges (`plan_ranges`), collapses to 1 GET at ≥70% coverage, and fetches only requested column byte spans via parallel HTTP/2 `Range:` requests otherwise.
- **`LITDATA_USE_RUST=0` compatibility:** `import litdata.ldv2` defers `require_ldv2_rs()` until a v2 operation is called, so pure-Python installs and `LITDATA_USE_RUST=0` v1 workflows never fail on import.

## 7. Verified 8×H200 benchmark reference (NVMe + S3, zero FUSE)

| Benchmark                                                                               |                                                      v2 Result | Comparison                                                                       |
| --------------------------------------------------------------------------------------- | -------------------------------------------------------------: | -------------------------------------------------------------------------------- |
| `text_4096` (8 GiB NVMe, `bs=64`, Py3.14t `GIL=0`, `thread`, DOP=4 / 16)                | **1,445k / 1,494k samp/s** (`5.92 / 6.12 BTok/s`, `23.3 GB/s`) | **2.84×** (DOP=4) / **1.12×** (DOP=16) vs v1                                     |
| `text_4096` (8 GiB NVMe, `bs=64`, Py3.13 GIL, `thread`, DOP=4 / 16)                     |              **648.7k / 540.1k samp/s** (`2.66 / 2.21 BTok/s`) | **8.90× / 7.98×** vs v1                                                          |
| `vlm_mammoth` (7 GiB NVMe, `bs=16`, Py3.14t `GIL=0`, `thread`, DOP=1 / 16)              |            **518.8k / 399.4k samp/s** (**107.3 / 82.6 GiB/s**) | **21.0× / 1.76×** vs v1 (**2.0× less RSS** at DOP=64)                            |
| `vlm_mammoth` (7 GiB NVMe, `bs=16`, Py3.13 GIL, `thread`, DOP=1 / 4)                    |               **253.9k / 262.5k samp/s** (`52.5 / 54.3 GiB/s`) | **13.9× / 13.1×** vs v1                                                          |
| ImageNet-1.2M (146.9 GB → H200 `cuda:0`, `bs=256`, `64w`, Py3.14t `r=128`)              |                              **36,895 img/s** (`34.5 s`/epoch) | **1.77×** vs v1 peak (`20,848 img/s`)                                            |
| ImageNet-1.2M (146.9 GB → H200 `cuda:0`, `bs=256`, `64w`, Py3.13 GIL `r=32`)            |                      **33,396 img/s** (`38.1 s`/epoch, `fp32`) | **4.39×** vs v1 (`7,601 img/s`)                                                  |
| ImageNet-1.2M v2 ingest (`train` 1.28M / `val` 50k / `val` AES-256-GCM)                 |          **03:35 min** (`5,956 img/s`) · `11.76 s` / `12.19 s` | **2.0× faster** than v1 `optimize()` (`07:03`); +3.7% crypto overhead            |
| Sequential write (`bench_ldv2_e2e.py`, 100k×17 cols, `NONE` / `BP+LZ4` / `AES-256-GCM`) |                                **1,622 / 1,357 / 2,010 MiB/s** | **23.5× / 19.7× / 29.2×** vs Parquet (`68.9 MiB/s`)                              |
| Full scan (`NONE` / `AES-256-GCM` / `BP+LZ4`)                                           |                                **1,815 / 1,497 / 1,470 MiB/s** | **3.39× / 2.79×** vs unencrypted Parquet (`535.7 MiB/s`)                         |
| 1/17 column projection (mmap) / `.col.ld2` sidecar join                                 |                     **33.23M** (`3.01 ms`) / **20.87M rows/s** | **Beats Parquet** (`29.36M`), **626.5×** vs v1; **80.3×** less sidecar write I/O |
| Per-stripe CRC32C sparse `take()` (64 MiB chunk, 256 stripes, cold reader)              |    `k=1` **0.023 ms** · `k=16` **0.374 ms** · `1%` **7.27 ms** | **1,750× / 103× / 5.3×** vs 40.4 ms full read                                    |
| Linux `MADV_RANDOM` cold OS I/O (265.2 MiB, 2 cols projected)                           |      **0.75 MiB** OS `read_bytes` (`12.25 ms`, `1.34M rows/s`) | **353.6×** OS disk I/O reduction                                                 |
| Direct Remote S3 projected 3 cols (278.2 MB dataset)                                    |      **0.993 MB** cold S3 fetch → **0.049 s** warm `NodeCache` | **280.4×** less S3 egress; **16.3×** warm speedup                                |
