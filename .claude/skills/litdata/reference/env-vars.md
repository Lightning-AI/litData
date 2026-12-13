# Environment variables

All LitData and related environment knobs. Platform-injected Studio variables (not meant to be set manually) are marked **(Studio)**.

## Streaming, cache & decoding

| Env                                                       | Default                                                                                       | Effect                                                                                                                                                                                                                  |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LITDATA_CACHE_DIR`                                       | `~/.lightning/chunks` (Studio: often `/cache/chunks`)                                         | Global default root for cached chunks and HF indexes                                                                                                                                                                    |
| `LITDATA_HF_CACHE_DIR`                                    | `{cache_dir}/hf-index`                                                                        | Override directory for cached Hugging Face parquet `index.json` files                                                                                                                                                   |
| `MAX_CACHE_SIZE`                                          | ctor `max_cache_size` (default: 75% of free disk, leave ≥50GB)                                | Eviction cap: `"50GB"` / `"100G"` or free-disk fraction (`0.90`)                                                                                                                                                        |
| `LITDATA_POSIX_FAST`                                      | auto (on for local paths)                                                                     | In-place mmap reads. On for local/POSIX paths (Vast, NFS, NVMe, Studio filestore); off for `s3://` / `gs://` / `r2://`. `0` disables, `1` forces                                                                        |
| `LITDATA_POSIX_SHUFFLE_WINDOW`                            | `16`                                                                                          | `WindowShuffle` window on parallel FS (Vast/NFS/Lustre/GPFS or `LITDATA_POSIX_FAST=1`) for chunks and in-chunk items. `1` = sequential                                                                                  |
| `LITDATA_POSIX_PAGE_BYTES`                                | `262144` (256 KiB)                                                                            | POSIX-fast: copy this many payload bytes per `mmap` slice, then split items from that buffer (`0` = one slice per item)                                                                                                 |
| `LITDATA_POSIX_MAX_WORKERS`                               | auto from `MemAvailable`                                                                      | Cap DataLoader workers for POSIX-fast (`0` disables cap; `N` forces it)                                                                                                                                                 |
| `LITDATA_POSIX_WILLNEED`                                  | auto                                                                                          | `0` skips `POSIX_FADV_WILLNEED` / `MADV_WILLNEED` (auto-skipped when prefetch would exceed ~half `MemAvailable`)                                                                                                        |
| `LITDATA_POSIX_RAM_FRACTION`                              | `0.5`                                                                                         | Fraction of `MemAvailable` used for WILLNEED / worker-cap budgets                                                                                                                                                       |
| `LITDATA_POSIX_WORKER_RSS`                                | `268435456` (256 MiB)                                                                         | Per-worker RSS assumed when auto-capping `num_workers`                                                                                                                                                                  |
| `LITDATA_BATCH_DECODE`                                    | `"auto"`                                                                                      | Override `PyTreeLoader` batched decode when dataset `batch_decode="auto"` (`0`, `N`, `"all"`)                                                                                                                           |
| `LITDATA_BATCH_ROWS`                                      | auto                                                                                          | Row batch size for batched item decoding when `batch_decode="auto"`                                                                                                                                                     |
| `LITDATA_ITEM_SHUFFLE_WINDOW`                             | `256` (when `item_shuffle_window="auto"`)                                                     | In-chunk shuffle block size pairing with `batch_decode` (`0` / `"full"` = full permutation)                                                                                                                             |
| `LITDATA_ASYNC_CHUNK_PREFETCH`                            | unset → **on if remote**, off if local-only                                                   | `1` force on · `0` force off. Overlaps chunk GETs via `asyncio.gather` inside `PrepareChunksThread`                                                                                                                     |
| `LITDATA_ASYNC_MIN_PRE_DOWNLOAD`                          | `4`                                                                                           | Minimum `max_pre_download` floor when async prefetch is on (`0` disables floor)                                                                                                                                         |
| `LITDATA_ASYNC_DOWNLOAD_CONCURRENCY`                      | `8`                                                                                           | Cap concurrent overlapping remote chunk GETs inside `PrepareChunksThread`                                                                                                                                               |
| `LITDATA_OBSTORE_STREAM_MIN_CHUNK_MIB`                    | `8`                                                                                           | obstore S3 streaming chunk size (MiB)                                                                                                                                                                                   |
| `LITDATA_OBSTORE_RANGE_PARTS`                             | auto                                                                                          | Multipart byte-range parallelism for obstore range reads                                                                                                                                                                |
| `LITDATA_IOX2_LOG_LEVEL`                                  | `"error"`                                                                                     | Log level for optional `iceoryx2` zero-copy IPC backend (`trace`/`debug`/`info`/`warn`/`error`/`fatal`)                                                                                                                 |
| `LITDATA_USE_RUST`                                        | `"auto"`                                                                                      | Control bundled `litdata._litdata_rs` Rust engine (`auto` = use when available, `1`/`true` = require, `0`/`false` = force pure Python v1)                                                                               |
| `LITDATA_CHUNK_STAT_TTL_MS`                               | `250`                                                                                         | Legacy v1 Rust `ChunkCache` stat-check TTL in milliseconds (avoids per-batch `stat()` storms on mmap chunks)                                                                                                            |
| `LITDATA_LDV2_READER_POOL_SIZE`                           | auto (adapts to workers)                                                                      | Cap per-worker v2 `ChunkReaderV2` mmap LRU pool entries                                                                                                                                                                 |
| `LITDATA_LDV2_WRITE_WORKERS`                              | auto (CPU count)                                                                              | Parallel writer thread count for v2 `append()`, `optimize()`, and `add_columns()`                                                                                                                                       |
| `LITDATA_LDV2_IO_THREADS`                                 | auto (`1..=4` in forked workers, `(cpus/rank)/2` clamp `2..=16` single-proc)                  | Tokio worker threads for v2 cloud `object_store` async I/O runtime (auto-tuned via `ResourceBudget::detect()` from cgroup CPU, `LOCAL_WORLD_SIZE`, and `LITDATA_DATALOADER_WORKERS`)                                    |
| `LITDATA_LDV2_RAYON_THREADS`                              | auto (`1..=4` in forked workers, `cpus/rank` clamp `1..=32` single-proc)                      | Rayon thread-pool size for v2 parallel chunk decode / compression (prevents OS thread oversubscription across DDP ranks × forked DataLoader workers)                                                                    |
| `LITDATA_DATALOADER_WORKERS`                              | auto-exported by `StreamingDataLoader` in process workers (`1` default)                       | Number of sibling DataLoader worker processes per rank; lets Rust Tokio/Rayon pools and AnyBlob concurrency divide the per-rank hardware budget cleanly without oversubscription                                        |
| `LITDATA_V2_ITER_PREFETCH`                                | auto (`12–16` remote on 1–4×GPU / `32` on >128c; `4` local on ≤64c / `8` on >64c)             | Sliding-window chunk prefetch concurrency for `Snapshot.iter_batches()` (computed by `default_snapshot_prefetch()` from cgroup CPU & RAM; uses progressive slow-start `1 -> 4 -> 16 -> N` on cloud stores)              |
| `LITDATA_V2_REMOTE_CONCURRENCY`                           | auto (node budget `24` ≤8c / `36` ≤128c / `64` >128c, divided by `ranks × workers` & RAM cap) | Process-wide fork-safe Tokio semaphore capping concurrent AnyBlob HTTP/2 range GETs inside v2 `object_store` (`store.rs`, explicit override clamped `4..=256`)                                                          |
| `LITDATA_CLOUD_SPLIT_THRESHOLD_BYTES`                     | `16777216` (16 MiB)                                                                           | Minimum object/range span before AnyBlob splits into parallel range GETs (`0` disables splitting)                                                                                                                       |
| `LITDATA_CLOUD_SPLIT_PART_BYTES`                          | `8388608` (8 MiB)                                                                             | Sub-range size for split parallel cloud range GETs (`512 KiB..64 MiB`)                                                                                                                                                  |
| `LITDATA_CLOUD_HEDGE_MS`                                  | `1500`                                                                                        | Response-header TTFB hedge threshold (ms) for small sparse reads (`<= 1 MiB`); bulk transfers (`> 1 MiB`) never hedge by default (`0` disables)                                                                         |
| `LITDATA_V2_RUN_ID`                                       | auto-generated                                                                                | Explicit run identifier for multi-node v2 staging manifests during `optimize()`                                                                                                                                         |
| `LITDATA_V2_NODE_WAIT_TIMEOUT_S`                          | `3600`                                                                                        | Timeout in seconds while waiting for peer nodes' staging manifests during multi-node v2 `optimize()` (`0` disables timeout)                                                                                             |
| `LITDATA_FUSED_JPEG_THREADS`                              | auto (adapts to workers/CPUs)                                                                 | C++17 `libjpeg-turbo` batch-decode thread pool size for `FusedJPEGDecoder.decode_batch_ptrs_into()` (bypasses Python GIL on Py3.10–3.14t)                                                                               |
| `LITDATA_FUSED_JPEG_DISABLE`                              | off                                                                                           | `1`/`true`/`yes`/`on` disables the native C++17 `libjpeg-turbo` `FusedJPEGDecoder` and forces Pillow fallback                                                                                                           |
| `LITDATA_LIBJPEG_PATH`                                    | auto-discovered                                                                               | Explicit path to `libjpeg.so` / `libjpeg.dylib` for `FusedJPEGDecoder` runtime `dlopen` (ABI v62/v70/v80)                                                                                                               |
| `LITDATA_NATIVE_CACHE_DIR`                                | `{tempdir}/litdata-native-{uid}`                                                              | Exact native cache directory for the JIT-compiled `liblitdata_fused_jpeg_*` shared library. Defaults to a node-local temp dir (does not inherit `LITDATA_CACHE_DIR`, avoiding cross-node shared-cache `SIGILL` hazards) |
| `LITDATA_CXX`                                             | `CXX`, then `g++` / `clang++` / `c++`                                                         | C++17 compiler override used to JIT-compile `FusedJPEGDecoder`                                                                                                                                                          |
| `MAX_WAIT_TIME`                                           | `120`                                                                                         | Seconds to wait for a chunk file before raising `ChunkWaitTimeoutError`                                                                                                                                                 |
| `FORCE_DOWNLOAD_TIME`                                     | `30`                                                                                          | Seconds blocked on missing chunk before forcing a re-download                                                                                                                                                           |
| `LITDATA_CHECK_UPDATES` / `LITDATA_DISABLE_VERSION_CHECK` | off by default (`0`)                                                                          | Upgrade check is **off by default**; set `LITDATA_CHECK_UPDATES=1` to opt in (`LITDATA_DISABLE_VERSION_CHECK=1` forces it off)                                                                                          |
| `LITDATA_TIMING`                                          | off                                                                                           | `1`/`true` enables `StreamingTimingStats`                                                                                                                                                                               |

### Async chunk prefetch (detail)

```
Training loop stays sync:  for batch in StreamingDataLoader(...): ...
Async only overlaps remote GETs inside each worker's PrepareChunksThread.
```

- Default **on** for remote `input_dir` (`s3://`, `gs://`, …); **off** for local-only.
- Floors `max_pre_download` to `LITDATA_ASYNC_MIN_PRE_DOWNLOAD` (default `4`) unless set to `0`.
- Peak disk ≈ `num_workers × max_pre_download × chunk_size` — size `max_cache_size` accordingly.
- Fair sync vs async comparisons must pin the same `max_pre_download` on both arms ([benchmarking.md](benchmarking.md)).

```bash
export LITDATA_ASYNC_CHUNK_PREFETCH=0   # force sync (e.g. debugging races)
export LITDATA_ASYNC_MIN_PRE_DOWNLOAD=0 # keep user max_pre_download=2 with async on
```

Code: `streaming/async_prefetch.py`. Cache interaction: [cache-and-chunk-lifecycle.md](cache-and-chunk-lifecycle.md).

## Debug / tracing

| Env                             | Default             | Effect                                                   |
| ------------------------------- | ------------------- | -------------------------------------------------------- |
| `DEBUG_LITDATA`                 | `0`                 | Internal debug behavior (e.g. chunk deletion tombstones) |
| `PRINT_DEBUG_LOGS`              | `0`                 | Print debug logs to stdout                               |
| `LITDATA_RAW_DEBUG`             | `0`                 | Verbose diagnostics in `StreamingRawDataset`             |
| `LITDATA_LOG_FILE`              | `litdata_debug.log` | Trace log path (`enable_tracer`). Handler **appends**    |
| `LITDATA_LOG_LEVEL`             | `DEBUG`             | Python log level for the tracer logger                   |
| `LITDATA_TRACE_LEVEL`           | unset               | `batch` / `chunk` / `sample` / `debug` / `off`           |
| `LITDATA_TRACE_CATEGORIES`      | from level          | Comma-separated categories; wins over level if set       |
| `LITDATA_LOG_ITERATING_DATASET` | from level          | Legacy include flag for epoch events                     |
| `LITDATA_LOG_GETITEM`           | from level          | Legacy include flag for sample events                    |
| `LITDATA_LOG_ITEM_LOADER`       | from level          | Legacy include flag for sample events                    |
| `ENABLE_STATUS_REPORT`          | `0`                 | Extra Studio progress JSON during optimize               |

`enable_tracer(level=..., log_file=..., categories=...)` sets these env vars and workers inherit them. Categories: `download`, `read`, `delete`, `decompress`, `batch`, `sample`, `epoch`, `lock`, `crash`. Delete `LITDATA_LOG_FILE` before re-tracing. Full spec: [debugging.md](debugging.md).

## `optimize` / `map` multi-node **(usually set by the platform)**

| Env                                | Role                                                                                                   |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `DATA_OPTIMIZER_NUM_NODES`         | World size / launch gate (`>0` ⇒ already a job worker)                                                 |
| `DATA_OPTIMIZER_NODE_RANK`         | This node's rank                                                                                       |
| `DATA_OPTIMIZER_GLOBAL_RANK`       | Flat rank for chunk filenames                                                                          |
| `DATA_OPTIMIZER_NUM_WORKERS`       | Workers per node                                                                                       |
| `DATA_OPTIMIZER_CACHE_FOLDER`      | Chunk/work cache root                                                                                  |
| `DATA_OPTIMIZER_DATA_CACHE_FOLDER` | Downloaded input cache                                                                                 |
| `DATA_OPTIMIZER_TIMEOUT`           | Queue get timeout (≈300s; shared-queue ≈200s)                                                          |
| `DATA_OPTIMIZER_FAST_DEV_RUN`      | `DataProcessor` treats missing/`None` as **on** (`"1"`). Public `optimize(fast_dev_run=False)` is safe |

### `optimize` / `map` I/O (user-settable)

| Env                                     | Default | Effect                                                                            |
| --------------------------------------- | ------- | --------------------------------------------------------------------------------- |
| `LITDATA_PREFETCH_BYTES`                | `512MB` | Shared-queue prefetch budget (slots × item size)                                  |
| `LITDATA_OPTIMIZE_DOWNLOAD_BATCH`       | `16`    | Remote inputs gathered per download flush                                         |
| `LITDATA_OPTIMIZE_UPLOAD_BATCH`         | `16`    | Local chunks passed to `aupload_file` per flush                                   |
| `LITDATA_OPTIMIZE_DOWNLOAD_CONCURRENCY` | `16`    | Semaphore for `adownload_file`; scales with workers/CPU and backs off on low disk |
| `LITDATA_OPTIMIZE_SPLIT_WRITERS`        | `0`     | `1` splits transform vs write on unordered optimize (1–2 chunk writers)           |

Launch flow: [processing.md](processing.md). I/O details: [data-movement.md](data-movement.md).

## Hugging Face / cloud credentials (user)

| Env                         | Role                                                                      |
| --------------------------- | ------------------------------------------------------------------------- |
| `HF_TOKEN`                  | Gated Hugging Face datasets                                               |
| `HF_HUB_ENABLE_HF_TRANSFER` | Faster HF downloads when `hf_transfer` is installed                       |
| `AWS_*` / profile vars      | Standard AWS credentials (also via `storage_options` / `session_options`) |

## Lightning Studio **(injected — do not invent)**

| Env                                                                            | Role                                                        |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| `LIGHTNING_CLOUD_PROJECT_ID` + `LIGHTNING_CLUSTER_ID`                          | Marks `_IS_IN_STUDIO`; required to resolve `/teamspace/...` |
| `LIGHTNING_CLOUD_SPACE_ID`                                                     | Studio id (`/teamspace/datasets`)                           |
| `LIGHTNING_CLOUD_PROVIDER`                                                     | `aws` / GCP scheme for other-studio content                 |
| `LIGHTNING_CLOUD_URL`                                                          | Control plane (default `https://lightning.ai`)              |
| `LIGHTNING_API_KEY` / `LIGHTNING_USERNAME`                                     | Auth for client paths                                       |
| `LIGHTNING_BUCKET_NAME` / `LIGHTNING_CLOUD_APP_ID` / `LIGHTNING_CLOUD_WORK_ID` | Job artifacts URL (`_get_work_dir`)                         |
| `LIGHTNING_SKIP_INSTALL` / `LIGHTNING_BRANCH`                                  | Injected into remote optimize/map job command               |
| `LIGHTNING_APP_EXTERNAL_URL` / `LIGHTNING_APP_STATE_URL`                       | Broadcast / multi-process coordination helpers              |
| `VSCODE_PROXY_URI`                                                             | Heuristic Lightning cloud URL resolution in some IDE setups |

Details: [lightning-studio.md](lightning-studio.md), [resolver.md](resolver.md).

## Distributed training (PyTorch)

| Env                                                    | Role                                            |
| ------------------------------------------------------ | ----------------------------------------------- |
| `WORLD_SIZE` / `GLOBAL_RANK` / `LOCAL_RANK` / `NNODES` | Detected by `_DistributedEnv` (e.g. `torchrun`) |
