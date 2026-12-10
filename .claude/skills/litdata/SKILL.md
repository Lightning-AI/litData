---
name: litdata
description: >-
  Expert guide to using and contributing to LitData (Lightning-AI/litData) for
  cloud/local PyTorch dataset streaming, preprocessing (`optimize`/`map`),
  composable `Pipeline`, `WeightScheduler`, elastic logical-lane resume,
  threaded/free-threaded Python 3.14t & SHM/`iceoryx2` loaders, preallocated
  pinned host rings, async CUDA H2D prefetch, fused JPEG decoding, raw/Parquet/HF
  streaming, keyed updates, and debugging/tracing.
---

# LitData

LitData (`import litdata`) preprocesses, optimizes, mixes, and streams datasets for PyTorch training:

- **Stream optimized chunks** (`StreamingDataset`, `CombinedStreamingDataset`, `StreamingDataLoader`) — `src/litdata/streaming/`
- **Composable pretraining & RL DAGs** (`Pipeline`, `WeightSchedule`, `WeightScheduler`) — `src/litdata/pipeline/`
- **Stream raw files as-is** (`StreamingRawDataset`) — `src/litdata/raw/`
- **Write / transform at scale** (`optimize`, `map`, `walk`, `merge_datasets`) — `src/litdata/processing/`

**To use the library expertly:** load [reference/using-litdata.md](reference/using-litdata.md) first (and [reference/pipeline.md](reference/pipeline.md) for `Pipeline` / `WeightScheduler` / elastic logical lanes). Repo contributors: also read root `CLAUDE.md` and `.claude/rules/`.

## Install this skill

From any project (Cursor, Claude Code, and other agents supported by the [skills CLI](https://github.com/vercel-labs/skills)):

```bash
npx skills add Lightning-AI/litData
```

Useful options: `-g` (user-global), `-a cursor` (Cursor only), `-y` (non-interactive). In this repo the skill lives at `.claude/skills/litdata/`.

## Essential usage rules

| Topic                         | Key rule                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Raw files**                 | `StreamingRawDataset` + torch `DataLoader` (`#stream-raw` / cookbook §10). Prefer cloud URL or Studio connection path over FUSE. Defaults: `max_concurrent_downloads=None` (adaptive), `max_prefetch=16`, `hedge_delay=0`, `download_timeout=120` (batch-level), `range_parallel_threshold=0`.                                                                                                                              |
| **Execution backends**        | `StreamingDataLoader(..., backend="process" \| "thread" \| "auto")`. `"auto"` enables threads when `sys._is_gil_enabled() is False` (Python 3.13t/3.14t). Process mode enables `shm_coalesce="auto"` by default; optional `ipc_backend="iceoryx2"` (`pip install iceoryx2 msgpack`) gives zero-copy process IPC.                                                                                                            |
| **Pinned ring, H2D & JPEG**   | `StreamingDataLoader(..., pinned_ring_size=32, prefetch_device="cuda", device_prefetch_depth=2)` preallocates pinned host batch slots (decoded directly into slots under `backend="thread"`), overlaps CUDA H2D transfers with `record_stream()`, and preserves `state_dict()` parity. Pass `serializers={"jpeg": FusedJPEGDecoder(224, mode="rrc")}` for GIL-free C++17 `libjpeg-turbo` ROI + SIMD IDCT + bilinear resize. |
| **Elastic lanes & mixtures**  | `CombinedStreamingDataset({"web": ds_web, "code": ds_code}, weights=..., num_lanes=64, rng_mode="counter")` and `Pipeline` give O(L) elastic checkpoints (0 duplicates / 0 skips across rank/worker resizes), live `set_weights()` across thread & process workers, 50+ source scaling, and PyTorch-style `WeightScheduler` auto-saved in `state_dict()`.                                                                   |
| **Images / media**            | Wrap files with typed leaves (`Text`, `Image`, `Audio`, `Video`, `File`, `Graph`, … from `litdata`) so a caption is never treated as a path. Class folders: `list_media_folder(root, kind=...)`. Bare `PIL.Image` stores uncompressed PIL RAW. `litdata_collate` only special-cases graphs — Audio/Video decoders need a custom `collate_fn`.                                                                               |
| **Train stream**              | Optimized / combined: use `StreamingDataLoader` + `shuffle=True, drop_last=True, seed=...`.                                                                                                                                                                                                                                                                                                                                 |
| **Optimize**                  | Always guard with `if __name__ == "__main__"`; pass **exact** one of `chunk_bytes` or `chunk_size`. Default `"64MB"`; multi-MB samples → consider `"256MB"`–`"512MB"`. Shuffle ordered sample lists before `optimize()` (or use `StreamingRawDataset` + `DataLoader(shuffle=True)`).                                                                                                                                        |
| **Security**                  | `StreamingDataset(..., allow_pickle=False)` is the default (including pickle-backed graph metadata). Enable `allow_pickle=True` only for trusted datasets.                                                                                                                                                                                                                                                                  |
| **Cache**                     | Peak disk ≈ `num_workers × max_pre_download × chunk_size`; default `max_cache_size=None` (75% of free disk, leaving ≥50GB). Pass `"100G"` or `0.90` to override.                                                                                                                                                                                                                                                            |
| **POSIX-fast**                | Local / Vast / NFS paths mmap chunks in place with no cache copy. `WindowShuffle` activates on parallel FS (or `LITDATA_POSIX_FAST=1`); local disks and object URLs keep `FullShuffle`. `LITDATA_POSIX_FAST=0` disables.                                                                                                                                                                                                    |
| **Paths & FUSE**              | Studio `/teamspace/s3_connections/...` is FUSE (slow/fragile under load). Pass the same path to LitData: `resolver.py` maps it straight to S3/GCS/R2. Never read FUSE mounts by hand in training loops.                                                                                                                                                                                                                     |
| **Optimize I/O & multi-node** | Default `keep_data_ordered=False` uses a per-node shared queue and node-level async `Downloader` threads (`LITDATA_OPTIMIZE_*`, `LITDATA_PREFETCH_BYTES`). `num_nodes=` launches Lightning Studio jobs (`DATA_OPTIMIZER_*`), not torchrun/SLURM.                                                                                                                                                                            |
| **Keyed lookup**              | `optimize(..., key_fn=...)` or `build_keys_index` writes `keys/shard-*.parquet`. Read `ds["id"]` or `ds.get_by_key(42)` (`ds[42]` stays positional). Patch local dirs with `dataset_update`. Requires `polars>1.0`.                                                                                                                                                                                                         |
| **Parquet / HF**              | `StreamingDataset("hf://datasets/org/name/data")` auto-indexes and wires `ParquetLoader`; `optimize_hf(...)` converts Hub splits to LitData chunks. With `num_workers > 0` on Linux, use `multiprocessing_context="spawn"` (or `backend="thread"`) to avoid Polars + `fork` deadlocks. Token: `HF_TOKEN`.                                                                                                                   |
| **Tracing & S3 fork**         | `from litdata.debugger import enable_tracer` → `litracer --quiet --validate -o trace.json.gz litdata_debug.log`. `index.json` always uses boto3 (so parent never starts obstore's tokio before fork); never pass `data_connection_id` / `endpoint_url` into `boto3.Session`.                                                                                                                                                |

## Reference map

| Task                                                                                                          | Read                                                                             |
| ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| **Use the library** (raw, optimize/stream, modality, parquet/HF, serializers)                                 | [reference/using-litdata.md](reference/using-litdata.md)                         |
| **Composable `Pipeline`, logical lanes, `WeightScheduler`, live mixtures, RL**                                | [reference/pipeline.md](reference/pipeline.md)                                   |
| **Read path, shuffle math, item loaders, threaded / SHM / `iceoryx2`, pinned ring, H2D & `FusedJPEGDecoder`** | [reference/streaming.md](reference/streaming.md)                                 |
| **Paths / URLs / Studio mounts / `Dir` / time templates**                                                     | [reference/resolver.md](reference/resolver.md)                                   |
| **Downloaders / uploaders / removers / FUSE→cloud / optimize I/O**                                            | [reference/data-movement.md](reference/data-movement.md)                         |
| **Multi-node optimize/map** (`num_nodes`, `DATA_OPTIMIZER_*`, index merge)                                    | [reference/multi-node.md](reference/multi-node.md)                               |
| **Cache / BinaryWriter / BinaryReader / `index.json` / FsProvider / sampler**                                 | [reference/storage-format.md](reference/storage-format.md)                       |
| **Cache / prefetch / eviction / shared-chunk deletion**                                                       | [reference/cache-and-chunk-lifecycle.md](reference/cache-and-chunk-lifecycle.md) |
| **Env vars** (`LITDATA_*`, `DATA_OPTIMIZER_*`, Studio, HF)                                                    | [reference/env-vars.md](reference/env-vars.md)                                   |
| **Keyed lookup / `dataset_update` / `key_fn`**                                                                | [reference/keyed-lookup.md](reference/keyed-lookup.md)                           |
| **Tracing (`enable_tracer`, Litracer, Perfetto), breakpoints, failure modes**                                 | [reference/debugging.md](reference/debugging.md)                                 |
| **Fair streaming benchmarks (`benchmarks/` suite)**                                                           | [reference/benchmarking.md](reference/benchmarking.md)                           |
| **Lightning Studio env, credentials, free-threading**                                                         | [reference/lightning-studio.md](reference/lightning-studio.md)                   |
| **Write path orchestration & raw internals**                                                                  | [reference/processing.md](reference/processing.md)                               |
| **Dev env, PR & CI conventions**                                                                              | [reference/contributing.md](reference/contributing.md)                           |
| **Tests, fixtures & mocking**                                                                                 | [reference/testing.md](reference/testing.md)                                     |

Additional repo guides (when working inside `Lightning-AI/litData`): `simulator/README.md` (`litsim`), `benchmarks/ADAPTIVE_CONCURRENCY.md`.

## Public API (`src/litdata/__init__.py`)

| Symbol                                                                                                      | Purpose                                                                                                                                                                                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `StreamingDataset` / `StreamingDataLoader`                                                                  | Optimized stream + resumable multi-backend loader (`pinned_ring_size`, `prefetch_device`)                                                                                                                                                                                                                       |
| `PinnedBatchRing` / `AsyncCUDAPrefetcher` / `FusedJPEGDecoder`                                              | Preallocated pinned host batch ring, dedicated CUDA H2D prefetch stream, and GIL-free C++17 `libjpeg-turbo` ROI + resize decoder                                                                                                                                                                                |
| `CombinedStreamingDataset` / `ParallelStreamingDataset`                                                     | Weighted mixtures (elastic/live weights) or zipped streams                                                                                                                                                                                                                                                      |
| `Pipeline`                                                                                                  | Composable elastic streaming DAG (`.tokenize`, `.pack`, `.group_repeat`, `.mix_replay`, …)                                                                                                                                                                                                                      |
| `WeightSchedule` / `WeightScheduler` family                                                                 | Declarative schedules (`piecewise_constant`, `linear`, `cosine`, `cooldown`) & PyTorch-style schedulers (`MultiStepWeightScheduler`, `LinearWeightScheduler`, `CosineAnnealingWeightScheduler`, `CooldownWeightScheduler`, `LambdaWeightScheduler`, `SequentialWeightScheduler`, `LossAdaptiveWeightScheduler`) |
| `StreamingRawDataset`                                                                                       | Async batched raw-file dataset (no optimize step)                                                                                                                                                                                                                                                               |
| `TokensLoader` / `TemporalArrayLoader`                                                                      | Token windows for LLMs / windowed temporal arrays                                                                                                                                                                                                                                                               |
| `optimize` / `map` / `merge_datasets` / `walk` / `complete_dataset`                                         | Write / transform / merge / finish index                                                                                                                                                                                                                                                                        |
| `list_media_folder` / `iter_webdataset_tar`                                                                 | Class-folder / WebDataset ingest helpers                                                                                                                                                                                                                                                                        |
| `Audio` `Video` `Image` `Jpeg` `JpegArray` `Pil` `Tiff` `File` `Mesh` `Pdf` `Nifti` `Tensor` `Text` `Graph` | Typed media leaves for `optimize`                                                                                                                                                                                                                                                                               |
| `litdata_collate`                                                                                           | Loader default; PyG `Batch` for graphs, `default_collate` otherwise                                                                                                                                                                                                                                             |
| `dataset_update` / `build_keys_index`                                                                       | Keyed in-place patch (local) / backfill `keys/` sidecar                                                                                                                                                                                                                                                         |
| `train_test_split`                                                                                          | Split by chunk ROIs                                                                                                                                                                                                                                                                                             |
| `index_parquet_dataset` / `index_hf_dataset` / `optimize_hf`                                                | Index parquet / convert Hub splits to LitData chunks                                                                                                                                                                                                                                                            |
| `NumaAffinity` / `get_gpu_affinity` / `get_numa_affinity`                                                   | GPU-local CPU and NUMA affinity helpers                                                                                                                                                                                                                                                                         |
| `breakpoint` / `ChunkWaitTimeoutError`                                                                      | Multiprocessing-safe pdb / typed chunk-wait timeout                                                                                                                                                                                                                                                             |
| `enable_tracer` (`litdata.debugger`)                                                                        | Pipeline trace log → Litracer / Perfetto                                                                                                                                                                                                                                                                        |

## Traps (do not guess)

- **`FileNotFoundError` / `ChunkWaitTimeoutError` after ~120s** with `num_workers > 0` usually means `PrepareChunksThread` crashed or timed out — check stderr + tracer `crash`, not just bucket existence.
- **`mode="append"` vs `use_checkpoint=True`**: `append` continues **chunk numbering**; `use_checkpoint` resumes **input slices**. They are not interchangeable.
- **`allow_pickle=False` default**: legacy pickle-serialized leaves (or pickle-backed graph metadata) require explicit `allow_pickle=True` for trusted datasets.
- **Azure / HF** resolve for **read**; `optimize`/`map` **write** providers are `s3` / `gs` / `r2` only.
- **`dataset_update`**: local directories only; `ds[int]` is positional (use `ds.get_by_key(int_key)` for integer entity keys).
- **Empty `Tensor()` / `Text()` / `JpegArray()`**: only 1-D `Tensor(array=...)` (or `path=` / `bytes=` + `dtype=`) uses the `TokensLoader` layout; empty `Text()` / `JpegArray()` fail on write.
- **Bare `.txt` / `.npy` / `.bin` path strings** serialize as strings rather than file payloads — wrap with `Text` / `File` or load the array first. Bare `*.jpg` / `*.png` / `*.wav` paths are claimed as media.
- **`litdata_collate`** only batches graphs; dicts with `AudioDecoder` / video decoders alongside stackable tensors need a custom `collate_fn` (see `examples/modality/audio.py`).
- **`pinned_ring_size` & `FusedJPEGDecoder`**: set `pinned_ring_size >= 2 * num_workers` (e.g. `32` for `16` workers) for peak GPU saturation — smaller rings are deadlock-free (O(1) round-robin permit semaphore) but cap worker overlap. `FusedJPEGDecoder` overrides JPEG decoding via `StreamingDataset(..., serializers={"jpeg": decoder})` and emits `uint8` `HWC` tensors by default (`layout="CHW"` optional).

## Quick commands

```bash
make setup
pre-commit run --all-files
mypy
pytest tests/path/test_x.py::test_name -v --capture=no
litdata cache path
litdata cache clear
```
