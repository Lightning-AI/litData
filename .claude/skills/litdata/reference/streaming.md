# The streaming (read) pipeline

All paths under `src/litdata/streaming/` unless noted. Inverse of the write pipeline: **cloud storage → download → local chunk file → mmap/seek + deserialize → collate → batch.**

## Key classes

| Layer                                      | Class                                                    | File                              |
| ------------------------------------------ | -------------------------------------------------------- | --------------------------------- |
| User dataset (`IterableDataset`)           | `StreamingDataset`                                       | `dataset.py`                      |
| DataLoader (subclasses torch `DataLoader`) | `StreamingDataLoader`                                    | `dataloader.py`                   |
| Read/write facade                          | `Cache`                                                  | `cache.py`                        |
| Reader + background download thread        | `BinaryReader` / `PrepareChunksThread`                   | `reader.py`                       |
| Index/chunk metadata                       | `ChunksConfig`                                           | `config.py`                       |
| Chunk→item decoding                        | `BaseItemLoader` + subclasses                            | `item_loader.py`                  |
| Backend download                           | `Downloader` subclasses                                  | `downloader.py`                   |
| Chunk→worker assignment / shuffle          | `Shuffle` (`NoShuffle`/`FullShuffle`/`WindowShuffle`)    | `shuffle.py`                      |
| Elastic logical lanes                      | `LogicalLanePlan` / `feistel_permute`                    | `elastic.py`                      |
| Weight scheduling                          | `WeightScheduler` subclasses                             | `weight_scheduler.py`             |
| Zero-copy process IPC (optional)           | `Iceoryx2StreamingDataLoader` / `Iceoryx2RolloutChannel` | `ipc_iceoryx2.py`                 |
| Preallocated pinned host batch ring        | `PinnedBatchRing`                                        | `pinned_ring.py`                  |
| Overlapped CUDA H2D stream prefetcher      | `AsyncCUDAPrefetcher`                                    | `prefetch.py`                     |
| GIL-free fused JPEG ROI + resize decoder   | `FusedJPEGDecoder`                                       | `decoders.py` / `_fused_jpeg.cpp` |
| Item index                                 | `ChunkedIndex` (dataclass)                               | `sampler.py`                      |

## Runtime flow (single item)

1. `StreamingDataLoader.__init__` pushes `batch_size`/`num_workers`/`shuffle`/`drop_last` into the dataset via `set_*` methods, then delegates to torch `DataLoader.__init__` (process backend) or wires `_StreamingThreadedDataLoaderIter` (thread backend) / `_StreamingIceoryx2DataLoaderIter` (`ipc_backend="iceoryx2"`). Because `StreamingDataset` is an `IterableDataset`, iteration runs `__iter__`/`__next__` directly (no external sampler).
2. `StreamingDataLoader.__iter__` sets the epoch, resets per-epoch counters, and tracks `_num_samples_yielded_streaming` for checkpointing.
3. `StreamingDataset.__iter__` detects `_WorkerEnv`/`_DistributedEnv`, builds `Cache` (`_create_cache`) and `Shuffle` (`_create_shuffler`), and computes this worker's chunk list + intervals via `shuffler.get_chunks_and_intervals_per_workers(...)`, slicing by `worker_rank = global_rank * worker_world_size + worker_rank`.
4. `StreamingDataset.__next__` pops the next global index from `upcoming_indexes` (refilled per chunk and shuffled in-chunk by `shuffler.__call__`), wraps it in `ChunkedIndex`, and calls `__getitem__`.
5. `StreamingDataset.__getitem__` → `Cache.__getitem__` → `BinaryReader.read`.
6. `BinaryReader.read` lazily loads `ChunksConfig` (`_try_load_config`), resolves `(chunk_filepath, begin, filesize_bytes)` via `ChunksConfig.__getitem__`, queues `PrepareChunksThread`, and decodes via the item loader. It also manages chunk lifetime: decrements lock + queues deletion of the previous chunk, and stops `PrepareChunksThread` on `is_last_index`.
7. Batching: `StreamingDataLoaderCollateFn` unwraps the `__SAMPLES__`/`__NUM_SAMPLES_YIELDED__` envelope and runs `litdata_collate` (or user `collate_fn`).

**Prefetching/eviction:** `PrepareChunksThread` is a per-worker daemon thread that pre-downloads up to `max_pre_download` chunks, pre-loads them, and deletes consumed chunks once `max_cache_size` is exceeded (`_maybe_delete_chunks`). Cross-worker refcounting uses `.cnt` files + `FileLock`.

**On-demand mode:** When `on_demand_bytes` is true and the dataset is remote + `PyTreeLoader` + uncompressed/unencrypted, `BinaryReader.read` fetches only the item's byte range (`read_item_bytes` → `ChunksConfig.download_chunk_bytes_from_index`). Iterating flips `on_demand_bytes=False` so full chunks are cached during training and flips it back on `StopIteration`.

## On-disk format / Cache / Writer / Reader / FsProvider / sampler

Full deep dive: [storage-format.md](storage-format.md). Prefetch/eviction: [cache-and-chunk-lifecycle.md](cache-and-chunk-lifecycle.md).

```
+-----------+----------------+-----------+
| num_items | offset_array   | item_data |   → chunk-{rank}-{idx}[.zstd].bin
| uint32    | uint32[N+1]    | bytes     |
+-----------+----------------+-----------+
```

`BinaryWriter` → `{rank}.index.json` → merge → `index.json`. `ChunksConfig` + `BinaryReader` consume that on the read path.

## Item loaders (`item_loader.py`)

- **`PyTreeLoader`** — default for LitData chunks. Offset table + pytree deserialize; supports encryption, MDS, `batch_decode` (`"auto"` / `0` / `N` / `"all"`), and `item_shuffle_window`. Non-mmap fallback reads only the exact item byte range and caches per-chunk offset tables.
- **`TokensLoader`** — NLP token windows (`block_size`); `np.memmap` then `.clone()` / `.copy()` off the map (returning a raw mmap view + `close()` causes SIGSEGV in DataLoader workers).
- **`ParquetLoader`** — parquet files as chunks (`polars>1.0` + `pyarrow`), returning row dicts.
  - `low_memory=True` (default): pyarrow row groups → polars rows; evict group when consumed.
  - `low_memory=False`: `pl.scan_parquet(...).collect()` whole file; enables `pre_load_chunk`.
  - HF (`hf://`) auto-wires `ParquetLoader`; other schemes must pass it explicitly and match `index.json`.
  - `StreamingDataLoader` forbids `fork` with `ParquetLoader` + `num_workers > 0` under `backend="process"` → use `multiprocessing_context="spawn"` / `"forkserver"`, or `backend="thread"`.
  - Indexing: `index_parquet_dataset` / `index_hf_dataset` (`utilities/parquet.py`). Cookbook: [using-litdata.md](using-litdata.md) §10.
- **`TemporalArrayLoader`** (`temporal.py`) — grouped temporal windows via `read_window` / `aread_window` (optional Linux NFS `window_direct_io=True`).

`ChunksConfig._validate_item_loader` raises if the passed loader class mismatches `config["item_loader"]`.

## Backends & registries

- **`downloader.py`** — read path (`Downloader` ABC; `S3Downloader`, `R2Downloader`, `GCPDownloader`, `AzureDownloader`, `HFDownloader`, `LocalDownloader`). Selected via `_DOWNLOADERS` registry + `get_downloader`; register custom ones with `register_downloader`.
- **S3 obstore + fork safety:** `obstore` is a hard dependency (`requirements.txt`). Chunk GETs stream via obstore when usable; boto3 is the fallback. **`index.json` always uses boto3** so the DataLoader parent does not start tokio before `fork`; workers lazy-init obstore. If the parent already started obstore, workers fall back to boto3 (`obstore_usable()`). Pickle drops `_store` / `_store_pid`. Stream chunk size: `LITDATA_OBSTORE_STREAM_MIN_CHUNK_MIB` (default `8` MiB); range parts: `LITDATA_OBSTORE_RANGE_PARTS`.
- **Obstore credentials:** `_build_obstore_s3_store` copies endpoint/region from `S3Client`/`R2Client` and uses a credential provider. Never unpack `storage_options` (`data_connection_id`, `endpoint_url`, …) into `boto3.Session`.
- **Async chunk prefetch (`async_prefetch.py`):** Overlaps remote chunk GETs inside `PrepareChunksThread` via `asyncio.gather` (not an async DataLoader). Default on for remote, off for local-only; `LITDATA_ASYNC_CHUNK_PREFETCH=0/1` overrides. Floors `max_pre_download` to `LITDATA_ASYNC_MIN_PRE_DOWNLOAD` (default `4`).
- **POSIX-fast (`posix_fast.py`):** Automatic for local paths — mmaps chunks in place, issues `posix_fadvise`, never copies into `cache_dir`, never deletes source chunks. `WindowShuffle` activates only on parallel FS (Vast/NFS/Lustre/GPFS/PanFS/BeeGFS or `LITDATA_POSIX_FAST=1`); local disks and object URLs keep `FullShuffle`. `LITDATA_POSIX_FAST=0` disables. Caps workers / skips `WILLNEED` from `MemAvailable`.
- **`fs_provider.py`** — write/management only (`s3`/`gs`/`r2`). See [storage-format.md](storage-format.md).
- **`resolver.py`** — path/URL resolution (`_resolve_dir` → `Dir(path, url, data_connection_id)`). See [resolver.md](resolver.md) and [lightning-studio.md](lightning-studio.md).
- **`client.py`** — `S3Client`/`R2Client` wrap boto3 with credential refresh and Lightning project-role credentials.
- **`compression.py`** — `Compressor` ABC + `ZSTDCompressor` (`_COMPRESSORS`), decompressed in `ChunksConfig.try_decompress`.
- **`serializers.py`** — ordered `_SERIALIZERS` (`can_serialize` top-to-bottom). Typed leaves live in `types.py` (`Text`, `Audio`, `Video`, `Image`, `Jpeg`, `File`, `Tensor`, `Graph`, …). Graph pack is `LDGR` v3 (`to_mapping` / PyG `to_dict`); `graph:pickle` requires explicit `allow_pickle=True`. Custom serializers via `StreamingDataset(serializers=...)`.
- **`collate.py`** — `litdata_collate` is the `StreamingDataLoader` default (PyG `Batch` for graphs, `default_collate` otherwise; Audio/Video decoders do not stack).

## Security invariants

- **`allow_pickle=False` default:** `StreamingDataset` refuses pickle deserialization (including pickle-backed graph metadata) unless the caller explicitly opts in with `allow_pickle=True` for trusted datasets.
- **Cache path confinement:** Resolved chunk and index paths are validated to remain inside `cache_dir` / `input_dir` so untrusted `index.json` filenames cannot traverse parent directories.

## Shuffling & sharding — two stages

**Stage A — chunk→worker assignment (`Shuffle.get_chunks_and_intervals_per_workers`):**

- `NoShuffle` keeps chunk order; `FullShuffle` permutes all chunks deterministically with `np.random.RandomState([seed, seed_shift])` (`seed_shift = 1` multi-node else `current_epoch`).
- `WindowShuffle` (parallel FS / `LITDATA_POSIX_FAST=1`): whole chunks in sequential stripes, window-shuffled per worker (`LITDATA_POSIX_SHUFFLE_WINDOW`, default `16`) and inside each chunk. `PyTreeLoader` slices a ~256 KiB mmap window (`LITDATA_POSIX_PAGE_BYTES`).
- `_associate_chunks_and_intervals_to_workers` (`utilities/shuffle.py`) runs in O(C+W) time and may split chunk intervals across worker boundaries so one chunk can be shared by multiple workers.
- Multi-node epoch > 1 adds intra-node reshuffle (`_intra_node_chunk_shuffle`).

**Stage B — in-chunk item order (`Shuffle.__call__`):** `FullShuffle` permutes deterministically per `(seed, num_chunks, current_epoch, chunk_index)`, with optional block-windowed shuffling (`item_shuffle_window` / `LITDATA_ITEM_SHUFFLE_WINDOW`) to preserve `batch_decode` locality.

**`sampler.py` vs `shuffle.py`:** `ChunkedIndex` is read-path; `CacheBatchSampler` is `CacheDataLoader` only. Epoch shuffling lives in `shuffle.py`.

## Resume / checkpointing

- **`StreamingDataset`:** `_replay_sampling` / `_replay_chunks_sampling` resume matching topologies; changing `num_workers` / `world_size` / `batch_size` restripes remaining IDs elastically from `sample_in_epoch`. `_validate_state_dict` rejects seed/shuffle/input_dir/item_loader/`drop_last` mismatches unless `force_override_state_dict=True`. `state_dict()` raises if called inside a worker.
- **`CombinedStreamingDataset` & `Pipeline`:** With `num_lanes=L` (and `rng_mode="counter"`), checkpoints store O(L) lane cursors + `WeightScheduler` state (~4–42 KB) and resume elastically across arbitrary rank/worker resizes via `merge_elastic_state_dicts` / `Pipeline.merge_state_dicts` with 0 duplicates and 0 skips. Legacy `CombinedStreamingDataset` (without `num_lanes`) and `ParallelStreamingDataset` require matching topology.

## CombinedStreamingDataset & ParallelStreamingDataset

Both subclass `_BaseStreamingDatasetWrapper` (`utilities/base.py`), fanning `set_*`/`load_state_dict` to wrapped datasets and carrying the `__SAMPLES__`/`__NUM_SAMPLES_YIELDED__`/`__NUM_CYCLES__` envelope.

- **`CombinedStreamingDataset`** (`combined.py`): accepts list or named `dict[str, StreamingDataset]`. Supports static/token-aware weights, `WeightSchedule` / milestone dicts, PyTorch-style `WeightScheduler` (embedded in checkpoints), live `set_weights()` across thread & process workers (lock-free POSIX SHM `_CrossProcessWeightBuffer`), per-source `exhaustion_policy` (`"stop" | "repeat" | "reshuffle_on_repeat" | "redistribute"`), `max_repeats`, lazy zero-weight activation for 50+ datasets, shared `max_cache_size`, `rng_mode="counter"`, and `num_lanes` elastic resume.
- **`ParallelStreamingDataset`** (`parallel.py`): pulls one sample from every dataset per step, yielding a tuple or `transform(samples[, rngs])`. Supports cycling (`length=None | int | float("inf")`), SHA-256-seeded resumable per-worker RNGs, and `reset_rngs`.

## High-throughput execution backends (`StreamingDataLoader`)

- **`backend="auto" | "process" | "thread"`** (`dataloader.py`):
  - `"auto"` (**default**): picks `"thread"` when `sys._is_gil_enabled() is False` (free-threaded Python 3.13t/3.14t), `"process"` otherwise.
  - `"process"`: PyTorch multiprocessing workers. Enables **SHM coalescing** (`shm_coalesce="auto"` default, threshold `DEFAULT_SHM_COALESCE_THRESHOLD_BYTES` = 64 KiB) to pack multi-leaf PyTree / VLM byte payloads into a single `/dev/shm/ldshm_*` segment per batch with unlink + `atexit`/SIGTERM cleanup.
  - `"thread"`: native threaded worker pool sharing chunk mmaps with zero IPC pickling, fork-free `ParquetLoader`, and sub-50 ms TTFB — scales across cores on free-threaded **Python 3.13t/3.14t (`GIL=False`)**.
- **`ipc_backend="auto" | "shm" | "iceoryx2" | "pickle"`** (`ipc_iceoryx2.py`): pass `ipc_backend="iceoryx2"` (and optionally `iceoryx2_zero_copy=True`; requires `pip install iceoryx2 msgpack`) for zero-copy lock-free shared-memory process IPC with full elastic checkpoint/resume and fast worker-crash detection.
- **Startup & decode optimizations:** `ChunksConfig.load()` caches parsed `index.json` by `(path, mtime, size, inode)` with lazy `filename_to_size_map`; `PyTreeLoader` supports batched decode (`batch_decode="auto"`) and exact byte-range non-mmap reads; `BinaryWriter` supports `list[bytes]` VLM rows natively.
- **Preallocated pinned host batch ring (`pinned_ring_size`, `pinned_ring.py`, `dataloader.py`):** `PinnedBatchRing` (`pinned_ring.py`) owns slot storage, `reset_for_new_epoch()`, multi-GPU `cuda_device` pinning context, and CPU alias detection. It allocates slots lazily on the first batch (`infer_spec_from_batch` / `infer_spec_from_item`) and reuses them across epochs with `persistent_workers=True`, `backend="process"`, or `num_workers=0`. Direct-into-slot decode (`StreamingDataset._next_batch_into` → `BinaryReader.read_fast_local_batch_into` / `read_fast_local_into` → batched `TokensLoader.load_batch_into` / `PyTreeLoader.load_item_into`) applies to local uncompressed `StreamingDataset` chunks under `backend="thread"` (with no custom `collate_fn` / `transform`); remote datasets, `backend="process"` (including `iceoryx2`), and `num_workers=0` still use the pinned ring via slot copies (`copy_items_into_slot` / `copy_batch_into_slot`). `_StreamingThreadedDataLoaderIter` (`dataloader.py`) owns the O(1) round-robin permit semaphore (`_gate_sems`) so `pinned_ring_size < num_workers` never deadlocks, as well as `_signal_cancel(expected_epoch_id=...)`. On GPU delivery, slots recycle only after the H2D CUDA event completes; on CPU delivery, calibrated `sys.getrefcount` + `_storage_Use_Count()` checks (compatible with Python 3.10–3.14t PEP 703, failing closed on PyTorch < 2.5 without `_storage_Use_Count`) detect user-retained references and swap in a freshly allocated buffer instead of overwriting the retained tensor.
- **Async CUDA H2D prefetch (`prefetch_device`, `device_prefetch_depth`, `prefetch.py`, `dataloader.py`):** `AsyncCUDAPrefetcher` (`prefetch.py`, kwarg `prefetch_depth`, wired from `StreamingDataLoader`'s `device_prefetch_depth`, default `2`) owns the dedicated CUDA H2D transfer stream, copies ahead with `non_blocking=True`, calls `tensor.record_stream(cur_stream)` before yielding to the training loop, and invokes cooperative `cancel_fn` on close. Works with `backend="thread"`, `backend="process"` (including `iceoryx2`), and `num_workers=0`. `StreamingDataLoader.__iter__` (`dataloader.py`) owns the 1:1 `meta_q` checkpoint metadata queue (including per-batch dataset state snapshots for `num_workers=0`) so `state_dict()` tracks only batches actually yielded to the caller, and wires `_StreamingThreadedDataLoaderIter._signal_cancel(expected_epoch_id=...)` (or the process/`iceoryx2` iterator's `_signal_cancel()`) as `cancel_fn` for clean early `break`.
- **GIL-free fused JPEG decode (`FusedJPEGDecoder`, `decoders.py` + `_fused_jpeg.cpp`):** `Serializer` subclass and standalone decoder fusing JPEG header parse → crop ROI (`mode="rrc" | "center" | "full" | "explicit"`) → power-of-two `libjpeg-turbo` SIMD IDCT (`{1,2,4,8}/8`) → 2-row fixed-point Q8 bilinear resize into a destination `uint8` tensor (`layout="HWC" | "CHW"`). JIT-compiled once into a cached C++17 shared library (`LITDATA_NATIVE_CACHE_DIR`) that resolves system/wheel `libjpeg` at runtime via `dlopen`/`dlsym` across ABI v62/v70/v80 (no `<jpeglib.h>` build dependency; auto-falls back to Pillow `ImageOps.exif_transpose` + RGB when unavailable or on rotated EXIF JPEGs). Also honored by Arrow IPC chunk deserialization in `PyTreeLoader`, and wired on v2 datasets via `decode_batch_ptrs_into` + `ChunkReaderV2.take_bytes_ptrs_and_i32_into` (C++17 multi-threaded decode pool controlled by `LITDATA_FUSED_JPEG_THREADS`) to decode straight from mmap pointers into pinned ring slots with zero intermediate Python `bytes` copies. Match serializer keys to how the dataset was written: `"jpeg"` matches `Jpeg(...)`/`PIL.JpegImageFile`, `"jpg"` (or `"image"`) matches `ld.Image(..., format="jpeg")`/`.jpg` files, and `"bytes"` matches raw JPEG byte leaves — e.g. `serializers={"jpeg": dec, "jpg": dec}` (or `"bytes": dec`).

## Gotchas (read before editing)

- **Item loader coupling:** `encode_data` (write) and `load_item_from_chunk`/`generate_intervals` (read) must stay consistent. Header size `len(data_format)*4` and `(1 + (index - begin))*4` offset math are load-bearing.
- **Chunk lifetime:** deletion is gated by `.cnt` refcount + `FileLock` and `skip_chunk_indexes_deletion` (must also hold on resume), deferred until after the next item loads (avoids mmap segfaults). Windows requires `close()` before `os.remove`.
- **ParquetLoader + fork deadlock:** `StreamingDataLoader` raises under `backend="process"` + `fork` + `num_workers > 0` — use `spawn`/`forkserver` or `backend="thread"`.
- **`num_workers=0` counts as 1 worker** internally.
- **Obstore is not fork-safe:** parent must not start tokio (`index.json` stays on boto3). See [debugging.md](debugging.md).
- **PrepareChunksThread crashes:** `_report_crash` prints to stderr, emits tracer `crash` (`ph: I`), and stashes the exception so waiters raise `RuntimeError` immediately rather than timing out.
- **Datasets are immutable:** resolver refuses to write into a non-empty output dir unless `mode="append"` or `"overwrite"`.
- **Two dataloaders exist:** `CacheDataLoader` (write/cache) vs `StreamingDataLoader` (read). Do not cross-wire them.

## Runnable examples

```python
from litdata import CombinedStreamingDataset, StreamingDataLoader, StreamingDataset

# Stream optimized data (README #stream-large)
dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True, drop_last=True)
dataloader = StreamingDataLoader(dataset, batch_size=64, num_workers=4, backend="auto")
for batch in dataloader:
    ...

# Custom S3-compatible endpoint (README #cloud-providers)
dataset = StreamingDataset(
    "s3://my-bucket/my-data",
    storage_options={"endpoint_url": "...", "aws_access_key_id": "...", "aws_secret_access_key": "..."},
)

# Custom cache dir + cache cap (README #limit-cache)
dataset = StreamingDataset("s3://my-bucket/my-data", cache_dir="/path/to/cache", max_cache_size="50GB")

# Named elastic mixture (README #pipeline-and-threads / #combine-datasets)
combined = CombinedStreamingDataset(
    {"web": ds1, "code": ds2},
    weights={"web": 0.7, "code": 0.3},
    num_lanes=64,
    rng_mode="counter",
    exhaustion_policy="repeat",
)

# Pause & resume (README #pause-resume)
state = dataloader.state_dict()  # call in main process
dataloader.load_state_dict(state)  # workers / world_size may change elastically

# Pinned host ring + async CUDA H2D prefetch + GIL-free FusedJPEGDecoder (README #pinned-ring-and-fused-jpeg)
from litdata import FusedJPEGDecoder

dec = FusedJPEGDecoder(224, mode="rrc", layout="HWC")
vision_ds = StreamingDataset(
    "/path/to/imagenet",  # local uncompressed chunks decode directly into ring slots; remote uses slot copies
    serializers={"jpeg": dec, "jpg": dec},  # pass "bytes": dec for raw JPEG byte leaves
    shuffle=True,
    drop_last=True,
)
vision_loader = StreamingDataLoader(
    vision_ds,
    batch_size=256,
    num_workers=16,
    backend="thread",
    pinned_ring_size=32,
    prefetch_device="cuda",
    device_prefetch_depth=2,
)
```

README anchors: `#pipeline-and-threads`, `#pinned-ring-and-fused-jpeg`, `#multi-gpu`, `#cloud-providers`, `#pause-resume`, `#combine-datasets`, `#parallel-streaming`, `#cycle-datasets`, `#load-subset`, `#stream-parquet`, `#compression`, `#access-samples`, `#data-transforms`, `#limit-cache`.
