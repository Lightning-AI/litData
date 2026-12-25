# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/).

---

## [unreleased] - YYYY-MM-DD

### Fixed

- Pair each subsampled chunk with its corresponding region of interest in `train_test_split`. ([#949](https://github.com/Lightning-AI/litData/pull/949))
- Fix `item_loader` to read row counts from the Arrow footer when POSIX-fast reads and `batch_decode` are disabled. ([#955](https://github.com/Lightning-AI/litData/pull/955))
- Honor `StreamingDataLoader(drop_last=True)` when a weighted combined stream ends partway through a batch. ([#199](https://github.com/Lightning-AI/litData/issues/199))
- Keep the elastic resume plan in the checkpoints that follow a change of ranks, workers or batch size, so that the next restart does not repeat or skip samples. ([#1042](https://github.com/Lightning-AI/litData/issues/1042))

## [0.2.79] - 2026-12-14

### Added

- Native Rust storage and acceleration engine (`_litdata_rs`, built with PyO3/maturin for Python 3.10–3.14 and free-threaded Python 3.14t) providing GIL-free chunk reading, writing, decompression, and JPEG decoding. ([#993](https://github.com/Lightning-AI/litData/pull/993))
- LDV2 columnar storage engine (`litdata.ldv2`) with immutable MVCC `DatasetRepo` / `Branch` / `Snapshot` / `Tag` handles, zero-copy DLPack v0.8/v1.0 export (`Ldv2OwnedBuffer`, `Ldv2DlpackView`), copy-on-write CRUD (`update`, `delete`, `upsert`, `compact`, full atomic `branch.transaction()` with schema widening, `allow_new_columns=True`, rewrite/callable support, and `ColumnExpr` inside `on=` patches, sparse overlays, Roaring deletion vectors), idempotent `open_or_create_dataset()` / empty-repo `DatasetRepo.create()` / `create_branch(..., exist_ok=True)` / `create_tag(..., exist_ok=True, force=True)` / `create_view(..., exist_ok=True)` (including empty 0-row repo view registration), auto-refreshing Roaring `DatasetView` (`branch.view(..., columns=...)`, `DatasetView.select(...)`, `branch.refresh_views()`), and cgroup/topology AutoTuner. ([#994](https://github.com/Lightning-AI/litData/pull/994), [#995](https://github.com/Lightning-AI/litData/pull/995), [#996](https://github.com/Lightning-AI/litData/pull/996), [#997](https://github.com/Lightning-AI/litData/pull/997), [#999](https://github.com/Lightning-AI/litData/pull/999), [#1002](https://github.com/Lightning-AI/litData/pull/1002), [#1003](https://github.com/Lightning-AI/litData/pull/1003), [#1004](https://github.com/Lightning-AI/litData/pull/1004), [#1008](https://github.com/Lightning-AI/litData/pull/1008))
- Streaming GPU & vision accelerations: mmap `ShardCatalog` / `CacheSharedState`, preallocated pinned batch ring, async CUDA H2D prefetch, and fused libjpeg-turbo decoder. ([#991](https://github.com/Lightning-AI/litData/pull/991), [#992](https://github.com/Lightning-AI/litData/pull/992))
- GRPO/RL `Pipeline` upgrades: group-unit `MixReplayOp`, `Pipeline.batch_groups()` / `BatchGroupsOp`, contiguous multi-lane `group_repeat(G)`, weighted `DynamicMixtureController.sync_distributed()`, `dataset_kwargs`/`item_loader` forwarding, `align_lanes=True` + DDP lane-skew warnings in `Pipeline.explain()`, `dynamic_mixture()` controller-replacement warning, O(log N) SumTree prioritized `ReplayBuffer` with priority-consistent eviction, optional `key_field` deduplication, and `update_priorities()`, and JSON / PyTorch 2.6+ `torch.load(..., weights_only=True)`-safe `Pipeline.state_dict()` and standalone `ReplayBuffer.state_dict()` with priority- and key-preserving `merge_replay_buffer_states()`. ([#1003](https://github.com/Lightning-AI/litData/pull/1003), [#1004](https://github.com/Lightning-AI/litData/pull/1004), [#1005](https://github.com/Lightning-AI/litData/pull/1005), [#1007](https://github.com/Lightning-AI/litData/pull/1007), [#1008](https://github.com/Lightning-AI/litData/pull/1008), [#1009](https://github.com/Lightning-AI/litData/pull/1009))
- PEP 561 `py.typed` marker for downstream type checkers. ([#1001](https://github.com/Lightning-AI/litData/pull/1001))

### Changed

- Move `torchvision` and `tifffile` out of unconditional base dependencies into optional extras (`litdata[vision]` and `litdata[extras]`) to avoid unwanted `torch` upgrades or ABI mismatches in pre-baked CUDA/RL containers. ([#1005](https://github.com/Lightning-AI/litData/pull/1005))
- Loosen `lightning-sdk` pin in `[extras]` (`>=2026.2.6`) and support both legacy `lightning_sdk.lightning_cloud` and v2 (`lightning-sdk >= 2026.12`) `lightning_sdk._api` / `Job.run` APIs in `litdata.streaming.resolver`. ([#1008](https://github.com/Lightning-AI/litData/pull/1008))
- Reorganize repository documentation into `docs/guides/`. ([#998](https://github.com/Lightning-AI/litData/pull/998))

## [0.2.78] - 2026-12-09

### Added

- Native threaded `StreamingDataLoader` backend (`backend="thread"` / `"auto"`, auto-enabled on free-threaded Python 3.13t/3.14t) with shared chunk plans, fast numeric collation, deterministic round-robin draining, `persistent_workers=True`, and mid-epoch checkpoint resume. ([#988](https://github.com/Lightning-AI/litData/pull/988))
- Size-gated `/dev/shm` batch coalescing (`shm_coalesce="auto"`, default on Linux process workers) plus optional lock-free zero-copy `iceoryx2` shared-memory IPC (`ipc_backend="iceoryx2"`, `iceoryx2_zero_copy=True`, and `Iceoryx2RolloutChannel`). ([#988](https://github.com/Lightning-AI/litData/pull/988))
- Fixed logical-lane elastic determinism (`LogicalLanePlan`, `ElasticLaneScheduler`, `LaneCursor`) with lazy O(N_chunks) indexing, O(L) checkpoint state, and bit-for-bit duplicate/skip-free resume across arbitrary `world_size` / `num_workers` resizes. ([#988](https://github.com/Lightning-AI/litData/pull/988))
- Composable stateful `Pipeline` (`litdata.Pipeline` / `litdata.pipeline`) for Pretraining and RL with parallel `map` + deterministic `ReorderBuffer`, `filter`, `tokenize`, `pack` (`wrap` / `first_fit` / `best_fit`, FlashAttention `cu_seqlens` / `position_ids`), `shuffle`, `ensure_mixture`, `group_repeat`, `dynamic_mixture` / `DynamicMixtureController`, and `mix_replay` / `ReplayBuffer`. ([#988](https://github.com/Lightning-AI/litData/pull/988))
- PyTorch-style `WeightScheduler` family (`MultiStepWeightScheduler`, `LinearWeightScheduler`, `CosineAnnealingWeightScheduler`, `CooldownWeightScheduler`, `LambdaWeightScheduler`, `SequentialWeightScheduler`, `LossAdaptiveWeightScheduler`) and `WeightSchedule` with token-aware weighting (`weight_mode="tokens"`), O(1) `CounterPRNG` resume, named dict datasets/weights, cross-process live weight updates, and per-dataset exhaustion policies (`stop` / `repeat` / `reshuffle_on_repeat` / `redistribute`). ([#988](https://github.com/Lightning-AI/litData/pull/988))

### Changed

- Re-export `Pipeline` from top-level `litdata` alongside `StreamingDataset`, `CombinedStreamingDataset`, `StreamingDataLoader`, and `WeightScheduler`.

### Fixed

- Avoid full-chunk reads in non-mmap `PyTreeLoader` via lock-free `os.pread` probing, cached framed headers, bounded LRU offset tables, and direct Arrow buffer access; hoist worker chunk assignment from O(C×W²) to O(C+W) with stat-validated index caching and `gc.freeze()` around fork. ([#988](https://github.com/Lightning-AI/litData/pull/988))

## [0.2.77] - 2026-12-01

### Security

- Disable pickle deserialization by default, including for pickle-backed graphs. Pass `allow_pickle=True` only for trusted datasets. ([#979](https://github.com/Lightning-AI/litData/pull/979))
- Keep index and raw-file paths within their local dataset or cache directory. ([#980](https://github.com/Lightning-AI/litData/pull/980))

### Fixed

- Fix `len(StreamingDataLoader)` undercounting per-worker partial batches with whole-chunk window shuffling. ([#939](https://github.com/Lightning-AI/litData/pull/939))
- Include requirement files in source distributions so wheels built from them provide `litdata[extras]`. ([#951](https://github.com/Lightning-AI/litData/pull/951))

## [0.2.76] - 2026-09-30

### Added

- GPU-local CPU affinity and optional NUMA memory binding helpers for ranks and DataLoader workers. ([#932](https://github.com/Lightning-AI/litData/pull/932))
- Opt-in NFS direct reads for temporal windows with `window_direct_io=True`, plus reusable Python and experimental native-loader helpers. Direct reads bypass the client page cache; the native launcher requires a C compiler. ([#934](https://github.com/Lightning-AI/litData/pull/934))

- `Downloader.adownload_bytes` supports validated async range reads, with native S3/R2 requests and direct local slices. Added `StreamingDataset.read_window` / `aread_window` and `TemporalArrayLoader` for built-in field/window selection, grouped array records, and index-only frame counts through the normal optimize workflow.

### Changed

- Declare PyTorch 2.4.0 as the minimum supported version. ([#909](https://github.com/Lightning-AI/litData/pull/909))
- Remove the PyArrow upper version bound from optional dependencies. ([#929](https://github.com/Lightning-AI/litData/pull/929))

### Fixed

- Preserve mounted storage paths and use exact, unbuffered local range reads for temporal windows. ([#931](https://github.com/Lightning-AI/litData/pull/931))
- Honor `index_path` for local dataset directories. ([#917](https://github.com/Lightning-AI/litData/pull/917))
- Preserve output prefixes when deriving checkpoint filenames. ([#926](https://github.com/Lightning-AI/litData/pull/926))
- Reset wrapper sample and cycle counters with `reset_state_dict` and avoid mutating restored checkpoint counters. ([#928](https://github.com/Lightning-AI/litData/pull/928))
- Refresh temporary credentials against their reported expiry and send S3 reads to the bucket's reported endpoint and region. ([#906](https://github.com/Lightning-AI/litData/pull/906), [#904](https://github.com/Lightning-AI/litData/pull/904))

- Temporal window reads on local and parallel POSIX filesystems reuse bounded chunk mappings and prefetch selected ranges, preserving owned outputs and safe concurrent mapping lifetimes.
- S3/R2 range reads close SDK response bodies on success and failure and reject truncated responses.
- Resumed optimize workers with no remaining inputs preserve their checkpoint's schema and compression metadata, so index merging also succeeds when a worker completed before interruption.
- R2 clients default to the `auto` signing region independently of ambient AWS configuration, and custom client/session options no longer reuse an incompatible cached SDK client. Temporary credentials remain shared across clients.

## [0.2.75] - 2026-09-01

### Fixed

- Shuffled JPEG (and other per-item media) streaming no longer re-decodes the same image ~16×. Auto-windowing stays on for cheap leaves (text, ints, small tensors); JPEG / image / audio / video use ``batch_decode=1`` so ImageNet-style epochs keep full decode speed. ([#899](https://github.com/Lightning-AI/litData/pull/899))

## [0.2.74] - 2026-09-01

### Added

- Stream Hugging Face Hub datasets with ``StreamingDataset("hf://...")``. Indexes on first open and reuses the cache. ([#897](https://github.com/Lightning-AI/litData/pull/897))
- ``optimize_hf`` converts a Hub dataset into LitData chunks for faster training. Later calls reuse ``output_dir`` if it is already optimized. ([#897](https://github.com/Lightning-AI/litData/pull/897))

## [0.2.73] - 2026-08-31

### Changed

- `optimize` / `map` no longer pickle the full input list into every spawned worker. ([#890](https://github.com/Lightning-AI/litData/pull/890))

### Fixed

- Multi-node `optimize(mode="append")` no longer repeats existing chunks once per node in the merged `index.json`. ([#866](https://github.com/Lightning-AI/litData/pull/866))
- Restore PyTorch's process-global DataLoader worker loop after VizTracer/cProfile setup, so a later loader in the same process does not inherit LitData's profiling worker. ([#893](https://github.com/Lightning-AI/litData/pull/893))

## [0.2.72] - 2026-08-24

### Fixed

- Temporary S3/R2 credential refresh no longer kills a run on a single control-plane blip. The `/v1/auth/login` POST is now retried (urllib3 excludes POST from its default `allowed_methods`, so it never was), a failed refresh keeps serving the current credentials and retries on a timer instead of re-requesting on every read, refreshes are jittered per process so forked DataLoader workers stop stampeding, and the default refresh interval moved from 55 to 45 minutes to leave a usable grace period inside the 1 hour credential TTL. Creating the first client now waits out a control-plane outage instead of failing the job, while missing configuration, rejected credentials and local errors such as a bad `storage_options` key still fail immediately. Also fixes `_CustomRetryAdapter` never applying its default request timeout, because `requests` always passes `timeout` explicitly as `None`, and declares the `urllib3 >=1.26` floor that `streaming/client.py` has always needed for its direct `Retry` import. ([#891](https://github.com/Lightning-AI/litData/pull/891))
- `NumpySerializer` / `NoHeaderNumpySerializer` copy on deserialize, so arrays are writable (`np.frombuffer` returns a read-only view, which made `torch.from_numpy` warn on every collate) and no longer alias an mmap the cache can unmap underneath them. ([#887](https://github.com/Lightning-AI/litData/pull/887))

## [0.2.71] - 2026-08-15

### Added

- `StreamingDataLoader(..., profile_cprofile=True)` writes stdlib cProfile stats for the main process and worker 0 (`cprofile_main.prof` / `cprofile_worker0.prof` plus `.txt` summaries). No extra dependency. Cannot be combined with `profile_batches` (viztracer). ([#885](https://github.com/Lightning-AI/litData/pull/885))

### Fixed

- Prefetch accepts `numpy.int64` chunk indexes from shuffle (they were dropped by `isinstance(..., int)`), so force-download stays a last resort after `_FORCE_DOWNLOAD_TIME`. Concurrent `os.replace` of the same chunk is a no-op when the destination already exists.
- Multi-node `FullShuffle` epoch ≥ 2 keeps each node's unique chunk set when that shard fits in `max_cache_size` (in-chunk permute is seeded by the global chunk id). If it does not fit, chunks are re-scheduled across nodes. ([#886](https://github.com/Lightning-AI/litData/pull/886))

### Changed

- Faster pytree flatten on the writer hot path: skip typing-generic `isinstance` and PIL JPEG probes on non-list/tuple nodes, skip namedtuple/JPEG probes on scalar leaves, and call `_get_node_type` once per node. After the first sample, `BinaryWriter` walks `tree_leaves` (non-generator collect) instead of rebuilding a `TreeSpec`, caches per-leaf byte sizes, and packs the size header with `struct` instead of NumPy. When every leaf has a fixed size (int/float/bool), later samples reuse a cached size header and write into one buffer. `BooleanSerializer` advertises `size = 1`. Reader offset pairs and size headers use `struct` instead of NumPy.
- Remote→local streaming: cap in-flight chunk GETs with `LITDATA_ASYNC_DOWNLOAD_CONCURRENCY` (default 8), drain the prefetch queue up to gather width when slots are free, signal file-ready with `Event.set` after the downloader's atomic `os.replace` (decompress publishes the readable `.bin`), and `posix_fadvise(WILLNEED)` downloaded cache files from the prefetch thread (mmap stays on the reader thread).
- `StreamingDataset` / `Cache` `max_cache_size`: `None` uses 75% of free disk (leave ≥50GB when possible). `"100G"` / `"50GB"` pins bytes; `0.90` (or `MAX_CACHE_SIZE=0.90`) uses that fraction of currently free space. ([#886](https://github.com/Lightning-AI/litData/pull/886))

## [0.2.70] - 2026-08-15

### Added

- Introduced `CHANGELOG.md` to track changes across releases ([#733](https://github.com/lightning-ai/litdata/pull/733))
- Elastic mid-epoch resume for `StreamingDataset` ([#878](https://github.com/Lightning-AI/litData/pull/878)): same-topology pause/resume keeps the existing shuffler assignment. Changing `num_workers` or `world_size` restripes the remaining `sample_in_epoch` suffix (no duplicates). Combined/Parallel datasets resume only with the same topology. `force_override_state_dict` does not override worker count.
- Add environment variable `LITDATA_DISABLE_VERSION_CHECK` to disable PyPI version check ([#737](https://github.com/Lightning-AI/litData/pull/737)). The upgrade tip is **off by default**; set `LITDATA_CHECK_UPDATES=1` to enable it.
- In-place POSIX reads (mmap + `posix_fadvise`) are **automatic** for local / Vast / NFS datasets. Object URLs (`s3://`) still GET compacted chunks. Disable with `LITDATA_POSIX_FAST=0`. `WindowShuffle` is used on parallel filesystems (or `LITDATA_POSIX_FAST=1`); local disks keep `FullShuffle`. `WILLNEED` and `num_workers` are capped from `MemAvailable` (`LITDATA_POSIX_MAX_WORKERS`, `LITDATA_POSIX_WILLNEED`). ([#876](https://github.com/Lightning-AI/litData/pull/876))
- Leveled pipeline tracing: `enable_tracer(level="batch"|"chunk"|"sample"|"debug")` or `categories=["download", "read", "delete"]`. Events use stable names (`download`, `read`, `delete`, `batch`, `sample`) with indexes in args so Perfetto groups download vs read vs delete. Convert with [Lightning-AI/litracer](https://github.com/Lightning-AI/litracer) (`--quiet --validate --cat`).
- `ChunkWaitTimeoutError` when a chunk does not appear within `MAX_WAIT_TIME` (still a `FileNotFoundError` subclass).
- Media serializers for video (torchcodec), audio (torchcodec ``AudioDecoder``), mesh, PDF, and NIfTI. Video/audio default to lazy decoders. Use `decode="all"` / `decode="samples"` to materialize tensors. `VideoSerializer(device="cuda")` is forced to CPU in DataLoader and optimize workers.
- `list_media_folder` / `iter_webdataset_tar` for class-folder trees (`root/class/file`) and WebDataset tars.
- `Graph` / `graph` serializer: pack PyG `Data.to_dict()` / `HeteroData.to_dict()` tensors (plus a small store tree). Reconstruct with `Data.from_dict` / `HeteroData.from_dict` when torch-geometric is installed. `StreamingDataLoader` defaults to `litdata_collate` (graphs → `Batch.from_data_list`, other samples → `default_collate`). NetworkX uses `graph:pickle`.
- `complete_dataset` / `is_complete_dataset` merge `{rank}.index.json` shards. `StreamingDataset` also tries this (and auto-indexes a parquet folder) when `index.json` is missing.
- `StreamingDataset.subset(indices)` for an index/slice view (same ROI logic as `train_test_split`).
- Typed media wrappers matching serializers (`Text`, `Audio`, `Video`, `Image`, `Jpeg`, `JpegArray`, `Pil`, `Tiff`, `File`, `Mesh`, `Pdf`, `Nifti`, `Tensor`, `Graph`) so `optimize` can tell a filepath from a caption. `Tensor(array=)` is a pytree leaf for `TensorSerializer` / `NoHeaderTensorSerializer`; 1-D tensors expose `.shape` for `TokensLoader.encode_data`. Native payloads: `Audio(array=, sampling_rate=)`, `Image(array=, quality=95, format="jpeg")`, `Video(array=, fps=)`, `Mesh(mesh=)`, `Pdf(pdf=)`, `Nifti(array=, affine=)`. Audio/Video also re-encode torchcodec decoders via `_hf_encoded` / `_litdata_encoded`. Image encode downcasts arrays and keeps the PIL native format. Decode is **bytes → tensor** via torchvision (no PIL). EXIF orientation uses PIL only when a JPEG APP1 Exif marker is present. Bare `*.jpg` / `*.png` paths are claimed by `ImageSerializer` so `optimize` can return tensors. Audio decoders support `audio["array"]` / `audio["sampling_rate"]`.
- `ParquetReader` / `ParquetLoader` column projection. `ParquetReader` also takes PyArrow `filters` and reshard by row group instead of loading each file. Low-memory `ParquetLoader` returns a row from the Arrow table (no Polars copy of the row group).

### Changed

- Faster `BinaryWriter` / `BinaryReader` hot path: shallow-copy serializers, cache per-leaf serializers after the first sample, assemble chunks into a pre-sized buffer, and deserialize mmap slices without an extra `bytes()` copy per leaf.
- `optimize`/`map` default to `keep_data_ordered=False` (shared per-node queue) ([#880](https://github.com/Lightning-AI/litData/pull/880)). `use_checkpoint` and `align_chunking` still force ordered slices. The ready queue carries item indexes (workers already have the item list). Prefetch is capped by slots and `LITDATA_PREFETCH_BYTES` (default 512MB). Node upload queues are bounded. The parent polls worker queues once per second. Start method stays `spawn`. Remote input downloads use the streaming `Downloader` (`adownload_file` + `asyncio.gather` / obstore when usable) instead of sync `fs_provider.download_file`. Tune with `LITDATA_OPTIMIZE_DOWNLOAD_BATCH` and `LITDATA_OPTIMIZE_DOWNLOAD_CONCURRENCY`. Remote uploads use the same async downloader path (`aupload_file` / `LITDATA_OPTIMIZE_UPLOAD_BATCH`); local `output_dir` still copies or write-through. Download concurrency scales with workers/CPU and backs off when disk is low. Local `output_dir` writes chunks in place (no cache→output copy). Unordered `optimize` can split transform vs write (`LITDATA_OPTIMIZE_SPLIT_WRITERS=1`, 1–2 chunk writers).
- `optimize`/`map` with `keep_data_ordered=False` shards work **per node**, then all workers on that node pull from one bounded queue. Download / upload / remove run as **node-level threads** (writers stay processes). Same-process I/O uses ``queue.Queue``; ``multiprocessing.Queue`` is only used at the writer process boundary. Direct `s3://` / `gs://` / `r2://` item paths and Studio `lightning_storage` URLs are downloaded instead of skipped. Studio FUSE mounts are not ``stat``/``listdir``'d for path detection or file-size packing.
- Tracer log timestamps are Chrome/Perfetto microseconds (`created * 1e6`). `enable_tracer(log_file=...)` selects the Litracer input file. Close the last `read` span when a worker finishes so Litracer B/E pairs match. Tracer calls are no-ops when tracing is off. Litracer writes gzip Chrome JSON (`.json.gz`) by default; Perfetto and `chrome://tracing` both open it.
- Optimize checkpoints write `checkpoint-{rank}.json` with `inputs_done`, `samples_written`, and `next_chunk_index`.
- Stream zstd decompress and obstore `adownload_file` to disk for S3/R2/Azure.

### Removed

### Fixed

- Fix async S3/R2 chunk prefetch crashing the prepare thread when `storage_options` contains LitData metadata (`data_connection_id`) or client-only keys (`endpoint_url`). The wait loop now surfaces that crash immediately instead of timing out as `FileNotFoundError`. Prepare-thread deaths print a traceback to stderr and emit a one-line Litracer instant event (`ph: I`) instead of a multi-line `logger.exception` that breaks `litdata_debug.log`.
- Fix multi-worker `StreamingDataLoader` `FileNotFoundError` on `s3://` datasets: obstore's tokio runtime is not fork-safe, so `index.json` is fetched with boto3 in the parent and workers lazy-init a fresh obstore store. If the parent already started obstore, workers fall back to boto3 instead of hanging until the chunk wait times out.
- Cloud `optimize`/`map` uploads re-raise instead of printing and continuing (which could delete the local file after a failed upload).
- Reject `azure://` / other non-s3-gs-r2 URLs as `optimize`/`map` output with a clear error (streaming those schemes for **read** is unchanged).
- Checkpoint resume no longer adds sample counts onto the chunk file index.
- TokensLoader copies each token block off the memmap before DataLoader IPC so unmapping the previous chunk cannot SIGSEGV workers ([#876](https://github.com/Lightning-AI/litData/pull/876)).

## [0.2.58] - 2025-10-07

## [0.2.57] - 2025-10-06

## [0.2.56] - 2025-09-23

## [0.2.55] - 2025-09-19

## [0.2.54] - 2025-09-10

## [0.2.53] - 2025-09-09

## [0.2.52] - 2025-08-12

## [0.2.51] - 2025-07-29

## [0.2.50] - 2025-06-27

## [0.2.49] - 2025-06-04

## [0.2.48] - 2025-05-24

## [0.2.47] - 2025-05-13

## [0.2.46] - 2025-05-03

## [0.2.45] - 2025-04-14

## [0.2.44] - 2025-03-26

## [0.2.43] - 2025-03-25

## [0.2.42] (yanked) - 2025-03-11

## [0.2.41] - 2025-03-07

## [0.2.40] - 2025-03-04

## [0.2.39] - 2025-02-14

## [0.2.38] - 2025-02-06

## [0.2.37] - 2025-01-22

## [0.2.36] - 2025-01-14

## [0.2.35] - 2025-01-14

## [0.2.34] - 2024-12-04

## [0.2.33] - 2024-11-29

## [0.2.32] - 2024-11-27

## [0.2.31] - 2024-11-21

## [0.2.30] - 2024-11-05

## [0.2.29] - 2024-09-26

## [0.2.28] - 2024-09-19

## [0.2.27] (yanked) - 2024-09-19

## [0.2.26] - 2024-09-03

## [0.2.25] - 2024-08-28

## [0.2.24] - 2024-08-14

## [0.2.23] - 2024-08-07

## [0.2.22] - 2024-08-05

## [0.2.21] - 2024-08-01

## [0.2.20] - 2024-08-01

## [0.2.19] - 2024-07-30

## [0.2.18] - 2024-07-24

## [0.2.17] - 2024-07-22

## [0.2.16] - 2024-07-11

## [0.2.15] - 2024-07-05

## [0.2.14] - 2024-06-27

## [0.2.13] - 2024-06-27

## [0.2.12] - 2024-06-17

## [0.2.11] - 2024-06-14

## [0.2.10] - 2024-06-13

## [0.2.9] - 2024-06-12

## [0.2.8] - 2024-06-03

## [0.2.7] - 2024-05-24

## [0.2.6] - 2024-05-07

## [0.2.5] - 2024-04-24

## [0.2.4] - 2024-04-24

## [0.2.3] - 2024-04-03

## [0.2.2] - 2024-03-08

## [0.2.1] - 2024-03-05

## [0.2.0] - 2024-02-26

## [0.2.0rc2] (pre-release) - 2024-02-26

## [0.2.0rc1] (pre-release) - 2024-02-24

## [0.2.0rc0] (pre-release) - 2024-02-23
