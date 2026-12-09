---
paths:
  - "src/litdata/streaming/**"
  - "src/litdata/pipeline/**"
  - "src/litdata/raw/**"
---

# Streaming, Pipeline, and Raw I/O invariants

## Security

- Keep `allow_pickle=False` by default on `StreamingDataset` and serializers (including pickle-backed graph metadata). Never silently fall back to `pickle.loads`.
- Keep chunk, index, and cache paths confined to their root directory using resolved realpath prefix checks — untrusted `index.json` filenames must not traverse outside `cache_dir` or `input_dir`.

## Chunk lifetime & eviction

- Never let dynamic cache-budget capping shrink live `max_pre_download` below `2` when chunk deletion is enabled; `1` deadlocks download vs. delete.
- Chunk deletion is shared across same-node workers and protected by `skip_chunk_indexes_deletion` (static skip list, must also hold on resume), `.cnt` refcounts + `FileLock`, and deferred deletion after the next item loads (to avoid mmap segfaults).
- On Windows, close file/mmap handles before `os.remove` or `os.replace`, and retry transient `PermissionError` via `_open_chunk_file`.
- `PrepareChunksThread` teardown must not block on stuck asyncio default-executor threads (`shutdown(wait=False)`).

## Fork, thread, and IPC safety

- **Obstore + fork:** Never initialize an obstore S3 client in the parent process before workers fork; drop `_store` / `_client` in `__getstate__`.
- **ParquetLoader + fork:** Polars deadlocks under `fork` with `num_workers > 0`. Enforce `spawn`/`forkserver` under `backend="process"`, or use `backend="thread"`.
- **Threaded backend (`backend="thread"` / `"auto"`):** `backend="auto"` selects threads only when `sys._is_gil_enabled() is False` (free-threaded Python 3.13t/3.14t). Thread workers share chunk mmaps and use thread-local `_WorkerEnv` (`set_thread_worker_env`), never process-global worker state.
- **Process IPC (`shm_coalesce="auto"`, `ipc_backend`):** SHM coalescing packs multi-leaf batches into one `/dev/shm` segment; `iceoryx2` is an optional dependency gated by `is_iceoryx2_available()`. Never require `iceoryx2` or `msgpack` at import time.
- **Raw streaming (`src/litdata/raw/`):** Preserve PID-guarded `LoopRunner` / downloader caches, allowlisted `__getstate__`, atomic `tmp + os.replace` cache and `index.json.zstd` publishes, and batch-level `download_timeout` cancellation of poisoned `_inflight` futures.

## Elastic determinism & live weights

- `LogicalLanePlan` (`streaming/elastic.py`) and `Pipeline` (`pipeline/`) must produce identical per-lane streams regardless of `world_size` or `num_workers` so checkpoints stay O(L) and resizes have 0 duplicates and 0 skips.
- `CombinedStreamingDataset.set_weights()` must propagate across both thread workers and process workers (lock-free seqlock POSIX SHM `_CrossProcessWeightBuffer`), and `WeightScheduler` state must round-trip automatically inside `state_dict()` / `load_state_dict()` and elastic checkpoint merges.
- Two dataloaders exist: `CacheDataLoader` (write/cache path) and `StreamingDataLoader` (read path). Do not cross-wire them.
