# Testing LitData

Framework: **pytest** (`requirements/test.txt`). Config in `pyproject.toml [tool.pytest.ini_options]`.

## Running tests

```bash
# Single test (the fast dev loop)
pytest tests/streaming/test_dataset.py::test_name -v --capture=no

# A whole file / dir
pytest tests/streaming/ -v

# How CI runs it (authoritative): the whole suite in one xdist run (-n 2 on macOS)
pytest tests -n 4 --cov=litdata --durations=25 --timeout=120 --timeout-method=thread --capture=no --verbose
```

Tests are safe under `-n > 1`: the autouse `isolated_cache_dirs` fixture gives every test its own cache dirs, so parallel workers cannot delete each other's chunks.

The `Makefile test` target is stale (`--flake8` flag, points at `src`) — use the pytest commands above.

### Pytest config gotchas (`pyproject.toml`)

- `addopts` includes `--doctest-modules` → **docstrings in `src/` are collected as tests**; a malformed docstring example fails CI.
- `--strict-markers` → only registered markers allowed: `asyncio` (coroutine tests), `cloud` (real cloud integration tests, not in the standard matrix), and `timeout` (per-test `pytest-timeout` override).
- `filterwarnings = ["error::FutureWarning"]` → **FutureWarnings are hard errors.**
- `xfail_strict = true` → an `xfail` that unexpectedly passes fails the suite.

## Test layout

Tests mirror `src/litdata/`: `src/litdata/streaming/dataset.py` → `tests/streaming/test_dataset.py`. Directories: `tests/streaming/`, `tests/ldv2/`, `tests/conformance/ldv2/`, `tests/pipeline/`, `tests/processing/`, `tests/utilities/`, `tests/raw/`, plus top-level `tests/test_cli.py`, `test_debugger.py`, `test_helper.py`, `test_imports.py`, `test_requirements.py`. Key streaming/v2/pipeline suites include `tests/ldv2/` (Rust engine, versioning, branching, sidecars, GC, format="v2" parity), `tests/conformance/ldv2/` (independent pure-Python wire conformance), `tests/pipeline/` (`Pipeline`, `PackOp`, `GroupRepeatOp`, `ReplayBuffer`, elastic checkpoints), `tests/streaming/test_threaded_dataloader.py`, `tests/streaming/test_weight_scheduler.py`, `tests/streaming/test_elastic_*.py`, and `tests/streaming/test_ipc_iceoryx2.py`. Every dir has `__init__.py`; cross-test helpers import as a package (`from tests.streaming.utils import filter_lock_files`).

Template (from `CONTRIBUTING.md`):

```python
def test_explain_what_is_being_tested(tmpdir):
    """One-line description of what/why."""
    cache_dir = os.path.join(tmpdir, "cache_dir")
    assert ...
```

## Gating tests — there is NO `RunIf` helper

`CONTRIBUTING.md` shows a `@RunIf(min_cuda_gpus=1)` template copied from PyTorch Lightning, but **no `RunIf` class exists in this repo.** Gate tests with `pytest.mark.skipif` and `_*_AVAILABLE` `RequirementCache` constants from `litdata.constants` (or `is_iceoryx2_available()` from `litdata.streaming.ipc_iceoryx2`):

```python
from litdata.constants import _ZSTD_AVAILABLE, _PIL_AVAILABLE

# optional dependency, at param level
pytest.param("zstd", marks=pytest.mark.skipif(not _ZSTD_AVAILABLE, reason="Requires: ['zstd']"))

# at function level
@pytest.mark.skipif(not _PIL_AVAILABLE or sys.platform == "win32", reason="Requires: ['pil']")

# OS gating
@pytest.mark.skipif(sys.platform == "win32", reason="Not tested on windows")
```

Available flags: `_ZSTD_AVAILABLE`, `_BOTO3_AVAILABLE`, `_FSSPEC_AVAILABLE`, `_CRYPTOGRAPHY_AVAILABLE`, `_GOOGLE_STORAGE_AVAILABLE`, `_AZURE_STORAGE_AVAILABLE`, `_POLARS_AVAILABLE`, `_PYARROW_AVAILABLE`, `_PIL_AVAILABLE`, `_TORCH_VISION_AVAILABLE`, `_AV_AVAILABLE`, `_OBSTORE_AVAILABLE`, `_HF_HUB_AVAILABLE`, `_LIGHTNING_SDK_AVAILABLE`, `_VIZ_TRACKER_AVAILABLE`, plus `is_iceoryx2_available()` for `iceoryx2` + `msgpack`.

## Mocking cloud — no moto / mock_aws

Two techniques:

1. **Fake modules injected into `sys.modules`** via `monkeypatch.setitem`, provided as `conftest.py` fixtures: `google_mock`, `fsspec_mock`, `obstore_mock`, `azure_mock`, `lightning_cloud_mock` (sets `rest_client.LightningClient = Mock()`), `lightning_sdk_mock`, `huggingface_hub_mock`, `huggingface_hub_fs_mock` (full fake `HfFileSystem` backed by local parquet), `fsspec_pq_mock`.
2. **`monkeypatch.setattr` on the module's `boto3`/`botocore`** for S3 — e.g. `tests/streaming/test_client.py` patches `client.boto3`/`client.botocore` with `MagicMock()`. `boto3` is a hard dep, so it is stubbed rather than uninstalled.

Use stdlib `unittest.mock` (`Mock`, `MagicMock`, `patch`) + the pytest `monkeypatch` fixture.

## Useful fixtures (`tests/conftest.py`)

- **Autouse/session:** `teardown_process_group` (destroys `torch.distributed` group), `short_dataloader_worker_join_on_macos` (macOS only: lowers torch's `MP_STATUS_CHECK_INTERVAL` to 0.5s so `torch_shm_manager` shutdown does not stall 5s per worker), `_thread_police` (fails a test leaking a non-daemon thread — special-cases `PrepareChunksThread`, `QueueFeederThread`, `pytest_timeout`).
- **Autouse/per-test:** `isolated_cache_dirs` (points `LITDATA_CACHE_DIR`, `DATA_OPTIMIZER_CACHE_FOLDER`, and `DATA_OPTIMIZER_DATA_CACHE_FOLDER` at a per-test temp dir and unsets `LITDATA_HF_CACHE_DIR`; delete the env var with `monkeypatch.delenv` to test defaults), `restore_multiprocessing_start_method` (resets the start method forced by `optimize()`/`map()`), `disable_signals` (no-ops `signal.signal`).
- **Data:** `mosaic_mds_index_data`, `prepare_combined_dataset` (two on-disk 50-item `Cache` datasets), `combined_dataset` (a `CombinedStreamingDataset`), `pq_data`, `write_pq_data` (5 polars parquet files).

Local idioms: most files define `seed_everything(seed)`. CLI tests use `run_cli(args_list)`. `tests/streaming/utils.py` provides `filter_lock_files` / `get_lock_files` to assert on chunk dirs while ignoring `.lock`/`.cnt` artifacts.

## Raw streaming regressions (`tests/raw/`)

`tests/raw/test_fork_safety.py` is the correctness suite for cloud-download hardening. When changing `StreamingRawDataset` / `CacheManager` / indexer publish paths, keep or extend coverage for:

- Fork/spawn `LoopRunner` reinit + PID-guarded downloader/permit caches
- Allowlisted pickle (`__getstate__` must not ship accidental instance attrs)
- Atomic cache + `index.json.zstd` publishes (`tmp` + `os.replace`)
- Batch-level `download_timeout` hang recovery (cancel poisoned `_inflight`; retry succeeds)
- Fast path: per-item GETs stay bare when `hedge_delay=0` even if `download_timeout=120`
- Adaptive vs exact `max_concurrent_downloads` (`None` vs `int`)

`tests/raw/conftest.py` tears down the module `LoopRunner` between tests — follow that pattern for fixtures touching `_RUNNER`.

## When tests hang or flake

- Processing/worker tests spawn real subprocesses — if debugging a flake locally, run the target file serially (`-n 0`) with `--timeout=120`.
- A leaked thread → `_thread_police` `AssertionError: Test left zombie thread`. Stop background threads (`PrepareChunksThread`, threaded workers, IPC channels) cleanly. Ignore leftover `asyncio_N` daemons from async prefetch teardown (see `tests/conftest.py`).
- **Tiny `max_cache_size` + delete-when-processed timeouts** (`_wait_until_chunk_ready` / `thread.join`): usually `max_pre_download` capped to 1 or blocking `shutdown_default_executor`. See [cache-and-chunk-lifecycle.md](cache-and-chunk-lifecycle.md).
- **Windows `PermissionError` on `.bin` open** after zstd decompress: expect retry via `_open_chunk_file`; close handles before delete/rewrite.
- To force the boto3 download path in a unit test when obstore is installed: `monkeypatch.setattr(downloader_mod, "_OBSTORE_AVAILABLE", False)`.
- **Streaming S3 fork / Studio session regressions** (`tests/streaming/test_downloader.py`, `test_client.py`): keep `test_s3_index_download_does_not_start_obstore`, `test_obstore_usable_false_after_parent_init`, `test_build_obstore_s3_store_does_not_pass_data_connection_id_to_session`, and pickle tests that drop `_store` / `_client`.
- **Keyed lookup** (`tests/streaming/test_dataset_update.py`): requires `polars`.
- **Windows gap:** most MP/resolver tests `skipif(win32)`. Close mmaps before rewrite tests.
- `@pytest.mark.cloud` is registered but unused. `test_dataloader_profiling` is permanently skipped.
- **Tracer** (`tests/test_debugger.py`, `tests/streaming/test_reader.py`): one-line formatter, microsecond timestamps, level/category filtering, crash instant `ph: I` / `name: crash`.
- `spawn` / `Pipeline(runner="process")` require picklable top-level callables.
- To debug inside a worker: `from litdata.utilities.breakpoint import breakpoint; breakpoint()` (see [debugging.md](debugging.md)).
