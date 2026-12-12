---
paths:
  - "tests/**"
---

# Testing rules

- Run a targeted test with `pytest tests/path/test_file.py::test_name -v --capture=no`; CI runs `pytest tests -n 4 --cov=litdata --durations=0 --timeout=120 --capture=no --verbose`.
- Never use `@RunIf` (does not exist in this repo). Use `pytest.mark.skipif` with `_*_AVAILABLE` constants from `litdata.constants` or `is_iceoryx2_available()` from `litdata.streaming.ipc_iceoryx2`.
- Do not add `moto` or `mock_aws`. Use `tests/conftest.py` fake-module fixtures (`google_mock`, `fsspec_mock`, `obstore_mock`, `azure_mock`, `lightning_cloud_mock`, `lightning_sdk_mock`, `huggingface_hub_mock`, `huggingface_hub_fs_mock`, `fsspec_pq_mock`) and `monkeypatch` + `unittest.mock` for `boto3`/`botocore`.
- Remember `pyproject.toml` sets `filterwarnings = ["error::FutureWarning"]`, `xfail_strict = true`, and `--doctest-modules`.
- Autouse `_thread_police` fails tests that leak non-daemon threads — stop `PrepareChunksThread` / workers cleanly (close datasets/loaders/IPC channels in `finally` or context managers).
- Autouse `isolated_cache_dirs` sets `LITDATA_CACHE_DIR`, `DATA_OPTIMIZER_CACHE_FOLDER`, and `DATA_OPTIMIZER_DATA_CACHE_FOLDER` per test; use `monkeypatch.delenv(...)` when testing default cache resolution.
- When testing `StreamingRawDataset` / `CacheManager`, follow `tests/raw/conftest.py` for `_RUNNER` teardown and preserve fork-safety / hang-recovery coverage in `tests/raw/test_fork_safety.py`.
- When testing `spawn` workers or `Pipeline(runner="process")`, keep worker callables top-level and picklable.
