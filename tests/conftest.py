import contextlib
import multiprocessing
import os
import signal
import sys
import threading
from collections import OrderedDict
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch.distributed

from litdata import CombinedStreamingDataset, StreamingDataset
from litdata.constants import _POLARS_AVAILABLE
from litdata.streaming.cache import Cache
from litdata.streaming.reader import PrepareChunksThread

# Modules every dataloader worker needs. The fork server imports them once; workers forked from it start with
# them already loaded instead of importing them again.
_FORKSERVER_PRELOAD = ["torch", "torch.utils.data", "litdata"]


def _use_preloaded_forkserver() -> None:
    """Start dataloader workers from a fork server that has already imported torch and litdata.

    Where the default start method is not ``fork`` (macOS, and Linux from Python 3.14), each worker is a fresh
    interpreter that imports torch and litdata before doing any work. That costs seconds per worker and makes
    every multi-worker test slow. A fork server has the same semantics as ``spawn`` for the code under test
    (nothing is inherited from the test process, everything sent to a worker is pickled), but it pays for the
    imports once per test (see ``fresh_forkserver_per_test``). Code that asks for ``spawn`` explicitly, such as
    ``optimize()``, is unaffected.

    ``LITDATA_TEST_START_METHOD`` overrides the choice, e.g. ``spawn`` to reproduce the old behaviour or
    ``forkserver`` to try this on Linux.
    """
    method = os.environ.get("LITDATA_TEST_START_METHOD")
    if method is None:
        if multiprocessing.get_start_method() == "fork":
            return
        if "forkserver" not in multiprocessing.get_all_start_methods():
            return  # Windows only has spawn
        method = "forkserver"
    if method == "forkserver":
        multiprocessing.set_forkserver_preload(_FORKSERVER_PRELOAD)
    multiprocessing.set_start_method(method, force=True)


_use_preloaded_forkserver()


@pytest.fixture(autouse=True)
def fresh_forkserver_per_test():
    """Stop the fork server after each test, so the next test's workers come from a new one.

    A worker forked from the fork server gets the server's environment and the server's already-imported
    modules, not the test's. A server left running by an earlier test would therefore hand out workers that
    miss everything the current test set up through the environment: the isolated cache directories from
    ``isolated_cache_dirs``, flags such as ``LITDATA_TEST_FLAKY_REMOTE``, and constants litdata reads from the
    environment at import time (``MAX_WAIT_TIME``, ...). Tests would keep passing without exercising what they
    claim to. The server starts lazily with the first worker, so a test must set its environment before it
    starts workers, exactly as with ``spawn``, and tests that start no workers pay nothing.

    The server is killed rather than stopped with ``ForkServer._stop()``: that waits for the server to exit on
    its own, and it only does so once everything holding its "alive" pipe is gone. A test that leaves workers
    behind (an iterator it did not exhaust, persistent workers) would block the teardown, and on macOS
    ``torch_shm_manager`` inherits the pipe and outlives the workers, so the servers would never exit and one
    more copy of torch would stay in memory after every test.
    """
    yield
    if sys.platform == "win32":
        return  # no fork server
    # Deliberately not conditional on the current start method: ``optimize()`` switches it to ``spawn``, and
    # whether that is undone by now depends on the teardown order of the autouse fixtures.
    from multiprocessing import forkserver

    server = forkserver._forkserver
    with server._lock:
        pid, address = server._forkserver_pid, server._forkserver_address
        if pid is None:
            return
        os.close(server._forkserver_alive_fd)
        # With these cleared, ``ensure_running`` starts a new server for the next worker.
        server._forkserver_alive_fd = None
        server._forkserver_pid = None
        server._forkserver_address = None
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)
    if isinstance(address, str) and not address.startswith("\0"):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(address)  # the server's socket; abstract ones (Linux) have no file


@pytest.fixture(autouse=True, scope="session")
def teardown_process_group():
    """Ensures distributed process group gets closed before the next test runs."""
    yield
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


@pytest.fixture(autouse=True)
def _shutdown_raw_loop_runner():
    yield
    raw_dataset = sys.modules.get("litdata.raw.dataset")
    if raw_dataset is None:
        return
    runner = raw_dataset._RUNNER
    raw_dataset._shutdown_runner_before_fork()
    if runner is not None:
        runner._executor.shutdown(wait=True, cancel_futures=True)


@pytest.fixture(autouse=True)
def isolated_cache_dirs(tmp_path_factory, monkeypatch):
    """Isolate cache directories for each test to prevent cross-test interference.

    ``optimize()`` clears optimizer cache directories, while streaming and Hugging Face
    index caches live under ``get_default_cache_dir()``. Without isolation, concurrent
    tests can delete or overwrite each other's cache files.

    Use environment variables rather than module attributes so spawned worker
    processes inherit the isolated cache configuration.
    """
    root = tmp_path_factory.mktemp("litdata-cache")

    monkeypatch.setenv("LITDATA_CACHE_DIR", str(root / "chunks"))
    monkeypatch.delenv("LITDATA_HF_CACHE_DIR", raising=False)
    monkeypatch.setenv("DATA_OPTIMIZER_CACHE_FOLDER", str(root / "optimizer-chunks"))
    monkeypatch.setenv("DATA_OPTIMIZER_DATA_CACHE_FOLDER", str(root / "optimizer-data"))


@pytest.fixture(autouse=True)
def restore_multiprocessing_start_method():
    """Undo the global start method change made by ``optimize()`` / ``map()``.

    ``DataProcessor`` calls ``multiprocessing.set_start_method("spawn", force=True)``, which sticks for the rest
    of the process. Without this, every later test in the same pytest worker spawns its dataloader workers
    (re-importing torch and litdata in each one) even where the platform default is ``fork``, which makes
    multi-worker tests take seconds per worker instead of milliseconds.
    """
    start_method = multiprocessing.get_start_method(allow_none=True)
    yield
    if multiprocessing.get_start_method(allow_none=True) != start_method:
        multiprocessing.set_start_method(start_method, force=True)


@pytest.fixture(autouse=True, scope="session")
def short_dataloader_worker_join_on_macos():
    """Stop every dataloader worker from costing 5 seconds at shutdown on macOS.

    On macOS a worker that sends tensors starts ``torch_shm_manager``, which inherits the pipe the parent
    uses to detect the worker's exit and outlives the worker. ``DataLoader._shutdown_workers`` therefore
    waits its full ``join`` timeout (``MP_STATUS_CHECK_INTERVAL``, 5 seconds) for each worker, although the
    worker has already exited. This happens with plain ``torch.utils.data.DataLoader`` too. Only the parent
    process is patched; spawned workers re-import torch and keep the default.
    """
    if sys.platform != "darwin":
        yield
        return

    from torch.utils.data import _utils

    original = _utils.MP_STATUS_CHECK_INTERVAL
    _utils.MP_STATUS_CHECK_INTERVAL = 0.5
    yield
    _utils.MP_STATUS_CHECK_INTERVAL = original


@pytest.fixture(autouse=True)
def disable_signals(monkeypatch):
    monkeypatch.setattr(signal, "signal", lambda *args, **kwargs: None)


@pytest.fixture
def mosaic_mds_index_data():
    return {
        "shards": [
            {
                "column_encodings": ["int", "jpeg"],
                "column_names": ["class", "image"],
                "column_sizes": [8, None],
                "compression": "zstd",
                "format": "mds",
                "hashes": [],
                "raw_data": {"basename": "shard.00000.mds", "bytes": 125824, "hashes": {}},
                "samples": 100,
                "size_limit": 67108864,
                "version": 2,
                "zip_data": {"basename": "shard.00000.mds.zstd", "bytes": 63407, "hashes": {}},
            }
        ],
        "version": 2,
    }


@pytest.fixture(scope="session")
def prepare_combined_dataset(tmpdir_factory):
    tmpdir = tmpdir_factory.mktemp("combined_dataset")
    datasets = [str(tmpdir.join(f"dataset_{i}")) for i in range(2)]
    for dataset in datasets:
        cache = Cache(input_dir=dataset, chunk_bytes="64MB")
        for i in range(50):
            cache[i] = i
        cache.done()
        cache.merge()
    return datasets


@pytest.fixture
def combined_dataset(prepare_combined_dataset):
    dataset_1_path, dataset_2_path = prepare_combined_dataset
    dataset_1 = StreamingDataset(dataset_1_path)
    dataset_2 = StreamingDataset(dataset_2_path)
    return CombinedStreamingDataset(datasets=[dataset_1, dataset_2])


@pytest.fixture
def google_mock(monkeypatch):
    google = ModuleType("google")
    monkeypatch.setitem(sys.modules, "google", google)
    google_cloud = ModuleType("cloud")
    monkeypatch.setitem(sys.modules, "google.cloud", google_cloud)
    google_cloud_storage = ModuleType("storage")
    monkeypatch.setitem(sys.modules, "google.cloud.storage", google_cloud_storage)
    google.cloud = google_cloud
    google.cloud.storage = google_cloud_storage
    return google


@pytest.fixture
def fsspec_mock(monkeypatch):
    fsspec = ModuleType("fsspec")
    monkeypatch.setitem(sys.modules, "fsspec", fsspec)
    return fsspec


@pytest.fixture
def obstore_mock(monkeypatch):
    obstore = ModuleType("obstore")
    monkeypatch.setitem(sys.modules, "obstore", obstore)
    obstore.store = Mock()
    return obstore


@pytest.fixture
def azure_mock(monkeypatch):
    azure = ModuleType("azure")
    monkeypatch.setitem(sys.modules, "azure", azure)
    azure_storage = ModuleType("storage")
    monkeypatch.setitem(sys.modules, "azure.storage", azure_storage)
    azure_storage_blob = ModuleType("storage")
    monkeypatch.setitem(sys.modules, "azure.storage.blob", azure_storage_blob)
    azure.storage = azure_storage
    azure.storage.blob = azure_storage_blob
    return azure


@pytest.fixture
def lightning_cloud_mock(monkeypatch):
    if "lightning_sdk" not in sys.modules:
        try:
            import lightning_sdk  # noqa: F401
        except ModuleNotFoundError:
            monkeypatch.setitem(sys.modules, "lightning_sdk", ModuleType("lightning_sdk"))
    lightning_cloud = ModuleType("lightning_sdk.lightning_cloud")
    monkeypatch.setitem(sys.modules, "lightning_sdk.lightning_cloud", lightning_cloud)
    rest_client = ModuleType("rest_client")
    monkeypatch.setitem(sys.modules, "lightning_sdk.lightning_cloud.rest_client", rest_client)
    lightning_cloud.rest_client = rest_client
    rest_client.LightningClient = Mock()
    return lightning_cloud


@pytest.fixture
def lightning_sdk_mock(monkeypatch):
    lightning_sdk = ModuleType("lightning_sdk")
    monkeypatch.setitem(sys.modules, "lightning_sdk", lightning_sdk)
    return lightning_sdk


@pytest.fixture(autouse=True, scope="session")
def _thread_police():
    """Attempts stopping left-over threads to avoid test interactions.

    Adapted from PyTorch Lightning.

    """
    active_threads_before = set(threading.enumerate())
    yield
    active_threads_after = set(threading.enumerate())

    for thread in active_threads_after - active_threads_before:
        if isinstance(thread, PrepareChunksThread):
            thread.force_stop()
            continue

        stop = getattr(thread, "stop", None) or getattr(thread, "exit", None)
        if thread.daemon and callable(stop):
            # A daemon thread would anyway be stopped at the end of a program
            # We do it preemptively here to reduce the risk of interactions with other tests that run after
            stop()
            assert not thread.is_alive()
        elif thread.name == "QueueFeederThread":
            thread.join(timeout=20)
        else:
            if thread.name.startswith("pytest_timeout"):
                continue
            # asyncio.to_thread / run_in_executor default-executor workers.
            if thread.daemon and thread.name.startswith("asyncio_"):
                continue
            # Optimize node I/O / feeder threads are daemons; a failed worker can leave one.
            if thread.daemon and (
                "_io_thread_target" in thread.name
                or "(_feed_ready)" in thread.name
                or "(_feed_downloads)" in thread.name
            ):
                continue
            raise AssertionError(f"Test left zombie thread: {thread}")


# ==== fixtures for parquet ====
@pytest.fixture
def pq_data():
    return OrderedDict(
        {
            "name": ["Tom", "Jerry", "Micky", "Oggy", "Doraemon"],
            "weight": [57.9, 72.5, 53.6, 83.1, 69.4],  # (kg)
            "height": [1.56, 1.77, 1.65, 1.75, 1.63],  # (m)
        }
    )


@pytest.fixture
def write_pq_data(pq_data, tmp_path):
    if _POLARS_AVAILABLE:
        import polars as pl

        os.mkdir(os.path.join(tmp_path, "pq-dataset"))

        for i in range(5):
            df = pl.DataFrame(pq_data)
            file_path = os.path.join(tmp_path, "pq-dataset", f"tmp-{i}.parquet")
            df.write_parquet(file_path)


@pytest.fixture
def huggingface_hub_mock(monkeypatch):
    huggingface_hub = ModuleType("huggingface_hub")
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    hf_hub_download = ModuleType("hf_hub_download")
    monkeypatch.setitem(sys.modules, "huggingface_hub.hf_hub_download", hf_hub_download)
    huggingface_hub.hf_hub_download = hf_hub_download
    return huggingface_hub


@pytest.fixture
def huggingface_hub_fs_mock(monkeypatch, write_pq_data, tmp_path):
    huggingface_hub = ModuleType("huggingface_hub")
    hf_file_system = ModuleType("hf_file_system")

    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.HfFileSystem", hf_file_system)

    huggingface_hub.HfFileSystem = hf_file_system

    def mock_open(filename, mode="rb"):
        filename = filename.split("/")[-1]
        file_path = os.path.join(tmp_path, "pq-dataset", filename)
        assert os.path.exists(file_path), "file hf is trying to access, doesn't exist."
        return open(file_path, mode)

    def mock_ls(*args, **kwargs):
        files = sorted(os.listdir(os.path.join(tmp_path, "pq-dataset")))
        return [
            {
                "type": "file",
                "name": file_name,
                "size": os.path.getsize(os.path.join(tmp_path, "pq-dataset", file_name)),
            }
            for file_name in files
        ]

    def mock_hf_hub_download(repo_id, filename, cache_dir, repo_type, **kwargs):
        return os.path.join(tmp_path, "pq-dataset", os.path.basename(filename))

    hf_fs_mock = Mock()
    hf_fs_mock.ls = Mock(side_effect=mock_ls)
    hf_fs_mock.open = Mock(side_effect=mock_open)
    huggingface_hub.HfFileSystem = Mock(return_value=hf_fs_mock)
    huggingface_hub.hf_hub_download = Mock(side_effect=mock_hf_hub_download)

    return huggingface_hub


@pytest.fixture
def fsspec_pq_mock(monkeypatch, write_pq_data, tmp_path, fsspec_mock):
    def mock_open(filename, mode="rb"):
        filename = filename.split("/")[-1]
        print(f"{filename=}")
        file_path = os.path.join(tmp_path, "pq-dataset", filename)
        if mode.startswith("r"):
            assert os.path.exists(file_path), "file cloud is trying to access, doesn't exist."
        return open(file_path, mode)

    def mock_fsspec_ls(*args, **kwargs):
        file_list = []
        for file_name in os.listdir(os.path.join(tmp_path, "pq-dataset")):
            file_list.append(
                {
                    "type": "file",
                    "name": file_name,
                    "size": os.path.getsize(os.path.join(tmp_path, "pq-dataset", file_name)),
                }
            )
        return file_list

    fs_mock = Mock()
    fs_mock.ls = Mock(side_effect=mock_fsspec_ls)
    fs_mock.open = Mock(side_effect=mock_open)
    fsspec_mock.filesystem = Mock(return_value=fs_mock)

    return fsspec_mock
