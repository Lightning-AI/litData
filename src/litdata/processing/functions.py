# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import concurrent.futures
import contextlib
import inspect
import json
import multiprocessing as mp
import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING, Any, Literal
from urllib import parse

import torch

from litdata import __version__
from litdata.constants import _INDEX_FILENAME, _IS_IN_STUDIO, _SUPPORTED_PROVIDERS
from litdata.helpers import _check_version_and_prompt_upgrade
from litdata.processing.data_processor import DataChunkRecipe, DataProcessor, MapRecipe, _is_studio_fuse_path
from litdata.processing.readers import BaseReader
from litdata.processing.utilities import (
    _get_work_dir,
    construct_storage_options,
    extract_rank_and_index_from_filename,
    optimize_dns_context,
    read_index_file_content,
)
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.framed_zstd import is_in_file_compression
from litdata.streaming.fs_provider import _get_fs_provider
from litdata.streaming.item_loader import BaseItemLoader
from litdata.streaming.resolver import (
    Dir,
    _assert_dir_has_index_file,
    _assert_dir_is_empty,
    _execute,
    _has_time_template,
    _resolve_dir,
)
from litdata.utilities._pytree import tree_flatten
from litdata.utilities.encryption import Encryption
from litdata.utilities.format import _get_tqdm_iterator_if_available

if TYPE_CHECKING:
    from lightning_sdk import Machine


def _is_remote_file(path: str) -> bool:
    obj = parse.urlparse(path)
    return obj.scheme in _SUPPORTED_PROVIDERS


_V2_SUPPORTED_WRITE_PROVIDERS = ("s3", "gs", "gcs", "r2", "az", "azure", "abfs", "abfss")


def _assert_supported_write_url(output_dir: Dir, *, output_format: Literal["v1", "v2"] = "v1") -> None:
    """Validate destination URL scheme for ``optimize``/``map``."""
    if output_dir.url is None:
        return
    scheme = parse.urlparse(output_dir.url).scheme
    supported = _V2_SUPPORTED_WRITE_PROVIDERS if output_format == "v2" else _SUPPORTED_PROVIDERS
    if scheme and scheme not in supported:
        if output_format == "v2":
            hint = "Stream from hf:// with StreamingDataset or write to a local directory or supported cloud bucket."
        else:
            hint = "Stream from azure:// or hf:// with StreamingDataset after uploading via s3/gs/r2 or a local copy."
        raise ValueError(
            f"Cannot write optimized data to `{scheme}://` ({output_dir.url}). "
            f"Supported upload schemes: {', '.join(supported)}. "
            f"{hint}"
        )


def _get_indexed_paths(data: Any) -> dict[int, str]:
    flattened_item, _ = tree_flatten(data)

    return {
        index: element
        for index, element in enumerate(flattened_item)
        if isinstance(element, str)
        and (_is_remote_file(element) or _is_studio_fuse_path(element) or os.path.exists(element))
    }


def _get_input_dir(inputs: Sequence[Any]) -> str | None:
    indexed_paths = _get_indexed_paths(inputs[0])

    if len(indexed_paths) == 0:
        if len(inputs) < 2:
            return None
        # Check whether the second element has any input_path
        indexed_paths = _get_indexed_paths(inputs[1])
        if len(indexed_paths) == 0:
            return None

        # Every element should have filepaths if any contains one.
        raise ValueError(f"The provided item {inputs[0]} didn't contain any filepaths.")

    path = list(indexed_paths.values())[0]
    if _is_remote_file(path):
        return os.path.dirname(path)
    if _is_studio_fuse_path(path) or path.startswith("/teamspace") or path.startswith("\\teamspace"):
        return _teamspace_prefix(path)
    absolute_path = str(Path(path).resolve())

    if _IS_IN_STUDIO or absolute_path.startswith("/teamspace") or absolute_path.startswith("\\teamspace"):
        if "/.project" in absolute_path.replace("\\", "/"):
            return _teamspace_prefix(str(list(indexed_paths.values())[0]))
        return _teamspace_prefix(absolute_path)
    return None


def _teamspace_prefix(path: str) -> str:
    """First three ``/teamspace/...`` components, always with POSIX separators."""
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    return "/" + "/".join(parts[:3])


def _get_default_num_workers() -> int:
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return os.cpu_count() or 1


class LambdaMapRecipe(MapRecipe):
    """Recipe for `map`."""

    def __init__(
        self,
        fn: Callable[[str, Any], None],
        inputs: Sequence[Any] | StreamingDataLoader,
        storage_options: dict[str, Any] = {},
    ):
        super().__init__(storage_options)
        self._fn = fn
        self._inputs = inputs
        self._device: str | None = None

        _fn = self._fn if isinstance(self._fn, FunctionType) else self._fn.__call__  # type: ignore
        params = inspect.signature(_fn).parameters
        self._contains_device = "device" in params
        self._contains_is_last = "is_last" in params

    def __getstate__(self) -> dict[str, Any]:
        """Drop the full input sequence when pickling into spawn workers.

        The parent already shards items onto per-worker queues. Workers only need
        ``prepare_item``; keeping ``_inputs`` in the pickle would duplicate the list
        once per process.
        """
        state = self.__dict__.copy()
        state["_inputs"] = None
        return state

    def prepare_structure(self, _: str | None) -> Any:
        return self._inputs

    def prepare_item(self, item_metadata: Any, output_dir: str, is_last: bool) -> None:
        if self._contains_device and self._device is None:
            self._find_device()

        kwargs: dict[str, Any] = {}

        if self._contains_device:
            kwargs["device"] = self._device

        if self._contains_is_last:
            kwargs["is_last"] = is_last

        if isinstance(self._fn, (FunctionType, partial)):
            self._fn(item_metadata, output_dir, **kwargs)

        elif callable(self._fn):
            self._fn.__call__(item_metadata, output_dir, **kwargs)  # type: ignore
        else:
            raise ValueError(f"The provided {self._fn} isn't supported.")

    def _find_device(self) -> None:
        global_rank = os.getenv("DATA_OPTIMIZER_GLOBAL_RANK", None)
        if torch.cuda.is_available() and global_rank:
            num_gpus = torch.cuda.device_count()
            device = int(global_rank) % num_gpus
            self._device = f"cuda:{device}"


class LambdaDataChunkRecipe(DataChunkRecipe):
    """Recipe for `optimize`."""

    def __init__(
        self,
        fn: Callable[[Any], None],
        inputs: Sequence[Any] | StreamingDataLoader,
        chunk_size: int | None,
        chunk_bytes: int | str | None,
        compression: str | None,
        compression_level: str | None = None,
        compression_batch_size: int | None = None,
        encryption: Encryption | None = None,
        existing_index: dict[str, Any] | None = None,
        storage_options: dict[str, Any] = {},
        key_fn: Callable[[Any], Any] | None = None,
        output_format: Literal["v1", "v2"] = "v2",
        mode: str | None = None,
    ):
        super().__init__(
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            compression=compression,
            compression_level=compression_level,
            compression_batch_size=compression_batch_size,
            encryption=encryption,
            storage_options=storage_options,
            key_fn=key_fn,
            output_format=output_format,
            mode=mode,
        )
        self._fn = fn
        self._inputs = inputs
        self.is_generator = False
        self.existing_index = existing_index

        self.check_fn()

        self.prepare_item = self._prepare_item_generator if self.is_generator else self._prepare_item  # type: ignore

    def __getstate__(self) -> dict[str, Any]:
        """Drop the full input sequence when pickling into spawn workers.

        The parent already shards items onto per-worker queues. Workers only need
        ``prepare_item``; keeping ``_inputs`` in the pickle would duplicate the list
        once per process.
        """
        state = self.__dict__.copy()
        state["_inputs"] = None
        return state

    def check_fn(self) -> None:
        if (
            isinstance(self._fn, (partial, FunctionType))
            and inspect.isgeneratorfunction(self._fn)
            or (callable(self._fn) and inspect.isgeneratorfunction(self._fn.__call__))  # type: ignore
        ):
            self.is_generator = True

    def _prepare_item(self, item_metadata: Any) -> Any:
        return self._fn(item_metadata)

    def _prepare_item_generator(self, item_metadata: Any) -> Any:
        yield from self._fn(item_metadata)  # type: ignore

    def prepare_structure(self, input_dir: str | None) -> Any:
        return self._inputs

    def prepare_item(self, item_metadata: Any) -> Any:
        """Being overridden dynamically."""


class QueueDataChunkRecipe(DataChunkRecipe):
    """A recipe to optimize data using a shared `multiprocessing.Queue`."""

    def __init__(
        self,
        fn: Callable[[Any], None],
        queue: mp.Queue,
        chunk_size: int | None,
        chunk_bytes: int | str | None,
        compression: str | None,
        compression_level: str | None = None,
        compression_batch_size: int | None = None,
        encryption: Encryption | None = None,
        existing_index: dict[str, Any] | None = None,
        storage_options: dict[str, Any] = {},
        key_fn: Callable[[Any], Any] | None = None,
        output_format: Literal["v1", "v2"] = "v2",
        mode: str | None = None,
    ):
        super().__init__(
            chunk_size=chunk_size,
            chunk_bytes=chunk_bytes,
            compression=compression,
            compression_level=compression_level,
            compression_batch_size=compression_batch_size,
            encryption=encryption,
            storage_options=storage_options,
            key_fn=key_fn,
            output_format=output_format,
            mode=mode,
        )
        self._fn = fn
        self._queue = queue
        self.existing_index = existing_index
        self.is_generator = False

    def prepare_structure(self, input_dir: str | None) -> Any:
        return self._queue

    def prepare_item(self, item_metadata: Any) -> Any:
        return self._fn(item_metadata)


def map(
    fn: Callable[[str, Any], None],
    inputs: Sequence[Any] | StreamingDataLoader,
    output_dir: str | Path | Dir,
    input_dir: str | Path | None = None,
    weights: list[int] | None = None,
    num_workers: int | None = None,
    fast_dev_run: bool | int = False,
    num_nodes: int | None = None,
    machine: "Machine | str | None" = None,
    num_downloaders: int | None = None,
    num_uploaders: int | None = None,
    reorder_files: bool = True,
    error_when_not_empty: bool = False,
    reader: BaseReader | None = None,
    batch_size: int | None = None,
    start_method: str | None = None,
    optimize_dns: bool | None = None,
    storage_options: dict[str, Any] = {},
    keep_data_ordered: bool | None = None,
    broadcast_paths: bool = False,
    random_seed: int | None = 42,
) -> None:
    """Maps a callable over a collection of inputs, possibly in a distributed way.

    Args:
        fn: A function to be executed over each input element
        inputs: A sequence of input to be processed by the `fn` function, or a streaming dataloader.
        output_dir: The folder where the processed data should be stored.
        input_dir: Provide the path where your files are stored. If the files are on a remote storage,
            they will be downloaded in the background while processed.
        weights: Provide an associated weight to each input. This is used to balance work among workers.
        num_workers: The number of workers to use during processing
        fast_dev_run: Whether to use process only a sub part of the inputs
        num_nodes: When doing remote execution, the number of nodes to use. Only supported on https://lightning.ai/.
        machine: When doing remote execution, the machine to use. Only supported on https://lightning.ai/.
        num_downloaders: The number of downloaders per worker.
        num_uploaders: The number of uploaders per workers.
        reorder_files: By default, reorders the files by file size to distribute work equally among all workers.
            Set this to ``False`` if the order in which samples are processed should be preserved.
        error_when_not_empty: Whether we should error if the output folder isn't empty.
        reader: The reader to use when reading the data. By default, it uses the `BaseReader`.
        batch_size: Group the inputs into batches of batch_size length.
        start_method: The start method used by python multiprocessing package. Default to spawn unless running
            inside an interactive shell like Ipython.
        optimize_dns: Whether the optimized dns should be used.
        storage_options: Storage options for the cloud provider.
        keep_data_ordered: If False (default), shard items per node then share one work queue among
            that node's workers. Faster when workers finish at different times; item order is not
            preserved. If True, each worker processes a static slice in order. ``None`` uses False.
        broadcast_paths: Broadcast resolved input/output dirs across multi-node ranks. Defaults to ``False``.
            Auto-enabled when ``input_dir`` or ``output_dir`` contains a ``{%strftime}`` time template.
        random_seed: Seed for the local generator that shuffles the items assigned to each worker. It does not
            seed the global ``random`` / NumPy / torch generators, so ``fn`` should seed its own randomness if needed.
    """
    _check_version_and_prompt_upgrade(__version__)

    if isinstance(inputs, StreamingDataLoader) and batch_size is not None:
        raise ValueError("When providing a streaming dataloader, pass the batch_size to the dataloader directly.")

    if isinstance(inputs, StreamingDataLoader) and weights is not None:
        raise ValueError("When providing a streaming dataloader, weights isn't supported.")

    if not isinstance(inputs, (Sequence, StreamingDataLoader)):
        raise ValueError(
            f"The provided inputs should be a non-empty sequence or a streaming dataloader. Found {inputs}."
        )

    if len(inputs) == 0:
        raise ValueError(f"The provided inputs should be non empty. Found {inputs}.")

    if not _IS_IN_STUDIO and (machine is not None or num_nodes is not None):
        raise ValueError(
            "Only https://lightning.ai/ supports multiple nodes or selecting a machine."
            " Create an account to try it out."
        )

    if not _IS_IN_STUDIO:
        print(
            "Create an account on https://lightning.ai/ to transform your data faster using "
            "multiple nodes and large machines."
        )

    if num_nodes is None or int(os.getenv("DATA_OPTIMIZER_NUM_NODES", 0)) > 0:
        # Detect before `_resolve_dir` expands `{%strftime}` (Dir objects lose the template).
        should_broadcast_paths = broadcast_paths or _has_time_template(output_dir) or _has_time_template(input_dir)
        _output_dir: Dir = _resolve_dir(output_dir)
        _assert_supported_write_url(_output_dir)

        if _output_dir.url and "cloudspaces" in _output_dir.url:
            raise ValueError(
                f"The provided `output_dir` isn't valid. Found {_output_dir.path if _output_dir else None}."
                "\n HINT: You can either use `/teamspace/s3_connections/...` or `/teamspace/datasets/...`."
            )

        if error_when_not_empty:
            _assert_dir_is_empty(_output_dir, storage_options=storage_options)

        if not isinstance(inputs, StreamingDataLoader):
            input_dir = input_dir or _get_input_dir(inputs)
            should_broadcast_paths = should_broadcast_paths or _has_time_template(input_dir)
            resolved_dir = _resolve_dir(input_dir)

            if isinstance(batch_size, int) and batch_size > 1:
                inputs = [inputs[pos : pos + batch_size] for pos in range(0, len(inputs), batch_size)]
        else:
            resolved_dir = Dir()

        if num_workers == 0:
            num_workers = 1

        data_processor = DataProcessor(
            input_dir=resolved_dir,
            output_dir=_output_dir,
            num_workers=num_workers or _get_default_num_workers(),
            fast_dev_run=fast_dev_run,
            num_downloaders=num_downloaders,
            num_uploaders=num_uploaders,
            reorder_files=reorder_files,
            weights=weights,
            reader=reader,
            start_method=start_method,
            storage_options=storage_options,
            keep_data_ordered=keep_data_ordered,
            broadcast_paths=should_broadcast_paths,
            random_seed=random_seed,
        )

        with optimize_dns_context(optimize_dns if optimize_dns is not None else False):
            return data_processor.run(LambdaMapRecipe(fn, inputs, storage_options=storage_options))
    return _execute(
        f"litdata-map-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
        num_nodes,
        machine,
    )


#
# `Optimize` Pipeline:
#
# 1. optimize() function uses LambdaDataChunkRecipe to process inputs
# 2. LambdaDataChunkRecipe is passed to DataProcess
# 3. DataProcess spawns DataWorkerProcess (BaseWorker) instances
# 4. Each worker:
#    a. Processes a single input through the optimize fn
#    b. Flattens the output using pytree:
#       - Converts nested structures (dict, list, tuple) into flat list
#       - Generates data_spec to preserve structure for later reconstruction
#    c. Uses Writer to serialize (bytes) the flattened data
#    d. Writes chunk files when either limit is reached:
#       - Total bytes > chunk_bytes
#       - Total items > chunk_size
#    e. Creates chunk_{idx}.bin files in cache
#    f. Saves data_spec in index.json for data structure preservation
#
def optimize(
    fn: Callable[[Any], Any],
    inputs: Sequence[Any] | StreamingDataLoader | None = None,
    output_dir: str = "optimized_data",
    queue: "mp.Queue | None" = None,
    input_dir: str | None = None,
    weights: list[int] | None = None,
    chunk_size: int | None = None,
    chunk_bytes: int | str | None = None,
    align_chunking: bool = False,
    compression: str | None = None,
    compression_level: str | None = None,
    compression_batch_size: int | None = None,
    encryption: Encryption | None = None,
    num_workers: int | None = None,
    fast_dev_run: bool = False,
    num_nodes: int | None = None,
    machine: "Machine | str | None" = None,
    num_downloaders: int | None = None,
    num_uploaders: int | None = None,
    reorder_files: bool = True,
    reader: BaseReader | None = None,
    batch_size: int | None = None,
    mode: Literal["append", "overwrite"] | None = None,
    use_checkpoint: bool = False,
    item_loader: BaseItemLoader | None = None,
    start_method: str | None = None,
    optimize_dns: bool | None = None,
    storage_options: dict[str, Any] = {},
    keep_data_ordered: bool | None = None,
    verbose: bool = True,
    broadcast_paths: bool = False,
    key_fn: Callable[[Any], Any] | None = None,
    format: Literal["v1", "v2"] | None = None,
    random_seed: int | None = 42,
) -> None:
    """This function converts a dataset into chunks, possibly in a distributed way.

    Args:
        fn: A function to be executed over each input element. The function should return the data sample that
            corresponds to the input. Every invocation of the function should return a similar hierarchy of objects,
            where the object types and list sizes don't change.
        inputs: A sequence of input to be processed by the `fn` function, or a streaming dataloader.
        queue: A multiprocessing queue to be used for processing the inputs. If provided, the `inputs` argument
            will be ignored, and the function will process the items from the queue instead.
        output_dir: The folder where the processed data should be stored.
        input_dir: Provide the path where your files are stored. If the files are on a remote storage,
            they will be downloaded in the background while processed.
        weights: Provide an associated weight to each input. This is used to balance work among workers.
        chunk_size: The maximum number of elements to hold within a chunk.
        chunk_bytes: The maximum number of bytes to hold within a chunk.
        align_chunking: Ensures chunk boundaries match the single-worker layout by packing full chunks first
            and placing all remaining items in the final worker. Each worker will receive chunks of this size,
            except possibly the last worker which may receive a smaller chunk. Note: this will result in uneven
            workload distribution among workers, and last worker may receive more data than others.
        compression: The compression algorithm to use over the chunks (``"zstd"`` or ``"zstd:N"``).
        compression_level: Pytree wrap granularity. Omitted ``zstd`` / ``zstd:N`` is
            ``"batch"`` (framed zstd in ``.bin``). ``"chunk"`` is whole-file ``.zstd.bin``;
            ``"sample"`` is per-item zstd in ``.bin``. Not the zstd numeric level — use
            ``compression="zstd:4"`` for that.
        compression_batch_size: Items per zstd frame when ``compression_level="batch"``.
            Default is 256 (same as Arrow IPC / decode windows).
        encryption: The encryption algorithm to use over the chunks.
        num_workers: The number of workers to use during processing
        fast_dev_run: Whether to use process only a sub part of the inputs
        num_nodes: When doing remote execution, the number of nodes to use. Only supported on https://lightning.ai/.
        machine: When doing remote execution, the machine to use. Only supported on https://lightning.ai/.
        num_downloaders: The number of downloaders per worker.
        num_uploaders: The numbers of uploaders per worker.
        reader: The reader to use when reading the data. By default, it uses the `BaseReader`.
        reorder_files: By default, reorders the files by file size to distribute work equally among all workers.
            Set this to ``False`` if the order in which samples are processed should be preserved.
        batch_size: Group the inputs into batches of batch_size length.
        mode: The mode to use when writing the data. Accepts either ``append`` or ``overwrite`` or None.
            Defaults to None. ``append`` continues **chunk indices** from an existing dataset; it does not
            resume an interrupted job (use ``use_checkpoint`` for that).
        use_checkpoint: Whether to create checkpoints while processing the data, which can be used to resume the
            processing from the last checkpoint if the process is interrupted. (`Default: False`).
            This is **not** the same as ``mode="append"`` (which continues chunk numbering from an existing
            ``index.json``). Do not combine them. Checkpoint resume is unsupported for generators and Queue inputs.
        item_loader: The item loader that will be used during loading in StreamingDataset. Determines
                the format in which the data is stored and optimized for loading.
        start_method: The start method used by python multiprocessing package. Default to spawn unless running
            inside an interactive shell like Ipython.
        optimize_dns: Whether the optimized dns should be used.
        storage_options: Storage options for the cloud provider.
        keep_data_ordered: If False (default), shard items per node then share one work queue among
            that node's workers. Faster when workers finish at different times; item order is not
            preserved. If True, each worker processes a static slice in order. ``None`` uses False
            unless ``use_checkpoint`` or ``align_chunking`` is set (those require order).
        verbose: Whether to print the progress of the optimization. Defaults to True.
        broadcast_paths: Broadcast resolved input/output dirs across multi-node ranks. Defaults to ``False``.
            Auto-enabled when ``input_dir`` or ``output_dir`` contains a ``{%strftime}`` time template so ranks
            share one expanded path. When off, each rank uses its locally resolved path.
        key_fn: Optional callable ``sample -> key`` (str or int). When set, writes a ``keys/``
            sidecar mapping each key to its sample ``index`` (and chunk location) for
            ``dataset[key]`` / ``dataset_update``.
        format: Output storage format: ``"v2"`` (default — LitData v2 versioned columnar ``.ld2``
            repository) or ``"v1"`` (legacy LitData v1 binary chunks). When ``None`` (default),
            uses ``"v2"`` unless ``TemporalArrayLoader`` is requested, appending to an existing v1
            dataset, or the compiled Rust extension is disabled via ``LITDATA_USE_RUST=0``.
        random_seed: Seed for the local generator that shuffles the items assigned to each worker. It does not
            seed the global ``random`` / NumPy / torch generators, so ``fn`` should seed its own randomness if needed.
    """
    _check_version_and_prompt_upgrade(__version__)

    if queue is not None and inputs is not None:
        raise ValueError("You can either provide `inputs` or `queue`, not both.")

    if queue is None and inputs is None:
        raise ValueError("At least one of `inputs` or `queue` must be provided.")

    if queue is not None and not isinstance(queue, mp.queues.Queue):
        raise ValueError(f"The provided `queue` should be a multiprocessing queue. Found {type(queue)}.")

    if mode is not None and mode not in ["append", "overwrite"]:
        raise ValueError(f"The provided `mode` should be either `append` or `overwrite`. Found {mode}.")

    if format is not None and format not in ("v1", "v2"):
        raise ValueError(f"Unsupported `format`: {format!r}. Expected 'v1', 'v2', or None.")

    from litdata._rust import require_ldv2_rs, rust_available
    from litdata.streaming.item_loader import TokensLoader
    from litdata.streaming.temporal import TemporalArrayLoader

    is_temporal = isinstance(item_loader, TemporalArrayLoader)
    is_custom_loader = item_loader is not None and not isinstance(item_loader, TokensLoader)
    if format == "v2":
        if is_temporal:
            raise ValueError("TemporalArrayLoader is only supported with `format='v1'`.")
        if is_custom_loader:
            raise ValueError(f"Custom item_loader `{type(item_loader).__name__}` is only supported with `format='v1'`.")
        require_ldv2_rs()
        resolved_format: Literal["v1", "v2"] = "v2"
    elif format == "v1":
        resolved_format = "v1"
    else:
        if is_temporal or is_custom_loader:
            resolved_format = "v1"
        elif not rust_available():
            import warnings

            warnings.warn(
                "The bundled Rust extension (`litdata._litdata_rs`) is unavailable or disabled via "
                "LITDATA_USE_RUST=0; falling back to legacy `format='v1'`. Reinstall `litdata` from a "
                "prebuilt wheel or unset LITDATA_USE_RUST=0 to use LitData v2 (`format='v2'`).",
                UserWarning,
                stacklevel=2,
            )
            resolved_format = "v1"
        else:
            resolved_format = "v2"

    if isinstance(inputs, StreamingDataLoader) and batch_size is not None:
        raise ValueError("When providing a streaming dataloader, pass the batch_size to the dataloader directly.")

    if isinstance(inputs, StreamingDataLoader) and weights is not None:
        raise ValueError("When providing a streaming dataloader, weights isn't supported.")

    if queue is None:
        if not isinstance(inputs, (Sequence, StreamingDataLoader)):
            raise ValueError(
                f"The provided inputs should be a non-empty sequence or a streaming dataloader. Found {inputs}."
            )

        if len(inputs) == 0:
            raise ValueError(f"The provided inputs should be non empty. Found {inputs}.")

    if chunk_size is None and chunk_bytes is None:
        raise ValueError("Either `chunk_size` or `chunk_bytes` needs to be defined.")

    if align_chunking and chunk_size is None:
        raise ValueError("When `align_chunking` is set to True, `chunk_size` needs to be defined.")

    if not _IS_IN_STUDIO and (machine is not None or num_nodes is not None):
        raise ValueError(
            "Only https://lightning.ai/ supports multiple nodes or selecting a machine.Create an account to try it out."
        )

    if not _IS_IN_STUDIO and verbose:
        print(
            "Create an account on https://lightning.ai/ to optimize your data faster "
            "using multiple nodes and large machines."
        )

    if num_nodes is None or int(os.getenv("DATA_OPTIMIZER_NUM_NODES", 0)) > 0:
        DATA_OPTIMIZER_NUM_NODES = int(os.getenv("DATA_OPTIMIZER_NUM_NODES", 0))
        # Detect before `_resolve_dir` expands `{%strftime}` (Dir objects lose the template).
        should_broadcast_paths = broadcast_paths or _has_time_template(output_dir) or _has_time_template(input_dir)
        _output_dir: Dir = _resolve_dir(output_dir)

        if (
            _output_dir.url is None
            and _output_dir.path
            and _output_dir.path.startswith("/teamspace/studios/this_studio")
            and DATA_OPTIMIZER_NUM_NODES > 0
        ):
            assert _output_dir.path
            output_dir = _output_dir.path.replace("/teamspace/studios/this_studio", "")
            output_dir = _get_work_dir().lstrip("/").rstrip("/") + "/" + output_dir.lstrip("/").rstrip("/")
            _output_dir = _resolve_dir(output_dir)

        storage_options = construct_storage_options(storage_options, _output_dir)

        if format is None and resolved_format == "v2" and mode == "append":
            from litdata.streaming.backend import detect_dataset_format

            if detect_dataset_format(_output_dir, storage_options=storage_options)[0] == "v1" and (
                read_index_file_content(_output_dir, storage_options) is not None
            ):
                resolved_format = "v1"

        if format is None and resolved_format == "v2" and use_checkpoint and _output_dir.path:
            ckpt_dir = os.path.join(_output_dir.path, ".checkpoints")
            if os.path.isdir(ckpt_dir):
                for fname in os.listdir(ckpt_dir):
                    if fname.startswith("checkpoint-") and fname.endswith(".json"):
                        with contextlib.suppress(Exception), open(os.path.join(ckpt_dir, fname)) as cf:
                            ckpt_doc = json.load(cf)
                            ckpt_chunks = ckpt_doc.get("chunks") or []
                            if ckpt_chunks and "filename" in ckpt_chunks[0] and "num_rows" not in ckpt_chunks[0]:
                                resolved_format = "v1"
                                break

        _assert_supported_write_url(_output_dir, output_format=resolved_format)

        if _output_dir.url is not None and "cloudspaces" in _output_dir.url:
            raise ValueError(
                f"The provided `output_dir` isn't valid. Found {_output_dir.path}."
                "\n HINT: You can either use `/teamspace/s3_connections/...` or `/teamspace/datasets/...`."
            )

        if resolved_format == "v2":
            from litdata.processing.writer_backend import assert_v2_output_dir_ready

            assert_v2_output_dir_ready(_output_dir, mode=mode, storage_options=storage_options)
        else:
            _assert_dir_has_index_file(
                _output_dir, mode=mode, use_checkpoint=use_checkpoint, storage_options=storage_options
            )

        if not isinstance(inputs, StreamingDataLoader) and queue is None:
            assert inputs is not None
            input_dir_resolved = input_dir or _get_input_dir(inputs)
            should_broadcast_paths = should_broadcast_paths or _has_time_template(input_dir_resolved)
            resolved_dir = _resolve_dir(input_dir_resolved)

            if isinstance(batch_size, int) and batch_size > 1:
                inputs = [inputs[pos : pos + batch_size] for pos in range(0, len(inputs), batch_size)]
        else:
            resolved_dir = Dir()

        if num_workers == 0:
            num_workers = 1

        num_workers = num_workers or _get_default_num_workers()
        state_dict = dict.fromkeys(range(num_workers), 0)

        existing_index_file_content = (
            read_index_file_content(_output_dir, storage_options)
            if mode == "append" and resolved_format == "v1"
            else None
        )

        if existing_index_file_content is not None:
            for chunk in existing_index_file_content["chunks"]:
                rank, index = extract_rank_and_index_from_filename(chunk["filename"])

                if rank < num_workers and state_dict[rank] <= index:
                    state_dict[rank] = index + 1  # +1 because we want to start from the next index

        data_processor = DataProcessor(
            input_dir=resolved_dir,
            output_dir=_output_dir,
            num_workers=num_workers or _get_default_num_workers(),
            align_chunking=align_chunking,
            fast_dev_run=fast_dev_run,
            num_downloaders=num_downloaders,
            num_uploaders=num_uploaders,
            reorder_files=reorder_files,
            reader=reader,
            state_dict=state_dict,
            use_checkpoint=use_checkpoint,
            item_loader=item_loader,
            start_method=start_method,
            storage_options=storage_options,
            keep_data_ordered=keep_data_ordered,
            verbose=verbose,
            broadcast_paths=should_broadcast_paths,
            random_seed=random_seed,
        )

        with optimize_dns_context(optimize_dns if optimize_dns is not None else False):
            recipe: LambdaDataChunkRecipe | QueueDataChunkRecipe | None = None
            if queue is None:
                assert isinstance(inputs, (Sequence, StreamingDataLoader))
                recipe = LambdaDataChunkRecipe(
                    fn,
                    inputs,
                    chunk_size=chunk_size,
                    chunk_bytes=chunk_bytes,
                    compression=compression,
                    compression_level=compression_level,
                    compression_batch_size=compression_batch_size,
                    encryption=encryption,
                    existing_index=existing_index_file_content,
                    storage_options=storage_options,
                    key_fn=key_fn,
                    output_format=resolved_format,
                    mode=mode,
                )
            else:
                assert queue is not None
                recipe = QueueDataChunkRecipe(
                    fn,
                    queue,
                    chunk_size=chunk_size,
                    chunk_bytes=chunk_bytes,
                    compression=compression,
                    compression_level=compression_level,
                    compression_batch_size=compression_batch_size,
                    encryption=encryption,
                    existing_index=existing_index_file_content,
                    storage_options=storage_options,
                    key_fn=key_fn,
                    output_format=resolved_format,
                    mode=mode,
                )
            assert recipe is not None, "Recipe should be defined at this point."
            data_processor.run(recipe)
        return None
    return _execute(
        f"litdata-optimize-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
        num_nodes,
        machine,
    )


def _listdir(folder: str) -> tuple[str, list[str]]:
    return folder, os.listdir(folder)


class walk:
    """Threaded directory listing via ``os.listdir`` (Studio-oriented).

    This is **not** a cloud-aware ``os.walk``. It lists local / FUSE paths with a
    thread pool. Yield order is not depth-first. Outside Lightning Studio a
    warning is printed — prefer ``os.walk`` or bucket listing APIs locally.
    """

    def __init__(self, folder: str, max_workers: int | None = os.cpu_count()) -> None:
        self.folders = [folder]
        self.max_workers = max_workers or 1
        self.futures: list[concurrent.futures.Future] = []

        if not _IS_IN_STUDIO:
            print("This method is optimized to run on https://lightning.ai/. Don't use it otherwise.")

    def __iter__(self) -> Any:
        """This function queues the folders to perform listdir across multiple workers."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            while len(self.folders):
                folder = self.folders.pop(0)
                future = executor.submit(_listdir, folder)
                self.futures.append(future)

            while self.futures:
                for future in concurrent.futures.as_completed(self.futures):
                    filenames = []
                    folders = []

                    folder, files_or_folders = future.result()
                    self.futures = [f for f in self.futures if f != future]

                    for file_or_folder in files_or_folders:
                        if os.path.isfile(os.path.join(folder, file_or_folder)):
                            filenames.append(file_or_folder)
                        else:
                            folders.append(file_or_folder)
                            self.folders.append(os.path.join(folder, file_or_folder))

                    yield folder, folders, filenames

                    while len(self.folders) and len(self.futures) <= self.max_workers * 2:
                        folder = self.folders.pop(0)
                        future = executor.submit(_listdir, folder)
                        self.futures.append(future)
        return


@dataclass
class CopyInfo:
    input_dir: Dir
    old_filename: str
    new_filename: str


def merge_datasets(
    input_dirs: list[str],
    output_dir: str,
    max_workers: int | None = os.cpu_count(),
    storage_options: dict[str, Any] = {},
) -> None:
    """Enables to merge multiple existing optimized datasets into a single optimized dataset.

    Args:
        input_dirs: A list of directories pointing to the existing optimized datasets.
        output_dir: The directory where the merged dataset would be stored.
        max_workers: Number of workers for multithreading
        storage_options: Storage options for the cloud provider.
    """
    if len(input_dirs) == 0:
        raise ValueError("The input directories needs to be defined.")

    if len(input_dirs) == 1:
        raise ValueError("There should be more than 1 input directory")

    resolved_input_dirs = [_resolve_dir(input_dir) for input_dir in input_dirs]
    resolved_output_dir = _resolve_dir(output_dir)
    max_workers = max_workers or 1

    if any(input_dir == resolved_output_dir for input_dir in resolved_input_dirs):
        raise ValueError("The provided output_dir was found within the input_dirs. This isn't supported.")

    from litdata.streaming.backend import detect_dataset_format

    detected_fmts = [detect_dataset_format(d, storage_options=storage_options)[0] for d in resolved_input_dirs]
    if any(f == "v2" for f in detected_fmts):
        if not all(f == "v2" for f in detected_fmts):
            raise ValueError("Cannot merge v1 and LDV2 datasets together.")
        _merge_v2_datasets(
            resolved_input_dirs,
            resolved_output_dir,
            max_workers=max_workers,
            storage_options=storage_options,
        )
        return

    input_dirs_file_content = [read_index_file_content(input_dir, storage_options) for input_dir in resolved_input_dirs]

    if any(file_content is None for file_content in input_dirs_file_content):
        raise ValueError("One of the provided input_dir doesn't have an index file.")

    output_dir_file_content = read_index_file_content(resolved_output_dir, storage_options)

    if output_dir_file_content is not None:
        raise ValueError("The output_dir already contains an optimized dataset")

    assert input_dirs_file_content

    for input_dir_file_content in input_dirs_file_content[1:]:
        if input_dirs_file_content[0]["config"]["data_format"] != input_dir_file_content["config"]["data_format"]:  # type: ignore
            raise ValueError("Your are trying to merge datasets with different data formats")

        if input_dirs_file_content[0]["config"]["compression"] != input_dir_file_content["config"]["compression"]:  # type: ignore
            raise ValueError("Your are trying to merge datasets with different compression configuration.")

        if input_dirs_file_content[0]["config"].get("data_spec") != input_dir_file_content["config"].get("data_spec"):  # type: ignore
            raise ValueError("Cannot merge datasets with different data_spec values.")

    chunks = []
    copy_infos: list[CopyInfo] = []
    counter = 0
    for input_dir, input_dir_file_content in zip(resolved_input_dirs, input_dirs_file_content):
        assert input_dir_file_content is not None
        config = input_dir_file_content["config"]
        compression = config["compression"]
        for chunk in input_dir_file_content["chunks"]:
            assert isinstance(chunk, dict)
            old_filename = chunk["filename"]
            new_filename = (
                f"chunk-0-{counter}.{compression}.bin"
                if compression is not None and not is_in_file_compression(config.get("compression_level"))
                else f"chunk-0-{counter}.bin"
            )
            copy_infos.append(CopyInfo(input_dir=input_dir, old_filename=old_filename, new_filename=new_filename))
            chunk["filename"] = new_filename
            chunks.append(chunk)
            counter += 1

    index_json = {"config": input_dirs_file_content[0]["config"], "chunks": chunks}  # type: ignore

    _tqdm = _get_tqdm_iterator_if_available()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: list[concurrent.futures.Future] = []
        for copy_info in copy_infos:
            future = executor.submit(_apply_copy, copy_info, resolved_output_dir, storage_options)
            futures.append(future)

        for future in _tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            future.result()

    _save_index(index_json, resolved_output_dir, storage_options)


def _apply_copy(copy_info: CopyInfo, output_dir: Dir, storage_options: dict[str, Any] = {}) -> None:
    if output_dir.url is None and copy_info.input_dir.url is None:
        assert copy_info.input_dir.path
        assert output_dir.path
        input_filepath = os.path.join(copy_info.input_dir.path, copy_info.old_filename)
        output_filepath = os.path.join(output_dir.path, copy_info.new_filename)
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        shutil.copyfile(input_filepath, output_filepath)

    elif output_dir.url and copy_info.input_dir.url:
        input_filepath = os.path.join(copy_info.input_dir.url, copy_info.old_filename)
        output_filepath = os.path.join(output_dir.url, copy_info.new_filename)

        fs_provider = _get_fs_provider(output_dir.url, storage_options)
        fs_provider.copy(input_filepath, output_filepath)
    else:
        raise NotImplementedError


def _save_index(index_json: dict, output_dir: Dir, storage_options: dict[str, Any] = {}) -> None:
    if output_dir.url is None:
        assert output_dir.path
        with open(os.path.join(output_dir.path, _INDEX_FILENAME), "w") as f:
            json.dump(index_json, f)
    else:
        with tempfile.NamedTemporaryFile("w") as f:
            json.dump(index_json, f)

            f.flush()

            remote_path = os.path.join(output_dir.url, _INDEX_FILENAME)

            fs_provider = _get_fs_provider(output_dir.url, storage_options)
            fs_provider.upload_file(f.name, remote_path)


def _merge_v2_datasets(
    resolved_input_dirs: list[Dir],
    resolved_output_dir: Dir,
    *,
    max_workers: int,
    storage_options: dict[str, Any] | None = None,
) -> None:
    """Merge multiple LDV2 repositories into a single LDV2 repository with one atomic commit."""
    from litdata.ldv2.pytree_codec import merge_pytree_specs
    from litdata.ldv2.repo import COL_SCHEMA_FLAG_TOMBSTONED, DatasetRepo, _merge_schema_descs

    opts = storage_options or None
    out_repo = DatasetRepo(resolved_output_dir, storage_options=opts)
    if out_repo.is_initialized():
        raise ValueError("The output_dir already contains an optimized dataset")
    out_store = out_repo._get_store()

    all_entries: list[dict[str, Any]] = []
    merged_schemas: list[dict[str, Any]] | None = None
    merged_pytree: str = "{}"
    copy_tasks: list[tuple[Any, str]] = []
    seen_uuids: set[str] = set()
    seen_del_hashes: set[str] = set()
    total_deleted_rows = 0
    ref_col_ids: dict[str, int] | None = None

    import inspect

    supports_deleted_rows = "total_deleted_rows" in inspect.signature(out_repo.commit_prewritten_chunks).parameters

    for in_dir in resolved_input_dirs:
        in_repo = DatasetRepo(in_dir, storage_options=opts)
        if not in_repo.is_initialized():
            raise ValueError(f"Input directory `{in_dir.url or in_dir.path}` is not an initialized LDV2 dataset.")
        snap = in_repo.branch("main").snapshot()
        if snap._root.get("sidecar_layers"):
            raise NotImplementedError("merge_datasets() does not yet support LDV2 datasets with sidecar layers.")
        if snap._root.get("selection_views"):
            raise NotImplementedError("merge_datasets() does not yet support LDV2 datasets with selection views.")
        total_deleted_rows += int(snap._root.get("meta", {}).get("total_deleted_rows", 0))
        if total_deleted_rows > 0 and not supports_deleted_rows:
            raise NotImplementedError(
                "merge_datasets() requires LDV2 delete-vector commit support for datasets with deleted rows."
            )
        res_map = snap._resolution_by_logical_id()
        sdescs: list[dict[str, Any]] = []
        col_id_map: dict[str, int] = {}
        for c in snap._root.get("schema", {}).get("columns", []):
            if int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED:
                continue
            lid = int(c["logical_column_id"])
            flid = int(res_map[lid]["file_local_column_id"])
            col_id_map[c["name"]] = flid
            sdescs.append(
                {
                    "logical_column_id": flid,
                    "name": c["name"],
                    "logical_type_id": int(c["logical_type_id"]),
                    "elem_dtype_id": int(c.get("elem_dtype_id", 0)),
                    "flags": int(c.get("flags", 0)),
                    "list_depth": int(c.get("list_depth", 0)),
                    "shape": list(c.get("shape") or []),
                }
            )
        if ref_col_ids is None:
            ref_col_ids = col_id_map
        elif col_id_map != ref_col_ids:
            raise ValueError("You are trying to merge datasets with different column layouts or data formats.")

        merged_schemas = _merge_schema_descs(merged_schemas, sdescs)
        snap_pytree = snap._root.get("schema", {}).get("pytree_spec_json", "{}") or "{}"
        merged_pytree = merge_pytree_specs(merged_pytree, snap_pytree)

        in_store = in_repo._get_store()
        num_pages = len(snap._root["base_pages"]["page_hashes"])
        for p_idx in range(num_pages):
            for ent in snap._load_base_page(p_idx):
                cu = ent["chunk_uuid_hex"]
                rel = f"chunks/{cu[:2]}/{cu}.ld2"
                all_entries.append(dict(ent))
                if cu not in seen_uuids:
                    seen_uuids.add(cu)
                    copy_tasks.append((in_store, rel))
                del_hash_raw = ent.get("del_vec_hash")
                del_hash_hex: str | None = None
                if isinstance(del_hash_raw, str) and del_hash_raw and set(del_hash_raw) != {"0"}:
                    del_hash_hex = del_hash_raw
                elif isinstance(del_hash_raw, (list, bytes, bytearray)) and any(del_hash_raw):
                    del_hash_hex = bytes(del_hash_raw).hex()
                if del_hash_hex is not None and del_hash_hex not in seen_del_hashes:
                    seen_del_hashes.add(del_hash_hex)
                    copy_tasks.append((in_store, f"deletes/{del_hash_hex}.roaring"))

    def _copy_one(task: tuple[Any, str]) -> None:
        src_store, rel = task
        raw, _ = src_store.get(rel)
        out_store.put(rel, raw, False)

    _tqdm = _get_tqdm_iterator_if_available()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_copy_one, t) for t in copy_tasks]
        for future in _tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            future.result()

    commit_kwargs: dict[str, Any] = {
        "branch": "main",
        "mode": "create",
        "message": "litdata.merge_datasets",
        "pytree_spec_json": merged_pytree,
    }
    if total_deleted_rows > 0:
        commit_kwargs["total_deleted_rows"] = total_deleted_rows
    out_repo.commit_prewritten_chunks(
        all_entries,
        merged_schemas or [],
        **commit_kwargs,
    )
