# Processing, security, and debugging

[← Back to README](../../README.md)

## Preprocessing, updates, and multi-node jobs

<details>
  <summary>Parallelize data transformations (map) <a id="map"></a></summary>
&nbsp;

Apply the same change to different parts of the dataset at once to save time and effort.

The `map` operator applies a function over a list of inputs. **`fn` must write into `output_dir` and return `None`.** Guard with `if __name__ == "__main__"` when using multiple workers.

```python
import os
from litdata import map
from PIL import Image

input_dir = "my_large_images"  # or s3://...
inputs = [os.path.join(input_dir, f) for f in os.listdir(input_dir)]


def resize_image(image_path, output_dir):
    output_image_path = os.path.join(output_dir, os.path.basename(image_path))
    Image.open(image_path).resize((224, 224)).save(output_image_path)


if __name__ == "__main__":
    map(
        fn=resize_image,
        inputs=inputs,
        output_dir="s3://my-bucket/my_resized_images",
        num_workers=8,
    )
```

**`map` arguments**

| Argument | Default | Description |
|----------|---------|-------------|
| `fn` | required | `fn(input, output_dir) -> None` |
| `inputs` | required | Sequence or `StreamingDataLoader` |
| `output_dir` | required | Local or cloud path ([resolver](cloud-and-caching.md#resolve-paths)) |
| `input_dir` | `None` | Root for remote inputs (background download while processing) |
| `weights` | `None` | Per-input weights to balance workers |
| `num_workers` | CPU count | Local process workers |
| `fast_dev_run` | `False` | Process only a few items (`True` → small default, or an int) |
| `num_nodes` / `machine` | `None` | Scale out on [Lightning Studios](https://lightning.ai/) |
| `num_downloaders` / `num_uploaders` | auto | I/O concurrency per worker |
| `reorder_files` | `True` | Pack by file size for balance; `False` preserves order |
| `error_when_not_empty` | `False` | Error if `output_dir` already has files |
| `reader` | default | Custom reader for inputs |
| `batch_size` | `None` | Group inputs into batches for `fn` |
| `start_method` | spawn† | Multiprocessing start method (†spawn unless IPython) |
| `optimize_dns` | `None` | Optimized DNS (Studio / cloud) |
| `storage_options` | `{}` | Cloud credentials / endpoints |
| `keep_data_ordered` | `False` | Shared work queue (faster for uneven workers). `True` keeps a static per-worker slice. Forced `True` with `use_checkpoint` / `align_chunking`. |

</details>

<details>
  <summary><code>optimize</code> arguments reference <a id="optimize-kwargs"></a></summary>
&nbsp;

Full knob list for `litdata.optimize` (see Quick start for the minimal recipe). **Exactly one of `chunk_bytes` or `chunk_size`.** Use `if __name__ == "__main__"`.

| Argument | Default | Description |
|----------|---------|-------------|
| `fn` | required | Maps each input → sample (or `yield` samples / skip bad ones) |
| `inputs` | `None` | Sequence or `StreamingDataLoader` (ignored if `queue` is set) |
| `queue` | `None` | `multiprocessing.Queue` of live inputs; send **one** `ALL_DONE` when finished |
| `output_dir` | `"optimized_data"` | Local or cloud ([resolver](cloud-and-caching.md#resolve-paths)); version remote prefixes |
| `input_dir` | `None` | Remote input root for background download |
| `weights` | `None` | Per-input weights to balance workers |
| `chunk_bytes` | `None` | Max bytes per chunk (e.g. `"64MB"`; see [FAQ](streaming-and-mixtures.md#faq-chunk-shuffle) for larger samples) |
| `chunk_size` | `None` | Max items (or tokens with `TokensLoader`) per chunk |
| `align_chunking` | `False` | Match single-worker chunk boundaries (needs `chunk_size`; uneven load) |
| `compression` | `None` | `"zstd"` or `"zstd:N"` (numeric level). Pair with `compression_level` for pytree wrap |
| `compression_level` | `"batch"` (zstd) | `"batch"` framed `.bin`; `"chunk"` whole-file `.zstd.bin`; `"sample"` per-item zstd |
| `compression_batch_size` | `256` | Items per frame when `compression_level="batch"` (matches Arrow IPC / decode windows) |
| `encryption` | `None` | `FernetEncryption` / `RSAEncryption` / custom ([encrypt](#encrypt-decrypt)) |
| `num_workers` | CPU count | Local workers |
| `fast_dev_run` | `False` | Smoke a subset of inputs |
| `num_nodes` / `machine` | `None` | Multi-node on Lightning Studios |
| `num_downloaders` / `num_uploaders` | auto | I/O concurrency per worker |
| `reorder_files` | `True` | Size-based packing; `False` preserves order |
| `reader` | default | Custom input reader |
| `batch_size` | `None` | Group inputs for `fn` |
| `mode` | `None` | `"append"` or `"overwrite"` existing dataset; default treats data as immutable |
| `use_checkpoint` | `False` | Resume an interrupted optimize from `.checkpoints` |
| `item_loader` | `None` | e.g. `TokensLoader()` for contiguous tokens |
| `start_method` | spawn† | Multiprocessing start method |
| `optimize_dns` | `None` | Optimized DNS |
| `storage_options` | `{}` | Cloud credentials / endpoints |
| `keep_data_ordered` | `False` | Shared queue among workers. `True` keeps input order. Forced `True` with `use_checkpoint` / `align_chunking`. |
| `key_fn` | `None` | Optional `sample -> key` callable writing a `keys/` Parquet sidecar for `ds[key]` / `dataset_update` |
| `format` | `None` (`"v2"`) | Output storage format: `"v2"` (default columnar `.ld2` repository) or `"v1"` (legacy `.bin` chunks) |
| `verbose` | `True` | Progress logging |

Related features: [shared queue](#shared-queue), [queue input](#queue-input), [append/overwrite](#modify-datasets), [compression](formats-and-modalities.md#compression), [TokensLoader / LLM](streaming-and-mixtures.md#llm-training), [filter](#filter-data).

</details>

<details>
  <summary>Cloud-optimized <code>walk</code> (list files at scale) <a id="walk"></a></summary>
&nbsp;

`litdata.walk` is a threaded, cloud-friendly alternative to `os.walk` for building large `inputs=` lists (especially on Lightning Studios). Yields `(dirpath, dirnames, filenames)` like `os.walk`, but **order is not depth-first**.

```python
from litdata import walk, optimize

inputs = []
for root, dirs, files in walk("/teamspace/s3_connections/my-data/raw", max_workers=32):
    for name in files:
        if name.endswith(".jpg"):
            inputs.append(f"{root}/{name}")

if __name__ == "__main__":
    optimize(fn=load_image, inputs=inputs, output_dir="...", chunk_bytes="64MB")
```

Prints a warning outside Lightning Studio — it is optimized for that environment; elsewhere prefer `os.walk` or your cloud SDK’s listing API.

</details>

<details>
  <summary>Use shared queue for optimizing <a id="shared-queue"></a></summary>
&nbsp;

`optimize` / `map` default to a **shared per-node queue** (`keep_data_ordered=False`). Work is packed per node, then every worker on that node pulls the next item, so a slow worker does not leave others idle. Set `keep_data_ordered=True` to keep a static per-worker slice (required for `use_checkpoint` and `align_chunking`).

Local `output_dir` writes chunks in place. Remote inputs and outputs use the streaming downloader (`adownload_file` / `aupload_file`, obstore when available).

```python
import numpy as np
import litdata as ld


def random_images(index):
    array = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    return {
        "index": index,
        "image": ld.Image(array=array, quality=95, format="jpeg"),
        "class": np.random.randint(10),
    }


if __name__ == "__main__":
    # The optimize function writes data in an optimized format.
    ld.optimize(
        fn=random_images,  # the function applied to each input
        inputs=list(range(1000)),  # the inputs to the function (here it's a list of numbers)
        output_dir="fast_data",  # optimized data is stored here
        num_workers=4,  # The number of workers on the same machine
        chunk_bytes="64MB",  # size of each chunk
        keep_data_ordered=False,  # default: shared queue (set True to keep input order)
    )
```


### Shared queue vs ordered (skewed local files)

`scripts/bench/bench_node_queue.py --files 4000 --workers 8` (first 500 files are 1 MiB). Previously, unordered optimize sat on a 200s empty-queue timeout after work finished.

| Implementation | Mode | Time | Throughput |
|----------------|------|-----:|-----------:|
| Legacy (old default) | `keep_data_ordered=True` | 23.7s | 169 files/s |
| Legacy | `keep_data_ordered=False` | 223.6s | 18 files/s |
| Current | `keep_data_ordered=True` | 22.9s | 175 files/s |
| Current (**default**) | `keep_data_ordered=False` | **18.8s** | 213 files/s |

Shared-queue **before → after: ~12×**. Shared-queue default vs previous ordered default: **1.22×**.

### Local / remote input × output

`python scripts/bench/bench_node_queue.py --files 200 --workers 4 --io-matrix` (first 50 files are 1 MiB).

| Topology | Ordered | Shared | Speedup |
|----------|--------:|-------:|--------:|
| local → local | 6.55s | **2.96s** | 2.21× |
| remote → local | 7.44s | **3.48s** | 2.14× |
| local → remote | 10.98s | **6.51s** | 1.69× |
| remote → remote | 11.48s | **8.55s** | 1.34× |

Shared queue balances uneven workers. It does not change later `StreamingDataset` throughput.

</details>

<details>
  <summary>Use a <code>Queue</code> as input for optimizing data <a id="queue-input"></a></summary>
&nbsp;

Sometimes you don’t have a static list of inputs to optimize — instead, you have a stream of data coming in over time. In such cases, you can use a multiprocessing.Queue to feed data into the optimize() function.

- This is especially useful when you're collecting data from a remote source like a web scraper, socket, or API.

- You can also use this setup to store `replay buffer` data during reinforcement learning and later stream it back for training.

```python
from multiprocessing import Process, Queue
from litdata.processing.data_processor import ALL_DONE
import litdata as ld
import time


def yield_numbers():
    for i in range(1000):
        time.sleep(0.01)
        yield (i, i**2)


def data_producer(q: Queue):
    for item in yield_numbers():
        q.put(item)

    q.put(ALL_DONE)  # Sentinel value to signal completion


def fn(index):
    return index  # Identity function for demo


if __name__ == "__main__":
    q = Queue(maxsize=100)

    producer = Process(target=data_producer, args=(q,))
    producer.start()

    ld.optimize(
        fn=fn,  # Function to process each item
        queue=q,  # stream data from this queue
        output_dir="fast_data",  # Where to store optimized data
        num_workers=2,
        chunk_size=100,
        mode="overwrite",
    )

    producer.join()
```

> Note: Using queues to optimize your dataset impacts optimization time, not streaming speed.

> Irrespective of number of workers, you only need to put one sentinel value to signal completion.
>
> It'll be handled internally by LitData.

</details>

<details>
  <summary>Merge datasets <a id="merge-datasets"></a></summary>
&nbsp;

Merge multiple optimized datasets into one.

```python
import numpy as np

from litdata import Image, StreamingDataset, merge_datasets, optimize


def random_images(index):
    array = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    return {
        "index": index,
        "image": Image(array=array, quality=95, format="jpeg"),
        "class": np.random.randint(10),
    }


if __name__ == "__main__":
    out_dirs = ["fast_data_1", "fast_data_2", "fast_data_3", "fast_data_4"]  # or ["s3://my-bucket/fast_data_1", etc.]"
    for out_dir in out_dirs:
        optimize(fn=random_images, inputs=list(range(250)), output_dir=out_dir, num_workers=4, chunk_bytes="64MB")

    merged_out_dir = "merged_fast_data"  # or "s3://my-bucket/merged_fast_data"
    merge_datasets(input_dirs=out_dirs, output_dir=merged_out_dir)

    dataset = StreamingDataset(merged_out_dir)
    print(len(dataset))
    # out: 1000
```

If you wrote chunks yourself (`Cache` / `BinaryWriter`) and only have `{rank}.index.json` shards, finish the dataset:

```python
from litdata import complete_dataset, StreamingDataset

complete_dataset("my_chunks")  # no-op if index.json already exists
StreamingDataset("my_chunks")  # also tries this automatically
```

</details>

<details>
  <summary>Easily modify optimized cloud datasets <a id="modify-datasets"></a></summary>
&nbsp;

Add new data to an existing dataset or start fresh if needed, providing flexibility in data management.

LitData optimized datasets are assumed to be immutable. However, you can make the decision to modify them by changing the mode to either `append` or `overwrite`.

```python
from litdata import optimize, StreamingDataset


def compress(index):
    return index, index**2


if __name__ == "__main__":
    # Add some data
    optimize(
        fn=compress,
        inputs=list(range(100)),
        output_dir="./my_optimized_dataset",
        chunk_bytes="64MB",
    )

    # Later on, you add more data
    optimize(
        fn=compress,
        inputs=list(range(100, 200)),
        output_dir="./my_optimized_dataset",
        chunk_bytes="64MB",
        mode="append",
    )

    ds = StreamingDataset("./my_optimized_dataset")
    assert len(ds) == 200
    assert ds[:] == [(i, i**2) for i in range(200)]
```

The `overwrite` mode will delete the existing data and start from fresh.

</details>

<details>
  <summary>Filter illegal data <a id="filter-data"></a></summary>
&nbsp;

Sometimes, you have bad data that you don't want to include in the optimized dataset. With LitData, yield only the good data sample to include. 


```python
from litdata import optimize, StreamingDataset


def should_keep(index) -> bool:
    # Replace with your own logic
    return index % 2 == 0


def fn(data):
    if should_keep(data):
        yield data


if __name__ == "__main__":
    optimize(fn=fn, inputs=list(range(1000)), output_dir="only_even_index_optimized", chunk_bytes="64MB", num_workers=1)

    dataset = StreamingDataset("only_even_index_optimized")
    data = list(dataset)
    print(data)
    # [0, 2, 4, 6, 8, 10, ..., 992, 994, 996, 998]
```

You can even use try/expect.  

```python
from litdata import optimize, StreamingDataset


def fn(data):
    try:
        yield 1 / data
    except:
        pass


if __name__ == "__main__":
    optimize(
        fn=fn,
        inputs=[0, 0, 0, 1, 2, 4, 0],
        output_dir="only_defined_ratio_optimized",
        chunk_bytes="64MB",
        num_workers=1,
    )

    dataset = StreamingDataset("only_defined_ratio_optimized")
    data = list(dataset)
    # The 0 are filtered out as they raise a division by zero
    print(data)
    # [1.0, 0.5, 0.25]
```
</details>

<details>
  <summary>Reduce memory use for large files <a id="reduce-memory"></a></summary>
&nbsp;

Handle large data files efficiently without using too much of your computer's memory.

**Optimize from parquet** (convert into LitData chunks) when you need tokenization or LitData’s binary format. To **stream parquet without converting**, see [Stream parquet datasets](formats-and-modalities.md#stream-parquet).

When processing large parquet files, `yield` one item at a time to keep memory low:

```python
from pathlib import Path
import pyarrow.parquet as pq
from litdata import optimize
from tokenizer import Tokenizer
from functools import partial


# 1. Define a function to convert the text within the parquet files into tokens
def tokenize_fn(filepath, tokenizer=None):
    parquet_file = pq.ParquetFile(filepath)
    # Process per batch to reduce RAM usage
    for batch in parquet_file.iter_batches(batch_size=8192, columns=["content"]):
        for text in batch.to_pandas()["content"]:
            yield tokenizer.encode(text, bos=False, eos=True)


# 2. Generate the inputs
input_dir = "/teamspace/s3_connections/tinyllama-template"
inputs = [str(file) for file in Path(f"{input_dir}/starcoderdata").rglob("*.parquet")]

# 3. Store the optimized data wherever you want under "/teamspace/datasets" or "/teamspace/s3_connections"
outputs = optimize(
    fn=partial(
        tokenize_fn, tokenizer=Tokenizer(f"{input_dir}/checkpoints/Llama-2-7b-hf")
    ),  # Note: Use HF tokenizer or any others
    inputs=inputs,
    output_dir="/teamspace/datasets/starcoderdata",
    chunk_size=(2049 * 8012),  # Number of tokens to store by chunks. This is roughly 64MB of tokens per chunk.
)
```

</details>

<details>
  <summary>Optimize / map across multiple machines (Lightning Studios) <a id="distributed-optimization"></a></summary>
&nbsp;

On [Lightning Studios](https://lightning.ai/), `num_nodes` and `machine` scale `optimize` / `map` across many machines. This is **not** the same as `num_workers` (processes on one machine).

**How it works**

1. You call `optimize(..., num_nodes=N, machine=...)` (or `map`) inside a Studio.
2. LitData starts a **data-prep job** that re-runs your script on **N** machines.
3. Each machine processes a shard of the inputs (`num_nodes × num_workers` total workers). The last node merges chunk indexes into a single `index.json`.
4. Your local call blocks until the job finishes; open the printed Runs URL to monitor.

Outside Studio, passing `num_nodes` / `machine` raises an error (create a Studio account to use multi-node).

```python
from litdata import optimize, Machine


def compress(index):
    return (index, index**2)


if __name__ == "__main__":
    optimize(
        fn=compress,
        inputs=list(range(100)),
        num_workers=8,  # processes per machine
        output_dir="/teamspace/s3_connections/my-data/optimized-v1",  # durable bucket (recommended)
        chunk_bytes="64MB",
        num_nodes=32,  # machines in the job
        machine=Machine.DATA_PREP,  # or omit to use the current Studio machine type
    )
```

**Where outputs land**

| `output_dir` | Result |
|--------------|--------|
| `/teamspace/s3_connections/...`, `/teamspace/datasets/...`, `s3://...`, `gs://...` | Written directly to that store (**recommended**) |
| Local or `/teamspace/studios/this_studio/...` | Remapped to the job’s **artifacts** storage; the Studio UI may also expose it under `/teamspace/jobs/<job>/...` |

```python
from litdata import StreamingDataset

# Prefer the same connection / cloud URL you wrote to:
dataset = StreamingDataset("/teamspace/s3_connections/my-data/optimized-v1")
```

The same `num_nodes` / `machine` pattern works with `map`. See also [Parallelize transforms and data optimization](../../README.md#transform-datasets).

</details>

## Security, debugging, and profiling

<details>
  <summary>Encrypt and decrypt data at chunk or sample level <a id="encrypt-decrypt"></a></summary>
&nbsp;

Encrypt optimized data at **sample** or **chunk** level. Built-ins: `FernetEncryption` and `RSAEncryption` (`litdata.utilities.encryption`). Requires the `cryptography` package. **Not supported for Mosaic MDS.**

| `level` | Meaning |
|---------|---------|
| `"sample"` (default) | Encrypt each sample independently |
| `"chunk"` | Encrypt whole chunks |

**Fernet (symmetric)**

```python
from litdata import optimize, StreamingDataset
from litdata.utilities.encryption import FernetEncryption

fernet = FernetEncryption(password="your_secure_password", level="sample")  # or level="chunk"
data_dir = "s3://my-bucket/optimized_data"


def fn(index):
    return {"index": index, "value": index**2}


if __name__ == "__main__":
    optimize(
        fn=fn,
        inputs=list(range(5)),
        num_workers=1,
        output_dir=data_dir,
        chunk_bytes="64MB",
        encryption=fernet,
    )
    fernet.save("fernet.pem")  # persist salt/level; keep the password safe

# Later — load key material with the same password
fernet = FernetEncryption.load("fernet.pem", password="your_secure_password")
ds = StreamingDataset(input_dir=data_dir, encryption=fernet)
```

**RSA (asymmetric)**

```python
from litdata.utilities.encryption import RSAEncryption

rsa = RSAEncryption(password="your_secure_password", level="sample")  # or "chunk"
optimize(fn=fn, inputs=list(range(5)), output_dir=data_dir, chunk_bytes="64MB", encryption=rsa)
rsa.save("rsa.pem")

rsa = RSAEncryption.load("rsa.pem", password="your_secure_password")
ds = StreamingDataset(input_dir=data_dir, encryption=rsa)
```

**Custom algorithm** — subclass `Encryption` and implement `encrypt` / `decrypt` / `save` / `load` / `state_dict` / `algorithm`.

</details>

<details>
  <summary>Profile data loading speed <a id="profile-loading"></a></summary>
&nbsp;

`StreamingDataLoader` can record a **viztracer** Chrome trace of the DataLoader worker loop so you can see where time goes (fetch, deserialize, collate, IPC).

### Prerequisites

```bash
pip install viztracer
```

Profiling requires **`num_workers >= 1`** (raises otherwise). On multi-GPU, only **global rank 0** installs the worker profiler.

### Usage

```python
from litdata import StreamingDataset, StreamingDataLoader

dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True, drop_last=True)

loader = StreamingDataLoader(
    dataset,
    batch_size=64,
    num_workers=4,
    profile_batches=20,  # record this many batches (int), or True for the whole run
    profile_skip_batches=5,  # warm up / skip cold-start batches before recording
    profile_dir="./profiles",  # where to write result.json (default: cwd)
)

for batch in loader:
    train_step(batch)
    # after profile_batches (+ skip) complete, worker 0 saves the trace and prints the path
```

| Arg | Default | Meaning |
|-----|---------|---------|
| `profile_batches` | `False` | `int` → stop after that many **recorded** batches; `True` → profile until the iterator ends; `False` → off |
| `profile_skip_batches` | `0` | Batches to skip before the tracer starts (useful to skip cache cold-start) |
| `profile_dir` | current working directory | Directory for `result.json` (overwrites an existing file) |

Only **worker 0** is instrumented. When an `int` is used, the tracer wraps `fetcher.fetch` and stops after `profile_skip_batches + profile_batches` fetch calls. When `True`, tracing runs for the lifetime of that worker loop.

### View the trace

```bash
# Option A — Chrome
# open chrome://tracing and load profiles/result.json

# Option B — Perfetto (often better for large traces)
# open https://ui.perfetto.dev and load the same file
```

### Tips

- Delete or change `profile_dir` between runs — LitData removes an existing `result.json` before starting.
- Pair with a wiped chunk cache if you care about **cold** epoch behavior (`litdata cache clear`).
### cProfile (main + worker 0)

Stdlib statistical profile of **the parent process** (queue wait, unpickle, collate handoff) and **worker 0** (fetch, decode, transforms). No extra package.

```python
loader = StreamingDataLoader(
    dataset,
    batch_size=64,
    num_workers=4,
    profile_cprofile=True,
    profile_dir="./profiles",
)

for batch in loader:
    train_step(batch)
# writes profiles/cprofile_main.prof + cprofile_worker0.prof (and .txt summaries)
```

```bash
python -m pstats profiles/cprofile_worker0.prof
# then: sort tottime   stats 30
```

Do not set `profile_cprofile` and `profile_batches` together — both install a `sys.setprofile` hook. With `num_workers=0` only the main file is written. The parent profiler starts **after** workers spawn so fork does not inherit an active cProfile.

- For deeper LitData internals (download / read / delete timeline), use `enable_tracer()` + [Litracer](https://github.com/Lightning-AI/litracer) instead — see [Debug & Profile LitData](#debug-profile). That path is complementary: viztracer = DataLoader worker CPU timeline; cProfile = function self/cum time; Litracer = LitData pipeline events.

</details>

<details>
  <summary>Debug and profile LitData with logs and Litracer <a id="debug-profile"></a></summary>

&nbsp;

`enable_tracer()` records the streaming pipeline (download vs read vs delete vs batch) as one-line events. [Litracer](https://github.com/Lightning-AI/litracer) converts that log into a Chrome / [Perfetto](https://ui.perfetto.dev) trace.

This is complementary to [`profile_batches`](#profile-loading) (viztracer = DataLoader worker **CPU**; Litracer = LitData **pipeline** events).

<img width="1439" alt="431247797-0e955e71-2f9a-4aad-b7c1-a8218fed2e2e" src="https://github.com/user-attachments/assets/4e40676c-ba0b-49af-acac-975977173669" />

```python
import litdata as ld
from litdata.debugger import enable_tracer

# Call once per process, before the DataLoader. Delete an existing log before re-tracing (append).
enable_tracer(level="chunk", log_file="litdata_debug.log")
# level="batch" | "chunk" (default) | "sample" | "debug" | "off"
# enable_tracer(categories=["download", "read", "delete"])

if __name__ == "__main__":
    dataset = ld.StreamingDataset("s3://my-bucket/my-data", shuffle=True)
    for batch in ld.StreamingDataLoader(dataset, batch_size=64, num_workers=8):
        ...
```

| Level | Events |
| ----- | ------ |
| `batch` | Epoch + per-batch spans, plus crashes |
| `chunk` (default) | + `download`, `read`, `delete`, `decompress`, `prefetch` |
| `sample` | + per-item `__getitem__` (high volume) |
| `debug` | + `.cnt` lock refcount spans |
| `off` | Disable |

Event **names** are stable (`download`, `read`, `delete`, `batch`, `sample`, `crash`). Chunk / sample indexes live in args so Perfetto groups all downloads together. Each line is `key: value;` pairs with Chrome **microsecond** timestamps. Crashes are a one-line instant (`ph: I`, `name: crash`); the Python traceback is printed to **stderr**, not the log file (a multi-line `logger.exception` would break Litracer).

Env overrides: `LITDATA_LOG_FILE`, `LITDATA_TRACE_LEVEL`, `LITDATA_TRACE_CATEGORIES` (comma-separated). Tracer calls are no-ops when tracing is off.

1. Generate the log:

    ```bash
    python train.py   # writes litdata_debug.log
    ```

2. Install [Litracer](https://github.com/Lightning-AI/litracer) (Go 1.23+):

    ```bash
    git clone https://github.com/Lightning-AI/litracer.git
    cd litracer && go build -o litracer .
    ```

    Or `go install github.com/deependujha/litracer@latest` (published Go module path). Until `go.mod` is renamed, `go install github.com/Lightning-AI/litracer@latest` does not work. Release binaries: [GitHub Releases](https://github.com/Lightning-AI/litracer/releases).

3. Convert and open in Perfetto:

    ```bash
    litracer --quiet --validate -o litdata_trace.json.gz litdata_debug.log
    litracer --quiet --cat download,read,delete -o io.json.gz litdata_debug.log
    # open the .json.gz at https://ui.perfetto.dev (preferred) or chrome://tracing
    ```

    `--quiet` prints a one-line summary (per-category durations, unmatched B/E, crashes). `--cat` keeps only those categories. Matched B/E pairs become complete (`ph: X`) spans unless `--no-complete`. Default output is gzip Chrome JSON (`.json.gz`) — both Perfetto and `chrome://tracing` open it; pass `-o file.json` for uncompressed.

- For trace files `> 2GB`, see [Perfetto large traces](https://perfetto.dev/docs/visualization/large-traces).
- If you connect Perfetto to the RPC server, prefer Chrome over Brave (Brave often does not autodetect the RPC server).

**Multi-worker `s3://` `FileNotFoundError` after ~120s:** `num_workers=0` working while `num_workers>0` fails usually means the DataLoader parent started obstore (tokio) before fork and worker GETs hung. Current LitData fetches `index.json` with boto3 so workers can lazy-init obstore; they fall back to boto3 if the parent already started the runtime. On Studio R2 / `lightning_storage`, the same symptom can be a prefetch-thread crash (`data_connection_id` / `endpoint_url` into `boto3.Session`) — look for `[litdata] PrepareChunksThread CRASHED` on stderr and a `crash` instant in the trace.

</details>

---
