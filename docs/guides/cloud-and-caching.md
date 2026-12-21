# Cloud storage and caching

[← Back to README](../../README.md)

## Cloud storage, caching, and POSIX-fast

<details>
  <summary>Stream from multiple cloud providers <a id="cloud-providers"></a></summary>

&nbsp;

The `StreamingDataset` provides support for reading optimized datasets from common cloud storage providers like AWS S3, Google Cloud Storage (GCS), and Azure Blob Storage. Below are examples of how to use StreamingDataset with each cloud provider.

```python
import os
import litdata as ld

# Read data from AWS S3 using boto3
aws_storage_options = {
    "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
    "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
}
# You can also pass the session options. (for boto3 only)
aws_session_options = {
    "profile_name": os.environ["AWS_PROFILE_NAME"],  # Required only for custom profiles
    "region_name": os.environ["AWS_REGION_NAME"],  # Required only for custom regions
}
dataset = ld.StreamingDataset(
    "s3://my-bucket/my-data", storage_options=aws_storage_options, session_options=aws_session_options
)

# Read Data from AWS S3 with Unsigned Request using boto3
import botocore.config

aws_storage_options = {
    "config": botocore.config.Config(
        retries={"max_attempts": 1000, "mode": "adaptive"},  # Configure retries for S3 operations
        signature_version=botocore.UNSIGNED,  # Use unsigned requests
    )
}
dataset = ld.StreamingDataset("s3://my-bucket/my-data", storage_options=aws_storage_options)

aws_storage_options = {
    "AWS_ACCESS_KEY_ID": os.environ["AWS_ACCESS_KEY_ID"],
    "AWS_SECRET_ACCESS_KEY": os.environ["AWS_SECRET_ACCESS_KEY"],
    "S3_ENDPOINT_URL": os.environ["AWS_ENDPOINT_URL"],  # Required only for custom endpoints
}
dataset = ld.StreamingDataset("s3://my-bucket/my-data", storage_options=aws_storage_options)


# Read data from GCS
gcp_storage_options = {
    "project": os.environ["PROJECT_ID"],
}
dataset = ld.StreamingDataset("gs://my-bucket/my-data", storage_options=gcp_storage_options)

# Read data from Azure
azure_storage_options = {
    "account_url": f"https://{os.environ['AZURE_ACCOUNT_NAME']}.blob.core.windows.net",
    "credential": os.environ["AZURE_ACCOUNT_ACCESS_KEY"],
}
dataset = ld.StreamingDataset("azure://my-bucket/my-data", storage_options=azure_storage_options)
```

</details>

<details>
  <summary>Resolve any path or cloud URL (local, S3, GCS, R2, Azure, HF, Studio) <a id="resolve-paths"></a></summary>

&nbsp;

LitData **resolves** every dataset path you pass to `StreamingDataset`, `StreamingRawDataset`, `optimize`, `map`, and related APIs. You write one path string; LitData figures out whether to read locally, download from object storage, or (inside [Lightning Studios](https://lightning.ai/)) talk **directly to the bucket** behind a `/teamspace/...` mount instead of going through slow FUSE I/O.

### Supported URI schemes

| Scheme | Example | Use when |
|--------|---------|----------|
| Local path | `./data` or `/data/imagenet` | Files on disk |
| `s3://` | `s3://my-bucket/optimized` | AWS S3 |
| `gs://` | `gs://my-bucket/optimized` | Google Cloud Storage |
| `r2://` | `r2://my-bucket/optimized` | Cloudflare R2 |
| `azure://` | `azure://container/optimized` | Azure Blob Storage |
| `hf://` | `hf://datasets/org/name/data` | Hugging Face datasets (parquet) |
| `local:` | `local:/mnt/nfs/dataset` | Network / shared drive (LitData still caches chunks locally to reduce NAS load) |

```python
from litdata import StreamingDataset, optimize

# Same APIs — only the path changes
StreamingDataset("s3://my-bucket/fast_data", shuffle=True, drop_last=True)
StreamingDataset("gs://my-bucket/fast_data")
StreamingDataset("r2://my-bucket/fast_data", storage_options={...})
StreamingDataset("azure://my-container/fast_data", storage_options={...})
StreamingDataset("hf://datasets/org/name/data")
StreamingDataset("local:/data/shared-drive/some-data")
StreamingDataset("/var/data/fast_data")  # plain local directory
```

Pass cloud credentials with `storage_options` (and optional `session_options` for boto3 profiles/regions). See [Stream from multiple cloud providers](#cloud-providers).

### Cache directory vs remote URL

By default LitData caches downloaded chunks under `~/.lightning/chunks` (override with `cache_dir=` or `LITDATA_CACHE_DIR`). When the cache location and the dataset URL must differ, use `Dir`:

```python
from litdata import StreamingDataset
from litdata.streaming.resolver import Dir

dataset = StreamingDataset(Dir(path="/fast-ssd/cache/run-1", url="s3://my-bucket/fast_data"))
# Equivalent:
dataset = StreamingDataset("s3://my-bucket/fast_data", cache_dir="/fast-ssd/cache/run-1")
```

```bash
export LITDATA_CACHE_DIR=/fast-ssd/cache
litdata cache path    # show active cache directory
litdata cache clear   # wipe cached chunks
```

### Date/time path templates

Embed a `strftime` pattern in `{...}` and LitData expands it to the current time (useful for versioned `output_dir`s):

```python
# e.g. on 2025-05-05 → ".../run_2025-05-05"
optimize(
    fn=fn,
    inputs=inputs,
    output_dir="s3://my-bucket/datasets/run_{%Y-%m-%d}",
    chunk_bytes="64MB",
)
```

### Lightning Studio `/teamspace/...` paths

In Lightning Studios, data connections appear under `/teamspace/...`. **Prefer these paths in LitData**: object-store connections use their backing URL and temporary credentials when needed. Mounted Lightning Storage filesystems are read and written in place, without redirecting the dataset to a download cache.

| Path prefix | What LitData does |
|-------------|-------------------|
| `/teamspace/studios/this_studio/...` | Local Studio workspace disk (not a cloud URL) |
| `/teamspace/studios/<other_studio>/...` | Resolves to that Studio’s content bucket (`s3://` or `gs://`) |
| `/teamspace/s3_connections/<name>/...` | Direct S3 to the connection’s bucket |
| `/teamspace/gcs_connections/<name>/...` | Direct GCS |
| `/teamspace/s3_folders/<name>/...` | S3 folder connection |
| `/teamspace/gcs_folders/<name>/...` | GCS folder connection |
| `/teamspace/lightning_storage/<name>/...` | Direct R2 for object-store connections; in-place file access for mounted filesystems |
| `/teamspace/datasets/...` | Teamspace datasets mount → project datasets bucket |

```python
from litdata import StreamingDataset, StreamingRawDataset, optimize

# Stream optimized data from an attached S3 connection (direct bucket download)
dataset = StreamingDataset("/teamspace/s3_connections/my-data-1/fast_data", shuffle=True, drop_last=True)

# Stream raw files from a connection
raw = StreamingRawDataset("/teamspace/s3_connections/my-bucket-1/raw")


# Optimize *into* a connection — chunks upload straight to the bucket
def should_keep(data):
    if data % 2 == 0:
        yield data


if __name__ == "__main__":
    optimize(
        fn=should_keep,
        inputs=list(range(1000)),
        output_dir="/teamspace/s3_connections/my-data-1/output",
        chunk_bytes="64MB",
        num_workers=1,
    )
```

**Tips**

- Version remote outputs (`.../v2`, `.../run_{%Y-%m-%d}`). Optimized datasets are immutable unless you pass `mode="append"` or `mode="overwrite"`.
- Outside Studio, use `s3://` / `gs://` / … with your own credentials — `/teamspace/...` resolution needs Lightning Studio environment variables.
- `optimize` / `map` with `num_nodes` launch a Studio **job** (not local multi-process). Prefer a connection / cloud `output_dir`; local / `this_studio` optimize outputs go to job artifacts (UI may show `/teamspace/jobs/...`). Details: [distributed optimization](processing-and-debugging.md#distributed-optimization).

</details>

<details>
  <summary>Limit local cache space <a id="limit-cache"></a></summary>
&nbsp;

Control how much disk the local chunk cache may use. Downloaded chunks are deleted after use once the cache exceeds the limit.

Default `max_cache_size` is **`None`**: LitData uses **75% of currently free disk** and still leaves **≥50GB** free when the volume is large enough for checkpoints. Pass `"100G"` / `"50GB"` for a fixed budget, or a float (`0.90`) for that fraction of currently free space. `MAX_CACHE_SIZE` overrides the constructor (size or fraction).

Peak disk in flight is roughly:

```
num_workers × max_pre_download × mean_chunk_size
```

Keep `max_cache_size` comfortably above that peak. For remote datasets, async chunk prefetch often raises `max_pre_download` to **≥4** automatically — see [async prefetch & environment variables](#async-prefetch-env).

```python
from litdata import StreamingDataset

dataset = StreamingDataset(
    "s3://my-bucket/my-data",
    max_cache_size="10GB",
    max_pre_download=4,  # chunks each worker may prefetch (default 2; async may floor to 4)
)
```

</details>

<details>
  <summary>Async chunk prefetch and environment variables <a id="async-prefetch-env"></a></summary>
&nbsp;

### Async chunk prefetch

LitData can overlap **remote chunk downloads** with training using `asyncio` inside each DataLoader worker’s prepare thread. This is **not** an async DataLoader — your loop stays:

```python
for batch in StreamingDataLoader(dataset, batch_size=64, num_workers=8):
    train_step(batch)
```

| Situation | Async prefetch |
|-----------|----------------|
| Remote dataset (`s3://`, `gs://`, …) | **On** by default |
| Local-only dataset | **Off** by default |
| `LITDATA_ASYNC_CHUNK_PREFETCH=1` | Force on |
| `LITDATA_ASYNC_CHUNK_PREFETCH=0` | Force off |

When async is on, LitData raises `max_pre_download` to at least **4** so `asyncio.gather` has enough in-flight downloads (override with `LITDATA_ASYNC_MIN_PRE_DOWNLOAD`; set `0` to disable the floor). Concurrent GETs are capped by `LITDATA_ASYNC_DOWNLOAD_CONCURRENCY` (default **8**). The prepare thread drains the prefetch queue up to that gather width whenever a cache slot is free. Peak disk ≈ `num_workers × max_pre_download × chunk_size` — size `max_cache_size` accordingly.

The reader does **not** poll the cache directory for each chunk. After a download finishes, the downloader atomically `os.replace`s the temp file and sets an in-process `Event`. Compressed chunks set that Event only after decompress publishes the readable `.bin`. Other DataLoader workers still fall back to a short filesystem check (Events are per process).

```bash
# Debugging download/delete races — force synchronous downloads
export LITDATA_ASYNC_CHUNK_PREFETCH=0

# Keep max_pre_download=2 even with async enabled
export LITDATA_ASYNC_MIN_PRE_DOWNLOAD=0

# Cap overlapping remote GETs (default 8)
export LITDATA_ASYNC_DOWNLOAD_CONCURRENCY=4
```

### Common environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `LITDATA_CACHE_DIR` | `~/.lightning/chunks` | Default chunk cache directory |
| `LITDATA_ITEM_SHUFFLE_WINDOW` | `256` | In-chunk shuffle block size when `item_shuffle_window` is omitted (`0` = full permute) |
| `LITDATA_ASYNC_CHUNK_PREFETCH` | on for remote | `0`/`1` force async chunk download overlap |
| `LITDATA_ASYNC_MIN_PRE_DOWNLOAD` | `4` | Floor for `max_pre_download` when async is on (`0` = no floor) |
| `LITDATA_ASYNC_DOWNLOAD_CONCURRENCY` | `8` | Max in-flight chunk GETs per gather |
| `LITDATA_OBSTORE_STREAM_MIN_CHUNK_MIB` | `8` | S3 obstore stream chunk size (MiB) |
| `MAX_WAIT_TIME` | `120` | Seconds to wait for a chunk before error |
| `FORCE_DOWNLOAD_TIME` | `30` | Seconds before force re-download of a missing chunk |
| `LITDATA_CHECK_UPDATES` | unset | `1` enables the PyPI upgrade tip (off by default) |
| `LITDATA_DISABLE_VERSION_CHECK` | on unless updates enabled | `1` skips the upgrade tip |
| `HF_TOKEN` | — | Gated Hugging Face datasets |
| `DEBUG_LITDATA` / `PRINT_DEBUG_LOGS` | `0` | Internal debug / stdout logs |
| `LITDATA_LOG_FILE` | `litdata_debug.log` | `enable_tracer()` output path |
| `LITDATA_TRACE_LEVEL` | unset | `batch` / `chunk` / `sample` / `debug` / `off` (see [Debug & Profile](processing-and-debugging.md#debug-profile)) |
| `LITDATA_TRACE_CATEGORIES` | from level | Comma-separated cats, e.g. `download,read,delete` |

Multi-node `optimize`/`map` on Studios also uses `DATA_OPTIMIZER_*` (set by the platform). Full catalog (debug logs, Studio injects, torchrun): see the LitData skill `reference/env-vars.md` when using agent skills, or the source modules `constants.py` / `async_prefetch.py`.

</details>

<details>
  <summary>Change cache directory path <a id="cache-directory"></a></summary>
&nbsp;

Specify where cached chunk files are stored.

```python
from litdata import StreamingDataset
from litdata.streaming.cache import Dir

# Simple: dedicated cache directory
dataset = StreamingDataset("s3://my-bucket/my_optimized_dataset", cache_dir="/path/to/your/cache")

# Or when cache path and remote URL should differ:
dataset = StreamingDataset(input_dir=Dir(path="/path/to/your/cache", url="s3://my-bucket/my_optimized_dataset"))
```

Global default without passing `cache_dir` every time:

```bash
export LITDATA_CACHE_DIR=/path/to/your/cache
```

CLI:

```bash
litdata cache path    # print the active cache directory
litdata cache clear   # delete cached chunks
```

</details>

<details>
  <summary>Optimize loading on networked drives <a id="networked-drives"></a></summary>
&nbsp;

Optimize data handling for computers on a local network to improve performance for on-site setups.

On-prem compute nodes can mount and use a network drive. A network drive is a shared storage device on a local area network. In order to reduce their network overload, the `StreamingDataset` supports `caching` the data chunks.

```python
from litdata import StreamingDataset

dataset = StreamingDataset(input_dir="local:/data/shared-drive/some-data")
```

</details>

<details>
  <summary>Direct reads on Linux NFS <a id="direct-reads-on-linux-nfs"></a></summary>
&nbsp;

For a working set larger than client RAM, direct I/O can avoid filling the client's
page cache with streamed payloads. It is an opt-in performance option: benchmark
it with your access pattern. Server-side caches still apply. This support is
currently limited to Linux x86_64/aarch64 and regular files on NFS; other
filesystems raise an error rather than silently using buffered reads.

For LitData window reads, no compiler or preload library is needed:

```python
from litdata import StreamingDataset, TemporalArrayLoader

windows = StreamingDataset(
    "/mnt/dataset",
    item_loader=TemporalArrayLoader(),
    window_direct_io=True,
)
sample = windows.read_window(0, start=128, frames=64)
```

`window_direct_io=True` supports `read_window` and `aread_window` on uncompressed,
unencrypted datasets. It disables the window mmap path and ordinary dataset
indexing/iteration. Keep sampling in your application and call window reads from
your DataLoader workers. Defaults remain unchanged.

Custom Python loaders can use the same reader without converting to LitData:

```python
from litdata.utilities.direct_io import open_nfs_direct

with open_nfs_direct("/mnt/dataset/payload.bin") as handle:
    handle.seek(123)
    data = handle.read(4096)
```

This returns an unbuffered, read-only `FileIO` handle. Open it inside each worker,
close it normally, and handle short reads when an exact byte count is required.
Linux NFS permits unaligned byte ranges; this helper does not generalize that
assumption to local disks. Do not mmap the same payload or modify files during reads.

### Experimental launcher for Lance and other native readers

A native reader opens its own files, so the Python opener above cannot change its
behavior. The launcher below builds a small C preload helper and starts your
command with it. A system C compiler (`cc`) and mounted `/proc` are required.
Only read-only regular files under the resolved root with the selected suffixes
receive `O_DIRECT`. Metadata and writes retain their existing behavior.

```bash
python -m litdata.utilities.direct_io \
  --root /mnt/dataset --suffix .lance -- \
  python train.py --data /mnt/dataset
```

Use `--suffix .bin` for a native reader of binary payload files, or repeat
`--suffix` to select several types. Run from a foreground terminal and wait for
all workers to finish. The temporary compiled helper is removed when the command
exits. A Python application can use `nfs_direct_io_environment(root,
suffixes=[".lance"])` as a context manager and pass its returned environment to
`subprocess.run(..., env=env, check=True)`.

This is experimental integration support, not an upstream Lance configuration
option. It supports dynamically linked libc `open`/`openat` readers, including the
tested Lance `file+uring` path. It does not enable io_uring by itself, change
already-open files, or affect the current Python process. Readers using mmap,
static binaries, raw open syscalls, or io_uring open operations are unsupported.
Do not use it for applications that detach workers after their parent exits.
Use an immutable dataset and verify the reader's actual direct-I/O path before
interpreting cache-bypass or throughput results. No speedup is guaranteed.

</details>
