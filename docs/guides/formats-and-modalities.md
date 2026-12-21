# Formats and modalities

[← Back to README](../../README.md)

## Modality reference <a id="media-types"></a>

Wrap file inputs with typed leaves (`Text`, `Image`, `Audio`, `Video`, `File`, `Graph`, ...) so LitData knows which serializer to use and never mistakes a caption string for a file path. `path=` and `bytes=` store bytes as-is; `array=`, `image=`, and `mesh=` encode on write.

<table width="100%">
<tr>
<th align="left">Type</th>
<th align="left">Write</th>
<th align="left">Stream</th>
</tr>
<tr><td colspan="3"><strong>Text</strong></td></tr>
<tr>
<td valign="top"><a href="../../examples/modality/text.py">Text</a></td>
<td><code>Text(path="a.txt")</code><br><code>Text(bytes=utf8)</code><br><code>Text(text="a caption")</code></td>
<td><code>text</code> (<code>str</code>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/text.py">Tokens</a></td>
<td><code>Tensor(array=token_ids)</code><br><code>optimize(..., item_loader=TokensLoader())</code></td>
<td><code>tokens</code> (1-D <code>Tensor</code>, length <code>block_size</code> — <a href="streaming-and-mixtures.md#llm-training">LLM training</a>)</td>
</tr>
<tr><td colspan="3"><strong>Image</strong></td></tr>
<tr>
<td valign="top"><a href="../../examples/modality/image.py">Image</a></td>
<td><code>Image(path="a.jpg")</code><br><code>Image(bytes=jpeg)</code><br><code>Image(array=hwc, quality=95, format="jpeg")</code></td>
<td><code>image</code> (CHW <code>Tensor</code>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/jpeg.py">Jpeg</a></td>
<td><code>Jpeg(path="a.jpg")</code><br><code>Jpeg(array=hwc, quality=95)</code></td>
<td><code>image</code> (CHW <code>Tensor</code>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/jpeg_array.py">JpegArray</a></td>
<td><code>JpegArray(images=[Jpeg(path=p) for p in frames])</code></td>
<td><code>images</code> (list of CHW <code>Tensor</code>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/pil.py">Pil</a></td>
<td><code>Pil(path="a.png")</code><br><code>Pil(image=pil_img, mode="RGB")</code></td>
<td><code>PIL.Image</code></td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/tiff.py">Tiff</a></td>
<td><code>Tiff(path="a.tif")</code><br><code>Tiff(array=hw)</code></td>
<td>NumPy <code>ndarray</code></td>
</tr>
<tr><td colspan="3"><strong>Audio and video</strong></td></tr>
<tr>
<td valign="top"><a href="../../examples/modality/audio.py">Audio</a></td>
<td><code>Audio(path="a.wav")</code><br><code>Audio(bytes=wav)</code><br><code>Audio(array=wave, sampling_rate=16000)</code></td>
<td><code>audio["array"]</code>, <code>audio["sampling_rate"]</code></td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/video.py">Video</a></td>
<td><code>Video(path="c.mp4")</code><br><code>Video(bytes=mp4)</code><br><code>Video(array=frames, fps=25)</code></td>
<td><code>video.get_frames_at(0)</code>, <code>video.get_frames_in_range(0, 8)</code></td>
</tr>
<tr><td colspan="3"><strong>File and document</strong></td></tr>
<tr>
<td valign="top"><a href="../../examples/modality/file.py">File</a></td>
<td><code>File(path="doc.bin")</code><br><code>File(bytes=blob)</code></td>
<td>raw <code>bytes</code></td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/pdf.py">Pdf</a></td>
<td><code>Pdf(path="p.pdf")</code><br><code>Pdf(pdf=pdfplumber_doc)</code></td>
<td><code>pdf.pages[0]</code> (<code>pdfplumber</code>)</td>
</tr>
<tr><td colspan="3"><strong>3D and volume</strong></td></tr>
<tr>
<td valign="top"><a href="../../examples/modality/mesh.py">Mesh</a></td>
<td><code>Mesh(path="m.glb")</code><br><code>Mesh(mesh=trimesh_obj, file_type="glb")</code></td>
<td><code>mesh.vertices</code> (<code>trimesh</code>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/nifti.py">Nifti</a></td>
<td><code>Nifti(path="v.nii.gz")</code><br><code>Nifti(array=vol, affine=np.eye(4))</code></td>
<td><code>nifti.get_fdata()</code> (<code>nibabel</code>)</td>
</tr>
<tr><td colspan="3"><strong>Array, graph, and parquet</strong></td></tr>
<tr>
<td valign="top"><a href="../../examples/modality/numpy_array.py">NumPy</a></td>
<td><code>np.load("a.npy")</code><br><code>np.zeros((3, 4, 4))</code></td>
<td>NumPy <code>ndarray</code></td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/tensor.py">Tensor</a></td>
<td><code>Tensor(array=torch.randn(3, 4, 4))</code></td>
<td><code>Tensor</code> (1-D token IDs use <code>TokensLoader</code>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/graph.py">Graph</a></td>
<td><code>Data(x=..., edge_index=..., y=...)</code><br><code>Graph(x=..., edge_index=..., y=...)</code><br><code>Graph(data=pyg_data)</code></td>
<td>PyG <code>Data</code> or <code>Graph</code> (<a href="#pyg-graphs">PyG graphs</a>)</td>
</tr>
<tr>
<td valign="top"><a href="../../examples/modality/parquet.py">Parquet</a></td>
<td>Folder of <code>.parquet</code> files<br><code>StreamingDataset(..., item_loader=ParquetLoader())</code></td>
<td><code>dict</code> of columns (<a href="#stream-parquet">stream parquet</a>)</td>
</tr>
</table>

Full end-to-end recipes: [examples/modality](../../examples/modality).

For temporal arrays, pass `item_loader=TemporalArrayLoader(field_groups=[["clock", "valid"]])` to `optimize()` and call `StreamingDataset(..., item_loader=TemporalArrayLoader()).read_window(index, start=7, frames=64)`. When in-place mmap is disabled (`LITDATA_POSIX_FAST=0`), local window reads issue exact byte-range reads without Python buffering (OS page cache still applies; see [Direct reads on Linux NFS](cloud-and-caching.md#direct-reads-on-linux-nfs) for `O_DIRECT`). Example: [examples/temporal_arrays](../../examples/temporal_arrays).

## Formats, raw files, and modalities

<details>
  <summary>Stream raw files as-is (no optimize) — StreamingRawDataset <a id="stream-raw"></a></summary>
  &nbsp;

`StreamingRawDataset` streams **your existing files** from local disk or cloud storage with **no conversion step**. It is a map-style `torch.utils.data.Dataset`: use a standard PyTorch `DataLoader` (not `StreamingDataLoader`).

**You get raw `bytes`.** LitData does not impose a sample schema — open images with PIL, parse JSONL, decode audio, run your own tokenizer, or pass a `transform=` if you prefer. Grouped items yield `list[bytes]` (e.g. image + mask).

Downloads are **fully asynchronous** and **batched**: when the DataLoader requests a batch, `__getitems__` fetches those files concurrently with `asyncio.gather`. Cloud clients include **built-in retries** for transient network errors.

Use it when you want to train or prototype on JPEGs, masks, audio, JSONL, etc. **immediately**. Switch to [`optimize` → `StreamingDataset`](../../README.md#quick-start) later if you need maximum cloud training throughput.

| | `StreamingRawDataset` | `StreamingDataset` (optimized) |
|--|----------------------|--------------------------------|
| Prep | None — point at a folder | One-time `optimize` → v2 (`.ld2` columnar chunks by default, or `format="v1"` `chunk-*.bin` + `index.json`) |
| Item | **Raw file `bytes`** (you decide how to decode) | Deserialized samples (dict/tensor/…) |
| I/O | Fully async, batched downloads + retries | Chunk prefetch / cache pipeline |
| Loader | `torch.utils.data.DataLoader` | Prefer `StreamingDataLoader` (shuffle, resume) |
| Best for | Instant start, full control over bytes | Highest sustained training I/O |

### Install (cloud)

```bash
pip install "litdata[extras]" s3fs   # Amazon S3
pip install "litdata[extras]" gcsfs  # Google Cloud Storage
# Azure / Studio connections: see Paths & cloud URLs
```

### Quick start

```python
from torch.utils.data import DataLoader
from litdata import StreamingRawDataset
from PIL import Image
import io


def to_image(data: bytes):
    return Image.open(io.BytesIO(data)).convert("RGB")


dataset = StreamingRawDataset(
    "s3://my-bucket/images/",  # also: gs://, azure://, /teamspace/s3_connections/..., local path
    transform=to_image,  # optional; default yields raw bytes
    storage_options={},  # optional cloud credentials / endpoint
)
loader = DataLoader(dataset, batch_size=32, num_workers=8)

for batch in loader:
    train_step(batch)
```

### Constructor knobs

| Arg | Default | Purpose |
|-----|---------|---------|
| `input_dir` | required | Folder URL/path (same [resolver](cloud-and-caching.md#resolve-paths) as optimized streaming) |
| `cache_dir` | LitData default cache | Where the file index (and optional file cache) live |
| `cache_files` | `False` | If `True`, keep downloaded files on disk under `cache_dir` (mirror remote layout) |
| `recompute_index` | `False` | Force re-scan when remote files changed |
| `transform` | `None` | `fn(bytes) -> Any` or `fn(list[bytes]) -> Any` for grouped items |
| `storage_options` | `{}` | Cloud client options |
| `indexer` | `FileIndexer()` | Custom discovery (subclass `BaseIndexer`) |
| `max_concurrent_downloads` | `None` (adaptive) | Per-worker in-flight downloads. `None` = size-aware budget (bandwidth; Little’s-law only for medians &lt;~8 MiB) split across workers; single-process capped at 128. An explicit `int` is used exactly (no silent clamp) |
| `max_prefetch` | `16` | Per-worker sequential look-ahead after each batch (default on). When `num_workers > 1`, effective look-ahead is `min(max_prefetch, 64 // num_workers)` so aggregate stays ~64 items. Pass `0` to disable |
| `prefetch_cache_size` | auto | LRU cap for prefetched items (defaults from `max_prefetch`) |
| `hedge_delay` | `0` | Seconds before a hedged duplicate GET for a slow download (`0` = off, default; opt-in) |
| `range_parallel_threshold` | `0` | Objects ≥ this many bytes use parallel ranged GETs (`0` = whole-object only; opt-in) |
| `item_type` | `"bytes"` | `"bytes"` buffers in RAM; `"path"` returns local cache paths (`cache_files=True` required) |

### Group related files (`setup`)

Default: **one file = one sample**. Override `setup` to filter or group (image + mask, audio + transcript, …). Return either a list of `FileMetadata` or a list of groups (`list[list[FileMetadata]]`).

```python
from collections import defaultdict
from torch.utils.data import DataLoader
from litdata import StreamingRawDataset
from litdata.raw.indexer import FileMetadata


class SegmentationRawDataset(StreamingRawDataset):
    def setup(self, files: list[FileMetadata]) -> list[list[FileMetadata]]:
        # Pair img_001.jpg with img_001.png (mask) by stem
        by_stem: dict[str, dict[str, FileMetadata]] = defaultdict(dict)
        for f in files:
            name = f.path.rsplit("/", 1)[-1]
            stem, _, ext = name.rpartition(".")
            by_stem[stem][ext.lower()] = f
        items = []
        for stem, parts in sorted(by_stem.items()):
            if "jpg" in parts and "png" in parts:
                items.append([parts["jpg"], parts["png"]])
        return items


dataset = SegmentationRawDataset(
    "s3://bucket/seg/",
    transform=lambda pair: (pair[0], pair[1]),  # list[bytes]: [image, mask]
)
loader = DataLoader(dataset, batch_size=16, num_workers=4)
for images, masks in loader:
    ...
```

### Index caching (`index.json.zstd`)

First open scans the tree and writes a compressed file list:

- **Local cache** under your LitData cache dir (fast restart on the same machine)
- **Remote copy** next to the data when possible (e.g. `s3://bucket/files/index.json.zstd`) so every machine skips the scan

```python
# After adding/removing files on the bucket:
dataset = StreamingRawDataset("s3://bucket/files/", recompute_index=True)
```

Do **not** confuse this with optimized LitData’s `index.json` (chunk metadata). Raw indexing only lists files.

### How downloads work

1. DataLoader asks for a batch of indices → `__getitems__`.
2. LitData **asynchronously** downloads those files **in parallel** (`asyncio.gather` + `adownload_fileobj`).
3. Cloud SDKs apply **retries** on transient failures (e.g. S3 adaptive retries).
4. Each item is returned as **`bytes`** (or `list[bytes]` if `setup` grouped files), then optional `transform`.

Your training loop stays normal PyTorch — no async/`await` in user code.

```python
# Default: you own the bytes
dataset = StreamingRawDataset("s3://bucket/files/")
raw: bytes = dataset[0]
# e.g. Image.open(io.BytesIO(raw)), json.loads(raw), np.frombuffer(raw), ...
```

### Tips

- Prefer `num_workers > 0` so worker processes overlap async batch downloads with training. Scale workers toward host vCPUs for network-bound JPEG-sized objects — avoid saturating every vCPU.
- On Linux, after any parent-process dataset I/O, use `DataLoader(..., multiprocessing_context="spawn", persistent_workers=True)` — default `fork` can hang S3 clients in workers.
- Default `max_prefetch=16` enables sequential look-ahead **per DataLoader worker**; shuffled access disables it. Pass `0` to turn off. When `num_workers > 1`, look-ahead and download concurrency both scale down with worker count so aggregate in-flight work stays bounded.
- Prefer an `s3://` / `gs://` URL or `/teamspace/s3_connections/...` so LitData hits the bucket directly ([resolver](cloud-and-caching.md#resolve-paths)) — avoid reading through FUSE.
- Leave `range_parallel_threshold=0` (default) for typical JPEGs; raise it only for large objects where parallel ranged GETs help.
- Best for medium/large files. Tiny objects (≲100 KB) are request-overhead bound — pack with [`optimize`](../../README.md#quick-start) → `StreamingDataset` when I/O plateaus.

### Throughput

On ImageNet val raw over S3 (50 k JPEGs, batch size 64, spawn workers), throughput gains are clearest at **low worker counts / notebooks** (**+20–80%** at ≤8 workers). At **high workers** (≥16), results are roughly **parity within run-to-run noise**.

| workers | before | after | Δ |
|--------:|-------:|------:|--:|
| 0 | 543 | 735 | **+35%** |
| 2 | 816 | 1475 | **+81%** |
| 8 | 4841 | 5718 | **+18%** |
| 16+ | ~6k | ~6k | ~parity |

Useful knobs: `num_workers`, `max_prefetch` (default 16; worker-aware), `download_timeout` (batch-level hang protection). Ranged parallel downloads stay opt-in (`range_parallel_threshold=0`).

</details>

<details>
  <summary>Stream large cloud datasets <a id="stream-large"></a></summary>
&nbsp;

Use data stored on the cloud without needing to download it all to your computer, saving time and space.

Imagine you're working on a project with a huge amount of data stored online. Instead of waiting hours to download it all, you can start working with the data almost immediately by streaming it.

Once you've optimized the dataset with LitData, stream it as follows:
```python
from litdata import StreamingDataset, StreamingDataLoader

dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True)
dataloader = StreamingDataLoader(dataset, batch_size=64)

for batch in dataloader:
    process(batch)  # Replace with your data processing logic
```


Additionally, you can inject client connection settings for [S3](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/core/session.html#boto3.session.Session.client) or GCP when initializing your dataset. This is useful for specifying custom endpoints and credentials per dataset.

```python
from litdata import StreamingDataset

# boto3 compatible storage options for a custom S3-compatible endpoint
storage_options = {
    "endpoint_url": "your_endpoint_url",
    "aws_access_key_id": "your_access_key_id",
    "aws_secret_access_key": "your_secret_access_key",
}

dataset = StreamingDataset("s3://my-bucket/my-data", storage_options=storage_options)
```

Also, you can specify a custom cache directory when initializing your dataset. This is useful when you want to store the cache in a specific location.
```python
from litdata import StreamingDataset

# Initialize the StreamingDataset with the custom cache directory
dataset = StreamingDataset("s3://my-bucket/my-data", cache_dir="/path/to/cache")
```

Any local path, `s3://` / `gs://` / `r2://` / `azure://` / `hf://`, `local:` network drive, or Lightning `/teamspace/...` connection works — see [Resolve any path or cloud URL](cloud-and-caching.md#resolve-paths).

</details>

<details>
  <summary>Stream parquet datasets <a id="stream-parquet"></a></summary>
&nbsp;

Stream existing Parquet files with LitData **without** converting them to LitData chunks — or convert them when you need LitData’s optimized binary format. Hugging Face Hub datasets are covered in [Hugging Face Datasets](../../README.md#huggingface-datasets).

### Stream vs optimize vs map

| Goal | Use |
|------|-----|
| Train on parquet as-is (no conversion) | `index_parquet_dataset` → `StreamingDataset` + `ParquetLoader` |
| Faster I/O / tokenize / custom sample shape | `optimize(fn)` that `yield`s rows from parquet ([reduce memory](processing-and-debugging.md#reduce-memory)) |
| Reshard huge parquet files while mapping | `map(..., reader=ParquetReader(cache_folder, num_rows=...))` |

Each sample from `ParquetLoader` is a **`dict`** (column name → value).

### Prerequisites

```bash
pip install 'litdata[extras]'   # includes polars + pyarrow
# Cloud listing/index extras as needed:
pip install s3fs    # s3://
pip install gcsfs   # gs://
```

### Index a parquet directory

```python
import litdata as ld

ld.index_parquet_dataset(
    "s3://my-bucket/my-parquet-data",  # local path, s3://, gs://, or hf://
    cache_dir=None,  # see table below
    storage_options={},  # cloud credentials / endpoints
    num_workers=4,  # parallel metadata reads
)
```

| Scheme | Where `index.json` is written |
|--------|-------------------------------|
| Local directory | Next to the files, or under `cache_dir` if set |
| `s3://` / `gs://` | **Uploaded to the bucket** at `{url}/index.json` (needs write access) |
| `hf://` | **Local** `cache_dir` (required for HF indexing via this helper) |

**Indexing notes**

- Lists **top-level** `.parquet` files only (not recursive subfolders).
- All files must share the same schema.
- Supported for indexing today: local, `s3://`, `gs://`, `hf://` (not `r2://` / `azure://` yet).
- For Hub datasets, use `StreamingDataset("hf://...")` — see [Hugging Face Datasets](../../README.md#huggingface-datasets).

### Stream with `ParquetLoader`

If the folder looks like parquet and has no `index.json`, `StreamingDataset` now **builds the index automatically**. You still need `ParquetLoader` for local/S3/GCS (it must match `index.json`). `hf://` already auto-indexes and selects the loader.

```python
import litdata as ld
from litdata.streaming.item_loader import ParquetLoader

uri = "s3://my-bucket/my-parquet-data"
dataset = ld.StreamingDataset(
    uri,
    item_loader=ParquetLoader(low_memory=True),  # default: row-group streaming
    # index_path="/path/to/index.json",         # optional if index lives elsewhere
)

# Basename wildcards when the path ends with .parquet:
# dataset = ld.StreamingDataset("s3://bucket/data/train-*.parquet", item_loader=ParquetLoader())

print(dataset[0])  # dict of columns

# Linux + num_workers>0: use spawn (Polars + fork deadlocks)
dataloader = ld.StreamingDataLoader(
    dataset,
    batch_size=4,
    num_workers=4,
    multiprocessing_context="spawn",
)
for batch in dataloader:
    pass
```

### `ParquetLoader` knobs

| Arg | Default | Meaning |
|-----|---------|---------|
| `low_memory` | `True` | Stream by row group (lower RAM). `False` loads each whole file into memory (warns). |
| `pre_load_chunk` | `False` | Prefetch full DataFrame — **only effective when `low_memory=False`**. |

Import: `from litdata.streaming.item_loader import ParquetLoader` (not re-exported at `litdata` top level).

### Reshard parquet for `map` / `optimize`

```python
from litdata import map
from litdata.processing.readers import ParquetReader


def process(pq_file, output_dir):
    # pq_file is a pyarrow.parquet.ParquetFile
    ...


map(
    fn=process,
    inputs=list_of_parquet_paths,
    output_dir="s3://bucket/out",
    reader=ParquetReader(cache_folder="/tmp/pq-shards", num_rows=65536),
)
```

`ParquetReader` splits inputs that exceed `num_rows` into smaller cached files before your `fn` runs.

</details>

<details>
  <summary>Stream MosaicML MDS datasets <a id="stream-mds"></a></summary>
&nbsp;

If you already have datasets written in [MosaicML Streaming](https://github.com/mosaicml/streaming) MDS (Mosaic Data Shard) format, you can stream them directly with LitData—no re-optimization or conversion required!

LitData's default `PyTreeLoader` natively understands the MDS binary layout, so you can read existing MDS shards using the familiar `StreamingDataset` and `StreamingDataLoader` APIs.

**Assumption:**

Your dataset directory contains MDS shard files (e.g. `shard.00000.mds`, ...) along with an `index.json` describing the shards and their `column_sizes`/`column_names`.

**Stream the MDS dataset:**

```python
import litdata as ld

# point to your MDS dataset stored locally or in the cloud

mds_dataset_uri = "s3://my-bucket/my-mds-data"  # or a local path

# LitData automatically detects and deserializes the MDS format

dataset = ld.StreamingDataset(mds_dataset_uri)

print("Sample", dataset[0])

dataloader = ld.StreamingDataLoader(dataset, batch_size=4)
for sample in dataloader:
    pass
```

**How it works:**

- LitData reads the `format` field from the dataset config. When it's set to `"mds"`, the item loader uses MDS-aware deserialization (`mds_deserialize`) that respects the per-column sizes stored in each shard.
- Fixed-size columns are read directly, while variable-size columns are prefixed with a `uint32` length header—exactly as in the MosaicML MDS spec.
- Each sample is reconstructed into its original Python structure via LitData's `data_spec`.

**Key benefits:**

- **Zero conversion:** Reuse existing MDS shards as-is.
- **Drop-in APIs:** Use the same `StreamingDataset` and `StreamingDataLoader`.
- **Cloud-native:** Stream MDS shards directly from S3, GCS, or Azure.
- **Easy migration:** Move from MosaicML Streaming to LitData without re-optimizing.

> **Note:** Encrypted data loading is not currently supported for the MDS format.

</details>

<details>
  <summary>Optimize images as JPEG (not raw PIL) <a id="optimize-jpeg"></a></summary>
&nbsp;

How you return images from `optimize` controls storage size and streaming speed.

| What you return | Serializer | Result |
|-----------------|------------|--------|
| `litdata.Image(path=...)` / `Image(array=..., quality=95, format="jpeg")` | `image` | Compressed bytes — **preferred** |
| `litdata.Jpeg(path=...)` / `Jpeg(array=..., quality=95)` | `jpeg` | JPEG bytes |
| `PIL.JpegImageFile` (e.g. `PIL.Image.open("x.jpg")`) | `jpeg` | Compressed bytes |
| Plain `PIL.Image` / `Image.fromarray(...)` | `pil` | Uncompressed pixels — often **10×+ larger** |

**Best practice:** wrap with `Image` / `Jpeg` at **quality ≈ 95**, or keep existing `.jpg` files via `Image(path=...)`. Resize when helpful.

```python
import litdata as ld


def load_image(path):
    return {"image": ld.Image(path=path, quality=95, format="jpeg"), "id": path}


if __name__ == "__main__":
    ld.optimize(fn=load_image, inputs=list_of_paths, output_dir="fast_data", chunk_bytes="64MB", num_workers=8)
```

Ready-made ImageNet optimize/stream scripts: `benchmarks/litdata/` (`--write_mode jpeg --quality 90`).

</details>

<details>
  <summary>Custom serializers <a id="serializers"></a></summary>
&nbsp;

LitData serializes each **pytree leaf** with a pluggable registry. Built-ins (tried in order) include: `str`, `bool`, `int`, `float`, `video`, `audio`, `image`, `nifti`, `mesh`, `pdf`, `tifffile`, `file`, `pil`, `jpeg`, `jpeg_array`, `bytes`, `numpy` / `tensor` (and no-header variants), `graph`, and `pickle` (fallback).

Pickle deserialization is disabled by default. To read a pickle-backed dataset, pass
`allow_pickle=True` to `StreamingDataset` or `Cache` only if you trust the dataset and its producer.
Pickle can execute arbitrary code during decoding. This also applies to graphs with pickled
metadata and graphs stored entirely as pickle.

Prefer [typed media wrappers](#media-types) (`Audio`, `Video`, `Image`, `Graph`, …) so a filepath is not confused with a caption. For images, `Image(..., quality=95, format="jpeg")` or a `JpegImageFile` stores JPEG; a plain `PIL.Image` selects **`pil`** (raw pixels). See [Optimize images as JPEG](#optimize-jpeg).

Pass custom serializers when **streaming** (and when using the lower-level `Cache` writer):

```python
from litdata import StreamingDataset
from litdata.streaming.serializers import Serializer


class MyTypeSerializer(Serializer):
    def serialize(self, item):
        return item.to_bytes(), None  # (bytes, optional metadata string)

    def deserialize(self, data: bytes):
        return MyType.from_bytes(data)

    def can_serialize(self, item) -> bool:
        return isinstance(item, MyType)


dataset = StreamingDataset(
    "s3://bucket/data",
    serializers={"my_type": MyTypeSerializer()},  # merged on top of built-ins
)
```

Keys you pass are tried before the defaults (so they win over `pickle`). `optimize()` uses the built-in registry based on the Python types your `fn` returns — prefer typed wrappers / JPEG / numpy / tensor leaves for best results.

</details>

<details>
  <summary>Stream PyG graphs <a id="pyg-graphs"></a></summary>
&nbsp;

Store [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) `Data` / `HeteroData` as packed tensors with pickled metadata. On read, LitData reconstructs with `from_dict` when `torch-geometric` is installed. Use `allow_pickle=True` only for trusted datasets. `optimize` needs a **top-level** function (spawn).

`StreamingDataLoader` uses `litdata_collate` by default: graph samples become a `DataBatch` (`Batch.from_data_list`); everything else uses PyTorch `default_collate`. For `follow_batch` / `exclude_keys`, use `torch_geometric.loader.DataLoader`. Without PyG, graph batches stay a list of `Graph`.

### Homogeneous `Data` + GCN

```python
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

from litdata import StreamingDataLoader, StreamingDataset, optimize


def make_graph(i: int) -> Data:
    n = 8 + i % 5
    src = torch.randint(0, n, (12,), dtype=torch.long)
    dst = torch.randint(0, n, (12,), dtype=torch.long)
    return Data(
        x=torch.randn(n, 8),
        edge_index=torch.stack([src, dst], 0),
        y=torch.tensor(i % 3),
        train_mask=torch.ones(n, dtype=torch.bool),
        num_nodes=n,
    )


optimize(make_graph, inputs=list(range(1024)), output_dir="graphs", chunk_size=64)

dataset = StreamingDataset("graphs", allow_pickle=True)
sample = dataset[0]  # Data when PyG is installed, else Graph
loader = StreamingDataLoader(dataset, batch_size=32, shuffle=True)
batch = next(iter(loader))  # DataBatch


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = GCNConv(8, 16)
        self.lin = torch.nn.Linear(16, 3)

    def forward(self, data):
        x = F.relu(self.conv(data.x, data.edge_index))
        return self.lin(global_mean_pool(x, data.batch))
```

### `Graph` wrapper (no PyG at write time)

```python
from litdata import Graph, optimize


def make_graph(i: int) -> Graph:
    n = 6
    return Graph(
        x=torch.randn(n, 4),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long),
        y=torch.tensor(i % 2),
        data={"num_nodes": n},  # extra tensors/scalars; field kwargs override data=
    )


optimize(make_graph, inputs=list(range(256)), output_dir="graphs")
# later: sample.to_pyg()  if the stream returned Graph
```

`Graph(data=pyg_data)` uses `pyg_data.to_dict()`. Do not mix tensor fields with an opaque NetworkX `data=`.

### Heterogeneous `HeteroData`

```python
from torch_geometric.data import HeteroData

from litdata import StreamingDataLoader, StreamingDataset, optimize


def make_hetero(i: int) -> HeteroData:
    data = HeteroData()
    data["paper"].x = torch.randn(8, 16)
    data["author"].x = torch.randn(4, 8)
    data["author", "writes", "paper"].edge_index = torch.tensor([[0, 1, 2, 3], [0, 2, 4, 6]], dtype=torch.long)
    data.y = torch.tensor(i % 3)
    return data


optimize(make_hetero, inputs=list(range(512)), output_dir="hetero", chunk_size=32)

dataset = StreamingDataset("hetero", allow_pickle=True)
sample = dataset[0]  # HeteroData
print(sample["paper"].x.shape, sample["author", "writes", "paper"].edge_index.shape)

loader = StreamingDataLoader(dataset, batch_size=16)
batch = next(iter(loader))  # HeteroDataBatch
# batch["paper"].x, batch["paper"].batch, batch["author", "writes", "paper"].edge_index
```

### Graph plus metadata in one sample

```python
def make_row(i: int) -> dict:
    return {"id": i, "graph": make_graph(i)}


optimize(make_row, inputs=list(range(1024)), output_dir="rows")
loader = StreamingDataLoader(StreamingDataset("rows", allow_pickle=True), batch_size=8)
batch = next(iter(loader))
# batch["id"] is a tensor; batch["graph"] is a DataBatch
```

### Sample subgraphs first, then stream

`NeighborLoader` needs one in-memory graph. To stream, run the sampler in `optimize` and store each subgraph as a `Data`:

```python
# sampler = NeighborSampler(big_graph, num_neighbors=[10, 10])


def sample_seed(seed: int) -> Data:
    out = sampler.sample_from_nodes(torch.tensor([seed]))
    return Data(x=out.x, edge_index=out.edge_index, y=out.y)


optimize(sample_seed, inputs=train_seeds.tolist(), output_dir="subgraphs")
```

NetworkX (or any non-tensor object) uses `Graph(data=nx_graph)` → `graph:pickle`. Do not `torch.save` a graph into the sample.

</details>

<details>
  <summary>Use compression <a id="compression"></a></summary>
&nbsp;

Reduce your data footprint by using advanced compression algorithms.

```python
import litdata as ld


def compress(index):
    return index, index**2


if __name__ == "__main__":
    # Add some data
    ld.optimize(
        fn=compress,
        inputs=list(range(100)),
        output_dir="./my_optimized_dataset",
        chunk_bytes="64MB",
        num_workers=1,
        compression="zstd",
    )
```

Using [zstd](https://github.com/facebook/zstd), you can achieve high compression ratio like 4.34x for this simple example.

| Without | With |
| -------- | -------- | 
| 2.8kb | 646b |

`compression="zstd"` (default `compression_level="batch"`, `compression_batch_size=256`) keeps a `.bin` with an uncompressed directory plus zstd frames of 256 items — the same window as Arrow IPC record batches and aligned decode. `compression_level="chunk"` wraps each pytree chunk as one whole-file `.zstd.bin`. `compression_level="sample"` zstd-compresses each item between the pytree offsets. Numeric zstd levels are `compression="zstd:4"`, not `compression_level`. Nested JSON / Hub Arrow IPC still uses Arrow’s own per-batch zstd when you pass `"zstd"`.


</details>

<details>
  <summary>Access samples without full data download <a id="access-samples"></a></summary>
&nbsp;

Look at specific parts of a large dataset without downloading the whole thing or loading it on a local machine.

```python
from litdata import StreamingDataset

dataset = StreamingDataset("s3://my-bucket/my-data")  # data are stored in the cloud

print(len(dataset))  # display the length of your data

print(dataset[42])  # show the 42th element of the dataset
```

</details>
