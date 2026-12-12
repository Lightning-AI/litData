.. container::

   .. raw:: html

      <h3>

   Fast versioned columnar storage, cloud streaming, elastic mixtures,
   and distributed preprocessing for PyTorch

   .. raw:: html

      </h3>

   .. raw:: html

      <p>

   .. raw:: html

      </p>

   .. raw:: html

      <p>

   Quick start · DatasetRepo · Streaming · Benchmarks · Modalities ·
   Hugging Face · Features · Templates · Skills · Community

   .. raw:: html

      </p>

--------------

Why LitData?
============

Large-scale PyTorch training often becomes I/O-bound: datasets outgrow
local disk, object stores choke on millions of small files, curating new
features forces full dataset rewrites, and multi-source mixtures need
clean pause/resume across cluster resizes.

LitData is a pure-PyTorch data library with a bundled GIL-free Rust
storage engine built to solve that without adding a framework around
your training loop. It streams directly from S3, GCS, R2, Azure, Hugging
Face Hub, or local/NFS storage — either as-is over existing files or
from versioned **LitData v2** columnar chunks — and includes Git-like
dataset versioning (``DatasetRepo``), multi-node preprocessing, elastic
mixtures, and sequence packing.

+----------------------------------------------------------------------+-----------------------------------+
| Primitive                                                            | Use when                          |
+======================================================================+===================================+
| ```StreamingRawDataset`` <#option-1-stream-existing-files-as-is>`__  | You already have raw files on     |
|                                                                      | disk or object storage and want   |
|                                                                      | async batched loading with zero   |
|                                                                      | preprocessing                     |
+----------------------------------------------------------------------+-----------------------------------+
| ```optimize()`` +                                                    | You want peak sustained           |
| ``StreamingDataset`` <#option-2-optimize-for-maximum-performance>`__ | throughput via **LitData v2**     |
|                                                                      | columnar ``.ld2`` chunks          |
|                                                                      | (default, ``format="v2"``),       |
|                                                                      | zero-copy mmap, column            |
|                                                                      | projection, AI/sub-byte dtypes,   |
|                                                                      | AES-256-GCM encryption, or keyed  |
|                                                                      | updates                           |
+----------------------------------------------------------------------+-----------------------------------+
| ```DatasetRepo`` & ``litdata repo`` <#dataset-repo>`__               | You want Git-like dataset         |
|                                                                      | versioning (snapshots, branches,  |
|                                                                      | tags, 3-way DAG merge, rollback), |
|                                                                      | zero-rewrite ``.col.ld2``         |
|                                                                      | sidecars, Roaring selection views |
|                                                                      | with ZoneMap pruning, and HTTP    |
|                                                                      | Range remote projection           |
+----------------------------------------------------------------------+-----------------------------------+
| ```Pipeline`` &                                                      | You are mixing datasets,          |
| ``WeightScheduler`` <#option-3-elastic-mixtures-and-pipelines>`__    | scheduling curricula, packing     |
|                                                                      | tokens (``cu_seqlens``), running  |
|                                                                      | RL rollouts, or resizing clusters |
|                                                                      | mid-run                           |
+----------------------------------------------------------------------+-----------------------------------+
| ```map()`` <#transform-datasets>`__                                  | You need to transform, embed,     |
|                                                                      | tokenize, or resize large         |
|                                                                      | datasets across cores and         |
|                                                                      | machines                          |
+----------------------------------------------------------------------+-----------------------------------+

See `Benchmarks <#benchmarks>`__ (and full tables in
```benchmarks/RESULTS.md`` </home/runner/work/litData/litData/benchmarks/RESULTS.md>`__)
for throughput on Python 3.13, free-threaded Python 3.14t
(``backend="thread"``), zero-copy ``iceoryx2``, multi-node Cloudflare
R2, AWS S3, and Vast NFS.

LitData vs torchdata 
---------------------

LitData and `torchdata <https://github.com/meta-pytorch/data>`__ operate
at different layers. LitData provides an on-disk columnar storage
engine, dataset versioning, cloud prefetch/caching, elastic mixtures,
and a zero-prep raw reader; torchdata provides format-agnostic
dataloading primitives.

+-----------------------+-----------------------------------------------------------------+-------------------------------------+
|                       | LitData                                                         | torchdata                           |
+=======================+=================================================================+=====================================+
| Storage format        | **LitData v2** columnar ``.ld2`` format by default via          | None (bring your own)               |
|                       | ```optimize()`` <#option-2-optimize-for-maximum-performance>`__ |                                     |
|                       | (zero-rewrite ``.col.ld2`` sidecars, Git-like                   |                                     |
|                       | snapshots/branches via ```DatasetRepo`` <#dataset-repo>`__, and |                                     |
|                       | legacy ``format="v1"`` ``.bin`` support); also reads Parquet,   |                                     |
|                       | MDS, HF Hub, and `raw files <#stream-raw>`__                    |                                     |
+-----------------------+-----------------------------------------------------------------+-------------------------------------+
| Remote storage        | Chunk-level and HTTP Range column-projected streaming from S3,  | Per-file reads (``FileLister`` /    |
|                       | GCS, Azure, R2, HF Hub; async prefetch, cache eviction,         | ``FileReader``, fsspec +            |
|                       | POSIX-fast mmap, retries                                        | smart_open); no chunk cache         |
+-----------------------+-----------------------------------------------------------------+-------------------------------------+
| Execution & IPC       | ``StreamingDataLoader`` with bundled GIL-free Rust engine,      | Standard PyTorch process workers /  |
|                       | ``backend="process" \| "thread" \| "auto"`` (Python 3.14t), SHM | ``torchdata.nodes``                 |
|                       | coalescing, optional ``iceoryx2``, preallocated pinned host     |                                     |
|                       | ring (``pinned_ring_size``), async CUDA H2D prefetch            |                                     |
|                       | (``prefetch_device="cuda"``), and ``FusedJPEGDecoder``          |                                     |
+-----------------------+-----------------------------------------------------------------+-------------------------------------+
| Mixtures & curricula  | ``CombinedStreamingDataset``, ``WeightScheduler``, live         | Compose manually with               |
|                       | ``set_weights()``, ``Pipeline`` (``.tokenize``, ``.pack``,      | ``torchdata.nodes``                 |
|                       | ``.group_repeat``, ``.mix_replay``)                             |                                     |
+-----------------------+-----------------------------------------------------------------+-------------------------------------+
| Mid-epoch resume      | ``state_dict()`` / ``load_state_dict()`` with O(L) elastic      | ``StatefulDataLoader.state_dict()`` |
|                       | logical lanes across arbitrary rank/worker resizes              | (per-worker state)                  |
+-----------------------+-----------------------------------------------------------------+-------------------------------------+
| Preprocessing         | Distributed ```map()`` <#transform-datasets>`__ /               | ``ParallelMapper`` (runs live each  |
|                       | ``optimize()``, zero-rewrite ``add_columns()``, keyed lookup,   | epoch)                              |
|                       | and local ``dataset_update()``                                  |                                     |
+-----------------------+-----------------------------------------------------------------+-------------------------------------+

The two compose cleanly: ``StreamingDataset`` is a PyTorch
``IterableDataset``, so ``torchdata.nodes.IterableWrapper`` can consume
it directly.

--------------

Quick start
===========

.. code:: bash

   pip install litdata

A single ``litdata`` install includes **LitData v2**,
**``DatasetRepo``**, and the compiled GIL-free Rust storage engine
(``litdata._litdata_rs``) out of the box — prebuilt wheels are published
for **Linux** (``x86_64``, ``aarch64``), **macOS** (Apple Silicon &
Intel), and **Windows** (``x64``) on CPython **3.10–3.14** and
free-threaded **3.14t** (control runtime dispatch via
``LITDATA_USE_RUST=auto|1|0``).

.. raw:: html

   <!-- torch-support -->

LitData supports the two most recent PyTorch minor releases, currently
**2.14** and **2.13**; and requires **PyTorch 2.4 or newer**. CI
exercises all three. Those versions are declared in
```.github/torch-support.json`` <.github/torch-support.json>`__, which
drives the CI matrix.

.. raw:: html

   <details>

.. raw:: html

   <summary>

Optional extras (cloud backends, Parquet, Hugging Face, iceoryx2)

.. raw:: html

   </summary>

.. code:: bash

   pip install 'litdata[extras]'

- **Zero-copy process IPC:** ``pip install iceoryx2 msgpack`` enables
  ``StreamingDataLoader(..., ipc_backend="iceoryx2")`` on Linux and
  macOS.
- **Faster asyncio loop:** on Linux and macOS, ``[extras]`` includes
  ``uvloop`` for ``StreamingRawDataset`` (falls back to stdlib
  ``asyncio``).

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

AI coding agent skill (Cursor, Claude Code, etc.)

.. raw:: html

   </summary>

Install the LitData skill so coding agents have the current API, path
resolver, ``Pipeline`` / ``WeightScheduler`` recipes, and internals
(full map under `Skills <#skills>`__):

.. code:: bash

   npx skills add Lightning-AI/litData

Source: ```.claude/skills/litdata/`` <.claude/skills/litdata/>`__
(`skills CLI <https://github.com/vercel-labs/skills>`__).

.. raw:: html

   </details>

--------------

Speed up model training
=======================

Stream datasets directly from cloud or local storage without downloading
the full dataset upfront.

Option 1: Stream existing files as-is 
--------------------------------------

``StreamingRawDataset`` reads existing files from S3, GCS, Azure, Studio
connections, or local disk with no preprocessing step. Downloads run
asynchronously in batches via ``__getitems__`` with automatic retries,
and each item yields raw ``bytes`` (or the output of ``transform=``).
Use it with a standard PyTorch ``DataLoader``.

Details: `Stream raw files <#stream-raw>`__.

.. code:: python

   import io
   from PIL import Image
   from torch.utils.data import DataLoader
   from litdata import StreamingRawDataset

   dataset = StreamingRawDataset(
       "s3://my-bucket/raw-images/",  # or gs://, azure://, /teamspace/s3_connections/..., local path
       transform=lambda b: Image.open(io.BytesIO(b)).convert("RGB"),  # optional; defaults to raw bytes
   )
   loader = DataLoader(dataset, batch_size=32, num_workers=8)

   for batch in loader:
       train_step(batch)

Option 2: Optimize for maximum performance 
-------------------------------------------

When I/O becomes the bottleneck, run a one-time ``optimize()`` pass to
pack samples into chunked **v2** columnar ``.ld2`` files
(``format="v2"``, default 64 MB; pass ``format="v1"`` for legacy
``.bin`` chunks) and stream them with ``StreamingDataset`` (which
auto-detects v1 and v2 transparently) and ``StreamingDataLoader``.

**1. Optimize once**

.. code:: python

   import numpy as np
   import litdata as ld


   def random_images(index):
       # Replace with your files: ld.Image(path="photo.jpg") or ld.Image(bytes=...).
       # Typed wrappers select the serializer; quality/format encode JPEG rather than raw PIL bytes.
       array = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
       return {
           "index": index,
           "image": ld.Image(array=array, quality=95, format="jpeg"),
           "class": np.random.randint(10),
       }


   if __name__ == "__main__":
       # Pass exactly one of chunk_bytes or chunk_size
       ld.optimize(
           fn=random_images,
           inputs=list(range(1000)),
           output_dir="fast_data",
           num_workers=4,
           chunk_bytes="64MB",
       )

**2. Upload to object storage** *(optional — local, NVMe, and NFS paths
mmap chunks in place via POSIX-fast)*

.. code:: bash

   aws s3 cp --recursive fast_data s3://my-bucket/fast_data

**3. Stream during training**

.. code:: python

   import litdata as ld

   dataset = ld.StreamingDataset(
       "s3://my-bucket/fast_data",
       shuffle=True,
       drop_last=True,  # keeps rank lengths identical under DDP
       seed=42,
   )

   # backend="auto" uses threads on free-threaded Python 3.13t/3.14t and SHM-coalesced processes otherwise
   dataloader = ld.StreamingDataLoader(dataset, batch_size=64, num_workers=4, backend="auto")
   for batch in dataloader:
       img, cls = batch["image"], batch["class"]

**Keyed lookup and in-place patches** *(requires ``polars`` and
``optimize(..., key_fn=...)`` or ``build_keys_index``)*:

.. code:: python

   ld.optimize(fn=fn, inputs=inputs, output_dir="fast_data", chunk_bytes="64MB", key_fn=lambda s: s["id"])

   ds = ld.StreamingDataset("fast_data")
   sample = ds["entity-id"]  # string key
   sample = ds.get_by_key(42)  # integer entity key (ds[42] remains positional)

   with ld.dataset_update("fast_data") as update:  # local directory only
       update["entity-id"] = {"id": "entity-id", "x": 1}
       update.commit()

..

   ``mode="append"`` continues chunk numbering; ``use_checkpoint=True``
   resumes an interrupted ``optimize``. They serve different purposes.

Option 3: Version, enrich, and filter datasets with ``DatasetRepo`` 
--------------------------------------------------------------------

Every dataset written by ``optimize()`` (``format="v2"``, default) is a
content-addressed **LitData v2** repository backed by BLAKE3-256
manifests and columnar ``.ld2`` chunks. Open it with ``ld.DatasetRepo``
to branch, attach computed columns via zero-rewrite ``.col.ld2``
sidecars, materialize Roaring selection views with ZoneMap chunk
pruning, project only the columns you need over HTTP/2 Range requests,
merge, tag, or roll back — without copying terabytes of base data.

.. code:: python

   import numpy as np
   import litdata as ld

   repo = ld.DatasetRepo("s3://my-bucket/fast_data")

   # 1. Create an isolated experiment branch (instant metadata ref)
   exp = repo.create_branch("exp-quality")

   # 2. Attach new columns without rewriting base .ld2 chunks (writes .col.ld2 sidecars)
   def score_batch(batch):
       return {"score": np.random.rand(len(batch["index"])).astype(np.float32)}

   exp.add_columns(score_batch, input_columns=["index"], max_workers=16)

   # 3. Materialize a zero-copy Roaring selection view (ZoneMaps prune non-matching chunks)
   exp.create_view("high_quality", where=ld.col("score") > 0.8)

   # 4. Instant metadata-only schema evolution & CAS-safe incremental appends
   exp.rename_columns({"class": "label"})
   exp.append(new_rows, chunk_size=10_000)

   # 5. Stream only the columns + rows you need (remote HTTP Range projection, up to 280x less S3 egress)
   ds = ld.StreamingDataset(
       "s3://my-bucket/fast_data",
       branch="exp-quality",
       view="high_quality",
       columns=["image", "label"],
       shuffle=True,
   )
   loader = ld.StreamingDataLoader(ds, batch_size=256, num_workers=8, backend="auto")

   # 6. 3-way DAG merge, immutable release tags, and auditable rollback
   repo.branch("main").merge("exp-quality")
   repo.create_tag("v1.0", ref="main", message="Curated release")
   repo.branch("main").rollback("v1.0")  # non-destructive forward rollback commit

**Inspect and manage repositories from the terminal (``litdata repo``
CLI, zero ``torch`` startup cost):**

.. code:: bash

   litdata repo info s3://my-bucket/fast_data --ref main
   litdata repo log s3://my-bucket/fast_data --limit 20
   litdata repo diff s3://my-bucket/fast_data main exp-quality
   litdata repo inspect s3://my-bucket/fast_data --ref exp-quality --view high_quality --limit 5
   litdata repo verify s3://my-bucket/fast_data --ref main --deep
   litdata repo gc s3://my-bucket/fast_data --dry-run

Option 4: Elastic mixtures and pipelines 
-----------------------------------------

For multi-source LLM/VLM pretraining or RL,
``CombinedStreamingDataset``, ``WeightScheduler``, and ``Pipeline`` add
named mixtures (scaling to 50+ datasets), dynamic weight schedules,
online tokenization and packing (``cu_seqlens``), GRPO group expansion,
and O(L) logical-lane checkpoints (~KB) that resume across arbitrary
rank or worker resizes with zero duplicates and zero skips.

Details: `Threaded backend, elastic logical lanes, and
Pipeline <#pipeline-and-threads>`__.

.. code:: python

   from litdata import (
       CombinedStreamingDataset,
       MultiStepWeightScheduler,
       Pipeline,
       StreamingDataLoader,
       WeightSchedule,
   )

   # Named elastic mixture with a PyTorch lr_scheduler-style WeightScheduler
   mix = CombinedStreamingDataset(
       {"web": ds_web, "code": ds_code, "math": ds_math},
       weights={"web": 0.7, "code": 0.2, "math": 0.1},
       num_lanes=64,
       rng_mode="counter",
       exhaustion_policy="repeat",
   )
   loader = StreamingDataLoader(mix, batch_size=64, num_workers=8, backend="auto")
   scheduler = MultiStepWeightScheduler(
       loader,
       milestones={
           0: {"web": 0.7, "code": 0.2, "math": 0.1},
           50_000: {"web": 0.2, "code": 0.4, "math": 0.4},
       },
       interpolation="cosine",
   )
   for batch in loader:
       train_step(batch)
       scheduler.step()
   ckpt = loader.state_dict()  # saves O(L) lane cursors + scheduler state

   # Composable pretraining pipeline with online tokenization and FlashAttention sequence packing
   pipe = (
       Pipeline.from_mixture(  # alias: Pipeline.mix(...)
           {"web": ds_web, "code": ds_code},
           schedule=WeightSchedule.cooldown(
               {"web": 0.7, "code": 0.3},
               {"web": 0.3, "code": 0.7},
               start_at=80_000,
               end_at=100_000,
               interpolation="cosine",
           ),
           num_lanes=64,
       )
       .tokenize(tokenizer, field="text", output_field="input_ids")
       .pack(seq_len=4096, flat=True)  # input_ids, position_ids, cu_seqlens, attention_mask
       .batch(batch_size=8)
       .with_runtime(runner="thread", num_workers=4)
   )

--------------

Transform datasets
==================

Parallelize preprocessing workloads (image resizing, embedding
extraction, tokenization, distributed inference) across workers and
machines with ``map()``.

.. code:: python

   import os
   from PIL import Image
   import litdata as ld

   input_dir = "my_large_images"  # or "s3://my-bucket/my_large_images"
   output_dir = "my_resized_images"  # or "s3://my-bucket/my_resized_images"
   inputs = [os.path.join(input_dir, f) for f in os.listdir(input_dir)]


   def resize_image(image_path, out_dir):
       output_image_path = os.path.join(out_dir, os.path.basename(image_path))
       Image.open(image_path).resize((224, 224)).save(output_image_path)


   if __name__ == "__main__":
       ld.map(
           fn=resize_image,
           inputs=inputs,
           output_dir=output_dir,
       )

--------------

Modality 
=========

Wrap file inputs with typed leaves (``Text``, ``Image``, ``Audio``,
``Video``, ``File``, ``Graph``, …) so LitData knows which serializer to
use and never mistakes a caption string for a file path. ``path=`` and
``bytes=`` store bytes as-is; ``array=``, ``image=``, and ``mesh=``
encode on write.

.. raw:: html

   <table width="100%">

.. raw:: html

   <tr>

.. raw:: html

   <th align="left">

Type

.. raw:: html

   </th>

.. raw:: html

   <th align="left">

Write

.. raw:: html

   </th>

.. raw:: html

   <th align="left">

Stream

.. raw:: html

   </th>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td colspan="3">

Text

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Text

.. raw:: html

   </td>

.. raw:: html

   <td>

Text(path=“a.txt”)Text(bytes=utf8)Text(text=“a caption”)

.. raw:: html

   </td>

.. raw:: html

   <td>

text (str)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Tokens

.. raw:: html

   </td>

.. raw:: html

   <td>

Tensor(array=token_ids)optimize(…, item_loader=TokensLoader())

.. raw:: html

   </td>

.. raw:: html

   <td>

tokens (1-D Tensor, length block_size — LLM training)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td colspan="3">

Image

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Image

.. raw:: html

   </td>

.. raw:: html

   <td>

Image(path=“a.jpg”)Image(bytes=jpeg)Image(array=hwc, quality=95,
format=“jpeg”)

.. raw:: html

   </td>

.. raw:: html

   <td>

image (CHW Tensor)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Jpeg

.. raw:: html

   </td>

.. raw:: html

   <td>

Jpeg(path=“a.jpg”)Jpeg(array=hwc, quality=95)

.. raw:: html

   </td>

.. raw:: html

   <td>

image (CHW Tensor)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

JpegArray

.. raw:: html

   </td>

.. raw:: html

   <td>

JpegArray(images=[Jpeg(path=p) for p in frames])

.. raw:: html

   </td>

.. raw:: html

   <td>

images (list of CHW Tensor)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Pil

.. raw:: html

   </td>

.. raw:: html

   <td>

Pil(path=“a.png”)Pil(image=pil_img, mode=“RGB”)

.. raw:: html

   </td>

.. raw:: html

   <td>

PIL.Image

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Tiff

.. raw:: html

   </td>

.. raw:: html

   <td>

Tiff(path=“a.tif”)Tiff(array=hw)

.. raw:: html

   </td>

.. raw:: html

   <td>

NumPy ndarray

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td colspan="3">

Audio and video

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Audio

.. raw:: html

   </td>

.. raw:: html

   <td>

Audio(path=“a.wav”)Audio(bytes=wav)Audio(array=wave,
sampling_rate=16000)

.. raw:: html

   </td>

.. raw:: html

   <td>

audio[“array”], audio[“sampling_rate”]

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Video

.. raw:: html

   </td>

.. raw:: html

   <td>

Video(path=“c.mp4”)Video(bytes=mp4)Video(array=frames, fps=25)

.. raw:: html

   </td>

.. raw:: html

   <td>

video.get_frames_at(0), video.get_frames_in_range(0, 8)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td colspan="3">

File and document

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

File

.. raw:: html

   </td>

.. raw:: html

   <td>

File(path=“doc.bin”)File(bytes=blob)

.. raw:: html

   </td>

.. raw:: html

   <td>

raw bytes

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Pdf

.. raw:: html

   </td>

.. raw:: html

   <td>

Pdf(path=“p.pdf”)Pdf(pdf=pdfplumber_doc)

.. raw:: html

   </td>

.. raw:: html

   <td>

pdf.pages[0] (pdfplumber)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td colspan="3">

3D and volume

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Mesh

.. raw:: html

   </td>

.. raw:: html

   <td>

Mesh(path=“m.glb”)Mesh(mesh=trimesh_obj, file_type=“glb”)

.. raw:: html

   </td>

.. raw:: html

   <td>

mesh.vertices (trimesh)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Nifti

.. raw:: html

   </td>

.. raw:: html

   <td>

Nifti(path=“v.nii.gz”)Nifti(array=vol, affine=np.eye(4))

.. raw:: html

   </td>

.. raw:: html

   <td>

nifti.get_fdata() (nibabel)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td colspan="3">

Array, graph, and parquet

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

NumPy

.. raw:: html

   </td>

.. raw:: html

   <td>

np.load(“a.npy”)np.zeros((3, 4, 4))

.. raw:: html

   </td>

.. raw:: html

   <td>

NumPy ndarray

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Tensor

.. raw:: html

   </td>

.. raw:: html

   <td>

Tensor(array=torch.randn(3, 4, 4))

.. raw:: html

   </td>

.. raw:: html

   <td>

Tensor (1-D token IDs use TokensLoader)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Graph

.. raw:: html

   </td>

.. raw:: html

   <td>

Data(x=…, edge_index=…, y=…)Graph(x=…, edge_index=…,
y=…)Graph(data=pyg_data)

.. raw:: html

   </td>

.. raw:: html

   <td>

PyG Data or Graph (PyG graphs)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

Parquet

.. raw:: html

   </td>

.. raw:: html

   <td>

Folder of .parquet filesStreamingDataset(…, item_loader=ParquetLoader())

.. raw:: html

   </td>

.. raw:: html

   <td>

dict of columns (stream parquet)

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   </table>

Full end-to-end recipes:
`examples/modality </home/runner/work/litData/litData/examples/modality>`__.

For temporal arrays, pass
``item_loader=TemporalArrayLoader(field_groups=[["clock", "valid"]])``
to ``optimize()`` and call
``StreamingDataset(..., item_loader=TemporalArrayLoader()).read_window(index, start=7, frames=64)``.
When in-place mmap is disabled (``LITDATA_POSIX_FAST=0``), local window
reads issue exact byte-range reads without Python buffering (OS page
cache still applies; see `Direct reads on Linux
NFS <#direct-reads-on-linux-nfs>`__ for ``O_DIRECT``). Example:
`examples/temporal_arrays </home/runner/work/litData/litData/examples/temporal_arrays>`__.

--------------

Hugging Face Datasets 
======================

Stream any Hugging Face Hub parquet dataset directly with ``hf://``, or
run ``optimize_hf()`` once to convert it into LitData chunks for higher
training throughput.

.. code:: bash

   pip install 'litdata[extras]' huggingface_hub

Set ``HF_TOKEN`` for gated datasets.

.. raw:: html

   <details>

.. raw:: html

   <summary>

How to find the Hub dataset URL

.. raw:: html

   </summary>

https://github.com/user-attachments/assets/3ba9e2ef-bf6b-41fc-a578-e4b4113a0e72

.. raw:: html

   </details>

**Stream directly from the Hub**

.. code:: python

   import litdata as ld

   dataset = ld.StreamingDataset("hf://datasets/HuggingFaceH4/ultrachat_200k/data/train_sft-*.parquet")
   print("Sample", dataset[0])

   dataloader = ld.StreamingDataLoader(dataset, batch_size=4, num_workers=4, multiprocessing_context="spawn")
   for batch in dataloader:
       pass

**Optimize once for repeated training**

.. code:: python

   import litdata as ld

   ld.optimize_hf("stanfordnlp/imdb", output_dir="imdb-opt", split="train")
   dataset = ld.StreamingDataset("imdb-opt", shuffle=True, drop_last=True)

``optimize_hf`` reuses ``output_dir`` if already optimized and accepts
``revision=``, ``config=``, ``chunk_size=``, and ``fn=``.

Hub throughput comparison
~~~~~~~~~~~~~~~~~~~~~~~~~

Both ``StreamingDataset("hf://...")`` and ``optimize_hf`` outperform
Hugging Face ``datasets`` streaming
(``load_dataset(..., streaming=True)``) across all 15 splits below.
``optimize_hf`` is fastest on 12/15; direct parquet remains faster on
`OpenThoughts <https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k>`__,
`food101 <https://huggingface.co/datasets/ethz/food101>`__, and
`cifar100 <https://huggingface.co/datasets/uoft-cs/cifar100>`__.

Sequential one-epoch read after a 200-row warmup
(``scripts/bench/bench_hf_hub_suite.py``):

+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| Dataset                                                                                               | ``optimize_hf``  | Parquet          | HF streaming     |
|                                                                                                       | rows/s           | (``hf://``)      | rows/s           |
|                                                                                                       |                  | rows/s           |                  |
+=======================================================================================================+==================+==================+==================+
| `HuggingFaceH4/ultrachat_200k <https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k>`__ /     | **47,285**       | 31,209           | 6,752            |
| train_sft                                                                                             |                  |                  |                  |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `open-thoughts/OpenThoughts-114k <https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k>`__ | 6,508            | **12,292**       | 1,492            |
| / train                                                                                               |                  |                  |                  |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `abisee/cnn_dailymail <https://huggingface.co/datasets/abisee/cnn_dailymail>`__ / train / 3.0.0       | **57,944**       | 44,286           | 13,874           |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `teknium/OpenHermes-2.5 <https://huggingface.co/datasets/teknium/OpenHermes-2.5>`__ / train           | **108,420**      | 74,502           | 8,280            |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `roneneldan/TinyStories <https://huggingface.co/datasets/roneneldan/TinyStories>`__ / train           | **164,825**      | 141,235          | 58,331           |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `fancyzhx/amazon_polarity <https://huggingface.co/datasets/fancyzhx/amazon_polarity>`__ / train       | **214,217**      | 162,448          | 14,613           |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `Yelp/yelp_review_full <https://huggingface.co/datasets/Yelp/yelp_review_full>`__ / train             | **123,670**      | 88,400           | 58,621           |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `EdinburghNLP/xsum <https://huggingface.co/datasets/EdinburghNLP/xsum>`__ / train                     | **55,941**       | 37,684           | 15,377           |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `Anthropic/hh-rlhf <https://huggingface.co/datasets/Anthropic/hh-rlhf>`__ / train                     | **92,741**       | 46,573           | 18,263           |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `JeanKaddour/minipile <https://huggingface.co/datasets/JeanKaddour/minipile>`__ / train               | **81,871**       | 50,160           | 3,928            |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `ethz/food101 <https://huggingface.co/datasets/ethz/food101>`__ / train                               | 1,989            | **4,782**        | 384              |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `zh-plus/tiny-imagenet <https://huggingface.co/datasets/zh-plus/tiny-imagenet>`__ / train             | **57,855**       | 43,535           | 6,491            |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `uoft-cs/cifar10 <https://huggingface.co/datasets/uoft-cs/cifar10>`__ / train                         | **31,671**       | 20,657           | 8,843            |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `uoft-cs/cifar100 <https://huggingface.co/datasets/uoft-cs/cifar100>`__ / train                       | 22,448           | **24,332**       | 7,553            |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+
| `s3prl/superb <https://huggingface.co/datasets/s3prl/superb>`__ / train / ks                          | **7,101**        | 6,775            | 314              |
+-------------------------------------------------------------------------------------------------------+------------------+------------------+------------------+

Streaming your own Parquet files from disk or S3: `Stream parquet
datasets <#stream-parquet>`__.

--------------

Key Features
============

Execution, throughput, and elastic resume
-----------------------------------------

.. raw:: html

   <details>

.. raw:: html

   <summary>

LitData v2 columnar storage, DatasetRepo versioning, and CLI

.. raw:: html

   </summary>

 

- **Default columnar storage (``format="v2"``):** ``optimize()`` writes
  columnar ``.ld2`` chunks with BLAKE3-256 content-addressed manifests
  (``LDSM``/``LDPG``), native AI/sub-byte dtypes (``bf16``,
  ``fp8_e4m3fn``, ``fp8_e5m2``, ``fp4_e2m1``, ``int4``, ``uint4``,
  ``complex64``/``complex128``), ``CODEC_ADAPTIVE`` + SWAR SIMD
  ``BITPACK``/``LZ4``/``ZSTD`` compression, per-stripe CRC32C sparse
  ``take()``, and zero-Footer 1-RTT/2-RTT HTTP/2 Range remote column
  projection. Pass ``format="v1"`` for legacy ``.bin`` chunks;
  ``StreamingDataset`` auto-detects both transparently.
- **Git-like versioning (``ld.DatasetRepo`` & ``ld.col``):** Create
  branches (``create_branch``), attach computed columns as zero-rewrite
  ``.col.ld2`` sidecars (``add_columns``), materialize Roaring selection
  views (``LDSV``) with ZoneMap chunk pruning
  (``create_view(..., where=ld.col(...))``), evolve schemas instantly
  (``rename_columns``, ``drop_columns``, ``cast_columns``), CAS-safe
  ``append()``, 3-way DAG ``merge()``, immutable release
  ``create_tag()``, non-destructive ``rollback()``, ``diff()``,
  ``log()``, ``verify(deep=True)``, and two-phase lease-safe ``gc()``.
- **Authenticated encryption:** Native hardware-accelerated
  ``AES-256-GCM`` + domain-separated ``HKDF-SHA256`` with
  ``require_encryption=True`` and key rings
  (``dek_map={key_id: dek_bytes}``).
- **Bundled Rust engine (``litdata._litdata_rs``):** Compiled directly
  into ``litdata`` prebuilt wheels for Linux (``x86_64``, ``aarch64``),
  macOS (Apple Silicon & Intel), and Windows (``x64``) across CPython
  ``3.10–3.14`` and free-threaded ``3.14t``
  (``LITDATA_USE_RUST=auto|1|0``).
- **Terminal CLI (``litdata repo``):** ``info``, ``log``, ``diff``,
  ``branches``, ``tags``, ``branch``, ``tag``, ``rollback``, ``verify``,
  ``gc``, ``inspect`` (lazy imports — never loads ``torch``/CUDA). See
  `Option 3 (``DatasetRepo``) <#dataset-repo>`__ and
  ```rust/litdata-rs/README.md`` </home/runner/work/litData/litData/rust/litdata-rs/README.md>`__.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Threaded backend, elastic logical lanes, and Pipeline

.. raw:: html

   </summary>

 

- **Threaded & auto-free-threaded ``StreamingDataLoader``:** Pass
  ``backend="thread"`` (or ``backend="auto"`` to pick threads
  automatically when ``sys._is_gil_enabled() is False`` on Python
  3.13t/3.14t) for sub-50 ms TTFB, shared chunk mmaps, zero pickling
  overhead, and fork-free ``ParquetLoader`` workers.
- **Zero-copy process IPC:** Process workers automatically coalesce
  large multi-leaf batches into a single ``/dev/shm`` segment
  (``shm_coalesce="auto"`` by default, threshold 64 KiB). For
  multi-GiB/s IPC on GIL Python 3.13, install ``iceoryx2`` + ``msgpack``
  and pass ``ipc_backend="iceoryx2"`` (optionally
  ``iceoryx2_zero_copy=True``).
- **O(L) elastic logical lanes, named mixtures & 50+ source scaling:**
  ``CombinedStreamingDataset({"web": ds_web, "code": ds_code}, weights={"web": 0.7, "code": 0.3}, num_lanes=64, rng_mode="counter")``
  auto-detects distributed rank/world size, supports arbitrary
  rank/worker resizing with ~KB checkpoints, scales cleanly to 50+
  sources (parallel startup, shared ``max_cache_size``, lazy activation
  for ``weight == 0`` sources), and supports live ``set_weights()``
  across both thread and process workers (lock-free POSIX SHM).
- **Fault-tolerant ``WeightScheduler`` (PyTorch
  ``lr_scheduler``-style):** Drive multi-phase curricula, linear/cosine
  anneals, mid-training cooldowns, or online loss-adaptive mixing with
  ``MultiStepWeightScheduler``, ``LinearWeightScheduler``,
  ``CosineAnnealingWeightScheduler``, ``CooldownWeightScheduler``,
  ``LambdaWeightScheduler``, ``SequentialWeightScheduler``, or
  ``LossAdaptiveWeightScheduler``. Scheduler state is automatically
  embedded in and restored from ``StreamingDataLoader``,
  ``CombinedStreamingDataset``, and ``Pipeline`` checkpoints (including
  across elastic resizes).
- **Composable ``litdata.Pipeline``:** Chain ``.tokenize()``
  (auto-accelerating ``fastokens``, ``tuetoken``, ``tiktoken``,
  HuggingFace ``tokenizers``), ``.pack(seq_len=4096, flat=True)`` (with
  FlashAttention ``cu_seqlens``), ``.ensure_mixture()``, ``.batch()``,
  ``.group_repeat()`` (GRPO/RLOO), and
  ``.mix_replay(ReplayBuffer(...))`` with exact cross-topology O(L)
  checkpoint/resume (``Pipeline.merge_state_dicts``).

.. code:: python

   from litdata import (
       CombinedStreamingDataset,
       MultiStepWeightScheduler,
       Pipeline,
       StreamingDataLoader,
       StreamingDataset,
   )

   # 1. Native threaded StreamingDataLoader (or auto on Python 3.13t/3.14t)
   loader = StreamingDataLoader(StreamingDataset("s3://my-bucket/data"), batch_size=64, num_workers=8, backend="auto")

   # 2. Named elastic mixture + PyTorch-style WeightScheduler (checkpointed with the loader)
   mix = CombinedStreamingDataset(
       {"web": ds_web, "code": ds_code, "math": ds_math},
       weights={"web": 0.7, "code": 0.2, "math": 0.1},
       num_lanes=64,
       rng_mode="counter",
       exhaustion_policy="repeat",
   )
   mix_loader = StreamingDataLoader(mix, batch_size=64, num_workers=8, backend="auto")
   weight_scheduler = MultiStepWeightScheduler(
       mix_loader,
       milestones={
           0: {"web": 0.7, "code": 0.2, "math": 0.1},
           50_000: {"web": 0.2, "code": 0.4, "math": 0.4},
       },
       interpolation="cosine",
   )
   for batch in mix_loader:
       ...
       weight_scheduler.step()
   ckpt = mix_loader.state_dict()  # includes elastic lane cursors + weight_scheduler state

   # 3. Composable stateful pretraining pipeline with elastic O(L) checkpointing
   pipe = (
       Pipeline.from_mixture({"web": ds_web, "code": ds_code}, weights={"web": 0.7, "code": 0.3}, num_lanes=64)
       .tokenize(tokenizer, field="text", output_field="input_ids")
       .pack(seq_len=4096, flat=True)
       .batch(batch_size=8)
       .with_runtime(runner="thread", num_workers=4)
   )

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Pinned host ring buffer, async CUDA H2D prefetch, and FusedJPEGDecoder

.. raw:: html

   </summary>

 

For GPU-bound LLM, vision, and VLM training loops,
``StreamingDataLoader`` and ``FusedJPEGDecoder`` eliminate per-batch
allocator churn, overlap CPU→GPU transfers on a dedicated CUDA stream,
and fuse JPEG decode + crop + resize in GIL-free C++17:

- **``pinned_ring_size`` (``PinnedBatchRing``):** allocates a fixed ring
  of page-locked (pinned) host batch buffers lazily on the first batch
  (reused across epochs with ``persistent_workers=True``,
  ``backend="process"``, or ``num_workers=0``). For local uncompressed
  ``StreamingDataset`` chunks under ``backend="thread"`` (with no custom
  ``collate_fn`` / ``transform``), ``TokensLoader`` and ``PyTreeLoader``
  decode samples **directly into pinned ring slots** (batched
  ``load_batch_into`` / ``load_item_into``) with zero intermediate
  ``torch.stack`` allocation; remote datasets, ``backend="process"``
  (including ``iceoryx2``), and ``num_workers=0`` still use the pinned
  ring via slot copies (``copy_items_into_slot`` /
  ``copy_batch_into_slot``). Slots recycle safely via CUDA events (GPU)
  or alias checks (CPU, swapping in a freshly allocated buffer instead
  of overwriting retained tensors; Python 3.10–3.14t compatible, failing
  closed on PyTorch < 2.5 without ``_storage_Use_Count``).
- **``prefetch_device="cuda"`` (``AsyncCUDAPrefetcher``):** overlaps
  non-blocking ``H2D`` copies (``device_prefetch_depth=2``) onto a
  dedicated CUDA transfer stream while the GPU runs forward/backward on
  the current step, calling ``record_stream()`` on every transferred
  tensor and preserving sample-exact ``state_dict()`` checkpoint parity.
- **``FusedJPEGDecoder``:** drop-in ``Serializer`` and standalone
  decoder that fuses JPEG header parse → crop ROI
  (``mode="rrc" | "center" | "full" | "explicit"``) → power-of-two
  ``libjpeg-turbo`` SIMD IDCT (``{1,2,4,8}/8``) → 2-row fixed-point Q8
  bilinear resize into a preallocated ``uint8`` buffer with the GIL
  released. Resolves system/wheel ``libjpeg`` at runtime via
  ``dlopen``/``dlsym`` across ABI v62/v70/v80 (zero ``<jpeglib.h>``
  build dependency) and falls back automatically to Pillow
  (``ImageOps.exif_transpose`` + RGB) when unavailable or on rotated
  EXIF JPEGs. On v2 datasets,
  ``FusedJPEGDecoder.decode_batch_ptrs_into`` decodes directly from
  zero-copy Rust mmap pointers across a C++17 thread pool
  (``LITDATA_FUSED_JPEG_THREADS``), reaching **33.4k img/s** on Py3.13
  GIL and **36.9k img/s** on Py3.14t. Match the serializer key to how
  the dataset was written: ``"jpeg"`` matches ``Jpeg(...)`` /
  ``PIL.JpegImageFile``, ``"jpg"`` (or ``"image"``) matches
  ``ld.Image(..., format="jpeg")`` / ``.jpg`` files, and ``"bytes"``
  matches raw JPEG byte leaves
  (e.g. ``serializers={"jpeg": dec, "jpg": dec}``).

.. code:: python

   from litdata import FusedJPEGDecoder, StreamingDataLoader, StreamingDataset, TokensLoader

   # 1. Local text / token streaming directly into pinned host ring + async CUDA H2D prefetch
   #    (remote datasets, backend="process", and num_workers=0 still use the pinned ring via slot copies)
   token_ds = StreamingDataset("/path/to/tokens", item_loader=TokensLoader(block_size=4096), shuffle=True)
   token_loader = StreamingDataLoader(
       token_ds,
       batch_size=64,
       num_workers=16,
       backend="thread",          # or backend="auto" on Python 3.13t/3.14t
       pinned_ring_size=32,       # pinned host batch slots, allocated lazily on first batch (>= 2 * num_workers recommended)
       prefetch_device="cuda",    # dedicated CUDA H2D stream overlapped with training
       device_prefetch_depth=2,
   )
   for batch in token_loader:
       # `batch` is already on CUDA and safe to consume on the current stream
       loss = model(batch)

   # 2. Vision / VLM streaming with GIL-free fused JPEG decode + RRC + resize -> pinned ring -> GPU
   decoder = FusedJPEGDecoder(
       output_size=224,
       mode="rrc",                # "rrc" (RandomResizedCrop), "center", "full", or "explicit"
       scale=(0.08, 1.0),
       ratio=(3.0 / 4.0, 4.0 / 3.0),
       layout="HWC",              # "HWC" (default uint8) or "CHW"
       seed=42,
   )
   vision_ds = StreamingDataset(
       "/path/to/imagenet",       # local uncompressed chunks decode directly into ring slots; remote uses slot copies
       # "jpeg" matches Jpeg()/PIL.JpegImageFile, "jpg" (or "image") matches ld.Image(..., format="jpeg")/.jpg,
       # and "bytes" matches raw JPEG byte leaves
       serializers={"jpeg": decoder, "jpg": decoder},
       shuffle=True,
       drop_last=True,
   )
   vision_loader = StreamingDataLoader(
       vision_ds,
       batch_size=256,
       num_workers=16,
       backend="thread",          # GIL-free C++17 decoder scales across threads on Python 3.10–3.14t
       pinned_ring_size=32,
       prefetch_device="cuda",
   )
   for batch in vision_loader:
       images = batch["image"]    # uint8 (B, 224, 224, 3) already resident on CUDA

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Multi-GPU and multi-node streaming

.. raw:: html

   </summary>

 

Data optimized and loaded with Lightning automatically streams
efficiently in distributed training across GPUs or multi-node.

The ``StreamingDataset`` and ``StreamingDataLoader`` automatically make
sure each rank receives the same quantity of varied batches of data, so
it works out of the box with your favorite frameworks (`PyTorch
Lightning <https://lightning.ai/docs/pytorch/stable/>`__, `Lightning
Fabric <https://lightning.ai/docs/fabric/stable/>`__, or
`PyTorch <https://pytorch.org/docs/stable/index.html>`__) to do
distributed training.

Here you can see an illustration showing how the Streaming Dataset works
with multi node / multi gpu under the hood.

.. code:: python

   from litdata import StreamingDataset, StreamingDataLoader

   # For the training dataset, don't forget to enable shuffle and drop_last !!!
   train_dataset = StreamingDataset("s3://my-bucket/my-train-data", shuffle=True, drop_last=True)
   train_dataloader = StreamingDataLoader(train_dataset, batch_size=64)

   for batch in train_dataloader:
       process(batch)  # Replace with your data processing logic

   val_dataset = StreamingDataset("s3://my-bucket/my-val-data", shuffle=False, drop_last=False)
   val_dataloader = StreamingDataLoader(val_dataset, batch_size=64)

   for batch in val_dataloader:
       process(batch)  # Replace with your data processing logic

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

GPU-local CPU and NUMA memory affinity

.. raw:: html

   </summary>

 

On Linux, opt in to placing each training rank and its DataLoader
workers on the CPUs and RAM local to its GPU:

.. code:: python

   import os

   from litdata import StreamingDataLoader, StreamingDataset
   from litdata import get_gpu_affinity


   def main():
       local_rank = int(os.environ.get("LOCAL_RANK", "0"))
       affinity = get_gpu_affinity(local_rank, bind_memory=True)
       affinity.bind()

       dataset = StreamingDataset("/path/to/optimized/data")
       loader = StreamingDataLoader(
           dataset,
           batch_size=32,
           num_workers=4,
           worker_init_fn=affinity,
           multiprocessing_context="spawn",
           persistent_workers=True,
           pin_memory=True,
       )
       for batch in loader:
           train_step(batch)  # Your training step.


   if __name__ == "__main__":
       main()

Launch this example with ``torchrun --nproc_per_node=8 train.py``,
adjusting the GPU count. ``get_gpu_affinity`` uses PyTorch’s **logical
CUDA device** and its PCI NUMA topology, so CUDA visibility and device
reordering are respected. It initializes CUDA in the rank process. The
returned ``NumaAffinity`` object contains only the node, CPU IDs and
memory-binding option; it can be pickled and applied in workers without
querying CUDA. It also works with ``torch.utils.data.DataLoader``.

- Bind the rank before creating its reader threads, model and loader.
  Also pass the plan as ``worker_init_fn``, particularly with spawned
  workers. To run an existing worker initializer, call
  ``affinity(worker_id)`` first in a top-level picklable callable, then
  run the existing initializer.
- CPU selection intersects the GPU-local CPUs with the calling thread’s
  current affinity mask. An empty intersection or unknown topology
  raises an error; it does not select a remote node. Multiple GPUs can
  share one NUMA node; these helpers do not reserve or divide CPUs
  between GPUs.
- ``bind_memory=True`` uses ``libnuma.so.1`` (the ``libnuma1`` system
  package) to request and verify ``MPOL_BIND``. CPU-only placement,
  ``bind_memory=False``, does not require libnuma. Kernel or container
  restrictions on memory binding produce an error.
- Binding affects the **calling thread and future child
  threads/processes**. Existing sibling threads retain their policies,
  and pages already allocated are not migrated. Call the helper early;
  ``pin_memory=True`` alone does not select a NUMA node. A strict
  binding limits allocations to that node’s available memory.
- This is optional and does not change existing loaders. Locality does
  not guarantee a throughput gain; compare the same workload with and
  without memory binding.

If the GPU topology is known already, use
``get_numa_affinity(numa_node, bind_memory=True)`` to build a plan
without initializing CUDA. This also supports older PyTorch builds that
do not expose PCI identifiers in CUDA device properties. GPU discovery
requires those properties (available in PyTorch 2.8). Create plans
before narrowing a parent process’s CPU mask; a child resolving a
different GPU after inheriting that narrowed mask will raise rather than
silently expand it. Apply a previously resolved plan to that child
instead.

See the `Linux NUMA policy
documentation <https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>`__
for policy inheritance and allocation semantics.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Shuffle, seed, and drop_last

.. raw:: html

   </summary>

 

Shuffling is **deterministic** and designed for distributed training:

1. Chunks are assigned (and possibly split) across ranks/workers.
2. Items inside each chunk are permuted.

The permutation depends on ``seed``, the epoch, and chunk metadata — the
same settings always yield the same order (required for resumable
``state_dict``).

**Object storage (``s3://``, ``gs://``, …)** globally permutes chunks
(``FullShuffle``). Random chunk order is cheap once files are already
copied into the local cache. Items *inside* a chunk are shuffled as
aligned ``batch_decode`` windows. Pass ``item_shuffle_window=256``
(default / ``"auto"``) so blocks are shuffled, then the items inside
each block — training still reuses the decode cache.
``item_shuffle_window=0`` (or ``"full"``) restores a full in-chunk
permutation. ``LITDATA_ITEM_SHUFFLE_WINDOW`` applies only when the
argument is omitted.

**POSIX-fast** (automatic for any local path) mmaps chunks in place.
**Vast / NFS / Lustre / GPFS** (and ``LITDATA_POSIX_FAST=1``) use
``WindowShuffle``: each worker gets **whole chunks** in a sequential
stripe, then shuffles chunk order inside a sliding window (default
**16**, ``LITDATA_POSIX_SHUFFLE_WINDOW``). In-chunk items still use
``item_shuffle_window``. Local disks (ext4/xfs) keep global
``FullShuffle``. Object URLs stay on ``FullShuffle``.
``LITDATA_POSIX_FAST=0`` disables in-place mmap.

.. code:: python

   from litdata import StreamingDataset, StreamingDataLoader

   train = StreamingDataset(
       "s3://my-bucket/train",
       shuffle=True,
       drop_last=True,  # keep every rank/worker at the same length (default True under DDP)
       seed=42,  # default is 42; keep stable when resuming
       item_shuffle_window=256,  # 0 / "full" = permute every item in the chunk
   )
   loader = StreamingDataLoader(train, batch_size=64, num_workers=8)

   # shuffle=/drop_last= on the loader override the dataset
   loader = StreamingDataLoader(train, batch_size=64, shuffle=True, drop_last=True)

**Notes**

- Val/test: usually ``shuffle=False``, ``drop_last=False``.
- If ``drop_last=False`` under multi-GPU, LitData warns — collectives
  can hang when ranks see different lengths.
- Resume with ``loader.state_dict()`` / ``load_state_dict()``. To
  deliberately ignore checkpointed shuffle settings, set
  ``force_override_state_dict=True`` on the dataset.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Pause and resume data streaming

.. raw:: html

   </summary>

 

Stream data during long training, if interrupted, pick up right where
you left off without any issues.

LitData provides a stateful ``Streaming DataLoader`` e.g. you can
``pause`` and ``resume`` your training whenever you want.

Info: The ``Streaming DataLoader`` was used by
`Lit-GPT <https://raw.githubusercontent.com/Lightning-AI/litgpt/main/tutorials/pretrain_tinyllama.md>`__
to pretrain LLMs. Restarting from an older checkpoint was critical to
get to pretrain the full model due to several failures (network, CUDA
Errors, etc..).

.. code:: python

   import os
   import torch
   from litdata import StreamingDataset, StreamingDataLoader

   dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True)
   dataloader = StreamingDataLoader(dataset, num_workers=os.cpu_count(), batch_size=64)

   # Restore the dataLoader state if it exists
   if os.path.isfile("dataloader_state.pt"):
       state_dict = torch.load("dataloader_state.pt")
       dataloader.load_state_dict(state_dict)

   # Iterate over the data
   for batch_idx, batch in enumerate(dataloader):
       # Store the state every 1000 batches
       if batch_idx % 1000 == 0:
           torch.save(dataloader.state_dict(), "dataloader_state.pt")

Same ``seed`` and ``shuffle`` are required. For
**``StreamingDataset``**, **``num_workers`` and ``world_size`` may
change**: LitData drops a global ``sample_in_epoch`` prefix and
restripes the rest (never duplicates remaining IDs). For a matching loss
curve keep **global batch size** (``world_size * batch_size``) constant
and DDP ranks in lockstep. ``num_canonical_nodes`` (default: first-run
``world_size``) is frozen in the checkpoint. POSIX ``WindowShuffle``
resumes whole remaining chunks.

For
**``CombinedStreamingDataset(..., num_lanes=64, rng_mode="counter")``**
and **``Pipeline``**, arbitrary rank/worker resizes are also supported
with **O(L) lane checkpoints** (``merge_elastic_state_dicts`` /
``Pipeline.merge_state_dicts``, 0 duplicates and 0 skips — see `Threaded
backend, elastic lanes & Pipeline <#pipeline-and-threads>`__). Legacy
``CombinedStreamingDataset`` (without ``num_lanes``) and
``ParallelStreamingDataset`` require the same ``world_size``,
``num_workers``, and ``batch_size``.

.. code:: python

   dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True, num_canonical_nodes=8)

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

FAQ: chunk size & shuffle before optimize

.. raw:: html

   </summary>

 

What ``chunk_bytes`` should I use?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Default is **64MB** — a good starting point for typical small/medium
samples.

When each datapoint is large (e.g. a few MB), prefer a **larger chunk**
(practical range often **256–512MB**) so each chunk holds more samples
and **intra-chunk batch randomization** has a bigger pool. Tradeoff:
larger chunks take **longer to download** before they can be used.

This is expert guidance (recommended-range mindset), not a published
chunk-size sweep.

Is StreamingDataset shuffle enough if my source data is ordered?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Not always.** LitData handles **distributed sampling** and **bucket
sampling within chunks** automatically (``shuffle=True`` randomizes
chunk order and item order inside each chunk). That is **not** a
substitute for a fully shuffled file-level DataLoader when the source
has strong structure (same subject/set contiguous, class blocks, etc.).

If ordered data would make chunked sampling problematic and you cannot
embed the grouping as the sample unit:

- Shuffle the list of samples **before** ``optimize`` so chunks mix
  well, **or**
- Use ```StreamingRawDataset`` <#stream-raw>`__ (per-file random access
  via a standard PyTorch ``DataLoader`` with ``shuffle=True``) instead
  of optimize → ``StreamingDataset``.

FUSE vs LitData (Lightning Studios)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``/teamspace/s3_connections`` (and related mounts) are **FUSE** — fine
for browsing, not for training I/O. Under load they are very slow and
can crash. Pass the same path into LitData (``StreamingRawDataset`` /
``StreamingDataset`` / ``optimize``): LitData resolves it and talks
**directly** to the bucket (`Resolve any path <#resolve-paths>`__).

Rough ImageNet order-of-magnitude on a Studio (not hard guarantees;
right tuning for raw): FUSE hand-read ~\ **600** images/s ·
```StreamingRawDataset`` <#stream-raw>`__ ~\ **6–7k** · optimized
```StreamingDataset`` <#speed-up-model-training>`__ (64MB chunks)
~\ **11k**.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

StreamingDataset and StreamingDataLoader arguments

.. raw:: html

   </summary>

 

**``StreamingDataset``**

+-------------------------------+-------------------------+-----------------------------------+
| Argument                      | Default                 | Description                       |
+===============================+=========================+===================================+
| ``input_dir``                 | required                | Local path, cloud URI, ``Dir``,   |
|                               |                         | or parquet path (basename         |
|                               |                         | wildcards OK)                     |
+-------------------------------+-------------------------+-----------------------------------+
| ``cache_dir``                 | ``LITDATA_CACHE_DIR``   | Where chunks are cached           |
|                               | or                      |                                   |
|                               | ``~/.lightning/chunks`` |                                   |
+-------------------------------+-------------------------+-----------------------------------+
| ``item_loader``               | from index              | ``TokensLoader``,                 |
|                               |                         | ``ParquetLoader``, …              |
+-------------------------------+-------------------------+-----------------------------------+
| ``shuffle``                   | ``False``               | Deterministic shuffle (see        |
|                               |                         | `Shuffle <#shuffle>`__)           |
+-------------------------------+-------------------------+-----------------------------------+
| ``drop_last``                 | ``True`` if distributed | Equal length across ranks         |
|                               | else ``False``          |                                   |
+-------------------------------+-------------------------+-----------------------------------+
| ``seed``                      | ``42``                  | Shuffle / subsample RNG           |
+-------------------------------+-------------------------+-----------------------------------+
| ``serializers``               | built-ins               | Custom serialize/deserialize map  |
+-------------------------------+-------------------------+-----------------------------------+
| ``max_cache_size``            | ``None``                | Evict consumed chunks beyond this |
|                               |                         | size. Default: 75% of free disk,  |
|                               |                         | leaving ≥50GB when possible. Pin  |
|                               |                         | with ``"100G"`` / ``"50GB"``, a   |
|                               |                         | fraction (``0.90``), or           |
|                               |                         | ``MAX_CACHE_SIZE``.               |
+-------------------------------+-------------------------+-----------------------------------+
| ``max_pre_download``          | ``2``                   | Chunks each worker may prefetch   |
|                               |                         | (raise for throughput; watch disk |
|                               |                         | / RAM)                            |
+-------------------------------+-------------------------+-----------------------------------+
| ``subsample``                 | ``1.0``                 | Fraction of data (``0.01``) or    |
|                               |                         | upsample (``2.5``)                |
+-------------------------------+-------------------------+-----------------------------------+
| ``encryption``                | ``None``                | ``FernetEncryption`` /            |
|                               |                         | ``RSAEncryption`` / custom        |
+-------------------------------+-------------------------+-----------------------------------+
| ``storage_options``           | ``{}``                  | Cloud client options              |
+-------------------------------+-------------------------+-----------------------------------+
| ``session_options``           | ``{}``                  | boto3 session options (S3)        |
+-------------------------------+-------------------------+-----------------------------------+
| ``index_path``                | ``None``                | Parquet/HF ``index.json`` file or |
|                               |                         | directory                         |
+-------------------------------+-------------------------+-----------------------------------+
| ``force_override_state_dict`` | ``False``               | Local ctor args override loaded   |
|                               |                         | checkpoint                        |
+-------------------------------+-------------------------+-----------------------------------+
| ``transform``                 | ``None``                | Callable or list of callables per |
|                               |                         | sample                            |
+-------------------------------+-------------------------+-----------------------------------+
| ``batch_decode``              | ``"auto"``              | Items decoded together            |
|                               |                         | (``"auto"`` / ``0`` / ``N`` /     |
|                               |                         | ``"all"``). Pairs with            |
|                               |                         | ``item_shuffle_window``           |
+-------------------------------+-------------------------+-----------------------------------+
| ``item_shuffle_window``       | ``None`` (``"auto"`` →  | In-chunk shuffle block size       |
|                               | 256)                    | (``0`` / ``"full"`` = full        |
|                               |                         | permutation)                      |
+-------------------------------+-------------------------+-----------------------------------+
| ``window_direct_io``          | ``False``               | Linux NFS ``O_DIRECT`` window     |
|                               |                         | reads                             |
|                               |                         | (``read_window``/``aread_window`` |
|                               |                         | only)                             |
+-------------------------------+-------------------------+-----------------------------------+
| ``allow_pickle``              | ``False`` (kw-only)     | Enable pickle deserialization for |
|                               |                         | trusted datasets only (including  |
|                               |                         | pickle-backed graph metadata)     |
+-------------------------------+-------------------------+-----------------------------------+
| ``columns``                   | ``None``                | LitData v2 column subset for      |
|                               |                         | zero-copy mmap / HTTP Range       |
|                               |                         | remote column projection          |
+-------------------------------+-------------------------+-----------------------------------+
| ``branch`` / ``tag`` /        | ``None`` (``"main"``)   | Pin a LitData v2 branch,          |
| ``snapshot`` / ``ref``        |                         | immutable tag, snapshot ID, or    |
|                               |                         | generic ref                       |
+-------------------------------+-------------------------+-----------------------------------+
| ``view``                      | ``None``                | LitData v2 pre-materialized       |
|                               |                         | Roaring selection view name       |
+-------------------------------+-------------------------+-----------------------------------+
| ``format``                    | ``"auto"``              | ``"auto"`` (detects v2 via        |
|                               |                         | ``refs/branches/main``),          |
|                               |                         | ``"v2"``, or ``"v1"``             |
+-------------------------------+-------------------------+-----------------------------------+
| ``leases``                    | ``"auto"``              | LitData v2 rank-0 reader lease    |
|                               |                         | heartbeats (``"auto"``, ``True``, |
|                               |                         | ``False``) for GC safety          |
+-------------------------------+-------------------------+-----------------------------------+
| ``dek_map``                   | ``None``                | Optional                          |
|                               |                         | ``{key_id: 32-byte DEK}`` key     |
|                               |                         | ring for AES-256-GCM encrypted v2 |
|                               |                         | repositories                      |
+-------------------------------+-------------------------+-----------------------------------+

Peak disk ≈ ``num_workers × max_pre_download × mean_chunk_size``.

On **Vast / NFS / local disk**, POSIX-fast is on by default
(``LITDATA_POSIX_FAST=0`` to disable). ``WILLNEED`` prefetch and
``num_workers`` are capped when they would exceed about half of
``MemAvailable``. Idle **hugepages** (common on GPU nodes) do not count
as available RAM — drop unused ``nr_hugepages`` if ``MemAvailable``
looks tiny next to ``MemTotal``.

**``StreamingDataLoader``**

+---------------------------------+-------------------------------------------+
| Argument                        | Description                               |
+=================================+===========================================+
| All usual                       | ``batch_size``, ``num_workers``,          |
| ``torch.utils.data.DataLoader`` | ``collate_fn``, ``pin_memory``, …         |
| kwargs                          |                                           |
+---------------------------------+-------------------------------------------+
| ``shuffle`` / ``drop_last``     | Forwarded to the streaming dataset        |
+---------------------------------+-------------------------------------------+
| ``backend``                     | ``"process"`` (default), ``"thread"``     |
|                                 | (shared mmaps, zero pickling, fork-free   |
|                                 | Parquet), or ``"auto"`` (``"thread"`` on  |
|                                 | free-threaded Python 3.13t/3.14t)         |
+---------------------------------+-------------------------------------------+
| ``shm_coalesce``                | ``"auto"`` (default) packs large          |
|                                 | multi-leaf process batches into a single  |
|                                 | ``/dev/shm`` segment                      |
|                                 | (``shm_coalesce_threshold_bytes=64 KiB``) |
+---------------------------------+-------------------------------------------+
| ``ipc_backend``                 | ``"auto"``, ``"shm"``, ``"iceoryx2"``     |
|                                 | (``pip install iceoryx2 msgpack``,        |
|                                 | optional ``iceoryx2_zero_copy=True``), or |
|                                 | ``"pickle"``                              |
+---------------------------------+-------------------------------------------+
| ``pinned_ring_size``            | ``0`` (default, off) — pinned host batch  |
|                                 | ring slots allocated lazily on the first  |
|                                 | batch (``>= 2 * num_workers``             |
|                                 | recommended, e.g. ``32``; reused across   |
|                                 | epochs with ``persistent_workers=True``,  |
|                                 | ``backend="process"``, or                 |
|                                 | ``num_workers=0``). Direct-into-slot      |
|                                 | decode for local uncompressed             |
|                                 | ``StreamingDataset`` chunks under         |
|                                 | ``backend="thread"`` (no custom           |
|                                 | ``collate_fn`` / ``transform``); remote   |
|                                 | datasets, ``backend="process"``           |
|                                 | (including ``iceoryx2``), and             |
|                                 | ``num_workers=0`` use slot copies         |
+---------------------------------+-------------------------------------------+
| ``prefetch_device``             | ``None`` (default) — target CUDA device   |
|                                 | (``"cuda"``, ``"cuda:0"``,                |
|                                 | ``torch.device("cuda")``) for overlapped  |
|                                 | non-blocking H2D transfers on a dedicated |
|                                 | CUDA stream (``AsyncCUDAPrefetcher``)     |
+---------------------------------+-------------------------------------------+
| ``device_prefetch_depth``       | ``2`` (default) — number of batches       |
|                                 | prefetched ahead onto ``prefetch_device`` |
|                                 | when ``prefetch_device`` is set           |
+---------------------------------+-------------------------------------------+
| ``profile_batches``             | ``int`` / ``True`` / ``False`` —          |
|                                 | viztracer worker trace (see `Profile data |
|                                 | loading <#profile-loading>`__)            |
+---------------------------------+-------------------------------------------+
| ``profile_cprofile``            | ``True`` — stdlib cProfile of the main    |
|                                 | process + worker 0 (see `Profile data     |
|                                 | loading <#profile-loading>`__)            |
+---------------------------------+-------------------------------------------+
| ``profile_skip_batches`` /      | Warm-up skip count; output dir for        |
| ``profile_dir``                 | viztracer / cProfile files                |
+---------------------------------+-------------------------------------------+
| ``multiprocessing_context``     | Use **``"spawn"``** (or ``"forkserver"``) |
|                                 | with ``ParquetLoader`` +                  |
|                                 | ``num_workers>0`` under                   |
|                                 | ``backend="process"`` on Linux            |
+---------------------------------+-------------------------------------------+

Prefer ``StreamingDataLoader`` over a plain PyTorch ``DataLoader`` for
optimized / combined / parallel datasets (resume + correct batch
metadata).

.. raw:: html

   </details>

Mixtures, curricula, and pretraining
------------------------------------

.. raw:: html

   <details>

.. raw:: html

   <summary>

LLM pretraining

.. raw:: html

   </summary>

 

LitData is highly optimized for LLM pre-training. First, we need to
tokenize the entire dataset and then we can consume it.

.. code:: python

   import json
   from pathlib import Path
   import zstandard as zstd
   from litdata import optimize, TokensLoader
   from tokenizer import Tokenizer
   from functools import partial


   # 1. Define a function to convert the text within the jsonl files into tokens
   def tokenize_fn(filepath, tokenizer=None):
       with zstd.open(open(filepath, "rb"), "rt", encoding="utf-8") as f:
           for row in f:
               text = json.loads(row)["text"]
               if json.loads(row)["meta"]["redpajama_set_name"] == "RedPajamaGithub":
                   continue  # exclude the GitHub data since it overlaps with starcoder
               text_ids = tokenizer.encode(text, bos=False, eos=True)
               yield text_ids


   if __name__ == "__main__":
       # 2. Generate the inputs (we are going to optimize all the compressed json files from SlimPajama dataset )
       input_dir = "./slimpajama-raw"
       inputs = [str(file) for file in Path(f"{input_dir}/SlimPajama-627B/train").rglob("*.zst")]

       # 3. Store the optimized data wherever you want under "/teamspace/datasets" or "/teamspace/s3_connections"
       outputs = optimize(
           fn=partial(
               tokenize_fn, tokenizer=Tokenizer(f"{input_dir}/checkpoints/Llama-2-7b-hf")
           ),  # Note: You can use HF tokenizer or any others
           inputs=inputs,
           output_dir="./slimpajama-optimized",
           chunk_size=(2049 * 8012),
           # This is important to inform LitData that we are encoding contiguous 1D array (tokens).
           # LitData skips storing metadata for each sample e.g all the tokens are concatenated to form one large tensor.
           item_loader=TokensLoader(),
       )

.. code:: python

   import os
   from litdata import StreamingDataset, StreamingDataLoader, TokensLoader
   from tqdm import tqdm

   # Increase by one because we need the next word as well
   dataset = StreamingDataset(
       input_dir=f"./slimpajama-optimized/train",
       item_loader=TokensLoader(block_size=2048 + 1),
       shuffle=True,
       drop_last=True,
   )

   train_dataloader = StreamingDataLoader(dataset, batch_size=8, pin_memory=True, num_workers=os.cpu_count())

   # Iterate over the SlimPajama dataset
   for batch in tqdm(train_dataloader):
       pass

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Combine datasets

.. raw:: html

   </summary>

 

Mix and match different sets of data to experiment and create better
models.

Combine datasets with ``CombinedStreamingDataset``. As an example, this
mixture of
`Slimpajama <https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama>`__
& `StarCoder <https://huggingface.co/datasets/bigcode/starcoderdata>`__
was used in the `TinyLLAMA <https://github.com/jzhang38/TinyLlama>`__
project to pretrain a 1.1B Llama model on 3 trillion tokens.

.. code:: python

   from litdata import StreamingDataset, CombinedStreamingDataset, StreamingDataLoader, TokensLoader
   from tqdm import tqdm
   import os

   train_datasets = [
       StreamingDataset(
           input_dir="s3://tinyllama-template/slimpajama/train/",
           item_loader=TokensLoader(block_size=2048 + 1),  # Optimized loader for tokens used by LLMs
           shuffle=True,
           drop_last=True,
       ),
       StreamingDataset(
           input_dir="s3://tinyllama-template/starcoder/",
           item_loader=TokensLoader(block_size=2048 + 1),  # Optimized loader for tokens used by LLMs
           shuffle=True,
           drop_last=True,
       ),
   ]

   # Mix SlimPajama data and Starcoder data with these proportions:
   weights = (0.693584, 0.306416)
   combined_dataset = CombinedStreamingDataset(
       datasets=train_datasets,
       seed=42,
       weights=weights,
       iterate_over_all=False,  # required when passing weights (see below)
   )

   train_dataloader = StreamingDataLoader(combined_dataset, batch_size=8, pin_memory=True, num_workers=os.cpu_count())

   # Iterate over the combined datasets
   for batch in tqdm(train_dataloader):
       pass

**``iterate_over_all`` vs ``weights`` (important)**

+----------------------------+--------------------------------------------+
| Mode                       | Behavior                                   |
+============================+============================================+
| ``iterate_over_all=True``  | Iterate until **all** datasets are         |
| (default)                  | exhausted. Do **not** pass ``weights`` —   |
|                            | LitData derives them from dataset lengths  |
|                            | (raises ``ValueError`` if you pass both).  |
+----------------------------+--------------------------------------------+
| ``iterate_over_all=False`` | Stop when **any** dataset is exhausted.    |
|                            | Pass explicit ``weights`` for your mixture |
|                            | (e.g. TinyLlama). Length may be ``None``   |
|                            | (variable).                                |
+----------------------------+--------------------------------------------+

**Batching Methods** (``batching_method``)

**Stratified** (default): each batch mixes samples from multiple
datasets according to the weights.

.. code:: python

   combined_dataset = CombinedStreamingDataset(
       datasets=[dataset1, dataset2],
       batching_method="stratified",  # default
   )

**Per-stream**: each batch comes from only one randomly selected dataset
(useful when shapes/dtypes differ).

.. code:: python

   combined_dataset = CombinedStreamingDataset(
       datasets=[dataset1, dataset2],
       batching_method="per_stream",
   )

Other knobs: ``seed`` (default ``42``),
``force_override_state_dict=True``, named
``dict[str, StreamingDataset]`` inputs, ``weight_mode="tokens"``,
``WeightSchedule`` / ``WeightScheduler``, live ``set_weights()``,
``exhaustion_policy``
(``"stop" | "repeat" | "reshuffle_on_repeat" | "redistribute"``),
``max_repeats``, ``num_lanes``, ``rng_mode="counter"``, and shared
``max_cache_size`` for 50+ datasets — see `Threaded backend, elastic
lanes & Pipeline <#pipeline-and-threads>`__.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Parallel streaming

.. raw:: html

   </summary>

 

While ``CombinedDataset`` allows to fetch a sample from one of the
datasets it wraps at each iteration, ``ParallelStreamingDataset`` can be
used to fetch a sample from all the wrapped datasets at each iteration:

.. code:: python

   from litdata import StreamingDataset, ParallelStreamingDataset, StreamingDataLoader
   from tqdm import tqdm

   parallel_dataset = ParallelStreamingDataset(
       [
           StreamingDataset(input_dir="input_dir_1"),
           StreamingDataset(input_dir="input_dir_2"),
       ],
   )

   dataloader = StreamingDataLoader(parallel_dataset)

   for batch_1, batch_2 in tqdm(dataloader):
       pass

This is useful to generate new data on-the-fly using a sample from each
dataset. To do so, provide a ``transform`` function to
``ParallelStreamingDataset``:

.. code:: python

   def transform(samples: Tuple[Any]):
       sample_1, sample_2 = samples  # as many samples as wrapped datasets
       return sample_1 + sample_2  # example transformation


   parallel_dataset = ParallelStreamingDataset([dset_1, dset_2], transform=transform)

   dataloader = StreamingDataLoader(parallel_dataset)

   for transformed_batch in tqdm(dataloader):
       pass

If the transformation requires random number generation, internal random
number generators provided by ``ParallelStreamingDataset`` can be used.
These are seeded using the current dataset state at the beginning of
each epoch, which allows for reproducible and resumable data
transformation. To use them, define a ``transform`` which takes a
dictionary of random number generators as its second argument:

.. code:: python

   def transform(samples: Tuple[Any], rngs: Dict[str, Any]):
       sample_1, sample_2 = samples  # as many samples as wrapped datasets
       rng = rngs["random"]  # "random", "numpy" and "torch" keys available
       return rng.random() * sample_1 + rng.random() * sample_2  # example transformation


   parallel_dataset = ParallelStreamingDataset([dset_1, dset_2], transform=transform)

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Cycle datasets

.. raw:: html

   </summary>

 

``ParallelStreamingDataset`` can also be used to cycle a
``StreamingDataset``. This allows to dissociate the epoch length from
the number of samples in the dataset.

To do so, set the ``length`` option to the desired number of samples to
yield per epoch. If ``length`` is greater than the number of samples in
the dataset, the dataset is cycled. At the beginning of a new epoch, the
dataset resumes from where it left off at the end of the previous epoch.

.. code:: python

   from litdata import StreamingDataset, ParallelStreamingDataset, StreamingDataLoader
   from tqdm import tqdm

   dataset = StreamingDataset(input_dir="input_dir")

   cycled_dataset = ParallelStreamingDataset([dataset], length=100)

   print(len(cycled_dataset))  # 100

   dataloader = StreamingDataLoader(cycled_dataset)

   for batch, in tqdm(dataloader):
       pass

You can even set ``length`` to ``float("inf")`` for an infinite dataset!

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Split datasets for train, val, test

.. raw:: html

   </summary>

 

Split a dataset into train, val, test splits with ``train_test_split``.

.. code:: python

   from litdata import StreamingDataset, train_test_split

   dataset = StreamingDataset("s3://my-bucket/my-data")  # data are stored in the cloud

   print(len(dataset))  # display the length of your data
   # out: 100,000

   train_dataset, val_dataset, test_dataset = train_test_split(dataset, splits=[0.3, 0.2, 0.5])

   print(train_dataset)
   # out: 30,000

   print(val_dataset)
   # out: 20,000

   print(test_dataset)
   # out: 50,000

Or pick exact indices with ``StreamingDataset.subset``:

.. code:: python

   train = dataset.subset(range(0, 30_000))
   # dataset.subset(slice(0, 1000))

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Load a subset of the remote dataset

.. raw:: html

   </summary>

  Work on a smaller, manageable portion of your data to save time and
resources.

.. code:: python

   from litdata import StreamingDataset, train_test_split

   dataset = StreamingDataset("s3://my-bucket/my-data", subsample=0.01)  # data are stored in the cloud

   print(len(dataset))  # display the length of your data
   # out: 1000

   # or a list / slice of global indices
   small = dataset.subset([0, 10, 20])

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Upsample from your source datasets

.. raw:: html

   </summary>

  Use to control the size of one iteration of a StreamingDataset using
repeats. Contains ``floor(N)`` possibly shuffled copies of the source
data, then a subsampling of the remainder.

.. code:: python

   from litdata import StreamingDataset

   dataset = StreamingDataset("s3://my-bucket/my-data", subsample=2.5, shuffle=True)

   print(len(dataset))  # display the length of your data
   # out: 250000

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Transform datasets while streaming

.. raw:: html

   </summary>

 

Transform datasets on-the-fly while streaming them, allowing for
efficient data processing without the need to store intermediate
results.

- You can use the ``transform`` argument in ``StreamingDataset`` to
  apply a ``transformation function`` or
  ``a list of transformation functions`` to each sample as it is
  streamed.

.. code:: python

   # Define a simple transform function
   torch_transform = transforms.Compose(
       [
           transforms.Resize((256, 256)),  # Resize to 256x256
           transforms.ToTensor(),  # Convert to PyTorch tensor (C x H x W)
           transforms.Normalize(  # Normalize using ImageNet stats
               mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
           ),
       ]
   )


   def transform_fn(x, *args, **kwargs):
       """Define your transform function."""
       return torch_transform(x)  # Apply the transform to the input image


   # Create dataset with appropriate configuration
   dataset = StreamingDataset(data_dir, cache_dir=str(cache_dir), shuffle=shuffle, transform=[transform_fn])

Or, you can create a subclass of ``StreamingDataset`` and override its
``transform`` method to apply custom transformations to each sample.

.. code:: python

   class StreamingDatasetWithTransform(StreamingDataset):
       """A custom dataset class that inherits from StreamingDataset and applies a transform."""

       def __init__(self, *args, **kwargs):
           super().__init__(*args, **kwargs)

           self.torch_transform = transforms.Compose(
               [
                   transforms.Resize((256, 256)),  # Resize to 256x256
                   transforms.ToTensor(),  # Convert to PyTorch tensor (C x H x W)
                   transforms.Normalize(  # Normalize using ImageNet stats
                       mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                   ),
               ]
           )

       # Define your transform method
       def transform(self, x, *args, **kwargs):
           """A simple transform function."""
           return self.torch_transform(x)


   dataset = StreamingDatasetWithTransform(data_dir, cache_dir=str(cache_dir), shuffle=shuffle)

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Use any data transforms

.. raw:: html

   </summary>

 

Customize how your data is processed to better fit your needs.

Subclass the ``StreamingDataset`` and override its ``__getitem__``
method to add any extra data transformations.

.. code:: python

   from litdata import StreamingDataset, StreamingDataLoader
   import torchvision.transforms.v2.functional as F


   class ImagenetStreamingDataset(StreamingDataset):
       def __getitem__(self, index):
           image = super().__getitem__(index)
           return F.resize(image, (224, 224))


   dataset = ImagenetStreamingDataset(...)
   dataloader = StreamingDataLoader(dataset, batch_size=4)

   for batch in dataloader:
       print(batch.shape)
       # Out: (4, 3, 224, 224)

.. raw:: html

   </details>

Formats, raw files, and modalities
----------------------------------

.. raw:: html

   <details>

.. raw:: html

   <summary>

Stream raw files as-is (no optimize) — StreamingRawDataset

.. raw:: html

   </summary>

 

``StreamingRawDataset`` streams **your existing files** from local disk
or cloud storage with **no conversion step**. It is a map-style
``torch.utils.data.Dataset``: use a standard PyTorch ``DataLoader`` (not
``StreamingDataLoader``).

**You get raw ``bytes``.** LitData does not impose a sample schema —
open images with PIL, parse JSONL, decode audio, run your own tokenizer,
or pass a ``transform=`` if you prefer. Grouped items yield
``list[bytes]`` (e.g. image + mask).

Downloads are **fully asynchronous** and **batched**: when the
DataLoader requests a batch, ``__getitems__`` fetches those files
concurrently with ``asyncio.gather``. Cloud clients include **built-in
retries** for transient network errors.

Use it when you want to train or prototype on JPEGs, masks, audio,
JSONL, etc. **immediately**. Switch to ```optimize`` →
``StreamingDataset`` <#speed-up-model-training>`__ later if you need
maximum cloud training throughput.

+--------+---------------------------------+----------------------------------------+
|        | ``StreamingRawDataset``         | ``StreamingDataset`` (optimized)       |
+========+=================================+========================================+
| Prep   | None — point at a folder        | One-time ``optimize`` → v2 (``.ld2``   |
|        |                                 | columnar chunks by default, or         |
|        |                                 | ``format="v1"`` ``chunk-*.bin`` +      |
|        |                                 | ``index.json``)                        |
+--------+---------------------------------+----------------------------------------+
| Item   | **Raw file ``bytes``** (you     | Deserialized samples (dict/tensor/…)   |
|        | decide how to decode)           |                                        |
+--------+---------------------------------+----------------------------------------+
| I/O    | Fully async, batched downloads  | Chunk prefetch / cache pipeline        |
|        | + retries                       |                                        |
+--------+---------------------------------+----------------------------------------+
| Loader | ``torch.utils.data.DataLoader`` | Prefer ``StreamingDataLoader``         |
|        |                                 | (shuffle, resume)                      |
+--------+---------------------------------+----------------------------------------+
| Best   | Instant start, full control     | Highest sustained training I/O         |
| for    | over bytes                      |                                        |
+--------+---------------------------------+----------------------------------------+

Install (cloud)
~~~~~~~~~~~~~~~

.. code:: bash

   pip install "litdata[extras]" s3fs   # Amazon S3
   pip install "litdata[extras]" gcsfs  # Google Cloud Storage
   # Azure / Studio connections: see Paths & cloud URLs

.. _quick-start-1:

Quick start
~~~~~~~~~~~

.. code:: python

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

Constructor knobs
~~~~~~~~~~~~~~~~~

+------------------------------+---------------------------+------------------------------------------+
| Arg                          | Default                   | Purpose                                  |
+==============================+===========================+==========================================+
| ``input_dir``                | required                  | Folder URL/path (same                    |
|                              |                           | `resolver <#resolve-paths>`__ as         |
|                              |                           | optimized streaming)                     |
+------------------------------+---------------------------+------------------------------------------+
| ``cache_dir``                | LitData default cache     | Where the file index (and optional file  |
|                              |                           | cache) live                              |
+------------------------------+---------------------------+------------------------------------------+
| ``cache_files``              | ``False``                 | If ``True``, keep downloaded files on    |
|                              |                           | disk under ``cache_dir`` (mirror remote  |
|                              |                           | layout)                                  |
+------------------------------+---------------------------+------------------------------------------+
| ``recompute_index``          | ``False``                 | Force re-scan when remote files changed  |
+------------------------------+---------------------------+------------------------------------------+
| ``transform``                | ``None``                  | ``fn(bytes) -> Any`` or                  |
|                              |                           | ``fn(list[bytes]) -> Any`` for grouped   |
|                              |                           | items                                    |
+------------------------------+---------------------------+------------------------------------------+
| ``storage_options``          | ``{}``                    | Cloud client options                     |
+------------------------------+---------------------------+------------------------------------------+
| ``indexer``                  | ``FileIndexer()``         | Custom discovery (subclass               |
|                              |                           | ``BaseIndexer``)                         |
+------------------------------+---------------------------+------------------------------------------+
| ``max_concurrent_downloads`` | ``None`` (adaptive)       | Per-worker in-flight downloads. ``None`` |
|                              |                           | = size-aware budget (bandwidth;          |
|                              |                           | Little’s-law only for medians <~8 MiB)   |
|                              |                           | split across workers; single-process     |
|                              |                           | capped at 128. An explicit ``int`` is    |
|                              |                           | used exactly (no silent clamp)           |
+------------------------------+---------------------------+------------------------------------------+
| ``max_prefetch``             | ``16``                    | Per-worker sequential look-ahead after   |
|                              |                           | each batch (default on). When            |
|                              |                           | ``num_workers > 1``, effective           |
|                              |                           | look-ahead is                            |
|                              |                           | ``min(max_prefetch, 64 // num_workers)`` |
|                              |                           | so aggregate stays ~64 items. Pass ``0`` |
|                              |                           | to disable                               |
+------------------------------+---------------------------+------------------------------------------+
| ``prefetch_cache_size``      | auto                      | LRU cap for prefetched items (defaults   |
|                              |                           | from ``max_prefetch``)                   |
+------------------------------+---------------------------+------------------------------------------+
| ``hedge_delay``              | ``0``                     | Seconds before a hedged duplicate GET    |
|                              |                           | for a slow download (``0`` = off,        |
|                              |                           | default; opt-in)                         |
+------------------------------+---------------------------+------------------------------------------+
| ``range_parallel_threshold`` | ``0``                     | Objects ≥ this many bytes use parallel   |
|                              |                           | ranged GETs (``0`` = whole-object only;  |
|                              |                           | opt-in)                                  |
+------------------------------+---------------------------+------------------------------------------+
| ``item_type``                | ``"bytes"``               | ``"bytes"`` buffers in RAM; ``"path"``   |
|                              |                           | returns local cache paths                |
|                              |                           | (``cache_files=True`` required)          |
+------------------------------+---------------------------+------------------------------------------+

Group related files (``setup``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Default: **one file = one sample**. Override ``setup`` to filter or
group (image + mask, audio + transcript, …). Return either a list of
``FileMetadata`` or a list of groups (``list[list[FileMetadata]]``).

.. code:: python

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

Index caching (``index.json.zstd``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First open scans the tree and writes a compressed file list:

- **Local cache** under your LitData cache dir (fast restart on the same
  machine)
- **Remote copy** next to the data when possible
  (e.g. ``s3://bucket/files/index.json.zstd``) so every machine skips
  the scan

.. code:: python

   # After adding/removing files on the bucket:
   dataset = StreamingRawDataset("s3://bucket/files/", recompute_index=True)

Do **not** confuse this with optimized LitData’s ``index.json`` (chunk
metadata). Raw indexing only lists files.

How downloads work
~~~~~~~~~~~~~~~~~~

1. DataLoader asks for a batch of indices → ``__getitems__``.
2. LitData **asynchronously** downloads those files **in parallel**
   (``asyncio.gather`` + ``adownload_fileobj``).
3. Cloud SDKs apply **retries** on transient failures (e.g. S3 adaptive
   retries).
4. Each item is returned as **``bytes``** (or ``list[bytes]`` if
   ``setup`` grouped files), then optional ``transform``.

Your training loop stays normal PyTorch — no async/``await`` in user
code.

.. code:: python

   # Default: you own the bytes
   dataset = StreamingRawDataset("s3://bucket/files/")
   raw: bytes = dataset[0]
   # e.g. Image.open(io.BytesIO(raw)), json.loads(raw), np.frombuffer(raw), ...

Tips
~~~~

- Prefer ``num_workers > 0`` so worker processes overlap async batch
  downloads with training. Scale workers toward host vCPUs for
  network-bound JPEG-sized objects — avoid saturating every vCPU.
- On Linux, after any parent-process dataset I/O, use
  ``DataLoader(..., multiprocessing_context="spawn", persistent_workers=True)``
  — default ``fork`` can hang S3 clients in workers.
- Default ``max_prefetch=16`` enables sequential look-ahead **per
  DataLoader worker**; shuffled access disables it. Pass ``0`` to turn
  off. When ``num_workers > 1``, look-ahead and download concurrency
  both scale down with worker count so aggregate in-flight work stays
  bounded.
- Prefer an ``s3://`` / ``gs://`` URL or
  ``/teamspace/s3_connections/...`` so LitData hits the bucket directly
  (`resolver <#resolve-paths>`__) — avoid reading through FUSE.
- Leave ``range_parallel_threshold=0`` (default) for typical JPEGs;
  raise it only for large objects where parallel ranged GETs help.
- Best for medium/large files. Tiny objects (≲100 KB) are
  request-overhead bound — pack with
  ```optimize`` <#speed-up-model-training>`__ → ``StreamingDataset``
  when I/O plateaus.

Throughput
~~~~~~~~~~

On ImageNet val raw over S3 (50 k JPEGs, batch size 64, spawn workers),
throughput gains are clearest at **low worker counts / notebooks**
(**+20–80%** at ≤8 workers). At **high workers** (≥16), results are
roughly **parity within run-to-run noise**.

======= ====== ===== ========
workers before after Δ
======= ====== ===== ========
0       543    735   **+35%**
2       816    1475  **+81%**
8       4841   5718  **+18%**
16+     ~6k    ~6k   ~parity
======= ====== ===== ========

Useful knobs: ``num_workers``, ``max_prefetch`` (default 16;
worker-aware), ``download_timeout`` (batch-level hang protection).
Ranged parallel downloads stay opt-in (``range_parallel_threshold=0``).

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Stream large cloud datasets

.. raw:: html

   </summary>

 

Use data stored on the cloud without needing to download it all to your
computer, saving time and space.

Imagine you’re working on a project with a huge amount of data stored
online. Instead of waiting hours to download it all, you can start
working with the data almost immediately by streaming it.

Once you’ve optimized the dataset with LitData, stream it as follows:

.. code:: python

   from litdata import StreamingDataset, StreamingDataLoader

   dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True)
   dataloader = StreamingDataLoader(dataset, batch_size=64)

   for batch in dataloader:
       process(batch)  # Replace with your data processing logic

Additionally, you can inject client connection settings for
`S3 <https://boto3.amazonaws.com/v1/documentation/api/latest/reference/core/session.html#boto3.session.Session.client>`__
or GCP when initializing your dataset. This is useful for specifying
custom endpoints and credentials per dataset.

.. code:: python

   from litdata import StreamingDataset

   # boto3 compatible storage options for a custom S3-compatible endpoint
   storage_options = {
       "endpoint_url": "your_endpoint_url",
       "aws_access_key_id": "your_access_key_id",
       "aws_secret_access_key": "your_secret_access_key",
   }

   dataset = StreamingDataset("s3://my-bucket/my-data", storage_options=storage_options)

Also, you can specify a custom cache directory when initializing your
dataset. This is useful when you want to store the cache in a specific
location.

.. code:: python

   from litdata import StreamingDataset

   # Initialize the StreamingDataset with the custom cache directory
   dataset = StreamingDataset("s3://my-bucket/my-data", cache_dir="/path/to/cache")

Any local path, ``s3://`` / ``gs://`` / ``r2://`` / ``azure://`` /
``hf://``, ``local:`` network drive, or Lightning ``/teamspace/...``
connection works — see `Resolve any path or cloud
URL <#resolve-paths>`__.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Stream parquet datasets

.. raw:: html

   </summary>

 

Stream existing Parquet files with LitData **without** converting them
to LitData chunks — or convert them when you need LitData’s optimized
binary format. Hugging Face Hub datasets are covered in `Hugging Face
Datasets <#huggingface-datasets>`__.

Stream vs optimize vs map
~~~~~~~~~~~~~~~~~~~~~~~~~

+--------------------------------------+----------------------------------------------------------------+
| Goal                                 | Use                                                            |
+======================================+================================================================+
| Train on parquet as-is (no           | ``index_parquet_dataset`` → ``StreamingDataset`` +             |
| conversion)                          | ``ParquetLoader``                                              |
+--------------------------------------+----------------------------------------------------------------+
| Faster I/O / tokenize / custom       | ``optimize(fn)`` that ``yield``\ s rows from parquet (`reduce  |
| sample shape                         | memory <#reduce-memory>`__)                                    |
+--------------------------------------+----------------------------------------------------------------+
| Reshard huge parquet files while     | ``map(..., reader=ParquetReader(cache_folder, num_rows=...))`` |
| mapping                              |                                                                |
+--------------------------------------+----------------------------------------------------------------+

Each sample from ``ParquetLoader`` is a **``dict``** (column name →
value).

Prerequisites
~~~~~~~~~~~~~

.. code:: bash

   pip install 'litdata[extras]'   # includes polars + pyarrow
   # Cloud listing/index extras as needed:
   pip install s3fs    # s3://
   pip install gcsfs   # gs://

Index a parquet directory
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

   import litdata as ld

   ld.index_parquet_dataset(
       "s3://my-bucket/my-parquet-data",  # local path, s3://, gs://, or hf://
       cache_dir=None,  # see table below
       storage_options={},  # cloud credentials / endpoints
       num_workers=4,  # parallel metadata reads
   )

+-------------+--------------------------------------------------------+
| Scheme      | Where ``index.json`` is written                        |
+=============+========================================================+
| Local       | Next to the files, or under ``cache_dir`` if set       |
| directory   |                                                        |
+-------------+--------------------------------------------------------+
| ``s3://`` / | **Uploaded to the bucket** at ``{url}/index.json``     |
| ``gs://``   | (needs write access)                                   |
+-------------+--------------------------------------------------------+
| ``hf://``   | **Local** ``cache_dir`` (required for HF indexing via  |
|             | this helper)                                           |
+-------------+--------------------------------------------------------+

**Indexing notes**

- Lists **top-level** ``.parquet`` files only (not recursive
  subfolders).
- All files must share the same schema.
- Supported for indexing today: local, ``s3://``, ``gs://``, ``hf://``
  (not ``r2://`` / ``azure://`` yet).
- For Hub datasets, use ``StreamingDataset("hf://...")`` — see `Hugging
  Face Datasets <#huggingface-datasets>`__.

Stream with ``ParquetLoader``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the folder looks like parquet and has no ``index.json``,
``StreamingDataset`` now **builds the index automatically**. You still
need ``ParquetLoader`` for local/S3/GCS (it must match ``index.json``).
``hf://`` already auto-indexes and selects the loader.

.. code:: python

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

``ParquetLoader`` knobs
~~~~~~~~~~~~~~~~~~~~~~~

+--------------------+---------------------------+---------------------------+
| Arg                | Default                   | Meaning                   |
+====================+===========================+===========================+
| ``low_memory``     | ``True``                  | Stream by row group       |
|                    |                           | (lower RAM). ``False``    |
|                    |                           | loads each whole file     |
|                    |                           | into memory (warns).      |
+--------------------+---------------------------+---------------------------+
| ``pre_load_chunk`` | ``False``                 | Prefetch full DataFrame — |
|                    |                           | **only effective when     |
|                    |                           | ``low_memory=False``**.   |
+--------------------+---------------------------+---------------------------+

Import: ``from litdata.streaming.item_loader import ParquetLoader`` (not
re-exported at ``litdata`` top level).

Reshard parquet for ``map`` / ``optimize``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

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

``ParquetReader`` splits inputs that exceed ``num_rows`` into smaller
cached files before your ``fn`` runs.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Stream MosaicML MDS datasets

.. raw:: html

   </summary>

 

If you already have datasets written in `MosaicML
Streaming <https://github.com/mosaicml/streaming>`__ MDS (Mosaic Data
Shard) format, you can stream them directly with LitData—no
re-optimization or conversion required!

LitData’s default ``PyTreeLoader`` natively understands the MDS binary
layout, so you can read existing MDS shards using the familiar
``StreamingDataset`` and ``StreamingDataLoader`` APIs.

**Assumption:**

Your dataset directory contains MDS shard files
(e.g. ``shard.00000.mds``, …) along with an ``index.json`` describing
the shards and their ``column_sizes``/``column_names``.

**Stream the MDS dataset:**

.. code:: python

   import litdata as ld

   # point to your MDS dataset stored locally or in the cloud

   mds_dataset_uri = "s3://my-bucket/my-mds-data"  # or a local path

   # LitData automatically detects and deserializes the MDS format

   dataset = ld.StreamingDataset(mds_dataset_uri)

   print("Sample", dataset[0])

   dataloader = ld.StreamingDataLoader(dataset, batch_size=4)
   for sample in dataloader:
       pass

**How it works:**

- LitData reads the ``format`` field from the dataset config. When it’s
  set to ``"mds"``, the item loader uses MDS-aware deserialization
  (``mds_deserialize``) that respects the per-column sizes stored in
  each shard.
- Fixed-size columns are read directly, while variable-size columns are
  prefixed with a ``uint32`` length header—exactly as in the MosaicML
  MDS spec.
- Each sample is reconstructed into its original Python structure via
  LitData’s ``data_spec``.

**Key benefits:**

- **Zero conversion:** Reuse existing MDS shards as-is.
- **Drop-in APIs:** Use the same ``StreamingDataset`` and
  ``StreamingDataLoader``.
- **Cloud-native:** Stream MDS shards directly from S3, GCS, or Azure.
- **Easy migration:** Move from MosaicML Streaming to LitData without
  re-optimizing.

..

   **Note:** Encrypted data loading is not currently supported for the
   MDS format.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Optimize images as JPEG (not raw PIL)

.. raw:: html

   </summary>

 

How you return images from ``optimize`` controls storage size and
streaming speed.

+-------------------------------------------------+----------------------+---------------+
| What you return                                 | Serializer           | Result        |
+=================================================+======================+===============+
| ``litdata.Image(path=...)`` /                   | ``image``            | Compressed    |
| ``Image(array=..., quality=95, format="jpeg")`` |                      | bytes —       |
|                                                 |                      | **preferred** |
+-------------------------------------------------+----------------------+---------------+
| ``litdata.Jpeg(path=...)`` /                    | ``jpeg``             | JPEG bytes    |
| ``Jpeg(array=..., quality=95)``                 |                      |               |
+-------------------------------------------------+----------------------+---------------+
| ``PIL.JpegImageFile``                           | ``jpeg``             | Compressed    |
| (e.g. ``PIL.Image.open("x.jpg")``)              |                      | bytes         |
+-------------------------------------------------+----------------------+---------------+
| Plain ``PIL.Image`` / ``Image.fromarray(...)``  | ``pil``              | Uncompressed  |
|                                                 |                      | pixels —      |
|                                                 |                      | often **10×+  |
|                                                 |                      | larger**      |
+-------------------------------------------------+----------------------+---------------+

**Best practice:** wrap with ``Image`` / ``Jpeg`` at **quality ≈ 95**,
or keep existing ``.jpg`` files via ``Image(path=...)``. Resize when
helpful.

.. code:: python

   import litdata as ld


   def load_image(path):
       return {"image": ld.Image(path=path, quality=95, format="jpeg"), "id": path}


   if __name__ == "__main__":
       ld.optimize(fn=load_image, inputs=list_of_paths, output_dir="fast_data", chunk_bytes="64MB", num_workers=8)

Ready-made ImageNet optimize/stream scripts: ``benchmarks/litdata/``
(``--write_mode jpeg --quality 90``).

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Custom serializers

.. raw:: html

   </summary>

 

LitData serializes each **pytree leaf** with a pluggable registry.
Built-ins (tried in order) include: ``str``, ``bool``, ``int``,
``float``, ``video``, ``audio``, ``image``, ``nifti``, ``mesh``,
``pdf``, ``tifffile``, ``file``, ``pil``, ``jpeg``, ``jpeg_array``,
``bytes``, ``numpy`` / ``tensor`` (and no-header variants), ``graph``,
and ``pickle`` (fallback).

Pickle deserialization is disabled by default. To read a pickle-backed
dataset, pass ``allow_pickle=True`` to ``StreamingDataset`` or ``Cache``
only if you trust the dataset and its producer. Pickle can execute
arbitrary code during decoding. This also applies to graphs with pickled
metadata and graphs stored entirely as pickle.

Prefer `typed media wrappers <#media-types>`__ (``Audio``, ``Video``,
``Image``, ``Graph``, …) so a filepath is not confused with a caption.
For images, ``Image(..., quality=95, format="jpeg")`` or a
``JpegImageFile`` stores JPEG; a plain ``PIL.Image`` selects **``pil``**
(raw pixels). See `Optimize images as JPEG <#optimize-jpeg>`__.

Pass custom serializers when **streaming** (and when using the
lower-level ``Cache`` writer):

.. code:: python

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

Keys you pass are tried before the defaults (so they win over
``pickle``). ``optimize()`` uses the built-in registry based on the
Python types your ``fn`` returns — prefer typed wrappers / JPEG / numpy
/ tensor leaves for best results.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Stream PyG graphs

.. raw:: html

   </summary>

 

Store `PyTorch Geometric <https://pytorch-geometric.readthedocs.io/>`__
``Data`` / ``HeteroData`` as packed tensors with pickled metadata. On
read, LitData reconstructs with ``from_dict`` when ``torch-geometric``
is installed. Use ``allow_pickle=True`` only for trusted datasets.
``optimize`` needs a **top-level** function (spawn).

``StreamingDataLoader`` uses ``litdata_collate`` by default: graph
samples become a ``DataBatch`` (``Batch.from_data_list``); everything
else uses PyTorch ``default_collate``. For ``follow_batch`` /
``exclude_keys``, use ``torch_geometric.loader.DataLoader``. Without
PyG, graph batches stay a list of ``Graph``.

Homogeneous ``Data`` + GCN
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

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

``Graph`` wrapper (no PyG at write time)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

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

``Graph(data=pyg_data)`` uses ``pyg_data.to_dict()``. Do not mix tensor
fields with an opaque NetworkX ``data=``.

Heterogeneous ``HeteroData``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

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

Graph plus metadata in one sample
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

   def make_row(i: int) -> dict:
       return {"id": i, "graph": make_graph(i)}


   optimize(make_row, inputs=list(range(1024)), output_dir="rows")
   loader = StreamingDataLoader(StreamingDataset("rows", allow_pickle=True), batch_size=8)
   batch = next(iter(loader))
   # batch["id"] is a tensor; batch["graph"] is a DataBatch

Sample subgraphs first, then stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``NeighborLoader`` needs one in-memory graph. To stream, run the sampler
in ``optimize`` and store each subgraph as a ``Data``:

.. code:: python

   # sampler = NeighborSampler(big_graph, num_neighbors=[10, 10])


   def sample_seed(seed: int) -> Data:
       out = sampler.sample_from_nodes(torch.tensor([seed]))
       return Data(x=out.x, edge_index=out.edge_index, y=out.y)


   optimize(sample_seed, inputs=train_seeds.tolist(), output_dir="subgraphs")

NetworkX (or any non-tensor object) uses ``Graph(data=nx_graph)`` →
``graph:pickle``. Do not ``torch.save`` a graph into the sample.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Use compression

.. raw:: html

   </summary>

 

Reduce your data footprint by using advanced compression algorithms.

.. code:: python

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

Using `zstd <https://github.com/facebook/zstd>`__, you can achieve high
compression ratio like 4.34x for this simple example.

======= ====
Without With
======= ====
2.8kb   646b
======= ====

``compression="zstd"`` (default ``compression_level="batch"``,
``compression_batch_size=256``) keeps a ``.bin`` with an uncompressed
directory plus zstd frames of 256 items — the same window as Arrow IPC
record batches and aligned decode. ``compression_level="chunk"`` wraps
each pytree chunk as one whole-file ``.zstd.bin``.
``compression_level="sample"`` zstd-compresses each item between the
pytree offsets. Numeric zstd levels are ``compression="zstd:4"``, not
``compression_level``. Nested JSON / Hub Arrow IPC still uses Arrow’s
own per-batch zstd when you pass ``"zstd"``.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Access samples without full data download

.. raw:: html

   </summary>

 

Look at specific parts of a large dataset without downloading the whole
thing or loading it on a local machine.

.. code:: python

   from litdata import StreamingDataset

   dataset = StreamingDataset("s3://my-bucket/my-data")  # data are stored in the cloud

   print(len(dataset))  # display the length of your data

   print(dataset[42])  # show the 42th element of the dataset

.. raw:: html

   </details>

Cloud storage, caching, and POSIX-fast
--------------------------------------

.. raw:: html

   <details>

.. raw:: html

   <summary>

Stream from multiple cloud providers

.. raw:: html

   </summary>

 

The ``StreamingDataset`` provides support for reading optimized datasets
from common cloud storage providers like AWS S3, Google Cloud Storage
(GCS), and Azure Blob Storage. Below are examples of how to use
StreamingDataset with each cloud provider.

.. code:: python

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

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Resolve any path or cloud URL (local, S3, GCS, R2, Azure, HF, Studio)

.. raw:: html

   </summary>

 

LitData **resolves** every dataset path you pass to
``StreamingDataset``, ``StreamingRawDataset``, ``optimize``, ``map``,
and related APIs. You write one path string; LitData figures out whether
to read locally, download from object storage, or (inside `Lightning
Studios <https://lightning.ai/>`__) talk **directly to the bucket**
behind a ``/teamspace/...`` mount instead of going through slow FUSE
I/O.

Supported URI schemes
~~~~~~~~~~~~~~~~~~~~~

+--------------------+---------------------------------+-------------------------+
| Scheme             | Example                         | Use when                |
+====================+=================================+=========================+
| Local path         | ``./data`` or                   | Files on disk           |
|                    | ``/data/imagenet``              |                         |
+--------------------+---------------------------------+-------------------------+
| ``s3://``          | ``s3://my-bucket/optimized``    | AWS S3                  |
+--------------------+---------------------------------+-------------------------+
| ``gs://``          | ``gs://my-bucket/optimized``    | Google Cloud Storage    |
+--------------------+---------------------------------+-------------------------+
| ``r2://``          | ``r2://my-bucket/optimized``    | Cloudflare R2           |
+--------------------+---------------------------------+-------------------------+
| ``azure://``       | ``azure://container/optimized`` | Azure Blob Storage      |
+--------------------+---------------------------------+-------------------------+
| ``hf://``          | ``hf://datasets/org/name/data`` | Hugging Face datasets   |
|                    |                                 | (parquet)               |
+--------------------+---------------------------------+-------------------------+
| ``local:``         | ``local:/mnt/nfs/dataset``      | Network / shared drive  |
|                    |                                 | (LitData still caches   |
|                    |                                 | chunks locally to       |
|                    |                                 | reduce NAS load)        |
+--------------------+---------------------------------+-------------------------+

.. code:: python

   from litdata import StreamingDataset, optimize

   # Same APIs — only the path changes
   StreamingDataset("s3://my-bucket/fast_data", shuffle=True, drop_last=True)
   StreamingDataset("gs://my-bucket/fast_data")
   StreamingDataset("r2://my-bucket/fast_data", storage_options={...})
   StreamingDataset("azure://my-container/fast_data", storage_options={...})
   StreamingDataset("hf://datasets/org/name/data")
   StreamingDataset("local:/data/shared-drive/some-data")
   StreamingDataset("/var/data/fast_data")  # plain local directory

Pass cloud credentials with ``storage_options`` (and optional
``session_options`` for boto3 profiles/regions). See `Stream from
multiple cloud providers <#cloud-providers>`__.

Cache directory vs remote URL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default LitData caches downloaded chunks under
``~/.lightning/chunks`` (override with ``cache_dir=`` or
``LITDATA_CACHE_DIR``). When the cache location and the dataset URL must
differ, use ``Dir``:

.. code:: python

   from litdata import StreamingDataset
   from litdata.streaming.resolver import Dir

   dataset = StreamingDataset(Dir(path="/fast-ssd/cache/run-1", url="s3://my-bucket/fast_data"))
   # Equivalent:
   dataset = StreamingDataset("s3://my-bucket/fast_data", cache_dir="/fast-ssd/cache/run-1")

.. code:: bash

   export LITDATA_CACHE_DIR=/fast-ssd/cache
   litdata cache path    # show active cache directory
   litdata cache clear   # wipe cached chunks

Date/time path templates
~~~~~~~~~~~~~~~~~~~~~~~~

Embed a ``strftime`` pattern in ``{...}`` and LitData expands it to the
current time (useful for versioned ``output_dir``\ s):

.. code:: python

   # e.g. on 2025-05-05 → ".../run_2025-05-05"
   optimize(
       fn=fn,
       inputs=inputs,
       output_dir="s3://my-bucket/datasets/run_{%Y-%m-%d}",
       chunk_bytes="64MB",
   )

Lightning Studio ``/teamspace/...`` paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In Lightning Studios, data connections appear under ``/teamspace/...``.
**Prefer these paths in LitData**: object-store connections use their
backing URL and temporary credentials when needed. Mounted Lightning
Storage filesystems are read and written in place, without redirecting
the dataset to a download cache.

+---------------------------------------------+-----------------------------------------+
| Path prefix                                 | What LitData does                       |
+=============================================+=========================================+
| ``/teamspace/studios/this_studio/...``      | Local Studio workspace disk (not a      |
|                                             | cloud URL)                              |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/studios/<other_studio>/...``   | Resolves to that Studio’s content       |
|                                             | bucket (``s3://`` or ``gs://``)         |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/s3_connections/<name>/...``    | Direct S3 to the connection’s bucket    |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/gcs_connections/<name>/...``   | Direct GCS                              |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/s3_folders/<name>/...``        | S3 folder connection                    |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/gcs_folders/<name>/...``       | GCS folder connection                   |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/lightning_storage/<name>/...`` | Direct R2 for object-store connections; |
|                                             | in-place file access for mounted        |
|                                             | filesystems                             |
+---------------------------------------------+-----------------------------------------+
| ``/teamspace/datasets/...``                 | Teamspace datasets mount → project      |
|                                             | datasets bucket                         |
+---------------------------------------------+-----------------------------------------+

.. code:: python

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

**Tips**

- Version remote outputs (``.../v2``, ``.../run_{%Y-%m-%d}``). Optimized
  datasets are immutable unless you pass ``mode="append"`` or
  ``mode="overwrite"``.
- Outside Studio, use ``s3://`` / ``gs://`` / … with your own
  credentials — ``/teamspace/...`` resolution needs Lightning Studio
  environment variables.
- ``optimize`` / ``map`` with ``num_nodes`` launch a Studio **job** (not
  local multi-process). Prefer a connection / cloud ``output_dir``;
  local / ``this_studio`` optimize outputs go to job artifacts (UI may
  show ``/teamspace/jobs/...``). Details: `distributed
  optimization <#distributed-optimization>`__.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Limit local cache space

.. raw:: html

   </summary>

 

Control how much disk the local chunk cache may use. Downloaded chunks
are deleted after use once the cache exceeds the limit.

Default ``max_cache_size`` is **``None``**: LitData uses **75% of
currently free disk** and still leaves **≥50GB** free when the volume is
large enough for checkpoints. Pass ``"100G"`` / ``"50GB"`` for a fixed
budget, or a float (``0.90``) for that fraction of currently free space.
``MAX_CACHE_SIZE`` overrides the constructor (size or fraction).

Peak disk in flight is roughly:

::

   num_workers × max_pre_download × mean_chunk_size

Keep ``max_cache_size`` comfortably above that peak. For remote
datasets, async chunk prefetch often raises ``max_pre_download`` to
**≥4** automatically — see `async prefetch & environment
variables <#async-prefetch-env>`__.

.. code:: python

   from litdata import StreamingDataset

   dataset = StreamingDataset(
       "s3://my-bucket/my-data",
       max_cache_size="10GB",
       max_pre_download=4,  # chunks each worker may prefetch (default 2; async may floor to 4)
   )

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Async chunk prefetch and environment variables

.. raw:: html

   </summary>

 

Async chunk prefetch
~~~~~~~~~~~~~~~~~~~~

LitData can overlap **remote chunk downloads** with training using
``asyncio`` inside each DataLoader worker’s prepare thread. This is
**not** an async DataLoader — your loop stays:

.. code:: python

   for batch in StreamingDataLoader(dataset, batch_size=64, num_workers=8):
       train_step(batch)

======================================== ==================
Situation                                Async prefetch
======================================== ==================
Remote dataset (``s3://``, ``gs://``, …) **On** by default
Local-only dataset                       **Off** by default
``LITDATA_ASYNC_CHUNK_PREFETCH=1``       Force on
``LITDATA_ASYNC_CHUNK_PREFETCH=0``       Force off
======================================== ==================

When async is on, LitData raises ``max_pre_download`` to at least **4**
so ``asyncio.gather`` has enough in-flight downloads (override with
``LITDATA_ASYNC_MIN_PRE_DOWNLOAD``; set ``0`` to disable the floor).
Concurrent GETs are capped by ``LITDATA_ASYNC_DOWNLOAD_CONCURRENCY``
(default **8**). The prepare thread drains the prefetch queue up to that
gather width whenever a cache slot is free. Peak disk ≈
``num_workers × max_pre_download × chunk_size`` — size
``max_cache_size`` accordingly.

The reader does **not** poll the cache directory for each chunk. After a
download finishes, the downloader atomically ``os.replace``\ s the temp
file and sets an in-process ``Event``. Compressed chunks set that Event
only after decompress publishes the readable ``.bin``. Other DataLoader
workers still fall back to a short filesystem check (Events are per
process).

.. code:: bash

   # Debugging download/delete races — force synchronous downloads
   export LITDATA_ASYNC_CHUNK_PREFETCH=0

   # Keep max_pre_download=2 even with async enabled
   export LITDATA_ASYNC_MIN_PRE_DOWNLOAD=0

   # Cap overlapping remote GETs (default 8)
   export LITDATA_ASYNC_DOWNLOAD_CONCURRENCY=4

Common environment variables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

+------------------------------------------+-------------------------+-------------------------------+
| Variable                                 | Default                 | Purpose                       |
+==========================================+=========================+===============================+
| ``LITDATA_CACHE_DIR``                    | ``~/.lightning/chunks`` | Default chunk cache directory |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_ITEM_SHUFFLE_WINDOW``          | ``256``                 | In-chunk shuffle block size   |
|                                          |                         | when ``item_shuffle_window``  |
|                                          |                         | is omitted (``0`` = full      |
|                                          |                         | permute)                      |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_ASYNC_CHUNK_PREFETCH``         | on for remote           | ``0``/``1`` force async chunk |
|                                          |                         | download overlap              |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_ASYNC_MIN_PRE_DOWNLOAD``       | ``4``                   | Floor for                     |
|                                          |                         | ``max_pre_download`` when     |
|                                          |                         | async is on (``0`` = no       |
|                                          |                         | floor)                        |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_ASYNC_DOWNLOAD_CONCURRENCY``   | ``8``                   | Max in-flight chunk GETs per  |
|                                          |                         | gather                        |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_OBSTORE_STREAM_MIN_CHUNK_MIB`` | ``8``                   | S3 obstore stream chunk size  |
|                                          |                         | (MiB)                         |
+------------------------------------------+-------------------------+-------------------------------+
| ``MAX_WAIT_TIME``                        | ``120``                 | Seconds to wait for a chunk   |
|                                          |                         | before error                  |
+------------------------------------------+-------------------------+-------------------------------+
| ``FORCE_DOWNLOAD_TIME``                  | ``30``                  | Seconds before force          |
|                                          |                         | re-download of a missing      |
|                                          |                         | chunk                         |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_CHECK_UPDATES``                | unset                   | ``1`` enables the PyPI        |
|                                          |                         | upgrade tip (off by default)  |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_DISABLE_VERSION_CHECK``        | on unless updates       | ``1`` skips the upgrade tip   |
|                                          | enabled                 |                               |
+------------------------------------------+-------------------------+-------------------------------+
| ``HF_TOKEN``                             | —                       | Gated Hugging Face datasets   |
+------------------------------------------+-------------------------+-------------------------------+
| ``DEBUG_LITDATA`` / ``PRINT_DEBUG_LOGS`` | ``0``                   | Internal debug / stdout logs  |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_LOG_FILE``                     | ``litdata_debug.log``   | ``enable_tracer()`` output    |
|                                          |                         | path                          |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_TRACE_LEVEL``                  | unset                   | ``batch`` / ``chunk`` /       |
|                                          |                         | ``sample`` / ``debug`` /      |
|                                          |                         | ``off`` (see `Debug &         |
|                                          |                         | Profile <#debug-profile>`__)  |
+------------------------------------------+-------------------------+-------------------------------+
| ``LITDATA_TRACE_CATEGORIES``             | from level              | Comma-separated cats,         |
|                                          |                         | e.g. ``download,read,delete`` |
+------------------------------------------+-------------------------+-------------------------------+

Multi-node ``optimize``/``map`` on Studios also uses
``DATA_OPTIMIZER_*`` (set by the platform). Full catalog (debug logs,
Studio injects, torchrun): see the LitData skill
``reference/env-vars.md`` when using agent skills, or the source modules
``constants.py`` / ``async_prefetch.py``.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Change cache directory path

.. raw:: html

   </summary>

 

Specify where cached chunk files are stored.

.. code:: python

   from litdata import StreamingDataset
   from litdata.streaming.cache import Dir

   # Simple: dedicated cache directory
   dataset = StreamingDataset("s3://my-bucket/my_optimized_dataset", cache_dir="/path/to/your/cache")

   # Or when cache path and remote URL should differ:
   dataset = StreamingDataset(input_dir=Dir(path="/path/to/your/cache", url="s3://my-bucket/my_optimized_dataset"))

Global default without passing ``cache_dir`` every time:

.. code:: bash

   export LITDATA_CACHE_DIR=/path/to/your/cache

CLI:

.. code:: bash

   litdata cache path    # print the active cache directory
   litdata cache clear   # delete cached chunks

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Optimize loading on networked drives

.. raw:: html

   </summary>

 

Optimize data handling for computers on a local network to improve
performance for on-site setups.

On-prem compute nodes can mount and use a network drive. A network drive
is a shared storage device on a local area network. In order to reduce
their network overload, the ``StreamingDataset`` supports ``caching``
the data chunks.

.. code:: python

   from litdata import StreamingDataset

   dataset = StreamingDataset(input_dir="local:/data/shared-drive/some-data")

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Direct reads on Linux NFS

.. raw:: html

   </summary>

 

For a working set larger than client RAM, direct I/O can avoid filling
the client’s page cache with streamed payloads. It is an opt-in
performance option: benchmark it with your access pattern. Server-side
caches still apply. This support is currently limited to Linux
x86_64/aarch64 and regular files on NFS; other filesystems raise an
error rather than silently using buffered reads.

For LitData window reads, no compiler or preload library is needed:

.. code:: python

   from litdata import StreamingDataset, TemporalArrayLoader

   windows = StreamingDataset(
       "/mnt/dataset",
       item_loader=TemporalArrayLoader(),
       window_direct_io=True,
   )
   sample = windows.read_window(0, start=128, frames=64)

``window_direct_io=True`` supports ``read_window`` and ``aread_window``
on uncompressed, unencrypted datasets. It disables the window mmap path
and ordinary dataset indexing/iteration. Keep sampling in your
application and call window reads from your DataLoader workers. Defaults
remain unchanged.

Custom Python loaders can use the same reader without converting to
LitData:

.. code:: python

   from litdata.utilities.direct_io import open_nfs_direct

   with open_nfs_direct("/mnt/dataset/payload.bin") as handle:
       handle.seek(123)
       data = handle.read(4096)

This returns an unbuffered, read-only ``FileIO`` handle. Open it inside
each worker, close it normally, and handle short reads when an exact
byte count is required. Linux NFS permits unaligned byte ranges; this
helper does not generalize that assumption to local disks. Do not mmap
the same payload or modify files during reads.

Experimental launcher for Lance and other native readers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A native reader opens its own files, so the Python opener above cannot
change its behavior. The launcher below builds a small C preload helper
and starts your command with it. A system C compiler (``cc``) and
mounted ``/proc`` are required. Only read-only regular files under the
resolved root with the selected suffixes receive ``O_DIRECT``. Metadata
and writes retain their existing behavior.

.. code:: bash

   python -m litdata.utilities.direct_io \
     --root /mnt/dataset --suffix .lance -- \
     python train.py --data /mnt/dataset

Use ``--suffix .bin`` for a native reader of binary payload files, or
repeat ``--suffix`` to select several types. Run from a foreground
terminal and wait for all workers to finish. The temporary compiled
helper is removed when the command exits. A Python application can use
``nfs_direct_io_environment(root, suffixes=[".lance"])`` as a context
manager and pass its returned environment to
``subprocess.run(..., env=env, check=True)``.

This is experimental integration support, not an upstream Lance
configuration option. It supports dynamically linked libc
``open``/``openat`` readers, including the tested Lance ``file+uring``
path. It does not enable io_uring by itself, change already-open files,
or affect the current Python process. Readers using mmap, static
binaries, raw open syscalls, or io_uring open operations are
unsupported. Do not use it for applications that detach workers after
their parent exits. Use an immutable dataset and verify the reader’s
actual direct-I/O path before interpreting cache-bypass or throughput
results. No speedup is guaranteed.

.. raw:: html

   </details>

Preprocessing, updates, and multi-node jobs
-------------------------------------------

.. raw:: html

   <details>

.. raw:: html

   <summary>

Parallelize data transformations (map)

.. raw:: html

   </summary>

 

Apply the same change to different parts of the dataset at once to save
time and effort.

The ``map`` operator applies a function over a list of inputs. **``fn``
must write into ``output_dir`` and return ``None``.** Guard with
``if __name__ == "__main__"`` when using multiple workers.

.. code:: python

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

**``map`` arguments**

+--------------------------+-------------------+------------------------------------+
| Argument                 | Default           | Description                        |
+==========================+===================+====================================+
| ``fn``                   | required          | ``fn(input, output_dir) -> None``  |
+--------------------------+-------------------+------------------------------------+
| ``inputs``               | required          | Sequence or                        |
|                          |                   | ``StreamingDataLoader``            |
+--------------------------+-------------------+------------------------------------+
| ``output_dir``           | required          | Local or cloud path                |
|                          |                   | (`resolver <#resolve-paths>`__)    |
+--------------------------+-------------------+------------------------------------+
| ``input_dir``            | ``None``          | Root for remote inputs (background |
|                          |                   | download while processing)         |
+--------------------------+-------------------+------------------------------------+
| ``weights``              | ``None``          | Per-input weights to balance       |
|                          |                   | workers                            |
+--------------------------+-------------------+------------------------------------+
| ``num_workers``          | CPU count         | Local process workers              |
+--------------------------+-------------------+------------------------------------+
| ``fast_dev_run``         | ``False``         | Process only a few items (``True`` |
|                          |                   | → small default, or an int)        |
+--------------------------+-------------------+------------------------------------+
| ``num_nodes`` /          | ``None``          | Scale out on `Lightning            |
| ``machine``              |                   | Studios <https://lightning.ai/>`__ |
+--------------------------+-------------------+------------------------------------+
| ``num_downloaders`` /    | auto              | I/O concurrency per worker         |
| ``num_uploaders``        |                   |                                    |
+--------------------------+-------------------+------------------------------------+
| ``reorder_files``        | ``True``          | Pack by file size for balance;     |
|                          |                   | ``False`` preserves order          |
+--------------------------+-------------------+------------------------------------+
| ``error_when_not_empty`` | ``False``         | Error if ``output_dir`` already    |
|                          |                   | has files                          |
+--------------------------+-------------------+------------------------------------+
| ``reader``               | default           | Custom reader for inputs           |
+--------------------------+-------------------+------------------------------------+
| ``batch_size``           | ``None``          | Group inputs into batches for      |
|                          |                   | ``fn``                             |
+--------------------------+-------------------+------------------------------------+
| ``start_method``         | spawn†            | Multiprocessing start method       |
|                          |                   | (†spawn unless IPython)            |
+--------------------------+-------------------+------------------------------------+
| ``optimize_dns``         | ``None``          | Optimized DNS (Studio / cloud)     |
+--------------------------+-------------------+------------------------------------+
| ``storage_options``      | ``{}``            | Cloud credentials / endpoints      |
+--------------------------+-------------------+------------------------------------+
| ``keep_data_ordered``    | ``False``         | Shared work queue (faster for      |
|                          |                   | uneven workers). ``True`` keeps a  |
|                          |                   | static per-worker slice. Forced    |
|                          |                   | ``True`` with ``use_checkpoint`` / |
|                          |                   | ``align_chunking``.                |
+--------------------------+-------------------+------------------------------------+

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

optimize arguments reference

.. raw:: html

   </summary>

 

Full knob list for ``litdata.optimize`` (see Quick start for the minimal
recipe). **Exactly one of ``chunk_bytes`` or ``chunk_size``.** Use
``if __name__ == "__main__"``.

+----------------------------+----------------------+----------------------------------+
| Argument                   | Default              | Description                      |
+============================+======================+==================================+
| ``fn``                     | required             | Maps each input → sample (or     |
|                            |                      | ``yield`` samples / skip bad     |
|                            |                      | ones)                            |
+----------------------------+----------------------+----------------------------------+
| ``inputs``                 | ``None``             | Sequence or                      |
|                            |                      | ``StreamingDataLoader`` (ignored |
|                            |                      | if ``queue`` is set)             |
+----------------------------+----------------------+----------------------------------+
| ``queue``                  | ``None``             | ``multiprocessing.Queue`` of     |
|                            |                      | live inputs; send **one**        |
|                            |                      | ``ALL_DONE`` when finished       |
+----------------------------+----------------------+----------------------------------+
| ``output_dir``             | ``"optimized_data"`` | Local or cloud                   |
|                            |                      | (`resolver <#resolve-paths>`__); |
|                            |                      | version remote prefixes          |
+----------------------------+----------------------+----------------------------------+
| ``input_dir``              | ``None``             | Remote input root for background |
|                            |                      | download                         |
+----------------------------+----------------------+----------------------------------+
| ``weights``                | ``None``             | Per-input weights to balance     |
|                            |                      | workers                          |
+----------------------------+----------------------+----------------------------------+
| ``chunk_bytes``            | ``None``             | Max bytes per chunk              |
|                            |                      | (e.g. ``"64MB"``; see            |
|                            |                      | `FAQ <#faq-chunk-shuffle>`__ for |
|                            |                      | larger samples)                  |
+----------------------------+----------------------+----------------------------------+
| ``chunk_size``             | ``None``             | Max items (or tokens with        |
|                            |                      | ``TokensLoader``) per chunk      |
+----------------------------+----------------------+----------------------------------+
| ``align_chunking``         | ``False``            | Match single-worker chunk        |
|                            |                      | boundaries (needs                |
|                            |                      | ``chunk_size``; uneven load)     |
+----------------------------+----------------------+----------------------------------+
| ``compression``            | ``None``             | ``"zstd"`` or ``"zstd:N"``       |
|                            |                      | (numeric level). Pair with       |
|                            |                      | ``compression_level`` for pytree |
|                            |                      | wrap                             |
+----------------------------+----------------------+----------------------------------+
| ``compression_level``      | ``"batch"`` (zstd)   | ``"batch"`` framed ``.bin``;     |
|                            |                      | ``"chunk"`` whole-file           |
|                            |                      | ``.zstd.bin``; ``"sample"``      |
|                            |                      | per-item zstd                    |
+----------------------------+----------------------+----------------------------------+
| ``compression_batch_size`` | ``256``              | Items per frame when             |
|                            |                      | ``compression_level="batch"``    |
|                            |                      | (matches Arrow IPC / decode      |
|                            |                      | windows)                         |
+----------------------------+----------------------+----------------------------------+
| ``encryption``             | ``None``             | ``FernetEncryption`` /           |
|                            |                      | ``RSAEncryption`` / custom       |
|                            |                      | (`encrypt <#encrypt-decrypt>`__) |
+----------------------------+----------------------+----------------------------------+
| ``num_workers``            | CPU count            | Local workers                    |
+----------------------------+----------------------+----------------------------------+
| ``fast_dev_run``           | ``False``            | Smoke a subset of inputs         |
+----------------------------+----------------------+----------------------------------+
| ``num_nodes`` /            | ``None``             | Multi-node on Lightning Studios  |
| ``machine``                |                      |                                  |
+----------------------------+----------------------+----------------------------------+
| ``num_downloaders`` /      | auto                 | I/O concurrency per worker       |
| ``num_uploaders``          |                      |                                  |
+----------------------------+----------------------+----------------------------------+
| ``reorder_files``          | ``True``             | Size-based packing; ``False``    |
|                            |                      | preserves order                  |
+----------------------------+----------------------+----------------------------------+
| ``reader``                 | default              | Custom input reader              |
+----------------------------+----------------------+----------------------------------+
| ``batch_size``             | ``None``             | Group inputs for ``fn``          |
+----------------------------+----------------------+----------------------------------+
| ``mode``                   | ``None``             | ``"append"`` or ``"overwrite"``  |
|                            |                      | existing dataset; default treats |
|                            |                      | data as immutable                |
+----------------------------+----------------------+----------------------------------+
| ``use_checkpoint``         | ``False``            | Resume an interrupted optimize   |
|                            |                      | from ``.checkpoints``            |
+----------------------------+----------------------+----------------------------------+
| ``item_loader``            | ``None``             | e.g. ``TokensLoader()`` for      |
|                            |                      | contiguous tokens                |
+----------------------------+----------------------+----------------------------------+
| ``start_method``           | spawn†               | Multiprocessing start method     |
+----------------------------+----------------------+----------------------------------+
| ``optimize_dns``           | ``None``             | Optimized DNS                    |
+----------------------------+----------------------+----------------------------------+
| ``storage_options``        | ``{}``               | Cloud credentials / endpoints    |
+----------------------------+----------------------+----------------------------------+
| ``keep_data_ordered``      | ``False``            | Shared queue among workers.      |
|                            |                      | ``True`` keeps input order.      |
|                            |                      | Forced ``True`` with             |
|                            |                      | ``use_checkpoint`` /             |
|                            |                      | ``align_chunking``.              |
+----------------------------+----------------------+----------------------------------+
| ``key_fn``                 | ``None``             | Optional ``sample -> key``       |
|                            |                      | callable writing a ``keys/``     |
|                            |                      | Parquet sidecar for ``ds[key]``  |
|                            |                      | / ``dataset_update``             |
+----------------------------+----------------------+----------------------------------+
| ``format``                 | ``None`` (``"v2"``)  | Output storage format: ``"v2"``  |
|                            |                      | (default columnar ``.ld2``       |
|                            |                      | repository) or ``"v1"`` (legacy  |
|                            |                      | ``.bin`` chunks)                 |
+----------------------------+----------------------+----------------------------------+
| ``verbose``                | ``True``             | Progress logging                 |
+----------------------------+----------------------+----------------------------------+

Related features: `shared queue <#shared-queue>`__, `queue
input <#queue-input>`__, `append/overwrite <#modify-datasets>`__,
`compression <#compression>`__, `TokensLoader / LLM <#llm-training>`__,
`filter <#filter-data>`__.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Cloud-optimized walk (list files at scale)

.. raw:: html

   </summary>

 

``litdata.walk`` is a threaded, cloud-friendly alternative to
``os.walk`` for building large ``inputs=`` lists (especially on
Lightning Studios). Yields ``(dirpath, dirnames, filenames)`` like
``os.walk``, but **order is not depth-first**.

.. code:: python

   from litdata import walk, optimize

   inputs = []
   for root, dirs, files in walk("/teamspace/s3_connections/my-data/raw", max_workers=32):
       for name in files:
           if name.endswith(".jpg"):
               inputs.append(f"{root}/{name}")

   if __name__ == "__main__":
       optimize(fn=load_image, inputs=inputs, output_dir="...", chunk_bytes="64MB")

Prints a warning outside Lightning Studio — it is optimized for that
environment; elsewhere prefer ``os.walk`` or your cloud SDK’s listing
API.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Use shared queue for optimizing

.. raw:: html

   </summary>

 

``optimize`` / ``map`` default to a **shared per-node queue**
(``keep_data_ordered=False``). Work is packed per node, then every
worker on that node pulls the next item, so a slow worker does not leave
others idle. Set ``keep_data_ordered=True`` to keep a static per-worker
slice (required for ``use_checkpoint`` and ``align_chunking``).

Local ``output_dir`` writes chunks in place. Remote inputs and outputs
use the streaming downloader (``adownload_file`` / ``aupload_file``,
obstore when available).

.. code:: python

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

Shared queue vs ordered (skewed local files)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/bench/bench_node_queue.py --files 4000 --workers 8`` (first
500 files are 1 MiB). Previously, unordered optimize sat on a 200s
empty-queue timeout after work finished.

+---------------------------+-----------------------------+-----------+--------------------+
| Implementation            | Mode                        | Time      | Throughput         |
+===========================+=============================+===========+====================+
| Legacy (old default)      | ``keep_data_ordered=True``  | 23.7s     | 169 files/s        |
+---------------------------+-----------------------------+-----------+--------------------+
| Legacy                    | ``keep_data_ordered=False`` | 223.6s    | 18 files/s         |
+---------------------------+-----------------------------+-----------+--------------------+
| Current                   | ``keep_data_ordered=True``  | 22.9s     | 175 files/s        |
+---------------------------+-----------------------------+-----------+--------------------+
| Current (**default**)     | ``keep_data_ordered=False`` | **18.8s** | 213 files/s        |
+---------------------------+-----------------------------+-----------+--------------------+

Shared-queue **before → after: ~12×**. Shared-queue default vs previous
ordered default: **1.22×**.

Local / remote input × output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``python scripts/bench/bench_node_queue.py --files 200 --workers 4 --io-matrix``
(first 50 files are 1 MiB).

=============== ======= ========= =======
Topology        Ordered Shared    Speedup
=============== ======= ========= =======
local → local   6.55s   **2.96s** 2.21×
remote → local  7.44s   **3.48s** 2.14×
local → remote  10.98s  **6.51s** 1.69×
remote → remote 11.48s  **8.55s** 1.34×
=============== ======= ========= =======

Shared queue balances uneven workers. It does not change later
``StreamingDataset`` throughput.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Use a Queue as input for optimizing data

.. raw:: html

   </summary>

 

Sometimes you don’t have a static list of inputs to optimize — instead,
you have a stream of data coming in over time. In such cases, you can
use a multiprocessing.Queue to feed data into the optimize() function.

- This is especially useful when you’re collecting data from a remote
  source like a web scraper, socket, or API.

- You can also use this setup to store ``replay buffer`` data during
  reinforcement learning and later stream it back for training.

.. code:: python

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

..

   Note: Using queues to optimize your dataset impacts optimization
   time, not streaming speed.

   Irrespective of number of workers, you only need to put one sentinel
   value to signal completion.

   It’ll be handled internally by LitData.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Merge datasets

.. raw:: html

   </summary>

 

Merge multiple optimized datasets into one.

.. code:: python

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

If you wrote chunks yourself (``Cache`` / ``BinaryWriter``) and only
have ``{rank}.index.json`` shards, finish the dataset:

.. code:: python

   from litdata import complete_dataset, StreamingDataset

   complete_dataset("my_chunks")  # no-op if index.json already exists
   StreamingDataset("my_chunks")  # also tries this automatically

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Easily modify optimized cloud datasets

.. raw:: html

   </summary>

 

Add new data to an existing dataset or start fresh if needed, providing
flexibility in data management.

LitData optimized datasets are assumed to be immutable. However, you can
make the decision to modify them by changing the mode to either
``append`` or ``overwrite``.

.. code:: python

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

The ``overwrite`` mode will delete the existing data and start from
fresh.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Filter illegal data

.. raw:: html

   </summary>

 

Sometimes, you have bad data that you don’t want to include in the
optimized dataset. With LitData, yield only the good data sample to
include.

.. code:: python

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

You can even use try/expect.

.. code:: python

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

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Reduce memory use for large files

.. raw:: html

   </summary>

 

Handle large data files efficiently without using too much of your
computer’s memory.

**Optimize from parquet** (convert into LitData chunks) when you need
tokenization or LitData’s binary format. To **stream parquet without
converting**, see `Stream parquet datasets <#stream-parquet>`__.

When processing large parquet files, ``yield`` one item at a time to
keep memory low:

.. code:: python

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

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Optimize / map across multiple machines (Lightning Studios)

.. raw:: html

   </summary>

 

On `Lightning Studios <https://lightning.ai/>`__, ``num_nodes`` and
``machine`` scale ``optimize`` / ``map`` across many machines. This is
**not** the same as ``num_workers`` (processes on one machine).

**How it works**

1. You call ``optimize(..., num_nodes=N, machine=...)`` (or ``map``)
   inside a Studio.
2. LitData starts a **data-prep job** that re-runs your script on **N**
   machines.
3. Each machine processes a shard of the inputs
   (``num_nodes × num_workers`` total workers). The last node merges
   chunk indexes into a single ``index.json``.
4. Your local call blocks until the job finishes; open the printed Runs
   URL to monitor.

Outside Studio, passing ``num_nodes`` / ``machine`` raises an error
(create a Studio account to use multi-node).

.. code:: python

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

**Where outputs land**

+--------------------------------------------+-------------------------------+
| ``output_dir``                             | Result                        |
+============================================+===============================+
| ``/teamspace/s3_connections/...``,         | Written directly to that      |
| ``/teamspace/datasets/...``, ``s3://...``, | store (**recommended**)       |
| ``gs://...``                               |                               |
+--------------------------------------------+-------------------------------+
| Local or                                   | Remapped to the job’s         |
| ``/teamspace/studios/this_studio/...``     | **artifacts** storage; the    |
|                                            | Studio UI may also expose it  |
|                                            | under                         |
|                                            | ``/teamspace/jobs/<job>/...`` |
+--------------------------------------------+-------------------------------+

.. code:: python

   from litdata import StreamingDataset

   # Prefer the same connection / cloud URL you wrote to:
   dataset = StreamingDataset("/teamspace/s3_connections/my-data/optimized-v1")

The same ``num_nodes`` / ``machine`` pattern works with ``map``. See
also `Parallelize transforms and data
optimization <#parallelize-transforms-and-data-optimization-on-cloud-machines>`__.

.. raw:: html

   </details>

Security, debugging, and profiling
----------------------------------

.. raw:: html

   <details>

.. raw:: html

   <summary>

Encrypt and decrypt data at chunk or sample level

.. raw:: html

   </summary>

 

Encrypt optimized data at **sample** or **chunk** level. Built-ins:
``FernetEncryption`` and ``RSAEncryption``
(``litdata.utilities.encryption``). Requires the ``cryptography``
package. **Not supported for Mosaic MDS.**

====================== =================================
``level``              Meaning
====================== =================================
``"sample"`` (default) Encrypt each sample independently
``"chunk"``            Encrypt whole chunks
====================== =================================

**Fernet (symmetric)**

.. code:: python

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

**RSA (asymmetric)**

.. code:: python

   from litdata.utilities.encryption import RSAEncryption

   rsa = RSAEncryption(password="your_secure_password", level="sample")  # or "chunk"
   optimize(fn=fn, inputs=list(range(5)), output_dir=data_dir, chunk_bytes="64MB", encryption=rsa)
   rsa.save("rsa.pem")

   rsa = RSAEncryption.load("rsa.pem", password="your_secure_password")
   ds = StreamingDataset(input_dir=data_dir, encryption=rsa)

**Custom algorithm** — subclass ``Encryption`` and implement ``encrypt``
/ ``decrypt`` / ``save`` / ``load`` / ``state_dict`` / ``algorithm``.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Profile data loading speed

.. raw:: html

   </summary>

 

``StreamingDataLoader`` can record a **viztracer** Chrome trace of the
DataLoader worker loop so you can see where time goes (fetch,
deserialize, collate, IPC).

.. _prerequisites-1:

Prerequisites
~~~~~~~~~~~~~

.. code:: bash

   pip install viztracer

Profiling requires **``num_workers >= 1``** (raises otherwise). On
multi-GPU, only **global rank 0** installs the worker profiler.

Usage
~~~~~

.. code:: python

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

+--------------------------+---------------------------+---------------------------+
| Arg                      | Default                   | Meaning                   |
+==========================+===========================+===========================+
| ``profile_batches``      | ``False``                 | ``int`` → stop after that |
|                          |                           | many **recorded**         |
|                          |                           | batches; ``True`` →       |
|                          |                           | profile until the         |
|                          |                           | iterator ends; ``False``  |
|                          |                           | → off                     |
+--------------------------+---------------------------+---------------------------+
| ``profile_skip_batches`` | ``0``                     | Batches to skip before    |
|                          |                           | the tracer starts (useful |
|                          |                           | to skip cache cold-start) |
+--------------------------+---------------------------+---------------------------+
| ``profile_dir``          | current working directory | Directory for             |
|                          |                           | ``result.json``           |
|                          |                           | (overwrites an existing   |
|                          |                           | file)                     |
+--------------------------+---------------------------+---------------------------+

Only **worker 0** is instrumented. When an ``int`` is used, the tracer
wraps ``fetcher.fetch`` and stops after
``profile_skip_batches + profile_batches`` fetch calls. When ``True``,
tracing runs for the lifetime of that worker loop.

View the trace
~~~~~~~~~~~~~~

.. code:: bash

   # Option A — Chrome
   # open chrome://tracing and load profiles/result.json

   # Option B — Perfetto (often better for large traces)
   # open https://ui.perfetto.dev and load the same file

.. _tips-1:

Tips
~~~~

- Delete or change ``profile_dir`` between runs — LitData removes an
  existing ``result.json`` before starting.
- Pair with a wiped chunk cache if you care about **cold** epoch
  behavior (``litdata cache clear``). ### cProfile (main + worker 0)

Stdlib statistical profile of **the parent process** (queue wait,
unpickle, collate handoff) and **worker 0** (fetch, decode, transforms).
No extra package.

.. code:: python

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

.. code:: bash

   python -m pstats profiles/cprofile_worker0.prof
   # then: sort tottime   stats 30

Do not set ``profile_cprofile`` and ``profile_batches`` together — both
install a ``sys.setprofile`` hook. With ``num_workers=0`` only the main
file is written. The parent profiler starts **after** workers spawn so
fork does not inherit an active cProfile.

- For deeper LitData internals (download / read / delete timeline), use
  ``enable_tracer()`` +
  `Litracer <https://github.com/Lightning-AI/litracer>`__ instead — see
  `Debug & Profile LitData <#debug-profile>`__. That path is
  complementary: viztracer = DataLoader worker CPU timeline; cProfile =
  function self/cum time; Litracer = LitData pipeline events.

.. raw:: html

   </details>

.. raw:: html

   <details>

.. raw:: html

   <summary>

Debug and profile LitData with logs and Litracer

.. raw:: html

   </summary>

 

``enable_tracer()`` records the streaming pipeline (download vs read vs
delete vs batch) as one-line events.
`Litracer <https://github.com/Lightning-AI/litracer>`__ converts that
log into a Chrome / `Perfetto <https://ui.perfetto.dev>`__ trace.

This is complementary to ```profile_batches`` <#profile-loading>`__
(viztracer = DataLoader worker **CPU**; Litracer = LitData **pipeline**
events).

.. code:: python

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

+-------------------------------+--------------------------------------+
| Level                         | Events                               |
+===============================+======================================+
| ``batch``                     | Epoch + per-batch spans, plus        |
|                               | crashes                              |
+-------------------------------+--------------------------------------+
| ``chunk`` (default)           | + ``download``, ``read``,            |
|                               | ``delete``, ``decompress``,          |
|                               | ``prefetch``                         |
+-------------------------------+--------------------------------------+
| ``sample``                    | + per-item ``__getitem__`` (high     |
|                               | volume)                              |
+-------------------------------+--------------------------------------+
| ``debug``                     | + ``.cnt`` lock refcount spans       |
+-------------------------------+--------------------------------------+
| ``off``                       | Disable                              |
+-------------------------------+--------------------------------------+

Event **names** are stable (``download``, ``read``, ``delete``,
``batch``, ``sample``, ``crash``). Chunk / sample indexes live in args
so Perfetto groups all downloads together. Each line is ``key: value;``
pairs with Chrome **microsecond** timestamps. Crashes are a one-line
instant (``ph: I``, ``name: crash``); the Python traceback is printed to
**stderr**, not the log file (a multi-line ``logger.exception`` would
break Litracer).

Env overrides: ``LITDATA_LOG_FILE``, ``LITDATA_TRACE_LEVEL``,
``LITDATA_TRACE_CATEGORIES`` (comma-separated). Tracer calls are no-ops
when tracing is off.

1. Generate the log:

   .. code:: bash

      python train.py   # writes litdata_debug.log

2. Install `Litracer <https://github.com/Lightning-AI/litracer>`__ (Go
   1.23+):

   .. code:: bash

      git clone https://github.com/Lightning-AI/litracer.git
      cd litracer && go build -o litracer .

   Or ``go install github.com/deependujha/litracer@latest`` (published
   Go module path). Until ``go.mod`` is renamed,
   ``go install github.com/Lightning-AI/litracer@latest`` does not work.
   Release binaries: `GitHub
   Releases <https://github.com/Lightning-AI/litracer/releases>`__.

3. Convert and open in Perfetto:

   .. code:: bash

      litracer --quiet --validate -o litdata_trace.json.gz litdata_debug.log
      litracer --quiet --cat download,read,delete -o io.json.gz litdata_debug.log
      # open the .json.gz at https://ui.perfetto.dev (preferred) or chrome://tracing

   ``--quiet`` prints a one-line summary (per-category durations,
   unmatched B/E, crashes). ``--cat`` keeps only those categories.
   Matched B/E pairs become complete (``ph: X``) spans unless
   ``--no-complete``. Default output is gzip Chrome JSON (``.json.gz``)
   — both Perfetto and ``chrome://tracing`` open it; pass
   ``-o file.json`` for uncompressed.

- For trace files ``> 2GB``, see `Perfetto large
  traces <https://perfetto.dev/docs/visualization/large-traces>`__.
- If you connect Perfetto to the RPC server, prefer Chrome over Brave
  (Brave often does not autodetect the RPC server).

**Multi-worker ``s3://`` ``FileNotFoundError`` after ~120s:**
``num_workers=0`` working while ``num_workers>0`` fails usually means
the DataLoader parent started obstore (tokio) before fork and worker
GETs hung. Current LitData fetches ``index.json`` with boto3 so workers
can lazy-init obstore; they fall back to boto3 if the parent already
started the runtime. On Studio R2 / ``lightning_storage``, the same
symptom can be a prefetch-thread crash (``data_connection_id`` /
``endpoint_url`` into ``boto3.Session``) — look for
``[litdata] PrepareChunksThread CRASHED`` on stderr and a ``crash``
instant in the trace.

.. raw:: html

   </details>

--------------

Benchmarks
==========

All charts below were measured sequentially on an idle **8× NVIDIA
H200** host (``192 vCPUs``, Python 3.13 GIL and free-threaded Python
3.14t ``PYTHON_GIL=0``, pure NVMe & direct S3, zero FUSE).

**For complete numerical tables** — including NVMe pretrain, v2 vs
Parquet vs v1, Remote S3 Range projection & cold OS I/O, ImageNet-1.2M
across NVMe / Cloudflare R2 / AWS S3 / Vast NFS, raw files
(``StreamingRawDataset``), Time to optimize, threaded / Python 3.14t /
``iceoryx2``, pinned host ring + CUDA H2D + ``FusedJPEGDecoder``, and
bundled Rust serializers — see
```benchmarks/RESULTS.md`` </home/runner/work/litData/litData/benchmarks/RESULTS.md>`__
(`reproduce the S3
benchmark <https://lightning.ai/lightning-ai/studios/benchmark-cloud-data-loading-libraries>`__).

1. Pretrain streaming: LitData v2 vs v1 (NVMe, Python 3.13 & 3.14t)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Up to* **1.49M samp/s (``6.12 BTok/s``)** *on ``text_4096`` and*
**107.3 GiB/s** *zero-copy on ``vlm_mammoth`` (*\ **2.8×–21×** *faster
than v1,* **2.0× less RSS** *at DOP=64).*

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/ldv2_pretrain_throughput.png
   :alt: LitData v2 vs v1 Local NVMe Pretrain Streaming on H200

   LitData v2 vs v1 Local NVMe Pretrain Streaming on H200

2. Storage format comparison: LitData v2 vs Parquet vs v1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Up to* **29.2× faster writes** *(even with AES-256-GCM encryption),*
**3.39× faster full scans**\ *,* **33.2M rows/s** *1/17 projection
beating Parquet, and* **1,750× faster** *per-stripe CRC32C sparse
``take()``.*

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/ldv2_format_comparison.png
   :alt: Storage Format Benchmarks: LitData v2 vs Parquet vs v1

   Storage Format Benchmarks: LitData v2 vs Parquet vs v1

3. Remote S3 Range projection, cold NVMe OS I/O & ImageNet-1.2M → H200
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**280.4× less remote S3 egress** *(``0.99 MB`` vs ``278.4 MB``),*
**353.6× less cold NVMe OS I/O**\ *, and* **36,895 img/s**
*(``34.5 s``/epoch) ImageNet-1.2M → H200 (``33,396 img/s`` on standard
Py3.13 GIL).*

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/ldv2_cloud_io_reduction.png
   :alt: LitData v2 Remote S3 Egress, Cold NVMe OS I/O & ImageNet-1.2M
   Efficiency

   LitData v2 Remote S3 Egress, Cold NVMe OS I/O & ImageNet-1.2M
   Efficiency

4. Bundled Rust serializers (``LITDATA_USE_RUST=1`` vs pure Python)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Up to* **7.6× faster** *binary JSON serialization and* **5.5× faster**
*Rayon-parallel SIMD JPEG array decoding — bundled directly in
``pip install litdata``.*

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/rust_serializers_speedup.png
   :alt: High-ROI Rust Serializers Speedup on NVIDIA H200

   High-ROI Rust Serializers Speedup on NVIDIA H200

..

   See
   ```benchmarks/RESULTS.md`` </home/runner/work/litData/litData/benchmarks/RESULTS.md>`__
   for all full numerical tables, hardware notes, and reproduction
   commands.

--------------

Parallelize transforms and optimization on cloud machines 
==========================================================

.. container::

Both ``map()`` and ``optimize()`` scale linearly across machines on
`Lightning
Studios <https://lightning.ai/?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__
(`distributed optimization details <#distributed-optimization>`__):
e.g., an embedding job taking 56 hours on 1 A10G machine drops to 14
hours on 4 machines and 53 minutes on 64 machines.

.. code:: python

   from litdata import Machine, map, optimize

   # Distributed transform
   map(
       fn=transform_fn,
       inputs=inputs,
       output_dir="/teamspace/s3_connections/my-data/transformed",
       num_nodes=32,
       machine=Machine.DATA_PREP,  # omit to inherit the Studio machine
   )

   # Distributed optimize (last node merges the index automatically)
   optimize(
       fn=prepare_sample,
       inputs=inputs,
       output_dir="/teamspace/s3_connections/my-data/optimized-v1",
       chunk_bytes="64MB",
       num_nodes=32,
       machine=Machine.DATA_PREP,
   )

Example: `process LAION-400M in 2 hours across 32 × 32-CPU
machines <https://lightning.ai/lightning-ai/studios/use-or-explore-laion-400million-dataset>`__.
Need GPUs or clusters? `Lightning
Cloud <https://lightning.ai/?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__
provides `GPUs from
$0.19 <https://lightning.ai/pricing?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__,
`training
clusters <https://lightning.ai/clusters?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__,
`AI
Studios <https://lightning.ai/studios?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__,
`Notebooks <https://lightning.ai/notebooks?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__,
and `inference
endpoints <https://lightning.ai/deploy?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__.

--------------

Start from a template
=====================

End-to-end runnable templates on Lightning Studios:

.. _transform-datasets-1:

Transform datasets
~~~~~~~~~~~~~~~~~~

+---------------------------------------------------------------------------------------------------+-----------+---------------+---------------+----------------------------------------------------------------+
| Studio                                                                                            | Data type | Time          | Machines      | Dataset                                                        |
+===================================================================================================+===========+===============+===============+================================================================+
| `Download                                                                                         | Image &   | 120 min       | 32            | `LAION-400M <https://laion.ai/blog/laion-400-open-dataset/>`__ |
| LAION-400M <https://lightning.ai/lightning-ai/studios/use-or-explore-laion-400million-dataset>`__ | text      |               |               |                                                                |
+---------------------------------------------------------------------------------------------------+-----------+---------------+---------------+----------------------------------------------------------------+
| `Tokenize 2M Swedish Wikipedia                                                                    | Text      | 7 min         | 4             | `Swedish                                                       |
| articles <https://lightning.ai/lightning-ai/studios/tokenize-2m-swedish-wikipedia-articles>`__    |           |               |               | Wikipedia <https://huggingface.co/datasets/wikipedia>`__       |
+---------------------------------------------------------------------------------------------------+-----------+---------------+---------------+----------------------------------------------------------------+
| `Embed English Wikipedia under                                                                    | Text      | 15 min        | 3             | `English                                                       |
| $5 <https://lightning.ai/lightning-ai/studios/embed-english-wikipedia-under-5-dollars>`__         |           |               |               | Wikipedia <https://huggingface.co/datasets/wikipedia>`__       |
+---------------------------------------------------------------------------------------------------+-----------+---------------+---------------+----------------------------------------------------------------+

Optimize and stream
~~~~~~~~~~~~~~~~~~~

+-----------------------------------------------------------------------------------------------------+-----------+---------------+---------------+---------------------------------------------------------------------------------------------------------------------+
| Studio                                                                                              | Data type | Time          | Machines      | Dataset                                                                                                             |
+=====================================================================================================+===========+===============+===============+=====================================================================================================================+
| `Benchmark cloud data-loading                                                                       | Image &   | 10 min        | 1             | `ImageNet-1M <https://paperswithcode.com/sota/image-classification-on-imagenet?tag_filter=171>`__                   |
| libraries <https://lightning.ai/lightning-ai/studios/benchmark-cloud-data-loading-libraries>`__     | label     |               |               |                                                                                                                     |
+-----------------------------------------------------------------------------------------------------+-----------+---------------+---------------+---------------------------------------------------------------------------------------------------------------------+
| `Optimize geospatial data for                                                                       | Image &   | 120 min       | 32            | `Chesapeake Roads Spatial Context <https://github.com/isaaccorley/chesapeakersc>`__                                 |
| training <https://lightning.ai/lightning-ai/studios/convert-spatial-data-to-lightning-streaming>`__ | mask      |               |               |                                                                                                                     |
+-----------------------------------------------------------------------------------------------------+-----------+---------------+---------------+---------------------------------------------------------------------------------------------------------------------+
| `Optimize TinyLlama 1T                                                                              | Text      | 240 min       | 32            | `SlimPajama <https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama>`__ |
| dataset <https://lightning.ai/lightning-ai/studios/prepare-the-tinyllama-1t-token-dataset>`__       |           |               |               | & `StarCoder <https://huggingface.co/datasets/bigcode/starcoderdata>`__                                             |
+-----------------------------------------------------------------------------------------------------+-----------+---------------+---------------+---------------------------------------------------------------------------------------------------------------------+
| `Optimize Parquet files for                                                                         | Parquet   | 12 min        | 16            | Synthetic                                                                                                           |
| training <https://lightning.ai/lightning-ai/studios/convert-parquets-to-lightning-streaming>`__     |           |               |               |                                                                                                                     |
+-----------------------------------------------------------------------------------------------------+-----------+---------------+---------------+---------------------------------------------------------------------------------------------------------------------+

--------------

Used by
=======

.. raw:: html

   <table width="100%">

.. raw:: html

   <tr>

.. raw:: html

   <th align="left" width="18%">

Project

.. raw:: html

   </th>

.. raw:: html

   <th align="left">

Description

.. raw:: html

   </th>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

PyHealth

.. raw:: html

   </td>

.. raw:: html

   <td>

Deep-learning toolkit for clinical prediction (MIMIC, eICU, OMOP, sleep,
CXR). set_task() writes processed samples with LitData; SampleDataset
subclasses StreamingDataset so training streams chunked EHR tensors
instead of holding the cohort in RAM.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

LBSTER

.. raw:: html

   </td>

.. raw:: html

   <td>

Protein and biological-sequence language models from Prescient Design
(Genentech). Pre-training and concept-bottleneck models (fitness,
embeddings, guided generation) stream large sequence corpora through
LitData.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

OpenSynth

.. raw:: html

   </td>

.. raw:: html

   <td>

Open toolkit for synthetic smart-meter and energy time series. Generated
and historical meter traces are optimized and streamed for model
training.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

biomed-multi-view

.. raw:: html

   </td>

.. raw:: html

   <td>

IBM BiomedSciAI multi-view biomedical models. Uses LitData to cache and
stream paired modalities during training.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

DEM

.. raw:: html

   </td>

.. raw:: html

   <td>

Phenotype and gene-mining pipeline (biodem). Packs large genomic and
trait tables into LitData chunks for repeated training passes.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

deeptan

.. raw:: html

   </td>

.. raw:: html

   <td>

Graph multi-task models for multi-omics trait-associated networks.
Converts guide graphs and expression tables into LitData chunks before
GNN training.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

datarax

.. raw:: html

   </td>

.. raw:: html

   <td>

Data tooling with an optional cloud-streaming extra backed by LitData to
read remote datasets without a full local copy.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   <tr>

.. raw:: html

   <td valign="top">

fasr

.. raw:: html

   </td>

.. raw:: html

   <td>

Speech ASR framework using LitData to stream audio and transcripts for
training.

.. raw:: html

   </td>

.. raw:: html

   </tr>

.. raw:: html

   </table>

--------------

Skills 
=======

Coding agents (Cursor, Claude Code, and others) can load the LitData
skill directly instead of guessing the API:

.. code:: bash

   npx skills add Lightning-AI/litData

In this repository, the skill lives at
```.claude/skills/litdata/`` <.claude/skills/litdata/>`__, alongside
contributor instructions (```CLAUDE.md`` <CLAUDE.md>`__), path-scoped
rules (```.claude/rules/`` <.claude/rules/>`__), the manual ``/release``
skill
(```.claude/skills/release/SKILL.md`` <.claude/skills/release/SKILL.md>`__),
and the read-only reviewer subagent
(```.claude/agents/reviewer.md`` <.claude/agents/reviewer.md>`__).

.. raw:: html

   <details>

.. raw:: html

   <summary>

Skill reference map (18 files)

.. raw:: html

   </summary>

+--------------------------------------------------------------------------------------------------+-----------------------------------+
| File                                                                                             | Scope                             |
+==================================================================================================+===================================+
| `SKILL.md <.claude/skills/litdata/SKILL.md>`__                                                   | Public API overview and common    |
|                                                                                                  | traps                             |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `using-litdata.md <.claude/skills/litdata/reference/using-litdata.md>`__                         | Optimize, stream, raw, and        |
|                                                                                                  | modality cookbook                 |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `ldv2.md <.claude/skills/litdata/reference/ldv2.md>`__                                           | LitData v2 default format,        |
|                                                                                                  | ``DatasetRepo``, sidecars, Range  |
|                                                                                                  | projection, encryption, FUSE      |
|                                                                                                  | guard                             |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `pipeline.md <.claude/skills/litdata/reference/pipeline.md>`__                                   | ``Pipeline``,                     |
|                                                                                                  | ``WeightScheduler``, O(L) elastic |
|                                                                                                  | lanes, RL                         |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `streaming.md <.claude/skills/litdata/reference/streaming.md>`__                                 | Read path, shuffle, resume,       |
|                                                                                                  | threaded / SHM / ``iceoryx2`` /   |
|                                                                                                  | pinned ring / H2D /               |
|                                                                                                  | ``FusedJPEGDecoder``              |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `processing.md <.claude/skills/litdata/reference/processing.md>`__                               | ``optimize`` and ``map``          |
|                                                                                                  | orchestration                     |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `data-movement.md <.claude/skills/litdata/reference/data-movement.md>`__                         | Download, upload, FUSE vs direct  |
|                                                                                                  | I/O                               |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `multi-node.md <.claude/skills/litdata/reference/multi-node.md>`__                               | Studio ``num_nodes`` jobs         |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `resolver.md <.claude/skills/litdata/reference/resolver.md>`__                                   | Paths, cloud URLs, Studio mounts  |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `storage-format.md <.claude/skills/litdata/reference/storage-format.md>`__                       | Chunks, ``index.json``, writer    |
|                                                                                                  | and reader                        |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `cache-and-chunk-lifecycle.md <.claude/skills/litdata/reference/cache-and-chunk-lifecycle.md>`__ | Prefetch and cache eviction       |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `env-vars.md <.claude/skills/litdata/reference/env-vars.md>`__                                   | ``LITDATA_*`` and                 |
|                                                                                                  | ``DATA_OPTIMIZER_*``              |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `keyed-lookup.md <.claude/skills/litdata/reference/keyed-lookup.md>`__                           | ``key_fn`` and ``dataset_update`` |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `debugging.md <.claude/skills/litdata/reference/debugging.md>`__                                 | ``enable_tracer`` and Litracer    |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `benchmarking.md <.claude/skills/litdata/reference/benchmarking.md>`__                           | Fair streaming benchmarks         |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `lightning-studio.md <.claude/skills/litdata/reference/lightning-studio.md>`__                   | Studio environment and            |
|                                                                                                  | credentials                       |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `testing.md <.claude/skills/litdata/reference/testing.md>`__                                     | Pytest and CI                     |
+--------------------------------------------------------------------------------------------------+-----------------------------------+
| `contributing.md <.claude/skills/litdata/reference/contributing.md>`__                           | PR and lint workflow              |
+--------------------------------------------------------------------------------------------------+-----------------------------------+

.. raw:: html

   </details>

Offline streaming simulator (not part of the Python package):
`simulator/ </home/runner/work/litData/litData/simulator/>`__
(``litsim``).

--------------

Community
=========

LitData is open source under the `Apache 2.0 License <LICENSE>`__.
Contributions are welcome — join us on
`Discord <https://discord.com/invite/XncpTy7DSt>`__.

Citation
--------

.. code:: bibtex

   @misc{litdata2023,
     author       = {Thomas Chaton and Lightning AI},
     title        = {LitData: Transform datasets at scale. Optimize datasets for fast AI model training.},
     year         = {2023},
     howpublished = {\url{https://github.com/Lightning-AI/litdata}}
   }

Papers using LitData
--------------------

+-----------------------------------------------------------+-----------------------+------------------------------+
| Paper                                                     | Venue                 | How LitData is used          |
+===========================================================+=======================+==============================+
| `Towards Interpretable Protein Structure Prediction with  | ICLR 2025 GEM         | ``optimize`` shards ESM-2    |
| Sparse Autoencoders <https://arxiv.org/abs/2503.08764>`__ |                       | embeddings;                  |
| (`code <https://github.com/johnyang101/reticular-sae>`__) |                       | ``StreamingDataset`` streams |
|                                                           |                       | from S3 for multi-GPU SAE    |
|                                                           |                       | training                     |
+-----------------------------------------------------------+-----------------------+------------------------------+
| `TinyLlama: An Open-Source Small Language                 | arXiv 2024            | 1.1B pretraining on          |
| Model <https://arxiv.org/abs/2401.02385>`__               |                       | SlimPajama + StarCoder via   |
| (`code <https://github.com/jzhang38/TinyLlama>`__)        |                       | ``CombinedStreamingDataset`` |
|                                                           |                       | and ``TokensLoader``         |
+-----------------------------------------------------------+-----------------------+------------------------------+

--------------

Governance
==========

Maintainers
-----------

- Thomas Chaton (`tchaton <https://github.com/tchaton>`__)
- Bhimraj Yadav (`bhimrazy <https://github.com/bhimrazy>`__)
- Deependu (`deependujha <https://github.com/deependujha>`__)
- Peyton Gardipee (`pwgardipee <https://github.com/pwgardipee>`__)
- David Edey (`dhedey <https://github.com/dhedey>`__)

Emeritus maintainers
--------------------

- Luca Antiga (`lantiga <https://github.com/lantiga>`__)
- Justus Perillieux
  (`justusperillieux <https://github.com/justusperillieux>`__)
- Jirka Borda (`Borda <https://github.com/Borda>`__)

.. raw:: html

   <details>

.. raw:: html

   <summary>

Alumni

.. raw:: html

   </summary>

- Adrian Wälchli (`awaelchli <https://github.com/awaelchli>`__)

.. raw:: html

   </details>
