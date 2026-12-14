.. container::

   .. raw:: html

      <h3>

   Fast data streaming, versioning, and preprocessing for PyTorch

   .. raw:: html

      </h3>

   .. raw:: html

      <p>

   .. raw:: html

      </p>

   .. raw:: html

      <p>

   Install · Quick start · DatasetRepo · Pipeline · Hugging Face ·
   Benchmarks · Guides · Community

   .. raw:: html

      </p>

--------------

LitData streams training data from cloud object storage (S3, GCS, R2,
Azure, Hugging Face Hub) or local disks directly into PyTorch without
downloading the full dataset first.

Use it to stream existing files as-is, pack raw data into fast chunked
datasets, version and filter datasets without rewriting them, run
elastic pretraining and RL pipelines, or transform data across multiple
machines. It works with any PyTorch training loop and requires no
framework wrapper.

Install
=======

.. code:: bash

   pip install litdata

.. raw:: html

   <!-- torch-support -->

LitData supports the two most recent PyTorch minor releases, currently
**2.14** and **2.13**; and requires **PyTorch 2.4 or newer**. CI
exercises all three. Those versions are declared in
```.github/torch-support.json`` <.github/torch-support.json>`__, which
drives the CI matrix.

For cloud storage extras, Parquet, Hugging Face Hub, or ``uvloop``,
install ``pip install 'litdata[extras]'``.

--------------

Quick start
===========

1. Stream existing files as-is
------------------------------

If your files already live on disk or in object storage and you want to
start training immediately, use ``StreamingRawDataset`` with zero
preprocessing:

.. code:: python

   import litdata as ld

   dataset = ld.StreamingRawDataset(
       input_dir="s3://my-bucket/images",  # or local dir, gs://, r2://, az://
       cache_dir="/tmp/raw_cache",
   )
   dataloader = ld.StreamingDataLoader(dataset, batch_size=64, num_workers=4)

   for batch in dataloader:
       ...

2. Optimize once, stream fast
-----------------------------

For repeated training runs, run ``optimize()`` once to pack samples into
chunked datasets on local disk or cloud storage, then stream them with
``StreamingDataset`` and ``StreamingDataLoader``:

.. code:: python

   import numpy as np
   import litdata as ld


   def prepare_sample(index):
       arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
       return {
           "index": index,
           "image": ld.Image(array=arr, quality=95, format="jpeg"),
           "label": index % 10,
       }


   ld.optimize(
       fn=prepare_sample,
       inputs=list(range(10_000)),
       output_dir="s3://my-bucket/my-dataset",  # or a local directory
       chunk_bytes="64MB",
   )

Then stream from anywhere in your training script:

.. code:: python

   import litdata as ld

   dataset = ld.StreamingDataset(
       input_dir="s3://my-bucket/my-dataset",
       shuffle=True,
       drop_last=True,
   )
   dataloader = ld.StreamingDataLoader(dataset, batch_size=64, num_workers=4)

   for batch in dataloader:
       images, labels = batch["image"], batch["label"]

``StreamingDataLoader`` automatically shards across distributed ranks,
prefetches chunks in the background, manages local cache eviction, and
supports exact mid-epoch resume via ``state_dict()`` /
``load_state_dict()``.

3. Version, curate, and filter datasets 
----------------------------------------

Any optimized dataset can be opened as a versioned ``DatasetRepo``.
Branch experiments without copying data, attach new columns as
zero-rewrite sidecars, run native Rust MVCC curation (``append``,
``update``, ``delete``, ``upsert``, ``compact``, and atomic multi-op
``branch.transaction()``), save filtered views with ZoneMap chunk
pruning, and stream only the columns your training job needs:

.. code:: python

   import numpy as np
   import litdata as ld

   repo = ld.DatasetRepo("s3://my-bucket/my-dataset")

   # Branch without copying data
   exp = repo.create_branch("exp-quality-filter")

   # Attach new columns without rewriting existing chunks
   def score_batch(batch):
       return {"quality_score": np.random.rand(len(batch["index"])).astype(np.float32)}

   exp.add_columns(score_batch, input_columns=["index"], max_workers=16)

   # Native Rust MVCC curation: sparse/dense column overlays + Roaring Deletion Vectors (zero base-chunk rewrite!)
   exp.update({"label": 0}, where=ld.col("quality_score") < 0.2)
   exp.delete(where=ld.col("index").isin(corrupt_ids) | ld.col("quality_score").is_null())
   exp.upsert(corrected_and_new_rows, on="index")  # atomic update + append in one commit

   # Or batch multiple curation ops into a single atomic MVCC snapshot commit
   with exp.transaction(message="clean and relabel batch") as tx:
       tx.update({"label": 0}, where=ld.col("quality_score") < 0.2)
       tx.delete(where=ld.col("index").isin(corrupt_ids))
       tx.upsert(corrected_and_new_rows, on="index")

   # Save a zero-copy filtered view (ZoneMaps skip non-matching chunks)
   exp.create_view("hq", where=ld.col("quality_score") >= 0.85)

   # Stream only the columns and rows you need (HTTP Range projection on cloud storage)
   dataset = ld.StreamingDataset(
       "s3://my-bucket/my-dataset",
       branch="exp-quality-filter",
       view="hq",
       columns=["image", "label"],
       shuffle=True,
   )
   for batch in ld.StreamingDataLoader(dataset, batch_size=64, num_workers=4):
       ...

   # Merge back to main, tag a release, compact shards, or roll back non-destructively
   repo.branch("main").merge("exp-quality-filter")
   repo.branch("main").compact(fold_sidecars=True)
   repo.create_tag("v1.0", ref="main")

You can also inspect and manage repositories from the terminal:

.. code:: bash

   litdata repo info s3://my-bucket/my-dataset
   litdata repo log s3://my-bucket/my-dataset --limit 10
   litdata repo diff s3://my-bucket/my-dataset main exp-quality-filter
   litdata repo compact s3://my-bucket/my-dataset --branch main --fold-sidecars

4. Mix datasets and run elastic pipelines 
------------------------------------------

``Pipeline`` is LitData’s composable, elastically deterministic
streaming engine for **LLM/VLM pretraining, post-training, and RL**.
Built on fixed logical lanes (``num_lanes``), per-lane output is
bit-for-bit invariant to ``world_size``, ``num_workers``, and execution
``runner`` (``"inline"``, ``"thread"``, ``"process"``). Checkpoints are
strictly ``O(num_lanes)`` (~KB), so you can pause on 8 GPUs and resume
on 32 GPUs mid-epoch with zero duplicates and zero skips.

**Pretraining — mix datasets, schedule weights, tokenize, pack
(``cu_seqlens``), and checkpoint elastically:**

.. code:: python

   import litdata as ld

   pipe = (
       ld.Pipeline.from_mixture(  # alias: ld.Pipeline.mix(...)
           {"web": web_ds, "code": code_ds, "math": math_ds},
           weights={"web": 0.7, "code": 0.2, "math": 0.1},
           weight_mode="tokens",  # mix by token budget or "samples"
           exhaustion_policy="reshuffle_on_repeat",
           num_lanes=64,
       )
       .filter(lambda x: len(x["text"]) > 200)
       .tokenize(tokenizer, field="text", output_field="input_ids", parallelism=4)
       .pack(seq_len=4096, strategy="best_fit", flat=True)  # emits FlashAttention cu_seqlens
       .shuffle(buffer_size=1024)
       .batch(batch_size=8)
       .with_runtime(runner="thread", num_workers=4)  # exact parity across "inline" | "thread" | "process"
   )

   # PyTorch lr_scheduler-style curriculum (saved automatically in pipe.state_dict())
   scheduler = ld.MultiStepWeightScheduler(
       pipe,
       milestones={
           10_000: {"web": 0.4, "code": 0.4, "math": 0.2},
           30_000: {"web": 0.2, "code": 0.4, "math": 0.4},
       },
       interpolation="cosine",
   )

   print(pipe.explain())  # topology, stages, parallelism, and estimated memory

   for batch in pipe:
       train_step(batch)
       scheduler.step()

   # Elastic O(num_lanes) checkpoint — merge across ranks and resume on any GPU/worker count
   ckpt = ld.Pipeline.merge_state_dicts(all_rank_ckpts)  # each rank calls pipe.state_dict()
   pipe.load_state_dict(ckpt)

- **Mixtures & ratio guarantees:** Scale to 50+ named datasets with
  ``WeightSchedule.cooldown(...)``, ``MultiStepWeightScheduler``,
  ``CosineAnnealingWeightScheduler``, ``LossAdaptiveWeightScheduler``,
  live ``pipe.set_weights(...)``, and ``.ensure_mixture(...)`` (online
  SWRR buffer restoring exact ratios after aggressive filtering or
  length-skewed packing).
- **Accelerated tokenization & packing:** ``.tokenize()``
  auto-accelerates ``fastokens``, ``tuetoken``, ``tiktoken``, and
  HuggingFace ``tokenizers``; ``.pack()`` supports ``"wrap"``,
  ``"first_fit"``, and ``"best_fit"`` bin packing with FlashAttention
  ``cu_seqlens``, ``position_ids``, and resumable segment buffers.

**Post-training & RL — GRPO/RLOO group rollouts, live replay buffers,
and reward-driven curricula:**

.. code:: python

   import litdata as ld
   from litdata.pipeline import DynamicMixtureController, ReplayBuffer

   controller = DynamicMixtureController({"easy": 0.8, "hard": 0.2})
   replay = ReplayBuffer(capacity=10_000, prioritized=True)

   rl_pipe = (
       ld.Pipeline.from_mixture({"easy": easy_ds, "hard": hard_ds}, controller=controller, num_lanes=64)
       .mix_replay(replay, replay_ratio=0.2)              # interleave live actor prompts before group expansion
       .group_repeat(group_size=8, id_field="prompt_id")  # deterministic GRPO / RLOO expansion for fresh & replay prompts
       .batch(batch_size=16)
       .with_runtime(runner="thread", num_workers=4)
   )

   # Push live trajectories and steer the curriculum mid-epoch without restarting workers
   replay.push(trajectory, priority=2.0)
   controller.update_from_rewards({"easy": 0.95, "hard": 0.15}, mode="inverse_reward")
   # Or steer directly: rl_pipe.set_weights({"easy": 0.3, "hard": 0.7})

If you only need weighted dataset mixing inside a standard
``StreamingDataLoader`` without online transforms or packing, use
``ld.CombinedStreamingDataset`` with any ``WeightScheduler``. See the
`streaming, mixtures, and pipelines
guide </home/runner/work/litData/litData/docs/guides/streaming-and-mixtures.md#pipeline-and-threads>`__
for the full operator table and multi-GPU recipes.

5. Transform datasets 
----------------------

Run ``map()`` to resize images, tokenize text, or compute embeddings in
parallel across CPU cores or multiple cloud machines:

.. code:: python

   import os
   import litdata as ld
   from PIL import Image


   def resize(idx, output_dir):
       img = Image.open(f"images/{idx}.jpg").resize((224, 224))
       img.save(os.path.join(output_dir, f"{idx}.jpg"))


   ld.map(fn=resize, inputs=list(range(10_000)), output_dir="s3://my-bucket/resized")

To scale ``map()`` or ``optimize()`` across multiple machines on
`Lightning
Studios <https://lightning.ai/?utm_source=litdata&utm_medium=referral&utm_campaign=litdata>`__,
pass ``num_nodes=`` and ``machine=ld.Machine.DATA_PREP``. See the
`multi-node processing
guide </home/runner/work/litData/litData/docs/guides/processing-and-debugging.md#distributed-optimization>`__.

--------------

Hugging Face Datasets 
======================

Stream any Hugging Face Hub Parquet dataset directly with ``hf://``, or
run ``optimize_hf()`` once to convert it into LitData chunks for faster
repeated epochs:

.. code:: bash

   pip install 'litdata[extras]' huggingface_hub

.. code:: python

   import litdata as ld

   # Stream directly from Hugging Face Hub
   dataset = ld.StreamingDataset("hf://datasets/HuggingFaceH4/ultrachat_200k/data/train_sft-*.parquet")
   loader = ld.StreamingDataLoader(dataset, batch_size=4, num_workers=4, multiprocessing_context="spawn")

   # Or optimize once into local/cloud chunks
   ld.optimize_hf("stanfordnlp/imdb", output_dir="imdb-opt", split="train")
   dataset = ld.StreamingDataset("imdb-opt", shuffle=True, drop_last=True)

Set ``HF_TOKEN`` for gated datasets. See
```benchmarks/RESULTS.md`` </home/runner/work/litData/litData/benchmarks/RESULTS.md>`__
for Hub streaming numbers.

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

--------------

Modalities 
===========

LitData supports text, token arrays (``TokensLoader``), images
(``Image``, ``Jpeg``, ``JpegArray``, ``Pil``, ``Tiff``), audio, video,
NumPy arrays, PyTorch tensors, PyG graphs, PDFs, 3D meshes, NIfTI
volumes, Parquet files, MosaicML MDS, and windowed temporal arrays.

See
```examples/modality`` </home/runner/work/litData/litData/examples/modality>`__
for runnable scripts and the `formats and modalities
guide </home/runner/work/litData/litData/docs/guides/formats-and-modalities.md>`__
for the full type reference.

--------------

Benchmarks
==========

Benchmarks were run on real ext4 NVMe and live Cloudflare R2 (1.28M
ImageNet-1K JPEGs, 137 GiB) on NVIDIA H200 machines using Python 3.13
and free-threaded Python 3.14t with default settings.

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/svg/01_llm_dataloaders.svg
   :alt: LLM Token Pretraining DataLoaders

   LLM Token Pretraining DataLoaders

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/svg/04_r2_imagenet1m_raw_streaming.svg
   :alt: ImageNet-1K Cloud Streaming on Live Cloudflare R2

   ImageNet-1K Cloud Streaming on Live Cloudflare R2

.. figure::
   /home/runner/work/litData/litData/docs/source/_static/images/benchmarks/svg/08_h200_gpu_tensor_h2d.svg
   :alt: NVIDIA H200 GPU Tensor Loading Host-to-Device Throughput

   NVIDIA H200 GPU Tensor Loading Host-to-Device Throughput

See
```benchmarks/RESULTS.md`` </home/runner/work/litData/litData/benchmarks/RESULTS.md>`__
for all 12 charts, full tables (VLM JPEGs, elastic checkpoint resume,
decoded 224×224 vision, NVMe scans, R2 random access, 1×–8× H200
scaling, and Hugging Face Hub), raw JSON outputs, and reproduction
commands.

--------------

Guides 
=======

+------------------------------------------------------------------------------------------+-----------------------------------+
| Guide                                                                                    | Covers                            |
+==========================================================================================+===================================+
| `Streaming, mixtures, and                                                                | ``StreamingDataset`` /            |
| pipelines </home/runner/work/litData/litData/docs/guides/streaming-and-mixtures.md>`__   | ``StreamingDataLoader`` options,  |
|                                                                                          | multi-GPU, pause/resume,          |
|                                                                                          | ``WeightScheduler``,              |
|                                                                                          | ``Pipeline``, LLM token packing,  |
|                                                                                          | pinned ring / CUDA prefetch,      |
|                                                                                          | ``DatasetRepo`` CLI, and          |
|                                                                                          | ``torchdata`` comparison          |
+------------------------------------------------------------------------------------------+-----------------------------------+
| `Formats and                                                                             | Typed media wrappers,             |
| modalities </home/runner/work/litData/litData/docs/guides/formats-and-modalities.md>`__  | ``StreamingRawDataset``, Parquet, |
|                                                                                          | MDS, PyG graphs, JPEG encoding,   |
|                                                                                          | custom serializers, compression,  |
|                                                                                          | temporal arrays                   |
+------------------------------------------------------------------------------------------+-----------------------------------+
| `Cloud storage and                                                                       | S3, GCS, Azure, R2 credentials,   |
| caching </home/runner/work/litData/litData/docs/guides/cloud-and-caching.md>`__          | path resolution, cache limits,    |
|                                                                                          | async prefetch env vars,          |
|                                                                                          | networked drives, Linux NFS       |
|                                                                                          | ``O_DIRECT``                      |
+------------------------------------------------------------------------------------------+-----------------------------------+
| `Processing, security, and                                                               | ``map()``, ``optimize()``         |
| debugging </home/runner/work/litData/litData/docs/guides/processing-and-debugging.md>`__ | options, multi-node jobs, updates |
|                                                                                          | and filtering, encryption,        |
|                                                                                          | Chrome/Perfetto profiling,        |
|                                                                                          | Litracer                          |
+------------------------------------------------------------------------------------------+-----------------------------------+

--------------

Start from a template
=====================

Runnable end-to-end templates on Lightning Studios:

+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| Studio                                                                                              | Task            | Data            | Scale           |
+=====================================================================================================+=================+=================+=================+
| `Download                                                                                           | Transform       | Image & text    | 32 machines ·   |
| LAION-400M <https://lightning.ai/lightning-ai/studios/use-or-explore-laion-400million-dataset>`__   |                 |                 | 120 min         |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| `Tokenize 2M Swedish Wikipedia                                                                      | Transform       | Text            | 4 machines · 7  |
| articles <https://lightning.ai/lightning-ai/studios/tokenize-2m-swedish-wikipedia-articles>`__      |                 |                 | min             |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| `Embed English Wikipedia under                                                                      | Transform       | Text            | 3 machines · 15 |
| $5 <https://lightning.ai/lightning-ai/studios/embed-english-wikipedia-under-5-dollars>`__           |                 |                 | min             |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| `Benchmark cloud data-loading                                                                       | Stream          | ImageNet-1M     | 1 machine · 10  |
| libraries <https://lightning.ai/lightning-ai/studios/benchmark-cloud-data-loading-libraries>`__     |                 |                 | min             |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| `Optimize geospatial data for                                                                       | Optimize        | Image & mask    | 32 machines ·   |
| training <https://lightning.ai/lightning-ai/studios/convert-spatial-data-to-lightning-streaming>`__ |                 |                 | 120 min         |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| `Optimize TinyLlama 1T                                                                              | Optimize        | SlimPajama &    | 32 machines ·   |
| dataset <https://lightning.ai/lightning-ai/studios/prepare-the-tinyllama-1t-token-dataset>`__       |                 | StarCoder       | 240 min         |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+
| `Optimize Parquet files for                                                                         | Optimize        | Parquet         | 16 machines ·   |
| training <https://lightning.ai/lightning-ai/studios/convert-parquets-to-lightning-streaming>`__     |                 |                 | 12 min          |
+-----------------------------------------------------------------------------------------------------+-----------------+-----------------+-----------------+

--------------

Used by
=======

- `PyHealth <https://github.com/sunlabuiuc/PyHealth>`__: clinical
  prediction toolkit streaming chunked EHR datasets
- `LBSTER <https://github.com/prescient-design/lobster>`__: biological
  sequence language models from Prescient Design (Genentech)
- `OpenSynth <https://github.com/OpenSynth-energy/OpenSynth>`__:
  synthetic smart-meter and energy time-series toolkit
- `biomed-multi-view <https://github.com/BiomedSciAI/biomed-multi-view>`__:
  IBM BiomedSciAI multi-view biomedical models
- `DEM <https://github.com/cma2015/DEM>`__: genomic phenotype and
  gene-mining pipelines
- `deeptan <https://pypi.org/project/deeptan/>`__: multi-omics graph
  neural networks
- `datarax <https://github.com/avitai/datarax>`__: data tooling with
  optional cloud streaming backed by LitData
- `fasr <https://pypi.org/project/fasr/>`__: speech ASR training with
  streamed audio and transcripts

--------------

Coding agent skill 
===================

To give coding agents (Cursor, Claude Code, etc.) the current LitData
API and conventions:

.. code:: bash

   npx skills add Lightning-AI/litData

Skill files live in
```.claude/skills/litdata/`` <.claude/skills/litdata/>`__. The offline
streaming simulator (``litsim``) lives in
```simulator/`` </home/runner/work/litData/litData/simulator/>`__.

--------------

Community
=========

LitData is open source under the `Apache 2.0 License <LICENSE>`__.
Contributions are welcome; join us on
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

- `Towards Interpretable Protein Structure Prediction with Sparse
  Autoencoders <https://arxiv.org/abs/2503.08764>`__
  (`code <https://github.com/johnyang101/reticular-sae>`__), ICLR 2025
  GEM
- `TinyLlama: An Open-Source Small Language
  Model <https://arxiv.org/abs/2401.02385>`__
  (`code <https://github.com/jzhang38/TinyLlama>`__), arXiv 2024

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
