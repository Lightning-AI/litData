# Streaming, mixtures, and pipelines

[← Back to README](../../README.md)

## LitData vs torchdata <a id="litdata-vs-torchdata"></a>

LitData and [torchdata](https://github.com/meta-pytorch/data) operate at different layers. LitData combines an on-disk chunked format, cloud prefetch and caching, dataset versioning, elastic mixtures, and a raw file reader; torchdata provides format-agnostic dataloading primitives.

| | LitData | torchdata |
| --- | --- | --- |
| Storage format | Chunked columnar format via `optimize()`, plus Parquet, MDS, HF Hub, and [raw files](formats-and-modalities.md#stream-raw) | Bring your own |
| Remote storage | Chunk-level streaming from S3, GCS, Azure, R2, and HF Hub with prefetch, cache eviction, and retries | Per-file reads (`FileLister` / `FileReader`), no chunk cache |
| Execution &amp; IPC | `StreamingDataLoader` with process or thread workers (`backend="auto"`), shared-memory coalescing, and optional `iceoryx2` | PyTorch DataLoader workers / `torchdata.nodes` |
| Mixtures &amp; curricula | `CombinedStreamingDataset`, `WeightScheduler`, live `set_weights()`, and `Pipeline` | Compose manually with `torchdata.nodes` |
| Mid-epoch resume | Elastic `state_dict()` / `load_state_dict()` across rank and worker resizes | Per-worker `StatefulDataLoader.state_dict()` |
| Preprocessing | Distributed `map()` / `optimize()`, `DatasetRepo` versioning, keyed updates | `ParallelMapper` (runs live each epoch) |

Because `StreamingDataset` is a PyTorch `IterableDataset`, you can also wrap it with `torchdata.nodes.IterableWrapper`.


## Execution, throughput, and elastic resume

<details>
  <summary>LitData v2 columnar storage, DatasetRepo versioning, and CLI <a id="dataset-repo-reference"></a></summary>
  &nbsp;

- **Default columnar storage (`format="v2"`):** `optimize()` and `optimize_hf()` write columnar `.ld2` chunks with BLAKE3-256 content-addressed manifests (`LDSM`/`LDPG`), native AI/sub-byte dtypes (`bf16`, `fp8_e4m3fn`, `fp8_e5m2`, `fp4_e2m1`, `int4`, `uint4`, `complex64`/`complex128`), `CODEC_ADAPTIVE` + SWAR SIMD `BITPACK`/`LZ4`/`ZSTD` compression, per-stripe CRC32C 1-RTT remote sparse `take()`, AnyBlob split parallel range GETs (>16 MiB) with bounded concurrency and TTFB-only hedging, progressive slow-start `iter_batches()` remote prefetch, zero-copy `to_arrow()` string/bytes export, and automatic boto3 `storage_options` normalization for Cloudflare R2 / MinIO / S3. Pass `format="v1"` for legacy `.bin` chunks; `StreamingDataset` auto-detects both transparently.
- **Git-like versioning &amp; CRUD (`ld.DatasetRepo`, `ld.open_or_create_dataset`, &amp; `ld.col`):** Initialize repos idempotently (including empty 0-row step-0 repos via `open_or_create_dataset` / `DatasetRepo.create(uri)`), create branches (`create_branch(..., exist_ok=True)`), attach computed columns as zero-rewrite `.col.ld2` sidecars (`add_columns`), run native Rust MVCC data curation (`append`, `update` via adaptive sparse/dense column overlays including `ColumnExpr` expressions inside `on=` patches, `delete` via O(deleted) RoaringBitmap Deletion Vectors, `upsert(..., allow_new_columns=True)`, parallel `compact`, and full atomic multi-op `branch.transaction()` supporting schema widening, callables, and `strategy="rewrite"`), materialize auto-refreshing Roaring selection views (`LDSV`) with ZoneMap chunk pruning and column projection (`create_view(..., where=ld.col(...))`, `branch.view(..., columns=...)`, `DatasetView.select(...)`), evolve schemas instantly (`rename_columns`, `drop_columns`, `cast_columns`), 3-way DAG `merge()`, immutable or movable release tags (`create_tag(..., exist_ok=True, force=True)`), non-destructive `rollback()`, `diff()`, `log()`, `verify(deep=True)`, and two-phase lease-safe `gc()`.
- **Authenticated encryption:** Native hardware-accelerated `AES-256-GCM` + domain-separated `HKDF-SHA256` with `require_encryption=True` and key rings (`dek_map={key_id: dek_bytes}`).
- **Bundled Rust engine (`litdata._litdata_rs`):** Compiled directly into `litdata` prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (Apple Silicon &amp; Intel), and Windows (`x64`) across CPython `3.10–3.14` and free-threaded `3.14t` (`LITDATA_USE_RUST=auto|1|0`).
- **Terminal CLI (`litdata repo`):** `info`, `log`, `diff`, `branches`, `tags`, `branch`, `tag`, `rollback`, `compact`, `verify`, `gc`, `inspect` (lazy imports — never loads `torch`/CUDA). See [Option 3 (`DatasetRepo`)](../../README.md#dataset-repo) and [`rust/litdata-rs/README.md`](../../rust/litdata-rs/README.md).

</details>

<details>
  <summary>Threaded backend, elastic logical lanes, and Pipeline <a id="pipeline-and-threads"></a></summary>
  &nbsp;

- **Auto-optimized `StreamingDataLoader` (`backend="auto"` default):** Automatically uses native threaded workers on free-threaded Python 3.13t/3.14t (`sys._is_gil_enabled() is False`) for sub-50 ms TTFB, shared chunk mmaps, zero pickling overhead, and fork-free `ParquetLoader`, and SHM-coalesced process workers on GIL Python (override explicitly with `backend="thread"` or `backend="process"`).
- **Zero-copy process IPC:** Process workers automatically coalesce large multi-leaf batches into a single `/dev/shm` segment (`shm_coalesce="auto"` by default, threshold 64 KiB). For multi-GiB/s IPC on GIL Python 3.13, install `iceoryx2` + `msgpack` and pass `ipc_backend="iceoryx2"` (optionally `iceoryx2_zero_copy=True`).
- **O(L) elastic logical lanes, named mixtures &amp; 50+ source scaling:** `CombinedStreamingDataset({"web": ds_web, "code": ds_code}, weights={"web": 0.7, "code": 0.3}, num_lanes=64, rng_mode="counter")` auto-detects distributed rank/world size, supports arbitrary rank/worker resizing with ~KB checkpoints, scales cleanly to 50+ sources (parallel startup, shared `max_cache_size`, opening each source iterator on its first draw in a fresh epoch), and supports live `set_weights()` across both thread and process workers (lock-free POSIX SHM).
- **Fault-tolerant `WeightScheduler` (PyTorch `lr_scheduler`-style):** Drive multi-phase curricula, linear/cosine anneals, mid-training cooldowns, or online loss-adaptive mixing with `MultiStepWeightScheduler`, `LinearWeightScheduler`, `CosineAnnealingWeightScheduler`, `CooldownWeightScheduler`, `LambdaWeightScheduler`, `SequentialWeightScheduler`, or `LossAdaptiveWeightScheduler`. Scheduler state is automatically embedded in and restored from `StreamingDataLoader`, `CombinedStreamingDataset`, and `Pipeline` checkpoints (including across elastic resizes).
- **Composable `litdata.Pipeline`:** Chain `.tokenize()` (auto-accelerating `fastokens`, `tuetoken`, `tiktoken`, HuggingFace `tokenizers`), `.pack(seq_len=4096, flat=True)` (with FlashAttention `cu_seqlens`), `.ensure_mixture()`, `.batch()`, `.group_repeat()` (GRPO/RLOO), and `.mix_replay(ReplayBuffer(...))` with exact cross-topology O(L) checkpoint/resume (`Pipeline.merge_state_dicts`).

```python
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
    Pipeline.from_mixture(
        {"web": ds_web, "code": ds_code, "math": ds_math},
        weights={"web": 0.7, "code": 0.2, "math": 0.1},
        weight_mode="tokens",
        exhaustion_policy="reshuffle_on_repeat",
        num_lanes=64,
    )
    .filter(lambda x: len(x["text"]) > 200)
    .tokenize(tokenizer, field="text", output_field="input_ids", parallelism=4)
    .pack(seq_len=4096, strategy="best_fit", flat=True)  # FlashAttention cu_seqlens
    .ensure_mixture({"web": 0.7, "code": 0.2, "math": 0.1})  # SWRR post-filter/pack ratio correction
    .shuffle(buffer_size=1024)
    .batch(batch_size=8)
    .with_runtime(runner="thread", num_workers=4)  # parity across "inline" | "thread" | "process"
)
print(pipe.explain())
ckpt = Pipeline.merge_state_dicts(all_rank_ckpts)  # resume losslessly on any rank/worker count
pipe.load_state_dict(ckpt)

# 4. Post-training & RL pipeline: GRPO/RLOO group rollouts, live replay, reward-driven curriculum
from litdata.pipeline import DynamicMixtureController, ReplayBuffer

controller = DynamicMixtureController({"easy": 0.8, "hard": 0.2})
replay = ReplayBuffer(capacity=10_000, prioritized=True, key_field="prompt_id")
rl_pipe = (
    Pipeline.from_mixture(
        {"easy": easy_ds, "hard": hard_ds},
        controller=controller,
        num_lanes=64,
        align_lanes=True,  # round num_lanes up to a multiple of world_size in DDP
    )
    .group_repeat(group_size=8, id_field="prompt_id")
    .mix_replay(replay, replay_ratio=0.2)
    .batch_groups(num_groups=2)  # never splits a prompt group across batch boundaries
    .with_runtime(runner="thread", num_workers=4)
)
replay.push(trajectory, priority=2.0)
replay.update_priorities(lambda item, p: p * 0.9)  # O(log N) prioritized SumTree
controller.sync_distributed({"easy": (0.95, 64), "hard": (0.15, 64)}, mode="inverse_reward")
```

**`Pipeline` operators at a glance:**

| Stage / method | Purpose |
| --- | --- |
| `Pipeline.from_path` / `from_dataset` / `from_mixture` (`mix`) | Single-source or 50+ source named lane pipelines (`weight_mode="samples" \| "tokens"`, `schedule=`, `controller=`, `exhaustion_policy=`, `align_lanes=True`, `dataset_kwargs=`) |
| `.map(fn, parallelism=..., ordered=True)` / `.filter(predicate)` | Parallel stateless transforms with ordered reordering and lineage-preserving filtering |
| `.tokenize(tokenizer, field="text", parallelism=...)` | Auto-accelerates `fastokens`, `tuetoken`, `tiktoken`, HuggingFace `tokenizers`, or any callable |
| `.pack(seq_len, strategy="wrap" \| "first_fit" \| "best_fit", flat=True)` | Online bin packing emitting FlashAttention `cu_seqlens`, `position_ids`, and `attention_mask` with resumable buffers |
| `.ensure_mixture(target_weights, max_buffer_size=4096)` | Online SWRR buffer that restores exact target mixture ratios after filtering or length-skewed packing |
| `.shuffle(buffer_size=1024)` / `.batch(batch_size)` | Deterministic lane-aware reservoir shuffle and PyTree/ragged-key collation |
| `.group_repeat(group_size)` / `.mix_replay(ReplayBuffer)` / `.batch_groups(num_groups)` | Deterministic GRPO/RLOO rollout expansion, thread-safe O(log N) prioritized SumTree / uniform live replay mixing, and group-aligned batching |
| `.dynamic_mixture(controller)` / `.set_weights(...)` / `WeightScheduler` | Live mid-epoch curriculum steering (`sync_distributed` sample-weighted reductions) and auto-checkpointed weight schedules without restarting workers |
| `.with_runtime(runner=..., num_workers=...)` / `.explain()` | Switch `"inline"` / `"thread"` / `"process"` without changing per-lane output; inspect plan, DDP lane skew warnings &amp; memory |
| `.state_dict()` / `.load_state_dict()` / `Pipeline.merge_state_dicts()` | Strictly `O(num_lanes)` (~KB) JSON- and `torch.load(..., weights_only=True)`-safe checkpoints (including priority-preserving `ReplayBuffer` merge) with exact parity across GPU/worker resizes |

</details>

<details>
  <summary>Pinned host ring buffer, async CUDA H2D prefetch, and FusedJPEGDecoder <a id="pinned-ring-and-fused-jpeg"></a></summary>

&nbsp;

For GPU-bound LLM, vision, and VLM training loops, `StreamingDataLoader` and `FusedJPEGDecoder` eliminate per-batch allocator churn, overlap CPU→GPU transfers on a dedicated CUDA stream, and fuse JPEG decode + crop + resize in GIL-free C++17:

- **`pinned_ring_size` (`PinnedBatchRing`):** allocates a fixed ring of page-locked (pinned) host batch buffers lazily on the first batch (reused across epochs with `persistent_workers=True`, `backend="process"`, or `num_workers=0`). For local uncompressed `StreamingDataset` chunks under `backend="thread"` (with no custom `collate_fn` / `transform`), `TokensLoader` and `PyTreeLoader` decode samples **directly into pinned ring slots** (batched `load_batch_into` / `load_item_into`) with zero intermediate `torch.stack` allocation; remote datasets, `backend="process"` (including `iceoryx2`), and `num_workers=0` still use the pinned ring via slot copies (`copy_items_into_slot` / `copy_batch_into_slot`). Slots recycle safely via CUDA events (GPU) or alias checks (CPU, swapping in a freshly allocated buffer instead of overwriting retained tensors; Python 3.10–3.14t compatible, failing closed on PyTorch < 2.5 without `_storage_Use_Count`).
- **`prefetch_device="cuda"` (`AsyncCUDAPrefetcher`):** overlaps non-blocking `H2D` copies (`device_prefetch_depth=2`) onto a dedicated CUDA transfer stream while the GPU runs forward/backward on the current step, calling `record_stream()` on every transferred tensor and preserving sample-exact `state_dict()` checkpoint parity.
- **`FusedJPEGDecoder`:** drop-in `Serializer` and standalone decoder that fuses JPEG header parse → crop ROI (`mode="rrc" | "center" | "full" | "explicit"`) → power-of-two `libjpeg-turbo` SIMD IDCT (`{1,2,4,8}/8`) → 2-row fixed-point Q8 bilinear resize into a preallocated `uint8` buffer with the GIL released. Resolves system/wheel `libjpeg` at runtime via `dlopen`/`dlsym` across ABI v62/v70/v80 (zero `<jpeglib.h>` build dependency) and falls back automatically to Pillow (`ImageOps.exif_transpose` + RGB) when unavailable or on rotated EXIF JPEGs. On v2 datasets, `FusedJPEGDecoder.decode_batch_ptrs_into` decodes directly from zero-copy Rust mmap pointers across a C++17 thread pool (`LITDATA_FUSED_JPEG_THREADS`), reaching **33.4k img/s** on Py3.13 GIL and **36.9k img/s** on Py3.14t. Match the serializer key to how the dataset was written: `"jpeg"` matches `Jpeg(...)` / `PIL.JpegImageFile`, `"jpg"` (or `"image"`) matches `ld.Image(..., format="jpeg")` / `.jpg` files, and `"bytes"` matches raw JPEG byte leaves (e.g. `serializers={"jpeg": dec, "jpg": dec}`).

```python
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
```

</details>

<details>
  <summary>Multi-GPU and multi-node streaming <a id="multi-gpu"></a></summary>

&nbsp;

Data optimized and loaded with Lightning automatically streams efficiently in distributed training across GPUs or multi-node.

The `StreamingDataset` and `StreamingDataLoader` automatically make sure each rank receives the same quantity of varied batches of data, so it works out of the box with your favorite frameworks ([PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/), [Lightning Fabric](https://lightning.ai/docs/fabric/stable/), or [PyTorch](https://pytorch.org/docs/stable/index.html)) to do distributed training.

Here you can see an illustration showing how the Streaming Dataset works with multi node / multi gpu under the hood.

```python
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
```

![An illustration showing how the Streaming Dataset works with multi node.](https://pl-flash-data.s3.amazonaws.com/streaming_dataset.gif)

</details>

<details>
  <summary>GPU-local CPU and NUMA memory affinity <a id="gpu-local-cpu-and-numa-memory-affinity"></a></summary>
&nbsp;

On Linux, opt in to placing each training rank and its DataLoader workers on the CPUs and RAM local to its GPU:

```python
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
```

Launch this example with `torchrun --nproc_per_node=8 train.py`, adjusting the GPU count. `get_gpu_affinity` uses PyTorch's **logical CUDA device** and its PCI NUMA topology, so CUDA visibility and device reordering are respected. It initializes CUDA in the rank process. The returned `NumaAffinity` object contains only the node, CPU IDs and memory-binding option; it can be pickled and applied in workers without querying CUDA. It also works with `torch.utils.data.DataLoader`.

- Bind the rank before creating its reader threads, model and loader. Also pass the plan as `worker_init_fn`, particularly with spawned workers. To run an existing worker initializer, call `affinity(worker_id)` first in a top-level picklable callable, then run the existing initializer.
- CPU selection intersects the GPU-local CPUs with the calling thread's current affinity mask. An empty intersection or unknown topology raises an error; it does not select a remote node. Multiple GPUs can share one NUMA node; these helpers do not reserve or divide CPUs between GPUs.
- `bind_memory=True` uses `libnuma.so.1` (the `libnuma1` system package) to request and verify `MPOL_BIND`. CPU-only placement, `bind_memory=False`, does not require libnuma. Kernel or container restrictions on memory binding produce an error.
- Binding affects the **calling thread and future child threads/processes**. Existing sibling threads retain their policies, and pages already allocated are not migrated. Call the helper early; `pin_memory=True` alone does not select a NUMA node. A strict binding limits allocations to that node's available memory.
- This is optional and does not change existing loaders. Locality does not guarantee a throughput gain; compare the same workload with and without memory binding.

If the GPU topology is known already, use `get_numa_affinity(numa_node, bind_memory=True)` to build a plan without initializing CUDA. This also supports older PyTorch builds that do not expose PCI identifiers in CUDA device properties. GPU discovery requires those properties (available in PyTorch 2.8). Create plans before narrowing a parent process's CPU mask; a child resolving a different GPU after inheriting that narrowed mask will raise rather than silently expand it. Apply a previously resolved plan to that child instead.

See the [Linux NUMA policy documentation](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html) for policy inheritance and allocation semantics.

</details>

<details>
  <summary>Shuffle, seed, and drop_last <a id="shuffle"></a></summary>
&nbsp;

Shuffling is **deterministic** and designed for distributed training:

1. Chunks are assigned (and possibly split) across ranks/workers.
2. Items inside each chunk are permuted.

The permutation depends on `seed`, the epoch, and chunk metadata — the same settings always yield the same order (required for resumable `state_dict`).

**Object storage (`s3://`, `gs://`, …)** globally permutes chunks (`FullShuffle`). Random chunk order is cheap once files are already copied into the local cache. Items *inside* a chunk are shuffled as aligned ``batch_decode`` windows. Pass ``item_shuffle_window=256`` (default / ``"auto"``) so blocks are shuffled, then the items inside each block — training still reuses the decode cache. ``item_shuffle_window=0`` (or ``"full"``) restores a full in-chunk permutation. ``LITDATA_ITEM_SHUFFLE_WINDOW`` applies only when the argument is omitted.

**POSIX-fast** (automatic for any local path) mmaps chunks in place. **Vast / NFS / Lustre / GPFS** (and `LITDATA_POSIX_FAST=1`) use `WindowShuffle`: each worker gets **whole chunks** in a sequential stripe, then shuffles chunk order inside a sliding window (default **16**, `LITDATA_POSIX_SHUFFLE_WINDOW`). In-chunk items still use ``item_shuffle_window``. Local disks (ext4/xfs) keep global `FullShuffle`. Object URLs stay on `FullShuffle`. `LITDATA_POSIX_FAST=0` disables in-place mmap.

```python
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
```

**Notes**

- Val/test: usually `shuffle=False`, `drop_last=False`.
- If `drop_last=False` under multi-GPU, LitData warns — collectives can hang when ranks see different lengths.
- Resume with `loader.state_dict()` / `load_state_dict()`. To deliberately ignore checkpointed shuffle settings, set `force_override_state_dict=True` on the dataset.

</details>

<details>
  <summary>Pause and resume data streaming <a id="pause-resume"></a></summary>
&nbsp;

Stream data during long training, if interrupted, pick up right where you left off without any issues.

LitData provides a stateful `Streaming DataLoader` e.g. you can `pause` and `resume` your training whenever you want.

Info: The `Streaming DataLoader` was used by [Lit-GPT](https://raw.githubusercontent.com/Lightning-AI/litgpt/main/tutorials/pretrain_tinyllama.md) to pretrain LLMs. Restarting from an older checkpoint was critical to get to pretrain the full model due to several failures (network, CUDA Errors, etc..).

```python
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
```

Same `seed` and `shuffle` are required. For **`StreamingDataset`**, **`num_workers` and `world_size` may change**: LitData drops a global `sample_in_epoch` prefix and restripes the rest (never duplicates remaining IDs). For a matching loss curve keep **global batch size** (`world_size * batch_size`) constant and DDP ranks in lockstep. `num_canonical_nodes` (default: first-run `world_size`) is frozen in the checkpoint. POSIX `WindowShuffle` resumes whole remaining chunks.

For **`CombinedStreamingDataset(..., num_lanes=64, rng_mode="counter")`** and **`Pipeline`**, arbitrary rank/worker resizes are also supported with **O(L) lane checkpoints** (`merge_elastic_state_dicts` / `Pipeline.merge_state_dicts`, 0 duplicates and 0 skips — see [Threaded backend, elastic lanes &amp; Pipeline](#pipeline-and-threads)). Legacy `CombinedStreamingDataset` (without `num_lanes`) and `ParallelStreamingDataset` require the same `world_size`, `num_workers`, and `batch_size`.

```python
dataset = StreamingDataset("s3://my-bucket/my-data", shuffle=True, num_canonical_nodes=8)
```

</details>

<details>
  <summary>FAQ: chunk size &amp; shuffle before optimize <a id="faq-chunk-shuffle"></a></summary>
&nbsp;

### What `chunk_bytes` should I use?

Default is **64MB** — a good starting point for typical small/medium samples.

When each datapoint is large (e.g. a few MB), prefer a **larger chunk** (practical range often **256–512MB**) so each chunk holds more samples and **intra-chunk batch randomization** has a bigger pool. Tradeoff: larger chunks take **longer to download** before they can be used.

This is expert guidance (recommended-range mindset), not a published chunk-size sweep.

### Is StreamingDataset shuffle enough if my source data is ordered?

**Not always.** LitData handles **distributed sampling** and **bucket sampling within chunks** automatically (`shuffle=True` randomizes chunk order and item order inside each chunk). That is **not** a substitute for a fully shuffled file-level DataLoader when the source has strong structure (same subject/set contiguous, class blocks, etc.).

If ordered data would make chunked sampling problematic and you cannot embed the grouping as the sample unit:

- Shuffle the list of samples **before** `optimize` so chunks mix well, **or**
- Use [`StreamingRawDataset`](formats-and-modalities.md#stream-raw) (per-file random access via a standard PyTorch `DataLoader` with `shuffle=True`) instead of optimize → `StreamingDataset`.

### FUSE vs LitData (Lightning Studios)

`/teamspace/s3_connections` (and related mounts) are **FUSE** — fine for browsing, not for training I/O. Under load they are very slow and can crash. Pass the same path into LitData (`StreamingRawDataset` / `StreamingDataset` / `optimize`): LitData resolves it and talks **directly** to the bucket ([Resolve any path](cloud-and-caching.md#resolve-paths)).

Rough ImageNet order-of-magnitude on a Studio (not hard guarantees; right tuning for raw): FUSE hand-read ~**600** images/s · [`StreamingRawDataset`](formats-and-modalities.md#stream-raw) ~**6–7k** · optimized [`StreamingDataset`](../../README.md#quick-start) (64MB chunks) ~**11k**.

</details>

<details>
  <summary>StreamingDataset and StreamingDataLoader arguments <a id="streaming-kwargs"></a></summary>
&nbsp;

**`StreamingDataset`**

| Argument | Default | Description |
|----------|---------|-------------|
| `input_dir` | required | Local path, cloud URI, `Dir`, or parquet path (basename wildcards OK) |
| `cache_dir` | `LITDATA_CACHE_DIR` or `~/.lightning/chunks` | Where chunks are cached |
| `item_loader` | from index | `TokensLoader`, `ParquetLoader`, … |
| `shuffle` | `False` | Deterministic shuffle (see [Shuffle](#shuffle)) |
| `drop_last` | `True` if distributed else `False` | Equal length across ranks |
| `seed` | `42` | Shuffle / subsample RNG |
| `serializers` | built-ins | Custom serialize/deserialize map |
| `max_cache_size` | `None` | Evict consumed chunks beyond this size. Default: 75% of free disk, leaving ≥50GB when possible. Pin with `"100G"` / `"50GB"`, a fraction (`0.90`), or `MAX_CACHE_SIZE`. |
| `max_pre_download` | `2` | Chunks each worker may prefetch (raise for throughput; watch disk / RAM) |
| `subsample` | `1.0` | Fraction of data (`0.01`) or upsample (`2.5`) |
| `encryption` | `None` | `FernetEncryption` / `RSAEncryption` / custom |
| `storage_options` | `{}` | Cloud client options |
| `session_options` | `{}` | boto3 session options (S3) |
| `index_path` | `None` | Parquet/HF `index.json` file or directory |
| `force_override_state_dict` | `False` | Local ctor args override loaded checkpoint |
| `transform` | `None` | Callable or list of callables per sample |
| `batch_decode` | `"auto"` | Items decoded together (`"auto"` / `0` / `N` / `"all"`). Pairs with `item_shuffle_window` |
| `item_shuffle_window` | `None` (`"auto"` → 256) | In-chunk shuffle block size (`0` / `"full"` = full permutation) |
| `window_direct_io` | `False` | Linux NFS `O_DIRECT` window reads (`read_window`/`aread_window` only) |
| `allow_pickle` | `False` (kw-only) | Enable pickle deserialization for trusted datasets only (including pickle-backed graph metadata) |
| `columns` | `None` | LitData v2 column subset for zero-copy mmap / HTTP Range remote column projection |
| `branch` / `tag` / `snapshot` / `ref` | `None` (`"main"`) | Pin a LitData v2 branch, immutable tag, snapshot ID, or generic ref |
| `view` | `None` | LitData v2 pre-materialized Roaring selection view name |
| `format` | `"auto"` | `"auto"` (detects v2 via `refs/branches/main`), `"v2"`, or `"v1"` |
| `leases` | `"auto"` | LitData v2 rank-0 reader lease heartbeats (`"auto"`, `True`, `False`) for GC safety |
| `dek_map` | `None` | Optional `{key_id: 32-byte DEK}` key ring for AES-256-GCM encrypted v2 repositories |

Peak disk ≈ `num_workers × max_pre_download × mean_chunk_size`.

On **Vast / NFS / local disk**, POSIX-fast is on by default (`LITDATA_POSIX_FAST=0` to disable). `WILLNEED` prefetch and `num_workers` are capped when they would exceed about half of `MemAvailable`. Idle **hugepages** (common on GPU nodes) do not count as available RAM — drop unused `nr_hugepages` if `MemAvailable` looks tiny next to `MemTotal`.

**`StreamingDataLoader`**

| Argument | Description |
|----------|-------------|
| All usual `torch.utils.data.DataLoader` kwargs | `batch_size`, `num_workers`, `collate_fn`, `pin_memory`, … |
| `shuffle` / `drop_last` | Forwarded to the streaming dataset |
| `backend` | `"auto"` (default — `"thread"` on free-threaded Python 3.13t/3.14t, SHM-coalesced `"process"` with GIL), `"process"`, or `"thread"` (shared mmaps, zero pickling, fork-free Parquet) |
| `shm_coalesce` | `"auto"` (default) packs large multi-leaf process batches into a single `/dev/shm` segment (`shm_coalesce_threshold_bytes=64 KiB`) |
| `ipc_backend` | `"auto"`, `"shm"`, `"iceoryx2"` (`pip install iceoryx2 msgpack`, optional `iceoryx2_zero_copy=True`), or `"pickle"` |
| `pinned_ring_size` | `0` (default, off) — pinned host batch ring slots allocated lazily on the first batch (`>= 2 * num_workers` recommended, e.g. `32`; reused across epochs with `persistent_workers=True`, `backend="process"`, or `num_workers=0`). Direct-into-slot decode for local uncompressed `StreamingDataset` chunks under `backend="thread"` (no custom `collate_fn` / `transform`); remote datasets, `backend="process"` (including `iceoryx2`), and `num_workers=0` use slot copies |
| `prefetch_device` | `None` (default) — target CUDA device (`"cuda"`, `"cuda:0"`, `torch.device("cuda")`) for overlapped non-blocking H2D transfers on a dedicated CUDA stream (`AsyncCUDAPrefetcher`) |
| `device_prefetch_depth` | `2` (default) — number of batches prefetched ahead onto `prefetch_device` when `prefetch_device` is set |
| `profile_batches` | `int` / `True` / `False` — viztracer worker trace (see [Profile data loading](processing-and-debugging.md#profile-loading)) |
| `profile_cprofile` | `True` — stdlib cProfile of the main process + worker 0 (see [Profile data loading](processing-and-debugging.md#profile-loading)) |
| `profile_skip_batches` / `profile_dir` | Warm-up skip count; output dir for viztracer / cProfile files |
| `multiprocessing_context` | Use **`"spawn"`** (or `"forkserver"`) with `ParquetLoader` + `num_workers>0` under `backend="process"` on Linux |

Prefer `StreamingDataLoader` over a plain PyTorch `DataLoader` for optimized / combined / parallel datasets (resume + correct batch metadata).

</details>

## Mixtures, curricula, and pretraining

<details>
  <summary>LLM pretraining <a id="llm-training"></a></summary>
&nbsp;

LitData is highly optimized for LLM pre-training. First, we need to tokenize the entire dataset and then we can consume it.

```python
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
```

```python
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
```

For next-token training, `TokensLoader(block_size=2049, stride=2048)` shares the last token of each window with the next window. A smaller stride provides overlapping context for evaluation. Windows stay within their source chunk and incomplete trailing windows are dropped. Omitting `stride` gives non-overlapping windows.

</details>

<details>
  <summary>Combine datasets <a id="combine-datasets"></a></summary>
&nbsp;

Mix and match different sets of data to experiment and create better models.

Combine datasets with `CombinedStreamingDataset`.  As an example, this mixture of [Slimpajama](https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama) & [StarCoder](https://huggingface.co/datasets/bigcode/starcoderdata) was used in the [TinyLLAMA](https://github.com/jzhang38/TinyLlama) project to pretrain a 1.1B Llama model on 3 trillion tokens.

```python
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
```

**`iterate_over_all` vs `weights` (important)**

| Mode | Behavior |
|------|----------|
| `iterate_over_all=True` (default) | Iterate until **all** datasets are exhausted. Do **not** pass `weights` — LitData derives them from dataset lengths (raises `ValueError` if you pass both). |
| `iterate_over_all=False` | Stop when **any** dataset is exhausted. Pass explicit `weights` for your mixture (e.g. TinyLlama). Length may be `None` (variable). |

With `StreamingDataLoader(drop_last=True)`, each worker drops its final incomplete batch from the combined stream.

**Batching Methods** (`batching_method`)

**Stratified** (default): each batch mixes samples from multiple datasets according to the weights.

```python
combined_dataset = CombinedStreamingDataset(
    datasets=[dataset1, dataset2],
    batching_method="stratified",  # default
)
```

**Per-stream**: each batch comes from only one randomly selected dataset (useful when shapes/dtypes differ).

```python
combined_dataset = CombinedStreamingDataset(
    datasets=[dataset1, dataset2],
    batching_method="per_stream",
)
```

Other knobs: `seed` (default `42`), `force_override_state_dict=True`, named `dict[str, StreamingDataset]` inputs, `weight_mode="tokens"`, `WeightSchedule` / `WeightScheduler`, live `set_weights()`, `exhaustion_policy` (`"stop" | "repeat" | "reshuffle_on_repeat" | "redistribute"`), `max_repeats`, `num_lanes`, `rng_mode="counter"`, and shared `max_cache_size` for 50+ datasets — see [Threaded backend, elastic lanes &amp; Pipeline](#pipeline-and-threads).
</details>

<details>
  <summary>Parallel streaming <a id="parallel-streaming"></a></summary>
&nbsp;

While `CombinedDataset` allows to fetch a sample from one of the datasets it wraps at each iteration, `ParallelStreamingDataset` can be used to fetch a sample from all the wrapped datasets at each iteration:

```python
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
```

This is useful to generate new data on-the-fly using a sample from each dataset. To do so, provide a ``transform`` function to `ParallelStreamingDataset`:

```python
def transform(samples: Tuple[Any]):
    sample_1, sample_2 = samples  # as many samples as wrapped datasets
    return sample_1 + sample_2  # example transformation


parallel_dataset = ParallelStreamingDataset([dset_1, dset_2], transform=transform)

dataloader = StreamingDataLoader(parallel_dataset)

for transformed_batch in tqdm(dataloader):
    pass
```

If the transformation requires random number generation, internal random number generators provided by `ParallelStreamingDataset` can be used. These are seeded using the current dataset state at the beginning of each epoch, which allows for reproducible and resumable data transformation. To use them, define a ``transform`` which takes a dictionary of random number generators as its second argument:

```python
def transform(samples: Tuple[Any], rngs: Dict[str, Any]):
    sample_1, sample_2 = samples  # as many samples as wrapped datasets
    rng = rngs["random"]  # "random", "numpy" and "torch" keys available
    return rng.random() * sample_1 + rng.random() * sample_2  # example transformation


parallel_dataset = ParallelStreamingDataset([dset_1, dset_2], transform=transform)
```
</details>

<details>
  <summary>Cycle datasets <a id="cycle-datasets"></a></summary>
&nbsp;

`ParallelStreamingDataset` can also be used to cycle a `StreamingDataset`. This allows to dissociate the epoch length from the number of samples in the dataset.

To do so, set the `length` option to the desired number of samples to yield per epoch. If ``length`` is greater than the number of samples in the dataset, the dataset is cycled. At the beginning of a new epoch, the dataset resumes from where it left off at the end of the previous epoch.

```python
from litdata import StreamingDataset, ParallelStreamingDataset, StreamingDataLoader
from tqdm import tqdm

dataset = StreamingDataset(input_dir="input_dir")

cycled_dataset = ParallelStreamingDataset([dataset], length=100)

print(len(cycled_dataset))  # 100

dataloader = StreamingDataLoader(cycled_dataset)

for batch, in tqdm(dataloader):
    pass
```

You can even set `length` to `float("inf")` for an infinite dataset!
</details>

<details>
  <summary>Split datasets for train, val, test <a id="split-datasets"></a></summary>

&nbsp;

Split a dataset into train, val, test splits with `train_test_split`.

```python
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
```

Or pick exact indices with `StreamingDataset.subset`:

```python
train = dataset.subset(range(0, 30_000))
# dataset.subset(slice(0, 1000))
```

</details>

<details>
  <summary>Load a subset of the remote dataset <a id="load-subset"></a></summary>

&nbsp;
Work on a smaller, manageable portion of your data to save time and resources.


```python
from litdata import StreamingDataset, train_test_split

dataset = StreamingDataset("s3://my-bucket/my-data", subsample=0.01)  # data are stored in the cloud

print(len(dataset))  # display the length of your data
# out: 1000

# or a list / slice of global indices
small = dataset.subset([0, 10, 20])
```

</details>

<details>
  <summary>Upsample from your source datasets <a id="upsample-datasets"></a></summary>

&nbsp;
Use to control the size of one iteration of a StreamingDataset using repeats. Contains `floor(N)` possibly shuffled copies of the source data, then a subsampling of the remainder.


```python
from litdata import StreamingDataset

dataset = StreamingDataset("s3://my-bucket/my-data", subsample=2.5, shuffle=True)

print(len(dataset))  # display the length of your data
# out: 250000
```

</details>

<details>
  <summary>Transform datasets while streaming <a id="transform-streaming"></a></summary>
&nbsp;

Transform datasets on-the-fly while streaming them, allowing for efficient data processing without the need to store intermediate results.

- You can use the `transform` argument in `StreamingDataset` to apply a `transformation function` or `a list of transformation functions` to each sample as it is streamed.

```python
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
```

Or, you can create a subclass of `StreamingDataset` and override its `transform` method to apply custom transformations to each sample.

```python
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
```

</details>

<details>
  <summary>Use any data transforms <a id="data-transforms"></a></summary>
&nbsp;

Customize how your data is processed to better fit your needs.

Subclass the `StreamingDataset` and override its `__getitem__` method to add any extra data transformations.

```python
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
```

</details>
