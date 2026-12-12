# LitData Benchmark Results

Detailed numerical results behind the summary charts in the root [README](../README.md#benchmarks). All local NVMe, storage-format, cold OS I/O, ImageNet-1.2M, and Rust serializer benchmarks were executed cleanly and sequentially on an idle **8× NVIDIA H200** host (`192 vCPUs`, `PyTorch 2.15.0+cu132`, Python 3.13 GIL and free-threaded Python 3.14t `PYTHON_GIL=0`, pure NVMe, zero FUSE).

---

## 1. LitData v2 vs v1 Local NVMe Pretrain Streaming

8 GiB `text_4096` (`bs=64`, contiguous 4,096-token blocks) and 7 GiB `vlm_mammoth` (`bs=16`, ~222 KiB multimodal image+text PyTrees), `StreamingDataLoader(backend="thread")`, pure NVMe:

| Workload | Runtime / Backend / DOP | LitData v2 Throughput | LitData v1 Throughput | Speedup | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `text_4096` (8 GiB, `bs=64`) | Py3.14t `GIL=0`, `thread`, DOP=1 | **411,208** samp/s (`6,425 MiB/s`, `1.68 BTok/s`) | 144,459 samp/s (`2,257 MiB/s`) | **2.85×** | 43.9 ms TTFB |
| `text_4096` (8 GiB, `bs=64`) | Py3.14t `GIL=0`, `thread`, DOP=4 | **1,444,534** samp/s (`22,571 MiB/s`, `5.92 BTok/s`) | 509,502 samp/s (`7,961 MiB/s`) | **2.84×** | 20.3 ms TTFB |
| `text_4096` (8 GiB, `bs=64`) | Py3.14t `GIL=0`, `thread`, DOP=16 | **1,493,915** samp/s (`23,342 MiB/s`, **`6.12 BTok/s`**) | 1,330,578 samp/s (`20,790 MiB/s`) | **1.12×** | **+8.6%** over v1 peak (`1,375k` at DOP=32) |
| `text_4096` (8 GiB, `bs=64`) | Py3.13 `GIL=True`, `thread`, DOP=4 / 16 / 64 | **648.7k / 540.1k / 491.6k** samp/s | 72.9k / 67.7k / 52.7k samp/s | **8.90× / 7.98× / 9.33×** | GIL-free Rust engine scales on standard Py3.13 |
| `vlm_mammoth` (7 GiB, `bs=16`) | Py3.14t `GIL=0`, `thread`, DOP=1 | **518,759** samp/s (**`107.3 GiB/s`** zero-copy) | 24,672 samp/s (`5.10 GiB/s`) | **21.0×** | 20.5 ms TTFB |
| `vlm_mammoth` (7 GiB, `bs=16`) | Py3.14t `GIL=0`, `thread`, DOP=4 / 16 / 64 | **406.5k / 399.4k / 346.5k** samp/s | 88.6k / 226.5k / 172.9k samp/s | **4.59× / 1.76× / 2.00×** | **2.0× less RSS** at DOP=64 (`4.5` vs `9.1 GB`) |
| `vlm_mammoth` (7 GiB, `bs=16`) | Py3.13 `GIL=True`, `thread`, DOP=1 / 4 / 16 | **253.9k / 262.5k / 194.9k** samp/s | 18.3k / 20.0k / 19.2k samp/s | **13.9× / 13.1× / 10.1×** | Up to **`54.3 GiB/s`** on standard Py3.13 |

---

## 2. Storage Format Comparison: LitData v2 vs Parquet vs v1

Measured via [`scripts/bench/bench_ldv2_e2e.py`](../scripts/bench/bench_ldv2_e2e.py) (100k rows × 17 heterogeneous columns, 30.9 MiB logical, 5k rows/chunk, Py3.14t `GIL=0`):

| Operation | LitData v2 Result | Baseline / Speedup |
| --- | ---: | --- |
| Sequential Write (`NONE` / `BITPACK+LZ4` / `AES-256-GCM`) | **1,622.4 / 1,356.9 / 2,009.5 MiB/s** | **23.5× / 19.7× / 29.2×** vs Parquet (`68.9 MiB/s`), **306×** vs v1 (`5.3 MiB/s`) |
| Full Scan Read (`NONE` / `AES-256-GCM` / `BITPACK+LZ4`) | **1,814.7 / 1,497.1 / 1,469.9 MiB/s** | **3.39× / 2.79×** vs unencrypted Parquet (`535.7 MiB/s`), **111.1×** vs v1 (`16.3 MiB/s`) |
| 1/17 Column Projection (zero-copy mmap) | **33.23M rows/s** (`3.01 ms`) | **Beats Parquet** (`29.36M rows/s`, `3.41 ms`), **626.5×** vs v1 (`53k rows/s`) |
| Per-Stripe CRC32C Sparse `take()` (64 MiB chunk, 256 × 256 KiB stripes, cold reader) | `k=1` **0.023 ms** · `k=16` **0.374 ms** · `1%` (`k=655`) **7.27 ms** | **1,750× / 103× / 5.3×** vs 40.4 ms full-chunk read |
| Zero-Rewrite `.col.ld2` Sidecar `add_columns()` | **6.72M rows/s** (`14.89 ms`, `0.39 MiB` delta) | **80.3× less write I/O** than full rewrite |
| Joined Base + `.col.ld2` Sidecar Read | **20.87M rows/s** (`4.79 ms`) | Zero-copy mmap join across base + sidecar layers |
| Roaring Selection Views + ZoneMap Pruning | 5% monotonic: **1.60M rows/s** (`3.12 ms`, skips `19/20` chunks) · 25% random: **3.11M rows/s** (`8.05 ms`) | Pre-materialized Roaring bitmaps (`LDSV`) |
| Rich Multimodal (20k rows, nested PyTree + tensors + text) | `NONE`: **640.2k rows/s** · `ZSTD`: **620.1k rows/s** | **5.76×** ZSTD compression ratio |

---

## 3. Remote S3 Range Projection & Cold NVMe OS I/O

| Workload | Result | Comparison / Notes |
| --- | ---: | --- |
| **Direct Remote S3 `DatasetRepo`** (16,384 rows, 64 chunks, `278.2 MB` + `.col.ld2` sidecars) — Full-row cold → warm `NodeCache` | `0.918 s` (`278.43 MB` fetched) → **`0.258 s`** (`0 B` remote) | **3.55×** warm `NodeCache` speedup |
| **Direct Remote S3 Projected `["id", "score", "quality_f32"]`** — cold → warm `NodeCache` | `0.795 s` (**`0.993 MB`** fetched) → **`0.049 s`** (`335.6k rows/s`, `0 B` remote) | **280.4× less S3 egress**; **16.3×** warm speedup |
| **Direct Remote S3 Control Plane** (SigV4 CAS + HTTP/2) | Dual CAS probe: `27.95 ms` · `optimize()`: `1.706 s` (`163.1 MB/s`) · Git (`branch`→`rename_columns`→`merge`→`tag`): `120.3 ms` | Zero-Footer 1-RTT/2-RTT range reads |
| **Linux `MADV_RANDOM` Cold OS I/O** (`/proc/self/io` `read_bytes` after `os.sync()` + `POSIX_FADV_DONTNEED`, 64 chunks = `265.17 MiB`, projecting `["id", "score"]`) | **`0.75 MiB`** OS `read_bytes` in **`12.25 ms`** (`1.34M rows/s`) | **353.6× OS disk I/O reduction** |

---

## 4. ImageNet-1.2M Streaming (NVMe, Cloudflare R2, AWS S3, Vast NFS)

Streaming ImageNet-1.2M (1,281,167 full-resolution JPEGs, `146.9 GB`, `batch_size=256`, `RandomResizedCrop(224)` + `RandomHorizontalFlip()`).

### Modern LitData stack on 8× NVIDIA H200 (192 vCPUs, single H200 target, full 1,281,024-image epochs)

Uses `backend="thread"` + `FusedJPEGDecoder` (native C++17 `libjpeg-turbo` ROI + SIMD IDCT + bilinear resize; `decode_batch_ptrs_into` on v2 mmap pointers) + `PinnedBatchRing` + `AsyncCUDAPrefetcher`:

| Storage & Pipeline | Python | Workers (`ring`) | 1st epoch (cold) | 2nd epoch (warm cache) | Output |
| --- | --- | --- | ---: | ---: | --- |
| **Local NVMe (v2)** — Fast Stack GPU (`r=128` / `r=32`) | Py3.14t `GIL=0` | 64 (`r=128` / `r=32`) | — | **36,895** (`34.5 s`) / **34,028** (`37.4 s`) img/s | `uint8` (H200) |
| **Local NVMe (v2)** — Fast Stack GPU (`r=32`) | Py3.13 (GIL) | 64 (`r=32`) | — | **33,396** img/s (`38.1 s`/epoch) | `fp32` (H200) |
| **Local NVMe (v1 `posix_fast`)** — Fast Stack GPU | Py3.14t `GIL=0` | 64 (`r=128`) | — | **21,199** / **20,539** / **20,848** img/s | `fp32` / `fp16` / `uint8` (H200) |
| **Local NVMe (`posix_fast`)** — Fast Stack Pure-CPU | Py3.14t `GIL=0` | 64 | — | **9,495** img/s | `fp32` (CPU) |
| **Cloudflare R2** — Fast Stack GPU (cold sweet spot / warm peak) | Py3.14t `GIL=0` | 16 (`r=32`) / 64 (`r=128`) | **4,609** img/s (16w) | **21,602** img/s (64w, `59.3 s`/epoch) | `fp32` (H200) |
| **Cloudflare R2** — Fast Stack GPU | Py3.14t `GIL=0` | 32 (`r=64`) | 3,937 / 4,562 / 4,227 img/s | **11,982** / **12,670** / **12,754** img/s | `fp32` / `fp16` / `uint8` (H200) |
| **Cloudflare R2** — Fast Stack GPU | Py3.13 | 32 (`r=32`) | 4,368 / 4,602 / 4,225 img/s | 6,518 / 6,439 / 6,798 img/s | `fp32` / `fp16` / `uint8` (H200) |
| **Cloudflare R2** — Fast Stack Pure-CPU (`FusedJPEGDecoder`) | Py3.14t `GIL=0` | 32 | 3,464 img/s | **7,218** img/s | `fp32` (CPU) |
| **Cloudflare R2** — Baseline (`process` + `torchvision.v2`) | Py3.13 | 32 | 2,883 / 3,312 img/s | 5,258 / 6,894 img/s | `fp32` / `fp16` (CPU) |

> **Notes:** On free-threaded Python 3.14t (`PYTHON_GIL=0`), size `pinned_ring_size >= 2 * num_workers` (e.g., `128` for 64 workers) to avoid ring-slot starvation (+67% over `ring=32`). GPU arms transfer decoded `uint8` batches via `PinnedBatchRing` + `AsyncCUDAPrefetcher` and perform `RandomHorizontalFlip`, permute, and `float32`/`float16` scaling on H200. On v2 ImageNet-1.2M, projecting `columns=["label"]` scans all 1.28M labels in **`0.873 s`** (`1.47M rows/s`).

### AWS S3 framework comparison & other storage backends

From **AWS S3** (legacy baseline, `backend="process"` / `torchvision.transforms.v2`, [reproduce on Lightning Studios](https://lightning.ai/lightning-ai/studios/benchmark-cloud-data-loading-libraries)):

| Framework | 1st epoch (`float32`) | 2nd epoch (`float32`) | 1st epoch (`float16`) | 2nd epoch (`float16`) |
| --- | ---: | ---: | ---: | ---: |
| **LitData** | **5,839** img/s | **6,692** img/s | **6,282** img/s | **7,221** img/s |
| WebDataset | 3,134 img/s | 3,924 img/s | 3,343 img/s | 4,424 img/s |
| MosaicML | 2,898 img/s | 5,099 img/s | 2,809 img/s | 5,158 img/s |

Other storage backends:

| Storage backend | Setup | Throughput |
| --- | --- | ---: |
| **Cloudflare R2** (legacy) | ImageNet-1.2M (`float32`, 1st / 2nd epoch) | 5,335 / 5,630 img/s |
| **Vast NFS** (POSIX-fast mmap, decode only) | Synthetic ImageNet-scale, 48 workers | **18.2k** img/s |
| **Vast NFS** (POSIX-fast mmap, decode only) | Synthetic ImageNet-scale, 208 workers | **35.8k** img/s |

### Raw files (`StreamingRawDataset`, zero preprocessing)

| Storage | Without transform | With `torchvision` transform | With `FusedJPEGDecoder` |
| --- | ---: | ---: | ---: |
| AWS S3 (same-region legacy) | ~6,400 ± 100 img/s | ~3,200 ± 100 img/s | — |
| AWS S3 `raw/val` (50K imgs, cross-region `dfw1`→`us-east-1`, 64w) | 2,901 img/s | 3,215 img/s | **4,210 img/s** (+31%) |
| Google Cloud Storage (legacy) | ~5,650 ± 100 img/s | ~3,100 ± 100 img/s | — |

---

## 5. Time to Optimize (ImageNet-1.2M)

Converting 1.28 million full-resolution ImageNet images (`146.9 GB`) into 64 MiB streaming shards (lower is better):

| Framework / Mode | Train conversion (1.28M) | Val conversion (50K) | Dataset size | Files |
| --- | ---: | ---: | ---: | ---: |
| **LitData (Rust `ingest_files_to_chunks`, v1 streaming, 192 threads)**\* | **02:05 min** (`10,237 img/s`, 4.1 GB RSS) | **00:04 min** (`12,725 img/s`, 2.2 GB RSS) | **146.9 GB** (`136.8 GiB`) | 2,194 |
| **LitData (v2 `.ld2` ingest, 48 workers)** | **03:35 min** (`5,956 img/s`) | **00:12 min** (`4,252 img/s`; AES-256-GCM `12.2 s`) | **146.9 GB** (`136.8 GiB`) | 2,194 |
| **LitData (`litdata.optimize()` v1, 128 workers, `max_quality=None`)** | **07:03 min** (`3,030 img/s`, 3.8 GB RSS) | **00:14 min** (`3,675 img/s`) | **146.9 GB** (`136.8 GiB`) | 2,320 |
| LitData (legacy) | 10:05 min | 00:30 min | 143.1 GB | 2,339 |
| WebDataset (legacy) | 32:36 min | 01:22 min | 147.8 GB | 1,144 |
| MosaicML (legacy) | 49:49 min | 01:04 min | 143.1 GB | 2,298 |

\*`ingest_files_to_chunks()` streams bounded-memory waves directly from raw files into `schema="key_bytes"` (`["bytes", "str"]`) chunks without Python decoding/re-encoding (`02:05 min` ingest / `02:09 min` including `os.sync()` on warm NVMe page cache, `06:08 min` cold NVMe at `6.2 GB` peak RSS on 192 vCPUs); `litdata.optimize()` writes `["jpeg", "int"]` chunks at `3.83 GB` peak RSS.

---

## 6. Threaded Backend, Free-Threaded Python 3.14t, SHM Coalescing & `iceoryx2`

Measured on an 8× H200 / 192-vCPU Lightning Studio (warm cache, DOP=16):

| Workload | Python 3.13 (`process`, SHM) | Python 3.13 (`iceoryx2`, zero-copy) | Python 3.14t (`backend="thread"`, `GIL=False`) |
| --- | ---: | ---: | ---: |
| Text 4096-token blocks (`bs=64`) | **170.2k** samp/s (`697 MTok/s`) | **693–743k** samp/s (`2.84–3.04 GTok/s`) | **1,375.3k** samp/s (`5.63 GTok/s`, `21.5 GiB/s`, `32 ms` TTFB) |
| VLM image+text PyTree (~222 KiB, `bs=16`) | **20.0k** samp/s (`4.23 GiB/s`, `thread`) | **37.2–57.5k** samp/s (`7.68–11.88 GiB/s`) | **226.5k** samp/s (`47.9 GiB/s`, `38 ms` TTFB) |
| 3-source RL prompts (`bs=32`) | **75.1k** samp/s (`1.54 GiB/s`) | — | **314.1k** samp/s (`6.45 GiB/s`) |

On Cloudflare R2 across **4 physical nodes (32 ranks**, `backend="thread"` on Python 3.14t), sustained throughput scales to **2.02 GiB/s** (`542.5 MTok/s`) for 4096-token text and **2.70 GiB/s** for VLM PyTrees, with live elastic cluster resize (`8 → 16 → 32 → 24` ranks) preserving 0 duplicates and 0 skips via O(L) logical-lane checkpoints (~42 KB).

---

## 7. Pinned Batch Ring, Async CUDA H2D Prefetch & `FusedJPEGDecoder`

NVIDIA H200 (warm cache, DOP=16, isolated subprocesses):

| Workload (delivered to H200 GPU) | Baseline `thread` (PIL / `tv.io`) | Baseline `process` | **`pinned_ring_size` + `prefetch_device="cuda"` (+ `FusedJPEGDecoder`)** | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **End-to-end `torch.compile` ResNet-50 `bf16` training** (`bs=256`, Py3.13) | 1,157 / 1,190 img/s | 2,406 img/s | **3,215 img/s** | **2.78×** vs thread, **1.34×** vs process |
| Vision 640×480 → 224×224 (`bs=256`, Py3.13) | 705 / 931 img/s | 1,882 img/s | **4,790 img/s** | **6.80×** vs thread PIL, **2.54×** vs process |
| Vision 640×480 → 224×224 (`bs=256`, Py3.14t `GIL=0`) | 2,312 / 2,330 img/s | 1,066 img/s | **4,961 img/s** | **2.15×** vs thread, **4.65×** vs process |
| VLM MAmmoTH 2× ~487×487 → 224×224 (`bs=16`, Py3.13) | 2,024 / 2,819 img/s | 5,417 img/s | **6,408 img/s** | **3.17×** vs thread PIL, **1.18×** vs process |
| VLM MAmmoTH 2× ~487×487 → 224×224 (`bs=16`, Py3.14t `GIL=0`) | 4,071 / 4,153 img/s | 4,981 img/s | **7,230 img/s** | **1.78×** vs thread, **1.45×** vs process |
| Text 4096-token blocks (`bs=64`, Py3.14t `GIL=0`) | 1,591 MTok/s | 439 MTok/s | **2,157 MTok/s** (`8.04 GiB/s`) | **+35.6%** vs thread, **4.92×** vs process |
| Text 4096-token blocks (`bs=256`, Py3.14t `GIL=0`) | 2,581 MTok/s | — | **2,947 MTok/s** (`10.98 GiB/s`) | **+14.2%** vs thread |

---

## 8. Bundled Rust Engine & Serializers (`LITDATA_USE_RUST=1` vs `0`)

LitData bundles its compiled GIL-free Rust engine (`litdata._litdata_rs`, PyO3 `gil_used = false`) directly in the `litdata` wheel (control via `LITDATA_USE_RUST=auto|1|0`).

### High-ROI Rust serializers (Idle H200)

| Serializer Benchmark | Py3.13 (`rust` vs `py`, Speedup) | Py3.14t `GIL=0` (`rust` vs `py`, Speedup) |
| --- | ---: | ---: |
| `JsonSerializer` nested dumps / loads | `1.85` vs `14.15 µs` (**7.63×**) / `2.33` vs `8.71 µs` (**3.74×**) | `2.43` vs `15.97 µs` (**6.57×**) / `2.46` vs `9.37 µs` (**3.80×**) |
| `JsonSerializer` convo dumps / loads | `2.10` vs `11.12 µs` (**5.29×**) / `2.40` vs `7.08 µs` (**2.96×**) | `2.17` vs `12.61 µs` (**5.82×**) / `2.64` vs `7.55 µs` (**2.86×**) |
| `JPEGArraySerializer` 8×384×384 (Rayon) | `2,354` vs `12,888 µs` (**5.48×**, `3,399 img/s`) | `2,391` vs `13,227 µs` (**5.53×**, `3,345 img/s`) |
| `NumpySerializer` header roundtrip | `5.78` vs `9.59 µs` (**1.66×**) | `5.85` vs `9.36 µs` (**1.60×**) |
| `JPEGSerializer` 512×384 EXIF rot=6 | `2,593` vs `3,050 µs` (**1.18×**) | `2,635` vs `3,341 µs` (**1.27×**, zero PIL warning) |
| `GraphSerializer` 16-tensor unpack | `137.1` vs `151.5 µs` (**1.10×**) | `136.2` vs `148.5 µs` (**1.09×**) |

### Legacy v1 accelerator paths (`benchmarks/bench_rust_accel.py`, `LITDATA_USE_RUST=0` → `1`)

| Workload (NVIDIA H200) | Py3.13 (GIL) | Py3.14t (`PYTHON_GIL=0`) |
| --- | ---: | ---: |
| `TokensLoader` (`text_4096`, shuffled → H200) | 363 → **2,536 MTok/s** (**7.0×**) | 2,612 → **6,791 MTok/s** (**2.6×**) |
| `TokensLoader` (`text_4096`, sequential → H200) | 332 → **2,544 MTok/s** (**7.7×**) | 2,848 → **7,355 MTok/s** (**2.6×**, `27.4 GiB/s`) |
| `PyTreeLoader` (`LDFZ01` framed-zstd → H200) | 344 → **119.7k samples/s** (**348×**) | 2,046 → **171.4k samples/s** (**83.8×**) |
| `PyTreeLoader` (`vlm_mammoth`, 8 thread workers) | 16.2k → 15.4k samples/s | 120.6k → **130.0k samples/s** (**1.08×**, `26.9 GiB/s`) |
| `SequencePacker` (`wrap` / `best_fit`, 25M tokens) | 28.1 / 32.8 → **66.4 / 65.4 MTok/s** (**2.4× / 2.0×**) | 29.6 / 34.7 → **70.3 / 69.8 MTok/s** (**2.4× / 2.0×**) |
| `feistel_permute` (`batch` / `range`, 500k indices) | 0.15 / 0.14 → **30.9 / 30.2M idx/s** (**~210×**) | 0.13 / 0.13 → **34.6 / 39.5M idx/s** (**266×–304×**) |
| Tar ingest → classic `.bin` (8,000 files) | 15.5k → **166.8k files/s** (**10.8×**, `489 MB/s`) | 18.7k → **167.6k files/s** (**9.0×**, `491 MB/s`) |
| Tar ingest → `LDFZ01` zstd `.bin` (8,000 files) | 19.5k → **547.8k files/s** (**28.1×**, `1.61 GB/s`) | 24.0k → **676.0k files/s** (**28.1×**, `1.98 GB/s`) |
| Small-file ingest → classic `.bin` (8,000 files) | 28.0k → **133.5k files/s** (**4.8×**, `391 MB/s`) | 33.7k → **154.3k files/s** (**4.6×**, `452 MB/s`) |
| Small-file ingest → `LDFZ01` zstd `.bin` (8,000 files) | 19.9k → **314.1k files/s** (**15.8×**, `920 MB/s`) | 35.0k → **316.9k files/s** (**9.1×**, `928 MB/s`) |

---

## Reproducing

- **LitData v2 vs Parquet vs v1:** `python scripts/bench/bench_ldv2_e2e.py`
- **Rust vs pure-Python A/B suite:** `python benchmarks/bench_rust_accel.py`
- **ImageNet optimize & stream:** see [`benchmarks/litdata/README.md`](litdata/README.md) and [`benchmarks/ffcv/README.md`](ffcv/README.md)
- **Regenerate summary charts:** `python scripts/bench/plot_ldv2_benchmarks.py`
