# LitData Benchmarks

Clean, reproducible benchmark suites and deterministic standalone SVG chart generators for **LitData v2**, LitData v1, and competitive ML storage / dataloader libraries.

- See [**`RESULTS.md`**](RESULTS.md) for the complete numerical benchmark tables (NVMe storage leaderboard, live Cloudflare R2 AnyBlob, full ImageNet-1K 1.28M R2 streaming across 8 ML libraries, DatologyAI Zephon 0.3.0 head-to-head, H200 DLPack GPU H2D, HF Hub v2 throughput, and Rust serializers).
- Standalone dark-canvas SVG charts (one chart per `.svg`) live under [`docs/source/_static/images/benchmarks/svg/`](../docs/source/_static/images/benchmarks/svg/).

## Directory Layout

| Path                                             | Role                                                                                                                                                                                                                                                                               |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `benchmarks/results/<sku>/`                      | Persisted structured JSON results per machine SKU (`1xh200`, `2xh200`, `4xh200`, `8xh200`) plus `benchmarks/results/index.json` hardware summary ("what to expect on your GPU node").                                                                                              |
| `benchmarks/suites/bench_resource_scaling.py`    | Multi-SKU resource auto-tuner sweep & zero-flag verifier (Cold R2 + Warm NVMe + real multi-rank PyTorch DDP H2D on Py3.13 & Py3.14t, tracking RSS & OS threads).                                                                                                                   |
| `benchmarks/suites/bench_litdata_vs_world.py`    | End-to-end competitive suite: Suite 1 (15 storage formats on real ext4 NVMe), Suite 2 (H200 GPU tensor delivery across 4 ML dtypes), Suite 3 (ML dataloaders + elastic checkpointing on Py3.13 & Py3.14t), Suite 4 (live Cloudflare R2 cloud scans, projections, sparse `take()`). |
| `benchmarks/suites/bench_vortex_anyblob_deep.py` | Deep BtrBlocks/Vortex 0.97 8-distribution codec arena (`D1–D8`), live R2 AnyBlob split-GET & concurrency sweep (`c=1..64`), and 50 MiB embedding 1-RTT sparse `take()`.                                                                                                            |
| `benchmarks/suites/bench_zephon.py`              | Head-to-head DatologyAI Zephon 0.3.0 vs LitData v2 / v1 across LLM tokens, VLM JPEGs, and elastic checkpoint save/resume.                                                                                                                                                          |
| `benchmarks/suites/stage_imagenet1m_r2.py`       | Resumable, zero-reencode stager converting all 1,281,167 ImageNet-1K train JPEGs (`136.83 GiB`, 2,320 shards) into `ldv2` (`NONE`, `ZSTD`, `LZ4`), `mds`, `webdataset`, `parquet`, `vortex`, and `lance` on live Cloudflare R2.                                                    |
| `benchmarks/suites/bench_r2_image_streaming.py`  | Full ImageNet-1K (`1,281,167` imgs, `136.83 GiB`) live Cloudflare R2 streaming benchmark (Cold Epoch 1 + Warm NVMe Epoch 2, raw JPEG + decoded `224×224` PIL & `FusedJPEGDecoder`) across 8 ML libraries + LitData v2 uncompressed/compressed variants.                            |
| `benchmarks/suites/bench_hf_hub.py`              | HuggingFace Hub throughput suite (`optimize_hf(..., format="v2")` vs LitData Parquet `hf://` vs HF `datasets` streaming).                                                                                                                                                          |
| `benchmarks/charts/generate_svgs.py`             | Deterministic generator producing publication-grade standalone SVGs (one chart per `.svg`) directly from benchmark JSON results.                                                                                                                                                   |
| `benchmarks/litdata/`                            | Standalone ImageNet `optimize()` and `StreamingDataLoader` CLI scripts.                                                                                                                                                                                                            |
| `benchmarks/ffcv/`                               | Standalone FFCV ImageNet conversion and streaming comparison scripts.                                                                                                                                                                                                              |
| `benchmarks/stream_raw_imagenet.py`              | `StreamingRawDataset` unoptimized baseline.                                                                                                                                                                                                                                        |
| `benchmarks/bench_raw_before_vs_after.py`        | Stage 0 paired A/B harness for raw cloud download changes (`uvloop_status.py` helper).                                                                                                                                                                                             |
| `benchmarks/bench_rust_accel.py`                 | `LITDATA_USE_RUST=0` vs `1` A/B benchmark suite for bundled Rust serializers.                                                                                                                                                                                                      |
| `benchmarks/e2e_catalog_and_cache_state.py`      | Multi-rank DDP `ShardCatalog` + `CacheSharedState` PSS/RSS and `SIGKILL` lease-reclamation verification.                                                                                                                                                                           |
| `scripts/bench/`                                 | Core repo scripts referenced by docs (`bench_ldv2_e2e.py`, `bench_hf_hub_suite.py`, `bench_node_queue.py`, `plot_ldv2_benchmarks.py`).                                                                                                                                             |

## Quick Start

```bash
# 1. Storage, Tensor/DLPack H200, Dataloaders, and Live R2 Suites
python benchmarks/suites/bench_litdata_vs_world.py --suite storage --out-json benchmarks/results/<sku>/litdata_vs_world.json
python benchmarks/suites/bench_litdata_vs_world.py --suite dlpack,loaders,cloud --merge --out-json benchmarks/results/<sku>/litdata_vs_world.json

# 1b. Per-SKU Zero-Flag Resource Auto-Tuner & Multi-Rank DDP H2D Verifier
python benchmarks/suites/bench_resource_scaling.py --mode verify --out-json benchmarks/results/<sku>/resource_verify.json

# 2. Deep Vortex 0.97 Arena & AnyBlob Cloudflare R2 Concurrency / 1-RTT Sparse Take
python benchmarks/suites/bench_vortex_anyblob_deep.py --out /tmp/bench-results/deep_vortex_anyblob.json

# 3. DatologyAI Zephon 0.3.0 Head-to-Head
python benchmarks/suites/bench_zephon.py --out /tmp/bench-results/zephon.json

# 4. Full ImageNet-1K (1,281,167 imgs, 136.83 GiB) Live Cloudflare R2 Streaming
python benchmarks/suites/stage_imagenet1m_r2.py --formats ldv2,ldv2_zstd,ldv2_lz4,mds,webdataset,parquet,vortex,lance
python benchmarks/suites/bench_r2_image_streaming.py --workers 32 --batch-size 256 --out-json /tmp/bench-results/r2_imagenet1m_full.json

# 5. HuggingFace Hub v2 Throughput
python benchmarks/suites/bench_hf_hub.py --out-json /tmp/bench-results/hf_hub_v2.json

# 6. Regenerate All 16 Standalone SVG Charts (1 chart per .svg)
python benchmarks/charts/generate_svgs.py \
  --results-dir benchmarks/results/8xh200 \
  --sku-dir benchmarks/results \
  --out-dir docs/source/_static/images/benchmarks/svg
```
