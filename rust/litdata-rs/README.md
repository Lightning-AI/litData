# LitData Rust Engine (`litdata._litdata_rs`)

GIL-free Rust storage and acceleration engine (`litdata._litdata_rs`) bundled directly inside the `litdata` package.

Prebuilt `litdata` wheels for **Linux** (`x86_64`, `aarch64`), **macOS** (Apple Silicon & Intel), and **Windows** (`x64`) across CPython `3.10–3.14` and free-threaded `3.14t` ship with `litdata._litdata_rs` compiled in — no separate package install is required. Hot data-loading, columnar v2 storage, serialization, sequence-packing, deterministic permutation, and parallel chunk-ingestion paths release the Python GIL (`py.detach(...)`), and v1 paths can still fall back to pure Python via `LITDATA_USE_RUST=0`.

## Architecture

The Rust engine is structured as a single PyO3 (`0.30`, `gil_used = false`) extension crate (`rust/litdata-rs/`) built from the repository root via `maturin` (`pyproject.toml`), containing both v1 acceleration and the **LitData v2** versioned columnar storage engine (default format in `litdata.optimize()`):

- **`ldv2/`** — LitData v2 versioned columnar storage engine:
  - `format.rs` / `codecs.rs` / `crypto.rs` — `.ld2` chunk wire format (forward-compatible `min_reader_ver`, incompat/compat split flags, AI/sub-byte dtypes `bf16`/`fp8`/`fp4`/`int4`/`uint4`/`complex`), SWAR SIMD `BITPACK` (FoR/constant/63-bit) + `LZ4`/`ZSTD` + `CODEC_ADAPTIVE`, IEEE-754/FP8/bool ZoneMaps, **BLAKE3-256** content addressing, configurable per-stripe CRC32C (`stripe_shift`), and zeroizing AES-256-GCM + HKDF-SHA256 encryption (`KeyRing`, `require_encryption`).
  - `writer.rs` / `reader.rs` — Rayon-parallel chunk encoder (`write_and_put_chunk`), zero-copy `mmap` (`MADV_RANDOM`) `ChunkReaderV2` with per-stripe CRC32C verification on sparse `take()`, `SparseBacking` zero-Footer 1-RTT/2-RTT remote range reads, and batched PyO3 fast paths (`take_bytes_ptrs_and_i32_into`, `raw_mmap_memoryview`, `read_columns(..., fast_py=True)`, `take_fixed_bytes_into`, `take_vlm_batch_fast`, `take_text_meta_batch`).
  - `manifest.rs` — `LDSM` snapshot manifests, `LDPG` directory pages (112 B `DirSpanEntry`, `OMIT_SPANS` wide-schema fallback, BLAKE3-256), and Roaring-bitmap `LDSV` selection views (4 weight codecs: `F32`/`F16`/`UNIFORM_F32`/`ZSTD_F32`).
  - `store.rs` / `cache.rs` / `planner.rs` — Apache Arrow `object_store` backend (S3/R2/GCS/Azure/HTTP/Memory), Tokio `Ldv2Prefetcher`, fork-safe credential handling, cross-platform POSIX/Windows locking, HTTP Range-request coalescing, crash-safe `Bytes`/mmap LRU `NodeCache` with self-healing corruption eviction, and unconditional `check_not_fuse` write guard.
  - `py_bindings.rs` — GIL-free PyO3 bindings (typed stub in `src/litdata/_litdata_rs.pyi`).
- **`serializers.rs`** — High-ROI pure-Rust serializers: SIMD `zune-jpeg` with native EXIF orientation (1..8) and Rayon-parallel `JPEGArraySerializer`, binary `JsonSerializer` (`nested_dumps`/`nested_loads`), `GraphSerializer` (`LDGR` v1/v2/v3), and `TensorSerializer`/`NumpySerializer` header codecs — all with full `LITDATA_USE_RUST=0` parity.
- **`chunk_reader.rs`** — Fork-safe, identity-validated `mmap` chunk cache (`ChunkCache`) and bounded LRU frame cache for classic v1 `.bin`, batch-framed `LDFZ01` zstd, and per-sample zstd chunks:
  - `read_tokens_batch` / `read_tokens_batch_into` for `TokensLoader` (coalesced runs, direct zero-copy fills into `PinnedBatchRing` buffers).
  - `read_pytree_items` / `read_pytree_batch_into` for `PyTreeLoader` (transactional slot fills with rollback-free pre-validation and wire-format parity with `litdata.streaming.serializers`).
- **`packer.rs`** — `RustSequencePacker` backing `SequencePacker` / `PackOp` (`wrap`, `first_fit`, `best_fit`; `homogeneity="none"|"full"`; `truncate_long`, `eos_token_id`, `pad_token_id`) with exact `to_state()` / `from_state()` checkpoint interoperability with pure Python.
- **`lanes.rs`** — 4-round SplitMix64 cycle-walking Feistel permutation (`feistel_permute`, `feistel_permute_batch`, `feistel_permute_range`, forward & inverse) supporting zero-copy in-place output and 64-bit domains.
- **`ingest.rs`** — Bounded-memory streaming, Rayon-parallel tar (`.tar`, `.tar.gz`, `.tar.zst`) and small-file ingestion into classic (zero-copy `BufWriter`) or `LDFZ01` zstd `.bin` chunks with atomic two-stage temp-file + rename commits, automatic rollback on error, and path-traversal guards.
- **`pybuf.rs`** — Safe RAII wrappers around CPython's buffer protocol (`ReadOnlyPyBuf`, `WritablePyBuf`) with dtype/format validation, overlap detection, and `Send` views for GIL-free execution.

## Building from source

Prebuilt wheels are published to PyPI for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`). To build `litdata` from source, install a stable Rust toolchain (`rustup`) and `maturin>=1.7,<2.0`, then run from the repository root:

```bash
pip install maturin
maturin develop --release
```

To build a wheel directly:

```bash
maturin build --release --out dist
pip install dist/litdata-*.whl
```

Run pure-Rust checks and tests (no Python required for core unit tests):

```bash
cargo fmt --manifest-path rust/litdata-rs/Cargo.toml --check
cargo clippy --manifest-path rust/litdata-rs/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/litdata-rs/Cargo.toml --all-targets
```

## Runtime Control (`LITDATA_USE_RUST`)

`litdata._rust` honors the `LITDATA_USE_RUST` environment variable:

| Value | Behavior |
| --- | --- |
| `auto` (default, or unset) | Use `litdata._litdata_rs` automatically when available; fall back cleanly to pure Python for v1 paths. |
| `1` / `true` / `yes` / `on` | Require `litdata._litdata_rs`; raise a clear `ImportError` if the extension is missing. |
| `0` / `false` / `no` / `off` | Disable Rust acceleration and force the pure-Python v1 implementation. |

## Python 3.14t Free-Threading Support

`litdata._litdata_rs` is compiled with PyO3 `#[pymodule(gil_used = false)]` and releases the GIL on all bulk I/O, decompression, packing, permutation, and ingestion routines:

- Importing `litdata._litdata_rs` on free-threaded CPython 3.14t (`PYTHON_GIL=0`) keeps `sys._is_gil_enabled() == False`.
- Shared caches (`ChunkCache`) use `RwLock` with fork-PID guards and poisoned-lock recovery; `RustSequencePacker` serializes per-instance state via an internal `Mutex`; `litdata._rust` uses double-checked locking during lazy extension import.
- Multi-threaded `StreamingDataLoader(backend="thread", ...)` workers execute chunk reads and zstd decompression concurrently without GIL contention.

## Verified H200 Benchmark Summary

### LitData v2 Storage Engine (Default Format) — 8×H200 Pure NVMe & Remote S3

![LitData v2 vs v1 Local NVMe Pretrain Streaming](../../docs/source/_static/images/benchmarks/ldv2_pretrain_throughput.png)

![Storage Format Benchmarks: LitData v2 vs Parquet vs v1](../../docs/source/_static/images/benchmarks/ldv2_format_comparison.png)

![LitData v2 Remote S3 Egress, Cold OS I/O & ImageNet-1.2M](../../docs/source/_static/images/benchmarks/ldv2_cloud_io_reduction.png)

| Workload (8×H200, Pure NVMe / S3, Zero FUSE) | v2 Result | Baseline / Speedup |
| --- | ---: | --- |
| `text_4096` (8 GiB, `bs=64`, Py3.14t `GIL=0`, `thread`, DOP=4 / 16) | **1,445k / 1,494k samp/s** (`5.92 / 6.12 BTok/s`, `23.3 GB/s`) | **2.84×** (DOP=4) / **1.12×** (DOP=16) vs v1 |
| `text_4096` (8 GiB, `bs=64`, Py3.13 GIL, `thread`, DOP=4 / 16) | **648.7k / 540.1k samp/s** (`2.66 / 2.21 BTok/s`) | **8.90× / 7.98×** vs v1 |
| `vlm_mammoth` (7 GiB, `bs=16`, Py3.14t `GIL=0`, `thread`, DOP=1 / 16) | **518.8k / 399.4k samp/s** (**107.3 / 82.6 GiB/s**) | **21.0× / 1.76×** vs v1 (**2.0× less RSS** at DOP=64) |
| `vlm_mammoth` (7 GiB, `bs=16`, Py3.13 GIL, `thread`, DOP=1 / 4) | **253.9k / 262.5k samp/s** (`52.5 / 54.3 GiB/s`) | **13.9× / 13.1×** vs v1 |
| ImageNet-1.2M (146.9 GB → H200 `cuda:0`, `bs=256`, `64w`, Py3.14t `r=128`) | **36,895 img/s** (`34.5 s`/epoch) | **1.77×** vs v1 peak (`20,848 img/s`) |
| ImageNet-1.2M (146.9 GB → H200 `cuda:0`, `bs=256`, `64w`, Py3.13 GIL `r=32`) | **33,396 img/s** (`38.1 s`/epoch, `fp32`) | **4.39×** vs v1 (`7,601 img/s`) |
| ImageNet-1.2M v2 ingest (`train` 1.28M / `val` 50k / `val` AES-256-GCM) | **03:35 min** (`5,956 img/s`) · `11.76 s` / `12.19 s` | **2.0× faster** than v1 `optimize()` (`07:03`); +3.7% crypto overhead |
| Sequential Write (`bench_ldv2_e2e.py`, 100k×17 cols, `NONE` / `BP+LZ4` / `AES-256-GCM`) | **1,622 / 1,357 / 2,010 MiB/s** | **23.5× / 19.7× / 29.2×** vs Parquet (`68.9 MiB/s`) |
| Full Scan (`NONE` / `AES-256-GCM` / `BP+LZ4`) | **1,815 / 1,497 / 1,470 MiB/s** | **3.39× / 2.79×** vs unencrypted Parquet (`535.7 MiB/s`) |
| 1/17 Column Projection (mmap) / `.col.ld2` Sidecar Join | **33.23M** (`3.01 ms`) / **20.87M rows/s** | **Beats Parquet** (`29.36M`), **626.5×** vs v1; **80.3×** less sidecar write I/O |
| Per-Stripe CRC32C Sparse `take()` (64 MiB chunk, 256 stripes, cold reader) | `k=1` **0.023 ms** · `k=16` **0.374 ms** · `1%` **7.27 ms** | **1,750× / 103× / 5.3×** vs 40.4 ms full read |
| Linux `MADV_RANDOM` Cold OS I/O (265.2 MiB, 2 cols projected) | **0.75 MiB** read (`12.25 ms`, `1.34M rows/s`) | **353.6×** OS disk I/O reduction |
| Direct Remote S3 Projected 3 cols (278.2 MB) | **0.993 MB** cold S3 → **0.049 s** warm `NodeCache` | **280.4×** less S3 egress; **16.3×** warm speedup |

### High-ROI Rust Serializers (`LITDATA_USE_RUST=1` vs `0`, Idle H200)

![High-ROI Rust Serializers Speedup](../../docs/source/_static/images/benchmarks/rust_serializers_speedup.png)

| Serializer Benchmark | Py3.13 (`rust` vs `py`, Speedup) | Py3.14t `GIL=0` (`rust` vs `py`, Speedup) |
| --- | ---: | ---: |
| `JsonSerializer` nested dumps / loads | `1.85` vs `14.15 µs` (**7.63×**) / `2.33` vs `8.71 µs` (**3.74×**) | `2.43` vs `15.97 µs` (**6.57×**) / `2.46` vs `9.37 µs` (**3.80×**) |
| `JsonSerializer` convo dumps / loads | `2.10` vs `11.12 µs` (**5.29×**) / `2.40` vs `7.08 µs` (**2.96×**) | `2.17` vs `12.61 µs` (**5.82×**) / `2.64` vs `7.55 µs` (**2.86×**) |
| `JPEGArraySerializer` 8×384×384 (Rayon) | `2,354` vs `12,888 µs` (**5.48×**, `3,399 img/s`) | `2,391` vs `13,227 µs` (**5.53×**, `3,345 img/s`) |
| `NumpySerializer` header roundtrip | `5.78` vs `9.59 µs` (**1.66×**) | `5.85` vs `9.36 µs` (**1.60×**) |
| `JPEGSerializer` 512×384 EXIF rot=6 | `2,593` vs `3,050 µs` (**1.18×**) | `2,635` vs `3,341 µs` (**1.27×**) |
| `GraphSerializer` 16-tensor unpack | `137.1` vs `151.5 µs` (**1.10×**) | `136.2` vs `148.5 µs` (**1.09×**) |

### Legacy v1 Accelerator Benchmarks (`benchmarks/bench_rust_accel.py`)

Measured via `benchmarks/bench_rust_accel.py` comparing `LITDATA_USE_RUST=0` (pure Python) vs `LITDATA_USE_RUST=1` (`litdata._litdata_rs`) on NVIDIA H200 (Linux x86_64) across Python 3.13 (GIL) and Python 3.14t (`PYTHON_GIL=0`):

| Workload | Metric | Py 3.13 (Py -> Rust) | Py 3.14t `GIL=0` (Py -> Rust) |
| --- | --- | --- | --- |
| `TokensLoader` (`text_4096`, shuffled + CUDA H2D) | MTok/s (GiB/s) | 363.3 (1.35) -> **2,536.3 (9.45)** (**7.0x**) | 2,611.6 (9.73) -> **6,791.4 (25.30)** (**2.6x**) |
| `TokensLoader` (`text_4096`, sequential + CUDA H2D) | MTok/s (GiB/s) | 332.2 (1.24) -> **2,544.2 (9.48)** (**7.7x**) | 2,848.1 (10.61) -> **7,354.6 (27.40)** (**2.6x**) |
| `PyTreeLoader` (`LDFZ01` framed-zstd + CUDA H2D) | samples/s (GiB/s) | 343.8 (0.01) -> **119,693.2 (3.65)** (**348x**) | 2,046.4 (0.06) -> **171,434.8 (5.23)** (**83.8x**) |
| `PyTreeLoader` (`vlm_mammoth`, 8 thread workers) | samples/s (GiB/s) | 16,198.8 (3.35) -> 15,381.8 (3.18) | 120,603.3 (24.94) -> **130,034.1 (26.89)** (**1.08x**) |
| `SequencePacker` (`wrap` / `best_fit`, 25M tokens) | MTok/s | 28.1 / 32.8 -> **66.4 / 65.4** (**2.4x / 2.0x**) | 29.6 / 34.7 -> **70.3 / 69.8** (**2.4x / 2.0x**) |
| `feistel_permute` (`batch` / `range`, 500k indices) | M indices/s | 0.15 / 0.14 -> **30.89 / 30.21** (**~210x**) | 0.13 / 0.13 -> **34.61 / 39.48** (**266x–304x**) |
| Tar ingest -> classic `.bin` (8,000 files) | files/s (MB/s) | 15.5k (45.4) -> **166.8k (488.8)** (**10.8x**) | 18.7k (54.8) -> **167.6k (491.0)** (**9.0x**) |
| Tar ingest -> `LDFZ01` zstd `.bin` (8,000 files) | files/s (MB/s) | 19.5k (57.1) -> **547.8k (1,605.0)** (**28.1x**) | 24.0k (70.4) -> **676.0k (1,980.5)** (**28.1x**) |
| Small-file ingest -> classic `.bin` (8,000 files) | files/s (MB/s) | 28.0k (82.0) -> **133.5k (391.1)** (**4.8x**) | 33.7k (98.6) -> **154.3k (452.0)** (**4.6x**) |
| Small-file ingest -> `LDFZ01` zstd `.bin` (8,000 files) | files/s (MB/s) | 19.9k (58.4) -> **314.1k (920.1)** (**15.8x**) | 35.0k (102.4) -> **316.9k (928.4)** (**9.1x**) |
| Real ImageNet-1.2M train (`1,281,167` files, `146.9 GB` -> 64 MiB chunks) | wall time (peak RSS) | **02:05 min** (`10,237 img/s`, `1,174 MB/s`, **4.14 GB RSS** warm / `06:08 min` cold) | — |
| Real ImageNet-1.2M val (`50,000` files, `6.7 GB` -> 64 MiB chunks) | wall time (peak RSS) | **00:04 min** (`12,725 img/s`, `1,707 MB/s`, **2.21 GB RSS** warm / `14.6s` cold) | — |
