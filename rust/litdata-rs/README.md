# `litdata-rs`

Optional GIL-free Rust acceleration layer (`_litdata_rs`) for `litdata`.

Core `litdata` remains a pure-Python `py3-none-any` package with zero Rust build dependencies. When `litdata-rs` is installed alongside `litdata`, hot data-loading, sequence-packing, deterministic permutation, and parallel chunk-ingestion paths automatically delegate to Rust while releasing the Python GIL (`py.detach(...)`), and fall back transparently to pure Python otherwise.

## Architecture

`litdata-rs` is structured as a single PyO3 (`0.27`, `gil_used = false`) extension crate (`rust/litdata-rs/`) containing both v1 acceleration and the **LDV2** versioned columnar storage engine:

- **`ldv2/`** — LDV2 versioned columnar storage engine (Contracts 1–3):
  - `format.rs` / `codecs.rs` / `crypto.rs` — `.ld2` chunk wire format, typed column codecs, ZoneMaps, BLAKE3-128 hashes, and zeroizing AES-256-GCM encryption (`KeyRing`, `require_encryption`).
  - `writer.rs` / `reader.rs` — zero-copy mmap `ChunkReaderV2`, framed compression/encryption, `SparseBacking` range reads, and batched PyO3 fast paths (`take_fixed_bytes_into`, `take_vlm_batch_fast`, `take_text_meta_batch`).
  - `manifest.rs` — `LDSM` snapshot manifests, `LDPG` directory pages, and Roaring-bitmap `LDSV` selection views.
  - `store.rs` / `cache.rs` / `planner.rs` — Apache Arrow `object_store` backend (S3/R2/GCS/Azure/HTTP/Memory), fork-safe credential handling, cross-platform POSIX/Windows locking, range-request coalescing, and crash-safe LRU `NodeCache`.
  - `py_bindings.rs` — GIL-free PyO3 bindings (typed stub in `src/litdata/_litdata_rs.pyi`).
- **`chunk_reader.rs`** — Fork-safe, identity-validated `mmap` chunk cache (`ChunkCache`) and bounded LRU frame cache for classic v1 `.bin`, batch-framed `LDFZ01` zstd, and per-sample zstd chunks:
  - `read_tokens_batch` / `read_tokens_batch_into` for `TokensLoader` (coalesced runs, direct zero-copy fills into `PinnedBatchRing` buffers).
  - `read_pytree_items` / `read_pytree_batch_into` for `PyTreeLoader` (transactional slot fills with rollback-free pre-validation and wire-format parity with `litdata.streaming.serializers`).
- **`packer.rs`** — `RustSequencePacker` backing `SequencePacker` / `PackOp` (`wrap`, `first_fit`, `best_fit`; `homogeneity="none"|"full"`; `truncate_long`, `eos_token_id`, `pad_token_id`) with exact `to_state()` / `from_state()` checkpoint interoperability with pure Python.
- **`lanes.rs`** — 4-round SplitMix64 cycle-walking Feistel permutation (`feistel_permute`, `feistel_permute_batch`, `feistel_permute_range`, forward & inverse) supporting zero-copy in-place output and 64-bit domains.
- **`ingest.rs`** — Bounded-memory streaming, Rayon-parallel tar (`.tar`, `.tar.gz`, `.tar.zst`) and small-file ingestion into classic (zero-copy `BufWriter`) or `LDFZ01` zstd `.bin` chunks with atomic two-stage temp-file + rename commits, automatic rollback on error, and path-traversal guards.
- **`pybuf.rs`** — Safe RAII wrappers around CPython's buffer protocol (`ReadOnlyPyBuf`, `WritablePyBuf`) with dtype/format validation, overlap detection, and `Send` views for GIL-free execution.

## Building & Installing

Requires a Rust toolchain (`rustup`, stable Rust) and `maturin>=1.7,<2.0`:

```bash
pip install maturin
maturin develop --release --manifest-path rust/litdata-rs/Cargo.toml
```

To build a wheel directly:

```bash
maturin build --release --manifest-path rust/litdata-rs/Cargo.toml --out dist
pip install dist/litdata_rs-*.whl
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
| `auto` (default, or unset) | Use `_litdata_rs` automatically if installed; otherwise fall back silently to pure Python. |
| `1` / `true` / `yes` / `on` | Require `_litdata_rs`; raise a clear `ImportError` if the extension is missing. |
| `0` / `false` / `no` / `off` | Disable Rust acceleration and force the pure-Python implementation. |

## Python 3.14t Free-Threading Support

`_litdata_rs` is compiled with PyO3 `#[pymodule(gil_used = false)]` and releases the GIL on all bulk I/O, decompression, packing, permutation, and ingestion routines:

- Importing `_litdata_rs` on free-threaded CPython 3.14t (`PYTHON_GIL=0`) keeps `sys._is_gil_enabled() == False`.
- Shared caches (`ChunkCache`) use `RwLock` with fork-PID guards and poisoned-lock recovery; `RustSequencePacker` serializes per-instance state via an internal `Mutex`; `litdata._rust` uses double-checked locking during lazy extension import.
- Multi-threaded `StreamingDataLoader(backend="thread", ...)` workers execute chunk reads and zstd decompression concurrently without GIL contention.

## Verified H200 Benchmark Summary

Measured via `benchmarks/bench_rust_accel.py` comparing `LITDATA_USE_RUST=0` (pure Python) vs `LITDATA_USE_RUST=1` (`litdata-rs`) on NVIDIA H200 (Linux x86_64) across Python 3.13 (GIL) and Python 3.14t (`PYTHON_GIL=0`):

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
