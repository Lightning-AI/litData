# LDV2 storage engine (default format)

LDV2 (RFC 0001, Contracts 1–3) is the **default storage format** for `litdata.optimize()` (`format="v2"`). Legacy `.bin` + `index.json` remains supported via `format="v1"`, and `StreamingDataset` auto-detects both v1 and v2 transparently.

## 1. Quick start

```python
import litdata as ld
from litdata.ldv2 import DatasetRepo

# 1. optimize() writes LDV2 (.ld2 chunks + LDSM manifest) by default
ld.optimize(fn=my_fn, inputs=inputs, output_dir="s3://my-bucket/ds", chunk_bytes="64MB")

# 2. StreamingDataset auto-detects LDV2 (and supports column projection!)
ds = ld.StreamingDataset("s3://my-bucket/ds", columns=["id", "score"], shuffle=True)
dl = ld.StreamingDataLoader(ds, batch_size=256, num_workers=4, backend="auto")

# 3. Git-like dataset versioning & zero-rewrite sidecars
repo = DatasetRepo("s3://my-bucket/ds")
exp = repo.create_branch("exp-features")
exp.add_columns(
    score_chunk,              # writes .col.ld2 sidecars without rewriting base .ld2 chunks
    input_columns=["id"],
    max_workers=16,
)
repo.branch("main").merge("exp-features")
repo.create_tag("v1.0", ref="main")
```

To force the legacy v1 format: `ld.optimize(..., format="v1")`.

## 2. Architecture & module map

| Layer | Location | Responsibility |
| --- | --- | --- |
| **Rust engine (`_litdata_rs`)** | `rust/litdata-rs/src/ldv2/` | `.ld2`/`.col.ld2` writer & mmap/sparse reader, `BITPACK`/`LZ4`/`ZSTD` codecs, IEEE-754 + bool ZoneMaps, AES-256-GCM + HKDF-SHA256 (`KeyRing`), `LDSM`/`LDPG`/`LDSV` (Roaring) manifests, Contract 3 Range planner, fork-safe Arrow `object_store` (`s3://`, `r2://`, `gs://`, `az://`, `https://`, `memory://`, local POSIX/Windows), `NodeCache`, unconditional `check_not_fuse` |
| **Python control plane** | `src/litdata/ldv2/` | `DatasetRepo` (`repo.py`), `Branch` (`branch.py`), `Snapshot` (`snapshot.py`), 3-way DAG merge (`merge.py`), two-phase GC (`gc.py`), thread-safe leases (`leases.py`), schema/filter expressions (`types.py`), PyTree codec (`pytree_codec.py`), streaming planner/iterator (`stream.py`), CLI (`cli.py`), lazy Rust proxy (`_helpers.py`) |
| **Streaming backends** | `src/litdata/streaming/v2_backend.py`, `v1_backend.py` | Clean backend split inside `StreamingDataset`; `release_open_handles()` for Windows-safe handle cleanup |
| **URI & FUSE guard** | `src/litdata/utilities/uri.py` | Shared `_resolve_dir` routing `/teamspace/...` connections directly to `r2://`/`s3://`/`gs://` with automatic STS refresh before `expiresAt` |
| **Type stubs** | `src/litdata/_litdata_rs.pyi` | PEP 561 typed stubs for `_litdata_rs` |

## 3. Feature parity with `format="v1"`

Every `optimize()` and `StreamingDataset` workflow works natively on `format="v2"`:

- **Arbitrary Python PyTrees:** nested dicts/lists/tuples, PIL images, `torch.Tensor`, NumPy arrays, typed media (`Image`, `Jpeg`, `JpegArray`, `Audio`, `Video`, `Graph`, `Text`, `File`, …) preserved via `pytree_spec_json`.
- **Dynamic `TokensLoader(block_size)`:** slices LDV2 token chunks at any requested `block_size` (and hits the zero-copy `"tokens"` fast path when aligned).
- **Multi-node & checkpoint resume:** `use_checkpoint=True` and multi-node `optimize()` use remote staging manifests; cross-worker schema reconciliation aligns heterogeneous worker schemas cleanly.
- **Keyed lookup & updates:** `optimize(..., key_fn=...)` writes `keys/shard-*.parquet`; `ds["key"]`, `ds.get_by_key(id)`, and local `dataset_update()` work on LDV2 datasets.
- **Compression & encryption:** `compression="zstd"` / `"zstd:N"` and `encryption=` round-trip cleanly; LDV2 also supports native hardware-accelerated `AES-256-GCM` + `HKDF-SHA256` with `require_encryption=True`.
- **Dataset utilities:** `merge_datasets()` and `complete_dataset()` handle LDV2 repositories natively.

## 4. Safety & operational invariants

- **Unconditional FUSE write guard (`check_not_fuse`):** Wired across `LocalPosixStore`, `NodeCache::open`, `ldv2_write_chunk_file`, and `ldv2_ingest_image_files`. Blocks Linux `FUSE_SUPER_MAGIC` (`0x65735546`) / `FUSE_CTL` / `AUTOFS` and macOS `*fuse*` / `autofs` unconditionally — **never** bypassable by `allow_unsafe_local_fs=True` or `single_writer=True`. Pass Studio `/teamspace/...` paths through LitData so `_resolve_dir` routes straight to cloud object storage.
- **Contract 3 remote column projection:** `read_chunk_columns_remote` fetches header + tail footer (cached in `NodeCache`), plans coalesced ranges (`plan_ranges`), collapses to 1 GET at ≥70% coverage, and fetches only requested column byte spans via parallel HTTP/2 `Range:` requests otherwise.
- **`LITDATA_USE_RUST=0` compatibility:** `import litdata.ldv2` defers `require_ldv2_rs()` until an LDV2 operation is called, so pure-Python installs and `LITDATA_USE_RUST=0` v1 workflows never fail on import.

## 5. Verified 8×H200 benchmark reference (NVMe + S3, zero FUSE)

| Benchmark | Result | Comparison |
| --- | --- | --- |
| `text_4096` (4 GiB NVMe, Py3.14t `GIL=0`, `thread`, DOP=1 / 4) | **466.7k / 1,256.4k samp/s** (`1.91 / 5.15 BTok/s`, `19.6 GiB/s`) | **3.16× / 2.72×** vs v1, **5.0×–6.4× less RAM** |
| `vlm_mammoth` (4 GiB NVMe, Py3.14t `GIL=0`, `thread`, DOP=1 / 4) | **1,170.2k / 1,838.0k samp/s** (`246.9 / 387.9 GiB/s` zero-copy) | **37.8× / 21.4×** vs v1, **2.9× less RAM** |
| Sequential write (`bench_ldv2_e2e.py`, 100k×17 cols, `BP+LZ4`) | **172.4 MiB/s** (`29.8 MiB` disk) | **2.50×** vs Parquet, **32.5×** vs v1 |
| Full scan (`NONE` / `AES-256-GCM`) | **1,599.3 / 1,189.4 MiB/s** | **3.63× / 2.70×** vs unencrypted Parquet |
| 1/17 column projection (mmap) / `.col.ld2` sidecar join | **29.10M / 22.06M rows/s** | **552.5×** vs v1; **80.2×** less sidecar write I/O |
| Linux `MADV_RANDOM` cold OS I/O (265.2 MiB, 2 cols projected) | **0.75 MiB** OS `read_bytes` (`12.25 ms`, `1.34M rows/s`) | **353.6×** OS disk I/O reduction |
| Direct Remote S3 projected 3 cols (278.2 MB dataset) | **0.993 MB** cold S3 fetch → **0.049 s** warm `NodeCache` | **280.4×** less S3 egress; **16.3×** warm speedup |
| ImageNet-1.2M (146.9 GB, H200, Py3.14t `GIL=0`) | **17,088 img/s** stream · **7.85 GB** ingest peak RSS | **+35.1%** stream, **19.2×** lower ingest RSS vs v1 |
