#!/usr/bin/env python3
"""Full ImageNet-1K (1,281,167 images, 136.83 GiB, 2,320 shards) Live Cloudflare R2 Streaming Benchmark.

Benchmarks EVERY major ML dataset library & storage format across a full 1.28M-image epoch
streaming directly from live Cloudflare R2 (Cold Epoch 1, empty cache) and local NVMe
(Warm Epoch 2 / local NVMe):

  1. LitData v2 (LDV2 NONE) — Uncompressed Snapshot AnyBlob S3/R2 & StreamingDataLoader
  2. LitData v2 (LDV2 ZSTD) — ZSTD-compressed Snapshot AnyBlob S3/R2 & StreamingDataLoader
  3. LitData v2 (LDV2 LZ4)  — LZ4-compressed Snapshot AnyBlob S3/R2
  4. LitData v1             — StreamingDataLoader (.bin chunks on live R2)
  5. MosaicML MDS           — streaming.StreamingDataset(remote=s3://..., local=...)
  6. WebDataset             — 2,320 .tar shards streamed over presigned R2 HTTPS URLs
  7. DatologyAI Zephon 0.3  — Vortex & Parquet shard pipelines over live R2
  8. Lance v2               — native Rust S3/R2 dataset scanner
  9. Vortex 0.97            — native vortex.store.S3Store concurrent shard reader
 10. Parquet (PyArrow)      — S3FileSystem concurrent shard reader

Measures BOTH:
  - Part A: Raw JPEG bytes streaming (pure cloud transport + shard parsing, img/s & MiB/s)
  - Part B: Decoded 224x224 RGB training batches (1:1 PIL across every library + LitData
            FusedJPEGDecoder fast-path on Py3.13 & Py3.14t GIL=0)
  - Exact Linux /proc/net/dev RX MiB and time-to-first-batch (TTFB)

Prerequisites:
  Stage all formats onto R2 first via `benchmarks/suites/stage_imagenet1m_r2.py`.

Usage:
  python benchmarks/suites/bench_r2_image_streaming.py \
      --workers 32 --batch-size 256 --out-json /tmp/r2_imagenet1m_full.json
  # Run a subset of arms (merges cleanly into existing JSON):
  python benchmarks/suites/bench_r2_image_streaming.py \
      --only ldv2_none,ldv2_zstd,ldv2_lz4 --parts raw,decode \
      --out-json /tmp/r2_imagenet1m_full.json
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pyarrow.fs as pafs
import pyarrow.parquet as pq
from botocore.config import Config
from PIL import Image
from torch.utils.data import DataLoader

TOTAL_RAW_MIB_FULL = 140118.18  # Exact 1,281,167 ImageNet-1K train JPEGs (136.834 GiB)
TOTAL_IMAGES_FULL = 1_281_167


def _net_rx_bytes() -> int:
    total = 0
    try:
        with open("/proc/net/dev") as f:
            for line in f.readlines()[2:]:
                parts = line.split(":")
                if len(parts) != 2:
                    continue
                if parts[0].strip() == "lo":
                    continue
                total += int(parts[1].split()[0])
    except Exception:
        pass
    return total


def resolve_r2_config() -> dict[str, str]:
    sess = boto3.Session()
    creds = sess.get_credentials()
    frozen = creds.get_frozen_credentials() if creds is not None else None
    endpoint = os.environ.get("S3_ENDPOINT", "") or os.environ.get("AWS_ENDPOINT_URL", "")
    region = os.environ.get("AWS_REGION", "") or os.environ.get("AWS_DEFAULT_REGION", "") or "auto"

    cand_buckets: list[str] = []
    if os.environ.get("BENCH_R2_BUCKET"):
        cand_buckets.append(os.environ["BENCH_R2_BUCKET"])
    try:
        with open("/proc/mounts") as mf:
            for line in mf:
                if "fuse.litfs" in line and ":s3{" in line:
                    b = line.split()[0].split("}:", 1)[-1]
                    if b and b not in cand_buckets:
                        cand_buckets.append(b)
    except Exception:
        pass
    if os.environ.get("LIGHTNING_BUCKET_NAME") and os.environ["LIGHTNING_BUCKET_NAME"] not in cand_buckets:
        cand_buckets.append(os.environ["LIGHTNING_BUCKET_NAME"])
    cand_buckets.sort(key=lambda b: ("litdata" not in b, b))
    bucket = cand_buckets[0] if cand_buckets else ""

    ak = (frozen.access_key if frozen else "") or os.environ.get("AWS_ACCESS_KEY_ID", "")
    sk = (frozen.secret_key if frozen else "") or os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    tok = (frozen.token if frozen else "") or os.environ.get("AWS_SESSION_TOKEN", "")

    if not (ak and sk):
        for ek, ev in sorted(os.environ.items()):
            if not ek.startswith("bucket_credentials_"):
                continue
            try:
                d = json.loads(ev)
                cak, csk = d.get("access_key_id", ""), d.get("secret_access_key", "")
                acct = d.get("account_id", "")
                ep = d.get("endpoint") or (f"https://{acct}.r2.cloudflarestorage.com" if acct else endpoint)
                if not (cak and csk and ep):
                    continue
                cli = boto3.client(
                    "s3",
                    endpoint_url=ep,
                    aws_access_key_id=cak,
                    aws_secret_access_key=csk,
                    region_name="auto",
                    config=Config(s3={"addressing_style": "path"}),
                )
                for cb in cand_buckets:
                    try:
                        pk = f"tmp-probe-{uuid.uuid4().hex[:8]}"
                        cli.put_object(Bucket=cb, Key=pk, Body=b"ok")
                        cli.delete_object(Bucket=cb, Key=pk)
                        ak, sk, endpoint, bucket = cak, csk, ep, cb
                        break
                    except Exception:
                        continue
                if ak and sk:
                    break
            except Exception:
                pass

    if not bucket or not endpoint or not (ak and sk):
        raise RuntimeError(f"Missing R2 config (bucket={bucket!r}, endpoint={bool(endpoint)}, creds={bool(ak and sk)})")
    print(f"[r2] Resolved live R2 bucket={bucket!r} endpoint={endpoint}", flush=True)
    return {
        "bucket": bucket,
        "endpoint": endpoint,
        "region": region,
        "access_key": ak,
        "secret_key": sk,
        "session_token": tok,
    }


def _configure_r2_env(r2: dict[str, str]) -> None:
    os.environ["AWS_ACCESS_KEY_ID"] = r2["access_key"]
    os.environ["AWS_SECRET_ACCESS_KEY"] = r2["secret_key"]
    os.environ["AWS_ENDPOINT_URL"] = r2["endpoint"]
    os.environ["AWS_ENDPOINT_URL_S3"] = r2["endpoint"]
    os.environ["S3_ENDPOINT"] = r2["endpoint"]
    os.environ["S3_ENDPOINT_URL"] = r2["endpoint"]
    os.environ["AWS_DEFAULT_REGION"] = r2["region"]
    os.environ["AWS_REGION"] = r2["region"]
    os.environ["AWS_S3_ADDRESSING_STYLE"] = "path"
    os.environ["AWS_VIRTUAL_HOSTED_STYLE_REQUEST"] = "false"
    if r2["session_token"]:
        os.environ["AWS_SESSION_TOKEN"] = r2["session_token"]


def _s3_client(r2: dict[str, str]):
    kw: dict[str, Any] = {
        "endpoint_url": r2["endpoint"],
        "aws_access_key_id": r2["access_key"],
        "aws_secret_access_key": r2["secret_key"],
        "region_name": r2["region"],
        "config": Config(s3={"addressing_style": "path"}, max_pool_connections=128),
    }
    if r2["session_token"]:
        kw["aws_session_token"] = r2["session_token"]
    return boto3.client("s3", **kw)


def _ldv2_storage_opts(r2: dict[str, str]) -> dict[str, str]:
    opts = {
        "endpoint": r2["endpoint"],
        "aws_access_key_id": r2["access_key"],
        "aws_secret_access_key": r2["secret_key"],
        "region": r2["region"],
        "virtual_hosted_style_request": "false",
    }
    if r2["session_token"]:
        opts["aws_session_token"] = r2["session_token"]
    return opts


def _boto_storage_opts(r2: dict[str, str]) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "endpoint_url": r2["endpoint"],
        "aws_access_key_id": r2["access_key"],
        "aws_secret_access_key": r2["secret_key"],
        "region_name": r2["region"],
    }
    if r2["session_token"]:
        opts["aws_session_token"] = r2["session_token"]
    return opts


def _decode_pil_224(jpeg_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB").resize((224, 224), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _collate_raw(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def _wds_map_raw(sample):
    jpg, cls_b = sample
    return jpg, int(cls_b.decode("ascii"))


def _wds_map_pil(sample):
    jpg, cls_b = sample
    return _decode_pil_224(jpg), int(cls_b.decode("ascii"))


try:
    from litdata.streaming.decoders import FusedJPEGDecoder as _FusedJPEGDecoder
    from litdata.streaming.serializers import Serializer as _LDSerializer

    class _V1ImageSerializer(_LDSerializer):
        def __init__(self, decode_mode: str | None = None):
            super().__init__()
            self._decode_mode = decode_mode

        def can_serialize(self, item):
            return False

        def serialize(self, item):
            return item, None

        def deserialize(self, data):
            raw = bytes(data)
            return _decode_pil_224(raw) if self._decode_mode == "pil" else raw
except ImportError:
    _V1ImageSerializer = None  # type: ignore[assignment]


def _make_v1_serializers(decode: str | None):
    if decode == "fused":
        return {"jpeg": _FusedJPEGDecoder(224, mode="rrc")}
    if decode is None:
        from litdata.streaming.serializers import BytesSerializer

        return {"jpeg": BytesSerializer()}
    return {"jpeg": _V1ImageSerializer(decode)}


class _MDSImgDataset:
    """Picklable top-level factory wrapper for MosaicML StreamingDataset."""

    @staticmethod
    def create(remote_uri: str, local_dir: Path, batch_size: int, decode: str | None):
        return _MDSImageNetDataset(
            remote=remote_uri,
            local=str(local_dir),
            shuffle=False,
            batch_size=batch_size,
            predownload=max(batch_size * 8, 2048),
            cache_limit="200gb",
            decode_mode=decode,
        )


try:
    import streaming as _mosaic_streaming

    class _MDSImageNetDataset(_mosaic_streaming.StreamingDataset):
        def __init__(self, *args, decode_mode: str | None = None, **kwargs):
            super().__init__(*args, **kwargs)
            self._decode_mode = decode_mode

        def __getitem__(self, idx):
            item = super().__getitem__(idx)
            jpg = item["jpeg"]
            lbl = int(item["label"])
            if self._decode_mode == "pil":
                return _decode_pil_224(jpg), lbl
            return jpg, lbl
except ImportError:
    _MDSImageNetDataset = None  # type: ignore[assignment]


def _decode_batch_pil(jpegs: list[bytes], pool: ThreadPoolExecutor) -> np.ndarray:
    arrs = list(pool.map(_decode_pil_224, jpegs))
    return np.stack(arrs, axis=0)


def _decode_batch_fused(jpegs: list[bytes], decoders: list[Any], pool: ThreadPoolExecutor) -> np.ndarray:
    n = len(jpegs)
    out = np.empty((n, 224, 224, 3), dtype=np.uint8)

    def _work(idx: int) -> None:
        dec = decoders[idx % len(decoders)]
        res = dec(jpegs[idx])
        out[idx] = res.numpy() if hasattr(res, "numpy") else np.asarray(res)

    list(pool.map(_work, range(n)))
    return out


def _save_results(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(out_path)


def _measure(
    name: str,
    phase: str,
    fn: Callable[[], tuple[int, int, float]],
) -> dict[str, Any]:
    """Runs `fn()` -> `(n_images, total_jpeg_bytes, ttfb_ms)` and reports throughput & RX MiB."""
    gc.collect()
    rx0 = _net_rx_bytes()
    t0 = time.perf_counter()
    try:
        n_imgs, total_bytes, ttfb_ms = fn()
        dt = time.perf_counter() - t0
        rx1 = _net_rx_bytes()
        rx_mib = max(0.0, (rx1 - rx0) / (1024**2))
        raw_mib = (total_bytes / (1024**2)) if total_bytes > 0 else (TOTAL_RAW_MIB_FULL * (n_imgs / TOTAL_IMAGES_FULL))
        img_s = n_imgs / max(dt, 1e-6)
        mib_s = raw_mib / max(dt, 1e-6)
        row = {
            "library": name,
            "phase": phase,
            "images": int(n_imgs),
            "raw_mib": round(raw_mib, 2),
            "time_s": round(dt, 3),
            "img_s": round(img_s, 1),
            "mib_s": round(mib_s, 2),
            "ttfb_ms": round(ttfb_ms, 1),
            "rx_mib": round(rx_mib, 2),
            "error": None,
        }
        print(
            f"  {phase:9s} {name:38s} {img_s:8.1f} img/s ({mib_s:7.1f} MiB/s) "
            f"| TTFB: {ttfb_ms:7.1f} ms | RX: {rx_mib:8.1f} MiB | t={dt:6.1f}s (n={n_imgs:,})",
            flush=True,
        )
        return row
    except Exception as e:
        dt = time.perf_counter() - t0
        err = f"{type(e).__name__}: {e}"
        print(f"  [ERR] {phase:9s} {name}: {err}", flush=True)
        return {
            "library": name,
            "phase": phase,
            "images": 0,
            "raw_mib": 0.0,
            "time_s": round(dt, 3),
            "img_s": 0.0,
            "mib_s": 0.0,
            "ttfb_ms": 0.0,
            "rx_mib": 0.0,
            "error": err,
        }


# ---------------------------------------------------------------------------
# Individual Library Readers (Full ImageNet-1K: 1,281,167 images = 136.83 GiB)
# ---------------------------------------------------------------------------


def _run_ldv2_snapshot(
    uri: str,
    storage_opts: dict[str, str] | None,
    batch_size: int,
    prefetch_chunks: int | None,
    decode: str | None,
    decode_workers: int,
    max_images: int | None,
) -> tuple[int, int, float]:
    import torch

    from litdata.ldv2 import DatasetRepo
    from litdata.streaming.decoders import FusedJPEGDecoder

    t0 = time.perf_counter()
    repo = DatasetRepo(uri, storage_options=storage_opts or {})
    snap = repo.branch("main").snapshot()
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    pool = ThreadPoolExecutor(max_workers=decode_workers) if decode == "pil" else None
    fused_dec = FusedJPEGDecoder(224, mode="rrc") if decode == "fused" else None
    fused_buf: torch.Tensor | None = None
    try:
        for batch in snap.iter_batches(
            columns=["jpeg", "label"],
            prefetch=prefetch_chunks,
        ):
            jpegs = batch["jpeg"]
            if isinstance(jpegs, np.ndarray):
                jpegs = jpegs.tolist()
            n_b = len(jpegs)
            if decode == "pil":
                assert pool is not None
                _ = _decode_batch_pil(jpegs, pool)
            elif decode == "fused":
                assert fused_dec is not None
                if fused_buf is None or fused_buf.shape[0] < n_b:
                    fused_buf = torch.empty((n_b, 224, 224, 3), dtype=torch.uint8)
                fused_dec.decode_batch_into(jpegs, fused_buf[:n_b], num_threads=decode_workers)
            if ttfb_ms == 0.0:
                ttfb_ms = (time.perf_counter() - t0) * 1000.0
            n_seen += n_b
            n_bytes += sum(len(x) for x in jpegs)
            if max_images and n_seen >= max_images:
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return n_seen, n_bytes, ttfb_ms


def _run_ldv2_streaming_dl(
    uri: str,
    storage_opts: dict[str, Any],
    cache_dir: Path,
    workers: int,
    batch_size: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    import litdata

    t0 = time.perf_counter()
    sers = _make_v1_serializers(decode)
    ds = litdata.StreamingDataset(
        uri,
        cache_dir=str(cache_dir),
        max_cache_size="200GB",
        shuffle=False,
        storage_options=storage_opts,
        serializers=sers,
    )
    dl = litdata.StreamingDataLoader(
        ds,
        batch_size=batch_size,
        num_workers=workers,
    )
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    for batch in dl:
        if ttfb_ms == 0.0:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        imgs = batch["jpeg"] if isinstance(batch, dict) else batch[0]
        if decode is None:
            n_seen += len(imgs)
            n_bytes += sum(len(x) for x in imgs)
        else:
            n_seen += len(imgs)
        if max_images and n_seen >= max_images:
            break
    return n_seen, n_bytes, ttfb_ms


def _run_litdata_v1_dl(
    uri: str,
    storage_opts: dict[str, Any],
    cache_dir: Path,
    workers: int,
    batch_size: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    import litdata

    t0 = time.perf_counter()
    sers = _make_v1_serializers(decode)

    ds = litdata.StreamingDataset(
        uri,
        cache_dir=str(cache_dir),
        max_cache_size="200GB",
        shuffle=False,
        storage_options=storage_opts,
        serializers=sers,
    )
    dl = litdata.StreamingDataLoader(
        ds,
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=_collate_raw if decode is None else None,
    )
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    for imgs, _lbls in dl:
        if ttfb_ms == 0.0:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        if decode is None:
            n_seen += len(imgs)
            n_bytes += sum(len(x) for x in imgs)
        else:
            n_seen += len(imgs)
        if max_images and n_seen >= max_images:
            break
    return n_seen, n_bytes, ttfb_ms


def _run_mds(
    remote_uri: str,
    local_dir: Path,
    workers: int,
    batch_size: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    from streaming.base.util import clean_stale_shared_memory

    clean_stale_shared_memory()
    t0 = time.perf_counter()
    ds = _MDSImgDataset.create(remote_uri, local_dir, batch_size, decode)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=_collate_raw if decode is None else None,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    for imgs, _lbls in dl:
        if ttfb_ms == 0.0:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        if decode is None:
            n_seen += len(imgs)
            n_bytes += sum(len(x) for x in imgs)
        else:
            n_seen += len(imgs)
        if max_images and n_seen >= max_images:
            break
    return n_seen, n_bytes, ttfb_ms


def _run_webdataset(
    r2: dict[str, str],
    prefix: str,
    cache_dir: Path,
    workers: int,
    batch_size: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    import webdataset as wds

    t0 = time.perf_counter()
    s3 = _s3_client(r2)
    manifest = json.loads(s3.get_object(Bucket=r2["bucket"], Key=f"{prefix}/manifest.json")["Body"].read())
    urls = [
        s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": r2["bucket"], "Key": f"{prefix}/{sh}"},
            ExpiresIn=14400,
        )
        for sh in manifest["shards"]
    ]
    cache_dir.mkdir(parents=True, exist_ok=True)

    ds = (
        wds.WebDataset(urls, shardshuffle=False, cache_dir=str(cache_dir), empty_check=False)
        .to_tuple("jpg", "cls")
        .map(_wds_map_pil if decode == "pil" else _wds_map_raw)
        .batched(batch_size)
    )
    dl = wds.WebLoader(ds, batch_size=None, num_workers=workers)
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    for imgs, _lbls in dl:
        if ttfb_ms == 0.0:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        if decode is None:
            n_seen += len(imgs)
            n_bytes += sum(len(x) for x in imgs)
        else:
            n_seen += len(imgs)
        if max_images and n_seen >= max_images:
            break
    return n_seen, n_bytes, ttfb_ms


def _run_zephon(
    path: str,
    fmt: str,
    workers: int,
    batch_size: int,
    decode: str | None,
    cache_dir: Path | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    from zephon import Dataset, MixtureSpec, Pipeline, StaticMixtureWorkSource
    from zephon.io import CacheOptions, StoreOptions

    os.environ["ZEPHON_CATALOG_DIR"] = "/cache/zephon-catalog"
    Path("/cache/zephon-catalog").mkdir(parents=True, exist_ok=True)
    opt_kw: dict[str, Any] = {"runner": "threads", "max_workers": workers}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        opt_kw["io_options"] = StoreOptions(
            cache=CacheOptions(enabled=True, root=str(cache_dir), limit_bytes=200 * 1024**3)
        )

    t0 = time.perf_counter()
    ds = Dataset.from_path("imagenet", path, fmt=fmt)
    ws = StaticMixtureWorkSource(
        datasets=[ds],
        mixture=MixtureSpec({"imagenet": 1.0}),
        seed=42,
        chunk_size=16384,
        stop_after_passes=1,
    )
    pipe = Pipeline(ws).fetch_parallelism(workers).batch(microbatch_size=batch_size).options(**opt_kw)

    pool = ThreadPoolExecutor(max_workers=workers) if decode == "pil" else None
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    target_n = max_images or TOTAL_IMAGES_FULL
    try:
        for batch in pipe:
            if hasattr(batch, "records"):
                jpegs = [r.payload["jpeg"] for r in batch.records]
            elif isinstance(batch, dict):
                jpegs = batch["jpeg"]
            elif hasattr(batch, "columns"):
                jpegs = batch.columns["jpeg"]
            elif hasattr(batch, "to_dict"):
                jpegs = batch.to_dict()["jpeg"]
            else:
                jpegs = [r["jpeg"] for r in batch]
            if hasattr(jpegs, "to_pylist"):
                jpegs = jpegs.to_pylist()
            if decode == "pil":
                assert pool is not None
                _ = _decode_batch_pil(jpegs, pool)
            if ttfb_ms == 0.0:
                ttfb_ms = (time.perf_counter() - t0) * 1000.0
            n_seen += len(jpegs)
            n_bytes += sum(len(x) for x in jpegs)
            if n_seen >= target_n:
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        pipe.close()
    return n_seen, n_bytes, ttfb_ms


def _run_lance(
    uri: str,
    storage_opts: dict[str, str] | None,
    workers: int,
    batch_size: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    import lance

    t0 = time.perf_counter()
    ds = lance.dataset(uri, storage_options=storage_opts) if storage_opts else lance.dataset(uri)
    pool = ThreadPoolExecutor(max_workers=workers) if decode == "pil" else None
    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    try:
        try:
            batches = ds.to_batches(
                columns=["jpeg", "label"],
                batch_size=batch_size,
                batch_readahead=max(16, workers),
                fragment_readahead=max(16, workers),
            )
        except TypeError:
            batches = ds.to_batches(
                columns=["jpeg", "label"],
                batch_size=batch_size,
                batch_readahead=max(16, workers),
            )
        for rb in batches:
            jpegs = rb.column(0).to_pylist()
            if decode == "pil":
                assert pool is not None
                _ = _decode_batch_pil(jpegs, pool)
            if ttfb_ms == 0.0:
                ttfb_ms = (time.perf_counter() - t0) * 1000.0
            n_seen += len(jpegs)
            n_bytes += sum(len(x) for x in jpegs)
            if max_images and n_seen >= max_images:
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return n_seen, n_bytes, ttfb_ms


def _run_vortex(
    r2: dict[str, str] | None,
    prefix_or_dir: str,
    workers: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    import vortex
    import vortex.store as vs

    t0 = time.perf_counter()
    if r2 is not None:
        s3 = _s3_client(r2)
        keys: list[str] = []
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=r2["bucket"], Prefix=prefix_or_dir + "/"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".vortex"):
                    keys.append(obj["Key"])
        keys.sort()
        vstore = vs.S3Store(
            bucket=r2["bucket"],
            endpoint=r2["endpoint"],
            access_key_id=r2["access_key"],
            secret_access_key=r2["secret_key"],
            region=r2["region"],
            virtual_hosted_style_request=False,
        )
    else:
        keys = sorted(str(p) for p in Path(prefix_or_dir).glob("*.vortex"))
        vstore = None

    def _read_shard(k: str) -> tuple[int, int]:
        vf = vortex.open(k, store=vstore) if vstore is not None else vortex.open(k)
        tbl = vf.scan(projection=["jpeg", "label"]).read_all().to_arrow_table()
        jpegs = tbl.column("jpeg").to_pylist()
        if decode == "pil":
            for j in jpegs:
                _decode_pil_224(j)
        return len(jpegs), sum(len(x) for x in jpegs)

    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    from collections import deque as _deque

    ex = ThreadPoolExecutor(max_workers=workers)
    inflight: _deque = _deque()
    try:
        for k in keys:
            inflight.append(ex.submit(_read_shard, k))
            if len(inflight) >= workers:
                cnt, nb = inflight.popleft().result()
                if ttfb_ms == 0.0:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                n_seen += cnt
                n_bytes += nb
                if max_images and n_seen >= max_images:
                    break
        else:
            while inflight:
                cnt, nb = inflight.popleft().result()
                if ttfb_ms == 0.0:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                n_seen += cnt
                n_bytes += nb
                if max_images and n_seen >= max_images:
                    break
    finally:
        ex.shutdown(wait=not bool(max_images), cancel_futures=True)
    return n_seen, n_bytes, ttfb_ms


def _run_parquet(
    r2: dict[str, str] | None,
    prefix_or_dir: str,
    workers: int,
    decode: str | None,
    max_images: int | None,
) -> tuple[int, int, float]:
    t0 = time.perf_counter()
    if r2 is not None:
        s3 = _s3_client(r2)
        keys: list[str] = []
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=r2["bucket"], Prefix=prefix_or_dir + "/"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".parquet"):
                    keys.append(f"{r2['bucket']}/{obj['Key']}")
        keys.sort()
        ep = r2["endpoint"]
        scheme = "http" if ep.startswith("http://") else "https"
        ep_host = ep.removeprefix("https://").removeprefix("http://").rstrip("/")
        fs = pafs.S3FileSystem(
            access_key=r2["access_key"],
            secret_key=r2["secret_key"],
            endpoint_override=ep_host,
            scheme=scheme,
            region=r2["region"],
            force_virtual_addressing=False,
        )
    else:
        keys = sorted(str(p) for p in Path(prefix_or_dir).glob("*.parquet"))
        fs = None

    def _read_shard(k: str) -> tuple[int, int]:
        tbl = pq.read_table(k, columns=["jpeg", "label"], filesystem=fs, use_threads=False)
        jpegs = tbl.column("jpeg").to_pylist()
        if decode == "pil":
            for j in jpegs:
                _decode_pil_224(j)
        return len(jpegs), sum(len(x) for x in jpegs)

    ttfb_ms = 0.0
    n_seen = 0
    n_bytes = 0
    from collections import deque as _deque

    ex = ThreadPoolExecutor(max_workers=workers)
    inflight: _deque = _deque()
    try:
        for k in keys:
            inflight.append(ex.submit(_read_shard, k))
            if len(inflight) >= workers:
                cnt, nb = inflight.popleft().result()
                if ttfb_ms == 0.0:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                n_seen += cnt
                n_bytes += nb
                if max_images and n_seen >= max_images:
                    break
        else:
            while inflight:
                cnt, nb = inflight.popleft().result()
                if ttfb_ms == 0.0:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                n_seen += cnt
                n_bytes += nb
                if max_images and n_seen >= max_images:
                    break
    finally:
        ex.shutdown(wait=not bool(max_images), cancel_futures=True)
    return n_seen, n_bytes, ttfb_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Full ImageNet-1K (1.28M imgs) Live Cloudflare R2 Benchmark")
    ap.add_argument("--formats-prefix", default="imagenet-1m/formats")
    ap.add_argument("--v1-prefix", default="imagenet-1m/optimized/train")
    ap.add_argument("--local-formats", default="/cache/imagenet-1m-formats")
    ap.add_argument("--cache-root", default="/cache/bench-r2-imagenet-cache")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument(
        "--prefetch-chunks", type=int, default=None, help="Override LDV2 prefetch (default: LDV2 built-in auto)"
    )
    ap.add_argument(
        "--max-images", type=int, default=None, help="Optional cap for quick smoke test; omit for full 1,281,167"
    )
    ap.add_argument(
        "--only",
        default="ldv2_none,ldv2_zstd,ldv2_lz4,ldv2_dl,litdata_v1,mds,webdataset,zephon_vortex,zephon_parquet,lance,vortex,parquet",
        help="Comma-separated arms to run",
    )
    ap.add_argument("--parts", default="raw,decode", help="Comma-separated parts: raw, decode")
    ap.add_argument("--out-json", default="/tmp/r2_imagenet1m_full.json")
    args = ap.parse_args()

    r2 = resolve_r2_config()
    _configure_r2_env(r2)
    bucket = r2["bucket"]
    fp = args.formats_prefix.strip("/")
    v1p = args.v1_prefix.strip("/")
    cache_root = Path(args.cache_root)
    local_fmts = Path(args.local_formats)
    out_path = Path(args.out_json)

    # Load existing JSON if present so partial/multi-host runs merge cleanly
    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {
            "dataset": "ImageNet-1K train (full)"
            if not args.max_images
            else f"ImageNet-1K train (cap={args.max_images})",
            "total_images": args.max_images or TOTAL_IMAGES_FULL,
            "total_raw_mib": round(
                TOTAL_RAW_MIB_FULL * ((args.max_images or TOTAL_IMAGES_FULL) / TOTAL_IMAGES_FULL), 2
            ),
            "workers": args.workers,
            "batch_size": args.batch_size,
            "bucket": bucket,
            "python": sys.version.split()[0],
            "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
            "raw_jpeg": [],
            "decoded_224": [],
        }

    def _upsert(section: str, row: dict[str, Any]) -> None:
        arr = payload[section]
        arr[:] = [r for r in arr if not (r["library"] == row["library"] and r["phase"] == row["phase"])]
        arr.append(row)
        _save_results(out_path, payload)

    arms = {a.strip().lower() for a in args.only.split(",") if a.strip()}
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    ldv2_opts = _ldv2_storage_opts(r2)
    boto_opts = _boto_storage_opts(r2)
    lance_opts = {
        "aws_endpoint": r2["endpoint"],
        "aws_access_key_id": r2["access_key"],
        "aws_secret_access_key": r2["secret_key"],
        "aws_region": r2["region"],
        "aws_virtual_hosted_style_request": "false",
    }

    py_tag = "Py3.14t" if not getattr(sys, "_is_gil_enabled", lambda: True)() else "Py3.13"

    # =========================================================================
    # PART A: FULL-EPOCH RAW JPEG STREAMING (COLD R2 -> WARM NVMe)
    # =========================================================================
    if "raw" in parts:
        print(
            f"\n=== PART A: FULL IMAGENET-1K RAW JPEG STREAMING ({py_tag}, w={args.workers}, bs={args.batch_size}) ===",
            flush=True,
        )

        if "ldv2_none" in arms:
            _upsert(
                "raw_jpeg",
                _measure(
                    "LitData v2 (Snapshot AnyBlob)",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        None,
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2/refs/branches/main").exists():
                _upsert(
                    "raw_jpeg",
                    _measure(
                        "LitData v2 (Snapshot AnyBlob)",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            None,
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )

        if "ldv2_zstd" in arms:
            _upsert(
                "raw_jpeg",
                _measure(
                    "LitData v2 ZSTD (Snapshot AnyBlob)",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2_zstd",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        None,
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2_zstd/refs/branches/main").exists():
                _upsert(
                    "raw_jpeg",
                    _measure(
                        "LitData v2 ZSTD (Snapshot AnyBlob)",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2_zstd"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            None,
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )

        if "ldv2_lz4" in arms:
            _upsert(
                "raw_jpeg",
                _measure(
                    "LitData v2 LZ4 (Snapshot AnyBlob)",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2_lz4",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        None,
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2_lz4/refs/branches/main").exists():
                _upsert(
                    "raw_jpeg",
                    _measure(
                        "LitData v2 LZ4 (Snapshot AnyBlob)",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2_lz4"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            None,
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )

        if "ldv2_dl" in arms:
            cdir = cache_root / "ldv2_dl_raw"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "raw_jpeg",
                _measure(
                    f"LitData v2 (StreamingDL {py_tag})",
                    "COLD_R2",
                    lambda: _run_ldv2_streaming_dl(
                        f"s3://{bucket}/{fp}/ldv2",
                        boto_opts,
                        cdir,
                        args.workers,
                        args.batch_size,
                        None,
                        args.max_images,
                    ),
                ),
            )
            _upsert(
                "raw_jpeg",
                _measure(
                    f"LitData v2 (StreamingDL {py_tag})",
                    "WARM_NVME",
                    lambda: _run_ldv2_streaming_dl(
                        f"s3://{bucket}/{fp}/ldv2",
                        boto_opts,
                        cdir,
                        args.workers,
                        args.batch_size,
                        None,
                        args.max_images,
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "litdata_v1" in arms:
            cdir = cache_root / "v1_raw"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "raw_jpeg",
                _measure(
                    f"LitData v1 (StreamingDL {py_tag})",
                    "COLD_R2",
                    lambda: _run_litdata_v1_dl(
                        f"s3://{bucket}/{v1p}", boto_opts, cdir, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            _upsert(
                "raw_jpeg",
                _measure(
                    f"LitData v1 (StreamingDL {py_tag})",
                    "WARM_NVME",
                    lambda: _run_litdata_v1_dl(
                        f"s3://{bucket}/{v1p}", boto_opts, cdir, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "mds" in arms:
            cdir = cache_root / "mds_raw"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "raw_jpeg",
                _measure(
                    "MosaicML MDS",
                    "COLD_R2",
                    lambda: _run_mds(
                        f"s3://{bucket}/{fp}/mds", cdir, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            _upsert(
                "raw_jpeg",
                _measure(
                    "MosaicML MDS",
                    "WARM_NVME",
                    lambda: _run_mds(
                        f"s3://{bucket}/{fp}/mds", cdir, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "webdataset" in arms:
            cdir = cache_root / "wds_raw"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "raw_jpeg",
                _measure(
                    "WebDataset (R2 HTTPS)",
                    "COLD_R2",
                    lambda: _run_webdataset(
                        r2, f"{fp}/webdataset", cdir, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            _upsert(
                "raw_jpeg",
                _measure(
                    "WebDataset (R2 HTTPS)",
                    "WARM_NVME",
                    lambda: _run_webdataset(
                        r2, f"{fp}/webdataset", cdir, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "zephon_vortex" in arms:
            cdir = cache_root / "zephon_vx_raw"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "raw_jpeg",
                _measure(
                    "Zephon 0.3 [Vortex R2]",
                    "COLD_R2",
                    lambda: _run_zephon(
                        f"s3://{bucket}/{fp}/vortex",
                        "vortex",
                        args.workers,
                        args.batch_size,
                        None,
                        cdir,
                        args.max_images,
                    ),
                ),
            )
            _upsert(
                "raw_jpeg",
                _measure(
                    "Zephon 0.3 [Vortex R2]",
                    "WARM_NVME",
                    lambda: _run_zephon(
                        f"s3://{bucket}/{fp}/vortex",
                        "vortex",
                        args.workers,
                        args.batch_size,
                        None,
                        cdir,
                        args.max_images,
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "zephon_parquet" in arms:
            cdir = cache_root / "zephon_pq_raw"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "raw_jpeg",
                _measure(
                    "Zephon 0.3 [Parquet R2]",
                    "COLD_R2",
                    lambda: _run_zephon(
                        f"s3://{bucket}/{fp}/parquet",
                        "parquet",
                        args.workers,
                        args.batch_size,
                        None,
                        cdir,
                        args.max_images,
                    ),
                ),
            )
            _upsert(
                "raw_jpeg",
                _measure(
                    "Zephon 0.3 [Parquet R2]",
                    "WARM_NVME",
                    lambda: _run_zephon(
                        f"s3://{bucket}/{fp}/parquet",
                        "parquet",
                        args.workers,
                        args.batch_size,
                        None,
                        cdir,
                        args.max_images,
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "lance" in arms:
            _upsert(
                "raw_jpeg",
                _measure(
                    "Lance v2 (R2)",
                    "COLD_R2",
                    lambda: _run_lance(
                        f"s3://{bucket}/{fp}/lance", lance_opts, args.workers, args.batch_size, None, args.max_images
                    ),
                ),
            )
            if (local_fmts / "lance/_versions").exists():
                _upsert(
                    "raw_jpeg",
                    _measure(
                        "Lance v2 (R2)",
                        "WARM_NVME",
                        lambda: _run_lance(
                            str(local_fmts / "lance"), None, args.workers, args.batch_size, None, args.max_images
                        ),
                    ),
                )

        if "vortex" in arms:
            _upsert(
                "raw_jpeg",
                _measure(
                    "Vortex 0.97 (S3Store R2)",
                    "COLD_R2",
                    lambda: _run_vortex(r2, f"{fp}/vortex", args.workers, None, args.max_images),
                ),
            )

        if "parquet" in arms:
            _upsert(
                "raw_jpeg",
                _measure(
                    "Parquet (PyArrow S3/R2)",
                    "COLD_R2",
                    lambda: _run_parquet(r2, f"{fp}/parquet", args.workers, None, args.max_images),
                ),
            )

    # =========================================================================
    # PART B: FULL-EPOCH DECODED 224x224 RGB TRAINING STREAM (COLD R2 -> WARM NVMe)
    # =========================================================================
    if "decode" in parts:
        print(
            f"\n=== PART B: FULL IMAGENET-1K DECODED 224x224 TRAINING ({py_tag}, w={args.workers}, bs={args.batch_size}) ===",
            flush=True,
        )

        if "ldv2_none" in arms:
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v2 (FusedJPEG {py_tag})",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        "fused",
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2/refs/branches/main").exists():
                _upsert(
                    "decoded_224",
                    _measure(
                        f"LitData v2 (FusedJPEG {py_tag})",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            "fused",
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v2 (PIL 224x224 {py_tag})",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        "pil",
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2/refs/branches/main").exists():
                _upsert(
                    "decoded_224",
                    _measure(
                        f"LitData v2 (PIL 224x224 {py_tag})",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            "pil",
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )

        if "ldv2_zstd" in arms:
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v2 ZSTD (FusedJPEG {py_tag})",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2_zstd",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        "fused",
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2_zstd/refs/branches/main").exists():
                _upsert(
                    "decoded_224",
                    _measure(
                        f"LitData v2 ZSTD (FusedJPEG {py_tag})",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2_zstd"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            "fused",
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )

        if "ldv2_lz4" in arms:
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v2 LZ4 (FusedJPEG {py_tag})",
                    "COLD_R2",
                    lambda: _run_ldv2_snapshot(
                        f"s3://{bucket}/{fp}/ldv2_lz4",
                        ldv2_opts,
                        args.batch_size,
                        args.prefetch_chunks,
                        "fused",
                        args.workers,
                        args.max_images,
                    ),
                ),
            )
            if (local_fmts / "ldv2_lz4/refs/branches/main").exists():
                _upsert(
                    "decoded_224",
                    _measure(
                        f"LitData v2 LZ4 (FusedJPEG {py_tag})",
                        "WARM_NVME",
                        lambda: _run_ldv2_snapshot(
                            str(local_fmts / "ldv2_lz4"),
                            None,
                            args.batch_size,
                            args.prefetch_chunks,
                            "fused",
                            args.workers,
                            args.max_images,
                        ),
                    ),
                )

        if "ldv2_dl" in arms:
            cdir = cache_root / "ldv2_dl_fused"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v2 (StreamingDL FusedJPEG {py_tag})",
                    "COLD_R2",
                    lambda: _run_ldv2_streaming_dl(
                        f"s3://{bucket}/{fp}/ldv2",
                        boto_opts,
                        cdir,
                        args.workers,
                        args.batch_size,
                        "fused",
                        args.max_images,
                    ),
                ),
            )
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v2 (StreamingDL FusedJPEG {py_tag})",
                    "WARM_NVME",
                    lambda: _run_ldv2_streaming_dl(
                        f"s3://{bucket}/{fp}/ldv2",
                        boto_opts,
                        cdir,
                        args.workers,
                        args.batch_size,
                        "fused",
                        args.max_images,
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "litdata_v1" in arms:
            cdir = cache_root / "v1_fused"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v1 (FusedJPEG {py_tag})",
                    "COLD_R2",
                    lambda: _run_litdata_v1_dl(
                        f"s3://{bucket}/{v1p}", boto_opts, cdir, args.workers, args.batch_size, "fused", args.max_images
                    ),
                ),
            )
            _upsert(
                "decoded_224",
                _measure(
                    f"LitData v1 (FusedJPEG {py_tag})",
                    "WARM_NVME",
                    lambda: _run_litdata_v1_dl(
                        f"s3://{bucket}/{v1p}", boto_opts, cdir, args.workers, args.batch_size, "fused", args.max_images
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "mds" in arms:
            cdir = cache_root / "mds_pil"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "decoded_224",
                _measure(
                    "MosaicML MDS (PIL 224x224)",
                    "COLD_R2",
                    lambda: _run_mds(
                        f"s3://{bucket}/{fp}/mds", cdir, args.workers, args.batch_size, "pil", args.max_images
                    ),
                ),
            )
            _upsert(
                "decoded_224",
                _measure(
                    "MosaicML MDS (PIL 224x224)",
                    "WARM_NVME",
                    lambda: _run_mds(
                        f"s3://{bucket}/{fp}/mds", cdir, args.workers, args.batch_size, "pil", args.max_images
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "webdataset" in arms:
            cdir = cache_root / "wds_pil"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "decoded_224",
                _measure(
                    "WebDataset (PIL 224x224)",
                    "COLD_R2",
                    lambda: _run_webdataset(
                        r2, f"{fp}/webdataset", cdir, args.workers, args.batch_size, "pil", args.max_images
                    ),
                ),
            )
            _upsert(
                "decoded_224",
                _measure(
                    "WebDataset (PIL 224x224)",
                    "WARM_NVME",
                    lambda: _run_webdataset(
                        r2, f"{fp}/webdataset", cdir, args.workers, args.batch_size, "pil", args.max_images
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "zephon_vortex" in arms:
            cdir = cache_root / "zephon_vx_pil"
            shutil.rmtree(cdir, ignore_errors=True)
            _upsert(
                "decoded_224",
                _measure(
                    "Zephon 0.3 [Vortex PIL 224]",
                    "COLD_R2",
                    lambda: _run_zephon(
                        f"s3://{bucket}/{fp}/vortex",
                        "vortex",
                        args.workers,
                        args.batch_size,
                        "pil",
                        cdir,
                        args.max_images,
                    ),
                ),
            )
            _upsert(
                "decoded_224",
                _measure(
                    "Zephon 0.3 [Vortex PIL 224]",
                    "WARM_NVME",
                    lambda: _run_zephon(
                        f"s3://{bucket}/{fp}/vortex",
                        "vortex",
                        args.workers,
                        args.batch_size,
                        "pil",
                        cdir,
                        args.max_images,
                    ),
                ),
            )
            shutil.rmtree(cdir, ignore_errors=True)

        if "lance" in arms:
            _upsert(
                "decoded_224",
                _measure(
                    "Lance v2 (PIL 224x224)",
                    "COLD_R2",
                    lambda: _run_lance(
                        f"s3://{bucket}/{fp}/lance", lance_opts, args.workers, args.batch_size, "pil", args.max_images
                    ),
                ),
            )

        if "vortex" in arms:
            _upsert(
                "decoded_224",
                _measure(
                    "Vortex 0.97 (PIL 224x224)",
                    "COLD_R2",
                    lambda: _run_vortex(r2, f"{fp}/vortex", args.workers, "pil", args.max_images),
                ),
            )

        if "parquet" in arms:
            _upsert(
                "decoded_224",
                _measure(
                    "Parquet (PyArrow PIL 224)",
                    "COLD_R2",
                    lambda: _run_parquet(r2, f"{fp}/parquet", args.workers, "pil", args.max_images),
                ),
            )

    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
