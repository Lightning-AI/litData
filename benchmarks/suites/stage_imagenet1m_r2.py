#!/usr/bin/env python3
"""Stage the ENTIRE ImageNet-1K train dataset (1,281,167 images, 136.83 GiB, 2,320 shards)
from Cloudflare R2 LitData v1 chunks into all competitive ML dataset formats on R2:

  Source (already on R2):
    s3://<bucket>/imagenet-1m/optimized/train/   (LitData v1, 2,320 x 64 MiB chunks)

  Targets staged on R2:
    s3://<bucket>/imagenet-1m/formats/ldv2/        (LitData v2 DatasetRepo, ~2,320 x 64 MiB .ld2)
    s3://<bucket>/imagenet-1m/formats/mds/         (MosaicML MDS, ~2,320 x 64 MiB .mds + index.json)
    s3://<bucket>/imagenet-1m/formats/webdataset/  (WebDataset, 2,320 x 64 MiB .tar + manifest.json)
    s3://<bucket>/imagenet-1m/formats/parquet/     (Apache Parquet, 2,320 x 64 MiB .parquet)
    s3://<bucket>/imagenet-1m/formats/vortex/      (Vortex 0.97, 2,320 x 64 MiB .vortex)
    s3://<bucket>/imagenet-1m/formats/lance/       (Lance v2, ~2,320 x 64 MiB fragments)

Zero JPEG re-encoding: extracts bit-identical raw JPEG bytes + int64 class labels directly
from the source `.bin` chunks (<1 ms/chunk), converts in parallel on 192 vCPUs, and uploads
to Cloudflare R2 with high-concurrency obstore S3Store puts. Fully resumable.

Usage:
    # Host A (8xH200-2):
    python stage_imagenet1m_r2.py --formats ldv2,webdataset,parquet --workers 64
    # Host B (8xH200-3) in parallel:
    python stage_imagenet1m_r2.py --formats mds,vortex,lance --workers 64
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import struct
import tarfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import obstore
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.config import Config
from obstore.store import S3Store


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
        raise RuntimeError(
            f"Could not resolve R2 credentials (bucket={bucket!r}, endpoint={endpoint!r}, has_key={bool(ak and sk)})"
        )
    print(f"[r2] Resolved bucket={bucket!r} endpoint={endpoint} region={region}", flush=True)
    return {
        "bucket": bucket,
        "endpoint": endpoint,
        "access_key": ak,
        "secret_key": sk,
        "session_token": tok,
        "region": region,
    }


def make_obstore(r2: dict[str, str]) -> S3Store:
    return S3Store(
        bucket=r2["bucket"],
        endpoint=r2["endpoint"],
        access_key_id=r2["access_key"],
        secret_access_key=r2["secret_key"],
        region=r2["region"],
        virtual_hosted_style_request=False,
    )


def parse_litdata_v1_bin(path: Path) -> tuple[list[bytes], np.ndarray]:
    """Zero-decode raw extraction of (jpegs, labels) from a LitData v1 ['jpeg', 'int'] .bin chunk."""
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 0)[0]
    offsets = struct.unpack_from(f"<{n + 1}I", raw, 4)
    jpegs: list[bytes] = [b""] * n
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        off = offsets[i]
        s0, _s1 = struct.unpack_from("<II", raw, off)
        j_start = off + 8
        j_end = j_start + s0
        jpegs[i] = raw[j_start:j_end]
        labels[i] = struct.unpack_from("<q", raw, j_end)[0]
    return jpegs, labels


def download_source_chunks(store: S3Store, src_prefix: str, local_src: Path, workers: int) -> list[dict[str, Any]]:
    local_src.mkdir(parents=True, exist_ok=True)
    idx_local = local_src / "index.json"
    if not idx_local.exists():
        data = bytes(obstore.get(store, f"{src_prefix}/index.json").bytes())
        idx_local.write_bytes(data)
    idx = json.loads(idx_local.read_text())
    chunks = idx["chunks"]
    total_bytes = sum(c["chunk_bytes"] for c in chunks)
    total_items = sum(c["chunk_size"] for c in chunks)
    print(
        f"[src] ImageNet-1K train: {len(chunks)} chunks, {total_items:,} images, {total_bytes / (1024**3):.2f} GiB",
        flush=True,
    )

    todo = []
    for c in chunks:
        dst = local_src / c["filename"]
        if not dst.exists() or dst.stat().st_size != c["chunk_bytes"]:
            todo.append(c)

    if not todo:
        print(f"[src] All {len(chunks)} source chunks already cached in {local_src}!", flush=True)
        return chunks

    print(f"[src] Downloading {len(todo)}/{len(chunks)} chunks to {local_src} with {workers} threads...", flush=True)
    t0 = time.perf_counter()
    done_bytes = 0
    done_n = 0

    def _dl(c: dict[str, Any]) -> int:
        fn = c["filename"]
        dst = local_src / fn
        tmp = local_src / f".{fn}.tmp"
        buf = bytes(obstore.get(store, f"{src_prefix}/{fn}").bytes())
        tmp.write_bytes(buf)
        tmp.replace(dst)
        return len(buf)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_dl, c) for c in todo]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            done_n += 1
            if done_n % 200 == 0 or done_n == len(todo):
                dt = time.perf_counter() - t0
                mib_s = (done_bytes / (1024**2)) / max(dt, 1e-6)
                print(
                    f"[src]   downloaded {done_n}/{len(todo)} ({done_bytes / (1024**3):.2f} GiB) "
                    f"@ {mib_s:.1f} MiB/s ({dt:.1f}s)",
                    flush=True,
                )
    return chunks


def list_existing_keys(store: S3Store, prefix: str) -> dict[str, int]:
    existing: dict[str, int] = {}
    for batch in obstore.list(store, prefix=prefix):
        for meta in batch:
            existing[meta["path"]] = int(meta["size"])
    return existing


def upload_directory_to_r2(store: S3Store, local_dir: Path, remote_prefix: str, workers: int, label: str) -> None:
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    existing = list_existing_keys(store, remote_prefix + "/")
    todo: list[tuple[Path, str]] = []
    for p in files:
        rel = p.relative_to(local_dir).as_posix()
        key = f"{remote_prefix}/{rel}"
        sz = p.stat().st_size
        if existing.get(key) != sz:
            todo.append((p, key))

    total_bytes = sum(p.stat().st_size for p, _ in todo)
    print(
        f"[{label}] Uploading {len(todo)}/{len(files)} files ({total_bytes / (1024**3):.2f} GiB) "
        f"to {remote_prefix}/ with {workers} threads...",
        flush=True,
    )
    if not todo:
        return

    t0 = time.perf_counter()
    done_bytes = 0
    done_n = 0

    def _put(item: tuple[Path, str]) -> int:
        p, key = item
        data = p.read_bytes()
        obstore.put(store, key, data)
        return len(data)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_put, it) for it in todo]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            done_n += 1
            if done_n % 250 == 0 or done_n == len(todo):
                dt = time.perf_counter() - t0
                mib_s = (done_bytes / (1024**2)) / max(dt, 1e-6)
                print(
                    f"[{label}]   uploaded {done_n}/{len(todo)} ({done_bytes / (1024**3):.2f} GiB) "
                    f"@ {mib_s:.1f} MiB/s ({dt:.1f}s)",
                    flush=True,
                )


def stage_webdataset(
    store: S3Store, local_src: Path, chunks: list[dict[str, Any]], dst_prefix: str, workers: int
) -> None:
    remote_prefix = f"{dst_prefix}/webdataset"
    existing = list_existing_keys(store, remote_prefix + "/")
    # Compute global start index for each chunk
    starts = []
    cur = 0
    for c in chunks:
        starts.append(cur)
        cur += c["chunk_size"]

    todo = [
        (i, c, starts[i]) for i, c in enumerate(chunks) if existing.get(f"{remote_prefix}/shard-{i:05d}.tar", 0) == 0
    ]
    print(f"[wds] Staging {len(todo)}/{len(chunks)} .tar shards to {remote_prefix}/...", flush=True)
    t0 = time.perf_counter()
    done_bytes = 0
    done_n = 0

    def _do_shard(args: tuple[int, dict[str, Any], int]) -> int:
        idx_i, c, start_idx = args
        jpegs, labels = parse_litdata_v1_bin(local_src / c["filename"])
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w") as tf:
            for j, (jpg, lbl) in enumerate(zip(jpegs, labels)):
                k = f"{start_idx + j:07d}"
                ti = tarfile.TarInfo(name=f"{k}.jpg")
                ti.size = len(jpg)
                tf.addfile(ti, io.BytesIO(jpg))
                cls_b = str(int(lbl)).encode("ascii")
                tc = tarfile.TarInfo(name=f"{k}.cls")
                tc.size = len(cls_b)
                tf.addfile(tc, io.BytesIO(cls_b))
        raw = bio.getvalue()
        obstore.put(store, f"{remote_prefix}/shard-{idx_i:05d}.tar", raw)
        return len(raw)

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_do_shard, t) for t in todo]
            for fut in as_completed(futs):
                done_bytes += fut.result()
                done_n += 1
                if done_n % 200 == 0 or done_n == len(todo):
                    dt = time.perf_counter() - t0
                    mib_s = (done_bytes / (1024**2)) / max(dt, 1e-6)
                    print(
                        f"[wds]   staged {done_n}/{len(todo)} ({done_bytes / (1024**3):.2f} GiB) "
                        f"@ {mib_s:.1f} MiB/s ({dt:.1f}s)",
                        flush=True,
                    )

    manifest = {
        "num_shards": len(chunks),
        "num_samples": cur,
        "shards": [f"shard-{i:05d}.tar" for i in range(len(chunks))],
    }
    obstore.put(store, f"{remote_prefix}/manifest.json", json.dumps(manifest).encode("utf-8"))
    print(f"[wds] Complete! {len(chunks)} shards, {cur:,} samples.", flush=True)


def stage_parquet(store: S3Store, local_src: Path, chunks: list[dict[str, Any]], dst_prefix: str, workers: int) -> None:
    remote_prefix = f"{dst_prefix}/parquet"
    existing = list_existing_keys(store, remote_prefix + "/")
    schema = pa.schema([("jpeg", pa.binary()), ("label", pa.int64())])
    todo = [(i, c) for i, c in enumerate(chunks) if existing.get(f"{remote_prefix}/shard-{i:05d}.parquet", 0) == 0]
    print(f"[parquet] Staging {len(todo)}/{len(chunks)} .parquet shards to {remote_prefix}/...", flush=True)
    t0 = time.perf_counter()
    done_bytes = 0
    done_n = 0

    def _do_shard(args: tuple[int, dict[str, Any]]) -> int:
        idx_i, c = args
        jpegs, labels = parse_litdata_v1_bin(local_src / c["filename"])
        tbl = pa.table(
            {"jpeg": pa.array(jpegs, type=pa.binary()), "label": pa.array(labels, type=pa.int64())}, schema=schema
        )
        sink = pa.BufferOutputStream()
        pq.write_table(tbl, sink, compression="NONE", row_group_size=len(jpegs))
        raw = sink.getvalue().to_pybytes()
        obstore.put(store, f"{remote_prefix}/shard-{idx_i:05d}.parquet", raw)
        return len(raw)

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_do_shard, t) for t in todo]
            for fut in as_completed(futs):
                done_bytes += fut.result()
                done_n += 1
                if done_n % 200 == 0 or done_n == len(todo):
                    dt = time.perf_counter() - t0
                    mib_s = (done_bytes / (1024**2)) / max(dt, 1e-6)
                    print(
                        f"[parquet]   staged {done_n}/{len(todo)} ({done_bytes / (1024**3):.2f} GiB) "
                        f"@ {mib_s:.1f} MiB/s ({dt:.1f}s)",
                        flush=True,
                    )
    print(f"[parquet] Complete! {len(chunks)} shards.", flush=True)


def stage_vortex(store: S3Store, local_src: Path, chunks: list[dict[str, Any]], dst_prefix: str, workers: int) -> None:
    import vortex
    import vortex.io as vio

    remote_prefix = f"{dst_prefix}/vortex"
    existing = list_existing_keys(store, remote_prefix + "/")
    schema = pa.schema([("jpeg", pa.binary()), ("label", pa.int64())])
    tmp_dir = Path("/tmp/stage-vortex-tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    todo = [(i, c) for i, c in enumerate(chunks) if existing.get(f"{remote_prefix}/shard-{i:05d}.vortex", 0) == 0]
    print(f"[vortex] Staging {len(todo)}/{len(chunks)} .vortex shards to {remote_prefix}/...", flush=True)
    t0 = time.perf_counter()
    done_bytes = 0
    done_n = 0

    def _do_shard(args: tuple[int, dict[str, Any]]) -> int:
        idx_i, c = args
        jpegs, labels = parse_litdata_v1_bin(local_src / c["filename"])
        tbl = pa.table(
            {"jpeg": pa.array(jpegs, type=pa.binary()), "label": pa.array(labels, type=pa.int64())}, schema=schema
        )
        out_p = tmp_dir / f"shard-{idx_i:05d}.vortex"
        vio.write(vortex.array(tbl), str(out_p))
        raw = out_p.read_bytes()
        out_p.unlink(missing_ok=True)
        obstore.put(store, f"{remote_prefix}/shard-{idx_i:05d}.vortex", raw)
        return len(raw)

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_do_shard, t) for t in todo]
            for fut in as_completed(futs):
                done_bytes += fut.result()
                done_n += 1
                if done_n % 200 == 0 or done_n == len(todo):
                    dt = time.perf_counter() - t0
                    mib_s = (done_bytes / (1024**2)) / max(dt, 1e-6)
                    print(
                        f"[vortex]   staged {done_n}/{len(todo)} ({done_bytes / (1024**3):.2f} GiB) "
                        f"@ {mib_s:.1f} MiB/s ({dt:.1f}s)",
                        flush=True,
                    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[vortex] Complete! {len(chunks)} shards.", flush=True)


def stage_ldv2(
    store: S3Store,
    local_src: Path,
    chunks: list[dict[str, Any]],
    dst_prefix: str,
    work_root: Path,
    workers: int,
    *,
    variant: str = "ldv2",
    codecs: dict[str, tuple[int, int]] | None = None,
) -> None:
    from litdata.ldv2 import DatasetRepo

    local_ldv2 = work_root / variant
    remote_prefix = f"{dst_prefix}/{variant}"
    eff_codecs = codecs if codecs is not None else {"jpeg": (0, 0), "label": (0, 0)}

    # Check if already committed on R2
    existing_head = list_existing_keys(store, f"{remote_prefix}/refs/branches/main")
    if existing_head:
        print(f"[{variant}] Already committed at {remote_prefix}/ — skipping!", flush=True)
        return

    if not (local_ldv2 / "refs/branches/main").exists():
        shutil.rmtree(local_ldv2, ignore_errors=True)
        local_ldv2.mkdir(parents=True, exist_ok=True)
        print(
            f"[{variant}] Writing {len(chunks)} chunks (~137 GiB) locally to {local_ldv2} (codecs={eff_codecs})...",
            flush=True,
        )
        t0 = time.perf_counter()

        def _batch_gen():
            for i, c in enumerate(chunks):
                jpegs, labels = parse_litdata_v1_bin(local_src / c["filename"])
                if (i + 1) % 250 == 0 or i + 1 == len(chunks):
                    dt = time.perf_counter() - t0
                    print(f"[{variant}]   fed {i + 1}/{len(chunks)} chunks ({dt:.1f}s)", flush=True)
                yield {"jpeg": jpegs, "label": labels}

        from litdata.types import Jpeg

        repo = DatasetRepo(str(local_ldv2), single_writer=True)
        snap = repo.optimize(
            None,
            _batch_gen(),
            mode="overwrite",
            chunk_bytes=64 * 1024 * 1024,
            codecs=eff_codecs,
            columnar_batches=True,
            column_types={"jpeg": Jpeg},
            message=f"ImageNet-1K full train (1,281,167 JPEGs, {variant})",
        )
        dt = time.perf_counter() - t0
        on_disk = sum(p.stat().st_size for p in local_ldv2.rglob("*") if p.is_file())
        print(
            f"[{variant}] Local write complete: {snap.total_rows:,} rows, {on_disk / (1024**3):.2f} GiB on disk in {dt:.1f}s",
            flush=True,
        )

    upload_directory_to_r2(store, local_ldv2, remote_prefix, workers=workers, label=variant)
    print(f"[{variant}] Complete! Uploaded to {remote_prefix}/", flush=True)


def stage_mds(
    store: S3Store, local_src: Path, chunks: list[dict[str, Any]], dst_prefix: str, work_root: Path, workers: int
) -> None:
    from streaming import MDSWriter
    from streaming.base.util import merge_index

    local_mds = work_root / "mds"
    remote_prefix = f"{dst_prefix}/mds"
    existing_idx = list_existing_keys(store, f"{remote_prefix}/index.json")
    if existing_idx:
        print(f"[mds] Already staged at {remote_prefix}/index.json — skipping!", flush=True)
        return

    if not (local_mds / "index.json").exists():
        shutil.rmtree(local_mds, ignore_errors=True)
        local_mds.mkdir(parents=True, exist_ok=True)
        n_parts = min(64, len(chunks))
        part_buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_parts)]
        for i, c in enumerate(chunks):
            part_buckets[i % n_parts].append(c)

        print(f"[mds] Writing {len(chunks)} chunks across {n_parts} parallel MDS partitions...", flush=True)
        t0 = time.perf_counter()

        def _write_part(p_idx: int) -> int:
            p_dir = local_mds / f"part-{p_idx:03d}"
            cnt = 0
            with MDSWriter(
                out=str(p_dir),
                columns={"jpeg": "bytes", "label": "int"},
                compression=None,
                size_limit=67_108_864,
            ) as out:
                for c in part_buckets[p_idx]:
                    jpegs, labels = parse_litdata_v1_bin(local_src / c["filename"])
                    for jpg, lbl in zip(jpegs, labels):
                        out.write({"jpeg": jpg, "label": int(lbl)})
                    cnt += len(jpegs)
            return cnt

        total = 0
        with ThreadPoolExecutor(max_workers=min(32, n_parts)) as ex:
            futs = [ex.submit(_write_part, p) for p in range(n_parts)]
            for idx_done, fut in enumerate(as_completed(futs), 1):
                total += fut.result()
                if idx_done % 8 == 0 or idx_done == n_parts:
                    dt = time.perf_counter() - t0
                    print(f"[mds]   parts {idx_done}/{n_parts} ({total:,} imgs, {dt:.1f}s)", flush=True)

        merge_index(str(local_mds), keep_local=True)
        print(
            f"[mds] Local write + merge_index complete: {total:,} imgs in {time.perf_counter() - t0:.1f}s", flush=True
        )

    upload_directory_to_r2(store, local_mds, remote_prefix, workers=workers, label="mds")
    print(f"[mds] Complete! Uploaded to {remote_prefix}/", flush=True)


def stage_lance(
    store: S3Store, local_src: Path, chunks: list[dict[str, Any]], dst_prefix: str, work_root: Path, workers: int
) -> None:
    import lance

    local_lance = work_root / "lance"
    remote_prefix = f"{dst_prefix}/lance"
    existing_ver = list_existing_keys(store, f"{remote_prefix}/_versions/")
    if existing_ver:
        print(f"[lance] Already staged at {remote_prefix}/ — skipping!", flush=True)
        return

    if not (local_lance / "_versions").exists():
        shutil.rmtree(local_lance, ignore_errors=True)
        local_lance.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([("jpeg", pa.binary()), ("label", pa.int64())])
        print(f"[lance] Writing {len(chunks)} chunks (~137 GiB) locally to {local_lance}...", flush=True)
        t0 = time.perf_counter()

        def _rb_gen():
            for i, c in enumerate(chunks):
                jpegs, labels = parse_litdata_v1_bin(local_src / c["filename"])
                if (i + 1) % 250 == 0 or i + 1 == len(chunks):
                    print(f"[lance]   fed {i + 1}/{len(chunks)} chunks ({time.perf_counter() - t0:.1f}s)", flush=True)
                yield pa.record_batch(
                    [pa.array(jpegs, type=pa.binary()), pa.array(labels, type=pa.int64())],
                    schema=schema,
                )

        reader = pa.RecordBatchReader.from_batches(schema, _rb_gen())
        ds = lance.write_dataset(
            reader,
            str(local_lance),
            mode="overwrite",
            data_storage_version="2.0",
            max_rows_per_file=553,
            max_rows_per_group=553,
        )
        print(f"[lance] Local write complete: {ds.count_rows():,} rows in {time.perf_counter() - t0:.1f}s", flush=True)

    upload_directory_to_r2(store, local_lance, remote_prefix, workers=workers, label="lance")
    print(f"[lance] Complete! Uploaded to {remote_prefix}/", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage full ImageNet-1K (1,281,167 imgs) on Cloudflare R2.")
    ap.add_argument(
        "--formats",
        default="ldv2,webdataset,parquet,mds,vortex,lance",
        help="Comma-separated formats to stage",
    )
    ap.add_argument("--src-prefix", default="imagenet-1m/optimized/train")
    ap.add_argument("--dst-prefix", default="imagenet-1m/formats")
    ap.add_argument("--local-src", default="/cache/imagenet-1m-src")
    ap.add_argument("--work-root", default="/cache/imagenet-1m-formats")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--upload-workers", type=int, default=96)
    args = ap.parse_args()

    r2 = resolve_r2_config()
    store = make_obstore(r2)
    local_src = Path(args.local_src)
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    chunks = download_source_chunks(store, args.src_prefix, local_src, workers=args.workers)

    fmts = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    for fmt in fmts:
        t0 = time.perf_counter()
        if fmt == "ldv2":
            stage_ldv2(
                store,
                local_src,
                chunks,
                args.dst_prefix,
                work_root,
                workers=args.upload_workers,
                variant="ldv2",
                codecs={"jpeg": (0, 0), "label": (0, 0)},
            )
        elif fmt == "ldv2_zstd":
            stage_ldv2(
                store,
                local_src,
                chunks,
                args.dst_prefix,
                work_root,
                workers=args.upload_workers,
                variant="ldv2_zstd",
                codecs={"jpeg": (3, 3), "label": (1, 0)},
            )
        elif fmt == "ldv2_lz4":
            stage_ldv2(
                store,
                local_src,
                chunks,
                args.dst_prefix,
                work_root,
                workers=args.upload_workers,
                variant="ldv2_lz4",
                codecs={"jpeg": (2, 0), "label": (1, 0)},
            )
        elif fmt == "ldv2_adaptive":
            stage_ldv2(
                store,
                local_src,
                chunks,
                args.dst_prefix,
                work_root,
                workers=args.upload_workers,
                variant="ldv2_adaptive",
                codecs={"jpeg": (255, 0), "label": (255, 0)},
            )
        elif fmt == "webdataset":
            stage_webdataset(store, local_src, chunks, args.dst_prefix, workers=args.workers)
        elif fmt == "parquet":
            stage_parquet(store, local_src, chunks, args.dst_prefix, workers=args.workers)
        elif fmt == "vortex":
            stage_vortex(store, local_src, chunks, args.dst_prefix, workers=args.workers)
        elif fmt == "mds":
            stage_mds(store, local_src, chunks, args.dst_prefix, work_root, workers=args.upload_workers)
        elif fmt == "lance":
            stage_lance(store, local_src, chunks, args.dst_prefix, work_root, workers=args.upload_workers)
        else:
            raise ValueError(f"Unknown format: {fmt}")
        print(f"=== Finished {fmt} in {time.perf_counter() - t0:.1f}s ===\n", flush=True)


if __name__ == "__main__":
    main()
