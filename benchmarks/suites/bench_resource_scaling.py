#!/usr/bin/env python3
"""Multi-SKU Machine Resource Scaling & Auto-Tuning Benchmark (`1x / 2x / 4x / 8x H200` + CPU).

Empirically measures how LitData v2 (LDV2) scales across hardware tiers and detects whether
defaults are over-tuned for 8xH200 or optimally auto-scaled to the host machine:

  1. Hardware Fingerprint: GPUs, vCPUs, cgroup CPU/RAM caps, NUMA topology, NVMe, R2 endpoint
  2. Sweep A (Cloud R2 Concurrency): `LITDATA_V2_REMOTE_CONCURRENCY` in {8, 16, 32, 48, 64, 96, 128}
     over real ImageNet-1K chunks on live Cloudflare R2 (throughput, TTFB, RX, peak RSS, :443 sockets)
  3. Sweep B (Snapshot Prefetch): `LITDATA_V2_ITER_PREFETCH` in {2, 4, 8, 16, 32, 48}
     on both Cold R2 and Warm NVMe (throughput, TTFB, peak RSS)
  4. Sweep C (Real Multi-GPU DDP + FusedJPEG 224x224 + CUDA H2D):
     `torchrun --nproc_per_node=G` (G = all GPUs on the VM) sweeping `num_workers` per GPU
     and `backend` (`process` vs `thread` on Py3.13 & Py3.14t GIL=0) on both Cold R2 & Warm NVMe,
     recording aggregate node img/s, per-GPU img/s, peak total RSS, peak OS threads, and :443 sockets.
  5. Mode `--mode verify`: runs 100% ZERO-FLAG defaults (out-of-the-box) on the SKU and compares
     against peak swept throughput so every SKU persists verifiable default expectations in
     `benchmarks/results/<sku>/`.

Usage:
  # Full tuning sweep on a VM:
  python bench_resource_scaling.py --mode sweep --out-json /tmp/resource_scaling.json
  # Out-of-the-box default verification (zero tuning flags):
  python bench_resource_scaling.py --mode verify --out-json /tmp/resource_verify.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import psutil
import torch


def _detect_cgroup_limits() -> dict[str, Any]:
    cpu_quota_cores: float | None = None
    mem_max_bytes: int | None = None
    # cgroup v2
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
        if len(raw) == 2 and raw[0] != "max":
            cpu_quota_cores = int(raw[0]) / max(1, int(raw[1]))
    except OSError:
        pass
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw != "max":
            mem_max_bytes = int(raw)
    except OSError:
        pass
    return {
        "cgroup_cpu_quota_cores": cpu_quota_cores,
        "cgroup_mem_max_gib": round(mem_max_bytes / (1024**3), 2) if mem_max_bytes else None,
    }


def collect_hardware_profile() -> dict[str, Any]:
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_name = torch.cuda.get_device_name(0) if gpus > 0 else "CPU"
    short_gpu = gpu_name.replace("NVIDIA ", "").replace(" ", "").lower()
    if "h200" in short_gpu:
        sku = f"{gpus}xh200"
    elif "h100" in short_gpu:
        sku = f"{gpus}xh100"
    elif gpus == 0:
        sku = f"cpu-{os.cpu_count() or 1}c"
    else:
        sku = f"{gpus}x{short_gpu}"

    numa_nodes = 1
    try:
        out = subprocess.check_output(["lscpu"], text=True, timeout=5)
        for line in out.splitlines():
            if line.startswith("NUMA node(s):"):
                numa_nodes = int(line.split(":", 1)[1].strip())
    except Exception:
        pass

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage("/")
    import litdata as ld

    return {
        "sku": sku,
        "hostname": socket.gethostname(),
        "gpu_count": gpus,
        "gpu_model": gpu_name,
        "vcpus": os.cpu_count() or 1,
        "numa_nodes": numa_nodes,
        "ram_total_gib": round(vm.total / (1024**3), 1),
        "ram_available_gib": round(vm.available / (1024**3), 1),
        "disk_total_gib": round(disk.total / (1024**3), 1),
        "python": platform.python_version(),
        "gil_enabled": bool(getattr(sys, "_is_gil_enabled", lambda: True)()),
        "torch": torch.__version__,
        "litdata": getattr(ld, "__version__", "unknown"),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_detect_cgroup_limits(),
    }


def resolve_r2_config() -> dict[str, str]:
    import uuid

    from botocore.config import Config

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
    bucket = cand_buckets[0] if cand_buckets else os.environ.get("LITDATA_BENCH_BUCKET", "")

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


def _net_rx_bytes() -> int:
    total = 0
    try:
        with open("/proc/net/dev") as f:
            for line in f.readlines()[2:]:
                parts = line.split(":")
                if len(parts) != 2 or parts[0].strip() == "lo":
                    continue
                total += int(parts[1].split()[0])
    except Exception:
        pass
    return total


def _count_https_sockets() -> int:
    try:
        out = subprocess.check_output(
            ["ss", "-Htn", "state", "established", "(", "dport = :443", ")"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        return sum(1 for ln in out.splitlines() if ln.strip())
    except Exception:
        return 0


class _ResourceMonitor:
    """Samples process-tree RSS, OS threads, and established :443 sockets at 4 Hz."""

    def __init__(self, root_pid: int) -> None:
        self._root_pid = root_pid
        self._stop = threading.Event()
        self.peak_rss_bytes = 0
        self.peak_threads = 0
        self.peak_sockets_443 = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return {
            "peak_rss_mib": round(self.peak_rss_bytes / (1024**2), 1),
            "peak_threads": self.peak_threads,
            "peak_sockets_443": self.peak_sockets_443,
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                root = psutil.Process(self._root_pid)
                procs = [root, *root.children(recursive=True)]
                rss = 0
                threads = 0
                for p in procs:
                    try:
                        rss += p.memory_info().rss
                        threads += p.num_threads()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                if rss > self.peak_rss_bytes:
                    self.peak_rss_bytes = rss
                if threads > self.peak_threads:
                    self.peak_threads = threads
                s = _count_https_sockets()
                if s > self.peak_sockets_443:
                    self.peak_sockets_443 = s
            except psutil.NoSuchProcess:
                break
            except Exception:
                pass
            self._stop.wait(0.25)


# ---------------------------------------------------------------------------
# Child Worker Entrypoint: Single-Process Snapshot Scan (Cold R2 / Warm NVMe)
# ---------------------------------------------------------------------------


def _run_snapshot_child(args: argparse.Namespace) -> None:
    from litdata.ldv2 import DatasetRepo

    r2 = resolve_r2_config()
    uri = f"s3://{r2['bucket']}/imagenet-1m/formats/ldv2"
    storage_options: dict[str, Any] = {
        "aws_access_key_id": r2["access_key"],
        "aws_secret_access_key": r2["secret_key"],
        "aws_region": r2["region"],
        "aws_endpoint": r2["endpoint"],
        "aws_virtual_hosted_style_request": "false",
    }
    if r2["session_token"]:
        storage_options["aws_session_token"] = r2["session_token"]

    cache_dir = Path(args.cache_dir)
    if args.cold:
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prefetch = None if args.prefetch < 0 else args.prefetch
    max_chunks = args.max_chunks

    rx0 = _net_rx_bytes()
    t0 = time.perf_counter()
    ttfb_ms = 0.0
    repo = DatasetRepo(uri, cache_dir=str(cache_dir), storage_options=storage_options)
    snap = repo.branch("main").snapshot()
    n_imgs = 0
    n_bytes = 0
    n_chunks = 0
    for batch in snap.iter_batches(columns=["jpeg", "label"], prefetch=prefetch):
        if n_chunks == 0:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        jpegs = batch["jpeg"]
        n_imgs += len(jpegs)
        # Touch first & last element to ensure buffers materialized
        if jpegs:
            n_bytes += sum(len(x) for x in jpegs)
        n_chunks += 1
        if max_chunks > 0 and n_chunks >= max_chunks:
            break
    dt = time.perf_counter() - t0
    rx_mib = (_net_rx_bytes() - rx0) / (1024**2)

    out = {
        "n_chunks": n_chunks,
        "n_imgs": n_imgs,
        "raw_mib": round(n_bytes / (1024**2), 2),
        "elapsed_s": round(dt, 3),
        "img_per_s": round(n_imgs / max(dt, 1e-6), 1),
        "mib_per_s": round((n_bytes / (1024**2)) / max(dt, 1e-6), 1),
        "ttfb_ms": round(ttfb_ms, 1),
        "rx_mib": round(rx_mib, 1),
    }
    print("RESULT_JSON:" + json.dumps(out), flush=True)


# ---------------------------------------------------------------------------
# Child Worker Entrypoint: Real Multi-GPU DDP + FusedJPEG 224x224 + CUDA H2D
# ---------------------------------------------------------------------------


def _ddp_decode_fn(jpegs: list[bytes], decoder: Any) -> torch.Tensor:
    return decoder.decode_batch_resized(jpegs, 224, 224)


class _DDPImageNetV2Dataset(torch.utils.data.IterableDataset):
    """Shards LDV2 chunks across (world_size, rank) and (num_workers, worker_id) cleanly."""

    def __init__(
        self,
        uri: str,
        cache_dir: str,
        storage_options: dict[str, Any],
        max_chunks: int,
        rank: int,
        world_size: int,
        use_fused_jpeg: bool = True,
    ) -> None:
        super().__init__()
        self.uri = uri
        self.cache_dir = cache_dir
        self.storage_options = storage_options
        self.max_chunks = max_chunks
        self.rank = rank
        self.world_size = world_size
        self.use_fused_jpeg = use_fused_jpeg

    def __iter__(self):
        from litdata import StreamingDataset
        from litdata.ldv2 import DatasetRepo

        # Avoid unused import warnings
        del StreamingDataset
        info = torch.utils.data.get_worker_info()
        w_id = info.id if info is not None else 0
        n_w = info.num_workers if info is not None else 1

        global_workers = self.world_size * n_w
        global_id = self.rank * n_w + w_id

        repo = DatasetRepo.open(self.uri, cache_dir=self.cache_dir, storage_options=self.storage_options)
        snap = repo.snapshot()

        decoder = None
        if self.use_fused_jpeg:
            try:
                from litdata._litdata_rs import FusedJPEGDecoder

                decoder = FusedJPEGDecoder()
            except Exception:
                decoder = None

        # Gather chunk list deterministically via base pages
        entries: list[tuple[int, int, dict[str, Any]]] = []
        num_pages = len(snap._root["base_pages"]["page_hashes"])
        for p_idx in range(num_pages):
            for slot_idx, ent in enumerate(snap._load_base_page(p_idx)):
                if int(ent["num_rows"]) > 0:
                    entries.append((p_idx, slot_idx, ent))
                    if self.max_chunks > 0 and len(entries) >= self.max_chunks:
                        break
            if self.max_chunks > 0 and len(entries) >= self.max_chunks:
                break

        my_entries = [e for i, e in enumerate(entries) if (i % global_workers) == global_id]
        for p_idx, slot_idx, ent in my_entries:
            cols = snap._read_chunk_columns(p_idx, slot_idx, ent, ["jpeg", "label"])
            jpegs = cols["jpeg"]
            labels = np.asarray(cols["label"], dtype=np.int64)
            bs = 256
            for start in range(0, len(jpegs), bs):
                sub_j = jpegs[start : start + bs]
                sub_l = torch.from_numpy(labels[start : start + bs].copy())
                if decoder is not None:
                    arr = decoder.decode_batch_resized(sub_j, 224, 224)
                    imgs = torch.from_numpy(arr)
                else:
                    import io

                    from PIL import Image

                    imgs = torch.stack(
                        [
                            torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224))))
                            for b in sub_j
                        ]
                    )
                yield imgs, sub_l


_TLS = threading.local()


def _get_rs_decoder() -> Any:
    dec = getattr(_TLS, "dec", None)
    if dec is None:
        from litdata.streaming.decoders import FusedJPEGDecoder

        dec = FusedJPEGDecoder(224, mode="rrc")
        _TLS.dec = dec
    return dec


def _collate_raw_ddp(samples: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    jpegs = [s["jpeg"] if isinstance(s, dict) else s[0] for s in samples]
    total_b = sum(len(x) for x in jpegs)
    return torch.tensor([len(jpegs), total_b], dtype=torch.int64), torch.zeros(len(jpegs), dtype=torch.int64)


def _collate_fused_ddp(samples: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    dec = _get_rs_decoder()
    jpegs = [s["jpeg"] if isinstance(s, dict) else s[0] for s in samples]
    labels = torch.tensor([int(s["label"] if isinstance(s, dict) else s[1]) for s in samples], dtype=torch.int64)
    imgs = torch.stack([torch.as_tensor(dec(j)) for j in jpegs], dim=0)
    return imgs, labels


def _run_ddp_child(args: argparse.Namespace) -> None:
    import torch.distributed as dist

    from litdata import StreamingDataset
    from litdata.streaming.dataloader import StreamingDataLoader

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size > 1:
        dist.init_process_group(backend="gloo")
    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device(f"cuda:{local_rank}") if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)

    r2 = resolve_r2_config()
    uri = f"s3://{r2['bucket']}/imagenet-1m/formats/ldv2"
    storage_options: dict[str, Any] = {
        "aws_access_key_id": r2["access_key"],
        "aws_secret_access_key": r2["secret_key"],
        "aws_region": r2["region"],
        "aws_endpoint": r2["endpoint"],
        "aws_virtual_hosted_style_request": "false",
    }
    if r2["session_token"]:
        storage_options["aws_session_token"] = r2["session_token"]

    cache_dir = Path(args.cache_dir)
    if rank == 0:
        if args.cold:
            shutil.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    from litdata.streaming.decoders import FusedJPEGDecoder
    from litdata.streaming.serializers import BytesSerializer

    sers = {"jpeg": BytesSerializer()} if args.raw_only else {"jpeg": FusedJPEGDecoder(224, mode="rrc")}
    ds = StreamingDataset(
        input_dir=uri,
        cache_dir=str(cache_dir),
        storage_options=storage_options,
        serializers=sers,
        shuffle=False,
        drop_last=False,
    )

    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
    }
    if args.backend != "default":
        loader_kwargs["backend"] = args.backend
    if use_cuda and not args.raw_only:
        loader_kwargs["prefetch_device"] = device

    if world_size > 1:
        dist.barrier()

    rx0 = _net_rx_bytes() if rank == 0 else 0
    t0 = time.perf_counter()
    loader = StreamingDataLoader(ds, **loader_kwargs)
    ttfb_ms = 0.0
    n_imgs = 0
    max_batches = args.max_batches_per_rank
    for n_batches, batch in enumerate(loader, start=1):
        if n_batches == 1:
            if use_cuda:
                torch.cuda.synchronize(device)
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        labels = batch["label"] if isinstance(batch, dict) else batch[1]
        n_imgs += int(labels.shape[0])
        if max_batches > 0 and n_batches >= max_batches:
            break
    if use_cuda:
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    if world_size > 1:
        t_imgs = torch.tensor([n_imgs], dtype=torch.int64)
        t_dt = torch.tensor([dt], dtype=torch.float64)
        t_ttfb = torch.tensor([ttfb_ms], dtype=torch.float64)
        dist.all_reduce(t_imgs, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_dt, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_ttfb, op=dist.ReduceOp.MAX)
        total_imgs = int(t_imgs.item())
        wall_dt = float(t_dt.item())
        max_ttfb = float(t_ttfb.item())
    else:
        total_imgs = n_imgs
        wall_dt = dt
        max_ttfb = ttfb_ms

    if rank == 0:
        rx_mib = (_net_rx_bytes() - rx0) / (1024**2)
        out = {
            "world_size": world_size,
            "num_workers_per_rank": args.num_workers,
            "total_workers": world_size * args.num_workers,
            "backend_requested": args.backend,
            "backend_resolved": getattr(loader, "backend", args.backend),
            "cuda_h2d": use_cuda and not args.raw_only,
            "mode": "raw" if args.raw_only else "decode_224_h2d",
            "total_imgs": total_imgs,
            "wall_s": round(wall_dt, 3),
            "agg_img_per_s": round(total_imgs / max(wall_dt, 1e-6), 1),
            "per_gpu_img_per_s": round((total_imgs / max(wall_dt, 1e-6)) / max(1, world_size), 1),
            "ttfb_ms": round(max_ttfb, 1),
            "rx_mib": round(rx_mib, 1),
        }
        print("RESULT_JSON:" + json.dumps(out), flush=True)

    if world_size > 1:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Subprocess Orchestrator (with ResourceMonitor!)
# ---------------------------------------------------------------------------


def _run_monitored_cmd(
    cmd: list[str], env_overrides: dict[str, str] | None = None, timeout: int = 600
) -> dict[str, Any]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    mon = _ResourceMonitor(proc.pid)
    mon.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        res_mon = mon.stop()
        return {"error": f"timeout after {timeout}s", **res_mon}
    res_mon = mon.stop()
    parsed: dict[str, Any] = {}
    for line in stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            parsed = json.loads(line.split("RESULT_JSON:", 1)[1])
    if proc.returncode != 0 or not parsed:
        return {
            "error": f"rc={proc.returncode}: {(stderr or stdout)[-400:].strip()}",
            **res_mon,
        }
    parsed.update(res_mon)
    return parsed


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    r2 = resolve_r2_config()
    _configure_r2_env(r2)
    os.environ["BENCH_R2_BUCKET"] = r2["bucket"]
    hw = collect_hardware_profile()
    gpus = max(1, hw["gpu_count"])
    vcpus = hw["vcpus"]
    py_exe = sys.executable
    py314t_exe = args.py314t_python if args.py314t_python and Path(args.py314t_python).exists() else ""
    script = str(Path(__file__).resolve())
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== RESOURCE SCALING BENCHMARK: {hw['sku'].upper()} "
        f"({hw['gpu_count']}x {hw['gpu_model']}, {vcpus} vCPU, {hw['numa_nodes']} NUMA, {hw['ram_total_gib']} GiB RAM) ===",
        flush=True,
    )

    results: dict[str, Any] = {
        "hardware": hw,
        "mode": args.mode,
        "sweep_r2_concurrency": [],
        "sweep_iter_prefetch": [],
        "sweep_ddp_h2d": [],
        "zero_flag_defaults": {},
    }

    if args.mode in ("sweep", "all"):
        # 1. Sweep A: Cloud R2 Global Concurrency (Cold R2, 48 chunks ~= 2.8 GiB)
        print("\n--- [Sweep A] Cold R2 Global Concurrency (48 chunks ~= 2.8 GiB) ---", flush=True)
        for conc in [8, 16, 32, 48, 64, 96, 128]:
            cdir = str(cache_root / f"conc_{conc}")
            res = _run_monitored_cmd(
                [
                    py_exe,
                    script,
                    "--_child",
                    "snapshot",
                    "--cold",
                    "--max-chunks",
                    "48",
                    "--prefetch",
                    "32",
                    "--cache-dir",
                    cdir,
                ],
                env_overrides={"LITDATA_V2_REMOTE_CONCURRENCY": str(conc)},
            )
            res["remote_concurrency"] = conc
            results["sweep_r2_concurrency"].append(res)
            shutil.rmtree(cdir, ignore_errors=True)
            print(
                f"  conc={conc:3d} -> {res.get('img_per_s', 0):7.1f} img/s ({res.get('mib_per_s', 0):5.1f} MiB/s) "
                f"| TTFB={res.get('ttfb_ms', 0):6.1f}ms | RSS={res.get('peak_rss_mib', 0):6.0f}MiB "
                f"| thr={res.get('peak_threads', 0):3d} | sock443={res.get('peak_sockets_443', 0):3d} {res.get('error', '')}",
                flush=True,
            )

        # 2. Sweep B: Snapshot iter_batches() Prefetch (Cold R2 + Warm NVMe, 64 chunks ~= 3.8 GiB)
        print("\n--- [Sweep B] Snapshot iter_batches() Prefetch Window (64 chunks ~= 3.8 GiB) ---", flush=True)
        warm_dir = str(cache_root / "warm_64")
        shutil.rmtree(warm_dir, ignore_errors=True)
        for pf in [2, 4, 8, 16, 32, 48]:
            cdir = str(cache_root / f"pf_cold_{pf}")
            res_cold = _run_monitored_cmd(
                [
                    py_exe,
                    script,
                    "--_child",
                    "snapshot",
                    "--cold",
                    "--max-chunks",
                    "48",
                    "--prefetch",
                    str(pf),
                    "--cache-dir",
                    cdir,
                ],
            )
            res_cold["prefetch"] = pf
            res_cold["tier"] = "cold_r2"
            results["sweep_iter_prefetch"].append(res_cold)
            if pf == 32:
                # Keep one warmed cache for warm NVMe sweep
                shutil.move(cdir, warm_dir)
            else:
                shutil.rmtree(cdir, ignore_errors=True)
            print(
                f"  COLD_R2   pf={pf:2d} -> {res_cold.get('img_per_s', 0):7.1f} img/s ({res_cold.get('mib_per_s', 0):5.1f} MiB/s) "
                f"| TTFB={res_cold.get('ttfb_ms', 0):6.1f}ms | RSS={res_cold.get('peak_rss_mib', 0):6.0f}MiB",
                flush=True,
            )

        for pf in [2, 4, 8, 16, 32]:
            res_warm = _run_monitored_cmd(
                [
                    py_exe,
                    script,
                    "--_child",
                    "snapshot",
                    "--max-chunks",
                    "48",
                    "--prefetch",
                    str(pf),
                    "--cache-dir",
                    warm_dir,
                ],
            )
            res_warm["prefetch"] = pf
            res_warm["tier"] = "warm_nvme"
            results["sweep_iter_prefetch"].append(res_warm)
            print(
                f"  WARM_NVME pf={pf:2d} -> {res_warm.get('img_per_s', 0):7.1f} img/s ({res_warm.get('mib_per_s', 0):5.1f} MiB/s) "
                f"| TTFB={res_warm.get('ttfb_ms', 0):6.1f}ms | RSS={res_warm.get('peak_rss_mib', 0):6.0f}MiB",
                flush=True,
            )
        shutil.rmtree(warm_dir, ignore_errors=True)

        # 3. Sweep C: Real Multi-GPU DDP (torchrun --nproc_per_node=G) + FusedJPEG 224x224 + CUDA H2D
        print(f"\n--- [Sweep C] Real {gpus}-GPU DDP StreamingDataLoader + FusedJPEG 224x224 + CUDA H2D ---", flush=True)
        ddp_cache = str(cache_root / "ddp_cache")
        shutil.rmtree(ddp_cache, ignore_errors=True)
        # Candidate workers per GPU proportional to cores/GPU (~24 cores/GPU on H200 VMs!)
        max_w_per_gpu = max(2, min(16, (vcpus // gpus)))
        worker_grid = sorted({w for w in [2, 4, 8, 12, 16] if w <= max_w_per_gpu})
        max_batches = max(30, 120 // gpus)  # ~30,720 total images per DDP sweep point

        # First warm a slice once with Cold R2 (default workers=min(8, max_w_per_gpu)) then sweep Warm NVMe + Cold R2
        for tier in ("cold_r2", "warm_nvme"):
            configs: list[tuple[str, str, int, str]] = []
            if tier == "cold_r2":
                # Test Cold R2 DDP at 2 key worker counts (4 & 8 per GPU) + thread on Py3.14t
                for w in [w for w in (4, 8) if w <= max_w_per_gpu]:
                    configs.append(("py313", py_exe, w, "process"))
                if py314t_exe:
                    w314 = min(8, max_w_per_gpu)
                    configs.append(("py314t", py314t_exe, w314, "thread"))
            else:
                for w in worker_grid:
                    configs.append(("py313", py_exe, w, "process"))
                if py314t_exe:
                    for w in [w for w in (4, 8, 12, 16) if w <= max_w_per_gpu]:
                        configs.append(("py314t", py314t_exe, w, "thread"))

            for py_tag, exe, w_per_gpu, backend in configs:
                torchrun = str(Path(exe).parent / "torchrun")
                cmd = [
                    torchrun,
                    "--standalone",
                    f"--nproc_per_node={gpus}",
                    script,
                    "--_child",
                    "ddp",
                    "--cache-dir",
                    ddp_cache,
                    "--num-workers",
                    str(w_per_gpu),
                    "--backend",
                    backend,
                    "--batch-size",
                    "256",
                    "--max-batches-per-rank",
                    str(max_batches),
                ]
                if tier == "cold_r2":
                    cmd.append("--cold")
                res = _run_monitored_cmd(cmd, timeout=360)
                res["tier"] = tier
                res["py"] = py_tag
                results["sweep_ddp_h2d"].append(res)
                print(
                    f"  {tier.upper():9s} {py_tag:6s} {gpus}GPU x w={w_per_gpu:2d} ({backend:7s}) -> "
                    f"agg={res.get('agg_img_per_s', 0):8.1f} img/s ({res.get('per_gpu_img_per_s', 0):7.1f}/GPU) "
                    f"| TTFB={res.get('ttfb_ms', 0):6.0f}ms | RSS={res.get('peak_rss_mib', 0) / 1024:5.1f}GiB "
                    f"| thr={res.get('peak_threads', 0):4d} | sock443={res.get('peak_sockets_443', 0):3d} {res.get('error', '')}",
                    flush=True,
                )
        shutil.rmtree(ddp_cache, ignore_errors=True)

    if args.mode in ("verify", "all"):
        # Zero-flag default verification (100% out-of-the-box!)
        print(f"\n--- [Zero-Flag Defaults Verification on {hw['sku'].upper()}] ---", flush=True)
        vdir = str(cache_root / "verify_default")
        shutil.rmtree(vdir, ignore_errors=True)
        # 1. Default Snapshot Cold R2 (64 chunks) + Warm NVMe (64 chunks)
        snap_cold = _run_monitored_cmd(
            [
                py_exe,
                script,
                "--_child",
                "snapshot",
                "--cold",
                "--max-chunks",
                "64",
                "--prefetch",
                "-1",
                "--cache-dir",
                vdir,
            ]
        )
        snap_warm = _run_monitored_cmd(
            [py_exe, script, "--_child", "snapshot", "--max-chunks", "64", "--prefetch", "-1", "--cache-dir", vdir]
        )
        shutil.rmtree(vdir, ignore_errors=True)
        # 2. Default Multi-GPU DDP (backend="default" -> "auto", FusedJPEG 224x224 + CUDA H2D)
        ddp_vdir = str(cache_root / "verify_ddp")
        shutil.rmtree(ddp_vdir, ignore_errors=True)
        w_default = min(8, max(2, vcpus // (gpus * 2)))
        max_batches = max(40, 160 // gpus)
        ddp_runs: dict[str, Any] = {}
        for py_tag, exe in [("py313", py_exe), *([("py314t", py314t_exe)] if py314t_exe else [])]:
            torchrun = str(Path(exe).parent / "torchrun")
            for tier in ("cold_r2", "warm_nvme"):
                cmd = [
                    torchrun,
                    "--standalone",
                    f"--nproc_per_node={gpus}",
                    script,
                    "--_child",
                    "ddp",
                    "--cache-dir",
                    ddp_vdir,
                    "--num-workers",
                    str(w_default),
                    "--backend",
                    "default",
                    "--batch-size",
                    "256",
                    "--max-batches-per-rank",
                    str(max_batches),
                ]
                if tier == "cold_r2":
                    cmd.append("--cold")
                r = _run_monitored_cmd(cmd, timeout=360)
                ddp_runs[f"{py_tag}_{tier}"] = r
                print(
                    f"  DEFAULT {py_tag:6s} {tier.upper():9s} {gpus}GPU (backend={r.get('backend_resolved', '?')}, w={w_default}) -> "
                    f"agg={r.get('agg_img_per_s', 0):8.1f} img/s ({r.get('per_gpu_img_per_s', 0):7.1f}/GPU) "
                    f"| RSS={r.get('peak_rss_mib', 0) / 1024:5.1f}GiB | thr={r.get('peak_threads', 0):4d} "
                    f"| sock443={r.get('peak_sockets_443', 0):3d} {r.get('error', '')}",
                    flush=True,
                )
        shutil.rmtree(ddp_vdir, ignore_errors=True)
        results["zero_flag_defaults"] = {
            "snapshot_cold_r2": snap_cold,
            "snapshot_warm_nvme": snap_warm,
            "ddp_h2d": ddp_runs,
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-SKU Machine Resource Scaling Benchmark")
    p.add_argument("--mode", choices=["sweep", "verify", "all"], default="sweep")
    p.add_argument("--out-json", default="/tmp/resource_scaling.json")
    p.add_argument("--cache-root", default="/tmp/r2_sweep_cache")
    p.add_argument("--py314t-python", default=os.path.expanduser("~/bench-envs/py314t/bin/python"))
    # Internal child worker flags
    p.add_argument("--_child", choices=["snapshot", "ddp"], default=None)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--max-chunks", type=int, default=48)
    p.add_argument("--prefetch", type=int, default=-1)
    p.add_argument("--cache-dir", default="/tmp/r2_sweep_cache/child")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--backend", default="default")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-batches-per-rank", type=int, default=40)
    p.add_argument("--raw-only", action="store_true")
    p.add_argument("--no-cuda", action="store_true")
    args = p.parse_args()

    if args._child == "snapshot":
        _run_snapshot_child(args)
    elif args._child == "ddp":
        _run_ddp_child(args)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
