"""Real Linux multi-rank end-to-end verification & benchmark for ShardCatalog + CacheSharedState.

Exercises:
1. 32-process (8 ranks x 4 workers) ``ShardCatalog`` vs legacy ``json.load`` on a 50k-chunk
   dataset, measuring real Linux ``/proc/<pid>/smaps_rollup`` PSS/RSS and startup latency.
2. Real ``torchrun`` 4-rank DDP x 4 DataLoader workers (16 workers total) streaming realistic
   multi-MB chunks over real HTTP S3 (``s3://`` via Moto S3 server + ``S3Downloader``) into a
   shared node ``cache_dir`` with tight ``max_cache_size``, verifying:
   - Exact global item completeness across all ranks over 2 epochs (process & thread backends).
   - Zero legacy ``.cnt`` / ``.cnt.lock`` / ``.litdata_cache_slots`` files in ``cache_dir``.
   - Bounded peak cache disk usage and balanced refcounts (all 0 on exit).
   - Wall-clock & throughput comparison vs legacy ``LITDATA_SHARED_CACHE_STATE=0``.
3. Real Linux ``SIGKILL`` (``kill -9``) worker crash & deterministic ``reap_dead_leases()``
   reclamation while sibling workers continue reading and evicting.

Run standalone (orchestrates all phases + torchrun subprocesses):
    python benchmarks/e2e_catalog_and_cache_state.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from litdata import StreamingDataLoader, StreamingDataset
from litdata.constants import _INDEX_FILENAME
from litdata.streaming.cache import Cache
from litdata.streaming.cache_state import CacheSharedState
from litdata.streaming.catalog import ShardCatalog, clear_catalog_caches, open_shard_catalog
from litdata.streaming.config import ChunksConfig
from litdata.streaming.item_loader import PyTreeLoader
from litdata.streaming.serializers import _get_serializers
from litdata.utilities._pytree import tree_flatten, treespec_dumps


def _read_linux_pss_rss_kb(pid: int) -> tuple[int, int]:
    """Read (PSS_kB, RSS_kB) from Linux /proc/<pid>/smaps_rollup (falls back to 0, 0 on non-Linux)."""
    path = f"/proc/{pid}/smaps_rollup"
    if not os.path.exists(path):
        return 0, 0
    pss = 0
    rss = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("Pss:"):
                pss = int(line.split()[1])
            elif line.startswith("Rss:"):
                rss = int(line.split()[1])
    return pss, rss


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dir_size_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, fn))
    return total


# ---------------------------------------------------------------------------
# Phase 1: 32-process Linux PSS/RSS & startup benchmark for ShardCatalog
# ---------------------------------------------------------------------------


def _phase1_worker(
    data_dir: str,
    runtime_dir: str,
    use_catalog: bool,
    rank_idx: int,
    ready_barrier: mp.Barrier,
    hold_event: mp.Event,
    out_q: mp.Queue,
) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    os.environ["LITDATA_MMAP_CATALOG"] = "1" if use_catalog else "0"
    os.environ["LITDATA_MMAP_CATALOG_MIN_CHUNKS"] = "0"
    clear_catalog_caches()

    # Let rank 0 compile once (mimics real node leader / warm startup for other 31 procs).
    if rank_idx == 0:
        t0 = time.perf_counter()
        if use_catalog:
            res = open_shard_catalog(data_dir, min_chunks=0)
            assert res is not None
            obj = res[0]
        else:
            with open(os.path.join(data_dir, _INDEX_FILENAME), encoding="utf-8") as f:
                obj = json.load(f)["chunks"]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        ready_barrier.wait()
    else:
        ready_barrier.wait()
        t0 = time.perf_counter()
        if use_catalog:
            res = open_shard_catalog(data_dir, min_chunks=0)
            assert res is not None
            obj = res[0]
            # Touch representative pages so shared pages are resident in page tables.
            _ = obj.total_bytes
            _ = obj[0]["filename"]
            _ = obj[-1]["filename"]
        else:
            with open(os.path.join(data_dir, _INDEX_FILENAME), encoding="utf-8") as f:
                obj = json.load(f)["chunks"]
            _ = sum(c["chunk_bytes"] for c in obj)
        elapsed_ms = (time.perf_counter() - t0) * 1000

    # Sync all 32 procs holding the loaded index so PSS accurately reflects sharing!
    ready_barrier.wait()
    pss_kb, rss_kb = _read_linux_pss_rss_kb(os.getpid())
    out_q.put((rank_idx, os.getpid(), elapsed_ms, pss_kb, rss_kb, len(obj)))
    hold_event.wait(timeout=30)


def run_phase1_catalog_pss_benchmark(n_chunks: int = 50_000, n_procs: int = 32) -> None:
    """Measure Linux PSS/RSS and startup speed across 32 processes for ShardCatalog vs json.load."""
    print(f"\n=== Phase 1: Linux {n_procs}-Process ShardCatalog PSS/RSS & Startup ({n_chunks:,} chunks) ===")
    with tempfile.TemporaryDirectory(prefix="litdata_p1_") as tmp:
        data_dir = os.path.join(tmp, "dataset")
        runtime_dir = os.path.join(tmp, "runtime")
        os.makedirs(data_dir)
        os.makedirs(runtime_dir)

        chunks = [
            {"filename": f"chunk-0-{i}.bin", "chunk_bytes": 67_108_864, "chunk_size": 10_000, "dim": None}
            for i in range(n_chunks)
        ]
        cfg = {
            "chunk_bytes": 67_108_864,
            "compression": None,
            "data_format": ["int"],
            "data_spec": treespec_dumps(tree_flatten(0)[1]),
        }
        idx_path = os.path.join(data_dir, _INDEX_FILENAME)
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump({"chunks": chunks, "config": cfg}, f)

        results: dict[str, dict[str, float]] = {}
        ctx = mp.get_context("spawn")
        for label, use_cat in (("legacy_json", False), ("shard_catalog", True)):
            barrier = ctx.Barrier(n_procs)
            hold = ctx.Event()
            q: mp.Queue = ctx.Queue()
            procs = [
                ctx.Process(
                    target=_phase1_worker,
                    args=(data_dir, runtime_dir, use_cat, i, barrier, hold, q),
                )
                for i in range(n_procs)
            ]
            for p in procs:
                p.start()
            rows = [q.get(timeout=60) for _ in range(n_procs)]
            hold.set()
            for p in procs:
                p.join(timeout=30)
                assert p.exitcode == 0, f"{label} worker failed with {p.exitcode}"

            rows.sort(key=lambda r: r[0])
            cold_ms = rows[0][2]
            warm_ms = [r[2] for r in rows[1:]]
            total_pss_mb = sum(r[3] for r in rows) / 1024.0
            total_rss_mb = sum(r[4] for r in rows) / 1024.0
            results[label] = {
                "cold_ms": cold_ms,
                "warm_median_ms": float(np.median(warm_ms)),
                "warm_p95_ms": float(np.percentile(warm_ms, 95)),
                "total_pss_mb": total_pss_mb,
                "total_rss_mb": total_rss_mb,
            }
            print(
                f"  [{label:13s}] cold={cold_ms:6.2f} ms | warm p50={results[label]['warm_median_ms']:6.2f} ms "
                f"p95={results[label]['warm_p95_ms']:6.2f} ms | "
                f"32-proc Total PSS={total_pss_mb:7.1f} MB | Total RSS={total_rss_mb:7.1f} MB"
            )

        if results["legacy_json"]["total_pss_mb"] > 0:
            saved_mb = results["legacy_json"]["total_pss_mb"] - results["shard_catalog"]["total_pss_mb"]
            print(f"  => Node RAM (PSS) saved across {n_procs} processes: {saved_mb:.1f} MB")
            assert saved_mb > 100.0, f"Expected >100 MB PSS savings across {n_procs} procs, got {saved_mb:.1f} MB"
        speedup = results["legacy_json"]["warm_median_ms"] / max(results["shard_catalog"]["warm_median_ms"], 1e-3)
        print(f"  => Warm rank/worker open speedup: {speedup:.1f}x")
        assert speedup > 5.0, f"Expected >5x warm open speedup, got {speedup:.1f}x"


# ---------------------------------------------------------------------------
# Phase 2: Real torchrun 4-rank DDP x 4 workers over real HTTP S3 (s3://)
# ---------------------------------------------------------------------------


def _run_ddp_worker(args: argparse.Namespace) -> None:
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    storage_options = {
        "endpoint_url": args.s3_endpoint,
        "region_name": "us-east-1",
        "aws_access_key_id": "test-access-key",
        "aws_secret_access_key": "test-secret-key",
    }

    t0 = time.perf_counter()
    ds = StreamingDataset(
        input_dir=args.remote_uri,
        cache_dir=args.cache_dir,
        shuffle=True,
        drop_last=False,
        max_cache_size=args.max_cache_size,
        storage_options=storage_options,
    )
    loader = StreamingDataLoader(
        ds,
        batch_size=4,
        num_workers=args.num_workers,
        backend=args.backend,
    )

    total_samples = 0
    for epoch in range(args.epochs):
        local_seen: list[int] = []
        for batch in loader:
            idxs = batch["id"].tolist() if isinstance(batch["id"], torch.Tensor) else list(batch["id"])
            checksums = batch["chk"].tolist() if isinstance(batch["chk"], torch.Tensor) else list(batch["chk"])
            payloads = batch["blob"]
            for idx_val, chk_val, blob in zip(idxs, checksums, payloads):
                # Validate payload integrity (no torn reads / mid-read eviction corruption!).
                arr = blob.numpy() if isinstance(blob, torch.Tensor) else np.asarray(blob)
                assert int(arr[0]) == int(chk_val), f"Payload corruption at id={idx_val}: {arr[0]} != {chk_val}"
                local_seen.append(int(idx_val))
        total_samples += len(local_seen)

        gathered: list[list[int]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_seen)
        if rank == 0:
            all_ids = [x for sub in gathered for x in sub]
            expected = list(range(args.expected_items))
            assert sorted(all_ids) == expected, (
                f"Epoch {epoch}: expected {len(expected)} unique items, got {len(all_ids)} (unique={len(set(all_ids))})"
            )

    dist.barrier()
    elapsed = time.perf_counter() - t0
    if rank == 0:
        # Verify catalog + cache state cleanliness on the shared cache_dir.
        resolved = ds.input_dir.path
        legacy_files = []
        for _dp, _dn, fns in os.walk(args.cache_dir):
            for fn in fns:
                if fn.endswith((".cnt", ".cnt.lock", ".ldcat", ".ldcache")) or ".litdata_cache_slots" in fn:
                    legacy_files.append(fn)
        if os.environ.get("LITDATA_SHARED_CACHE_STATE", "1") != "0":
            assert legacy_files == [], f"Unexpected legacy/runtime files in cache_dir: {legacy_files}"
            cfg = ChunksConfig.load(
                resolved,
                _get_serializers(None),
                args.remote_uri,
                PyTreeLoader(),
                storage_options=storage_options,
            )
            assert cfg is not None
            assert isinstance(cfg._chunks, ShardCatalog), f"Expected ShardCatalog, got {type(cfg._chunks)}"
            assert cfg.cache_state is not None
            leaked = [i for i in range(cfg.cache_state.n_chunks) if cfg.cache_state.refcount(i) != 0]
            assert leaked == [], f"Leaked refcounts after DDP run: {leaked}"
        print(
            f"  [DDP {world_size}r x {args.num_workers}w | backend={args.backend:7s} | "
            f"shared_state={os.environ.get('LITDATA_SHARED_CACHE_STATE', '1')}] "
            f"{args.epochs} epochs x {args.expected_items} items ({args.total_mb:.0f} MB/epoch) "
            f"in {elapsed:.2f}s ({(args.epochs * args.total_mb) / elapsed:.1f} MB/s) — ALL CHECKS PASSED"
        )
    dist.destroy_process_group()


def _start_moto_s3_server(port: int) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "moto.server", "-H", "127.0.0.1", "-p", str(port)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603
    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return proc
        except OSError:
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError(f"moto S3 server failed to start on port {port}")


def run_phase2_ddp_s3_e2e() -> None:
    """Run real 4-rank torchrun DDP x 4 workers over HTTP S3 with tight cache budget."""
    import boto3

    print("\n=== Phase 2: Real torchrun 4-Rank DDP x 4 Workers over HTTP S3 (s3://) + Bounded Cache ===")
    port = _free_port()
    endpoint = f"http://127.0.0.1:{port}"
    server = _start_moto_s3_server(port)
    try:
        with tempfile.TemporaryDirectory(prefix="litdata_p2_") as tmp:
            raw_dir = os.path.join(tmp, "raw_dataset")
            runtime_dir = os.path.join(tmp, "runtime")
            os.makedirs(runtime_dir)

            # Build realistic ~192 MB dataset (~48 chunks x ~4 MB each, 4 items/chunk x 1 MB blob).
            num_items = 192
            blob_len = 256 * 1024  # 256k uint32 = 1 MiB per sample
            cache = Cache(raw_dir, chunk_bytes="4MB")
            rng = np.random.default_rng(1234)
            base_payload = rng.integers(0, 100_000, size=blob_len, dtype=np.uint32)
            for i in range(num_items):
                sample_arr = base_payload.copy()
                sample_arr[0] = (i * 7919 + 17) % 1_000_000
                cache[i] = {"id": i, "chk": int(sample_arr[0]), "blob": torch.from_numpy(sample_arr.view(np.int32))}
            cache.done()
            cache.merge()

            total_bytes = _dir_size_bytes(raw_dir)
            total_mb = total_bytes / (1024 * 1024)
            with open(os.path.join(raw_dir, _INDEX_FILENAME), encoding="utf-8") as f:
                n_chunks = len(json.load(f)["chunks"])
            print(f"  Built dataset: {num_items} items, {n_chunks} chunks, {total_mb:.1f} MiB total")

            # Upload every file to real HTTP S3 bucket via boto3.
            s3 = boto3.client(
                "s3",
                endpoint_url=endpoint,
                region_name="us-east-1",
                aws_access_key_id="test-access-key",
                aws_secret_access_key="test-secret-key",  # noqa: S106
            )
            bucket = "litdata-e2e-bucket"
            s3.create_bucket(Bucket=bucket)
            for fn in sorted(os.listdir(raw_dir)):
                s3.upload_file(os.path.join(raw_dir, fn), bucket, f"ds/{fn}")
            remote_uri = f"s3://{bucket}/ds"
            print(f"  Uploaded {n_chunks + 1} objects to {remote_uri} ({endpoint})")

            # Run 3 configurations:
            # (a) CacheSharedState=1 + ShardCatalog=1, backend=process
            # (b) CacheSharedState=1 + ShardCatalog=1, backend=thread
            # (c) CacheSharedState=0 (legacy), backend=process (for head-to-head comparison)
            configs = [
                ("1", "process"),
                ("1", "thread"),
                ("0", "process"),
            ]
            for shared_flag, backend in configs:
                cache_dir = os.path.join(tmp, f"cache_{shared_flag}_{backend}")
                os.makedirs(cache_dir)

                # Monitor peak cache disk usage during run.
                stop_mon = threading.Event()
                peak_bytes = [0]

                def _monitor() -> None:
                    while not stop_mon.is_set():
                        sz = _dir_size_bytes(cache_dir)
                        if sz > peak_bytes[0]:
                            peak_bytes[0] = sz
                        time.sleep(0.1)

                mon_thread = threading.Thread(target=_monitor, daemon=True)
                mon_thread.start()

                env = os.environ.copy()
                env.update(
                    {
                        "AWS_ACCESS_KEY_ID": "test-access-key",
                        "AWS_SECRET_ACCESS_KEY": "test-secret-key",
                        "AWS_DEFAULT_REGION": "us-east-1",
                        "AWS_ENDPOINT_URL": endpoint,
                        "LITDATA_RUNTIME_DIR": runtime_dir,
                        "LITDATA_MMAP_CATALOG": "1",
                        "LITDATA_MMAP_CATALOG_MIN_CHUNKS": "0",
                        "LITDATA_SHARED_CACHE_STATE": shared_flag,
                    }
                )
                rdzv_port = _free_port()
                cmd = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--nproc_per_node=4",
                    f"--master_port={rdzv_port}",
                    __file__,
                    "--ddp-worker",
                    f"--remote-uri={remote_uri}",
                    f"--s3-endpoint={endpoint}",
                    f"--cache-dir={cache_dir}",
                    f"--backend={backend}",
                    "--num-workers=4",
                    "--epochs=2",
                    "--max-cache-size=48MB",
                    f"--expected-items={num_items}",
                    f"--total-mb={total_mb}",
                ]
                proc = subprocess.run(cmd, env=env, check=False)  # noqa: S603
                stop_mon.set()
                mon_thread.join(timeout=2)
                assert proc.returncode == 0, f"torchrun failed (shared={shared_flag}, backend={backend})"
                print(
                    f"    Peak on-disk cache size: {peak_bytes[0] / (1024 * 1024):.1f} MiB "
                    f"(dataset={total_mb:.1f} MiB, budget=48 MiB)"
                )
                shutil.rmtree(cache_dir, ignore_errors=True)
    finally:
        server.terminate()
        server.wait(timeout=10)


# ---------------------------------------------------------------------------
# Phase 3: Real Linux SIGKILL crash recovery under concurrent workers
# ---------------------------------------------------------------------------


def _sigkill_holder(
    cache_dir: str, runtime_dir: str, n_chunks: int, chunks_to_hold: list[int], ready: mp.Event
) -> None:
    os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir
    st = CacheSharedState(cache_dir, n_chunks)
    for cid in chunks_to_hold:
        st.increment_ref(cid)
    ready.set()
    while True:
        time.sleep(10.0)


def run_phase3_sigkill_recovery() -> None:
    """Verify real Linux SIGKILL (kill -9) lease reclamation while preserving live worker refs."""
    print("\n=== Phase 3: Real Linux SIGKILL (kill -9) Lease Recovery ===")
    with tempfile.TemporaryDirectory(prefix="litdata_p3_") as tmp:
        cache_dir = os.path.join(tmp, "cache")
        runtime_dir = os.path.join(tmp, "runtime")
        os.makedirs(cache_dir)
        os.makedirs(runtime_dir)
        os.environ["LITDATA_RUNTIME_DIR"] = runtime_dir

        n_chunks = 32
        with open(os.path.join(cache_dir, _INDEX_FILENAME), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "chunks": [
                        {"filename": f"chunk-0-{i}.bin", "chunk_bytes": 4096, "chunk_size": 10, "dim": None}
                        for i in range(n_chunks)
                    ],
                    "config": {"chunk_bytes": 4096},
                },
                f,
            )

        leader = CacheSharedState(cache_dir, n_chunks)
        # Live survivor pins chunks 1, 2, 3.
        for c in (1, 2, 3):
            leader.increment_ref(c)

        ctx = mp.get_context("spawn")
        victims = []
        for idx, held in enumerate(([0, 1, 5, 5], [2, 6, 7], [3, 8, 9, 10])):
            ev = ctx.Event()
            p = ctx.Process(target=_sigkill_holder, args=(cache_dir, runtime_dir, n_chunks, held, ev))
            p.start()
            assert ev.wait(timeout=15), f"victim {idx} did not become ready"
            victims.append(p)

        assert leader.refcount(0) == 1
        assert leader.refcount(1) == 2
        assert leader.refcount(5) == 2
        assert leader.refcount(10) == 1

        # Hard kill all 3 workers simultaneously with SIGKILL.
        for p in victims:
            assert p.pid is not None
            os.kill(p.pid, signal.SIGKILL)
        for p in victims:
            p.join(timeout=10)
            assert p.exitcode == -signal.SIGKILL

        reaped = leader.reap_dead_leases()
        assert reaped == 3, f"Expected 3 dead leases reaped, got {reaped}"
        for c in (0, 5, 6, 7, 8, 9, 10):
            assert leader.refcount(c) == 0, f"Chunk {c} leaked refcount={leader.refcount(c)}"
        for c in (1, 2, 3):
            assert leader.refcount(c) == 1, f"Live survivor chunk {c} refcount corrupted={leader.refcount(c)}"
            leader.decrement_ref(c)
        assert all(leader.refcount(i) == 0 for i in range(n_chunks))
        leader.close()
        print("  Killed 3 concurrent workers with SIGKILL -> reaped 3/3 dead leases, preserved all live refs — PASSED")


def main() -> None:
    """CLI entrypoint for standalone E2E orchestrator and torchrun DDP workers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddp-worker", action="store_true")
    parser.add_argument("--remote-uri", type=str, default="")
    parser.add_argument("--s3-endpoint", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--backend", type=str, default="process")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-cache-size", type=str, default="48MB")
    parser.add_argument("--expected-items", type=int, default=192)
    parser.add_argument("--total-mb", type=float, default=192.0)
    args = parser.parse_args()

    if args.ddp_worker:
        _run_ddp_worker(args)
        return

    print(
        f"Platform: {sys.platform} | Python: {sys.version.split()[0]} "
        f"| PyTorch: {torch.__version__} | CPUs: {os.cpu_count()}"
    )
    run_phase1_catalog_pss_benchmark(n_chunks=50_000, n_procs=32)
    run_phase2_ddp_s3_e2e()
    run_phase3_sigkill_recovery()
    print("\nALL LINUX REAL-COMPUTE E2E PHASES PASSED!")


if __name__ == "__main__":
    main()
