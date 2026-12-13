# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cgroup- and topology-aware machine resource detection & auto-tuning for LitData.

Scales prefetch depth, cloud concurrency, and worker recommendations cleanly across
everything from 4-vCPU containers and 1xH200 VMs up to 8xH200 (192-vCPU) DDP nodes.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

_GIB = 1024 * 1024 * 1024
_MIB = 1024 * 1024


def _parse_cgroup_cpu_quota() -> float | None:
    """Return Linux cgroup v2/v1 CPU core quota, or ``None`` if unconstrained."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as fh:
            parts = fh.read().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return quota / period
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as fq:
            quota = int(fq.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as fp:
            period = int(fp.read().strip())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def _parse_cgroup_available_ram() -> int | None:
    """Return Linux cgroup v2/v1 remaining memory budget in bytes, or ``None``."""
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as fh:
            raw = fh.read().strip()
        if raw != "max":
            limit = int(raw)
            if 0 < limit < (1 << 60):
                try:
                    with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as fc:
                        used = int(fc.read().strip())
                except (OSError, ValueError):
                    used = 0
                return max(64 * _MIB, limit - used)
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes", encoding="utf-8") as fh:
            limit = int(fh.read().strip())
        if 0 < limit < (1 << 60):
            try:
                with open("/sys/fs/cgroup/memory/memory.usage_in_bytes", encoding="utf-8") as fc:
                    used = int(fc.read().strip())
            except (OSError, ValueError):
                used = 0
            return max(64 * _MIB, limit - used)
    except (OSError, ValueError):
        pass
    return None


def _host_available_ram_bytes() -> int | None:
    """Return host ``MemAvailable`` from ``/proc/meminfo``, or ``None`` if unavailable."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            fallback = 0
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
                if line.startswith(("MemFree:", "Cached:")):
                    fallback += int(line.split()[1]) * 1024
            return fallback or None
    except (OSError, ValueError, IndexError):
        return None


def effective_available_ram_bytes() -> int | None:
    """Return ``min(host MemAvailable, cgroup memory remaining)`` in bytes."""
    host = _host_available_ram_bytes()
    cg = _parse_cgroup_available_ram()
    if host is not None and cg is not None:
        return min(host, cg)
    return cg if cg is not None else host


@dataclass(frozen=True)
class HardwareProfile:
    """Effective hardware resources available to the current process/rank."""

    node_cpus: int
    node_ram_bytes: int | None
    local_world_size: int
    is_free_threaded: bool

    @property
    def cpus_per_rank(self) -> int:
        return max(1, self.node_cpus // max(1, self.local_world_size))

    @property
    def ram_per_rank_bytes(self) -> int | None:
        if self.node_ram_bytes is None:
            return None
        return max(64 * _MIB, self.node_ram_bytes // max(1, self.local_world_size))


def detect_hardware_profile() -> HardwareProfile:
    """Detect cgroup- and DDP-aware CPU/RAM resources for the current process."""
    host_cpus = max(1, os.cpu_count() or 4)
    cg_cpus = _parse_cgroup_cpu_quota()
    node_cpus = max(1, min(host_cpus, int(math.ceil(cg_cpus)))) if cg_cpus is not None else host_cpus

    local_ws_raw = os.environ.get("LOCAL_WORLD_SIZE", "1").strip()
    try:
        local_ws = max(1, min(64, int(local_ws_raw)))
    except ValueError:
        local_ws = 1

    gil_fn = getattr(sys, "_is_gil_enabled", None)
    is_ft = callable(gil_fn) and not bool(gil_fn())

    return HardwareProfile(
        node_cpus=node_cpus,
        node_ram_bytes=effective_available_ram_bytes(),
        local_world_size=local_ws,
        is_free_threaded=is_ft,
    )


def default_snapshot_prefetch(
    *,
    is_local: bool,
    avg_chunk_bytes: int = 64 * _MIB,
    profile: HardwareProfile | None = None,
) -> int:
    """Resource-aware default chunk prefetch window for ``Snapshot.iter_batches()``.

    Calibrated empirically across 1x/2x/4x/8x H200:
    - Remote stores: 8 on <=32c/rank (1xH200), 12 on <=64c/rank (2xH200),
      16 on <=128c/rank (4xH200), 24 on >128c/rank (8xH200).
    - Local NVMe: 4 on <=48c/rank (1x/2xH200 — avoids L3 cache thrashing), 8 on >48c/rank.
    Always bounded so prefetched chunks stay within ~15% of per-rank available RAM.
    """
    prof = profile or detect_hardware_profile()
    cpr = prof.cpus_per_rank
    if is_local:
        base = 2 if cpr <= 4 else (4 if cpr <= 48 else 8)
    else:
        if cpr <= 8:
            base = 6
        elif cpr <= 32:
            base = 8
        elif cpr <= 64:
            base = 12
        elif cpr <= 128:
            base = 16
        else:
            base = 24

    ram_p = prof.ram_per_rank_bytes
    if ram_p is not None and avg_chunk_bytes > 0:
        # Keep in-flight materialized chunk window <= ~15% of per-rank available RAM.
        ram_cap = max(2, int((ram_p * 0.15) // max(avg_chunk_bytes, _MIB)))
        base = min(base, ram_cap)
    return max(2, base)


def default_ldv2_prefetcher_inflight(
    *,
    num_workers: int = 1,
    avg_chunk_bytes: int = 64 * _MIB,
    profile: HardwareProfile | None = None,
) -> int:
    """RAM- and worker-aware per-worker chunk prefetch depth for ``Ldv2Prefetcher``."""
    prof = profile or detect_hardware_profile()
    workers = max(1, int(num_workers))
    base = 3 if workers <= 4 else 2
    ram_p = prof.ram_per_rank_bytes
    if ram_p is not None and avg_chunk_bytes > 0:
        # Keep workers * inflight * chunk_bytes <= ~15% of per-rank RAM.
        per_worker_budget = int((ram_p * 0.15) // workers)
        ram_cap = max(1, per_worker_budget // max(avg_chunk_bytes, _MIB))
        base = min(base, ram_cap)
    return max(1, min(3, base))


def default_async_prefetch_ram_budget(*, profile: HardwareProfile | None = None) -> int:
    """RAM-aware cap for v1 async chunk prefetch (replaces static 3 GiB constant)."""
    prof = profile or detect_hardware_profile()
    ram_p = prof.ram_per_rank_bytes
    if ram_p is None:
        return 3 * _GIB
    return max(256 * _MIB, min(3 * _GIB, int(ram_p * 0.15)))


def recommend_num_workers(*, profile: HardwareProfile | None = None) -> int:
    """Recommend an optimal ``StreamingDataLoader(num_workers=...)`` for the current node/rank.

    Respects cgroup CPU quota, ``LOCAL_WORLD_SIZE``, available RAM, and free-threaded
    Python (``GIL=0`` allows higher thread-worker concurrency with 2.5x lower RSS).
    """
    prof = profile or detect_hardware_profile()
    cpr = prof.cpus_per_rank
    if prof.is_free_threaded:
        # Free-threaded `thread` backend has ~2.5x lower RSS and zero IPC copy overhead.
        rec = max(2, min(16, (cpr * 2) // 3))
    else:
        # GIL `process` backend hits peak before OS-thread/fork overhead climbs (empirically 8/GPU on H200).
        rec = max(1, min(8, cpr // 3 if cpr >= 6 else max(1, cpr // 2)))

    ram_p = prof.ram_per_rank_bytes
    if ram_p is not None:
        est_worker_rss = 512 * _MIB if prof.is_free_threaded else 1536 * _MIB
        ram_cap = max(1, int((ram_p * 0.35) // est_worker_rss))
        rec = min(rec, ram_cap)
    return max(1, rec)
