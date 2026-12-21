"""Tests for cgroup- and topology-aware machine resource auto-tuning."""

from __future__ import annotations

from litdata.utilities.resources import (
    HardwareProfile,
    default_async_prefetch_ram_budget,
    default_ldv2_prefetcher_inflight,
    default_snapshot_prefetch,
    recommend_num_workers,
)

_GIB = 1024 * 1024 * 1024
_MIB = 1024 * 1024


def test_snapshot_prefetch_scales_across_skus():
    small_cpu = HardwareProfile(node_cpus=4, node_ram_bytes=8 * _GIB, local_world_size=1, is_free_threaded=False)
    h200_1 = HardwareProfile(node_cpus=24, node_ram_bytes=108 * _GIB, local_world_size=1, is_free_threaded=False)
    h200_2 = HardwareProfile(node_cpus=48, node_ram_bytes=216 * _GIB, local_world_size=1, is_free_threaded=False)
    h200_4 = HardwareProfile(node_cpus=96, node_ram_bytes=432 * _GIB, local_world_size=1, is_free_threaded=False)
    h200_8 = HardwareProfile(node_cpus=192, node_ram_bytes=1700 * _GIB, local_world_size=1, is_free_threaded=False)

    # Remote prefetch scales smoothly without over-fetching on small nodes
    assert default_snapshot_prefetch(is_local=False, profile=small_cpu) == 6
    assert default_snapshot_prefetch(is_local=False, profile=h200_1) == 8
    assert default_snapshot_prefetch(is_local=False, profile=h200_2) == 12
    assert default_snapshot_prefetch(is_local=False, profile=h200_4) == 16
    assert default_snapshot_prefetch(is_local=False, profile=h200_8) == 24

    # Local NVMe stays compact to avoid L3 cache thrashing
    assert default_snapshot_prefetch(is_local=True, profile=small_cpu) == 2
    assert default_snapshot_prefetch(is_local=True, profile=h200_1) == 4
    assert default_snapshot_prefetch(is_local=True, profile=h200_2) == 4
    assert default_snapshot_prefetch(is_local=True, profile=h200_4) == 8
    assert default_snapshot_prefetch(is_local=True, profile=h200_8) == 8


def test_snapshot_prefetch_ram_safety_cap():
    tiny = HardwareProfile(node_cpus=32, node_ram_bytes=1 * _GIB, local_world_size=1, is_free_threaded=False)
    # 15% of 1 GiB = 153 MiB -> at 64 MiB/chunk, capped at 2 chunks!
    assert default_snapshot_prefetch(is_local=False, avg_chunk_bytes=64 * _MIB, profile=tiny) == 2


def test_ldv2_prefetcher_inflight_and_async_budget():
    h200_4_ddp = HardwareProfile(node_cpus=96, node_ram_bytes=432 * _GIB, local_world_size=4, is_free_threaded=False)
    assert default_ldv2_prefetcher_inflight(num_workers=4, profile=h200_4_ddp) == 3
    assert default_ldv2_prefetcher_inflight(num_workers=8, profile=h200_4_ddp) == 2

    tight_ram = HardwareProfile(node_cpus=16, node_ram_bytes=4 * _GIB, local_world_size=1, is_free_threaded=False)
    assert default_ldv2_prefetcher_inflight(num_workers=8, avg_chunk_bytes=64 * _MIB, profile=tight_ram) == 1
    assert default_async_prefetch_ram_budget(profile=tight_ram) == int(4 * _GIB * 0.15)


def test_recommend_num_workers_scales_with_gil_and_ddp():
    h200_1_gil = HardwareProfile(node_cpus=24, node_ram_bytes=108 * _GIB, local_world_size=1, is_free_threaded=False)
    h200_1_ft = HardwareProfile(node_cpus=24, node_ram_bytes=108 * _GIB, local_world_size=1, is_free_threaded=True)
    h200_4_ddp_gil = HardwareProfile(
        node_cpus=96, node_ram_bytes=432 * _GIB, local_world_size=4, is_free_threaded=False
    )
    h200_4_ddp_ft = HardwareProfile(node_cpus=96, node_ram_bytes=432 * _GIB, local_world_size=4, is_free_threaded=True)

    assert recommend_num_workers(profile=h200_1_gil) == 8
    assert recommend_num_workers(profile=h200_1_ft) == 16
    assert recommend_num_workers(profile=h200_4_ddp_gil) == 8
    assert recommend_num_workers(profile=h200_4_ddp_ft) == 16
