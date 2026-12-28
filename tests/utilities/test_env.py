import torch

from litdata.utilities.env import _DistributedEnv


def test_distributed_env_from_env(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("GLOBAL_RANK", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("NNODES", "2")

    dist_env = _DistributedEnv.detect()
    assert dist_env.world_size == 2
    assert dist_env.global_rank == 1
    assert dist_env.num_nodes == 2


def test_torchrun_rank_before_init(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.delenv("GLOBAL_RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")

    dist_env = _DistributedEnv.detect()
    assert dist_env.world_size == 4
    assert dist_env.global_rank == 3


def test_rank_without_world_size_is_ignored(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.delenv("GLOBAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("RANK", "3")

    assert _DistributedEnv.detect().global_rank == 0


def test_process_group_rank_takes_precedence_over_torchrun(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("GLOBAL_RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")

    assert _DistributedEnv.detect().global_rank == 2
