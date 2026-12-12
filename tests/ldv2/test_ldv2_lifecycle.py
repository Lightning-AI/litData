# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Comprehensive end-to-end integration tests for LDV2 (`DatasetRepo`, `StreamingDataset`, CLI, fork-safety)."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from torch.utils.data import DataLoader

from litdata._rust import get_rust_module

if get_rust_module() is None:
    pytest.skip("litdata._litdata_rs extension is not available", allow_module_level=True)

import litdata as ld
from litdata.ldv2 import (
    AmbiguousMergeBaseError,
    AmbiguousRefError,
    BranchExistsError,
    MergeConflictError,
    SchemaEvolutionError,
    TagExistsError,
    ViewExistsError,
    col,
)
from litdata.ldv2 import cli as ldv2_cli


def _sample_rows(start: int, count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": i,
            "score": np.float32(i / 100.0),
            "label": np.int32(i % 5),
            "text": f"sample-{i}",
            "vec": np.array([float(i), float(i) * 0.5, -float(i), 1.0], dtype=np.float32),
            "raw": f"bytes-{i}".encode(),
        }
        for i in range(start, start + count)
    ]


@pytest.mark.parametrize("backend", ["local", "memory"])
def test_full_lifecycle_local_and_cloud_memory(tmp_path: Path, backend: str) -> None:
    """Tests optimize, append, sidecars, views + ZoneMap pruning, schema ops, tx, rollback, diff, log, verify."""
    uri = str(tmp_path / "repo") if backend == "local" else f"memory://lifecycle-{uuid.uuid4().hex}"
    cache_dir = str(tmp_path / "cache") if backend == "memory" else None

    repo = ld.DatasetRepo(uri, cache_dir=cache_dir)
    assert not repo.is_initialized()

    # 1. Initial optimize
    s1 = repo.optimize(None, _sample_rows(0, 120), chunk_size=30, message="v1 ingest", author="tester")
    assert repo.is_initialized()
    assert s1.seq == 1
    assert s1.total_rows == 120
    assert s1.total_chunks == 4
    assert set(s1.columns) == {"id", "score", "label", "text", "vec", "raw"}

    # Duplicate create raises BranchExistsError
    with pytest.raises(BranchExistsError):
        repo.optimize(None, _sample_rows(0, 10), mode="create")

    # 2. Take & Head & Column Projection
    h = s1.head(3, columns=["id", "text"])
    assert h == {"id": [0, 1, 2], "text": ["sample-0", "sample-1", "sample-2"]}
    t = s1.take([0, 29, 30, 119], columns=["id", "vec"])
    assert t["id"] == [0, 29, 30, 119]
    assert np.allclose(t["vec"][3], [119.0, 59.5, -119.0, 1.0])

    # 3. Append
    s2 = repo.branch("main").append(_sample_rows(120, 60), chunk_size=30, message="append 60")
    assert s2.seq == 2
    assert s2.total_rows == 180
    assert s2.total_chunks == 6
    assert s2.parent_ids == [s1.id]

    # 4. Zero-rewrite sidecar add_columns
    s3 = repo.branch("main").add_columns(
        lambda b: {
            "quality": np.asarray(b["score"], dtype=np.float32) * 10.0,
            "is_hi": (np.asarray(b["id"], dtype=np.int64) >= 90).tolist(),
        },
        input_columns=["score", "id"],
        layer="quality_v1",
        message="add quality sidecar",
    )
    assert s3.seq == 3
    assert "quality_v1" in s3.sidecar_layers
    assert "quality" in s3.columns
    assert "is_hi" in s3.columns
    taken = s3.take([0, 90, 179], columns=["id", "quality", "is_hi"])
    assert taken["id"] == [0, 90, 179]
    assert taken["is_hi"] == [False, True, True]
    assert pytest.approx(taken["quality"][1], rel=1e-4) == 9.0

    # 5. Selection view with ZoneMap pruning + f32 weights!
    # Spy on `_read_chunk_columns` to PROVE ZoneMap pruning skips the first 4 chunks (ids 0..119)!
    reads_called = 0
    orig_read = ld.ldv2.repo.Snapshot._read_chunk_columns

    def _counting_read(self_snap: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal reads_called
        reads_called += 1
        return orig_read(self_snap, *args, **kwargs)

    ld.ldv2.repo.Snapshot._read_chunk_columns = _counting_read  # type: ignore[method-assign]
    try:
        s4 = repo.branch("main").create_view(
            "top_rows",
            where=(col("id") >= 120) & (col("label") != 0),
            weights=col("score") + 0.1,
            message="filtered view",
        )
    finally:
        ld.ldv2.repo.Snapshot._read_chunk_columns = orig_read  # type: ignore[method-assign]

    # 6 total chunks, chunks 0..3 have id max <= 119 so ZoneMaps MUST prune all 4 of them!
    assert reads_called == 2, f"Expected ZoneMap pruning to read only 2/6 chunks, got {reads_called}"
    assert "top_rows" in s4.views
    with pytest.raises(ViewExistsError):
        repo.branch("main").create_view("top_rows", where=col("id") >= 100)

    with s4.stream(view="top_rows", columns=["id", "label", "quality"]) as ds_view:
        view_rows = list(ds_view)
    expected_ids = [i for i in range(120, 180) if i % 5 != 0]
    assert [r["id"] for r in view_rows] == expected_ids

    # 6. Atomic Transaction (rename + cast widen + drop in ONE snapshot commit!)
    with repo.branch("main").transaction(message="schema tidy") as tx:
        tx.rename_columns({"text": "caption"})
        tx.cast_columns({"label": "int64", "score": "float64"})
        tx.drop_columns(["raw"])
    s5 = tx.committed_snapshot
    assert s5 is not None
    assert s5.seq == 5
    assert "caption" in s5.columns
    assert "text" not in s5.columns
    assert "raw" not in s5.columns
    widened = s5.take([5], columns=["caption", "label", "score"])
    assert widened["caption"] == ["sample-5"]
    assert widened["label"] == [0]
    assert pytest.approx(widened["score"][0], rel=1e-5) == 0.05

    # Narrowing cast MUST be rejected
    with pytest.raises(SchemaEvolutionError):
        repo.branch("main").cast_columns({"label": "int16"})

    # 7. Tags + Ancestry `~N` + AmbiguousRefError
    tag = repo.create_tag("release-1", ref="main~2", message="pin s3")
    assert tag.snapshot_id == s3.id
    with pytest.raises(TagExistsError):
        repo.create_tag("release-1", ref="main")
    assert repo.ref("main~4").id == s1.id

    # Create branch with same name as tag -> `repo.ref("release-1")` MUST raise AmbiguousRefError!
    repo.create_branch("release-1", source=s2)
    with pytest.raises(AmbiguousRefError):
        repo.ref("release-1")
    assert repo.branch("release-1").snapshot().id == s2.id
    assert repo.tag("release-1").snapshot_id == s3.id

    # 8. Rollback (auditable new commit preserving next_column_id & tombstones!)
    s6 = repo.branch("main").rollback(s3.id, message="undo schema tidy")
    assert s6.seq == 6
    assert s6.rollback_of == s3.id
    assert s6.parent_ids == [s5.id]
    assert "text" in s6.columns
    assert "raw" in s6.columns
    # next_column_id MUST remain monotonic across rollback!
    assert int(s6._root["meta"]["next_column_id"]) >= int(s5._root["meta"]["next_column_id"])

    # 9. Diff, Log, Verify(deep=True)
    diff = repo.diff(s1.id, s5.id)
    assert len(diff.chunks_added) == 2
    assert "quality_v1" in diff.sidecar_layers_added
    assert "top_rows" in diff.views_added
    assert "raw" in diff.columns_removed

    history = repo.log("main", limit=10)
    assert [s.seq for s in history] == [6, 5, 4, 3, 2, 1]

    vr = repo.verify("main", deep=True)
    assert vr.ok
    assert vr.chunks_checked == 6
    assert vr.sidecar_chunks_checked == 6

    # Check NodeCache stats on memory backend
    if cache_dir is not None:
        stats = repo.cache_stats()
        assert stats is not None
        assert stats["cache_hit_bytes"] > 0


def test_three_way_merge_and_conflicts_and_criss_cross(tmp_path: Path) -> None:
    """Tests disjoint zero-copy 3-way merge, schema conflict detection, and AmbiguousMergeBaseError."""
    repo = ld.DatasetRepo(str(tmp_path / "merge_repo"))
    s1 = repo.optimize(None, _sample_rows(0, 40), chunk_size=20, message="base")

    # Fork two feature branches off s1
    b_left = repo.create_branch("feat-left", source=s1)
    b_right = repo.create_branch("feat-right", source=s1)

    # Disjoint changes: left appends rows + adds sidecar A; right adds sidecar B + view V
    b_left.append(_sample_rows(40, 20), chunk_size=20, message="left append")
    b_left.add_columns(
        lambda b: {"left_col": np.asarray(b["id"], dtype=np.int64) * 2},
        input_columns=["id"],
        layer="left_layer",
    )
    b_right.add_columns(
        lambda b: {"right_col": np.asarray(b["id"], dtype=np.int64) + 1000},
        input_columns=["id"],
        layer="right_layer",
    )
    b_right.create_view("evens", where=(col("id") % 2) == 0)

    # Merge feat-left -> main (fast-forward!), then 3-way merge feat-right -> main!
    s_ff = repo.branch("main").merge("feat-left")
    assert s_ff.total_rows == 60
    s_merged = repo.branch("main").merge("feat-right", message="merge right into main")
    assert len(s_merged.parent_ids) == 2
    assert s_merged.total_rows == 60
    assert {"left_col", "right_col"}.issubset(set(s_merged.columns))
    assert "evens" in s_merged.views

    # Check values across BOTH base rows (0..39) and appended rows (40..59: right_layer wasn't computed -> None!)
    t = s_merged.take([0, 10, 45], columns=["id", "left_col", "right_col"])
    assert t["left_col"] == [0, 20, 90]
    assert t["right_col"] == [1000, 1010, None]
    assert repo.verify("main", deep=True).ok

    # Schema rename conflict test
    b_c1 = repo.create_branch("conf-1", source=s1)
    b_c2 = repo.create_branch("conf-2", source=s1)
    b_c1.rename_columns({"text": "text_a"})
    b_c2.rename_columns({"text": "text_b"})
    with pytest.raises(MergeConflictError):
        b_c1.merge("conf-2")

    # Criss-cross DAG -> AmbiguousMergeBaseError!
    # Build two branches x and y that cross-merge s1's children so there are TWO distinct LCAs
    bx = repo.create_branch("cc-x", source=s1)
    by = repo.create_branch("cc-y", source=s1)
    sx1 = bx.add_columns(lambda b: {"cx": b["id"]}, input_columns=["id"], layer="lx1")
    sy1 = by.add_columns(lambda b: {"cy": b["id"]}, input_columns=["id"], layer="ly1")
    bx_copy = repo.create_branch("cc-x2", source=sx1)
    by_copy = repo.create_branch("cc-y2", source=sy1)
    # Cross merge: cc-x2 merges sy1; cc-y2 merges sx1 -> now BOTH sx1 and sy1 are LCAs of (cc-x2, cc-y2)!
    bx_copy.merge(sy1.id)
    by_copy.merge(sx1.id)
    with pytest.raises(AmbiguousMergeBaseError):
        bx_copy.merge("cc-y2")


def test_end_to_end_encryption_and_wrong_key_rejection(tmp_path: Path) -> None:
    """Verifies AES-256-GCM + HKDF-SHA256 authenticated `.ld2`, `.col.ld2`, and `LDSM` end to end."""
    dek = os.urandom(32)
    wrong_dek = os.urandom(32)
    uri = str(tmp_path / "enc_repo")

    repo = ld.DatasetRepo(uri, dek_map={42: dek}, default_key_id=42, require_encryption=True)
    s1 = repo.optimize(None, _sample_rows(0, 50), chunk_size=25, message="encrypted init")
    s2 = repo.branch("main").add_columns(
        lambda b: {"secret_mul": np.asarray(b["id"], dtype=np.int64) * 3},
        input_columns=["id"],
        layer="secret_sidecar",
    )
    assert s1.total_rows == 50
    assert s2.take([0, 49], columns=["id", "secret_mul"]) == {"id": [0, 49], "secret_mul": [0, 147]}
    assert repo.verify("main", deep=True).ok

    # Verify raw `.ld2` on disk does NOT contain plaintext strings!
    ld2_files = list((tmp_path / "enc_repo" / "chunks").rglob("*.ld2"))
    assert len(ld2_files) == 2
    for f in ld2_files:
        assert b"sample-10" not in f.read_bytes()

    # Opening with wrong key or no key MUST fail!
    bad_repo = ld.DatasetRepo(uri, dek_map={42: wrong_dek}, require_encryption=True)
    with pytest.raises(ValueError, match="Crypto|AuthTag|failed"):
        bad_repo.branch("main").snapshot()

    no_key_repo = ld.DatasetRepo(uri)
    with pytest.raises(ValueError, match="Crypto|KeyRing|AuthTag"):
        no_key_repo.branch("main").snapshot()


def test_streaming_dataset_autodetect_resume_and_dataloader_fork(tmp_path: Path) -> None:
    """Verifies StreamingDataset v2 auto-detection, mid-epoch resume, shuffle determinism, and DataLoader fork()."""
    uri = str(tmp_path / "stream_repo")
    repo = ld.DatasetRepo(uri)
    repo.optimize(None, _sample_rows(0, 160), chunk_size=20, message="stream init")

    # Auto-detect LDV2 via `refs/branches/main`!
    ds = ld.StreamingDataset(uri, shuffle=True, seed=123, columns=["id", "score"])
    assert len(ds) == 160

    # Full epoch deterministic ordering
    epoch0_a = [r["id"] for r in ds]
    epoch0_b = [r["id"] for r in ld.StreamingDataset(uri, shuffle=True, seed=123, columns=["id", "score"])]
    assert epoch0_a == epoch0_b
    assert sorted(epoch0_a) == list(range(160))

    # Epoch 1 differs from epoch 0
    ds.set_epoch(1)
    epoch1 = [r["id"] for r in ds]
    assert epoch1 != epoch0_a
    assert sorted(epoch1) == list(range(160))

    # Mid-epoch checkpoint & resume!
    ds_part = ld.StreamingDataset(uri, shuffle=True, seed=123, columns=["id"])
    it = iter(ds_part)
    first_55 = [next(it)["id"] for _ in range(55)]
    ckpt = ds_part.state_dict()
    assert ckpt["rows_yielded"] == 55

    ds_resumed = ld.StreamingDataset(uri, shuffle=True, seed=123, columns=["id"])
    ds_resumed.load_state_dict(ckpt)
    rest = [r["id"] for r in ds_resumed]
    assert first_55 + rest == epoch0_a

    # Multi-worker PyTorch DataLoader with real fork() / multiprocessing!
    ds_mp = ld.StreamingDataset(uri, shuffle=False, columns=["id", "label"])
    loader = DataLoader(ds_mp, batch_size=16, num_workers=2)
    seen_ids: list[int] = []
    for batch in loader:
        seen_ids.extend(batch["id"].tolist())
    assert sorted(seen_ids) == list(range(160))

    # Verify `format="v1"` bypasses LDV2 (tries v1 index.json and fails on a pure LDV2 dir)
    with pytest.raises((FileNotFoundError, RuntimeError, ValueError), match="index|No such file|not found|cache"):
        ld.StreamingDataset(uri, format="v1")


def test_cli_commands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercises all `litdata` LDV2 CLI subcommands."""
    uri = str(tmp_path / "cli_repo")
    repo = ld.DatasetRepo(uri)
    s1 = repo.optimize(None, _sample_rows(0, 20), chunk_size=10, message="cli-init")
    repo.branch("main").append(_sample_rows(20, 10), chunk_size=10, message="cli-append")

    assert ldv2_cli.main(["info", uri]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["total_rows"] == 30

    assert ldv2_cli.main(["log", uri]) == 0
    log_out = capsys.readouterr().out
    assert "cli-append" in log_out
    assert "cli-init" in log_out

    assert ldv2_cli.main(["branch", uri, "dev"]) == 0
    assert ldv2_cli.main(["branches", uri]) == 0
    br_out = capsys.readouterr().out
    assert "main" in br_out
    assert "dev" in br_out

    assert ldv2_cli.main(["tag", uri, "v1.0", "--ref", s1.id]) == 0
    assert ldv2_cli.main(["tags", uri]) == 0
    assert "v1.0" in capsys.readouterr().out

    assert ldv2_cli.main(["diff", uri, s1.id, "main"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert len(diff_out["chunks_added"]) == 1

    assert ldv2_cli.main(["verify", uri, "--deep"]) == 0
    vf_out = json.loads(capsys.readouterr().out)
    assert vf_out["ok"] is True

    assert ldv2_cli.main(["inspect", uri, "--limit", "2"]) == 0
    insp_out = json.loads(capsys.readouterr().out)
    assert len(insp_out["id"]) == 2

    assert ldv2_cli.main(["rollback", uri, s1.id]) == 0
    capsys.readouterr()
    assert repo.branch("main").snapshot().total_rows == 20

    assert ldv2_cli.main(["gc", uri, "--dry-run"]) == 0
    gc_out = json.loads(capsys.readouterr().out)
    assert gc_out["dry_run"] is True
