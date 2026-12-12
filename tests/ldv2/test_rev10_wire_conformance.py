# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""End-to-end Python conformance tests for LDV2 Rev 10 wire-format & spec updates (M1–M8, D3–D12)."""

from __future__ import annotations

import json
import struct
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litdata import DatasetRepo, StreamingDataset, col
from litdata._rust import require_ldv2_rs
from litdata.ldv2.exceptions import VerificationError
from litdata.ldv2.snapshot import Snapshot
from litdata.ldv2.types import (
    COL_RES_FLAG_FALLBACK_TO_BASE,
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    TYPE_F32,
    TYPE_I64,
    TYPE_UTF8,
    decode_default_value_bytes,
    default_value_to_zone_map,
)
from litdata.streaming.item_loader import TokensLoader

rs = require_ldv2_rs()


def test_rev10_o1_total_bytes_and_page_chunk_prefix_and_view_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M7: `total_bytes` is O(1) from LDSM metadata (0 page fetches) & view `take` uses `view_page_row_prefix`."""
    repo = DatasetRepo(str(tmp_path / "m7_repo"))
    rows = [{"id": i, "score": float(i % 7)} for i in range(60)]
    s1 = repo.optimize(None, rows, chunk_size=10)

    # Confirm LDSM carries Rev 10 fields
    assert int(s1._root["meta"]["total_base_bytes"]) > 0
    assert s1._root["base_pages"]["page_chunk_prefix"] == [0, 6]

    # Fresh repo instance: total_bytes MUST NOT load any LDPG page!
    repo2 = DatasetRepo(str(tmp_path / "m7_repo"))
    s1_fresh = repo2.snapshot(s1.id)
    page_loads = 0
    orig_load = Snapshot._load_base_page

    def _spy_load(self: Any, p_idx: int) -> Any:
        nonlocal page_loads
        page_loads += 1
        return orig_load(self, p_idx)

    monkeypatch.setattr(Snapshot, "_load_base_page", _spy_load)
    assert s1_fresh.total_bytes == int(s1._root["meta"]["total_base_bytes"])
    assert page_loads == 0

    # Append adds another page and updates total_base_bytes + page_chunk_prefix
    s2 = repo.branch("main").append([{"id": 60 + i, "score": float(i)} for i in range(20)], chunk_size=10)
    assert int(s2._root["meta"]["total_base_bytes"]) > int(s1._root["meta"]["total_base_bytes"])
    assert s2._root["base_pages"]["page_chunk_prefix"] == [0, 6, 8]

    # Selection view with uniform weights -> M8 UNIFORM_F32 + M7 view_page_row_prefix & view_page_weight_prefix
    s3 = repo.branch("main").create_view(
        "hi_uniform",
        where=col("id") >= 50,
        weights=lambda b: np.full(len(b["id"]), 2.5, dtype=np.float32),
    )
    v_entry = s3._view_entry("hi_uniform")
    assert v_entry["view_page_row_prefix"] == [0, 10, 30]
    assert v_entry["view_page_weight_prefix"] == pytest.approx([0.0, 25.0, 75.0])

    # Spot-take on page 1 ONLY (view index 15) must use view_page_row_prefix and NOT load page 0!
    repo3 = DatasetRepo(str(tmp_path / "m7_repo"))
    s3_fresh = repo3.snapshot(s3.id)
    loaded_pages: list[int] = []

    def _track_load(self: Any, p_idx: int) -> Any:
        loaded_pages.append(p_idx)
        return orig_load(self, p_idx)

    monkeypatch.setattr(Snapshot, "_load_base_page", _track_load)
    got = s3_fresh.take([15], columns=["id"], view="hi_uniform")
    assert got["id"] == [65]
    assert loaded_pages == [1], f"Expected O(log P) view take to load only page 1, got {loaded_pages}"


def test_rev10_sidecar_zonemap_pruning_and_fallback_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D7 + D8: sidecar ZoneMap pruning skips chunks, and missing sidecar slots resolve fallback / defaults."""
    repo = DatasetRepo(str(tmp_path / "d7_d8_repo"))
    rows = [{"id": i, "base_score": float(i)} for i in range(40)]
    repo.optimize(None, rows, chunk_size=10)

    # Enrich only chunks 2 & 3 with sidecar column `quality` in [20..39]
    s_sc = repo.branch("main").add_columns(
        lambda b: {"quality": np.asarray(b["id"], dtype=np.float32) * 10.0},
        input_columns=["id"],
        layer="q_layer",
        chunk_indices=[2, 3],
    )
    assert int(s_sc._root["sidecar_layers"][0]["total_bytes"]) > 0

    # D7: Create view with predicate on sidecar column `quality >= 350.0` -> MUST prune chunk 2 via sidecar ZoneMap!
    reads = 0
    orig_read = Snapshot._read_chunk_columns

    def _spy_read(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(Snapshot, "_read_chunk_columns", _spy_read)
    s_v = repo.branch("main").create_view("top_q", where=col("quality") >= 350.0)
    monkeypatch.setattr(Snapshot, "_read_chunk_columns", orig_read)
    # Chunks 0, 1 have no sidecar slot (None -> read to evaluate null mask); chunk 2 has max quality=290 -> PRUNED!
    # Only chunk 3 survives (350..390 -> 5 rows); chunk 2 MUST have been skipped (reads == 3, not 4).
    assert reads == 3
    assert s_v.take(list(range(5)), columns=["id"], view="top_q")["id"] == [35, 36, 37, 38, 39]

    # D8a: Direct unit check on decode_default_value_bytes & default_value_to_zone_map
    i64_col = {
        "logical_type_id": TYPE_I64,
        "flags": COL_SCHEMA_FLAG_HAS_DEFAULT,
        "default_value_bytes": list(struct.pack("<q", 42)),
    }
    assert decode_default_value_bytes(i64_col, 3).tolist() == [42, 42, 42]
    zm_i64 = default_value_to_zone_map(i64_col)
    assert zm_i64 is not None
    assert (col("x") > 42).zone_map_can_prune({"x": zm_i64}, rs.ldv2_zone_map_can_prune) is True
    assert (col("x") == 42).zone_map_can_prune({"x": zm_i64}, rs.ldv2_zone_map_can_prune) is False

    f32_col = {"logical_type_id": TYPE_F32, "default_value_bytes": list(struct.pack("<f", 1.5))}
    assert decode_default_value_bytes(f32_col, 2).tolist() == pytest.approx([1.5, 1.5])
    str_col = {"logical_type_id": TYPE_UTF8, "default_value_bytes": list(b"fallback")}
    assert decode_default_value_bytes(str_col, 2) == ["fallback", "fallback"]

    # D8b: Inject COL_RES_FLAG_FALLBACK_TO_BASE and COL_SCHEMA_FLAG_HAS_DEFAULT into snapshot metadata and verify reads!
    s_copy = repo.snapshot(s_sc.id)
    q_col = next(c for c in s_copy._root["schema"]["columns"] if c["name"] == "quality")
    q_lcid = int(q_col["logical_column_id"])
    q_res = next(r for r in s_copy._root["resolution"] if int(r["logical_column_id"]) == q_lcid)

    # First test HAS_DEFAULT on chunks 0 & 1 (where sidecar slot is None)
    q_col["flags"] = int(q_col["flags"]) | COL_SCHEMA_FLAG_HAS_DEFAULT
    q_col["default_value_bytes"] = list(struct.pack("<f", -9.5))
    got_def = s_copy.take([0, 15, 25], columns=["id", "quality"])
    assert got_def["quality"] == pytest.approx([-9.5, -9.5, 250.0])

    # Next test FALLBACK_TO_BASE pointing to base column `base_score` (flid of base_score)
    base_col = next(c for c in s_copy._root["schema"]["columns"] if c["name"] == "base_score")
    base_res = next(
        r for r in s_copy._root["resolution"] if int(r["logical_column_id"]) == int(base_col["logical_column_id"])
    )
    q_res["flags"] = int(q_res["flags"]) | COL_RES_FLAG_FALLBACK_TO_BASE
    q_res["fallback_layer_id"] = 0
    q_res["fallback_file_local_column_id"] = int(base_res["file_local_column_id"])
    got_fb = s_copy.take([3, 15, 25], columns=["id", "quality"])
    assert got_fb["quality"] == pytest.approx([3.0, 15.0, 250.0])


def _emit_bf16_fp8_row(idx: int) -> dict[str, Any]:
    import torch

    dtypes = [torch.bfloat16]
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        if hasattr(torch, name):
            dtypes.append(getattr(torch, name))
    sample: dict[str, Any] = {"id": idx}
    for dt in dtypes:
        base = torch.tensor([0.5 + idx, -1.25, 3.0, 0.0], dtype=torch.float32).to(dt)
        sample[str(dt).split(".")[-1]] = base
    return sample


def _emit_pytree_rename_row(i: int) -> dict[str, Any]:
    return {"meta": {"tag": f"t{i}"}, "val": np.int64(i * 3)}


def test_rev10_native_torch_bf16_and_fp8_roundtrip(tmp_path: Path) -> None:
    """M5: Native torch bfloat16 and float8_e4m3fn/e5m2/e4m3fnuz/e5m2fnuz roundtrip bit-exact via PyTree + LDV2."""
    torch = pytest.importorskip("torch")
    from litdata import optimize

    dtypes = [torch.bfloat16]
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        if hasattr(torch, name):
            dtypes.append(getattr(torch, name))

    expected = [_emit_bf16_fp8_row(i) for i in range(6)]
    out_dir = tmp_path / "bf16_fp8_ds"
    optimize(
        fn=_emit_bf16_fp8_row,
        inputs=list(range(len(expected))),
        output_dir=str(out_dir),
        num_workers=1,
        chunk_bytes="64MB",
        format="v2",
    )

    ds = StreamingDataset(input_dir=str(out_dir), shuffle=False)
    try:
        assert len(ds) == len(expected)
        for i in range(len(expected)):
            got = ds[i]
            assert got["id"] == i
            for dt in dtypes:
                k = str(dt).split(".")[-1]
                assert isinstance(got[k], torch.Tensor)
                assert got[k].dtype == dt
                assert torch.equal(got[k].view(torch.uint8), expected[i][k].view(torch.uint8))
    finally:
        ds._backend.close()


def test_rev10_pytree_survives_rename_columns(tmp_path: Path) -> None:
    """D4: `pytree_spec_json` binds `column_uuid` so `rename_columns` keeps PyTree decoding intact."""
    from litdata import optimize

    out_dir = tmp_path / "pytree_rename"
    optimize(
        fn=_emit_pytree_rename_row,
        inputs=list(range(8)),
        output_dir=str(out_dir),
        num_workers=1,
        chunk_bytes="64MB",
        format="v2",
    )

    repo = DatasetRepo(str(out_dir))
    snap = repo.branch("main").snapshot()
    spec_doc = json.loads(snap._root["schema"]["pytree_spec_json"])
    assert "leaf_col_uuids" in spec_doc
    assert len(spec_doc["leaf_col_uuids"]) == 2

    # Rename a PyTree leaf column (`__pt_1` -> `renamed_leaf`) — PyTreeRowDecoder resolves via `column_uuid`!
    repo.branch("main").rename_columns({"__pt_1": "renamed_leaf"})
    ds = StreamingDataset(input_dir=str(out_dir), shuffle=False)
    try:
        row0 = ds[0]
        assert row0["meta"] == {"tag": "t0"}
        assert int(row0["val"]) == 0
        row7 = ds[7]
        assert row7["meta"] == {"tag": "t7"}
        assert int(row7["val"]) == 21
    finally:
        ds._backend.close()


def test_rev10_manifest_identity_tamper_rejected_and_zero_footer_remote(tmp_path: Path) -> None:
    """M2/D5 + M6/D12: remote reads use zero-Footer path & local/remote reads reject manifest identity tampering."""
    # 1. Remote `memory://` store zero-Footer 1-RTT/2-RTT read (including cast widening!)
    mem_uri = f"memory://rev10-zf-{uuid.uuid4().hex}"
    repo_mem = DatasetRepo(mem_uri)
    rows = [{"id": i, "score": np.float32(i * 0.25), "text": f"row-{i}"} for i in range(40)]
    s1 = repo_mem.optimize(None, rows, chunk_size=20)
    assert s1._root["schema"]["group_layouts_json"] != "{}"

    # Widen `score` f32 -> f64 without rewriting chunks; remote zero-Footer read must still decode accurately
    s2 = repo_mem.branch("main").cast_columns({"score": "float64"})
    got = s2.take([0, 19, 20, 39], columns=["id", "score", "text"])
    assert got["id"] == [0, 19, 20, 39]
    assert got["score"] == pytest.approx([0.0, 4.75, 5.0, 9.75])
    assert got["text"] == ["row-0", "row-19", "row-20", "row-39"]

    # 2. M6/D12: Replacing chunk 0 on disk with valid chunk 1 bytes MUST fail verify_manifest_identity!
    local_dir = tmp_path / "merkle_id"
    repo_loc = DatasetRepo(str(local_dir))
    snap_loc = repo_loc.optimize(None, [{"id": i} for i in range(20)], chunk_size=10)
    entries = snap_loc._load_base_page(0)
    assert len(entries) == 2
    cu0 = entries[0]["chunk_uuid_hex"]
    cu1 = entries[1]["chunk_uuid_hex"]
    p0 = local_dir / "chunks" / cu0[:2] / f"{cu0}.ld2"
    p1 = local_dir / "chunks" / cu1[:2] / f"{cu1}.ld2"
    # Swap chunk 1 bytes onto chunk 0 path (still a valid .ld2 file, but wrong UUID & footer BLAKE3!)
    p0.write_bytes(p1.read_bytes())

    fresh_repo = DatasetRepo(str(local_dir))
    with pytest.raises((VerificationError, ValueError, RuntimeError)):
        fresh_repo.branch("main").snapshot().take([0])
    with pytest.raises((VerificationError, ValueError, RuntimeError)):
        fresh_repo.verify("main", deep=True)


def test_rev10_tokens_loader_o1_total_elements_zero_chunk_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: `TokensLoader(block_size=B)` sizes VAR_TENSOR shards directly from `DirSpanEntry.total_elements`."""
    repo_dir = tmp_path / "tok_o1"
    repo = DatasetRepo(str(repo_dir))
    rows = [{"tokens": np.arange(10 + i, dtype=np.int32)} for i in range(15)]
    repo.optimize(None, rows, chunk_size=5)

    open_calls = 0
    orig_open = rs.ChunkReaderV2.open_file

    def _spy_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal open_calls
        open_calls += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(rs.ChunkReaderV2, "open_file", _spy_open)
    ds = StreamingDataset(input_dir=str(repo_dir), item_loader=TokensLoader(block_size=16), shuffle=False)
    try:
        assert len(ds) > 0
        assert open_calls == 0, f"Expected ZERO ChunkReaderV2.open_file calls during startup, got {open_calls}"
    finally:
        ds._backend.close()
