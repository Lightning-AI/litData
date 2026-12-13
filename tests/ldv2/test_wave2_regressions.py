# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""End-to-end regression tests for Wave 2 Rust + Python audit fixes."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from litdata import _litdata_rs as rs
from litdata.ldv2 import DatasetRepo, col
from litdata.ldv2.exceptions import VerificationError
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    TYPE_BF16,
    TYPE_F16,
    TYPE_F64,
    TYPE_I64,
)


def test_fixed_tensor_to_var_tensor_widening_compact_with_dv(tmp_path: Path) -> None:
    """Wave 2A #1: FIXED_TENSOR -> VAR_TENSOR widening must emit element offsets (no panic/crash)."""
    repo = DatasetRepo(str(tmp_path))
    recs0 = [{"id": i, "t": np.full((2, 3), float(i), dtype=np.float32)} for i in range(4)]
    recs1 = [{"id": i + 4, "t": np.full((2, 2), float(i + 4), dtype=np.float32)} for i in range(4)]
    repo.optimize(None, recs0, chunk_size=4)
    br = repo.branch("main")
    br.append(recs1, chunk_size=4)
    br.delete(indices=[1, 5])
    snap = br.compact(chunk_size=10)
    assert snap.total_rows == 6
    rows = snap.to_list()
    assert [r["id"] for r in rows] == [0, 2, 3, 4, 6, 7]
    assert rows[0]["t"].shape == (2, 3)
    assert rows[3]["t"].shape == (2, 2)
    np.testing.assert_allclose(rows[0]["t"], np.full((2, 3), 0.0, dtype=np.float32))
    np.testing.assert_allclose(rows[3]["t"], np.full((2, 2), 4.0, dtype=np.float32))


def test_var_tensor_dtype_widening_compact_with_dv(tmp_path: Path) -> None:
    """Wave 2A #2: VAR_TENSOR f32 -> f64 widening must preserve element row_offsets."""
    repo = DatasetRepo(str(tmp_path))
    recs = [
        {"id": 0, "t": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
        {"id": 1, "t": np.array([4.0, 5.0], dtype=np.float32)},
        {"id": 2, "t": np.array([6.0, 7.0, 8.0, 9.0], dtype=np.float32)},
    ]
    repo.optimize(None, recs, chunk_size=3)
    br = repo.branch("main")
    br.cast_columns({"t": "float64"})
    br.delete(indices=[1])
    snap = br.compact(chunk_size=10)
    assert snap.total_rows == 2
    rows = snap.to_list()
    assert [r["id"] for r in rows] == [0, 2]
    assert rows[0]["t"].dtype == np.float64
    np.testing.assert_allclose(rows[0]["t"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(rows[1]["t"], [6.0, 7.0, 8.0, 9.0])


def test_list_all_null_and_empty_list_widening_compact(tmp_path: Path) -> None:
    """Wave 2A #3 & #4: all-null list[str] and empty-list [] placeholder chunks must compact cleanly."""
    # Case A: all-null chunk + list[str] chunk
    repo_a = DatasetRepo(str(tmp_path / "all_null_list_str"))
    recs_a = [{"id": i, "tags": None} for i in range(4)] + [{"id": i + 4, "tags": ["a", "bb"]} for i in range(4)]
    repo_a.optimize(None, recs_a, chunk_size=4)
    snap_a = repo_a.branch("main").compact(chunk_size=10)
    assert snap_a.total_rows == 8
    assert snap_a[0]["tags"] is None
    assert snap_a[4]["tags"] == ["a", "bb"]

    # Case B: empty-list [] chunk + list[str] chunk
    repo_b = DatasetRepo(str(tmp_path / "empty_list_str"))
    recs_b = [{"id": i, "tags": []} for i in range(4)] + [{"id": i + 4, "tags": ["hello", "world"]} for i in range(4)]
    repo_b.optimize(None, recs_b, chunk_size=4)
    snap_b = repo_b.branch("main").compact(chunk_size=10)
    assert snap_b.total_rows == 8
    assert snap_b[0]["tags"] == []
    assert snap_b[4]["tags"] == ["hello", "world"]

    # Case C: empty-list [] chunk + list[float] chunk
    repo_c = DatasetRepo(str(tmp_path / "empty_list_float"))
    recs_c = [{"id": i, "nums": []} for i in range(4)] + [{"id": i + 4, "nums": [1.5, 2.5]} for i in range(4)]
    repo_c.optimize(None, recs_c, chunk_size=4)
    snap_c = repo_c.branch("main").compact(chunk_size=10)
    assert snap_c.total_rows == 8
    assert snap_c[0]["nums"] == []
    assert snap_c[4]["nums"] == [1.5, 2.5]


def test_f16_bf16_single_rounding_and_overflow_guards(tmp_path: Path) -> None:
    """Wave 2A #5 & #6: f64->f16/bf16 single rounding and BF16 overflow threshold."""
    # F16 double-rounding boundary: 0x3c01 = 1.0009765625; v_mid rounds DOWN to 0x3c01 in single rounding.
    v_mid = 1.00146484375 - 1e-12
    assert not rs.ldv2_zone_map_can_prune(
        TYPE_F16, 0, struct.pack("<H6x", 0x3C01), struct.pack("<H6x", 0x3C01), "==", v_mid, False
    )
    # BF16 double-rounding boundary
    bf16_mid = 1.0 + 3 * (2**-8) - 1e-12
    assert not rs.ldv2_zone_map_can_prune(
        TYPE_BF16, 0, struct.pack("<H6x", 0x3F81), struct.pack("<H6x", 0x3F81), "==", bf16_mid, False
    )

    # End-to-end F16 delete for v_mid and 65519.0 (< 65520.0 -> rounds to 65504.0 per IEEE-754 / NEP-50)
    repo = DatasetRepo(str(tmp_path / "f16"))
    cols = {
        "id": np.array([0, 1, 2], dtype=np.int64),
        "x": np.array([1.0009765625, 65504.0, 2.0], dtype=np.float16),
    }
    repo.optimize(cols, chunk_size=3)
    assert repo.schema["x"].dtype == "float16"
    repo.delete(col("x") == v_mid)
    assert repo["id"] == [1, 2]
    repo.delete(col("x") == 65519.0)
    assert repo["id"] == [2]

    # BF16 overflow guard: 3.4e38 > BF16_MAX (~3.39e38) must NOT match +Inf, and +Inf > 3.4e38 must match!
    assert not rs.ldv2_zone_map_can_prune(
        TYPE_BF16, 0, struct.pack("<H6x", 0x7F80), struct.pack("<H6x", 0x7F80), ">", 3.4e38, False
    )
    assert rs.ldv2_zone_map_can_prune(
        TYPE_BF16, 0, struct.pack("<H6x", 0x7F80), struct.pack("<H6x", 0x7F80), "==", 3.4e38, False
    )


def test_int_gt_2p53_vs_f64_exact_comparison_and_huge_int_zonemap(tmp_path: Path) -> None:
    """Wave 2A #7: >2^53 int vs f64 comparisons must be exact and huge ints must not raise OverflowError."""
    b_2p53 = struct.pack("<d", float(1 << 53))
    assert not rs.ldv2_zone_map_can_prune(TYPE_F64, 0, b_2p53, b_2p53, "<", (1 << 53) + 1, False)
    assert not rs.ldv2_zone_map_can_prune(TYPE_F64, 0, b_2p53, b_2p53, "!=", (1 << 53) + 1, False)
    # Huge Python int > f64::MAX must not raise OverflowError
    assert not rs.ldv2_zone_map_can_prune(TYPE_I64, 0, struct.pack("<q", 1), struct.pack("<q", 1), "<", 10**400, False)

    repo = DatasetRepo(str(tmp_path))
    repo.optimize(None, [{"id": 0, "f": float(1 << 53), "i": (1 << 53) + 1}], chunk_size=1)
    repo.create_branch("b_col")
    repo.create_branch("b_lit")
    repo.branch("b_col").delete(where=col("f") < col("i"))
    repo.branch("b_lit").delete(where=col("f") < ((1 << 53) + 1))
    assert repo.branch("b_col").total_rows == 0
    assert repo.branch("b_lit").total_rows == 0


def test_sparse_over_sparse_widened_fixed_tensor_update(tmp_path: Path) -> None:
    """Wave 2A #10: sparse-over-sparse overlay update after casting FIXED_TENSOR f32->f64."""
    repo = DatasetRepo(str(tmp_path))
    recs = [{"id": i, "emb": np.full((4,), float(i), dtype=np.float32)} for i in range(20)]
    repo.optimize(None, recs, chunk_size=20)
    br = repo.branch("main")
    br.update({0: {"emb": np.array([99.0, 1.0, 2.0, 3.0], dtype=np.float32)}})
    br.cast_columns({"emb": "float64"})
    br.update({1: {"emb": np.array([88.0, 1.0, 2.0, 3.0], dtype=np.float64)}})
    r0, r1 = br.take([0, 1], orient="rows")
    assert r0["emb"].dtype == np.float64
    np.testing.assert_allclose(r0["emb"], [99.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(r1["emb"], [88.0, 1.0, 2.0, 3.0])


def test_narrow_float_upsert_key_collision_no_duplicates(tmp_path: Path) -> None:
    """Wave 2A #13: distinct Python floats quantizing to the same float32 key must not create duplicate rows."""
    repo = DatasetRepo(str(tmp_path))
    recs = [{"k": np.float32(0.1), "v": 1}, {"k": np.float32(0.2), "v": 2}]
    repo.optimize(None, recs, chunk_size=2)
    snap = repo.upsert([{"k": 0.1, "v": 100}, {"k": 0.100000001, "v": 200}], on="k")
    assert snap.total_rows == 2
    vals = sorted(snap["v"])
    assert vals == [2, 200]


def test_fixed_tensor_col_to_col_ieee754_equality(tmp_path: Path) -> None:
    """Wave 2A #14: col('a') == col('b') on float tensors must follow IEEE-754 (+0==-0 True, NaN==NaN False)."""
    repo = DatasetRepo(str(tmp_path))
    recs = [
        {"id": 0, "a": np.array([0.0, 1.0], dtype=np.float32), "b": np.array([-0.0, 1.0], dtype=np.float32)},
        {"id": 1, "a": np.array([np.nan, 1.0], dtype=np.float32), "b": np.array([np.nan, 1.0], dtype=np.float32)},
    ]
    repo.optimize(None, recs, chunk_size=2)
    repo.delete(col("a") == col("b"))
    assert repo["id"] == [1]


def test_require_encryption_and_key_id_zero_rejected_before_io(tmp_path: Path) -> None:
    """Wave 2B: key_id=0 and require_encryption without DEK/key_id must fail fast before writing."""
    dek = bytes(range(32))
    repo = DatasetRepo(str(tmp_path / "enc"), dek_map={1: dek}, default_key_id=1, require_encryption=True)
    with pytest.raises(ValueError, match="key_id"):
        repo.optimize(None, [{"x": 1}], key_id=0)
    assert not repo.is_initialized()

    repo.optimize(None, [{"x": 1}, {"x": 2}], chunk_size=2)
    with pytest.raises(ValueError, match="key_id"):
        repo.append([{"x": 3}], key_id=0)
    with pytest.raises(ValueError, match="key_id"):
        repo.update({0: {"x": 10}}, key_id=0)
    with pytest.raises(ValueError, match="key_id"):
        repo.delete(indices=[0], key_id=0)
    assert repo.total_rows == 2

    repo_no_key = DatasetRepo(str(tmp_path / "enc_nokey"), dek_map={1: dek}, require_encryption=True)
    with pytest.raises(ValueError, match="require_encryption|key_id"):
        repo_no_key.optimize(None, [{"x": 1}])


def test_bfloat16_raw_typed_tensor_update_and_read(tmp_path: Path) -> None:
    """Wave 2D: RawTypedTensor (torch.bfloat16) updates and reads work end-to-end."""
    repo = DatasetRepo(str(tmp_path))
    t0 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    t1 = torch.tensor([4.0, 5.0, 6.0], dtype=torch.bfloat16)
    t_new = torch.tensor([9.0, 8.0, 7.0], dtype=torch.bfloat16)
    repo.optimize([{"id": 0, "w": t0}, {"id": 1, "w": t1}], chunk_size=2)
    repo.update({0: {"w": t_new}})
    items = list(repo.stream())
    assert items[0]["w"].dtype == torch.bfloat16
    assert torch.allclose(items[0]["w"], t_new)
    assert torch.allclose(items[1]["w"], t1)


def test_add_columns_dv_expansion_and_replace_pruning(tmp_path: Path) -> None:
    """Wave 2D #7 & #14: add_columns DV expansion with object arrays and replace=True tombstoned layer cleanup."""
    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": i, "x": i} for i in range(6)], chunk_size=3)
    repo.delete(indices=[1, 4])

    def _make_obj_tags(b: dict[str, Any]) -> dict[str, Any]:
        xs = b["x"]
        arr = np.empty(len(xs), dtype=object)
        for i, v in enumerate(xs):
            arr[i] = [int(v), int(v) + 1]
        return {"tags": arr}

    repo.add_columns(
        _make_obj_tags,
        input_columns=["x"],
        layer="meta",
    )
    assert repo.total_rows == 4
    assert repo[0]["tags"] == [0, 1]
    assert repo[1]["tags"] == [2, 3]

    # Replace same layer with different columns -> old column tombstoned and resolution pruned cleanly
    repo.add_columns({"doubled": col("x") * 2}, layer="meta", replace=True)
    assert "tags" not in repo.columns
    assert "doubled" in repo.columns
    assert repo["doubled"] == [0, 4, 6, 10]
    assert repo.verify(deep=True).ok


def test_verify_deep_catches_corrupted_chunk_and_tampered_prefix(tmp_path: Path) -> None:
    """Wave 2C/2D: verify(deep=True) validates LDSM prefixes, footer auth/BLAKE3, and sidecar provenance."""
    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": i, "x": float(i)} for i in range(10)], chunk_size=5)
    repo.add_columns({"y": col("x") * 2.0}, layer="feats")
    repo.delete(col("id") == 0)
    repo.create_view("hi", where=col("x") >= 5.0)
    assert repo.verify(deep=True).ok

    # Corrupt a base chunk file byte -> deep verify MUST raise VerificationError
    chunks_dir = tmp_path / "chunks"
    chunk_file = next(chunks_dir.rglob("*.ld2"))
    orig = chunk_file.read_bytes()
    tampered = bytearray(orig)
    tampered[len(tampered) // 2] ^= 0xFF
    chunk_file.write_bytes(bytes(tampered))
    with pytest.raises(VerificationError):
        repo.verify(deep=True)
    chunk_file.write_bytes(orig)
    assert repo.verify(deep=True).ok


def test_append_honors_has_default_column(tmp_path: Path) -> None:
    """Wave 2D #12: Branch.append honors COL_SCHEMA_FLAG_HAS_DEFAULT on omitted columns."""
    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": 0, "score": 10}, {"id": 1, "score": 20}], chunk_size=2)
    # Manually mark 'score' with HAS_DEFAULT = 77 via a snapshot root commit to exercise default backfill
    br = repo.branch("main")
    ref_doc, ref_meta = br.head_ref()
    snap = br.snapshot()
    new_root = json.loads(json.dumps(snap._root))
    for c in new_root["schema"]["columns"]:
        if c["name"] == "score":
            c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_HAS_DEFAULT
            c["default_value_bytes"] = list(struct.pack("<q", 77))
    from litdata.ldv2.leases import WriterLease

    tx_id = "a" * 32
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=snap.id) as lease:
        repo._commit_new_snapshot(
            branch_name="main",
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=[],
            message="add default",
        )
    br.append([{"id": 2}, {"id": 3, "score": 99}], chunk_size=2)
    assert br["score"] == [10, 20, 77, 99]
