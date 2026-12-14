# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""End-to-end regression tests for LDV2 CRUD, widening, encryption, and verification invariants."""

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
    """FIXED_TENSOR -> VAR_TENSOR widening must emit element offsets (no panic/crash)."""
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
    """VAR_TENSOR f32 -> f64 widening must preserve element row_offsets."""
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
    """all-null list[str] and empty-list [] placeholder chunks must compact cleanly."""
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
    """f64->f16/bf16 single rounding and BF16 overflow threshold."""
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
    """>2^53 int vs f64 comparisons must be exact and huge ints must not raise OverflowError."""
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
    """sparse-over-sparse overlay update after casting FIXED_TENSOR f32->f64."""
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
    """Distinct Python floats quantizing to the same float32 key must not create duplicate rows."""
    repo = DatasetRepo(str(tmp_path))
    recs = [{"k": np.float32(0.1), "v": 1}, {"k": np.float32(0.2), "v": 2}]
    repo.optimize(None, recs, chunk_size=2)
    snap = repo.upsert([{"k": 0.1, "v": 100}, {"k": 0.100000001, "v": 200}], on="k")
    assert snap.total_rows == 2
    vals = sorted(snap["v"])
    assert vals == [2, 200]


def test_fixed_tensor_col_to_col_ieee754_equality(tmp_path: Path) -> None:
    """col('a') == col('b') on float tensors must follow IEEE-754 (+0==-0 True, NaN==NaN False)."""
    repo = DatasetRepo(str(tmp_path))
    recs = [
        {"id": 0, "a": np.array([0.0, 1.0], dtype=np.float32), "b": np.array([-0.0, 1.0], dtype=np.float32)},
        {"id": 1, "a": np.array([np.nan, 1.0], dtype=np.float32), "b": np.array([np.nan, 1.0], dtype=np.float32)},
    ]
    repo.optimize(None, recs, chunk_size=2)
    repo.delete(col("a") == col("b"))
    assert repo["id"] == [1]


def test_require_encryption_and_key_id_zero_rejected_before_io(tmp_path: Path) -> None:
    """key_id=0 and require_encryption without DEK/key_id must fail fast before writing."""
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
    """RawTypedTensor (torch.bfloat16) updates and reads work end-to-end."""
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
    """add_columns DV expansion with object arrays and replace=True tombstoned layer cleanup."""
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
    """verify(deep=True) validates LDSM prefixes, footer auth/BLAKE3, and sidecar provenance."""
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
    """Branch.append honors COL_SCHEMA_FLAG_HAS_DEFAULT on omitted columns."""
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


def test_merge_schema_descs_trailing_null_chunk_preserves_flags(tmp_path: Path) -> None:
    """Trailing all-null or empty-list chunks must not pollute unresolved schema flags."""
    from litdata.ldv2.types import COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL, COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST

    repo = DatasetRepo(str(tmp_path))
    recs = [
        {"id": 0, "v": 10, "tags": ["a"]},
        {"id": 1, "v": 20, "tags": ["b"]},
        {"id": 2, "v": None, "tags": []},
        {"id": 3, "v": None, "tags": []},
    ]
    snap = repo.optimize(recs, chunk_size=2)
    cols = {c["name"]: c for c in snap._root["schema"]["columns"]}
    assert int(cols["v"]["flags"]) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL == 0
    assert int(cols["tags"]["flags"]) & COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST == 0
    assert snap["v"] == [10, 20, None, None]
    assert snap["tags"] == [["a"], ["b"], [], []]


def test_compact_fold_sidecars_false_materializes_overlays_and_clears_tombstones(tmp_path: Path) -> None:
    """compact(fold_sidecars=False) must fold base overlays into base chunks and clear dead overlay resolutions."""
    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": i, "label": i, "dropme": i * 10} for i in range(12)], chunk_size=4)
    br = repo.branch("main")
    br.add_columns({"score": col("id") * 2}, layer="feats")
    br.update({2: {"label": 999}, 9: {"label": 888}}, strategy="overlay")
    br.drop_columns(["dropme"])
    snap = br.compact(chunk_size=6, fold_sidecars=False)

    assert snap.total_rows == 12
    assert snap["label"][2] == 999
    assert snap["label"][9] == 888
    assert snap["score"] == [i * 2 for i in range(12)]
    assert "dropme" not in snap.columns
    # No remaining active or tombstoned resolution may point to a removed overlay layer.
    live_lids = {int(sl["layer_id"]) for sl in snap._root.get("sidecar_layers", [])}
    for res in snap._root.get("resolution", []):
        lid = int(res.get("layer_id", 0))
        fb = int(res.get("fallback_layer_id", 0))
        assert lid == 0 or lid in live_lids
        assert fb == 0 or fb in live_lids
    assert repo.verify(deep=True).ok


def test_three_way_merge_preserves_defaults_and_resolves_all_null_column(tmp_path: Path) -> None:
    """Three-way merge preserves COL_SCHEMA_FLAG_HAS_DEFAULT and resolves all-null columns."""
    from litdata.ldv2.leases import WriterLease
    from litdata.ldv2.types import COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL

    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": 0, "opt": None}, {"id": 1, "opt": None}], chunk_size=2)
    br_main = repo.branch("main")
    # Attach default to id on main and create diverging branch b1 that resolves 'opt' to int64.
    ref_doc, ref_meta = br_main.head_ref()
    snap = br_main.snapshot()
    new_root = json.loads(json.dumps(snap._root))
    for c in new_root["schema"]["columns"]:
        if c["name"] == "id":
            c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_HAS_DEFAULT
            c["default_value_bytes"] = list(struct.pack("<q", 42))
    tx_id = "b" * 32
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=snap.id) as lease:
        repo._commit_new_snapshot(
            branch_name="main",
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=[],
            message="default on id",
        )
    br_feat = repo.create_branch("feat", source="main")
    br_feat.append([{"id": 2, "opt": 123}, {"id": 3, "opt": 456}], chunk_size=2)
    br_main.append([{"id": 4, "opt": None}], chunk_size=2)

    merged = br_main.merge("feat")
    cols = {c["name"]: c for c in merged._root["schema"]["columns"]}
    assert int(cols["id"]["flags"]) & COL_SCHEMA_FLAG_HAS_DEFAULT != 0
    assert cols["id"]["default_value_bytes"] == list(struct.pack("<q", 42))
    assert int(cols["opt"]["flags"]) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL == 0
    assert int(cols["opt"]["logical_type_id"]) == TYPE_I64


def test_overlay_update_clears_unresolved_all_null_flag(tmp_path: Path) -> None:
    """Updating an all-null column with concrete values clears COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL."""
    from litdata.ldv2.types import COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL

    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": i, "note": None} for i in range(6)], chunk_size=3)
    br = repo.branch("main")
    snap = br.update({1: {"note": "hello"}, 4: {"note": "world"}}, strategy="overlay")
    cols = {c["name"]: c for c in snap._root["schema"]["columns"]}
    assert int(cols["note"]["flags"]) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL == 0
    assert snap["note"] == [None, "hello", None, None, "world", None]


def test_drop_all_columns_and_last_base_column_rejected(tmp_path: Path) -> None:
    """Dropping all active columns or the last base column when sidecars remain raises SchemaEvolutionError."""
    from litdata.ldv2.exceptions import SchemaEvolutionError

    repo = DatasetRepo(str(tmp_path))
    repo.optimize([{"id": i} for i in range(4)], chunk_size=4)
    br = repo.branch("main")
    with pytest.raises(SchemaEvolutionError):
        br.drop_columns(["id"])

    br.add_columns({"score": col("id") * 2}, layer="feats")
    with pytest.raises(SchemaEvolutionError):
        br.drop_columns(["id"])


def test_snapshot_stats_skips_deleted_chunks_and_clears_unzonemapped(tmp_path: Path) -> None:
    """stats() excludes fully soft-deleted chunks and clears min/max when sparse overlays exist."""
    repo = DatasetRepo(str(tmp_path))
    recs = [{"id": i, "val": i} for i in range(200)]
    repo.optimize(recs, chunk_size=100)
    br = repo.branch("main")
    br.delete(where=col("id") < 100, strategy="dv")
    st = br.snapshot().stats()
    assert st["val"]["min"] == 100
    assert st["val"]["max"] == 199

    # Sparse overlay (1 of 100 rows = 1%) mutates a row out of base zone-map bounds -> stats() clears min/max.
    br.update({1: {"val": 9999}}, strategy="overlay")
    st2 = br.snapshot().stats()
    assert st2["val"]["min"] is None
    assert st2["val"]["max"] is None


def test_to_arrow_all_null_fp8_and_blob_ref(tmp_path: Path) -> None:
    """to_arrow() handles all-null columns and FP8 columns (mapped to uint8)."""
    pa = pytest.importorskip("pyarrow")

    repo = DatasetRepo(str(tmp_path))
    recs = [
        {
            "id": i,
            "empty": None,
            "fp8": torch.tensor([1.0, 2.0], dtype=torch.float32).to(torch.float8_e4m3fn),
        }
        for i in range(4)
    ]
    snap = repo.optimize(recs, chunk_size=4)
    tbl = snap.to_arrow()
    assert tbl.num_rows == 4
    assert tbl.column("empty").null_count == 4
    assert pa.types.is_fixed_size_list(tbl.schema.field("fp8").type)


def test_ingest_validation_and_transaction_guards(tmp_path: Path) -> None:
    """Validate columnar batch checks, compression cparam checks, tx strategy/delete guards, and callable where."""
    from litdata.ldv2._ingest import parse_compression

    with pytest.raises(ValueError, match="compression parameter"):
        parse_compression((1, 5))

    repo = DatasetRepo(str(tmp_path / "r1"))
    with pytest.raises(ValueError, match="length"):
        repo.optimize({"a": [1, 2], "b": [1]}, chunk_size=2)
    with pytest.raises(ValueError, match="0-D|1-D|scalar|dimension"):
        repo.optimize({"a": np.array(5)}, chunk_size=2)

    repo.optimize([{"id": i, "x": i} for i in range(6)], chunk_size=3)
    br = repo.branch("main")
    with pytest.raises(ValueError, match="strategy"), br.transaction() as tx:
        tx.update({"x": 1}, where=col("id") == 0, strategy="invalid")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="indices"), br.transaction() as tx:
        tx.delete([0, 1])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="sequence/array"):
        br.add_columns({"bad": {0: 1, 1: 2}}, layer="l1")
    with pytest.raises(ValueError, match="length"):
        br.add_columns({"bad": [1, 2]}, layer="l2")

    with pytest.raises(ValueError, match="1-D"):
        list(br.snapshot().iter_batches(where=lambda b: np.ones((len(b["id"]), 2), dtype=bool)))


def test_zone_map_pruning_negated_null_and_nan_and_isin_precision(tmp_path: Path) -> None:
    """Negated is_null/is_not_null/is_nan must not falsely prune chunks; isin respects f32/i64 precision."""
    repo = DatasetRepo(str(tmp_path))
    recs = [
        {"id": 0, "x": None, "f": np.float32(1.0)},
        {"id": 1, "x": None, "f": np.float32(float("nan"))},
        {"id": 2, "x": 10, "f": np.float32(float(1 << 24))},
        {"id": 3, "x": 20, "f": np.float32(2.0)},
    ]
    snap = repo.optimize(recs, chunk_size=2)

    # Chunk 0 is all-null for 'x'; ~is_null must return rows 2, 3 and ~is_not_null must return rows 0, 1.
    r_not_null = [r["id"] for r in snap.to_list(where=~col("x").is_null())]
    r_null = [r["id"] for r in snap.to_list(where=~col("x").is_not_null())]
    assert r_not_null == [2, 3]
    assert r_null == [0, 1]

    # 2^53 + 1 is not representable as float32/float64 and must not match float32(2^53) or any row.
    hits = snap.to_list(where=col("f").isin([(1 << 53) + 1]))
    assert hits == []

    # Direct Rust zone-map check for negated is_null / is_not_null / is_nan.
    z8 = b"\x00" * 8
    # zm_flags: bit0=has_null(1), bit1=all_null(2), bit2=has_nan(4)
    assert rs.ldv2_zone_map_can_prune(TYPE_I64, 1 | 2, z8, z8, "is_null", None, True) is True
    assert rs.ldv2_zone_map_can_prune(TYPE_I64, 1 | 2, z8, z8, "is_not_null", None, True) is False
    assert rs.ldv2_zone_map_can_prune(TYPE_I64, 0, z8, z8, "is_null", None, True) is False
    assert rs.ldv2_zone_map_can_prune(TYPE_I64, 0, z8, z8, "is_not_null", None, True) is True
    assert rs.ldv2_zone_map_can_prune(TYPE_F64, 0, z8, z8, "is_nan", None, False) is True
    assert rs.ldv2_zone_map_can_prune(TYPE_F64, 4, z8, z8, "is_nan", None, True) is False


def test_parse_pytree_spec_strips_untrusted_cached_key_and_write_append_fn(tmp_path: Path) -> None:
    """parse_pytree_spec ignores untrusted _parsed_tree_spec and write(mode='append', fn=...) preserves spec."""
    from litdata.ldv2.pytree_codec import parse_pytree_spec

    spec = parse_pytree_spec(json.dumps({"_parsed_tree_spec": "evil", "kind": "dict_cols", "col_codecs": {}}))
    assert spec is not None
    assert "_parsed_tree_spec" not in spec

    repo = DatasetRepo(str(tmp_path))
    repo.write(range(4), fn=lambda i: {"id": i, "v": i * 2}, chunk_size=2)
    snap = repo.write(range(4, 8), fn=lambda i: {"id": i, "v": i * 2}, mode="append", chunk_size=2)
    assert snap.total_rows == 8
    assert snap["v"] == [i * 2 for i in range(8)]


def test_snapshot_take_mixed_chunk_list_fallback_and_datetime64(tmp_path: Path) -> None:
    """Snapshot.take() preserves values across chunks mixing ndarray and Python-list representations."""
    repo = DatasetRepo(str(tmp_path / "mixed"))
    # Chunk 0: homogeneous non-null scalars; Chunk 1: nullable scalars + datetime64 with NaT/None.
    recs = [
        {"id": 0, "val": 10, "ts": np.datetime64("2026-01-01T00:00:00", "us")},
        {"id": 1, "val": 20, "ts": np.datetime64("2026-01-02T00:00:00", "us")},
        {"id": 2, "val": None, "ts": None},
        {"id": 3, "val": 40, "ts": np.datetime64("NaT", "us")},
    ]
    snap = repo.optimize(recs, chunk_size=2)
    assert snap.schema["ts"].dtype == "timestamp_us"
    taken = snap.take([0, 2, 3, 1])
    assert list(taken["id"]) == [0, 2, 3, 1]
    assert list(taken["val"]) == [10, None, 40, 20]
    ts0 = int(np.datetime64("2026-01-01T00:00:00", "us").astype("int64"))
    ts1 = int(np.datetime64("2026-01-02T00:00:00", "us").astype("int64"))
    assert int(taken["ts"][0]) == ts0
    assert taken["ts"][1] is None
    assert taken["ts"][2] is None
    assert int(taken["ts"][3]) == ts1


def test_bf16_and_fp8_dtype_preservation_on_update_and_append(tmp_path: Path) -> None:
    """Branch.update() and Branch.append() preserve bfloat16 and float8_e4m3fn column dtypes."""
    repo = DatasetRepo(str(tmp_path / "dtypes"))
    recs = [
        {
            "id": i,
            "bf": torch.tensor([float(i), float(i) + 0.5], dtype=torch.bfloat16),
            "fp8": torch.tensor([float(i), 1.0], dtype=torch.float32).to(torch.float8_e4m3fn),
        }
        for i in range(4)
    ]
    repo.optimize(recs, chunk_size=2)
    br = repo.branch("main")
    br.update({0: {"bf": torch.tensor([9.0, 9.5], dtype=torch.bfloat16)}})
    br.append(
        [
            {
                "id": 4,
                "bf": torch.tensor([4.0, 4.5], dtype=torch.bfloat16),
                "fp8": torch.tensor([4.0, 2.0], dtype=torch.float32).to(torch.float8_e4m3fn),
            }
        ]
    )
    snap = br.snapshot()
    assert snap.total_rows == 5
    bf_schema = snap.schema["bf"]
    fp8_schema = snap.schema["fp8"]
    assert bf_schema.dtype == "fixed_tensor<bfloat16>" or "bfloat16" in str(bf_schema)
    assert fp8_schema.dtype == "fixed_tensor<float8_e4m3fn>" or "float8_e4m3fn" in str(fp8_schema)
    rows = {r["id"]: r for r in snap.to_list()}
    assert np.allclose(np.asarray(rows[0]["bf"], dtype=np.float32), [9.0, 9.5])
    assert np.allclose(np.asarray(rows[4]["bf"], dtype=np.float32), [4.0, 4.5])


def test_compact_zero_chunk_size_gc_closes_readers_and_merge_nullable_sidecar(tmp_path: Path) -> None:
    """Validate compact(chunk_size=0) rejection, gc() closing tracked readers, and nullable sidecar merge."""
    repo = DatasetRepo(str(tmp_path / "ops"))
    repo.optimize([{"id": i, "v": i} for i in range(4)], chunk_size=2)
    br = repo.branch("main")

    with pytest.raises(ValueError, match="target_chunk_size|chunk_size|>= 1"):
        br.compact(chunk_size=0)

    # Opening a snapshot registers it; repo.gc() must close its open handles before unlinking.
    open_snap = br.snapshot()
    _ = open_snap.take([0])
    br.update({0: {"v": 99}})
    br.compact(chunk_size=4)
    repo.gc(
        dry_run=False,
        retention_hours=0.0,
        min_retained_snapshots=0,
        orphan_grace_hours=0.0,
        cooldown_secs=0.0,
    )
    assert open_snap._local_reader_cache == {}

    # Merge sidecar layer added on branch B while branch A appended rows -> sidecar column becomes nullable.
    repo2 = DatasetRepo(str(tmp_path / "merge_null"))
    repo2.optimize([{"id": i} for i in range(2)], chunk_size=2)
    b1 = repo2.create_branch("b1", source="main")
    b2 = repo2.create_branch("b2", source="main")
    b1.append([{"id": 2}, {"id": 3}])
    b2.add_columns({"score": [10, 20]}, layer="scores")
    b1.merge("b2")
    merged_snap = b1.snapshot()
    assert merged_snap.schema["score"].nullable is True
    rows = merged_snap.to_list()
    assert [r["score"] for r in rows] == [10, 20, None, None]


def test_float_predicate_half_ulp_overflow_and_non_finite_keys(tmp_path: Path) -> None:
    """Narrow-float overflow predicates do not alias infinity; non-finite keys work without JSON errors."""
    repo = DatasetRepo(str(tmp_path / "floats"))
    recs = [
        {"id": 0, "f32": np.float32(np.finfo(np.float32).max), "f64": -0.0},
        {"id": 1, "f32": np.float32(np.inf), "f64": float("inf")},
        {"id": 2, "f32": np.float32(2.0), "f64": 1.5},
    ]
    repo.optimize(recs, chunk_size=3)
    snap = repo.snapshot()
    # 3.4028235677973366e38 rounds to f32::INFINITY in float32 but is strictly finite in float64;
    # equality against float32 column must NOT falsely match +inf.
    hits = snap.to_list(where=col("f32") == 3.4028235677973366e38)
    assert hits == []

    br = repo.branch("main")
    # Non-finite float keys fall back cleanly (never fail serde_json serialization) and delete +inf.
    br.delete(on="f64", keys=[float("inf")])
    assert [r["id"] for r in br.snapshot().to_list()] == [0, 2]
    # +0.0 matches -0.0 cleanly.
    br.delete(on="f64", keys=[0.0])
    assert [r["id"] for r in br.snapshot().to_list()] == [2]


def test_streaming_v2_drop_last_resume_and_repo_kwargs_validation(tmp_path: Path) -> None:
    """StreamingDataset/StreamingDataLoader preserve drop_last on resume and reject conflicting repo kwargs."""
    from litdata.streaming.dataloader import StreamingDataLoader
    from litdata.streaming.dataset import StreamingDataset

    repo = DatasetRepo(str(tmp_path / "stream_v2"))
    repo.optimize([{"id": i, "x": np.float32(i)} for i in range(10)], chunk_size=5)

    with pytest.raises(ValueError, match="cannot be combined|conflicting|DatasetRepo"):
        StreamingDataset(repo, cache_dir=str(tmp_path / "other_cache"))

    ds = StreamingDataset(repo, shuffle=False, drop_last=True)
    dl = StreamingDataLoader(ds, batch_size=3, num_workers=0)
    batches = list(dl)
    assert [len(b["id"]) for b in batches] == [3, 3, 3]

    # Resume mid-epoch with drop_last=True must keep exact tail parity.
    ds1 = StreamingDataset(repo, shuffle=False, drop_last=True)
    dl1 = StreamingDataLoader(ds1, batch_size=3, num_workers=0)
    it1 = iter(dl1)
    first = next(it1)
    sd = dl1.state_dict()
    ds2 = StreamingDataset(repo, shuffle=False, drop_last=True)
    dl2 = StreamingDataLoader(ds2, batch_size=3, num_workers=0)
    dl2.load_state_dict(sd)
    rest = list(dl2)
    resumed_ids = first["id"].tolist() + [v for b in rest for v in b["id"].tolist()]
    expected_ids = [v for b in batches for v in b["id"].tolist()]
    assert resumed_ids == expected_ids


def test_worker_clone_gc_reentrancy_and_snapshot_ownership(tmp_path: Path) -> None:
    """Worker clones initialize their own lock, do not close shared snapshots, and never deadlock on GC re-entrancy."""
    import gc

    from litdata.ldv2 import snapshot as snapshot_mod
    from litdata.ldv2 import stream as stream_mod

    repo = DatasetRepo(str(tmp_path / "clone_gc"))
    repo.optimize([{"id": i, "v": i * 2} for i in range(12)], chunk_size=4)

    ds = repo.snapshot().stream(shuffle=False)
    meta = ds._ensure_chunk_index()
    snap = meta["snap"]
    _ = snap.take([0])
    assert len(snap._local_reader_cache) > 0

    clone = ds.clone_for_worker()
    assert clone._reader_lru_lock is not None
    assert clone._reader_lru_lock is not ds._reader_lru_lock
    assert clone._owns_snapshot is False

    # Closing a worker clone must NOT wipe the parent's shared Snapshot reader cache.
    clone.close()
    assert len(snap._local_reader_cache) > 0

    # Finalizing cyclic clones while the same thread holds init/cache locks must never self-deadlock
    # (guards against Python 3.13 incremental GC triggering __del__ mid-lock).
    clones = [ds.clone_for_worker() for _ in range(4)]
    for c in clones:
        c._cycle_ref = c  # type: ignore[attr-defined]
    del clones
    with (
        stream_mod._STREAM_LOCK_INIT_GUARD,
        snapshot_mod._SNAPSHOT_LOCK_INIT_GUARD,
        snap._lock(),
        ds._lru_lock(),
    ):
        gc.collect()

    # Closing the owning dataset releases the shared Snapshot reader cache cleanly.
    ds.close()
    assert snap._local_reader_cache == {}
