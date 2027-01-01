# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# Edge-case regression tests for LDV2 CRUD transactions, CoW rewrites, merges,
# Arrow export, stats, predicates, schema widening, security guards, JPEG fallback,
# Snapshot pickling, and CLI output.
from __future__ import annotations

import io
import json
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import litdata as ld
from litdata import DatasetRepo, col, create_dataset
from litdata.ldv2 import cli as ldv2_cli
from litdata.ldv2.exceptions import MergeConflictError
from litdata.ldv2.pytree_codec import parse_pytree_spec
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.serializers import ImageSerializer, _nested_loads, _nested_loads_at


def test_tx_upsert_sidecar_cache_isolation(tmp_path: Path) -> None:
    """Multi-op transaction() after tx.upsert() must not serve or write stale sidecar pages."""
    r = create_dataset(str(tmp_path / "a"), [{"id": i, "x": i} for i in range(6)], chunk_size=3)
    r.add_columns({"sc": col("x") * 10}, layer="L1")
    with r.transaction() as tx:
        tx.upsert([{"id": 0, "x": 0, "sc": 999}], on="id")
        tx.update({"sc": 888}, indices=[4])
    rows = r.to_list()
    assert rows[0]["sc"] == 999
    assert rows[4]["sc"] == 888
    r.verify(deep=True)

    r2 = create_dataset(str(tmp_path / "b"), [{"id": i, "x": i} for i in range(20)], chunk_size=20)
    r2.update({"x": 100}, indices=[0])
    with r2.transaction() as tx:
        tx.upsert([{"id": 1, "x": 200}], on="id")
        tx.delete(col("x") == 200)
    assert len(r2) == 19
    assert all(row["id"] != 1 for row in r2.to_list())
    r2.verify(deep=True)


def test_tombstoned_sidecar_layer_cow_update_and_delete(tmp_path: Path) -> None:
    """Python CoW update/delete clears tombstoned sidecar slots instead of leaving stale chunk bindings."""
    r = create_dataset(str(tmp_path / "a"), [{"id": i, "x": i} for i in range(6)], chunk_size=6)
    r.add_columns({"sc": col("x") * 2}, layer="L1")
    r.drop_columns(["sc"])
    r.update({"x": col("x") + 1}, where=col("id") == 0)
    assert r.to_list()[0]["x"] == 1
    r.verify(deep=True)

    r2 = create_dataset(str(tmp_path / "b"), [{"id": i, "x": i} for i in range(6)], chunk_size=6)
    r2.add_columns({"sc": col("x") * 2}, layer="L1")
    r2.drop_columns(["sc"])
    r2.delete(where=lambda b: b["id"] == 0, input_columns=["id"], strategy="rewrite")
    assert len(r2) == 5
    r2.verify(deep=True)


def test_narrow_float_finite_overflow_widens_instead_of_inf(tmp_path: Path) -> None:
    """Finite overflow on float32/float16 update widens to float64 instead of storing +inf."""
    r = create_dataset(str(tmp_path / "f32"), [{"id": 0, "x": np.float32(1.0)}], chunk_size=2)
    r.update({"x": 1e100}, indices=[0])
    assert r.to_list()[0]["x"] == 1e100
    assert r.schema["x"].dtype == "float64"
    r.verify(deep=True)

    r2 = DatasetRepo(str(tmp_path / "f16"))
    r2.optimize(
        None,
        [{"id": np.array([0], np.int64), "x": np.array([1.0], np.float16)}],
        chunk_size=2,
        columnar_batches=True,
    )
    r2.update({"x": 100000.0}, indices=[0])
    assert r2.to_list()[0]["x"] == 100000.0
    assert r2.schema["x"].dtype == "float64"
    r2.verify(deep=True)


def test_three_way_merge_honors_drop_view_and_detects_drop_vs_modify(tmp_path: Path) -> None:
    """3-way merge honors both dst and src drop_view() and raises on concurrent drop-vs-modify."""
    r = create_dataset(str(tmp_path), [{"id": i, "x": i} for i in range(6)], chunk_size=3)
    r.create_view("v1", where=col("id") < 3)

    ba = r.create_branch("a", source="main")
    bb = r.create_branch("b", source="main")
    ba.drop_view("v1")
    bb.create_view("v2", where=col("id") >= 3)
    ba.merge("b")
    assert "v1" not in ba.views
    assert "v2" in ba.views

    ba2 = r.create_branch("a2", source="main")
    bb2 = r.create_branch("b2", source="main")
    ba2.drop_view("v1")
    bb2.create_view("v2", where=col("id") >= 3)
    bb2.merge("a2")
    assert "v1" not in bb2.views
    assert "v2" in bb2.views

    ba3 = r.create_branch("a3", source="main")
    bb3 = r.create_branch("b3", source="main")
    ba3.drop_view("v1")
    bb3.create_view("v1", where=col("id") < 4, overwrite=True)
    with pytest.raises(MergeConflictError):
        ba3.merge("b3")
    with pytest.raises(MergeConflictError):
        bb3.merge("a3")


def test_to_arrow_all_null_empty_list_and_vartensor(tmp_path: Path) -> None:
    """to_arrow() succeeds across all-null chunks, empty-list chunks, and 1-D/2-D VarTensors."""
    pytest.importorskip("pyarrow")

    r1 = create_dataset(str(tmp_path / "a"), [{"id": 0, "x": None}, {"id": 1, "x": 42}], chunk_size=1)
    assert r1.to_arrow()["x"].to_pylist() == [None, 42]

    r2 = create_dataset(str(tmp_path / "b"), [{"id": 0, "t": []}, {"id": 1, "t": ["hi"]}], chunk_size=1)
    assert r2.to_arrow()["t"].to_pylist() == [[], ["hi"]]

    r3 = create_dataset(str(tmp_path / "c"), [{"id": 0, "v": np.array([1.0, 2.0], np.float32)}], chunk_size=1)
    r3.append([{"id": 1, "v": np.array([3.0, 4.0, 5.0], np.float32)}], chunk_size=1)
    assert r3.to_arrow()["v"].to_pylist() == [[1.0, 2.0], [3.0, 4.0, 5.0]]

    r4 = create_dataset(
        str(tmp_path / "d"),
        [{"id": 0, "v": np.ones((2, 3), np.float32)}, {"id": 1, "v": np.zeros((3, 2), np.float32)}],
        chunk_size=2,
    )
    tbl = r4.to_arrow()
    assert len(tbl) == 2
    assert tbl["v"].to_pylist()[0] == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_upsert_narrow_float_and_null_key_parity(tmp_path: Path) -> None:
    """upsert(on=...) canonicalizes float32 keys and enforces SQL NULL != NULL on overlay & rewrite."""
    r1 = create_dataset(str(tmp_path / "ov"), [{"k": np.float32(0.1), "v": 1}], chunk_size=2)
    r1.upsert([{"k": 0.3, "v": 30}, {"k": 0.300000001, "v": 40}], on="k", strategy="overlay")
    assert len(r1) == 2
    assert r1.to_list()[1]["v"] == 40

    r2 = create_dataset(str(tmp_path / "rw"), [{"k": np.float32(0.1), "v": 1}], chunk_size=2)
    r2.upsert([{"k": 0.1, "v": 20}], on="k", strategy="rewrite")
    assert len(r2) == 1
    assert r2.to_list()[0]["v"] == 20

    r3 = create_dataset(str(tmp_path / "nov"), [{"k": None, "v": 1}, {"k": "a", "v": 2}], chunk_size=2)
    r3.upsert([{"k": None, "v": 99}], on="k", strategy="overlay")
    r4 = create_dataset(str(tmp_path / "nrw"), [{"k": None, "v": 1}, {"k": "a", "v": 2}], chunk_size=2)
    r4.upsert([{"k": None, "v": 99}], on="k", strategy="rewrite")
    assert len(r3) == len(r4) == 3


def test_stats_fallback_chunks_and_has_nulls_soundness(tmp_path: Path) -> None:
    """stats() folds fallback base ZoneMaps, detects missing sidecar nulls, and tracks varlen nulls."""
    r = create_dataset(
        str(tmp_path),
        [{"id": i, "x": i * 10, "s": None if i == 0 else f"v{i}"} for i in range(4)],
        chunk_size=2,
    )
    assert r.stats()["s"]["has_nulls"] is True
    r.update({"x": 1}, where=col("id") < 2)
    st = r.stats()
    assert st["x"]["min"] <= 1
    assert st["x"]["max"] >= 30
    r.add_columns({"sc": col("id") + 1}, layer="L1")
    r.append([{"id": 4, "x": 40, "s": "v4"}], chunk_size=2)
    assert r.stats()["sc"]["has_nulls"] is True
    assert r.schema["sc"].nullable is True


def test_predicates_exact_bigint_float_and_fixed_tensor_masks(tmp_path: Path) -> None:
    """Python predicate eval matches Rust on >2^53 int64-vs-float64 and produces 1-D FixedTensor masks."""
    r = create_dataset(str(tmp_path / "num"), [{"id": 0, "f": float(1 << 53), "bi": (1 << 53) + 1}], chunk_size=2)
    cnt = r.count(where=col("f") < col("bi"))
    r.delete(col("f") < col("bi"), strategy="dv")
    assert cnt == 1
    assert len(r) == 0

    rf = create_dataset(
        str(tmp_path / "vec"),
        [
            {"id": 0, "v1": np.array([1.0, 2.0], np.float32), "v2": np.array([1.0, 9.0], np.float32)},
            {"id": 1, "v1": np.array([3.0, 4.0], np.float32), "v2": np.array([8.0, 7.0], np.float32)},
            {"id": 2, "v1": np.array([5.0, 6.0], np.float32), "v2": np.array([8.0, 7.0], np.float32)},
        ],
        chunk_size=3,
    )
    assert rf.count(where=col("v1") == col("v2")) == 0
    rf.create_view("v_nn", where=col("v1").is_not_null())
    assert rf.view_rows("v_nn") == 3
    assert rf.count(where=col("v1").is_not_null() & (col("id") >= 0)) == 3


def test_schema_widening_unresolved_empty_list_and_json_columns(tmp_path: Path) -> None:
    """branch.append widens i32->i64, tx.append allows None, empty [] unlocks, nested list/dict work."""
    r1 = create_dataset(str(tmp_path / "w"), [{"id": 0, "x": np.int32(1)}], chunk_size=2)
    r1.append([{"id": 1, "x": 1 << 40}])
    assert r1.to_list()[1]["x"] == 1 << 40

    r2 = create_dataset(str(tmp_path / "n"), [{"id": 0, "x": 1}], chunk_size=2)
    with r2.transaction() as tx:
        tx.append([{"id": 1, "x": None}])
    assert r2.to_list()[1]["x"] is None

    r3 = create_dataset(str(tmp_path / "el"), [{"id": 0, "t": []}], chunk_size=2)
    r3.append([{"id": 1, "t": ["hi"]}])
    assert r3.to_list()[1]["t"] == ["hi"]

    r4 = create_dataset(str(tmp_path / "an"), [{"id": 0, "v": None}], chunk_size=2)
    r4.append([{"id": 1, "v": 123}])
    assert r4.to_list()[1]["v"] == 123

    r5 = create_dataset(str(tmp_path / "nl"), [{"id": 0, "nl": [[1, 2]]}, {"id": 1, "nl": [[]]}], chunk_size=2)
    r5.update({0: {"nl": [[9]]}})
    assert json.loads(r5.to_list()[0]["nl"]) == [[9]]

    r6 = create_dataset(str(tmp_path / "dc"), [{"id": 0, "d": {"a": 1}}], chunk_size=2)
    with r6.transaction() as tx:
        tx.append([{"id": 1, "d": {"a": 2}}])
    assert len(r6) == 2


def test_tx_expr_rhs_and_dv_python_fallback_and_compact_overlay(tmp_path: Path) -> None:
    """Transaction ColumnExpr RHS, callable DV delete fallback, and compact(fold_sidecars=False) overlay folding."""
    r = create_dataset(
        str(tmp_path),
        [{"id": i, "x": i, "tag": f"item_{i}"} for i in range(6)],
        chunk_size=3,
    )
    with r.transaction() as tx:
        tx.update({"x": col("x") + 10}, where=col("id") < 2)
    assert [row["x"] for row in r.to_list()[:3]] == [10, 11, 2]

    # Python callable delete with strategy="dv" must create a deletion vector (not rewrite chunks)
    r.delete(where=lambda b: np.asarray(b["id"]) == 5, input_columns=["id"], strategy="dv")
    assert r.deleted_rows == 1
    assert len(r) == 5

    # compact(fold_sidecars=False) must still fold overlay-* layers and preserve pure sidecar layers
    r.add_columns({"sc": col("x") * 2}, layer="L1")
    r.compact(fold_sidecars=False)
    assert r.sidecar_layers == ["L1"]
    r.verify(deep=True)


def test_security_pytree_gadget_and_nested_loads_oom_and_active_branch_delete(tmp_path: Path) -> None:
    """Block dynamic-import PyTree nodes, 9-byte _nested_loads OOM bomb, and active/default branch deletion."""
    malicious_spec = json.dumps(
        {
            "v": 1,
            "kind": "pytree",
            "leaf_cols": ["a"],
            "tree_spec": json.dumps([1, {"type": "collections.defaultdict", "context": None, "children_spec": []}]),
        }
    )
    with pytest.raises(ValueError, match="Unsafe PyTree|allow_pickle"):
        parse_pytree_spec(malicious_spec, allow_pickle=False)

    # 9-byte OOM bomb: tag=5 (dict-list), n=1_000_000_000, n_keys=0
    bomb = struct.pack("<BII", 5, 1_000_000_000, 0)
    with pytest.raises(ValueError, match="Invalid|Truncated"):
        _nested_loads_at(bomb, 0)
    with pytest.raises((ValueError, UnicodeDecodeError)):
        _nested_loads(bomb)

    # Default and active non-default branches cannot be deleted
    r = create_dataset(str(tmp_path / "br"), [{"id": 0}], chunk_size=2)
    with pytest.raises(ValueError, match="Cannot delete default branch|active branch"):
        r.delete_branch("main")
    r.create_branch("dev")
    dev_repo = DatasetRepo(str(tmp_path / "br"), branch="dev")
    with pytest.raises(ValueError, match="active branch"):
        dev_repo.delete_branch("dev")


def test_fused_jpeg_non_jpeg_fallback_and_snapshot_pickle_and_cli_views_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Non-JPEG bytes fall back to PIL, Snapshot pickles with DV cache, and CLI views/inspect --table work."""
    png_buf = io.BytesIO()
    Image.new("RGB", (16, 12), color=(10, 120, 220)).save(png_buf, format="PNG")
    dec = FusedJPEGDecoder(output_size=None, mode="full", layout="CHW")
    out_t = dec.deserialize(png_buf.getvalue())
    assert tuple(out_t.shape) == (3, 12, 16)

    ser = ImageSerializer()
    rgba_buf = io.BytesIO()
    Image.new("RGBA", (8, 8), color=(1, 2, 3, 128)).save(rgba_buf, format="PNG")
    raw_b, fmt = ser.serialize(ld.Image(bytes=rgba_buf.getvalue()))
    assert fmt == "image:png"
    assert raw_b[:4] == b"\x89PNG"

    r = create_dataset(str(tmp_path / "pk"), [{"id": i, "x": i * 2} for i in range(6)], chunk_size=3)
    r.delete(col("id") == 1, strategy="dv")
    r.create_view("v_even", where=col("id") % 2 == 0)
    snap = r.snapshot()
    _ = snap.to_list()
    restored = pickle.loads(pickle.dumps(snap))  # noqa: S301
    assert restored.to_list() == snap.to_list()
    assert snap.view_info("v_even")["description"] != ""

    with pytest.raises(TypeError):
        snap.take([True])
    with pytest.raises(TypeError):
        r.delete([0, 1])  # type: ignore[arg-type]

    assert ldv2_cli.main(["views", str(tmp_path / "pk"), "--table"]) == 0
    out_v = capsys.readouterr().out
    assert "v_even" in out_v
    assert ldv2_cli.main(["inspect", str(tmp_path / "pk"), "--table", "--limit", "3"]) == 0
    out_i = capsys.readouterr().out
    assert "id" in out_i


def test_ingest_nested_pil_tensor_mixed_lists_and_single_dict_append(tmp_path: Path) -> None:
    """Nested PIL/Tensor dicts, mixed-type lists, and single-row dict appends work consistently across APIs."""
    import torch
    from PIL import Image

    from litdata.ldv2 import Ldv2StreamingDataset

    img0 = Image.new("RGB", (8, 8), color=(10, 20, 30))
    img1 = Image.new("RGB", (8, 8), color=(40, 50, 60))
    t0 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    t1 = torch.tensor([3.0, 4.0], dtype=torch.float32)

    # 1. DatasetRepo.create + Branch.append with nested PIL/Tensor dicts & mixed lists across chunks
    r1 = create_dataset(
        str(tmp_path / "nested_create"),
        [
            {"id": 0, "m": {"img": img0, "t": t0, "txt": "hi"}, "mix": [1, "hello"], "bool_int": [True, 1]},
            {"id": 1, "m": {"img": img1, "t": t1, "txt": "yo"}, "mix": [2, "world"], "bool_int": [False, 2]},
        ],
        chunk_size=1,
    )
    r1.append(
        [{"id": 2, "m": {"img": img0, "t": t0, "txt": "ok"}, "mix": [3, "end"], "bool_int": [True, 3]}],
    )
    ds1 = Ldv2StreamingDataset(r1)
    rows1 = [ds1[i] for i in range(len(ds1))]
    assert len(rows1) == 3
    assert rows1[0]["m"]["txt"] == "hi"
    assert rows1[0]["m"]["img"].size == (8, 8)
    assert torch.allclose(rows1[0]["m"]["t"], t0)
    assert rows1[0]["mix"] == [1, "hello"]
    assert rows1[0]["bool_int"] == [True, 1]
    assert type(rows1[0]["bool_int"][0]) is bool
    assert type(rows1[0]["bool_int"][1]) is int
    assert rows1[1]["m"]["txt"] == "yo"
    assert torch.allclose(rows1[1]["m"]["t"], t1)
    assert rows1[1]["bool_int"] == [False, 2]
    assert rows1[2]["m"]["txt"] == "ok"
    assert torch.allclose(rows1[2]["m"]["t"], t0)
    assert rows1[2]["mix"] == [3, "end"]

    # 2. Single-row dict append (Branch.append & Transaction.append) preserves nested dict instead of key names
    r2 = create_dataset(str(tmp_path / "tx_init"), [{"id": 0, "m": {"a": 1}}], chunk_size=2)
    with r2.transaction() as tx:
        tx.append({"id": 1, "m": {"a": 2}})
    rows2 = r2.to_list()
    assert len(rows2) == 2
    assert rows2[0] == {"id": 0, "m": '{"a": 1}'}
    assert rows2[1] == {"id": 1, "m": '{"a": 2}'}

    r2_direct = create_dataset(str(tmp_path / "direct_append"), [{"id": 0, "m": {"a": 1}}], chunk_size=2)
    r2_direct.append({"id": 1, "m": {"a": 2}})
    assert r2_direct.to_list() == [{"id": 0, "m": '{"a": 1}'}, {"id": 1, "m": '{"a": 2}'}]

    r3 = create_dataset(str(tmp_path / "tx_empty"))
    with r3.transaction() as tx:
        tx.append({"m": {"img": img0, "t": t0}})
    ds3 = Ldv2StreamingDataset(r3)
    rows3 = [ds3[i] for i in range(len(ds3))]
    assert len(rows3) == 1
    assert isinstance(rows3[0]["m"], dict)
    assert rows3[0]["m"]["img"].size == (8, 8)
    assert torch.allclose(rows3[0]["m"]["t"], t0)

    # 3. Transaction.append with mixed lists and list-of-dicts containing PIL images
    r4 = create_dataset(str(tmp_path / "tx_mixed"))
    with r4.transaction() as tx:
        tx.append(
            [
                {"id": 0, "mix": [1, "hello"], "bool_int": [True, 1], "items": [{"img": img0}]},
                {"id": 1, "mix": [2, "world"], "bool_int": [False, 2], "items": [{"img": img1}]},
            ]
        )
    ds4 = Ldv2StreamingDataset(r4)
    rows4 = [ds4[i] for i in range(len(ds4))]
    assert len(rows4) == 2
    assert rows4[0]["mix"] == [1, "hello"]
    assert rows4[0]["bool_int"] == [True, 1]
    assert type(rows4[0]["bool_int"][0]) is bool
    assert type(rows4[0]["bool_int"][1]) is int
    assert rows4[0]["items"][0]["img"].size == (8, 8)
    assert rows4[1]["items"][0]["img"].size == (8, 8)

    # 4. Valid columnar dicts (including mixed-list columns) and invalid columnar dicts preserve existing behavior
    r5 = create_dataset(str(tmp_path / "col_ok"), {"x": [1, 2], "mix": [[1, "a"], [True, 2]]})
    ds5 = Ldv2StreamingDataset(r5)
    assert [ds5[i] for i in range(len(ds5))] == [{"x": 1, "mix": [1, "a"]}, {"x": 2, "mix": [True, 2]}]
    with pytest.raises(ValueError, match="length"):
        create_dataset(str(tmp_path / "col_bad_len"), {"a": [1, 2], "b": [1]})
    with pytest.raises(ValueError, match="0-D|1-D"):
        create_dataset(str(tmp_path / "col_0d"), {"a": np.array(5)})
