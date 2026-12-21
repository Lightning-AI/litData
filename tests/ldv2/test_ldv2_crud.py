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
"""End-to-end tests for LDV2 data-curation CRUD (`update`, `delete`, `upsert`, `compact`) and `ColumnExpr` helpers."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import litdata as ld
from litdata.constants import _PYARROW_AVAILABLE
from litdata.ldv2 import DatasetRepo, col
from litdata.ldv2.cli import main as cli_main
from litdata.ldv2.exceptions import MergeConflictError, SchemaEvolutionError


def _make_sample_records(n: int = 30) -> list[dict[str, Any]]:
    return [
        {
            "id": i,
            "key": f"sample_{i:03d}",
            "caption": f"caption {i}",
            "label": i % 5,
            "score": float(i) / max(1, n),
        }
        for i in range(n)
    ]


def _chunk_uuids(snap: Any) -> list[str]:
    return [ent["chunk_uuid_hex"] for _, _, ent in snap.iter_base_entries()]


def _read_all_rows(snap: Any, *, columns: list[str] | None = None, view: str | None = None) -> list[dict[str, Any]]:
    if view is not None:
        v_ent = snap._view_entry(view)
        n = int(v_ent["total_selected_rows"])
    else:
        n = snap.total_rows
    if n == 0:
        return []
    cols = snap.take(list(range(n)), columns=columns, view=view)
    col_names = list(cols.keys())
    return [{c: cols[c][i] for c in col_names} for i in range(n)]


def test_column_expr_isin_and_null_checks(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    records = [{"id": i, "tag": None if i % 4 == 0 else f"t{i}", "val": float(i)} for i in range(20)]
    repo.optimize(None, records, chunk_size=5)
    b = repo.branch("main")

    b.create_view("selected_ids", where=col("id").isin([2, 7, 15, 19]))
    rows = _read_all_rows(b.snapshot(), view="selected_ids")
    assert [r["id"] for r in rows] == [2, 7, 15, 19]

    b.create_view("null_tags", where=col("tag").is_null())
    assert [r["id"] for r in _read_all_rows(b.snapshot(), view="null_tags")] == [0, 4, 8, 12, 16]

    b.create_view("non_null_tags", where=col("tag").is_not_null())
    assert len(_read_all_rows(b.snapshot(), view="non_null_tags")) == 15

    # Negated null checks (~col.is_null() == is_not_null)
    b.create_view("not_null_via_invert", where=~col("tag").is_null())
    assert len(_read_all_rows(b.snapshot(), view="not_null_via_invert")) == 15

    repo.verify("main", deep=True)


def test_update_by_index_cow_preserves_untouched_chunks(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(30), chunk_size=10)
    b = repo.branch("main")
    orig_uuids = _chunk_uuids(b.snapshot())
    assert len(orig_uuids) == 3

    # Default strategy="auto" uses zero-copy sparse overlays -> ALL base chunk UUIDs stay untouched!
    s2 = b.update({0: {"label": 99, "caption": "patched first"}, -1: {"label": 88}})
    assert _chunk_uuids(s2) == orig_uuids
    assert any(layer["layer_name"].startswith("overlay-") for layer in s2._root.get("sidecar_layers", []))

    rows = _read_all_rows(s2)
    assert len(rows) == 30
    assert rows[0]["label"] == 99
    assert rows[0]["caption"] == "patched first"
    assert rows[0]["key"] == "sample_000"
    assert rows[15]["label"] == 0
    assert rows[15]["caption"] == "caption 15"
    assert rows[29]["label"] == 88
    assert rows[29]["caption"] == "caption 29"

    # Explicit strategy="rewrite" physically rewrites ONLY touched chunks, sharing chunk 1 zero-copy!
    s3 = b.update({0: {"label": 77}, -1: {"label": 66}}, strategy="rewrite")
    new_uuids = _chunk_uuids(s3)
    assert new_uuids[0] != orig_uuids[0]
    assert new_uuids[1] == orig_uuids[1]  # Untouched chunk shared zero-copy!
    assert new_uuids[2] != orig_uuids[2]
    assert s3.take([0, 29])["label"] == [77, 66]

    with pytest.raises(IndexError):
        b.update({999: {"label": 1}})

    repo.verify("main", deep=True)


def test_update_by_where_dict_and_callable(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(24), chunk_size=6)
    b = repo.branch("main")
    orig_uuids = _chunk_uuids(b.snapshot())

    # Predicate dict patch (auto overlay -> base chunk UUIDs stay zero-copy, only chunk 3 gets an overlay slot!)
    s1 = b.update({"label": -1}, where=col("id") >= 18)
    assert _chunk_uuids(s1) == orig_uuids
    ov_layer = next(layer for layer in s1._root["sidecar_layers"] if layer["layer_name"].startswith("overlay-"))
    ov_slots = s1._load_sidecar_page(ov_layer, 0)
    assert ov_slots[:3] == [None, None, None]  # Chunks 0..2 pruned by ZoneMap!
    assert ov_slots[3] is not None

    rows1 = _read_all_rows(s1)
    assert all(r["label"] == -1 for r in rows1 if r["id"] >= 18)
    assert all(r["label"] == r["id"] % 5 for r in rows1 if r["id"] < 18)

    # Predicate callable transform (returning None leaves row unchanged)
    s2 = b.update(
        lambda row: {"caption": row["caption"].upper()} if row["id"] % 2 == 0 else None,
        where=col("id") < 6,
    )
    rows2 = _read_all_rows(s2)
    assert rows2[0]["caption"] == "CAPTION 0"
    assert rows2[1]["caption"] == "caption 1"
    assert rows2[4]["caption"] == "CAPTION 4"
    assert rows2[6]["caption"] == "caption 6"

    # Whole-dataset broadcast patch
    s3 = b.update({"label": 42})
    assert all(r["label"] == 42 for r in _read_all_rows(s3))

    repo.verify("main", deep=True)


def test_update_by_key_column_dict_and_records(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(20), chunk_size=5)
    b = repo.branch("main")

    # Mapping form
    s1 = b.update({"sample_003": {"label": 77}, "sample_017": {"caption": "edited 17"}}, on="key")
    rows1 = {r["key"]: r for r in _read_all_rows(s1)}
    assert rows1["sample_003"]["label"] == 77
    assert rows1["sample_017"]["caption"] == "edited 17"
    assert rows1["sample_000"]["label"] == 0

    # Records list form with int key column
    s2 = b.update([{"id": 1, "label": 55}, {"id": 18, "caption": "via list"}], on="id")
    rows2 = {r["id"]: r for r in _read_all_rows(s2)}
    assert rows2[1]["label"] == 55
    assert rows2[18]["caption"] == "via list"

    # Missing key is a clean no-op (returns same snapshot)
    s_noop = b.update({"does_not_exist": {"label": 0}}, on="key")
    assert s_noop.id == s2.id

    repo.verify("main", deep=True)


def test_update_sidecar_only_fast_path_never_rewrites_base_chunks(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(20), chunk_size=10)
    b = repo.branch("main")
    b.add_columns(
        lambda batch: {"quality": np.asarray([0.5] * len(batch["id"]), dtype=np.float32)},
        input_columns=["id"],
        layer="scores",
    )
    b.create_view("even", where=(col("id") % 2) == 0)

    snap_before = b.snapshot()
    base_uuids_before = _chunk_uuids(snap_before)

    # Modify ONLY the sidecar column `quality` -> base chunks MUST stay 100% identical!
    s_sc = b.update({"quality": np.float32(0.95)}, where=col("id") < 5)
    assert _chunk_uuids(s_sc) == base_uuids_before

    rows = _read_all_rows(s_sc)
    assert all(abs(r["quality"] - 0.95) < 1e-5 for r in rows[:5])
    assert all(abs(r["quality"] - 0.5) < 1e-5 for r in rows[5:])
    assert len(_read_all_rows(s_sc, view="even")) == 10

    # Modify BOTH a base column AND a sidecar column:
    # - auto strategy writes a sparse overlay for `caption` and updates sidecar `quality` without touching base!
    s_both = b.update({0: {"caption": "new base", "quality": np.float32(0.11)}})
    assert _chunk_uuids(s_both) == base_uuids_before
    r0 = _read_all_rows(s_both)[0]
    assert r0["caption"] == "new base"
    assert abs(r0["quality"] - 0.11) < 1e-5
    assert _read_all_rows(s_both, view="even")[0]["caption"] == "new base"

    # - explicit strategy="rewrite" rewrites chunk 0 and rebinds sidecar cleanly while sharing chunk 1 zero-copy!
    s_rw = b.update({0: {"caption": "rewritten base", "quality": np.float32(0.22)}}, strategy="rewrite")
    assert _chunk_uuids(s_rw)[0] != base_uuids_before[0]
    assert _chunk_uuids(s_rw)[1] == base_uuids_before[1]
    r0_rw = _read_all_rows(s_rw)[0]
    assert r0_rw["caption"] == "rewritten base"
    assert abs(r0_rw["quality"] - 0.22) < 1e-5

    repo.verify("main", deep=True)


def test_update_nullability_schema_widening_and_all_null_chunk(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    records = [{"id": i, "caption": f"c{i}", "vec": np.ones((2, 3), dtype=np.float32) * i} for i in range(6)]
    repo.optimize(None, records, chunk_size=3)
    b = repo.branch("main")

    # Patch every row in chunk 0's `caption` to None (all-null chunk!) + widen vec shape (2, 3) -> (4, 3)
    s1 = b.update(
        {0: {"caption": None}, 1: {"caption": None}, 2: {"caption": None, "vec": np.zeros((4, 3), dtype=np.float32)}}
    )
    rows = _read_all_rows(s1)
    assert [r["caption"] for r in rows] == [None, None, None, "c3", "c4", "c5"]
    assert rows[2]["vec"].shape == (4, 3)
    assert rows[3]["vec"].shape == (2, 3)

    # Incompatible type change must raise SchemaEvolutionError
    with pytest.raises(SchemaEvolutionError):
        b.update({0: {"id": "not-an-int"}})

    repo.verify("main", deep=True)


def test_delete_indices_where_keys_sidecars_views_and_empty_dataset(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(24), chunk_size=6)  # 4 chunks
    b = repo.branch("main")
    b.add_columns(
        lambda batch: {"q": np.asarray([float(x) * 0.1 for x in batch["id"]], dtype=np.float32)},
        input_columns=["id"],
        layer="scores",
    )
    # Create BOTH an unweighted view AND a weighted view
    b.create_view("evens", where=(col("id") % 2) == 0)
    b.create_view("weighted_hi", where=col("id") >= 4, weights=col("q") + 1.0)

    u0 = _chunk_uuids(b.snapshot())
    assert len(u0) == 4

    # 1. Delete partial rows in chunk 0 + entire chunk 1 (ids 6..11) by `where=` (uses Deletion Vector by default!)
    s1 = b.delete(where=(col("id") == 2) | ((col("id") >= 6) & (col("id") < 12)))
    assert s1.total_rows == 24 - 7
    assert _chunk_uuids(s1) == u0  # Base chunks stay 100% untouched via Deletion Vector!
    assert s1._root["deletion_vector"]["total_deleted_rows"] == 7

    rows1 = _read_all_rows(s1)
    surv_ids = [r["id"] for r in rows1]
    assert 2 not in surv_ids
    assert all(not (6 <= i < 12) for i in surv_ids)
    # Sidecar values stayed 1:1 aligned with surviving base rows!
    for r in rows1:
        assert abs(r["q"] - r["id"] * 0.1) < 1e-5

    # Selection views accurately dropped deleted rows & remapped surviving local indices + weights!
    even_rows = _read_all_rows(s1, view="evens")
    assert [r["id"] for r in even_rows] == [i for i in surv_ids if i % 2 == 0]
    w_rows = _read_all_rows(s1, view="weighted_hi")
    assert [r["id"] for r in w_rows] == [i for i in surv_ids if i >= 4]
    repo.verify("main", deep=True)

    # 2. Delete by `on="key", keys=[...]`
    s2 = b.delete(on="key", keys=["sample_000", "sample_023"])
    ids2 = [r["id"] for r in _read_all_rows(s2)]
    assert 0 not in ids2
    assert 23 not in ids2
    assert len(ids2) == len(surv_ids) - 2
    repo.verify("main", deep=True)

    # 3. Delete by global `indices` (including negative index)
    s3 = b.delete(indices=[0, -1])
    assert s3.total_rows == s2.total_rows - 2
    repo.verify("main", deep=True)

    # 4. Delete ALL remaining rows -> valid 0-row snapshot, compact reclaims all chunks, then append back!
    s_empty = b.delete(where=col("id") >= 0)
    assert s_empty.total_rows == 0
    assert _read_all_rows(s_empty) == []
    assert _read_all_rows(s_empty, view="evens") == []
    s_empty_comp = b.compact(chunk_size=6)
    assert s_empty_comp.total_rows == 0
    assert s_empty_comp.total_chunks == 0
    assert s_empty_comp._root.get("deletion_vector") is None
    repo.verify("main", deep=True)

    # Append fresh rows onto the emptied dataset
    b.append([{"id": 100, "key": "fresh", "caption": "new", "label": 1, "score": 0.9}])
    assert b.snapshot().total_rows == 1
    assert _read_all_rows(b.snapshot(), columns=["id", "key"]) == [{"id": 100, "key": "fresh"}]
    repo.verify("main", deep=True)


def test_upsert_atomic_update_and_insert_with_sidecars(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(12), chunk_size=4)
    b = repo.branch("main")
    b.add_columns(
        lambda batch: {"quality": np.asarray([0.5] * len(batch["id"]), dtype=np.float32)},
        input_columns=["id"],
        layer="scores",
    )
    seq_before = b.snapshot().seq

    # Mix existing updates (id=1, id=10, including duplicate key last-write-wins!) + new rows (id=100, id=101)
    s = b.upsert(
        [
            {"id": 1, "key": "sample_001", "caption": "old_dup", "label": 1, "score": 0.1, "quality": np.float32(0.2)},
            {
                "id": 1,
                "key": "sample_001",
                "caption": "updated_1",
                "label": 9,
                "score": 0.9,
                "quality": np.float32(0.99),
            },
            {"id": 10, "caption": "partial_update_10"},
            {
                "id": 100,
                "key": "sample_100",
                "caption": "inserted_100",
                "label": 3,
                "score": 0.8,
                "quality": np.float32(0.88),
            },
            {
                "id": 101,
                "key": "sample_101",
                "caption": "inserted_101",
                "label": 4,
                "score": 0.7,
                "quality": np.float32(0.77),
            },
        ],
        on="id",
        chunk_size=4,
    )
    # Must be ONE single atomic commit!
    assert s.seq == seq_before + 1
    assert s.total_rows == 14

    by_id = {r["id"]: r for r in _read_all_rows(s)}
    assert by_id[1]["caption"] == "updated_1"
    assert by_id[1]["label"] == 9
    assert abs(by_id[1]["quality"] - 0.99) < 1e-5
    assert by_id[10]["caption"] == "partial_update_10"
    assert by_id[10]["key"] == "sample_010"
    assert by_id[100]["caption"] == "inserted_100"
    assert abs(by_id[100]["quality"] - 0.88) < 1e-5
    assert by_id[101]["caption"] == "inserted_101"
    assert abs(by_id[101]["quality"] - 0.77) < 1e-5

    repo.verify("main", deep=True)


def test_compact_coalesce_fold_sidecars_materialize_view_and_gc(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    # Create many tiny chunks via small appends
    repo.optimize(None, _make_sample_records(10), chunk_size=2)  # 5 chunks
    b = repo.branch("main")
    b.append(_make_sample_records(10)[0:4], chunk_size=2)  # +2 chunks = 7 chunks, 14 rows
    # Give unique ids for clear verification
    b.update(lambda row: {"caption": f"row_{row['id']}"})
    b.add_columns(
        lambda batch: {"q": np.asarray([float(i) for i in range(len(batch["id"]))], dtype=np.float32)},
        input_columns=["id"],
        layer="scores",
    )
    b.create_view("hi_score", where=col("score") >= 0.5)
    assert b.snapshot().total_chunks == 7

    # 1. Coalesce chunks while preserving sidecars AND views
    s_comp = b.compact(chunk_size=10)
    assert s_comp.total_chunks == 2
    assert s_comp.total_rows == 14
    assert s_comp.sidecar_layers == ["scores"]
    assert s_comp.views == ["hi_score"]
    assert len(_read_all_rows(s_comp, view="hi_score")) == sum(1 for r in _read_all_rows(s_comp) if r["score"] >= 0.5)
    repo.verify("main", deep=True)

    # 2. Fold sidecars directly into base chunks
    s_fold = b.compact(chunk_size=20, fold_sidecars=True)
    assert s_fold.total_chunks == 1
    assert s_fold.sidecar_layers == []
    assert "q" in s_fold.columns
    assert s_fold.views == ["hi_score"]
    repo.verify("main", deep=True)

    # 3. Physically materialize view `hi_score` into base dataset
    expected_hi = _read_all_rows(s_fold, view="hi_score")
    s_mat = b.compact(view="hi_score", chunk_size=20)
    assert s_mat.total_rows == len(expected_hi)
    assert s_mat.views == []
    assert _read_all_rows(s_mat) == expected_hi
    repo.verify("main", deep=True)

    # 4. Run GC to verify old unreferenced chunks/snapshots can be reclaimed cleanly
    gc_rep = repo.gc(retention_hours=0.0, min_retained_snapshots=1, orphan_grace_hours=0.0, cooldown_secs=0.0)
    assert len(gc_rep.deleted_snapshots) >= 1
    assert len(gc_rep.deleted_chunks) >= 1
    repo.verify("main", deep=True)


def test_full_curation_branch_merge_rollback_streaming_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    uri = str(tmp_path / "curated_repo")
    repo = DatasetRepo(uri)
    repo.optimize(None, _make_sample_records(20), chunk_size=5)
    repo.create_tag("v1.0", ref="main")

    # Full curation lifecycle on an isolated branch
    exp = repo.create_branch("curate-v2", source="main")
    exp.append([{"id": 20, "key": "sample_020", "caption": "appended", "label": 2, "score": 0.95}])
    exp.add_columns(
        lambda batch: {"quality": np.asarray([0.9 if x >= 5 else 0.1 for x in batch["id"]], dtype=np.float32)},
        input_columns=["id"],
        layer="qc",
    )
    exp.update({0: {"caption": "fixed 0"}})
    exp.delete(where=col("quality") < 0.5)  # removes ids 0..4 (5 rows) -> 16 rows left
    exp.upsert(
        [
            {"id": 10, "caption": "upserted 10"},
            {
                "id": 21,
                "key": "sample_021",
                "caption": "upserted new 21",
                "label": 4,
                "score": 0.99,
                "quality": np.float32(0.95),
            },
        ],
        on="id",
    )
    exp.create_view("hq", where=col("quality") >= 0.85)

    # Merge curated branch back into `main` (fast-forward CoW merge with 2-parent merge commit!)
    merged = repo.branch("main").merge("curate-v2")
    assert len(merged.parent_ids) == 2
    assert merged.total_rows == 17
    repo.create_tag("v2.0", ref="main")

    # Stream the curated dataset directly through StreamingDataLoader!
    ds = repo.branch("main").stream(columns=["id", "caption", "quality"], view="hq", shuffle=False)
    streamed = list(ds)
    assert len(streamed) == 17
    by_id = {r["id"]: r for r in streamed}
    assert by_id[10]["caption"] == "upserted 10"
    assert by_id[21]["caption"] == "upserted new 21"
    assert 0 not in by_id

    # Rollback to v1.0 restores original 20 rows non-destructively
    rb = repo.branch("main").rollback("tag:v1.0")
    assert rb.total_rows == 20
    assert rb.rollback_of == repo.tag("v1.0").snapshot_id

    # Roll forward to v2.0 and test `litdata repo compact` CLI
    repo.branch("main").rollback("tag:v2.0")
    rc = cli_main(["compact", uri, "--branch", "main", "--fold-sidecars", "--chunk-size", "32"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_rows"] == 17
    assert out["total_chunks"] == 1
    assert out["sidecar_layers"] == []
    repo.verify("main", deep=True)


def test_crud_on_encrypted_and_memory_cloud_store(tmp_path: Path) -> None:
    dek = os.urandom(32)

    # 1. Encrypted local repo
    enc_repo = DatasetRepo(str(tmp_path / "enc"), dek_map={1: dek}, default_key_id=1, require_encryption=True)
    enc_repo.optimize(None, _make_sample_records(12), chunk_size=4)
    eb = enc_repo.branch("main")
    eb.update({0: {"caption": "secret_edit"}})
    eb.delete(where=col("id") >= 10)
    eb.upsert(
        [
            {"id": 1, "caption": "secret_upsert"},
            {"id": 99, "key": "k99", "caption": "new", "label": 1, "score": 0.5},
        ],
        on="id",
    )
    eb.compact(chunk_size=16)
    rows = {r["id"]: r for r in _read_all_rows(eb.snapshot())}
    assert rows[0]["caption"] == "secret_edit"
    assert rows[1]["caption"] == "secret_upsert"
    assert 99 in rows
    assert 10 not in rows
    assert 11 not in rows
    enc_repo.verify("main", deep=True)

    # 2. Remote non-local object store (`memory://`)
    mem_repo = DatasetRepo(f"memory://crud_cloud_test_{uuid.uuid4().hex}")
    mem_repo.optimize(None, _make_sample_records(10), chunk_size=5)
    mb = mem_repo.branch("main")
    mb.update({"label": 7}, where=col("id") < 3)
    mb.delete(on="key", keys=["sample_009"])
    mb.upsert(
        [
            {"id": 0, "caption": "cloud_upd"},
            {"id": 50, "key": "sample_050", "caption": "cloud_new", "label": 2, "score": 0.4},
        ],
        on="id",
    )
    mb.compact(chunk_size=20)
    m_rows = {r["id"]: r for r in _read_all_rows(mb.snapshot())}
    assert m_rows[0]["caption"] == "cloud_upd"
    assert m_rows[0]["label"] == 7
    assert 50 in m_rows
    assert 9 not in m_rows
    mem_repo.verify("main", deep=True)


def test_divergent_cow_merge_conflict_still_detected(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(10), chunk_size=5)
    b_a = repo.create_branch("branch-a", source="main")
    b_b = repo.create_branch("branch-b", source="main")

    b_a.update({0: {"label": 11}})
    b_b.update({0: {"label": 22}})

    with pytest.raises(MergeConflictError):
        b_a.merge(b_b)


def _make_typed_image_sample(idx: int) -> dict[str, Any]:
    arr1 = np.full((32, 32, 3), 50, dtype=np.uint8)
    return {"id": idx, "image": ld.Image(array=arr1, quality=95, format="jpeg"), "label": idx % 2}


def test_update_with_typed_media_image(tmp_path: Path) -> None:
    out_dir = str(tmp_path / "img_ds")
    arr2 = np.full((32, 32, 3), 200, dtype=np.uint8)

    ld.optimize(fn=_make_typed_image_sample, inputs=list(range(6)), output_dir=out_dir, chunk_size=3, num_workers=1)

    repo = DatasetRepo(out_dir)
    b = repo.branch("main")
    b.update({0: {"image": ld.Image(array=arr2, quality=95, format="jpeg"), "label": 9}})

    ds = ld.StreamingDataset(out_dir, shuffle=False)
    samples = [ds[i] for i in range(len(ds))]
    assert samples[0]["label"] == 9
    # Updated JPEG should decode brighter (~200) than untouched sample (~50)
    assert float(samples[0]["image"].float().mean()) > 150.0
    assert float(samples[1]["image"].float().mean()) < 100.0
    repo.verify("main", deep=True)


def test_sparse_overlay_merge_promotion_append_and_arrow(tmp_path: Path) -> None:
    """Verify sparse row-patch overlays (FLAG_SPARSE_PATCH), anti-fragmentation merge, dense promotion, & append."""
    from litdata.ldv2.types import FLAG_SPARSE_PATCH

    repo = DatasetRepo(str(tmp_path / "repo"))
    records = [{"id": i, "label": i % 4, "blob": bytes([i % 251]) * 4096, "tag": f"t{i}"} for i in range(40)]
    repo.optimize(None, records, chunk_size=20)
    b = repo.branch("main")
    orig_uuids = _chunk_uuids(b.snapshot())

    # 1. Single-row update on chunk 0 -> writes SPARSE patch (1/20 rows < 20%!) without rewriting 80KB blob chunk!
    s1 = b.update({3: {"label": 99}})
    assert _chunk_uuids(s1) == orig_uuids
    ov_layers = [lay for lay in s1._root["sidecar_layers"] if lay["layer_name"].startswith("overlay-")]
    assert len(ov_layers) == 1
    slots1 = s1._load_sidecar_page(ov_layers[0], 0)
    assert slots1[0] is not None
    assert (int(slots1[0]["file_flags"]) & FLAG_SPARSE_PATCH) != 0
    assert slots1[1] is None  # chunk 1 untouched!
    assert s1.take([0, 3, 19, 25])["label"] == [0, 99, 3, 1]

    # 2. Repeated sparse update on the SAME column reuses the SAME overlay layer (zero layer fragmentation!)
    s2 = b.update({7: {"label": 88}, 3: {"label": 77}})
    ov_layers2 = [lay for lay in s2._root["sidecar_layers"] if lay["layer_name"].startswith("overlay-")]
    assert len(ov_layers2) == 1
    slots2 = s2._load_sidecar_page(ov_layers2[0], 0)
    assert slots2[0] is not None
    assert (int(slots2[0]["file_flags"]) & FLAG_SPARSE_PATCH) != 0
    assert s2.take([3, 7, 8])["label"] == [77, 88, 0]

    # 3. ZoneMap soundness: predicate matching a sparse-patched value MUST find it (never falsely pruned!)
    s3 = b.update({"tag": "patched_77"}, where=col("label") == 77)
    assert s3.take([3, 7])["tag"] == ["patched_77", "t7"]

    # 4. Updating >20% of chunk 0 promotes `label` overlay automatically to dense (FLAG_SPARSE_PATCH cleared)
    s4 = b.update({"label": 5}, where=col("id") < 10)
    ov_label = next(lay for lay in s4._root["sidecar_layers"] if lay["layer_name"] == ov_layers[0]["layer_name"])
    slots4 = s4._load_sidecar_page(ov_label, 0)
    assert slots4[0] is not None
    assert (int(slots4[0]["file_flags"]) & FLAG_SPARSE_PATCH) == 0
    assert all(v == 5 for v in s4.take(list(range(10)))["label"])

    # 5. Appending new rows AFTER overlays works seamlessly (new page falls back to base!)
    s5 = b.append([{"id": 40, "label": 12, "blob": b"\xab" * 4096, "tag": "appended"}])
    assert s5.total_rows == 41
    assert s5.take([40])["label"] == [12]
    assert s5.take([40])["tag"] == ["appended"]

    # 6. `to_arrow()`, `Ldv2StreamingDataset`, and `compact()` all match exactly
    from litdata.constants import _PYARROW_AVAILABLE

    if _PYARROW_AVAILABLE:
        tbl = s5.to_arrow(columns=["id", "label", "tag"])
        assert tbl.num_rows == 41
        assert tbl["label"].to_pylist()[3] == 5
        assert tbl["label"].to_pylist()[40] == 12

    ds = s5.stream(columns=["id", "label", "tag"], shuffle=False)
    streamed = list(ds)
    assert len(streamed) == 41
    assert streamed[3]["tag"] == "patched_77"
    assert streamed[40]["label"] == 12

    # 7. `compact()` folds internal `overlay-*` layers cleanly back into base chunks!
    s6 = b.compact(chunk_size=25)
    assert s6._root["sidecar_layers"] == []
    assert s6.total_rows == 41
    assert s6.take([3, 40])["tag"] == ["patched_77", "appended"]
    repo.verify("main", deep=True)


def test_deletion_vector_streaming_arrow_append_merge_gc_and_rewrite(tmp_path: Path) -> None:
    """Verify Deletion Vectors end-to-end across take/iter_batches/to_arrow/stream/append/merge/gc/compact."""
    from litdata.ldv2.exceptions import MergeConflictError

    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(30), chunk_size=10)
    b = repo.branch("main")
    orig_uuids = _chunk_uuids(b.snapshot())

    # Delete rows via DV (default) -> base chunks untouched, logical row count drops cleanly
    s1 = b.delete(where=(col("id") >= 5) & (col("id") < 12))
    assert _chunk_uuids(s1) == orig_uuids
    assert s1.total_rows == 23
    assert s1._root["deletion_vector"]["total_deleted_rows"] == 7

    # Check take(), to_arrow(), iter_batches(), and Ldv2StreamingDataset all skip tombstones identically
    from litdata.constants import _PYARROW_AVAILABLE

    expected_ids = [i for i in range(30) if not (5 <= i < 12)]
    assert s1.take(list(range(len(expected_ids))), columns=["id"])["id"] == expected_ids
    if _PYARROW_AVAILABLE:
        assert s1.to_arrow(columns=["id"])["id"].to_pylist() == expected_ids
    assert [r["id"] for r in s1.stream(columns=["id"], shuffle=False)] == expected_ids

    # Chained index update & index delete use LOGICAL indices (post-DV!)
    s2 = b.update({5: {"label": 777}})  # logical row 5 == id 12!
    assert s2.take([5], columns=["id", "label"]) == {"id": [12], "label": [777]}

    # Appending after DV preserves DV and pads deletion pages
    s3 = b.append([{"id": 30, "key": "sample_030", "caption": "new", "label": 3, "score": 1.0}])
    assert s3.total_rows == 24
    assert s3.take([23], columns=["id"]) == {"id": [30]}
    repo.verify("main", deep=True)

    # 3-way merge of DV branch into clean branch adopts DV cleanly; conflicting DV on same page raises!
    b_clean = repo.create_branch("clean_base", source=s1.parent_ids[0])
    b_clean.append([{"id": 99, "key": "sample_099", "caption": "extra", "label": 1, "score": 0.5}])
    b_del = repo.create_branch("del_branch", source=s1.parent_ids[0])
    b_del.delete(indices=[0, 1])
    merged = b_clean.merge("del_branch")
    assert merged.total_rows == 30 + 1 - 2
    merged_ids = merged.take(list(range(merged.total_rows)), columns=["id"])["id"]
    assert 0 not in merged_ids
    assert 99 in merged_ids
    if _PYARROW_AVAILABLE:
        assert 0 not in merged.to_arrow(columns=["id"])["id"].to_pylist()
        assert 99 in merged.to_arrow(columns=["id"])["id"].to_pylist()
    repo.verify("clean_base", deep=True)

    b_c1 = repo.create_branch("dv_c1", source=s1.parent_ids[0])
    b_c2 = repo.create_branch("dv_c2", source=s1.parent_ids[0])
    b_c1.delete(indices=[0])
    b_c2.delete(indices=[1])
    with pytest.raises(MergeConflictError):
        b_c1.merge("dv_c2")

    # Explicit strategy="rewrite" physically drops emptied chunks immediately
    b_rw = repo.create_branch("rw_del", source=s1.parent_ids[0])
    s_rw = b_rw.delete(where=(col("id") >= 10) & (col("id") < 20), strategy="rewrite")
    assert s_rw.total_rows == 20
    assert s_rw.total_chunks == 2
    assert s_rw._root.get("deletion_vector") is None

    # Compact on main strips DV and GC preserves live deletion pages on other branches
    s_comp = b.compact(chunk_size=12)
    assert s_comp._root.get("deletion_vector") is None
    assert s_comp.total_rows == 24
    repo.gc(retention_hours=0.0, min_retained_snapshots=1, orphan_grace_hours=0.0, cooldown_secs=0.0)
    repo.verify("main", deep=True)
    repo.verify("clean_base", deep=True)


def test_single_commit_crud_transaction_and_rollback(tmp_path: Path) -> None:
    """Verify `with branch.transaction() as tx:` fuses update+delete+upsert+append into ONE atomic MVCC commit."""
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, _make_sample_records(30), chunk_size=10)
    b = repo.branch("main")
    s0 = b.snapshot()
    orig_uuids = _chunk_uuids(s0)

    # 1. Multi-step curation pipeline committed as ONE single atomic snapshot!
    with b.transaction(message="curate v2") as tx:
        tx.update({"label": -1}, where=col("id") < 5)
        # Chained op sees the overlay written by the previous op in the same transaction!
        tx.delete(where=col("label") == -1)
        tx.upsert(
            [
                {"id": 15, "key": "sample_015", "caption": "upserted 15", "label": 42, "score": 0.99},
                {"id": 30, "key": "sample_030", "caption": "inserted 30", "label": 7, "score": 0.88},
            ],
            on="key",
        )
        tx.append([{"id": 31, "key": "sample_031", "caption": "appended 31", "label": 8, "score": 0.77}])

    s1 = tx.snapshot
    assert s1 is not None
    assert s1.id == b.snapshot().id
    assert s1.seq == s0.seq + 1  # Exactly ONE atomic MVCC commit for all 4 ops!
    assert s1.total_rows == 30 - 5 + 1 + 1
    # Original 3 base chunks untouched zero-copy!
    assert _chunk_uuids(s1)[:3] == orig_uuids

    rows = _read_all_rows(s1)
    ids = [r["id"] for r in rows]
    assert all(i not in ids for i in range(5))
    by_id = {r["id"]: r for r in rows}
    assert by_id[15]["caption"] == "upserted 15"
    assert by_id[15]["label"] == 42
    assert by_id[30]["caption"] == "inserted 30"
    assert by_id[31]["caption"] == "appended 31"
    repo.verify("main", deep=True)

    # 2. Exception inside transaction aborts cleanly with ZERO visible mutation!
    head_before = b.snapshot().id

    def _failing_tx() -> None:
        with b.transaction(message="should abort") as tx_fail:
            tx_fail.update({0: {"label": 999}})
            tx_fail.delete(indices=[1])
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _failing_tx()

    assert b.snapshot().id == head_before
    assert b.snapshot().total_rows == s1.total_rows
    repo.verify("main", deep=True)


def test_views_widening_float32_and_transactions_edge_cases(tmp_path: Path) -> None:
    """End-to-end regressions covering views+DV/sparse, cast widening, float32, and fallback DV."""
    from unittest.mock import patch

    from litdata.ldv2.exceptions import SchemaEvolutionError

    # 1. Branch.create_view() must NEVER resurrect DV-deleted rows or falsely prune sparse-patched chunks
    repo1 = DatasetRepo(str(tmp_path / "repo_views"))
    repo1.optimize(None, [{"id": i, "score": 10} for i in range(50)], chunk_size=50)
    b1 = repo1.branch("main")
    b1.delete(where=col("id") < 5)
    b1.update({0: {"score": 999}})  # sparse patch on logical row 0 (physical row 5)
    s_v1 = b1.create_view("tens", where=col("score") == 10)
    v_rows = s_v1.head(100, view="tens")["id"]
    assert len(v_rows) == 44
    assert all(i >= 6 for i in v_rows)
    repo1.verify("main", deep=True)

    # 2. cast_columns() widening + sparse overlay + dense overlay + compact()
    repo2 = DatasetRepo(str(tmp_path / "repo_widen"))
    repo2.optimize(
        None,
        [{"id": i, "x": np.int32(i), "t": np.array([1.0, 2.0], dtype=np.float32)} for i in range(20)],
        chunk_size=10,
    )
    b2 = repo2.branch("main")
    b2.cast_columns({"x": "int64"})
    b2.update({0: {"x": 1 << 40}})  # sparse overlay after widening int32 -> int64
    got = b2.snapshot().take([0, 1], columns=["x"])["x"]
    assert list(got) == [1 << 40, 1]
    b2.update({"x": (1 << 41) + 7}, where=col("id") >= 10)  # dense overlay after widening
    got2 = b2.snapshot().take([0, 1, 10, 19], columns=["x"])["x"]
    assert list(got2) == [1 << 40, 1, (1 << 41) + 7, (1 << 41) + 7]
    b2.append([{"id": 20, "x": np.int64(1 << 42), "t": np.array([3.0, 4.0], dtype=np.float32)}])
    s_c2 = b2.compact(chunk_size=50)
    assert s_c2.total_rows == 21
    assert list(s_c2.take([0, 1, 10, 20], columns=["x"])["x"]) == [1 << 40, 1, (1 << 41) + 7, 1 << 42]
    repo2.verify("main", deep=True)

    # 3. float32 ZoneMap NEP-50 pruning + `on=` float32 key lookup + f16/bf16 isin
    repo3 = DatasetRepo(str(tmp_path / "repo_f32"))
    repo3.optimize(
        None,
        [
            {"k": np.float32(0.1 if i < 5 else 0.2), "f16": np.float16(1.5 if i % 2 == 0 else 2.5), "v": i}
            for i in range(10)
        ],
        chunk_size=10,
    )
    b3 = repo3.branch("main")
    b3.update({"v": 999}, where=col("k") == 0.1)
    assert list(b3.snapshot().take(list(range(10)), columns=["v"])["v"]) == [999] * 5 + [5, 6, 7, 8, 9]
    b3.update({0.2: {"v": 777}}, on="k")
    assert list(b3.snapshot().take(list(range(10)), columns=["v"])["v"]) == [999] * 5 + [777] * 5
    s_f16 = b3.delete(where=col("f16").isin([1.5]))
    assert s_f16.total_rows == 5
    repo3.verify("main", deep=True)

    # 4. Transactions: no-op ZoneMap-pruned tx.update, simultaneous rename swap, tensor cast, unknown col rejection
    repo4 = DatasetRepo(str(tmp_path / "repo_tx"))
    repo4.optimize(
        None,
        [{"id": i, "a": i, "b": i * 10, "t": np.array([1.0, 2.0], dtype=np.float32)} for i in range(10)],
        chunk_size=5,
    )
    b4 = repo4.branch("main")
    with b4.transaction() as tx:
        tx.update({"a": 999}, where=col("id") == 99999)  # ZoneMap pruned -> no-op, must NOT raise!
        tx.append([{"id": 10, "a": 10, "b": 100, "t": np.array([3.0, 4.0], dtype=np.float32)}])
        tx.rename_columns({"a": "b", "b": "a"})  # simultaneous swap inside mixed tx
        tx.cast_columns({"t": "float64"})  # tensor elem_dtype cast inside mixed tx
    s4 = b4.snapshot()
    assert s4.total_rows == 11
    row0 = s4.take([0], columns=["a", "b"])
    assert row0["a"] == [0]
    assert row0["b"] == [0]
    row1 = s4.take([1], columns=["a", "b"])
    assert row1["a"] == [10]
    assert row1["b"] == [1]
    with pytest.raises(SchemaEvolutionError):
        b4.upsert([{"id": 99, "a": 1, "b": 2, "t": np.array([0.0, 0.0]), "typo_col": 123}], on="id")
    repo4.verify("main", deep=True)

    # 5. Python fallback paths + DV awareness (compact, upsert, update, delete, overlaid base cols)
    repo5 = DatasetRepo(str(tmp_path / "repo_py_fallback"))
    repo5.optimize(
        None,
        [{"id": i, "label": i, "u": np.uint64(i), "val": f"v{i}", "tags": [i, i + 1]} for i in range(10)],
        chunk_size=5,
    )
    b5 = repo5.branch("main")
    b5.delete(on="id", keys=[2])  # DV delete id=2
    b5.update({0: {"label": 99}})  # create overlay on base col `label`
    # Upsert reinserting previously DV-deleted key `id=2` via strategy="rewrite" must NOT lose the row!
    s_up = b5.upsert(
        [{"id": 2, "label": 22, "u": np.uint64(22), "val": "reinserted", "tags": [2, 3]}],
        on="id",
        strategy="rewrite",
    )
    assert s_up.total_rows == 10
    all_rows5 = _read_all_rows(s_up)
    by_id5 = {r["id"]: r for r in all_rows5}
    assert by_id5[2]["val"] == "reinserted"
    assert by_id5[2]["label"] == 22
    # Callable update preserves uint64 dtype and skips DV-deleted rows
    b5.delete(indices=[0])
    seen_ids: list[int] = []

    def _bump_u(row: dict[str, Any]) -> dict[str, Any]:
        seen_ids.append(row["id"])
        return {"u": row["u"] + 1}

    b5.update(_bump_u, input_columns=["id", "u"])
    assert 0 not in seen_ids
    # Nullable list patch via None falls back to Python cleanly (no UnsupportedFeature)
    b5.update({0: {"tags": None}})
    assert b5.snapshot().take([0], columns=["tags"])["tags"][0] is None
    # Incompatible list element type rejected by _validate_and_widen_schema
    with pytest.raises(SchemaEvolutionError):
        b5.update(lambda _r: {"tags": ["bad", "type"]}, where=col("id") == 2)
    # Python fallback compact clears DV and excludes deleted rows
    with patch("litdata.ldv2.crud.try_rust_compact", return_value=None):
        s_py_comp = b5.compact(chunk_size=20)
    assert s_py_comp._root.get("deletion_vector") is None
    assert s_py_comp.total_rows == 9
    repo5.verify("main", deep=True)

    # 6. Merge conflicts: concurrent view vs DV on same page, and concurrent drop vs overlay update
    repo6 = DatasetRepo(str(tmp_path / "repo_merge_conflicts"))
    repo6.optimize(None, [{"id": i, "score": i} for i in range(10)], chunk_size=10)
    b_base = repo6.branch("main")
    b_view = repo6.create_branch("add_view", source=b_base.snapshot().id)
    b_dv = repo6.create_branch("del_dv", source=b_base.snapshot().id)
    b_view.create_view("high", where=col("score") >= 5)
    b_dv.delete(indices=[7])
    with pytest.raises(MergeConflictError):
        b_view.merge("del_dv")

    b_drop = repo6.create_branch("drop_score", source=b_base.snapshot().id)
    b_ov = repo6.create_branch("upd_score", source=b_base.snapshot().id)
    b_drop.drop_columns(["score"])
    b_ov.update({0: {"score": 999}})
    with pytest.raises(MergeConflictError):
        b_drop.merge("upd_score")
    with pytest.raises(MergeConflictError):
        b_ov.merge("drop_score")

    # 7. Empty / 100%-DV-deleted snapshot to_arrow() preserves typed schema
    if _PYARROW_AVAILABLE:
        b_empty = repo6.create_branch("empty_dv", source=b_base.snapshot().id)
        s_empty = b_empty.delete(where=col("id") >= 0)
        assert s_empty.total_rows == 0
        tbl = s_empty.to_arrow()
        assert tbl.num_rows == 0
        assert tbl.column_names == ["id", "score"]
        assert str(tbl.schema.field("id").type) == "int64"


def test_transaction_widening_upserts_rewrite_and_expr_on_updates(tmp_path: Path) -> None:
    """Transactions support widening upserts, rewrite/callable CRUD, and ColumnExpr+on= in one commit."""
    # 1. Mixed tx: delete + dtype-widening upsert + omitting existing non-nullable sidecar col in ONE commit
    repo = DatasetRepo(str(tmp_path / "tx_widen"))
    repo.optimize(
        None,
        [{"id": i, "score": np.int32(i), "vec": np.array([float(i), 1.0], dtype=np.float32)} for i in range(6)],
        chunk_size=3,
    )
    b = repo.branch("main")
    b.add_columns({"advantage": np.array([0.1 * i for i in range(6)], dtype=np.float64)})
    head_before = b.snapshot().id

    with b.transaction(message="rl step widen") as tx:
        tx.delete(where=col("id") == 1)
        # Widens int32 -> float64 on matched row, patches tensor, omits sidecar 'advantage' on insert,
        # and re-inserts the just-deleted key id=1 cleanly inside the same commit.
        tx.upsert(
            [
                {"id": 0, "score": 12.5, "vec": np.array([9.0, 9.0], dtype=np.float32)},
                {"id": 1, "score": 1.25, "vec": np.array([1.0, 2.0], dtype=np.float32)},
                {"id": 10, "score": 10.75, "vec": np.array([3.0, 4.0], dtype=np.float32)},
            ],
            on="id",
        )
    s1 = b.snapshot()
    assert s1.parent_ids == [head_before]  # Single atomic MVCC commit
    assert s1.total_rows == 7
    rows1 = {r["id"]: r for r in _read_all_rows(s1)}
    assert rows1[0]["score"] == pytest.approx(12.5)
    assert np.allclose(rows1[0]["vec"], [9.0, 9.0])
    assert rows1[0]["advantage"] == pytest.approx(0.0)
    assert rows1[1]["score"] == pytest.approx(1.25)
    assert rows1[1]["advantage"] is None
    assert rows1[10]["score"] == pytest.approx(10.75)
    assert rows1[10]["advantage"] is None
    assert rows1[2]["advantage"] == pytest.approx(0.2)
    assert repo.verify("main", deep=True).ok

    # 2. Adding brand-new columns inside tx.upsert(allow_new_columns=True) and tx.append(allow_new_columns=True)
    # Default allow_new_columns=False still rejects unknown columns with SchemaEvolutionError
    with pytest.raises(SchemaEvolutionError), b.transaction() as tx:
        tx.upsert([{"id": 0, "typo_col": 1}], on="id")

    head_before_new = b.snapshot().id
    with b.transaction(message="add new cols atomically") as tx:
        tx.delete(where=col("id") == 5)
        tx.upsert(
            [
                {"id": 2, "kl_div": 0.02, "tag": "kept"},
                {"id": 20, "score": 20.0, "vec": np.array([5.0, 6.0], dtype=np.float32), "kl_div": 0.05, "tag": "new"},
            ],
            on="id",
            allow_new_columns=True,
        )
        tx.append(
            [{"id": 21, "score": 21.0, "vec": np.array([7.0, 8.0], dtype=np.float32), "extra_flag": True}],
            allow_new_columns=True,
        )
    s2 = b.snapshot()
    assert s2.parent_ids == [head_before_new]
    assert s2.total_rows == 8
    rows2 = {r["id"]: r for r in _read_all_rows(s2)}
    assert 5 not in rows2
    assert rows2[2]["kl_div"] == pytest.approx(0.02)
    assert rows2[2]["tag"] == "kept"
    assert rows2[3]["kl_div"] is None
    assert rows2[3]["tag"] is None
    assert rows2[20]["kl_div"] == pytest.approx(0.05)
    assert rows2[20]["tag"] == "new"
    assert rows2[20]["extra_flag"] is None
    assert rows2[21]["extra_flag"] is True
    assert rows2[21]["kl_div"] is None
    assert repo.verify("main", deep=True).ok

    # 3. strategy='rewrite', callable updates/deletes, and ColumnExpr RHS with on= inside a single transaction
    repo2 = DatasetRepo(str(tmp_path / "tx_rewrite_expr"))
    repo2.optimize(None, [{"id": i, "reward": float(i), "group": i % 2} for i in range(8)], chunk_size=4)
    b2 = repo2.branch("main")
    head2 = b2.snapshot().id

    with b2.transaction(message="rewrite + expr on + callables") as tx:
        # ColumnExpr RHS with on= (mapping form)
        tx.update({0: {"reward": col("reward") + 10.0}, 2: {"reward": col("reward") * 3.0}}, on="id")
        # ColumnExpr RHS with on= (iterable of record dicts form)
        tx.update([{"id": 4, "reward": col("reward") + 100.0}], on="id")
        # strategy="rewrite" update + callable update
        tx.update({"reward": 50.0}, where=col("id") == 6, strategy="rewrite")
        tx.update(lambda row: {"reward": row["reward"] + 0.5}, indices=[3], input_columns=["reward"])
        # Callable delete (DV) + strategy="rewrite" delete
        tx.delete(lambda batch: np.asarray(batch["id"]) == 1, input_columns=["id"])
        tx.delete(where=col("id") == 7, strategy="rewrite")
        # strategy="rewrite" upsert
        tx.upsert(
            [{"id": 5, "reward": 55.0, "group": 1}, {"id": 99, "reward": 99.0, "group": 1}], on="id", strategy="rewrite"
        )

    s_rw = b2.snapshot()
    assert s_rw.parent_ids == [head2]
    rows_rw = {r["id"]: r["reward"] for r in _read_all_rows(s_rw)}
    assert set(rows_rw.keys()) == {0, 2, 3, 4, 5, 6, 99}
    assert rows_rw[0] == pytest.approx(10.0)
    assert rows_rw[2] == pytest.approx(6.0)
    assert rows_rw[3] == pytest.approx(3.5)
    assert rows_rw[4] == pytest.approx(104.0)
    assert rows_rw[5] == pytest.approx(55.0)
    assert rows_rw[6] == pytest.approx(50.0)
    assert rows_rw[99] == pytest.approx(99.0)
    assert repo2.verify("main", deep=True).ok

    # 4. Standalone branch.update(..., on=...) with ColumnExpr RHS & branch.upsert/append(allow_new_columns=True)
    b2.update({0: {"reward": col("reward") + 1.0}}, on="id")
    b2.upsert(
        [{"id": 0, "stage": "sft"}, {"id": 100, "reward": 100.0, "group": 0, "stage": "rl"}],
        on="id",
        allow_new_columns=True,
    )
    b2.append([{"id": 101, "reward": 101.0, "group": 1, "epoch_id": 2}], allow_new_columns=True)
    rows_final = {r["id"]: r for r in _read_all_rows(b2.snapshot())}
    assert rows_final[0]["reward"] == pytest.approx(11.0)
    assert rows_final[0]["stage"] == "sft"
    assert rows_final[100]["stage"] == "rl"
    assert rows_final[101]["epoch_id"] == 2
    assert rows_final[2]["stage"] is None
    assert repo2.verify("main", deep=True).ok
