"""Regression tests for LDV2 CRUD, sidecar overlays, snapshot integrity, and type semantics."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litdata.ldv2 import (
    DatasetRepo,
    VerificationError,
    col,
)
from litdata.ldv2.leases import WriterLease
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL,
    TYPE_BF16,
    TYPE_BOOL,
    TYPE_FIXED_TENSOR,
    TYPE_FP8_E4M3FN,
    TYPE_INT4,
    TYPE_TEMPORAL_ARRAY,
    TYPE_VAR_TENSOR,
    RawTypedTensor,
    decode_default_value_bytes,
)


def _set_column_default(repo: DatasetRepo, branch_name: str, col_name: str, default_bytes: bytes) -> None:
    br = repo.branch(branch_name)
    ref_doc, ref_meta = br.head_ref()
    snap = br.snapshot()
    new_root = json.loads(json.dumps(snap._root))
    for c in new_root["schema"]["columns"]:
        if c["name"] == col_name:
            c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_HAS_DEFAULT
            c["default_value_bytes"] = list(default_bytes)
    tx_id = uuid.uuid4().hex
    with WriterLease(repo._get_store, tx_id=tx_id, base_snapshot_id=snap.id) as lease:
        repo._commit_new_snapshot(
            branch_name=branch_name,
            parent_ref_doc=ref_doc,
            parent_ref_meta=ref_meta,
            new_root=new_root,
            tx_id=tx_id,
            lease=lease,
            newly_written_ca_keys=[],
            message=f"set default on {col_name}",
        )


@pytest.mark.parametrize("score_dtype", [np.float32, np.float64])
def test_transaction_upsert_and_update_on_multi_column_sidecar_layer(
    tmp_path: Path, score_dtype: type[np.floating[Any]]
) -> None:
    """Updating/upserting columns added via a multi-column sidecar works for both float32 and float64."""
    repo = DatasetRepo(str(tmp_path / f"rl_sidecar_{score_dtype.__name__}"), allow_unsafe_local_fs=True)
    n = 12
    records = [{"id": i, "prompt": f"problem {i}", "source": "math" if i % 2 == 0 else "code"} for i in range(n)]
    repo.optimize(None, records, chunk_size=6)
    main = repo.branch("main")

    # Add a 3-column non-overlay sidecar layer (same pattern as difficulty scoring in RL pipelines).
    main.add_columns(
        {
            "difficulty_score": np.linspace(0.1, 0.9, n, dtype=score_dtype),
            "tier": [f"t{i % 3}" for i in range(n)],
            "quality_score": np.full(n, 0.5, dtype=score_dtype),
        },
        layer="difficulty_scores",
        message="add difficulty scores",
    )

    branch = repo.create_branch("curated", source="main")
    with branch.transaction(message="filter, patch, and upsert") as tx:
        tx.delete(where=col("id") == 0)
        tx.update(
            where=col("id") == 1,
            updates={"difficulty_score": score_dtype(0.95), "tier": "hard"},
        )
        tx.upsert(
            on="id",
            records=[
                {
                    "id": 2,
                    "prompt": "problem 2 revised",
                    "source": "math",
                    "difficulty_score": score_dtype(0.77),
                    "tier": "medium",
                    "quality_score": score_dtype(0.88),
                },
                {
                    "id": 99,
                    "prompt": "new hard problem",
                    "source": "code",
                    "difficulty_score": score_dtype(0.99),
                    "tier": "hard",
                    "quality_score": score_dtype(0.95),
                },
            ],
        )

    # Second upsert against the newly created per-column overlay layer must reuse the overlay cleanly.
    with branch.transaction(message="second upsert over overlay") as tx:
        tx.upsert(
            on="id",
            records=[
                {
                    "id": 2,
                    "prompt": "problem 2 revised v2",
                    "source": "math",
                    "difficulty_score": score_dtype(0.81),
                    "tier": "hard",
                    "quality_score": score_dtype(0.91),
                },
            ],
        )

    branch.create_view("hard_only", where=col("tier") == "hard")
    main.merge("curated")

    snap = main.snapshot()
    rows = {r["id"]: r for r in snap.iter_rows()}
    assert 0 not in rows
    assert len(rows) == n
    assert rows[1]["tier"] == "hard"
    assert rows[1]["difficulty_score"] == pytest.approx(0.95, rel=1e-5)
    assert rows[2]["prompt"] == "problem 2 revised v2"
    assert rows[2]["tier"] == "hard"
    assert rows[2]["difficulty_score"] == pytest.approx(0.81, rel=1e-5)
    assert rows[2]["quality_score"] == pytest.approx(0.91, rel=1e-5)
    assert rows[99]["prompt"] == "new hard problem"
    assert rows[99]["tier"] == "hard"
    assert rows[99]["difficulty_score"] == pytest.approx(0.99, rel=1e-5)

    # Verify views, both compaction modes, and deep integrity verification.
    hard_rows = {r["id"] for r in snap.iter_rows(view="hard_only")}
    assert {1, 2, 99}.issubset(hard_rows)

    main.compact(fold_sidecars=False, message="compact keep sidecars")
    rows_after_c1 = {r["id"]: r for r in main.snapshot().iter_rows()}
    assert rows_after_c1.keys() == rows.keys()
    assert rows_after_c1[2]["difficulty_score"] == pytest.approx(0.81, rel=1e-5)
    assert rows_after_c1[99]["quality_score"] == pytest.approx(0.95, rel=1e-5)

    main.compact(fold_sidecars=True, message="compact fold sidecars")
    rows_after_c2 = {r["id"]: r for r in main.snapshot().iter_rows()}
    assert rows_after_c2.keys() == rows.keys()
    assert rows_after_c2[2]["tier"] == "hard"
    assert rows_after_c2[99]["prompt"] == "new hard problem"
    assert repo.verify("main", deep=True).ok is True


def test_schema_widening_reencodes_default_and_rejects_fixed_to_var_tensor_with_default(tmp_path: Path) -> None:
    """Widening a column with a default re-encodes default_value_bytes; FixedTensor->VarTensor with default raises."""
    repo = DatasetRepo(str(tmp_path / "widen_defaults"), allow_unsafe_local_fs=True)
    repo.optimize(None, [{"id": 0}, {"id": 1}], chunk_size=2)
    main = repo.branch("main")
    main.add_columns({"score": np.array([10, 20], dtype=np.int32)}, layer="scores")
    _set_column_default(repo, "main", "score", struct.pack("<i", 7))

    # Updating `score` to float64 widens the column from int32 -> float64 and must re-encode default 7 -> 7.0!
    main.update(where=col("id") == 0, updates={"score": 1.5})
    # Appending a chunk omitting `score` leaves a missing sidecar slot that must decode the widened f64 default 7.0.
    main.append([{"id": 2}, {"id": 3}], chunk_size=2)
    vals = main.snapshot().to_list(columns=["id", "score"])
    assert vals[0]["score"] == pytest.approx(1.5)
    assert vals[1]["score"] == pytest.approx(20.0)
    assert vals[2]["score"] == pytest.approx(7.0)
    assert vals[3]["score"] == pytest.approx(7.0)

    # FixedTensor with a default value cannot be widened to VarTensor.
    repo2 = DatasetRepo(str(tmp_path / "widen_tensor_default"), allow_unsafe_local_fs=True)
    repo2.optimize(
        None,
        [{"id": 0, "vec": np.zeros(3, dtype=np.float32)}, {"id": 1, "vec": np.ones(3, dtype=np.float32)}],
        chunk_size=2,
    )
    _set_column_default(repo2, "main", "vec", np.array([1.0, 2.0, 3.0], dtype=np.float32).tobytes())
    b2 = repo2.branch("main")
    with pytest.raises((ValueError, Exception), match="default"):
        b2.update(where=col("id") == 0, updates={"vec": np.array([1.0, 2.0], dtype=np.float32)})


def test_update_clears_unresolved_all_null_flag_and_upsert_handles_nan_bool_and_json(tmp_path: Path) -> None:
    """Updating an all-null column clears its unresolved flag; upsert handles NaN/bool keys and JSON columns."""
    repo = DatasetRepo(str(tmp_path / "crud_edge_semantics"), allow_unsafe_local_fs=True)
    repo.optimize(
        None,
        [
            {"k": 1.0, "meta": {"a": 1}, "note": None},
            {"k": 2.0, "meta": {"a": 2}, "note": None},
        ],
        chunk_size=2,
    )
    main = repo.branch("main")

    # Updating an all-null column to strings must clear COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL.
    main.update(where=col("k") == 1.0, updates={"note": "filled"})
    snap = main.snapshot()
    note_meta = next(c for c in snap._root["schema"]["columns"] if c["name"] == "note")
    assert (int(note_meta["flags"]) & COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL) == 0

    # Upsert with NaN key must NOT silently drop the record or collide with another NaN record.
    with main.transaction(message="nan keys and json dict") as tx:
        tx.upsert(
            on="k",
            records=[
                {"k": float("nan"), "meta": {"a": 3}, "note": "nan1"},
                {"k": float("nan"), "meta": {"a": 4}, "note": "nan2"},
            ],
        )

    rows = main.snapshot().to_list()
    assert len(rows) == 4
    nan_notes = [r["note"] for r in rows if isinstance(r["k"], float) and math.isnan(r["k"])]
    assert nan_notes == ["nan1", "nan2"]

    # Bool key must not silently overwrite int key 1 in an int64 key column.
    from litdata.ldv2.exceptions import SchemaEvolutionError

    repo_int = DatasetRepo(str(tmp_path / "bool_key_guard"), allow_unsafe_local_fs=True)
    repo_int.optimize(None, [{"id": 0, "val": "zero"}, {"id": 1, "val": "one"}], chunk_size=2)
    bi = repo_int.branch("main")
    with pytest.raises(SchemaEvolutionError), bi.transaction(message="bool vs int key") as tx:
        tx.upsert(on="id", records=[{"id": True, "val": "should_not_overwrite_1"}])
    by_id = bi.snapshot().to_list()
    assert by_id[1] == {"id": 1, "val": "one"}


def test_update_var_tensor_preserves_raw_typed_tensor_shape(tmp_path: Path) -> None:
    """Patching a TYPE_VAR_TENSOR column with RawTypedTensor preserves per-row tensor shapes."""
    repo = DatasetRepo(str(tmp_path / "var_tensor_raw"), allow_unsafe_local_fs=True)
    repo.optimize(
        None,
        [
            {
                "id": 0,
                "t": RawTypedTensor(TYPE_FP8_E4M3FN, (2, 2), np.array([[1, 2], [3, 4]], dtype=np.uint8).tobytes()),
            },
            {
                "id": 1,
                "t": RawTypedTensor(TYPE_FP8_E4M3FN, (1, 3), np.array([[5, 6, 7]], dtype=np.uint8).tobytes()),
            },
        ],
        chunk_size=2,
    )
    main = repo.branch("main")
    new_cell = RawTypedTensor(TYPE_FP8_E4M3FN, (2, 2), np.array([[9, 10, 11, 12]], dtype=np.uint8).tobytes())
    main.update(where=col("id") == 1, updates={"t": new_cell})
    snap = main.snapshot()
    t_vals = snap.take([0, 1], columns=["t"])["t"]
    assert tuple(t_vals[0].shape) == (2, 2)
    assert tuple(t_vals[1].shape) == (2, 2)


def test_snapshot_duplicate_columns_validation_and_empty_columns_consistency(tmp_path: Path) -> None:
    """Duplicate columns are deduplicated, multi-D masks rejected, and head/iter_rows/take align on columns=[]."""
    repo = DatasetRepo(str(tmp_path / "snap_dedup"), allow_unsafe_local_fs=True)
    repo.optimize(
        None,
        [
            {"id": 0, "vec": np.array([0.0, 1.0], dtype=np.float32)},
            {"id": 1, "vec": np.array([2.0, 3.0], dtype=np.float32)},
            {"id": 2, "vec": np.array([4.0, 5.0], dtype=np.float32)},
        ],
        chunk_size=3,
    )
    main = repo.branch("main")
    snap = main.snapshot()

    # Deduplication across read APIs
    assert list(snap[["id", "id"]].keys()) == ["id"]
    assert list(snap.take([0, 1], columns=["id", "id"]).keys()) == ["id"]
    assert list(snap.head(2, columns=["id", "id"]).keys()) == ["id"]
    assert list(next(snap.iter_batches(columns=["id", "id"])).keys()) == ["id"]
    if importlib.util.find_spec("pyarrow") is not None:
        assert snap.to_arrow(columns=["id", "id"]).column_names == ["id"]
    assert list(snap.stats(columns=["id", "id"]).keys()) == ["id"]

    # Upfront validation even when n=0
    with pytest.raises(KeyError):
        snap.head(0, columns=["does_not_exist"])
    with pytest.raises(KeyError):
        snap.head(0, where=col("does_not_exist") == 1)

    # Consistent columns=[] behavior across take, head, iter_rows
    assert snap.take([0, 1], columns=[], orient="rows") == [{}, {}]
    assert snap.head(2, columns=[], orient="rows") == [{}, {}]
    assert snap.head(2, columns=[], where=col("id") >= 1, orient="rows") == [{}, {}]
    assert list(snap.iter_rows(columns=[], where=col("id") >= 1)) == [{}, {}]

    # Multi-D ColumnExpr mask (e.g. passing a 2-D fixed tensor column directly as where=) must raise ValueError.
    with pytest.raises(ValueError, match="1-D boolean mask"):
        list(snap.iter_batches(where=col("vec")))
    # Ordering comparison on multi-D fixed tensor column must raise TypeError cleanly.
    with pytest.raises(TypeError, match="unsupported"):
        list(snap.iter_batches(where=col("vec") > 0))

    # _prewarm_sidecar_pages accepts single-pass generators without exhausting on the first pass.
    main.add_columns({"extra": np.array([10, 20, 30], dtype=np.int64)}, layer="s1")
    snap2 = main.snapshot()
    sc_cache: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
    snap2._prewarm_sidecar_pages(["extra"], (i for i in range(1)), sc_cache)
    assert len(sc_cache) == 1


def test_snapshot_node_cache_blake3_self_heals_corrupted_page(tmp_path: Path) -> None:
    """Corrupting a cached directory page on disk is detected via BLAKE3-256 and self-healed from the store."""
    store_dir = tmp_path / "repo"
    cache_dir = tmp_path / "cache"
    repo = DatasetRepo(str(store_dir), cache_dir=str(cache_dir), allow_unsafe_local_fs=True)
    repo.optimize(None, [{"id": 10}, {"id": 20}, {"id": 30}], chunk_size=3)

    # Warm the persistent NodeCache by reading the snapshot once.
    snap1 = repo.branch("main").snapshot()
    assert list(snap1.take([0, 1, 2])["id"]) == [10, 20, 30]

    # Corrupt every cached file in cache_dir on disk.
    corrupted_any = False
    for p in cache_dir.rglob("*"):
        if p.is_file() and p.stat().st_size > 0:
            p.write_bytes(b"CORRUPTED_CACHE_BYTES" * 8)
            corrupted_any = True
    assert corrupted_any

    # Re-opening with the same cache_dir must detect corruption, evict, and self-heal from store!
    repo2 = DatasetRepo.open(str(store_dir), cache_dir=str(cache_dir), allow_unsafe_local_fs=True)
    snap2 = repo2.branch("main").snapshot()
    assert list(snap2.take([0, 1, 2])["id"]) == [10, 20, 30]

    # Corrupting the backing store page file itself must raise VerificationError (not silent garbage).
    page_files = list((store_dir / "pages").glob("*.ldm"))
    assert page_files
    page_files[0].write_bytes(b"CORRUPTED_STORE_PAGE")
    repo3 = DatasetRepo.open(str(store_dir), allow_unsafe_local_fs=True)
    with pytest.raises(VerificationError):
        repo3.branch("main").snapshot().take([0])


def test_snapshot_sparse_patch_merges_over_missing_fallback_sidecar_slot(tmp_path: Path) -> None:
    """When a sparse patch overlays a sidecar with a missing chunk slot, patched rows survive over default/null."""
    repo = DatasetRepo(str(tmp_path / "sparse_missing_fb"), allow_unsafe_local_fs=True)
    repo.optimize(None, [{"id": i} for i in range(20)], chunk_size=20)
    main = repo.branch("main")
    main.add_columns({"score": np.full(20, 10, dtype=np.int64)}, layer="tags")
    _set_column_default(repo, "main", "score", struct.pack("<q", 42))

    # Second chunk omits the `tags` sidecar so chunk 1 has a missing slot in layer `tags` (default = 42).
    main.append([{"id": i} for i in range(20, 40)], chunk_size=20)
    # Sparse-patch a single row in chunk 1 (row 25 -> 999); unpatched rows in chunk 1 must remain 42!
    main.update(where=col("id") == 25, updates={"score": 999})

    snap = main.snapshot()
    scores = list(snap.take(list(range(20, 30)), columns=["score"])["score"])
    assert scores == [42, 42, 42, 42, 42, 999, 42, 42, 42, 42]


def test_snapshot_to_arrow_4bit_tensors_and_temporal_array_with_null_chunk(tmp_path: Path) -> None:
    """to_arrow() handles 4-bit packed fixed/var tensors across multi-chunk nullable chunks."""
    pytest.importorskip("pyarrow")
    repo = DatasetRepo(str(tmp_path / "arrow_types"), allow_unsafe_local_fs=True)
    # 5-element int4 tensor packs into ceil(5/2) = 3 bytes!
    q0 = RawTypedTensor(TYPE_INT4, (5,), bytes([0x12, 0x34, 0x50]))
    q1 = RawTypedTensor(TYPE_INT4, (5,), bytes([0x67, 0x89, 0xA0]))
    repo.optimize(None, [{"id": 0, "q4": q0}, {"id": 1, "q4": q1}], chunk_size=2)
    repo.branch("main").append([{"id": 2, "q4": None}, {"id": 3, "q4": None}], chunk_size=2)

    tbl = repo.branch("main").snapshot().to_arrow()
    assert tbl.num_rows == 4
    assert tbl.column("q4").null_count == 2
    assert len(tbl.column("q4")[0].as_py()) == 3

    # Multi-chunk VarTensor int4
    repo_var = DatasetRepo(str(tmp_path / "arrow_var_4bit"), allow_unsafe_local_fs=True)
    repo_var.optimize(
        None,
        [
            {"id": 0, "vq": RawTypedTensor(TYPE_INT4, (2, 2), bytes([0x12, 0x34]))},
            {"id": 1, "vq": RawTypedTensor(TYPE_INT4, (2, 3), bytes([0x56, 0x78, 0x90]))},
        ],
        chunk_size=2,
    )
    repo_var.branch("main").append([{"id": 2, "vq": None}], chunk_size=1)
    tv = repo_var.branch("main").snapshot().to_arrow()
    assert tv.num_rows == 3
    assert tv.column("vq").null_count == 1

    assert TYPE_TEMPORAL_ARRAY == 25
    assert TYPE_FIXED_TENSOR == 20
    assert TYPE_VAR_TENSOR == 21


def test_snapshot_stats_bool_default_and_exact_int64_and_isin_expressions(tmp_path: Path) -> None:
    """stats() normalizes TYPE_BOOL defaults/ZoneMaps; exact int64 > 2^53 and IsIn(NaN) evaluate accurately."""
    repo = DatasetRepo(str(tmp_path / "stats_expr"), allow_unsafe_local_fs=True)
    big_a = (1 << 53) + 1
    big_b = (1 << 53) + 2
    repo.optimize(
        None,
        [{"big": big_a, "x": 1.0}, {"big": big_b, "x": float("nan")}],
        chunk_size=2,
    )
    main = repo.branch("main")
    main.add_columns({"ok": np.array([True, True], dtype=np.bool_)}, layer="flags")
    _set_column_default(repo, "main", "ok", bytes([0]))

    # Chunk 1 has no `flags` sidecar slot -> reads default False, so min must become False and max True.
    main.append([{"big": big_b, "x": 2.0}], chunk_size=1)

    snap = main.snapshot()
    st = snap.stats(columns=["ok"])["ok"]
    assert st["min"] is False
    assert st["max"] is True

    # Exact int64 > 2^53 equality must distinguish 2^53+1 from 2^53+2.
    matched = snap.to_list(columns=["big"], where=col("big") == big_a)
    assert [r["big"] for r in matched] == [big_a]

    # IsIn with NaN must follow IEEE-754 (NaN != NaN) and never match NaN rows.
    matched_nan = snap.to_list(columns=["x"], where=col("x").isin([float("nan"), 1.0]))
    assert [r["x"] for r in matched_nan] == [1.0]

    # decode_default_value_bytes checks COL_SCHEMA_FLAG_HAS_DEFAULT cleanly.
    cmeta_bool = {
        "logical_type_id": TYPE_BOOL,
        "flags": 0,
        "default_value_bytes": [1],
    }
    assert decode_default_value_bytes(cmeta_bool, 2) == [None, None]
    assert TYPE_BF16 == 11


def test_roaring_views_auto_refresh_across_upsert_append_update_compact_rename_and_stale_callable(
    tmp_path: Path,
) -> None:
    """Declarative views auto-refresh on upsert/append/update/compact/rename; callable views flag stale."""
    repo = DatasetRepo(str(tmp_path / "rl_archive"), allow_unsafe_local_fs=True)
    repo.optimize(
        None,
        [{"id": "r0", "reward": 0.95, "tag": "math"}],
        chunk_size=4,
    )
    b = repo.branch("main")
    b.create_view("hq", where=col("reward") >= 0.9)
    b.create_view("hq_math", where=col("tag") == "math", parent_view="hq")
    b.create_view(
        "custom_hq",
        where=lambda batch: np.asarray(batch["reward"], dtype=np.float64) >= 0.9,
        input_columns=["reward"],
    )

    assert b.total_rows == 1
    assert b.view_rows("hq") == 1
    assert b.view_rows("hq_math") == 1
    assert b.view_info("hq")["stale"] is False
    assert b.view_info("hq")["refreshable"] is True
    assert b.view_info("custom_hq")["refreshable"] is False

    # 1. tx.upsert updates existing row0 (drops below threshold -> 0.2) AND inserts row1 (reward=1.0).
    with b.transaction(message="upsert rollouts") as tx:
        tx.upsert(
            [
                {"id": "r0", "reward": 0.2, "tag": "math"},
                {"id": "r1", "reward": 1.0, "tag": "math"},
                {"id": "r2", "reward": 0.98, "tag": "code"},
            ],
            on="id",
        )

    assert b.total_rows == 3
    assert b.view_rows("hq") == 2
    assert {r["id"] for r in b.view("hq").to_list()} == {"r1", "r2"}
    assert b.view_rows("hq_math") == 1
    assert [r["id"] for r in b.view("hq_math").to_list()] == ["r1"]
    assert b.view_info("hq")["stale"] is False
    # Custom callable view is flagged stale rather than silently hiding new rows.
    assert b.view_info("custom_hq")["stale"] is True

    # 2. branch.append auto-refreshes declarative views on newly appended pages.
    b.append([{"id": "r3", "reward": 0.99, "tag": "math"}, {"id": "r4", "reward": 0.1, "tag": "math"}])
    assert b.total_rows == 5
    assert b.view_rows("hq") == 3
    assert {r["id"] for r in b.view("hq").to_list()} == {"r1", "r2", "r3"}
    assert b.view_rows("hq_math") == 2
    assert {r["id"] for r in b.view("hq_math").to_list()} == {"r1", "r3"}

    # 3. compact(fold_sidecars=True) preserves exact view rows and view handles.
    s_comp = b.compact(fold_sidecars=True)
    assert s_comp.total_rows == 5
    assert s_comp.view_rows("hq") == 3
    assert s_comp.view("hq").total_rows == 3
    assert len(s_comp.view("hq")) == 3
    assert {r["id"] for r in s_comp.view("hq").to_list()} == {"r1", "r2", "r3"}

    # 4. rename_columns rewrites stored predicate so subsequent updates still auto-refresh!
    b.rename_columns({"reward": "score"})
    b.update({"score": 0.97}, where=col("id") == "r4")
    assert b.view_rows("hq") == 4
    assert {r["id"] for r in b.view("hq").to_list()} == {"r1", "r2", "r3", "r4"}

    # 5. Python CoW strategy="rewrite" update also auto-refreshes declarative views.
    b.update({"score": 0.05}, where=col("id") == "r2", strategy="rewrite")
    assert b.view_rows("hq") == 3
    assert {r["id"] for r in b.view("hq").to_list()} == {"r1", "r3", "r4"}

    # 6. Explicit branch.refresh_views() works for all or named declarative views and rejects callable views by name.
    s_ref = b.refresh_views("hq")
    assert s_ref.view_rows("hq") == 3
    assert s_ref.view_info("hq")["stale"] is False
    with pytest.raises(ValueError, match="custom Python callable"):
        b.refresh_views("custom_hq")

    # 7. Concurrent branch appends both auto-refreshing the same declarative view merge cleanly.
    b_feat = repo.create_branch("feat", source="main")
    b.append([{"id": "r5", "score": 0.96, "tag": "math"}])
    b_feat.append([{"id": "r6", "score": 0.95, "tag": "math"}, {"id": "r7", "score": 0.1, "tag": "code"}])
    b.merge("feat")
    assert b.view_rows("hq") == 5
    assert {r["id"] for r in b.view("hq").to_list()} == {"r1", "r3", "r4", "r5", "r6"}

    # 8. Dropping a referenced column marks dependent view stale.
    b.drop_columns(["tag"])
    assert b.view_info("hq_math")["stale"] is True
    assert b.view_info("hq")["stale"] is False
    assert repo.verify("main", deep=True).ok


def test_crud_sidecar_overlay_fallback_append_index_aliasing_and_typed_patches(tmp_path: Path) -> None:
    """Verify multi-column sidecar overlay append, negative-index aliasing, complex/FP8/4-bit/BF16 patches."""
    from litdata.ldv2.types import TYPE_FP8_E4M3FN

    # 1. Per-column sidecar overlay (fallback_layer_id > 0) + append must not corrupt sibling columns.
    repo = DatasetRepo(str(tmp_path / "overlay_fb"), allow_unsafe_local_fs=True)
    repo.optimize(None, [{"id": i, "x": i} for i in range(4)], chunk_size=4)
    b = repo.branch("main")
    b.add_columns(
        {"a": np.array([10, 20, 30, 40], dtype=np.int64), "b": np.array([100, 200, 300, 400], dtype=np.int64)},
        layer="ab",
    )
    # Sparse update on `a` creates per-column overlay layer pointing fallback_layer_id -> layer("ab").
    b.update({0: {"a": 999}})
    # Now upsert appends a new chunk providing `b` ONLY (omitting `a`)!
    b.upsert([{"id": 4, "x": 4, "b": 500}, {"id": 5, "x": 5, "b": 600}], on="id")
    rows = b.snapshot().to_list()
    by_id = {r["id"]: r for r in rows}
    assert by_id[0]["a"] == 999
    assert by_id[0]["b"] == 100
    assert by_id[1]["a"] == 20
    assert by_id[1]["b"] == 200
    assert by_id[4]["a"] is None
    assert by_id[4]["b"] == 500
    assert by_id[5]["a"] is None
    assert by_id[5]["b"] == 600

    # compact(fold_sidecars=False) keeps sidecar layers without stale fallback pointers.
    s_keep = b.compact(fold_sidecars=False)
    rows_keep = {r["id"]: r for r in s_keep.to_list()}
    assert rows_keep[0]["a"] == 999
    assert rows_keep[4]["b"] == 500
    assert repo.verify("main", deep=True).ok

    # 2. Positive & negative index aliasing in branch.update() (last-write-wins & empty patch pop).
    repo_idx = DatasetRepo(str(tmp_path / "idx_alias"), allow_unsafe_local_fs=True)
    repo_idx.optimize(None, [{"id": i, "v": i} for i in range(4)], chunk_size=2)
    b_idx = repo_idx.branch("main")
    b_idx.update({0: {"v": 100}, -4: {"v": 200}})
    assert b_idx.snapshot().take([0], columns=["v"])["v"] == [200]
    b_idx.update({1: {"v": 111}, -3: {}})
    assert b_idx.snapshot().take([1], columns=["v"])["v"] == [1]
    with pytest.raises(TypeError, match="callable"):
        b_idx.update(123, indices=[0])  # type: ignore[arg-type]

    # 3. Complex64/complex128 nullable scalar & list packing + CoW patching + BF16->F32 upcast + 4-bit + FP8.
    repo_t = DatasetRepo(str(tmp_path / "typed_patches"), allow_unsafe_local_fs=True)
    q0 = RawTypedTensor(TYPE_INT4, (4,), bytes([0x12, 0x34]))
    q1 = RawTypedTensor(TYPE_INT4, (4,), bytes([0x56, 0x78]))
    q_patch = RawTypedTensor(TYPE_INT4, (4,), bytes([0x9A, 0xBC]))
    bf16_one = RawTypedTensor(TYPE_BF16, (2,), np.array([0x3F80, 0x4000], dtype=np.uint16).tobytes())
    fp8_vals = RawTypedTensor(TYPE_FP8_E4M3FN, (2,), bytes([0x38, 0x40]))
    repo_t.optimize(
        None,
        [
            {
                "id": 0,
                "z": complex(1.0, 2.0),
                "f32": np.array([1.25, 2.5], dtype=np.float32),
                "q4": q0,
                "fp8": fp8_vals,
                "meta": ("a", 1),
            },
            {
                "id": 1,
                "z": None,
                "f32": np.array([3.75, 4.125], dtype=np.float32),
                "q4": q1,
                "fp8": fp8_vals,
                "meta": ("b", 2),
            },
        ],
        chunk_size=2,
    )
    b_t = repo_t.branch("main")
    b_t.update(
        {0: {"z": complex(5.0, -3.0), "f32": bf16_one, "q4": q_patch}},
        strategy="rewrite",
    )
    snap_t = b_t.snapshot()
    r0 = snap_t.take([0], orient="rows")[0]
    r1 = snap_t.take([1], orient="rows")[0]
    assert r0["z"] == complex(5.0, -3.0)
    assert r1["z"] is None
    # Narrow BF16 patch upcast to float32 without downcasting untouched row 1!
    assert np.asarray(r0["f32"]).dtype == np.float32
    assert np.allclose(r0["f32"], [1.0, 2.0])
    assert np.allclose(r1["f32"], [3.75, 4.125])
    assert np.asarray(r0["q4"], dtype=np.uint8).tobytes() == bytes([0x9A, 0xBC])
    assert np.asarray(r1["q4"], dtype=np.uint8).tobytes() == bytes([0x56, 0x78])
    assert repo_t.verify("main", deep=True).ok
