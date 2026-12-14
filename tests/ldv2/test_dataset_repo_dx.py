# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# Tests for the redesigned DatasetRepo DX, universal ingest, col() expressions,
# unified Snapshot/Branch/Tag/Repo read APIs, StreamingDataset handles, CLI,
# and default FusedJPEGDecoder behavior.
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import litdata as ld
from litdata import DatasetRepo, StreamingDataset, col, create_dataset, open_dataset
from litdata.ldv2 import cli as ldv2_cli
from litdata.ldv2.exceptions import BranchNotFoundError
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.serializers import ImageSerializer, JPEGSerializer


def _make_jpeg_bytes(w: int = 40, h: int = 24, color: tuple[int, int, int] = (200, 60, 30)) -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_default_fused_jpeg_decoder_native_full_res_and_serializers() -> None:
    """FusedJPEGDecoder(output_size=None) is the default for JPEGSerializer & ImageSerializer."""
    raw = _make_jpeg_bytes(48, 32, (180, 90, 40))

    # Direct FusedJPEGDecoder default (output_size=None -> native CHW [3, 32, 48])
    dec = FusedJPEGDecoder()
    t = dec.deserialize(raw)
    assert isinstance(t, torch.Tensor)
    assert t.dtype == torch.uint8
    assert tuple(t.shape) == (3, 32, 48)
    assert int(t[0, 16, 24]) > 150
    assert int(t[2, 16, 24]) < 70

    # JPEGSerializer & ImageSerializer decode through FusedJPEGDecoder by default
    js = JPEGSerializer()
    t_js = js.deserialize(raw)
    assert isinstance(t_js, torch.Tensor)
    assert tuple(t_js.shape) == (3, 32, 48)

    ims = ImageSerializer()
    t_im = ims.deserialize(raw)
    assert isinstance(t_im, torch.Tensor)
    assert tuple(t_im.shape) == (3, 32, 48)


def test_create_open_universal_ingest_and_auto_init_append(tmp_path: Path) -> None:
    """create_dataset / open_dataset / universal ingest (Arrow, Pandas, columnar dict, tuples, PIL, torch)."""
    pa = pytest.importorskip("pyarrow")
    # 1. create_dataset from Arrow Table + compression shorthand + chunk_bytes string
    tbl = pa.table({"id": [0, 1, 2, 3], "score": [0.1, 0.5, 0.8, 0.9], "label": ["a", "b", "c", "d"]})
    ds = create_dataset(str(tmp_path / "arrow"), tbl, chunk_bytes="1MB", compression="zstd")
    assert len(ds) == 4
    assert ds[0] == {"id": 0, "score": 0.1, "label": "a"}
    assert ds[-1]["label"] == "d"

    # open_dataset verifies existing repo & branch
    ds2 = open_dataset(str(tmp_path / "arrow"))
    assert len(ds2) == 4
    with pytest.raises(BranchNotFoundError):
        open_dataset(str(tmp_path / "does_not_exist"))

    # 2. Columnar dict ingest
    ds_col = create_dataset(str(tmp_path / "coldict"), {"x": [1, 2, 3], "y": ["p", "q", "r"]}, compression="lz4")
    assert ds_col["x"] == [1, 2, 3]
    assert ds_col[["x", "y"]] == {"x": [1, 2, 3], "y": ["p", "q", "r"]}

    # 3. Auto-initializing repo.append() on brand-new directory
    ds_app = DatasetRepo(str(tmp_path / "auto_append"))
    ds_app.append([{"k": 0, "v": "first"}, {"k": 1, "v": "second"}])
    ds_app.append([{"k": 2, "v": "third"}])
    assert len(ds_app) == 3
    assert ds_app["v"] == ["first", "second", "third"]

    # 4. 1-arg optimize + fn + num_workers + repo.write overwrite
    ds_fn = DatasetRepo(str(tmp_path / "fn_workers"))
    ds_fn.optimize(range(8), fn=lambda i: {"id": i, "sq": i * i}, num_workers=2, chunk_size=4)
    assert ds_fn["sq"] == [i * i for i in range(8)]
    ds_fn.write([{"id": 99, "sq": 99 * 99}], mode="overwrite")
    assert len(ds_fn) == 1
    assert ds_fn[0] == {"id": 99, "sq": 9801}

    # 5. Tuple records round-tripping as tuples through stream()
    ds_tup = create_dataset(str(tmp_path / "tuples"), [(i, f"s{i}") for i in range(4)], chunk_size=2)
    streamed_tuples = list(ds_tup.stream())
    assert streamed_tuples == [(0, "s0"), (1, "s1"), (2, "s2"), (3, "s3")]


def test_pandas_dataframe_ingest(tmp_path: Path) -> None:
    """Pandas DataFrame round-trips cleanly through create_dataset() and to_pandas()."""
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": [10, 20, 30], "b": [1.5, 2.5, 3.5]})
    ds_pd = create_dataset(str(tmp_path / "pandas"), df)
    assert ds_pd.to_pandas().equals(df)


def test_pil_and_torch_auto_ingest_with_default_fused_jpeg_stream_and_dataloader(tmp_path: Path) -> None:
    """PIL images and torch tensors auto-encode; stream()/dataloader() decode JPEGs via FusedJPEGDecoder by default."""
    recs = [
        {
            "id": i,
            "image": Image.new("RGB", (48, 32), color=(40 * i + 20, 100, 180)),
            "vec": torch.tensor([float(i), float(i + 1)], dtype=torch.float32),
        }
        for i in range(4)
    ]
    ds = create_dataset(str(tmp_path / "media"), recs, chunk_size=2)
    assert "jpeg" in ds.schema["image"].codec
    assert "torch" in ds.schema["vec"].codec

    # Zero-config stream(): JPEG decodes automatically via default FusedJPEGDecoder -> uint8 [3, 32, 48]
    items = list(ds.stream())
    assert len(items) == 4
    assert isinstance(items[0]["image"], torch.Tensor)
    assert items[0]["image"].dtype == torch.uint8
    assert tuple(items[0]["image"].shape) == (3, 32, 48)
    assert isinstance(items[0]["vec"], torch.Tensor)
    assert torch.allclose(items[0]["vec"], torch.tensor([0.0, 1.0]))

    # Resized decode via image_size=(16, 16) + user transform without manual serializer boilerplate!
    resized = list(
        ds.stream(
            image_size=(16, 16),
            image_mode="center",
            transform=lambda row: {**row, "id_plus_1": row["id"] + 1},
        )
    )
    assert tuple(resized[0]["image"].shape) == (3, 16, 16)
    assert [r["id_plus_1"] for r in resized] == [1, 2, 3, 4]

    # One-liner DataLoader!
    loader = ds.dataloader(batch_size=2, image_size=(16, 16), image_mode="center")
    batches = list(loader)
    assert len(batches) == 2
    assert tuple(batches[0]["image"].shape) == (2, 3, 16, 16)


def test_unified_read_query_inspect_surface_across_repo_branch_snapshot_tag(tmp_path: Path) -> None:
    """DatasetRepo, Branch, Snapshot, and Tag all expose identical data-first read/query/inspect APIs."""
    recs = [
        {"id": i, "score": float(i) / 10.0, "text": f"  Item_{i}  ", "opt": None if i % 3 == 0 else i}
        for i in range(12)
    ]
    repo = create_dataset(str(tmp_path), recs, chunk_size=4)
    repo.create_view("high", where=col("score") >= 0.7)
    tag = repo.create_tag("v1", message="release 1")
    br = repo.main
    snap = repo.snapshot()

    for handle in (repo, br, snap, tag):
        assert len(handle) == 12
        assert handle[0]["id"] == 0
        assert handle[-1]["id"] == 11
        assert [r["id"] for r in handle[2:5]] == [2, 3, 4]
        assert [r["id"] for r in handle[[0, 5, 11]]] == [0, 5, 11]
        assert handle["id"] == list(range(12))
        assert handle.take(0)["id"] == 0
        assert handle.take(-1)["id"] == 11
        assert handle.take(slice(1, 3), orient="rows") == [recs[1], recs[2]]
        assert handle.count() == 12
        assert handle.count(view="high") == 5
        assert handle.count(where=col("score").between(0.3, 0.6)) == 4
        assert handle.head(2, where=col("score") >= 0.8, orient="rows") == [recs[8], recs[9]]
        assert [r["id"] for r in handle.to_list(where=col("id").is_in([1, 4, 9]))] == [1, 4, 9]
        assert len(handle.to_list(limit=3)) == 3
        batched = list(handle.iter_batches(columns=["id"], where=col("id") < 7, batch_size=3))
        assert [len(b["id"]) for b in batched] == [3, 3, 1]
        if importlib.util.find_spec("pyarrow") is not None:
            tbl = handle.to_arrow(columns=["id", "score"], where=col("id") >= 10)
            assert tbl.num_rows == 2
        st = handle.stats(columns=["id", "score"])
        assert st["id"]["min"] == 0
        assert st["id"]["max"] == 11
        assert pytest.approx(st["score"]["min"]) == 0.0
        assert pytest.approx(st["score"]["max"]) == 1.1
        assert handle.schema.names == ["id", "score", "text", "opt"]
        assert "id" in handle.schema.to_table()
        assert "Rows:" in handle.info()
        assert handle.view_rows("high") == 5
        assert handle.view_info("high")["rows"] == 5


def test_rich_col_expressions_and_ergonomic_crud_and_checkout(tmp_path: Path) -> None:
    """Rich col() ops, positional delete, indices/expr updates, declarative/array add_columns, drop_view, checkout."""
    # col() safety & repr
    with pytest.raises(TypeError, match="boolean context"):
        bool(col("x") > 0)
    assert "col('x')" in repr(col("x") > 0)

    recs = [{"id": i, "x": float(i - 3), "text": f"  Hello_{i}  ", "opt": None if i == 0 else i} for i in range(8)]
    repo = create_dataset(str(tmp_path), recs, chunk_size=4)

    # Rich col() filtering: .abs(), .clip(), .fill_null(), .between(), .str.*
    assert repo.count(where=col("x").abs() >= 3.0) == 3  # -3, +3, +4
    assert repo.count(where=col("x").clip(0.0, 2.0) == 2.0) == 3  # 2, 3, 4
    assert repo.count(where=col("opt").fill_null(99) == 99) == 1
    assert repo.count(where=col("text").str.strip().str.lower().str.startswith("hello_5")) == 1
    assert repo.count(where=col("text").str.contains("Hello_")) == 8
    assert repo.count(where=col("text").str.strip().str.endswith("_7")) == 1
    assert repo.count(where=col("text").str.strip().str.len() == 7) == 8

    # Checkout new branch, perform ergonomic CRUD without touching main
    repo.checkout("exp", create=True)
    assert repo.active_branch == "exp"

    # Declarative add_columns + precomputed zero-read-I/O add_columns + callable without input_columns=
    repo.add_columns({"x_abs": col("x").abs(), "clean": col("text").str.strip().str.upper()}, layer="derived")
    repo.add_columns({"emb": np.arange(8 * 3, dtype=np.float32).reshape(8, 3)}, layer="embs")
    repo.add_columns(lambda b: {"id_str": [f"row-{v}" for v in b["id"]]}, layer="labels")
    assert repo[0]["x_abs"] == 3.0
    assert repo[0]["clean"] == "HELLO_0"
    np.testing.assert_allclose(repo[1]["emb"], [3.0, 4.0, 5.0])
    assert repo[2]["id_str"] == "row-2"

    # Update with indices= and ColumnExpr RHS!
    repo.update({"x": 100.0}, indices=[0, 1])
    assert repo["x"][:2] == [100.0, 100.0]
    repo.update({"x": col("x") * 2.0}, where=col("id") == 2)
    assert repo[2]["x"] == -2.0

    # Positional delete(col(...))
    repo.delete(col("id") == 7)
    assert len(repo) == 7
    assert repo.deleted_rows == 1
    assert repo.physical_rows == 8

    # create_view + drop_view (standalone & transactional)
    repo.create_view("v_tmp", where=col("id") < 4)
    assert "v_tmp" in repo.views
    repo.drop_view("v_tmp")
    assert "v_tmp" not in repo.views
    repo.drop_view("v_tmp", missing_ok=True)

    repo.create_view("v_tx", where=col("id") < 3)
    with repo.transaction(message="tx drop view + delete") as tx:
        tx.drop_view("v_tx")
        tx.delete(col("id") == 6)
    assert "v_tx" not in repo.views
    assert len(repo) == 6

    # compact with human-readable chunk_bytes="1MB"
    repo.compact(chunk_bytes="1MB", fold_sidecars=True)
    assert repo.deleted_rows == 0
    assert len(repo) == 6

    # Unified RefLike across ref / diff / log / verify / rollback / merge
    assert len(repo.main) == 8
    diff_rep = repo.diff(repo.main, repo.branch("exp"))
    assert "x_abs" in diff_rep.columns_added
    assert len(repo.log(repo.branch("exp"))) >= 2
    assert repo.verify(repo.snapshot()).ok

    # StreamingDataset accepts DatasetRepo, Branch, Snapshot, and Tag directly!
    for handle in (repo, repo.main, repo.snapshot(), repo.create_tag("exp_t")):
        sds = StreamingDataset(handle)
        assert len(sds) == len(handle)
        first_item = next(iter(sds))
        assert "id" in first_item


def test_cli_schema_views_info_and_inspect_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI supports schema, views, info --table, inspect --columns --table."""
    repo = create_dataset(str(tmp_path), [{"id": i, "score": float(i), "tag": f"t{i}"} for i in range(6)], chunk_size=3)
    repo.create_view("top", where=col("score") >= 3.0)

    assert ldv2_cli.main(["schema", str(tmp_path)]) == 0
    sch_json = json.loads(capsys.readouterr().out)
    assert list(sch_json.keys()) == ["id", "score", "tag"]

    assert ldv2_cli.main(["schema", str(tmp_path), "--table"]) == 0
    assert "score" in capsys.readouterr().out

    assert ldv2_cli.main(["views", str(tmp_path)]) == 0
    views_json = json.loads(capsys.readouterr().out)
    assert views_json[0]["name"] == "top"
    assert views_json[0]["rows"] == 3

    assert ldv2_cli.main(["info", str(tmp_path), "--table"]) == 0
    assert "Snapshot:" in capsys.readouterr().out

    assert ldv2_cli.main(["inspect", str(tmp_path), "--columns", "id,tag", "--limit", "3", "--table"]) == 0
    out_tbl = capsys.readouterr().out
    assert "id" in out_tbl
    assert "tag" in out_tbl
    assert "score" not in out_tbl

    # Verify top-level lazy exports
    assert ld.create_dataset is create_dataset
    assert ld.open_dataset is open_dataset
    assert ld.open_or_create_dataset is ld.ldv2.open_or_create_dataset
    assert hasattr(ld, "Schema")
    assert hasattr(ld, "ColumnSchema")


def test_idempotent_repo_branch_tag_and_empty_init(tmp_path: Path) -> None:
    """Empty repo init, open_or_create_dataset, create_branch(exist_ok=True), and create_tag(exist_ok/force)."""
    from litdata import open_or_create_dataset
    from litdata.ldv2.exceptions import BranchExistsError, TagExistsError

    # 1. create_dataset(path) without data initializes an immediately openable empty repository
    empty_dir = tmp_path / "empty_init"
    r_empty = create_dataset(str(empty_dir))
    assert r_empty.snapshot().total_rows == 0
    assert r_empty.verify("main", deep=True).ok

    r_reopened = open_dataset(str(empty_dir))
    assert r_reopened.snapshot().total_rows == 0

    # Calling create_dataset again with default mode='create' still guards against clobber
    with pytest.raises(BranchExistsError):
        create_dataset(str(empty_dir))

    # First transaction upsert works directly on an empty repository with no special-case branch
    with r_reopened.branch("main").transaction(message="step 0 upsert") as tx:
        tx.upsert(
            [
                {"id": 1, "reward": 0.5},
                {"id": 2, "reward": 0.8},
                {"id": 1, "reward": 0.9},  # duplicate key: last-write-wins
            ],
            on="id",
        )
    s0 = r_reopened.snapshot()
    assert s0.total_rows == 2
    by_id0 = {row["id"]: row["reward"] for row in [s0[i] for i in range(s0.total_rows)]}
    assert by_id0 == {1: pytest.approx(0.9), 2: pytest.approx(0.8)}
    assert r_reopened.verify("main", deep=True).ok

    # 2. open_or_create_dataset creates on first call and opens untouched on restart
    resume_dir = tmp_path / "resumable_rl"
    r1 = open_or_create_dataset(str(resume_dir))
    assert r1.snapshot().total_rows == 0
    r1.branch("main").upsert([{"id": 10, "score": 1.0}], on="id")
    assert r1.snapshot().total_rows == 1

    # Re-opening with open_or_create_dataset does NOT overwrite or re-ingest seed data
    r2 = open_or_create_dataset(str(resume_dir), [{"id": 999, "score": -1.0}])
    assert r2.snapshot().total_rows == 1
    assert r2.snapshot()[0]["id"] == 10

    # 3. create_branch(..., exist_ok=True) preserves existing branch HEAD while default still raises
    b_roll = r2.create_branch("rollouts", exist_ok=True)
    b_roll.append([{"id": 11, "score": 2.0}])
    roll_head = b_roll.snapshot().id
    with pytest.raises(BranchExistsError):
        r2.create_branch("rollouts")
    b_roll_again = r2.create_branch("rollouts", source="main", exist_ok=True)
    assert b_roll_again.snapshot().id == roll_head
    assert b_roll_again.snapshot().total_rows == 2

    # 4. create_tag(..., exist_ok=True) is idempotent; force=True atomically moves tag to new ref
    s_main = r2.branch("main").snapshot()
    s_roll = b_roll.snapshot()
    t1 = r2.create_tag("latest_policy", ref=s_main)
    assert t1.snapshot_id == s_main.id
    with pytest.raises(TagExistsError):
        r2.create_tag("latest_policy", ref=s_roll)
    t_existing = r2.create_tag("latest_policy", ref=s_roll, exist_ok=True)
    assert t_existing.snapshot_id == s_main.id  # untouched when force=False

    t_moved = r2.create_tag("latest_policy", ref=s_roll, force=True, message="advance to rollouts")
    assert t_moved.snapshot_id == s_roll.id
    assert r2.tag("latest_policy").snapshot_id == s_roll.id
    assert r2.verify("main", deep=True).ok
    assert r2.verify("rollouts", deep=True).ok


def test_create_view_exist_ok_and_empty_repo_auto_refresh(tmp_path: Path) -> None:
    """create_view supports exist_ok=True (zero extra commits) and empty 0-row repos with auto-refresh."""
    from litdata import open_or_create_dataset
    from litdata.ldv2.exceptions import ViewExistsError

    # 1. Immediately register a declarative view on an empty 0-row repo without KeyError
    repo_dir = tmp_path / "empty_view_rl"
    repo = open_or_create_dataset(str(repo_dir))
    branch = repo.create_branch("rollouts", exist_ok=True)
    snap_v1 = branch.create_view("high_quality", where=col("reward") >= 0.8, exist_ok=True)
    assert "high_quality" in branch.views
    assert len(branch.view("high_quality")) == 0
    assert list(branch.view("high_quality").iter_rows()) == []

    # 2. exist_ok=True on resume is a true no-op (zero extra MVCC commits); default still raises
    commits_before = len(repo.log("rollouts"))
    snap_v1_again = branch.create_view("high_quality", where=col("reward") >= 0.8, exist_ok=True)
    assert snap_v1_again.id == snap_v1.id
    assert snap_v1_again == snap_v1
    assert hash(snap_v1_again) == hash(snap_v1)
    assert len(repo.log("rollouts")) == commits_before

    # Repo-level wrapper also forwards exist_ok=True cleanly
    snap_repo_v1 = repo.create_view("high_quality", where=col("reward") >= 0.8, exist_ok=True)
    assert "high_quality" in repo.snapshot().views
    commits_main = len(repo.log("main"))
    assert repo.create_view("high_quality", where=col("reward") >= 0.8, exist_ok=True).id == snap_repo_v1.id
    assert len(repo.log("main")) == commits_main

    with pytest.raises(ViewExistsError):
        branch.create_view("high_quality", where=col("reward") >= 0.8)

    # 3. First transaction upsert on empty repo auto-materializes the pre-registered view
    with branch.transaction(message="step 1 rollouts") as tx:
        tx.upsert(
            [
                {"trajectory_id": "t0", "reward": 0.2},
                {"trajectory_id": "t1", "reward": 0.9},
                {"trajectory_id": "t2", "reward": 0.85},
            ],
            on="trajectory_id",
            allow_new_columns=True,
        )
    hq_view = branch.view("high_quality")
    assert len(hq_view) == 2
    assert sorted(r["trajectory_id"] for r in hq_view.iter_rows()) == ["t1", "t2"]

    # 4. Schema widening + update also keeps the pre-registered view accurate
    with branch.transaction(message="step 2 widen + promote") as tx:
        tx.upsert(
            [
                {"trajectory_id": "t0", "reward": 0.95, "kl_token": 0.03},
                {"trajectory_id": "t3", "reward": 0.1, "kl_token": 0.01},
            ],
            on="trajectory_id",
            allow_new_columns=True,
        )
    hq_view_2 = branch.view("high_quality")
    assert len(hq_view_2) == 3
    assert sorted(r["trajectory_id"] for r in hq_view_2.iter_rows()) == ["t0", "t1", "t2"]

    # BranchView and SnapshotView support __iter__ and __getitem__ (int, neg int, slice, list[int], col, list[str])
    for v_handle in (hq_view_2, branch.snapshot().view("high_quality")):
        rows_iter = list(v_handle)
        assert len(rows_iter) == 3
        assert v_handle[0] == rows_iter[0]
        assert v_handle[-1] == rows_iter[-1]
        assert v_handle[0:2] == rows_iter[0:2]
        assert v_handle[[2, 0]] == [rows_iter[2], rows_iter[0]]
        assert v_handle["trajectory_id"] == [r["trajectory_id"] for r in rows_iter]
        assert v_handle[["trajectory_id", "reward"]] == {
            "trajectory_id": [r["trajectory_id"] for r in rows_iter],
            "reward": [r["reward"] for r in rows_iter],
        }
        proj_view = v_handle.select(["trajectory_id"])
        assert list(proj_view[0].keys()) == ["trajectory_id"]
        with pytest.raises(KeyError, match="reward"):
            _ = proj_view["reward"]

    # Snapshot value equality and hashing work across distinct Snapshot instances and commits
    snap_a = branch.snapshot()
    snap_b = branch.snapshot()
    assert snap_a is not snap_b
    assert snap_a == snap_b
    assert hash(snap_a) == hash(snap_b)
    assert snap_a != snap_v1
    assert snap_a != "not-a-snapshot"
    assert len({snap_a, snap_b, snap_v1}) == 2

    # DatasetRepo.snapshot() accepts branch names, tag names, ref expressions, and snapshot IDs
    from litdata.ldv2.exceptions import SnapshotNotFoundError

    repo.create_tag("v_rollouts", ref=snap_a, exist_ok=True, force=True)
    assert repo.snapshot("rollouts") == snap_a
    assert repo.snapshot("v_rollouts") == snap_a
    assert repo.snapshot("rollouts~1") == repo.ref("rollouts~1")
    assert repo.snapshot(snap_a.id) == snap_a
    with pytest.raises(SnapshotNotFoundError):
        repo.snapshot("no_such_ref_name")

    # 5. Non-empty repo STILL rejects unknown columns on create_view so typos fail fast
    with pytest.raises(KeyError, match="nonexistent_col"):
        branch.create_view("bad_view", where=col("nonexistent_col") > 0)

    # 6. Pre-registered view whose column arrives on a LATER schema-widening step recovers from stale
    delayed_dir = tmp_path / "delayed_col_view"
    r_del = open_or_create_dataset(str(delayed_dir))
    b_del = r_del.branch("main")
    b_del.create_view("hq_delayed", where=col("reward") >= 0.5, exist_ok=True)
    with b_del.transaction() as tx:
        tx.upsert([{"id": "a", "prompt": "p1"}, {"id": "b", "prompt": "p2"}], on="id", allow_new_columns=True)
    assert b_del.snapshot().total_rows == 2
    with b_del.transaction() as tx:
        tx.upsert(
            [{"id": "a", "prompt": "p1", "reward": 0.9}, {"id": "b", "prompt": "p2", "reward": 0.1}],
            on="id",
            allow_new_columns=True,
        )
    assert [r["id"] for r in b_del.view("hq_delayed").iter_rows()] == ["a"]
    assert repo.verify("rollouts", deep=True).ok
    assert r_del.verify("main", deep=True).ok


def test_multipage_view_stale_fallback_does_not_orphan_ca_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When page >= 1 fails view evaluation in non-strict mode, deferred page 0 keys must not break commit."""
    from litdata.ldv2 import branch as branch_mod

    repo = create_dataset(str(tmp_path / "stale_ca"), [{"id": 0, "val": 10}], chunk_size=1)
    b = repo.branch("main")
    b.append([{"id": 1, "val": 20}], chunk_size=1)
    assert len(b.snapshot()._root["base_pages"]["page_hashes"]) == 2
    b.create_view("v_pos", where=col("val") > 0)

    orig_eval = branch_mod._evaluate_view_page
    seen_pages: list[int] = []

    def _fail_on_page_1(*args: object, **kwargs: object) -> tuple[list[int], int, float]:
        p_idx = int(args[2] if len(args) > 2 else kwargs["p_idx"])  # type: ignore[arg-type]
        seen_pages.append(p_idx)
        if p_idx == 1:
            raise ValueError("simulated page-1 evaluation failure")
        return orig_eval(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(branch_mod, "_evaluate_view_page", _fail_on_page_1)

    # Updating rows across both pages triggers multi-page view refresh; page 0 succeeds (deferred),
    # page 1 raises ValueError -> view must cleanly flip stale=True without FileNotFoundError in commit.
    b.update({"val": col("val") + 1}, where=col("val") > 0)
    assert seen_pages == [0, 1]
    assert b.snapshot().view_info("v_pos")["stale"] is True
    assert repo.verify("main", deep=True).ok
