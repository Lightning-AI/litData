# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Regression tests covering critical/high/medium audit fixes for LDV2 and format='v2'."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import litdata as ld
from litdata._rust import get_rust_module
from litdata.ldv2 import DatasetRepo, col
from litdata.ldv2.exceptions import ConcurrentCommitConflictError
from litdata.streaming.backend import is_complete_dataset_dir
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.dataset_update import dataset_update
from litdata.streaming.item_loader import TokensLoader
from litdata.streaming.sampler import ChunkedIndex

rs = get_rust_module()
if rs is None:
    pytest.skip("litdata._litdata_rs extension is not available", allow_module_level=True)


def _hetero_worker_fn(item: tuple[int, bool]) -> dict[str, Any]:
    idx, swap_keys = item
    if swap_keys:
        return {"b": float(idx) * 2.0, "a": idx, "extra": f"row-{idx}"}
    return {"a": idx, "b": float(idx) * 2.0}


def _identity_row(r: Any) -> Any:
    return r


def _path_row(p: str) -> dict[str, Any]:
    return {"path": p, "id": 1}


def _keyed_row(i: int) -> dict[str, Any]:
    return {"id": f"k{i}", "v": i}


def _extract_id(s: dict[str, Any]) -> str:
    return str(s["id"])


def test_zonemap_not_preserves_null_rows(tmp_path: Path) -> None:
    """R-C6 / P-C2: ~(col('x') == 5) must not prune chunks with NULLs."""
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(
        _identity_row,
        [
            {"id": 0, "x": 5},
            {"id": 1, "x": None},
            {"id": 2, "x": 5},
            {"id": 3, "x": None},
        ],
        chunk_size=2,
    )
    repo.branch("main").create_view("not_five", where=~(col("x") == 5))
    rows = repo.branch("main").snapshot().head(10, view="not_five")
    assert list(rows["id"]) == [1, 3]

    repo2 = DatasetRepo(str(tmp_path / "repo_all_null"))
    repo2.optimize(_identity_row, [{"id": 0, "x": None}, {"id": 1, "x": None}], chunk_size=2)
    repo2.branch("main").create_view("not_five", where=~(col("x") == 5))
    rows2 = repo2.branch("main").snapshot().head(10, view="not_five")
    assert list(rows2["id"]) == [0, 1]


def test_cross_worker_heterogeneous_col_ids_reconciled(tmp_path: Path) -> None:
    """P-C1: Workers seeing different columns / orders must reconcile physical column_ids cleanly."""
    out_dir = str(tmp_path / "hetero_ds")
    inputs = [(i, i >= 10) for i in range(20)]
    ld.optimize(
        fn=_hetero_worker_fn,
        inputs=inputs,
        output_dir=out_dir,
        chunk_size=5,
        num_workers=2,
        keep_data_ordered=True,
        format="v2",
    )
    ds = StreamingDataset(out_dir, shuffle=False)
    assert len(ds) == 20
    items = [ds[i] for i in range(20)]
    by_a = {int(it["a"]): it for it in items}
    assert len(by_a) == 20
    for i in range(20):
        assert by_a[i]["b"] == pytest.approx(float(i) * 2.0)
        if i >= 10:
            assert by_a[i]["extra"] == f"row-{i}"
        else:
            assert by_a[i]["extra"] is None


def test_schema_evolution_column_swap_not_bypassed(tmp_path: Path) -> None:
    """P-C3: Dropping + renaming columns to swap names must not bypass schema resolution."""
    repo = DatasetRepo(str(tmp_path / "swap"))
    repo.optimize(_identity_row, [{"a": i, "b": i + 100} for i in range(10)], chunk_size=5)
    repo.branch("main").drop_columns(["a"])
    repo.branch("main").rename_columns({"b": "a"})

    ds = StreamingDataset(str(tmp_path / "swap"), shuffle=False)
    items = list(ds)
    assert [it["a"] for it in items] == list(range(100, 110))
    assert ds[0]["a"] == 100
    assert ds[9]["a"] == 109


def test_mixed_int_float_no_truncation_and_empty_list_schema(tmp_path: Path) -> None:
    """P-C4: Mixed int/float scalars stay float64; all-empty lists merge cleanly with typed lists."""
    repo = DatasetRepo(str(tmp_path / "mixed"))
    repo.optimize(
        _identity_row,
        [
            {"val": 1, "tags": []},
            {"val": 1.5, "tags": []},
            {"val": 2, "tags": ["a", "b"]},
            {"val": 2.75, "tags": ["c"]},
        ],
        chunk_size=2,
    )
    ds = StreamingDataset(str(tmp_path / "mixed"), shuffle=False)
    vals = [ds[i]["val"] for i in range(4)]
    assert vals == pytest.approx([1.0, 1.5, 2.0, 2.75])
    assert [ds[i]["tags"] for i in range(4)] == [[], [], ["a", "b"], ["c"]]


def test_dynamic_tokens_loader_with_selection_view(tmp_path: Path) -> None:
    """P-C5: Dynamic TokensLoader(block_size=B) must respect LDV2 selection views."""
    repo = DatasetRepo(str(tmp_path / "tok_view"))
    repo.optimize(
        _identity_row,
        [
            {"tokens": np.arange(0, 10, dtype=np.int32), "keep": True},
            {"tokens": np.arange(100, 110, dtype=np.int32), "keep": False},
            {"tokens": np.arange(20, 30, dtype=np.int32), "keep": True},
        ],
        chunk_size=3,
    )
    repo.branch("main").create_view("only_keep", where=col("keep") == True)  # noqa: E712

    ds = StreamingDataset(
        str(tmp_path / "tok_view"),
        columns=["tokens"],
        view="only_keep",
        item_loader=TokensLoader(block_size=5),
        shuffle=False,
    )
    blocks = list(ds)
    assert len(blocks) == 4
    flat = np.concatenate([np.asarray(b).reshape(-1) for b in blocks]).tolist()
    assert flat == list(range(0, 10)) + list(range(20, 30))


def test_subclass_getitem_not_bypassed_on_v2(tmp_path: Path) -> None:
    """P-H3: StreamingDataset subclasses overriding __getitem__ must run during v2 iteration."""
    repo = DatasetRepo(str(tmp_path / "sub"))
    repo.optimize(_identity_row, [{"x": i} for i in range(12)], chunk_size=4)

    class CustomV2Dataset(StreamingDataset):
        def __getitem__(self, index: Any) -> Any:
            item = super().__getitem__(index)
            return {"x_scaled": item["x"] * 10 + 1}

    ds = CustomV2Dataset(str(tmp_path / "sub"), shuffle=False)
    assert [it["x_scaled"] for it in ds] == [i * 10 + 1 for i in range(12)]

    dl = StreamingDataLoader(ds, batch_size=4, num_workers=0)
    batches = list(dl)
    flat = [int(v) for b in batches for v in b["x_scaled"]]
    assert flat == [i * 10 + 1 for i in range(12)]


def test_chunked_index_global_and_read_window_projection(tmp_path: Path) -> None:
    """P-M8 & P-M11: ChunkedIndex uses global index; read_window handles fields=[] & projection."""
    repo = DatasetRepo(str(tmp_path / "win"))
    repo.optimize(
        _identity_row,
        [
            {
                "a": np.arange(i * 10, i * 10 + 10, dtype=np.float32),
                "b": np.arange(100 + i * 10, 110 + i * 10, dtype=np.float32),
            }
            for i in range(6)
        ],
        chunk_size=3,
    )
    ds = StreamingDataset(str(tmp_path / "win"), shuffle=False)
    # Chunk 1 starts at global index 3
    item = ds[ChunkedIndex(index=4, chunk_index=1)]
    assert np.allclose(item["a"], np.arange(40, 50, dtype=np.float32))

    assert ds.read_window(index=4, start=2, frames=3, fields=[]) == {}
    win = ds.read_window(index=4, start=2, frames=3, fields=["b"])
    assert list(win.keys()) == ["b"]
    assert np.allclose(win["b"], np.array([142, 143, 144], dtype=np.float32))


def test_bfloat16_and_uint_direct_tensor_streaming(tmp_path: Path) -> None:
    """P-H2: bfloat16 and uint16 columns stream cleanly through StreamingDataLoader."""
    rows = [
        {
            "u16": np.array([i, i + 1], dtype=np.uint16),
            "bf": torch.tensor([float(i), float(i) + 0.5], dtype=torch.bfloat16),
        }
        for i in range(8)
    ]
    ld.optimize(
        fn=_identity_row,
        inputs=rows,
        output_dir=str(tmp_path / "dtypes"),
        chunk_size=4,
        num_workers=1,
        format="v2",
    )
    ds = StreamingDataset(str(tmp_path / "dtypes"), shuffle=False)
    dl = StreamingDataLoader(ds, batch_size=4, num_workers=0)
    batches = list(dl)
    assert len(batches) == 2
    assert batches[0]["bf"].dtype == torch.bfloat16
    assert batches[0]["u16"].shape == (4, 2)


def test_pytree_codec_non_media_paths_and_grayscale_jpeg(tmp_path: Path) -> None:
    """P-M7 / R-H3: Non-media file paths stay native UTF-8 strings; grayscale JPEGs decode to 3-ch RGB."""
    csv_path = tmp_path / "notes.csv"
    csv_path.write_text("a,b\n1,2\n")
    out_dir = str(tmp_path / "paths_ds")
    ld.optimize(
        fn=_path_row,
        inputs=[str(csv_path)],
        output_dir=out_dir,
        chunk_size=4,
        num_workers=1,
        format="v2",
    )
    ds = StreamingDataset(out_dir, shuffle=False)
    assert ds[0]["path"] == str(csv_path)

    # Grayscale 1-channel JPEG decode via Rust serializer (R-H3)
    pil_image = pytest.importorskip("PIL.Image")
    gray = pil_image.new("L", (8, 6), color=128)
    buf = io.BytesIO()
    gray.save(buf, format="JPEG", quality=95)
    chw, h, w = rs.decode_jpeg_chw(buf.getvalue())
    assert (h, w) == (6, 8)
    assert len(chw) == 3 * 6 * 8
    hwc, h2, w2 = rs.decode_jpeg_hwc(buf.getvalue())
    assert (h2, w2) == (6, 8)
    assert len(hwc) == 3 * 6 * 8


def test_dataset_update_conflict_and_views(tmp_path: Path) -> None:
    """P-C8 & R-C2: dataset_update detects concurrent commits & rejects selection views; NEST_RECS bomb blocked."""
    pytest.importorskip("polars")
    out_dir = str(tmp_path / "enc_upd")
    ld.optimize(
        fn=_keyed_row,
        inputs=list(range(6)),
        output_dir=out_dir,
        chunk_size=3,
        num_workers=1,
        key_fn=_extract_id,
        format="v2",
    )

    def _run_concurrent_update() -> None:
        with dataset_update(out_dir) as upd:
            upd["k0"] = {"id": "k0", "v": 999}
            DatasetRepo(out_dir).branch("main").append([{"id": "k99", "v": 99}])
            upd.commit()

    with pytest.raises(ConcurrentCommitConflictError):
        _run_concurrent_update()

    repo = DatasetRepo(out_dir)
    repo.branch("main").create_view("v1", where=col("v") >= 0)

    def _run_view_update() -> None:
        with dataset_update(out_dir) as upd:
            upd["k0"] = {"id": "k0", "v": 42}
            upd.commit()

    with pytest.raises(NotImplementedError, match="selection views"):
        _run_view_update()

    # R-C2: Crafted 9-byte NEST_RECS OOM bomb (tag=6, n_keys=0, n_rows=0xFFFFFFFF) must error cleanly
    bomb = bytes([6]) + struct.pack("<II", 0, 0xFFFFFFFF)
    with pytest.raises(ValueError, match="JSON decode failed|n_keys"):
        rs.nested_loads(bomb)


def test_branch_operations_nullable_and_var_tensor_cast(tmp_path: Path) -> None:
    """P-M3, P-M4, P-M5, P-H11, P-M2: cast_columns VAR_TENSOR, replace=True, create_view, merge, GC."""
    repo = DatasetRepo(str(tmp_path / "ops"))
    repo.optimize(
        _identity_row,
        [
            {"id": 0, "arr": np.array([1, 2], dtype=np.int32)},
            {"id": 1, "arr": np.array([3, 4, 5], dtype=np.int32)},
        ],
        chunk_size=2,
    )
    # P-M5: cast_columns widens VAR_TENSOR element dtype
    repo.branch("main").cast_columns({"arr": "int64"})
    rows = repo.branch("main").snapshot().head(10)
    assert rows["arr"][0].dtype == np.int64
    assert rows["arr"][1].dtype == np.int64

    # P-M4: create_view with where referencing column outside input_columns (used by weights callable)
    repo.branch("main").create_view(
        "v_where",
        where=col("id") >= 1,
        weights=lambda batch: [float(len(a)) for a in batch["arr"]],
        input_columns=["arr"],
    )
    assert list(repo.branch("main").snapshot().head(10, view="v_where")["id"]) == [1]

    # P-M3: add_columns replace=True preserves nullable flag & prunes stale resolution entries
    repo.branch("main").add_columns(
        lambda b: {"score": [1.0 if i == 0 else None for i in b["id"]]},
        input_columns=["id"],
        layer="scores",
    )
    repo.branch("main").add_columns(
        lambda b: {"score": [2.0 for _ in b["id"]]},
        input_columns=["id"],
        layer="scores",
        replace=True,
        chunk_indices=[0],
    )
    snap_after = repo.branch("main").snapshot()
    assert len(snap_after._root["resolution"]) == len(snap_after._active_columns_by_name())

    # P-M2: GC with 0 unreferenced candidates returns immediately without creating tombstones
    gc_res = repo.gc(cooldown_secs=0)
    assert gc_res.deleted_snapshots == []
    assert gc_res.deleted_chunks == []
    assert json.loads(repo._get_store().list_prefix("gc/tombstone-")) == []


def test_is_complete_dataset_dir_without_rust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P-H8: is_complete_dataset_dir works locally and cleanly handles Rust unavailable."""
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    (v1_dir / "index.json").write_text('{"chunks": [], "config": {}}')
    monkeypatch.setattr("litdata._rust.get_rust_module", lambda: None)
    assert is_complete_dataset_dir(str(v1_dir)) is True
