# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Regression tests for Phase 2A LDV2 Python correctness, security, and backend parity."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from litdata.ldv2 import DatasetRepo, VerificationError, col
from litdata.ldv2.types import COL_SCHEMA_FLAG_NULLABLE, TYPE_VAR_TENSOR
from litdata.processing.functions import optimize
from litdata.streaming.dataset import StreamingDataset


def test_list_float_int64_bool_sparse_keys_and_null_safe_expr(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    records = [
        {
            "id": 0,
            "floats": [1.5, 2.25],
            "big_ints": [1 << 40, -(1 << 41)],
            "flags": [True, False],
            "score": None,
            "scalar_arr": np.array(3.5, dtype=np.float32),
        },
        {
            "id": 1,
            "floats": [3.0],
            "big_ints": [42],
            "flags": [False, True, True],
            "score": 10.0,
            "scalar_arr": np.array(7.5, dtype=np.float32),
            "extra_only_row1": "hello",
        },
        {
            "id": 2,
            "floats": [],
            "big_ints": [0],
            "flags": [],
            "score": 2.0,
            "scalar_arr": np.array(-1.0, dtype=np.float32),
        },
    ]
    snap = repo.optimize(None, records, chunk_size=10)
    out = snap.take([0, 1, 2])
    assert out["floats"] == [[1.5, 2.25], [3.0], []]
    assert out["big_ints"] == [[1 << 40, -(1 << 41)], [42], [0]]
    assert out["flags"] == [[True, False], [False, True, True], []]
    assert out["extra_only_row1"] == [None, "hello", None]
    assert pytest.approx(out["scalar_arr"]) == [3.5, 7.5, -1.0]

    # BinaryExpr null-safety: row 0 has score=None -> evaluates to False without raising TypeError
    v_snap = repo.branch("main").create_view("high_score", where=col("score") > 5.0)
    assert v_snap.take([0], view="high_score")["id"] == [1]


def test_all_null_first_chunk_var_tensor_promotion_and_append_nullability(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    # Chunk 0 has all-null `opt` and shape (2, 2) tensor; Chunk 1 has int `opt` and shape (3, 2) tensor
    records = [
        {"id": 0, "opt": None, "t": np.ones((2, 2), dtype=np.float32)},
        {"id": 1, "opt": None, "t": np.ones((2, 2), dtype=np.float32) * 2},
        {"id": 2, "opt": 100, "t": np.ones((3, 2), dtype=np.float32) * 3},
        {"id": 3, "opt": 200, "t": np.ones((3, 2), dtype=np.float32) * 4},
    ]
    snap = repo.optimize(None, records, chunk_size=2)
    t_col = next(c for c in snap._root["schema"]["columns"] if c["name"] == "t")
    assert int(t_col["logical_type_id"]) == TYPE_VAR_TENSOR
    out = snap.take([0, 1, 2, 3])
    assert out["opt"] == [None, None, 100, 200]
    assert out["t"][0].shape == (2, 2)
    assert out["t"][2].shape == (3, 2)

    # Append nulls onto a previously non-nullable column (`id` stays non-null; add a non-null col repo)
    repo2 = DatasetRepo(str(tmp_path / "repo2"))
    s0 = repo2.optimize(None, [{"id": i, "tag": f"t{i}"} for i in range(4)], chunk_size=4)
    tag_col0 = next(c for c in s0._root["schema"]["columns"] if c["name"] == "tag")
    assert (int(tag_col0["flags"]) & COL_SCHEMA_FLAG_NULLABLE) == 0

    s1 = repo2.branch("main").append([{"id": 4, "tag": None}, {"id": 5, "tag": "t5"}], chunk_size=4)
    tag_col1 = next(c for c in s1._root["schema"]["columns"] if c["name"] == "tag")
    assert (int(tag_col1["flags"]) & COL_SCHEMA_FLAG_NULLABLE) != 0
    assert s1.take([3, 4, 5])["tag"] == ["t3", None, "t5"]


def test_parent_view_intersection_and_replace_column_uuid_stability(tmp_path: Path) -> None:
    repo = DatasetRepo(str(tmp_path / "repo"))
    repo.optimize(None, [{"id": i, "grp": i % 3, "val": i * 2} for i in range(30)], chunk_size=10)
    main = repo.branch("main")
    main.create_view("mod3_zero", where=col("grp") == 0)
    snap = main.create_view("mod3_and_big", where=col("val") >= 30, parent_view="mod3_zero")

    rows = snap.take(list(range(len(repo.branch("main").stream(view="mod3_and_big")))), view="mod3_and_big")
    expected = [i for i in range(30) if i % 3 == 0 and i * 2 >= 30]
    assert rows["id"] == expected

    with pytest.raises(KeyError):
        main.create_view("bad_parent", where=col("val") > 0, parent_view="does_not_exist")

    # Sidecar add_columns(replace=True) preserves column_uuid stability
    s_add = main.add_columns(
        lambda b: {"score": np.asarray(b["val"], dtype=np.float32) + 1.0},
        input_columns=["val"],
        layer="scores",
    )
    orig_uuid = next(c["column_uuid"] for c in s_add._root["schema"]["columns"] if c["name"] == "score")
    s_rep = main.add_columns(
        lambda b: {"score": np.asarray(b["val"], dtype=np.float32) + 2.0},
        input_columns=["val"],
        layer="scores",
        replace=True,
    )
    score_cols = [c for c in s_rep._root["schema"]["columns"] if c["name"] == "score"]
    assert len(score_cols) == 1
    assert score_cols[0]["column_uuid"] == orig_uuid


def test_blake3_page_tamper_and_require_encryption_enforcement(tmp_path: Path) -> None:
    repo_dir = tmp_path / "tamper_repo"
    repo = DatasetRepo(str(repo_dir))
    snap = repo.optimize(None, [{"id": i} for i in range(8)], chunk_size=4)

    # Flip 1 byte in a base LDPG page -> BLAKE3-256 check must raise VerificationError
    page_files = list((repo_dir / "pages").glob("*.ldm"))
    assert len(page_files) == 1
    raw = bytearray(page_files[0].read_bytes())
    raw[-1] ^= 0x01
    page_files[0].write_bytes(bytes(raw))

    repo_fresh = DatasetRepo(str(repo_dir))
    with pytest.raises(VerificationError, match="BLAKE3-256"):
        repo_fresh.snapshot(snap.id).take([0])

    # Unencrypted chunk read with require_encryption=True must fail
    plain_dir = tmp_path / "plain_repo"
    plain_repo = DatasetRepo(str(plain_dir))
    plain_repo.optimize(None, [{"id": i} for i in range(4)], chunk_size=4)

    strict_repo = DatasetRepo(str(plain_dir), dek_map={1: b"k" * 32}, require_encryption=True)
    with pytest.raises(ValueError, match="Crypto"):
        strict_repo.branch("main").snapshot().take([0])


def _emit_row(i: int) -> dict[str, int]:
    return {"id": i, "val": i * 10}


def test_v2_backend_encryption_max_cache_state_validation_and_epoch_sync(tmp_path: Path) -> None:
    out_dir = tmp_path / "enc_opt"
    enc = SimpleNamespace(password="super-secret-passphrase", level="chunk")
    optimize(
        fn=_emit_row,
        inputs=list(range(20)),
        output_dir=str(out_dir),
        num_workers=2,
        chunk_size=5,
        format="v2",
        encryption=enc,  # type: ignore[arg-type]
    )

    # Round-trip decrypt via StreamingDataset(encryption=...) + max_cache_size
    ds = StreamingDataset(
        str(out_dir),
        shuffle=False,
        seed=42,
        drop_last=True,
        encryption=SimpleNamespace(password="super-secret-passphrase", level="chunk"),  # type: ignore[arg-type]
        max_cache_size="64MB",
    )
    assert ds._backend._delegate._repo._cache_max_bytes == 64 * 1000 * 1000
    rows = list(ds)
    assert len(rows) == 20
    assert sorted(r["id"] for r in rows) == list(range(20))
    # Epoch incremented & synced onto delegate after StopIteration
    assert ds.current_epoch == 1
    assert ds._backend._delegate._epoch == 1

    # Missing encryption must fail to read encrypted repo
    with pytest.raises(ValueError, match="Crypto"):
        list(StreamingDataset(str(out_dir), shuffle=False))

    # State dict mismatch raises unless force_override_state_dict=True
    ds_strict = StreamingDataset(
        str(out_dir),
        shuffle=False,
        seed=99,
        encryption=SimpleNamespace(password="super-secret-passphrase", level="chunk"),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="seed"):
        ds_strict.load_state_dict({"seed": 42, "shuffle": False, "drop_last": False})

    ds_override = StreamingDataset(
        str(out_dir),
        shuffle=False,
        seed=99,
        force_override_state_dict=True,
        encryption=SimpleNamespace(password="super-secret-passphrase", level="chunk"),  # type: ignore[arg-type]
    )
    ds_override.load_state_dict({"seed": 42, "shuffle": True, "epoch": 3})
    # force_override_state_dict=True keeps local constructor args (matching v1 semantics)
    assert ds_override.seed == 99
    assert ds_override.shuffle is False
    assert ds_override.current_epoch == 3
    assert ds_override._backend._delegate._epoch == 3
