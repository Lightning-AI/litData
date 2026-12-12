# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Unit tests for Phase 2B modular components: uri, backend detection, writer_backend, and ldv2 CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from litdata.ldv2 import DatasetRepo
from litdata.ldv2 import cli as ldv2_cli
from litdata.processing.writer_backend import V2ChunkSink, assert_v2_output_dir_ready, finalize_v2_dataset
from litdata.streaming.backend import (
    V1DatasetBackend,
    V2DatasetBackend,
    detect_dataset_format,
    is_complete_dataset_dir,
)
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.resolver import Dir
from litdata.utilities.uri import normalize_local_uri, resolve_teamspace_uri


def test_uri_normalization_and_teamspace_resolution(tmp_path: Path) -> None:
    assert normalize_local_uri("local:/data/foo") == "/data/foo"
    assert normalize_local_uri("file:///data/my%20dir/ds") == os.path.normpath("/data/my dir/ds")
    assert normalize_local_uri("s3://bucket/prefix") == "s3://bucket/prefix"

    resolved, dc = resolve_teamspace_uri(Dir(path=str(tmp_path), url="s3://bucket/ds", data_connection_id="dc-1"))
    assert resolved == "s3://bucket/ds"
    assert dc == "dc-1"

    resolved_local, dc_local = resolve_teamspace_uri(tmp_path)
    assert resolved_local == str(tmp_path)
    assert dc_local is None


def test_detect_format_complete_dir_and_release_handles(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1_ds"
    v1_dir.mkdir()
    (v1_dir / "index.json").write_text('{"chunks": [], "config": {}}')

    v2_dir = tmp_path / "v2_ds"
    DatasetRepo(str(v2_dir)).optimize(None, [{"id": i} for i in range(6)], chunk_size=3)

    assert detect_dataset_format(v1_dir)[0] == "v1"
    assert detect_dataset_format(v2_dir)[0] == "v2"
    assert detect_dataset_format(v2_dir, format="v1")[0] == "v1"
    assert detect_dataset_format(v1_dir, format="v2")[0] == "v2"
    with pytest.raises(ValueError, match="Unsupported format"):
        detect_dataset_format(v2_dir, format="v3")  # type: ignore[arg-type]

    assert is_complete_dataset_dir(v1_dir) is True
    assert is_complete_dataset_dir(v2_dir) is True
    assert is_complete_dataset_dir(tmp_path / "empty_dir") is False

    ds_v2 = StreamingDataset(str(v2_dir), shuffle=False)
    assert isinstance(ds_v2._backend, V2DatasetBackend)
    assert ds_v2[0]["id"] == 0
    ds_v2._backend.release_open_handles()
    assert len(ds_v2._backend._delegate._row_reader_lru) == 0

    # V1 backend class importable cleanly from both backend and v1_backend
    assert V1DatasetBackend is not None


def test_v2_chunk_sink_and_finalize_modes(tmp_path: Path) -> None:
    out_dir = tmp_path / "sink_out"
    cache_dir = tmp_path / "sink_cache"
    out_dir.mkdir()
    cache_dir.mkdir()
    dir_obj = Dir(path=str(out_dir))

    assert_v2_output_dir_ready(dir_obj, mode=None)
    sink = V2ChunkSink(
        cache_dir=str(cache_dir),
        output_dir=dir_obj,
        rank=0,
        chunk_size=3,
        chunk_bytes=None,
        compression="zstd",
        compression_level="3",
    )
    for i in range(5):
        sink[i] = {"id": i, "text": f"row-{i}"}
    sink.done()

    finalize_v2_dataset(output_dir=dir_obj, cache_dir=str(cache_dir), mode="overwrite")
    assert is_complete_dataset_dir(out_dir)

    with pytest.raises(RuntimeError, match="already contains an LDV2 dataset"):
        assert_v2_output_dir_ready(dir_obj, mode=None)

    # Append mode adds a second commit cleanly
    sink2 = V2ChunkSink(
        cache_dir=str(cache_dir),
        output_dir=dir_obj,
        rank=0,
        chunk_size=3,
        chunk_bytes=None,
    )
    for i in range(5, 8):
        sink2[i] = {"id": i, "text": f"row-{i}"}
    sink2.done()
    finalize_v2_dataset(output_dir=dir_obj, cache_dir=str(cache_dir), mode="append")

    ds = StreamingDataset(str(out_dir), shuffle=False)
    assert len(ds) == 8
    assert [r["id"] for r in ds] == list(range(8))


def test_ldv2_cli_commands_and_prog_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = ldv2_cli.build_parser()
    assert parser.prog == "litdata repo"

    repo_dir = tmp_path / "cli_repo"
    DatasetRepo(str(repo_dir)).optimize(None, [{"id": i, "x": i * 2} for i in range(6)], chunk_size=3)

    assert ldv2_cli.main(["info", str(repo_dir)]) == 0
    info_doc = json.loads(capsys.readouterr().out)
    assert info_doc["total_rows"] == 6
    assert info_doc["total_chunks"] == 2

    assert ldv2_cli.main(["branches", str(repo_dir)]) == 0
    assert capsys.readouterr().out.strip().splitlines() == ["main"]

    assert ldv2_cli.main(["branch", str(repo_dir), "dev"]) == 0
    capsys.readouterr()
    assert ldv2_cli.main(["tag", str(repo_dir), "v1.0"]) == 0
    capsys.readouterr()

    assert ldv2_cli.main(["verify", str(repo_dir), "--deep"]) == 0
    verify_doc = json.loads(capsys.readouterr().out)
    assert verify_doc["ok"] is True

    assert ldv2_cli.main(["inspect", str(repo_dir), "--limit", "2"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["id"] == ["0", "1"]
