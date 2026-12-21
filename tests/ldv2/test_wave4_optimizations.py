# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Wave 4 verification tests: batch JPEG decode, multi-col slot, O(1) token scan, elastic resume."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from litdata import DatasetRepo, StreamingDataLoader, StreamingDataset
from litdata.ldv2 import _helpers as _ldv2_helpers
from litdata.ldv2.stream import (
    Ldv2SharedPlan,
    _ldv2_chunk_rows,
    _ldv2_compute_worker_slices,
    build_ldv2_canonical_visits,
)
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.elastic import lockstep_stream_from_worker_seqs, restripe_items, worker_plan_to_chunks
from litdata.streaming.item_loader import TokensLoader

rs = _ldv2_helpers.rs


def _make_jpeg_bytes(w: int, h: int, seed: int, orientation: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if orientation != 1:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_fused_jpeg_decode_batch_into_parity_and_exif() -> None:
    """decode_batch_into matches decode_into across mixed standard + EXIF-rotated JPEGs."""
    jpegs = [
        _make_jpeg_bytes(96, 64, seed=1, orientation=1),
        _make_jpeg_bytes(80, 120, seed=2, orientation=6),  # 90 deg CW EXIF
        _make_jpeg_bytes(112, 80, seed=3, orientation=1),
        _make_jpeg_bytes(64, 96, seed=4, orientation=8),  # 270 deg CW EXIF
        _make_jpeg_bytes(100, 100, seed=5, orientation=3),  # 180 deg EXIF
    ]

    dec_single = FusedJPEGDecoder(output_size=(32, 32), mode="rrc", layout="CHW", seed=12345)
    dec_batch = FusedJPEGDecoder(output_size=(32, 32), mode="rrc", layout="CHW", seed=12345)

    ref = torch.empty((len(jpegs), 3, 32, 32), dtype=torch.uint8)
    for i, raw in enumerate(jpegs):
        dec_single.decode_into(raw, ref[i])

    got = torch.empty((len(jpegs), 3, 32, 32), dtype=torch.uint8)
    dec_batch.decode_batch_into(jpegs, got)

    assert torch.equal(got, ref)
    assert dec_batch._counter == len(jpegs)


def test_chunk_reader_v2_take_fixed_columns_into_and_elem_counts(tmp_path: Path) -> None:
    """Verify take_fixed_columns_into, take_bytes_slices_and_i32_into, and O(1) element counting."""
    repo_uri = str(tmp_path / "repo_w4")
    repo = DatasetRepo(repo_uri)
    n = 12
    xs = [np.full((4,), float(i + 0.5), dtype=np.float32) for i in range(n)]
    masks = [np.arange(i, i + 4, dtype=np.int64) for i in range(n)]
    labels = [100 + i for i in range(n)]
    imgs = [_make_jpeg_bytes(32, 32, seed=i) for i in range(n)]
    vtoks = [np.arange(i + 3, dtype=np.int32) for i in range(n)]
    rows = [
        {"x": xs[i], "mask": masks[i], "label": np.int32(labels[i]), "image": imgs[i], "var_toks": vtoks[i]}
        for i in range(n)
    ]
    repo.optimize(None, rows, chunk_size=n)

    snap = repo.ref("main")
    entries = snap._load_base_page(0)
    cu = entries[0]["chunk_uuid_hex"]
    chunk_path = tmp_path / "repo_w4" / "chunks" / cu[:2] / f"{cu}.ld2"
    rdr = rs.ChunkReaderV2.open_file(str(chunk_path), None, False)

    # 1. O(1) / offsets-only element counts match exact payload counts
    assert rdr.column_total_elements("x") == n * 4
    assert rdr.column_total_elements("label") == n
    assert rdr.column_total_elements("var_toks") == sum(len(t) for t in vtoks)
    subset = [1, 4, 7, 11]
    assert rdr.column_rows_elements("var_toks", subset) == sum(len(vtoks[i]) for i in subset)
    assert rdr.column_rows_elements("x", subset) == len(subset) * 4

    # 2. Multi-column take_fixed_columns_into copies all fixed columns in 1 Rust call
    dst_x = torch.zeros((6, 4), dtype=torch.float32)
    dst_m = torch.zeros((6, 4), dtype=torch.int64)
    dst_l = torch.zeros((6,), dtype=torch.int32)
    ok = rdr.take_fixed_columns_into(
        ["x", "mask", "label"],
        np.array(subset, dtype=np.int64),
        [
            dst_x.view(torch.uint8).numpy().reshape(-1),
            dst_m.view(torch.uint8).numpy().reshape(-1),
            dst_l.view(torch.uint8).numpy().reshape(-1),
        ],
        dst_row_offset=1,
        expected_row_bytes=[16, 32, 4],
    )
    assert ok is True
    for j, r in enumerate(subset):
        assert torch.allclose(dst_x[1 + j], torch.from_numpy(xs[r]))
        assert torch.equal(dst_m[1 + j], torch.from_numpy(masks[r]))
        assert int(dst_l[1 + j]) == labels[r]

    # 3. take_bytes_slices_and_i32_into directly populates int64 & int32 label buffers
    for lbl_dtype, itemsize in ((torch.int64, 8), (torch.int32, 4)):
        lbl_t = torch.full((6,), -1, dtype=lbl_dtype)
        slices = rdr.take_bytes_slices_and_i32_into(
            "image",
            "label",
            np.array(subset, dtype=np.int64),
            lbl_t.view(torch.uint8).numpy().reshape(-1),
            dst_row_offset=1,
            label_itemsize=itemsize,
        )
        assert slices is not None
        assert len(slices) == len(subset)
        for j, r in enumerate(subset):
            assert bytes(memoryview(slices[j])) == imgs[r]
            assert int(lbl_t[1 + j]) == labels[r]


def test_generic_multicolumn_dict_pinned_ring_streaming(tmp_path: Path) -> None:
    """Multi-column fixed-width dict streams directly into PinnedBatchRing via take_fixed_columns_into."""
    repo_uri = str(tmp_path / "repo_multicol")
    repo = DatasetRepo(repo_uri)
    n = 48
    rows = [
        {
            "input_ids": np.full((8,), i, dtype=np.int64),
            "attention_mask": np.full((8,), i % 2, dtype=np.int64),
            "weights": np.full((4,), float(i) * 0.25, dtype=np.float32),
        }
        for i in range(n)
    ]
    repo.optimize(None, rows, chunk_size=16)

    ds = StreamingDataset(input_dir=repo_uri, shuffle=True, seed=99)
    dl = StreamingDataLoader(ds, batch_size=8, num_workers=3, backend="thread", pinned_ring_size=3, pin_memory=False)
    seen_ids: set[int] = set()
    for batch in dl:
        assert set(batch.keys()) == {"input_ids", "attention_mask", "weights"}
        for i in range(batch["input_ids"].shape[0]):
            row_id = int(batch["input_ids"][i, 0])
            seen_ids.add(row_id)
            assert torch.all(batch["input_ids"][i] == row_id)
            assert torch.all(batch["attention_mask"][i] == (row_id % 2))
            assert torch.allclose(batch["weights"][i], torch.full((4,), float(row_id) * 0.25))
    assert seen_ids == set(range(n))


def _reference_build_visits(
    plan: Ldv2SharedPlan,
    *,
    epoch: int,
    state: dict[str, Any],
    world_size: int,
    global_rank: int,
    num_workers: int,
    worker_id: int,
    batch_size: int,
    drop_last: bool,
    elastic_drop_first: int | None = None,
    replay_workers: bool = False,
) -> tuple[list[tuple[int, list[int]]], int]:
    from litdata.streaming.dataset import _replay_sampling
    from litdata.streaming.elastic import _round_down_drop_first, sample_in_epoch_from_state

    ws, nw, bs = max(1, world_size), max(1, num_workers), max(1, batch_size)
    local_yielded = int(state.get("num_samples_yielded", 0)) if state else 0
    if replay_workers and state:
        drop_first = max(0, sample_in_epoch_from_state(state) - local_yielded * ws)
    elif state:
        drop_first = sample_in_epoch_from_state(state)
    else:
        drop_first = int(elastic_drop_first or 0)
    drop_first = _round_down_drop_first(drop_first, ws, bs)

    init_world = max(1, int(state.get("initial_world_size", state.get("world_size", ws))))
    init_nw = max(1, int(state.get("initial_num_workers", state.get("num_workers", nw))))
    init_bs = max(1, int(state.get("initial_batch_size", state.get("batch_size", bs))))

    epoch_seed = plan.seed + int(epoch) * 0x9E37_79B9
    chunk_lengths = [int(c[2]) for c in plan.chunks]
    seqs: list[list[tuple[int, int]]] = []
    for r in range(init_world):
        for w in range(init_nw):
            seq: list[tuple[int, int]] = []
            for s_idx, s0, s1 in _ldv2_compute_worker_slices(
                chunk_lengths,
                shuffle=plan.shuffle,
                epoch_seed=epoch_seed,
                world_size=init_world,
                global_rank=r,
                num_workers=init_nw,
                worker_id=w,
            ):
                rows = _ldv2_chunk_rows(chunk_lengths[s_idx], s_idx, plan.shuffle, epoch_seed)
                seq.extend((s_idx, rr) for rr in rows[s0:s1])
            seqs.append(seq)
    stream = lockstep_stream_from_worker_seqs(seqs, world_size=init_world, num_workers=init_nw, batch_size=init_bs)
    plans = restripe_items(
        stream,
        world_size=ws,
        num_workers=nw,
        batch_size=bs,
        drop_first=drop_first,
        drop_last=drop_last,
        granularity="item",
    )
    chunks, _, item_lists = worker_plan_to_chunks(plans[global_rank * nw + worker_id])
    visits = [(int(c), [int(r) for r in items]) for c, items in zip(chunks, item_lists)]
    if replay_workers and state and local_yielded > 0:
        skip = int(_replay_sampling(local_yielded, int(state.get("batch_size", bs)), nw).get(worker_id, 0))
        if skip > 0:
            trimmed: list[tuple[int, list[int]]] = []
            rem = skip
            for c_idx, rows in visits:
                if rem >= len(rows):
                    rem -= len(rows)
                elif rem > 0:
                    trimmed.append((c_idx, rows[rem:]))
                    rem = 0
                else:
                    trimmed.append((c_idx, rows))
            visits = trimmed
    return visits, drop_first


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize(
    ("init_cfg", "new_cfg", "sample_in_epoch"),
    [
        ((2, 2, 4), (3, 2, 5), 24),
        ((1, 4, 8), (2, 3, 3), 30),
        ((4, 1, 6), (2, 2, 6), 12),
        ((2, 3, 4), (2, 3, 4), 16),  # same topology, non-full-worker-cycle drop_first
        ((2, 2, 5), (1, 1, 7), 0),
        ((3, 2, 3), (2, 4, 4), 85),  # near end of dataset
    ],
)
def test_analytic_elastic_resume_bit_for_bit_parity(
    shuffle: bool,
    drop_last: bool,
    init_cfg: tuple[int, int, int],
    new_cfg: tuple[int, int, int],
    sample_in_epoch: int,
) -> None:
    """Analytic build_ldv2_canonical_visits matches brute-force lockstep + restripe bit-for-bit."""
    chunk_lens = [17, 5, 31, 9, 23, 12]
    plan = Ldv2SharedPlan(
        snapshot_id="snap-test",
        chunks=[(f"c{i}", None, n) for i, n in enumerate(chunk_lens)],
        col_names=["x"],
        col_types={"x": (4, None)},
        mode="generic",
        shuffle=shuffle,
        seed=777,
    )
    init_w, init_nw, init_bs = init_cfg
    ws, nw, bs = new_cfg
    state = {
        "initial_world_size": init_w,
        "initial_num_workers": init_nw,
        "initial_batch_size": init_bs,
        "world_size": init_w,
        "num_workers": init_nw,
        "batch_size": init_bs,
        "sample_in_epoch": sample_in_epoch,
    }
    for r in range(ws):
        for w in range(nw):
            got = build_ldv2_canonical_visits(
                plan,
                epoch=2,
                state=state,
                world_size=ws,
                global_rank=r,
                num_workers=nw,
                worker_id=w,
                batch_size=bs,
                drop_last=drop_last,
            )
            ref = _reference_build_visits(
                plan,
                epoch=2,
                state=state,
                world_size=ws,
                global_rank=r,
                num_workers=nw,
                worker_id=w,
                batch_size=bs,
                drop_last=drop_last,
            )
            assert got == ref


def test_tokens_loader_startup_skips_payload_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TokensLoader(block_size=B) over unframed VAR_TENSOR computes index without decoding payloads."""
    repo_uri = str(tmp_path / "repo_var_tok")
    repo = DatasetRepo(repo_uri)
    rows = [{"tokens": np.arange(10 + i, dtype=np.int32)} for i in range(15)]
    repo.optimize(None, rows, chunk_size=5)

    from litdata.ldv2.snapshot import Snapshot

    read_calls: list[list[str]] = []
    orig_read = Snapshot._read_chunk_columns

    def _spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        read_calls.append(list(args[3]) if len(args) > 3 else [])
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(Snapshot, "_read_chunk_columns", _spy)
    ds = StreamingDataset(input_dir=repo_uri, item_loader=TokensLoader(block_size=16), shuffle=False)
    try:
        # len(ds) triggers _ensure_chunk_index — must NOT invoke _read_chunk_columns on unframed local chunks!
        total_blocks = len(ds)
        assert total_blocks > 0
        assert read_calls == []
    finally:
        ds._backend.close()


def test_nested_dumps_tls_scratch_reuse_and_large_shrink() -> None:
    """nested_dumps reuses TLS scratch cleanly across small and >1 MiB payloads."""
    small = {"k": "hello", "n": [1, 2, 3], "flag": True}
    b1 = rs.nested_dumps(small)
    assert rs.nested_loads(b1) == small

    huge = {"blob": "x" * (2 * 1024 * 1024), "id": 42}
    b_huge = rs.nested_dumps(huge)
    assert rs.nested_loads(b_huge) == huge

    # Subsequent small call after >1 MiB shrink works identically.
    b2 = rs.nested_dumps(small)
    assert b2 == b1
    assert rs.nested_loads(b2) == small


def test_repo_build_store_options_normalizes_boto3_aliases() -> None:
    """DatasetRepo translates boto3 storage_options keys (endpoint_url, region_name, client_kwargs) for object_store."""
    repo = DatasetRepo(
        "s3://example-bucket/prefix",
        storage_options={
            "endpoint_url": "https://acct.r2.cloudflarestorage.com",
            "region_name": "auto",
            "aws_access_key_id": "test-secret-ak",
            "aws_secret_access_key": "test-secret-sk",
            "config": object(),
            "verify": True,
            "data_connection_id": None,
        },
    )
    opts, _, _ = repo._build_store_options()
    assert opts["endpoint"] == "https://acct.r2.cloudflarestorage.com"
    assert opts["region"] == "auto"
    assert opts["virtual_hosted_style_request"] == "false"
    assert "endpoint_url" not in opts
    assert "region_name" not in opts
    assert "config" not in opts
    assert "verify" not in opts

    # Also verify fsspec-style client_kwargs unwrapping and http:// allow_http
    repo_http = DatasetRepo(
        "s3://local-bucket/prefix",
        storage_options={
            "client_kwargs": {"endpoint_url": "http://127.0.0.1:9000", "region_name": "us-east-1"},
            "aws_access_key_id": "test-secret-ak",
            "aws_secret_access_key": "test-secret-sk",
        },
    )
    opts_http, _, _ = repo_http._build_store_options()
    assert opts_http["endpoint"] == "http://127.0.0.1:9000"
    assert opts_http["region"] == "us-east-1"
    assert opts_http["allow_http"] == "true"
    assert opts_http["virtual_hosted_style_request"] == "false"
    assert "client_kwargs" not in opts_http


def test_iter_batches_slow_start_preserves_exact_order(tmp_path) -> None:
    """Progressive slow-start prefetch in Snapshot.iter_batches yields all chunks in exact manifest order."""
    repo = DatasetRepo(str(tmp_path / "slow_start_ds"))
    rows = [{"id": np.int64(i)} for i in range(1200)]
    repo.optimize(None, rows, chunk_size=100)

    snap = repo.ref("main")
    got: list[int] = []
    for batch in snap.iter_batches(columns=["id"], prefetch=8):
        got.extend(batch["id"].tolist())
    assert got == list(range(1200))


def test_v2_compression_codec_adaptive_mapping() -> None:
    """_resolve_v2_compression_codec maps 'adaptive' to CODEC_ADAPTIVE (255, 0)."""
    from litdata.processing.writer_backend import _resolve_v2_compression_codec

    assert _resolve_v2_compression_codec(None) is None
    assert _resolve_v2_compression_codec("lz4") == (2, 0)
    assert _resolve_v2_compression_codec("zstd:5") == (3, 5)
    assert _resolve_v2_compression_codec("adaptive") == (255, 0)
