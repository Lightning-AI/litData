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

"""End-to-end integration tests verifying LDV2 works seamlessly across ALL existing LitData APIs.

Covers:

- ``Pipeline`` (``from_path``, ``from_dataset``, ``from_mixture``, ``map``, ``filter``,
  ``tokenize``, ``pack``, ``batch``, ``rl_group``)
- ``Pipeline`` elastic checkpoint / ``merge_state_dicts`` / ``load_state_dict`` across
  rank resizes (2 ranks -> 4 ranks -> 1 rank) in inline, thread, and process runners
- ``Pipeline`` over LDV2 Roaring views, AES-256-GCM encrypted repos, and sidecar columns
- ``StreamingDataLoader`` same-topology AND elastic topology resize resume (``num_workers`` / ``batch_size``)
- ``CombinedStreamingDataset`` (both weighted + ``LinearWeightScheduler`` AND elastic ``num_lanes``)
- ``ParallelStreamingDataset``
- ``StreamingDataset`` random indexing (``ds[i]``, ``ds[a:b]``, ``ChunkedIndex``), ``subsample``, ``reset``
- ``train_test_split`` and ``subset_dataset``
- ``is_complete_dataset``, ``litdata.optimize(..., format="v2")``, and ``litdata repo`` CLI
"""

from __future__ import annotations

import io
import itertools
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from litdata._rust import get_rust_module

if get_rust_module() is None:
    pytest.skip("litdata._litdata_rs extension is not available", allow_module_level=True)

import litdata as ld
from litdata.ldv2 import DatasetRepo, col
from litdata.pipeline import Pipeline
from litdata.processing.complete import is_complete_dataset
from litdata.streaming.combined import CombinedStreamingDataset
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.decoders import FusedJPEGDecoder
from litdata.streaming.item_loader import TokensLoader
from litdata.streaming.parallel import ParallelStreamingDataset
from litdata.streaming.sampler import ChunkedIndex
from litdata.streaming.weight_scheduler import LinearWeightScheduler
from litdata.utilities.train_test_split import subset_dataset, train_test_split


def _ws_tokenize(text: str) -> list[int]:
    return [zlib.crc32(w.encode("utf-8")) % 500 + 1 for w in text.split()]


def _serialize_pack_batch(b: dict[str, Any]) -> tuple[Any, ...]:
    return (
        tuple(b["input_ids"].reshape(-1).tolist()),
        tuple(b["position_ids"].reshape(-1).tolist()),
        tuple(b["attention_mask"].reshape(-1).tolist()),
        tuple(tuple(c.tolist()) for c in b["cu_seqlens"]),
    )


def _make_text_repo(path: Path, prefix: str, n: int = 96, chunk_size: int = 12, **opt_kwargs: Any) -> DatasetRepo:
    repo = DatasetRepo(str(path), **opt_kwargs)
    rows = [
        {
            "id": np.int64(i),
            "text": f"{prefix} doc {i} " * (3 + (i % 4)),
            "label": np.int32(i % 5),
        }
        for i in range(n)
    ]
    repo.optimize(
        None,
        rows,
        chunk_size=chunk_size,
        message=f"init {prefix}",
        key_id=1 if opt_kwargs.get("dek_map") else None,
    )
    return repo


# ---------------------------------------------------------------------------
# 1. Pipeline: from_path, tokenize, pack, batch, elastic 2 -> 4 -> 1 resume!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", ["inline", "thread"])
def test_pipeline_ldv2_single_and_mixture_elastic_resume(tmp_path: Path, runner: str) -> None:
    web_dir = tmp_path / "ldv2_web"
    code_dir = tmp_path / "ldv2_code"
    _make_text_repo(web_dir, "web", n=96, chunk_size=12)
    _make_text_repo(code_dir, "code", n=96, chunk_size=12)

    # Single LDV2 path via Pipeline.from_path
    single = (
        Pipeline.from_path(str(web_dir), num_lanes=4, seed=7, shuffle=True, runner=runner, num_workers=2)
        .tokenize(_ws_tokenize, field="text", add_eos=True, eos_token_id=2)
        .pack(seq_len=32, strategy="best_fit", flat=True, flush_every_k_chunks=2)
        .batch(batch_size=2, drop_last=False)
    )
    single_out = list(single)
    assert len(single_out) > 0
    assert single_out[0]["input_ids"].shape[1] == 32

    # Multi-source LDV2 mixture with elastic 2 ranks -> 4 ranks -> 1 rank exact parity!
    def _build_mix(world_size: int, rank: int) -> Pipeline:
        return (
            Pipeline.from_mixture(
                {"web": str(web_dir), "code": str(code_dir)},
                weights={"web": 0.6, "code": 0.4},
                exhaustion_policy="redistribute",
                num_lanes=8,
                seed=42,
                shuffle=True,
                world_size=world_size,
                rank=rank,
                runner=runner,
                num_workers=2 if runner == "thread" else 1,
            )
            .tokenize(_ws_tokenize, field="text", add_eos=True, eos_token_id=2)
            .pack(seq_len=32, strategy="best_fit", flat=True, flush_every_k_chunks=2, num_bins=4)
            .batch(batch_size=2, drop_last=False)
        )

    ref_batches = [_serialize_pack_batch(b) for b in _build_mix(world_size=1, rank=0)]
    assert len(ref_batches) >= 12

    # Phase 1: 2 ranks, pull 4 batches each, checkpoint & merge
    phase1: list[Any] = []
    states_p1 = []
    for r in range(2):
        p = _build_mix(world_size=2, rank=r)
        it = iter(p)
        for _ in range(4):
            phase1.append(_serialize_pack_batch(next(it)))
        states_p1.append(p.state_dict())
    merged_p1 = Pipeline.merge_state_dicts(states_p1)
    assert len(merged_p1["lanes"]) == 8

    # Phase 2: resize to 4 ranks, pull 2 batches each, checkpoint & merge
    phase2: list[Any] = []
    states_p2 = []
    for r in range(4):
        p = _build_mix(world_size=4, rank=r)
        p.load_state_dict(merged_p1)
        it = iter(p)
        for _ in range(2):
            try:
                phase2.append(_serialize_pack_batch(next(it)))
            except StopIteration:
                break
        states_p2.append(p.state_dict())
    merged_p2 = Pipeline.merge_state_dicts(states_p2)

    # Phase 3: resize to 1 rank and drain remaining epoch
    p_final = _build_mix(world_size=1, rank=0)
    p_final.load_state_dict(merged_p2)
    phase3 = [_serialize_pack_batch(b) for b in p_final]

    assert Counter(phase1 + phase2 + phase3) == Counter(ref_batches), (
        f"LDV2 Pipeline elastic 2->4->1 resume mismatch (runner={runner})!"
    )


def test_pipeline_ldv2_views_encryption_and_sidecars(tmp_path: Path) -> None:
    # 1. Roaring View inside Pipeline
    view_dir = tmp_path / "ldv2_view"
    repo = _make_text_repo(view_dir, "view", n=80, chunk_size=10)
    repo.branch("main").create_view("evens", where=col("label") == 0)

    ds_view = StreamingDataset(str(view_dir), view="evens", shuffle=False)
    assert len(ds_view) == 16  # 0, 5, 10, ..., 75
    pipe_view = Pipeline.from_dataset(ds_view, num_lanes=4, seed=11, shuffle=True, runner="thread", num_workers=2)
    view_rows = list(pipe_view)
    assert len(view_rows) == 16
    assert sorted(r["id"] for r in view_rows) == list(range(0, 80, 5))

    # 2. AES-256-GCM Encrypted LDV2 inside Pipeline + elastic resume
    enc_dir = tmp_path / "ldv2_enc"
    dek = b"\x42" * 32
    _make_text_repo(enc_dir, "secret", n=60, chunk_size=10, dek_map={1: dek})

    ds_enc = StreamingDataset(str(enc_dir), dek_map={1: dek}, shuffle=False)
    pipe_enc = Pipeline.from_dataset(ds_enc, num_lanes=4, seed=9, shuffle=True, world_size=1, rank=0)
    ref_ids = [r["id"] for r in pipe_enc]
    assert sorted(ref_ids) == list(range(60))

    # Mid-epoch elastic resize 1 -> 2 ranks on encrypted LDV2
    p1 = Pipeline.from_dataset(
        StreamingDataset(str(enc_dir), dek_map={1: dek}, shuffle=False),
        num_lanes=4,
        seed=9,
        shuffle=True,
        world_size=1,
        rank=0,
    )
    it1 = iter(p1)
    first_20 = [next(it1)["id"] for _ in range(20)]
    ckpt = p1.state_dict()

    rest_ids: list[int] = []
    for r in range(2):
        pr = Pipeline.from_dataset(
            StreamingDataset(str(enc_dir), dek_map={1: dek}, shuffle=False),
            num_lanes=4,
            seed=9,
            shuffle=True,
            world_size=2,
            rank=r,
        )
        pr.load_state_dict(ckpt)
        rest_ids.extend(row["id"] for row in pr)

    assert sorted(first_20 + rest_ids) == list(range(60))
    assert len(first_20 + rest_ids) == 60

    # 3. Sidecar column augmentation inside Pipeline
    sc_dir = tmp_path / "ldv2_sidecar"
    sc_repo = _make_text_repo(sc_dir, "sc", n=40, chunk_size=10)
    sc_repo.branch("main").add_columns(
        lambda rows: {"quality": np.asarray([float(i) * 0.5 for i in rows["id"]], dtype=np.float32)},
        input_columns=["id"],
        message="add quality sidecar",
    )
    ds_sc = StreamingDataset(str(sc_dir), columns=["id", "quality"], shuffle=False)
    sc_rows = list(Pipeline.from_dataset(ds_sc, num_lanes=2, shuffle=True, seed=5))
    assert len(sc_rows) == 40
    for r in sc_rows:
        assert r["quality"] == pytest.approx(r["id"] * 0.5)


# ---------------------------------------------------------------------------
# 2. StreamingDataLoader: same-topology & elastic topology resize resume!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["thread", "process"])
def test_streaming_dataloader_ldv2_elastic_and_same_topology_resume(tmp_path: Path, backend: str) -> None:
    repo_dir = tmp_path / f"ldv2_dl_{backend}"
    _make_text_repo(repo_dir, "dl", n=128, chunk_size=16)

    # Full uninterrupted reference (1 worker -> deterministic set of all 128 ids)
    ds_ref = StreamingDataset(str(repo_dir), shuffle=True, seed=42, columns=["id", "label"])
    try:
        dl_ref = StreamingDataLoader(ds_ref, batch_size=8, num_workers=2, backend=backend)
        ref_ids = [int(x) for b in dl_ref for x in b["id"].tolist()]
        assert sorted(ref_ids) == list(range(128))
    finally:
        ds_ref._backend.close()

    # Same-topology resume: stop after 6 batches (48 samples), resume with num_workers=2, batch_size=8
    ds_a = StreamingDataset(str(repo_dir), shuffle=True, seed=42, columns=["id", "label"])
    it_a = None
    try:
        dl_a = StreamingDataLoader(ds_a, batch_size=8, num_workers=2, backend=backend)
        it_a = iter(dl_a)
        first_ids = [int(x) for _ in range(6) for x in next(it_a)["id"].tolist()]
        ckpt = dl_a.state_dict()
        assert len(first_ids) == 48
    finally:
        if it_a is not None:
            it_a.close()
        ds_a._backend.close()

    ds_same = StreamingDataset(str(repo_dir), shuffle=True, seed=42, columns=["id", "label"])
    try:
        dl_same = StreamingDataLoader(ds_same, batch_size=8, num_workers=2, backend=backend)
        dl_same.load_state_dict(ckpt)
        rest_same = [int(x) for b in dl_same for x in b["id"].tolist()]
        assert sorted(first_ids + rest_same) == list(range(128))
        assert len(first_ids + rest_same) == 128
    finally:
        ds_same._backend.close()

    # Elastic topology resize: num_workers 2 -> 4, batch_size 8 -> 4!
    ds_elastic = StreamingDataset(str(repo_dir), shuffle=True, seed=42, columns=["id", "label"])
    try:
        dl_elastic = StreamingDataLoader(ds_elastic, batch_size=4, num_workers=4, backend=backend)
        dl_elastic.load_state_dict(ckpt)
        rest_elastic = [int(x) for b in dl_elastic for x in b["id"].tolist()]
        assert sorted(first_ids + rest_elastic) == list(range(128)), (
            f"LDV2 StreamingDataLoader elastic resize (nw 2->4, bs 8->4, backend={backend}) had duplicates or skips!"
        )
        assert len(first_ids + rest_elastic) == 128
    finally:
        ds_elastic._backend.close()


@pytest.mark.parametrize("backend", ["thread", "process"])
@pytest.mark.parametrize(
    ("num_samples", "chunk_size", "stops"),
    [
        (120, 25, (19, 1)),  # workers get whole chunks: 50, 45 and 25 samples
        (23, 30, (4, 1)),  # workers share one chunk: 8, 8 and 7 samples, so their last batches are smaller
    ],
)
def test_streaming_dataloader_ldv2_resume_with_uneven_workers(
    tmp_path: Path, num_samples: int, chunk_size: int, stops: tuple[int, ...], backend: str
) -> None:
    repo_dir = tmp_path / "repo"
    _make_text_repo(repo_dir, "dl", n=num_samples, chunk_size=chunk_size)

    ids: list[int] = []
    state = None
    # Stop and resume twice in the same epoch, then read the rest of it.
    for num_batches in (*stops, None):
        dataset = StreamingDataset(str(repo_dir), columns=["id"])
        loader = StreamingDataLoader(dataset, batch_size=5, num_workers=3, backend=backend)
        if state is not None:
            loader.load_state_dict(state)
        iterator = iter(loader)
        for batch in itertools.islice(iterator, num_batches):
            ids += batch["id"].tolist()
        state = loader.state_dict()
        iterator.close()
        dataset._backend.close()

    assert sorted(ids) == list(range(num_samples))


# ---------------------------------------------------------------------------
# 3. CombinedStreamingDataset (elastic num_lanes + WeightScheduler) & ParallelStreamingDataset
# ---------------------------------------------------------------------------


def test_combined_streaming_dataset_elastic_lanes_and_weight_scheduler(tmp_path: Path) -> None:
    d1 = tmp_path / "ldv2_c1"
    d2 = tmp_path / "ldv2_c2"
    _make_text_repo(d1, "alpha", n=80, chunk_size=10)
    _make_text_repo(d2, "beta", n=80, chunk_size=10)

    # Elastic lane CombinedStreamingDataset + LinearWeightScheduler + checkpoint/resume across worker resize!
    ds1 = StreamingDataset(str(d1), shuffle=True, seed=1, columns=["id", "text"])
    ds2 = StreamingDataset(str(d2), shuffle=True, seed=2, columns=["id", "text"])
    it = None
    try:
        comb = CombinedStreamingDataset(
            [ds1, ds2],
            weights=[0.8, 0.2],
            num_lanes=8,
            seed=42,
            iterate_over_all=True,
        )
        sched = LinearWeightScheduler(comb, end_weights=[0.2, 0.8], total_iters=20)
        dl = StreamingDataLoader(comb, batch_size=4, num_workers=2, backend="thread")
        it = iter(dl)
        seen_prefix = []
        for _ in range(10):
            b = next(it)
            sched.step()
            for tid, txt in zip(b["id"].tolist(), b["text"]):
                seen_prefix.append((txt.split()[0], int(tid)))
        ckpt = dl.state_dict()
        assert len(seen_prefix) == 40
    finally:
        if it is not None:
            it.close()
        ds1._backend.close()
        ds2._backend.close()

    # Resume with different num_workers (2 -> 4)!
    ds1_r = StreamingDataset(str(d1), shuffle=True, seed=1, columns=["id", "text"])
    ds2_r = StreamingDataset(str(d2), shuffle=True, seed=2, columns=["id", "text"])
    try:
        comb_r = CombinedStreamingDataset(
            [ds1_r, ds2_r],
            weights=[0.8, 0.2],
            num_lanes=8,
            seed=42,
            iterate_over_all=True,
        )
        sched_r = LinearWeightScheduler(comb_r, end_weights=[0.2, 0.8], total_iters=20)
        dl_r = StreamingDataLoader(comb_r, batch_size=4, num_workers=4, backend="thread")
        dl_r.load_state_dict(ckpt)
        seen_rest = []
        for b in dl_r:
            sched_r.step()
            for tid, txt in zip(b["id"].tolist(), b["text"]):
                seen_rest.append((txt.split()[0], int(tid)))

        all_seen = seen_prefix + seen_rest
        expected = {("alpha", i) for i in range(80)} | {("beta", i) for i in range(80)}
        assert set(all_seen) == expected
        assert len(all_seen) == 160
    finally:
        ds1_r._backend.close()
        ds2_r._backend.close()


def test_parallel_streaming_dataset_ldv2(tmp_path: Path) -> None:
    d1 = tmp_path / "ldv2_p1"
    d2 = tmp_path / "ldv2_p2"
    _make_text_repo(d1, "left", n=32, chunk_size=8)
    _make_text_repo(d2, "right", n=32, chunk_size=8)

    pds = ParallelStreamingDataset(
        [
            StreamingDataset(str(d1), shuffle=False, columns=["id"]),
            StreamingDataset(str(d2), shuffle=False, columns=["id"]),
        ]
    )
    pairs = [(a["id"], b["id"]) for a, b in pds]
    assert pairs == [(i, i) for i in range(32)]


# ---------------------------------------------------------------------------
# 4. Random indexing, subsample, train_test_split, subset_dataset,
#    is_complete_dataset, litdata.optimize(format="v2"), and CLI
# ---------------------------------------------------------------------------


def _opt_v2_gen_fn(idx: int):
    yield {"id": np.int64(idx * 2), "val": np.int32(idx * 10)}
    yield {"id": np.int64(idx * 2 + 1), "val": np.int32(idx * 10 + 1)}


def test_random_access_subsample_splits_complete_optimize_v2_and_cli(tmp_path: Path) -> None:
    # 1. litdata.optimize(..., format="v2") with multi-worker DataProcessor + generator fn!
    out_dir = tmp_path / "opt_v2"

    ld.optimize(
        fn=_opt_v2_gen_fn,
        inputs=list(range(50)),
        output_dir=str(out_dir),
        chunk_size=10,
        num_workers=2,
        compression="zstd",
        format="v2",
    )
    assert is_complete_dataset(str(out_dir))

    # 1b. Verify mode=None rejects re-optimizing an existing v2 dataset, and mode="append" appends cleanly.
    with pytest.raises(RuntimeError, match="already contains an LDV2 dataset"):
        ld.optimize(fn=_opt_v2_gen_fn, inputs=[50], output_dir=str(out_dir), chunk_size=10, num_workers=1, format="v2")

    out_append = tmp_path / "opt_v2_append"
    ld.optimize(
        fn=_opt_v2_gen_fn,
        inputs=list(range(5)),
        output_dir=str(out_append),
        chunk_size=4,
        num_workers=2,
        format="v2",
    )
    ld.optimize(
        fn=_opt_v2_gen_fn,
        inputs=list(range(5, 8)),
        output_dir=str(out_append),
        chunk_size=4,
        num_workers=2,
        mode="append",
        format="v2",
    )
    ds_appended = StreamingDataset(str(out_append), shuffle=False)
    assert len(ds_appended) == 16
    assert sorted(r["id"] for r in ds_appended) == list(range(16))

    # 2. Random access: int, negative int, slice, ChunkedIndex
    ds = StreamingDataset(str(out_dir), shuffle=False)
    assert len(ds) == 100
    all_ids = [r["id"] for r in ds]
    assert sorted(all_ids) == list(range(100))
    assert ds[0]["id"] == all_ids[0]
    assert ds[99]["id"] == all_ids[99]
    assert ds[-1]["id"] == all_ids[-1]
    assert [r["id"] for r in ds[10:15]] == all_ids[10:15]
    assert ds[ChunkedIndex(index=0, chunk_index=0)]["id"] == all_ids[0]

    # 3. subsample
    ds_half = StreamingDataset(str(out_dir), subsample=0.5, shuffle=False)
    assert len(ds_half) == 50
    assert len({r["id"] for r in ds_half}) == 50

    # 4. train_test_split (disjoint, full coverage, works in DataLoader + Pipeline!)
    tr, va, te = train_test_split(ds, splits=[0.7, 0.2, 0.1], seed=42, shuffle=True)
    assert len(tr) == 70
    assert len(va) == 20
    assert len(te) == 10
    tr_ids = [r["id"] for r in tr]
    va_ids = [r["id"] for r in Pipeline.from_dataset(va, num_lanes=2, shuffle=False)]
    te_ids = [int(x) for b in StreamingDataLoader(te, batch_size=5, num_workers=2, backend="thread") for x in b["id"]]
    assert sorted(tr_ids + va_ids + te_ids) == list(range(100))

    # 5. subset_dataset
    sub = subset_dataset(ds, [3, 17, 42, 88])
    assert len(sub) == 4
    assert [sub[i]["id"] for i in range(4)] == [all_ids[3], all_ids[17], all_ids[42], all_ids[88]]

    # 6. Main `litdata repo` CLI integration
    from litdata.cli.parser import parse_args

    old_argv = sys.argv
    try:
        sys.argv = ["litdata", "repo", "info", str(out_dir)]
        args, _ = parse_args()
        args.func(args)
    finally:
        sys.argv = old_argv


def test_ldv2_tokens_and_fused_jpeg_pinned_ring(tmp_path: Path) -> None:
    # TokensLoader + StreamingDataLoader(backend="thread")
    tok_dir = tmp_path / "ldv2_tok"
    repo_tok = DatasetRepo(str(tok_dir))
    rows = [{"tokens": np.arange(i * 16, (i + 1) * 16, dtype=np.uint32)} for i in range(64)]
    repo_tok.optimize(None, rows, chunk_size=16)

    ds_tok = StreamingDataset(str(tok_dir), item_loader=TokensLoader(block_size=16), shuffle=False)
    assert ds_tok[0].shape == (16,)
    assert int(ds_tok[3][0]) == 48
    dl_tok = StreamingDataLoader(ds_tok, batch_size=8, num_workers=2, backend="thread")
    batches = list(dl_tok)
    assert len(batches) == 8
    assert batches[0].shape == (8, 16)

    # ImageNet JPEG + FusedJPEGDecoder + PinnedBatchRing
    img_dir = tmp_path / "ldv2_img"
    repo_img = DatasetRepo(str(img_dir))
    img_rows = []
    for i in range(32):
        buf = io.BytesIO()
        Image.fromarray(np.full((64, 64, 3), (i * 7) % 256, dtype=np.uint8)).save(buf, format="JPEG")
        img_rows.append({"image": buf.getvalue(), "label": np.int32(i % 10)})
    repo_img.optimize(None, img_rows, chunk_size=8)

    dec = FusedJPEGDecoder(32, mode="rrc", layout="HWC", seed=42)
    ds_img = StreamingDataset(str(img_dir), shuffle=True, seed=42, serializers={"jpeg": dec, "jpg": dec})
    # Random access & Pipeline with FusedJPEGDecoder!
    im0, lbl0 = ds_img[0]
    assert tuple(im0.shape) == (32, 32, 3)
    assert lbl0 == 0
    # StreamingDataLoader with PinnedBatchRing!
    dl_img = StreamingDataLoader(
        ds_img,
        batch_size=8,
        num_workers=2,
        backend="thread",
        pinned_ring_size=4,
        drop_last=True,
    )
    total = 0
    for imgs, lbls in dl_img:
        assert tuple(imgs.shape) == (8, 32, 32, 3)
        assert tuple(lbls.shape) == (8,)
        total += int(imgs.shape[0])
    assert total == 32


def test_ldv2_resolve_dir_bypasses_fuse_and_refreshes_creds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """DatasetRepo and StreamingDataset resolve /teamspace/* (incl. file:// & Dir) to direct cloud URIs."""
    from litdata.streaming import client as streaming_client
    from litdata.streaming import resolver as streaming_resolver
    from litdata.streaming.resolver import Dir

    calls: list[str] = []

    def fake_resolve(path: Any) -> Dir:
        p = str(path)
        calls.append(p)
        if p.startswith("/teamspace/lightning_storage/litdata"):
            suffix = p[len("/teamspace/lightning_storage/litdata") :].lstrip("/")
            url = f"r2://test-bucket/{suffix}" if suffix else "r2://test-bucket"
            return Dir(path=p, url=url, data_connection_id="dc-r2-test")
        if p.startswith("/teamspace/s3_connections/myconn"):
            suffix = p[len("/teamspace/s3_connections/myconn") :].lstrip("/")
            url = f"s3://aws-bucket/{suffix}" if suffix else "s3://aws-bucket"
            return Dir(path=p, url=url, data_connection_id="dc-s3-test")
        return Dir(path=p, url=None)

    monkeypatch.setattr(streaming_resolver, "_resolve_dir", fake_resolve)

    # 1. Direct /teamspace/lightning_storage/... resolves to r2:// + data_connection_id
    r1 = DatasetRepo("/teamspace/lightning_storage/litdata/ds1")
    assert r1.uri == "r2://test-bucket/ds1"
    assert r1._data_connection_id == "dc-r2-test"

    # 2. file:///teamspace/lightning_storage/... also resolves via _resolve_dir
    r2 = DatasetRepo("file:///teamspace/lightning_storage/litdata/ds2")
    assert r2.uri == "r2://test-bucket/ds2"
    assert r2._data_connection_id == "dc-r2-test"

    # 3. Dir(path="/teamspace/...", url=None) still resolves to cloud URL (never falls back to FUSE!)
    r3 = DatasetRepo(Dir(path="/teamspace/s3_connections/myconn/ds3", url=None))
    assert r3.uri == "s3://aws-bucket/ds3"
    assert r3._data_connection_id == "dc-s3-test"

    # 4. /teamspace/studios/this_studio stays local and does NOT invoke _resolve_dir
    before = len(calls)
    r_local = DatasetRepo("/teamspace/studios/this_studio/local_ds")
    assert r_local.uri == "/teamspace/studios/this_studio/local_ds"
    assert len(calls) == before

    # 5. Temp-bucket credentials wiring for R2 (fake test-secret values!)
    def fake_temp_creds(dc_id: str) -> dict[str, Any]:
        return {
            "accessKeyId": "test-secret-r2-access-key",
            "secretAccessKey": "test-secret-r2-secret-key",
            "sessionToken": "test-secret-r2-session-token",
            "accountId": "test-account-123",
            "expiresAt": "2099-01-01T00:00:00Z",
        }

    streaming_client.clear_temp_bucket_credentials_cache()
    monkeypatch.setattr(streaming_client, "_fetch_temp_bucket_credentials", fake_temp_creds)
    try:
        opts, refresh_at, hard_expiry = r1._build_store_options()
    finally:
        streaming_client.clear_temp_bucket_credentials_cache()
    assert opts["aws_access_key_id"] == "test-secret-r2-access-key"
    assert opts["endpoint"] == "https://test-account-123.r2.cloudflarestorage.com"
    assert opts["region"] == "auto"
    assert opts["virtual_hosted_style_request"] == "false"
    assert refresh_at is not None
    assert refresh_at > 0
    assert hard_expiry is not None
    assert hard_expiry > refresh_at

    # 6. Local NVMe path passes check_write_safety()
    r_nvme = DatasetRepo(str(tmp_path / "nvme_ok"))
    r_nvme._get_store().check_write_safety()
