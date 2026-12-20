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
"""Phase 3A tests: full `format='v2'` feature parity across PyTree, TokensLoader, keys, update, checkpoint, merge."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from litdata.ldv2.repo import DatasetRepo
from litdata.processing.complete import complete_dataset, is_complete_dataset
from litdata.processing.functions import merge_datasets, optimize
from litdata.processing.writer_backend import V2ChunkSink, mark_v2_node_ready
from litdata.streaming.dataloader import StreamingDataLoader
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.dataset_update import dataset_update
from litdata.streaming.item_loader import TokensLoader
from litdata.streaming.resolver import Dir
from litdata.utilities.encryption import Encryption
from litdata.utilities.keys_index import build_keys_index
from litdata.utilities.train_test_split import train_test_split


class _TestPasswordEncryption(Encryption):
    """Minimal Encryption subclass deriving an LDV2 AES-256-GCM DEK from a test password."""

    def __init__(self, password: str) -> None:
        from litdata.utilities.encryption import EncryptionLevel

        self.password = password
        self.level = EncryptionLevel.CHUNK

    @property
    def algorithm(self) -> str:
        return "aes-256-gcm-test"

    def encrypt(self, data: bytes) -> bytes:
        return data

    def decrypt(self, data: bytes) -> bytes:
        return data

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {"algorithm": self.algorithm}


def _make_tuple_pil_sample(i: int) -> tuple[Image.Image, int]:
    img = Image.new("RGB", (16, 16), color=(i * 11 % 256, i * 23 % 256, i * 37 % 256))
    return (img, i)


def _make_nested_sample(i: int) -> dict[str, Any]:
    return {
        "meta": {"id": i, "tag": f"row-{i}"},
        "vec": torch.arange(4, dtype=torch.float32) + float(i),
        "bf16": torch.tensor([float(i), float(i + 1)], dtype=torch.bfloat16),
    }


def _make_bare_tensor_sample(i: int) -> torch.Tensor:
    return torch.tensor([i, i + 1, i + 2], dtype=torch.int64)


def _make_var_tokens_doc(i: int) -> torch.Tensor:
    # Variable-length 1D token documents (lengths 5..14 -> concatenated & sliced into fixed blocks)
    length = 5 + (i % 10)
    return torch.arange(i * 100, i * 100 + length, dtype=torch.int32)


def _make_fixed_tokens_sample(i: int) -> dict[str, Any]:
    return {"tokens": torch.arange(i * 8, (i + 1) * 8, dtype=torch.int32)}


def _make_keyed_sample(i: int) -> dict[str, Any]:
    return {"id": i, "name": f"sample-{i:03d}", "score": float(i) * 1.5}


def _key_of_sample(s: dict[str, Any]) -> str:
    return str(s["name"])


def _make_cross_worker_schema_sample(i: int) -> dict[str, Any]:
    # Worker 0 sees all-null `extra`, Worker 1 sees string `extra` -> schema reconciliation!
    return {"id": i, "extra": None if i < 6 else f"val-{i}"}


def _make_native_dict_sample(i: int) -> dict[str, Any]:
    return {"id": i, "text": f"doc-{i}"}


def _make_list_sample(i: int) -> list[Any]:
    return [i, f"s-{i}", torch.tensor([float(i)], dtype=torch.float32)]


def _make_scalar_sample(i: int) -> str:
    return f"scalar-{i}"


def _make_flaky_sample(args: list[Any]) -> dict[str, Any]:
    i = int(args[0])
    flag_path = str(args[1]).removeprefix("flag:")
    if i == 5 and not os.path.exists(flag_path):
        Path(flag_path).write_text("tripped")
        raise RuntimeError("simulated worker crash on item 5")
    return {"id": i, "val": i * 10}


def test_v2_pytree_tuple_pil_and_dataloader(tmp_path: Path) -> None:
    out = str(tmp_path / "pil_tuples")
    optimize(
        fn=_make_tuple_pil_sample,
        inputs=list(range(12)),
        output_dir=out,
        chunk_size=4,
        num_workers=2,
        keep_data_ordered=True,
        format="v2",
        verbose=False,
    )
    assert is_complete_dataset(out)
    ds = StreamingDataset(out, shuffle=False)
    assert len(ds) == 12
    for idx in range(12):
        img, label = ds[idx]
        assert isinstance(img, Image.Image)
        assert img.size == (16, 16)
        assert label == idx

    seen = sorted(lbl for _, lbl in ds)
    assert seen == list(range(12))


def test_v2_pytree_nested_dict_torch_and_bf16(tmp_path: Path) -> None:
    out = str(tmp_path / "nested_dict")
    optimize(
        fn=_make_nested_sample,
        inputs=list(range(10)),
        output_dir=out,
        chunk_size=5,
        num_workers=2,
        format="v2",
        verbose=False,
    )
    ds = StreamingDataset(out, shuffle=False)
    assert len(ds) == 10
    by_id = {}
    for item in ds:
        assert isinstance(item, dict)
        assert isinstance(item["meta"], dict)
        assert isinstance(item["vec"], torch.Tensor)
        assert isinstance(item["bf16"], torch.Tensor)
        assert item["bf16"].dtype == torch.bfloat16
        i = item["meta"]["id"]
        assert item["meta"]["tag"] == f"row-{i}"
        assert torch.allclose(item["vec"], torch.arange(4, dtype=torch.float32) + float(i))
        assert torch.allclose(item["bf16"].float(), torch.tensor([float(i), float(i + 1)]))
        by_id[i] = item
    assert set(by_id.keys()) == set(range(10))


def test_v2_pytree_bare_tensor_list_and_scalar(tmp_path: Path) -> None:
    # Bare torch.Tensor
    out_t = str(tmp_path / "bare_tensor")
    optimize(
        fn=_make_bare_tensor_sample,
        inputs=list(range(8)),
        output_dir=out_t,
        chunk_size=4,
        num_workers=2,
        format="v2",
        verbose=False,
    )
    ds_t = StreamingDataset(out_t, shuffle=False)
    assert len(ds_t) == 8
    dl = StreamingDataLoader(ds_t, batch_size=4, num_workers=0)
    batches = list(dl)
    assert len(batches) == 2
    assert all(isinstance(b, torch.Tensor) and b.shape == (4, 3) for b in batches)

    # List PyTree
    out_l = str(tmp_path / "list_samples")
    optimize(
        fn=_make_list_sample,
        inputs=list(range(6)),
        output_dir=out_l,
        chunk_size=3,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    ds_l = StreamingDataset(out_l, shuffle=False)
    assert len(ds_l) == 6
    for i in range(6):
        row = ds_l[i]
        assert isinstance(row, list)
        assert len(row) == 3
        assert row[0] == i
        assert row[1] == f"s-{i}"
        assert isinstance(row[2], torch.Tensor)
        assert float(row[2][0]) == float(i)

    # Bare scalar string
    out_s = str(tmp_path / "scalar_samples")
    optimize(
        fn=_make_scalar_sample,
        inputs=list(range(5)),
        output_dir=out_s,
        chunk_size=3,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    ds_s = StreamingDataset(out_s, shuffle=False)
    assert [ds_s[i] for i in range(5)] == [f"scalar-{i}" for i in range(5)]


def test_v2_native_flat_dict_stays_zero_overhead(tmp_path: Path) -> None:
    out = str(tmp_path / "native_flat")
    optimize(
        fn=_make_native_dict_sample,
        inputs=list(range(10)),
        output_dir=out,
        chunk_size=5,
        num_workers=2,
        format="v2",
        verbose=False,
    )
    snap = DatasetRepo(out).branch("main").snapshot()
    assert snap._root["schema"].get("pytree_spec_json", "{}") == "{}"
    ds = StreamingDataset(out, shuffle=False)
    assert len(ds) == 10
    assert sorted(r["id"] for r in ds) == list(range(10))


def test_v2_tokens_loader_dynamic_and_fixed(tmp_path: Path) -> None:
    # 1. Variable-length documents sliced into fixed block_size=8 blocks
    out_var = str(tmp_path / "var_tokens")
    optimize(
        fn=_make_var_tokens_doc,
        inputs=list(range(20)),
        output_dir=out_var,
        chunk_size=10,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    expected_total_tokens_chunk0 = sum(5 + (i % 10) for i in range(10))
    expected_total_tokens_chunk1 = sum(5 + (i % 10) for i in range(10, 20))
    expected_blocks = (expected_total_tokens_chunk0 // 8) + (expected_total_tokens_chunk1 // 8)

    ds_var = StreamingDataset(out_var, item_loader=TokensLoader(block_size=8), shuffle=False)
    assert len(ds_var) == expected_blocks
    first = ds_var[0]
    assert isinstance(first, torch.Tensor)
    assert first.shape == (8,)
    assert first.dtype == torch.int32

    dl = StreamingDataLoader(ds_var, batch_size=4, num_workers=0)
    collected = list(dl)
    assert sum(b.shape[0] for b in collected) == expected_blocks
    assert all(b.shape[1] == 8 for b in collected)

    # Also verify train_test_split works with dynamic TokensLoader!
    train_ds, val_ds = train_test_split(ds_var, splits=[0.7, 0.3], shuffle=False)
    assert len(train_ds) + len(val_ds) <= expected_blocks
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert train_ds[0].shape == (8,)

    # 2. Fixed-shape tokens matching block_size=8 (zero-copy fast path!)
    out_fix = str(tmp_path / "fixed_tokens")
    optimize(
        fn=_make_fixed_tokens_sample,
        inputs=list(range(16)),
        output_dir=out_fix,
        chunk_size=8,
        num_workers=2,
        format="v2",
        verbose=False,
    )
    ds_fix = StreamingDataset(out_fix, item_loader=TokensLoader(block_size=8), shuffle=False)
    assert len(ds_fix) == 16
    b0 = ds_fix[0]
    assert isinstance(b0, torch.Tensor)
    assert b0.shape == (8,)
    dl_fix = StreamingDataLoader(ds_fix, batch_size=4, num_workers=0)
    fix_batches = list(dl_fix)
    assert len(fix_batches) == 4
    assert all(isinstance(b, torch.Tensor) and b.shape == (4, 8) for b in fix_batches)


def test_v2_cross_worker_schema_reconciliation(tmp_path: Path) -> None:
    out = str(tmp_path / "reconcile")
    optimize(
        fn=_make_cross_worker_schema_sample,
        inputs=list(range(12)),
        output_dir=out,
        chunk_size=6,
        num_workers=2,
        keep_data_ordered=True,
        format="v2",
        verbose=False,
    )
    ds = StreamingDataset(out, shuffle=False)
    assert len(ds) == 12
    rows = sorted(ds, key=lambda r: r["id"])
    assert [r["extra"] for r in rows[:6]] == [None] * 6
    assert [r["extra"] for r in rows[6:]] == [f"val-{i}" for i in range(6, 12)]


def test_v2_compression_and_encryption_roundtrip(tmp_path: Path) -> None:
    for comp in ("zstd", "zstd:4", "lz4"):
        out = str(tmp_path / f"comp_{comp.replace(':', '_')}")
        optimize(
            fn=_make_native_dict_sample,
            inputs=list(range(10)),
            output_dir=out,
            chunk_size=5,
            compression=comp,
            compression_level="batch",
            num_workers=1,
            format="v2",
            verbose=False,
        )
        ds = StreamingDataset(out, shuffle=False)
        assert len(ds) == 10
        assert [r["id"] for r in ds] == list(range(10))

    enc = _TestPasswordEncryption(password="test-secret-api-key")
    out_enc = str(tmp_path / "encrypted")
    optimize(
        fn=_make_native_dict_sample,
        inputs=list(range(8)),
        output_dir=out_enc,
        chunk_size=4,
        encryption=enc,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    ds_enc = StreamingDataset(out_enc, encryption=enc, shuffle=False)
    assert len(ds_enc) == 8
    assert [ds_enc[i]["id"] for i in range(8)] == list(range(8))

    # Reading without the encryption key must fail!
    with pytest.raises((ValueError, RuntimeError)):
        _ = StreamingDataset(out_enc, shuffle=False)[0]


def test_v2_key_fn_append_build_keys_and_dataset_update(tmp_path: Path) -> None:
    pytest.importorskip("polars")
    out = str(tmp_path / "keyed")
    optimize(
        fn=_make_keyed_sample,
        inputs=list(range(10)),
        output_dir=out,
        chunk_size=4,
        num_workers=2,
        keep_data_ordered=True,
        key_fn=_key_of_sample,
        format="v2",
        verbose=False,
    )
    ds = StreamingDataset(out, shuffle=False)
    assert len(ds) == 10
    assert ds["sample-000"] == {"id": 0, "name": "sample-000", "score": 0.0}
    assert ds["sample-007"] == {"id": 7, "name": "sample-007", "score": 10.5}
    assert ds.get_by_key("sample-009")["id"] == 9

    # Append more keyed samples
    optimize(
        fn=_make_keyed_sample,
        inputs=list(range(10, 14)),
        output_dir=out,
        chunk_size=4,
        num_workers=1,
        mode="append",
        key_fn=_key_of_sample,
        format="v2",
        verbose=False,
    )
    ds2 = StreamingDataset(out, shuffle=False)
    assert len(ds2) == 14
    assert ds2["sample-000"]["id"] == 0
    assert ds2["sample-013"]["id"] == 13

    # Atomic MVCC dataset_update()
    with dataset_update(out) as upd:
        upd["sample-003"] = {"id": 3, "name": "sample-003", "score": 999.0}
        upd["sample-012"] = {"id": 12, "name": "sample-012", "score": -42.0}
        upd.commit()

    ds3 = StreamingDataset(out, shuffle=False)
    assert len(ds3) == 14
    assert ds3["sample-003"]["score"] == 999.0
    assert ds3["sample-012"]["score"] == -42.0
    assert ds3["sample-004"]["score"] == 6.0

    # Verify build_keys_index() on a v2 dataset created without key_fn
    out_no_keys = str(tmp_path / "no_keys")
    optimize(
        fn=_make_keyed_sample,
        inputs=list(range(6)),
        output_dir=out_no_keys,
        chunk_size=3,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    build_keys_index(out_no_keys, _key_of_sample, verbose=False)
    ds_built = StreamingDataset(out_no_keys, shuffle=False)
    assert ds_built["sample-005"]["id"] == 5


def test_v2_checkpoint_crash_and_resume(tmp_path: Path) -> None:
    out = str(tmp_path / "ckpt_v2")
    flag_path = str(tmp_path / "crash.flag")
    # Prefix so DataProcessor does not treat the sentinel path as an input data file to stage/reorder.
    inputs = [[i, f"flag:{flag_path}"] for i in range(12)]

    with pytest.raises(RuntimeError):
        optimize(
            fn=_make_flaky_sample,
            inputs=inputs,
            output_dir=out,
            chunk_size=3,
            num_workers=1,
            keep_data_ordered=True,
            reorder_files=False,
            use_checkpoint=True,
            format="v2",
            verbose=False,
        )
    assert os.path.exists(flag_path)
    assert os.path.isfile(os.path.join(out, ".checkpoints", "checkpoint-0.json"))

    # Resume cleanly — must produce all 12 items with zero duplicates and zero drops!
    optimize(
        fn=_make_flaky_sample,
        inputs=inputs,
        output_dir=out,
        chunk_size=3,
        num_workers=1,
        keep_data_ordered=True,
        reorder_files=False,
        use_checkpoint=True,
        format="v2",
        verbose=False,
    )
    ds = StreamingDataset(out, shuffle=False)
    assert len(ds) == 12
    assert sorted(r["id"] for r in ds) == list(range(12))
    assert not os.path.exists(os.path.join(out, ".checkpoints"))


def test_v2_merge_datasets_and_complete_dataset(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "part_a")
    dir_b = str(tmp_path / "part_b")
    merged = str(tmp_path / "merged")
    optimize(
        fn=_make_native_dict_sample,
        inputs=list(range(0, 6)),
        output_dir=dir_a,
        chunk_size=3,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    optimize(
        fn=_make_native_dict_sample,
        inputs=list(range(6, 12)),
        output_dir=dir_b,
        chunk_size=3,
        num_workers=1,
        format="v2",
        verbose=False,
    )
    merge_datasets([dir_a, dir_b], merged)
    ds_m = StreamingDataset(merged, shuffle=False)
    assert len(ds_m) == 12
    assert [r["id"] for r in ds_m] == list(range(12))

    # Reject mixing v1 and v2
    dir_v1 = str(tmp_path / "part_v1")
    optimize(
        fn=_make_native_dict_sample,
        inputs=list(range(4)),
        output_dir=dir_v1,
        chunk_size=2,
        num_workers=1,
        format="v1",
        verbose=False,
    )
    with pytest.raises(ValueError, match="Cannot merge v1 and LDV2"):
        merge_datasets([dir_a, dir_v1], str(tmp_path / "mixed_out"))

    # complete_dataset() finishes an uncommitted staged LDV2 run (and multi-node staging)
    staged = str(tmp_path / "staged_multinode")
    os.makedirs(staged, exist_ok=True)
    for node_r in (0, 1):
        sink = V2ChunkSink(
            cache_dir=staged,
            output_dir=Dir(path=staged),
            rank=node_r,
            node_rank=node_r,
            chunk_size=3,
            chunk_bytes=None,
            run_id="multinode",
        )
        for j in range(3):
            idx = node_r * 3 + j
            sink._add_item(j, {"id": idx, "text": f"n{node_r}-{j}"})
        sink.done()
        mark_v2_node_ready(output_dir=Dir(path=staged), node_rank=node_r, run_id="multinode")

    assert not is_complete_dataset(staged)
    complete_dataset(staged)
    assert is_complete_dataset(staged)
    ds_s = StreamingDataset(staged, shuffle=False)
    assert len(ds_s) == 6
    assert [r["id"] for r in ds_s] == list(range(6))
