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

"""High-throughput tar and small-file ingestion into LitData `.bin` chunks + `index.json`.

Uses the optional GIL-free Rust writer (`_litdata_rs`) when installed and enabled via
`LITDATA_USE_RUST`, falling back cleanly to pure-Python `BinaryWriter` otherwise.
Both paths produce byte-compatible `.bin` chunks (classic or `LDFZ01` batch-framed zstd)
and a valid `index.json` readable directly by `StreamingDataset`.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from litdata._rust import get_rust_module
from litdata.constants import _INDEX_FILENAME
from litdata.streaming.writer import BinaryWriter
from litdata.utilities._pytree import tree_flatten, treespec_dumps

IngestSchemaName = Literal["key_bytes", "bytes"]


def _data_spec_for_schema(schema: IngestSchemaName) -> str:
    if schema == "key_bytes":
        _, spec = tree_flatten({"data": b"", "key": ""})
        return treespec_dumps(spec)
    if schema == "bytes":
        _, spec = tree_flatten(b"")
        return treespec_dumps(spec)
    raise ValueError(f"Unsupported schema {schema!r}; expected 'key_bytes' or 'bytes'.")


def _write_index_json(
    output_dir: str | Path,
    chunks: list[dict[str, Any]],
    *,
    data_format: list[str],
    schema: IngestSchemaName,
    chunk_bytes: int | None,
    chunk_size: int | None,
    compression: str | None,
    compression_level: str | None,
    compression_batch_size: int | None,
) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    index_data = {
        "chunks": chunks,
        "config": {
            "compression": compression,
            "compression_level": compression_level,
            "compression_batch_size": compression_batch_size,
            "ipc_compression": None,
            "chunk_size": chunk_size,
            "chunk_bytes": chunk_bytes,
            "data_format": data_format,
            "data_spec": _data_spec_for_schema(schema),
            "types": None,
            "encryption": None,
            "item_loader": "PyTreeLoader",
        },
        "updated_at": str(0.0),
    }
    index_file = out_path / _INDEX_FILENAME
    with open(index_file, "w", encoding="utf-8") as f:
        json.dump(index_data, f)
    return index_file


def _read_tar_python(tar_path: str) -> list[tuple[str, bytes]]:
    """Pure-Python fallback reader for `.tar`, `.tar.gz`/`.tgz`, and `.tar.zst`/`.tzst`."""
    entries: list[tuple[str, bytes]] = []
    with open(tar_path, "rb") as raw_f:
        magic = raw_f.read(4)
    lower = tar_path.lower()
    is_zstd = magic == b"\x28\xb5\x2f\xfd" or lower.endswith((".zst", ".tzst"))
    if is_zstd:
        import sys

        if sys.version_info >= (3, 14):
            from compression import zstd as zstd_mod  # type: ignore[import-not-found]

            raw_bytes = zstd_mod.decompress(Path(tar_path).read_bytes())
        else:
            import zstd as zstd_mod

            raw_bytes = zstd_mod.decompress(Path(tar_path).read_bytes())
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                extracted = tf.extractfile(member)
                if extracted is not None:
                    entries.append((member.name, extracted.read()))
        return entries

    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            extracted = tf.extractfile(member)
            if extracted is not None:
                entries.append((member.name, extracted.read()))
    return entries


def _write_items_python(
    items: list[tuple[str, bytes]],
    output_dir: str | Path,
    *,
    chunk_bytes: int,
    chunk_size: int | None,
    compression: str | None,
    compression_batch_size: int,
    schema: IngestSchemaName,
) -> dict[str, Any]:
    out_dir = str(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    writer = BinaryWriter(
        out_dir,
        chunk_bytes=chunk_bytes if chunk_size is None else None,
        chunk_size=chunk_size,
        compression=compression,
        compression_level="batch" if compression else "chunk",
        compression_batch_size=compression_batch_size,
    )
    for idx, (key, payload) in enumerate(items):
        if schema == "key_bytes":
            writer[idx] = {"data": payload, "key": key}
        else:
            writer[idx] = payload
    chunks = writer.done()
    return {
        "chunks": chunks,
        "index_path": str(Path(out_dir) / _INDEX_FILENAME),
        "backend": "python",
    }


def ingest_tar_to_chunks(
    tar_paths: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    *,
    chunk_bytes: int = 64 * 1024 * 1024,
    chunk_size: int | None = None,
    compression: str | None = None,
    compression_batch_size: int = 256,
    schema: IngestSchemaName = "key_bytes",
    rank: int = 0,
) -> dict[str, Any]:
    """Ingest one or more `.tar`/`.tar.gz`/`.tar.zst` archives into LitData chunks + `index.json`.

    Uses Rust (`_litdata_rs.write_chunks_from_tar`) when available and enabled, otherwise
    falls back cleanly to pure-Python `BinaryWriter`.
    """
    paths = [str(tar_paths)] if isinstance(tar_paths, (str, Path)) else [str(p) for p in tar_paths]
    out_dir = str(output_dir)

    rs = get_rust_module()
    if rs is not None:
        meta = rs.write_chunks_from_tar(
            paths,
            out_dir,
            chunk_bytes=int(chunk_bytes),
            chunk_size=int(chunk_size) if chunk_size is not None else None,
            compression=compression,
            compression_batch_size=int(compression_batch_size),
            schema=schema,
            rank=int(rank),
        )
        index_path = _write_index_json(
            out_dir,
            meta["chunks"],
            data_format=meta["data_format"],
            schema=schema,
            chunk_bytes=int(chunk_bytes) if chunk_size is None else None,
            chunk_size=int(chunk_size) if chunk_size is not None else None,
            compression=meta["compression"],
            compression_level=meta["compression_level"],
            compression_batch_size=meta["compression_batch_size"],
        )
        return {
            "chunks": meta["chunks"],
            "index_path": str(index_path),
            "backend": "rust",
        }

    all_entries: list[tuple[str, bytes]] = []
    for tp in paths:
        all_entries.extend(_read_tar_python(tp))
    return _write_items_python(
        all_entries,
        out_dir,
        chunk_bytes=chunk_bytes,
        chunk_size=chunk_size,
        compression=compression,
        compression_batch_size=compression_batch_size,
        schema=schema,
    )


def ingest_files_to_chunks(
    file_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    keys: Sequence[str] | None = None,
    chunk_bytes: int = 64 * 1024 * 1024,
    chunk_size: int | None = None,
    compression: str | None = None,
    compression_batch_size: int = 256,
    schema: IngestSchemaName = "key_bytes",
    rank: int = 0,
) -> dict[str, Any]:
    """Ingest a sequence of small local files into LitData `.bin` chunks + `index.json`.

    Uses Rust (`_litdata_rs.write_chunks_from_files`) when available and enabled, otherwise
    falls back cleanly to pure-Python `BinaryWriter`.
    """
    paths = [str(p) for p in file_paths]
    key_list = [str(k) for k in keys] if keys is not None else None
    out_dir = str(output_dir)

    rs = get_rust_module()
    if rs is not None:
        meta = rs.write_chunks_from_files(
            paths,
            out_dir,
            keys=key_list,
            chunk_bytes=int(chunk_bytes),
            chunk_size=int(chunk_size) if chunk_size is not None else None,
            compression=compression,
            compression_batch_size=int(compression_batch_size),
            schema=schema,
            rank=int(rank),
        )
        index_path = _write_index_json(
            out_dir,
            meta["chunks"],
            data_format=meta["data_format"],
            schema=schema,
            chunk_bytes=int(chunk_bytes) if chunk_size is None else None,
            chunk_size=int(chunk_size) if chunk_size is not None else None,
            compression=meta["compression"],
            compression_level=meta["compression_level"],
            compression_batch_size=meta["compression_batch_size"],
        )
        return {
            "chunks": meta["chunks"],
            "index_path": str(index_path),
            "backend": "rust",
        }

    items: list[tuple[str, bytes]] = []
    for i, p in enumerate(paths):
        key = key_list[i] if key_list is not None else os.path.basename(p)
        with open(p, "rb") as f:
            items.append((key, f.read()))
    return _write_items_python(
        items,
        out_dir,
        chunk_bytes=chunk_bytes,
        chunk_size=chunk_size,
        compression=compression,
        compression_batch_size=compression_batch_size,
        schema=schema,
    )
