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

import importlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from litdata._rust import get_rust_module
from litdata.constants import _INDEX_FILENAME
from litdata.streaming.writer import BinaryWriter
from litdata.utilities._pytree import tree_flatten, treespec_dumps

IngestSchemaName = Literal["key_bytes", "bytes"]

_DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024


def _data_format_for_schema(schema: IngestSchemaName) -> list[str]:
    if schema == "key_bytes":
        return ["bytes", "str"]
    if schema == "bytes":
        return ["bytes"]
    raise ValueError(f"Unsupported schema {schema!r}; expected 'key_bytes' or 'bytes'.")


def _data_spec_for_schema(schema: IngestSchemaName) -> str:
    if schema == "key_bytes":
        _, spec = tree_flatten({"data": b"", "key": ""})
        return treespec_dumps(spec)
    if schema == "bytes":
        _, spec = tree_flatten(b"")
        return treespec_dumps(spec)
    raise ValueError(f"Unsupported schema {schema!r}; expected 'key_bytes' or 'bytes'.")


def _validate_ingest_args(
    *,
    chunk_bytes: int | None,
    chunk_size: int | None,
    compression: str | None,
    compression_batch_size: int,
    schema: IngestSchemaName,
    rank: int,
) -> tuple[int, int | None]:
    _data_format_for_schema(schema)
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")
    if chunk_size is not None and int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if chunk_bytes is not None and int(chunk_bytes) < 1:
        raise ValueError(f"chunk_bytes must be >= 1, got {chunk_bytes}")
    if compression is not None:
        if int(compression_batch_size) < 1:
            raise ValueError(f"compression_batch_size must be >= 1, got {compression_batch_size}")
        spec = compression.lower()
        if spec != "zstd":
            if not spec.startswith("zstd:"):
                raise ValueError(f"Unsupported compression {compression!r}; expected None, 'zstd', or 'zstd:<1..=22>'.")
            try:
                lvl = int(spec.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid zstd compression level in {compression!r}") from exc
            if not (1 <= lvl <= 22):
                raise ValueError(f"zstd compression level {lvl} out of supported range [1, 22].")
    if chunk_size is not None:
        # When chunk_size is specified, disable the default 64 MiB byte cap so Rust & Python match.
        return 0, int(chunk_size)
    return int(_DEFAULT_CHUNK_BYTES if chunk_bytes is None else chunk_bytes), None


def _validate_tar_member_name(name: str) -> None:
    if not name:
        raise ValueError("tar entry has empty member name")
    if "\x00" in name:
        raise ValueError(f"tar entry contains NUL byte: {name!r}")
    if name.startswith(("/", "\\")):
        raise ValueError(f"tar entry has absolute path (disallowed): {name!r}")
    if len(name) >= 2 and name[0].isascii() and name[0].isalpha() and name[1] == ":":
        raise ValueError(f"tar entry has Windows drive prefix (disallowed): {name!r}")
    for seg in name.replace("\\", "/").split("/"):
        if seg == "..":
            raise ValueError(f"tar entry contains path traversal '..' (disallowed): {name!r}")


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
        "updated_at": str(time.time()),
    }
    index_file = out_path / _INDEX_FILENAME
    fd, tmp_name = tempfile.mkstemp(prefix=".index.", suffix=".tmp", dir=str(out_path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(index_data, f)
        os.replace(tmp_name, index_file)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return index_file


def _read_tar_python(tar_path: str) -> list[tuple[str, bytes]]:
    """Pure-Python fallback reader for `.tar`, `.tar.gz`/`.tgz`, and `.tar.zst`/`.tzst`."""
    entries: list[tuple[str, bytes]] = []
    with open(tar_path, "rb") as raw_f:
        magic = raw_f.read(4)
    lower = tar_path.lower()
    is_zstd = magic == b"\x28\xb5\x2f\xfd" or lower.endswith((".zst", ".tzst"))

    def _drain(tf: tarfile.TarFile) -> None:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
            _validate_tar_member_name(name)
            extracted = tf.extractfile(member)
            if extracted is not None:
                entries.append((name, extracted.read()))

    if is_zstd:
        zstd_mod = importlib.import_module("compression.zstd" if sys.version_info >= (3, 14) else "zstd")
        raw_bytes = zstd_mod.decompress(Path(tar_path).read_bytes())
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:", encoding="utf-8", errors="replace") as tf:
            _drain(tf)
        return entries

    with tarfile.open(tar_path, mode="r:*", encoding="utf-8", errors="replace") as tf:
        _drain(tf)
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
    rank: int,
) -> dict[str, Any]:
    out_dir = str(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    if not items:
        index_path = _write_index_json(
            out_dir,
            [],
            data_format=_data_format_for_schema(schema),
            schema=schema,
            chunk_bytes=chunk_bytes if chunk_size is None else None,
            chunk_size=chunk_size,
            compression=compression,
            compression_level="batch" if compression else None,
            compression_batch_size=compression_batch_size if compression else None,
        )
        return {
            "chunks": [],
            "index_path": str(index_path),
            "backend": "python",
        }

    writer = BinaryWriter(
        out_dir,
        chunk_bytes=chunk_bytes if chunk_size is None else None,
        chunk_size=chunk_size,
        compression=compression,
        compression_level="batch" if compression else "chunk",
        compression_batch_size=compression_batch_size,
    )
    writer._rank = int(rank)
    for idx, (key, payload) in enumerate(items):
        if schema == "key_bytes":
            writer[idx] = {"data": payload, "key": key}
        else:
            writer[idx] = payload
    writer.done()
    writer._merge_no_wait()
    return {
        "chunks": list(writer._chunks_info),
        "index_path": str(Path(out_dir) / _INDEX_FILENAME),
        "backend": "python",
    }


def ingest_tar_to_chunks(
    tar_paths: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    *,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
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
    eff_chunk_bytes, eff_chunk_size = _validate_ingest_args(
        chunk_bytes=chunk_bytes,
        chunk_size=chunk_size,
        compression=compression,
        compression_batch_size=compression_batch_size,
        schema=schema,
        rank=rank,
    )
    paths = [str(tar_paths)] if isinstance(tar_paths, (str, Path)) else [str(p) for p in tar_paths]
    out_dir = str(output_dir)

    rs = get_rust_module()
    if rs is not None:
        meta = rs.write_chunks_from_tar(
            paths,
            out_dir,
            chunk_bytes=eff_chunk_bytes,
            chunk_size=eff_chunk_size,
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
            chunk_bytes=eff_chunk_bytes if eff_chunk_size is None else None,
            chunk_size=eff_chunk_size,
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
        chunk_bytes=eff_chunk_bytes,
        chunk_size=eff_chunk_size,
        compression=compression,
        compression_batch_size=int(compression_batch_size),
        schema=schema,
        rank=int(rank),
    )


def ingest_files_to_chunks(
    file_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    keys: Sequence[str] | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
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
    eff_chunk_bytes, eff_chunk_size = _validate_ingest_args(
        chunk_bytes=chunk_bytes,
        chunk_size=chunk_size,
        compression=compression,
        compression_batch_size=compression_batch_size,
        schema=schema,
        rank=rank,
    )
    paths = [str(p) for p in file_paths]
    key_list = [str(k) for k in keys] if keys is not None else None
    if key_list is not None and len(key_list) != len(paths):
        raise ValueError(f"keys length ({len(key_list)}) != file_paths length ({len(paths)})")
    out_dir = str(output_dir)

    rs = get_rust_module()
    if rs is not None:
        meta = rs.write_chunks_from_files(
            paths,
            out_dir,
            keys=key_list,
            chunk_bytes=eff_chunk_bytes,
            chunk_size=eff_chunk_size,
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
            chunk_bytes=eff_chunk_bytes if eff_chunk_size is None else None,
            chunk_size=eff_chunk_size,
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
        chunk_bytes=eff_chunk_bytes,
        chunk_size=eff_chunk_size,
        compression=compression,
        compression_batch_size=int(compression_batch_size),
        schema=schema,
        rank=int(rank),
    )
