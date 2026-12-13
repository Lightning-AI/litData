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

"""Node-local mmap-backed binary catalog for ``index.json`` chunk metadata.

Compiling ``index.json`` once per node into a compact read-only binary file lets
every rank and worker on the machine share the same OS page-cache pages instead
of each process independently parsing JSON and retaining millions of Python
``dict`` objects in RAM.

Binary files are stored in a node-local runtime directory (outside the dataset
and cache directories, so read-only mounts work and ``os.listdir(cache_dir)`` is
never polluted) and are keyed by the realpath + stat fingerprint of
``index.json``, so edits or appends invalidate automatically.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mmap
import operator
import os
import stat
import struct
import tempfile
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import suppress
from copy import deepcopy
from typing import Any, overload

import numpy as np

from litdata.constants import _INDEX_FILENAME
from litdata.utilities._pytree import treespec_loads
from litdata.utilities.dataset_utilities import load_index_file

logger = logging.getLogger("litdata.streaming.catalog")

_CATALOG_MAGIC = b"LDCAT001"
_CATALOG_VERSION = 1
_HEADER_STRUCT = struct.Struct("<8sIIQQQQQQQQQQ")
_HEADER_SIZE = _HEADER_STRUCT.size  # 96 bytes (8-byte aligned)

_FLAG_HAS_ANY_DIM = 1 << 0
_FLAG_HAS_EXTRAS = 1 << 1

_KEY_FILENAME = 1 << 0
_KEY_CHUNK_BYTES = 1 << 1
_KEY_CHUNK_SIZE = 1 << 2
_KEY_DIM = 1 << 3
_NONE_CHUNK_BYTES = 1 << 4
_NONE_CHUNK_SIZE = 1 << 5
_NONE_DIM = 1 << 6
_STANDARD_KEYS = frozenset({"filename", "chunk_bytes", "chunk_size", "dim"})

_NONE_SENTINEL = -1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1

_CATALOG_CACHE_MAX_ENTRIES = 16
_CATALOG_CACHE_LOCK = threading.Lock()
_CATALOG_CACHE: OrderedDict[
    tuple[str, int, int, int, int, int],
    tuple[_MmapShardCatalogBacking, dict[str, Any], Any],
] = OrderedDict()
_LIVE_BACKINGS: weakref.WeakSet[_MmapShardCatalogBacking] = weakref.WeakSet()


def _align8(n: int) -> int:
    return (n + 7) & ~7


def mmap_catalog_enabled() -> bool:
    """Return True unless explicitly disabled via ``LITDATA_MMAP_CATALOG=0``."""
    raw = os.environ.get("LITDATA_MMAP_CATALOG", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_runtime_dir() -> str:
    """Return (and create) the node-local runtime directory for mmap metadata files.

    Stored outside ``cache_dir``/``input_dir`` so read-only dataset directories
    work seamlessly and directory scans/copies never see runtime artifacts.
    """
    override = os.environ.get("LITDATA_RUNTIME_DIR", "").strip()
    if override:
        base = os.path.abspath(override)
    else:
        if hasattr(os, "geteuid"):
            user_tag = str(os.geteuid())
        elif hasattr(os, "getuid"):
            user_tag = str(os.getuid())
        else:
            user_tag = os.environ.get("USERNAME", "user")
            user_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in user_tag) or "user"
        base = os.path.join(tempfile.gettempdir(), f"litdata-runtime-{user_tag}")

    os.makedirs(base, mode=0o700, exist_ok=True)
    if os.name != "nt" and not override:
        # Verify the directory is a real directory owned by the current effective user
        # (defends against symlink / pre-creation tampering in shared /tmp on multi-user hosts).
        # Never chmod a user-supplied LITDATA_RUNTIME_DIR (e.g. /tmp or a shared dir).
        euid = os.geteuid() if hasattr(os, "geteuid") else (os.getuid() if hasattr(os, "getuid") else None)
        if euid is not None:
            st = os.lstat(base)
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != euid:
                raise PermissionError(f"Refusing to use untrusted runtime directory: {base}")
        if hasattr(os, "chmod"):
            with suppress(OSError):
                os.chmod(base, 0o700)
    return base


def _index_stat_key(cache_dir: str) -> tuple[str, int, int, int, int, int] | None:
    index_path = os.path.join(cache_dir, _INDEX_FILENAME)
    try:
        st = os.stat(index_path)
    except OSError:
        return None
    real_dir = os.path.realpath(cache_dir)
    return (real_dir, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _catalog_filepath_for_key(stat_key: tuple[str, int, int, int, int, int]) -> str:
    digest = hashlib.sha256(
        f"v{_CATALOG_VERSION}|{stat_key[0]}|{stat_key[1]}|{stat_key[2]}|{stat_key[3]}|{stat_key[4]}|{stat_key[5]}".encode()
    ).hexdigest()[:32]
    return os.path.join(get_runtime_dir(), f"catalog-{digest}.ldcat")


def _close_mmap_and_fd(mm: mmap.mmap | None, fd: int | None) -> None:
    if mm is not None:
        with suppress(Exception):
            mm.close()
    if fd is not None:
        with suppress(OSError):
            os.close(fd)


def _as_i64(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Unsupported non-integer {field_name!r} value in index.json: {val!r}")
    if val < _I64_MIN or val > _I64_MAX:
        raise ValueError(f"Out-of-range int64 {field_name!r} value in index.json: {val}")
    return val


def _compile_catalog_bytes(chunks: Sequence[Mapping[str, Any]], raw_cfg: Mapping[str, Any]) -> bytes:
    """Serialize ``chunks`` and ``raw_cfg`` into the ``LDCAT001`` binary format."""
    n = len(chunks)
    config_bytes = json.dumps(raw_cfg, separators=(",", ":")).encode("utf-8")

    chunk_bytes_arr = np.full(n, _NONE_SENTINEL, dtype="<i8")
    chunk_size_arr = np.full(n, _NONE_SENTINEL, dtype="<i8")
    prefix_items_arr = np.zeros(n + 1, dtype="<u8")
    dim_arr = np.full(n, _NONE_SENTINEL, dtype="<i8")
    name_offsets_arr = np.zeros(n + 1, dtype="<u8")
    key_mask_arr = np.zeros(n, dtype=np.uint8)

    name_parts: list[bytes] = []
    extra_parts: list[bytes] = []
    extra_offsets_list: list[int] = [0]
    has_any_dim = False
    has_extras = False
    total_chunk_bytes = 0
    running_items = 0
    name_cursor = 0
    extra_cursor = 0

    for i, ch in enumerate(chunks):
        mask = 0
        if "filename" in ch:
            mask |= _KEY_FILENAME
            raw_name = str(ch["filename"]).encode("utf-8")
            name_parts.append(raw_name)
            name_cursor += len(raw_name)
        name_offsets_arr[i + 1] = name_cursor

        if "chunk_bytes" in ch:
            mask |= _KEY_CHUNK_BYTES
            cb = ch["chunk_bytes"]
            if cb is None:
                mask |= _NONE_CHUNK_BYTES
            else:
                cb_int = _as_i64(cb, "chunk_bytes")
                chunk_bytes_arr[i] = cb_int
                if cb_int > 0:
                    total_chunk_bytes += cb_int
        else:
            mask |= _NONE_CHUNK_BYTES

        if "chunk_size" in ch:
            mask |= _KEY_CHUNK_SIZE
            cs = ch["chunk_size"]
            if cs is None:
                mask |= _NONE_CHUNK_SIZE
            else:
                cs_int = _as_i64(cs, "chunk_size")
                chunk_size_arr[i] = cs_int
                if cs_int > 0:
                    running_items += cs_int
        else:
            mask |= _NONE_CHUNK_SIZE
        if running_items > _U64_MAX:
            raise ValueError(f"total_items overflow uint64: {running_items}")
        prefix_items_arr[i + 1] = running_items

        if "dim" in ch:
            mask |= _KEY_DIM
            dim_val = ch["dim"]
            if dim_val is None:
                mask |= _NONE_DIM
            else:
                dim_arr[i] = _as_i64(dim_val, "dim")
                has_any_dim = True
        else:
            mask |= _NONE_DIM

        key_mask_arr[i] = mask

        if len(ch) > 4 or any(k not in _STANDARD_KEYS for k in ch):
            extras = {k: v for k, v in ch.items() if k not in _STANDARD_KEYS}
            if extras:
                has_extras = True
                eb = json.dumps(extras, separators=(",", ":")).encode("utf-8")
                extra_parts.append(eb)
                extra_cursor += len(eb)
        extra_offsets_list.append(extra_cursor)

    if total_chunk_bytes > _U64_MAX:
        raise ValueError(f"total_chunk_bytes overflow uint64: {total_chunk_bytes}")

    strings_bytes = b"".join(name_parts)
    extras_bytes = b"".join(extra_parts) if has_extras else b""

    flags = 0
    if has_any_dim:
        flags |= _FLAG_HAS_ANY_DIM
    if has_extras:
        flags |= _FLAG_HAS_EXTRAS

    config_offset = _HEADER_SIZE
    arrays_offset = _align8(config_offset + len(config_bytes))

    # Build contiguous aligned array payload.
    arrays_chunks: list[bytes] = [
        chunk_bytes_arr.tobytes(),
        chunk_size_arr.tobytes(),
        prefix_items_arr.tobytes(),
        dim_arr.tobytes(),
        name_offsets_arr.tobytes(),
    ]
    if has_extras:
        extra_offsets_arr = np.asarray(extra_offsets_list, dtype="<u8")
        arrays_chunks.append(extra_offsets_arr.tobytes())
    arrays_chunks.append(key_mask_arr.tobytes())
    arrays_blob = b"".join(arrays_chunks)

    strings_offset = _align8(arrays_offset + len(arrays_blob))
    extras_offset = _align8(strings_offset + len(strings_bytes))
    total_size = max(_HEADER_SIZE, extras_offset + len(extras_bytes))

    header = _HEADER_STRUCT.pack(
        _CATALOG_MAGIC,
        _CATALOG_VERSION,
        flags,
        n,
        total_chunk_bytes,
        running_items,
        config_offset,
        len(config_bytes),
        arrays_offset,
        strings_offset,
        len(strings_bytes),
        extras_offset,
        len(extras_bytes),
    )

    out = bytearray(total_size)
    out[0:_HEADER_SIZE] = header
    out[config_offset : config_offset + len(config_bytes)] = config_bytes
    out[arrays_offset : arrays_offset + len(arrays_blob)] = arrays_blob
    out[strings_offset : strings_offset + len(strings_bytes)] = strings_bytes
    if extras_bytes:
        out[extras_offset : extras_offset + len(extras_bytes)] = extras_bytes
    return bytes(out)


def _has_valid_catalog_magic(catalog_path: str) -> bool:
    try:
        if os.path.getsize(catalog_path) < _HEADER_SIZE:
            return False
        with open(catalog_path, "rb") as f:
            return f.read(len(_CATALOG_MAGIC)) == _CATALOG_MAGIC
    except OSError:
        return False


def _write_catalog_atomic(catalog_path: str, payload: bytes) -> None:
    """Write ``payload`` to ``catalog_path`` via unique temp file + atomic replace."""
    directory = os.path.dirname(catalog_path)
    os.makedirs(directory, exist_ok=True)
    # On Windows, replacing an already-mapped target published by a racing process
    # raises PermissionError and can briefly block concurrent os.open() readers.
    # Because catalog_path is content-addressed by the full index.json stat key,
    # an existing file with a valid magic header already holds identical immutable bytes.
    if os.name == "nt" and _has_valid_catalog_magic(catalog_path):
        return
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=directory,
            prefix=f"{os.path.basename(catalog_path)}.tmp.",
            delete=False,
        ) as f:
            tmp_path = f.name
            f.write(payload)
            f.flush()
        try:
            if os.name == "nt":
                os.rename(tmp_path, catalog_path)
            else:
                os.replace(tmp_path, catalog_path)
            tmp_path = None
        except OSError:
            if os.name == "nt" and tmp_path is not None:
                src_tmp = tmp_path
                for attempt in range(10):
                    if _has_valid_catalog_magic(catalog_path):
                        return
                    time.sleep(0.02 * (attempt + 1))
                    try:
                        os.rename(src_tmp, catalog_path)
                        tmp_path = None
                        return
                    except OSError:
                        pass
            if _has_valid_catalog_magic(catalog_path):
                return
            raise
    finally:
        if tmp_path is not None:
            for attempt in range(5 if os.name == "nt" else 1):
                try:
                    os.remove(tmp_path)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    if os.name == "nt" and attempt + 1 < 5:
                        time.sleep(0.02 * (attempt + 1))


class _MmapShardCatalogBacking:
    """Read-only mmap backing shared across views, threads, and processes on a node."""

    def __init__(self, catalog_path: str) -> None:
        self.catalog_path = catalog_path
        fd: int | None = None
        last_err: OSError | None = None
        attempts = 12 if os.name == "nt" else 1
        for attempt in range(attempts):
            try:
                fd = os.open(catalog_path, os.O_RDONLY)
                break
            except (PermissionError, FileNotFoundError) as exc:
                last_err = exc
                if attempt + 1 < attempts:
                    time.sleep(0.02 * (attempt + 1))
        if fd is None:
            assert last_err is not None
            raise last_err
        mm: mmap.mmap | None = None
        try:
            file_size = os.fstat(fd).st_size
            if file_size < _HEADER_SIZE:
                raise ValueError(f"Corrupt shard catalog {catalog_path}: size {file_size} < {_HEADER_SIZE}")
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            if os.name != "nt":
                # On POSIX, closing the file descriptor after mmap() keeps the mapping
                # alive without holding an idle FD (avoids EMFILE and fork FD inheritance).
                os.close(fd)
                fd = None
            (
                magic,
                version,
                flags,
                n_chunks,
                total_chunk_bytes,
                total_items,
                config_offset,
                config_len,
                arrays_offset,
                strings_offset,
                strings_len,
                extras_offset,
                extras_len,
            ) = _HEADER_STRUCT.unpack_from(mm, 0)
            if magic != _CATALOG_MAGIC or version != _CATALOG_VERSION:
                raise ValueError(f"Invalid shard catalog header in {catalog_path}: magic={magic!r}, version={version}")
            if (
                config_offset < _HEADER_SIZE
                or arrays_offset < _HEADER_SIZE
                or strings_offset < _HEADER_SIZE
                or extras_offset < _HEADER_SIZE
                or config_offset + config_len > file_size
                or strings_offset + strings_len > file_size
                or extras_offset + extras_len > file_size
            ):
                raise ValueError(f"Truncated shard catalog {catalog_path}")

            self._fd: int | None = fd
            self._mm: mmap.mmap | None = mm
            self.n_chunks = int(n_chunks)
            self.total_chunk_bytes = int(total_chunk_bytes)
            self.total_items = int(total_items)
            self.has_any_dim = bool(flags & _FLAG_HAS_ANY_DIM)
            self.has_extras = bool(flags & _FLAG_HAS_EXTRAS)

            self.raw_config: dict[str, Any] = json.loads(mm[config_offset : config_offset + config_len].decode("utf-8"))

            off = int(arrays_offset)
            n = self.n_chunks

            self._chunk_bytes = np.frombuffer(mm, dtype="<i8", count=n, offset=off)
            off += n * 8
            self._chunk_size = np.frombuffer(mm, dtype="<i8", count=n, offset=off)
            off += n * 8
            self._prefix_items = np.frombuffer(mm, dtype="<u8", count=n + 1, offset=off)
            off += (n + 1) * 8
            self._dim = np.frombuffer(mm, dtype="<i8", count=n, offset=off)
            off += n * 8
            self._name_offsets = np.frombuffer(mm, dtype="<u8", count=n + 1, offset=off)
            off += (n + 1) * 8
            if self.has_extras:
                self._extra_offsets: np.ndarray | None = np.frombuffer(mm, dtype="<u8", count=n + 1, offset=off)
                off += (n + 1) * 8
            else:
                self._extra_offsets = None
            self._key_mask = np.frombuffer(mm, dtype=np.uint8, count=n, offset=off)

            if int(self._name_offsets[n]) > strings_len:
                raise ValueError(f"Corrupt name offsets in shard catalog {catalog_path}")
            if self._extra_offsets is not None and int(self._extra_offsets[n]) > extras_len:
                raise ValueError(f"Corrupt extra offsets in shard catalog {catalog_path}")

            self._strings_offset = int(strings_offset)
            self._extras_offset = int(extras_offset)
            self._filename_index_lock = threading.Lock()
            self._filename_to_idx: dict[str, int] | None = None
            self._extras_cache_lock = threading.Lock()
            self._extras_cache: OrderedDict[int, dict[str, Any] | None] = OrderedDict()
            self._closed = False
            self._finalizer = weakref.finalize(self, _close_mmap_and_fd, mm, fd)
            _LIVE_BACKINGS.add(self)
        except Exception:
            _close_mmap_and_fd(mm, fd)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Release NumPy buffer views before closing mmap so BufferError is never raised.
        self._chunk_bytes = np.empty(0, dtype="<i8")
        self._chunk_size = np.empty(0, dtype="<i8")
        self._prefix_items = np.empty(0, dtype="<u8")
        self._dim = np.empty(0, dtype="<i8")
        self._name_offsets = np.empty(0, dtype="<u8")
        self._extra_offsets = None
        self._key_mask = np.empty(0, dtype=np.uint8)
        self._mm = None
        self._fd = None
        self._finalizer()

    def filename(self, index: int) -> str:
        if index < 0 or index >= self.n_chunks:
            raise IndexError(f"ShardCatalog backing index out of range: {index}")
        assert self._mm is not None
        start = self._strings_offset + int(self._name_offsets[index])
        end = self._strings_offset + int(self._name_offsets[index + 1])
        return self._mm[start:end].decode("utf-8")

    def chunk_bytes(self, index: int) -> int | None:
        if index < 0 or index >= self.n_chunks:
            raise IndexError(f"ShardCatalog backing index out of range: {index}")
        if int(self._key_mask[index]) & _NONE_CHUNK_BYTES:
            return None
        return int(self._chunk_bytes[index])

    def chunk_size(self, index: int) -> int | None:
        if index < 0 or index >= self.n_chunks:
            raise IndexError(f"ShardCatalog backing index out of range: {index}")
        if int(self._key_mask[index]) & _NONE_CHUNK_SIZE:
            return None
        return int(self._chunk_size[index])

    def dim(self, index: int) -> int | None:
        if index < 0 or index >= self.n_chunks:
            raise IndexError(f"ShardCatalog backing index out of range: {index}")
        if int(self._key_mask[index]) & _NONE_DIM:
            return None
        return int(self._dim[index])

    def extras(self, index: int) -> dict[str, Any] | None:
        if index < 0 or index >= self.n_chunks:
            raise IndexError(f"ShardCatalog backing index out of range: {index}")
        if self._extra_offsets is None:
            return None
        start_rel = int(self._extra_offsets[index])
        end_rel = int(self._extra_offsets[index + 1])
        if start_rel == end_rel:
            return None
        with self._extras_cache_lock:
            cached = self._extras_cache.get(index)
            if cached is not None:
                self._extras_cache.move_to_end(index)
                return cached
        assert self._mm is not None
        start = self._extras_offset + start_rel
        end = self._extras_offset + end_rel
        parsed: dict[str, Any] = json.loads(self._mm[start:end].decode("utf-8"))
        with self._extras_cache_lock:
            self._extras_cache[index] = parsed
            self._extras_cache.move_to_end(index)
            while len(self._extras_cache) > 16:
                self._extras_cache.popitem(last=False)
        return parsed

    def record_to_dict(self, index: int) -> dict[str, Any]:
        mask = int(self._key_mask[index])
        out: dict[str, Any] = {}
        if mask & _KEY_CHUNK_BYTES:
            out["chunk_bytes"] = self.chunk_bytes(index)
        if mask & _KEY_CHUNK_SIZE:
            out["chunk_size"] = self.chunk_size(index)
        if mask & _KEY_DIM:
            out["dim"] = self.dim(index)
        if mask & _KEY_FILENAME:
            out["filename"] = self.filename(index)
        ext = self.extras(index)
        if ext:
            out.update(deepcopy(ext))
        return out

    def find_filename(self, name: str) -> int | None:
        idx_map = self._filename_to_idx
        if idx_map is None:
            with self._filename_index_lock:
                idx_map = self._filename_to_idx
                if idx_map is None:
                    idx_map = {self.filename(i): i for i in range(self.n_chunks)}
                    self._filename_to_idx = idx_map
        return idx_map.get(name)


class _ChunkRecord(MutableMapping[str, Any]):
    """Lightweight read-through view of one chunk entry with copy-on-write mutation isolation."""

    __slots__ = ("_catalog", "_local_idx", "_orig_idx")

    def __init__(self, catalog: ShardCatalog, local_idx: int, orig_idx: int) -> None:
        self._catalog = catalog
        self._local_idx = local_idx
        self._orig_idx = orig_idx

    def _override(self) -> dict[str, Any] | None:
        ov = self._catalog._overrides
        return ov.get(self._local_idx) if ov is not None else None

    def _materialize(self) -> dict[str, Any]:
        ov = self._override()
        if ov is not None:
            return ov
        return self._catalog._backing.record_to_dict(self._orig_idx)

    def _ensure_override(self) -> dict[str, Any]:
        if self._catalog._overrides is None:
            self._catalog._overrides = {}
        d = self._catalog._overrides.get(self._local_idx)
        if d is None:
            d = self._catalog._backing.record_to_dict(self._orig_idx)
            self._catalog._overrides[self._local_idx] = d
        return d

    def __getitem__(self, key: str) -> Any:
        ov = self._override()
        if ov is not None:
            return ov[key]
        b = self._catalog._backing
        idx = self._orig_idx
        mask = int(b._key_mask[idx])
        if key == "filename" and (mask & _KEY_FILENAME):
            return b.filename(idx)
        if key == "chunk_bytes" and (mask & _KEY_CHUNK_BYTES):
            return b.chunk_bytes(idx)
        if key == "chunk_size" and (mask & _KEY_CHUNK_SIZE):
            return b.chunk_size(idx)
        if key == "dim" and (mask & _KEY_DIM):
            return b.dim(idx)
        ext = b.extras(idx)
        if ext is not None and key in ext:
            return ext[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        # Copy-on-write into this ShardCatalog view only; shared mmap stays immutable.
        d = self._ensure_override()
        d[key] = value

    def __delitem__(self, key: str) -> None:
        d = self._ensure_override()
        del d[key]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        ov = self._override()
        if ov is not None:
            return key in ov
        b = self._catalog._backing
        idx = self._orig_idx
        mask = int(b._key_mask[idx])
        if key == "filename":
            return bool(mask & _KEY_FILENAME)
        if key == "chunk_bytes":
            return bool(mask & _KEY_CHUNK_BYTES)
        if key == "chunk_size":
            return bool(mask & _KEY_CHUNK_SIZE)
        if key == "dim":
            return bool(mask & _KEY_DIM)
        ext = b.extras(idx)
        return ext is not None and key in ext

    def __iter__(self) -> Iterator[str]:
        return iter(self._materialize())

    def __len__(self) -> int:
        return len(self._materialize())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _ChunkRecord):
            if (
                self._catalog._backing is other._catalog._backing
                and self._orig_idx == other._orig_idx
                and self._override() is None
                and other._override() is None
            ):
                return True
            return self._materialize() == other._materialize()
        if isinstance(other, Mapping):
            return self._materialize() == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        return repr(self._materialize())

    def copy(self) -> dict[str, Any]:
        return dict(self._materialize())


class ShardCatalog(Sequence[Mapping[str, Any]]):
    """Drop-in ``Sequence[Mapping[str, Any]]`` backed by a node-shared mmap binary catalog.

    Each ``ChunksConfig`` receives its own lightweight ``ShardCatalog`` view
    sharing the underlying read-only ``mmap`` across threads and processes.
    Pickling (for ``spawn`` workers) transmits only the catalog path (~150 bytes)
    and optional subsampling index map rather than per-chunk Python dicts.
    """

    def __init__(
        self,
        backing: _MmapShardCatalogBacking,
        *,
        index_map: np.ndarray | None = None,
        cache_dir: str | None = None,
        overrides: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self._backing = backing
        # Optional uint32/int64 mapping local_idx -> original_idx when subsampled.
        self._index_map: np.ndarray | None = index_map
        self._cache_dir: str | None = cache_dir
        self._overrides: dict[int, dict[str, Any]] | None = overrides

    @property
    def catalog_path(self) -> str:
        return self._backing.catalog_path

    @property
    def n_original_chunks(self) -> int:
        return self._backing.n_chunks

    @property
    def is_subsampled(self) -> bool:
        return self._index_map is not None

    def _normalize_index(self, index: int) -> int:
        n = len(self)
        idx = operator.index(index)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"ShardCatalog index out of range: {index}")
        return idx

    def to_original_index(self, chunk_index: int) -> int:
        idx = self._normalize_index(chunk_index)
        if self._index_map is None:
            return idx
        return int(self._index_map[idx])

    def __len__(self) -> int:
        if self._index_map is not None:
            return int(len(self._index_map))
        return self._backing.n_chunks

    @overload
    def __getitem__(self, index: int) -> Mapping[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[Mapping[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> Mapping[str, Any] | list[Mapping[str, Any]]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[i] for i in range(start, stop, step)]
        idx = self._normalize_index(index)
        if self._overrides is not None and idx in self._overrides:
            return self._overrides[idx]
        orig_idx = int(self._index_map[idx]) if self._index_map is not None else idx
        return _ChunkRecord(self, idx, orig_idx)

    def __setitem__(self, index: int, value: Mapping[str, Any]) -> None:
        """Copy-on-write per-view replacement keeping the shared mmap read-only."""
        idx = self._normalize_index(index)
        if self._overrides is None:
            self._overrides = {}
        self._overrides[idx] = dict(value)

    # Fast columnar accessors (avoid allocating even a _ChunkRecord on hot paths)

    def prefix_items_array(self) -> np.ndarray | None:
        """Return uint64 prefix-sum array ``[0, s0, s0+s1, ...]`` of chunk item counts, or ``None``."""
        if self._overrides:
            return None
        if self._index_map is None:
            return self._backing._prefix_items
        raw = self._backing._chunk_size[self._index_map]
        masks = self._backing._key_mask[self._index_map]
        valid = (masks & _NONE_CHUNK_SIZE) == 0
        sizes = np.where(valid & (raw > 0), raw, 0).astype(np.uint64, copy=False)
        prefix = np.empty(len(sizes) + 1, dtype=np.uint64)
        prefix[0] = 0
        np.cumsum(sizes, out=prefix[1:])
        return prefix

    def chunk_bytes_array(self) -> np.ndarray | None:
        """Return int64 array of per-chunk ``chunk_bytes`` (0 for missing/None), or ``None`` if overridden."""
        if self._overrides:
            return None
        if self._index_map is None:
            raw = self._backing._chunk_bytes
            masks = self._backing._key_mask
        else:
            raw = self._backing._chunk_bytes[self._index_map]
            masks = self._backing._key_mask[self._index_map]
        if np.any(masks & _NONE_CHUNK_BYTES):
            return np.where((masks & _NONE_CHUNK_BYTES) == 0, raw, 0)
        return raw

    def dims_array(self) -> np.ndarray | None:
        """Return int64 array of per-chunk ``dim`` values, or ``None`` if any entry is overridden or ``None``."""
        if self._overrides:
            return None
        if self._index_map is None:
            masks = self._backing._key_mask
            if np.any(masks & _NONE_DIM):
                return None
            return self._backing._dim
        masks = self._backing._key_mask[self._index_map]
        if np.any(masks & _NONE_DIM):
            return None
        return self._backing._dim[self._index_map]

    def filename(self, index: int) -> str:
        idx = self._normalize_index(index)
        if self._overrides is not None and idx in self._overrides:
            return str(self._overrides[idx]["filename"])
        orig_idx = int(self._index_map[idx]) if self._index_map is not None else idx
        return self._backing.filename(orig_idx)

    def chunk_bytes(self, index: int) -> int | None:
        idx = self._normalize_index(index)
        if self._overrides is not None and idx in self._overrides:
            val = self._overrides[idx].get("chunk_bytes")
            return None if val is None else int(val)
        orig_idx = int(self._index_map[idx]) if self._index_map is not None else idx
        return self._backing.chunk_bytes(orig_idx)

    def chunk_size(self, index: int) -> int | None:
        idx = self._normalize_index(index)
        if self._overrides is not None and idx in self._overrides:
            val = self._overrides[idx].get("chunk_size")
            return None if val is None else int(val)
        orig_idx = int(self._index_map[idx]) if self._index_map is not None else idx
        return self._backing.chunk_size(orig_idx)

    def dim(self, index: int) -> int | None:
        idx = self._normalize_index(index)
        if self._overrides is not None and idx in self._overrides:
            val = self._overrides[idx].get("dim")
            return None if val is None else int(val)
        orig_idx = int(self._index_map[idx]) if self._index_map is not None else idx
        return self._backing.dim(orig_idx)

    @property
    def total_bytes(self) -> int:
        if self._index_map is None and not self._overrides:
            return self._backing.total_chunk_bytes
        if not self._overrides and self._index_map is not None:
            vals = self._backing._chunk_bytes[self._index_map]
            valid = (self._backing._key_mask[self._index_map] & _NONE_CHUNK_BYTES) == 0
            pos = vals[valid & (vals > 0)]
            return int(pos.sum(dtype=np.uint64)) if len(pos) > 0 else 0
        return sum(max(0, int(self.chunk_bytes(i) or 0)) for i in range(len(self)))

    @property
    def total_items(self) -> int:
        if self._index_map is None and not self._overrides:
            return self._backing.total_items
        if not self._overrides and self._index_map is not None:
            vals = self._backing._chunk_size[self._index_map]
            valid = (self._backing._key_mask[self._index_map] & _NONE_CHUNK_SIZE) == 0
            pos = vals[valid & (vals > 0)]
            return int(pos.sum(dtype=np.uint64)) if len(pos) > 0 else 0
        return sum(max(0, int(self.chunk_size(i) or 0)) for i in range(len(self)))

    @property
    def has_any_dim(self) -> bool:
        if self._index_map is None and not self._overrides:
            return self._backing.has_any_dim
        if not self._overrides and self._index_map is not None:
            masks = self._backing._key_mask[self._index_map]
            return bool(np.any((masks & _NONE_DIM) == 0))
        return any(self.dim(i) is not None for i in range(len(self)))

    def find_filename(self, name: str) -> int | None:
        if self._index_map is None and not self._overrides:
            return self._backing.find_filename(name)
        for i in range(len(self)):
            if self.filename(i) == name:
                return i
        return None

    def subsample(self, subsampled_files: Sequence[str]) -> ShardCatalog:
        """Return a subsampled mmap-backed ``ShardCatalog`` without materializing dicts."""
        n_sub = len(subsampled_files)
        if (
            self._index_map is None
            and not self._overrides
            and n_sub == self._backing.n_chunks
            and all(f == self._backing.filename(i) for i, f in enumerate(subsampled_files))
        ):
            return ShardCatalog(self._backing, cache_dir=self._cache_dir)

        indices = np.empty(n_sub, dtype=np.int64)
        new_overrides: dict[int, dict[str, Any]] | None = None

        if self._index_map is not None or self._overrides:
            # Resolve against the current view's visible filenames (handles duplicate filenames
            # in chained subsamples and preserves CoW overrides).
            view_name_to_local: dict[str, int] = {self.filename(i): i for i in range(len(self))}
            for i, fname in enumerate(subsampled_files):
                local_idx = view_name_to_local.get(fname)
                if local_idx is None:
                    raise ValueError(
                        "Mismatch in subsampled files and the chunks loaded",
                        "Make sure subsampled chunks are actually part of the original chunk",
                    )
                indices[i] = self.to_original_index(local_idx)
                if self._overrides is not None and local_idx in self._overrides:
                    if new_overrides is None:
                        new_overrides = {}
                    new_overrides[i] = deepcopy(self._overrides[local_idx])
        else:
            for i, fname in enumerate(subsampled_files):
                found = self._backing.find_filename(fname)
                if found is None:
                    raise ValueError(
                        "Mismatch in subsampled files and the chunks loaded",
                        "Make sure subsampled chunks are actually part of the original chunk",
                    )
                indices[i] = found
        return ShardCatalog(self._backing, index_map=indices, cache_dir=self._cache_dir, overrides=new_overrides)

    def clone_view(self) -> ShardCatalog:
        """Return a fresh isolated view over the same immutable mmap backing."""
        return ShardCatalog(
            self._backing,
            index_map=self._index_map.copy() if self._index_map is not None else None,
            cache_dir=self._cache_dir,
            overrides=deepcopy(self._overrides) if self._overrides is not None else None,
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> ShardCatalog:
        cloned = self.clone_view()
        memo[id(self)] = cloned
        return cloned

    def to_list(self) -> list[dict[str, Any]]:
        return [dict(self[i]) for i in range(len(self))]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ShardCatalog):
            if (
                self._backing is other._backing
                and not self._overrides
                and not other._overrides
                and (
                    (self._index_map is None and other._index_map is None)
                    or (
                        self._index_map is not None
                        and other._index_map is not None
                        and np.array_equal(self._index_map, other._index_map)
                    )
                )
            ):
                return True
            if len(self) != len(other):
                return False
            return all(self[i] == other[i] for i in range(len(self)))
        if isinstance(other, list):
            if len(self) != len(other):
                return False
            return all(self[i] == other[i] for i in range(len(self)))
        return NotImplemented

    def __getstate__(self) -> dict[str, Any]:
        return {
            "catalog_path": self._backing.catalog_path,
            "cache_dir": self._cache_dir,
            "index_map": self._index_map,
            "overrides": self._overrides,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        catalog_path = state["catalog_path"]
        cache_dir = state.get("cache_dir")
        try:
            self._backing = _open_backing_by_path(catalog_path)
        except FileNotFoundError:
            if not cache_dir:
                raise
            # Recover transparently if `/tmp` tmpwatch cleaned `.ldcat` between spawn epochs.
            rebuilt = open_shard_catalog(cache_dir, min_chunks=0)
            if rebuilt is None:
                raise
            self._backing = rebuilt[0]._backing
        self._cache_dir = cache_dir
        self._index_map = state["index_map"]
        self._overrides = state["overrides"]


_PATH_BACKING_LOCK = threading.Lock()
_PATH_BACKING_CACHE: OrderedDict[str, _MmapShardCatalogBacking] = OrderedDict()


def _open_backing_by_path(catalog_path: str) -> _MmapShardCatalogBacking:
    with _PATH_BACKING_LOCK:
        cached = _PATH_BACKING_CACHE.get(catalog_path)
        if cached is not None and not cached._closed:
            _PATH_BACKING_CACHE.move_to_end(catalog_path)
            return cached

    backing = _MmapShardCatalogBacking(catalog_path)
    with _PATH_BACKING_LOCK:
        existing = _PATH_BACKING_CACHE.get(catalog_path)
        if existing is not None and not existing._closed:
            backing.close()
            _PATH_BACKING_CACHE.move_to_end(catalog_path)
            return existing
        _PATH_BACKING_CACHE[catalog_path] = backing
        _PATH_BACKING_CACHE.move_to_end(catalog_path)
        while len(_PATH_BACKING_CACHE) > _CATALOG_CACHE_MAX_ENTRIES:
            _, evicted = _PATH_BACKING_CACHE.popitem(last=False)
            # Evict from cache only; live ShardCatalog views still hold strong refs.
            del evicted
    return backing


_DEFAULT_MIN_CATALOG_CHUNKS = 256


def _min_catalog_chunks(min_chunks: int | None) -> int:
    if min_chunks is not None:
        return max(0, int(min_chunks))
    raw = os.environ.get("LITDATA_MMAP_CATALOG_MIN_CHUNKS")
    if raw is None or not raw.strip():
        return _DEFAULT_MIN_CATALOG_CHUNKS
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_MIN_CATALOG_CHUNKS


def open_shard_catalog(
    cache_dir: str,
    *,
    min_chunks: int | None = None,
) -> tuple[ShardCatalog, dict[str, Any], Any] | None:
    """Load ``index.json`` via a node-shared mmap ``ShardCatalog``.

    Returns ``(catalog_view, raw_config_copy, parsed_data_spec)`` or ``None`` if
    mmap catalogs are disabled, the index has fewer than ``min_chunks`` chunks
    (default 256, configurable via ``LITDATA_MMAP_CATALOG_MIN_CHUNKS``), or the
    runtime directory cannot be accessed (callers then fall back cleanly to JSON).
    """
    if not mmap_catalog_enabled():
        return None

    stat_key = _index_stat_key(cache_dir)
    if stat_key is None:
        return None

    threshold = _min_catalog_chunks(min_chunks)

    with _CATALOG_CACHE_LOCK:
        cached = _CATALOG_CACHE.get(stat_key)
        if cached is not None and not cached[0]._closed:
            _CATALOG_CACHE.move_to_end(stat_key)
            cached_backing, raw_cfg, parsed_spec = cached
            return ShardCatalog(cached_backing, cache_dir=cache_dir), deepcopy(raw_cfg), parsed_spec

    # Fast O(1) size pre-check: each JSON chunk entry is >= ~60 bytes, so tiny
    # indexes cannot reach ``threshold`` chunks and avoid both compiling and
    # double-parsing index.json.
    index_size = stat_key[5]
    if threshold > 0 and index_size < threshold * 48:
        return None

    try:
        catalog_path = _catalog_filepath_for_key(stat_key)
    except OSError as exc:
        logger.debug("ShardCatalog runtime dir unavailable (%s); falling back to JSON", exc)
        return None

    backing: _MmapShardCatalogBacking | None = None
    if os.path.exists(catalog_path):
        try:
            backing = _open_backing_by_path(catalog_path)
        except (ValueError, struct.error, json.JSONDecodeError, UnicodeDecodeError) as exc:
            # Only unlink on confirmed format corruption — never unlink a valid shared
            # catalog on transient OS errors (EMFILE / ENOMEM / PermissionError).
            logger.debug("Ignoring corrupt shard catalog %s (%s); recompiling", catalog_path, exc)
            with suppress(OSError):
                os.remove(catalog_path)
            backing = None
        except (OSError, MemoryError) as exc:
            logger.debug("Could not open shard catalog %s (%s); falling back to JSON", catalog_path, exc)
            return None

    if backing is None:
        data = load_index_file(cache_dir)
        # Re-stat after reading index.json to defend against stat-vs-read TOCTOU.
        post_stat_key = _index_stat_key(cache_dir)
        if post_stat_key is None or post_stat_key != stat_key:
            return None
        chunks = data["chunks"]
        if threshold > 0 and len(chunks) < threshold:
            return None
        raw_cfg = data["config"]
        try:
            payload = _compile_catalog_bytes(chunks, raw_cfg)
            _write_catalog_atomic(catalog_path, payload)
            backing = _open_backing_by_path(catalog_path)
        except (OSError, ValueError, TypeError, OverflowError, struct.error) as exc:
            logger.debug("Failed to build shard catalog %s (%s); falling back to JSON", catalog_path, exc)
            return None

    raw_cfg = backing.raw_config
    parsed_spec = treespec_loads(raw_cfg["data_spec"]) if raw_cfg.get("data_spec") is not None else None

    with _CATALOG_CACHE_LOCK:
        _CATALOG_CACHE[stat_key] = (backing, deepcopy(raw_cfg), parsed_spec)
        _CATALOG_CACHE.move_to_end(stat_key)
        while len(_CATALOG_CACHE) > _CATALOG_CACHE_MAX_ENTRIES:
            _CATALOG_CACHE.popitem(last=False)

    return ShardCatalog(backing, cache_dir=cache_dir), deepcopy(raw_cfg), parsed_spec


def clear_catalog_caches() -> None:
    """Clear in-process catalog caches (primarily for tests)."""
    with _CATALOG_CACHE_LOCK:
        _CATALOG_CACHE.clear()
    with _PATH_BACKING_LOCK:
        _PATH_BACKING_CACHE.clear()


def _before_fork() -> None:
    _CATALOG_CACHE_LOCK.acquire()
    _PATH_BACKING_LOCK.acquire()


def _after_fork_parent() -> None:
    _PATH_BACKING_LOCK.release()
    _CATALOG_CACHE_LOCK.release()


def _reset_after_fork() -> None:
    """Reset module-level and live-backing locks in forked children so no lock is inherited held."""
    global _CATALOG_CACHE_LOCK, _PATH_BACKING_LOCK, _CATALOG_CACHE, _PATH_BACKING_CACHE
    _CATALOG_CACHE_LOCK = threading.Lock()
    _CATALOG_CACHE = OrderedDict()
    _PATH_BACKING_LOCK = threading.Lock()
    _PATH_BACKING_CACHE = OrderedDict()
    for backing in list(_LIVE_BACKINGS):
        backing._filename_index_lock = threading.Lock()
        backing._extras_cache_lock = threading.Lock()
        backing._extras_cache = OrderedDict()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_reset_after_fork,
    )
