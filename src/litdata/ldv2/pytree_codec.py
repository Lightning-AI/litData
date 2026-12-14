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
"""PyTree and LitData serializer codec bridge for LDV2 ``pytree_spec_json``.

Flat native dictionaries of LDV2-supported primitives, strings, bytes, NumPy arrays, and
homogeneous primitive lists bypass this codec completely (``pytree_spec_json == "{}"``) so
hot columnar fast paths incur zero extra overhead.

Rich LitData samples — tuples, lists, nested dicts, bare scalars/tensors, ``PIL.Image``,
``torch.Tensor``, media descriptors (``Jpeg``, ``Image``, ``Video``, ``Audio``, ``Graph``,
``Mesh``, ``Pdf``, ``Nifti``, ``File``, ``Text``), local media file paths, and custom
``Serializer`` instances — are mapped cleanly onto LDV2 columns with self-describing
``pytree_spec_json`` metadata stored in ``LDSM.schema.pytree_spec_json``.
"""

from __future__ import annotations

import json
import os
import struct
from copy import copy
from typing import TYPE_CHECKING, Any

import numpy as np

_TORCH_MOD: Any = None
_TREE_UNFLATTEN_FN: Any = None


def _get_torch() -> Any:
    global _TORCH_MOD
    if _TORCH_MOD is None:
        import torch

        _TORCH_MOD = torch
    return _TORCH_MOD


def _get_tree_unflatten() -> Any:
    global _TREE_UNFLATTEN_FN
    if _TREE_UNFLATTEN_FN is None:
        from litdata.utilities._pytree import tree_unflatten

        _TREE_UNFLATTEN_FN = tree_unflatten
    return _TREE_UNFLATTEN_FN


if TYPE_CHECKING:
    from litdata.streaming.serializers import Serializer
    from litdata.utilities._pytree import TreeSpec

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1
_MAX_PYTREE_DEPTH = 128
_MAX_HETERO_DEPTH = 128
_NATIVE_NP_DTYPES = frozenset(
    {
        np.dtype(np.bool_),
        np.dtype(np.int8),
        np.dtype(np.int16),
        np.dtype(np.int32),
        np.dtype(np.int64),
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.uint32),
        np.dtype(np.uint64),
        np.dtype(np.float16),
        np.dtype(np.float32),
        np.dtype(np.float64),
    }
)
_TORCH_TO_NP_NATIVE: dict[str, Any] = {
    "bool": np.bool_,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "complex64": np.complex64,
    "complex128": np.complex128,
}

_TORCH_RAW_TYPED_DTYPES: dict[str, tuple[int, str]] = {
    "bfloat16": (11, "uint16"),  # TYPE_BF16
    "float8_e4m3fn": (14, "uint8"),  # TYPE_FP8_E4M3FN
    "float8_e5m2": (15, "uint8"),  # TYPE_FP8_E5M2
    "float8_e4m3fnuz": (27, "uint8"),  # TYPE_FP8_E4M3FNUZ
    "float8_e5m2fnuz": (28, "uint8"),  # TYPE_FP8_E5M2FNUZ
}


_SENTENCE_END_CHARS = frozenset(".!?,;:\t ")


def _looks_like_existing_file(s: str) -> bool:
    if not s or len(s) >= 4096 or "\x00" in s or "\n" in s or "\r" in s:
        return False
    # Fast-reject prose sentences, URLs, and whitespace-padded text before issuing a stat() syscall.
    if s[0] == " " or s[-1] in _SENTENCE_END_CHARS:
        return False
    if "://" in s[:16]:
        return False
    has_sep = "/" in s or "\\" in s
    if not has_sep:
        dot = s.rfind(".")
        if dot <= 0 or dot == len(s) - 1:
            return False
        ext = s[dot + 1 :]
        if len(ext) > 12 or not ext.isascii() or not ext.isalnum():
            return False
    return os.path.isfile(s)


def _is_materializable_file_path(s: str, ser_map: dict[str, Serializer] | None) -> bool:
    """Return True iff ``s`` is an existing file claimed by a non-string, non-pickle serializer."""
    if not _looks_like_existing_file(s):
        return False
    if ser_map is None:
        return False
    for ser_name, serializer in ser_map.items():
        if ser_name in ("str", "pickle"):
            continue
        if serializer.can_serialize(s):
            return True
    return False


def _is_native_list(val: list[Any], ser_map: dict[str, Serializer] | None = None) -> bool:
    if not val:
        return True
    first = val[0]
    if first is None:
        return False
    if isinstance(first, (bool, np.bool_)):
        return all(isinstance(x, (bool, np.bool_)) for x in val)
    if isinstance(first, (int, np.integer, float, np.floating)):
        has_float = False
        for x in val:
            if isinstance(x, (bool, np.bool_)):
                return False
            if isinstance(x, (float, np.floating)):
                has_float = True
            elif not isinstance(x, (int, np.integer)):
                return False
        if not has_float:
            has_neg = any(int(x) < 0 for x in val)
            has_u64 = any(int(x) > _I64_MAX for x in val)
            if has_neg and has_u64:
                return False
            return all(_I64_MIN <= int(x) <= _U64_MAX for x in val)
        return True
    if isinstance(first, str):
        return all(isinstance(x, str) and not _is_materializable_file_path(x, ser_map) for x in val)
    if isinstance(first, (bytes, bytearray, memoryview)):
        return all(isinstance(x, (bytes, bytearray, memoryview)) for x in val)
    return False


def _is_native_v2_value(
    val: Any,
    custom_serializers: list[Serializer],
    ser_map: dict[str, Serializer] | None = None,
) -> bool:
    if val is None:
        return True
    if custom_serializers:
        for serializer in custom_serializers:
            if serializer.can_serialize(val):
                return False
    if isinstance(val, (bool, np.bool_)):
        return True
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        return _I64_MIN <= iv <= _U64_MAX
    if isinstance(val, (float, np.floating)):
        return True
    if isinstance(val, (bytes, bytearray, memoryview)):
        return True
    if isinstance(val, str):
        return not _is_materializable_file_path(val, ser_map)
    if isinstance(val, np.ndarray):
        return val.ndim >= 1 and val.dtype in _NATIVE_NP_DTYPES
    if isinstance(val, list):
        return _is_native_list(val, ser_map)
    return False


def _custom_serializer_list(serializers: dict[str, Serializer] | None) -> list[Serializer]:
    if not serializers:
        return []
    from litdata.streaming.serializers import _SERIALIZERS

    out: list[Serializer] = []
    for k, serializer in serializers.items():
        default_ser = _SERIALIZERS.get(k)
        if default_ser is None or type(serializer) is not type(default_ser):
            out.append(serializer)
    return out


class _MaterializedTaggedValue:
    """Eagerly serialized local file payload captured at `_add_item` before input cache cleanup."""

    __slots__ = ("tagged_bytes",)

    def __init__(self, tagged_bytes: bytes) -> None:
        self.tagged_bytes = tagged_bytes


_EXACT_JSON_SCALARS = (int, float, str, bool, type(None))


def _contains_materialized(obj: Any) -> bool:
    if isinstance(obj, _MaterializedTaggedValue):
        return True
    t = type(obj)
    if t is dict:
        for v in obj.values():
            if isinstance(v, _MaterializedTaggedValue):
                return True
            if type(v) in (dict, list, tuple) and _contains_materialized(v):
                return True
        return False
    if t is list or t is tuple:
        for v in obj:
            if isinstance(v, _MaterializedTaggedValue):
                return True
            if type(v) in (dict, list, tuple) and _contains_materialized(v):
                return True
        return False
    return False


def _is_exact_json_value(val: Any, _depth: int = 0) -> bool:
    if _depth > _MAX_HETERO_DEPTH:
        return False
    t = type(val)
    if t in _EXACT_JSON_SCALARS:
        return True
    if t is list:
        for elem in val:
            if type(elem) not in _EXACT_JSON_SCALARS and not _is_exact_json_value(elem, _depth + 1):
                return False
        return True
    if t is dict:
        for k, v in val.items():
            if type(k) is not str:
                return False
            if type(v) not in _EXACT_JSON_SCALARS and not _is_exact_json_value(v, _depth + 1):
                return False
        return True
    return False


def _materialize_walk(item: Any, ser_map: dict[str, Serializer]) -> Any:
    if isinstance(item, str):
        if _is_materializable_file_path(item, ser_map):
            return _MaterializedTaggedValue(_serialize_one_tagged(item, ser_map))
        return item
    t = type(item)
    if t is dict:
        out_d: dict[Any, Any] | None = None
        for k, v in item.items():
            mv = _materialize_walk(v, ser_map)
            if mv is not v:
                if out_d is None:
                    out_d = dict(item)
                out_d[k] = mv
        return out_d if out_d is not None else item
    if t is tuple:
        changed = False
        new_items = []
        for v in item:
            mv = _materialize_walk(v, ser_map)
            if mv is not v:
                changed = True
            new_items.append(mv)
        return tuple(new_items) if changed else item
    if t is list:
        changed = False
        new_items = []
        for v in item:
            mv = _materialize_walk(v, ser_map)
            if mv is not v:
                changed = True
            new_items.append(mv)
        return new_items if changed else item
    return item


def materialize_ephemeral_paths(
    item: Any,
    *,
    serializers: dict[str, Serializer] | None = None,
    allow_pickle: bool = False,
    _ser_map: dict[str, Serializer] | None = None,
) -> Any:
    """Eagerly read & serialize any existing local media file path strings inside ``item``.

    Called at ``V2ChunkSink._add_item`` time so background downloaded-input deletion
    (``delete_cached_files=True``) cannot unlink a file before ``_flush_chunk`` runs.
    Plain file paths not claimed by any media/custom serializer (e.g. ``.csv``/``.txt``)
    remain native UTF-8 strings.
    """
    if _ser_map is None:
        from litdata.streaming.serializers import _get_serializers

        _ser_map = _get_serializers(serializers, allow_pickle=allow_pickle)
    return _materialize_walk(item, _ser_map)


def _pack_tagged_blob(tag_str: str, payload: bytes) -> bytes:
    tag = tag_str.encode("utf-8")
    if len(tag) > 0xFFFF:
        raise ValueError(f"Serializer tag too long ({len(tag)} bytes)")
    return struct.pack("<H", len(tag)) + tag + payload


def _encode_hetero(
    val: dict[Any, Any] | list[Any] | tuple[Any, ...], ser_map: dict[str, Serializer], _depth: int
) -> bytes:
    if _depth > _MAX_HETERO_DEPTH:
        raise ValueError(f"Heterogeneous tagged container exceeds maximum nesting depth ({_MAX_HETERO_DEPTH})")
    buf = bytearray()
    if type(val) is dict:
        buf.append(ord("D"))
        buf.extend(struct.pack("<I", len(val)))
        for k, v in val.items():
            kb = _serialize_one_tagged(k, ser_map, _depth + 1)
            vb = _serialize_one_tagged(v, ser_map, _depth + 1)
            buf.extend(struct.pack("<II", len(kb), len(vb)))
            buf.extend(kb)
            buf.extend(vb)
    else:
        buf.append(ord("L") if type(val) is list else ord("T"))
        buf.extend(struct.pack("<I", len(val)))
        for elem in val:
            eb = _serialize_one_tagged(elem, ser_map, _depth + 1)
            buf.extend(struct.pack("<I", len(eb)))
            buf.extend(eb)
    return _pack_tagged_blob("__ldv2_hetero", bytes(buf))


def _serialize_one_tagged(val: Any, ser_map: dict[str, Serializer], _depth: int = 0) -> bytes:
    if val is None:
        return _pack_tagged_blob("__ldv2_none", b"")
    if isinstance(val, _MaterializedTaggedValue):
        return val.tagged_bytes
    if type(val) in (dict, list, tuple) and _contains_materialized(val):
        return _encode_hetero(val, ser_map, _depth)
    for ser_name, serializer in ser_map.items():
        if ser_name == "pickle":
            continue
        if serializer.can_serialize(val):
            blob, fmt = serializer.serialize(val)
            return _pack_tagged_blob(fmt or ser_name, bytes(blob))
    # Plain strings matching an existing non-media file on disk (e.g. '/etc/hosts', 'README.md')
    # are rejected by StringSerializer.can_serialize() — serialize them as UTF-8 strings rather
    # than falling back to PickleSerializer or failing.
    if isinstance(val, str) and "str" in ser_map:
        blob, fmt = ser_map["str"].serialize(val)
        return _pack_tagged_blob(fmt or "str", bytes(blob))
    if type(val) in (dict, list, tuple):
        if "json" in ser_map and _is_exact_json_value(val, _depth):
            blob, fmt = ser_map["json"].serialize(val)
            return _pack_tagged_blob(fmt or "json", bytes(blob))
        return _encode_hetero(val, ser_map, _depth)
    pickle_ser = ser_map.get("pickle")
    if pickle_ser is not None and getattr(pickle_ser, "_allow_pickle", False) and pickle_ser.can_serialize(val):
        blob, fmt = pickle_ser.serialize(val)
        return _pack_tagged_blob(fmt or "pickle", bytes(blob))
    val_repr = repr(val)
    if len(val_repr) > 200:
        val_repr = val_repr[:200] + "..."
    raise ValueError(f"The provided item isn't serializable: {val_repr} (type={type(val).__name__})")


def _try_pack_native_torch_column(
    values: list[Any], custom_serializers: list[Serializer]
) -> tuple[list[Any], dict[str, Any]] | None:
    """If all non-null values are compatible CPU torch.Tensors of the same dtype and ndim >= 1,
    convert to native NumPy arrays (preserving zero-copy columnar storage & TokensLoader support).
    """
    if custom_serializers:
        return None
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None
    try:
        import torch
    except ImportError:
        return None

    if not all(isinstance(v, torch.Tensor) for v in non_null):
        return None

    first = non_null[0]
    dtype_str = str(first.dtype).removeprefix("torch.")
    if dtype_str not in _TORCH_TO_NP_NATIVE and dtype_str not in _TORCH_RAW_TYPED_DTYPES:
        return None

    first_ndim = first.ndim
    if first_ndim < 1:
        return None

    if not all(v.dtype == first.dtype and v.ndim == first_ndim for v in non_null):
        return None

    from litdata.ldv2.types import RawTypedTensor

    raw_typed = _TORCH_RAW_TYPED_DTYPES.get(dtype_str)
    converted: list[Any] = []
    for v in values:
        if v is None:
            converted.append(None)
        elif raw_typed is not None:
            elem_tid, view_name = raw_typed
            view_dt = getattr(torch, view_name)
            arr = v.detach().cpu().contiguous().view(view_dt).numpy()
            converted.append(
                RawTypedTensor(
                    elem_dtype_id=elem_tid,
                    shape=tuple(int(d) for d in v.shape),
                    raw_bytes=arr.tobytes(),
                )
            )
        else:
            converted.append(v.detach().cpu().contiguous().numpy())
    return converted, {"kind": "torch", "dtype": dtype_str}


_NATIVE_MEDIA_JPEG_FORMATS = frozenset({"jpeg", "jpg", "image:jpg", "image:jpeg"})
_NATIVE_MEDIA_IMAGE_PREFIXES = ("image:",)


def _is_native_image_format_tag(fmt: str) -> bool:
    return fmt in ("jpeg", "jpg", "image", "pil") or fmt.startswith(_NATIVE_MEDIA_IMAGE_PREFIXES)


def _merge_media_codecs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any] | None:
    if a.get("kind") != "media" or b.get("kind") != "media":
        return None
    fa = str(a.get("format", ""))
    fb = str(b.get("format", ""))
    if fa == fb:
        return a
    if fa in _NATIVE_MEDIA_JPEG_FORMATS and fb in _NATIVE_MEDIA_JPEG_FORMATS:
        return {"kind": "media", "format": "jpeg"}
    is_img_a = fa == "image" or fa.startswith("image:") or fa in ("jpeg", "jpg")
    is_img_b = fb == "image" or fb.startswith("image:") or fb in ("jpeg", "jpg")
    if is_img_a and is_img_b:
        return {"kind": "media", "format": "image"}
    return None


def _merge_col_codecs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any] | None:
    if a == b:
        return a
    widened_media = _merge_media_codecs(a, b)
    if widened_media is not None:
        return widened_media
    if a.get("kind") == "torch" and b.get("kind") == "torch":
        from litdata.ldv2.types import SAFE_WIDENINGS, TYPE_NAME_TO_ID

        ta = TYPE_NAME_TO_ID.get(str(a.get("dtype", "")).lower())
        tb = TYPE_NAME_TO_ID.get(str(b.get("dtype", "")).lower())
        if ta is not None and tb is not None:
            if tb in SAFE_WIDENINGS.get(ta, set()):
                return b
            if ta in SAFE_WIDENINGS.get(tb, set()):
                return a
    return None


def _try_pack_native_media_column(
    values: list[Any],
    ser_map: dict[str, Serializer],
    custom_serializers: list[Serializer],
) -> tuple[list[Any], dict[str, Any]] | None:
    """Pack a homogeneous typed image column (``types.Image``, ``types.Jpeg``, ``PIL.Image``, or
    materialized image paths) as raw untagged ``TYPE_BINARY`` bytes with a schema-level
    ``{"kind": "media", "format": ...}`` codec in ``LDSM.schema.pytree_spec_json``.

    Eliminates per-row tag envelopes so zero-copy mmap readers and ``FusedJPEGDecoder`` can
    decode directly from chunk pages without guessing by column name.
    """
    if custom_serializers:
        return None
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None

    from litdata.types import Image as LitImage
    from litdata.types import Jpeg as LitJpeg

    try:
        from PIL import Image as _PILImage

        pil_cls: tuple[type, ...] = (_PILImage.Image,)
    except ImportError:
        pil_cls = ()

    media_types: tuple[type, ...] = (LitImage, LitJpeg, _MaterializedTaggedValue, *pil_cls)
    if not all(isinstance(v, media_types) for v in non_null):
        return None

    raw_blobs: list[bytes | None] = []
    merged_codec: dict[str, Any] | None = None

    for v in values:
        if v is None:
            raw_blobs.append(None)
            continue
        if isinstance(v, _MaterializedTaggedValue):
            tb = v.tagged_bytes
            if len(tb) < 2:
                return None
            tlen = struct.unpack_from("<H", tb, 0)[0]
            if len(tb) < 2 + tlen:
                return None
            fmt = tb[2 : 2 + tlen].decode("utf-8")
            if not _is_native_image_format_tag(fmt):
                return None
            blob = tb[2 + tlen :]
        else:
            fmt = ""
            blob = b""
            matched = False
            for ser_name, serializer in ser_map.items():
                if serializer.can_serialize(v):
                    b_out, f_out = serializer.serialize(v)
                    fmt = f_out or ser_name
                    blob = bytes(b_out)
                    matched = True
                    break
            if not matched or not _is_native_image_format_tag(fmt):
                return None

        cur_codec = {"kind": "media", "format": fmt}
        if merged_codec is None:
            merged_codec = cur_codec
        elif merged_codec != cur_codec:
            widened = _merge_media_codecs(merged_codec, cur_codec)
            if widened is None:
                return None
            merged_codec = widened
        raw_blobs.append(blob)

    if merged_codec is None:
        return None
    return raw_blobs, merged_codec


def make_column_types_pytree_spec(column_types: dict[str, Any] | None) -> str:
    """Build a ``pytree_spec_json`` from explicit optimization-time ``column_types``
    (e.g. ``{"jpeg": litdata.types.Jpeg}`` or ``{"photo": litdata.types.Image}``).
    """
    if not column_types:
        return "{}"
    from litdata.types import Image as LitImage
    from litdata.types import Jpeg as LitJpeg

    col_codecs: dict[str, dict[str, Any]] = {}
    for cname, spec in column_types.items():
        if spec is LitJpeg or isinstance(spec, LitJpeg):
            fmt = "jpeg"
        elif spec is LitImage or isinstance(spec, LitImage):
            sub = (spec.format.lower() if isinstance(spec, LitImage) and spec.format else "").strip()
            fmt = f"image:{sub}" if sub else "image"
        elif isinstance(spec, str) and _is_native_image_format_tag(spec):
            fmt = spec
        else:
            raise ValueError(
                f"Unsupported column_types entry for {cname!r}: {spec!r} "
                "(expected litdata.types.Image, litdata.types.Jpeg, or an image format tag like 'jpeg'/'image:jpg')"
            )
        col_codecs[str(cname)] = {"kind": "media", "format": fmt}
    if not col_codecs:
        return "{}"
    return json.dumps({"v": 1, "kind": "dict", "col_codecs": col_codecs}, separators=(",", ":"), sort_keys=True)


def resolve_column_codecs(
    pytree_meta: dict[str, Any] | None,
    col_names: list[str],
    col_uuid_by_name: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve per-column codecs from ``pytree_spec_json`` by immutable ``column_uuid`` or name."""
    if not pytree_meta:
        return {}
    by_uuid = pytree_meta.get("col_codecs_by_uuid") or {}
    by_name = pytree_meta.get("col_codecs") or {}
    out: dict[str, dict[str, Any]] = {}
    for cn in col_names:
        codec = None
        cu = col_uuid_by_name.get(cn) if col_uuid_by_name else None
        # When immutable column_uuid bindings exist, treat them as authoritative so a newly
        # added column reusing a dropped/renamed name never inherits the old column's codec.
        codec = by_uuid.get(cu) if by_uuid and cu is not None else by_name.get(cn)
        if isinstance(codec, dict):
            out[cn] = codec
    return out


def _pack_column_values(
    values: list[Any],
    *,
    ser_map: dict[str, Serializer],
    custom_serializers: list[Serializer],
) -> tuple[list[Any], dict[str, Any] | None]:
    """Pack one column's Python values into LDV2-native values + optional codec descriptor."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return values, None

    # 1. Pure LDV2-native check (must also be type-consistent across rows, e.g. no int+str mix)
    if all(_is_native_v2_value(v, custom_serializers, ser_map) for v in non_null):
        # Verify rows won't clash on Python type category (e.g. int mixed with str or ndarray rank mismatch)
        kinds = set()
        ndims = set()
        np_dtypes = set()
        list_elem_kinds = set()
        has_neg_int = False
        has_u64_gt_i64 = False
        for v in non_null:
            if isinstance(v, (bool, np.bool_)):
                kinds.add("bool")
            elif isinstance(v, (int, np.integer)):
                kinds.add("int")
                iv = int(v)
                if iv < 0:
                    has_neg_int = True
                elif iv > _I64_MAX:
                    has_u64_gt_i64 = True
            elif isinstance(v, (float, np.floating)):
                kinds.add("float")
            elif isinstance(v, str):
                kinds.add("str")
            elif isinstance(v, (bytes, bytearray, memoryview)):
                kinds.add("bytes")
            elif isinstance(v, np.ndarray):
                kinds.add("ndarray")
                ndims.add(v.ndim)
                np_dtypes.add(v.dtype)
            elif isinstance(v, list):
                kinds.add("list")
                if v:
                    e0 = v[0]
                    if isinstance(e0, (bool, np.bool_)):
                        list_elem_kinds.add("bool")
                    elif isinstance(e0, (int, np.integer)):
                        list_elem_kinds.add("int")
                    elif isinstance(e0, (float, np.floating)):
                        list_elem_kinds.add("float")
                    elif isinstance(e0, str):
                        list_elem_kinds.add("str")
                    else:
                        list_elem_kinds.add("bytes")
        compatible_scalar = (kinds <= {"int", "float"} or len(kinds) == 1) and not (
            has_u64_gt_i64 and (has_neg_int or "float" in kinds)
        )
        compatible_ndarray = len(ndims) <= 1 and len(np_dtypes) <= 1
        compatible_list = len(list_elem_kinds) <= 1 or list_elem_kinds <= {"int", "float"}
        if compatible_scalar and compatible_ndarray and compatible_list:
            return values, None

    # 2. Native torch.Tensor fast path (zero-copy columnar storage + TokensLoader compatibility)
    torch_packed = _try_pack_native_torch_column(values, custom_serializers)
    if torch_packed is not None:
        return torch_packed

    # 2b. Native typed image/media fast path (raw untagged bytes + schema-level media codec)
    media_packed = _try_pack_native_media_column(values, ser_map, custom_serializers)
    if media_packed is not None:
        return media_packed

    # 3. LitData Serializer tagged envelope (100% parity with Video, Audio, Graph, Mesh, custom)
    encoded: list[bytes | None] = [None if v is None else _serialize_one_tagged(v, ser_map) for v in values]
    return encoded, {"kind": "tagged"}


def pack_samples_for_v2(
    samples: list[Any],
    *,
    serializers: dict[str, Serializer] | None = None,
    allow_pickle: bool = False,
) -> tuple[dict[str, list[Any]] | list[dict[str, Any]], str]:
    """Convert arbitrary LitData samples into LDV2 columnar data + ``pytree_spec_json``.

    Returns ``(columnar_or_rows, pytree_spec_json)``.
    For flat native dictionaries with no custom serializer overrides, returns ``(samples, "{}")``
    with zero extra allocation.
    """
    if not samples:
        return samples, "{}"

    from litdata.streaming.serializers import _get_serializers

    custom_sers = _custom_serializer_list(serializers)
    ser_map = _get_serializers(serializers, allow_pickle=allow_pickle)

    # Case 1: All samples are flat plain dicts with string keys (no nested dicts/tuples/rich lists).
    def _has_nested_container(d: dict[str, Any]) -> bool:
        for v in d.values():
            if isinstance(v, (dict, tuple)):
                return True
            if isinstance(v, list) and not _is_native_list(v, ser_map):
                return True
        return False

    if all(type(s) is dict and all(isinstance(k, str) for k in s) and not _has_nested_container(s) for s in samples):
        col_names = list(dict.fromkeys(k for s in samples for k in s))
        if col_names:
            col_data: dict[str, list[Any]] = {}
            col_codecs: dict[str, dict[str, Any]] = {}
            for cname in col_names:
                raw_vals = [s.get(cname) for s in samples]
                packed_vals, codec = _pack_column_values(raw_vals, ser_map=ser_map, custom_serializers=custom_sers)
                col_data[cname] = packed_vals
                if codec is not None:
                    col_codecs[cname] = codec
            if not col_codecs:
                # 100% pure native flat dict -> empty spec "{}" (zero decode overhead!)
                return samples, "{}"
            spec_doc = {"v": 1, "kind": "dict", "col_codecs": col_codecs}
            return col_data, json.dumps(spec_doc, separators=(",", ":"), sort_keys=True)

    # Case 2: Non-dict samples (tuples, lists, bare torch.Tensor, bare PIL.Image, nested dicts, scalars)
    # Try uniform PyTree flattening first so tuples `(img, label)` & bare tensors become columnar!
    try:
        from litdata.utilities._pytree import tree_flatten, treespec_dumps

        first_leaves, first_spec = tree_flatten(samples[0])
        first_spec_str = treespec_dumps(first_spec)
        if first_leaves:
            all_leaves: list[list[Any]] = [first_leaves]
            uniform_spec = True
            for s in samples[1:]:
                lv, sp = tree_flatten(s)
                if len(lv) != len(first_leaves) or treespec_dumps(sp) != first_spec_str:
                    uniform_spec = False
                    break
                all_leaves.append(lv)
            if uniform_spec:
                leaf_cols = [f"__pt_{i}" for i in range(len(first_leaves))]
                col_data = {}
                col_codecs = {}
                for i, cname in enumerate(leaf_cols):
                    raw_vals = [lv[i] for lv in all_leaves]
                    packed_vals, codec = _pack_column_values(raw_vals, ser_map=ser_map, custom_serializers=custom_sers)
                    col_data[cname] = packed_vals
                    if codec is not None:
                        col_codecs[cname] = codec
                spec_doc = {
                    "v": 1,
                    "kind": "pytree",
                    "tree_spec": first_spec_str,
                    "leaf_cols": leaf_cols,
                    "col_codecs": col_codecs,
                }
                return col_data, json.dumps(spec_doc, separators=(",", ":"), sort_keys=True)
    except Exception:
        # Fall back to Case 3 self-describing per-row serialization for heterogeneous/unflattenable objects.
        raw_col = [_serialize_one_tagged(s, ser_map) for s in samples]
        spec_doc = {"v": 1, "kind": "tagged_row", "col": "__pt_raw"}
        return {"__pt_raw": raw_col}, json.dumps(spec_doc, separators=(",", ":"), sort_keys=True)

    # Case 3: Heterogeneous structure across rows (or empty container) -> single self-describing tagged column
    raw_col = [_serialize_one_tagged(s, ser_map) for s in samples]
    spec_doc = {"v": 1, "kind": "tagged_row", "col": "__pt_raw"}
    return {"__pt_raw": raw_col}, json.dumps(spec_doc, separators=(",", ":"), sort_keys=True)


_SAFE_PYTREE_NODE_TYPES = frozenset(
    {
        None,
        "builtins.tuple",
        "builtins.list",
        "builtins.dict",
        "collections.OrderedDict",
        "collections.deque",
    }
)


def _validate_safe_treespec_json(tree_spec_str: str) -> None:
    """Reject arbitrary module-importing PyTree node types (e.g. ``defaultdict``) when ``allow_pickle=False``."""
    parsed = json.loads(tree_spec_str)
    if not isinstance(parsed, list) or len(parsed) != 2:
        raise ValueError("Invalid serialized PyTree spec format")
    _proto, root_node = parsed

    def _walk(node: Any, depth: int) -> None:
        if depth > _MAX_PYTREE_DEPTH:
            raise ValueError(f"PyTree spec exceeds maximum nesting depth ({_MAX_PYTREE_DEPTH})")
        if not isinstance(node, dict):
            raise ValueError("Invalid PyTree spec node")
        ntype = node.get("type")
        if ntype not in _SAFE_PYTREE_NODE_TYPES:
            raise ValueError(
                f"PyTree node type {ntype!r} is disallowed when allow_pickle=False "
                "(may dynamically import callables); pass allow_pickle=True only for trusted datasets."
            )
        children = node.get("children_spec", [])
        if not isinstance(children, list):
            raise ValueError("Invalid PyTree spec children_spec")
        for ch in children:
            _walk(ch, depth + 1)

    _walk(root_node, 0)


def parse_pytree_spec(pytree_spec_json: str | None, *, allow_pickle: bool = False) -> dict[str, Any] | None:
    """Parse ``LDSM.schema.pytree_spec_json``; return ``None`` for native flat dicts."""
    if not pytree_spec_json or pytree_spec_json == "{}":
        return None
    doc = json.loads(pytree_spec_json)
    if not isinstance(doc, dict) or not doc.get("kind"):
        return None
    doc.pop("_parsed_tree_spec", None)
    if doc["kind"] == "pytree":
        if not allow_pickle:
            _validate_safe_treespec_json(doc["tree_spec"])
        from litdata.utilities._pytree import treespec_loads

        doc["_parsed_tree_spec"] = treespec_loads(doc["tree_spec"])
    return doc


def merge_pytree_specs(spec_a: str | None, spec_b: str | None) -> str:
    """Reconcile ``pytree_spec_json`` across chunks and workers."""
    if not spec_a:
        return spec_b or "{}"
    if not spec_b:
        return spec_a
    if spec_a == spec_b:
        return spec_a

    if spec_a == "{}":
        db = json.loads(spec_b)
        if db.get("kind") in ("dict", "dict_cols"):
            return spec_b
        raise ValueError(
            "The config isn't consistent between chunks: "
            f"Incompatible sample structures across chunks/workers: 'dict' vs {db.get('kind')!r}"
        )
    if spec_b == "{}":
        da = json.loads(spec_a)
        if da.get("kind") in ("dict", "dict_cols"):
            return spec_a
        raise ValueError(
            "The config isn't consistent between chunks: "
            f"Incompatible sample structures across chunks/workers: {da.get('kind')!r} vs 'dict'"
        )

    da = json.loads(spec_a)
    db = json.loads(spec_b)
    if da.get("kind") != db.get("kind"):
        raise ValueError(
            "The config isn't consistent between chunks: "
            f"Incompatible sample structures across chunks/workers: {da.get('kind')!r} vs {db.get('kind')!r}"
        )
    kind = da["kind"]
    if kind == "tagged_row":
        if da.get("col") != db.get("col"):
            raise ValueError(
                "The config isn't consistent between chunks: "
                f"Incompatible tagged_row column across chunks/workers: {da.get('col')!r} vs {db.get('col')!r}"
            )
        if da.get("col_uuid") and db.get("col_uuid") and da.get("col_uuid") != db.get("col_uuid"):
            raise ValueError(
                "The config isn't consistent between chunks: Incompatible tagged_row column_uuid "
                f"across chunks/workers: {da.get('col_uuid')!r} vs {db.get('col_uuid')!r}"
            )
        if not da.get("col_uuid") and db.get("col_uuid"):
            merged_tr = dict(da)
            merged_tr["col_uuid"] = db["col_uuid"]
            return json.dumps(merged_tr, separators=(",", ":"), sort_keys=True)
        return spec_a
    if kind == "pytree" and (da.get("tree_spec") != db.get("tree_spec") or da.get("leaf_cols") != db.get("leaf_cols")):
        raise ValueError(
            "The config isn't consistent between chunks: Incompatible PyTree structures across chunks/workers"
        )

    merged_codecs = dict(da.get("col_codecs", {}))
    for cname, codec in db.get("col_codecs", {}).items():
        existing = merged_codecs.get(cname)
        if existing is None:
            merged_codecs[cname] = codec
        elif existing != codec:
            widened = _merge_col_codecs(existing, codec)
            if widened is not None:
                merged_codecs[cname] = widened
            else:
                raise ValueError(
                    "The config isn't consistent between chunks: "
                    f"Incompatible column codec for {cname!r} across workers: {existing!r} vs {codec!r}"
                )
    out = dict(da)
    out["col_codecs"] = merged_codecs
    if da.get("col_codecs_by_uuid") or db.get("col_codecs_by_uuid"):
        merged_by_uuid = dict(da.get("col_codecs_by_uuid") or {})
        for cu, codec in (db.get("col_codecs_by_uuid") or {}).items():
            existing = merged_by_uuid.get(cu)
            if existing is None:
                merged_by_uuid[cu] = codec
            elif existing != codec:
                widened = _merge_col_codecs(existing, codec)
                if widened is not None:
                    merged_by_uuid[cu] = widened
                else:
                    raise ValueError(
                        "The config isn't consistent between chunks: "
                        f"Incompatible column codec for column_uuid {cu!r} across workers: {existing!r} vs {codec!r}"
                    )
        out["col_codecs_by_uuid"] = merged_by_uuid
    return json.dumps(out, separators=(",", ":"), sort_keys=True)


def bind_pytree_spec_column_uuids(pytree_spec_json: str | None, columns: list[dict[str, Any]]) -> str:
    """Attach immutable ``column_uuid`` bindings to ``pytree_spec_json``
    so ``rename_columns()`` never breaks PyTree / torch codec lookups.
    """
    if not pytree_spec_json or pytree_spec_json == "{}":
        return pytree_spec_json or "{}"
    doc = json.loads(pytree_spec_json)
    if not isinstance(doc, dict) or not doc.get("kind"):
        return pytree_spec_json
    from litdata.ldv2.types import COL_SCHEMA_FLAG_TOMBSTONED

    name_to_uuid = {
        str(c["name"]): bytes(c["column_uuid"]).hex()
        for c in columns
        if "column_uuid" in c and (int(c.get("flags", 0)) & COL_SCHEMA_FLAG_TOMBSTONED) == 0
    }
    changed = False
    if doc.get("col_codecs"):
        by_uuid = dict(doc.get("col_codecs_by_uuid") or {})
        for cname, codec in doc["col_codecs"].items():
            cu = name_to_uuid.get(cname)
            if not cu:
                continue
            if cu not in by_uuid:
                by_uuid[cu] = codec
                changed = True
            elif by_uuid[cu] != codec:
                widened = _merge_col_codecs(by_uuid[cu], codec)
                if widened is not None and widened != by_uuid[cu]:
                    by_uuid[cu] = widened
                    changed = True
        if by_uuid:
            doc["col_codecs_by_uuid"] = by_uuid
    if doc.get("kind") == "pytree" and doc.get("leaf_cols") and not doc.get("leaf_col_uuids"):
        uuids = [name_to_uuid.get(c, "") for c in doc["leaf_cols"]]
        if all(uuids):
            doc["leaf_col_uuids"] = uuids
            changed = True
    if doc.get("kind") == "tagged_row" and doc.get("col") and not doc.get("col_uuid"):
        cu = name_to_uuid.get(doc["col"])
        if cu:
            doc["col_uuid"] = cu
            changed = True
    return json.dumps(doc, separators=(",", ":"), sort_keys=True) if changed else pytree_spec_json


class PyTreeRowDecoder:
    """Stateful, fast per-worker decoder for LDV2 ``pytree_spec_json`` schemas."""

    def __init__(
        self,
        pytree_spec_json: str | None,
        *,
        serializers: dict[str, Serializer] | None = None,
        allow_pickle: bool = False,
        col_uuid_by_name: dict[str, str] | None = None,
    ) -> None:
        self.meta = parse_pytree_spec(pytree_spec_json, allow_pickle=allow_pickle)
        self._serializers = serializers
        self._allow_pickle = allow_pickle
        self._ser_map: dict[str, Serializer] | None = None
        self._configured: dict[str, Serializer] = {}
        self._tree_spec: TreeSpec | None = self.meta.get("_parsed_tree_spec") if self.meta else None
        self._col_uuid_by_name: dict[str, str] = dict(col_uuid_by_name) if col_uuid_by_name else {}
        self._name_by_col_uuid: dict[str, str] = {u: n for n, u in self._col_uuid_by_name.items()}

    @property
    def active(self) -> bool:
        return self.meta is not None

    def _get_ser(self, data_format: str) -> Serializer:
        cached = self._configured.get(data_format)
        if cached is not None:
            return cached
        if self._ser_map is None:
            from litdata.streaming.serializers import _get_serializers

            self._ser_map = _get_serializers(self._serializers, allow_pickle=self._allow_pickle)
        # Mirror PyTreeLoader._data_format_to_key: prefer explicit exact match or subtype override after `:`,
        # honor caller-registered `jpeg`/`jpg` aliases for `image:jpg`/`image:jpeg`, otherwise use prefix before `:`.
        if data_format in self._ser_map:
            key = data_format
        elif ":" in data_format:
            prefix, sub_type = data_format.split(":", 1)
            if sub_type in self._ser_map:
                key = sub_type
            elif (
                sub_type in ("jpg", "jpeg")
                and self._serializers
                and ("jpeg" in self._serializers or "jpg" in self._serializers)
            ):
                key = "jpeg" if "jpeg" in self._serializers else "jpg"
            else:
                key = prefix
        else:
            if data_format in ("jpg", "jpeg") and self._serializers and data_format not in self._serializers:
                alt = "jpeg" if data_format == "jpg" else "jpg"
                key = alt if alt in self._serializers else data_format
            else:
                key = data_format
        if key not in self._ser_map and key == "tiff" and "tifffile" in self._ser_map:
            key = "tifffile"
        base = self._ser_map.get(key)
        if base is None:
            raise KeyError(f"Unknown LitData serializer format {data_format!r} (key={key!r})")
        serializer = copy(base)
        serializer.setup(data_format)
        self._configured[data_format] = serializer
        return serializer

    def _decode_hetero(self, payload: bytes | memoryview, _depth: int = 0) -> Any:
        if _depth > _MAX_HETERO_DEPTH:
            raise ValueError(f"Heterogeneous tagged container exceeds maximum nesting depth ({_MAX_HETERO_DEPTH})")
        mv = payload if isinstance(payload, memoryview) else memoryview(payload)
        if len(mv) < 5:
            raise ValueError("Corrupt heterogeneous tagged container")
        kind = chr(mv[0])
        count = struct.unpack_from("<I", mv, 1)[0]
        off = 5
        if kind == "D":
            out_d: dict[Any, Any] = {}
            for _ in range(count):
                if off + 8 > len(mv):
                    raise ValueError("Truncated heterogeneous dict entry")
                klen, vlen = struct.unpack_from("<II", mv, off)
                off += 8
                if off + klen + vlen > len(mv):
                    raise ValueError("Truncated heterogeneous dict payload")
                k = self._decode_tagged(mv[off : off + klen], _depth=_depth + 1)
                off += klen
                v = self._decode_tagged(mv[off : off + vlen], _depth=_depth + 1)
                off += vlen
                out_d[k] = v
            return out_d
        if kind in ("L", "T"):
            items: list[Any] = []
            for _ in range(count):
                if off + 4 > len(mv):
                    raise ValueError("Truncated heterogeneous sequence entry")
                elen = struct.unpack_from("<I", mv, off)[0]
                off += 4
                if off + elen > len(mv):
                    raise ValueError("Truncated heterogeneous sequence payload")
                items.append(self._decode_tagged(mv[off : off + elen], _depth=_depth + 1))
                off += elen
            return tuple(items) if kind == "T" else items
        raise ValueError(f"Unknown heterogeneous container kind {kind!r}")

    def _decode_tagged(self, raw: bytes | bytearray | memoryview | None, _depth: int = 0) -> Any:
        if raw is None:
            return None
        if _depth > _MAX_HETERO_DEPTH:
            raise ValueError(f"Tagged serialized cell exceeds maximum nesting depth ({_MAX_HETERO_DEPTH})")
        if isinstance(raw, bytes):
            if len(raw) < 2:
                raise ValueError("Corrupt tagged serialized cell (truncated length prefix)")
            tag_len = struct.unpack_from("<H", raw, 0)[0]
            if len(raw) < 2 + tag_len:
                raise ValueError("Corrupt tagged serialized cell (truncated tag)")
            fmt = raw[2 : 2 + tag_len].decode("utf-8")
            if fmt == "__ldv2_none":
                return None
            if fmt == "__ldv2_hetero":
                return self._decode_hetero(memoryview(raw)[2 + tag_len :], _depth=_depth + 1)
            return self._get_ser(fmt).deserialize(raw[2 + tag_len :])
        mv = raw if isinstance(raw, memoryview) else memoryview(raw)
        if len(mv) < 2:
            raise ValueError("Corrupt tagged serialized cell (truncated length prefix)")
        tag_len = struct.unpack_from("<H", mv, 0)[0]
        if len(mv) < 2 + tag_len:
            raise ValueError("Corrupt tagged serialized cell (truncated tag)")
        fmt = bytes(mv[2 : 2 + tag_len]).decode("utf-8")
        if fmt == "__ldv2_none":
            return None
        if fmt == "__ldv2_hetero":
            return self._decode_hetero(mv[2 + tag_len :], _depth=_depth + 1)
        return self._get_ser(fmt).deserialize(bytes(mv[2 + tag_len :]))

    @staticmethod
    def _decode_torch(val: Any, dtype_str: str) -> Any:
        if val is None:
            return None
        torch_mod = _TORCH_MOD if _TORCH_MOD is not None else _get_torch()

        if dtype_str == "bfloat16":
            arr = np.asarray(val)
            if not arr.flags.writeable:
                arr = arr.copy()
            if arr.dtype == np.uint16:
                i16 = np.asarray(arr.view(np.int16), dtype=np.int16)
                if not i16.flags.writeable:
                    i16 = i16.copy()
                return torch_mod.from_numpy(i16).view(torch_mod.bfloat16)
            # Native TYPE_BF16 decoded to float32 via (u16 << 16).view(f32): reverse shift is 100% bit-exact!
            if arr.dtype == np.float32:
                u32 = np.asarray(arr.view(np.uint32), dtype=np.uint32)
                i16 = np.asarray((u32 >> np.uint32(16)).astype(np.uint16).view(np.int16), dtype=np.int16)
                if not i16.flags.writeable:
                    i16 = i16.copy()
                return torch_mod.from_numpy(i16).view(torch_mod.bfloat16)
            return torch_mod.from_numpy(arr).to(torch_mod.bfloat16)
        if dtype_str in _TORCH_RAW_TYPED_DTYPES and hasattr(torch_mod, dtype_str):
            arr = np.asarray(val)
            if arr.dtype != np.uint8:
                arr = arr.view(np.uint8) if arr.dtype.itemsize == 1 else arr.astype(np.uint8)
            if not arr.flags.writeable:
                arr = arr.copy()
            return torch_mod.from_numpy(arr).view(getattr(torch_mod, dtype_str))
        target_np_dtype = getattr(np, dtype_str, None)
        arr = np.asarray(val, dtype=target_np_dtype) if isinstance(target_np_dtype, type) else np.asarray(val)
        if not arr.flags.writeable:
            arr = arr.copy()
        return torch_mod.from_numpy(arr)

    def _decode_cell(
        self,
        cname: str,
        val: Any,
        col_codecs: dict[str, dict[str, Any]],
        col_codecs_by_uuid: dict[str, dict[str, Any]] | None = None,
    ) -> Any:
        codec = None
        cu = self._col_uuid_by_name.get(cname) if self._col_uuid_by_name else None
        codec = col_codecs_by_uuid.get(cu) if col_codecs_by_uuid and cu is not None else col_codecs.get(cname)
        if codec is None or val is None:
            return val
        ck = codec["kind"]
        if ck == "torch":
            return self._decode_torch(val, codec["dtype"])
        if ck == "media":
            return self._get_ser(codec["format"]).deserialize(val if isinstance(val, bytes) else bytes(val))
        if ck == "tagged":
            return self._decode_tagged(val)
        return val

    def decode_row(self, row: dict[str, Any], *, projected_columns: list[str] | None = None) -> Any:
        meta = self.meta
        if meta is None:
            return row
        kind = meta["kind"]
        col_codecs = meta.get("col_codecs", {})
        col_codecs_by_uuid = meta.get("col_codecs_by_uuid")

        if kind == "tagged_row":
            col_name = meta["col"]
            if meta.get("col_uuid") and meta["col_uuid"] in self._name_by_col_uuid:
                col_name = self._name_by_col_uuid[meta["col_uuid"]]
            return self._decode_tagged(row.get(col_name))

        if kind == "dict":
            if not col_codecs and not col_codecs_by_uuid:
                return row
            return {k: self._decode_cell(k, v, col_codecs, col_codecs_by_uuid) for k, v in row.items()}

        if kind == "pytree":
            leaf_cols: list[str] = list(meta["leaf_cols"])
            if meta.get("leaf_col_uuids") and self._name_by_col_uuid:
                leaf_cols = [self._name_by_col_uuid.get(u, c) for u, c in zip(meta["leaf_col_uuids"], leaf_cols)]
            # If caller explicitly projected a subset of columns, return dict of decoded projected columns
            if projected_columns is not None and set(projected_columns) != set(leaf_cols):
                return {k: self._decode_cell(k, v, col_codecs, col_codecs_by_uuid) for k, v in row.items()}
            leaves = [self._decode_cell(c, row.get(c), col_codecs, col_codecs_by_uuid) for c in leaf_cols]
            assert self._tree_spec is not None
            unflatten = _TREE_UNFLATTEN_FN if _TREE_UNFLATTEN_FN is not None else _get_tree_unflatten()
            return unflatten(leaves, self._tree_spec)

        return row
