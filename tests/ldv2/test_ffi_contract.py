"""Contract tests between the compiled `_litdata_rs` PyO3 extension and Python callers / `.pyi` stubs."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from litdata._rust import get_rust_module

_rs = get_rust_module()
pytestmark = pytest.mark.skipif(_rs is None, reason="_litdata_rs extension not installed")


def _parse_stub_signatures(stub_path: Path) -> tuple[dict[str, set[str]], set[str]]:
    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    classes: dict[str, set[str]] = {}
    functions: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = {
                item.name for item in node.body if isinstance(item, ast.FunctionDef) and not item.name.startswith("__")
            }
            classes[node.name] = methods
        elif isinstance(node, ast.FunctionDef):
            functions.add(node.name)
    return classes, functions


def test_pyi_stub_matches_compiled_extension() -> None:
    stub_path = Path(__file__).resolve().parents[2] / "src" / "litdata" / "_litdata_rs.pyi"
    stub_classes, stub_funcs = _parse_stub_signatures(stub_path)

    exported_classes: dict[str, set[str]] = {}
    exported_funcs: set[str] = set()
    for name in dir(_rs):
        if name.startswith("__") or name == "_litdata_rs":
            continue
        obj = getattr(_rs, name)
        if inspect.isclass(obj):
            if issubclass(obj, BaseException):
                exported_classes[name] = set()
            else:
                exported_classes[name] = {m for m in dir(obj) if not m.startswith("__") and callable(getattr(obj, m))}
        elif callable(obj):
            exported_funcs.add(name)

    assert set(exported_classes) == set(stub_classes)
    assert exported_funcs == stub_funcs
    for cls_name, methods in exported_classes.items():
        assert methods == stub_classes[cls_name], f"Method mismatch on {cls_name}"


def test_take_fixed_bytes_into_five_args_and_zero_len() -> None:
    assert _rs is not None
    arr = np.arange(16, dtype=np.int32).reshape(4, 4)
    cols = [
        {
            "column_id": 0,
            "name": "tokens",
            "kind": "fixed_tensor",
            "elem_dtype_id": 4,  # TYPE_I32
            "shape": [4],
            "data": arr.tobytes(),
        }
    ]
    chunk_bytes, _ = _rs.ldv2_write_chunk(cols, json.dumps({"num_rows": 4, "sync_file": False}), None)
    reader = _rs.ChunkReaderV2.from_bytes(chunk_bytes)

    dst = bytearray(4 * 16)
    # 5th arg matching row width succeeds
    assert reader.take_fixed_bytes_into("tokens", [0, 2, 3], dst, 0, 16) is True
    got = np.frombuffer(dst[: 3 * 16], dtype=np.int32).reshape(3, 4)
    np.testing.assert_array_equal(got, arr[[0, 2, 3]])

    # 5th arg mismatching row width returns False cleanly
    assert reader.take_fixed_bytes_into("tokens", [0, 1], dst, 0, 8) is False

    # Empty row_indices returns True without touching buffer (no 0-len null-ptr UB)
    empty_dst = bytearray(0)
    assert reader.take_fixed_bytes_into("tokens", [], empty_dst, 0, 16) is True

    # New schema_json() + column_id_to_name()
    assert reader.column_id_to_name() == {0: "tokens"}
    schema = json.loads(reader.schema_json())
    assert schema[0]["name"] == "tokens"
    assert schema[0]["shape"] == [4]


def test_deny_unknown_fields_and_require_encryption_and_type_checks() -> None:
    assert _rs is not None
    cols = [
        {
            "column_id": 0,
            "name": "f",
            "kind": "scalar",
            "logical_type_id": 12,
            "data": np.array([1.0, 2.0], dtype=np.float32).tobytes(),
        },
        {
            "column_id": 1,
            "name": "d",
            "kind": "scalar",
            "logical_type_id": 13,
            "data": np.array([1.0, 2.0], dtype=np.float64).tobytes(),
        },
        {"column_id": 2, "name": "b", "kind": "varlen", "is_utf8": False, "offsets": [0, 2, 4], "data": b"abcd"},
    ]
    # Unknown option field MUST raise ValueError (serde deny_unknown_fields)
    with pytest.raises(ValueError, match="unknown field"):
        _rs.ldv2_write_chunk(cols, json.dumps({"num_rows": 2, "bogus_option": True}), None)

    chunk_bytes, _ = _rs.ldv2_write_chunk(cols, json.dumps({"num_rows": 2}), None)

    # require_encryption=True rejects plaintext chunks
    with pytest.raises(ValueError, match="Crypto"):
        _rs.ChunkReaderV2.from_bytes(chunk_bytes, None, True)

    reader = _rs.ChunkReaderV2.from_bytes(chunk_bytes)
    # take_bytes_slices_and_i32 MUST return None when label column is f32 (not i32)!
    assert reader.take_bytes_slices_and_i32("b", "f", [0, 1]) is None
    # take_text_meta_batch MUST return None when i64 column is actually f64 or str column is binary!
    assert reader.take_text_meta_batch(["b"], [], [0, 1]) is None
    assert reader.take_text_meta_batch([], ["d"], [0, 1]) is None


def test_nested_loads_legacy_json_leading_tab_newline_and_depth_cap() -> None:
    assert _rs is not None
    # Legacy JSON starting with \t (9 == NEST_F64) or \n (10 == NEST_BOOL)
    assert _rs.nested_loads(b'\t{"a": 1}') == {"a": 1}
    assert _rs.nested_loads(b'\n{"b": [1, 2]}') == {"b": [1, 2]}
    with pytest.raises(ValueError, match="nested_loads|invalid|bool|JSON|unexpected"):
        _rs.nested_loads(b"\n\x05")
    with pytest.raises(ValueError, match="nested_loads|invalid|bool|JSON|unexpected"):
        _rs.nested_loads(b"\n\xff")
    # Valid NEST_BOOL & NEST_F64 round-trip cleanly
    assert _rs.nested_loads(_rs.nested_dumps(True)) is True
    assert _rs.nested_loads(_rs.nested_dumps(False)) is False
    assert _rs.nested_loads(_rs.nested_dumps(3.14159)) == pytest.approx(3.14159)
    # Tuples round-trip
    assert _rs.nested_loads(_rs.nested_dumps((1, 2, 3))) == [1, 2, 3]
    # Deeply nested structures hit recursion cap cleanly without stack overflow
    deep: object = 1
    for _ in range(200):
        deep = [deep]
    with pytest.raises(ValueError, match="depth"):
        _rs.nested_dumps(deep)
