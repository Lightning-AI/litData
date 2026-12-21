"""Regression tests for PEP 561 type-information packaging."""

from pathlib import Path

import litdata


def test_py_typed_marker_is_shipped() -> None:
    """The installed package must carry the PEP 561 marker next to __init__.py."""
    assert (Path(litdata.__file__).parent / "py.typed").is_file()