# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Centralized `_litdata_rs` availability policy for the LDV2 test suite.

LDV2 tests are skipped ONLY when the caller explicitly disables the Rust
extension via ``LITDATA_USE_RUST=0`` (or ``false`` / ``no`` / ``off``).
Otherwise, a missing ``litdata._litdata_rs`` extension fails fast rather than
silently skipping the entire LDV2 suite.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from litdata._rust import get_rust_module

_RUST_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})


def _is_rust_disabled() -> bool:
    return os.environ.get("LITDATA_USE_RUST", "").strip().lower() in _RUST_DISABLED_VALUES


class _SkippedLdv2Module(pytest.Module):
    """Module collector that cleanly skips LDV2 tests when Rust is explicitly disabled."""

    def collect(self):
        pytest.skip(
            "LDV2 tests skipped because LITDATA_USE_RUST explicitly disables litdata._litdata_rs",
            allow_module_level=True,
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_collect_file(file_path: Path, parent: pytest.Collector):
    outcome = yield
    if _is_rust_disabled() and file_path.suffix == ".py" and file_path.name != "conftest.py":
        # Prevent --doctest-modules from importing skipped LDV2 modules that call require_ldv2_rs() at import time.
        results = outcome.get_result()
        if isinstance(results, list):
            outcome.force_result([r for r in results if r is None or type(r).__name__ != "DoctestModule"])


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> pytest.Module | None:
    if _is_rust_disabled():
        return _SkippedLdv2Module.from_parent(parent, path=module_path)
    if get_rust_module() is None:
        raise RuntimeError(
            "litdata._litdata_rs extension is not available; LDV2 tests require the compiled Rust extension "
            "(set LITDATA_USE_RUST=0 to explicitly skip LDV2 tests)."
        )
    return None
