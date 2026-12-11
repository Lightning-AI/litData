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

"""Optional lazy loader for the ``litdata-rs`` (``_litdata_rs``) Rust acceleration extension.

Core ``litdata`` remains a pure-Python wheel and works identically when ``_litdata_rs`` is
not installed. Behavior is controlled by the ``LITDATA_USE_RUST`` environment variable:

- ``"auto"`` (default, or unset): use ``_litdata_rs`` when installed, else fall back cleanly to Python.
- ``"1"`` / ``"true"`` / ``"yes"`` / ``"on"``: require ``_litdata_rs`` (raises ``ImportError`` if missing).
- ``"0"`` / ``"false"`` / ``"no"`` / ``"off"``: disable Rust acceleration cleanly (pure-Python fallback).
"""

from __future__ import annotations

import importlib
import os
import threading
from types import ModuleType
from typing import Any

_UNSET = object()
_CACHED_MOD: Any = _UNSET
_IMPORT_ERROR: ImportError | None = None
_LOAD_LOCK = threading.Lock()

_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _get_mode() -> str:
    raw = os.environ.get("LITDATA_USE_RUST", "auto").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSE_VALUES:
        return "off"
    if raw in _TRUE_VALUES:
        return "require"
    raise ValueError(f"Invalid LITDATA_USE_RUST={raw!r}. Expected 'auto', '1'/'true', or '0'/'false'.")


def _load_extension() -> ModuleType | None:
    global _CACHED_MOD, _IMPORT_ERROR
    cached = _CACHED_MOD
    if cached is not _UNSET:
        return cached
    with _LOAD_LOCK:
        if _CACHED_MOD is _UNSET:
            try:
                _CACHED_MOD = importlib.import_module("_litdata_rs")
                _IMPORT_ERROR = None
            except ImportError as exc:
                _CACHED_MOD = None
                _IMPORT_ERROR = exc
        return _CACHED_MOD


def get_rust_module() -> ModuleType | None:
    """Return the imported ``_litdata_rs`` module if enabled and available, else ``None``.

    Raises ``ImportError`` when ``LITDATA_USE_RUST=1`` and ``_litdata_rs`` is not installed.
    """
    mode = _get_mode()
    if mode == "off":
        return None
    mod = _load_extension()
    if mod is None and mode == "require":
        raise ImportError(
            "LITDATA_USE_RUST=1 was requested, but the optional '_litdata_rs' extension is not installed. "
            "Install the companion 'litdata-rs' wheel or set LITDATA_USE_RUST=auto."
        ) from _IMPORT_ERROR
    return mod


def rust_available() -> bool:
    """Return ``True`` iff Rust acceleration is enabled via ``LITDATA_USE_RUST`` and installed."""
    return get_rust_module() is not None


def require_ldv2_rs() -> ModuleType:
    """Return the compiled ``_litdata_rs`` extension required by the LDV2 storage engine."""
    mod = get_rust_module()
    if mod is None:
        raise RuntimeError(
            "LDV2 requires the compiled `litdata-rs` Rust extension (`_litdata_rs`). "
            "Install `litdata-rs` or unset LITDATA_USE_RUST=0."
        )
    return mod


def rust_info() -> dict[str, Any]:
    """Return diagnostic information about the optional Rust acceleration layer."""
    mode = _get_mode()
    mod = None if mode == "off" else _load_extension()
    return {
        "available": mod is not None,
        "mode": mode,
        "version": mod.version() if mod is not None else None,
        "rayon_num_threads": mod.rayon_num_threads() if mod is not None else None,
    }
