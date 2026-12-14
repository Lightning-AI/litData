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
"""Fused GIL-free libjpeg-turbo ROI + power-of-two IDCT + bilinear resize decoder."""

from __future__ import annotations

import atexit
import collections
import contextlib
import ctypes
import errno
import glob
import hashlib
import importlib.util
import io
import math
import os
import platform
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import warnings
import weakref
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from filelock import FileLock

from litdata.streaming.serializers import Serializer

_CROP_MODE_MAP: dict[str, int] = {
    "full": 0,
    "center": 1,
    "rrc": 2,
    "explicit": 3,
}

_LAYOUT_MAP: dict[str, int] = {
    "HWC": 0,
    "CHW": 1,
}

_MASK64 = 0xFFFFFFFFFFFFFFFF
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_MAX_DIM = 65535
_MAX_IMAGE_PIXELS = 90_000_000


class _ImagePixelLimitError(ValueError):
    """Raised when an image exceeds ``_MAX_IMAGE_PIXELS`` / ``_MAX_DIM`` (never silently bypassed)."""


_EMPTY_BACKEND_INFO: dict[str, Any] = {
    "available": False,
    "libjpeg_path": None,
    "abi_version": 0,
    "roi_accel": False,
}

_NATIVE_LOCK = threading.Lock()
_NATIVE_INITIALIZED = False
_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_INFO: dict[str, Any] = dict(_EMPTY_BACKEND_INFO)
_DEFAULT_JPEG_DECODER_CACHE: tuple[bool, FusedJPEGDecoder] | None = None
_DEFAULT_JPEG_DECODER_LOCK = threading.Lock()

_FORK_GEN = 0
_FORK_RESET_LOCK = threading.Lock()
_LIVE_DECODERS_LOCK = threading.Lock()
_LIVE_DECODERS: weakref.WeakSet[FusedJPEGDecoder] = weakref.WeakSet()
_FORK_HELD_TLS = threading.local()


def _on_fork_before() -> None:
    # Acquire module locks in strict global order matching normal execution:
    # _DEFAULT_JPEG_DECODER_LOCK -> _NATIVE_LOCK -> _FORK_RESET_LOCK -> _LIVE_DECODERS_LOCK -> _CLONE_LOCK
    locks: list[threading.Lock] = [
        _DEFAULT_JPEG_DECODER_LOCK,
        _NATIVE_LOCK,
        _FORK_RESET_LOCK,
        _LIVE_DECODERS_LOCK,
    ]
    cls = globals().get("FusedJPEGDecoder")
    if cls is not None:
        locks.append(cls._CLONE_LOCK)
    held: list[threading.Lock] = []
    try:
        for lk in locks:
            lk.acquire()
            held.append(lk)
    except BaseException:
        for lk in reversed(held):
            lk.release()
        _FORK_HELD_TLS.locks = []
        raise
    _FORK_HELD_TLS.locks = held


def _on_fork_parent() -> None:
    held: list[threading.Lock] = getattr(_FORK_HELD_TLS, "locks", [])
    _FORK_HELD_TLS.locks = []
    for lk in reversed(held):
        lk.release()


def _on_fork_child() -> None:
    global _FORK_GEN, _NATIVE_LOCK, _FORK_RESET_LOCK, _LIVE_DECODERS_LOCK, _DEFAULT_JPEG_DECODER_LOCK
    _FORK_HELD_TLS.locks = []
    _FORK_GEN += 1
    _NATIVE_LOCK = threading.Lock()
    _FORK_RESET_LOCK = threading.Lock()
    _LIVE_DECODERS_LOCK = threading.Lock()
    _DEFAULT_JPEG_DECODER_LOCK = threading.Lock()
    if "FusedJPEGDecoder" in globals():
        FusedJPEGDecoder._CLONE_LOCK = threading.Lock()
    cur_pid = os.getpid()
    for dec in list(_LIVE_DECODERS):
        dec._counter_lock = threading.Lock()
        dec._pid = cur_pid
        dec._thread_seq = 0
        dec._thread_counters = weakref.WeakKeyDictionary()
        dec._retired_counters = collections.deque()
        dec._retired_counter = 0
        dec._worker_mixed = False
        dec._fork_reseed_pending = True


def _retire_thread_counter(
    decoder_ref: weakref.ReferenceType[FusedJPEGDecoder],
    cell: list[int],
    reset_gen: int,
) -> None:
    dec = decoder_ref()
    if dec is None or dec._pid != os.getpid():
        return
    q = dec._retired_counters
    if q is not None:
        q.append((cell, reset_gen))


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_on_fork_before,
        after_in_parent=_on_fork_parent,
        after_in_child=_on_fork_child,
    )
_FALLBACK_WARNED = False
_FALLBACK_CACHE_DIR: Path | None = None


def _splitmix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _round_half_away(x: float) -> int:
    return int(math.floor(x + 0.5))


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"`{name}` must be an integer, got {val!r}.")
    return int(val)


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"`{name}` must be a finite number, got {val!r}.")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"`{name}` must be finite, got {val!r}.")
    return f


def _is_trusted_dir(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if os.name == "posix":
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o077) != 0:
            return False
    return True


def _is_trusted_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if os.name == "posix":
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o022) != 0:
            return False
    return True


def _ensure_trusted_dir(cache_dir: Path) -> bool:
    try:
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = os.lstat(cache_dir)
        if not stat.S_ISDIR(st.st_mode):
            return False
        if os.name == "posix":
            if st.st_uid != os.getuid():
                return False
            if (st.st_mode & 0o077) != 0:
                os.chmod(cache_dir, 0o700)
                st = os.lstat(cache_dir)
                if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or (st.st_mode & 0o077) != 0:
                    return False
        return True
    except OSError:
        return False


def _get_fallback_cache_dir(uid: int) -> Path:
    global _FALLBACK_CACHE_DIR
    if _FALLBACK_CACHE_DIR is not None and _is_trusted_dir(_FALLBACK_CACHE_DIR):
        return _FALLBACK_CACHE_DIR
    fallback = Path(tempfile.mkdtemp(prefix=f"litdata-native-{uid}-"))
    if os.name == "posix":
        os.chmod(fallback, 0o700)
    owner_pid = os.getpid()

    def _cleanup_fallback(path_str: str = str(fallback), pid: int = owner_pid) -> None:
        # Only the process that created the fallback cache directory may remove it on exit
        # so forked DataLoader workers never wipe the parent/sibling compiled helper cache.
        if os.getpid() == pid:
            shutil.rmtree(path_str, ignore_errors=True)

    atexit.register(_cleanup_fallback)
    _FALLBACK_CACHE_DIR = fallback
    return fallback


def _private_native_cache_dir() -> Path:
    uid = getattr(os, "getuid", lambda: 0)()
    explicit = os.environ.get("LITDATA_NATIVE_CACHE_DIR")
    cache_dir = Path(explicit) if explicit else Path(tempfile.gettempdir()) / f"litdata-native-{uid}"
    if _ensure_trusted_dir(cache_dir):
        return cache_dir
    return _get_fallback_cache_dir(uid)


def _discover_libjpeg_candidates() -> list[str]:
    """Return candidate ``libjpeg-turbo`` shared library paths in probe priority order."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if not path:
            return
        norm = os.path.realpath(path) if (os.path.isabs(path) or os.path.exists(path)) else path
        if norm not in seen:
            seen.add(norm)
            candidates.append(path)

    explicit = os.environ.get("LITDATA_LIBJPEG_PATH")
    if explicit:
        _add(explicit)

    if sys.platform == "linux":
        for name in ("libjpeg.so.8", "libjpeg.so.62", "libjpeg.so"):
            _add(name)
        for prefix in ("/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/lib"):
            for name in ("libjpeg.so.8", "libjpeg.so.62"):
                p = os.path.join(prefix, name)
                if os.path.exists(p):
                    _add(p)
    elif sys.platform == "darwin":
        for p in (
            "/opt/homebrew/opt/jpeg-turbo/lib/libjpeg.8.dylib",
            "/opt/homebrew/opt/jpeg-turbo/lib/libjpeg.dylib",
            "/usr/local/opt/jpeg-turbo/lib/libjpeg.8.dylib",
            "/usr/local/opt/jpeg-turbo/lib/libjpeg.dylib",
            "libjpeg.8.dylib",
            "libjpeg.dylib",
        ):
            if os.path.isabs(p) and not os.path.exists(p):
                continue
            _add(p)

    # Probe wheels bundled alongside torchvision and Pillow via find_spec (no import-lock inversion).
    for mod_name, rel_globs in (
        ("torchvision", ("../torchvision.libs/libjpeg*.so*", "../torchvision/.dylibs/libjpeg*.dylib")),
        ("PIL", ("../pillow.libs/libjpeg*.so*", ".dylibs/libjpeg*.dylib", "../PIL/.dylibs/libjpeg*.dylib")),
    ):
        try:
            spec = importlib.util.find_spec(mod_name)
        except Exception:  # noqa: S112
            continue
        if spec is None:
            continue
        mod_dirs: list[str] = []
        if spec.origin and spec.origin != "namespace":
            mod_dirs.append(os.path.dirname(os.path.abspath(spec.origin)))
        elif spec.submodule_search_locations:
            mod_dirs.extend(os.path.abspath(loc) for loc in spec.submodule_search_locations)
        for mod_dir in mod_dirs:
            for rel in rel_globs:
                for match in sorted(glob.glob(os.path.join(mod_dir, rel))):
                    _add(match)

    return candidates


def _find_cxx_compiler() -> list[str] | None:
    for env_key in ("LITDATA_CXX", "CXX"):
        val = os.environ.get(env_key)
        if not val:
            continue
        try:
            parts = shlex.split(val)
        except ValueError:
            continue
        if not parts:
            continue
        found = shutil.which(parts[0])
        if found:
            return [found, *parts[1:]]
    for name in ("g++", "clang++", "c++"):
        found = shutil.which(name)
        if found:
            return [found]
    return None


def _compiler_version_sig(cxx_cmd: list[str]) -> str:
    try:
        res = subprocess.run([*cxx_cmd, "--version"], check=False, capture_output=True, text=True, timeout=5)  # noqa: S603
        out = (res.stdout or res.stderr or "").strip()
        return out.splitlines()[0] if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _detect_isa_tag(machine: str) -> tuple[str, list[str]]:
    if sys.platform == "linux" and machine in ("x86_64", "AMD64"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("flags") and "avx2" in line.split():
                        return "avx2", ["-mavx2"]
        except OSError:
            pass
        return "sse2", []
    return machine, []


def _publish_compiled_lib(tmp_path: Path, lib_path: Path) -> None:
    if os.name == "posix":
        os.chmod(tmp_path, 0o700)
    try:
        os.link(tmp_path, lib_path)
    except FileExistsError:
        pass
    except OSError as exc:
        if exc.errno in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)):
            os.replace(tmp_path, lib_path)
        else:
            raise


def _compile_native_helper() -> Path | None:
    if sys.platform not in ("linux", "darwin"):
        return None
    source = Path(__file__).with_name("_fused_jpeg.cpp")
    if not source.is_file():
        return None
    cxx_cmd = _find_cxx_compiler()
    if cxx_cmd is None:
        return None

    try:
        src_bytes = source.read_bytes()
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        machine = platform.machine()
        isa_tag, isa_flags = _detect_isa_tag(machine)
        cxx_ver = _compiler_version_sig(cxx_cmd)
        libc_sig = "-".join(platform.libc_ver())
        key_material = (
            src_bytes + f"|{sys.platform}|{machine}|{isa_tag}|{libc_sig}|{' '.join(cxx_cmd)}|{cxx_ver}".encode()
        )
        key = hashlib.sha256(key_material).hexdigest()[:16]

        cache_dir = _private_native_cache_dir()
        lib_path = cache_dir / f"liblitdata_fused_jpeg_{key}{ext}"
        if lib_path.is_file() and _is_trusted_file(lib_path):
            return lib_path

        lock_path = f"{lib_path}.lock"
        with FileLock(lock_path):
            if lib_path.is_file() and _is_trusted_file(lib_path):
                return lib_path

            tmp_path = cache_dir / f".liblitdata_fused_jpeg_{key}.{os.getpid()}.{threading.get_ident()}.tmp{ext}"
            linux_libs = ["-pthread", "-ldl"] if sys.platform == "linux" else []
            base_cmd = [
                *cxx_cmd,
                "-O3",
                "-fPIC",
                "-shared",
                "-std=c++17",
                str(source),
                "-o",
                str(tmp_path),
                *linux_libs,
            ]

            attempts: list[list[str]] = []
            if isa_flags:
                attempts.append(
                    [
                        *cxx_cmd,
                        "-O3",
                        *isa_flags,
                        "-fPIC",
                        "-shared",
                        "-std=c++17",
                        str(source),
                        "-o",
                        str(tmp_path),
                        *linux_libs,
                    ]
                )
            attempts.append(base_cmd)

            try:
                for cmd in attempts:
                    res = subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
                    if res.returncode == 0 and tmp_path.is_file():
                        _publish_compiled_lib(tmp_path, lib_path)
                        if lib_path.is_file() and _is_trusted_file(lib_path):
                            return lib_path
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()
            finally:
                with contextlib.suppress(OSError):
                    if tmp_path.exists():
                        tmp_path.unlink()
    except OSError:
        return None
    return None


def _load_native_lib() -> ctypes.CDLL | None:
    global _NATIVE_INITIALIZED, _NATIVE_LIB, _NATIVE_INFO

    disabled = os.environ.get("LITDATA_FUSED_JPEG_DISABLE", "").strip().lower()
    if disabled in ("1", "true", "yes", "on"):
        return None

    if _NATIVE_INITIALIZED:
        return _NATIVE_LIB

    with _NATIVE_LOCK:
        if _NATIVE_INITIALIZED:
            return _NATIVE_LIB

        lib_path = _compile_native_helper()
        if lib_path is None or not _is_trusted_file(lib_path):
            _NATIVE_INITIALIZED = True
            return None

        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.fused_jpeg_init.argtypes = [ctypes.c_char_p]
            lib.fused_jpeg_init.restype = ctypes.c_int
            lib.fused_jpeg_abi_version.argtypes = []
            lib.fused_jpeg_abi_version.restype = ctypes.c_int
            lib.fused_jpeg_has_roi_accel.argtypes = []
            lib.fused_jpeg_has_roi_accel.restype = ctypes.c_int
            if hasattr(lib, "decode_jpeg_header"):
                lib.decode_jpeg_header.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.decode_jpeg_header.restype = ctypes.c_int
            lib.decode_jpeg_one.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.decode_jpeg_one.restype = ctypes.c_int
            if hasattr(lib, "decode_jpeg_batch"):
                lib.decode_jpeg_batch.argtypes = [
                    ctypes.c_void_p,  # const uintptr_t* jpeg_ptrs
                    ctypes.c_void_p,  # const size_t* jpeg_lens
                    ctypes.c_int,  # count
                    ctypes.c_void_p,  # uint8_t* out_base
                    ctypes.c_size_t,  # out_stride
                    ctypes.c_int,  # out_h
                    ctypes.c_int,  # out_w
                    ctypes.c_int,  # layout
                    ctypes.c_int,  # crop_mode
                    ctypes.c_int,  # exp_x
                    ctypes.c_int,  # exp_y
                    ctypes.c_int,  # exp_w
                    ctypes.c_int,  # exp_h
                    ctypes.c_double,  # scale_min
                    ctypes.c_double,  # scale_max
                    ctypes.c_double,  # ratio_min
                    ctypes.c_double,  # ratio_max
                    ctypes.c_void_p,  # const uint64_t* seeds
                    ctypes.c_int,  # use_roi_accel
                    ctypes.c_int,  # fast_mode
                    ctypes.c_void_p,  # int* rc_out
                ]
                lib.decode_jpeg_batch.restype = ctypes.c_int
            if hasattr(lib, "decode_jpeg_batch_mt"):
                lib.decode_jpeg_batch_mt.argtypes = [
                    ctypes.c_void_p,  # const uintptr_t* jpeg_ptrs
                    ctypes.c_void_p,  # const size_t* jpeg_lens
                    ctypes.c_int,  # count
                    ctypes.c_void_p,  # uint8_t* out_base
                    ctypes.c_size_t,  # out_stride
                    ctypes.c_int,  # out_h
                    ctypes.c_int,  # out_w
                    ctypes.c_int,  # layout
                    ctypes.c_int,  # crop_mode
                    ctypes.c_int,  # exp_x
                    ctypes.c_int,  # exp_y
                    ctypes.c_int,  # exp_w
                    ctypes.c_int,  # exp_h
                    ctypes.c_double,  # scale_min
                    ctypes.c_double,  # scale_max
                    ctypes.c_double,  # ratio_min
                    ctypes.c_double,  # ratio_max
                    ctypes.c_void_p,  # const uint64_t* seeds
                    ctypes.c_int,  # use_roi_accel
                    ctypes.c_int,  # fast_mode
                    ctypes.c_void_p,  # int* rc_out
                    ctypes.c_int,  # num_threads
                ]
                lib.decode_jpeg_batch_mt.restype = ctypes.c_int
        except OSError:
            _NATIVE_INITIALIZED = True
            return None

        for cand in _discover_libjpeg_candidates():
            if lib.fused_jpeg_init(cand.encode("utf-8")) == 0:
                _NATIVE_LIB = lib
                _NATIVE_INFO = {
                    "available": True,
                    "libjpeg_path": cand,
                    "abi_version": int(lib.fused_jpeg_abi_version()),
                    "roi_accel": bool(lib.fused_jpeg_has_roi_accel()),
                }
                _NATIVE_INITIALIZED = True
                return _NATIVE_LIB

        _NATIVE_INITIALIZED = True
        return None


def _reset_native_cache_for_testing() -> None:
    """Reset the cached native handle (internal test helper)."""
    global _NATIVE_INITIALIZED, _NATIVE_LIB, _NATIVE_INFO, _FALLBACK_WARNED
    global _DEFAULT_JPEG_DECODER_CACHE
    with _DEFAULT_JPEG_DECODER_LOCK:
        _DEFAULT_JPEG_DECODER_CACHE = None
        with _NATIVE_LOCK:
            _NATIVE_INITIALIZED = False
            _NATIVE_LIB = None
            _NATIVE_INFO = dict(_EMPTY_BACKEND_INFO)
            _FALLBACK_WARNED = False


def _is_native_disabled() -> bool:
    disabled = os.environ.get("LITDATA_FUSED_JPEG_DISABLE", "").strip().lower()
    return disabled in ("1", "true", "yes", "on")


def _get_default_jpeg_decoder() -> FusedJPEGDecoder:
    """Return the process-shared default native-resolution ``FusedJPEGDecoder()`` (CHW RGB)."""
    global _DEFAULT_JPEG_DECODER_CACHE
    want_native = not _is_native_disabled()
    cached = _DEFAULT_JPEG_DECODER_CACHE
    if cached is not None and cached[0] == want_native:
        return cached[1]
    with _DEFAULT_JPEG_DECODER_LOCK:
        cached = _DEFAULT_JPEG_DECODER_CACHE
        if cached is None or cached[0] != want_native:
            dec = FusedJPEGDecoder()
            _DEFAULT_JPEG_DECODER_CACHE = (want_native, dec)
            return dec
        return cached[1]


class _FastRng:
    """Exact Python port of the C++ SplitMix64 -> xoshiro256** PRNG."""

    __slots__ = ("_s0", "_s1", "_s2", "_s3")

    def __init__(self, seed: int) -> None:
        z = (seed + 0x9E3779B97F4A7C15) & _MASK64
        s = [0, 0, 0, 0]
        for i in range(4):
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
            s[i] = (z ^ (z >> 31)) & _MASK64
            z = (z + 0x9E3779B97F4A7C15) & _MASK64
        self._s0, self._s1, self._s2, self._s3 = s

    @staticmethod
    def _rotl(x: int, k: int) -> int:
        return ((x << k) | (x >> (64 - k))) & _MASK64

    def next_u64(self) -> int:
        s0, s1, s2, s3 = self._s0, self._s1, self._s2, self._s3
        res = (self._rotl((s1 * 5) & _MASK64, 7) * 9) & _MASK64
        t = (s1 << 17) & _MASK64
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = self._rotl(s3, 45)
        self._s0, self._s1, self._s2, self._s3 = s0, s1, s2, s3
        return res

    def uniform(self, lo: float, hi: float) -> float:
        u = (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)
        return lo + u * (hi - lo)

    def randint(self, lo: int, hi_inclusive: int) -> int:
        if hi_inclusive <= lo:
            return lo
        span = hi_inclusive - lo + 1
        return lo + (self.next_u64() % span)


def _parse_exif_orientation(data: bytes | bytearray | memoryview, seg_start: int, seg_end: int) -> int:
    if seg_start + 14 > seg_end or data[seg_start : seg_start + 6] != b"Exif\x00\x00":
        return 1
    tiff_start = seg_start + 6
    endian = data[tiff_start : tiff_start + 2]
    if endian == b"II":
        prefix = "<"
    elif endian == b"MM":
        prefix = ">"
    else:
        return 1
    magic = struct.unpack_from(f"{prefix}H", data, tiff_start + 2)[0]
    if magic != 42:
        return 1
    ifd_off = struct.unpack_from(f"{prefix}I", data, tiff_start + 4)[0]
    ifd_pos = tiff_start + ifd_off
    if ifd_off < 8 or ifd_pos + 2 > seg_end:
        return 1
    num_entries = struct.unpack_from(f"{prefix}H", data, ifd_pos)[0]
    entry_pos = ifd_pos + 2
    max_entries = min(num_entries, (seg_end - entry_pos) // 12)
    entry_fmt = f"{prefix}HHI"
    short_fmt = f"{prefix}H"
    long_fmt = f"{prefix}I"
    for _ in range(max_entries):
        tag, typ, count = struct.unpack_from(entry_fmt, data, entry_pos)
        if tag == 0x0112:
            if count == 1:
                if typ == 3:
                    orient = int(struct.unpack_from(short_fmt, data, entry_pos + 8)[0])
                elif typ == 1:
                    orient = int(data[entry_pos + 8])
                elif typ == 4:
                    orient = int(struct.unpack_from(long_fmt, data, entry_pos + 8)[0])
                else:
                    return 2
                return orient if 1 <= orient <= 8 else 1
            return 1
        entry_pos += 12
    return 1


def _jpeg_exif_orientation(data: bytes | bytearray | memoryview) -> int:
    """Fast JPEG header scan returning EXIF Orientation (1 if absent/normal, 2..8 if rotated)."""
    if isinstance(data, memoryview):
        if not data.c_contiguous:
            data = data.tobytes()
        elif data.ndim != 1 or data.format != "B":
            data = data.cast("B")
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return 1
    pos = 2
    while pos < n:
        if data[pos] != 0xFF:
            return 1
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return 1
        marker = data[pos]
        pos += 1
        if marker in (0xDA, 0xD9):  # SOS or EOI
            return 1
        if marker in (0x00, 0x01, 0xD8) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > n:
            return 1
        seg_len = (data[pos] << 8) | data[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return 1
        if marker == 0xE1 and seg_len >= 16:
            seg_start = pos + 2
            if data[seg_start : seg_start + 6] == b"Exif\x00\x00":
                orient = _parse_exif_orientation(data, seg_start, pos + seg_len)
                if orient != 1:
                    return orient
        pos += seg_len
    return 1


def _compute_crop_box_py(
    orig_w: int,
    orig_h: int,
    mode: str,
    scale: tuple[float, float],
    ratio: tuple[float, float],
    crop_ratio: float,
    crop_box: tuple[int, int, int, int] | None,
    seed: int,
) -> tuple[int, int, int, int]:
    if mode == "full":
        return 0, 0, orig_w, orig_h
    if mode == "center":
        frac = crop_ratio if 0.0 < crop_ratio <= 1.0 else 0.875
        side = max(1, _round_half_away(min(orig_w, orig_h) * frac))
        cw = min(side, orig_w)
        ch = min(side, orig_h)
        return (orig_w - cw) // 2, (orig_h - ch) // 2, cw, ch
    if mode == "explicit":
        assert crop_box is not None
        ex, ey, ew, eh = crop_box
        cx = max(0, min(ex, orig_w - 1))
        cy = max(0, min(ey, orig_h - 1))
        cw = max(1, min(ew, orig_w - cx))
        ch = max(1, min(eh, orig_h - cy))
        return cx, cy, cw, ch

    # mode == "rrc" (matches C++ FastRng + torchvision RandomResizedCrop)
    rng = _FastRng(seed)
    area = float(orig_w * orig_h)
    log_rmin = math.log(ratio[0])
    log_rmax = math.log(ratio[1])
    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(log_rmin, log_rmax))
        prod = target_area * aspect
        quot = target_area / aspect
        if not (math.isfinite(prod) and math.isfinite(quot) and prod >= 0.0 and quot >= 0.0):
            continue
        wf = math.sqrt(prod)
        hf = math.sqrt(quot)
        if not (math.isfinite(wf) and math.isfinite(hf)) or wf > float(orig_w) + 0.5 or hf > float(orig_h) + 0.5:
            continue
        w = _round_half_away(wf)
        h = _round_half_away(hf)
        if 0 < w <= orig_w and 0 < h <= orig_h:
            cx = rng.randint(0, orig_w - w)
            cy = rng.randint(0, orig_h - h)
            return cx, cy, w, h

    in_ratio = orig_w / float(orig_h)
    if in_ratio < ratio[0]:
        cw = orig_w
        chf = cw / ratio[0]
        ch = orig_h if (not math.isfinite(chf) or chf >= float(orig_h)) else max(1, _round_half_away(chf))
    elif in_ratio > ratio[1]:
        ch = orig_h
        cwf = ch * ratio[1]
        cw = orig_w if (not math.isfinite(cwf) or cwf >= float(orig_w)) else max(1, _round_half_away(cwf))
    else:
        cw = orig_w
        ch = orig_h
    cw = min(cw, orig_w)
    ch = min(ch, orig_h)
    return (orig_w - cw) // 2, (orig_h - ch) // 2, cw, ch


def _decode_fallback(
    data: bytes | bytearray | memoryview,
    out_h: int,
    out_w: int,
    *,
    layout: str,
    mode: str,
    scale: tuple[float, float],
    ratio: tuple[float, float],
    crop_ratio: float,
    crop_box: tuple[int, int, int, int] | None,
    seed: int,
) -> torch.Tensor:
    """Fallback decoder using PIL.Image (with EXIF orientation handling)."""
    raw = data if isinstance(data, bytes) else bytes(data)
    if not raw:
        raise ValueError("Failed to decode JPEG: empty buffer.")

    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw)) as img:
            w0, h0 = img.size
            if w0 <= 0 or h0 <= 0 or w0 > _MAX_DIM or h0 > _MAX_DIM or w0 * h0 > _MAX_IMAGE_PIXELS:
                raise _ImagePixelLimitError(
                    f"Failed to decode JPEG: image dimensions {(w0, h0)} exceed maximum allowed pixel limit."
                )
            img.load()
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            orig_w, orig_h = rgb.size
            cx, cy, cw, ch = _compute_crop_box_py(orig_w, orig_h, mode, scale, ratio, crop_ratio, crop_box, seed)
            cropped_img = rgb.crop((cx, cy, cx + cw, cy + ch))
            if (cw, ch) != (out_w, out_h):
                cropped_img = cropped_img.resize((out_w, out_h), Image.Resampling.BILINEAR)
            arr = np.asarray(cropped_img, dtype=np.uint8)
    except _ImagePixelLimitError:
        raise
    except Image.DecompressionBombError as exc:
        raise _ImagePixelLimitError(f"Failed to decode JPEG via PIL (exceeds maximum pixel limit): {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to decode JPEG via PIL: {exc}") from exc

    t = torch.from_numpy(arr.copy())
    if layout == "CHW":
        return t.permute(2, 0, 1).contiguous()
    return t


def _decode_native_fallback(
    data: bytes | bytearray | memoryview,
    *,
    layout: str,
) -> torch.Tensor:
    """Decode full-resolution image bytes via PIL (handling EXIF orientation and non-JPEG images)."""
    raw = data if isinstance(data, bytes) else bytes(data)
    if not raw:
        raise ValueError("Failed to decode JPEG: empty buffer.")

    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw)) as img:
            w0, h0 = img.size
            if w0 <= 0 or h0 <= 0 or w0 > _MAX_DIM or h0 > _MAX_DIM or w0 * h0 > _MAX_IMAGE_PIXELS:
                raise _ImagePixelLimitError(
                    f"Failed to decode JPEG: image dimensions {(w0, h0)} exceed maximum allowed pixel limit."
                )
            img.load()
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
    except _ImagePixelLimitError:
        raise
    except Image.DecompressionBombError as exc:
        raise _ImagePixelLimitError(f"Failed to decode JPEG via PIL (exceeds maximum pixel limit): {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to decode JPEG via PIL: {exc}") from exc

    t = torch.from_numpy(arr.copy())
    if layout == "CHW":
        return t.permute(2, 0, 1).contiguous()
    return t


class FusedJPEGDecoder(Serializer):
    """GIL-free fused ``libjpeg-turbo`` decoder (native full-res default, or fused ROI + IDCT + resize).

    By default (``output_size=None``), decodes JPEG bytes directly at their native resolution
    into a ``[3, H, W]`` ``uint8`` RGB tensor via GIL-free ``libjpeg-turbo`` SIMD with zero
    resampling or intermediate PIL objects.

    When ``output_size`` is specified (e.g. ``FusedJPEGDecoder(224)``), performs a single-pass
    fused ROI + power-of-two IDCT + separable bilinear resize straight into a fixed-size
    ``uint8`` tensor (``[H, W, 3]`` or ``[3, H, W]``):

    1. Parses only the JPEG header to sample the crop box (``rrc``, ``center``, ``full``,
       or ``explicit``).
    2. Selects the smallest **power-of-two** IDCT downscale factor ``{1, 2, 4, 8}/8``
       that preserves ``>= output_size`` pixels (keeping ``libjpeg-turbo`` on its SIMD
       AVX2/SSE2/NEON IDCT fast path; non-power-of-two factors fall back to scalar C).
    3. Restricts decompression to the crop ROI via ``jpeg_crop_scanline`` +
       ``jpeg_skip_scanlines`` + early ``jpeg_abort_decompress``.
    4. Runs a 2-row-cached Q8 fixed-point separable bilinear resize straight into the
       caller's destination buffer (e.g. a :class:`PinnedBatchRing` slice).

    ``FusedJPEGDecoder`` is used automatically by default for JPEG images in LitData.
    Pass an explicit instance (or ``image_size=224`` on ``repo.stream()``/``dataloader()``)
    when you want fused resize/crop acceleration.

    Args:
        output_size: Optional target ``(height, width)`` or integer ``size`` for fixed-size
            fused ROI+resize output. ``None`` (default) decodes at native full resolution.
        mode: Crop mode — ``"full"`` (default when ``output_size=None``), ``"rrc"`` (default
            when ``output_size`` is set), ``"center"``, or ``"explicit"``.
        scale: Area scale range ``(min_scale, max_scale)`` for ``mode="rrc"``.
        ratio: Aspect ratio range ``(min_ratio, max_ratio)`` for ``mode="rrc"``.
        crop_ratio: Side fraction for ``mode="center"`` (default ``0.875``, i.e. 224/256).
        layout: Output channel layout: ``"CHW"`` (default when ``output_size=None``) or
            ``"HWC"`` (default when ``output_size`` is set; fastest and gives free
            ``channels_last`` on GPU after ``.permute(0, 3, 1, 2)``).
        use_roi_accel: Enable power-of-two IDCT scaling + ``jpeg_crop_scanline`` +
            ``jpeg_skip_scanlines`` (default ``True``).
        fast_mode: Use ``JDCT_IFAST`` and disable fancy chroma upsampling for extra speed
            at a slight PSNR tradeoff (default ``False``).
        seed: Optional base RNG seed for ``mode="rrc"``. Each call advances an internal
            thread-safe counter mixed with ``seed``.
        crop_box: Explicit ``(x, y, width, height)`` box required when ``mode="explicit"``.
    """

    _CLONE_COUNTER: int = 0
    _CLONE_LOCK: threading.Lock = threading.Lock()

    def __init__(
        self,
        output_size: int | tuple[int, int] | None = None,
        *,
        mode: Literal["rrc", "center", "full", "explicit"] | None = None,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        crop_ratio: float = 0.875,
        layout: Literal["HWC", "CHW"] | None = None,
        use_roi_accel: bool = True,
        fast_mode: bool = False,
        seed: int | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        out_h: int | None
        out_w: int | None
        if output_size is None:
            out_h = None
            out_w = None
            eff_mode: Literal["rrc", "center", "full", "explicit"] = "full" if mode is None else mode
            eff_layout: Literal["HWC", "CHW"] = "CHW" if layout is None else layout
            if eff_mode != "full":
                raise ValueError("`output_size` is required when `mode` is not 'full'.")
        else:
            if isinstance(output_size, bool):
                raise ValueError(f"`output_size` must be an int or (height, width) tuple, got {output_size!r}.")
            if isinstance(output_size, (int, np.integer)):
                out_h = out_w = int(output_size)
            elif isinstance(output_size, (tuple, list)) and len(output_size) == 2:
                out_h = _require_int(output_size[0], "output_size[0]")
                out_w = _require_int(output_size[1], "output_size[1]")
            else:
                raise ValueError(f"`output_size` must be an int or (height, width) tuple, got {output_size!r}.")
            if not (0 < out_h <= _MAX_DIM and 0 < out_w <= _MAX_DIM):
                raise ValueError(f"`output_size` dimensions must be in [1, {_MAX_DIM}], got {(out_h, out_w)!r}.")
            if out_h * out_w > _MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"`output_size` exceeds maximum pixel count {_MAX_IMAGE_PIXELS}, got {(out_h, out_w)!r}."
                )
            eff_mode = "rrc" if mode is None else mode
            eff_layout = "HWC" if layout is None else layout

        if eff_mode not in _CROP_MODE_MAP:
            raise ValueError(f"`mode` must be one of {tuple(_CROP_MODE_MAP)}, got {eff_mode!r}.")
        if eff_layout not in _LAYOUT_MAP:
            raise ValueError(f"`layout` must be 'HWC' or 'CHW', got {eff_layout!r}.")

        if not isinstance(scale, (tuple, list)) or len(scale) != 2:
            raise ValueError(f"`scale` must be a (min, max) tuple, got {scale!r}.")
        s_min = _require_finite_float(scale[0], "scale[0]")
        s_max = _require_finite_float(scale[1], "scale[1]")
        if not (0.0 < s_min <= s_max <= 1.0):
            raise ValueError(f"`scale` must satisfy 0 < min <= max <= 1.0, got {scale!r}.")

        if not isinstance(ratio, (tuple, list)) or len(ratio) != 2:
            raise ValueError(f"`ratio` must be a (min, max) tuple, got {ratio!r}.")
        r_min = _require_finite_float(ratio[0], "ratio[0]")
        r_max = _require_finite_float(ratio[1], "ratio[1]")
        if not (0.0 < r_min <= r_max):
            raise ValueError(f"`ratio` must satisfy 0 < min <= max, got {ratio!r}.")

        cr = _require_finite_float(crop_ratio, "crop_ratio")
        if not (0.0 < cr <= 1.0):
            raise ValueError(f"`crop_ratio` must be in (0, 1], got {crop_ratio!r}.")

        validated_box: tuple[int, int, int, int] | None = None
        if eff_mode == "explicit" or crop_box is not None:
            if not isinstance(crop_box, (tuple, list)) or len(crop_box) != 4:
                raise ValueError("`crop_box=(x, y, w, h)` is required when `mode='explicit'`.")
            ex = _require_int(crop_box[0], "crop_box[0]")
            ey = _require_int(crop_box[1], "crop_box[1]")
            ew = _require_int(crop_box[2], "crop_box[2]")
            eh = _require_int(crop_box[3], "crop_box[3]")
            if ew <= 0 or eh <= 0:
                raise ValueError(f"`crop_box` width and height must be > 0, got {crop_box!r}.")
            if not all(_INT32_MIN <= v <= _INT32_MAX for v in (ex, ey, ew, eh)):
                raise ValueError(f"`crop_box` values must fit in int32, got {crop_box!r}.")
            validated_box = (ex, ey, ew, eh)

        seed_int: int | None = None
        if seed is not None:
            seed_int = _require_int(seed, "seed")

        self.out_h = out_h
        self.out_w = out_w
        self.mode = eff_mode
        self._mode_id = _CROP_MODE_MAP[eff_mode]
        self.scale = (s_min, s_max)
        self.ratio = (r_min, r_max)
        self.crop_ratio = cr
        self.layout = eff_layout
        self._layout_id = _LAYOUT_MAP[eff_layout]
        self.use_roi_accel = bool(use_roi_accel)
        self.fast_mode = bool(fast_mode)
        self.crop_box = validated_box
        self._seed = seed_int
        self._base_seed = (seed_int & _MASK64) if seed_int is not None else int.from_bytes(os.urandom(8), "little")
        self._counter_lock = threading.Lock()
        self._thread_state = threading.local()
        self._thread_counters: weakref.WeakKeyDictionary[threading.Thread, list[int]] = weakref.WeakKeyDictionary()
        self._retired_counters: collections.deque[tuple[list[int], int]] = collections.deque()
        self._retired_counter = 0
        self._thread_seq = 0
        self._reset_gen = 0
        self._worker_mixed = False
        self._fork_reseed_pending = False
        self._pid = os.getpid()
        with _LIVE_DECODERS_LOCK:
            _LIVE_DECODERS.add(self)

        self._lib = _load_native_lib()
        if self._lib is None and not _is_native_disabled():
            self._warn_fallback_once()

    @staticmethod
    def _warn_fallback_once() -> None:
        global _FALLBACK_WARNED
        with _NATIVE_LOCK:
            if _FALLBACK_WARNED:
                return
            _FALLBACK_WARNED = True
        warnings.warn(
            "FusedJPEGDecoder native libjpeg-turbo helper is unavailable on this machine; "
            "falling back to PIL decoding.",
            UserWarning,
            stacklevel=3,
        )

    @property
    def output_shape(self) -> tuple[int, int, int] | None:
        """Shape of each decoded uint8 image tensor, or ``None`` for native-resolution mode."""
        if self.out_h is None or self.out_w is None:
            return None
        if self.layout == "HWC":
            return (self.out_h, self.out_w, 3)
        return (3, self.out_h, self.out_w)

    @property
    def is_native_available(self) -> bool:
        """Whether the native GIL-free ``libjpeg-turbo`` backend is active."""
        return self._lib is not None

    @property
    def backend_info(self) -> dict[str, Any]:
        """Diagnostic metadata for the loaded native ``libjpeg-turbo`` library."""
        if self._lib is None:
            return dict(_EMPTY_BACKEND_INFO)
        return dict(_NATIVE_INFO)

    def _ensure_fork_safe_counter_lock(self) -> tuple[int, threading.Lock]:
        cur_pid = os.getpid()
        if self._pid != cur_pid:
            with _FORK_RESET_LOCK:
                if self._pid != cur_pid:
                    # Fork child fallback: parent's lock may be held by a vanished thread.
                    # Reset per-process lock and counter state atomically before returning.
                    self._counter_lock = threading.Lock()
                    self._thread_seq = 0
                    self._thread_counters = weakref.WeakKeyDictionary()
                    self._retired_counters = collections.deque()
                    self._retired_counter = 0
                    self._worker_mixed = False
                    self._fork_reseed_pending = True
                    self._pid = cur_pid
        return cur_pid, self._counter_lock

    def _drain_retired_counters_locked(self) -> None:
        q = self._retired_counters
        while True:
            try:
                cell, rgen = q.popleft()
            except IndexError:
                break
            if rgen == self._reset_gen and cell[0]:
                self._retired_counter += cell[0]
                cell[0] = 0

    def _prune_dead_thread_counters_locked(self) -> None:
        self._drain_retired_counters_locked()
        dead = [(th, cell) for th, cell in list(self._thread_counters.items()) if not th.is_alive()]
        for th, cell in dead:
            self._thread_counters.pop(th, None)
            if cell[0]:
                self._retired_counter += cell[0]
                cell[0] = 0
        self._drain_retired_counters_locked()

    @property
    def _counter(self) -> int:
        _, lock = self._ensure_fork_safe_counter_lock()
        with lock:
            self._prune_dead_thread_counters_locked()
            items = list(self._thread_counters.items())
            self._drain_retired_counters_locked()
            return self._retired_counter + sum(cell[0] for _, cell in items)

    @_counter.setter
    def _counter(self, value: int) -> None:
        cur_pid, lock = self._ensure_fork_safe_counter_lock()
        with lock:
            self._pid = cur_pid
            self._reset_gen += 1
            for cell in list(self._thread_counters.values()):
                cell[0] = 0
            self._thread_counters = weakref.WeakKeyDictionary()
            self._retired_counters.clear()
            self._retired_counter = int(value)
            self._thread_seq = 0

    def _get_thread_rng_state(self) -> Any:
        """Return lock-free per-thread ``(base_seed, counter)`` state, re-seeding cleanly on fork."""
        tl = self._thread_state
        fgen = _FORK_GEN
        rgen = self._reset_gen
        if getattr(tl, "fork_gen", -1) != fgen or getattr(tl, "reset_gen", -1) != rgen:
            cur_pid, lock = self._ensure_fork_safe_counter_lock()
            with lock:
                rgen = self._reset_gen
                fork_reseed = self._fork_reseed_pending
                self._prune_dead_thread_counters_locked()
                thread_idx = self._thread_seq
                self._thread_seq += 1
                base = self._base_seed
                worker_info = torch.utils.data.get_worker_info()
                if not self._worker_mixed and worker_info is not None:
                    worker_id = int(worker_info.id)
                    worker_seed = int(getattr(worker_info, "seed", 0)) & _MASK64
                    worker_mix = ((worker_id + 1) * 0x9E3779B97F4A7C15 + worker_seed * 0xBF58476D1CE4E5B9) & _MASK64
                    base = _splitmix64(base ^ worker_mix)
                    self._base_seed = base
                    self._worker_mixed = True
                    self._fork_reseed_pending = False
                elif fork_reseed:
                    entropy = int.from_bytes(os.urandom(8), "little") if self._seed is None else cur_pid
                    base = _splitmix64(base ^ (entropy & _MASK64))
                    self._base_seed = base
                    self._worker_mixed = True
                    self._fork_reseed_pending = False
                if thread_idx > 0:
                    base = _splitmix64(base ^ ((thread_idx * 0x9E3779B97F4A7C15) & _MASK64))
                cur_thread = threading.current_thread()
                prev_cell = self._thread_counters.get(cur_thread)
                if prev_cell is not None and prev_cell[0]:
                    self._retired_counter += prev_cell[0]
                    prev_cell[0] = 0
                cell = [0]
                self._thread_counters[cur_thread] = cell
                weakref.finalize(cur_thread, _retire_thread_counter, weakref.ref(self), cell, rgen)
            tl.fork_gen = fgen
            tl.reset_gen = rgen
            tl.base_seed = base
            tl.cell = cell
        return tl

    def _next_seed(self, seed: int | None) -> int:
        if seed is not None:
            return _require_int(seed, "seed") & _MASK64
        tl = self._get_thread_rng_state()
        cell = tl.cell
        seq = cell[0]
        cell[0] = seq + 1
        # SplitMix64 mixing so sequential worker calls never collide across threads.
        z = (tl.base_seed + seq * 0x9E3779B97F4A7C15) & _MASK64
        return ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64

    def _next_seeds_u64(self, count: int) -> np.ndarray:
        tl = self._get_thread_rng_state()
        cell = tl.cell
        seq0 = cell[0]
        cell[0] = seq0 + count
        base = tl.base_seed
        idx = np.arange(count, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = np.uint64(base & _MASK64) + (np.uint64(seq0 & _MASK64) + idx) * np.uint64(0x9E3779B97F4A7C15)
            return (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)

    def _validate_batch_dst(self, dst: torch.Tensor, count: int) -> None:
        out_shape = self.output_shape
        if out_shape is None:
            raise ValueError("`output_size` must be set on FusedJPEGDecoder to decode into a fixed batch tensor.")
        expected = (count, *out_shape)
        if dst.dtype != torch.uint8 or dst.device.type != "cpu" or tuple(dst.shape) != expected:
            raise ValueError(
                f"`dst` must be a CPU uint8 tensor with shape {expected}, "
                f"got dtype={dst.dtype}, device={dst.device}, shape={tuple(dst.shape)}."
            )
        if dst.layout != torch.strided or not dst.is_contiguous():
            raise ValueError("`dst` must be a contiguous strided tensor in memory.")
        if dst.is_inference() and not torch.is_inference_mode_enabled():
            raise ValueError("Cannot write into an inference tensor outside `torch.inference_mode()`.")
        if not dst.numpy().flags.writeable:
            raise ValueError("`dst` must be backed by a writable buffer.")

    def _dispatch_native_batch(
        self,
        lib: Any,
        ptrs: np.ndarray,
        lens: np.ndarray,
        count: int,
        dst: torch.Tensor,
        seeds: np.ndarray,
        rc_out: np.ndarray,
        num_threads: int,
    ) -> int:
        ex, ey, ew, eh = self.crop_box if self.crop_box is not None else (0, 0, 0, 0)
        scale_min = self.crop_ratio if self._mode_id == 1 else self.scale[0]
        assert self.out_h is not None
        assert self.out_w is not None
        stride = int(self.out_h) * int(self.out_w) * 3
        eff_threads = int(num_threads) if num_threads > 1 else 1
        args = (
            int(ptrs.ctypes.data),
            int(lens.ctypes.data),
            count,
            int(dst.data_ptr()),
            stride,
            self.out_h,
            self.out_w,
            self._layout_id,
            self._mode_id,
            ex,
            ey,
            ew,
            eh,
            scale_min,
            self.scale[1],
            self.ratio[0],
            self.ratio[1],
            int(seeds.ctypes.data),
            1 if self.use_roi_accel else 0,
            1 if self.fast_mode else 0,
            int(rc_out.ctypes.data),
        )
        if eff_threads > 1 and hasattr(lib, "decode_jpeg_batch_mt"):
            return int(lib.decode_jpeg_batch_mt(*args, eff_threads))
        return int(lib.decode_jpeg_batch(*args))

    def decode_batch_ptrs_into(
        self,
        ptrs: np.ndarray,
        lens: np.ndarray,
        count: int,
        dst: torch.Tensor,
        *,
        num_threads: int = 1,
    ) -> torch.Tensor:
        """Decode ``count`` JPEG buffers addressed by raw C pointers ``(ptrs, lens)`` directly into ``dst``.

        Caller MUST keep the underlying backing memory (e.g. the Rust ``PyLdv2BufferSlice`` keepalive)
        alive for the duration of this call. Zero per-image Python objects are allocated on the fast path.
        """
        if count <= 0:
            return dst
        self._validate_batch_dst(dst, count)
        assert self.out_h is not None
        assert self.out_w is not None
        if not isinstance(ptrs, np.ndarray) or not isinstance(lens, np.ndarray):
            raise ValueError("`ptrs` and `lens` must be 1-D C-contiguous uintp NumPy arrays.")
        if ptrs.ndim != 1 or lens.ndim != 1:
            raise ValueError(f"`ptrs` and `lens` must be 1-D arrays, got ndim={ptrs.ndim} and {lens.ndim}.")
        if not ptrs.flags.c_contiguous or not lens.flags.c_contiguous:
            raise ValueError("`ptrs` and `lens` must be C-contiguous NumPy arrays.")
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        valid_dtypes = (np.dtype(np.uintp), np.dtype(np.uint64)) if ptr_size == 8 else (np.dtype(np.uintp),)
        if ptrs.dtype not in valid_dtypes or lens.dtype not in valid_dtypes:
            raise ValueError(
                f"`ptrs` and `lens` must have pointer-width unsigned integer dtype (uintp), "
                f"got {ptrs.dtype} and {lens.dtype}."
            )
        if len(ptrs) < count or len(lens) < count:
            raise ValueError("`ptrs` and `lens` must have length >= `count`.")

        lib = self._lib
        if lib is None or not hasattr(lib, "decode_jpeg_batch"):
            for i in range(count):
                ln = int(lens[i])
                p = int(ptrs[i])
                raw = ctypes.string_at(p, ln) if (p != 0 and ln > 0) else b""
                self.decode_into(raw, dst[i])
            return dst

        seeds = self._next_seeds_u64(count)
        rc_out = np.empty(count, dtype=np.int32)
        non_zero = self._dispatch_native_batch(lib, ptrs, lens, count, dst, seeds, rc_out, num_threads)
        if non_zero < 0:
            raise RuntimeError(f"Native JPEG batch decode failed (error code {non_zero}).")

        if non_zero > 0:
            for i in range(count):
                rc = int(rc_out[i])
                if rc == 0:
                    continue
                ln = int(lens[i])
                p = int(ptrs[i])
                if rc in (-99, -10) and p != 0 and ln > 0:
                    decoded = _decode_fallback(
                        ctypes.string_at(p, ln),
                        self.out_h,
                        self.out_w,
                        layout=self.layout,
                        mode=self.mode,
                        scale=self.scale,
                        ratio=self.ratio,
                        crop_ratio=self.crop_ratio,
                        crop_box=self.crop_box,
                        seed=int(seeds[i]),
                    )
                    dst[i].copy_(decoded)
                elif rc == -8 and p != 0 and ln > 0:
                    try:
                        decoded = _decode_fallback(
                            ctypes.string_at(p, ln),
                            self.out_h,
                            self.out_w,
                            layout=self.layout,
                            mode=self.mode,
                            scale=self.scale,
                            ratio=self.ratio,
                            crop_ratio=self.crop_ratio,
                            crop_box=self.crop_box,
                            seed=int(seeds[i]),
                        )
                        dst[i].copy_(decoded)
                    except _ImagePixelLimitError:
                        raise
                    except Exception as exc:
                        raise ValueError(f"Failed to decode JPEG image (native error code {rc}).") from exc
                elif rc == -4:
                    raise _ImagePixelLimitError(
                        f"JPEG image exceeds maximum allowed pixel limit (native error code {rc})."
                    )
                else:
                    if ln == 0:
                        raise ValueError("Failed to decode JPEG: empty buffer.")
                    raise ValueError(f"Failed to decode JPEG image (native error code {rc}).")
        return dst

    def decode_batch_into(
        self,
        buffers: Any,
        dst: torch.Tensor,
        *,
        num_threads: int = 1,
    ) -> torch.Tensor:
        """Decode a batch of JPEG buffers directly into a contiguous 4D ``uint8`` CPU tensor ``dst``.

        Uses a single GIL-free native C++ batch call when ``libjpeg-turbo`` is available,
        falling back cleanly to PIL only for individual images with non-identity EXIF orientation.
        """
        count = len(buffers)
        if count == 0:
            return dst
        self._validate_batch_dst(dst, count)
        assert self.out_h is not None
        assert self.out_w is not None

        lib = self._lib
        if lib is None or not hasattr(lib, "decode_jpeg_batch"):
            for i in range(count):
                self.decode_into(buffers[i], dst[i])
            return dst

        ptrs = np.empty(count, dtype=np.uintp)
        lens = np.empty(count, dtype=np.uintp)
        # Hold references to any temporary NumPy views/copies until the C++ batch returns.
        keepalive: list[Any] = []
        for i in range(count):
            buf = buffers[i]
            if isinstance(buf, memoryview):
                if not buf.c_contiguous:
                    buf = buf.tobytes()
                elif buf.ndim != 1 or buf.format != "B":
                    buf = buf.cast("B")
            arr = np.frombuffer(buf, dtype=np.uint8)
            keepalive.append(arr)
            ptrs[i] = int(arr.ctypes.data) if arr.size > 0 else 0
            lens[i] = int(arr.size)

        seeds = self._next_seeds_u64(count)
        rc_out = np.empty(count, dtype=np.int32)
        non_zero = self._dispatch_native_batch(lib, ptrs, lens, count, dst, seeds, rc_out, num_threads)
        del keepalive
        if non_zero < 0:
            raise RuntimeError(f"Native JPEG batch decode failed (error code {non_zero}).")
        if non_zero > 0:
            for i in range(count):
                rc = int(rc_out[i])
                if rc == 0:
                    continue
                if rc in (-99, -10) and lens[i] > 0:
                    decoded = _decode_fallback(
                        buffers[i],
                        self.out_h,
                        self.out_w,
                        layout=self.layout,
                        mode=self.mode,
                        scale=self.scale,
                        ratio=self.ratio,
                        crop_ratio=self.crop_ratio,
                        crop_box=self.crop_box,
                        seed=int(seeds[i]),
                    )
                    dst[i].copy_(decoded)
                elif rc == -8 and lens[i] > 0:
                    try:
                        decoded = _decode_fallback(
                            buffers[i],
                            self.out_h,
                            self.out_w,
                            layout=self.layout,
                            mode=self.mode,
                            scale=self.scale,
                            ratio=self.ratio,
                            crop_ratio=self.crop_ratio,
                            crop_box=self.crop_box,
                            seed=int(seeds[i]),
                        )
                        dst[i].copy_(decoded)
                    except _ImagePixelLimitError:
                        raise
                    except Exception as exc:
                        raise ValueError(f"Failed to decode JPEG image (native error code {rc}).") from exc
                elif rc == -4:
                    raise _ImagePixelLimitError(
                        f"JPEG image exceeds maximum allowed pixel limit (native error code {rc})."
                    )
                else:
                    if lens[i] == 0:
                        raise ValueError("Failed to decode JPEG: empty buffer.")
                    raise ValueError(f"Failed to decode JPEG image (native error code {rc}).")
        return dst

    def decode_into(
        self,
        data: bytes | bytearray | memoryview,
        dst: torch.Tensor,
        *,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Decode JPEG bytes directly into a preallocated contiguous ``uint8`` CPU tensor ``dst``."""
        expected = self.output_shape
        if expected is None:
            raise ValueError("`output_size` must be set on FusedJPEGDecoder to use `decode_into`.")
        assert self.out_h is not None
        assert self.out_w is not None
        if dst.dtype != torch.uint8 or dst.device.type != "cpu" or tuple(dst.shape) != expected:
            raise ValueError(
                f"`dst` must be a CPU uint8 tensor with shape {expected}, "
                f"got dtype={dst.dtype}, device={dst.device}, shape={tuple(dst.shape)}."
            )
        if dst.layout != torch.strided or not dst.is_contiguous():
            raise ValueError("`dst` must be a contiguous strided tensor in memory.")
        if dst.is_inference() and not torch.is_inference_mode_enabled():
            raise ValueError("Cannot write into an inference tensor outside `torch.inference_mode()`.")
        if not dst.numpy().flags.writeable:
            raise ValueError("`dst` must be backed by a writable buffer.")

        if isinstance(data, memoryview):
            if not data.c_contiguous:
                data = data.tobytes()
            elif data.ndim != 1 or data.format != "B":
                data = data.cast("B")

        eff_seed = self._next_seed(seed)
        lib = self._lib
        arr = np.frombuffer(data, dtype=np.uint8)
        nbytes = int(arr.size)
        if nbytes == 0:
            raise ValueError("Failed to decode JPEG: empty buffer.")
        is_jpeg_soi = nbytes >= 2 and int(arr[0]) == 0xFF and int(arr[1]) == 0xD8
        if lib is not None and is_jpeg_soi and _jpeg_exif_orientation(data) == 1:
            ex, ey, ew, eh = self.crop_box if self.crop_box is not None else (0, 0, 0, 0)
            scale_min = self.crop_ratio if self._mode_id == 1 else self.scale[0]
            rc = lib.decode_jpeg_one(
                int(arr.ctypes.data),
                nbytes,
                int(dst.data_ptr()),
                self.out_h,
                self.out_w,
                self._layout_id,
                self._mode_id,
                ex,
                ey,
                ew,
                eh,
                scale_min,
                self.scale[1],
                self.ratio[0],
                self.ratio[1],
                eff_seed,
                1 if self.use_roi_accel else 0,
                1 if self.fast_mode else 0,
            )
            if rc == 0:
                return dst
            if rc == -8:
                try:
                    decoded = _decode_fallback(
                        data,
                        self.out_h,
                        self.out_w,
                        layout=self.layout,
                        mode=self.mode,
                        scale=self.scale,
                        ratio=self.ratio,
                        crop_ratio=self.crop_ratio,
                        crop_box=self.crop_box,
                        seed=eff_seed,
                    )
                    dst.copy_(decoded)
                    return dst
                except _ImagePixelLimitError:
                    raise
                except Exception as exc:
                    raise ValueError(f"Failed to decode JPEG image (native error code {rc}).") from exc
            if rc == -4:
                raise _ImagePixelLimitError(f"JPEG image exceeds maximum allowed pixel limit (native error code {rc}).")
            if rc not in (-99, -10):
                raise ValueError(f"Failed to decode JPEG image (native error code {rc}).")

        decoded = _decode_fallback(
            data,
            self.out_h,
            self.out_w,
            layout=self.layout,
            mode=self.mode,
            scale=self.scale,
            ratio=self.ratio,
            crop_ratio=self.crop_ratio,
            crop_box=self.crop_box,
            seed=eff_seed,
        )
        dst.copy_(decoded)
        return dst

    def _decode_native(self, data: bytes | bytearray | memoryview) -> torch.Tensor:
        """Decode JPEG bytes at native resolution via GIL-free libjpeg-turbo SIMD (zero resize)."""
        if isinstance(data, memoryview):
            if not data.c_contiguous:
                data = data.tobytes()
            elif data.ndim != 1 or data.format != "B":
                data = data.cast("B")
        lib = self._lib
        if lib is not None and hasattr(lib, "decode_jpeg_header"):
            arr = np.frombuffer(data, dtype=np.uint8)
            nbytes = int(arr.size)
            if nbytes == 0:
                raise ValueError("Failed to decode JPEG: empty buffer.")
            h_c = ctypes.c_int(0)
            w_c = ctypes.c_int(0)
            hdr_rc = int(
                lib.decode_jpeg_header(
                    int(arr.ctypes.data),
                    nbytes,
                    ctypes.byref(h_c),
                    ctypes.byref(w_c),
                )
            )
            if hdr_rc == 0:
                h = int(h_c.value)
                w = int(w_c.value)
                out_shape = (h, w, 3) if self.layout == "HWC" else (3, h, w)
                out = torch.empty(out_shape, dtype=torch.uint8)
                rc = int(
                    lib.decode_jpeg_one(
                        int(arr.ctypes.data),
                        nbytes,
                        int(out.data_ptr()),
                        h,
                        w,
                        self._layout_id,
                        0,  # full
                        0,
                        0,
                        0,
                        0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        0,
                        0,  # full-res 1:1 IDCT
                        1 if self.fast_mode else 0,
                    )
                )
                if rc == 0:
                    return out
                if rc == -8:
                    try:
                        return _decode_native_fallback(data, layout=self.layout)
                    except _ImagePixelLimitError:
                        raise
                    except Exception as exc:
                        raise ValueError(f"Failed to decode JPEG image (native error code {rc}).") from exc
                if rc == -4:
                    raise _ImagePixelLimitError(
                        f"JPEG image exceeds maximum allowed pixel limit (native error code {rc})."
                    )
                if rc not in (-99, -10):
                    raise ValueError(f"Failed to decode JPEG image (native error code {rc}).")
            elif hdr_rc == -8:
                try:
                    return _decode_native_fallback(data, layout=self.layout)
                except _ImagePixelLimitError:
                    raise
                except Exception as exc:
                    raise ValueError(f"Failed to decode JPEG header (native error code {hdr_rc}).") from exc
            elif hdr_rc == -4:
                raise _ImagePixelLimitError(
                    f"JPEG header exceeds maximum allowed pixel limit (native error code {hdr_rc})."
                )
            elif hdr_rc not in (-99, -10):
                raise ValueError(f"Failed to decode JPEG header (native error code {hdr_rc}).")
        return _decode_native_fallback(data, layout=self.layout)

    def __call__(self, data: bytes | bytearray | memoryview, *, seed: int | None = None) -> torch.Tensor:
        """Decode JPEG bytes into a newly allocated ``uint8`` tensor."""
        out_shape = self.output_shape
        if out_shape is None:
            return self._decode_native(data)
        out = torch.empty(out_shape, dtype=torch.uint8)
        return self.decode_into(data, out, seed=seed)

    # ------------------------------------------------------------------
    # LitData Serializer protocol (drop-in override for "jpeg" fields)
    # ------------------------------------------------------------------

    def serialize(self, item: Any) -> tuple[bytes, str | None]:
        from litdata.streaming.serializers import JPEGSerializer

        return JPEGSerializer().serialize(item)

    def deserialize(self, data: bytes) -> torch.Tensor:
        return self(data)

    def deserialize_into(self, data: bytes | bytearray | memoryview, dst: torch.Tensor) -> bool:
        """Write decoded JPEG pixels directly into a preallocated slot slice ``dst``."""
        out_shape = self.output_shape
        if (
            out_shape is None
            or dst.dtype != torch.uint8
            or dst.device.type != "cpu"
            or tuple(dst.shape) != out_shape
            or dst.layout != torch.strided
            or not dst.is_contiguous()
        ):
            return False
        self.decode_into(data, dst)
        return True

    def can_serialize(self, item: Any) -> bool:
        from litdata.streaming.serializers import JPEGSerializer

        return JPEGSerializer().can_serialize(item)

    def __copy__(self) -> FusedJPEGDecoder:
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone._counter_lock = threading.Lock()
        clone._thread_state = threading.local()
        clone._thread_counters = weakref.WeakKeyDictionary()
        clone._retired_counters = collections.deque()
        clone._retired_counter = 0
        clone._thread_seq = 0
        clone._reset_gen = 0
        clone._worker_mixed = False
        clone._fork_reseed_pending = False
        clone._pid = os.getpid()
        with _LIVE_DECODERS_LOCK:
            _LIVE_DECODERS.add(clone)
        if self._seed is not None:
            with FusedJPEGDecoder._CLONE_LOCK:
                FusedJPEGDecoder._CLONE_COUNTER += 1
                clone_id = FusedJPEGDecoder._CLONE_COUNTER
            clone._base_seed = _splitmix64(self._base_seed ^ ((clone_id * 0x9E3779B97F4A7C15) & _MASK64))
        else:
            clone._base_seed = _splitmix64(self._base_seed ^ int.from_bytes(os.urandom(8), "little"))
        return clone

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_lib"] = None
        state["_counter_lock"] = None
        state["_thread_state"] = None
        state["_thread_counters"] = None
        state["_retired_counters"] = None
        state["_retired_counter"] = 0
        state["_fork_reseed_pending"] = False
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._counter_lock = threading.Lock()
        self._thread_state = threading.local()
        self._thread_counters = weakref.WeakKeyDictionary()
        self._retired_counters = collections.deque()
        self._retired_counter = 0
        self._thread_seq = 0
        self._reset_gen = 0
        self._worker_mixed = False
        self._fork_reseed_pending = False
        self._pid = os.getpid()
        with _LIVE_DECODERS_LOCK:
            _LIVE_DECODERS.add(self)
        if getattr(self, "_seed", None) is None:
            self._base_seed = _splitmix64(self._base_seed ^ int.from_bytes(os.urandom(8), "little"))
        self._lib = _load_native_lib()
