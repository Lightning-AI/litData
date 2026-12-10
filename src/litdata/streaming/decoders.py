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

import ctypes
import glob
import hashlib
import io
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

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

_NATIVE_LOCK = threading.Lock()
_NATIVE_INITIALIZED = False
_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_INFO: dict[str, Any] = {"available": False, "libjpeg_path": None, "abi_version": 0, "roi_accel": False}
_FALLBACK_WARNED = False


def _private_native_cache_dir() -> Path:
    base = os.environ.get("LITDATA_NATIVE_CACHE_DIR") or os.environ.get("LITDATA_CACHE_DIR")
    if base:
        cache_dir = Path(base) / "native"
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        cache_dir = Path(tempfile.gettempdir()) / f"litdata-native-{uid}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        with _suppress_os_error():
            os.chmod(cache_dir, 0o700)
    return cache_dir


class _suppress_os_error:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return exc_type is not None and issubclass(exc_type, OSError)


def _discover_libjpeg_candidates() -> list[str]:
    """Return candidate ``libjpeg-turbo`` shared library paths in probe priority order."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if path and path not in seen:
            seen.add(path)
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

    # Probe wheels bundled alongside torchvision and Pillow (no system libjpeg-dev needed).
    for mod_name, rel_globs in (
        ("torchvision", ("../torchvision.libs/libjpeg*.so*", "../torchvision/.dylibs/libjpeg*.dylib")),
        ("PIL", ("../pillow.libs/libjpeg*.so*", ".dylibs/libjpeg*.dylib", "../PIL/.dylibs/libjpeg*.dylib")),
    ):
        try:
            mod = __import__(mod_name)
            mod_file = getattr(mod, "__file__", None)
            if not isinstance(mod_file, str):
                continue
            mod_dir = os.path.dirname(os.path.abspath(mod_file))
        except Exception:  # noqa: S112
            continue
        for rel in rel_globs:
            for match in sorted(glob.glob(os.path.join(mod_dir, rel))):
                _add(match)

    return candidates


def _find_cxx_compiler() -> str | None:
    for env_key in ("LITDATA_CXX", "CXX"):
        val = os.environ.get(env_key)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for name in ("g++", "clang++", "c++"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _compile_native_helper() -> Path | None:
    if sys.platform not in ("linux", "darwin"):
        return None
    source = Path(__file__).with_name("_fused_jpeg.cpp")
    if not source.is_file():
        return None
    cxx = _find_cxx_compiler()
    if cxx is None:
        return None

    src_bytes = source.read_bytes()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    machine = platform.machine()
    key = hashlib.sha256(src_bytes + f"|{sys.platform}|{machine}|{cxx}".encode()).hexdigest()[:16]
    cache_dir = _private_native_cache_dir()
    lib_path = cache_dir / f"liblitdata_fused_jpeg_{key}{ext}"
    if lib_path.is_file():
        return lib_path

    tmp_path = cache_dir / f".liblitdata_fused_jpeg_{key}.{os.getpid()}.{threading.get_ident()}.tmp{ext}"
    base_cmd = [cxx, "-O3", "-fPIC", "-shared", "-std=c++17", str(source), "-o", str(tmp_path)]
    if sys.platform == "linux":
        base_cmd.append("-ldl")

    # Enable AVX2/AVX-512 auto-vectorization on x86_64 Linux when supported; fall back cleanly otherwise.
    attempts: list[list[str]] = []
    if sys.platform == "linux" and machine in ("x86_64", "AMD64"):
        attempts.append([*base_cmd[:2], "-march=native", *base_cmd[2:]])
    attempts.append(base_cmd)

    try:
        for cmd in attempts:
            res = subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
            if res.returncode == 0 and tmp_path.is_file():
                os.replace(tmp_path, lib_path)
                return lib_path
            with _suppress_os_error():
                tmp_path.unlink()
    finally:
        with _suppress_os_error():
            if tmp_path.exists():
                tmp_path.unlink()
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
        if lib_path is None:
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
    with _NATIVE_LOCK:
        _NATIVE_INITIALIZED = False
        _NATIVE_LIB = None
        _NATIVE_INFO = {"available": False, "libjpeg_path": None, "abi_version": 0, "roi_accel": False}
        _FALLBACK_WARNED = False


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
        side = max(1, round(min(orig_w, orig_h) * frac))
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

    # mode == "rrc" (matches torchvision RandomResizedCrop)
    rng = random.Random(seed)  # noqa: S311
    area = float(orig_w * orig_h)
    log_rmin = math.log(ratio[0])
    log_rmax = math.log(ratio[1])
    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(log_rmin, log_rmax))
        w = round(math.sqrt(target_area * aspect))
        h = round(math.sqrt(target_area / aspect))
        if 0 < w <= orig_w and 0 < h <= orig_h:
            cx = rng.randint(0, orig_w - w)
            cy = rng.randint(0, orig_h - h)
            return cx, cy, w, h

    in_ratio = orig_w / float(orig_h)
    if in_ratio < ratio[0]:
        cw = orig_w
        ch = max(1, round(cw / ratio[0]))
    elif in_ratio > ratio[1]:
        ch = orig_h
        cw = max(1, round(ch * ratio[1]))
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
    """Fallback decoder using torchvision.io.decode_jpeg -> PIL.Image when native turbo helper is unavailable."""
    raw = data if isinstance(data, bytes) else bytes(data)
    if not raw:
        raise ValueError("Failed to decode JPEG: empty buffer.")

    # Try torchvision.io.decode_jpeg first (fast C++ decoder), then PIL.
    try:
        from torchvision.io import ImageReadMode, decode_jpeg

        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        chw = decode_jpeg(buf, mode=ImageReadMode.RGB)  # [3, H, W] uint8
        _, orig_h, orig_w = chw.shape
        cx, cy, cw, ch = _compute_crop_box_py(orig_w, orig_h, mode, scale, ratio, crop_ratio, crop_box, seed)
        cropped = chw[:, cy : cy + ch, cx : cx + cw]
        if ch != out_h or cw != out_w:
            resized = (
                torch.nn.functional.interpolate(
                    cropped.unsqueeze(0).to(torch.float32),
                    size=(out_h, out_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
                .squeeze(0)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        else:
            resized = cropped.contiguous()
        if layout == "HWC":
            return resized.permute(1, 2, 0).contiguous()
        return resized.contiguous()
    except ImportError:
        pass
    except RuntimeError as exc:
        raise ValueError(f"Failed to decode JPEG via torchvision: {exc}") from exc

    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size
            cx, cy, cw, ch = _compute_crop_box_py(orig_w, orig_h, mode, scale, ratio, crop_ratio, crop_box, seed)
            cropped_img = rgb.crop((cx, cy, cx + cw, cy + ch))
            if (cw, ch) != (out_w, out_h):
                cropped_img = cropped_img.resize((out_w, out_h), Image.Resampling.BILINEAR)
            arr = np.asarray(cropped_img, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Failed to decode JPEG via PIL: {exc}") from exc

    t = torch.from_numpy(arr.copy())
    if layout == "CHW":
        return t.permute(2, 0, 1).contiguous()
    return t


class FusedJPEGDecoder(Serializer):
    """GIL-free fused ``libjpeg-turbo`` ROI + power-of-two IDCT + bilinear resize decoder.

    Decodes JPEG bytes directly into a fixed-size ``uint8`` tensor (``[H, W, 3]`` or
    ``[3, H, W]``) in a single C++ pass without creating intermediate PIL objects or
    full-resolution RGB buffers:

    1. Parses only the JPEG header to sample the crop box (``rrc``, ``center``, ``full``,
       or ``explicit``).
    2. Selects the smallest **power-of-two** IDCT downscale factor ``{1, 2, 4, 8}/8``
       that preserves ``>= output_size`` pixels (keeping ``libjpeg-turbo`` on its SIMD
       AVX2/SSE2/NEON IDCT fast path; non-power-of-two factors fall back to scalar C).
    3. Restricts decompression to the crop ROI via ``jpeg_crop_scanline`` +
       ``jpeg_skip_scanlines`` + early ``jpeg_abort_decompress``.
    4. Runs a 2-row-cached Q8 fixed-point separable bilinear resize straight into the
       caller's destination buffer (e.g. a :class:`PinnedBatchRing` slice).

    Can be used standalone (``decoder(jpeg_bytes)`` / ``decoder.decode_into(jpeg_bytes, dst)``),
    inside a dataset ``transform``, or directly as a LitData ``StreamingDataset`` serializer
    override (``StreamingDataset(input_dir, serializers={"jpeg": FusedJPEGDecoder(...)})``).

    Args:
        output_size: Target ``(height, width)`` or integer ``size`` for square output.
        mode: Crop mode — ``"rrc"`` (``RandomResizedCrop``), ``"center"``, ``"full"``,
            or ``"explicit"``.
        scale: Area scale range ``(min_scale, max_scale)`` for ``mode="rrc"``.
        ratio: Aspect ratio range ``(min_ratio, max_ratio)`` for ``mode="rrc"``.
        crop_ratio: Side fraction for ``mode="center"`` (default ``0.875``, i.e. 224/256).
        layout: Output channel layout: ``"HWC"`` (default; fastest and gives free
            ``channels_last`` on GPU after ``.permute(0, 3, 1, 2)``) or ``"CHW"``.
        use_roi_accel: Enable power-of-two IDCT scaling + ``jpeg_crop_scanline`` +
            ``jpeg_skip_scanlines`` (default ``True``).
        fast_mode: Use ``JDCT_IFAST`` and disable fancy chroma upsampling for extra speed
            at a slight PSNR tradeoff (default ``False``).
        seed: Optional base RNG seed for ``mode="rrc"``. Each call advances an internal
            thread-safe counter mixed with ``seed``.
        crop_box: Explicit ``(x, y, width, height)`` box required when ``mode="explicit"``.
    """

    def __init__(
        self,
        output_size: int | tuple[int, int],
        *,
        mode: Literal["rrc", "center", "full", "explicit"] = "rrc",
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        crop_ratio: float = 0.875,
        layout: Literal["HWC", "CHW"] = "HWC",
        use_roi_accel: bool = True,
        fast_mode: bool = False,
        seed: int | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        if isinstance(output_size, int):
            out_h = out_w = int(output_size)
        elif isinstance(output_size, (tuple, list)) and len(output_size) == 2:
            out_h, out_w = int(output_size[0]), int(output_size[1])
        else:
            raise ValueError(f"`output_size` must be an int or (height, width) tuple, got {output_size!r}.")
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"`output_size` dimensions must be > 0, got {(out_h, out_w)!r}.")
        if mode not in _CROP_MODE_MAP:
            raise ValueError(f"`mode` must be one of {tuple(_CROP_MODE_MAP)}, got {mode!r}.")
        if layout not in _LAYOUT_MAP:
            raise ValueError(f"`layout` must be 'HWC' or 'CHW', got {layout!r}.")
        if scale[0] <= 0.0 or scale[0] > scale[1]:
            raise ValueError(f"`scale` must satisfy 0 < min <= max, got {scale!r}.")
        if ratio[0] <= 0.0 or ratio[0] > ratio[1]:
            raise ValueError(f"`ratio` must satisfy 0 < min <= max, got {ratio!r}.")
        if not (0.0 < crop_ratio <= 1.0):
            raise ValueError(f"`crop_ratio` must be in (0, 1], got {crop_ratio!r}.")
        if mode == "explicit":
            if crop_box is None or len(crop_box) != 4:
                raise ValueError("`crop_box=(x, y, w, h)` is required when `mode='explicit'`.")
            crop_box = (int(crop_box[0]), int(crop_box[1]), int(crop_box[2]), int(crop_box[3]))

        self.out_h = out_h
        self.out_w = out_w
        self.mode = mode
        self._mode_id = _CROP_MODE_MAP[mode]
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self.crop_ratio = float(crop_ratio)
        self.layout = layout
        self._layout_id = _LAYOUT_MAP[layout]
        self.use_roi_accel = bool(use_roi_accel)
        self.fast_mode = bool(fast_mode)
        self.crop_box = crop_box
        self._base_seed = int(seed) if seed is not None else int.from_bytes(os.urandom(8), "little")
        self._counter = 0
        self._counter_lock = threading.Lock()

        self._lib = _load_native_lib()
        if self._lib is None:
            self._warn_fallback_once()

    @staticmethod
    def _warn_fallback_once() -> None:
        global _FALLBACK_WARNED
        if not _FALLBACK_WARNED:
            _FALLBACK_WARNED = True
            warnings.warn(
                "FusedJPEGDecoder native libjpeg-turbo helper is unavailable on this machine; "
                "falling back to torchvision/PIL decoding.",
                UserWarning,
                stacklevel=3,
            )

    @property
    def output_shape(self) -> tuple[int, int, int]:
        """Shape of each decoded uint8 image tensor."""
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
        return dict(_NATIVE_INFO)

    def _next_seed(self, seed: int | None) -> int:
        if seed is not None:
            return int(seed) & 0xFFFFFFFFFFFFFFFF
        with self._counter_lock:
            seq = self._counter
            self._counter += 1
        # SplitMix64 mixing so sequential worker calls never collide across threads.
        z = (self._base_seed + seq * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        return ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF

    def decode_into(
        self,
        data: bytes | bytearray | memoryview,
        dst: torch.Tensor,
        *,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Decode JPEG bytes directly into a preallocated contiguous ``uint8`` CPU tensor ``dst``."""
        expected = self.output_shape
        if dst.dtype != torch.uint8 or dst.device.type != "cpu" or tuple(dst.shape) != expected:
            raise ValueError(
                f"`dst` must be a CPU uint8 tensor with shape {expected}, "
                f"got dtype={dst.dtype}, device={dst.device}, shape={tuple(dst.shape)}."
            )
        if not dst.is_contiguous():
            raise ValueError("`dst` must be contiguous in memory.")

        eff_seed = self._next_seed(seed)
        lib = self._lib
        if lib is not None:
            arr = np.frombuffer(data, dtype=np.uint8)
            nbytes = int(arr.size)
            if nbytes == 0:
                raise ValueError("Failed to decode JPEG: empty buffer.")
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
            if rc != 0:
                raise ValueError(f"Failed to decode JPEG image (native error code {rc}).")
            return dst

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

    def __call__(self, data: bytes | bytearray | memoryview, *, seed: int | None = None) -> torch.Tensor:
        """Decode JPEG bytes into a newly allocated ``uint8`` tensor."""
        out = torch.empty(self.output_shape, dtype=torch.uint8)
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
        if dst.dtype != torch.uint8 or dst.device.type != "cpu" or tuple(dst.shape) != self.output_shape:
            return False
        if not dst.is_contiguous():
            return False
        self.decode_into(data, dst)
        return True

    def can_serialize(self, item: Any) -> bool:
        from litdata.streaming.serializers import JPEGSerializer

        return JPEGSerializer().can_serialize(item)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_lib"] = None
        state["_counter_lock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._counter_lock = threading.Lock()
        self._lib = _load_native_lib()
