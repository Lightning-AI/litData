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

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import copy
import math
import os
import random
import struct
import threading
import weakref
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from litdata.debugger import CAT_EPOCH, emit_trace
from litdata.streaming.dataset import StreamingDataset, _replay_sampling
from litdata.streaming.elastic import (
    ElasticLaneScheduler,
    LaneAssignmentPolicy,
    LogicalLanePlan,
    topology_changed,
)
from litdata.streaming.sampler import ChunkedIndex
from litdata.streaming.shm_coalesce import _open_shm, _unlink_name
from litdata.streaming.weight_scheduler import merge_weight_scheduler_states
from litdata.utilities.base import (
    __ELASTIC_ITER_KEY__,
    __NUM_SAMPLES_YIELDED_KEY__,
    __SAMPLES_KEY__,
    _BaseStreamingDatasetWrapper,
)
from litdata.utilities.env import _DistributedEnv, _WorkerEnv

DEFAULT_FALLBACK_TOKENS_PER_BYTE: float = 0.25
_COMBINED_ELASTIC_FORMAT = "litdata.combined_elastic.v1"
_MIXER_STATE_KEY = "__mixer__"
_WEIGHT_SCHEDULER_KEY = "weight_scheduler"
_REPEAT_EPOCH_STRIDE = 10_000

WeightMode = Literal["samples", "tokens"]
ExhaustionPolicy = Literal["stop", "repeat", "reshuffle_on_repeat", "redistribute"]
ScheduleUnit = Literal["steps", "samples", "tokens"]
ScheduleInterpolation = Literal["step", "linear", "cosine"]
RngMode = Literal["mt19937", "counter"]


class BatchingMethod:
    STRATIFIED = "stratified"
    PER_STREAM = "per_stream"


BatchingMethodType = Literal["stratified", "per_stream"]


# ---------------------------------------------------------------------------
# O(1)-seekable Counter PRNG & exact RNG state serialization
# ---------------------------------------------------------------------------

_MASK64 = 0xFFFFFFFFFFFFFFFF
_INV_2_53 = 1.0 / (1 << 53)


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


class CounterPRNG:
    """Deterministic O(1)-seekable counter-based PRNG (SplitMix64).

    Jumping to step ``N`` (even ``N = 10**9``) is O(1) — no replay loop required.
    """

    __slots__ = ("_seed", "_step")

    def __init__(self, seed: int = 42, step: int = 0) -> None:
        self._seed = _splitmix64(int(seed) & _MASK64)
        self._step = max(0, int(step))

    @property
    def step(self) -> int:
        return self._step

    def jump(self, step: int) -> None:
        self._step = max(0, int(step))

    def random(self) -> float:
        h = _splitmix64((self._seed + self._step * 0x9E3779B97F4A7C15) & _MASK64)
        self._step += 1
        return (h >> 11) * _INV_2_53

    def choices(
        self,
        population: Sequence[int],
        weights: Sequence[float] | None = None,
        *,
        k: int = 1,
    ) -> list[int]:
        n = len(population)
        if n == 0:
            raise IndexError("Cannot choose from an empty population")
        if weights is None:
            return [population[int(self.random() * n)] for _ in range(k)]

        if len(weights) != n:
            raise ValueError(f"Number of weights ({len(weights)}) does not match population ({n})")

        cum: list[float] = []
        total = 0.0
        for w in weights:
            fw = float(w)
            if not math.isfinite(fw) or fw < 0.0:
                raise ValueError(f"Weights must be finite and non-negative, got {w!r}")
            total += fw
            cum.append(total)
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("Total of weights must be finite and greater than zero")

        out: list[int] = []
        hi = n - 1
        for _ in range(k):
            idx = bisect_right(cum, self.random() * total, 0, hi)
            out.append(population[idx])
        return out

    def getstate(self) -> dict[str, Any]:
        return {"type": "counter", "seed": int(self._seed), "step": int(self._step)}

    def setstate(self, state: Mapping[str, Any]) -> None:
        self._seed = int(state["seed"]) & _MASK64
        self._step = max(0, int(state["step"]))


def _serialize_rng_state(rng: random.Random | CounterPRNG) -> dict[str, Any]:
    """Serialize RNG state into a JSON/pickle-safe dict in O(1)."""
    if isinstance(rng, CounterPRNG):
        return rng.getstate()
    version, internal, gauss = rng.getstate()
    return {
        "type": "mt19937",
        "version": int(version),
        "internal": list(internal),
        "gauss": gauss,
    }


def _deserialize_rng_state(rng: random.Random | CounterPRNG, state: Mapping[str, Any]) -> None:
    """Restore RNG state in O(1) without replay."""
    rng_type = state.get("type", "mt19937")
    if isinstance(rng, CounterPRNG):
        if rng_type != "counter":
            raise ValueError(f"Cannot restore RNG state of type {rng_type!r} into CounterPRNG")
        rng.setstate(state)
        return
    if rng_type != "mt19937":
        raise ValueError(f"Cannot restore RNG state of type {rng_type!r} into random.Random")
    rng.setstate((int(state["version"]), tuple(state["internal"]), state.get("gauss")))


def _advance_rng_legacy(rng: random.Random | CounterPRNG, steps: int) -> None:
    """Fallback advancement for legacy v1 checkpoints that lack serialized ``rng_state``."""
    steps = max(0, int(steps))
    if steps == 0:
        return
    if isinstance(rng, CounterPRNG):
        rng.jump(rng.step + steps)
        return
    # random.Random.choices(..., k=1) consumes exactly one rng.random() call per step.
    rand = rng.random
    for _ in range(steps):
        rand()


# ---------------------------------------------------------------------------
# Token-aware mixture calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenCalibration:
    """Measured or metadata-derived token cost estimate for one dataset."""

    tokens_per_byte: float
    avg_bytes_per_sample: float
    avg_tokens_per_sample: float
    samples_measured: int
    source: Literal["measured", "metadata", "fallback"]


def _count_tokens_with_tokenizer(sample: Any, tokenizer: Any | None, text_field: str | None) -> tuple[int, int]:
    """Return ``(num_tokens, num_bytes)`` for one sample, or ``(0, 0)`` if unmeasurable."""
    value = sample
    if isinstance(sample, Mapping):
        if text_field is not None and text_field in sample:
            value = sample[text_field]
        else:
            for key in ("input_ids", "tokens", "token_ids", "text", "content", "prompt", "document", "input"):
                if key in sample:
                    value = sample[key]
                    break

    # Pre-tokenized sequences (list[int], np.ndarray, torch.Tensor)
    if isinstance(value, np.ndarray):
        n = int(value.size)
        return (n, max(1, int(value.nbytes))) if n > 0 else (0, 0)
    if hasattr(value, "numel") and hasattr(value, "element_size"):  # torch.Tensor without hard import
        n = int(value.numel())
        return (n, max(1, n * int(value.element_size()))) if n > 0 else (0, 0)
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (int, np.integer)):
        n = len(value)
        return (n, n * 4)

    # Text / bytes payloads
    if isinstance(value, bytes):
        n_bytes = len(value)
        text = value.decode("utf-8", errors="replace")
    elif isinstance(value, str):
        encoded = value.encode("utf-8", errors="replace")
        n_bytes = len(encoded)
        text = value
    else:
        return (0, 0)

    if n_bytes == 0:
        return (0, 0)

    if tokenizer is None:
        return (0, n_bytes)

    # Support tiktoken, HuggingFace tokenizers, and plain callables
    if hasattr(tokenizer, "encode"):
        try:
            if hasattr(tokenizer, "eot_token"):
                toks = tokenizer.encode(text, disallowed_special=())
            else:
                try:
                    toks = tokenizer.encode(text, add_special_tokens=False)
                except TypeError:
                    toks = tokenizer.encode(text)
        except Exception:
            toks = tokenizer.encode(text)
    elif callable(tokenizer):
        toks = tokenizer(text)
        if isinstance(toks, Mapping) and "input_ids" in toks:
            toks = toks["input_ids"]
    else:
        raise TypeError(f"Unsupported tokenizer type: {type(tokenizer).__name__}")

    return (len(toks), n_bytes)


def _avg_bytes_from_chunks_config(dataset: Any) -> float | None:
    """Read average bytes per sample from a ``StreamingDataset``'s metadata (zero data I/O)."""
    if not isinstance(dataset, StreamingDataset):
        return None
    return dataset.avg_bytes_per_sample()


def estimate_tokens_per_byte(
    dataset: Any,
    tokenizer: Any | None = None,
    num_samples: int = 256,
    *,
    seed: int = 42,
    text_field: str | None = None,
    fallback_tokens_per_byte: float = DEFAULT_FALLBACK_TOKENS_PER_BYTE,
) -> TokenCalibration:
    """Deterministically calibrate ``tokens_per_byte`` and ``avg_tokens_per_sample`` for ``dataset``.

    Uses ``ChunksConfig`` ``chunk_bytes / chunk_size`` metadata when available for
    ``avg_bytes_per_sample`` and deterministically samples up to ``num_samples`` items
    with ``tokenizer`` to measure ``tokens_per_byte``.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if not math.isfinite(fallback_tokens_per_byte) or fallback_tokens_per_byte <= 0:
        raise ValueError(f"fallback_tokens_per_byte must be finite and positive, got {fallback_tokens_per_byte}")

    meta_avg_bytes = _avg_bytes_from_chunks_config(dataset)

    # Deterministically draw up to num_samples items.
    samples: list[Any] = []
    try:
        ds_len = len(dataset)
    except TypeError:
        ds_len = None

    if ds_len is not None and ds_len > 0 and hasattr(dataset, "__getitem__"):
        k = min(num_samples, ds_len)
        # O(k) memory & time (never allocate an O(ds_len) range/array for billion-sample datasets).
        py_rng = random.Random(int(seed))  # noqa: S311
        indices = sorted(py_rng.sample(range(ds_len), k))
        for idx in indices:
            samples.append(dataset[int(idx)])
    else:
        it = iter(dataset)
        for _ in range(num_samples):
            try:
                samples.append(next(it))
            except StopIteration:
                break

    total_tokens = 0
    total_bytes = 0
    measured_bytes = 0
    measured = 0
    for sample in samples:
        toks, nbytes = _count_tokens_with_tokenizer(sample, tokenizer, text_field)
        if nbytes > 0:
            total_bytes += nbytes
        if toks > 0:
            total_tokens += toks
            measured_bytes += nbytes
            measured += 1

    if measured > 0 and measured_bytes > 0:
        tpb = total_tokens / measured_bytes
        sample_avg_bytes = measured_bytes / measured
        avg_bytes = meta_avg_bytes if meta_avg_bytes is not None else sample_avg_bytes
        avg_tokens = (total_tokens / measured) if meta_avg_bytes is None else max(1.0, avg_bytes * tpb)
        return TokenCalibration(
            tokens_per_byte=tpb,
            avg_bytes_per_sample=avg_bytes,
            avg_tokens_per_sample=avg_tokens,
            samples_measured=measured,
            source="measured",
        )

    if meta_avg_bytes is not None:
        return TokenCalibration(
            tokens_per_byte=fallback_tokens_per_byte,
            avg_bytes_per_sample=meta_avg_bytes,
            avg_tokens_per_sample=max(1.0, meta_avg_bytes * fallback_tokens_per_byte),
            samples_measured=0,
            source="metadata",
        )

    if total_bytes > 0 and samples:
        avg_bytes = total_bytes / len(samples)
        return TokenCalibration(
            tokens_per_byte=fallback_tokens_per_byte,
            avg_bytes_per_sample=avg_bytes,
            avg_tokens_per_sample=max(1.0, avg_bytes * fallback_tokens_per_byte),
            samples_measured=0,
            source="fallback",
        )

    return TokenCalibration(
        tokens_per_byte=fallback_tokens_per_byte,
        avg_bytes_per_sample=1.0 / fallback_tokens_per_byte,
        avg_tokens_per_sample=1.0,
        samples_measured=0,
        source="fallback",
    )


def _normalize_weights(weights: Sequence[float]) -> list[float]:
    vals = [float(w) for w in weights]
    if any(not math.isfinite(w) or w < 0.0 for w in vals):
        raise ValueError(f"Weights must be finite and non-negative, got {weights!r}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"Sum of weights must be positive, got {weights!r}")
    return [w / total for w in vals]


def _token_to_sample_weights(token_weights: Sequence[float], tokens_per_sample: Sequence[float]) -> list[float]:
    """Convert target token weights ``T_i`` into sample selection probabilities ``p_i ∝ T_i / mu_i``."""
    normed = _normalize_weights(token_weights)
    raw = [(w / max(1e-9, float(mu))) if w > 0.0 else 0.0 for w, mu in zip(normed, tokens_per_sample)]
    return _normalize_weights(raw)


# ---------------------------------------------------------------------------
# Lock-free cross-process live weights buffer (seqlock over POSIX SharedMemory)
# ---------------------------------------------------------------------------

_XPROC_W_HEADER = struct.Struct("<QQ")  # (seqlock_version, flags)
_XPROC_W_COUNTER = 0
_XPROC_W_LOCK = threading.Lock()
_XPROC_W_OWNER_NAMES: set[str] = set()


def _cleanup_xproc_weight_shms() -> None:
    for name in list(_XPROC_W_OWNER_NAMES):
        _XPROC_W_OWNER_NAMES.discard(name)
        _unlink_name(name)


atexit.register(_cleanup_xproc_weight_shms)


class _CrossProcessWeightBuffer:
    """Tiny lock-free seqlock SharedMemory buffer propagating ``set_weights()`` across process workers.

    Hot-loop readers perform a single ``uint64`` memory load (~30 ns, 0 syscalls, 0 locks)
    and only decode the float64 array when the version counter changes. Works identically
    across ``fork`` and ``spawn`` on Linux, macOS, and Windows with zero ``/dev/shm`` leaks.
    """

    def __init__(self, num_datasets: int, initial_weights: Sequence[float], *, live: bool = False) -> None:
        global _XPROC_W_COUNTER
        self._n = int(num_datasets)
        self._owner_pid = os.getpid()
        self._is_owner = True
        self._closed = False
        with _XPROC_W_LOCK:
            _XPROC_W_COUNTER += 1
            seq = _XPROC_W_COUNTER
        # Short macOS-safe POSIX shm name (<= 30 chars including leading '/').
        self._name = f"ldw_{self._owner_pid:x}_{seq:x}"
        size = _XPROC_W_HEADER.size + 8 * self._n
        _unlink_name(self._name)
        self._shm: Any = _open_shm(name=self._name, create=True, size=size)
        _XPROC_W_OWNER_NAMES.add(self._name)
        self._weights_struct = struct.Struct(f"<{self._n}d")
        self._seq_view = memoryview(self._shm.buf)[:8].cast("Q") if self._shm.buf is not None else None
        self._write_lock = threading.Lock()
        self._seq = 0
        self.write(initial_weights, live=live)

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> int:
        if self._closed or self._seq_view is None:
            return 0
        return int(self._seq_view[0])

    def write(self, weights: Sequence[float], *, live: bool = True) -> None:
        if self._closed or self._shm is None or self._shm.buf is None:
            return
        vals = [float(w) for w in weights]
        if len(vals) != self._n:
            return
        with self._write_lock:
            buf = self._shm.buf
            if buf is None:
                return
            self._seq += 1  # odd => writer active
            _XPROC_W_HEADER.pack_into(buf, 0, self._seq, 1 if live else 0)
            self._weights_struct.pack_into(buf, _XPROC_W_HEADER.size, *vals)
            self._seq += 1  # even => stable snapshot
            _XPROC_W_HEADER.pack_into(buf, 0, self._seq, 1 if live else 0)

    def read(self) -> tuple[int, bool, list[float]] | None:
        """Read ``(seq, live_flag, weights)`` atomically using the seqlock protocol."""
        if self._closed or self._shm is None or self._shm.buf is None:
            return None
        buf = self._shm.buf
        for _ in range(32):
            seq1, flags = _XPROC_W_HEADER.unpack_from(buf, 0)
            if seq1 & 1:
                continue
            vals = list(self._weights_struct.unpack_from(buf, _XPROC_W_HEADER.size))
            seq2, _ = _XPROC_W_HEADER.unpack_from(buf, 0)
            if seq1 == seq2:
                return seq1, bool(flags & 1), vals
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        sv = getattr(self, "_seq_view", None)
        self._seq_view = None
        if sv is not None:
            with contextlib.suppress(Exception):
                sv.release()
        shm = getattr(self, "_shm", None)
        self._shm = None
        if shm is not None:
            if self._is_owner and os.getpid() == self._owner_pid:
                _XPROC_W_OWNER_NAMES.discard(self._name)
                with contextlib.suppress(FileNotFoundError, OSError):
                    shm.unlink()
            with contextlib.suppress(OSError):
                shm.close()

    def __getstate__(self) -> dict[str, Any]:
        return {"name": self._name, "n": self._n, "owner_pid": self._owner_pid}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._name = str(state["name"])
        self._n = int(state["n"])
        self._owner_pid = int(state["owner_pid"])
        self._is_owner = False
        self._closed = False
        self._weights_struct = struct.Struct(f"<{self._n}d")
        self._write_lock = threading.Lock()
        self._seq = 0
        try:
            self._shm = _open_shm(name=self._name, create=False)
            self._seq_view = memoryview(self._shm.buf)[:8].cast("Q") if self._shm.buf is not None else None
        except OSError:
            self._shm = None
            self._seq_view = None
            self._closed = True

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


# ---------------------------------------------------------------------------
# Scheduled mixtures (piecewise constant & linear interpolation)
# ---------------------------------------------------------------------------


class WeightSchedule:
    """Step-, sample-, or token-based mixture weight schedule (step, linear, or cosine).

    Accepts either a list of ``(position, weights)`` tuples OR a mapping
    ``{position: weights}`` where ``weights`` may be a positional sequence or a named
    ``{source_name: weight}`` dict (when ``source_names`` are supplied or inferred).

    Example:
        >>> sched = WeightSchedule(
        ...     {0: [0.8, 0.2], 1000: [0.5, 0.5], 2000: [0.2, 0.8]},
        ...     unit="steps",
        ...     interpolation="linear",
        ... )
        >>> sched.weights_at(500)
        [0.65, 0.35]
    """

    def __init__(
        self,
        waypoints: (
            Sequence[tuple[int | float, Sequence[float] | Mapping[str, float]]]
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
        ),
        *,
        unit: ScheduleUnit = "steps",
        interpolation: ScheduleInterpolation = "step",
        source_names: Sequence[str] | None = None,
    ) -> None:
        raw_items = list(waypoints.items()) if isinstance(waypoints, Mapping) else list(waypoints)
        if not raw_items:
            raise ValueError("WeightSchedule requires at least one waypoint")
        if unit not in ("steps", "samples", "tokens"):
            raise ValueError(f"unit must be 'steps', 'samples', or 'tokens', got {unit!r}")
        if interpolation not in ("step", "linear", "cosine"):
            raise ValueError(f"interpolation must be 'step', 'linear', or 'cosine', got {interpolation!r}")

        inferred_names: tuple[str, ...] | None = (
            tuple(str(n) for n in source_names) if source_names is not None else None
        )
        parsed: list[tuple[float, list[float]]] = []
        n_components: int | None = None
        for pos, weights in raw_items:
            p = float(pos)
            if not math.isfinite(p) or p < 0.0:
                raise ValueError(f"Schedule position must be finite and >= 0, got {pos!r}")
            if isinstance(weights, Mapping):
                if inferred_names is None:
                    inferred_names = tuple(str(k) for k in weights)
                unknown = [k for k in weights if k not in inferred_names]
                if unknown:
                    raise KeyError(f"Unknown source name(s) {unknown!r}; expected {inferred_names}")
                missing = [n for n in inferred_names if n not in weights]
                if missing:
                    raise KeyError(f"Missing weight(s) for source(s) {missing!r}; expected {inferred_names}")
                normed = _normalize_weights([float(weights[n]) for n in inferred_names])
            else:
                normed = _normalize_weights(weights)
            if n_components is None:
                n_components = len(normed)
            elif len(normed) != n_components:
                raise ValueError(
                    f"All waypoints must have the same number of weights ({n_components}), got {len(normed)}"
                )
            parsed.append((p, normed))

        parsed.sort(key=lambda item: item[0])
        for i in range(1, len(parsed)):
            if parsed[i][0] <= parsed[i - 1][0]:
                raise ValueError(f"Schedule positions must be strictly increasing, got duplicate {parsed[i][0]}")

        self.unit: ScheduleUnit = unit
        self.interpolation: ScheduleInterpolation = interpolation
        self.num_components: int = n_components or 0
        self.source_names: tuple[str, ...] | None = inferred_names
        self._positions: tuple[float, ...] = tuple(p for p, _ in parsed)
        self._weights: tuple[tuple[float, ...], ...] = tuple(tuple(w) for _, w in parsed)

    def bind_source_names(self, source_names: Sequence[str]) -> WeightSchedule:
        """Return a schedule aligned to ``source_names`` (reordering named waypoints if needed)."""
        target_names = tuple(str(n) for n in source_names)
        if len(target_names) != self.num_components:
            raise ValueError(f"schedule has {self.num_components} components, expected {len(target_names)}.")
        if self.source_names is None or self.source_names == target_names:
            return self
        if set(self.source_names) != set(target_names):
            raise KeyError(f"Schedule source names {self.source_names} do not match dataset names {target_names}")
        idx_map = [self.source_names.index(n) for n in target_names]
        reordered = [(p, [w[i] for i in idx_map]) for p, w in zip(self._positions, self._weights)]
        return WeightSchedule(
            reordered,
            unit=self.unit,
            interpolation=self.interpolation,
            source_names=target_names,
        )

    @classmethod
    def piecewise_constant(
        cls,
        waypoints: (
            Sequence[tuple[int | float, Sequence[float] | Mapping[str, float]]]
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
        ),
        *,
        unit: ScheduleUnit = "steps",
        source_names: Sequence[str] | None = None,
    ) -> WeightSchedule:
        return cls(waypoints, unit=unit, interpolation="step", source_names=source_names)

    @classmethod
    def linear(
        cls,
        waypoints: (
            Sequence[tuple[int | float, Sequence[float] | Mapping[str, float]]]
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
        ),
        *,
        unit: ScheduleUnit = "steps",
        source_names: Sequence[str] | None = None,
    ) -> WeightSchedule:
        return cls(waypoints, unit=unit, interpolation="linear", source_names=source_names)

    @classmethod
    def cosine(
        cls,
        waypoints: (
            Sequence[tuple[int | float, Sequence[float] | Mapping[str, float]]]
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
        ),
        *,
        unit: ScheduleUnit = "steps",
        source_names: Sequence[str] | None = None,
    ) -> WeightSchedule:
        return cls(waypoints, unit=unit, interpolation="cosine", source_names=source_names)

    @classmethod
    def cooldown(
        cls,
        base_weights: Sequence[float] | Mapping[str, float],
        cooldown_weights: Sequence[float] | Mapping[str, float],
        *,
        start_at: int | float,
        end_at: int | float | None = None,
        unit: ScheduleUnit = "steps",
        interpolation: ScheduleInterpolation = "linear",
        source_names: Sequence[str] | None = None,
    ) -> WeightSchedule:
        """Build a pretraining annealing / cooldown schedule (e.g. upsampling math/code at the end)."""
        if end_at is None or interpolation == "step":
            step_waypoints: list[tuple[int | float, Sequence[float] | Mapping[str, float]]] = (
                [(0, cooldown_weights)] if float(start_at) == 0.0 else [(0, base_weights), (start_at, cooldown_weights)]
            )
            return cls(
                step_waypoints,
                unit=unit,
                interpolation="step",
                source_names=source_names,
            )
        if end_at <= start_at:
            raise ValueError(f"end_at ({end_at}) must be greater than start_at ({start_at})")
        waypoints: list[tuple[int | float, Sequence[float] | Mapping[str, float]]] = []
        if start_at > 0:
            waypoints.append((0, base_weights))
        waypoints.append((start_at, base_weights))
        waypoints.append((end_at, cooldown_weights))
        return cls(waypoints, unit=unit, interpolation=interpolation, source_names=source_names)

    @property
    def waypoints(self) -> list[tuple[float, list[float]]]:
        return [(p, list(w)) for p, w in zip(self._positions, self._weights)]

    def weights_at(self, position: float) -> list[float]:
        """Return normalized weights at ``position`` (steps, samples, or tokens)."""
        pos = float(position)
        if pos <= self._positions[0]:
            return list(self._weights[0])
        if pos >= self._positions[-1]:
            return list(self._weights[-1])

        idx = bisect_right(self._positions, pos) - 1
        if self.interpolation == "step":
            return list(self._weights[idx])

        p0, p1 = self._positions[idx], self._positions[idx + 1]
        frac = (pos - p0) / (p1 - p0)
        alpha = 0.5 * (1.0 - math.cos(math.pi * frac)) if self.interpolation == "cosine" else frac
        w0, w1 = self._weights[idx], self._weights[idx + 1]
        blended = [a + alpha * (b - a) for a, b in zip(w0, w1)]
        return _normalize_weights(blended)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "interpolation": self.interpolation,
            "source_names": list(self.source_names) if self.source_names is not None else None,
            "waypoints": [[p, list(w)] for p, w in zip(self._positions, self._weights)],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightSchedule:
        return cls(
            [(float(p), [float(x) for x in w]) for p, w in data["waypoints"]],
            unit=data.get("unit", "steps"),
            interpolation=data.get("interpolation", "step"),
            source_names=data.get("source_names"),
        )


# ---------------------------------------------------------------------------
# Lane-backed child adapter for elastic CombinedStreamingDataset
# ---------------------------------------------------------------------------


def _build_dataset_lane_plan(
    dataset: Any,
    *,
    num_lanes: int,
    seed: int,
    epoch: int,
    shuffle: bool,
    chunk_size_fallback: int = 16,
) -> tuple[LogicalLanePlan, Callable[[int, int, list[int] | None, bool], Any]]:
    """Build a :class:`LogicalLanePlan` + O(1) item reader for a StreamingDataset or indexable sequence."""
    if isinstance(dataset, StreamingDataset):
        intervals = dataset.chunk_intervals()
        plan = LogicalLanePlan(
            intervals,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
        )

        def _read_streaming(
            chunk_index: int,
            item_index: int,
            chunk_indexes: list[int] | None = None,
            is_last_index: bool = False,
        ) -> Any:
            return dataset[
                ChunkedIndex(
                    index=item_index,
                    chunk_index=chunk_index,
                    chunk_indexes=chunk_indexes,
                    is_last_index=is_last_index,
                )
            ]

        return plan, _read_streaming

    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        total = len(dataset)
        csize = max(1, min(chunk_size_fallback, max(1, total // max(1, num_lanes))))
        seq_intervals: list[list[int]] = []
        for start in range(0, total, csize):
            end = min(total, start + csize)
            seq_intervals.append([start, start, end, end])
        plan = LogicalLanePlan(
            seq_intervals,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
        )

        def _read_seq(
            _chunk_index: int,
            item_index: int,
            _chunk_indexes: list[int] | None = None,
            _is_last_index: bool = False,
        ) -> Any:
            return dataset[item_index]

        return plan, _read_seq

    raise TypeError(f"Elastic lane mode requires StreamingDataset or indexable Sequence, got {type(dataset).__name__}")


class _LaneBackedDatasetIter(Iterator[Any]):
    """Iterator over a single dataset's owned logical lanes, with O(L) checkpoint state and prefetch hints."""

    def __init__(
        self,
        dataset: Any,
        *,
        num_lanes: int,
        seed: int,
        epoch: int,
        shuffle: bool,
        world_size: int,
        global_rank: int,
        num_workers: int,
        worker_rank: int,
        lane_policy: LaneAssignmentPolicy,
        saved_lane_state: Mapping[str, Any] | None = None,
    ) -> None:
        self._dataset = dataset
        plan, reader = _build_dataset_lane_plan(
            dataset,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
        )
        self._plan = plan
        self._reader = reader
        self.scheduler = ElasticLaneScheduler(
            plan,
            world_size=world_size,
            global_rank=global_rank,
            num_workers=num_workers,
            worker_rank=worker_rank,
            lane_policy=lane_policy,
        )
        if saved_lane_state:
            self.scheduler.load_state_dict(saved_lane_state)
        self._chunk_indexes: list[int] | None = (
            self.scheduler.remaining_chunk_order() if isinstance(dataset, StreamingDataset) else None
        )
        self._download_triggered = False
        if isinstance(dataset, StreamingDataset) and dataset.cache is not None:
            reader_obj = dataset.cache._reader
            # Compute remaining item counts per chunk across all owned lanes so BinaryReader
            # keeps chunks pinned across round-robin lane interleaving and deletes/unrefs
            # each chunk only after its very last item in this worker has been read.
            remaining_item_counts: dict[int, int] = {}
            for lid in self.scheduler.owned_lanes:
                cur = self.scheduler.cursors[lid]
                if cur.exhausted:
                    continue
                lane_plan = self.scheduler._plan_for_lane(lid)
                chunks = lane_plan.lane_chunks(lid)
                for pos in range(cur.chunk_pos, len(chunks)):
                    cid = int(chunks[pos])
                    seg_len = lane_plan.lane_segment_len(lid, pos)
                    if pos == cur.chunk_pos:
                        seg_len = max(0, seg_len - cur.item_pos)
                    if seg_len > 0:
                        remaining_item_counts[cid] = remaining_item_counts.get(cid, 0) + seg_len
            active_lanes = sum(1 for c in self.scheduler.cursors.values() if not c.exhausted)
            reader_obj.set_chunk_item_counts(
                remaining_item_counts,
                min_active_chunks=max(2, active_lanes),
            )

            # Eagerly acquire shared locks for chunks shared with sibling workers on this node
            # (e.g. sub-chunk partitioning when n_chunks < num_lanes or mixed-epoch cursors).
            if not getattr(reader_obj, "_posix_fast", False):
                dist = dataset.distributed_env
                num_nodes = max(1, dist.num_nodes) if world_size == dist.world_size else 1
                node_size = max(1, world_size // num_nodes)
                my_chunks = set(remaining_item_counts.keys())
                cursor_epochs = {c.epoch for c in self.scheduler.cursors.values() if not c.exhausted}
                my_shared: set[int] = set()
                if (plan.uses_subchunk_partitioning or len(cursor_epochs) > 1) and (node_size * num_workers > 1):
                    first_rank_this_node = (global_rank // node_size) * node_size
                    chunk_workers: dict[int, int] = {}
                    for r in range(first_rank_this_node, min(world_size, first_rank_this_node + node_size)):
                        for w in range(num_workers):
                            w_lanes = plan.assign_lanes(world_size, r, num_workers, w, policy=lane_policy)
                            w_chunks: set[int] = set()
                            for ep in cursor_epochs:
                                ep_plan = self.scheduler._plan_for_epoch(ep)
                                for wlid in w_lanes:
                                    w_chunks.update(int(c) for c in ep_plan.lane_chunks(wlid))
                            for cid in w_chunks:
                                chunk_workers[cid] = chunk_workers.get(cid, 0) + 1
                    my_shared = {cid for cid in my_chunks if chunk_workers.get(cid, 0) > 1}
                reader_obj.acquire_shared_locks(my_shared)
                reader_obj.enable_mmap_for_chunks(my_chunks - my_shared)
        self._iter = iter(self.scheduler)

    def __next__(self) -> Any:
        _lane_id, chunk_index, item_index = next(self._iter)
        chunk_indexes = None if self._download_triggered else self._chunk_indexes
        self._download_triggered = True
        is_last = self.scheduler.exhausted
        return self._reader(chunk_index, item_index, chunk_indexes, is_last)

    def close(self) -> None:
        closer = getattr(self._dataset, "_close_reader", None)
        if closer is not None:
            with contextlib.suppress(Exception):
                closer()

    def state_dict(self) -> dict[str, Any]:
        return self.scheduler.state_dict()


# ---------------------------------------------------------------------------
# CombinedStreamingDataset
# ---------------------------------------------------------------------------


def _is_milestone_mapping(obj: Any) -> bool:
    return (
        isinstance(obj, Mapping)
        and len(obj) > 0
        and all(isinstance(k, (int, float)) and not isinstance(k, bool) for k in obj)
    )


def _parse_size_bytes(size: int | str) -> int:
    if isinstance(size, int):
        return max(0, size)
    s = str(size).strip().upper()
    multipliers = {
        "B": 1,
        "KB": 1024,
        "K": 1024,
        "MB": 1024**2,
        "M": 1024**2,
        "GB": 1024**3,
        "G": 1024**3,
        "TB": 1024**4,
        "T": 1024**4,
    }
    for suffix, mult in sorted(multipliers.items(), key=lambda x: -len(x[0])):
        if s.endswith(suffix):
            return max(0, int(float(s[: -len(suffix)].strip()) * mult))
    return max(0, int(float(s)))


class CombinedStreamingDataset(_BaseStreamingDatasetWrapper):
    """Enables to stream data from multiple StreamingDataset with the sampling ratio of
    your choice.

    Accepts either a list of datasets or a named ``dict[str, StreamingDataset]``. Supports
    static sample weights, token-aware mixture weighting (``weight_mode="tokens"``),
    scheduled mixtures (:class:`WeightSchedule` or milestone dicts), PyTorch-style
    :class:`~litdata.streaming.weight_scheduler.WeightScheduler` with automatic checkpoint
    persistence, live dynamic weight updates across both thread and process workers
    (:meth:`set_weights`), per-dataset exhaustion policies
    (``"stop" | "repeat" | "reshuffle_on_repeat" | "redistribute"``), lazy activation of
    zero-weight sources, parallel multi-dataset startup, O(1) RNG checkpoint restoration,
    and elastic multi-rank/multi-worker checkpoint merging & resume.
    """

    def __init__(
        self,
        datasets: list[StreamingDataset] | Mapping[str, StreamingDataset],
        seed: int = 42,
        weights: (
            Sequence[float]
            | Mapping[str, float]
            | WeightSchedule
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
            | None
        ) = None,
        iterate_over_all: bool | None = None,
        batching_method: BatchingMethodType = "stratified",
        force_override_state_dict: bool = False,
        *,
        weight_mode: WeightMode = "samples",
        tokens_per_byte: Sequence[float] | Mapping[str, float] | float | None = None,
        tokens_per_sample: Sequence[float] | Mapping[str, float] | None = None,
        tokenizer: Any | None = None,
        calibration_samples: int = 256,
        weight_schedule: WeightSchedule | None = None,
        exhaustion_policy: (
            ExhaustionPolicy | Sequence[ExhaustionPolicy] | Mapping[str, ExhaustionPolicy] | None
        ) = None,
        max_repeats: int | Sequence[int | None] | Mapping[str, int | None] | None = None,
        rng_mode: RngMode = "mt19937",
        num_lanes: int | None = None,
        world_size: int | None = None,
        global_rank: int | None = None,
        lane_policy: LaneAssignmentPolicy = "contiguous",
        max_cache_size: int | str | None = None,
    ) -> None:
        if isinstance(datasets, Mapping):
            self._has_named_sources: bool = True
            self._source_names: tuple[str, ...] = tuple(str(k) for k in datasets)
            ds_list: list[StreamingDataset] = list(datasets.values())
        else:
            self._has_named_sources = False
            ds_list = list(datasets)
            self._source_names = tuple(f"source_{i}" for i in range(len(ds_list)))

        self._name_to_idx: dict[str, int] = {name: i for i, name in enumerate(self._source_names)}
        self._check_datasets(ds_list)

        if weight_mode not in ("samples", "tokens"):
            raise ValueError(f"weight_mode must be 'samples' or 'tokens', got {weight_mode!r}")
        if rng_mode not in ("mt19937", "counter"):
            raise ValueError(f"rng_mode must be 'mt19937' or 'counter', got {rng_mode!r}")

        # Allow weights= to directly carry a WeightSchedule or milestone dict {step: weights}
        resolved_schedule: WeightSchedule | None = weight_schedule
        resolved_static_weights: Sequence[float] | Mapping[str, float] | None = None
        if isinstance(weights, WeightSchedule):
            if resolved_schedule is not None:
                raise ValueError("Pass either weights=WeightSchedule(...) or weight_schedule=..., not both.")
            resolved_schedule = weights
        elif _is_milestone_mapping(weights):
            if resolved_schedule is not None:
                raise ValueError("Pass either weights={step: ...} or weight_schedule=..., not both.")
            resolved_schedule = WeightSchedule(
                weights,  # type: ignore[arg-type]
                source_names=self._source_names if self._has_named_sources else None,
            )
        else:
            resolved_static_weights = weights  # type: ignore[assignment]

        if resolved_schedule is not None:
            resolved_schedule = resolved_schedule.bind_source_names(self._source_names)

        # Resolve iterate_over_all default ergonomically while keeping explicit legacy validation intact.
        explicit_iterate_over_all = iterate_over_all is not None
        if iterate_over_all is None:
            effective_iterate_over_all = (
                resolved_static_weights is None and resolved_schedule is None and exhaustion_policy is None
            )
        else:
            effective_iterate_over_all = bool(iterate_over_all)

        # Auto-detect distributed rank/world_size when omitted
        if world_size is None or global_rank is None:
            dist_env = _DistributedEnv.detect()
            eff_world_size = max(1, int(dist_env.world_size if world_size is None else world_size))
            eff_global_rank = int(dist_env.global_rank if global_rank is None else global_rank)
        else:
            eff_world_size = max(1, int(world_size))
            eff_global_rank = int(global_rank)

        self._seed = seed
        self._datasets = ds_list
        self._iterate_over_all = effective_iterate_over_all
        self._force_override_state_dict = force_override_state_dict
        self._weight_mode: WeightMode = weight_mode
        self._weight_schedule: WeightSchedule | None = resolved_schedule
        self._rng_mode: RngMode = rng_mode
        self._num_lanes: int | None = int(num_lanes) if num_lanes is not None else None
        self._world_size = eff_world_size
        self._global_rank = eff_global_rank
        self._lane_policy: LaneAssignmentPolicy = lane_policy
        self._max_cache_size = max_cache_size

        # Exhaustion policies (supports scalar, sequence, or named dict)
        self._explicit_exhaustion_policy = exhaustion_policy is not None
        if exhaustion_policy is None:
            default_policy: ExhaustionPolicy = "redistribute" if effective_iterate_over_all else "stop"
            self._exhaustion_policies: list[ExhaustionPolicy] = [default_policy for _ in ds_list]
        elif isinstance(exhaustion_policy, str):
            self._validate_exhaustion_policy(exhaustion_policy)
            self._exhaustion_policies = [exhaustion_policy for _ in ds_list]
        elif isinstance(exhaustion_policy, Mapping):
            self._exhaustion_policies = []
            for name in self._source_names:
                p = exhaustion_policy.get(name, "stop")
                self._validate_exhaustion_policy(p)
                self._exhaustion_policies.append(p)
        else:
            if len(exhaustion_policy) != len(ds_list):
                raise ValueError(
                    f"Length of exhaustion_policy ({len(exhaustion_policy)}) must match "
                    f"number of datasets ({len(ds_list)})."
                )
            for p in exhaustion_policy:
                self._validate_exhaustion_policy(p)
            self._exhaustion_policies = list(exhaustion_policy)

        # Max repeats per dataset (supports scalar, sequence, or named dict)
        self._explicit_max_repeats = max_repeats is not None
        if max_repeats is None:
            self._max_repeats: list[int | None] = [None for _ in ds_list]
        elif isinstance(max_repeats, int) and not isinstance(max_repeats, bool):
            if max_repeats < 0:
                raise ValueError(f"max_repeats must be >= 0, got {max_repeats}")
            self._max_repeats = [max_repeats for _ in ds_list]
        elif isinstance(max_repeats, Mapping):
            self._max_repeats = []
            for n in self._source_names:
                val = max_repeats.get(n)
                if val is not None:
                    iv = int(val)
                    if iv < 0:
                        raise ValueError(f"max_repeats[{n!r}] must be >= 0, got {val!r}")
                    self._max_repeats.append(iv)
                else:
                    self._max_repeats.append(None)
        else:
            if isinstance(max_repeats, bool):
                raise ValueError(f"max_repeats must be an int >= 0, sequence, or mapping, got {max_repeats!r}")
            if len(max_repeats) != len(ds_list):
                raise ValueError(
                    f"Length of max_repeats ({len(max_repeats)}) must match number of datasets ({len(ds_list)})."
                )
            self._max_repeats = []
            for r in max_repeats:
                if r is None:
                    self._max_repeats.append(None)
                else:
                    ir = int(r)
                    if ir < 0:
                        raise ValueError(f"max_repeats entries must be >= 0, got {r!r}")
                    self._max_repeats.append(ir)

        # Preserve legacy validation when caller explicitly passes iterate_over_all=True with static weights
        if (
            explicit_iterate_over_all
            and effective_iterate_over_all
            and resolved_static_weights
            and not self._explicit_exhaustion_policy
            and resolved_schedule is None
            and not self._has_named_sources
            and self._num_lanes is None
        ):
            raise ValueError(
                "When `iterate_over_all` is set to True, the weights argument shouldn't be provided.",
                " Instead, it will be computed from the inverse of the dataset length.",
            )

        if resolved_schedule is not None and resolved_schedule.num_components != len(ds_list):
            raise ValueError(
                f"weight_schedule has {resolved_schedule.num_components} components, expected {len(ds_list)}."
            )

        # Resolve target weights (in sample or token space depending on weight_mode)
        if resolved_schedule is not None:
            target_weights = resolved_schedule.weights_at(0.0)
        elif resolved_static_weights is None:
            dataset_lens = [len(d) for d in ds_list]
            total_len = sum(dataset_lens)
            assert total_len > 0
            target_weights = [length / total_len for length in dataset_lens]
        elif isinstance(resolved_static_weights, Mapping):
            if not self._has_named_sources:
                raise ValueError("Named weight dict requires named datasets (pass datasets={'web': ds1, 'code': ds2}).")
            unknown = [k for k in resolved_static_weights if k not in self._name_to_idx]
            if unknown:
                raise KeyError(f"Unknown dataset name(s) in weights: {unknown!r}; valid names: {self._source_names}")
            missing = [n for n in self._source_names if n not in resolved_static_weights]
            if missing:
                raise KeyError(f"Missing weight(s) for dataset(s): {missing!r}")
            target_weights = _normalize_weights([float(resolved_static_weights[n]) for n in self._source_names])
        else:
            if len(resolved_static_weights) != len(ds_list) and (
                num_lanes is not None or weight_mode == "tokens" or resolved_schedule is not None
            ):
                raise ValueError(
                    f"Length of weights ({len(resolved_static_weights)}) must match "
                    f"number of datasets ({len(ds_list)})."
                )
            target_weights = _normalize_weights(resolved_static_weights)

        # Resolve named dict forms of tokens_per_byte / tokens_per_sample if provided
        tpb_resolved: Sequence[float] | float | None
        if isinstance(tokens_per_byte, Mapping):
            tpb_resolved = [float(tokens_per_byte[n]) for n in self._source_names]
        else:
            tpb_resolved = tokens_per_byte

        tps_resolved: Sequence[float] | None
        if isinstance(tokens_per_sample, Mapping):
            tps_resolved = [float(tokens_per_sample[n]) for n in self._source_names]
        else:
            tps_resolved = tokens_per_sample

        # Token calibration when weight_mode == "tokens" or token schedule is used
        self._token_calibrations: list[TokenCalibration] | None = None
        self._tokens_per_sample: list[float] = [1.0 for _ in ds_list]
        needs_token_calibration = weight_mode == "tokens" or (
            resolved_schedule is not None and resolved_schedule.unit == "tokens"
        )
        if needs_token_calibration:
            self._tokens_per_sample, self._token_calibrations = self._resolve_token_costs(
                ds_list,
                tokens_per_byte=tpb_resolved,
                tokens_per_sample=tps_resolved,
                tokenizer=tokenizer,
                calibration_samples=calibration_samples,
                seed=seed,
            )

        self._base_target_weights: list[float] = list(target_weights)
        self._target_weights: list[float] = list(target_weights)
        if weight_mode == "tokens":
            self._weights: list[float] = _token_to_sample_weights(target_weights, self._tokens_per_sample)
        else:
            self._weights = list(target_weights)
        self._base_weights: list[float] = list(self._weights)

        # Distribute global max_cache_size budget & cap max_pre_download for large (e.g. 50+) mixtures
        if max_cache_size is not None:
            self._distribute_cache_budget(max_cache_size, target_weights)

        # Thread-safe live weight override state (shared across thread workers via _live_state)
        self._weights_lock = threading.RLock()
        self._live_state: dict[str, Any] = {
            "live_target_weights": None,
            "target_weights": list(target_weights),
            "weights": list(self._weights),
            "version": 0,
        }
        # Lazily allocated lock-free SHM buffer for live weights in backend="process"
        self._xproc_weights: _CrossProcessWeightBuffer | None = None

        # Attached PyTorch-style WeightScheduler (weakref to avoid reference cycles)
        self._weight_scheduler_ref: weakref.ReferenceType[Any] | None = None
        self._pending_weight_scheduler_state: dict[str, Any] | None = None

        self._iterator: _CombinedDatasetIterator | None = None
        self._use_streaming_dataloader = False
        self._num_samples_yielded: dict[int, list[int]] | None = None
        self._pending_mixer_state: dict[str, Any] | None = None
        self._pending_elastic_state: dict[str, Any] | None = None
        self._current_epoch = 0
        self.num_workers = 1
        self.batch_size: int | Sequence[int] = 1
        self._batching_method: BatchingMethodType = batching_method

    def _distribute_cache_budget(self, total_budget: int | str, target_weights: Sequence[float]) -> None:
        """Distribute a global cache budget proportionally across child StreamingDatasets."""
        total_bytes = _parse_size_bytes(total_budget)
        if total_bytes <= 0:
            return
        streaming_children = [(i, ds) for i, ds in enumerate(self._datasets) if isinstance(ds, StreamingDataset)]
        if not streaming_children:
            return
        n_stream = len(streaming_children)
        min_per_child = min(64 * 1024 * 1024, max(1, total_bytes // max(1, n_stream * 2)))
        remaining = max(0, total_bytes - min_per_child * n_stream)
        weight_sum = sum(max(0.0, float(target_weights[i])) for i, _ in streaming_children) or 1.0
        for i, ds in streaming_children:
            share = min_per_child + int(remaining * (max(0.0, float(target_weights[i])) / weight_sum))
            ds.max_cache_size = share
            if n_stream >= 8:
                # Cap prefetch depth per child on large mixtures so 50+ datasets don't over-prefetch.
                cur_pre = getattr(ds, "max_pre_download", 2)
                ds.max_pre_download = min(cur_pre, 1 if target_weights[i] < (1.0 / n_stream) else 2)

    @property
    def source_names(self) -> tuple[str, ...]:
        return self._source_names

    def prepare_shared_plan(self, num_workers: int, batch_size: int, keep_reader: bool = False) -> None:
        """Prepare child StreamingDataset index metadata & plans in parallel (10-16x faster for 50+ datasets)."""
        streaming_children = [ds for ds in self._datasets if isinstance(ds, StreamingDataset)]
        if not streaming_children:
            return
        if len(streaming_children) <= 2:
            for ds in streaming_children:
                ds.prepare_shared_plan(num_workers, batch_size, keep_reader=keep_reader)
            return

        max_threads = min(16, len(streaming_children))

        def _prep(ds: StreamingDataset) -> None:
            ds.prepare_shared_plan(num_workers, batch_size, keep_reader=keep_reader)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as pool:
            list(pool.map(_prep, streaming_children))

    @property
    def weight_schedule(self) -> WeightSchedule | None:
        """Configured weight schedule, if any."""
        return self._weight_schedule

    def close(self) -> None:
        """Release cross-process weight shared memory and any open chunk file handles."""
        xproc = getattr(self, "_xproc_weights", None)
        if xproc is not None:
            self._xproc_weights = None
            with contextlib.suppress(Exception):
                xproc.close()
        for ds in getattr(self, "_datasets", ()):
            if hasattr(ds, "_close_reader"):
                with contextlib.suppress(Exception):
                    ds._close_reader()
                continue
            cache = getattr(ds, "cache", None)
            reader = getattr(cache, "_reader", None) if cache is not None else None
            item_loader = getattr(reader, "_item_loader", None) if reader is not None else None
            closer = getattr(item_loader, "_close_open_chunk", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    closer()

    def _ensure_cross_process_weights(self) -> _CrossProcessWeightBuffer:
        """Lazily allocate the lock-free SHM live-weight buffer for ``backend='process'``."""
        with self._weights_lock:
            if self._xproc_weights is None or self._xproc_weights._closed:
                live = self._live_state["live_target_weights"] is not None
                cur = self._live_state["live_target_weights"] if live else self._live_state["target_weights"]
                self._xproc_weights = _CrossProcessWeightBuffer(len(self._datasets), cur, live=live)
            return self._xproc_weights

    def _close_cross_process_weights(self) -> None:
        with self._weights_lock:
            buf = self._xproc_weights
            self._xproc_weights = None
        if buf is not None:
            buf.close()

    def _attach_weight_scheduler(self, scheduler: Any) -> None:
        self._weight_scheduler_ref = weakref.ref(scheduler)

    def _get_weight_scheduler(self) -> Any | None:
        ref = getattr(self, "_weight_scheduler_ref", None)
        return ref() if ref is not None else None

    def _consume_pending_weight_scheduler_state(self) -> dict[str, Any] | None:
        pending = getattr(self, "_pending_weight_scheduler_state", None)
        self._pending_weight_scheduler_state = None
        return pending

    def _apply_restored_weight_scheduler_state(self, ws_state: Mapping[str, Any] | None) -> None:
        if not isinstance(ws_state, Mapping) or not ws_state:
            return
        ws = self._get_weight_scheduler()
        if ws is not None:
            ws.load_state_dict(ws_state)
            self._pending_weight_scheduler_state = None
        else:
            # Stash for a WeightScheduler constructed after load_state_dict(), and apply weights immediately.
            self._pending_weight_scheduler_state = deepcopy(dict(ws_state))
            if "last_weights" in ws_state:
                self.set_weights(ws_state["last_weights"])

    def _make_thread_worker_dataset(
        self,
        worker_id: int,
        num_workers: int,
        shared_readers: list[Any] | None = None,
    ) -> CombinedStreamingDataset:
        """Create an isolated per-thread combined dataset view sharing read-only child plans and live weights."""
        worker_ds = copy.copy(self)
        # Share the live-weight lock/reference across threads so set_weights() propagates live
        worker_ds._datasets = [
            ds._make_thread_worker_dataset(
                worker_id,
                num_workers,
                shared_reader=shared_readers[i] if shared_readers is not None else None,
            )
            if hasattr(ds, "_make_thread_worker_dataset")
            else copy.deepcopy(ds)
            for i, ds in enumerate(self._datasets)
        ]
        worker_ds._forced_worker_env = _WorkerEnv(world_size=num_workers, rank=worker_id)
        worker_ds._iterator = None
        return worker_ds

    def _close_reader(self) -> None:
        """Release readers held by child StreamingDataset instances."""
        for ds in self._datasets:
            closer = getattr(ds, "_close_reader", None)
            if closer is not None:
                closer()

    def __getstate__(self) -> dict[str, Any]:
        with self._weights_lock:
            state = self.__dict__.copy()
            state.pop("_weights_lock", None)
            state.pop("_weight_scheduler_ref", None)
            state["_iterator"] = None
            return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._weights_lock = threading.RLock()
        if not hasattr(self, "_weight_scheduler_ref"):
            self._weight_scheduler_ref = None
        if not hasattr(self, "_pending_weight_scheduler_state"):
            self._pending_weight_scheduler_state = None
        if not hasattr(self, "_xproc_weights"):
            self._xproc_weights = None

    @staticmethod
    def _validate_exhaustion_policy(policy: str) -> None:
        if policy not in ("stop", "repeat", "reshuffle_on_repeat", "redistribute"):
            raise ValueError(
                f"exhaustion_policy must be one of 'stop', 'repeat', 'reshuffle_on_repeat', 'redistribute'; "
                f"got {policy!r}"
            )

    @staticmethod
    def _resolve_token_costs(
        datasets: Sequence[Any],
        *,
        tokens_per_byte: Sequence[float] | float | None,
        tokens_per_sample: Sequence[float] | None,
        tokenizer: Any | None,
        calibration_samples: int,
        seed: int,
    ) -> tuple[list[float], list[TokenCalibration]]:
        n = len(datasets)
        if tokens_per_sample is not None:
            if len(tokens_per_sample) != n:
                raise ValueError(f"Length of tokens_per_sample ({len(tokens_per_sample)}) must match datasets ({n}).")
            costs = [float(x) for x in tokens_per_sample]
            if any(not math.isfinite(x) or x <= 0.0 for x in costs):
                raise ValueError(f"tokens_per_sample entries must be finite and > 0, got {tokens_per_sample!r}")
            calibs = [
                TokenCalibration(
                    tokens_per_byte=DEFAULT_FALLBACK_TOKENS_PER_BYTE,
                    avg_bytes_per_sample=c / DEFAULT_FALLBACK_TOKENS_PER_BYTE,
                    avg_tokens_per_sample=c,
                    samples_measured=0,
                    source="metadata",
                )
                for c in costs
            ]
            return costs, calibs

        tpb_list: list[float] | None = None
        if isinstance(tokens_per_byte, (int, float)):
            val = float(tokens_per_byte)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"tokens_per_byte must be finite and > 0, got {tokens_per_byte!r}")
            tpb_list = [val for _ in range(n)]
        elif tokens_per_byte is not None:
            if len(tokens_per_byte) != n:
                raise ValueError(f"Length of tokens_per_byte ({len(tokens_per_byte)}) must match datasets ({n}).")
            tpb_list = [float(x) for x in tokens_per_byte]
            if any(not math.isfinite(x) or x <= 0.0 for x in tpb_list):
                raise ValueError(f"tokens_per_byte entries must be finite and > 0, got {tokens_per_byte!r}")

        calibrations: list[TokenCalibration] = []
        costs = []
        for idx, ds in enumerate(datasets):
            if tpb_list is not None:
                tpb = tpb_list[idx]
                meta_bytes = _avg_bytes_from_chunks_config(ds)
                if meta_bytes is None:
                    est = estimate_tokens_per_byte(
                        ds,
                        tokenizer=None,
                        num_samples=calibration_samples,
                        seed=seed + idx,
                        fallback_tokens_per_byte=tpb,
                    )
                    avg_bytes = est.avg_bytes_per_sample
                else:
                    avg_bytes = meta_bytes
                avg_tokens = max(1.0, avg_bytes * tpb)
                cal = TokenCalibration(
                    tokens_per_byte=tpb,
                    avg_bytes_per_sample=avg_bytes,
                    avg_tokens_per_sample=avg_tokens,
                    samples_measured=0,
                    source="metadata",
                )
            else:
                cal = estimate_tokens_per_byte(
                    ds,
                    tokenizer=tokenizer,
                    num_samples=calibration_samples,
                    seed=seed + idx,
                )
            calibrations.append(cal)
            costs.append(max(1e-9, cal.avg_tokens_per_sample))
        return costs, calibrations

    @property
    def _live_target_weights(self) -> list[float] | None:
        return self._live_state["live_target_weights"]

    @_live_target_weights.setter
    def _live_target_weights(self, value: list[float] | None) -> None:
        self._live_state["live_target_weights"] = value

    @property
    def _weights_version(self) -> int:
        return int(self._live_state["version"])

    @_weights_version.setter
    def _weights_version(self, value: int) -> None:
        self._live_state["version"] = int(value)

    @property
    def _uses_extended_mixer(self) -> bool:
        return (
            self._weight_mode == "tokens"
            or self._weight_schedule is not None
            or self._explicit_exhaustion_policy
            or self._explicit_max_repeats
            or self._rng_mode != "mt19937"
            or self._num_lanes is not None
            or self._live_target_weights is not None
        )

    @property
    def token_calibrations(self) -> list[TokenCalibration] | None:
        return self._token_calibrations

    @property
    def tokens_per_sample(self) -> list[float]:
        return list(self._tokens_per_sample)

    @property
    def target_token_weights(self) -> list[float]:
        with self._weights_lock:
            return list(self._live_target_weights if self._live_target_weights is not None else self._target_weights)

    @property
    def effective_sample_weights(self) -> list[float]:
        with self._weights_lock:
            return list(self._live_state["weights"])

    def set_weights(self, new_weights: Sequence[float] | Mapping[str, float]) -> None:
        """Thread-safely and cross-process update mixture weights mid-epoch (e.g., for RL or cooldown).

        Accepts either a positional sequence matching ``len(datasets)`` or a named dict
        ``{name: weight}`` (partial updates on named datasets preserve unmentioned weights
        and renormalize). When ``weight_mode="tokens"``, ``new_weights`` specifies target
        token shares and is automatically converted into sample-sampling probabilities.
        """
        if isinstance(new_weights, Mapping):
            if not self._has_named_sources:
                raise ValueError("Named weight dict requires named datasets (datasets={'web': ds1, ...}).")
            unknown = [k for k in new_weights if k not in self._name_to_idx]
            if unknown:
                raise KeyError(f"Unknown dataset name(s) {unknown!r}; valid names: {self._source_names}")
            with self._weights_lock:
                cur = list(
                    self._live_state["live_target_weights"]
                    if self._live_state["live_target_weights"] is not None
                    else self._live_state["target_weights"]
                )
            for k, v in new_weights.items():
                cur[self._name_to_idx[k]] = float(v)
            normed = _normalize_weights(cur)
        else:
            if len(new_weights) != len(self._datasets):
                raise ValueError(f"Expected {len(self._datasets)} weights, got {len(new_weights)}.")
            normed = _normalize_weights(new_weights)

        sample_weights = (
            _token_to_sample_weights(normed, self._tokens_per_sample) if self._weight_mode == "tokens" else list(normed)
        )
        with self._weights_lock:
            self._live_state["live_target_weights"] = normed
            self._live_state["target_weights"] = list(normed)
            self._live_state["weights"] = sample_weights
            self._live_state["version"] += 1
            self._target_weights = list(normed)
            self._weights = sample_weights
            xproc = self._xproc_weights
            if xproc is not None and not xproc._closed:
                xproc.write(normed, live=True)

    def clear_live_weights(self) -> None:
        """Clear a live ``set_weights`` override and return to the static or scheduled weights."""
        with self._weights_lock:
            base_target = list(getattr(self, "_base_target_weights", self._target_weights))
            base_sample = list(getattr(self, "_base_weights", self._weights))
            self._live_state["live_target_weights"] = None
            self._live_state["target_weights"] = base_target
            self._live_state["weights"] = base_sample
            self._live_state["version"] += 1
            self._target_weights = list(base_target)
            self._weights = list(base_sample)
            xproc = self._xproc_weights
            if xproc is not None and not xproc._closed:
                xproc.write(base_target, live=False)

    def get_weights(self) -> list[float]:
        """Return the current effective sample-selection weights (thread-safe)."""
        with self._weights_lock:
            return list(self._live_state["weights"])

    def _resolve_weights_for_position(self, step: int, tokens_yielded: float) -> list[float]:
        with self._weights_lock:
            live = self._live_state["live_target_weights"]
            if live is not None:
                target = list(live)
            elif self._weight_schedule is not None:
                pos = tokens_yielded if self._weight_schedule.unit == "tokens" else float(step)
                target = self._weight_schedule.weights_at(pos)
            else:
                return list(self._live_state["weights"])

        if self._weight_mode == "tokens":
            return _token_to_sample_weights(target, self._tokens_per_sample)
        return target

    def get_len(self, num_workers: int, batch_size: int) -> int | None:
        if any(p in ("repeat", "reshuffle_on_repeat") for p in self._exhaustion_policies):
            return None
        if self._iterate_over_all or all(p == "redistribute" for p in self._exhaustion_policies):
            return self._get_total_length()
        return None

    def __len__(self) -> int | None:
        return self.get_len(1, 1)

    def _get_total_length(self) -> int:
        return sum(self._get_len(d) for d in self._datasets)

    def set_epoch(self, current_epoch: int) -> None:
        """Set the current epoch to the datasets on epoch starts.

        When using the StreamingDataLoader, this is done automatically.
        """
        if current_epoch != self._current_epoch:
            # Advancing to a new epoch invalidates pending checkpoints from an earlier epoch.
            self._pending_mixer_state = None
            self._pending_elastic_state = None
        self._current_epoch = current_epoch
        for dataset in self._datasets:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(current_epoch)

    def reset_state_dict(self) -> None:
        super().reset_state_dict()
        self._iterator = None
        self._pending_mixer_state = None
        self._pending_elastic_state = None

    def __iter__(self) -> Iterator[Any]:
        assert self._weights
        # Release any threads/locks left over from an earlier aborted epoch on this worker.
        self._close_reader()

        from litdata.streaming.dataset import get_thread_worker_env

        forced_worker_env = getattr(self, "_forced_worker_env", None) or get_thread_worker_env()
        worker_env = forced_worker_env if forced_worker_env is not None else _WorkerEnv.detect()

        num_samples_yielded = None
        if self._num_samples_yielded is not None and worker_env.rank in self._num_samples_yielded:
            num_samples_yielded = self._num_samples_yielded.get(worker_env.rank, 0)
        elif self._num_samples_yielded and worker_env.world_size > 1:
            # The checkpoint was taken before this worker's first batch.
            num_samples_yielded = [0 for _ in self._datasets]

        with self._weights_lock:
            cur_weights = list(self._live_state["weights"])

        self._iterator = _CombinedDatasetIterator(
            self._datasets,
            self._seed,
            cur_weights,
            self._use_streaming_dataloader,
            num_samples_yielded,
            self.batch_size,
            self._batching_method,
            self._iterate_over_all,
            parent=self,
            exhaustion_policies=self._exhaustion_policies,
            max_repeats=self._max_repeats,
            rng_mode=self._rng_mode,
            mixer_state=self._pending_mixer_state,
            elastic_state=self._pending_elastic_state,
            num_lanes=self._num_lanes,
            world_size=self._world_size,
            global_rank=self._global_rank,
            num_workers=max(1, worker_env.world_size),
            worker_rank=worker_env.rank,
            lane_policy=self._lane_policy,
        )
        return self._iterator

    def state_dict(
        self,
        num_workers: int,
        batch_size: int,
        num_samples_yielded: list[int] | None = None,
        *,
        include_mixer_state: bool | None = None,
    ) -> dict[str, Any]:
        ws = self._get_weight_scheduler()
        want_mixer = (
            (self._uses_extended_mixer or ws is not None) if include_mixer_state is None else bool(include_mixer_state)
        )

        if self._iterator is None:
            if num_samples_yielded is None:
                return {}
            base = _state_dict(self._datasets, num_samples_yielded, num_workers, batch_size)
            if want_mixer:
                base[_MIXER_STATE_KEY] = {
                    "seed": self._seed,
                    "rng_mode": self._rng_mode,
                    "step": int(sum(num_samples_yielded)),
                    "num_samples_yielded": [int(x) for x in num_samples_yielded],
                    "weight_mode": self._weight_mode,
                    "live_weights": list(self._live_target_weights) if self._live_target_weights is not None else None,
                    "live_weights_version": int(self._weights_version),
                    "exhaustion_policies": list(self._exhaustion_policies),
                }
            if ws is not None:
                base[_WEIGHT_SCHEDULER_KEY] = ws.state_dict()
            return base
        out = self._iterator.state_dict(num_workers, batch_size, include_mixer_state=want_mixer)
        if ws is not None:
            out[_WEIGHT_SCHEDULER_KEY] = ws.state_dict()
        return out

    def elastic_state_dict(
        self,
        num_workers: int | None = None,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Capture an O(1)-RNG, topology-independent elastic checkpoint for this mixture."""
        nw = self.num_workers if num_workers is None else int(num_workers)
        bs = self.batch_size if batch_size is None else batch_size
        bs_int = int(bs[0]) if isinstance(bs, Sequence) else int(bs)

        if self._iterator is not None:
            mixer = self._iterator.mixer_state_dict()
            child_states = self._iterator.elastic_child_states(nw, bs_int)
        else:
            mixer = {
                "seed": self._seed,
                "rng_mode": self._rng_mode,
                "rng_state": None,
                "step": 0,
                "tokens_yielded": 0.0,
                "num_samples_yielded": [0 for _ in self._datasets],
                "repeat_counts": [0 for _ in self._datasets],
                "exhausted_datasets": [False for _ in self._datasets],
                "live_weights": list(self._live_target_weights) if self._live_target_weights is not None else None,
                "live_weights_version": int(self._weights_version),
            }
            child_states = {}

        ws = self._get_weight_scheduler()
        return {
            "format": _COMBINED_ELASTIC_FORMAT,
            "seed": self._seed,
            "current_epoch": self._current_epoch,
            "num_datasets": len(self._datasets),
            "source_names": list(self._source_names) if self._has_named_sources else None,
            "num_lanes": self._num_lanes,
            "world_size": self._world_size,
            "global_rank": self._global_rank,
            "num_workers": nw,
            "batch_size": bs_int,
            "weight_mode": self._weight_mode,
            "tokens_per_sample": list(self._tokens_per_sample),
            "exhaustion_policies": list(self._exhaustion_policies),
            "weight_schedule": self._weight_schedule.to_dict() if self._weight_schedule is not None else None,
            "mixer": mixer,
            _WEIGHT_SCHEDULER_KEY: ws.state_dict() if ws is not None else None,
            "datasets": child_states,
        }

    @staticmethod
    def merge_elastic_state_dicts(states: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Merge elastic checkpoints across arbitrary ``(world_size, num_workers)`` into one canonical checkpoint.

        Accepts either direct ``CombinedStreamingDataset.elastic_state_dict()`` checkpoints
        or full ``StreamingDataLoader.state_dict()`` checkpoints wrapping an elastic combined dataset.
        """
        unwrapped: list[Mapping[str, Any]] = []
        for s in states:
            if not s:
                continue
            if s.get("format") == _COMBINED_ELASTIC_FORMAT:
                unwrapped.append(s)
            elif isinstance(s.get("dataset"), Mapping) and s["dataset"].get("format") == _COMBINED_ELASTIC_FORMAT:
                inner = dict(s["dataset"])
                if inner.get(_WEIGHT_SCHEDULER_KEY) is None and s.get(_WEIGHT_SCHEDULER_KEY) is not None:
                    inner[_WEIGHT_SCHEDULER_KEY] = s[_WEIGHT_SCHEDULER_KEY]
                unwrapped.append(inner)
            else:
                raise ValueError(f"Unsupported combined elastic checkpoint format: {s.get('format')!r}")

        non_empty = unwrapped
        if not non_empty:
            return {}

        first = non_empty[0]

        num_datasets = int(first["num_datasets"])
        num_lanes = first.get("num_lanes")

        # Merge per-dataset lane states or sample counts
        merged_datasets: dict[str, Any] = {}
        for idx in range(num_datasets):
            key = str(idx)
            per_ds = [s["datasets"][key] for s in non_empty if key in s.get("datasets", {})]
            if not per_ds:
                continue
            lane_dicts = [d for d in per_ds if isinstance(d, Mapping) and d.get("format") == "litdata.elastic_lanes.v1"]
            if lane_dicts:
                merged_datasets[key] = ElasticLaneScheduler.merge_state_dicts(lane_dicts, allow_mixed_epochs=True)
            else:
                total_yielded = sum(int(d.get("num_samples_yielded", 0)) for d in per_ds)
                merged_child = dict(per_ds[0])
                merged_child["num_samples_yielded"] = total_yielded
                merged_child["sample_in_epoch"] = total_yielded
                merged_child["resume_mode"] = "elastic"
                merged_datasets[key] = merged_child

        # Merge mixer state across ranks/workers using base + sum(delta) to avoid O(W^K) inflation across resumes.
        total_yielded_per_ds = [0 for _ in range(num_datasets)]
        max_base_per_ds = [0 for _ in range(num_datasets)]
        delta_per_ds = [0 for _ in range(num_datasets)]
        has_delta_samples = any("delta_samples_yielded" in s.get("mixer", {}) for s in non_empty)
        max_repeat_counts = [0 for _ in range(num_datasets)]
        all_exhausted = [True for _ in range(num_datasets)]
        total_step = 0
        max_base_step = 0
        sum_delta_step = 0
        has_delta_step = any("delta_step" in s.get("mixer", {}) for s in non_empty)
        total_tokens = 0.0
        max_base_tokens = 0.0
        sum_delta_tokens = 0.0
        has_delta_tokens = any("delta_tokens_yielded" in s.get("mixer", {}) for s in non_empty)
        best_rng_state = None
        best_step = -1
        latest_live_weights = None
        best_live_key: tuple[int, int] = (-1, -1)

        for s in non_empty:
            m = s.get("mixer", {})
            step = int(m.get("step", 0))
            total_step += step
            if "delta_step" in m:
                max_base_step = max(max_base_step, int(m.get("base_step", 0)))
                sum_delta_step += int(m["delta_step"])
            else:
                sum_delta_step += step
            toks = float(m.get("tokens_yielded", 0.0))
            total_tokens += toks
            if "delta_tokens_yielded" in m:
                max_base_tokens = max(max_base_tokens, float(m.get("base_tokens_yielded", 0.0)))
                sum_delta_tokens += float(m["delta_tokens_yielded"])
            else:
                sum_delta_tokens += toks
            if step >= best_step and m.get("rng_state") is not None:
                best_step = step
                best_rng_state = deepcopy(m["rng_state"])
            w_ver = int(m.get("live_weights_version", 0))
            live_key = (w_ver, step)
            if m.get("live_weights") is not None and live_key >= best_live_key:
                best_live_key = live_key
                latest_live_weights = list(m["live_weights"])
            for i, cnt in enumerate(m.get("num_samples_yielded", [])):
                if i < num_datasets:
                    total_yielded_per_ds[i] += int(cnt)
            if "delta_samples_yielded" in m:
                for i, b in enumerate(m.get("base_samples_yielded", [])):
                    if i < num_datasets:
                        max_base_per_ds[i] = max(max_base_per_ds[i], int(b))
                for i, d in enumerate(m.get("delta_samples_yielded", [])):
                    if i < num_datasets:
                        delta_per_ds[i] += int(d)
            else:
                for i, cnt in enumerate(m.get("num_samples_yielded", [])):
                    if i < num_datasets:
                        delta_per_ds[i] += int(cnt)
            for i, rc in enumerate(m.get("repeat_counts", [])):
                if i < num_datasets:
                    max_repeat_counts[i] = max(max_repeat_counts[i], int(rc))
            ex_list = m.get("exhausted_datasets")
            for i in range(num_datasets):
                ex_val = bool(ex_list[i]) if ex_list and i < len(ex_list) else False
                all_exhausted[i] = all_exhausted[i] and ex_val

        if has_delta_step:
            total_step = max_base_step + sum_delta_step
        if has_delta_tokens:
            total_tokens = max_base_tokens + sum_delta_tokens
        if has_delta_samples:
            total_yielded_per_ds = [max_base_per_ds[i] + delta_per_ds[i] for i in range(num_datasets)]

        # When every child uses elastic lanes without repeats, derive exact idempotent per-dataset
        # yielded counts directly from merged lane cursors so re-merging a restored checkpoint with
        # partial worker progress never double-counts prior steps.
        if merged_datasets and all(rc == 0 for rc in max_repeat_counts):
            all_lanes_fmt = all(
                merged_datasets.get(str(i), {}).get("format") == "litdata.elastic_lanes.v1"
                for i in range(num_datasets)
                if str(i) in merged_datasets
            )
            if all_lanes_fmt:
                exact_per_ds = [0 for _ in range(num_datasets)]
                for i in range(num_datasets):
                    ds_st = merged_datasets.get(str(i))
                    if isinstance(ds_st, Mapping):
                        exact_per_ds[i] = sum(
                            int(c.get("samples_yielded", 0))
                            for c in ds_st.get("lanes", {}).values()
                            if isinstance(c, Mapping)
                        )
                total_yielded_per_ds = exact_per_ds
                total_step = sum(exact_per_ds)
                tps = list(first.get("tokens_per_sample", [1.0] * num_datasets))
                if len(tps) == num_datasets:
                    total_tokens = sum(exact_per_ds[i] * float(tps[i]) for i in range(num_datasets))

        merged_ws = merge_weight_scheduler_states([s.get(_WEIGHT_SCHEDULER_KEY) for s in non_empty])

        merged_mixer = {
            "seed": int(first["seed"]),
            "rng_mode": first.get("mixer", {}).get("rng_mode", "mt19937"),
            "rng_state": best_rng_state,
            "step": total_step,
            "base_step": total_step,
            "delta_step": 0,
            "tokens_yielded": total_tokens,
            "base_tokens_yielded": total_tokens,
            "delta_tokens_yielded": 0.0,
            "num_samples_yielded": total_yielded_per_ds,
            "base_samples_yielded": list(total_yielded_per_ds),
            "delta_samples_yielded": [0 for _ in range(num_datasets)],
            "repeat_counts": max_repeat_counts,
            "exhausted_datasets": all_exhausted,
            "live_weights": latest_live_weights,
            "live_weights_version": max(0, best_live_key[0]),
        }

        return {
            "format": _COMBINED_ELASTIC_FORMAT,
            "seed": int(first["seed"]),
            "current_epoch": int(first.get("current_epoch", 0)),
            "num_datasets": num_datasets,
            "source_names": first.get("source_names"),
            "num_lanes": num_lanes,
            "weight_mode": first.get("weight_mode", "samples"),
            "tokens_per_sample": list(first.get("tokens_per_sample", [1.0] * num_datasets)),
            "exhaustion_policies": list(first.get("exhaustion_policies", ["stop"] * num_datasets)),
            "weight_schedule": first.get("weight_schedule"),
            "mixer": merged_mixer,
            _WEIGHT_SCHEDULER_KEY: merged_ws,
            "datasets": merged_datasets,
        }

    def load_elastic_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore an elastic checkpoint onto the current ``(world_size, global_rank, num_workers)`` topology."""
        if not state:
            return
        if state.get("format") != _COMBINED_ELASTIC_FORMAT:
            raise ValueError(f"Unsupported combined elastic checkpoint format: {state.get('format')!r}")

        ckpt_num_datasets = int(state["num_datasets"])
        if ckpt_num_datasets != len(self._datasets):
            raise ValueError(f"Elastic checkpoint has {ckpt_num_datasets} datasets, expected {len(self._datasets)}.")
        ckpt_lanes = state.get("num_lanes")
        if ckpt_lanes is not None and self._num_lanes is not None and int(ckpt_lanes) != self._num_lanes:
            raise ValueError(f"Elastic checkpoint has num_lanes={ckpt_lanes}, expected num_lanes={self._num_lanes}.")
        if state.get("weight_mode") is not None and state["weight_mode"] != self._weight_mode:
            raise ValueError(
                f"Elastic checkpoint has weight_mode={state['weight_mode']!r}, expected {self._weight_mode!r}."
            )

        self._current_epoch = int(state.get("current_epoch", self._current_epoch))
        self.set_epoch(self._current_epoch)
        self._pending_elastic_state = deepcopy(dict(state))
        mixer = state.get("mixer")
        if isinstance(mixer, Mapping):
            self._pending_mixer_state = deepcopy(dict(mixer))
            if mixer.get("live_weights") is not None:
                self.set_weights(mixer["live_weights"])
            elif self._live_target_weights is not None:
                self.clear_live_weights()

        self._apply_restored_weight_scheduler_state(state.get(_WEIGHT_SCHEDULER_KEY))

        # For non-lane StreamingDatasets, propagate elastic child state_dicts directly.
        if self._num_lanes is None:
            ds_states = state.get("datasets", {})
            for idx, ds in enumerate(self._datasets):
                child_state = ds_states.get(str(idx))
                if isinstance(child_state, Mapping) and hasattr(ds, "load_state_dict"):
                    ds.load_state_dict(dict(child_state))

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore either a legacy checkpoint, an O(1)-RNG extended checkpoint, or an elastic checkpoint."""
        if not state_dict:
            return

        if state_dict.get("format") == _COMBINED_ELASTIC_FORMAT:
            self.load_elastic_state_dict(state_dict)
            return

        ds_section = state_dict.get("dataset", state_dict)
        if not isinstance(ds_section, dict):
            return

        mixer_state = state_dict.get(_MIXER_STATE_KEY) or ds_section.get(_MIXER_STATE_KEY)
        if isinstance(mixer_state, Mapping):
            self._pending_mixer_state = deepcopy(dict(mixer_state))
            if mixer_state.get("live_weights") is not None:
                self.set_weights(mixer_state["live_weights"])
            elif self._live_target_weights is not None:
                self.clear_live_weights()

        ws_state = state_dict.get(_WEIGHT_SCHEDULER_KEY) or ds_section.get(_WEIGHT_SCHEDULER_KEY)
        self._apply_restored_weight_scheduler_state(ws_state)

        reserved = {_MIXER_STATE_KEY, _WEIGHT_SCHEDULER_KEY}
        child_keys = [k for k in ds_section if k not in reserved]
        if len(child_keys) != len(self._datasets):
            if not self._force_override_state_dict:
                raise RuntimeError(
                    f"The provided state doesn't match the current number of datasets: {self._datasets}."
                )
            if len(child_keys) > len(self._datasets):
                raise RuntimeError(
                    "Currently it's only possible to add datasets to the end of the dataset list when overriding state."
                )

        for dataset_idx, dataset in enumerate(self._datasets):
            if str(dataset_idx) in ds_section:
                dataset.load_state_dict(ds_section[str(dataset_idx)])
            elif not self._force_override_state_dict:
                raise RuntimeError(f"The provided state doesn't contain the index {dataset_idx}.")

        if self._use_streaming_dataloader and "num_samples_yielded" in state_dict:
            self._num_samples_yielded = deepcopy(state_dict["num_samples_yielded"])


class _CombinedDatasetIterator(Iterator):
    def __init__(
        self,
        datasets: list[StreamingDataset],
        seed: int,
        weights: Sequence[float | None],
        use_streaming_dataloader: bool,
        num_samples_yielded: Any,
        batch_size: int | Sequence[int],
        batching_method: BatchingMethodType,
        iterate_over_all: bool = False,
        *,
        parent: CombinedStreamingDataset | None = None,
        exhaustion_policies: Sequence[ExhaustionPolicy] | None = None,
        max_repeats: Sequence[int | None] | None = None,
        rng_mode: RngMode = "mt19937",
        mixer_state: Mapping[str, Any] | None = None,
        elastic_state: Mapping[str, Any] | None = None,
        num_lanes: int | None = None,
        world_size: int = 1,
        global_rank: int = 0,
        num_workers: int = 1,
        worker_rank: int = 0,
        lane_policy: LaneAssignmentPolicy = "contiguous",
    ) -> None:
        self._datasets = datasets
        self._parent = parent
        self._seed = seed
        self._rng_mode: RngMode = rng_mode
        self._num_lanes = num_lanes
        self._world_size = world_size
        self._global_rank = global_rank
        self._num_workers = num_workers
        self._worker_rank = worker_rank
        self._lane_policy: LaneAssignmentPolicy = lane_policy
        self._base_epoch = parent._current_epoch if parent is not None else 0

        self._exhaustion_policies: list[ExhaustionPolicy] = (
            list(exhaustion_policies)
            if exhaustion_policies is not None
            else [("redistribute" if iterate_over_all else "stop") for _ in datasets]
        )
        self._max_repeats: list[int | None] = list(max_repeats) if max_repeats is not None else [None for _ in datasets]
        self._repeat_counts: list[int] = [0 for _ in datasets]
        self._exhausted: list[bool] = [False for _ in datasets]

        # Open underlying iterators lazily when initial weight == 0 (critical for 50+ dataset mixtures!)
        self._saved_ds_states: dict[str, Any] = (
            dict(elastic_state.get("datasets", {})) if isinstance(elastic_state, Mapping) else {}
        )
        self._lane_iters: list[_LaneBackedDatasetIter | None] = [None for _ in datasets]
        self._dataset_iters: list[Iterator[Any] | None] = [None for _ in datasets]

        self._dataset_indexes: list[int | None] = list(range(len(datasets)))
        if num_samples_yielded is not None:
            padded_yielded = [int(x) for x in num_samples_yielded[: len(datasets)]]
            padded_yielded.extend([0] * (len(datasets) - len(padded_yielded)))
            self._num_samples_yielded: list[int] = padded_yielded
        else:
            self._num_samples_yielded = [0 for _ in range(len(datasets))]
        if parent is not None:
            with parent._weights_lock:
                snap_weights = list(parent._live_state["weights"]) if weights is None else list(deepcopy(weights))
                self._last_weights_version: int = int(parent._live_state["version"])
        else:
            snap_weights = list(deepcopy(weights))
            self._last_weights_version = 0
        self._original_weights: list[float | None] = list(snap_weights)
        self._weights: list[float | None] = list(snap_weights)
        self._step: int = int(sum(self._num_samples_yielded))
        self._tokens_yielded: float = 0.0
        self._last_xproc_seq: int = (
            parent._xproc_weights.version if parent is not None and parent._xproc_weights is not None else 0
        )

        # Restored before opening the datasets: a repeating one resumes from its count.
        self._knows_worker_counts: bool = num_samples_yielded is not None
        if mixer_state is not None:
            if mixer_state.get("num_samples_yielded") is not None and num_samples_yielded is None:
                raw_nsy = [int(x) for x in mixer_state["num_samples_yielded"][: len(datasets)]]
                raw_nsy.extend([0] * (len(datasets) - len(raw_nsy)))
                self._num_samples_yielded = raw_nsy
                # The mixer state may hold the total over all workers.
                self._knows_worker_counts = num_workers == 1
            if mixer_state.get("repeat_counts") is not None:
                raw_rc = [int(x) for x in mixer_state["repeat_counts"][: len(datasets)]]
                raw_rc.extend([0] * (len(datasets) - len(raw_rc)))
                self._repeat_counts = raw_rc

        # Eagerly open only active (weight > 0) or checkpoint-restored datasets; weight==0 datasets open lazily!
        for idx in range(len(datasets)):
            w = self._weights[idx]
            has_saved = str(idx) in self._saved_ds_states
            if (w is not None and w > 0.0) or has_saved:
                self._ensure_dataset_iter(idx)

        self._rng: random.Random | CounterPRNG = (
            CounterPRNG(seed) if rng_mode == "counter" else random.Random(seed)  # noqa: S311
        )
        self._iterate_over_all = iterate_over_all
        self._batching_method = batching_method
        self._batch_size = batch_size

        if isinstance(batch_size, Sequence) and len(batch_size) != len(datasets):
            raise ValueError("When providing a sequence of batch sizes, its length must match the number of datasets.")
        self._is_done = False

        # O(1) RNG restore when mixer_state carries rng_state; O(1) seek for CounterPRNG;
        # fast fallback for legacy v1 checkpoints without rng_state.
        restored_rng = False
        self._samples_yielded_in_batch = 0
        self._cur_dataset_index = -1
        if mixer_state is not None:
            if mixer_state.get("step") is not None:
                self._step = int(mixer_state["step"])
            if mixer_state.get("tokens_yielded") is not None:
                self._tokens_yielded = float(mixer_state["tokens_yielded"])
            if mixer_state.get("cur_dataset_index") is not None:
                restored_cur = int(mixer_state["cur_dataset_index"])
                if -1 <= restored_cur < len(datasets):
                    self._cur_dataset_index = restored_cur
            if mixer_state.get("samples_yielded_in_batch") is not None:
                self._samples_yielded_in_batch = max(0, int(mixer_state["samples_yielded_in_batch"]))
            if mixer_state.get("exhausted_datasets") is not None:
                for i, is_ex in enumerate(mixer_state["exhausted_datasets"]):
                    if i < len(self._exhausted) and is_ex:
                        lane_it = self._lane_iters[i]
                        if lane_it is None or lane_it.scheduler.exhausted:
                            self._mark_dataset_exhausted(i)
            for i, lane_it in enumerate(self._lane_iters):
                if lane_it is not None and lane_it.scheduler.exhausted:
                    policy = self._exhaustion_policies[i]
                    limit = self._max_repeats[i]
                    # Only mark exhausted on restore if this dataset cannot repeat and is redistributing;
                    # repeat / reshuffle_on_repeat reopen on next draw, and stop halts on next draw.
                    if policy == "redistribute" or (
                        policy in ("repeat", "reshuffle_on_repeat")
                        and limit is not None
                        and self._repeat_counts[i] >= limit
                    ):
                        self._mark_dataset_exhausted(i)
            rng_state = mixer_state.get("rng_state")
            if isinstance(rng_state, Mapping):
                _deserialize_rng_state(self._rng, rng_state)
                restored_rng = True

        # Immutable baseline from restored checkpoint + per-worker incremental deltas for idempotent elastic merges.
        self._base_step: int = int(self._step)
        self._delta_step: int = 0
        self._base_tokens_yielded: float = float(self._tokens_yielded)
        self._delta_tokens_yielded: float = 0.0
        self._base_samples_yielded: list[int] = list(self._num_samples_yielded)
        self._delta_samples_yielded: list[int] = [0 for _ in datasets]

        if not restored_rng and num_samples_yielded is not None:
            _advance_rng_legacy(self._rng, sum(num_samples_yielded))
        elif not restored_rng and isinstance(self._rng, CounterPRNG) and self._step > 0:
            self._rng.jump(self._step)

        self._use_streaming_dataloader = use_streaming_dataloader

        emit_trace("combined", "B", CAT_EPOCH)

    def _ensure_dataset_iter(self, idx: int) -> Iterator[Any]:
        existing = self._dataset_iters[idx]
        if existing is not None:
            return existing
        dataset = self._datasets[idx]
        if self._num_lanes is not None:
            ds_saved = self._saved_ds_states.get(str(idx))
            shuffle_flag = bool(getattr(dataset, "shuffle", True))
            lane_iter = _LaneBackedDatasetIter(
                dataset,
                num_lanes=self._num_lanes,
                seed=self._seed + idx * 1009,
                epoch=self._base_epoch,
                shuffle=shuffle_flag,
                world_size=self._world_size,
                global_rank=self._global_rank,
                num_workers=self._num_workers,
                worker_rank=self._worker_rank,
                lane_policy=self._lane_policy,
                saved_lane_state=ds_saved,
            )
            self._lane_iters[idx] = lane_iter
            self._dataset_iters[idx] = lane_iter
            return lane_iter
        saved_state = getattr(dataset, "_state_dict", None)
        saved_epoch = getattr(dataset, "current_epoch", None)
        try:
            it = self._resume_repeating_dataset(idx)
        except BaseException:
            # Keep the checkpoint and the epoch, so that iterating again resumes instead of starting over.
            dataset._state_dict = saved_state
            dataset.current_epoch = saved_epoch
            raise
        if it is None:
            it = iter(dataset)
        self._dataset_iters[idx] = it
        return it

    def _resume_repeating_dataset(self, idx: int) -> Iterator[Any] | None:
        """Reopen a repeating dataset in the pass its checkpoint stopped in, or ``None`` if there is nothing to map.

        The checkpoint counts samples over all passes, while a ``StreamingDataset`` only resumes within one.
        """
        dataset = self._datasets[idx]
        policy = self._exhaustion_policies[idx]
        if policy not in ("repeat", "reshuffle_on_repeat") or not isinstance(dataset, StreamingDataset):
            return None
        state = dataset._state_dict
        if (
            not state
            or not self._knows_worker_counts
            or state.get("resume_mode") == "elastic"
            # LDV2 does not tell how many samples a worker reads per pass, so the count cannot be split.
            or dataset._backend.format_name == "v2"
            or topology_changed(
                state,
                world_size=dataset.distributed_env.world_size,
                num_workers=self._num_workers,
                batch_size=dataset.batch_size,
            )
        ):
            return None

        def open_pass(epoch: int) -> int:
            # Only an open dataset knows how many samples this worker reads.
            dataset.set_epoch(epoch)
            StreamingDataset.__iter__(dataset)  # a subclass may define `__iter__` as a generator, which opens nothing
            return dataset.stop_length

        dataset.reset_state_dict()
        stride = _REPEAT_EPOCH_STRIDE if policy == "reshuffle_on_repeat" else 0
        first_length = later_length = open_pass(self._base_epoch or dataset.current_epoch)
        if stride and dataset.distributed_env.num_nodes > 1:
            # `FullShuffle` splits the samples differently between the nodes after epoch 1.
            later_length = open_pass(self._base_epoch + stride)

        repeats, position, epoch = 0, self._num_samples_yielded[idx], state["current_epoch"]
        if position > first_length and later_length:
            # A pass that was read to its end is still the current one, so `max_repeats` applies on the next draw.
            repeats, position = divmod(position - first_length - 1, later_length)
            repeats, position = repeats + 1, position + 1
            epoch = self._base_epoch + repeats * stride
        self._repeat_counts[idx] = repeats

        # The dataset derives each worker's position from a total over all workers, capped at its length:
        # pass the total that puts this worker at `position` and read the few samples lost to the cap.
        full_batches, remainder = divmod(position, dataset.batch_size)
        total = (full_batches * self._num_workers + self._worker_rank) * dataset.batch_size + remainder
        total = min(total, len(dataset))
        dataset.load_state_dict({**state, "current_epoch": epoch, "num_samples_yielded": total})
        it = iter(dataset)
        for _ in range(position - _replay_sampling(total, dataset.batch_size, self._num_workers)[self._worker_rank]):
            next(it)
        return it

    def _release_inactive_handles(self, new_weights: Sequence[float | None]) -> None:
        """Close open file/mmap handles on datasets whose weight transitioned to 0.0 (keeps cursors intact)."""
        for idx, (old_w, new_w) in enumerate(zip(self._weights, new_weights)):
            if (old_w or 0.0) > 0.0 and (new_w or 0.0) == 0.0:
                ds = self._datasets[idx]
                cache = getattr(ds, "cache", None)
                reader = getattr(cache, "_reader", None) if cache is not None else None
                item_loader = getattr(reader, "_item_loader", None) if reader is not None else None
                closer = getattr(item_loader, "_close_open_chunk", None)
                if closer is not None:
                    with contextlib.suppress(Exception):
                        closer()

    def _sync_dynamic_weights(self) -> None:
        """Refresh active weights from live thread/process ``set_weights`` updates or ``WeightSchedule``."""
        parent = self._parent
        if parent is None:
            return

        # Fast path (~30 ns): check cross-process SHM seqlock version when running under backend="process"
        xproc = parent._xproc_weights
        xproc_changed = False
        if xproc is not None and not xproc._closed:
            cur_seq = xproc.version
            if cur_seq != self._last_xproc_seq:
                snap = xproc.read()
                if snap is not None:
                    seq, live_flag, target_vals = snap
                    self._last_xproc_seq = seq
                    xproc_changed = True
                    with parent._weights_lock:
                        if live_flag:
                            normed = _normalize_weights(target_vals)
                            sample_w = (
                                _token_to_sample_weights(normed, parent._tokens_per_sample)
                                if parent._weight_mode == "tokens"
                                else list(normed)
                            )
                            parent._live_state["live_target_weights"] = normed
                            parent._live_state["target_weights"] = list(normed)
                            parent._live_state["weights"] = sample_w
                            parent._live_state["version"] += 1
                        else:
                            parent._live_state["live_target_weights"] = None
                            parent._live_state["version"] += 1

        with parent._weights_lock:
            cur_ver = int(parent._live_state["version"])
            live_target = parent._live_state["live_target_weights"]
            need_update = (
                xproc_changed
                or cur_ver != self._last_weights_version
                or (parent._weight_schedule is not None and live_target is None)
            )
            if not need_update:
                return
            self._last_weights_version = cur_ver
            if live_target is not None:
                resolved = list(parent._live_state["weights"])
            elif parent._weight_schedule is not None:
                pos = self._tokens_yielded if parent._weight_schedule.unit == "tokens" else float(self._step)
                target = parent._weight_schedule.weights_at(pos)
                resolved = (
                    _token_to_sample_weights(target, parent._tokens_per_sample)
                    if parent._weight_mode == "tokens"
                    else target
                )
            else:
                resolved = list(parent._live_state["weights"])

        active_sum = sum(resolved[i] for i in range(len(self._datasets)) if self._dataset_indexes[i] is not None)
        if active_sum <= 0.0:
            new_weights = [None if self._dataset_indexes[i] is None else 0.0 for i in range(len(self._datasets))]
            self._release_inactive_handles(new_weights)
            self._weights = new_weights
            return
        new_weights = [
            None if self._dataset_indexes[i] is None else resolved[i] / active_sum for i in range(len(self._datasets))
        ]
        self._release_inactive_handles(new_weights)
        self._weights = new_weights

    def _mark_dataset_exhausted(self, dataset_index: int) -> None:
        self._exhausted[dataset_index] = True
        self._dataset_indexes[dataset_index] = None
        if dataset_index < len(self._weights):
            self._weights[dataset_index] = None
        remaining_sum = sum(w for w in self._weights if w is not None)
        if remaining_sum > 0.0:
            self._weights = [None if w is None else w / remaining_sum for w in self._weights]

    def _reopen_dataset_iter(self, dataset_index: int, reshuffle: bool) -> None:
        self._repeat_counts[dataset_index] += 1
        repeat_epoch = self._base_epoch + (
            self._repeat_counts[dataset_index] * _REPEAT_EPOCH_STRIDE if reshuffle else 0
        )
        ds = self._datasets[dataset_index]
        if self._num_lanes is not None:
            prev_lane_iter = self._lane_iters[dataset_index]
            if prev_lane_iter is not None:
                prev_lane_iter.close()
            shuffle_flag = bool(getattr(ds, "shuffle", True))
            lane_iter = _LaneBackedDatasetIter(
                ds,
                num_lanes=self._num_lanes,
                seed=self._seed + dataset_index * 1009,
                epoch=repeat_epoch,
                shuffle=shuffle_flag,
                world_size=self._world_size,
                global_rank=self._global_rank,
                num_workers=self._num_workers,
                worker_rank=self._worker_rank,
                lane_policy=self._lane_policy,
            )
            self._lane_iters[dataset_index] = lane_iter
            self._dataset_iters[dataset_index] = lane_iter
            return

        if hasattr(ds, "set_epoch"):
            ds.set_epoch(repeat_epoch)
        self._dataset_iters[dataset_index] = iter(ds)

    def _close_all_children(self) -> None:
        """Close all child dataset readers/threads when the combined iterator terminates early."""
        for ds in self._datasets:
            closer = getattr(ds, "_close_reader", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    closer()

    def _uses_legacy_fast_path(self) -> bool:
        return self._parent is None or (
            not self._parent._explicit_exhaustion_policy
            and not self._parent._explicit_max_repeats
            and self._num_lanes is None
            and self._parent._rng_mode == "mt19937"
            and self._parent._weight_schedule is None
            and self._parent._live_target_weights is None
            and self._parent._xproc_weights is None
            and self._parent._get_weight_scheduler() is None
            and self._parent._weight_mode == "samples"
            and not any((w or 0.0) == 0.0 for w in self._weights)
        )

    def __next__(self) -> Any:
        # Preserve exact legacy fast-path semantics when no new features are active.
        if self._uses_legacy_fast_path() and self._iterate_over_all:
            while True:
                try:
                    indexes_left = [index for index in self._dataset_indexes if index is not None]
                    if len(indexes_left) > 1:
                        dataset_index = self._get_dataset_index()
                    elif len(indexes_left) == 1:
                        dataset_index = indexes_left[0]
                    else:
                        emit_trace("combined", "E", CAT_EPOCH)
                        raise StopIteration
                    return self._get_sample(dataset_index)
                except StopIteration as e:
                    if len(indexes_left) == 1:
                        self._dataset_indexes = list(range(len(self._datasets)))
                        self._weights = deepcopy(self._original_weights)
                        emit_trace("combined", "E", CAT_EPOCH)
                        raise e
                    self._mark_dataset_exhausted(dataset_index)

        if self._uses_legacy_fast_path() and not self._iterate_over_all:
            if not any(index is not None for index in self._dataset_indexes):
                self._close_all_children()
                emit_trace("combined", "E", CAT_EPOCH)
                raise StopIteration
            try:
                return self._get_sample(self._get_dataset_index())
            except StopIteration:
                self._close_all_children()
                raise

        # General upgraded loop supporting per-dataset exhaustion policies, schedules, and live weights.
        while True:
            self._sync_dynamic_weights()
            indexes_left = [index for index in self._dataset_indexes if index is not None]
            if not indexes_left:
                self._close_all_children()
                emit_trace("combined", "E", CAT_EPOCH)
                raise StopIteration

            active_positive = [i for i in indexes_left if i < len(self._weights) and (self._weights[i] or 0.0) > 0.0]
            if not active_positive:
                self._close_all_children()
                emit_trace("combined", "E", CAT_EPOCH)
                raise StopIteration

            dataset_index = active_positive[0] if len(active_positive) == 1 else self._get_dataset_index()

            try:
                return self._get_sample(dataset_index)
            except StopIteration:
                policy = self._exhaustion_policies[dataset_index]
                if policy == "stop":
                    self._close_all_children()
                    emit_trace("combined", "E", CAT_EPOCH)
                    raise

                if policy in ("repeat", "reshuffle_on_repeat"):
                    limit = self._max_repeats[dataset_index]
                    if limit is None or self._repeat_counts[dataset_index] < limit:
                        self._reopen_dataset_iter(dataset_index, reshuffle=(policy == "reshuffle_on_repeat"))
                        try:
                            return self._get_sample(dataset_index)
                        except StopIteration:
                            # Underlying dataset is genuinely empty; avoid infinite loop.
                            pass

                # Exhausted (either "redistribute", max_repeats reached, or empty dataset)
                self._mark_dataset_exhausted(dataset_index)
                if len(indexes_left) == 1:
                    emit_trace("combined", "E", CAT_EPOCH)
                    raise

    def _get_dataset_index(self) -> int:
        if self._batching_method == BatchingMethod.STRATIFIED:
            dataset_idx = self._set_new_dataset_index()
        elif self._batching_method == BatchingMethod.PER_STREAM:
            if (
                self._cur_dataset_index == -1
                or self._dataset_indexes[self._cur_dataset_index] is None
                or (self._weights[self._cur_dataset_index] or 0.0) <= 0.0
            ):
                self._cur_dataset_index = self._set_new_dataset_index()
                self._samples_yielded_in_batch = 0

            dataset_idx = self._cur_dataset_index
            limit = self._batch_size[dataset_idx] if isinstance(self._batch_size, Sequence) else self._batch_size

            if self._samples_yielded_in_batch >= limit:
                other = [
                    i
                    for i in self._dataset_indexes
                    if i is not None and i != self._cur_dataset_index and (self._weights[i] or 0.0) > 0.0
                ]
                if other:
                    other_weights = [float(self._weights[i]) for i in other]  # type: ignore[arg-type]
                    (candidate_idx,) = self._rng.choices(other, weights=other_weights, k=1)
                else:
                    candidate_idx = self._cur_dataset_index
                self._cur_dataset_index = candidate_idx
                self._samples_yielded_in_batch = 0
                dataset_idx = self._cur_dataset_index

            self._samples_yielded_in_batch += 1
        else:
            raise ValueError(f"Invalid batching method: {self._batching_method}")
        return dataset_idx

    def _set_new_dataset_index(self) -> int:
        indexes = [index for index in self._dataset_indexes if index is not None]
        weights = [float(w) for w in self._weights if w is not None]
        (dataset_index,) = self._rng.choices(indexes, weights=weights, k=1)
        return dataset_index

    def _get_sample(self, dataset_index: int) -> Any:
        it = self._dataset_iters[dataset_index]
        if it is None:
            it = self._ensure_dataset_iter(dataset_index)
        sample = next(it)
        self._num_samples_yielded[dataset_index] += 1
        self._delta_samples_yielded[dataset_index] += 1
        self._step += 1
        self._delta_step += 1
        if self._parent is not None and dataset_index < len(self._parent._tokens_per_sample):
            tok_inc = self._parent._tokens_per_sample[dataset_index]
            self._tokens_yielded += tok_inc
            self._delta_tokens_yielded += tok_inc

        if self._use_streaming_dataloader:
            out: dict[str, Any] = {
                __SAMPLES_KEY__: sample,
                __NUM_SAMPLES_YIELDED_KEY__: self._num_samples_yielded,
            }
            if self._num_lanes is not None:
                out[__ELASTIC_ITER_KEY__] = self
            return out
        return sample

    def worker_elastic_snapshot(self) -> dict[str, Any]:
        """Capture this worker's exact O(owned_lanes) elastic checkpoint right after producing a batch."""
        parent = self._parent
        bs_int = int(self._batch_size[0]) if isinstance(self._batch_size, Sequence) else int(self._batch_size)
        return {
            "format": _COMBINED_ELASTIC_FORMAT,
            "seed": self._seed,
            "current_epoch": self._base_epoch,
            "num_datasets": len(self._datasets),
            "source_names": list(parent._source_names) if parent is not None and parent._has_named_sources else None,
            "num_lanes": self._num_lanes,
            "world_size": self._world_size,
            "global_rank": self._global_rank,
            "num_workers": self._num_workers,
            "batch_size": bs_int,
            "weight_mode": parent._weight_mode if parent is not None else "samples",
            "tokens_per_sample": list(parent._tokens_per_sample) if parent is not None else [1.0] * len(self._datasets),
            "exhaustion_policies": list(self._exhaustion_policies),
            "weight_schedule": (
                parent._weight_schedule.to_dict()
                if parent is not None and parent._weight_schedule is not None
                else None
            ),
            "mixer": self.mixer_state_dict(),
            "datasets": self.elastic_child_states(self._num_workers, bs_int),
        }

    def mixer_state_dict(self) -> dict[str, Any]:
        return {
            "seed": self._seed,
            "rng_mode": self._rng_mode,
            "rng_state": _serialize_rng_state(self._rng),
            "step": int(self._step),
            "base_step": int(self._base_step),
            "delta_step": int(self._delta_step),
            "tokens_yielded": float(self._tokens_yielded),
            "base_tokens_yielded": float(self._base_tokens_yielded),
            "delta_tokens_yielded": float(self._delta_tokens_yielded),
            "num_samples_yielded": [int(x) for x in self._num_samples_yielded],
            "base_samples_yielded": [int(x) for x in self._base_samples_yielded],
            "delta_samples_yielded": [int(x) for x in self._delta_samples_yielded],
            "repeat_counts": [int(x) for x in self._repeat_counts],
            "exhausted_datasets": [bool(x) for x in self._exhausted],
            "cur_dataset_index": int(self._cur_dataset_index),
            "samples_yielded_in_batch": int(self._samples_yielded_in_batch),
            "live_weights": (
                list(self._parent._live_target_weights)
                if self._parent is not None and self._parent._live_target_weights is not None
                else None
            ),
            "live_weights_version": int(self._parent._weights_version) if self._parent is not None else 0,
        }

    def elastic_child_states(self, num_workers: int, batch_size: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for idx, dataset in enumerate(self._datasets):
            lane_iter = self._lane_iters[idx]
            if lane_iter is not None:
                out[str(idx)] = lane_iter.state_dict()
            elif str(idx) in self._saved_ds_states:
                out[str(idx)] = deepcopy(self._saved_ds_states[str(idx)])
            elif self._num_lanes is not None:
                # Lazy zero-weight dataset never activated on this worker: emit a valid empty
                # elastic-lanes state dict without opening caches or mmaps on disk.
                out[str(idx)] = {
                    "format": "litdata.elastic_lanes.v1",
                    "num_lanes": self._num_lanes,
                    "seed": self._seed + idx * 1009,
                    "epoch": self._base_epoch,
                    "lanes": {},
                }
            elif hasattr(dataset, "state_dict"):
                out[str(idx)] = dataset.state_dict(
                    num_samples_yielded=self._num_samples_yielded[idx],
                    num_workers=num_workers,
                    batch_size=batch_size,
                )
            else:
                out[str(idx)] = {"num_samples_yielded": int(self._num_samples_yielded[idx])}
        return out

    def state_dict(
        self,
        num_workers: int = 0,
        batch_size: int = 1,
        *,
        include_mixer_state: bool = False,
    ) -> dict[str, Any]:
        state = _state_dict(self._datasets, self._num_samples_yielded, num_workers, batch_size)
        if include_mixer_state:
            state[_MIXER_STATE_KEY] = self.mixer_state_dict()
        return state


def _state_dict(
    datasets: list[StreamingDataset], num_samples_yielded: list[int], num_workers: int = 0, batch_size: int = 1
) -> dict[str, Any]:
    return {
        str(dataset_idx): dataset.state_dict(
            num_samples_yielded=num_samples_yielded[dataset_idx], num_workers=num_workers, batch_size=batch_size
        )
        for dataset_idx, dataset in enumerate(datasets)
    }
