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

import copy
import math
import random
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from litdata.debugger import CAT_EPOCH, emit_trace
from litdata.streaming.dataset import StreamingDataset
from litdata.streaming.elastic import (
    ElasticLaneScheduler,
    LaneAssignmentPolicy,
    LogicalLanePlan,
)
from litdata.streaming.sampler import ChunkedIndex
from litdata.utilities.base import (
    __NUM_SAMPLES_YIELDED_KEY__,
    __SAMPLES_KEY__,
    _BaseStreamingDatasetWrapper,
)
from litdata.utilities.env import _WorkerEnv

DEFAULT_FALLBACK_TOKENS_PER_BYTE: float = 0.25
_COMBINED_ELASTIC_FORMAT = "litdata.combined_elastic.v1"
_MIXER_STATE_KEY = "__mixer__"
_REPEAT_EPOCH_STRIDE = 10_000

WeightMode = Literal["samples", "tokens"]
ExhaustionPolicy = Literal["stop", "repeat", "reshuffle_on_repeat", "redistribute"]
ScheduleUnit = Literal["steps", "samples", "tokens"]
ScheduleInterpolation = Literal["step", "linear"]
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

        cum: list[float] = []
        total = 0.0
        for w in weights:
            total += float(w)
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
    """Read average bytes per sample from a ``StreamingDataset``'s ``ChunksConfig`` metadata (zero data I/O)."""
    if not isinstance(dataset, StreamingDataset):
        return None
    config = None
    if dataset.cache is not None and getattr(dataset.cache, "_reader", None) is not None:
        config = getattr(dataset.cache._reader, "config", None)
    if config is None:
        try:
            cache = dataset._create_cache(worker_env=_WorkerEnv.detect())
            if getattr(cache, "_reader", None) is not None:
                config = getattr(cache._reader, "config", None)
        except Exception:
            config = None
    if config is None:
        return None
    try:
        chunks = getattr(config, "_chunks", None)
        intervals = config.intervals
        total_items = int(intervals[-1][-1]) if intervals else 0
        total_bytes = sum(int(c.get("chunk_bytes", 0)) for c in (chunks or []))
        if total_items > 0 and total_bytes > 0:
            return total_bytes / total_items
    except Exception:
        return None
    return None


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
        rng = np.random.RandomState(int(seed))
        indices = sorted(rng.choice(ds_len, size=k, replace=False).tolist())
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
    measured = 0
    for sample in samples:
        toks, nbytes = _count_tokens_with_tokenizer(sample, tokenizer, text_field)
        if nbytes > 0:
            total_bytes += nbytes
        if toks > 0:
            total_tokens += toks
            measured += 1

    if measured > 0 and total_bytes > 0:
        tpb = total_tokens / total_bytes
        sample_avg_bytes = total_bytes / measured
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
    raw = [
        (float(w) / max(1e-9, float(mu))) if float(w) > 0.0 else 0.0
        for w, mu in zip(token_weights, tokens_per_sample)
    ]
    return _normalize_weights(raw)


# ---------------------------------------------------------------------------
# Scheduled mixtures (piecewise constant & linear interpolation)
# ---------------------------------------------------------------------------


class WeightSchedule:
    """Step-, sample-, or token-based mixture weight schedule (piecewise constant or linear).

    Example:
        >>> sched = WeightSchedule(
        ...     [(0, [0.8, 0.2]), (1000, [0.5, 0.5]), (2000, [0.2, 0.8])],
        ...     unit="steps",
        ...     interpolation="linear",
        ... )
        >>> sched.weights_at(500)
        [0.65, 0.35]
    """

    def __init__(
        self,
        waypoints: Sequence[tuple[int | float, Sequence[float]]],
        *,
        unit: ScheduleUnit = "steps",
        interpolation: ScheduleInterpolation = "step",
    ) -> None:
        if not waypoints:
            raise ValueError("WeightSchedule requires at least one waypoint")
        if unit not in ("steps", "samples", "tokens"):
            raise ValueError(f"unit must be 'steps', 'samples', or 'tokens', got {unit!r}")
        if interpolation not in ("step", "linear"):
            raise ValueError(f"interpolation must be 'step' or 'linear', got {interpolation!r}")

        parsed: list[tuple[float, list[float]]] = []
        n_components: int | None = None
        for pos, weights in waypoints:
            p = float(pos)
            if not math.isfinite(p) or p < 0.0:
                raise ValueError(f"Schedule position must be finite and >= 0, got {pos!r}")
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
        self._positions: tuple[float, ...] = tuple(p for p, _ in parsed)
        self._weights: tuple[tuple[float, ...], ...] = tuple(tuple(w) for _, w in parsed)

    @classmethod
    def piecewise_constant(
        cls,
        waypoints: Sequence[tuple[int | float, Sequence[float]]],
        *,
        unit: ScheduleUnit = "steps",
    ) -> WeightSchedule:
        return cls(waypoints, unit=unit, interpolation="step")

    @classmethod
    def linear(
        cls,
        waypoints: Sequence[tuple[int | float, Sequence[float]]],
        *,
        unit: ScheduleUnit = "steps",
    ) -> WeightSchedule:
        return cls(waypoints, unit=unit, interpolation="linear")

    @classmethod
    def cooldown(
        cls,
        base_weights: Sequence[float],
        cooldown_weights: Sequence[float],
        *,
        start_at: int | float,
        end_at: int | float | None = None,
        unit: ScheduleUnit = "steps",
        interpolation: ScheduleInterpolation = "linear",
    ) -> WeightSchedule:
        """Build a pretraining annealing / cooldown schedule (e.g. upsampling math/code at the end)."""
        if end_at is None or interpolation == "step":
            return cls([(0, base_weights), (start_at, cooldown_weights)], unit=unit, interpolation="step")
        if end_at <= start_at:
            raise ValueError(f"end_at ({end_at}) must be greater than start_at ({start_at})")
        waypoints: list[tuple[int | float, Sequence[float]]] = []
        if start_at > 0:
            waypoints.append((0, base_weights))
        waypoints.append((start_at, base_weights))
        waypoints.append((end_at, cooldown_weights))
        return cls(waypoints, unit=unit, interpolation="linear")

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
        alpha = (pos - p0) / (p1 - p0)
        w0, w1 = self._weights[idx], self._weights[idx + 1]
        blended = [a + alpha * (b - a) for a, b in zip(w0, w1)]
        return _normalize_weights(blended)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "interpolation": self.interpolation,
            "waypoints": [[p, list(w)] for p, w in zip(self._positions, self._weights)],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightSchedule:
        return cls(
            [(float(p), [float(x) for x in w]) for p, w in data["waypoints"]],
            unit=data.get("unit", "steps"),
            interpolation=data.get("interpolation", "step"),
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
) -> tuple[LogicalLanePlan, Callable[[int, int], Any]]:
    """Build a :class:`LogicalLanePlan` + O(1) item reader for a StreamingDataset or indexable sequence."""
    if isinstance(dataset, StreamingDataset):
        if dataset.cache is None:
            dataset.worker_env = _WorkerEnv.detect()
            dataset.cache = dataset._create_cache(worker_env=dataset.worker_env)
            dataset.shuffler = dataset._create_shuffler(dataset.cache)
        intervals = dataset.cache.get_chunk_intervals()
        plan = LogicalLanePlan(
            intervals,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
        )

        def _read_streaming(chunk_index: int, item_index: int) -> Any:
            return dataset[ChunkedIndex(index=item_index, chunk_index=chunk_index)]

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

        def _read_seq(_chunk_index: int, item_index: int) -> Any:
            return dataset[item_index]

        return plan, _read_seq

    raise TypeError(
        f"Elastic lane mode requires StreamingDataset or indexable Sequence, got {type(dataset).__name__}"
    )


class _LaneBackedDatasetIter(Iterator[Any]):
    """Iterator over a single dataset's owned logical lanes, with O(L) checkpoint state."""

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
        plan, reader = _build_dataset_lane_plan(
            dataset,
            num_lanes=num_lanes,
            seed=seed,
            epoch=epoch,
            shuffle=shuffle,
        )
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
        self._iter = iter(self.scheduler)

    def __next__(self) -> Any:
        _, chunk_index, item_index = next(self._iter)
        return self._reader(chunk_index, item_index)

    def state_dict(self) -> dict[str, Any]:
        return self.scheduler.state_dict()


# ---------------------------------------------------------------------------
# CombinedStreamingDataset
# ---------------------------------------------------------------------------


class CombinedStreamingDataset(_BaseStreamingDatasetWrapper):
    """Enables to stream data from multiple StreamingDataset with the sampling ratio of
    your choice.

    Supports static sample weights, token-aware mixture weighting (``weight_mode="tokens"``),
    scheduled mixtures (:class:`WeightSchedule`), thread-safe live dynamic weight updates
    (:meth:`set_weights`), per-dataset exhaustion policies
    (``"stop" | "repeat" | "reshuffle_on_repeat" | "redistribute"``), O(1) RNG checkpoint
    restoration, and elastic multi-rank/multi-worker checkpoint merging & resume.
    """

    def __init__(
        self,
        datasets: list[StreamingDataset],
        seed: int = 42,
        weights: Sequence[float] | None = None,
        iterate_over_all: bool = True,
        batching_method: BatchingMethodType = "stratified",
        force_override_state_dict: bool = False,
        *,
        weight_mode: WeightMode = "samples",
        tokens_per_byte: Sequence[float] | float | None = None,
        tokens_per_sample: Sequence[float] | None = None,
        tokenizer: Any | None = None,
        calibration_samples: int = 256,
        weight_schedule: WeightSchedule | None = None,
        exhaustion_policy: ExhaustionPolicy | Sequence[ExhaustionPolicy] | None = None,
        max_repeats: int | Sequence[int | None] | None = None,
        rng_mode: RngMode = "mt19937",
        num_lanes: int | None = None,
        world_size: int = 1,
        global_rank: int = 0,
        lane_policy: LaneAssignmentPolicy = "contiguous",
    ) -> None:
        self._check_datasets(datasets)

        if weight_mode not in ("samples", "tokens"):
            raise ValueError(f"weight_mode must be 'samples' or 'tokens', got {weight_mode!r}")
        if rng_mode not in ("mt19937", "counter"):
            raise ValueError(f"rng_mode must be 'mt19937' or 'counter', got {rng_mode!r}")

        self._seed = seed
        self._datasets = datasets
        self._iterate_over_all = iterate_over_all
        self._force_override_state_dict = force_override_state_dict
        self._weight_mode: WeightMode = weight_mode
        self._weight_schedule: WeightSchedule | None = weight_schedule
        self._rng_mode: RngMode = rng_mode
        self._num_lanes: int | None = int(num_lanes) if num_lanes is not None else None
        self._world_size = max(1, int(world_size))
        self._global_rank = int(global_rank)
        self._lane_policy: LaneAssignmentPolicy = lane_policy

        # Exhaustion policies (backwards-compatible when exhaustion_policy is omitted)
        self._explicit_exhaustion_policy = exhaustion_policy is not None
        if exhaustion_policy is None:
            default_policy: ExhaustionPolicy = "redistribute" if iterate_over_all else "stop"
            self._exhaustion_policies: list[ExhaustionPolicy] = [default_policy for _ in datasets]
        elif isinstance(exhaustion_policy, str):
            self._validate_exhaustion_policy(exhaustion_policy)
            self._exhaustion_policies = [exhaustion_policy for _ in datasets]
        else:
            if len(exhaustion_policy) != len(datasets):
                raise ValueError(
                    f"Length of exhaustion_policy ({len(exhaustion_policy)}) must match "
                    f"number of datasets ({len(datasets)})."
                )
            for p in exhaustion_policy:
                self._validate_exhaustion_policy(p)
            self._exhaustion_policies = list(exhaustion_policy)

        # Max repeats per dataset
        self._explicit_max_repeats = max_repeats is not None
        if max_repeats is None:
            self._max_repeats: list[int | None] = [None for _ in datasets]
        elif isinstance(max_repeats, int):
            if max_repeats < 0:
                raise ValueError(f"max_repeats must be >= 0, got {max_repeats}")
            self._max_repeats = [max_repeats for _ in datasets]
        else:
            if len(max_repeats) != len(datasets):
                raise ValueError(
                    f"Length of max_repeats ({len(max_repeats)}) must match number of datasets ({len(datasets)})."
                )
            self._max_repeats = [None if r is None else int(r) for r in max_repeats]

        # Preserve legacy validation when caller uses legacy iterate_over_all=True with weights
        if (
            iterate_over_all
            and weights
            and not self._explicit_exhaustion_policy
            and weight_schedule is None
        ):
            raise ValueError(
                "When `iterate_over_all` is set to True, the weights argument shouldn't be provided.",
                " Instead, it will be computed from the inverse of the dataset length.",
            )

        if weight_schedule is not None and weight_schedule.num_components != len(datasets):
            raise ValueError(
                f"weight_schedule has {weight_schedule.num_components} components, expected {len(datasets)}."
            )

        # Resolve target weights (in sample or token space depending on weight_mode)
        if weight_schedule is not None:
            target_weights = weight_schedule.weights_at(0.0)
        elif weights is None:
            dataset_lens = [len(d) for d in datasets]
            total_len = sum(dataset_lens)
            assert total_len > 0
            target_weights = [length / total_len for length in dataset_lens]
        else:
            weights_sum = sum(weights)
            target_weights = [w / weights_sum for w in weights]

        # Token calibration when weight_mode == "tokens" or token schedule is used
        self._token_calibrations: list[TokenCalibration] | None = None
        self._tokens_per_sample: list[float] = [1.0 for _ in datasets]
        needs_token_calibration = weight_mode == "tokens" or (
            weight_schedule is not None and weight_schedule.unit == "tokens"
        )
        if needs_token_calibration:
            if len(target_weights) != len(datasets):
                raise ValueError(
                    f"Length of weights ({len(target_weights)}) must match number of datasets ({len(datasets)})."
                )
            self._tokens_per_sample, self._token_calibrations = self._resolve_token_costs(
                datasets,
                tokens_per_byte=tokens_per_byte,
                tokens_per_sample=tokens_per_sample,
                tokenizer=tokenizer,
                calibration_samples=calibration_samples,
                seed=seed,
            )

        self._target_weights: list[float] = list(target_weights)
        if weight_mode == "tokens":
            self._weights: list[float] = _token_to_sample_weights(target_weights, self._tokens_per_sample)
        else:
            self._weights = list(target_weights)

        # Thread-safe live weight override state (for RL adaptive curricula)
        # Shared mutable container so thread-worker clones observe parent.set_weights() live.
        self._weights_lock = threading.RLock()
        self._live_state: dict[str, Any] = {
            "live_target_weights": None,
            "target_weights": list(target_weights),
            "weights": list(self._weights),
            "version": 0,
        }

        self._iterator: _CombinedDatasetIterator | None = None
        self._use_streaming_dataloader = False
        self._num_samples_yielded: dict[int, list[int]] | None = None
        self._pending_mixer_state: dict[str, Any] | None = None
        self._pending_elastic_state: dict[str, Any] | None = None
        self._current_epoch = 0
        self.num_workers = 1
        self.batch_size: int | Sequence[int] = 1
        self._batching_method: BatchingMethodType = batching_method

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
            return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._weights_lock = threading.RLock()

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
                raise ValueError(
                    f"Length of tokens_per_sample ({len(tokens_per_sample)}) must match datasets ({n})."
                )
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
                raise ValueError(
                    f"Length of tokens_per_byte ({len(tokens_per_byte)}) must match datasets ({n})."
                )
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

    def set_weights(self, new_weights: Sequence[float]) -> None:
        """Thread-safely update mixture weights mid-epoch (e.g., for RL adaptive curricula).

        When ``weight_mode="tokens"``, ``new_weights`` specifies target token shares and is
        automatically converted into sample-sampling probabilities using ``tokens_per_sample``.
        """
        if len(new_weights) != len(self._datasets):
            raise ValueError(
                f"Expected {len(self._datasets)} weights, got {len(new_weights)}."
            )
        normed = _normalize_weights(new_weights)
        sample_weights = (
            _token_to_sample_weights(normed, self._tokens_per_sample)
            if self._weight_mode == "tokens"
            else list(normed)
        )
        with self._weights_lock:
            self._live_state["live_target_weights"] = normed
            self._live_state["target_weights"] = list(normed)
            self._live_state["weights"] = sample_weights
            self._live_state["version"] += 1
            self._target_weights = list(normed)
            self._weights = sample_weights

    def clear_live_weights(self) -> None:
        """Clear a live ``set_weights`` override and return to the static or scheduled weights."""
        with self._weights_lock:
            self._live_target_weights = None
            self._weights_version += 1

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
        self.num_workers = num_workers
        self.batch_size = batch_size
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
        self._current_epoch = current_epoch
        for dataset in self._datasets:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(current_epoch)

    def reset_state_dict(self) -> None:
        super().reset_state_dict()
        self._pending_mixer_state = None
        self._pending_elastic_state = None

    def __iter__(self) -> Iterator[Any]:
        assert self._weights

        from litdata.streaming.dataset import get_thread_worker_env

        forced_worker_env = getattr(self, "_forced_worker_env", None) or get_thread_worker_env()
        worker_env = forced_worker_env if forced_worker_env is not None else _WorkerEnv.detect()

        num_samples_yielded = None
        if self._num_samples_yielded is not None and worker_env.rank in self._num_samples_yielded:
            num_samples_yielded = self._num_samples_yielded.get(worker_env.rank, 0)

        self._iterator = _CombinedDatasetIterator(
            self._datasets,
            self._seed,
            self._weights,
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
        want_mixer = self._uses_extended_mixer if include_mixer_state is None else bool(include_mixer_state)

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
                    "exhaustion_policies": list(self._exhaustion_policies),
                }
            return base
        return self._iterator.state_dict(num_workers, batch_size, include_mixer_state=want_mixer)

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
            }
            child_states = {}

        return {
            "format": _COMBINED_ELASTIC_FORMAT,
            "seed": self._seed,
            "current_epoch": self._current_epoch,
            "num_datasets": len(self._datasets),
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
            "datasets": child_states,
        }

    @staticmethod
    def merge_elastic_state_dicts(states: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Merge elastic checkpoints across arbitrary ``(world_size, num_workers)`` into one canonical checkpoint."""
        non_empty = [s for s in states if s]
        if not non_empty:
            return {}

        first = non_empty[0]
        if first.get("format") != _COMBINED_ELASTIC_FORMAT:
            raise ValueError(f"Unsupported combined elastic checkpoint format: {first.get('format')!r}")

        num_datasets = int(first["num_datasets"])
        num_lanes = first.get("num_lanes")

        # Merge per-dataset lane states or sample counts
        merged_datasets: dict[str, Any] = {}
        for idx in range(num_datasets):
            key = str(idx)
            per_ds = [s["datasets"][key] for s in non_empty if key in s.get("datasets", {})]
            if not per_ds:
                continue
            if per_ds[0].get("format") == "litdata.elastic_lanes.v1":
                merged_datasets[key] = ElasticLaneScheduler.merge_state_dicts(per_ds)
            else:
                total_yielded = sum(int(d.get("num_samples_yielded", 0)) for d in per_ds)
                merged_child = dict(per_ds[0])
                merged_child["num_samples_yielded"] = total_yielded
                merged_child["sample_in_epoch"] = total_yielded
                merged_child["resume_mode"] = "elastic"
                merged_datasets[key] = merged_child

        # Merge mixer state across ranks/workers
        total_yielded_per_ds = [0 for _ in range(num_datasets)]
        max_repeat_counts = [0 for _ in range(num_datasets)]
        all_exhausted = [True for _ in range(num_datasets)]
        total_step = 0
        total_tokens = 0.0
        best_rng_state = None
        best_step = -1
        latest_live_weights = None

        for s in non_empty:
            m = s.get("mixer", {})
            step = int(m.get("step", 0))
            total_step += step
            total_tokens += float(m.get("tokens_yielded", 0.0))
            if step >= best_step and m.get("rng_state") is not None:
                best_step = step
                best_rng_state = deepcopy(m["rng_state"])
            if m.get("live_weights") is not None:
                latest_live_weights = list(m["live_weights"])
            for i, cnt in enumerate(m.get("num_samples_yielded", [])):
                if i < num_datasets:
                    total_yielded_per_ds[i] += int(cnt)
            for i, rc in enumerate(m.get("repeat_counts", [])):
                if i < num_datasets:
                    max_repeat_counts[i] = max(max_repeat_counts[i], int(rc))
            ex_list = m.get("exhausted_datasets")
            for i in range(num_datasets):
                ex_val = bool(ex_list[i]) if ex_list and i < len(ex_list) else False
                all_exhausted[i] = all_exhausted[i] and ex_val

        merged_mixer = {
            "seed": int(first["seed"]),
            "rng_mode": first.get("mixer", {}).get("rng_mode", "mt19937"),
            "rng_state": best_rng_state,
            "step": total_step,
            "tokens_yielded": total_tokens,
            "num_samples_yielded": total_yielded_per_ds,
            "repeat_counts": max_repeat_counts,
            "exhausted_datasets": all_exhausted,
            "live_weights": latest_live_weights,
        }

        return {
            "format": _COMBINED_ELASTIC_FORMAT,
            "seed": int(first["seed"]),
            "current_epoch": int(first.get("current_epoch", 0)),
            "num_datasets": num_datasets,
            "num_lanes": num_lanes,
            "weight_mode": first.get("weight_mode", "samples"),
            "tokens_per_sample": list(first.get("tokens_per_sample", [1.0] * num_datasets)),
            "exhaustion_policies": list(first.get("exhaustion_policies", ["stop"] * num_datasets)),
            "weight_schedule": first.get("weight_schedule"),
            "mixer": merged_mixer,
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
            raise ValueError(
                f"Elastic checkpoint has {ckpt_num_datasets} datasets, expected {len(self._datasets)}."
            )
        ckpt_lanes = state.get("num_lanes")
        if ckpt_lanes is not None and self._num_lanes is not None and int(ckpt_lanes) != self._num_lanes:
            raise ValueError(
                f"Elastic checkpoint has num_lanes={ckpt_lanes}, expected num_lanes={self._num_lanes}."
            )

        self._current_epoch = int(state.get("current_epoch", self._current_epoch))
        self.set_epoch(self._current_epoch)
        self._pending_elastic_state = deepcopy(dict(state))
        mixer = state.get("mixer")
        if isinstance(mixer, Mapping):
            self._pending_mixer_state = deepcopy(dict(mixer))
            if mixer.get("live_weights") is not None:
                self.set_weights(mixer["live_weights"])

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

        child_keys = [k for k in ds_section if k != _MIXER_STATE_KEY]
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
        self._max_repeats: list[int | None] = (
            list(max_repeats) if max_repeats is not None else [None for _ in datasets]
        )
        self._repeat_counts: list[int] = [0 for _ in datasets]
        self._exhausted: list[bool] = [False for _ in datasets]

        # Open underlying iterators (either lane-backed or standard iter(dataset))
        self._lane_iters: list[_LaneBackedDatasetIter | None] = [None for _ in datasets]
        self._dataset_iters: list[Iterator[Any]] = []
        saved_ds_states = elastic_state.get("datasets", {}) if isinstance(elastic_state, Mapping) else {}
        for idx, dataset in enumerate(datasets):
            if num_lanes is not None:
                ds_saved = saved_ds_states.get(str(idx))
                shuffle_flag = bool(getattr(dataset, "shuffle", True))
                lane_iter = _LaneBackedDatasetIter(
                    dataset,
                    num_lanes=num_lanes,
                    seed=seed + idx * 1009,
                    epoch=self._base_epoch,
                    shuffle=shuffle_flag,
                    world_size=world_size,
                    global_rank=global_rank,
                    num_workers=num_workers,
                    worker_rank=worker_rank,
                    lane_policy=lane_policy,
                    saved_lane_state=ds_saved,
                )
                self._lane_iters[idx] = lane_iter
                self._dataset_iters.append(lane_iter)
            else:
                self._dataset_iters.append(iter(dataset))

        self._dataset_indexes: list[int | None] = list(range(len(datasets)))
        self._num_samples_yielded: list[int] = (
            deepcopy(num_samples_yielded) if num_samples_yielded is not None else [0 for _ in range(len(datasets))]
        )
        self._original_weights: list[float | None] = list(deepcopy(weights))
        self._weights: list[float | None] = list(deepcopy(weights))
        self._step: int = int(sum(self._num_samples_yielded))
        self._tokens_yielded: float = 0.0
        self._last_weights_version: int = parent._weights_version if parent is not None else 0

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
        if mixer_state is not None:
            if mixer_state.get("step") is not None:
                self._step = int(mixer_state["step"])
            if mixer_state.get("tokens_yielded") is not None:
                self._tokens_yielded = float(mixer_state["tokens_yielded"])
            if mixer_state.get("num_samples_yielded") is not None and num_samples_yielded is None:
                self._num_samples_yielded = [int(x) for x in mixer_state["num_samples_yielded"]]
            if mixer_state.get("repeat_counts") is not None:
                self._repeat_counts = [int(x) for x in mixer_state["repeat_counts"]]
            if mixer_state.get("exhausted_datasets") is not None:
                for i, is_ex in enumerate(mixer_state["exhausted_datasets"]):
                    if i < len(self._exhausted) and is_ex:
                        lane_it = self._lane_iters[i]
                        if lane_it is None or lane_it.scheduler.exhausted:
                            self._mark_dataset_exhausted(i)
            for i, lane_it in enumerate(self._lane_iters):
                if lane_it is not None and lane_it.scheduler.exhausted:
                    self._mark_dataset_exhausted(i)
            rng_state = mixer_state.get("rng_state")
            if isinstance(rng_state, Mapping):
                _deserialize_rng_state(self._rng, rng_state)
                restored_rng = True

        if not restored_rng and num_samples_yielded is not None:
            _advance_rng_legacy(self._rng, sum(num_samples_yielded))
        elif not restored_rng and isinstance(self._rng, CounterPRNG) and self._step > 0:
            self._rng.jump(self._step)

        self._use_streaming_dataloader = use_streaming_dataloader
        self._samples_yielded_in_batch = 0
        self._cur_dataset_index = -1

        emit_trace("combined", "B", CAT_EPOCH)

    def _sync_dynamic_weights(self) -> None:
        """Refresh active weights from live ``set_weights`` updates or ``WeightSchedule``."""
        parent = self._parent
        if parent is None:
            return
        need_update = (
            parent._weights_version != self._last_weights_version
            or (parent._weight_schedule is not None and parent._live_target_weights is None)
        )
        if not need_update:
            return

        self._last_weights_version = parent._weights_version
        resolved = parent._resolve_weights_for_position(self._step, self._tokens_yielded)
        active_sum = sum(
            resolved[i] for i in range(len(self._datasets)) if self._dataset_indexes[i] is not None
        )
        if active_sum <= 0.0:
            return
        self._weights = [
            None if self._dataset_indexes[i] is None else resolved[i] / active_sum
            for i in range(len(self._datasets))
        ]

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

        if reshuffle and hasattr(ds, "set_epoch"):
            ds.set_epoch(repeat_epoch)
        self._dataset_iters[dataset_index] = iter(ds)

    def _uses_legacy_fast_path(self) -> bool:
        return (
            self._parent is None
            or (
                not self._parent._explicit_exhaustion_policy
                and self._parent._weight_schedule is None
                and self._parent._live_target_weights is None
                and self._parent._weight_mode == "samples"
            )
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
                emit_trace("combined", "E", CAT_EPOCH)
                raise StopIteration
            return self._get_sample(self._get_dataset_index())

        # General upgraded loop supporting per-dataset exhaustion policies, schedules, and live weights.
        while True:
            self._sync_dynamic_weights()
            indexes_left = [index for index in self._dataset_indexes if index is not None]
            if not indexes_left:
                emit_trace("combined", "E", CAT_EPOCH)
                raise StopIteration

            active_positive = [
                i for i in indexes_left if i < len(self._weights) and (self._weights[i] or 0.0) > 0.0
            ]
            if not active_positive:
                emit_trace("combined", "E", CAT_EPOCH)
                raise StopIteration

            dataset_index = active_positive[0] if len(active_positive) == 1 else self._get_dataset_index()

            try:
                return self._get_sample(dataset_index)
            except StopIteration:
                policy = self._exhaustion_policies[dataset_index]
                if policy == "stop":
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
                if len(indexes_left) == 1:
                    emit_trace("combined", "E", CAT_EPOCH)
                    raise
                self._mark_dataset_exhausted(dataset_index)

    def _get_dataset_index(self) -> int:
        if self._batching_method == BatchingMethod.STRATIFIED:
            dataset_idx = self._set_new_dataset_index()
        elif self._batching_method == BatchingMethod.PER_STREAM:
            if self._cur_dataset_index == -1 or self._dataset_indexes[self._cur_dataset_index] is None:
                self._cur_dataset_index = self._set_new_dataset_index()
                self._samples_yielded_in_batch = 0

            dataset_idx = self._cur_dataset_index
            limit = self._batch_size[dataset_idx] if isinstance(self._batch_size, Sequence) else self._batch_size

            if self._samples_yielded_in_batch >= limit:
                candidate_idx = self._cur_dataset_index
                active = [i for i in self._dataset_indexes if i is not None and (self._weights[i] or 0.0) > 0.0]
                if len(active) > 1:
                    while candidate_idx == self._cur_dataset_index:
                        candidate_idx = self._set_new_dataset_index()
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
        sample = next(self._dataset_iters[dataset_index])
        self._num_samples_yielded[dataset_index] += 1
        self._step += 1
        if self._parent is not None and dataset_index < len(self._parent._tokens_per_sample):
            self._tokens_yielded += self._parent._tokens_per_sample[dataset_index]

        if self._use_streaming_dataloader:
            return {
                __SAMPLES_KEY__: sample,
                __NUM_SAMPLES_YIELDED_KEY__: self._num_samples_yielded,
            }
        return sample

    def mixer_state_dict(self) -> dict[str, Any]:
        return {
            "seed": self._seed,
            "rng_mode": self._rng_mode,
            "rng_state": _serialize_rng_state(self._rng),
            "step": int(self._step),
            "tokens_yielded": float(self._tokens_yielded),
            "num_samples_yielded": [int(x) for x in self._num_samples_yielded],
            "repeat_counts": [int(x) for x in self._repeat_counts],
            "exhausted_datasets": [bool(x) for x in self._exhausted],
            "live_weights": (
                list(self._parent._live_target_weights)
                if self._parent is not None and self._parent._live_target_weights is not None
                else None
            ),
        }

    def elastic_child_states(self, num_workers: int, batch_size: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for idx, dataset in enumerate(self._datasets):
            lane_iter = self._lane_iters[idx]
            if lane_iter is not None:
                out[str(idx)] = lane_iter.state_dict()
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
