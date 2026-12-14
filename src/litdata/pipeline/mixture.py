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

"""Token-aware, scheduled, and live-dynamic lane mixture primitives for ``litdata.pipeline``."""

from __future__ import annotations

import concurrent.futures
import math
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Generic, Literal, TypeVar

from litdata.pipeline.lanes import DatasetLaneSource
from litdata.pipeline.types import FlushSentinel, LaneEndSentinel, PipelineRecord
from litdata.streaming.combined import (
    DEFAULT_FALLBACK_TOKENS_PER_BYTE,
    ExhaustionPolicy,
    TokenCalibration,
    WeightMode,
    WeightSchedule,
    _avg_bytes_from_chunks_config,
    _is_milestone_mapping,
    _normalize_weights,
    _token_to_sample_weights,
    estimate_tokens_per_byte,
)
from litdata.streaming.elastic import ChunkAssignmentPolicy

__all__ = [
    "DEFAULT_FALLBACK_TOKENS_PER_BYTE",
    "DynamicMixtureController",
    "ExhaustionPolicy",
    "MixtureLaneSource",
    "SmoothWeightedRoundRobin",
    "TokenCalibration",
    "WeightMode",
    "WeightSchedule",
    "estimate_tokens_per_byte",
]

K = TypeVar("K")


class SmoothWeightedRoundRobin(Generic[K]):
    """Deterministic incremental-credit Smooth Weighted Round Robin (SWRR) selector.

    Supports both sample weighting (``weight=1.0``) and variable token weighting,
    multi-component packed records via :meth:`record_multi`, continuous linear/cosine
    target schedules without starvation or historical debt, and O(M) checkpoints.
    """

    def __init__(self, target: Mapping[K, float], order: Sequence[K] | None = None) -> None:
        keys = list(order) if order is not None else list(target.keys())
        pos: dict[K, float] = {}
        for k in keys:
            if k in target:
                v = float(target[k])
                if not math.isfinite(v) or v < 0.0:
                    raise ValueError(f"SWRR target weights must be finite and >= 0, got {target[k]!r} for {k!r}")
                if v > 0.0:
                    pos[k] = v
        total = sum(pos.values())
        if total <= 0.0:
            self._target: dict[K, float] = {}
            self._order: list[K] = []
            self._index: dict[K, int] = {}
        else:
            self._target = {k: v / total for k, v in pos.items()}
            self._order = [k for k in keys if k in self._target]
            self._index = {k: i for i, k in enumerate(self._order)}
        self._credits: dict[K, float] = defaultdict(float)
        self._emitted: dict[K, float] = defaultdict(float)
        self._total: float = 0.0

    @property
    def target_ratios(self) -> dict[K, float]:
        return dict(self._target)

    @property
    def total_emitted(self) -> float:
        return self._total

    def get_deficits(self) -> dict[K, float]:
        # Incremental credit + one-step target lookahead stays bounded in [-1, 1] under constant,
        # piecewise-step, AND every-step linear/cosine schedules (no historical debt, no starvation).
        return {k: self._credits.get(k, 0.0) + self._target[k] for k in self._target}

    def peek(self) -> K | None:
        active = [k for k in self._order if k in self._target]
        if not active:
            return None
        deficits = self.get_deficits()
        return max(active, key=lambda k: (deficits[k], -self._index[k]))

    def select(self, available: set[K]) -> K | None:
        active = [k for k in self._order if k in available and k in self._target]
        if not active:
            return None
        if len(active) == 1:
            return active[0]
        deficits = self.get_deficits()
        return max(active, key=lambda k: (deficits[k], -self._index[k]))

    def record(self, component: K, weight: float = 1.0) -> None:
        w = float(weight)
        self._emitted[component] += w
        self._total += w
        if component in self._target:
            for k, t_w in self._target.items():
                self._credits[k] += t_w * w
            self._credits[component] -= w

    def record_multi(self, contributions: Mapping[K, float]) -> None:
        on_target_w = 0.0
        for component, weight in contributions.items():
            w = float(weight)
            self._emitted[component] += w
            self._total += w
            if component in self._target:
                on_target_w += w
                self._credits[component] -= w
        if on_target_w > 0.0:
            for k, t_w in self._target.items():
                self._credits[k] += t_w * on_target_w

    def update_target(self, new_target: Mapping[K, float], *, forget_history: bool = False) -> None:
        pos: dict[K, float] = {}
        for k, raw_v in new_target.items():
            v = float(raw_v)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"SWRR target weights must be finite and >= 0, got {raw_v!r} for {k!r}")
            if v > 0.0:
                pos[k] = v
        total = sum(pos.values())
        if total <= 0.0:
            self._target = {}
            self._credits.clear()
            return
        self._target = {k: v / total for k, v in pos.items()}
        for k in self._target:
            if k not in self._index:
                self._index[k] = len(self._order)
                self._order.append(k)
        # Drop credits for inactive keys so they don't carry stale biases if re-enabled later.
        for k in list(self._credits.keys()):
            if k not in self._target:
                del self._credits[k]
        if forget_history:
            self._credits.clear()
            self._emitted.clear()
            self._total = 0.0

    def actual_ratios(self) -> dict[K, float]:
        if self._total <= 0.0:
            return {}
        return {k: v / self._total for k, v in self._emitted.items() if v > 0.0}

    def state_dict(self) -> dict[str, Any]:
        return {
            "target": list(self._target.items()),
            "order": list(self._order),
            "credits": list(self._credits.items()),
            "emitted": list(self._emitted.items()),
            "total": float(self._total),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._target = {k: float(v) for k, v in state.get("target", [])}
        self._order = list(state.get("order", []))
        self._index = {k: i for i, k in enumerate(self._order)}
        self._emitted = defaultdict(float, ((k, float(v)) for k, v in state.get("emitted", [])))
        self._total = float(state.get("total", 0.0))
        if "credits" in state:
            self._credits = defaultdict(float, ((k, float(v)) for k, v in state.get("credits", [])))
        else:
            on_target_total = sum(self._emitted.get(k, 0.0) for k in self._target)
            self._credits = defaultdict(
                float,
                ((k, self._target[k] * on_target_total - self._emitted.get(k, 0.0)) for k in self._target),
            )


class DynamicMixtureController:
    """Thread-safe controller for live adaptive mixture weights (e.g., RL curricula).

    Can be shared between training/rollout threads and the data pipeline without
    restarting workers. Safe under Python 3.14t free-threading.
    """

    def __init__(
        self,
        initial_weights: Sequence[float] | Mapping[str, float],
        *,
        source_names: Sequence[str] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        if isinstance(initial_weights, Mapping):
            self._names: tuple[str, ...] = tuple(initial_weights.keys())
            weights = [float(initial_weights[n]) for n in self._names]
        else:
            weights = [float(w) for w in initial_weights]
            if source_names is not None:
                if len(source_names) != len(weights):
                    raise ValueError(f"source_names length ({len(source_names)}) must match weights ({len(weights)})")
                self._names = tuple(str(n) for n in source_names)
            else:
                self._names = tuple(f"source_{i}" for i in range(len(weights)))

        self._weights: list[float] = _normalize_weights(weights)
        self._version: int = 0
        self._live_override: bool = False
        self._reward_ema: dict[str, float] = {}

    @property
    def source_names(self) -> tuple[str, ...]:
        return self._names

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            state = self.__dict__.copy()
            state.pop("_lock", None)
            return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def is_live_override(self) -> bool:
        with self._lock:
            return self._live_override

    def mark_live_override(self, active: bool = True) -> None:
        with self._lock:
            self._live_override = bool(active)

    def bind_source_names(self, names: Sequence[str]) -> None:
        with self._lock:
            if len(names) != len(self._weights):
                raise ValueError(
                    f"DynamicMixtureController has {len(self._weights)} weights, "
                    f"but mixture has {len(names)} sources ({list(names)})."
                )
            self._names = tuple(str(n) for n in names)

    def get_weights(self) -> list[float]:
        with self._lock:
            return list(self._weights)

    def _resolve_source_key(self, key: str | int, name_to_idx: Mapping[str, int]) -> int:
        if isinstance(key, int) and not isinstance(key, bool):
            if 0 <= key < len(self._weights):
                return key
            raise IndexError(f"Mixture source index {key} out of range [0, {len(self._weights)})")
        if isinstance(key, str) and key in name_to_idx:
            return name_to_idx[key]
        raise KeyError(f"Unknown mixture source {key!r}; valid names: {self._names}")

    def set_weights(self, new_weights: Sequence[float] | Mapping[str | int, float]) -> list[float]:
        """Atomically update target mixture weights from a sequence or ``{name_or_idx: weight}`` mapping."""
        with self._lock:
            if isinstance(new_weights, Mapping):
                resolved = list(self._weights)
                name_to_idx = {name: i for i, name in enumerate(self._names)}
                for k, v in new_weights.items():
                    idx = self._resolve_source_key(k, name_to_idx)
                    resolved[idx] = float(v)
                normed = _normalize_weights(resolved)
            else:
                if len(new_weights) != len(self._weights):
                    raise ValueError(f"Expected {len(self._weights)} weights, got {len(new_weights)}.")
                normed = _normalize_weights(new_weights)
            self._weights = normed
            self._live_override = True
            self._version += 1
            return list(self._weights)

    def update_from_rewards(
        self,
        source_rewards: Mapping[str | int, float],
        *,
        temperature: float = 1.0,
        min_weight: float = 0.05,
        mode: Literal["inverse_reward", "boltzmann", "learning_progress"] = "inverse_reward",
        ema_alpha: float = 0.3,
    ) -> list[float]:
        """Update RL curriculum weights from per-source rollout reward statistics.

        - ``"inverse_reward"``: upsamples harder/lower-reward sources via ``softmax(-reward / temperature)``.
        - ``"boltzmann"``: upsamples higher-reward sources via ``softmax(+reward / temperature)``.
        - ``"learning_progress"``: upsamples sources with highest absolute reward delta vs EMA.
        """
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        if not math.isfinite(ema_alpha) or not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha!r}")
        if not math.isfinite(min_weight):
            raise ValueError(f"min_weight must be finite, got {min_weight!r}")
        if not (0.0 <= min_weight < 1.0 / max(1, len(self._weights))):
            min_weight = min(max(0.0, min_weight), 0.5 / max(1, len(self._weights)))

        with self._lock:
            name_to_idx = {name: i for i, name in enumerate(self._names)}
            scores = [0.0 for _ in self._weights]
            provided: set[int] = set()
            for key, raw_r in source_rewards.items():
                idx = self._resolve_source_key(key, name_to_idx)
                r = float(raw_r)
                if not math.isfinite(r):
                    raise ValueError(f"Reward for source {key!r} must be finite, got {raw_r!r}")
                name = self._names[idx]
                prev = self._reward_ema.get(name, r)
                self._reward_ema[name] = (1.0 - ema_alpha) * prev + ema_alpha * r
                provided.add(idx)
                if mode == "inverse_reward":
                    scores[idx] = -r / temperature
                elif mode == "boltzmann":
                    scores[idx] = r / temperature
                elif mode == "learning_progress":
                    scores[idx] = abs(r - prev) / temperature
                else:
                    raise ValueError(f"Unknown reward update mode: {mode!r}")

            if not provided:
                return list(self._weights)

            n = len(self._weights)
            max_s = max(scores[i] for i in provided)
            prov_exps = {i: math.exp(scores[i] - max_s) for i in provided}
            prov_sum = sum(prov_exps.values()) or 1.0
            if len(provided) < n:
                # Preserve probability mass of unmentioned sources while redistributing among provided sources.
                provided_mass = sum(self._weights[i] for i in provided)
                if provided_mass <= 0.0:
                    provided_mass = len(provided) / n
                raw_weights = [
                    (provided_mass * prov_exps[i] / prov_sum) if i in provided else self._weights[i] for i in range(n)
                ]
            else:
                raw_weights = [prov_exps[i] / prov_sum for i in range(n)]
            raw_normed = _normalize_weights(raw_weights)
            floor_total = min_weight * n
            adjusted = [min_weight + (1.0 - floor_total) * w for w in raw_normed]
            self._weights = _normalize_weights(adjusted)
            self._live_override = True
            self._version += 1
            return list(self._weights)

    def sync_distributed(
        self,
        source_rewards: Mapping[str | int, float | tuple[float, int | float]] | None = None,
        *,
        source_counts: Mapping[str | int, int | float] | None = None,
        group: Any = None,
        temperature: float = 1.0,
        min_weight: float = 0.05,
        mode: Literal["inverse_reward", "boltzmann", "learning_progress"] = "inverse_reward",
        ema_alpha: float = 0.3,
    ) -> list[float]:
        """Synchronize curriculum weights across ``torch.distributed`` ranks.

        - When ``source_rewards`` is provided, each entry may be either a scalar mean reward
          (weighted by ``source_counts[key]`` if supplied, else ``1.0``) or a ``(mean, count)``
          pair. Per-rank ``(mean, count)`` pairs are all-gathered across ``group`` to compute
          the exact sample-weighted global mean ``sum(mean * count) / sum(count)`` in
          deterministic source order before calling :meth:`update_from_rewards` identically on
          every rank.
        - When ``source_rewards`` is ``None``, broadcasts rank 0's controller state to all ranks.
        - Acts as a local update (or no-op) when ``torch.distributed`` is unavailable,
          uninitialized, or single-rank.
        """
        try:
            import torch.distributed as dist

            dist_ready = dist.is_available() and dist.is_initialized()
        except Exception:
            dist = None  # type: ignore[assignment]
            dist_ready = False

        if source_rewards is None:
            if not dist_ready or dist is None or int(dist.get_world_size(group=group)) <= 1:
                return self.get_weights()
            rank = int(dist.get_rank(group=group))
            src_global = (
                int(dist.get_global_rank(group, 0)) if group is not None and hasattr(dist, "get_global_rank") else 0
            )
            payload: list[dict[str, Any] | None] = [self.state_dict() if rank == 0 else None]
            dist.broadcast_object_list(payload, src=src_global, group=group)
            if payload[0] is not None:
                self.load_state_dict(payload[0])
            return self.get_weights()

        with self._lock:
            name_to_idx = {name: i for i, name in enumerate(self._names)}
            resolved_counts: dict[int, float] = {}
            if source_counts is not None:
                for ckey, raw_c in source_counts.items():
                    c_idx = self._resolve_source_key(ckey, name_to_idx)
                    c_val = float(raw_c)
                    if not math.isfinite(c_val) or c_val < 0.0:
                        raise ValueError(f"Sample count for source {ckey!r} must be finite and >= 0, got {raw_c!r}")
                    resolved_counts[c_idx] = c_val

            local_stats: dict[int, tuple[float, float]] = {}
            for key, raw_r in source_rewards.items():
                idx = self._resolve_source_key(key, name_to_idx)
                if isinstance(raw_r, (tuple, list)):
                    if len(raw_r) != 2:
                        raise ValueError(
                            f"Tuple reward for source {key!r} must be (mean, count), got length {len(raw_r)}"
                        )
                    if idx in resolved_counts:
                        raise ValueError(
                            f"Count for source {key!r} passed both in (mean, count) tuple and in source_counts"
                        )
                    r = float(raw_r[0])
                    c = float(raw_r[1])
                else:
                    r = float(raw_r)
                    c = resolved_counts.get(idx, 1.0)
                if not math.isfinite(r):
                    raise ValueError(f"Reward for source {key!r} must be finite, got {raw_r!r}")
                if not math.isfinite(c) or c < 0.0:
                    raise ValueError(f"Sample count for source {key!r} must be finite and >= 0, got {c!r}")
                if c > 0.0:
                    local_stats[idx] = (r, c)

        if not dist_ready or dist is None or int(dist.get_world_size(group=group)) <= 1:
            if not local_stats:
                return self.get_weights()
            local_means: dict[str | int, float] = {idx: m for idx, (m, _) in local_stats.items()}
            return self.update_from_rewards(
                local_means,
                temperature=temperature,
                min_weight=min_weight,
                mode=mode,
                ema_alpha=ema_alpha,
            )

        world_size = int(dist.get_world_size(group=group))
        gathered: list[dict[int, tuple[float, float]]] = [{} for _ in range(world_size)]
        dist.all_gather_object(gathered, local_stats, group=group)

        weighted_sums: dict[int, float] = {}
        total_counts: dict[int, float] = {}
        for rank_stats in gathered:
            for idx_k, (r_mean, r_count) in rank_stats.items():
                if r_count <= 0.0:
                    continue
                idx = int(idx_k)
                weighted_sums[idx] = weighted_sums.get(idx, 0.0) + float(r_mean) * float(r_count)
                total_counts[idx] = total_counts.get(idx, 0.0) + float(r_count)

        averaged: dict[str | int, float] = {
            idx: weighted_sums[idx] / total_counts[idx] for idx in sorted(total_counts) if total_counts[idx] > 0.0
        }
        if not averaged:
            return self.get_weights()
        return self.update_from_rewards(
            averaged,
            temperature=temperature,
            min_weight=min_weight,
            mode=mode,
            ema_alpha=ema_alpha,
        )

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "names": list(self._names),
                "weights": list(self._weights),
                "version": int(self._version),
                "live_override": bool(self._live_override),
                "reward_ema": dict(self._reward_ema),
            }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        with self._lock:
            if "names" in state:
                self._names = tuple(str(n) for n in state["names"])
            if "weights" in state:
                self._weights = _normalize_weights(state["weights"])
            self._version = int(state.get("version", self._version + 1))
            self._live_override = bool(state.get("live_override", self._live_override))
            self._reward_ema = {str(k): float(v) for k, v in state.get("reward_ema", {}).items()}


class MixtureLaneSource:
    """Lane-independent multi-source mixture with token-aware weights, schedules, live steering, and O(L*M) checkpoints.

    Every logical lane ``l`` maintains its own component cursors, SWRR deficit tracker,
    repeat counts, exhaustion mask, and flush counter — making lane ``l``'s emitted record
    stream 100% invariant to ``world_size`` and ``num_workers``.
    """

    def __init__(
        self,
        sources: Sequence[Any] | Mapping[str, Any],
        *,
        weights: (
            Sequence[float]
            | Mapping[str, float]
            | WeightSchedule
            | Mapping[int | float, Sequence[float] | Mapping[str, float]]
            | DynamicMixtureController
            | None
        ) = None,
        schedule: WeightSchedule | None = None,
        controller: DynamicMixtureController | None = None,
        weight_mode: WeightMode = "samples",
        tokens_per_byte: Sequence[float] | float | None = None,
        tokens_per_sample: Sequence[float] | None = None,
        tokenizer: Any | None = None,
        calibration_samples: int = 256,
        exhaustion_policy: ExhaustionPolicy | Sequence[ExhaustionPolicy] | Mapping[str, ExhaustionPolicy] = "stop",
        max_repeats: int | Sequence[int | None] | Mapping[str, int | None] | None = None,
        num_lanes: int = 64,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = True,
        chunk_assignment: ChunkAssignmentPolicy = "interleaved",
        flush_every_k_chunks: int = 8,
        item_loader: Any | None = None,
        dataset_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(sources, Mapping):
            names = [str(k) for k in sources]
            raw_sources = list(sources.values())
            has_named = True
        else:
            raw_sources = list(sources)
            names = [f"source_{i}" for i in range(len(raw_sources))]
            has_named = False

        if not raw_sources:
            raise ValueError("MixtureLaneSource requires at least one source")

        if weight_mode not in ("samples", "tokens"):
            raise ValueError(f"weight_mode must be 'samples' or 'tokens', got {weight_mode!r}")

        # Allow weights= to directly carry a WeightSchedule, milestone dict, or DynamicMixtureController
        resolved_schedule: WeightSchedule | None = schedule
        resolved_controller: DynamicMixtureController | None = controller
        resolved_weights: Sequence[float] | Mapping[str, float] | None = None
        if isinstance(weights, DynamicMixtureController):
            if resolved_controller is not None:
                raise ValueError("Pass either weights=DynamicMixtureController(...) or controller=..., not both.")
            resolved_controller = weights
        elif isinstance(weights, WeightSchedule):
            if resolved_schedule is not None:
                raise ValueError("Pass either weights=WeightSchedule(...) or schedule=..., not both.")
            resolved_schedule = weights
        elif _is_milestone_mapping(weights):
            if resolved_schedule is not None:
                raise ValueError("Pass either weights={step: ...} or schedule=..., not both.")
            resolved_schedule = WeightSchedule(
                weights,  # type: ignore[arg-type]
                source_names=names if has_named else None,
            )
        else:
            resolved_weights = weights  # type: ignore[assignment]

        if resolved_schedule is not None:
            resolved_schedule = resolved_schedule.bind_source_names(names)

        self.num_lanes = int(num_lanes)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.weight_mode: WeightMode = weight_mode
        self.flush_every_k_chunks = max(0, int(flush_every_k_chunks))
        self.schedule: WeightSchedule | None = resolved_schedule
        self._source_names: tuple[str, ...] = tuple(names)
        self._name_to_id: dict[str, int] = {n: i for i, n in enumerate(names)}

        # Build child lane sources in parallel for large (e.g. 50+) mixtures
        child_dataset_kwargs = dict(dataset_kwargs or {})

        def _make_child(item: tuple[int, str, Any]) -> DatasetLaneSource:
            idx, name, src = item
            return DatasetLaneSource(
                src,
                name=name,
                source_id=idx,
                num_lanes=self.num_lanes,
                seed=self.seed + idx * 1009,
                epoch=self.epoch,
                shuffle=self.shuffle,
                chunk_assignment=chunk_assignment,
                flush_every_k_chunks=0,
                item_loader=item_loader,
                dataset_kwargs=child_dataset_kwargs or None,
            )

        child_args = [(idx, name, src) for idx, (name, src) in enumerate(zip(names, raw_sources))]
        if len(child_args) > 2:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(child_args))) as pool:
                self._children = list(pool.map(_make_child, child_args))
        else:
            self._children = [_make_child(a) for a in child_args]

        n = len(self._children)

        # Resolve exhaustion policy per source
        self._exhaustion_policies = self._parse_per_source_policy(exhaustion_policy, names)
        self._max_repeats = self._parse_per_source_repeats(max_repeats, names)

        # Resolve weights / controller
        self._explicit_controller: bool = resolved_controller is not None
        if resolved_controller is not None:
            resolved_controller.bind_source_names(names)
            resolved_controller.mark_live_override(True)
            self._controller = resolved_controller
            base_weights = resolved_controller.get_weights()
        else:
            if resolved_schedule is not None:
                if resolved_schedule.num_components != n:
                    raise ValueError(f"schedule has {resolved_schedule.num_components} components, expected {n}")
                base_weights = resolved_schedule.weights_at(0.0)
            elif resolved_weights is None:
                lengths = [max(1, c.total_items) for c in self._children]
                base_weights = _normalize_weights(lengths)
            elif isinstance(resolved_weights, Mapping):
                base_weights = _normalize_weights([float(resolved_weights[name]) for name in names])
            else:
                if len(resolved_weights) != n:
                    raise ValueError(f"weights length ({len(resolved_weights)}) must match sources ({n})")
                base_weights = _normalize_weights(resolved_weights)
            self._controller = DynamicMixtureController(base_weights, source_names=names)

        # Resolve token calibration if weight_mode == "tokens" or token schedule
        self._tokens_per_sample: list[float] = [1.0 for _ in range(n)]
        self._token_calibrations: list[TokenCalibration] | None = None
        if weight_mode == "tokens" or (resolved_schedule is not None and resolved_schedule.unit == "tokens"):
            self._tokens_per_sample, self._token_calibrations = self._calibrate_sources(
                [c.dataset for c in self._children],
                tokens_per_byte=tokens_per_byte,
                tokens_per_sample=tokens_per_sample,
                tokenizer=tokenizer,
                calibration_samples=calibration_samples,
                seed=self.seed,
            )

        # Per-lane mixture state (created lazily on demand)
        self._lane_state_map: dict[int, dict[str, Any]] = {}

    @staticmethod
    def _parse_per_source_policy(
        policy: ExhaustionPolicy | Sequence[ExhaustionPolicy] | Mapping[str, ExhaustionPolicy],
        names: Sequence[str],
    ) -> list[ExhaustionPolicy]:
        valid = {"stop", "repeat", "reshuffle_on_repeat", "redistribute"}
        if isinstance(policy, str):
            if policy not in valid:
                raise ValueError(f"Invalid exhaustion_policy: {policy!r}")
            return [policy for _ in names]
        if isinstance(policy, Mapping):
            out: list[ExhaustionPolicy] = []
            for name in names:
                p = policy.get(name, "stop")
                if p not in valid:
                    raise ValueError(f"Invalid exhaustion_policy for {name!r}: {p!r}")
                out.append(p)
            return out
        if len(policy) != len(names):
            raise ValueError(f"exhaustion_policy length ({len(policy)}) must match sources ({len(names)})")
        for p in policy:
            if p not in valid:
                raise ValueError(f"Invalid exhaustion_policy: {p!r}")
        return list(policy)

    @staticmethod
    def _parse_per_source_repeats(
        max_repeats: int | Sequence[int | None] | Mapping[str, int | None] | None,
        names: Sequence[str],
    ) -> list[int | None]:
        def _checked(val: Any) -> int | None:
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"max_repeats must be an int >= 0 or None, got {val!r}")
            if val < 0:
                raise ValueError(f"max_repeats must be >= 0, got {val}")
            return int(val)

        if max_repeats is None:
            return [None for _ in names]
        if isinstance(max_repeats, (int, bool)):
            v = _checked(max_repeats)
            return [v for _ in names]
        if isinstance(max_repeats, Mapping):
            return [_checked(max_repeats.get(n)) for n in names]
        if len(max_repeats) != len(names):
            raise ValueError(f"max_repeats length ({len(max_repeats)}) must match sources ({len(names)})")
        return [_checked(r) for r in max_repeats]

    @staticmethod
    def _calibrate_sources(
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
                raise ValueError(f"tokens_per_sample length ({len(tokens_per_sample)}) must match sources ({n})")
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
                raise ValueError(f"tokens_per_byte length ({len(tokens_per_byte)}) must match sources ({n})")
            tpb_list = [float(x) for x in tokens_per_byte]
            if any(not math.isfinite(x) or x <= 0.0 for x in tpb_list):
                raise ValueError(f"tokens_per_byte entries must be finite and > 0, got {tokens_per_byte!r}")

        calibs = []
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
                cal = TokenCalibration(
                    tokens_per_byte=tpb,
                    avg_bytes_per_sample=avg_bytes,
                    avg_tokens_per_sample=max(1.0, avg_bytes * tpb),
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
            calibs.append(cal)
            costs.append(max(1e-9, cal.avg_tokens_per_sample))
        return costs, calibs

    @property
    def source_names(self) -> tuple[str, ...]:
        return self._source_names

    @property
    def name_to_id(self) -> dict[str, int]:
        return dict(self._name_to_id)

    @property
    def controller(self) -> DynamicMixtureController:
        return self._controller

    @property
    def tokens_per_sample(self) -> list[float]:
        return list(self._tokens_per_sample)

    @property
    def token_calibrations(self) -> list[TokenCalibration] | None:
        return self._token_calibrations

    @property
    def has_explicit_controller(self) -> bool:
        return self._explicit_controller

    def set_controller(self, controller: DynamicMixtureController) -> None:
        controller.bind_source_names(self._source_names)
        self._controller = controller
        self._explicit_controller = True
        controller.mark_live_override(True)

    def set_weights(self, new_weights: Sequence[float] | Mapping[str | int, float]) -> list[float]:
        return self._controller.set_weights(new_weights)

    def get_weights(self) -> list[float]:
        return self._controller.get_weights()

    def set_flush_every_k_chunks(self, k: int) -> None:
        self.flush_every_k_chunks = max(0, int(k))

    def set_epoch(self, epoch: int) -> None:
        for st in self._lane_state_map.values():
            for child in st.get("child_sources", ()):
                child.close()
        self.epoch = int(epoch)
        for child in self._children:
            child.set_epoch(self.epoch)
        self._lane_state_map.clear()

    def clone_fresh(self, *, worker_id: int = 0, num_workers: int = 1) -> MixtureLaneSource:
        clone = MixtureLaneSource.__new__(MixtureLaneSource)
        clone.num_lanes = self.num_lanes
        clone.seed = self.seed
        clone.epoch = self.epoch
        clone.shuffle = self.shuffle
        clone.weight_mode = self.weight_mode
        clone.flush_every_k_chunks = self.flush_every_k_chunks
        clone.schedule = self.schedule
        clone._source_names = self._source_names
        clone._name_to_id = dict(self._name_to_id)
        clone._worker_id = int(worker_id)
        clone._num_workers = max(1, int(num_workers))
        clone._children = [
            c.clone_fresh(worker_id=clone._worker_id, num_workers=clone._num_workers) for c in self._children
        ]
        clone._exhaustion_policies = list(self._exhaustion_policies)
        clone._max_repeats = list(self._max_repeats)
        clone._controller = self._controller  # Share live controller intentionally!
        clone._explicit_controller = self._explicit_controller
        clone._tokens_per_sample = list(self._tokens_per_sample)
        clone._token_calibrations = self._token_calibrations
        clone._lane_state_map = {}
        return clone

    def acquire_lane_shared_locks(self, lane_id: int, all_node_lanes: Sequence[int]) -> None:
        """Eagerly acquire shared locks on every child DatasetLaneSource for ``lane_id``."""
        st = self._ensure_lane(lane_id)
        for child in st["child_sources"]:
            child.acquire_lane_shared_locks(lane_id, all_node_lanes)

    def _effective_sample_weights(self, lane_step: int, lane_tokens: float) -> list[float]:
        if self._controller.is_live_override or self.schedule is None:
            target = self._controller.get_weights()
        else:
            pos = lane_tokens if self.schedule.unit == "tokens" else float(lane_step)
            target = self.schedule.weights_at(pos)
        if self.weight_mode == "tokens":
            return _token_to_sample_weights(target, self._tokens_per_sample)
        return target

    def _ensure_lane(self, lane_id: int) -> dict[str, Any]:
        st = self._lane_state_map.get(lane_id)
        if st is not None:
            return st
        n = len(self._children)
        eff = self._effective_sample_weights(0, 0.0)
        swrr: SmoothWeightedRoundRobin[int] = SmoothWeightedRoundRobin(
            {i: eff[i] for i in range(n)},
            order=list(range(n)),
        )
        # Keep per-lane clones of child epoch plans if reshuffling on repeat
        st = {
            "swrr": swrr,
            "seq_id": 0,
            "step": 0,
            "tokens_yielded": 0.0,
            "exhausted": [False for _ in range(n)],
            "repeat_counts": [0 for _ in range(n)],
            "done": False,
            "last_chunk": {},
            "chunks_seen": 0,
            "flush_round": 0,
            "pending_flush": False,
            "last_weights": list(eff),
            "last_controller_version": self._controller.version,
            "child_sources": [
                c.clone_fresh(
                    worker_id=getattr(self, "_worker_id", 0),
                    num_workers=getattr(self, "_num_workers", 1),
                )
                for c in self._children
            ],
        }
        self._lane_state_map[lane_id] = st
        return st

    def initial_lane_state(self, lane_id: int) -> dict[str, Any]:
        """Return fresh lane state for ``lane_id`` without mutating ``self``."""
        n = len(self._children)
        eff = self._effective_sample_weights(0, 0.0)
        swrr: SmoothWeightedRoundRobin[int] = SmoothWeightedRoundRobin(
            {i: eff[i] for i in range(n)},
            order=list(range(n)),
        )
        return {
            "swrr": swrr.state_dict(),
            "seq_id": 0,
            "step": 0,
            "tokens_yielded": 0.0,
            "exhausted": [False for _ in range(n)],
            "repeat_counts": [0 for _ in range(n)],
            "done": False,
            "last_chunk": {},
            "chunks_seen": 0,
            "flush_round": 0,
            "pending_flush": False,
            "last_weights": list(eff),
            "children": [child.initial_lane_state(lane_id) for child in self._children],
            "controller": self._controller.state_dict() if self._controller.is_live_override else None,
        }

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        st = self._ensure_lane(lane_id)
        return {
            "swrr": st["swrr"].state_dict(),
            "seq_id": int(st["seq_id"]),
            "step": int(st["step"]),
            "tokens_yielded": float(st["tokens_yielded"]),
            "exhausted": list(st["exhausted"]),
            "repeat_counts": list(st["repeat_counts"]),
            "done": bool(st["done"]),
            "last_chunk": {str(k): int(v) for k, v in st["last_chunk"].items()},
            "chunks_seen": int(st["chunks_seen"]),
            "flush_round": int(st["flush_round"]),
            "pending_flush": bool(st["pending_flush"]),
            "last_weights": list(st["last_weights"]),
            "children": [child.lane_state(lane_id) for child in st["child_sources"]],
            "controller": self._controller.state_dict() if self._controller.is_live_override else None,
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        st = self._ensure_lane(lane_id)
        st["swrr"].load_state_dict(state["swrr"])
        st["seq_id"] = int(state.get("seq_id", 0))
        st["step"] = int(state.get("step", 0))
        st["tokens_yielded"] = float(state.get("tokens_yielded", 0.0))
        st["exhausted"] = [bool(x) for x in state.get("exhausted", st["exhausted"])]
        st["repeat_counts"] = [int(x) for x in state.get("repeat_counts", st["repeat_counts"])]
        st["done"] = bool(state.get("done", False))
        st["last_chunk"] = {int(k): int(v) for k, v in state.get("last_chunk", {}).items()}
        st["chunks_seen"] = int(state.get("chunks_seen", 0))
        st["flush_round"] = int(state.get("flush_round", 0))
        st["pending_flush"] = bool(state.get("pending_flush", False))
        st["last_weights"] = [float(x) for x in state.get("last_weights", st["last_weights"])]
        for child, child_st in zip(st["child_sources"], state.get("children", [])):
            child.restore_lane_state(lane_id, child_st)
        ctrl_state = state.get("controller")
        if (
            ctrl_state is not None
            and (self._controller.is_live_override or ctrl_state.get("live_override"))
            and int(ctrl_state.get("version", 0)) > self._controller.version
        ):
            self._controller.load_state_dict(ctrl_state)
        # Always force the next _sync_lane_weights() call to reconcile restored SWRR weights
        # against the live controller (e.g. after Pipeline.load_state_dict / WeightScheduler restore).
        st["last_controller_version"] = -1

    def _sync_lane_weights(self, st: dict[str, Any]) -> None:
        live = self._controller.is_live_override
        if not live and self.schedule is None:
            return
        if live and st["last_controller_version"] == self._controller.version:
            return
        eff = self._effective_sample_weights(st["step"], st["tokens_yielded"])
        st["last_controller_version"] = self._controller.version
        if any(abs(a - b) > 1e-12 for a, b in zip(eff, st["last_weights"])):
            st["last_weights"] = list(eff)
            active_target = {i: eff[i] for i in range(len(eff)) if not st["exhausted"][i] and eff[i] > 0.0}
            # Incremental-credit SWRR keeps deficits bounded in [-1, 1] without clearing history, so
            # both step jumps AND every-step linear/cosine schedules track immediately without starvation.
            st["swrr"].update_target(active_target, forget_history=False)

    def close(self) -> None:
        for child in self._children:
            child.close()
        for st in self._lane_state_map.values():
            for child in st.get("child_sources", ()):
                child.close()

    def next_event_for_lane(self, lane_id: int) -> PipelineRecord | FlushSentinel | LaneEndSentinel:
        """Pull the next mixed record, flush sentinel, or end sentinel for ``lane_id``."""
        st = self._ensure_lane(lane_id)

        if st["pending_flush"]:
            st["pending_flush"] = False
            st["flush_round"] += 1
            return FlushSentinel(
                lane_id=lane_id,
                chunk_round=st["flush_round"],
                reason="periodic",
                source_cursor_after=self.lane_state(lane_id),
            )

        if st["done"]:
            return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))

        swrr: SmoothWeightedRoundRobin[int] = st["swrr"]
        n = len(self._children)

        while True:
            self._sync_lane_weights(st)
            available = {i for i in range(n) if not st["exhausted"][i]}
            if not available:
                st["done"] = True
                for ch in st.get("child_sources", ()):
                    ch.close()
                return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))

            chosen = swrr.select(available)
            if chosen is None:
                st["done"] = True
                for ch in st.get("child_sources", ()):
                    ch.close()
                return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))

            child: DatasetLaneSource = st["child_sources"][chosen]
            ev = child.next_event_for_lane(lane_id)
            if isinstance(ev, PipelineRecord):
                swrr.record(chosen, 1.0)
                seq_id = st["seq_id"]
                st["seq_id"] = seq_id + 1
                st["step"] += 1
                st["tokens_yielded"] += self._tokens_per_sample[chosen]

                # Track chunk transitions across the lane for periodic flush_every_k_chunks
                prev_chunk = st["last_chunk"].get(chosen)
                if prev_chunk is not None and prev_chunk != ev.chunk_id and self.flush_every_k_chunks > 0:
                    st["chunks_seen"] += 1
                    if st["chunks_seen"] >= self.flush_every_k_chunks:
                        st["chunks_seen"] = 0
                        st["pending_flush"] = True
                st["last_chunk"][chosen] = ev.chunk_id

                return PipelineRecord(
                    payload=ev.payload,
                    lane_id=lane_id,
                    seq_id=seq_id,
                    source_id=chosen,
                    source_name=self._source_names[chosen],
                    chunk_id=ev.chunk_id,
                    item_id=ev.item_id,
                    source_cursor_after=self.lane_state(lane_id),
                )

            # Child lane ended -> apply exhaustion policy
            policy = self._exhaustion_policies[chosen]
            if policy == "stop":
                st["done"] = True
                for ch in st.get("child_sources", ()):
                    ch.close()
                return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))

            if policy in ("repeat", "reshuffle_on_repeat"):
                limit = self._max_repeats[chosen]
                if limit is None or st["repeat_counts"][chosen] < limit:
                    st["repeat_counts"][chosen] += 1
                    new_epoch = self.epoch + (
                        st["repeat_counts"][chosen] * 10_000 if policy == "reshuffle_on_repeat" else 0
                    )
                    child.set_epoch(new_epoch)
                    ev2 = child.next_event_for_lane(lane_id)
                    if isinstance(ev2, PipelineRecord):
                        swrr.record(chosen, 1.0)
                        seq_id = st["seq_id"]
                        st["seq_id"] = seq_id + 1
                        st["step"] += 1
                        st["tokens_yielded"] += self._tokens_per_sample[chosen]
                        prev_chunk = st["last_chunk"].get(chosen)
                        if prev_chunk is not None and prev_chunk != ev2.chunk_id and self.flush_every_k_chunks > 0:
                            st["chunks_seen"] += 1
                            if st["chunks_seen"] >= self.flush_every_k_chunks:
                                st["chunks_seen"] = 0
                                st["pending_flush"] = True
                        st["last_chunk"][chosen] = ev2.chunk_id
                        return PipelineRecord(
                            payload=ev2.payload,
                            lane_id=lane_id,
                            seq_id=seq_id,
                            source_id=chosen,
                            source_name=self._source_names[chosen],
                            chunk_id=ev2.chunk_id,
                            item_id=ev2.item_id,
                            source_cursor_after=self.lane_state(lane_id),
                        )

            # Exhausted -> redistribute or finish if no remaining active sources
            st["exhausted"][chosen] = True
            child.close()
            remaining_target = {
                i: st["last_weights"][i] for i in range(n) if not st["exhausted"][i] and st["last_weights"][i] > 0.0
            }
            if not remaining_target:
                st["done"] = True
                for ch in st.get("child_sources", ()):
                    ch.close()
                return LaneEndSentinel(lane_id=lane_id, source_cursor_after=self.lane_state(lane_id))
            swrr.update_target(remaining_target, forget_history=False)

    def describe(self) -> str:
        weights_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(self._source_names, self.get_weights()))
        sched_str = (
            f", schedule={self.schedule.interpolation}({self.schedule.unit})" if self.schedule is not None else ""
        )
        return (
            f"MixtureLaneSource(sources=[{weights_str}], weight_mode={self.weight_mode!r}, "
            f"lanes={self.num_lanes}, exhaustion={self._exhaustion_policies}{sched_str})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return sum(c.estimated_memory_bytes(num_owned_lanes) for c in self._children) + num_owned_lanes * 1024
