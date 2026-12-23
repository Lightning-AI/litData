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

"""PyTorch ``lr_scheduler``-inspired mixture weight schedulers with fault-tolerant checkpointing.

Works identically with:
- :class:`~litdata.streaming.combined.CombinedStreamingDataset`
- :class:`~litdata.streaming.dataloader.StreamingDataLoader` (wrapping a ``CombinedStreamingDataset``)
- :class:`~litdata.pipeline.Pipeline` (created via ``Pipeline.mix`` / ``Pipeline.from_mixture``)
- :class:`~litdata.pipeline.DynamicMixtureController`

Checkpointing works in **both** styles seamlessly and idempotently:
1. **Automatic embedded checkpointing:** Attaching a ``WeightScheduler`` registers a weak hook on
   the target so ``dataloader.state_dict()``, ``dataset.elastic_state_dict()``, and
   ``pipeline.state_dict()`` automatically include and restore scheduler state across crashes and
   elastic rank/worker resizes.
2. **Standalone PyTorch-style checkpointing:** ``scheduler.state_dict()`` and
   ``scheduler.load_state_dict(state)`` can also be saved/restored explicitly alongside
   ``optimizer.state_dict()`` and ``lr_scheduler.state_dict()``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any, Literal

__all__ = [
    "WEIGHT_SCHEDULER_CHECKPOINT_FORMAT",
    "CooldownWeightScheduler",
    "CosineAnnealingWeightScheduler",
    "LambdaWeightScheduler",
    "LossAdaptiveWeightScheduler",
    "MultiStepWeightScheduler",
    "SequentialWeightScheduler",
    "WeightScheduler",
    "merge_weight_scheduler_states",
]

WEIGHT_SCHEDULER_CHECKPOINT_FORMAT = "litdata.weight_scheduler.v1"

InterpolationMode = Literal["step", "linear", "cosine"]
WeightSpec = Sequence[float] | Mapping[str, float]


def _normalize_weights(weights: Sequence[float]) -> list[float]:
    if not weights:
        raise ValueError("weights must be non-empty")
    vals = [float(w) for w in weights]
    if any(not math.isfinite(w) or w < 0.0 for w in vals):
        raise ValueError(f"weights must be finite and >= 0, got {weights!r}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"weights must have a positive sum, got {weights!r}")
    return [w / total for w in vals]


def _unwrap_target(target: Any) -> Any:
    """Resolve a ``StreamingDataLoader`` to its underlying ``CombinedStreamingDataset``."""
    if not hasattr(target, "set_weights") and hasattr(target, "dataset") and hasattr(target.dataset, "set_weights"):
        return target.dataset
    if not hasattr(target, "set_weights"):
        raise TypeError(
            "WeightScheduler target must expose set_weights() (e.g. CombinedStreamingDataset, "
            f"StreamingDataLoader wrapping CombinedStreamingDataset, Pipeline, or DynamicMixtureController); "
            f"got {type(target).__name__}"
        )
    return target


def _extract_source_names(target: Any) -> tuple[str, ...] | None:
    names = getattr(target, "source_names", None)
    if names is None:
        src = getattr(target, "_source", None)
        names = getattr(src, "source_names", None)
    if names is None:
        return None
    return tuple(str(n) for n in names)


def _extract_initial_weights(target: Any) -> list[float]:
    if hasattr(target, "target_token_weights"):
        raw = target.target_token_weights
    elif hasattr(target, "get_weights"):
        raw = target.get_weights()
    elif hasattr(target, "_source") and hasattr(target._source, "get_weights"):
        raw = target._source.get_weights()
    else:
        raise TypeError(f"Cannot read initial weights from {type(target).__name__}")
    return _normalize_weights(raw)


def _copy_weight_spec(spec: WeightSpec) -> WeightSpec:
    return dict(spec) if isinstance(spec, Mapping) else list(spec)


def _resolve_weight_spec(
    spec: WeightSpec,
    *,
    num_sources: int,
    source_names: tuple[str, ...] | None,
    fallback_weights: Sequence[float] | None = None,
) -> list[float]:
    if isinstance(spec, Mapping):
        if source_names is None:
            raise ValueError(
                "Named weight dict was provided, but the target has no named sources. "
                "Pass a dict of datasets (e.g. {'web': ds1, 'code': ds2}) or use positional weight lists."
            )
        name_to_idx = {name: i for i, name in enumerate(source_names)}
        unknown = [k for k in spec if k not in name_to_idx]
        if unknown:
            raise KeyError(f"Unknown source name(s) {unknown!r}; valid source names: {source_names}")
        if fallback_weights is not None and len(spec) < num_sources:
            resolved = [float(x) for x in fallback_weights]
            for name, val in spec.items():
                resolved[name_to_idx[name]] = float(val)
        else:
            missing = [n for n in source_names if n not in spec]
            if missing:
                raise KeyError(f"Missing weight(s) for source(s) {missing!r}; expected all of {source_names}")
            resolved = [float(spec[name]) for name in source_names]
        return _normalize_weights(resolved)

    if len(spec) != num_sources:
        raise ValueError(f"Expected {num_sources} weights, got {len(spec)}.")
    return _normalize_weights(spec)


def _interpolate(w0: Sequence[float], w1: Sequence[float], frac: float, mode: InterpolationMode) -> list[float]:
    t = max(0.0, min(1.0, float(frac)))
    if mode == "step":
        return list(w1 if t >= 1.0 else w0)
    if mode == "linear":
        alpha = t
    elif mode == "cosine":
        alpha = 0.5 * (1.0 - math.cos(math.pi * t))
    else:
        raise ValueError(f"Unsupported interpolation mode: {mode!r}; expected 'step', 'linear', or 'cosine'.")
    blended = [(1.0 - alpha) * a + alpha * b for a, b in zip(w0, w1)]
    return _normalize_weights(blended)


def merge_weight_scheduler_states(states: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Merge attached ``WeightScheduler`` checkpoints across ranks/workers deterministically.

    Selects the state with the highest ``(last_step, version)`` so multi-rank elastic resume
    continues from the exact latest curriculum step without resetting.
    """
    valid = [s for s in states if isinstance(s, Mapping) and s]
    if not valid:
        return None
    best = max(valid, key=lambda s: (int(s.get("last_step", -1)), int(s.get("version", 0))))
    return deepcopy(dict(best))


class WeightScheduler:
    """Base class for PyTorch ``lr_scheduler``-style mixture weight schedulers.

    Subclasses override :meth:`get_weights` to compute normalized target weights at
    ``self.last_step``.

    Args:
        target: A ``CombinedStreamingDataset``, ``StreamingDataLoader`` wrapping one,
            ``Pipeline`` created from a mixture, or ``DynamicMixtureController``.
        last_step: The index of the last step. Default: ``-1`` (initializes to step ``0``).
        attach: If ``True`` (default), registers a weak reference on ``target`` so
            ``dataloader.state_dict()`` / ``pipeline.state_dict()`` automatically persist and
            restore this scheduler's state.
    """

    def __init__(self, target: Any, last_step: int = -1, *, attach: bool = True) -> None:
        self._target: Any = _unwrap_target(target)
        self._source_names: tuple[str, ...] | None = _extract_source_names(self._target)
        self.base_weights: list[float] = _extract_initial_weights(self._target)
        self._num_sources: int = len(self.base_weights)
        self._last_weights: list[float] = list(self.base_weights)
        self._state_version: int = 0
        self.last_step: int = int(last_step)

        if attach and hasattr(self._target, "_attach_weight_scheduler"):
            self._target._attach_weight_scheduler(self)

        # If target already loaded a checkpoint containing scheduler state before this scheduler
        # was constructed, restore automatically so initialization order never drops state.
        pending = (
            self._target._consume_pending_weight_scheduler_state()
            if attach and hasattr(self._target, "_consume_pending_weight_scheduler_state")
            else None
        )
        if (
            isinstance(pending, Mapping)
            and pending
            and pending.get("type") in (None, type(self).__name__)
            and len(pending.get("last_weights", [])) == self._num_sources
        ):
            self.load_state_dict(pending)
            return

        if self.last_step == -1:
            self.last_step = 0
            initial = _normalize_weights(self.get_weights())
            self._apply_weights(initial, force=False)
        else:
            current = _normalize_weights(self.get_weights())
            self._apply_weights(current, force=True)

    @property
    def target(self) -> Any:
        return self._target

    @property
    def source_names(self) -> tuple[str, ...] | None:
        return self._source_names

    def _resolve_weights(self, spec: WeightSpec, *, partial: bool = False) -> list[float]:
        return _resolve_weight_spec(
            spec,
            num_sources=self._num_sources,
            source_names=self._source_names,
            fallback_weights=self.base_weights if partial else None,
        )

    def _apply_weights(self, new_weights: Sequence[float], *, force: bool = False) -> list[float]:
        normed = _normalize_weights(new_weights)
        changed = force or any(abs(a - b) > 1e-12 for a, b in zip(normed, self._last_weights))
        if changed:
            self._last_weights = list(normed)
            self._state_version += 1
            self._target.set_weights(normed)
        return list(self._last_weights)

    def get_weights(self) -> list[float]:
        """Compute normalized target weights for ``self.last_step``."""
        raise NotImplementedError

    def get_last_weights(self) -> dict[str, float] | list[float]:
        """Return the last computed weights (dict when target has named sources, else list)."""
        if self._source_names is not None and not all(n == f"source_{i}" for i, n in enumerate(self._source_names)):
            return {name: float(w) for name, w in zip(self._source_names, self._last_weights)}
        return list(self._last_weights)

    def get_last_weights_list(self) -> list[float]:
        """Return the last computed weights always as a positional ``list[float]``."""
        return list(self._last_weights)

    def step(self, step: int | None = None) -> dict[str, float] | list[float]:
        """Advance scheduler by one step (or jump to ``step``) and update target weights if changed."""
        if step is None:
            self.last_step += 1
        else:
            step_int = int(step)
            if step_int < 0:
                raise ValueError(f"step must be >= 0, got {step}")
            self.last_step = step_int
        weights = self.get_weights()
        self._apply_weights(weights, force=False)
        return self.get_last_weights()

    def _restore_base_weights(self, weights: Sequence[float]) -> None:
        # Schedule parameters derived from the initial mixture must be resolved
        # against the checkpoint's base weights, not the target's live weights.
        self.base_weights = _normalize_weights(weights)

    def _extra_state_dict(self) -> dict[str, Any]:
        return {}

    def _load_extra_state_dict(self, state: Mapping[str, Any]) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable checkpoint dictionary for this scheduler."""
        out: dict[str, Any] = {
            "format": WEIGHT_SCHEDULER_CHECKPOINT_FORMAT,
            "type": type(self).__name__,
            "last_step": int(self.last_step),
            "base_weights": list(self.base_weights),
            "last_weights": list(self._last_weights),
            "source_names": list(self._source_names) if self._source_names is not None else None,
            "version": int(self._state_version),
        }
        extra = self._extra_state_dict()
        if extra:
            out["extra"] = extra
        return out

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore scheduler state and immediately synchronize target mixture weights.

        Recreate the scheduler with the same schedule parameters used before
        checkpointing. Saved base weights are used to resolve any implicit or
        partial schedule weights rather than the target's current live weights.
        """
        if not state_dict:
            return
        fmt = state_dict.get("format")
        if fmt is not None and fmt != WEIGHT_SCHEDULER_CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported WeightScheduler checkpoint format: {fmt!r}")
        if "base_weights" in state_dict:
            loaded_base = [float(x) for x in state_dict["base_weights"]]
            if len(loaded_base) != self._num_sources:
                raise ValueError(f"Checkpoint has {len(loaded_base)} base weights, expected {self._num_sources}.")
            self._restore_base_weights(loaded_base)
        self.last_step = int(state_dict.get("last_step", self.last_step))
        self._state_version = int(state_dict.get("version", self._state_version))
        if isinstance(state_dict.get("extra"), Mapping):
            self._load_extra_state_dict(state_dict["extra"])
        if "last_weights" in state_dict:
            loaded_last = [float(x) for x in state_dict["last_weights"]]
            if len(loaded_last) != self._num_sources:
                raise ValueError(f"Checkpoint has {len(loaded_last)} weights, expected {self._num_sources}.")
            self._apply_weights(loaded_last, force=True)
        else:
            self._apply_weights(self.get_weights(), force=True)


class LambdaWeightScheduler(WeightScheduler):
    """Sets mixture weights using a user-supplied callable ``weight_lambda(step)``."""

    def __init__(
        self,
        target: Any,
        weight_lambda: Callable[[int], WeightSpec],
        last_step: int = -1,
        *,
        attach: bool = True,
    ) -> None:
        if not callable(weight_lambda):
            raise TypeError(f"weight_lambda must be callable, got {type(weight_lambda).__name__}")
        self._weight_lambda = weight_lambda
        super().__init__(target, last_step=last_step, attach=attach)

    def get_weights(self) -> list[float]:
        spec = self._weight_lambda(self.last_step)
        return self._resolve_weights(spec)


class MultiStepWeightScheduler(WeightScheduler):
    """Updates mixture weights at step milestones, with step, linear, or cosine transitions.

    Example::

        scheduler = MultiStepWeightScheduler(
            dataset,
            milestones={
                100_000: {"web": 0.4, "code": 0.4, "math": 0.2},
                200_000: {"web": 0.2, "code": 0.4, "math": 0.4},
            },
            interpolation="linear",  # or "step" (default) or "cosine"
        )
    """

    def __init__(
        self,
        target: Any,
        milestones: Mapping[int, WeightSpec] | Sequence[tuple[int, WeightSpec]],
        *,
        interpolation: InterpolationMode = "step",
        last_step: int = -1,
        attach: bool = True,
    ) -> None:
        if interpolation not in ("step", "linear", "cosine"):
            raise ValueError(f"interpolation must be 'step', 'linear', or 'cosine'; got {interpolation!r}")
        self.interpolation: InterpolationMode = interpolation
        unwrapped = _unwrap_target(target)
        base = _extract_initial_weights(unwrapped)
        names = _extract_source_names(unwrapped)
        items = list(milestones.items()) if isinstance(milestones, Mapping) else list(milestones)
        if not items:
            raise ValueError("milestones must be non-empty")

        self._milestone_specs = [(step, _copy_weight_spec(spec)) for step, spec in items]
        self._resolve_milestones(base, names)
        super().__init__(target, last_step=last_step, attach=attach)

    def _resolve_milestones(self, base: list[float], names: tuple[str, ...] | None) -> None:
        num_sources = len(base)
        parsed: dict[int, list[float]] = {}
        for step_key, w_spec in self._milestone_specs:
            pos = int(step_key)
            if pos < 0:
                raise ValueError(f"Milestone step must be >= 0, got {pos}")
            parsed[pos] = _resolve_weight_spec(
                w_spec,
                num_sources=num_sources,
                source_names=names,
                fallback_weights=base,
            )

        if 0 not in parsed:
            parsed[0] = list(base)

        sorted_steps = sorted(parsed)
        self._milestone_steps: list[int] = sorted_steps
        self._milestone_weights: list[list[float]] = [parsed[s] for s in sorted_steps]

    def _restore_base_weights(self, weights: Sequence[float]) -> None:
        super()._restore_base_weights(weights)
        self._resolve_milestones(self.base_weights, self._source_names)

    def get_weights(self) -> list[float]:
        step = self.last_step
        steps = self._milestone_steps
        weights = self._milestone_weights
        if step <= steps[0]:
            return list(weights[0])
        if step >= steps[-1]:
            return list(weights[-1])

        # Binary search for the right milestone interval
        lo, hi = 0, len(steps) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if steps[mid] <= step:
                lo = mid
            else:
                hi = mid

        if self.interpolation == "step":
            return list(weights[lo])

        span = steps[hi] - steps[lo]
        frac = (step - steps[lo]) / span if span > 0 else 1.0
        return _interpolate(weights[lo], weights[hi], frac, self.interpolation)


class LinearWeightScheduler(WeightScheduler):
    """Linearly interpolates mixture weights from ``start_weights`` to ``end_weights`` over ``total_iters`` steps."""

    def __init__(
        self,
        target: Any,
        end_weights: WeightSpec,
        total_iters: int,
        *,
        start_weights: WeightSpec | None = None,
        last_step: int = -1,
        attach: bool = True,
    ) -> None:
        if total_iters <= 0:
            raise ValueError(f"total_iters must be > 0, got {total_iters}")
        unwrapped = _unwrap_target(target)
        base = _extract_initial_weights(unwrapped)
        names = _extract_source_names(unwrapped)
        self._start_weight_spec = _copy_weight_spec(start_weights) if start_weights is not None else None
        self._end_weight_spec = _copy_weight_spec(end_weights)
        self._resolve_endpoints(base, names)
        self.total_iters = int(total_iters)
        super().__init__(target, last_step=last_step, attach=attach)

    def _resolve_endpoints(self, base: list[float], names: tuple[str, ...] | None) -> None:
        self._start_weights = (
            _resolve_weight_spec(
                self._start_weight_spec, num_sources=len(base), source_names=names, fallback_weights=base
            )
            if self._start_weight_spec is not None
            else list(base)
        )
        self._end_weights = _resolve_weight_spec(
            self._end_weight_spec, num_sources=len(base), source_names=names, fallback_weights=base
        )

    def _restore_base_weights(self, weights: Sequence[float]) -> None:
        super()._restore_base_weights(weights)
        self._resolve_endpoints(self.base_weights, self._source_names)

    def get_weights(self) -> list[float]:
        frac = min(1.0, max(0.0, self.last_step / float(self.total_iters)))
        return _interpolate(self._start_weights, self._end_weights, frac, "linear")


class CosineAnnealingWeightScheduler(WeightScheduler):
    """Cosine-anneals mixture weights from ``start_weights`` to ``end_weights`` over ``T_max`` steps."""

    def __init__(
        self,
        target: Any,
        end_weights: WeightSpec,
        T_max: int,
        *,
        start_weights: WeightSpec | None = None,
        last_step: int = -1,
        attach: bool = True,
    ) -> None:
        if T_max <= 0:
            raise ValueError(f"T_max must be > 0, got {T_max}")
        unwrapped = _unwrap_target(target)
        base = _extract_initial_weights(unwrapped)
        names = _extract_source_names(unwrapped)
        self._start_weight_spec = _copy_weight_spec(start_weights) if start_weights is not None else None
        self._end_weight_spec = _copy_weight_spec(end_weights)
        self._resolve_endpoints(base, names)
        self.T_max = int(T_max)
        super().__init__(target, last_step=last_step, attach=attach)

    def _resolve_endpoints(self, base: list[float], names: tuple[str, ...] | None) -> None:
        self._start_weights = (
            _resolve_weight_spec(
                self._start_weight_spec, num_sources=len(base), source_names=names, fallback_weights=base
            )
            if self._start_weight_spec is not None
            else list(base)
        )
        self._end_weights = _resolve_weight_spec(
            self._end_weight_spec, num_sources=len(base), source_names=names, fallback_weights=base
        )

    def _restore_base_weights(self, weights: Sequence[float]) -> None:
        super()._restore_base_weights(weights)
        self._resolve_endpoints(self.base_weights, self._source_names)

    def get_weights(self) -> list[float]:
        frac = min(1.0, max(0.0, self.last_step / float(self.T_max)))
        return _interpolate(self._start_weights, self._end_weights, frac, "cosine")


class CooldownWeightScheduler(WeightScheduler):
    """Standard LLM pretraining annealing / cooldown weight schedule.

    Holds ``start_weights`` constant until ``start_step``, smoothly transitions to
    ``cooldown_weights`` across ``[start_step, end_step]``, and holds ``cooldown_weights``
    for ``step >= end_step``.
    """

    def __init__(
        self,
        target: Any,
        cooldown_weights: WeightSpec,
        *,
        start_step: int,
        end_step: int,
        interpolation: InterpolationMode = "cosine",
        start_weights: WeightSpec | None = None,
        last_step: int = -1,
        attach: bool = True,
    ) -> None:
        if start_step < 0:
            raise ValueError(f"start_step must be >= 0, got {start_step}")
        if end_step < start_step:
            raise ValueError(f"end_step ({end_step}) must be >= start_step ({start_step})")
        if interpolation not in ("step", "linear", "cosine"):
            raise ValueError(f"interpolation must be 'step', 'linear', or 'cosine'; got {interpolation!r}")
        unwrapped = _unwrap_target(target)
        base = _extract_initial_weights(unwrapped)
        names = _extract_source_names(unwrapped)
        self._start_weight_spec = _copy_weight_spec(start_weights) if start_weights is not None else None
        self._end_weight_spec = _copy_weight_spec(cooldown_weights)
        self._resolve_endpoints(base, names)
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        self.interpolation: InterpolationMode = interpolation
        super().__init__(target, last_step=last_step, attach=attach)

    def _resolve_endpoints(self, base: list[float], names: tuple[str, ...] | None) -> None:
        self._start_weights = (
            _resolve_weight_spec(
                self._start_weight_spec, num_sources=len(base), source_names=names, fallback_weights=base
            )
            if self._start_weight_spec is not None
            else list(base)
        )
        self._cooldown_weights = _resolve_weight_spec(
            self._end_weight_spec, num_sources=len(base), source_names=names, fallback_weights=base
        )

    def _restore_base_weights(self, weights: Sequence[float]) -> None:
        super()._restore_base_weights(weights)
        self._resolve_endpoints(self.base_weights, self._source_names)

    def get_weights(self) -> list[float]:
        if self.last_step < self.start_step:
            return list(self._start_weights)
        if self.last_step >= self.end_step:
            return list(self._cooldown_weights)
        span = self.end_step - self.start_step
        frac = (self.last_step - self.start_step) / float(span) if span > 0 else 1.0
        return _interpolate(self._start_weights, self._cooldown_weights, frac, self.interpolation)


class SequentialWeightScheduler(WeightScheduler):
    """Chains multiple ``WeightScheduler`` phases at step ``milestones`` (mirrors ``SequentialLR``)."""

    def __init__(
        self,
        target: Any,
        schedulers: Sequence[WeightScheduler],
        milestones: Sequence[int],
        *,
        last_step: int = -1,
        attach: bool = True,
    ) -> None:
        if not schedulers:
            raise ValueError("SequentialWeightScheduler requires at least one child scheduler.")
        if len(milestones) != len(schedulers) - 1:
            raise ValueError(
                f"Expected {len(schedulers) - 1} milestones for {len(schedulers)} schedulers, got {len(milestones)}."
            )
        ms = [int(m) for m in milestones]
        if any(m < 0 for m in ms) or any(ms[i] > ms[i + 1] for i in range(len(ms) - 1)):
            raise ValueError(f"milestones must be non-negative and non-decreasing, got {milestones!r}")
        self._schedulers: list[WeightScheduler] = list(schedulers)
        self._milestones: list[int] = ms
        super().__init__(target, last_step=last_step, attach=attach)

    def _active_phase(self, step: int) -> tuple[int, int]:
        phase = 0
        offset = 0
        for idx, m in enumerate(self._milestones):
            if step >= m:
                phase = idx + 1
                offset = m
            else:
                break
        return phase, step - offset

    def get_weights(self) -> list[float]:
        phase, local_step = self._active_phase(self.last_step)
        child = self._schedulers[phase]
        child.last_step = local_step
        return child.get_weights()

    def _extra_state_dict(self) -> dict[str, Any]:
        return {"children": [s.state_dict() for s in self._schedulers]}

    def _load_extra_state_dict(self, state: Mapping[str, Any]) -> None:
        child_states = state.get("children", [])
        for sched, child_st in zip(self._schedulers, child_states):
            if isinstance(child_st, Mapping):
                # Restore child fields without prematurely overwriting target weights
                sched.last_step = int(child_st.get("last_step", sched.last_step))
                if "base_weights" in child_st:
                    sched._restore_base_weights(child_st["base_weights"])
                if "last_weights" in child_st:
                    sched._last_weights = _normalize_weights(child_st["last_weights"])
                if isinstance(child_st.get("extra"), Mapping):
                    sched._load_extra_state_dict(child_st["extra"])


class LossAdaptiveWeightScheduler(WeightScheduler):
    """DoReMi-style online loss-adaptive mixture weight scheduler.

    Call ``scheduler.step(losses={"web": 2.3, "code": 1.4, "math": 2.9})`` after evaluation
    or training steps to multiplicatively up-weight higher excess-loss domains with a
    configurable weight floor and exponential moving average smoothing.
    """

    def __init__(
        self,
        target: Any,
        *,
        eta: float = 0.1,
        reference_losses: WeightSpec | None = None,
        min_weight: float = 0.01,
        ema_decay: float = 0.9,
        last_step: int = -1,
        attach: bool = True,
    ) -> None:
        if not math.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {eta}")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        unwrapped = _unwrap_target(target)
        base = _extract_initial_weights(unwrapped)
        names = _extract_source_names(unwrapped)
        n = len(base)
        if not (0.0 <= min_weight < 1.0 / max(1, n)):
            raise ValueError(f"min_weight must be in [0, {1.0 / max(1, n):.4f}), got {min_weight}")

        self.eta = float(eta)
        self.min_weight = float(min_weight)
        self.ema_decay = float(ema_decay)
        self._loss_ema: list[float | None] = [None for _ in range(n)]
        if reference_losses is None:
            self._reference_losses: list[float] = [0.0 for _ in range(n)]
        elif isinstance(reference_losses, Mapping):
            if names is None:
                raise ValueError("Named reference_losses requires a target with named sources.")
            self._reference_losses = [float(reference_losses.get(name, 0.0)) for name in names]
        else:
            if len(reference_losses) != n:
                raise ValueError(f"Expected {n} reference_losses, got {len(reference_losses)}.")
            self._reference_losses = [float(x) for x in reference_losses]

        super().__init__(target, last_step=last_step, attach=attach)

    def get_weights(self) -> list[float]:
        return list(self._last_weights)

    def _parse_losses(self, losses: WeightSpec) -> dict[int, float]:
        if isinstance(losses, Mapping):
            if self._source_names is None:
                raise ValueError("Named losses dict requires a target with named sources.")
            name_to_idx = {name: i for i, name in enumerate(self._source_names)}
            out: dict[int, float] = {}
            for k, v in losses.items():
                if k not in name_to_idx:
                    raise KeyError(f"Unknown source {k!r}; valid names: {self._source_names}")
                val = float(v)
                if not math.isfinite(val):
                    raise ValueError(f"Loss for {k!r} must be finite, got {v!r}")
                out[name_to_idx[k]] = val
            return out
        if len(losses) != self._num_sources:
            raise ValueError(f"Expected {self._num_sources} losses, got {len(losses)}.")
        out = {}
        for i, v in enumerate(losses):
            val = float(v)
            if not math.isfinite(val):
                raise ValueError(f"Loss at index {i} must be finite, got {v!r}")
            out[i] = val
        return out

    def step(  # type: ignore[override]
        self,
        losses: WeightSpec | None = None,
        *,
        step: int | None = None,
    ) -> dict[str, float] | list[float]:
        """Update mixture weights from per-source losses (or keep weights if ``losses is None``)."""
        if step is None:
            self.last_step += 1
        else:
            self.last_step = int(step)

        if losses is None:
            return self.get_last_weights()

        parsed = self._parse_losses(losses)
        if not parsed:
            return self.get_last_weights()

        excess: list[float] = [0.0 for _ in range(self._num_sources)]
        for i, loss_val in parsed.items():
            prev = self._loss_ema[i]
            ema = loss_val if prev is None else (self.ema_decay * prev + (1.0 - self.ema_decay) * loss_val)
            self._loss_ema[i] = ema
            excess[i] = max(0.0, ema - self._reference_losses[i])

        # Exponentiated gradient update (numerically stable via max subtraction)
        max_ex = max(excess)
        updated = [w * math.exp(self.eta * (excess[i] - max_ex)) for i, w in enumerate(self._last_weights)]
        normed = _normalize_weights(updated)
        floor_total = self.min_weight * self._num_sources
        floored = [self.min_weight + (1.0 - floor_total) * w for w in normed]
        self._apply_weights(floored, force=True)
        return self.get_last_weights()

    def _extra_state_dict(self) -> dict[str, Any]:
        return {
            "loss_ema": list(self._loss_ema),
            "reference_losses": list(self._reference_losses),
            "eta": self.eta,
            "min_weight": self.min_weight,
            "ema_decay": self.ema_decay,
        }

    def _load_extra_state_dict(self, state: Mapping[str, Any]) -> None:
        if "loss_ema" in state:
            ema = [None if x is None else float(x) for x in state["loss_ema"]]
            if len(ema) == self._num_sources:
                self._loss_ema = ema
        if "reference_losses" in state:
            refs = [float(x) for x in state["reference_losses"]]
            if len(refs) == self._num_sources:
                self._reference_losses = refs
