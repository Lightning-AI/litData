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

"""Composable, checkpointable, lane-aware operators for ``litdata.pipeline``."""

from __future__ import annotations

import contextlib
import math
import random
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from litdata.pipeline.mixture import SmoothWeightedRoundRobin
from litdata.pipeline.types import FlushSentinel, PipelineRecord

try:
    import torch as _torch_mod
except ImportError:  # pragma: no cover
    _torch_mod = None  # type: ignore[assignment]

_torch: Any = _torch_mod


class ReorderBuffer:
    """Bounded sequence-numbered reorder buffer for deterministic parallel execution.

    Accepts ``(seq_id, value)`` completions from a thread or process worker pool in
    arbitrary completion order and releases them in strict ``0, 1, 2, ...`` sequence
    order so ``parallelism > 1`` produces bit-for-bit identical output to ``parallelism = 1``.
    """

    def __init__(self, start_seq: int = 0, *, max_buffered: int = 1024) -> None:
        self._next_seq = int(start_seq)
        self._max_buffered = max(1, int(max_buffered))
        self._pending: dict[int, Any] = {}

    @property
    def next_seq(self) -> int:
        return self._next_seq

    @property
    def buffered_count(self) -> int:
        return len(self._pending)

    def is_full(self) -> bool:
        return len(self._pending) >= self._max_buffered

    def put(self, seq_id: int, value: Any) -> list[Any]:
        """Insert a completed item and return all newly contiguous ready items in order."""
        if seq_id < self._next_seq:
            raise ValueError(f"Duplicate or out-of-window seq_id={seq_id} (expected >= {self._next_seq})")
        self._pending[seq_id] = value
        ready: list[Any] = []
        while self._next_seq in self._pending:
            ready.append(self._pending.pop(self._next_seq))
            self._next_seq += 1
        return ready

    def drain_remaining(self) -> list[Any]:
        """Flush any buffered items in ascending sequence order (for shutdown / error recovery)."""
        keys = sorted(self._pending.keys())
        out = [self._pending.pop(k) for k in keys]
        if keys:
            self._next_seq = max(self._next_seq, keys[-1] + 1)
        return out


class Operator(ABC):
    """Base interface for all pipeline operators."""

    name: str = "op"
    is_stateless: bool = True
    parallelism: int = 1
    ordered: bool = True

    @abstractmethod
    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        """Transform a single record into 0, 1, or more output records."""

    def on_flush(self, sentinel: FlushSentinel) -> Iterable[PipelineRecord]:
        """Optional hook executed on periodic per-lane flush sentinels."""
        return ()

    def on_lane_end(self, lane_id: int) -> Iterable[PipelineRecord]:
        """Optional hook executed when a logical lane reaches end-of-epoch."""
        return ()

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        """Return compact serializable state for ``lane_id``."""
        return {}

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        """Restore previously captured state for ``lane_id``."""

    def clone_fresh(self) -> Operator:
        """Return an independent fresh instance of this operator (for lane workers / re-iteration)."""
        return self

    def bind_source_names(self, names: Sequence[str]) -> None:
        """Optional hook allowing operators (e.g. EnsureMixtureOp) to resolve source names."""

    def describe(self) -> str:
        return f"{self.name}(parallelism={self.parallelism})"

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return 0


class MapOp(Operator):
    """Stateless 1->1 transform with optional thread/process parallelism and ordered reordering."""

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        parallelism: int = 1,
        ordered: bool = True,
        batch_input: bool = False,
        name: str | None = None,
    ) -> None:
        if parallelism < 1:
            raise ValueError(f"parallelism must be >= 1, got {parallelism}")
        self.fn = fn
        self.parallelism = int(parallelism)
        self.ordered = bool(ordered)
        self.batch_input = bool(batch_input)
        self.is_stateless = True
        self.name = name or f"map({getattr(fn, '__name__', type(fn).__name__)})"

    def apply_payload(self, payload: Any) -> Any:
        return self.fn(payload)

    def apply_batch_payloads(self, payloads: list[Any]) -> list[Any]:
        if self.batch_input:
            out = self.fn(payloads)
            if len(out) != len(payloads):
                raise ValueError(
                    f"map(..., batch_input=True) must preserve batch length ({len(payloads)}), got {len(out)}"
                )
            return list(out)
        return [self.fn(p) for p in payloads]

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        if self.batch_input:
            out = self.apply_batch_payloads([record.payload])
            return (record.replace_payload(out[0]),)
        return (record.replace_payload(self.fn(record.payload)),)

    def describe(self) -> str:
        return f"{self.name}(parallelism={self.parallelism}, ordered={self.ordered}, batch_input={self.batch_input})"

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return self.parallelism * 64 * 1024 if self.parallelism > 1 else 0


class FilterOp(Operator):
    """Stateless 1->0/1 filter with per-lane lineage counts."""

    def __init__(self, predicate: Callable[[Any], bool], *, name: str | None = None) -> None:
        self.predicate = predicate
        self.is_stateless = True
        self.parallelism = 1
        self.ordered = True
        self.name = name or f"filter({getattr(predicate, '__name__', type(predicate).__name__)})"
        self._seen: dict[int, int] = defaultdict(int)
        self._kept: dict[int, int] = defaultdict(int)

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        lid = record.lane_id
        self._seen[lid] += 1
        if self.predicate(record.payload):
            self._kept[lid] += 1
            return (record,)
        return ()

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        return {"seen": int(self._seen.get(lane_id, 0)), "kept": int(self._kept.get(lane_id, 0))}

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        self._seen[lane_id] = int(state.get("seen", 0))
        self._kept[lane_id] = int(state.get("kept", 0))

    def clone_fresh(self) -> FilterOp:
        return FilterOp(self.predicate, name=self.name)

    def describe(self) -> str:
        return f"{self.name}()"


def _get_thread_local_tokenizer(tokenizer: Any) -> Any:
    return tokenizer


def _extract_ids(res: Any) -> list[int]:
    if hasattr(res, "ids"):
        res = res.ids
    elif isinstance(res, Mapping) and "input_ids" in res:
        res = res["input_ids"]
    return list(res)


def _encode_text_with_tokenizer(tokenizer: Any, text: str) -> list[int]:
    tok = _get_thread_local_tokenizer(tokenizer)
    if hasattr(tok, "encode_ordinary") and hasattr(tok, "eot_token"):
        return list(tok.encode_ordinary(text))
    if hasattr(tok, "encode"):
        if hasattr(tok, "eot_token"):
            return _extract_ids(tok.encode(text, disallowed_special=()))
        try:
            return _extract_ids(tok.encode(text, add_special_tokens=False))
        except TypeError:
            return _extract_ids(tok.encode(text))
    if callable(tok):
        return _extract_ids(tok(text))
    raise TypeError(f"Unsupported tokenizer type: {type(tok).__name__}")


def _encode_batch_with_tokenizer(tokenizer: Any, texts: list[str]) -> list[np.ndarray] | list[list[int]]:
    """Fast-path batch tokenization for fastokens, tuetoken, HuggingFace tokenizers, and tiktoken."""
    if not texts:
        return []
    tok = _get_thread_local_tokenizer(tokenizer)

    # 1. fastokens: encode_batch_flat returns (uint32_bytes, uint64_offsets) with zero Python list allocs
    if hasattr(tok, "encode_batch_flat") and len(texts) > 1:
        with contextlib.suppress(Exception):
            buf, offsets = tok.encode_batch_flat(texts)
            flat_ids = np.frombuffer(buf, dtype=np.uint32)
            off_arr = (
                np.frombuffer(offsets, dtype=np.uint64)
                if isinstance(offsets, (bytes, bytearray, memoryview))
                else np.asarray(offsets, dtype=np.int64)
            )
            return [flat_ids[int(off_arr[i]) : int(off_arr[i + 1])] for i in range(len(texts))]

    # 2. tuetoken / tiktoken: encode_ordinary_batch runs parallel Rust BPE directly
    core = getattr(tok, "_core", None)
    if core is not None and hasattr(core, "encode_ordinary_batch") and len(texts) > 1:
        with contextlib.suppress(Exception):
            return [list(x) for x in core.encode_ordinary_batch(texts)]
    if hasattr(tok, "encode_ordinary_batch") and len(texts) > 1:
        with contextlib.suppress(Exception):
            return [list(x) for x in tok.encode_ordinary_batch(texts)]

    # 3. HuggingFace tokenizers.Tokenizer: encode_batch(texts, add_special_tokens=False)
    if hasattr(tok, "encode_batch") and len(texts) > 1:
        with contextlib.suppress(Exception):
            try:
                res = tok.encode_batch(texts, add_special_tokens=False)
                return [_extract_ids(r) for r in res]
            except TypeError:
                res = tok.encode_batch(texts)
                return [_extract_ids(r) for r in res]

    return [_encode_text_with_tokenizer(tok, t) for t in texts]


def _infer_eos_token_id(tokenizer: Any, explicit_eos: int | None) -> int | None:
    if explicit_eos is not None:
        return int(explicit_eos)
    for attr in ("eot_token", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            return int(val)
    return None


class TokenizeOp(Operator):
    """High-throughput tokenization operator supporting tiktoken, fastokens, tuetoken, HuggingFace, and callables."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        field: str = "text",
        output_field: str = "input_ids",
        max_length: int | None = None,
        add_eos: bool = True,
        eos_token_id: int | None = None,
        parallelism: int = 1,
        preserve_fields: bool = False,
        dtype: Any = np.int64,
    ) -> None:
        if parallelism < 1:
            raise ValueError(f"parallelism must be >= 1, got {parallelism}")
        if max_length is not None and max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        self.tokenizer = tokenizer
        self.field = str(field)
        self.output_field = str(output_field)
        self.max_length = int(max_length) if max_length is not None else None
        self.add_eos = bool(add_eos)
        self.eos_token_id = _infer_eos_token_id(tokenizer, eos_token_id)
        self.parallelism = int(parallelism)
        self.ordered = True
        self.is_stateless = True
        self.preserve_fields = bool(preserve_fields)
        self.dtype = np.dtype(dtype)
        self.name = "tokenize"

    def _extract_text(self, payload: Any) -> str:
        if isinstance(payload, Mapping):
            if self.field not in payload:
                raise KeyError(f"tokenize: field {self.field!r} not in record keys {list(payload.keys())}")
            raw = payload[self.field]
        else:
            raw = payload
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        if isinstance(raw, str):
            return raw
        return str(raw)

    def _finalize_ids(self, ids: Any, payload: Any) -> Any:
        append_eos = self.add_eos and self.eos_token_id is not None
        if isinstance(ids, np.ndarray):
            arr = ids
            if self.max_length is not None:
                cap = self.max_length - (1 if append_eos else 0)
                if arr.shape[0] > cap:
                    arr = arr[: max(0, cap)]
            if append_eos and self.eos_token_id is not None:
                out_arr = np.empty(arr.shape[0] + 1, dtype=self.dtype)
                if arr.shape[0]:
                    out_arr[:-1] = arr
                out_arr[-1] = self.eos_token_id
                arr = out_arr
            elif arr.dtype != self.dtype:
                arr = arr.astype(self.dtype, copy=False)
            else:
                arr = arr.copy()
        else:
            seq = list(ids)
            if self.max_length is not None:
                cap = self.max_length - (1 if append_eos else 0)
                if len(seq) > cap:
                    seq = seq[: max(0, cap)]
            if append_eos and self.eos_token_id is not None:
                seq.append(self.eos_token_id)
            arr = np.asarray(seq, dtype=self.dtype)

        if self.preserve_fields and isinstance(payload, Mapping):
            out = dict(payload)
            out[self.output_field] = arr
            return out
        return {self.output_field: arr}

    def apply_payload(self, payload: Any) -> Any:
        text = self._extract_text(payload)
        ids = _encode_text_with_tokenizer(self.tokenizer, text)
        return self._finalize_ids(ids, payload)

    def apply_batch_payloads(self, payloads: Sequence[Any]) -> list[Any]:
        texts = [self._extract_text(p) for p in payloads]
        encoded = _encode_batch_with_tokenizer(self.tokenizer, texts)
        if len(encoded) != len(payloads):
            raise ValueError(
                f"tokenize: tokenizer returned {len(encoded)} results for {len(payloads)} inputs; "
                "expected one result per input"
            )
        return [self._finalize_ids(ids, p) for ids, p in zip(encoded, payloads, strict=True)]

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        return (record.replace_payload(self.apply_payload(record.payload)),)

    def describe(self) -> str:
        tok_name = getattr(self.tokenizer, "name", None) or type(self.tokenizer).__name__
        return (
            f"tokenize(tokenizer={tok_name}, field={self.field!r}, output_field={self.output_field!r}, "
            f"max_length={self.max_length}, add_eos={self.add_eos}, parallelism={self.parallelism})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return self.parallelism * 128 * 1024 if self.parallelism > 1 else 0


class ShuffleOp(Operator):
    """Lane-aware deterministic streaming reservoir shuffle."""

    def __init__(
        self,
        buffer_size: int = 1024,
        *,
        seed: int = 42,
        flush_on_sentinel: bool = False,
    ) -> None:
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        self.buffer_size = int(buffer_size)
        self.seed = int(seed)
        self.flush_on_sentinel = bool(flush_on_sentinel)
        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = "shuffle"

        self._buffers: dict[int, list[PipelineRecord]] = {}
        self._rngs: dict[int, random.Random] = {}

    def _ensure_lane(self, lane_id: int) -> tuple[list[PipelineRecord], random.Random]:
        buf = self._buffers.get(lane_id)
        if buf is None:
            buf = []
            self._buffers[lane_id] = buf
            self._rngs[lane_id] = random.Random((self.seed * 1000003) ^ (lane_id + 17))  # noqa: S311
        return buf, self._rngs[lane_id]

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        buf, rng = self._ensure_lane(record.lane_id)
        if len(buf) < self.buffer_size:
            buf.append(record)
            return ()
        idx = rng.randrange(len(buf))
        chosen = buf[idx]
        buf[idx] = record
        return (chosen,)

    def _flush_lane(self, lane_id: int) -> list[PipelineRecord]:
        buf, rng = self._ensure_lane(lane_id)
        if not buf:
            return []
        rng.shuffle(buf)
        out = list(buf)
        buf.clear()
        return out

    def on_flush(self, sentinel: FlushSentinel) -> Iterable[PipelineRecord]:
        if self.flush_on_sentinel:
            return self._flush_lane(sentinel.lane_id)
        return ()

    def on_lane_end(self, lane_id: int) -> Iterable[PipelineRecord]:
        return self._flush_lane(lane_id)

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        buf, rng = self._ensure_lane(lane_id)
        ver, internal, gauss = rng.getstate()
        return {
            "buffer": [rec.to_dict() for rec in buf],
            "rng": [int(ver), list(internal), gauss],
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        buf, rng = self._ensure_lane(lane_id)
        buf.clear()
        buf.extend(PipelineRecord.from_dict(rec) for rec in state.get("buffer", []))
        raw_rng = state.get("rng")
        if raw_rng is not None:
            rng.setstate((int(raw_rng[0]), tuple(raw_rng[1]), raw_rng[2]))

    def clone_fresh(self) -> ShuffleOp:
        return ShuffleOp(
            buffer_size=self.buffer_size,
            seed=self.seed,
            flush_on_sentinel=self.flush_on_sentinel,
        )

    def describe(self) -> str:
        return f"shuffle(buffer_size={self.buffer_size}, seed={self.seed})"

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return max(1, num_owned_lanes) * self.buffer_size * 1024


@dataclass(slots=True)
class _EnsureBufferedItem:
    record: PipelineRecord
    contributions: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "contributions": {str(k): float(v) for k, v in self.contributions.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | _EnsureBufferedItem) -> _EnsureBufferedItem:
        if isinstance(data, _EnsureBufferedItem):
            return deepcopy(data)
        raw_contrib = data.get("contributions", {})
        return cls(
            record=PipelineRecord.from_dict(data["record"]),
            contributions={int(k): float(v) for k, v in raw_contrib.items()},
        )


def _extract_record_weight(record: PipelineRecord, weight_by: str | Callable[[Any], float]) -> float:
    if callable(weight_by):
        return max(1e-9, float(weight_by(record.payload)))
    if weight_by == "samples":
        return 1.0
    payload = record.payload
    if isinstance(payload, Mapping):
        if weight_by != "auto" and weight_by in payload:
            val = payload[weight_by]
            if isinstance(val, np.ndarray):
                return float(max(1, val.size))
            if hasattr(val, "__len__"):
                return float(max(1, len(val)))
            return float(val)
        if "attention_mask" in payload and isinstance(payload["attention_mask"], np.ndarray):
            return float(max(1, int(payload["attention_mask"].sum())))
        for key in ("input_ids", "tokens", "token_ids"):
            if key in payload:
                val = payload[key]
                if isinstance(val, np.ndarray):
                    return float(max(1, val.size))
                if hasattr(val, "__len__"):
                    return float(max(1, len(val)))
    elif isinstance(payload, np.ndarray):
        return float(max(1, payload.size))
    return 1.0


class EnsureMixtureOp(Operator):
    """Zephon-style online SWRR mixture-ratio correction buffer after filtering or packing.

    Buffers out-of-ratio records per lane up to ``max_buffer_size``, emitting immediately
    whenever SWRR's highest-deficit component is available and falling back to best-benefit
    emission when the buffer reaches capacity. Handles both single-component records and
    multi-component packed records carrying ``record.component_weights``.
    """

    def __init__(
        self,
        target_weights: Sequence[float] | Mapping[str | int, float],
        *,
        max_buffer_size: int = 4096,
        weight_by: Literal["auto", "samples", "tokens"] | str | Callable[[Any], float] = "auto",
    ) -> None:
        if max_buffer_size < 1:
            raise ValueError(f"max_buffer_size must be >= 1, got {max_buffer_size}")
        self._raw_target_weights = deepcopy(target_weights)
        self.max_buffer_size = int(max_buffer_size)
        self.weight_by = weight_by
        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = "ensure_mixture"

        self._target_by_id: dict[int, float] = {}
        self._order: list[int] = []
        self._resolve_targets(source_names=None)
        self._lane_states: dict[int, dict[str, Any]] = {}

    def _resolve_targets(self, source_names: Sequence[str] | None) -> None:
        raw = self._raw_target_weights
        name_to_id = {str(n): i for i, n in enumerate(source_names)} if source_names is not None else {}
        resolved: dict[int, float] = {}
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"ensure_mixture: weights must be finite and >= 0, got {v!r} for {k!r}")
                if isinstance(k, int) and not isinstance(k, bool):
                    cid = k
                elif str(k) in name_to_id:
                    cid = name_to_id[str(k)]
                elif source_names is None:
                    # Deferred until bind_source_names is called
                    return
                else:
                    raise KeyError(f"ensure_mixture: unknown source name {k!r} (known: {list(source_names)})")
                if fv > 0.0:
                    resolved[cid] = fv
        else:
            for idx, v in enumerate(raw):
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"ensure_mixture: weights must be finite and >= 0, got {v!r} at index {idx}")
                if fv > 0.0:
                    resolved[idx] = fv
        total = sum(resolved.values())
        if total <= 0.0:
            raise ValueError(f"ensure_mixture: target_weights must sum to > 0, got {raw!r}")
        self._target_by_id = {k: v / total for k, v in resolved.items()}
        self._order = sorted(self._target_by_id.keys())

    def bind_source_names(self, names: Sequence[str]) -> None:
        self._resolve_targets(source_names=names)

    def _ensure_lane(self, lane_id: int) -> dict[str, Any]:
        st = self._lane_states.get(lane_id)
        if st is not None:
            return st
        if not self._target_by_id:
            self._resolve_targets(source_names=None)
        if not self._target_by_id:
            raise RuntimeError(
                f"ensure_mixture: target_weights {self._raw_target_weights!r} uses string source names "
                "but bind_source_names() has not been called."
            )
        swrr: SmoothWeightedRoundRobin[int] = SmoothWeightedRoundRobin(self._target_by_id, order=self._order)
        st = {
            "swrr": swrr,
            "singles": defaultdict(deque),  # cid -> deque[_EnsureBufferedItem]
            "multis": deque(),  # deque[_EnsureBufferedItem]
            "buffered": 0,
        }
        self._lane_states[lane_id] = st
        return st

    def _contributions(self, record: PipelineRecord) -> dict[int, float]:
        if record.component_weights:
            if self.weight_by == "samples":
                total = sum(record.component_weights.values()) or 1.0
                return {int(k): float(v) / total for k, v in record.component_weights.items() if v > 0}
            return {int(k): float(v) for k, v in record.component_weights.items() if v > 0}
        w = _extract_record_weight(record, self.weight_by)
        return {int(record.source_id): w}

    def _available_components(self, st: dict[str, Any]) -> set[int]:
        avail = {cid for cid, dq in st["singles"].items() if dq}
        for item in st["multis"]:
            avail.update(item.contributions.keys())
        return avail

    def _pop_for_component(self, st: dict[str, Any], cid: int) -> _EnsureBufferedItem | None:
        dq: deque[_EnsureBufferedItem] = st["singles"].get(cid)
        if dq:
            item = dq.popleft()
            st["buffered"] -= 1
            return item
        multis: deque[_EnsureBufferedItem] = st["multis"]
        if not multis:
            return None
        deficits = st["swrr"].get_deficits()
        best_idx = -1
        best_score = -float("inf")
        for idx, item in enumerate(multis):
            if cid in item.contributions:
                score = sum(w * deficits.get(c, 0.0) for c, w in item.contributions.items())
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx >= 0:
            item = multis[best_idx]
            del multis[best_idx]
            st["buffered"] -= 1
            return item
        return None

    def _emit_ready(self, st: dict[str, Any], *, force_one: bool = False) -> list[PipelineRecord]:
        swrr: SmoothWeightedRoundRobin[int] = st["swrr"]
        emitted: list[PipelineRecord] = []

        # Emit while ideal SWRR target is immediately available
        while st["buffered"] > 0:
            ideal = swrr.peek()
            if ideal is None:
                break
            item = self._pop_for_component(st, ideal)
            if item is None:
                break
            swrr.record_multi(item.contributions)
            emitted.append(item.record)

        # If buffer reached max_buffer_size and ideal isn't available, force-emit best available
        if force_one and st["buffered"] >= self.max_buffer_size:
            avail = self._available_components(st)
            chosen = swrr.select(avail)
            item = self._pop_for_component(st, chosen) if chosen is not None else None
            if item is None:
                # Fallback to any buffered item (e.g., off-target component) in deterministic component order
                for cid in sorted(st["singles"].keys()):
                    dq = st["singles"][cid]
                    if dq:
                        item = dq.popleft()
                        st["buffered"] -= 1
                        break
                if item is None and st["multis"]:
                    item = st["multis"].popleft()
                    st["buffered"] -= 1
            if item is not None:
                swrr.record_multi(item.contributions)
                emitted.append(item.record)
        return emitted

    def _drain_lane(self, lane_id: int) -> list[PipelineRecord]:
        st = self._ensure_lane(lane_id)
        swrr: SmoothWeightedRoundRobin[int] = st["swrr"]
        out: list[PipelineRecord] = []
        while st["buffered"] > 0:
            avail = self._available_components(st)
            chosen = swrr.select(avail)
            item = self._pop_for_component(st, chosen) if chosen is not None else None
            if item is None:
                for cid in sorted(st["singles"].keys()):
                    if st["singles"][cid]:
                        item = st["singles"][cid].popleft()
                        st["buffered"] -= 1
                        break
            if item is None and st["multis"]:
                item = st["multis"].popleft()
                st["buffered"] -= 1
            if item is None:
                break
            swrr.record_multi(item.contributions)
            out.append(item.record)
        return out

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        st = self._ensure_lane(record.lane_id)
        contribs = self._contributions(record)
        item = _EnsureBufferedItem(record=record, contributions=contribs)
        if len(contribs) == 1:
            cid = next(iter(contribs))
            st["singles"][cid].append(item)
        else:
            st["multis"].append(item)
        st["buffered"] += 1
        return self._emit_ready(st, force_one=True)

    def on_flush(self, sentinel: FlushSentinel) -> Iterable[PipelineRecord]:
        return self._drain_lane(sentinel.lane_id)

    def on_lane_end(self, lane_id: int) -> Iterable[PipelineRecord]:
        return self._drain_lane(lane_id)

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        st = self._ensure_lane(lane_id)
        return {
            "swrr": st["swrr"].state_dict(),
            "singles": {str(k): [it.to_dict() for it in dq] for k, dq in st["singles"].items() if dq},
            "multis": [it.to_dict() for it in st["multis"]],
        }

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        st = self._ensure_lane(lane_id)
        st["swrr"].load_state_dict(state["swrr"])
        st["singles"] = defaultdict(deque)
        total = 0
        for k, items in state.get("singles", {}).items():
            dq = deque(_EnsureBufferedItem.from_dict(it) for it in items)
            st["singles"][int(k)] = dq
            total += len(dq)
        st["multis"] = deque(_EnsureBufferedItem.from_dict(it) for it in state.get("multis", []))
        total += len(st["multis"])
        st["buffered"] = total

    def clone_fresh(self) -> EnsureMixtureOp:
        cloned = EnsureMixtureOp(
            self._raw_target_weights,
            max_buffer_size=self.max_buffer_size,
            weight_by=self.weight_by,
        )
        cloned._target_by_id = dict(self._target_by_id)
        cloned._order = list(self._order)
        return cloned

    def describe(self) -> str:
        ratios = ", ".join(f"{k}:{v:.2f}" for k, v in sorted(self._target_by_id.items()))
        return (
            f"ensure_mixture(target=[{ratios}], max_buffer_size={self.max_buffer_size}, weight_by={self.weight_by!r})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return max(1, num_owned_lanes) * self.max_buffer_size * 512


_RAGGED_PRESERVE_KEYS = frozenset({"cu_seqlens", "cu_seqlens_q", "cu_seqlens_k"})
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1
_BOOL_SCALARS = (bool, np.bool_)
_INT_SCALARS = (int, np.integer)
_FLOAT_SCALARS = (float, np.floating)
_REAL_NUMERIC_SCALARS = (int, float, np.integer, np.floating)


def _collate_real_scalars(values: Sequence[Any], *, shape_source: Any | None = None) -> np.ndarray | None:
    """Collate real numeric scalars (int/float/NumPy real scalars, excluding bools) into a typed NumPy array.

    Returns ``None`` if any element is non-numeric (including ``bool``, ``complex``, ``str``, or ``None``)
    or if integer values cannot fit losslessly into ``int64`` / ``uint64`` (or ``float64`` when mixed with floats).
    """
    has_float = False
    min_int: int | None = None
    max_int: int | None = None
    for v in values:
        if isinstance(v, _BOOL_SCALARS):
            return None
        if isinstance(v, _FLOAT_SCALARS):
            has_float = True
        elif isinstance(v, _INT_SCALARS):
            iv = int(v)
            if min_int is None or iv < min_int:
                min_int = iv
            if max_int is None or iv > max_int:
                max_int = iv
        else:
            return None

    target = values if shape_source is None else shape_source
    if has_float:
        try:
            return np.asarray(target, dtype=np.float64)
        except OverflowError:
            return None
    if min_int is None or max_int is None:
        return None
    if min_int >= _I64_MIN and max_int <= _I64_MAX:
        return np.asarray(target, dtype=np.int64)
    if min_int >= 0 and max_int <= _U64_MAX:
        return np.asarray(target, dtype=np.uint64)
    return None


def default_collate(items: list[Any]) -> Any:
    """Fast NumPy / PyTorch / PyTree collation that preserves variable-length arrays (e.g. ``cu_seqlens``)."""
    if not items:
        return items
    first = items[0]

    if isinstance(first, Mapping):
        keys = first.keys()
        if all(isinstance(it, Mapping) and it.keys() == keys for it in items):
            return {
                k: ([it[k] for it in items] if k in _RAGGED_PRESERVE_KEYS else default_collate([it[k] for it in items]))
                for k in keys
            }
        return items

    if isinstance(first, np.ndarray):
        if all(isinstance(it, np.ndarray) and it.shape == first.shape and it.dtype == first.dtype for it in items):
            return np.stack(items, axis=0)
        # Gracefully keep ragged arrays (such as FlashAttention cu_seqlens) as a list
        return list(items)

    if _torch is not None and isinstance(first, _torch.Tensor):
        if all(isinstance(it, _torch.Tensor) and it.shape == first.shape and it.dtype == first.dtype for it in items):
            return _torch.stack(items, dim=0)
        return list(items)

    if isinstance(first, _BOOL_SCALARS):
        if all(isinstance(it, _BOOL_SCALARS) for it in items):
            return np.asarray(items, dtype=np.bool_)
        return list(items)

    if isinstance(first, _REAL_NUMERIC_SCALARS):
        collated = _collate_real_scalars(items)
        return collated if collated is not None else list(items)

    if isinstance(first, tuple):
        if all(isinstance(it, tuple) and len(it) == len(first) for it in items):
            return tuple(default_collate([it[i] for it in items]) for i in range(len(first)))
        return list(items)

    if isinstance(first, list):
        if first and all(isinstance(it, list) and len(it) == len(first) for it in items):
            first_elem = first[0]
            if isinstance(first_elem, _BOOL_SCALARS):
                if all(isinstance(elem, _BOOL_SCALARS) for it in items for elem in it):
                    return np.asarray(items, dtype=np.bool_)
                return list(items)
            if isinstance(first_elem, _REAL_NUMERIC_SCALARS):
                flat = [elem for it in items for elem in it]
                collated = _collate_real_scalars(flat, shape_source=items)
                if collated is not None:
                    return collated
        return list(items)

    return list(items)


class BatchOp(Operator):
    """Lane-aware batching operator with fast NumPy/PyTorch stacking and PyTree collation."""

    def __init__(
        self,
        batch_size: int,
        *,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.collate_fn = collate_fn or default_collate
        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = "batch"

        self._buffers: dict[int, list[PipelineRecord]] = {}

    def _collate_records(self, records: list[PipelineRecord]) -> PipelineRecord:
        payload = self.collate_fn([r.payload for r in records])
        last = records[-1]
        comp_weights: dict[int, float] | None = None
        if any(r.component_weights for r in records):
            agg: dict[int, float] = defaultdict(float)
            for r in records:
                if r.component_weights:
                    for cid, w in r.component_weights.items():
                        agg[cid] += w
                else:
                    agg[r.source_id] += 1.0
            comp_weights = dict(agg)
        return PipelineRecord(
            payload=payload,
            lane_id=last.lane_id,
            seq_id=last.seq_id,
            source_id=last.source_id,
            source_name=last.source_name,
            chunk_id=last.chunk_id,
            item_id=last.item_id,
            component_weights=comp_weights,
            source_cursor_after=last.source_cursor_after,
        )

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        buf = self._buffers.setdefault(record.lane_id, [])
        buf.append(record)
        if len(buf) >= self.batch_size:
            batch_recs = buf[: self.batch_size]
            del buf[: self.batch_size]
            return (self._collate_records(batch_recs),)
        return ()

    def on_lane_end(self, lane_id: int) -> Iterable[PipelineRecord]:
        buf = self._buffers.get(lane_id)
        if not buf:
            return ()
        if self.drop_last:
            buf.clear()
            return ()
        recs = list(buf)
        buf.clear()
        return (self._collate_records(recs),)

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        return {"buffer": [rec.to_dict() for rec in self._buffers.get(lane_id, [])]}

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        self._buffers[lane_id] = [PipelineRecord.from_dict(rec) for rec in state.get("buffer", [])]

    def clone_fresh(self) -> BatchOp:
        return BatchOp(
            batch_size=self.batch_size,
            drop_last=self.drop_last,
            collate_fn=self.collate_fn,
        )

    def describe(self) -> str:
        return f"batch(batch_size={self.batch_size}, drop_last={self.drop_last})"

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        return max(1, num_owned_lanes) * self.batch_size * 8192
