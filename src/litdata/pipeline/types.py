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

"""Lightweight record and control sentinel types flowing through ``litdata.pipeline``."""

from __future__ import annotations

import base64
import math
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

_NDARRAY_MARKER = "__litdata_ndarray__"
_TENSOR_MARKER = "__litdata_torch_tensor__"
_FLOAT_MARKER = "__litdata_float__"


def _encode_float(val: float) -> Any:
    if math.isfinite(val):
        return val
    if math.isnan(val):
        return {_FLOAT_MARKER: "nan"}
    return {_FLOAT_MARKER: "inf" if val > 0.0 else "-inf"}


def encode_checkpoint_value(value: Any) -> Any:
    """Recursively convert NumPy arrays/scalars, PyTorch tensors, and non-finite floats into strict-JSON dicts."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return _encode_float(value)
    if isinstance(value, np.ndarray):
        kind = value.dtype.kind
        if kind in ("b", "i", "u", "f", "U", "S"):
            if kind == "S" or (kind == "f" and value.size > 0 and not bool(np.isfinite(value).all())):
                raw_bytes = np.ascontiguousarray(value).tobytes()
                return {
                    _NDARRAY_MARKER: True,
                    "dtype": value.dtype.str,
                    "shape": list(value.shape),
                    "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
                }
            return {
                _NDARRAY_MARKER: True,
                "dtype": value.dtype.str,
                "shape": list(value.shape),
                "data": value.tolist(),
            }
        return deepcopy(value)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        if not value.is_complex() and not value.is_sparse and not value.is_quantized:
            t_cpu = value.detach().cpu().contiguous()
            dtype_name = str(t_cpu.dtype).removeprefix("torch.")
            if t_cpu.is_floating_point() and t_cpu.numel() > 0 and not bool(torch_mod.isfinite(t_cpu).all()):
                raw_bytes = t_cpu.reshape(-1).view(torch_mod.uint8).numpy().tobytes()
                return {
                    _TENSOR_MARKER: True,
                    "dtype": dtype_name,
                    "shape": list(t_cpu.shape),
                    "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
                }
            return {
                _TENSOR_MARKER: True,
                "dtype": dtype_name,
                "shape": list(t_cpu.shape),
                "data": t_cpu.tolist(),
            }
        return deepcopy(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _encode_float(float(value))
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, dict):
        return {k: encode_checkpoint_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [encode_checkpoint_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(encode_checkpoint_value(v) for v in value)
    return deepcopy(value)


def decode_checkpoint_value(value: Any) -> Any:
    """Inverse of :func:`encode_checkpoint_value`."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Mapping):
        if len(value) == 1 and _FLOAT_MARKER in value:
            tag = value[_FLOAT_MARKER]
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
        if value.get(_NDARRAY_MARKER) is True and "dtype" in value and "shape" in value:
            shape = tuple(int(d) for d in value["shape"])
            dtype = np.dtype(value["dtype"])
            if "data_b64" in value:
                raw = base64.b64decode(str(value["data_b64"]))
                return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
            if "data" in value:
                return np.asarray(value["data"], dtype=dtype).reshape(shape)
        if value.get(_TENSOR_MARKER) is True and "dtype" in value and "shape" in value:
            import torch

            dtype_name = str(value["dtype"]).removeprefix("torch.")
            dtype_obj = getattr(torch, dtype_name, None)
            if not isinstance(dtype_obj, torch.dtype):
                raise ValueError(f"Unsupported checkpoint torch dtype: {value['dtype']!r}")
            shape = tuple(int(d) for d in value["shape"])
            if "data_b64" in value:
                raw = base64.b64decode(str(value["data_b64"]))
                if not raw:
                    return torch.empty(shape, dtype=dtype_obj)
                return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype_obj).reshape(shape).clone()
            if "data" in value:
                return torch.tensor(value["data"], dtype=dtype_obj).reshape(shape)
        return {k: decode_checkpoint_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_checkpoint_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(decode_checkpoint_value(v) for v in value)
    return deepcopy(value)


@dataclass(slots=True)
class PipelineRecord:
    """One data record travelling through a pipeline, carrying lane & lineage metadata.

    Attributes:
        payload: User-facing record payload (dict, array, tensor, text, etc.).
        lane_id: Fixed logical lane ID that owns this record.
        seq_id: Monotonic per-lane sequence number for deterministic reordering.
        source_id: Component dataset index in a mixture (0 for single-source pipelines).
        source_name: Human-readable component dataset name.
        chunk_id: Source chunk identifier (used for periodic flush boundaries).
        item_id: Source item identifier within the chunk.
        component_weights: Optional per-component token/sample contributions for packed
            multi-component records (consumed by :class:`EnsureMixtureOp`).
        source_cursor_after: Optional O(1) source cursor snapshot immediately after this
            record was drawn, enabling exact checkpoint boundaries under parallel lookahead.
    """

    payload: Any
    lane_id: int
    seq_id: int = 0
    source_id: int = 0
    source_name: str = "default"
    chunk_id: int = 0
    item_id: int = 0
    component_weights: dict[int, float] | None = None
    source_cursor_after: dict[str, Any] | None = None

    def replace_payload(
        self,
        new_payload: Any,
        *,
        component_weights: dict[int, float] | None = None,
    ) -> PipelineRecord:
        return PipelineRecord(
            payload=new_payload,
            lane_id=self.lane_id,
            seq_id=self.seq_id,
            source_id=self.source_id,
            source_name=self.source_name,
            chunk_id=self.chunk_id,
            item_id=self.item_id,
            component_weights=self.component_weights if component_weights is None else component_weights,
            source_cursor_after=self.source_cursor_after,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON- and ``torch.load(..., weights_only=True)``-safe dict."""
        return {
            "payload": encode_checkpoint_value(self.payload),
            "lane_id": int(self.lane_id),
            "seq_id": int(self.seq_id),
            "source_id": int(self.source_id),
            "source_name": str(self.source_name),
            "chunk_id": int(self.chunk_id),
            "item_id": int(self.item_id),
            "component_weights": (
                {str(k): float(v) for k, v in self.component_weights.items()}
                if self.component_weights is not None
                else None
            ),
            "source_cursor_after": deepcopy(self.source_cursor_after),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | PipelineRecord) -> PipelineRecord:
        """Deserialize from :meth:`to_dict` output (also accepts legacy :class:`PipelineRecord` instances)."""
        if isinstance(data, PipelineRecord):
            return deepcopy(data)
        raw_cw = data.get("component_weights")
        cw = {int(k): float(v) for k, v in raw_cw.items()} if isinstance(raw_cw, Mapping) else None
        raw_cursor = data.get("source_cursor_after")
        return cls(
            payload=decode_checkpoint_value(data.get("payload")),
            lane_id=int(data["lane_id"]),
            seq_id=int(data.get("seq_id", 0)),
            source_id=int(data.get("source_id", 0)),
            source_name=str(data.get("source_name", "default")),
            chunk_id=int(data.get("chunk_id", 0)),
            item_id=int(data.get("item_id", 0)),
            component_weights=cw,
            source_cursor_after=deepcopy(dict(raw_cursor)) if isinstance(raw_cursor, Mapping) else None,
        )


@dataclass(slots=True)
class FlushSentinel:
    """Periodic per-lane flush marker emitted every ``flush_every_k_chunks`` chunks."""

    lane_id: int
    chunk_round: int
    reason: str = "periodic"
    source_cursor_after: dict[str, Any] | None = None


@dataclass(slots=True)
class LaneEndSentinel:
    """End-of-epoch sentinel indicating a logical lane has no more records."""

    lane_id: int
    source_cursor_after: dict[str, Any] | None = None


@dataclass(slots=True)
class CursorAdvance:
    """Internal marker recording that a filtered-out record advanced its lane's source cursor."""

    lane_id: int
    source_cursor_after: dict[str, Any] | None = None
