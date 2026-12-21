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

"""Online n->m sequence and bin packing operator for pretraining and SFT."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from litdata._rust import get_rust_module
from litdata.pipeline.operators import Operator
from litdata.pipeline.types import (
    FlushSentinel,
    PipelineRecord,
    decode_checkpoint_value,
    encode_checkpoint_value,
)

PackingStrategy = Literal["wrap", "first_fit", "best_fit"]
PackingHomogeneity = Literal["none", "full"]


def _extract_token_array(payload: Any, token_field: str) -> np.ndarray:
    """Extract a 1D int64 numpy array of token IDs from a record payload."""
    if isinstance(payload, Mapping):
        if token_field not in payload:
            raise KeyError(
                f"pack: token field {token_field!r} missing from record payload (keys: {list(payload.keys())})"
            )
        raw = payload[token_field]
    else:
        raw = payload

    if isinstance(raw, np.ndarray):
        arr = raw.astype(np.int64, copy=False).reshape(-1)
    elif hasattr(raw, "detach") and hasattr(raw, "cpu"):  # torch.Tensor
        arr = raw.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    else:
        arr = np.asarray(raw, dtype=np.int64).reshape(-1)
    return arr


@dataclass(slots=True)
class _PackSegment:
    """One document slice or whole document placed inside an open packing bin."""

    tokens: np.ndarray
    source_id: int
    payload: Any = None

    def to_state(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens.tolist(),
            "source_id": int(self.source_id),
            "payload": encode_checkpoint_value(self.payload),
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> _PackSegment:
        return cls(
            tokens=np.asarray(data["tokens"], dtype=np.int64),
            source_id=int(data["source_id"]),
            payload=decode_checkpoint_value(data.get("payload")),
        )


def _record_to_meta(lr: PipelineRecord | None) -> dict[str, Any] | None:
    if lr is None:
        return None
    return {
        "lane_id": int(lr.lane_id),
        "seq_id": int(lr.seq_id),
        "source_id": int(lr.source_id),
        "source_name": lr.source_name,
        "chunk_id": int(lr.chunk_id),
        "item_id": int(lr.item_id),
        "source_cursor_after": deepcopy(lr.source_cursor_after),
    }


def _meta_to_record(meta: Mapping[str, Any] | None) -> PipelineRecord | None:
    if not isinstance(meta, Mapping):
        return None
    return PipelineRecord(
        payload=None,
        lane_id=int(meta["lane_id"]),
        seq_id=int(meta["seq_id"]),
        source_id=int(meta["source_id"]),
        source_name=str(meta["source_name"]),
        chunk_id=int(meta["chunk_id"]),
        item_id=int(meta["item_id"]),
        source_cursor_after=deepcopy(meta.get("source_cursor_after")),
    )


@dataclass(slots=True)
class _OpenBin:
    """One partially filled sequence bin."""

    segments: list[_PackSegment] = field(default_factory=list)
    length: int = 0
    last_record: PipelineRecord | None = None

    def add(self, seg: _PackSegment, record: PipelineRecord | None = None) -> None:
        self.segments.append(seg)
        self.length += len(seg.tokens)
        if record is not None:
            self.last_record = record

    def to_state(self) -> dict[str, Any]:
        return {
            "segments": [s.to_state() for s in self.segments],
            "length": int(self.length),
            "last_record_meta": _record_to_meta(self.last_record),
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> _OpenBin:
        last_rec: PipelineRecord | None = _meta_to_record(data.get("last_record_meta"))
        if last_rec is None and data.get("last_record") is not None:
            last_rec = deepcopy(data.get("last_record"))
        return cls(
            segments=[_PackSegment.from_state(s) for s in data.get("segments", [])],
            length=int(data.get("length", 0)),
            last_record=last_rec,
        )


def _unpack_rust_batch(
    raw: Mapping[str, Any],
    *,
    include_source_ids: bool = False,
    readonly: bool = False,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, Any, Any, Any]:
    """Unpack contiguous NumPy views from ``RustSequencePacker.push_batch()``."""
    n_out = int(raw["num_emitted"])
    sl = int(raw["seq_len"])
    input_ids = np.frombuffer(raw["input_ids_buf"], dtype=np.int64).reshape(n_out, sl)
    position_ids = np.frombuffer(raw["position_ids_buf"], dtype=np.int64).reshape(n_out, sl)
    attention_mask = np.frombuffer(raw["attention_mask_buf"], dtype=np.bool_).reshape(n_out, sl)
    out_source_ids = (
        np.frombuffer(raw["source_ids_buf"], dtype=np.int64).reshape(n_out, sl) if include_source_ids else None
    )
    cu_flat = np.frombuffer(raw["cu_seqlens_buf"], dtype=np.int32)
    if readonly:
        input_ids.flags.writeable = False
        position_ids.flags.writeable = False
        attention_mask.flags.writeable = False
        cu_flat.flags.writeable = False
        if out_source_ids is not None:
            out_source_ids.flags.writeable = False
    return (
        n_out,
        input_ids,
        position_ids,
        attention_mask,
        out_source_ids,
        cu_flat,
        raw["cu_seqlens_lens"],
        raw["num_docs"],
        raw["component_weights"],
    )


def _to_int64_1d(raw: Any) -> np.ndarray:
    """Convert a 1D numpy array, torch.Tensor (CPU/CUDA), or integer sequence to contiguous int64."""
    if isinstance(raw, np.ndarray):
        return np.ascontiguousarray(raw, dtype=np.int64).reshape(-1)
    if hasattr(raw, "detach") and hasattr(raw, "cpu"):  # torch.Tensor
        return np.ascontiguousarray(raw.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
    return np.ascontiguousarray(raw, dtype=np.int64).reshape(-1)


def _decode_rust_packed_entry(entry: Mapping[str, Any], *, include_source_ids: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "input_ids": np.frombuffer(entry["input_ids_buf"], dtype=np.int64),
        "position_ids": np.frombuffer(entry["position_ids_buf"], dtype=np.int64),
        "cu_seqlens": np.frombuffer(entry["cu_seqlens_buf"], dtype=np.int32),
        "attention_mask": np.frombuffer(entry["attention_mask_buf"], dtype=np.bool_),
        "num_docs": int(entry["num_docs"]),
    }
    if include_source_ids:
        out["source_ids"] = np.frombuffer(entry["source_ids_buf"], dtype=np.int64)
        out["component_weights"] = dict(entry["component_weights"])
    return out


class SequencePacker:
    """High-throughput online sequence packer (`wrap`, `first_fit`, `best_fit`) with optional Rust acceleration.

    Supports single-document :meth:`push` and GIL-free vectorized :meth:`push_batch`,
    plus checkpointing (:meth:`to_state` / :meth:`from_state`) that is 100% cross-compatible
    between pure Python (`LITDATA_USE_RUST=0`) and Rust (`LITDATA_USE_RUST=1`).
    """

    def __init__(
        self,
        max_seq_len: int,
        *,
        strategy: PackingStrategy = "wrap",
        homogeneity: PackingHomogeneity = "none",
        eos_token_id: int | None = None,
        pad_token_id: int = 0,
        num_bins: int = 16,
        drop_remainder: bool = False,
        truncate_long: bool = False,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        if strategy not in ("wrap", "first_fit", "best_fit"):
            raise ValueError(f"strategy must be 'wrap', 'first_fit', or 'best_fit'; got {strategy!r}")
        if num_bins < 1:
            raise ValueError(f"num_bins must be >= 1, got {num_bins}")
        if homogeneity not in ("none", "full"):
            raise ValueError(f"homogeneity must be 'none' or 'full'; got {homogeneity!r}")

        self.max_seq_len = int(max_seq_len)
        self.strategy: PackingStrategy = strategy
        self.homogeneity: PackingHomogeneity = homogeneity
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None
        self.pad_token_id = int(pad_token_id)
        self.num_bins = int(num_bins)
        self.drop_remainder = bool(drop_remainder)
        self.truncate_long = bool(truncate_long)

        rs = get_rust_module()
        if rs is not None:
            self._rust: Any = rs.RustSequencePacker(
                self.max_seq_len,
                strategy=self.strategy,
                pad_token_id=self.pad_token_id,
                eos_token_id=self.eos_token_id,
                num_bins=self.num_bins,
                drop_remainder=self.drop_remainder,
                truncate_long=self.truncate_long,
                homogeneity=self.homogeneity,
            )
            self._bins: dict[int, dict[Any, list[_OpenBin]]] = {}
        else:
            self._rust = None
            self._bins = defaultdict(lambda: defaultdict(list))
        self._pos_template = np.arange(self.max_seq_len, dtype=np.int64)

    def _finalize_py_bin(self, b: _OpenBin) -> dict[str, Any]:
        input_ids = np.full(self.max_seq_len, self.pad_token_id, dtype=np.int64)
        position_ids = np.zeros(self.max_seq_len, dtype=np.int64)
        attention_mask = np.zeros(self.max_seq_len, dtype=np.bool_)
        source_ids = np.full(self.max_seq_len, -1, dtype=np.int64)
        cu_seqlens = np.empty(len(b.segments) + 1, dtype=np.int32)
        cu_seqlens[0] = 0
        comp_weights: dict[int, float] = defaultdict(float)

        offset = 0
        for idx, seg in enumerate(b.segments):
            seg_len = len(seg.tokens)
            end = offset + seg_len
            input_ids[offset:end] = seg.tokens
            position_ids[offset:end] = self._pos_template[:seg_len]
            attention_mask[offset:end] = True
            source_ids[offset:end] = seg.source_id
            comp_weights[seg.source_id] += float(seg_len)
            offset = end
            cu_seqlens[idx + 1] = offset

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "cu_seqlens": cu_seqlens,
            "attention_mask": attention_mask,
            "source_ids": source_ids,
            "num_docs": len(b.segments),
            "component_weights": dict(comp_weights),
        }

    def push(
        self,
        tokens: Any,
        *,
        source_id: int = 0,
        lane_id: int = 0,
    ) -> list[dict[str, Any]]:
        """Push one document's token sequence and return any completed packed blocks."""
        arr = _to_int64_1d(tokens)
        if arr.size == 0:
            return []

        if self._rust is not None:
            raw_list = self._rust.push(arr, lane_id=int(lane_id), source_id=int(source_id), tag=0)
            return [_decode_rust_packed_entry(e, include_source_ids=True) for e in raw_list]

        if self.eos_token_id is not None:
            arr = np.concatenate([arr, np.array([self.eos_token_id], dtype=np.int64)])

        domain: Any = int(source_id) if self.homogeneity == "full" else None
        emitted: list[dict[str, Any]] = []
        if self.strategy == "wrap":
            domain_bins = self._bins[lane_id][domain]
            if not domain_bins:
                domain_bins.append(_OpenBin())
            cur = domain_bins[0]
            pos = 0
            n = len(arr)
            while pos < n:
                space = self.max_seq_len - cur.length
                take = min(space, n - pos)
                cur.add(_PackSegment(tokens=arr[pos : pos + take].copy(), source_id=int(source_id)))
                pos += take
                if cur.length >= self.max_seq_len:
                    emitted.append(self._finalize_py_bin(cur))
                    cur = _OpenBin()
                    domain_bins[0] = cur
            if cur.length == 0:
                domain_bins.clear()
            return emitted

        n = len(arr)
        if n > self.max_seq_len:
            if not self.truncate_long:
                return []
            arr = arr[: self.max_seq_len]
            n = self.max_seq_len

        bins = self._bins[lane_id][domain]
        seg = _PackSegment(tokens=arr.copy(), source_id=int(source_id))
        target_idx = -1
        if self.strategy == "first_fit":
            for idx, b in enumerate(bins):
                if b.length + n <= self.max_seq_len:
                    target_idx = idx
                    break
        else:
            best_rem = self.max_seq_len + 1
            for idx, b in enumerate(bins):
                rem = self.max_seq_len - (b.length + n)
                if 0 <= rem < best_rem:
                    best_rem = rem
                    target_idx = idx

        if target_idx >= 0:
            chosen = bins[target_idx]
            chosen.add(seg)
            if chosen.length == self.max_seq_len:
                emitted.append(self._finalize_py_bin(bins.pop(target_idx)))
            return emitted

        if len(bins) >= self.num_bins:
            evict_idx = max(range(len(bins)), key=lambda i: (bins[i].length, -i))
            emitted.append(self._finalize_py_bin(bins.pop(evict_idx)))

        new_bin = _OpenBin()
        new_bin.add(seg)
        if new_bin.length == self.max_seq_len:
            emitted.append(self._finalize_py_bin(new_bin))
        else:
            bins.append(new_bin)
        return emitted

    def push_batch(
        self,
        docs: Sequence[np.ndarray | Sequence[int]] | tuple[np.ndarray, np.ndarray],
        *,
        source_ids: Sequence[int] | np.ndarray | None = None,
        lane_ids: Sequence[int] | np.ndarray | None = None,
        return_contiguous: bool = False,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Push a batch of documents.

        ``docs`` may be either a sequence of 1D token arrays/lists OR a pre-concatenated
        ``(tokens_concat, doc_offsets)`` pair of contiguous ``int64`` arrays for zero-copy
        GIL-free Rust batch packing.
        """
        if self._rust is not None:
            if (
                isinstance(docs, tuple)
                and len(docs) == 2
                and (isinstance(docs[0], np.ndarray) or hasattr(docs[0], "detach"))
                and (isinstance(docs[1], np.ndarray) or hasattr(docs[1], "detach"))
            ):
                tokens_concat = _to_int64_1d(docs[0])
                doc_offsets = _to_int64_1d(docs[1])
            else:
                seq_docs = [_to_int64_1d(d) for d in docs]
                offsets = np.empty(len(seq_docs) + 1, dtype=np.int64)
                offsets[0] = 0
                for i, d in enumerate(seq_docs):
                    offsets[i + 1] = offsets[i] + d.size
                tokens_concat = np.concatenate(seq_docs) if seq_docs else np.empty(0, dtype=np.int64)
                doc_offsets = offsets

            sids = _to_int64_1d(source_ids) if source_ids is not None else None
            lids = _to_int64_1d(lane_ids) if lane_ids is not None else None

            raw = self._rust.push_batch(tokens_concat, doc_offsets, source_ids=sids, lane_ids=lids)
            (
                n_out,
                input_ids,
                position_ids,
                attention_mask,
                out_source_ids,
                cu_flat,
                cu_lens,
                num_docs_list,
                weights_list,
            ) = _unpack_rust_batch(raw, include_source_ids=True, readonly=False)
            assert out_source_ids is not None

            if return_contiguous:
                cu_list: list[np.ndarray] = []
                pos = 0
                for cl in cu_lens:
                    cu_list.append(cu_flat[pos : pos + cl])
                    pos += cl
                return {
                    "input_ids": input_ids,
                    "position_ids": position_ids,
                    "attention_mask": attention_mask,
                    "source_ids": out_source_ids,
                    "cu_seqlens": cu_list,
                    "num_docs": num_docs_list,
                    "component_weights": weights_list,
                }

            out_list: list[dict[str, Any]] = []
            pos = 0
            for i in range(n_out):
                cl = cu_lens[i]
                out_list.append(
                    {
                        "input_ids": input_ids[i],
                        "position_ids": position_ids[i],
                        "cu_seqlens": cu_flat[pos : pos + cl],
                        "attention_mask": attention_mask[i],
                        "source_ids": out_source_ids[i],
                        "num_docs": num_docs_list[i],
                        "component_weights": weights_list[i],
                    }
                )
                pos += cl
            return out_list

        # Pure-Python fallback
        if (
            isinstance(docs, tuple)
            and len(docs) == 2
            and (isinstance(docs[0], np.ndarray) or hasattr(docs[0], "detach"))
            and (isinstance(docs[1], np.ndarray) or hasattr(docs[1], "detach"))
        ):
            tokens_concat = _to_int64_1d(docs[0])
            doc_offsets = _to_int64_1d(docs[1])
            if doc_offsets.size > 0:
                if int(doc_offsets[0]) < 0 or int(doc_offsets[0]) > tokens_concat.size:
                    raise ValueError(f"invalid doc_offsets[0]={int(doc_offsets[0])}")
                for i in range(doc_offsets.size - 1):
                    lo, hi = int(doc_offsets[i]), int(doc_offsets[i + 1])
                    if lo < 0 or lo > hi or hi > tokens_concat.size:
                        raise ValueError(
                            f"invalid doc_offsets slice [{lo}..{hi}] for tokens_concat len {tokens_concat.size}"
                        )
            n_docs = max(0, doc_offsets.size - 1)
            doc_iter: Sequence[Any] = [
                tokens_concat[int(doc_offsets[i]) : int(doc_offsets[i + 1])] for i in range(n_docs)
            ]
        else:
            doc_iter = docs
            n_docs = len(doc_iter)

        if source_ids is not None and len(source_ids) != n_docs:
            raise ValueError(f"source_ids length ({len(source_ids)}) != num_docs ({n_docs})")
        if lane_ids is not None and len(lane_ids) != n_docs:
            raise ValueError(f"lane_ids length ({len(lane_ids)}) != num_docs ({n_docs})")

        emitted: list[dict[str, Any]] = []
        for i, d in enumerate(doc_iter):
            sid = int(source_ids[i]) if source_ids is not None else 0
            lid = int(lane_ids[i]) if lane_ids is not None else 0
            emitted.extend(self.push(d, source_id=sid, lane_id=lid))

        if not return_contiguous:
            return emitted
        n_out = len(emitted)
        if n_out == 0:
            return {
                "input_ids": np.empty((0, self.max_seq_len), dtype=np.int64),
                "position_ids": np.empty((0, self.max_seq_len), dtype=np.int64),
                "attention_mask": np.empty((0, self.max_seq_len), dtype=np.bool_),
                "source_ids": np.empty((0, self.max_seq_len), dtype=np.int64),
                "cu_seqlens": [],
                "num_docs": [],
                "component_weights": [],
            }
        return {
            "input_ids": np.stack([e["input_ids"] for e in emitted]),
            "position_ids": np.stack([e["position_ids"] for e in emitted]),
            "attention_mask": np.stack([e["attention_mask"] for e in emitted]),
            "source_ids": np.stack([e["source_ids"] for e in emitted]),
            "cu_seqlens": [e["cu_seqlens"] for e in emitted],
            "num_docs": [e["num_docs"] for e in emitted],
            "component_weights": [e["component_weights"] for e in emitted],
        }

    def flush(self, lane_id: int = 0, *, is_lane_end: bool = True) -> list[dict[str, Any]]:
        if self._rust is not None:
            raw_list = self._rust.flush_lane(int(lane_id), is_lane_end=bool(is_lane_end))
            return [_decode_rust_packed_entry(e, include_source_ids=True) for e in raw_list]

        domain_map = self._bins.get(lane_id)
        if not domain_map:
            return []
        emitted: list[dict[str, Any]] = []
        domain_keys = sorted(domain_map.keys(), key=lambda x: -1 if x is None else int(x))
        for domain in domain_keys:
            bins = domain_map[domain]
            kept: list[_OpenBin] = []
            for b in bins:
                if b.length <= 0:
                    continue
                if self.drop_remainder and b.length < self.max_seq_len:
                    if not is_lane_end and self.strategy == "wrap":
                        kept.append(b)
                    continue
                emitted.append(self._finalize_py_bin(b))
            bins.clear()
            if kept:
                bins.extend(kept)
        if is_lane_end:
            domain_map.clear()
        return emitted

    def to_state(self, lane_id: int = 0) -> dict[str, Any]:
        """Export lane state in a backend-agnostic format (Python <-> Rust cross-compatible)."""
        if self._rust is not None:
            raw = self._rust.to_state(int(lane_id))
            cleaned: dict[str, list[dict[str, Any]]] = {}
            for key, bin_list in raw["domains"].items():
                cleaned[key] = [
                    {
                        "segments": b["segments"],
                        "length": int(b["length"]),
                        "last_record_meta": None,
                    }
                    for b in bin_list
                ]
            return {"domains": cleaned}

        domain_map = self._bins.get(lane_id, {})
        serialized: dict[str, list[dict[str, Any]]] = {}
        for domain, bins in domain_map.items():
            key = "__none__" if domain is None else str(domain)
            serialized[key] = [b.to_state() for b in bins if b.length > 0]
        return {"domains": serialized}

    def from_state(self, state: Mapping[str, Any], *, lane_id: int = 0) -> None:
        """Restore lane state produced by either Python or Rust :meth:`to_state`."""
        if self._rust is not None:
            self._rust.from_state(state, lane_id=int(lane_id))
            return

        domain_map: dict[Any, list[_OpenBin]] = defaultdict(list)
        for key, raw_bins in state.get("domains", {}).items():
            domain: Any = None if key == "__none__" else int(key)
            restored_bins: list[_OpenBin] = []
            for raw_b in raw_bins:
                b = _OpenBin.from_state(raw_b)
                computed_len = sum(len(s.tokens) for s in b.segments)
                if computed_len == 0:
                    continue
                if computed_len >= self.max_seq_len:
                    raise ValueError(
                        f"restored open bin length ({computed_len}) must be < max_seq_len ({self.max_seq_len})"
                    )
                b.length = computed_len
                restored_bins.append(b)
            if restored_bins:
                domain_map[domain] = restored_bins
        self._bins[lane_id] = domain_map


class PackOp(Operator):
    """Online lane-aware n->m sequence and bin packing operator.

    Strategies:
        - ``"wrap"``: packs a continuous token stream into exact ``seq_len`` blocks,
          splitting documents across boundaries for maximum token utilization.
        - ``"first_fit"``: bin packing keeping every document intact; places each
          document into the first open bin with sufficient remaining capacity.
        - ``"best_fit"``: bin packing keeping every document intact; places each
          document into the tightest-fitting open bin (minimum remaining space).

    When ``flat=True`` (FlashAttention / varlen ready), emits dicts containing:
        - ``input_ids``: ``np.ndarray[int64]`` of shape ``(seq_len,)``
        - ``position_ids``: ``np.ndarray[int64]`` of shape ``(seq_len,)``, resetting
          to ``0`` at every document boundary (``0`` on padding positions)
        - ``cu_seqlens``: ``np.ndarray[int32]`` of shape ``(num_docs + 1,)``
        - ``attention_mask``: ``np.ndarray[bool_]`` of shape ``(seq_len,)``
        - ``num_docs``: ``int`` number of document segments packed in this sequence

    Honors per-lane :class:`FlushSentinel` boundaries (every ``flush_every_k_chunks``
    chunks) so open packer buffers remain strictly bounded and elastically deterministic.
    """

    def __init__(
        self,
        seq_len: int,
        *,
        strategy: PackingStrategy = "wrap",
        flat: bool = True,
        pad_token_id: int = 0,
        flush_every_k_chunks: int = 8,
        field: str = "input_ids",
        num_bins: int = 16,
        drop_remainder: bool = False,
        truncate_long: bool = False,
        homogeneity: PackingHomogeneity = "none",
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if strategy not in ("wrap", "first_fit", "best_fit"):
            raise ValueError(f"strategy must be 'wrap', 'first_fit', or 'best_fit'; got {strategy!r}")
        if num_bins < 1:
            raise ValueError(f"num_bins must be >= 1, got {num_bins}")
        if homogeneity not in ("none", "full"):
            raise ValueError(f"homogeneity must be 'none' or 'full'; got {homogeneity!r}")

        self.seq_len = int(seq_len)
        self.strategy: PackingStrategy = strategy
        self.flat = bool(flat)
        self.pad_token_id = int(pad_token_id)
        self.flush_every_k_chunks = max(0, int(flush_every_k_chunks))
        self.field = str(field)
        self.num_bins = int(num_bins)
        self.drop_remainder = bool(drop_remainder)
        self.truncate_long = bool(truncate_long)
        self.homogeneity: PackingHomogeneity = homogeneity

        self.is_stateless = False
        self.parallelism = 1
        self.ordered = True
        self.name = f"pack({strategy})"

        rs = get_rust_module() if self.flat else None
        if rs is not None:
            self._rust_packer: Any = rs.RustSequencePacker(
                self.seq_len,
                strategy=self.strategy,
                pad_token_id=self.pad_token_id,
                eos_token_id=None,
                num_bins=self.num_bins,
                drop_remainder=self.drop_remainder,
                truncate_long=self.truncate_long,
                homogeneity=self.homogeneity,
            )
            self._rust_tag_seq: int = 1
            self._rust_records: dict[int, PipelineRecord] = {}
            self._bins: dict[int, dict[Any, list[_OpenBin]]] = {}
        else:
            self._rust_packer = None
            self._rust_tag_seq = 1
            self._rust_records = {}
            # Keyed by lane_id -> domain -> list[_OpenBin]
            # For strategy == "wrap", each (lane_id, domain) holds at most 1 open bin.
            self._bins = defaultdict(lambda: defaultdict(list))
        self._pos_template = np.arange(self.seq_len, dtype=np.int64)

    def _domain_key(self, record: PipelineRecord) -> Any:
        return int(record.source_id) if self.homogeneity == "full" else None

    def _rust_entries_to_records(self, raw_entries: list[dict[str, Any]], lane_id: int) -> list[PipelineRecord]:
        emitted: list[PipelineRecord] = []
        for entry in raw_entries:
            tag = int(entry["last_tag"])
            last = self._rust_records.get(tag)
            assert last is not None, f"Missing record metadata for packer tag {tag}"
            payload = _decode_rust_packed_entry(entry, include_source_ids=False)
            emitted.append(
                PipelineRecord(
                    payload=payload,
                    lane_id=lane_id,
                    seq_id=last.seq_id,
                    source_id=last.source_id,
                    source_name=last.source_name,
                    chunk_id=last.chunk_id,
                    item_id=last.item_id,
                    component_weights=dict(entry["component_weights"]),
                    source_cursor_after=last.source_cursor_after,
                )
            )
        # Keep _rust_records strictly bounded to active open bins.
        if len(self._rust_records) > max(256, self.num_bins * 8):
            live = set(self._rust_packer.active_tags())
            self._rust_records = {k: v for k, v in self._rust_records.items() if k in live}
        return emitted

    def _finalize_bin(self, b: _OpenBin, lane_id: int) -> PipelineRecord:
        assert b.segments
        assert b.last_record is not None

        comp_weights: dict[int, float] = defaultdict(float)
        for seg in b.segments:
            comp_weights[seg.source_id] += float(len(seg.tokens))

        if self.flat:
            input_ids = np.full(self.seq_len, self.pad_token_id, dtype=np.int64)
            position_ids = np.zeros(self.seq_len, dtype=np.int64)
            attention_mask = np.zeros(self.seq_len, dtype=np.bool_)
            cu_seqlens = np.empty(len(b.segments) + 1, dtype=np.int32)
            cu_seqlens[0] = 0

            offset = 0
            for idx, seg in enumerate(b.segments):
                seg_len = len(seg.tokens)
                end = offset + seg_len
                input_ids[offset:end] = seg.tokens
                position_ids[offset:end] = self._pos_template[:seg_len]
                attention_mask[offset:end] = True
                offset = end
                cu_seqlens[idx + 1] = offset

            payload: dict[str, Any] = {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "cu_seqlens": cu_seqlens,
                "attention_mask": attention_mask,
                "num_docs": len(b.segments),
            }
        else:
            payload = {
                "packed_samples": [
                    seg.payload if seg.payload is not None else {self.field: np.asarray(seg.tokens, dtype=np.int64)}
                    for seg in b.segments
                ],
                "lengths": [len(seg.tokens) for seg in b.segments],
                "num_docs": len(b.segments),
            }

        last = b.last_record
        return PipelineRecord(
            payload=payload,
            lane_id=lane_id,
            seq_id=last.seq_id,
            source_id=last.source_id,
            source_name=last.source_name,
            chunk_id=last.chunk_id,
            item_id=last.item_id,
            component_weights=dict(comp_weights),
            source_cursor_after=last.source_cursor_after,
        )

    def _process_wrap(self, record: PipelineRecord, tokens: np.ndarray, domain: Any) -> list[PipelineRecord]:
        if len(tokens) == 0:
            return []
        lane_id = record.lane_id
        domain_bins = self._bins[lane_id][domain]
        if not domain_bins:
            domain_bins.append(_OpenBin())
        cur = domain_bins[0]

        emitted: list[PipelineRecord] = []
        pos = 0
        n = len(tokens)
        while pos < n:
            space = self.seq_len - cur.length
            take = min(space, n - pos)
            slice_tokens = tokens[pos : pos + take]
            seg_payload = None if self.flat else {self.field: np.asarray(slice_tokens, dtype=np.int64)}
            cur.add(_PackSegment(tokens=slice_tokens, source_id=record.source_id, payload=seg_payload), record)
            pos += take
            if cur.length >= self.seq_len:
                emitted.append(self._finalize_bin(cur, lane_id))
                cur = _OpenBin()
                domain_bins[0] = cur
        if cur.length == 0:
            domain_bins.clear()
        return emitted

    def _process_bin_fit(self, record: PipelineRecord, tokens: np.ndarray, domain: Any) -> list[PipelineRecord]:
        n = len(tokens)
        if n == 0:
            return []
        seg_payload: Any = None if self.flat else record.payload
        if n > self.seq_len:
            if not self.truncate_long:
                return []
            tokens = tokens[: self.seq_len]
            n = self.seq_len
            if not self.flat:
                if isinstance(record.payload, Mapping):
                    seg_payload = dict(record.payload)
                    seg_payload[self.field] = tokens
                else:
                    seg_payload = tokens

        lane_id = record.lane_id
        bins = self._bins[lane_id][domain]
        seg = _PackSegment(
            tokens=tokens,
            source_id=record.source_id,
            payload=seg_payload,
        )

        # Find target bin according to first_fit or best_fit
        target_idx = -1
        if self.strategy == "first_fit":
            for idx, b in enumerate(bins):
                if b.length + n <= self.seq_len:
                    target_idx = idx
                    break
        else:  # best_fit: minimum remaining space after insertion (tie -> earliest bin)
            best_rem = self.seq_len + 1
            for idx, b in enumerate(bins):
                rem = self.seq_len - (b.length + n)
                if 0 <= rem < best_rem:
                    best_rem = rem
                    target_idx = idx

        emitted: list[PipelineRecord] = []
        if target_idx >= 0:
            chosen = bins[target_idx]
            chosen.add(seg, record)
            if chosen.length == self.seq_len:
                emitted.append(self._finalize_bin(bins.pop(target_idx), lane_id))
            return emitted

        # No existing bin fits -> evict fullest bin if at num_bins capacity
        if len(bins) >= self.num_bins:
            evict_idx = max(range(len(bins)), key=lambda i: (bins[i].length, -i))
            emitted.append(self._finalize_bin(bins.pop(evict_idx), lane_id))

        new_bin = _OpenBin()
        new_bin.add(seg, record)
        if new_bin.length == self.seq_len:
            emitted.append(self._finalize_bin(new_bin, lane_id))
        else:
            bins.append(new_bin)
        return emitted

    def process(self, record: PipelineRecord) -> Iterable[PipelineRecord]:
        tokens = _extract_token_array(record.payload, self.field)
        if self._rust_packer is not None:
            if len(tokens) == 0:
                return []
            tag = self._rust_tag_seq
            self._rust_tag_seq += 1
            self._rust_records[tag] = record
            raw_entries = self._rust_packer.push(
                np.ascontiguousarray(tokens, dtype=np.int64),
                lane_id=int(record.lane_id),
                source_id=int(record.source_id),
                tag=tag,
            )
            return self._rust_entries_to_records(raw_entries, record.lane_id)

        domain = self._domain_key(record)
        if self.strategy == "wrap":
            return self._process_wrap(record, tokens, domain)
        return self._process_bin_fit(record, tokens, domain)

    def process_batch(self, records: Sequence[PipelineRecord]) -> list[PipelineRecord]:
        """Vectorized batch packing path via GIL-free ``RustSequencePacker.push_batch``."""
        if not records:
            return []
        if self._rust_packer is None or len(records) == 1:
            out: list[PipelineRecord] = []
            for rec in records:
                out.extend(self.process(rec))
            return out

        tok_arrays: list[np.ndarray] = []
        sids: list[int] = []
        lids: list[int] = []
        tags: list[int] = []
        total_tok = 0
        for rec in records:
            toks = _extract_token_array(rec.payload, self.field)
            if len(toks) == 0:
                continue
            arr = np.ascontiguousarray(toks, dtype=np.int64)
            tag = self._rust_tag_seq
            self._rust_tag_seq += 1
            self._rust_records[tag] = rec
            tok_arrays.append(arr)
            sids.append(int(rec.source_id))
            lids.append(int(rec.lane_id))
            tags.append(tag)
            total_tok += int(arr.size)

        if not tok_arrays:
            return []

        offsets = np.empty(len(tok_arrays) + 1, dtype=np.int64)
        offsets[0] = 0
        pos = 0
        for i, arr in enumerate(tok_arrays):
            pos += int(arr.size)
            offsets[i + 1] = pos
        tokens_concat = np.concatenate(tok_arrays) if total_tok > 0 else np.empty(0, dtype=np.int64)
        raw = self._rust_packer.push_batch(
            tokens_concat,
            offsets,
            source_ids=np.asarray(sids, dtype=np.int64),
            lane_ids=np.asarray(lids, dtype=np.int64),
            tags=np.asarray(tags, dtype=np.uint64),
        )

        n_out = int(raw["num_emitted"])
        pruned_active: set[int] | None = None
        if len(self._rust_records) > max(256, self.num_bins * 8):
            pruned_active = set(self._rust_packer.active_tags())
            keep = set(pruned_active)
            if n_out > 0:
                keep.update(int(t) for t in raw["last_tags"])
            self._rust_records = {k: v for k, v in self._rust_records.items() if k in keep}
        if n_out == 0:
            return []
        (
            n_out,
            input_ids,
            position_ids,
            attention_mask,
            _out_source_ids,
            cu_flat,
            cu_lens,
            num_docs_list,
            weights_list,
        ) = _unpack_rust_batch(raw, include_source_ids=False, readonly=True)
        last_tags = raw["last_tags"]
        out_lanes = raw["lane_ids"]

        emitted: list[PipelineRecord] = []
        cu_pos = 0
        for i in range(n_out):
            cl = int(cu_lens[i])
            tag = int(last_tags[i])
            last = self._rust_records.get(tag)
            assert last is not None, f"Missing record metadata for packer tag {tag}"
            payload = {
                "input_ids": input_ids[i],
                "position_ids": position_ids[i],
                "cu_seqlens": cu_flat[cu_pos : cu_pos + cl],
                "attention_mask": attention_mask[i],
                "num_docs": int(num_docs_list[i]),
            }
            cu_pos += cl
            emitted.append(
                PipelineRecord(
                    payload=payload,
                    lane_id=int(out_lanes[i]),
                    seq_id=last.seq_id,
                    source_id=last.source_id,
                    source_name=last.source_name,
                    chunk_id=last.chunk_id,
                    item_id=last.item_id,
                    component_weights=dict(weights_list[i]),
                    source_cursor_after=last.source_cursor_after,
                )
            )
        if pruned_active is not None:
            for t in last_tags:
                ti = int(t)
                if ti not in pruned_active:
                    self._rust_records.pop(ti, None)
        return emitted

    def _flush_lane(self, lane_id: int, *, is_lane_end: bool) -> list[PipelineRecord]:
        if self._rust_packer is not None:
            raw_entries = self._rust_packer.flush_lane(int(lane_id), is_lane_end=bool(is_lane_end))
            out = self._rust_entries_to_records(raw_entries, lane_id)
            if is_lane_end:
                live = set(self._rust_packer.active_tags())
                self._rust_records = {k: v for k, v in self._rust_records.items() if k in live}
            return out

        domain_map = self._bins.get(lane_id)
        if not domain_map:
            return []
        emitted: list[PipelineRecord] = []
        # Deterministic domain iteration order
        domain_keys = sorted(domain_map.keys(), key=lambda x: -1 if x is None else int(x))
        for domain in domain_keys:
            bins = domain_map[domain]
            kept: list[_OpenBin] = []
            for b in bins:
                if b.length <= 0:
                    continue
                if self.drop_remainder and b.length < self.seq_len:
                    if not is_lane_end and self.strategy == "wrap":
                        # Periodic flush with wrap+drop_remainder: carry the single bounded partial
                        # buffer (< seq_len) forward rather than silently discarding mid-epoch tokens.
                        kept.append(b)
                    continue
                emitted.append(self._finalize_bin(b, lane_id))
            bins.clear()
            if kept:
                bins.extend(kept)
        if is_lane_end:
            domain_map.clear()
        return emitted

    def on_flush(self, sentinel: FlushSentinel) -> Iterable[PipelineRecord]:
        return self._flush_lane(sentinel.lane_id, is_lane_end=False)

    def on_lane_end(self, lane_id: int) -> Iterable[PipelineRecord]:
        return self._flush_lane(lane_id, is_lane_end=True)

    def lane_state(self, lane_id: int) -> dict[str, Any]:
        if self._rust_packer is not None:
            raw = self._rust_packer.to_state(int(lane_id))
            serialized: dict[str, list[dict[str, Any]]] = {}
            for key, bin_list in raw["domains"].items():
                out_bins: list[dict[str, Any]] = []
                for b in bin_list:
                    tag = int(b.get("last_tag", 0))
                    out_bins.append(
                        {
                            "segments": b["segments"],
                            "length": int(b["length"]),
                            "last_record_meta": _record_to_meta(self._rust_records.get(tag)),
                        }
                    )
                serialized[key] = out_bins
            return {"domains": serialized}

        domain_map = self._bins.get(lane_id, {})
        serialized = {}
        for domain, bins in domain_map.items():
            key = "__none__" if domain is None else str(domain)
            serialized[key] = [b.to_state() for b in bins if b.length > 0]
        return {"domains": serialized}

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
        if self._rust_packer is not None:
            rust_domains: dict[str, list[dict[str, Any]]] = {}
            for key, raw_bins in state.get("domains", {}).items():
                converted: list[dict[str, Any]] = []
                for b in raw_bins:
                    last_rec = _meta_to_record(b.get("last_record_meta"))
                    if last_rec is None and b.get("last_record") is not None:
                        last_rec = deepcopy(b.get("last_record"))
                    tag = self._rust_tag_seq
                    self._rust_tag_seq += 1
                    if last_rec is not None:
                        self._rust_records[tag] = last_rec
                    converted.append(
                        {
                            "segments": b.get("segments", []),
                            "length": int(b.get("length", 0)),
                            "last_tag": tag,
                        }
                    )
                rust_domains[key] = converted
            self._rust_packer.from_state({"domains": rust_domains}, lane_id=int(lane_id))
            return

        domain_map: dict[Any, list[_OpenBin]] = defaultdict(list)
        for key, raw_bins in state.get("domains", {}).items():
            domain: Any = None if key == "__none__" else int(key)
            domain_map[domain] = [_OpenBin.from_state(b) for b in raw_bins]
        self._bins[lane_id] = domain_map

    def clone_fresh(self) -> PackOp:
        return PackOp(
            seq_len=self.seq_len,
            strategy=self.strategy,
            flat=self.flat,
            pad_token_id=self.pad_token_id,
            flush_every_k_chunks=self.flush_every_k_chunks,
            field=self.field,
            num_bins=self.num_bins,
            drop_remainder=self.drop_remainder,
            truncate_long=self.truncate_long,
            homogeneity=self.homogeneity,
        )

    def describe(self) -> str:
        bins_str = f", num_bins={self.num_bins}" if self.strategy != "wrap" else ""
        return (
            f"pack(seq_len={self.seq_len}, strategy={self.strategy!r}, flat={self.flat}, "
            f"flush_every_k_chunks={self.flush_every_k_chunks}{bins_str}, homogeneity={self.homogeneity!r})"
        )

    def estimated_memory_bytes(self, num_owned_lanes: int) -> int:
        bins_per_lane = 1 if self.strategy == "wrap" else self.num_bins
        return max(1, num_owned_lanes) * bins_per_lane * self.seq_len * 16
