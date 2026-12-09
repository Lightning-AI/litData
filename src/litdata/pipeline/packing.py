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
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from litdata.pipeline.operators import Operator
from litdata.pipeline.types import FlushSentinel, PipelineRecord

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
            "payload": deepcopy(self.payload),
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> _PackSegment:
        return cls(
            tokens=np.asarray(data["tokens"], dtype=np.int64),
            source_id=int(data["source_id"]),
            payload=deepcopy(data.get("payload")),
        )


@dataclass(slots=True)
class _OpenBin:
    """One partially filled sequence bin."""

    segments: list[_PackSegment] = field(default_factory=list)
    length: int = 0
    last_record: PipelineRecord | None = None

    def add(self, seg: _PackSegment, record: PipelineRecord) -> None:
        self.segments.append(seg)
        self.length += len(seg.tokens)
        self.last_record = record

    def to_state(self) -> dict[str, Any]:
        last_meta: dict[str, Any] | None = None
        if self.last_record is not None:
            lr = self.last_record
            last_meta = {
                "lane_id": int(lr.lane_id),
                "seq_id": int(lr.seq_id),
                "source_id": int(lr.source_id),
                "source_name": lr.source_name,
                "chunk_id": int(lr.chunk_id),
                "item_id": int(lr.item_id),
                "source_cursor_after": deepcopy(lr.source_cursor_after),
            }
        return {
            "segments": [s.to_state() for s in self.segments],
            "length": int(self.length),
            "last_record_meta": last_meta,
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> _OpenBin:
        last_rec: PipelineRecord | None = None
        meta = data.get("last_record_meta")
        if isinstance(meta, Mapping):
            last_rec = PipelineRecord(
                payload=None,
                lane_id=int(meta["lane_id"]),
                seq_id=int(meta["seq_id"]),
                source_id=int(meta["source_id"]),
                source_name=str(meta["source_name"]),
                chunk_id=int(meta["chunk_id"]),
                item_id=int(meta["item_id"]),
                source_cursor_after=deepcopy(meta.get("source_cursor_after")),
            )
        elif data.get("last_record") is not None:
            last_rec = deepcopy(data.get("last_record"))
        return cls(
            segments=[_PackSegment.from_state(s) for s in data.get("segments", [])],
            length=int(data.get("length", 0)),
            last_record=last_rec,
        )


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

        # Keyed by lane_id -> domain -> list[_OpenBin]
        # For strategy == "wrap", each (lane_id, domain) holds at most 1 open bin.
        self._bins: dict[int, dict[Any, list[_OpenBin]]] = defaultdict(lambda: defaultdict(list))
        self._pos_template = np.arange(self.seq_len, dtype=np.int64)

    def _domain_key(self, record: PipelineRecord) -> Any:
        return int(record.source_id) if self.homogeneity == "full" else None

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
        domain = self._domain_key(record)
        if self.strategy == "wrap":
            return self._process_wrap(record, tokens, domain)
        return self._process_bin_fit(record, tokens, domain)

    def _flush_lane(self, lane_id: int, *, is_lane_end: bool) -> list[PipelineRecord]:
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
        domain_map = self._bins.get(lane_id, {})
        serialized: dict[str, list[dict[str, Any]]] = {}
        for domain, bins in domain_map.items():
            key = "__none__" if domain is None else str(domain)
            serialized[key] = [b.to_state() for b in bins if b.length > 0]
        return {"domains": serialized}

    def restore_lane_state(self, lane_id: int, state: Mapping[str, Any]) -> None:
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
