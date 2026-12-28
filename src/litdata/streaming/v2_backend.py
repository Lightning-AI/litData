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
"""LitData LDV2 versioned columnar ``DatasetBackend`` implementation."""

from __future__ import annotations

import contextlib
import copy
import logging
import os
from bisect import bisect_right
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from litdata.streaming.backend import DatasetBackend
from litdata.streaming.elastic import topology_changed
from litdata.streaming.sampler import ChunkedIndex
from litdata.utilities.env import _WorkerEnv, get_thread_worker_env

if TYPE_CHECKING:
    from litdata.streaming.dataset import StreamingDataset

logger = logging.getLogger(__name__)


def _map_selection_to_raw(
    canonical_sources: list[tuple[int, list[int] | None]],
    entry_idx: int,
    sub_rows: list[int] | None,
) -> tuple[int, list[int] | None]:
    raw_idx, parent_rows = canonical_sources[entry_idx]
    if parent_rows is None:
        return (raw_idx, sub_rows)
    if sub_rows is None:
        return (raw_idx, list(parent_rows))
    return (raw_idx, [parent_rows[r] for r in sub_rows])


class V2DatasetBackend(DatasetBackend):
    """LDV2 versioned columnar storage backend backed by Rust ``Ldv2Store`` & ``ChunkReaderV2``."""

    format_name: Literal["v1", "v2"] = "v2"
    initial_epoch: int = 0

    def __init__(
        self,
        ds: StreamingDataset,
        delegate: Any,
        *,
        shared_plan: Any = None,
        worker_id: int = 0,
        num_workers: int = 1,
    ) -> None:
        super().__init__(ds)
        self._delegate = delegate
        self._shared_plan: Any = shared_plan
        self._worker_iter: Any = None
        self._worker_id: int = worker_id
        self._num_workers: int = max(1, num_workers)

    def chunk_intervals(self) -> list[list[int]]:
        return self._delegate.get_chunk_intervals()

    def avg_bytes_per_sample(self) -> float | None:
        try:
            snap = self._delegate._repo.snapshot(self._delegate._snapshot_id)
            total_rows = int(snap.total_rows)
            total_bytes = int(snap.total_bytes)
            if total_rows > 0 and total_bytes > 0:
                return total_bytes / total_rows
        except Exception:
            return None
        return None

    def get_len(self, num_workers: int, batch_size: int) -> int:
        ds = self._ds
        bs = max(1, int(batch_size or ds.batch_size or 1))
        nw = max(1, int(num_workers or ds.num_workers or 1))
        if ds.drop_last and bs > 1:
            return self.get_num_batches(nw, bs) * bs
        ws = max(1, int(ds.distributed_env.world_size))
        if ws <= 1:
            return len(self._delegate)
        plan = self._shared_plan or self._delegate.build_shared_plan(
            serializers=getattr(ds, "serializers", None),
            item_loader=getattr(ds, "item_loader", None),
            transform=getattr(ds, "transform", None),
        )
        gr = max(0, int(ds.distributed_env.global_rank))
        from litdata.ldv2.repo import _ldv2_compute_worker_slices

        chunk_lengths = [int(c[2]) for c in plan.chunks]
        epoch_seed = plan.seed + ds.current_epoch * 0x9E37_79B9
        total_rank_items = 0
        for w in range(nw):
            slices = _ldv2_compute_worker_slices(
                chunk_lengths,
                shuffle=plan.shuffle,
                epoch_seed=epoch_seed,
                world_size=ws,
                global_rank=gr,
                num_workers=nw,
                worker_id=w,
                drop_last=ds.drop_last,
            )
            total_rank_items += sum(end - start for _, start, end in slices)
        return total_rank_items

    def get_num_batches(self, num_workers: int, batch_size: int) -> int:
        ds = self._ds
        plan = self._shared_plan or self._delegate.build_shared_plan(
            serializers=getattr(ds, "serializers", None),
            item_loader=getattr(ds, "item_loader", None),
            transform=getattr(ds, "transform", None),
        )
        ws = max(1, int(ds.distributed_env.world_size))
        gr = max(0, int(ds.distributed_env.global_rank))
        nw = max(1, int(num_workers or ds.num_workers or 1))
        bs = max(1, int(batch_size or ds.batch_size or 1))
        from litdata.ldv2.repo import _ldv2_compute_worker_slices

        chunk_lengths = [int(c[2]) for c in plan.chunks]
        epoch_seed = plan.seed + ds.current_epoch * 0x9E37_79B9
        num_batches = 0
        for w in range(nw):
            slices = _ldv2_compute_worker_slices(
                chunk_lengths,
                shuffle=plan.shuffle,
                epoch_seed=epoch_seed,
                world_size=ws,
                global_rank=gr,
                num_workers=nw,
                worker_id=w,
                drop_last=ds.drop_last,
            )
            w_items = sum(end - start for _, start, end in slices)
            num_batches += (w_items // bs) if ds.drop_last else -(-w_items // bs)
        return num_batches

    def replay_sampling(self, state: dict[str, Any], num_workers: int) -> tuple[dict[int, int], int]:
        """Return the number of samples each worker of this rank yielded and the worker that yielded the last batch.

        Workers can get whole chunks, so some of them can run out of batches before the others.
        """
        from litdata.ldv2.repo import _ldv2_compute_worker_slices
        from litdata.streaming.dataset import _replay_uneven_sampling

        ds = self._ds
        plan = self._shared_plan or self._delegate.build_shared_plan(
            serializers=getattr(ds, "serializers", None),
            item_loader=getattr(ds, "item_loader", None),
            transform=getattr(ds, "transform", None),
        )
        epoch = int(state.get("current_epoch", state.get("epoch", ds.current_epoch)))
        batch_size = max(1, int(state.get("batch_size", ds.batch_size)))
        chunk_lengths = [int(c[2]) for c in plan.chunks]
        worker_lengths = []
        for w in range(num_workers):
            slices = _ldv2_compute_worker_slices(
                chunk_lengths,
                shuffle=plan.shuffle,
                epoch_seed=plan.seed + epoch * 0x9E37_79B9,
                world_size=max(1, int(ds.distributed_env.world_size)),
                global_rank=max(0, int(ds.distributed_env.global_rank)),
                num_workers=num_workers,
                worker_id=w,
                drop_last=ds.drop_last,
            )
            length = sum(end - start for _, start, end in slices)
            worker_lengths.append(length - length % batch_size if ds.drop_last else length)
        return _replay_uneven_sampling(int(state.get("num_samples_yielded", 0)), batch_size, worker_lengths)

    def prepare_shared_plan(
        self,
        num_workers: int,
        batch_size: int,
        *,
        keep_reader: bool = False,
    ) -> Any:
        ds = self._ds
        if self._shared_plan is None:
            self._shared_plan = self._delegate.build_shared_plan(
                serializers=getattr(ds, "serializers", None),
                item_loader=getattr(ds, "item_loader", None),
                transform=getattr(ds, "transform", None),
                num_workers=max(1, int(num_workers or 1)),
            )
        return self._shared_plan

    def clone_for_worker(
        self,
        worker_ds: StreamingDataset,
        worker_id: int,
        num_workers: int,
        shared_reader: Any = None,
    ) -> DatasetBackend:
        worker_ds._forced_worker_env = _WorkerEnv(world_size=max(1, num_workers), rank=worker_id)
        worker_ds.current_epoch = self._ds.current_epoch
        worker_ds._state_dict = copy.deepcopy(self._ds._state_dict) if self._ds._state_dict is not None else None
        worker_ds._elastic_drop_first = self._ds._elastic_drop_first
        if hasattr(self._ds, "_ldv2_jpeg_intra_threads"):
            worker_ds._ldv2_jpeg_intra_threads = self._ds._ldv2_jpeg_intra_threads
        return V2DatasetBackend(
            worker_ds,
            self._delegate.clone_for_worker(),
            shared_plan=shared_reader if shared_reader is not None else self._shared_plan,
            worker_id=worker_id,
            num_workers=max(1, num_workers),
        )

    def close(self) -> None:
        if self._worker_iter is not None:
            with contextlib.suppress(Exception):
                self._worker_iter.close()
            self._worker_iter = None
        with contextlib.suppress(Exception):
            self._delegate.close_readers()

    def start_epoch(self) -> None:
        ds = self._ds
        if os.getenv("DATA_OPTIMIZER_GLOBAL_RANK"):
            from litdata.utilities.env import _DistributedEnv

            ds.distributed_env = _DistributedEnv.detect()
        plan = self._shared_plan
        if plan is None:
            plan = self._delegate.build_shared_plan(
                serializers=getattr(ds, "serializers", None),
                item_loader=getattr(ds, "item_loader", None),
                transform=getattr(ds, "transform", None),
            )
            self._shared_plan = plan

        from litdata.ldv2.repo import Ldv2FastWorkerIter, build_ldv2_canonical_visits

        forced_env = getattr(ds, "_forced_worker_env", None) or get_thread_worker_env()
        if forced_env is not None:
            worker_id = forced_env.rank
            num_workers = max(1, forced_env.world_size)
        else:
            worker_id = self._worker_id
            num_workers = self._num_workers
            with contextlib.suppress(ImportError):
                import torch.utils.data

                wi = torch.utils.data.get_worker_info()
                if wi is not None:
                    worker_id = wi.id
                    num_workers = wi.num_workers

        ws = max(1, int(ds.distributed_env.world_size))
        gr = max(0, int(ds.distributed_env.global_rank))
        eff_epoch = ds.current_epoch
        skip_samples = 0
        elastic_visits: list[tuple[int, list[int]]] | None = None

        state = ds._state_dict
        if state is not None:
            eff_epoch = int(state.get("current_epoch", state.get("epoch", eff_epoch)))
            ds.current_epoch = eff_epoch
            self._delegate.set_epoch(eff_epoch)
            same_topology = not topology_changed(
                state,
                world_size=ws,
                num_workers=num_workers,
                batch_size=ds.batch_size,
            )
            use_elastic = (
                (not same_topology)
                or state.get("resume_mode") == "elastic"
                or (ds._elastic_drop_first is not None and ds._elastic_drop_first > 0)
            )
            if use_elastic:
                elastic_visits, drop_first = build_ldv2_canonical_visits(
                    plan,
                    epoch=eff_epoch,
                    state=state,
                    world_size=ws,
                    global_rank=gr,
                    num_workers=num_workers,
                    worker_id=worker_id,
                    batch_size=ds.batch_size,
                    drop_last=ds.drop_last,
                    elastic_drop_first=ds._elastic_drop_first,
                    replay_workers=same_topology and state.get("resume_mode") == "elastic",
                )
                ds._elastic_drop_first = drop_first
                if not same_topology:
                    state["resume_mode"] = "elastic"
            else:
                skip_samples = self.replay_sampling(state, num_workers)[0][worker_id]
        elif ds._elastic_drop_first is not None and ds._elastic_drop_first > 0:
            elastic_visits, drop_first = build_ldv2_canonical_visits(
                plan,
                epoch=eff_epoch,
                state={},
                world_size=ws,
                global_rank=gr,
                num_workers=num_workers,
                worker_id=worker_id,
                batch_size=ds.batch_size,
                drop_last=ds.drop_last,
                elastic_drop_first=ds._elastic_drop_first,
            )
            ds._elastic_drop_first = drop_first
        elif getattr(self._delegate, "_resume_skip", 0) > 0:
            skip_samples = int(self._delegate._resume_skip)
            self._delegate._resume_skip = 0

        self._delegate._rows_yielded = skip_samples
        self._worker_iter = Ldv2FastWorkerIter(
            plan,
            worker_id=worker_id,
            num_workers=num_workers,
            world_size=ws,
            global_rank=gr,
            epoch=eff_epoch,
            skip_samples=skip_samples,
            elastic_visits=elastic_visits,
            delegate=self._delegate,
            jpeg_intra_threads=int(getattr(ds, "_ldv2_jpeg_intra_threads", 1)),
            drop_last=ds.drop_last,
        )

    def _has_custom_getitem(self) -> bool:
        from litdata.streaming.dataset import StreamingDataset

        return type(self._ds).__getitem__ is not StreamingDataset.__getitem__

    def release_open_handles(self) -> None:
        self._delegate.close_readers()

    def read_item(self, index: ChunkedIndex | int | slice | str) -> Any:
        ds = self._ds
        serializers = getattr(ds, "serializers", None)
        item_loader = getattr(ds, "item_loader", None)
        if isinstance(index, str):
            return ds.get_by_key(index)
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self._delegate))
            return [ds[i] for i in range(start, stop, step)]
        if isinstance(index, ChunkedIndex):
            if index.chunk_index is not None:
                item = self._delegate.read_chunk_row(
                    int(index.chunk_index),
                    int(index.index),
                    is_global=True,
                    serializers=serializers,
                    item_loader=item_loader,
                )
            else:
                item = self._delegate.read_global_index(
                    int(index.index),
                    serializers=serializers,
                    item_loader=item_loader,
                )
        elif isinstance(index, (int, np.integer)) and not isinstance(index, bool):
            item = self._delegate.read_global_index(
                int(index),
                serializers=serializers,
                item_loader=item_loader,
            )
        else:
            raise TypeError(f"Unsupported index type for LDV2 StreamingDataset: {type(index).__name__}")
        return ds._apply_transform(item)

    def next_item(self) -> Any:
        assert self._worker_iter is not None, "Call iter(dataset) before next(dataset)."
        try:
            if self._has_custom_getitem():
                chunk_idx, global_idx = self._worker_iter.next_chunked_index()
                item = self._ds[ChunkedIndex(index=global_idx, chunk_index=chunk_idx)]
                self._delegate._rows_yielded += 1
                return item
            return self._worker_iter.__next__()
        except StopIteration:
            self._ds.current_epoch += 1
            self._delegate.set_epoch(self._ds.current_epoch)
            self._delegate._rows_yielded = 0
            self._ds.reset_state_dict()
            raise

    def next_batch(self, batch_size: int, drop_last: bool) -> list[Any]:
        assert self._worker_iter is not None, "Call iter(dataset) before _next_batch()."
        if self._has_custom_getitem():
            batch: list[Any] = []
            try:
                for _ in range(batch_size):
                    chunk_idx, global_idx = self._worker_iter.next_chunked_index()
                    batch.append(self._ds[ChunkedIndex(index=global_idx, chunk_index=chunk_idx)])
            except StopIteration:
                if not batch or (drop_last and len(batch) < batch_size):
                    self._ds.current_epoch += 1
                    self._delegate.set_epoch(self._ds.current_epoch)
                    self._delegate._rows_yielded = 0
                    self._ds.reset_state_dict()
                    raise
            self._delegate._rows_yielded += len(batch)
            return batch
        try:
            batch = self._worker_iter.next_batch(batch_size, drop_last)
            self._delegate._rows_yielded += len(batch)
            return batch
        except StopIteration:
            self._ds.current_epoch += 1
            self._delegate.set_epoch(self._ds.current_epoch)
            self._delegate._rows_yielded = 0
            self._ds.reset_state_dict()
            raise

    def next_batch_into(self, slot: Any, batch_size: int, drop_last: bool) -> int:
        assert self._worker_iter is not None, "Call iter(dataset) before _next_batch_into()."
        if self._has_custom_getitem():
            return -1
        try:
            n_written = self._worker_iter.next_batch_into(slot, batch_size, drop_last)
            if n_written > 0:
                self._delegate._rows_yielded += n_written
            elif n_written <= -2:
                self._delegate._rows_yielded += -2 - n_written
            return n_written
        except StopIteration:
            self._ds.current_epoch += 1
            self._delegate.set_epoch(self._ds.current_epoch)
            self._delegate._rows_yielded = 0
            self._ds.reset_state_dict()
            raise

    def can_direct_tensor(self) -> bool:
        if self._has_custom_getitem():
            return False
        return self._worker_iter is not None and self._worker_iter.can_direct_tensor()

    def next_batch_tensor(self, batch_size: int, drop_last: bool) -> Any:
        assert self._worker_iter is not None, "Call iter(dataset) before _next_batch_tensor()."
        try:
            out = self._worker_iter.next_batch_tensor(batch_size, drop_last)
            if isinstance(out, dict) and out:
                first_v = next(iter(out.values()))
                n_out = int(first_v.shape[0]) if hasattr(first_v, "shape") and first_v.ndim > 0 else len(first_v)
            elif isinstance(out, (tuple, list)) and out:
                first_v = out[0]
                n_out = int(first_v.shape[0]) if hasattr(first_v, "shape") and first_v.ndim > 0 else len(first_v)
            elif hasattr(out, "shape") and out.ndim > 0:
                n_out = int(out.shape[0])
            else:
                n_out = batch_size
            self._delegate._rows_yielded += n_out
            return out
        except StopIteration:
            self._ds.current_epoch += 1
            self._delegate.set_epoch(self._ds.current_epoch)
            self._delegate._rows_yielded = 0
            self._ds.reset_state_dict()
            raise

    def extra_state_dict(self, num_samples_yielded: int) -> tuple[int, dict[str, Any]]:
        ds = self._ds
        base = self._delegate.state_dict()
        is_elastic = (ds._elastic_drop_first is not None and ds._elastic_drop_first > 0) or (ds._state_dict or {}).get(
            "resume_mode"
        ) == "elastic"
        # Under elastic resume, `StreamingDataset.state_dict` computes
        # `sample_in_epoch = _elastic_drop_first + effective_yielded * world_size`. Never fall back to
        # stale `_delegate._rows_yielded` when the caller explicitly passed `num_samples_yielded=0`.
        if num_samples_yielded > 0:
            effective_yielded = num_samples_yielded
        elif is_elastic:
            effective_yielded = 0
        else:
            effective_yielded = int(base.get("rows_yielded", 0))
        fields: dict[str, Any] = {**base, "format": "ldv2"}
        if is_elastic:
            fields["resume_mode"] = "elastic"
        return effective_yielded, fields

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        ds = self._ds
        if not state_dict:
            return
        state = dict(state_dict)
        force_override = bool(getattr(ds, "_force_override_state_dict", False))
        if "seed" in state and int(state["seed"]) != int(ds.seed):
            if not force_override:
                raise ValueError(
                    f"State dict seed ({state['seed']}) does not match dataset seed ({ds.seed}). "
                    "Pass `force_override_state_dict=True` to override."
                )
            logger.warning(
                "Overriding state seed %s to %s; this may lead to repeated or skipped datapoints within an epoch.",
                state["seed"],
                ds.seed,
            )
            state["seed"] = ds.seed
        if "shuffle" in state and bool(state["shuffle"]) != bool(ds.shuffle):
            if not force_override:
                raise ValueError(
                    f"State dict shuffle ({state['shuffle']}) does not match dataset shuffle ({ds.shuffle}). "
                    "Pass `force_override_state_dict=True` to override."
                )
            logger.warning(
                "Overriding state shuffle %s to %s; this may lead to repeated or skipped datapoints within an epoch.",
                state["shuffle"],
                ds.shuffle,
            )
            state["shuffle"] = ds.shuffle
        if "drop_last" in state and bool(state["drop_last"]) != bool(ds.drop_last):
            if not force_override:
                raise ValueError(
                    f"State dict drop_last ({state['drop_last']}) does not match dataset drop_last "
                    f"({ds.drop_last}). Pass `force_override_state_dict=True` to override."
                )
            logger.warning(
                "Overriding state drop_last %s to %s; this may lead to repeated or skipped datapoints within an epoch.",
                state["drop_last"],
                ds.drop_last,
            )
            state["drop_last"] = ds.drop_last

        if "snapshot_id" in state:
            self._delegate.load_state_dict(state)
            self._shared_plan = None
        if "current_epoch" in state:
            ds.current_epoch = int(state["current_epoch"])
            self._delegate.set_epoch(ds.current_epoch)
        elif "epoch" in state:
            ds.current_epoch = int(state["epoch"])
            self._delegate.set_epoch(ds.current_epoch)
        if (
            int(state.get("num_samples_yielded", 0)) > 0
            or int(state.get("sample_in_epoch", 0)) > 0
            or state.get("resume_mode") == "elastic"
        ):
            ds._state_dict = state
            self._delegate._resume_skip = 0
            self._delegate._rows_yielded = 0
        else:
            ds._state_dict = None
            ds._elastic_drop_first = None
            self._delegate._resume_skip = 0
            self._delegate._rows_yielded = 0

    def reset(self) -> None:
        ds = self._ds
        ds.current_epoch = 0
        ds._state_dict = None
        ds._elastic_item_lists = None
        ds._elastic_drop_first = None
        ds._forced_worker_env = None
        ds.num_workers = 1
        ds.batch_size = 1
        self._shared_plan = None
        self._worker_iter = None
        self._delegate._rows_yielded = 0
        self._delegate._resume_skip = 0
        self._delegate._chunk_index_cache = None

    def on_shuffle_changed(self, shuffle: bool) -> None:
        self._delegate._shuffle = shuffle
        self._shared_plan = None
        self._delegate._chunk_index_cache = None

    def on_epoch_changed(self, current_epoch: int) -> None:
        self._delegate.set_epoch(current_epoch)
        self._ds.current_epoch = current_epoch

    def _clone_with_selection(self, selection: list[tuple[int, list[int] | None]]) -> StreamingDataset:
        clone = copy.copy(self._ds)
        clone._key_index = None
        if isinstance(getattr(clone, "transform", None), list):
            clone.transform = list(clone.transform)
        del_clone = self._delegate.clone_for_worker()
        del_clone._subsample = 1.0
        del_clone._chunk_row_selection = selection
        del_clone._chunk_index_cache = None
        clone._backend = V2DatasetBackend(clone, del_clone)
        clone.reset()
        return clone

    def split(self, splits: list[float], *, seed: int, shuffle: bool) -> list[StreamingDataset]:
        meta = self._delegate._ensure_chunk_index()
        entries = meta["entries"]
        canonical_sources: list[tuple[int, list[int] | None]] = meta.get(
            "canonical_sources", [(i, None) for i in range(len(entries))]
        )
        chunk_items: list[tuple[int, int, int]] = []
        total_len = 0
        eff_lens = meta.get("entry_eff_lens")
        for idx, (_, _, ent, surviving, _) in enumerate(entries):
            n = (
                int(eff_lens[idx])
                if eff_lens is not None
                else (len(surviving) if surviving is not None else int(ent["num_rows"]))
            )
            if n > 0:
                chunk_items.append((idx, 0, n))
                total_len += n

        if shuffle and len(chunk_items) > 1:
            rng = np.random.RandomState([seed])
            perm = rng.permutation(len(chunk_items))
            chunk_items = [chunk_items[int(i)] for i in perm]

        item_counts = [int(total_len * s) for s in splits]
        if any(c == 0 for c in item_counts):
            logging.warning("Warning: some splits are having item count 0, this will lead to empty datasets")

        out: list[StreamingDataset] = []
        remaining = list(chunk_items)
        for target in item_counts:
            sel: list[tuple[int, list[int] | None]] = []
            need = target
            next_remaining: list[tuple[int, int, int]] = []
            for idx, start, end in remaining:
                avail = end - start
                if need <= 0:
                    next_remaining.append((idx, start, end))
                elif avail <= need:
                    local_sub = None if start == 0 else list(range(start, end))
                    sel.append(_map_selection_to_raw(canonical_sources, idx, local_sub))
                    need -= avail
                else:
                    local_sub = list(range(start, start + need))
                    sel.append(_map_selection_to_raw(canonical_sources, idx, local_sub))
                    next_remaining.append((idx, start + need, end))
                    need = 0
            remaining = next_remaining
            out.append(self._clone_with_selection(sel))
        return out

    def subset(self, indices: Sequence[int] | slice) -> StreamingDataset:
        meta = self._delegate._ensure_chunk_index()
        begins: list[int] = meta["begins"]
        entries = meta["entries"]
        canonical_sources: list[tuple[int, list[int] | None]] = meta.get(
            "canonical_sources", [(i, None) for i in range(len(entries))]
        )
        total_len = int(meta["total_rows"])
        if isinstance(indices, slice):
            indices = range(*indices.indices(total_len))
        if any(idx < 0 or idx >= total_len for idx in indices):
            raise ValueError(f"Subset indices must be in [0, {total_len - 1}] for the provided dataset.")

        sel: list[tuple[int, list[int] | None]] = []
        for idx in indices:
            chunk_idx = bisect_right(begins, idx) - 1
            rel = idx - begins[chunk_idx]
            raw_idx, parent_rows = canonical_sources[chunk_idx]
            raw_rel = parent_rows[rel] if parent_rows is not None else rel
            if sel and sel[-1][0] == raw_idx and sel[-1][1] is not None:
                sel[-1][1].append(raw_rel)
            else:
                sel.append((raw_idx, [raw_rel]))
        return self._clone_with_selection(sel)

    def clone_for_deepcopy(self, copied_ds: StreamingDataset) -> DatasetBackend:
        return V2DatasetBackend(copied_ds, self._delegate.clone_for_worker())

    def state_for_pickle(self) -> DatasetBackend:
        # Clear unpicklable PyO3 ChunkReaderV2 / mmap worker iterator so spawn/forkserver works after parent peek.
        copied = copy.copy(self)
        copied._worker_iter = None
        return copied
