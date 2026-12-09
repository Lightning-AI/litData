# Composable Streaming Pipeline (`litdata.pipeline`) & Elastic Lanes

`litdata.pipeline` provides a composable, stateful, elastically resumable streaming DAG built on top of `LogicalLanePlan` (`src/litdata/streaming/elastic.py`) and `StreamingDataset`.

## Fixed Logical Lanes (`num_lanes`)

- `LogicalLanePlan` (`src/litdata/streaming/elastic.py`) partitions a dataset's chunks (or chunk sub-segments when `num_chunks < num_lanes`) across `L` fixed logical lanes (`num_lanes`, default 64–96) using deterministic stateless Feistel permutations (`feistel_permute`).
- `ElasticLaneScheduler` owns a round-robin subset of lanes per `(global_rank, worker_id)` and checkpoints **O(L) cursors** (~4–42 KB JSON regardless of dataset size, vs O(N) sample lists).
- On cluster resize (scale up or down, e.g. 8 → 16 → 32 → 24 ranks), `ElasticLaneScheduler.merge_state_dicts(rank_states)` merges per-rank cursors so every lane resumes at its exact next item with **0 duplicates and 0 skips**.
- Works on `StreamingDataset` (elastic resume), `CombinedStreamingDataset(..., num_lanes=L, rng_mode="counter")`, and `Pipeline`.

## Dynamic Mixtures & Live Weights

- `CombinedStreamingDataset` supports:
  - `set_weights(weights)` — live in-place weight updates propagated across active thread workers without tearing down the loader (~1.8 ms across 8 workers).
  - `weight_schedule` — `StepWeightSchedule`, `LinearWeightSchedule`, `CosineWeightSchedule`, or a custom callable keyed by samples or tokens.
  - `exhaustion_policy` — `"stop"`, `"repeat"`, `"reshuffle_on_repeat"`, `"redistribute"` (global or per-source dict), plus `max_repeats`.
  - `rng_mode="counter"` — stateless counter-based PRNG for exact O(1) random-access resume.
- `DynamicMixtureController` (`src/litdata/pipeline/mixture.py`) also supports live `update_weights()` / `update_from_losses()` (DoReMi / online loss-adaptive mixing) and token-aware `SmoothWeightedRoundRobin`.

## Composable `Pipeline` API

```python
from litdata import StreamingDataset
from litdata.pipeline import Pipeline, StepWeightSchedule

p = (
    Pipeline.mix(
        {"web": StreamingDataset("s3://.../web"), "code": StreamingDataset("s3://.../code")},
        weights={"web": 0.7, "code": 0.3},
        schedule=StepWeightSchedule({0: {"web": 0.7, "code": 0.3}, 100_000: {"web": 0.4, "code": 0.6}}),
        num_lanes=64,
        exhaustion_policy="reshuffle_on_repeat",
    )
    .tokenize(tokenizer, text_key="text", out_key="input_ids", batch_input=True)
    .pack(seq_len=4096, flat=True)  # produces input_ids, position_ids, cu_seqlens, attention_mask
    .batch(batch_size=8)
    .with_runtime(runner="thread", num_workers=4)  # or "inline" / "process"
)

for batch in p:
    ...
ckpt = p.state_dict()
# Merge across ranks with Pipeline.merge_state_dicts(rank_ckpts) and reload on any topology!
```

### Operators

| Stage | Notes |
| --- | --- |
| `.map(fn)` / `.filter(fn)` / `.flat_map(fn)` | Stateless or parallelized per-lane transforms (`parallelism=`, `ordered=True`). |
| `.tokenize(tok, ...)` | Auto-detects batched Rust fast paths for `fastokens` (`encode_batch_flat`), `tuetoken` (`_core.encode_ordinary_batch`), `tiktoken` / `tiktoken-fast`, HuggingFace `tokenizers`, and plain callables. |
| `.pack(seq_len, flat=True, ...)` | Best-fit / first-fit / greedy sequence packing with exact FlashAttention `cu_seqlens`, `position_ids`, `attention_mask`, and resumable segment buffers (`np.ndarray`). |
| `.ensure_mixture(target, ...)` | Post-filter / post-pack ratio corrector (`EnsureMixtureOp`). |
| `.batch(batch_size, ...)` | Fast NumPy/PyTorch stacking with ragged-key preservation (`cu_seqlens`). |
| `Pipeline.from_queue(...)` | Async RL / online rollout ingestion with `backpressure` (`"block"`, `"drop_oldest"`, `"drop_newest"`). |
| `p.explain()` | Prints stage topology, parallelism, and estimated per-lane memory. |
