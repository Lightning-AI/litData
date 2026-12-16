# Composable Streaming Pipeline (`litdata.Pipeline`) & Elastic Lanes

`litdata.Pipeline` (exported top-level from `litdata` and `litdata.pipeline`) builds composable, stateful, elastically resumable streaming DAGs on top of `LogicalLanePlan` (`src/litdata/streaming/elastic.py`) and `StreamingDataset`.

## Fixed logical lanes (`num_lanes`)

- `LogicalLanePlan` (`src/litdata/streaming/elastic.py`) partitions a dataset's chunks (or sub-chunk segments when `num_chunks < num_lanes`) across `L` fixed logical lanes (`num_lanes`, typically 64–96) using deterministic stateless Feistel permutations (`feistel_permute`).
- `ElasticLaneScheduler` (`src/litdata/pipeline/lanes.py`) assigns disjoint lanes per `(rank, worker_id)` and checkpoints **O(L) cursors** (~4–42 KB JSON regardless of dataset size, instead of O(N) sample index lists).
- On cluster resize (scale up or down, e.g. `8 → 16 → 32 → 24` ranks), `Pipeline.merge_state_dicts(rank_states)` / `CombinedStreamingDataset.merge_elastic_state_dicts(rank_states)` merges per-rank cursors so every lane resumes at its exact next item with **0 duplicates and 0 skips**.
- Works on `StreamingDataset` (elastic restripe), `CombinedStreamingDataset(..., num_lanes=L, rng_mode="counter")`, and `Pipeline`.

## Dynamic mixtures, live weights & fault-tolerant `WeightScheduler`

### `CombinedStreamingDataset` enhancements

- Accepts a list of datasets OR a named `dict[str, StreamingDataset]` (`{"web": ds_web, "code": ds_code}`), with matching named `weights`, `exhaustion_policy`, and `max_repeats` dicts; auto-detects `world_size` and `global_rank` from `_DistributedEnv`.
- `set_weights(weights)` propagates live in-place weight updates across **both** `backend="thread"` and `backend="process"` workers (lock-free seqlock POSIX SHM `_CrossProcessWeightBuffer`) without restarting workers.
- `weights=` accepts static weights, a `WeightSchedule`, or a milestone dict `{step: {...}}` directly (also passable via `weight_schedule=`).
- `WeightSchedule` (`from litdata import WeightSchedule`) supports `unit="steps" | "samples" | "tokens"` and `interpolation="step" | "linear" | "cosine"`, with classmethods:
  - `WeightSchedule.piecewise_constant(waypoints, unit=...)`
  - `WeightSchedule.linear(waypoints, unit=...)`
  - `WeightSchedule.cosine(waypoints, unit=...)`
  - `WeightSchedule.cooldown(base_weights, cooldown_weights, start_at=..., end_at=..., unit=..., interpolation=...)`
- `exhaustion_policy`: `"stop"`, `"repeat"`, `"reshuffle_on_repeat"`, or `"redistribute"` (global, sequence, or per-source dict), plus `max_repeats`.
- **50+ source scaling:** parallel startup (`ThreadPoolExecutor`), shared `max_cache_size` budget, lazy activation for `weight == 0` sources (closed when weight drops to `0`), and explicit `.close()`.
- `rng_mode="counter"`: stateless counter-based PRNG for exact O(1) random-access resume.
- Token-aware weighting: `weight_mode="tokens"` with `tokens_per_byte`, `tokens_per_sample`, or `tokenizer` + `calibration_samples` (`estimate_tokens_per_byte`).

### `WeightScheduler` (PyTorch `lr_scheduler`-style)

All exported from `litdata` (and `litdata.streaming.weight_scheduler` / `litdata.pipeline`):

- `MultiStepWeightScheduler` — step / linear / cosine transitions across `{step: weights}` milestones
- `LinearWeightScheduler` — linear ramp between start and end weights
- `CosineAnnealingWeightScheduler` — cosine anneal between start and end weights
- `CooldownWeightScheduler` — base weights until `start_at`, then transition to cooldown weights
- `LambdaWeightScheduler` — user callable `fn(step) -> weights`
- `SequentialWeightScheduler` — compose multiple schedulers sequentially
- `LossAdaptiveWeightScheduler` — online loss-adaptive mixing (DoReMi-style `step(losses=...)`)

Attach to a `StreamingDataLoader`, `CombinedStreamingDataset`, `Pipeline`, or `DynamicMixtureController`. State is automatically saved inside and restored from target `state_dict()` / `load_state_dict()` and merged across elastic resizes (or saved/restored standalone via `scheduler.state_dict()`).

## Composable `Pipeline` API

```python
from litdata import Pipeline, StreamingDataset, WeightSchedule

pipe = (
    Pipeline.from_mixture(  # alias: Pipeline.mix(...)
        {"web": StreamingDataset("s3://bucket/web"), "code": StreamingDataset("s3://bucket/code")},
        schedule=WeightSchedule.cooldown(
            {"web": 0.7, "code": 0.3},
            {"web": 0.3, "code": 0.7},
            start_at=80_000,
            end_at=100_000,
            interpolation="cosine",
        ),
        num_lanes=64,
        exhaustion_policy="reshuffle_on_repeat",
    )
    .tokenize(tokenizer, field="text", output_field="input_ids")
    .pack(seq_len=4096, flat=True)  # input_ids, position_ids, cu_seqlens, attention_mask
    .batch(batch_size=8)
    .with_runtime(runner="thread", num_workers=4)  # or "inline" / "process"
)

for batch in pipe:
    ...

ckpt = pipe.state_dict()
# Merge across ranks with Pipeline.merge_state_dicts(rank_ckpts) and reload on any topology
```

### Constructors & operators (`src/litdata/pipeline/pipeline.py`)

| Stage / method                                                                                                                                 | Notes                                                                                                                                                                                         |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Pipeline.from_path(path, ...)` / `Pipeline.from_dataset(ds, ...)`                                                                             | Single-source lane pipeline                                                                                                                                                                   |
| `Pipeline.from_mixture(sources, ...)` (alias `Pipeline.mix`)                                                                                   | Multi-source mixture (`weights`, `schedule`, `controller`, `weight_mode`, `exhaustion_policy`, `max_repeats`, `num_lanes`)                                                                    |
| `.map(fn, parallelism=1, ordered=True, batch_input=False)`                                                                                     | Stateless transform with optional parallelism and ordered reordering                                                                                                                          |
| `.filter(predicate)`                                                                                                                           | Per-lane filter preserving lineage                                                                                                                                                            |
| `.tokenize(tokenizer, field="text", output_field="input_ids", max_length=None, add_eos=True, parallelism=1)`                                   | Auto-detects fast batched Rust paths for `fastokens` (`encode_batch_flat`), `tuetoken` (`_core.encode_ordinary_batch`), `tiktoken` / `tiktoken-fast`, HuggingFace `tokenizers`, and callables |
| `.pack(seq_len, strategy="wrap", flat=True, pad_token_id=0, flush_every_k_chunks=8, field="input_ids", num_bins=16, homogeneity="none")`       | Online sequence/bin packing emitting FlashAttention `cu_seqlens`, `position_ids`, `attention_mask`, with resumable segment buffers                                                            |
| `.shuffle(buffer_size=1024, seed=42)`                                                                                                          | Deterministic lane-aware reservoir shuffle                                                                                                                                                    |
| `.ensure_mixture(target_weights, max_buffer_size=4096, weight_by="auto")`                                                                      | Post-filter / post-pack SWRR ratio corrector (`EnsureMixtureOp`)                                                                                                                              |
| `.batch(batch_size, drop_last=False, collate_fn=None)`                                                                                         | Per-lane NumPy/PyTorch/PyTree batching preserving ragged keys (`cu_seqlens`)                                                                                                                  |
| `.group_repeat(group_size, id_field="prompt_id", group_id_field="group_id", group_idx_field="group_idx")`                                      | Deterministic GRPO / RLOO group rollout expansion                                                                                                                                             |
| `.mix_replay(replay_buffer, ...)` + `ReplayBuffer`                                                                                             | Thread-safe online RL replay mixing (`litdata.pipeline.ReplayBuffer`, uniform or prioritized)                                                                                                 |
| `.dynamic_mixture(controller)` / `.set_weights(...)` / `.get_weights()`                                                                        | Live weight updates via `DynamicMixtureController` (supports `update_weights()` & `update_from_losses()`)                                                                                     |
| `.with_runtime(num_workers=..., runner=..., backend=..., world_size=..., rank=..., lane_policy=..., prefetch_factor=...)` (alias `.configure`) | Execution config without altering per-lane stream determinism (`runner` ∈ `"inline" \| "thread" \| "process"`)                                                                                |
| `.explain()`                                                                                                                                   | Prints stage topology, parallelism, and estimated per-lane memory                                                                                                                             |
| `.state_dict()` / `.load_state_dict(state)` / `Pipeline.merge_state_dicts(states)`                                                             | O(L) cross-topology checkpointing                                                                                                                                                             |

For decoupled multi-actor RL rollouts over zero-copy shared memory, see `Iceoryx2RolloutChannel` in `src/litdata/streaming/ipc_iceoryx2.py`.
