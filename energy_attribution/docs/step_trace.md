# Step trace: per-step, per-request records for energy attribution

The scheduler can write a trace of every forward pass ("step") together with the
work each request contributed to it. Combined with a power sampler (NVML for
GPU, later RAPL for CPU/DRAM), this lets us split measured energy across
requests that were batched together. See [PLAN.md](../PLAN.md) for the overall
approach (phases 1-4).

- Implementation: `python/sglang/srt/managers/scheduler_components/step_tracer.py`
- Test client and validator: [`tools/step_trace_client.py`](../tools/step_trace_client.py)

## Status

| Configuration | Status |
|---|---|
| Prefill / decode / chunked prefill / mixed chunk, with or without `--disable-overlap-schedule` | Supported; validated on RTX 4090 |
| Retraction | Recorded (`retraction_count`), not yet exercised in tests |
| Speculative decoding, DP attention, PP, PD disaggregation | Out of scope: steps are written with `owners_traced: false` and no owner rows |

## Enabling it

The tracer is off by default. When it is off, the hooks are no-ops.

| Env var | Default | Meaning |
|---|---|---|
| `SGLANG_ENABLE_STEP_TRACE` | `0` | Turn tracing on. |
| `SGLANG_STEP_TRACE_DIR` | `/tmp/sglang_step_trace` | Output directory. |
| `SGLANG_STEP_TRACE_FLUSH_STEPS` | `256` | Buffered records are written after this many steps, and whenever the scheduler goes idle. |
| `SGLANG_STEP_TRACE_REANCHOR_INTERVAL_S` | `10.0` | How often (at most) to re-pair the GPU clock with the host clock. |
| `SGLANG_STEP_TRACE_PREFIX_ORACLE` | `0` | Test runs only: check `prefix_sources` against the KV slots each cache hit reads (see "Checking prefix provenance"). Copies GPU tensors to the host every step. |

For a complete Docker launch command, see
[Running a traced experiment](../README.md#running-a-traced-experiment-docker)
in the README. Pointing `SGLANG_STEP_TRACE_DIR` into the mounted repo makes the
trace visible outside the container; the default `/tmp` is container-local and
needs `docker cp`.

Each scheduler process writes one file:
`step_trace.<rank_tag>.<pid>.jsonl`, e.g. `step_trace.dp0_tp0_pp0.3048.jsonl`.
A new server launch writes a new file.

## Clock

All `*_ns` fields in the trace use the host's `CLOCK_MONOTONIC_RAW`, **not**
`time.monotonic_ns()` (`CLOCK_MONOTONIC`):

- Under WSL2, `CLOCK_MONOTONIC` is slewed by 2-4% relative to the GPU event
  timer, and the rate jumps between regimes. `CLOCK_MONOTONIC_RAW` tracked the
  GPU timer to about 0.1% (measured on an RTX 4090).
- Any data you want to join with the trace (power samples, client timestamps)
  must use the same clock: `time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)`.

GPU execution times come from CUDA events. They are converted to host time with
an **anchor**: drain the GPU, record an event, and bracket its completion with
two host clock reads. Half the bracket width is the anchor's uncertainty,
typically 50-110 µs. Anchors are re-taken only when the GPU is idle, so they add
no stall to running steps.

## Trace format

JSON Lines. Every line has a `kind` field: `meta`, `anchor`, `step` or `owner`.

```python
import pandas as pd

df = pd.read_json("step_trace.dp0_tp0_pp0.3048.jsonl", lines=True)
steps = df[df.kind == "step"]
owners = df[df.kind == "owner"]
per_step = owners.merge(steps, on="step_id", suffixes=("", "_step"))
```

### `meta` (first line, once per file)

| Field | Meaning |
|---|---|
| `schema_version` | Trace format version (currently `1`). |
| `clock` | Time base of all `*_ns` fields (`CLOCK_MONOTONIC_RAW`). |
| `pid`, `rank_tag` | Scheduler process that wrote the file. `dp0_tp0_pp0` = data-parallel rank 0, tensor-parallel rank 0, pipeline rank 0. |
| `gpu_id`, `device_name` | GPU this scheduler drives. |
| `device_uuid` | Same `GPU-...` format NVML reports (`nvmlDeviceGetUUID`), so a power sampler can pick the right device. |
| `enable_overlap` | Whether the overlap scheduler was on. |
| `time_source` | `cuda_event` = step times come from GPU events; `host` = no GPU available, host timestamps used instead. |

### `anchor` (at startup, then at most every `REANCHOR_INTERVAL_S` while idle)

| Field | Meaning |
|---|---|
| `anchor_id` | Sequential ID; each `step` names the anchor its times were converted with. |
| `host_ns` | Host time paired with the anchor's GPU event. |
| `uncertainty_ns` | ± error of that pairing. |

### `step` (one per forward pass)

A step is one execution of the model over a batch.

| Field | Meaning |
|---|---|
| `step_id` | Forward-pass counter; joins to `owner` rows. |
| `forward_mode` | `EXTEND` = prefill, `DECODE` = one token per request, `MIXED` = prefill and decode in the same pass. |
| `batch_size` | Number of requests in the step. |
| `t_start_ns`, `t_end_ns` | **When the GPU executed the step.** This is the window to use for energy attribution. |
| `host_launch_begin_ns`, `host_launch_end_ns` | When the CPU started and finished launching the step. Under the overlap scheduler this window differs from the GPU window and must not be used as GPU time. |
| `host_result_ns` | When the CPU finished processing the step's result. |
| `anchor_id` | Anchor used to convert `t_start_ns` / `t_end_ns`. |
| `num_prefill_reqs`, `num_decode_reqs` | Requests in the step that were prefilling vs decoding. |
| `prefill_tokens`, `decode_tokens` | New tokens computed in each phase. |
| `cached_tokens` | Prefix tokens the prefilling requests reused instead of recomputing. |
| `kv_read_tokens` | Earlier KV-cache tokens read by attention, summed over all requests (the "context" work, as opposed to new tokens). |
| `overlap_enabled` | Whether the overlap scheduler was on. |
| `evicted_tokens` | Tokens the prefix cache evicted since the previous step was prepared. Non-zero means a builder in `prefix_sources` may be stale (see below). |
| `owners_traced` | `false` = unsupported mode; the step has no `owner` rows. |

### `owner` (one per request per step)

| Field | Meaning |
|---|---|
| `step_id`, `rid` | Which step and which request. `rid` is SGLang's request ID; set it yourself (`"rid"` in `/generate`) to join with client-side data. |
| `phase` | `prefill` or `decode`. |
| `selected_tokens` | New tokens computed for this request in this step: the chunk size for prefill, always 1 for decode. |
| `context_len` | KV length after the step (earlier tokens + new ones). `context_len - selected_tokens` is what attention read. |
| `cached_tokens` | Prefix tokens reused in this step instead of recomputed: radix-cache hits, or earlier chunks of a chunked prefill. |
| `prior_prefix_tokens` | Part of `cached_tokens` this request already held in an earlier step: its own earlier chunks, or a radix-cache hit already counted for an earlier chunk. `cached_tokens - prior_prefix_tokens` is the work newly reused from other requests in this step; the canonical trace reports that as `cache_reused_tokens`. |
| `prefix_sources` | Who computed the newly reused tokens: `[[builder_rid, tokens], ...]` in prompt order, summing to `cached_tokens - prior_prefix_tokens`. `builder_rid` is `null` when the tracer does not know (see "Prefix provenance"). Empty for decode rows. |
| `req_cached_tokens` | Running total of the request's radix-cache hits. |
| `is_chunked` | `true` if the prompt is too long for one step and this is not its last chunk. |
| `retraction_count` | How often the request was evicted for memory and recomputed. Non-zero means some prefill work was repeated. |

### Example

```json
{"kind":"step","step_id":31,"forward_mode":"MIXED","batch_size":2,
 "t_start_ns":7898211629569,"t_end_ns":7898234017264, ...
 "num_prefill_reqs":1,"num_decode_reqs":1,"prefill_tokens":787,"decode_tokens":1,
 "cached_tokens":0,"kv_read_tokens":909, ...}
```

Two requests ran in one pass for 22.4 ms of GPU time. One request prefilled 787
new tokens and the other decoded one token. Together, attention read 909 earlier
KV tokens. The step's two `owner` rows (`step_id: 31`) give the per-request
split, which is the input for attributing that step's energy.

### Prefix provenance

The radix cache reports how many tokens a request reused, not whose
computation they came from. The tracer keeps its own index for that
([`prefix_provenance.py`](../../python/sglang/srt/managers/scheduler_components/prefix_provenance.py)):
a radix tree over token ids that records, for each token, the request whose
computation of it the cache holds. Storing the builder in the cache's own
nodes would mean changing the Rust TreeCore, which is what serves by default.

- At each prefill step the tracer looks up the builders of the newly reused
  tokens, then records the request as builder of the tokens it computes.
- When a request finishes, its output tokens are recorded. SGLang caches them
  then, and under the overlap scheduler output ids are only final then.
- Entries are kept apart by `extra_key` and `cache_salt`, as the cache does.
- `flush_cache` resets the index along with the cache.

Which builder the index keeps when a request computes tokens it already
knows:

- **After an eviction, the new builder takes over.** SGLang computes only
  what its cache does not hold. If the earlier computation had been cached
  when the request was scheduled, it was evicted since, and later hits reuse
  the new copy. Evictions do happen in our runs (A100 and RTX 4090); without
  this rule about 2.5% of reused tokens were credited to a builder whose copy
  was gone.
- **A duplicate keeps the first builder.** If the earlier computation was not
  cached yet (same step, or the previous step under the overlap scheduler,
  which schedules before the previous result is processed), both requests
  computed the tokens. SGLang inserts results in batch order and keeps the
  first copy, so the first registered builder stays. This happens when the
  first requests of a run compute a shared system prompt together.

The tracer knows which steps are cached: `on_result` runs after SGLang has
inserted a step's results. Replayed on recorded runs with token ids rebuilt
offline, every reused token gets a builder. The duplicate rule follows
SGLang's insertion order from its code; a normal trace cannot show which copy
a later hit used. The KV-slot check below can.

Known limits:

- Mirrors the cache's matching rule (a token's KV depends on exactly the
  tokens before it) and its insertion points, not its memory policy.
  Re-check both when rebasing onto a newer SGLang. Steps with
  `evicted_tokens > 0` show where evictions happened.
- **Unknown builders** (`null`) mean tokens the tracer never saw computed, for
  example from before tracing started. Unexpected `null`s are the first sign
  that SGLang's caching changed in a way the index does not follow: re-check
  it when rebasing onto a newer SGLang.
- Memory grows with the distinct tokens of a run, about 8 bytes per token.

The canonical lifecycle file carries the same information as `marker`
records, which the attribution processor skips:
`prefix_cache_evict` (per step with evictions: `logical_step_id`,
`evicted_tokens`, `evicted_tokens_total`), `prefix_cache_reset`, and at
shutdown `prefix_provenance_summary` (`prefix_reused_tokens`,
`prefix_unknown_builder_tokens`, `cache_evicted_tokens`). The native
`.health.json` repeats the summary under `prefix_provenance`. A harness that
collects the trace before stopping the engine (ours does), or a scheduler
that is killed, never gets the shutdown summary, so the same totals are also
written while the engine runs, as `prefix_provenance_counters` markers:
every 1000 steps and when the scheduler goes idle, if they changed. The last
one holds the run's totals.

#### Checking prefix provenance

Two checks, one for each way the index could be wrong:

1. **Does the tree do what the rules say?**
   [`test_prefix_provenance_reference.py`](../tests/test_prefix_provenance_reference.py)
   runs 300 random registration histories (shared prefixes, divergence inside
   nodes, recomputation, duplicates, ranges cut mid-node, two namespaces)
   through the index and through a naive reference that stores every full
   token prefix in a dict. Both must agree on every lookup. To check that the
   test can fail, a dozen deliberate bugs were put into the tree one at a time
   (takeover off by one step, no cut at a range end, a split dropping its
   step, ...); it caught each of them.
2. **Do the rules match what SGLang's cache does?** Set
   `SGLANG_STEP_TRACE_PREFIX_ORACLE=1` for a test run
   ([`prefix_oracle.py`](../../python/sglang/srt/managers/scheduler_components/prefix_oracle.py)).
   The tracer then also labels every KV slot with the request that last wrote
   it (`out_cache_loc` of each step) and reads the labels of the slots a cache
   hit points to (`req.prefix_indices`). A slot holds what its last writer
   computed, so these labels are the builders whose KV the request actually
   reads, whatever the cache did: evict, keep one copy of a duplicate, split
   nodes. Neither the token ids nor the index's rules are involved. Works with
   the default Rust TreeCore.

   Each prefill row whose `prefix_sources` disagrees writes a
   `prefix_oracle_mismatch` marker (`request_id`, `logical_step_id`,
   `traced`, `kv_slots`, `disagreeing_tokens`). The counter markers, the
   summary marker and `.health.json` add `oracle_checked_tokens`,
   `oracle_disagreeing_tokens`, `oracle_disagreeing_owners` and
   `oracle_skipped_steps`. A `prefix_oracle_enabled` marker at start-up shows
   that the check ran. A run passes when it has that marker, and the last
   `prefix_provenance_counters` marker has `oracle_disagreeing_tokens` 0,
   `oracle_skipped_steps` 0 and `oracle_checked_tokens` equal to its
   `prefix_reused_tokens`.

   Run it without the hierarchical cache (HiCache, off by default): KV it
   loads back from host memory, including retraction backups, which only
   exist with HiCache, is copied into slots, not computed there, so those
   slots keep a stale label. With tensor parallelism each GPU runs the check,
   but only rank 0 writes markers; the other ranks report in their native
   `.health.json` (needs `SGLANG_ENABLE_STEP_TRACE=1`).

### Things that look odd but are expected

- **The first step is usually a tiny prefill** (e.g. 6 tokens). That is the
  server's own warmup or health-check request; its `rid` is not one of yours.
- **`t_start_ns` can be slightly before `host_launch_begin_ns`** (tens of µs).
  That is within the anchor's uncertainty, not real reordering.

## Validating a trace

[`tools/step_trace_client.py`](../tools/step_trace_client.py) sends a concurrent workload with
fixed `rid`s and checks the trace against what the server reported.

```bash
# Send requests; writes one entry per request to the manifest
python energy_attribution/tools/step_trace_client.py send --url http://localhost:30000 --out manifest.json \
    --num-requests 160 --concurrency 48 --max-new-tokens 512 --arrival-spread-s 20

# Check the trace against the manifest
python energy_attribution/tools/step_trace_client.py check --manifest manifest.json \
    --trace /tmp/sglang_step_trace/step_trace.dp0_tp0_pp0.<pid>.jsonl
```

Use `--enable-mixed-chunk` and a small `--chunked-prefill-size` (e.g. 1024) on
the server to exercise mixed and chunked steps.

### `manifest.json` (written by `send`)

One entry per request, as reported by the server.

| Field | Meaning |
|---|---|
| `rid` | Request ID chosen by the client (`st-<random>-<index>`); joins to `owner.rid`. |
| `prompt_tokens` | Prompt length in tokens. |
| `completion_tokens` | Tokens generated. The client sets `ignore_eos`, so this equals `max_new_tokens`. |
| `cached_tokens` | Prompt tokens served from the radix cache. Even-numbered requests share a long prefix, so they get large hits. |
| `finish_reason` | Why generation stopped (`length` here). |
| `client_send_ns`, `client_recv_ns` | Client-side send/receive times on `CLOCK_MONOTONIC_RAW`. Comparable with the trace only if the client ran on the server host. |

### What `check` verifies

- Per request (skipped if it was retracted):_snapshot_owners_snapshot_owners
  - prefill tokens computed + prefix reused = `prompt_tokens`;
  - prefix reused = server's `cached_tokens`;
  - number of decode rows = `completion_tokens - 1` (the prefill step produces the first token), plus 1 under overlap (a finished request rides along for one discarded step);
  - the last prefill chunk is not marked `is_chunked`.
- Per step:
  - positive duration;
  - number of owner rows = `batch_size`;
  - owner tokens sum to the step totals.
- Steps do not overlap in time (forwards run one after another on one stream, in both modes).
- Without overlap only: each GPU window lies inside its host window (launch begin to result), within the anchor uncertainty plus `--clock-tolerance-ns`.

It also prints coverage (mixed steps, chunked rows, prefix-reuse rows), so you
can see which code paths a run actually exercised.
