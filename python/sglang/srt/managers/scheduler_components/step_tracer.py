"""Native SGLang and canonical traces from one frozen ownership/timing source.

Preserves PR #1's meta/anchor/step/owner wire contract and its checker/plots.
The optional shared SDK resolves one event pair per execution. Native envelopes
are diagnostics; only canonical constituent intervals enter energy allocation.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.prefix_provenance import (
    PrefixProvenance,
    namespace,
    token_ids,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel

NATIVE_FORMAT = "sglang.step-trace.native"


@dataclass(frozen=True)
class OwnerSnapshot:
    rid: str
    phase: str
    selected_tokens: int
    context_len: int
    cached_tokens: int
    req_cached_tokens: int
    is_chunked: bool
    retraction_count: int
    recompute_tokens: int = 0
    # Part of cached_tokens this request already held in an earlier step: its
    # own earlier chunks, or a cache hit already counted in an earlier chunk.
    prior_prefix_tokens: int = 0
    # Who computed the newly reused tokens: ((builder rid or None, tokens), ...),
    # summing to cached_tokens - prior_prefix_tokens. None = builder unknown.
    prefix_sources: tuple = ()
    # Whether the engine populates a shared prefix cache at all. Without it,
    # computed prompt tokens build nothing reusable, so no build role exists.
    prefix_caching: bool = True

    def native(self, step_id):
        return {"kind": "owner", "step_id": step_id, **asdict(self)}

    def canonical(self):
        n = self.selected_tokens
        # Shared-prefix role for builder-pays attribution, mirroring the vLLM
        # tracer: the cache-supplied prompt tokens are the hit, the prompt
        # tokens this step computes are the build, and building wins a step
        # that does both. Without a prefix cache there is no build to charge
        # and the fields stay absent, as the protocol expects.
        hit = self.req_cached_tokens
        built = n if self.phase == "prefill" else 0
        if self.prefix_caching:
            role = "build" if built else ("hit" if hit else None)
            build_tokens, hit_tokens = built, hit
        else:
            role = build_tokens = hit_tokens = None
        return {
            "request_id": self.rid,
            "phase": self.phase,
            "computed_tokens": n,
            "prefill_tokens": n if self.phase == "prefill" else 0,
            "decode_tokens": n if self.phase == "decode" else 0,
            "context_tokens": self.context_len,
            "recompute_tokens": self.recompute_tokens,
            # New reuse of others' work in this step; cached_tokens also counts
            # what this request held from earlier steps.
            "cache_reused_tokens": self.cached_tokens - self.prior_prefix_tokens,
            "prefix_sources": [[builder, count] for builder, count in self.prefix_sources],
            "prefix_role": role,
            "prefix_build_tokens": build_tokens,
            "prefix_hit_tokens": hit_tokens,
            "radix_cache_hits_total": self.req_cached_tokens,
            "retraction_count": self.retraction_count,
            "is_chunked": self.is_chunked,
            "kv_read_token_pairs": n * (self.context_len - n) + n * (n + 1) // 2,
            "flops_estimate": None,
            "read_bytes_estimate": None,
            "write_bytes_estimate": None,
        }


@dataclass(frozen=True)
class StepSnapshot:
    step_id: int
    forward_mode: str
    batch_size: int
    owners: tuple[OwnerSnapshot, ...]
    owners_traced: bool
    host_launch_begin_ns: int
    # Tokens the prefix cache evicted since the previous step was prepared.
    evicted_tokens: int = 0


class NoopStepTracer:
    def launch_scope(self, batch):
        return nullcontext()

    def sample_scope(self, batch):
        return nullcontext()

    def prepare(self, batch):
        pass

    def on_launch_begin(self, batch):
        pass

    def on_launch_end(self, batch):
        pass

    def on_sample_begin(self, batch):
        pass

    def on_sample_end(self, batch):
        pass

    def on_delayed_sample(self, batch):
        pass

    def on_result(self, batch):
        pass

    def on_idle(self):
        pass

    def on_schedule(self):
        pass

    def on_chunk_stash(self, req):
        pass

    def on_cache_reset(self):
        pass

    def arrive(self, req, is_retracted=False):
        pass

    def abort(self, req):
        pass

    def close(self):
        pass


class SchedulerStepTracer:
    def __init__(
        self, *, gpu_id, enable_overlap, forward_stream, supported_profile, tree_cache=None,
        prefix_caching=True,
    ):
        try:
            from request_energy import clock
            from request_energy.instrumentation import CudaStepTracer, LifecycleTracer
            from request_energy.trace import TraceWriter
        except ImportError as error:
            raise RuntimeError(
                "Tracing requires llm-request-energy 0.2.1 in the engine environment; "
                "install it from https://github.com/hm-green-it-lab/inference-energy-attributor"
            ) from error
        if not hasattr(LifecycleTracer, "fail"):
            raise RuntimeError("Tracing requires llm-request-energy >= 0.2.1; upgrade the SDK")

        self.clock = clock
        self._lock = threading.RLock()
        self._idle, self._closed = True, False
        self._failure = None
        self.prepared, self.recompute_ranges = {}, {}
        self.known = set()
        # Prefix provenance and cache eviction. Only the scheduler thread
        # touches these (prepare/on_result), so they need no lock.
        self.provenance = PrefixProvenance()
        # Per request: how far its prefill is registered as built by it, so
        # finish registers only the output it generated after that.
        self.prefilled_to = {}
        # Last step whose results SGLang has inserted into its prefix cache:
        # on_result runs after process_batch_result has cached them.
        self.cached_through = 0
        # cached_through when the current batch was scheduled. Results may be
        # processed between scheduling and prepare, so prepare must not read
        # the live value.
        self.scheduled_through = 0
        # Per request: (scheduled_through of its first chunk, whether that
        # match hit its cap). The first chunk is the only one that matches
        # the prefix cache; later chunks keep that watermark and the cap
        # status. Cleared with the rest of the match state on retraction,
        # abort, finish and cache reset.
        self.matched_through = {}
        # Middle chunks of a chunked prefill, keyed by rid: (key, seq, start,
        # end, step, match_through) of the range the chunk computes, with the
        # original match watermark. Middle chunks enter the cache only at the
        # stash in the next scheduling iteration, so their registration is
        # deferred to on_chunk_stash instead of happening here.
        self.pending_chunks: dict[str, tuple] = {}
        self.tree_cache = tree_cache
        # Whether computed prompt tokens populate a shared prefix cache;
        # without it no owner carries a build role (see OwnerSnapshot).
        self.prefix_caching = prefix_caching
        self._evicted_seen = self._evicted_total()
        self.counters = {
            "prefix_reused_tokens": 0,
            "prefix_unknown_builder_tokens": 0,
            "cache_evicted_tokens": 0,
        }
        self.native = self.lifecycle = None
        self.enable_overlap = enable_overlap
        self.stream = forward_stream if enable_overlap else None
        self.supported_profile = supported_profile
        canonical = bool(os.environ.get("REQUEST_ENERGY_TRACE_DIR"))
        parallel = get_parallel()
        self.device = CudaStepTracer(
            "sglang",
            f"tp{parallel.tp_rank}",
            device=gpu_id,
            emit_canonical=canonical,
            on_observation=self._on_observation,
            on_anchor=self._on_anchor,
            reanchor_when=self._can_reanchor,
            reanchor_seconds=envs.SGLANG_STEP_TRACE_REANCHOR_INTERVAL_S.get(),
        )
        if canonical and parallel.tp_rank == 0:
            self.lifecycle = LifecycleTracer("sglang", "scheduler")
        if envs.SGLANG_ENABLE_STEP_TRACE.get():
            directory = Path(envs.SGLANG_STEP_TRACE_DIR.get())
            if (
                canonical
                and directory.resolve() == Path(os.environ["REQUEST_ENERGY_TRACE_DIR"]).resolve()
            ):
                raise RuntimeError("Native and canonical trace directories must differ")
            rank = f"dp{parallel.dp_rank or 0}_tp{parallel.tp_rank}_pp{parallel.pp_rank}"
            name = f"step_trace.{rank}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            self.path = directory / (name + ".jsonl")
            self.health_path = directory / (name + ".health.json")
            self.native = TraceWriter(
                self.path,
                {
                    "format_id": NATIVE_FORMAT,
                    "producer_id": name,
                    "role": "engine_native",
                    "clock": clock.CLOCK,
                    "boot_id": clock.boot_id(),
                    "pid": os.getpid(),
                    "rank_tag": rank,
                    "gpu_id": gpu_id,
                    "device_name": self.device.device_name,
                    "device_uuid": self.device.device_id,
                    "enable_overlap": enable_overlap,
                    "time_source": "cuda_event",
                },
                flush_records=envs.SGLANG_STEP_TRACE_FLUSH_STEPS.get(),
            )
            self._on_anchor(
                {
                    "kind": "anchor",
                    "anchor_id": self.device.anchor_id,
                    "host_ns": self.device.anchor_host_ns,
                    "uncertainty_ns": self.device.anchor_uncertainty_ns,
                }
            )
        atexit.register(self.close)

    def _can_reanchor(self):
        # The shared resolver checks this idle gate before its time threshold.
        # Catch asynchronous disk failures even after the last step was queued.
        if self.native:
            health = self.native.health()
            if health["error"] or health["dropped_records"]:
                raise RuntimeError("Native trace writer failed; attribution is invalid")
        with self._lock:
            return self._idle and not self.prepared

    def _native_emit(self, record):
        if self.native and not self.native.emit(record):
            raise RuntimeError("Native trace queue overflow; attribution is invalid")

    def _on_anchor(self, record):
        with self._lock:
            self._native_emit(record)

    def _marker(self, event, **fields):
        """A canonical marker in the lifecycle file; the processor skips markers.

        Emitted under the lifecycle lock, like its request events, so the
        timestamp cannot precede a progress promise already written.
        """
        lifecycle = self.lifecycle
        if lifecycle is None:
            return
        with lifecycle._lock:
            lifecycle.writer.emit(
                {"kind": "marker", "event": event, "time_ns": self.clock.now_ns(), **fields}
            )

    def _evicted_total(self):
        return int(getattr(self.tree_cache, "evicted_tokens_total", 0) or 0)

    def _take_evicted(self, step_id):
        """Tokens the prefix cache evicted since the previous step."""
        total = self._evicted_total()
        evicted, self._evicted_seen = max(0, total - self._evicted_seen), total
        if evicted:
            self.counters["cache_evicted_tokens"] += evicted
            self._marker(
                "prefix_cache_evict",
                logical_step_id=str(step_id),
                evicted_tokens=evicted,
                evicted_tokens_total=total,
            )
        return evicted

    def _prefix_sources(self, req, start, before, end, step, chunked=False):
        """Builders of the newly reused tokens [start, before); then record
        this request as builder of the tokens it computes now, [before, end).

        Tokens already credited are judged against the cache as the request
        matched it, not as it is now: a copy cached since is a duplicate.
        A fresh match that hit its cap recomputes the tail even when the
        cache holds it; that is not eviction evidence, so known builders
        stay there (register_capped). The cap status rides in
        matched_through and carries across continuation chunks, clearing
        when the request matches again. A middle chunk of a chunked
        prefill (chunked=True) is not registered here: its tokens enter
        the cache only at the stash in the next scheduling iteration, so
        the range is deferred to on_chunk_stash.
        """
        seq = token_ids(req)
        entry = self.matched_through.get(req.rid)
        if entry is None:
            # First chunk: keep the match watermark and whether the match hit
            # its cap (Req._compute_max_prefix_len) across all continuation
            # chunks.
            capped = seq is not None and before >= _max_prefix_len(req, len(seq))
            entry = (self.scheduled_through, capped)
            self.matched_through[req.rid] = entry
        matched_through, matched_capped = entry
        if seq is None:
            sources = ((None, before - start),) if start < before else ()
        else:
            key = namespace(req)
            sources = self.provenance.sources(key, seq, start, before) if start < before else ()
            if chunked:
                self.pending_chunks[req.rid] = (
                    key, seq, before, end, step, matched_through,
                )
            elif matched_capped:
                self.provenance.register_capped(
                    key, seq, before, end, req.rid, step=step
                )
            else:
                self.provenance.register(
                    key, seq, before, end, req.rid, step=step, cached_through=matched_through
                )
            self.prefilled_to[req.rid] = max(self.prefilled_to.get(req.rid, 0), end)
        self.counters["prefix_reused_tokens"] += sum(count for _, count in sources)
        self.counters["prefix_unknown_builder_tokens"] += sum(
            count for builder, count in sources if builder is None
        )
        return sources

    def arrive(self, req, is_retracted=False):
        self.matched_through.pop(req.rid, None)  # A retracted request matches again.
        self.pending_chunks.pop(req.rid, None)
        if self.lifecycle:
            if req.rid not in self.known:
                self.lifecycle.request(req.rid, "arrive", client_id=req.rid)
                self.known.add(req.rid)
            if is_retracted:
                self.lifecycle.request(req.rid, "release")

    def abort(self, req):
        """Drop the request's match and chunk state on abort.

        Shadow nodes the request already registered stay: tokens cached
        before the abort remain in the radix cache and keep their builder,
        and recomputation after an abort heals over via the watermark rule.
        Tokens the engine inserts at release time (release_kv_cache with
        is_insert) are not observed here. The measured workloads (W1-W6
        replayed by aiperf) do not abort requests - no client cancels,
        request-timeout envs default off, queue limit not reached - so this
        divergence does not arise in the measured runs; deployments with
        client cancels or request timeouts can see unknown-builder reports
        for abort-released tokens.
        """
        if self.lifecycle and req.rid in self.known:
            self.lifecycle.request(req.rid, "cancel", outcome="aborted")
        self.known.discard(req.rid)
        self.recompute_ranges.pop(req.rid, None)
        self.prefilled_to.pop(req.rid, None)
        self.matched_through.pop(req.rid, None)
        self.pending_chunks.pop(req.rid, None)

    def prepare(self, batch):
        # Reject before creating holds/snapshots: ownership flags alone cannot
        # make a path with no matching GPU start/end safe to trace.
        owners, supported = _snapshot_native_owners(batch)
        if not supported:
            raise RuntimeError(
                "Tracing requires dense text EXTEND/MIXED/DECODE batches; "
                "speculation, beams, multimodal, streaming sessions and other "
                "forward modes are unsupported"
            )
        if self.device.health()["error"]:
            raise RuntimeError("GPU trace resolver failed")
        if self.lifecycle:
            self.lifecycle.hold(str(batch.forward_iter))
        evicted = self._take_evicted(batch.forward_iter)
        updated = []
        # Owners follow batch.reqs order in every supported forward mode.
        for owner, req in zip(owners, batch.reqs, strict=True):
            rid = owner.rid
            if self.lifecycle:
                self.lifecycle.admit(rid, client_id=rid)
                self.known.add(rid)
            before, end = owner.context_len - owner.selected_tokens, owner.context_len
            ranges = self.recompute_ranges.get(rid, [])
            repeated = sum(max(0, min(end, right) - max(before, left)) for left, right in ranges)
            # The cached prefix is [before - cached, before). The request held
            # [0, held) in earlier steps: cache hits start at 0 and its own
            # chunks follow on contiguously, so held is the furthest it computed.
            # That part is not new reuse (SGLang's own counter agrees).
            prefix = before - owner.cached_tokens
            held = max((right for _, right in ranges), default=0)
            prior_prefix = max(0, min(before, held) - prefix)
            sources = ()
            if owner.phase == "prefill":
                sources = self._prefix_sources(
                    req, prefix + prior_prefix, before, end, batch.forward_iter,
                    chunked=owner.is_chunked,
                )
            merged = []
            for left, right in sorted([*ranges, (before, end)]):
                if merged and left <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
                else:
                    merged.append((left, right))
            self.recompute_ranges[rid] = merged
            updated.append(
                replace(
                    owner,
                    recompute_tokens=repeated,
                    prior_prefix_tokens=prior_prefix,
                    prefix_sources=sources,
                    prefix_caching=self.prefix_caching,
                )
            )
        snapshot = StepSnapshot(
            batch.forward_iter,
            batch.forward_mode.name,
            len(batch.reqs),
            tuple(updated),
            supported and self.supported_profile,
            self.clock.now_ns(),
            evicted,
        )
        with self._lock:
            if len(self.prepared) >= 8192 or batch.forward_iter in self.prepared:
                raise RuntimeError("Invalid or excessive outstanding scheduler steps")
            self._idle = False
            self.prepared[batch.forward_iter] = {
                "snapshot": snapshot,
                "requests": tuple(batch.reqs),
                "expected": {"forward"},
                "intervals": {},
                "result_ns": None,
                "launch_end_ns": None,
                "started": set(),
                "ended": set(),
            }

    def _fail_scope(self, error):
        # Exception messages can contain user data; retain only the class name.
        self._failure = type(error).__name__
        if self.lifecycle:
            try:
                self.lifecycle.fail("engine_execution_scope_failed:" + self._failure)
            except RuntimeError:
                # A broken writer is already observable; preserve engine errors.
                pass

    @contextmanager
    def _execution_scope(self, batch, work_kind, *, begin):
        previous_step = getattr(batch, "forward_iter", None)
        try:
            if begin:
                self._begin(batch, work_kind)
            yield
            self._end(batch, work_kind)
        except BaseException as error:
            self._fail_scope(error)
            with self._lock:
                entry = self.prepared.get(getattr(batch, "forward_iter", None))
                owned = begin or getattr(batch, "forward_iter", None) != previous_step
                needs_end = (
                    owned
                    and entry is not None
                    and work_kind in entry["started"]
                    and work_kind not in entry["ended"]
                )
            if needs_end:
                try:
                    self._end(batch, work_kind)
                except BaseException as end_error:
                    error.add_note("Trace end also failed: " + type(end_error).__name__)
            raise

    def launch_scope(self, batch):
        # prepare/start run inside run_batch; end stays at its outer boundary.
        return self._execution_scope(batch, "forward", begin=False)

    def sample_scope(self, batch):
        return self._execution_scope(batch, "sampling", begin=True)

    def _begin(self, batch, work_kind):
        with self._lock:
            entry = self.prepared[batch.forward_iter]
            if work_kind in entry["started"]:
                raise RuntimeError("Duplicate trace execution begin: " + work_kind)
            entry["expected"].add(work_kind)
            snapshot = entry["snapshot"]
            owners = [o.canonical() for o in snapshot.owners]
        if work_kind == "sampling":
            owners = _sampling_owners(owners)
        # Do not hold the snapshot lock while entering the timer: its resolver
        # invokes our callback under the timer lock (the opposite lock order).
        self.device.begin(
            f"{snapshot.step_id}:{work_kind}",
            owners,
            stream=self.stream,
            supported=snapshot.owners_traced,
            work_kind=work_kind,
            logical_step_id=str(snapshot.step_id),
        )
        with self._lock:
            entry["started"].add(work_kind)

    def _end(self, batch, work_kind):
        with self._lock:
            entry = self.prepared.get(getattr(batch, "forward_iter", None))
            if entry is None or work_kind not in entry["started"]:
                raise RuntimeError("Trace execution end without begin: " + work_kind)
            if work_kind in entry["ended"]:
                raise RuntimeError("Duplicate trace execution end: " + work_kind)
            entry["ended"].add(work_kind)
        # Keep a reference: the resolver may retire the prepared entry here.
        self.device.end(f"{batch.forward_iter}:{work_kind}", stream=self.stream)
        if work_kind == "forward":
            with self._lock:
                entry["launch_end_ns"] = self.clock.now_ns()

    def on_launch_begin(self, batch):
        self._begin(batch, "forward")

    def on_launch_end(self, batch):
        self._end(batch, "forward")

    def on_sample_begin(self, batch):
        self._begin(batch, "sampling")

    def on_sample_end(self, batch):
        self._end(batch, "sampling")

    def on_delayed_sample(self, batch):
        # Actual deferred work has a sampling pair; no duplicate end event.
        pass

    def _on_observation(self, observation):
        record = observation.record()
        step_id = int(record["logical_step_id"])
        with self._lock:
            self.prepared[step_id]["intervals"][record["work_kind"]] = record
            self._finish_native(step_id)

    def _finish_native(self, step_id):
        # Snapshot lock held; never calls into the CUDA timer.
        entry = self.prepared[step_id]
        if entry["result_ns"] is None or entry["expected"] != entry["intervals"].keys():
            return
        s = entry["snapshot"]
        intervals = list(entry["intervals"].values())
        forward = entry["intervals"]["forward"]
        owners = s.owners if s.owners_traced else ()
        prefill = [o for o in owners if o.phase == "prefill"]
        decode = [o for o in owners if o.phase == "decode"]
        self._native_emit(
            {
                "kind": "step",
                "step_id": step_id,
                "logical_step_id": str(step_id),
                "forward_mode": s.forward_mode,
                "batch_size": s.batch_size,
                "t_start_ns": min(r["start_ns"] for r in intervals),
                "t_end_ns": max(r["end_ns"] for r in intervals),
                "host_launch_begin_ns": s.host_launch_begin_ns,
                "host_launch_end_ns": entry["launch_end_ns"],
                "host_result_ns": entry["result_ns"],
                "anchor_id": forward["anchor_id"],
                "uncertainty_ns": max(r["uncertainty_ns"] for r in intervals),
                "num_prefill_reqs": len(prefill),
                "num_decode_reqs": len(decode),
                "prefill_tokens": sum(o.selected_tokens for o in prefill),
                "decode_tokens": sum(o.selected_tokens for o in decode),
                "cached_tokens": sum(o.cached_tokens for o in prefill),
                "kv_read_tokens": sum(o.context_len - o.selected_tokens for o in owners),
                "overlap_enabled": self.enable_overlap,
                "evicted_tokens": s.evicted_tokens,
                "owners_traced": s.owners_traced,
                "execution_intervals": [
                    {
                        k: r[k]
                        for k in (
                            "execution_id",
                            "work_kind",
                            "start_ns",
                            "end_ns",
                            "anchor_id",
                        )
                    }
                    for r in intervals
                ],
            }
        )
        for owner in owners:
            self._native_emit(owner.native(step_id))
        del self.prepared[step_id]

    def on_result(self, batch):
        with self._lock:
            entry = self.prepared[batch.forward_iter]
            requests = entry["requests"]
            entry["result_ns"] = self.clock.now_ns()
            self._finish_native(batch.forward_iter)
        if self.lifecycle:
            self.lifecycle.release_hold(str(batch.forward_iter))
        # process_batch_result has inserted this step's prompts and finished
        # outputs into the prefix cache by now.
        inserted_through = self.cached_through
        self.cached_through = max(self.cached_through, batch.forward_iter)
        for req in requests:
            if req.finished():
                if self.lifecycle and req.rid in self.known:
                    self.lifecycle.request(
                        req.rid, "finish", outcome=type(req.finished_reason).__name__
                    )
                    self.known.remove(req.rid)
                self._register_output(req, batch.forward_iter, inserted_through)
                self.recompute_ranges.pop(req.rid, None)
                self.prefilled_to.pop(req.rid, None)
                self.matched_through.pop(req.rid, None)
                self.pending_chunks.pop(req.rid, None)

    def on_schedule(self):
        """Call before prefix matching: freeze which steps the cache holds."""
        self.scheduled_through = self.cached_through

    def on_chunk_stash(self, req):
        """Call when a chunked prefill's middle chunk is stashed into the
        cache (stash_chunked_request, at the next scheduling iteration).

        Registers the chunk's deferred range in insertion order, carrying
        the original match watermark: copies whose results were already
        processed (step at or below the live cached_through) inserted before
        this stash and stay, unless their copy was cached at the original
        match and the request nevertheless recomputes the position - that
        copy was evicted and the stash adopts the new one. Copies still
        pending (step above cached_through) insert after the stash and yield
        - under overlap the stash runs before the previous result is
        processed, without overlap after it. For cap-forced stashes (the
        match hit its cap) the eviction inference is disabled (match_through
        None): recomputation there is not eviction evidence, but pending
        registrations still yield to the stash because it inserts first.
        """
        pending = self.pending_chunks.pop(req.rid, None)
        if pending is None:
            return
        key, seq, start, end, step, match_through = pending
        entry = self.matched_through.get(req.rid)
        matched_capped = entry[1] if entry is not None else False
        self.provenance.register_stashed(
            key, seq, start, end, req.rid, step,
            self.cached_through,
            None if matched_capped else match_through,
        )

    def on_cache_reset(self):
        """flush_cache emptied the prefix cache: start provenance afresh."""
        self.provenance = PrefixProvenance()
        self.prefilled_to.clear()
        self.matched_through.clear()
        self.pending_chunks.clear()
        self._evicted_seen = self._evicted_total()
        self._marker("prefix_cache_reset")

    def _register_output(self, req, step, inserted_through):
        """Record a finished request as builder of the tokens it generated.

        SGLang caches a request's output when it finishes, and only then are
        its output ids final under the overlap scheduler. Only the decoded
        part is registered: its prefill tokens were registered when computed,
        and registering them again would take them back from a request that
        recomputed them since. An abort replaces the prompt with a stub, so
        aborted requests are skipped.
        """
        if type(req.finished_reason).__name__ == "FINISH_ABORT":
            return
        ranges = self.recompute_ranges.get(req.rid)
        seq = token_ids(req)
        if not ranges or seq is None:
            return
        held = max(right for _, right in ranges)
        decoded_from = self.prefilled_to.get(req.rid, 0)
        if decoded_from < held <= len(seq):
            # Decode generation is not evidence of eviction, so copies
            # already inserted stay; a prefill registered by a still-pending
            # later step (overlap run-ahead) inserts after this result and
            # yields - see register_finished.
            self.provenance.register_finished(
                namespace(req), seq, decoded_from, held, req.rid,
                step, inserted_through,
            )

    def on_idle(self):
        with self._lock:
            self._idle = True
        self.device.completed()
        if self.device.health()["error"]:
            raise RuntimeError("GPU/native trace resolver failed")

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.device.close()
        finally:
            if self.lifecycle:
                try:
                    # Run totals: the share of reused tokens without a known
                    # builder, and whether eviction could have made a builder
                    # stale (first computation wins in the provenance index).
                    self._marker("prefix_provenance_summary", **self.counters)
                except RuntimeError:
                    pass  # A failed writer is already reported by its own health.
                self.lifecycle.close()
            if self.native:
                try:
                    self.native.close()
                finally:
                    health = self.native.health()
                    health.update(
                        format_id=NATIVE_FORMAT,
                        outstanding_steps=len(self.prepared),
                        resolver=self.device.health(),
                        complete=not self.prepared
                        and self._failure is None
                        and not self.device.health()["error"]
                        and not health["error"]
                        and not health["dropped_records"],
                        execution_failure=self._failure,
                        prefix_provenance=dict(self.counters),
                    )
                    self.health_path.write_text(json.dumps(health) + "\n")


def _max_prefix_len(req, input_len):
    """Mirror of Req._compute_max_prefix_len: the longest prefix a fresh
    match may reuse. The tail beyond it is recomputed even on a full hit,
    so recomputing it says nothing about eviction. Keep in sync with the
    engine method; the streaming-session logprob override has already
    run by the time prepare sees the request.
    """
    max_prefix_len = input_len - 1
    dllm = getattr(req, "dllm_config", None)
    if dllm is not None and dllm.requires_separate_context_encoding:
        max_prefix_len = min(max_prefix_len, req.dllm_block_offset)
    if getattr(req, "return_logprob", False) and getattr(req, "logprob_start_len", -1) >= 0:
        max_prefix_len = min(max_prefix_len, req.logprob_start_len)
    return max(max_prefix_len, 0)


def _snapshot_native_owners(batch):
    """PR #1 ownership semantics; no GPU read or mutable request references."""
    if not batch.spec_algorithm.is_none() or getattr(batch, "beam_tail", None):
        return (), False
    if any(
        getattr(r, "beam_group", None) is not None or r.multimodal_inputs is not None
        for r in batch.reqs
    ):
        return (), False
    if any(
        getattr(getattr(r, "session", None), "streaming", False) for r in batch.reqs
    ):
        # Streaming sessions restore KV from their own session slot, not the
        # global radix cache this provenance index models; reject until
        # session-slot provenance is tracked.
        return (), False
    if batch.forward_mode.is_decode():
        if batch.seq_lens_cpu is None:
            return (), False
        rows = [
            (r, "decode", 1, int(n), 0, False)
            for r, n in zip(batch.reqs, batch.seq_lens_cpu[: len(batch.reqs)].tolist(), strict=True)
        ]
    elif batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
        decode_ids = {id(r) for r in batch.decoding_reqs or []}
        rows = [
            (
                r,
                "decode" if id(r) in decode_ids else "prefill",
                int(n),
                int(p + n),
                0 if id(r) in decode_ids else int(p),
                id(r) not in decode_ids and r is batch.chunked_req,
            )
            for r, p, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True)
        ]
    else:
        return (), False
    return tuple(
        OwnerSnapshot(
            r.rid,
            phase,
            n,
            context,
            cached,
            int(r.cached_tokens),
            chunked,
            int(r.retraction_count),
        )
        for r, phase, n, context, cached, chunked in rows
    ), True


def _snapshot_owners(batch):
    owners, supported = _snapshot_native_owners(batch)
    return [o.canonical() for o in owners], supported


def _sampling_owners(owners):
    """Canonical owners for the sampling interval of a step.

    sampling_owners zeroes the token work the sampler does not do. The
    shared-prefix fields need the same treatment: the build is recorded in
    the forward interval, and carried into the sampling interval it would
    count twice in SEAM's activity vector - the same hazard the vLLM tracer
    avoids for copy_operations.
    """
    from request_energy.instrumentation import sampling_owners

    return [
        {
            **owner,
            "prefix_role": None,
            "prefix_build_tokens": (
                0 if owner.get("prefix_build_tokens") is not None else None
            ),
            "prefix_hit_tokens": (
                0 if owner.get("prefix_hit_tokens") is not None else None
            ),
        }
        for owner in sampling_owners(owners)
    ]


def create_step_tracer(
    *, gpu_id, device, enable_overlap, forward_stream, supported_profile=True, tree_cache=None,
    prefix_caching=True,
):
    if not (envs.SGLANG_ENABLE_STEP_TRACE.get() or os.environ.get("REQUEST_ENERGY_TRACE_DIR")):
        return NoopStepTracer()
    parallel = get_parallel()
    if (
        device != "cuda"
        or not supported_profile
        or parallel.pp_size != 1
        or getattr(parallel, "dp_size", 1) > 1
    ):
        raise RuntimeError("Tracing requires supported single-host CUDA text generation")
    if getattr(tree_cache, "page_size", 1) != 1:
        # The provenance index is token-granular while the radix cache pages
        # at page_size tokens; above 1 the granularities disagree and cache
        # hits misattribute builders. Reject until the index is page-aware.
        raise RuntimeError(
            "Tracing requires page_size 1; the prefix provenance index is "
            "token-granular while the radix cache pages at page_size tokens"
        )
    return SchedulerStepTracer(
        gpu_id=gpu_id,
        enable_overlap=enable_overlap,
        forward_stream=forward_stream,
        supported_profile=True,
        tree_cache=tree_cache,
        prefix_caching=prefix_caching,
    )
