"""Native/canonical conformance without importing a serving runtime or CUDA."""

import importlib.util
import json
import sys
from dataclasses import FrozenInstanceError
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from request_energy.instrumentation import ExecutionObservation
from request_energy.trace import TraceWriter

ROOT = Path(__file__).resolve().parents[2]


def load(name, path, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class Mode(Enum):
    EXTEND = 1
    MIXED = 2

    def is_decode(self):
        return False


def make_tracer(tmp_path, monkeypatch, tree_cache=None, prefix_caching=True):
    """A SchedulerStepTracer with stubbed SGLang modules and a synthetic timer."""
    settings = NS(
        SGLANG_ENABLE_STEP_TRACE=NS(get=lambda: True),
        SGLANG_STEP_TRACE_DIR=NS(get=lambda: str(tmp_path / "native")),
        SGLANG_STEP_TRACE_FLUSH_STEPS=NS(get=lambda: 256),
        SGLANG_STEP_TRACE_REANCHOR_INTERVAL_S=NS(get=lambda: 10),
    )
    for name, fields in {
        "sglang.srt.environ": {"envs": settings},
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": Mode},
        "sglang.srt.runtime_context": {
            "get_parallel": lambda: NS(tp_rank=0, dp_rank=0, pp_rank=0)
        },
    }.items():
        module = ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("REQUEST_ENERGY_TRACE_DIR", str(tmp_path / "canonical"))
    monkeypatch.setenv("REQUEST_ENERGY_INSTANCE_ID", "fixture")
    monkeypatch.setattr("request_energy.clock.now_ns", lambda: 10**9)
    monkeypatch.setattr("request_energy.clock.boot_id", lambda: "fixture")

    class Timer:
        device_name = "fixture"
        device_id = "GPU-fixture"
        anchor_id = 0
        anchor_host_ns = 1000
        anchor_uncertainty_ns = 3

        def __init__(self, *args, **kwargs):
            self.observer = kwargs["on_observation"]
            self.pending, self.resolved = {}, []

        def begin(self, key, owners, **kwargs):
            self.pending[key] = {
                "kind": "step",
                "engine_instance_id": "fixture",
                "device_id": self.device_id,
                "execution_id": key,
                "timing_source": "synthetic",
                "anchor_id": 0,
                "uncertainty_ns": 3,
                "logical_step_id": kwargs["logical_step_id"],
                "owners_traced": kwargs["supported"],
                "owners": json.loads(json.dumps(owners)),
                "work_kind": kwargs["work_kind"],
            }

        def end(self, key, **kwargs):
            pass

        def resolve(self, key, start, end):
            record = {**self.pending.pop(key), "start_ns": start, "end_ns": end}
            self.resolved.append(record)
            self.observer(ExecutionObservation(json.dumps(record)))

        def health(self):
            return {"error": None, "pending": len(self.pending)}

        def close(self):
            pass

    monkeypatch.setattr("request_energy.instrumentation.CudaStepTracer", Timer)
    load(
        "sglang.srt.managers.scheduler_components.prefix_provenance",
        ROOT / "python/sglang/srt/managers/scheduler_components/prefix_provenance.py",
        monkeypatch,
    )
    adapter = load(
        "energy_fixture_sglang",
        ROOT / "python/sglang/srt/managers/scheduler_components/step_tracer.py",
        monkeypatch,
    )
    return adapter.SchedulerStepTracer(
        gpu_id=0,
        enable_overlap=True,
        forward_stream=None,
        supported_profile=True,
        tree_cache=tree_cache,
        prefix_caching=prefix_caching,
    )


def extend_batch(step, req, prefix_len, extend_len, chunked):
    return NS(
        forward_iter=step,
        forward_mode=Mode.EXTEND,
        reqs=[req],
        spec_algorithm=NS(is_none=lambda: True),
        beam_tail=None,
        prefix_lens=[prefix_len],
        extend_lens=[extend_len],
        decoding_reqs=[],
        chunked_req=req if chunked else None,
    )


@pytest.fixture
def exported(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    req = NS(
        rid="request-a",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=4,
        retraction_count=0,
        finished=lambda: True,
        finished_reason="length",
    )
    batch = extend_batch(1, req, prefix_len=4, extend_len=1, chunked=False)
    tracer.prepare(batch)
    snapshot = tracer.prepared[1]["snapshot"]
    with pytest.raises(FrozenInstanceError):
        snapshot.owners[0].selected_tokens = 999
    req.cached_tokens, batch.extend_lens[0] = 999, 999
    tracer.on_launch_begin(batch)
    tracer.on_launch_end(batch)
    tracer.on_sample_begin(batch)
    tracer.on_sample_end(batch)
    tracer.device.resolve("1:forward", 1000, 1100)
    tracer.on_result(batch)
    assert 1 in tracer.prepared  # Result alone cannot finalize pending sampling.
    tracer.device.resolve("1:sampling", 1300, 1400)
    assert not tracer.prepared
    tracer.close()
    canonical = tmp_path / "canonical" / "execution.jsonl"
    writer = TraceWriter(
        canonical,
        {
            "producer_id": "execution",
            "role": "engine_execution",
            "clock": "CLOCK_MONOTONIC_RAW",
            "boot_id": "fixture",
        },
    )
    for record in tracer.device.resolved:
        writer.emit(record)
    writer.close()
    return tracer.path, canonical, tmp_path


def test_native_envelope_and_owners_use_same_forward_sampling_observations(
    exported, monkeypatch
):
    native, canonical, _ = exported
    rows = [json.loads(line) for line in native.read_text().splitlines()]
    assert {r["kind"] for r in rows} == {"meta", "anchor", "step", "owner"}
    step = next(r for r in rows if r["kind"] == "step")
    owner = next(r for r in rows if r["kind"] == "owner")
    assert (step["t_start_ns"], step["t_end_ns"]) == (1000, 1400)
    assert step["kv_read_tokens"] == 4  # Legacy definition, not triangular KV pairs.
    assert owner["selected_tokens"] == 1 and owner["req_cached_tokens"] == 4
    comparator = load(
        "energy_fixture_compare",
        ROOT / "energy_attribution/tools/validate_canonical_trace.py",
        monkeypatch,
    )
    assert comparator.compare(native, [canonical])["shared_executions"] == 2


def test_later_chunks_do_not_count_own_earlier_chunks_as_cache_reuse(
    tmp_path, monkeypatch
):
    # A 4047-token prompt with a 1701-token radix-cache hit, prefilled in two
    # chunks of 2346 and 1669 tokens (observed as main-0009.c3 on the RTX 4090).
    # SGLang reports the second chunk's prefix as 4047: the hit plus chunk one.
    tracer = make_tracer(tmp_path, monkeypatch)
    req = NS(
        rid="request-a",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=1701,
        retraction_count=0,
    )
    tracer.prepare(extend_batch(1, req, prefix_len=1701, extend_len=2346, chunked=True))
    tracer.prepare(extend_batch(2, req, prefix_len=4047, extend_len=1669, chunked=False))
    first, second = (tracer.prepared[step]["snapshot"].owners[0] for step in (1, 2))

    assert (first.cached_tokens, first.prior_prefix_tokens) == (1701, 0)
    assert first.canonical()["cache_reused_tokens"] == 1701
    # Native keeps its documented meaning. Canonical counts only new reuse:
    # chunk one's tokens are the request's own, its hit was counted already.
    assert (second.cached_tokens, second.prior_prefix_tokens) == (4047, 4047)
    assert second.native(2)["prior_prefix_tokens"] == 4047
    assert second.canonical()["cache_reused_tokens"] == 0
    assert second.canonical()["radix_cache_hits_total"] == 1701
    assert second.recompute_tokens == 0


def test_decode_after_cache_hit_reports_no_reuse(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    req = NS(
        rid="request-b",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=8,
        retraction_count=0,
    )
    tracer.prepare(extend_batch(1, req, prefix_len=8, extend_len=4, chunked=False))
    prefill = tracer.prepared[1]["snapshot"].owners[0]
    assert prefill.canonical()["cache_reused_tokens"] == 8
    # A MIXED step where the request decodes: no prefix, no reuse.
    mixed = extend_batch(2, req, prefix_len=12, extend_len=1, chunked=False)
    mixed.forward_mode, mixed.decoding_reqs = Mode.MIXED, [req]
    tracer.prepare(mixed)
    decode = tracer.prepared[2]["snapshot"].owners[0]
    assert decode.phase == "decode" and decode.prior_prefix_tokens == 0
    assert decode.canonical()["cache_reused_tokens"] == 0


def test_canonical_marks_prefix_build_and_hit_roles(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    req = NS(
        rid="request-a",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=0,
        retraction_count=0,
    )
    tracer.prepare(extend_batch(1, req, prefix_len=0, extend_len=4, chunked=False))
    row = tracer.prepared[1]["snapshot"].owners[0].canonical()
    assert row["prefix_role"] == "build"
    assert row["prefix_build_tokens"] == 4
    assert row["prefix_hit_tokens"] == 0

    # A warm request builds the part it computes and hits the rest; building
    # wins the step, as in the vLLM tracer.
    warm = NS(
        rid="request-b",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=2,
        retraction_count=0,
    )
    tracer.prepare(extend_batch(2, warm, prefix_len=2, extend_len=2, chunked=False))
    row = tracer.prepared[2]["snapshot"].owners[0].canonical()
    assert row["prefix_role"] == "build"
    assert row["prefix_build_tokens"] == 2
    assert row["prefix_hit_tokens"] == 2

    # A decode step computes no prompt tokens: the role falls back to hit.
    mixed = extend_batch(3, warm, prefix_len=4, extend_len=1, chunked=False)
    mixed.forward_mode, mixed.decoding_reqs = Mode.MIXED, [warm]
    tracer.prepare(mixed)
    row = tracer.prepared[3]["snapshot"].owners[0].canonical()
    assert row["phase"] == "decode"
    assert row["prefix_role"] == "hit"
    assert row["prefix_build_tokens"] == 0
    assert row["prefix_hit_tokens"] == 2


def test_canonical_omits_prefix_fields_without_prefix_caching(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch, prefix_caching=False)
    req = NS(
        rid="request-a",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=0,
        retraction_count=0,
    )
    tracer.prepare(extend_batch(1, req, prefix_len=0, extend_len=4, chunked=False))
    row = tracer.prepared[1]["snapshot"].owners[0].canonical()
    assert row["prefix_role"] is None
    assert row["prefix_build_tokens"] is None
    assert row["prefix_hit_tokens"] is None


def test_sampling_rows_carry_no_prefix_build(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    req = NS(
        rid="request-a",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=0,
        retraction_count=0,
    )
    batch = extend_batch(1, req, prefix_len=0, extend_len=4, chunked=False)
    tracer.prepare(batch)
    tracer.on_launch_begin(batch)
    tracer.on_launch_end(batch)
    tracer.on_sample_begin(batch)
    tracer.on_sample_end(batch)
    tracer.device.resolve("1:forward", 1000, 1100)
    tracer.device.resolve("1:sampling", 1300, 1400)
    rows = {r["execution_id"]: r for r in tracer.device.resolved}
    forward = rows["1:forward"]["owners"][0]
    sampling = rows["1:sampling"]["owners"][0]
    # The forward interval records the build; the sampling interval must not
    # count it again in SEAM's activity vector.
    assert forward["prefix_role"] == "build"
    assert forward["prefix_build_tokens"] == 4
    assert sampling["phase"] == "shared" and sampling["shared_work_units"] == 1
    assert sampling["prefix_role"] is None
    assert sampling["prefix_build_tokens"] == 0
    assert sampling["prefix_hit_tokens"] == 0


def test_cross_format_validator_rejects_divergent_timing(exported, monkeypatch):
    native, canonical, _ = exported
    rows = [json.loads(line) for line in canonical.read_text().splitlines()]
    next(r for r in rows if r["kind"] == "step")["end_ns"] += 1
    canonical.write_text("".join(json.dumps(r) + "\n" for r in rows))
    comparator = load(
        "energy_fixture_compare",
        ROOT / "energy_attribution/tools/validate_canonical_trace.py",
        monkeypatch,
    )
    with pytest.raises(ValueError, match="timing observations"):
        comparator.compare(native, [canonical])
