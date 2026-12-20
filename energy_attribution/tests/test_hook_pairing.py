"""Execute scheduler dispatch and adapter contracts without importing CUDA.

The production scheduler methods are compiled from their AST to avoid loading
the entire serving stack. Only external model/CUDA services are substitutes;
native serving acceptance is recorded separately in VALIDATION.md.
"""

import ast
import contextlib
import importlib.util
import sys
from collections import deque
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from request_energy.protocol import read_jsonl

ROOT = Path(__file__).resolve().parents[2]


class Mode(Enum):
    EXTEND = 1
    MIXED = 2
    DECODE = 3
    SPLIT = 4
    PREBUILT = 5

    def is_decode(self):
        return self is Mode.DECODE

    def is_extend(self):
        return self in (Mode.EXTEND, Mode.MIXED)

    def is_split_prefill(self):
        return self is Mode.SPLIT

    def is_prebuilt(self):
        return self is Mode.PREBUILT


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    parallel = NS(tp_rank=0, dp_rank=0, pp_rank=0, pp_size=1, dp_size=1)
    settings = NS(SGLANG_ENABLE_STEP_TRACE=NS(get=lambda: False))
    settings.SGLANG_STEP_TRACE_REANCHOR_INTERVAL_S = NS(get=lambda: 10)
    for name, fields in {
        "sglang.srt.environ": {"envs": settings},
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": Mode},
        "sglang.srt.runtime_context": {"get_parallel": lambda: parallel},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("REQUEST_ENERGY_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("REQUEST_ENERGY_INSTANCE_ID", "hook-fixture")
    monkeypatch.setattr("request_energy.clock.now_ns", lambda: 1000)
    monkeypatch.setattr("request_energy.clock.boot_id", lambda: "hook-fixture")
    events = []

    class Timer:
        def __init__(self, *args, **kwargs):
            pass

        def begin(self, key, owners, **kwargs):
            events.append(("begin", key))

        def end(self, key, **kwargs):
            events.append(("end", key))

        def health(self):
            return {"error": None}

        def close(self):
            pass

    monkeypatch.setattr("request_energy.instrumentation.CudaStepTracer", Timer)
    name = "sglang.srt.managers.scheduler_components.prefix_provenance"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "python/sglang/srt/managers/scheduler_components/prefix_provenance.py"
    )
    provenance = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, provenance)
    spec.loader.exec_module(provenance)
    path = ROOT / "python/sglang/srt/managers/scheduler_components/step_tracer.py"
    spec = importlib.util.spec_from_file_location("hook_fixture_adapter", path)
    adapter = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, adapter)
    spec.loader.exec_module(adapter)
    path = ROOT / "python/sglang/srt/managers/scheduler.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name
        in {
            "init_step_tracer",
            "run_batch",
            "event_loop_normal",
            "event_loop_overlap",
        }
    ]
    for method in methods:
        method.decorator_list = []
    compiled = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            ast.ClassDef(name="Scheduler", bases=[], keywords=[], body=methods, decorator_list=[]),
        ],
        type_ignores=[],
    )
    ns = {
        "__name__": "hook_fixture_scheduler",
        "time": __import__("time"),
        "deque": deque,
        "envs": NS(SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=NS(get=lambda: False)),
        "create_step_tracer": adapter.create_step_tracer,
        "get_device": lambda: NS(gpu_id=0),
        "get_parallel": lambda: parallel,
        "DisaggregationMode": NS(NULL=0, PREFILL=1),
        "_is_hip": False,
        "resolve_forward_inputs": lambda *args: None,
    }
    exec(compile(ast.fix_missing_locations(compiled), str(path), "exec"), ns)
    scheduler = ns["Scheduler"]()
    stream = NS(wait_stream=lambda other: events.append(("wait", "schedule")))
    result = NS(
        has_sampled_token_ids=False,
        extra_keep_alive_refs=[],
        delay_sample_func=None,
        copy_to_cpu=lambda **kwargs: None,
    )
    scheduler.__dict__.update(
        device="cuda",
        enable_overlap=False,
        forward_stream=stream,
        forward_stream_ctx=contextlib.nullcontext(),
        schedule_stream=object(),
        copy_stream=stream,
        copy_stream_ctx=contextlib.nullcontext(),
        disaggregation_mode=0,
        enable_dp_attention=False,
        is_generation=True,
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        enable_unified_cache_external_linker=False,
        enable_pdmux=False,
        enable_unified_memory=False,
        server_args=NS(enable_pd_role_switch=False),
        model_config=NS(is_multimodal=False),
        is_hybrid_ssm=False,
        is_hybrid_swa=False,
        dllm_config=None,
        disable_radix_cache=False,
        tree_cache=NS(evicted_tokens_total=0),
        spec_algorithm=NS(is_none=lambda: True),
        forward_ct=0,
        _sched_idled=False,
        scripted_scheduler_hook=None,
        metrics_reporter=NS(record_scheduler_active=lambda: None),
        profiler_manager=NS(_profile_batch_predicate=lambda batch: None),
        forward_sleep_time=None,
        _confidence_budget_prepare=None,
        future_map=NS(resolve_seq_lens_cpu=lambda batch: None, publish=lambda *args: None),
        model_worker=NS(forward_batch_generation=lambda *args, **kwargs: result),
        device_module=NS(Event=lambda: NS()),
        _forward_isolation=lambda *args, **kwargs: contextlib.nullcontext(),
        _relay_forward_payload=lambda *args: None,
        update_cache_from_scheduler=lambda *args: None,
        _copy_auxiliary_output_to_cpu=lambda *args: None,
        _maybe_report_active_ranks=lambda: None,
    )
    req = NS(
        rid="one",
        beam_group=None,
        multimodal_inputs=None,
        cached_tokens=0,
        retraction_count=0,
        finished=lambda: False,
    )
    batch = NS(
        forward_mode=Mode.EXTEND,
        extend_num_tokens=0,
        split_index=0,
        spec_algorithm=scheduler.spec_algorithm,
        reqs=[req],
        beam_tail=None,
        prefix_lens=[0],
        extend_lens=[1],
        decoding_reqs=[],
        chunked_req=None,
        return_logprob=False,
        return_hidden_states=False,
        seq_lens=0,
        req_pool_indices=None,
    )
    yield NS(
        scheduler=scheduler,
        batch=batch,
        adapter=adapter,
        events=events,
        parallel=parallel,
        settings=settings,
        result=result,
    )
    if hasattr(scheduler, "step_tracer"):
        scheduler.step_tracer.close()


@pytest.mark.parametrize("overlap", [False, True])
def test_actual_run_batch_pairs_forward_after_stream_dependency(runtime, overlap):
    s, batch = runtime.scheduler, runtime.batch
    s.enable_overlap = overlap
    s.init_step_tracer()
    with s.step_tracer.launch_scope(batch):
        assert s.run_batch(batch) is runtime.result
    assert [e for e in runtime.events if e[0] != "wait"] == [
        ("begin", "1:forward"),
        ("end", "1:forward"),
    ]
    if overlap:
        assert runtime.events.index(("wait", "schedule")) < runtime.events.index(
            ("begin", "1:forward")
        )


@pytest.mark.parametrize(
    "mode",
    [
        "speculation",
        "pdmux",
        "unified_memory",
        "role_switch",
        "multimodal",
        "ssm",
        "swa",
        "diffusion",
        "pp",
        "dp",
    ],
)
def test_unsupported_profiles_are_rejected_at_tracer_initialization(runtime, mode):
    s = runtime.scheduler
    if mode == "speculation":
        s.spec_algorithm = NS(is_none=lambda: False)
    elif mode == "role_switch":
        s.server_args.enable_pd_role_switch = True
    elif mode == "multimodal":
        s.model_config.is_multimodal = True
    elif mode == "diffusion":
        s.dllm_config = object()
    elif mode in {"pp", "dp"}:
        setattr(runtime.parallel, mode + "_size", 2)
    else:
        setattr(
            s, {"ssm": "is_hybrid_ssm", "swa": "is_hybrid_swa"}.get(mode, "enable_" + mode), True
        )
    with pytest.raises(RuntimeError, match="supported single-host CUDA text generation"):
        s.init_step_tracer()
    assert not runtime.events


@pytest.mark.parametrize("unsupported", ["beam", "multimodal", "speculation", "split", "prebuilt", "streaming"])
def test_unsupported_batch_is_rejected_before_holds_or_gpu_work(runtime, unsupported):
    s, batch = runtime.scheduler, runtime.batch
    s.init_step_tracer()
    if unsupported == "beam":
        batch.reqs[0].beam_group = object()
    elif unsupported == "multimodal":
        batch.reqs[0].multimodal_inputs = object()
    elif unsupported == "speculation":
        batch.spec_algorithm = NS(is_none=lambda: False)
    elif unsupported == "streaming":
        batch.reqs[0].session = NS(streaming=True)
    else:
        batch.forward_mode = Mode.SPLIT if unsupported == "split" else Mode.PREBUILT
    with pytest.raises(RuntimeError, match="dense text EXTEND/MIXED/DECODE"):
        with s.step_tracer.launch_scope(batch):
            s.run_batch(batch)
    assert not s.step_tracer.prepared and not s.step_tracer.lifecycle._holds
    assert not runtime.events


def test_page_size_above_one_is_rejected_at_tracer_init(runtime):
    """The provenance index is token-granular while the radix cache pages at
    page_size tokens; above 1 the granularities disagree, so tracing must
    fail fast instead of misattributing builders.
    """
    s = runtime.scheduler
    s.tree_cache = NS(evicted_tokens_total=0, page_size=2)
    with pytest.raises(RuntimeError, match="page_size 1"):
        s.init_step_tracer()


@pytest.mark.parametrize("sampling", [False, True])
def test_model_failure_ends_started_work_once_and_invalidates_accounting(runtime, sampling):
    s, batch = runtime.scheduler, runtime.batch
    s.init_step_tracer()
    tracer = s.step_tracer
    if sampling:
        with tracer.launch_scope(batch):
            s.run_batch(batch)
        scope, kind = tracer.sample_scope(batch), "sampling"
    else:
        scope, kind = tracer.launch_scope(batch), "forward"
    with pytest.raises(ValueError, match="model failed"):
        with scope:
            if not sampling:
                s.run_batch(batch)
            raise ValueError("model failed with private request data")
    assert runtime.events.count(("begin", "1:" + kind)) == 1
    assert runtime.events.count(("end", "1:" + kind)) == 1
    tracer.close()
    rows = list(read_jsonl(tracer.lifecycle.writer.path))
    assert [r["error"] for r in rows if r.get("error")] == [
        "engine_execution_scope_failed:ValueError"
    ]
    assert rows[-1]["complete"] is False


def test_disabled_tracing_does_not_import_sdk_even_for_unsupported_modes(runtime, monkeypatch):
    monkeypatch.delenv("REQUEST_ENERGY_TRACE_DIR")
    monkeypatch.setitem(sys.modules, "request_energy.instrumentation", None)
    runtime.scheduler.enable_pdmux = True
    runtime.scheduler.init_step_tracer()
    with runtime.scheduler.step_tracer.launch_scope(runtime.batch):
        pass
    assert not runtime.events


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_old_sdk_has_actionable_error_before_gpu_initialization(
    runtime, monkeypatch, missing
):
    if missing:
        monkeypatch.setitem(sys.modules, "request_energy", None)
    else:
        monkeypatch.setattr(
            "request_energy.instrumentation.LifecycleTracer", type("OldSDK", (), {})
        )
    with pytest.raises(RuntimeError, match="llm-request-energy.*0.2.1"):
        runtime.scheduler.init_step_tracer()
    assert not runtime.events


@pytest.mark.parametrize(
    ("loop", "drain_first", "order"),
    [
        ("event_loop_normal", False, ["schedule", "match", "prepare", "result"]),
        ("event_loop_overlap", True, ["schedule", "match", "result", "prepare"]),
        ("event_loop_overlap", False, ["schedule", "match", "prepare", "result"]),
    ],
)
def test_event_loops_freeze_the_cache_view_before_matching(runtime, loop, drain_first, order):
    s, batch = runtime.scheduler, runtime.batch
    calls = []
    s.step_tracer = NS(
        on_schedule=lambda: calls.append("schedule"),
        launch_scope=lambda b: contextlib.nullcontext(),
        on_delayed_sample=lambda b: None,
        on_idle=lambda: None,
        close=lambda: None,
    )
    batch.copy = lambda: batch
    steps = iter([False, False, True])

    def ingest():
        s.gracefully_exit = next(steps)
        calls.clear()

    def match(**kwargs):
        calls.append("match")
        return NS(running_batch=None, batch_to_run=batch)

    s.__dict__.update(
        gracefully_exit=False,
        _engine_paused=False,
        running_batch=None,
        last_batch=None,
        ingest_requests=ingest,
        get_next_batch_to_run=match,
        is_disable_overlap_for_batch=lambda b, last_batch: drain_first and bool(last_batch),
        run_batch=lambda b: calls.append("prepare"),
        process_batch_result=lambda *args: calls.append("result"),
        _apply_war_barrier=lambda: None,
        launch_batch_sample_if_needed=lambda *args: None,
    )
    getattr(s, loop)()
    assert calls == order
