"""The KV-slot check of prefix provenance (SGLANG_STEP_TRACE_PREFIX_ORACLE).

Slots here stand for SGLang's KV pool: out_cache_loc lists the slots a step
writes, req.prefix_indices the slots a cache hit reads. The tests set them
the way SGLang would and check that the tracer compares the right slots.
"""

import json
from array import array
from types import SimpleNamespace as NS

from test_dual_trace import Mode, make_tracer
from test_prefix_provenance import finish, request


def slots(*values):
    return array("q", values)


def batch(step, owners):
    """owners: (req, prefix_len, extend_len, written slots) in batch order."""
    for req, prefix_len, _, _ in owners:
        assert len(req.prefix_indices) == prefix_len
    return NS(
        forward_iter=step,
        forward_mode=Mode.EXTEND,
        reqs=[req for req, *_ in owners],
        spec_algorithm=NS(is_none=lambda: True),
        beam_tail=None,
        prefix_lens=[p for _, p, _, _ in owners],
        extend_lens=[n for _, _, n, _ in owners],
        decoding_reqs=[],
        chunked_req=None,
        out_cache_loc=array("q", [s for *_, written in owners for s in written]),
    )


def markers(tmp_path, tracer):
    tracer.prepared.clear()
    tracer.close()
    lifecycle = next((tmp_path / "canonical").glob("sglang-scheduler-*.jsonl"))
    return [
        record
        for record in map(json.loads, lifecycle.read_text().splitlines())
        if record["kind"] == "marker"
    ]


def test_agreeing_builders_pass(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch, oracle=True)
    a = request("a", range(100, 106))
    a.prefix_indices = slots()
    tracer.prepare(batch(1, [(a, 0, 6, range(10, 16))]))
    finish(tracer, 1, a, [7])

    # b's hit reads a's slots 10..15.
    b = request("b", list(range(100, 106)) + [9], cached=6)
    b.prefix_indices = slots(*range(10, 16))
    tracer.prepare(batch(2, [(b, 6, 1, [20])]))

    assert tracer.counters["oracle_checked_tokens"] == 6
    assert tracer.counters["oracle_disagreeing_tokens"] == 0
    assert [m["event"] for m in markers(tmp_path, tracer)] == [
        "prefix_oracle_enabled",
        "prefix_provenance_summary",
    ]


def test_a_wrong_builder_is_reported(tmp_path, monkeypatch):
    # Suppose SGLang kept the second copy of a same-step duplicate. The index
    # credits the first; the slots the hit reads say otherwise.
    tracer = make_tracer(tmp_path, monkeypatch, oracle=True)
    first, second = request("first", range(100, 104)), request("second", range(100, 104))
    first.prefix_indices = second.prefix_indices = slots()
    tracer.prepare(batch(1, [(first, 0, 4, range(10, 14)), (second, 0, 4, range(20, 24))]))
    tracer.on_result(NS(forward_iter=1))

    later = request("later", [100, 101, 102, 103, 5], cached=4)
    later.prefix_indices = slots(20, 21, 22, 23)
    tracer.prepare(batch(2, [(later, 4, 1, [30])]))

    assert tracer.counters["oracle_disagreeing_tokens"] == 4
    assert tracer.counters["oracle_disagreeing_owners"] == 1
    mismatch = markers(tmp_path, tracer)[1]
    assert mismatch["event"] == "prefix_oracle_mismatch"
    assert mismatch["request_id"] == "later" and mismatch["logical_step_id"] == "2"
    assert mismatch["traced"] == [["first", 4]]
    assert mismatch["kv_slots"] == [["second", 4]]


def test_own_earlier_chunk_is_not_compared(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch, oracle=True)
    a = request("a", range(100, 104))
    a.prefix_indices = slots()
    tracer.prepare(batch(1, [(a, 0, 4, range(10, 14))]))
    finish(tracer, 1, a, [1])

    # b hits a's 4 tokens, then prefills 6 in two chunks.
    b = request("b", list(range(100, 104)) + list(range(200, 206)), cached=4)
    b.prefix_indices = slots(*range(10, 14))
    first_chunk = batch(2, [(b, 4, 3, [40, 41, 42])])
    first_chunk.chunked_req = b
    tracer.prepare(first_chunk)
    # The second chunk's prefix is a's hit plus b's own first chunk.
    b.prefix_indices = slots(*range(10, 14), 40, 41, 42)
    tracer.prepare(batch(3, [(b, 7, 3, [43, 44, 45])]))

    # Only the hit was compared, once.
    assert tracer.counters["oracle_checked_tokens"] == 4
    assert tracer.counters["oracle_disagreeing_tokens"] == 0


def test_unexpected_slot_layout_skips_the_step(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch, oracle=True)
    a = request("a", range(4))
    a.prefix_indices = slots()
    step = batch(1, [(a, 0, 4, range(10, 14))])
    step.out_cache_loc = slots(10, 11)  # Fewer slots than computed tokens.
    tracer.prepare(step)
    assert tracer.counters["oracle_skipped_steps"] == 1
    assert tracer.counters["oracle_checked_tokens"] == 0
    assert markers(tmp_path, tracer)[1]["event"] == "prefix_oracle_skipped"


def test_off_by_default(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    assert tracer.oracle is None
    assert "oracle_checked_tokens" not in tracer.counters


def test_counters_are_written_while_running(tmp_path, monkeypatch):
    # The harness collects traces before it stops the engine, so the
    # shutdown summary never reaches it: the totals must be in the file
    # before that. Written when they changed, so repeated idles add nothing.
    tracer = make_tracer(tmp_path, monkeypatch, oracle=True)
    a = request("a", range(100, 104))
    a.prefix_indices = slots()
    tracer.prepare(batch(1, [(a, 0, 4, range(10, 14))]))
    tracer.on_result(NS(forward_iter=1))
    b = request("b", [100, 101, 102, 103, 5], cached=4)
    b.prefix_indices = slots(10, 11, 12, 13)
    tracer.prepare(batch(1000, [(b, 4, 1, [20])]))  # Every 1000 steps.
    tracer._write_counters()  # As on_idle does.
    events = markers(tmp_path, tracer)
    assert [m["event"] for m in events] == [
        "prefix_oracle_enabled",
        "prefix_provenance_counters",
        "prefix_provenance_summary",
    ]
    assert events[1]["oracle_checked_tokens"] == 4
    assert events[1]["oracle_disagreeing_tokens"] == 0
