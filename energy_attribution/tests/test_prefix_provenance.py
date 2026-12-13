"""Prefix provenance: who computed the prefix tokens a request reuses."""

import json
from array import array
from types import SimpleNamespace as NS

from test_dual_trace import ROOT, Mode, extend_batch, load, make_tracer


def provenance_module(monkeypatch):
    return load(
        "sglang.srt.managers.scheduler_components.prefix_provenance",
        ROOT / "python/sglang/srt/managers/scheduler_components/prefix_provenance.py",
        monkeypatch,
    )


def seq(*tokens):
    return array("q", tokens)


# -- The index on its own ---------------------------------------------------


def test_index_names_builders_of_each_piece(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("ns", seq(1, 2, 3, 4), 0, 4, "a")
    index.register("ns", seq(1, 2, 3, 4, 5, 6), 4, 6, "b")
    # A third prompt shares a, then b, then diverges.
    assert index.sources("ns", seq(1, 2, 3, 4, 5, 6, 7), 0, 6) == (("a", 4), ("b", 2))
    # Only the asked range is reported.
    assert index.sources("ns", seq(1, 2, 3, 4, 5, 6, 7), 2, 5) == (("a", 2), ("b", 1))


def test_index_splits_on_divergence_and_keeps_first_builder(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("ns", seq(1, 2, 3, 4), 0, 4, "a")
    # b shares 1 2, then diverges; it is builder of 9 9 only.
    index.register("ns", seq(1, 2, 9, 9), 2, 4, "b")
    assert index.sources("ns", seq(1, 2, 3, 4), 0, 4) == (("a", 4),)
    assert index.sources("ns", seq(1, 2, 9, 9), 0, 4) == (("a", 2), ("b", 2))
    # c recomputes a's tokens (say after an eviction): a stays the builder.
    index.register("ns", seq(1, 2, 3, 4), 0, 4, "c")
    assert index.sources("ns", seq(1, 2, 3, 4), 0, 4) == (("a", 4),)


def test_index_reports_unknown_tokens_and_keeps_namespaces_apart(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("salt-x", seq(1, 2, 3), 0, 3, "a")
    assert index.sources("salt-y", seq(1, 2, 3), 0, 3) == ((None, 3),)
    assert index.sources("salt-x", seq(1, 2, 3, 4, 5), 0, 5) == (("a", 3), (None, 2))
    # Tokens before start that nobody registered get no builder.
    index.register("salt-x", seq(7, 8, 9), 2, 3, "b")
    assert index.sources("salt-x", seq(7, 8, 9), 0, 3) == ((None, 2), ("b", 1))


# -- Wired into the step tracer ---------------------------------------------


def request(rid, prompt, output=(), cached=0):
    return NS(
        rid=rid,
        beam_group=None,
        multimodal_inputs=None,
        input_embeds=None,
        extra_key=None,
        cache_salt=None,
        origin_input_ids=list(prompt),
        output_ids=array("q", output),
        cached_tokens=cached,
        retraction_count=0,
        finished=lambda: False,
        finished_reason=None,
    )


def finish(tracer, step, req, output):
    """Generate output tokens for req and process the result of step."""
    req.output_ids = array("q", output)
    # Decode steps: each feeds one token, so the request holds the prompt and
    # all but the last output token.
    held = len(req.origin_input_ids) + len(output) - 1
    tracer.recompute_ranges[req.rid].append((len(req.origin_input_ids), held))
    req.finished, req.finished_reason = (lambda: True), NS()
    tracer.on_result(NS(forward_iter=step))


def owner(tracer, step):
    return tracer.prepared[step]["snapshot"].owners[0].canonical()


def test_multi_turn_conversation_names_each_calls_builders(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    system, q1, a1, q2, a2, q3 = [1, 2, 3], [4, 5], [6, 7], [8], [9, 10], [11]

    c1 = request("c1", system + q1)
    tracer.prepare(extend_batch(1, c1, prefix_len=0, extend_len=5, chunked=False))
    assert owner(tracer, 1)["prefix_sources"] == []
    finish(tracer, 1, c1, a1)

    # c1 holds KV for 6 tokens: its last answer token was never fed back, so
    # the cache can serve c2 at most system + q1 + a1[0].
    c2 = request("c2", system + q1 + a1 + q2, cached=6)
    tracer.prepare(extend_batch(2, c2, prefix_len=6, extend_len=2, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["c1", 6]]
    finish(tracer, 2, c2, a2)

    # c2 computed a1[1] and q2 in its prefill and a2[0] while decoding.
    c3 = request("c3", system + q1 + a1 + q2 + a2 + q3, cached=9)
    tracer.prepare(extend_batch(3, c3, prefix_len=9, extend_len=2, chunked=False))
    c3_owner = owner(tracer, 3)
    assert c3_owner["prefix_sources"] == [["c1", 6], ["c2", 3]]
    assert c3_owner["cache_reused_tokens"] == 9
    assert tracer.counters["prefix_reused_tokens"] == 15
    assert tracer.counters["prefix_unknown_builder_tokens"] == 0


def test_chunked_builder_is_credited_and_hit_not_repeated(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", range(100, 110))
    tracer.prepare(extend_batch(1, a, prefix_len=0, extend_len=10, chunked=False))
    finish(tracer, 1, a, [1])

    # b reuses a's 10 tokens, then prefills 12 more in two chunks.
    b = request("b", list(range(100, 110)) + list(range(200, 212)), cached=10)
    tracer.prepare(extend_batch(2, b, prefix_len=10, extend_len=6, chunked=True))
    tracer.prepare(extend_batch(3, b, prefix_len=16, extend_len=6, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["a", 10]]
    assert owner(tracer, 3)["prefix_sources"] == []  # Own chunk, hit counted once.

    c = request("c", list(range(100, 110)) + list(range(200, 212)) + [7], cached=22)
    tracer.prepare(extend_batch(4, c, prefix_len=22, extend_len=1, chunked=False))
    assert owner(tracer, 4)["prefix_sources"] == [["a", 10], ["b", 12]]


def test_unknown_builders_are_counted(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    # A cache hit on tokens computed before tracing started.
    r = request("r", range(10), cached=6)
    tracer.prepare(extend_batch(1, r, prefix_len=6, extend_len=4, chunked=False))
    assert owner(tracer, 1)["prefix_sources"] == [[None, 6]]
    assert tracer.counters["prefix_unknown_builder_tokens"] == 6


def test_evictions_are_reported_per_step_and_in_summary(tmp_path, monkeypatch):
    cache = NS(evicted_tokens_total=5)  # Evicted before tracing: not counted.
    tracer = make_tracer(tmp_path, monkeypatch, tree_cache=cache)
    r = request("r", range(4))
    tracer.prepare(extend_batch(1, r, prefix_len=0, extend_len=4, chunked=False))
    cache.evicted_tokens_total = 12
    s = request("s", range(10, 14))
    tracer.prepare(extend_batch(2, s, prefix_len=0, extend_len=4, chunked=False))
    assert tracer.prepared[1]["snapshot"].evicted_tokens == 0
    assert tracer.prepared[2]["snapshot"].evicted_tokens == 7

    tracer.on_cache_reset()
    assert tracer.provenance.sources(None, array("q", range(4)), 0, 4) == ((None, 4),)
    tracer.prepared.clear()  # No steps outstanding at shutdown.
    tracer.close()

    lifecycle = next((tmp_path / "canonical").glob("sglang-scheduler-*.jsonl"))
    markers = [
        record
        for record in map(json.loads, lifecycle.read_text().splitlines())
        if record["kind"] == "marker"
    ]
    assert [m["event"] for m in markers] == [
        "prefix_cache_evict",
        "prefix_cache_reset",
        "prefix_provenance_summary",
    ]
    assert markers[0]["evicted_tokens"] == 7 and markers[0]["logical_step_id"] == "2"
    assert markers[2]["cache_evicted_tokens"] == 7
    health = json.loads(next((tmp_path / "native").glob("*.health.json")).read_text())
    assert health["prefix_provenance"]["cache_evicted_tokens"] == 7


def test_mixed_step_decode_owner_has_no_sources(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    r = request("r", range(8))
    tracer.prepare(extend_batch(1, r, prefix_len=0, extend_len=8, chunked=False))
    mixed = extend_batch(2, r, prefix_len=8, extend_len=1, chunked=False)
    mixed.forward_mode, mixed.decoding_reqs = Mode.MIXED, [r]
    tracer.prepare(mixed)
    assert owner(tracer, 2)["phase"] == "decode"
    assert owner(tracer, 2)["prefix_sources"] == []
