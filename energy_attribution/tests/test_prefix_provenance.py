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


def test_index_splits_on_divergence_and_last_computation_wins(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("ns", seq(1, 2, 3, 4), 0, 4, "a")
    # b shares 1 2, then diverges; it is builder of 9 9 only.
    index.register("ns", seq(1, 2, 9, 9), 2, 4, "b")
    assert index.sources("ns", seq(1, 2, 3, 4), 0, 4) == (("a", 4),)
    assert index.sources("ns", seq(1, 2, 9, 9), 0, 4) == (("a", 2), ("b", 2))
    # c recomputes a's tokens: the cache had evicted them, c's copy is used now.
    index.register("ns", seq(1, 2, 3, 4), 0, 4, "c")
    assert index.sources("ns", seq(1, 2, 3, 4), 0, 4) == (("c", 4),)
    # b's branch hangs below the recomputed 1 2 and keeps its builder.
    assert index.sources("ns", seq(1, 2, 9, 9), 0, 4) == (("c", 2), ("b", 2))


def test_index_keeps_builder_of_a_duplicate_not_yet_cached(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("ns", seq(1, 2, 3), 0, 3, "a", step=5, cached_through=4)
    # b computes the same tokens before step 5's result is cached: duplicate.
    index.register("ns", seq(1, 2, 3), 0, 3, "b", step=6, cached_through=4)
    assert index.sources("ns", seq(1, 2, 3), 0, 3) == (("a", 3),)
    # c computes them after step 5 was cached: a's copy was evicted.
    index.register("ns", seq(1, 2, 3), 0, 3, "c", step=8, cached_through=6)
    assert index.sources("ns", seq(1, 2, 3), 0, 3) == (("c", 3),)


def test_index_overwrites_only_the_computed_range(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("ns", seq(*range(10)), 0, 10, "a")
    # d reused 0..3, then recomputed 3..7 (evicted), and diverges after 7.
    index.register("ns", seq(*range(7), 99), 3, 8, "d")
    assert index.sources("ns", seq(*range(10)), 0, 10) == (("a", 3), ("d", 4), ("a", 3))
    assert index.sources("ns", seq(*range(7), 99), 0, 8) == (("a", 3), ("d", 5))


def test_index_reports_unknown_tokens_and_keeps_namespaces_apart(monkeypatch):
    index = provenance_module(monkeypatch).PrefixProvenance()
    index.register("salt-x", seq(1, 2, 3), 0, 3, "a")
    assert index.sources("salt-y", seq(1, 2, 3), 0, 3) == ((None, 3),)
    assert index.sources("salt-x", seq(1, 2, 3, 4, 5), 0, 5) == (("a", 3), (None, 2))
    # Tokens before start that nobody registered get no builder.
    index.register("salt-x", seq(7, 8, 9), 2, 3, "b")
    assert index.sources("salt-x", seq(7, 8, 9), 0, 3) == ((None, 2), ("b", 1))


# -- Wired into the step tracer ---------------------------------------------


def request(rid, prompt, output=(), cached=0, return_logprob=False, logprob_start_len=-1,
            positional_embed_overrides=None):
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
        return_logprob=return_logprob,
        logprob_start_len=logprob_start_len,
        positional_embed_overrides=positional_embed_overrides,
        finished=lambda: False,
        finished_reason=None,
    )


def schedule(tracer, batch):
    """Schedule a batch and prepare it, with no result processed in between."""
    tracer.on_schedule()
    tracer.prepare(batch)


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
    schedule(tracer, extend_batch(1, c1, prefix_len=0, extend_len=5, chunked=False))
    assert owner(tracer, 1)["prefix_sources"] == []
    finish(tracer, 1, c1, a1)

    # c1 holds KV for 6 tokens: its last answer token was never fed back, so
    # the cache can serve c2 at most system + q1 + a1[0].
    c2 = request("c2", system + q1 + a1 + q2, cached=6)
    schedule(tracer, extend_batch(2, c2, prefix_len=6, extend_len=2, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["c1", 6]]
    finish(tracer, 2, c2, a2)

    # c2 computed a1[1] and q2 in its prefill and a2[0] while decoding.
    c3 = request("c3", system + q1 + a1 + q2 + a2 + q3, cached=9)
    schedule(tracer, extend_batch(3, c3, prefix_len=9, extend_len=2, chunked=False))
    c3_owner = owner(tracer, 3)
    assert c3_owner["prefix_sources"] == [["c1", 6], ["c2", 3]]
    assert c3_owner["cache_reused_tokens"] == 9
    assert tracer.counters["prefix_reused_tokens"] == 15
    assert tracer.counters["prefix_unknown_builder_tokens"] == 0


def test_chunked_builder_is_credited_and_hit_not_repeated(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", range(100, 110))
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=10, chunked=False))
    finish(tracer, 1, a, [1])

    # b reuses a's 10 tokens, then prefills 12 more in two chunks.
    b = request("b", list(range(100, 110)) + list(range(200, 212)), cached=10)
    schedule(tracer, extend_batch(2, b, prefix_len=10, extend_len=6, chunked=True))
    tracer.on_result(NS(forward_iter=2))  # middle-chunk result: not cached, watermark advances
    tracer.on_chunk_stash(b)  # next iteration stashes chunk 1 into the cache
    schedule(tracer, extend_batch(3, b, prefix_len=16, extend_len=6, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["a", 10]]
    assert owner(tracer, 3)["prefix_sources"] == []  # Own chunk, hit counted once.

    c = request("c", list(range(100, 110)) + list(range(200, 212)) + [7], cached=22)
    schedule(tracer, extend_batch(4, c, prefix_len=22, extend_len=1, chunked=False))
    assert owner(tracer, 4)["prefix_sources"] == [["a", 10], ["b", 12]]


def test_recomputation_after_eviction_credits_the_recomputing_request(
    tmp_path, monkeypatch
):
    # The main-0243 pattern: a long prefix built by an old conversation is
    # evicted, a new first call recomputes it, its follow-ups reuse that copy.
    tracer = make_tracer(tmp_path, monkeypatch)
    shared = list(range(100, 120))
    old = request("old.c1", shared + [1])
    schedule(tracer, extend_batch(1, old, prefix_len=0, extend_len=21, chunked=False))
    finish(tracer, 1, old, [2, 3])

    # Only 5 of the 20 shared tokens are still cached: new.c1 computes 15.
    c1 = request("new.c1", shared + [7], cached=5)
    schedule(tracer, extend_batch(2, c1, prefix_len=5, extend_len=16, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["old.c1", 5]]
    finish(tracer, 2, c1, [8, 9])

    c2 = request("new.c2", shared + [7, 8, 9, 10], cached=22)
    schedule(tracer, extend_batch(3, c2, prefix_len=22, extend_len=2, chunked=False))
    assert owner(tracer, 3)["prefix_sources"] == [["old.c1", 5], ["new.c1", 17]]


def test_same_step_duplicates_credit_the_first_in_batch_order(tmp_path, monkeypatch):
    # main-0003.c1 and main-0004.c1 on the A100: both computed the shared
    # system prompt in one step. SGLang inserts results in batch order and
    # keeps the first copy.
    tracer = make_tracer(tmp_path, monkeypatch)
    system = list(range(100, 110))
    first, second = request("first", system + [1]), request("second", system + [2])
    batch = NS(
        forward_iter=1,
        forward_mode=Mode.EXTEND,
        reqs=[first, second],
        spec_algorithm=NS(is_none=lambda: True),
        beam_tail=None,
        prefix_lens=[0, 0],
        extend_lens=[11, 11],
        decoding_reqs=[],
        chunked_req=None,
    )
    schedule(tracer, batch)
    # Under the overlap scheduler the next step is prepared before step 1's
    # result is cached, so a third copy computed there is a duplicate too.
    third = request("third", system + [3])
    schedule(tracer, extend_batch(2, third, prefix_len=0, extend_len=11, chunked=False))
    tracer.on_result(NS(forward_iter=1))
    tracer.on_result(NS(forward_iter=2))

    later = request("later", system + [4], cached=10)
    schedule(tracer, extend_batch(3, later, prefix_len=10, extend_len=1, chunked=False))
    assert owner(tracer, 3)["prefix_sources"] == [["first", 10]]


def test_finish_registers_only_the_output(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", range(10))
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=10, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's prompt is cached, a decodes on.
    # Before a finishes, b recomputes a's prompt (it was evicted meanwhile).
    b = request("b", list(range(10)) + [50])
    schedule(tracer, extend_batch(2, b, prefix_len=0, extend_len=11, chunked=False))
    finish(tracer, 1, a, [20, 21, 22])
    # a's finish adds its output but leaves b as builder of the prompt.
    tokens = array("q", list(range(10)) + [20, 21])
    no_salt = (None, None)  # extra_key, cache_salt
    assert tracer.provenance.sources(no_salt, tokens, 0, 12) == (("b", 10), ("a", 2))


def test_unknown_builders_are_counted(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    # A cache hit on tokens computed before tracing started.
    r = request("r", range(10), cached=6)
    schedule(tracer, extend_batch(1, r, prefix_len=6, extend_len=4, chunked=False))
    assert owner(tracer, 1)["prefix_sources"] == [[None, 6]]
    assert tracer.counters["prefix_unknown_builder_tokens"] == 6


def test_evictions_are_reported_per_step_and_in_summary(tmp_path, monkeypatch):
    cache = NS(evicted_tokens_total=5)  # Evicted before tracing: not counted.
    tracer = make_tracer(tmp_path, monkeypatch, tree_cache=cache)
    r = request("r", range(4))
    schedule(tracer, extend_batch(1, r, prefix_len=0, extend_len=4, chunked=False))
    cache.evicted_tokens_total = 12
    s = request("s", range(10, 14))
    schedule(tracer, extend_batch(2, s, prefix_len=0, extend_len=4, chunked=False))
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
    schedule(tracer, extend_batch(1, r, prefix_len=0, extend_len=8, chunked=False))
    mixed = extend_batch(2, r, prefix_len=8, extend_len=1, chunked=False)
    mixed.forward_mode, mixed.decoding_reqs = Mode.MIXED, [r]
    schedule(tracer, mixed)
    assert owner(tracer, 2)["phase"] == "decode"
    assert owner(tracer, 2)["prefix_sources"] == []


def test_result_processed_between_matching_and_prepare_is_a_duplicate(tmp_path, monkeypatch):
    # SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP: second misses the prefix, then
    # first is cached, then second is prepared. The cache keeps first's copy.
    tracer = make_tracer(tmp_path, monkeypatch)
    system = list(range(100, 110))
    first, second = request("first", system + [1]), request("second", system + [2])
    schedule(tracer, extend_batch(1, first, prefix_len=0, extend_len=11, chunked=False))
    tracer.on_schedule()
    tracer.on_result(NS(forward_iter=1))
    tracer.prepare(extend_batch(2, second, prefix_len=0, extend_len=11, chunked=False))
    tracer.on_result(NS(forward_iter=2))

    later = request("later", system + [3], cached=10)
    schedule(tracer, extend_batch(3, later, prefix_len=10, extend_len=1, chunked=False))
    assert owner(tracer, 3)["prefix_sources"] == [["first", 10]]


def test_later_chunk_keeps_the_view_of_the_first_chunks_match(tmp_path, monkeypatch):
    # b matches before a is cached; its second chunk is scheduled after, but
    # does not match again, so it duplicates a's tokens.
    tracer = make_tracer(tmp_path, monkeypatch)
    shared = list(range(100, 112))
    a, b = request("a", shared + [1]), request("b", shared + [2])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=13, chunked=False))
    schedule(tracer, extend_batch(2, b, prefix_len=0, extend_len=6, chunked=True))
    tracer.on_result(NS(forward_iter=1))
    schedule(tracer, extend_batch(3, b, prefix_len=6, extend_len=7, chunked=False))
    tracer.on_result(NS(forward_iter=2))
    tracer.on_result(NS(forward_iter=3))

    later = request("later", shared + [3], cached=12)
    schedule(tracer, extend_batch(4, later, prefix_len=12, extend_len=1, chunked=False))
    assert owner(tracer, 4)["prefix_sources"] == [["a", 12]]


def test_retracted_request_matches_again(tmp_path, monkeypatch):
    tracer = make_tracer(tmp_path, monkeypatch)
    a, b = request("a", range(10)), request("b", range(10))
    schedule(tracer, extend_batch(1, b, prefix_len=0, extend_len=10, chunked=False))
    schedule(tracer, extend_batch(2, a, prefix_len=0, extend_len=10, chunked=False))
    tracer.on_result(NS(forward_iter=1))
    tracer.on_result(NS(forward_iter=2))
    # b's copy was evicted while a waited after retraction: a recomputes it.
    tracer.arrive(a, is_retracted=True)
    schedule(tracer, extend_batch(3, a, prefix_len=0, extend_len=10, chunked=False))
    sources = tracer.provenance.sources((None, None), array("q", range(10)), 0, 10)
    assert sources == (("a", 10),)


def test_finished_duplicate_keeps_the_first_builder(tmp_path, monkeypatch):
    """A finish-time registration must not take over a known builder.

    b's prompt is fully cached from a's finished run and b decodes the same
    output. Decode generation is not evidence of eviction, so a stays the
    builder of the shared output position - the cache keeps a's copy, which
    was inserted first.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    shared = list(range(100, 110))
    a = request("a", shared + [1])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=11, chunked=False))
    finish(tracer, 1, a, [7, 8])

    b = request("b", shared + [1], cached=11)  # identical, fully cached prompt
    schedule(tracer, extend_batch(2, b, prefix_len=11, extend_len=0, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["a", 11]]
    tracer.on_result(NS(forward_iter=2))
    decode = extend_batch(3, b, prefix_len=11, extend_len=1, chunked=False)
    decode.forward_mode, decode.decoding_reqs = Mode.MIXED, [b]
    schedule(tracer, decode)
    finish(tracer, 3, b, [7, 8])

    seq = array("q", shared + [1, 7])
    assert tracer.provenance.sources((None, None), seq, 11, 12) == (("a", 1),)


def test_finish_takes_over_a_prefill_whose_result_is_still_pending(tmp_path, monkeypatch):
    """Overlap run-ahead: b's prefill registers a's output token before a's
    finishing decode result is processed. Results are processed in step
    order, so a's copy enters the real cache first and the finish
    registration must take over from the pending prefill, not preserve it.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=3, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's prompt is cached

    decode = extend_batch(2, a, prefix_len=3, extend_len=1, chunked=False)
    decode.forward_mode, decode.decoding_reqs = Mode.MIXED, [a]
    schedule(tracer, decode)  # a computes position 3; result still pending

    # Overlap run-ahead: b's prefill is prepared before a's result is processed.
    b = request("b", [1, 2, 3, 9], cached=3)
    schedule(tracer, extend_batch(3, b, prefix_len=3, extend_len=1, chunked=False))
    assert owner(tracer, 3)["prefix_sources"] == [["a", 3]]
    seq = array("q", [1, 2, 3, 9])
    assert tracer.provenance.sources((None, None), seq, 3, 4) == (("b", 1),)

    # a's finishing result is processed now: its copy enters the cache first.
    finish(tracer, 2, a, [9])
    assert tracer.provenance.sources((None, None), seq, 3, 4) == (("a", 1),)

    # b's result follows; the shadow index still names a, like the cache.
    tracer.on_result(NS(forward_iter=3))
    assert tracer.provenance.sources((None, None), seq, 3, 4) == (("a", 1),)


def test_prepare_after_result_processing_keeps_the_matched_watermark(tmp_path, monkeypatch):
    """With SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP, event_loop_overlap
    processes the previous result between prefix matching and prepare. The
    provenance watermark must be the cache state at matching time (frozen by
    on_schedule before get_next_batch_to_run), not the live cached_through at
    prepare time: otherwise the second of two adjacent prefills that both
    missed a shared prefix takes over the builder although the cache keeps
    the first-inserted copy.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3])
    b = request("b", [1, 2, 3])

    # Iteration 1: a's prefill is scheduled, matched (miss) and prepared.
    tracer.on_schedule()
    tracer.prepare(extend_batch(1, a, prefix_len=0, extend_len=3, chunked=False))

    # Iteration 2 (overlap disabled for consecutive prefills): b is scheduled
    # and matched against the same cache state (a's result is still queued,
    # so b misses too) ...
    tracer.on_schedule()
    # ... then a's result is processed before b's prepare runs.
    tracer.on_result(NS(forward_iter=1))
    tracer.prepare(extend_batch(2, b, prefix_len=0, extend_len=3, chunked=False))

    seq = array("q", [1, 2, 3])
    assert tracer.provenance.sources((None, None), seq, 0, 3) == (("a", 3),)

    # b's result follows; the cache inserted a's copy first, so a stays.
    tracer.on_result(NS(forward_iter=2))
    assert tracer.provenance.sources((None, None), seq, 0, 3) == (("a", 3),)


def test_identical_prompt_keeps_the_first_builder_for_the_capped_tail(tmp_path, monkeypatch):
    """Req._compute_max_prefix_len caps a match at input_len - 1, so an
    identical prompt recomputes its last token even when the cache holds
    the whole prompt. That recomputation is forced, not eviction evidence:
    the insert keeps the first copy and frees the duplicates
    (radix_cache._insert_cache), so the builder must stay.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=3, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's whole prompt is cached

    # Identical prompt: the match is capped at input_len - 1 = 2, so b
    # recomputes the last token although a's copy is still cached.
    b = request("b", [1, 2, 3], cached=2)
    schedule(tracer, extend_batch(2, b, prefix_len=2, extend_len=1, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["a", 2]]

    seq = array("q", [1, 2, 3])
    assert tracer.provenance.sources((None, None), seq, 2, 3) == (("a", 1),)
    tracer.on_result(NS(forward_iter=2))
    assert tracer.provenance.sources((None, None), seq, 2, 3) == (("a", 1),)


def test_prompt_logprob_cap_keeps_the_first_builder_for_the_capped_tail(tmp_path, monkeypatch):
    """With return_logprob and logprob_start_len the match cap is earlier
    than input_len - 1; the recomputed tail is likewise forced, not
    eviction evidence, so the first builder keeps it.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3, 4, 5])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=5, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's whole prompt is cached

    # Identical prompt with logprobs from position 3: the match is capped
    # at logprob_start_len = 3, so b recomputes positions 3 and 4 although
    # a's copies are still cached.
    b = request("b", [1, 2, 3, 4, 5], cached=3, return_logprob=True, logprob_start_len=3)
    schedule(tracer, extend_batch(2, b, prefix_len=3, extend_len=2, chunked=False))
    assert owner(tracer, 2)["prefix_sources"] == [["a", 3]]

    seq = array("q", [1, 2, 3, 4, 5])
    assert tracer.provenance.sources((None, None), seq, 3, 5) == (("a", 2),)
    tracer.on_result(NS(forward_iter=2))
    assert tracer.provenance.sources((None, None), seq, 3, 5) == (("a", 2),)


def test_chunked_logprob_cap_keeps_the_first_builder_across_chunks(tmp_path, monkeypatch):
    """A capped match can span multiple chunks: the cap forced the whole
    recomputed tail, not just the first chunk, so every continuation chunk
    must keep the retained builders instead of taking over. The capped
    status of the initial match carries across chunks and clears on
    retraction.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    prompt = list(range(1, 11))
    a = request("a", prompt)
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=10, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's whole prompt is cached

    # Identical prompt with logprobs from token 2: the match is capped at
    # logprob_start_len = 2, so b recomputes [2, 10) in three chunks even
    # though a's copies are all still cached.
    b = request("b", prompt, cached=2, return_logprob=True, logprob_start_len=2)
    schedule(tracer, extend_batch(2, b, prefix_len=2, extend_len=3, chunked=True))
    assert owner(tracer, 2)["prefix_sources"] == [["a", 2]]
    tracer.on_result(NS(forward_iter=2))
    tracer.on_chunk_stash(b)
    schedule(tracer, extend_batch(3, b, prefix_len=5, extend_len=3, chunked=True))
    tracer.on_result(NS(forward_iter=3))
    tracer.on_chunk_stash(b)
    schedule(tracer, extend_batch(4, b, prefix_len=8, extend_len=2, chunked=False))

    seq = array("q", prompt)
    assert tracer.provenance.sources((None, None), seq, 2, 10) == (("a", 8),)


def test_positional_embed_overrides_are_excluded_from_provenance(tmp_path, monkeypatch):
    """Requests with positional_embed_overrides force a cache miss (the
    engine disables prefix matching for them: same token IDs with different
    override vectors must not share cached KV), and radix insertion keeps
    the existing slots. Like input_embeds requests they are excluded from
    token-based provenance: no prefill or finish registration, and the
    original builder keeps the tokens.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=3, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's prompt is cached

    # Identical prompt with positional embedding overrides: the engine
    # forces a cache miss, so b recomputes everything.
    b = request("b", [1, 2, 3], positional_embed_overrides=NS())
    schedule(tracer, extend_batch(2, b, prefix_len=0, extend_len=3, chunked=False))
    finish(tracer, 2, b, [7, 8])

    seq = array("q", [1, 2, 3])
    assert tracer.provenance.sources((None, None), seq, 0, 3) == (("a", 3),)
    # b's output tokens are not registered either (excluded like input_embeds).
    out_seq = array("q", [1, 2, 3, 7, 8])
    assert tracer.provenance.sources((None, None), out_seq, 3, 4) == ((None, 1),)


def _chunk_and_short_batch(a, b, step=1):
    """One batch with a's middle-chunk row first, then short request b
    computing the same prompt from scratch (the chunk row precedes waiting
    requests by construction, scheduler.py:3973 before 4058)."""
    return NS(
        forward_iter=step,
        forward_mode=Mode.EXTEND,
        reqs=[a, b],
        spec_algorithm=NS(is_none=lambda: True),
        beam_tail=None,
        prefix_lens=[2, 0],
        extend_lens=[2, 6],
        decoding_reqs=[],
        chunked_req=a,
    )


def test_stashed_chunk_yields_to_result_cached_first_without_overlap(tmp_path, monkeypatch):
    """Overlap disabled: a continuing chunk prepared before a short request
    that computes the same suffix registers first, but the short request's
    result is processed (and cached) first and the chunk is only stashed at
    the next scheduling iteration. The cache retains the short request's
    copy, so the stash must not take the builder over.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3, 4, 5, 6])
    b = request("b", [1, 2, 3, 4, 5, 6])
    schedule(tracer, _chunk_and_short_batch(a, b))
    tracer.on_result(NS(forward_iter=1))  # b's result processed; a's middle chunk is not cached
    tracer.on_chunk_stash(a)  # next iteration: a's chunk enters the cache last

    seq = array("q", [1, 2, 3, 4, 5, 6])
    assert tracer.provenance.sources((None, None), seq, 0, 6) == (("b", 6),)


def test_stashed_chunk_takes_over_pending_result_with_overlap(tmp_path, monkeypatch):
    """Overlap enabled: the stash at the next iteration's start runs before
    the previous result is processed, so the chunk's copy enters the cache
    first and must take over from the still-pending registration.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3, 4, 5, 6])
    b = request("b", [1, 2, 3, 4, 5, 6])
    schedule(tracer, _chunk_and_short_batch(a, b))
    tracer.on_chunk_stash(a)  # stash BEFORE the result of step 1 is processed

    seq = array("q", [1, 2, 3, 4, 5, 6])
    assert tracer.provenance.sources((None, None), seq, 2, 4) == (("a", 2),)
    tracer.on_result(NS(forward_iter=1))
    assert tracer.provenance.sources((None, None), seq, 2, 4) == (("a", 2),)


def test_stashed_chunk_takes_over_evicted_copy(tmp_path, monkeypatch):
    """A's cached prefix is evicted and B recomputes it in a middle chunk.
    At the stash the cache adopts B's tokens (A's nodes are gone), so the
    deferred registration must take over from A via the original match
    watermark - not preserve A merely because its step is at or below
    inserted_through.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3, 4, 5, 6])
    schedule(tracer, extend_batch(1, a, prefix_len=0, extend_len=6, chunked=False))
    tracer.on_result(NS(forward_iter=1))  # a's prompt cached (step 1)

    # A's copy is evicted (not observable to the tracer). B's match misses
    # because the nodes are gone; B recomputes [0, 3) as a middle chunk.
    b = request("b", [1, 2, 3, 4, 5, 6])
    batch = NS(
        forward_iter=2,
        forward_mode=Mode.EXTEND,
        reqs=[b],
        spec_algorithm=NS(is_none=lambda: True),
        beam_tail=None,
        prefix_lens=[0],
        extend_lens=[3],
        decoding_reqs=[],
        chunked_req=b,
    )
    schedule(tracer, batch)  # match watermark frozen at cached_through = 1
    tracer.on_result(NS(forward_iter=2))
    tracer.on_chunk_stash(b)  # stash adopts b's tokens; a's nodes are gone

    seq = array("q", [1, 2, 3, 4, 5, 6])
    assert tracer.provenance.sources((None, None), seq, 0, 3) == (("b", 3),)


def _capped_chunk_and_short_batch(a, b, step=1):
    """A logprob-capped middle chunk (a) followed by a same-step short
    prefill (b) computing the same prompt from scratch."""
    return NS(
        forward_iter=step,
        forward_mode=Mode.EXTEND,
        reqs=[a, b],
        spec_algorithm=NS(is_none=lambda: True),
        beam_tail=None,
        prefix_lens=[2, 0],
        extend_lens=[2, 6],
        decoding_reqs=[],
        chunked_req=a,
    )


def test_capped_stash_takes_over_pending_short_prefill_with_overlap(tmp_path, monkeypatch):
    """Overlap enabled: a logprob-capped middle chunk is stashed before the
    same-step short prefill's result is processed, so the cache retains the
    chunk's slots for their shared suffix. The capped stash must replace the
    short prefill's pending prepare-time registration, not preserve it.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3, 4, 5, 6], cached=2, return_logprob=True, logprob_start_len=2)
    b = request("b", [1, 2, 3, 4, 5, 6])
    schedule(tracer, _capped_chunk_and_short_batch(a, b))
    tracer.on_chunk_stash(a)  # stash BEFORE b's result of step 1 is processed

    seq = array("q", [1, 2, 3, 4, 5, 6])
    assert tracer.provenance.sources((None, None), seq, 2, 4) == (("a", 2),)
    tracer.on_result(NS(forward_iter=1))
    assert tracer.provenance.sources((None, None), seq, 2, 4) == (("a", 2),)


def test_capped_stash_preserves_result_cached_first_without_overlap(tmp_path, monkeypatch):
    """Overlap disabled: the short prefill's result is processed before the
    capped chunk's stash, so the cache retains the short prefill's copy and
    the stash must preserve its (already-inserted) registration.
    """
    tracer = make_tracer(tmp_path, monkeypatch)
    a = request("a", [1, 2, 3, 4, 5, 6], cached=2, return_logprob=True, logprob_start_len=2)
    b = request("b", [1, 2, 3, 4, 5, 6])
    schedule(tracer, _capped_chunk_and_short_batch(a, b))
    tracer.on_result(NS(forward_iter=1))  # b's result processed and cached first
    tracer.on_chunk_stash(a)

    seq = array("q", [1, 2, 3, 4, 5, 6])
    assert tracer.provenance.sources((None, None), seq, 2, 4) == (("b", 2),)
