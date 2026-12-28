"""Which request computed the prefix tokens another request reuses.

The radix cache tells how many prompt tokens a request reused, not whose
computation they came from. Attribution rules that charge a shared prefix
to its builder, or split it among its users, need that. Storing the builder
in the cache's own nodes would mean changing the Rust TreeCore, so the step
tracer keeps this shadow index instead: a radix tree over token ids that
records, for each token position, the request whose computation of it the
cache holds.

The engine computes only tokens its cache does not hold. So a request that
computes tokens the index already credited, after that computation had been
cached, means the earlier copy was evicted: the new request takes over, and
later hits reuse its copy - unless the match cap forced the recomputation
(Req._compute_max_prefix_len stops at input_len - 1, earlier for prompt
logprobs), in which case the insert keeps the first copy and the builder
stays (register_capped). Two requests computing the same tokens before
either is cached (in the same step, or adjacent steps under the overlap
scheduler) are duplicates: the cache keeps the copy inserted first, so its
builder must stay - see register and register_finished for how each
registration path resolves that.

Limits, by design:
- It only knows what the tracer saw. Tokens cached before tracing started,
  or never registered, are reported with builder None.
- It never forgets: memory grows with the distinct tokens of a run (8 bytes
  per token).
- Finish-time registration of decode-generated tokens resolves duplicates
  in cache insertion order (results are processed in step order, so the
  copy whose result is processed first wins), because generation is not
  evidence of eviction. A copy inserted and then evicted before a finishing
  request's copy enters is not observable: the provenance keeps the earlier
  builder although the cache holds the newer copy.
- A cap-forced tail recomputation whose copy was in fact evicted is
  indistinguishable from one whose copy is still cached (the match hit its
  cap either way): the provenance keeps the earlier builder although the
  cache adopted the new copy.
- Abort-time cache insertion is not observed: release_kv_cache can insert a
  released request's owned tokens into the tree, while abort() only clears
  per-request state. The measured workloads (W1-W6 replayed by aiperf) do
  not trigger aborts - no client cancels, request-timeout envs default off,
  queue limit not reached - so this does not affect the measured runs;
  deployments with client cancels or request timeouts can see
  unknown-builder reports for abort-released tokens.
"""

from __future__ import annotations

from array import array
from collections.abc import Hashable


class _Node:
    __slots__ = ("builder", "children", "step", "tokens")

    def __init__(self, tokens: array, builder: str | None, step: int | None = None):
        self.children: dict[int, _Node] = {}
        self.tokens = tokens
        self.builder = builder
        # Step whose computation produced these tokens; None if unknown.
        self.step = step


def _common_length(segment: array, seq: array, pos: int) -> int:
    """Length of the common start of segment and seq[pos:]."""
    k = min(len(segment), len(seq) - pos)
    if segment[:k] == seq[pos : pos + k]:
        return k
    i = 0
    while segment[i] == seq[pos + i]:
        i += 1
    return i


def _add_run(runs: list, start: int, end: int, left: int, right: int, builder) -> None:
    """Append [left, right) clipped to [start, end), merging equal builders."""
    count = min(right, end) - max(left, start)
    if count <= 0:
        return
    if runs and runs[-1][0] == builder:
        runs[-1][1] += count
    else:
        runs.append([builder, count])


class PrefixProvenance:
    def __init__(self) -> None:
        self._roots: dict[Hashable, _Node] = {}

    def _root(self, namespace: Hashable) -> _Node:
        root = self._roots.get(namespace)
        if root is None:
            root = self._roots[namespace] = _Node(array("q"), None)
        return root

    def sources(
        self, namespace: Hashable, seq: array, start: int, end: int
    ) -> tuple[tuple[str | None, int], ...]:
        """Builders of positions [start, end) of seq, as (builder, tokens) runs."""
        end = min(end, len(seq))
        runs: list = []
        node, pos = self._roots.get(namespace), 0
        while node is not None and pos < end:
            child = node.children.get(seq[pos])
            if child is None:
                break
            matched = _common_length(child.tokens, seq, pos)
            _add_run(runs, start, end, pos, pos + matched, child.builder)
            pos += matched
            node = child if matched == len(child.tokens) else None
        _add_run(runs, start, end, pos, end, None)
        return tuple((builder, count) for builder, count in runs)

    def register(
        self,
        namespace: Hashable,
        seq: array,
        start: int,
        end: int,
        builder: str,
        step: int | None = None,
        cached_through: int | None = None,
    ) -> None:
        """Record that builder computed positions [start, end) of seq in step.

        `cached_through` is the last step whose results were in the cache
        when this request matched its prefix. A known position is taken over only
        if its recorded computation was cached by then: the engine computes
        only what its cache does not hold, so recomputing cached tokens means
        that copy was evicted, and later hits use the new one. A computation
        not yet cached (same step, or the previous one under the overlap
        scheduler) is a duplicate instead; the cache keeps the copy inserted
        first, so its builder stays. Without step information the new
        builder always takes over.

        Positions before start keep their builder; unknown ones get None
        (someone computed them, but not where the tracer saw it).
        """

        def takes_over(node: _Node) -> bool:
            if step is None or cached_through is None or node.step is None:
                return True
            return node.step <= cached_through

        self._register(namespace, seq, start, end, builder, step, takes_over)

    def register_finished(
        self,
        namespace: Hashable,
        seq: array,
        start: int,
        end: int,
        builder: str,
        step: int,
        inserted_through: int,
    ) -> None:
        """Record a finished request as builder of its decoded positions.

        A finishing request's copy enters the cache when its result is
        processed, so registrations must resolve in cache insertion order,
        not registration order: under the overlap scheduler a later step's
        prefill can register first while this step's result is still
        pending. `inserted_through` is the last step whose results were in
        the cache just before this result was processed. A known position
        is taken over only if its recorded computation inserts after this
        one (a pending step later than `inserted_through`, and not this
        step itself - same-step copies insert in batch order, which is
        registration order). A copy already inserted (step at or before
        `inserted_through`) stays: decoding generates regardless of cache
        state, so it is not evidence that the earlier copy was evicted.
        """

        def takes_over(node: _Node) -> bool:
            if node.builder is None:
                return True
            if node.step is None:
                return False
            return node.step > inserted_through and node.step != step

        self._register(namespace, seq, start, end, builder, step, takes_over)

    def register_capped(
        self,
        namespace: Hashable,
        seq: array,
        start: int,
        end: int,
        builder: str,
        step: int | None = None,
    ) -> None:
        """Record builder for positions the match cap forced it to recompute.

        Req._compute_max_prefix_len caps a match at input_len - 1 (earlier
        for prompt logprobs), so a request recomputes its tail even when the
        cache holds it. That recomputation is not evidence of eviction: the
        insert keeps the first copy and frees the duplicates
        (radix_cache._insert_cache), so known builders stay and only unknown
        positions are filled.
        """

        def takes_over(node: _Node) -> bool:
            return node.builder is None

        self._register(namespace, seq, start, end, builder, step, takes_over)

    def register_stashed(
        self,
        namespace: Hashable,
        seq: array,
        start: int,
        end: int,
        builder: str,
        step: int,
        inserted_through: int,
        match_through: int | None,
    ) -> None:
        """Record a chunked-prefill middle chunk whose tokens enter the cache
        only now, at the stash in the next scheduling iteration.

        Middle chunks are cached one iteration after their result is
        processed, so their prepare-time registration would lead the actual
        insertion and misresolve duplicates. This registration resolves in
        insertion order instead, using two watermarks carried from the
        request's original match:

        - `inserted_through` is the last step whose result had been processed
          when the stash ran. A known position whose computation is still
          pending (step above it) inserts after this stash and yields.
        - `match_through` is the cache watermark of the request's original
          match, or None for cap-forced stashes. A known position whose
          computation was cached by then (step at or below it) was in the
          cache when the request matched; since the request nevertheless
          recomputes the position, that copy was evicted and this stash
          adopts the new one, so it takes over. With None (the match hit its
          cap, so the recomputation is cap-forced rather than eviction
          evidence) only the insertion order decides: already-inserted
          builders stay, pending registrations yield.

        Copies already inserted before the stash whose computation postdates
        the original match (duplicates registered after it) stay. Unlike
        register_finished there is no same-step exception: a same-step row
        prepared earlier in the batch still inserts after the stash when its
        result is processed later (overlap), so it must yield.
        """

        def takes_over(node: _Node) -> bool:
            if node.builder is None:
                return True
            if node.step is None:
                return False
            if node.step > inserted_through:
                return True
            return match_through is not None and node.step <= match_through

        self._register(namespace, seq, start, end, builder, step, takes_over)

    def _register(
        self,
        namespace: Hashable,
        seq: array,
        start: int,
        end: int,
        builder: str,
        step: int | None,
        takes_over,
    ) -> None:
        end = min(end, len(seq))
        node, pos = self._root(namespace), 0
        while pos < end:
            child = node.children.get(seq[pos])
            if child is None:
                break
            # Walk the shared part, cut at start and end so that every node
            # lies either inside [start, end) or outside it.
            cut = _common_length(child.tokens, seq, pos)
            for bound in (start, end):
                if pos < bound < pos + cut:
                    cut = bound - pos
            if cut < len(child.tokens):
                head = _Node(child.tokens[:cut], child.builder, child.step)
                child.tokens = child.tokens[cut:]
                head.children[child.tokens[0]] = child
                node.children[seq[pos]] = head
                child = head
            if start <= pos and pos + cut <= end and takes_over(child):
                child.builder, child.step = builder, step
            node, pos = child, pos + cut
        for left, right, who, when in (
            (pos, start, None, None),
            (max(pos, start), end, builder, step),
        ):
            if left < right:
                child = _Node(seq[left:right], who, when)
                node.children[seq[left]] = child
                node = child


def token_ids(req) -> array | None:
    """The request's tokens so far (prompt, then output), or None if unknown.

    Requests whose KV must not share cache entries with ordinary token IDs
    are excluded from token-based provenance: input_embeds requests, and
    positional_embed_overrides requests, for which the engine disables
    prefix matching (schedule_batch.py) while radix insertion keeps the
    existing slots.
    """
    if getattr(req, "input_embeds", None) is not None:
        return None
    if getattr(req, "positional_embed_overrides", None) is not None:
        return None
    origin = getattr(req, "origin_input_ids", None)
    if origin is None:
        return None
    seq = array("q", origin)
    seq.extend(getattr(req, "output_ids", ()))
    return seq


def namespace(req) -> tuple:
    """The radix cache keeps entries apart by extra_key and cache_salt."""
    return (getattr(req, "extra_key", None), getattr(req, "cache_salt", None) or None)
