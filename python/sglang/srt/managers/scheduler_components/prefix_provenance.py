"""Which request computed the prefix tokens another request reuses.

The radix cache tells how many prompt tokens a request reused, not whose
computation they came from. Attribution rules that charge a shared prefix
to its builder, or split it among its users, need that. Storing the builder
in the cache's own nodes would mean changing the Rust TreeCore, so the step
tracer keeps this shadow index instead: a radix tree over token ids that
records, for each token position, the request that computed it first.

Limits, by design:
- First computation wins. If the cache evicts a prefix and another request
  computes it again, later reuse is still credited to the first builder.
- It only knows what the tracer saw. Tokens cached before tracing started,
  or never registered, are reported with builder None.
- It never forgets: memory grows with the distinct tokens of a run (8 bytes
  per token).
"""

from __future__ import annotations

from array import array
from collections.abc import Hashable


class _Node:
    __slots__ = ("builder", "children", "tokens")

    def __init__(self, tokens: array, builder: str | None):
        self.children: dict[int, _Node] = {}
        self.tokens = tokens
        self.builder = builder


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
        self, namespace: Hashable, seq: array, start: int, end: int, builder: str
    ) -> None:
        """Record that builder computed positions [start, end) of seq.

        Positions already known keep their first builder. Unknown positions
        before start get builder None: someone computed them, but not here.
        """
        end = min(end, len(seq))
        node, pos = self._root(namespace), 0
        while pos < end:
            child = node.children.get(seq[pos])
            if child is None:
                break
            matched = _common_length(child.tokens, seq, pos)
            if matched < len(child.tokens):
                # Split so the shared part becomes its own node.
                head = _Node(child.tokens[:matched], child.builder)
                child.tokens = child.tokens[matched:]
                head.children[child.tokens[0]] = child
                node.children[seq[pos]] = head
                child = head
            node, pos = child, pos + matched
        for left, right, who in ((pos, start, None), (max(pos, start), end, builder)):
            if left < right:
                child = _Node(seq[left:right], who)
                node.children[seq[left]] = child
                node = child


def token_ids(req) -> array | None:
    """The request's tokens so far (prompt, then output), or None if unknown."""
    if getattr(req, "input_embeds", None) is not None:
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
