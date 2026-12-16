"""Debug check of prefix provenance against the KV slots a request reads.

The prefix provenance index rebuilds who computed a reused prefix from token
ids and its own rules (eviction takes over, duplicates keep the first copy).
This check does not use either. It labels every KV slot with the request
that last wrote it, and reads the labels of the slots a request's cache hit
points to. A slot only holds what its last writer computed, so these labels
are the builders whose KV the request actually reads: SGLang's cache decides,
not a reimplementation of it.

A slot is written by a forward step: out_cache_loc lists, per request in
batch order, the slots its computed tokens go to. A cache hit is the start of
req.prefix_indices. Both are read on the scheduler thread before the step
runs. Reading them copies GPU tensors to the host every step, so this is for
test runs only (SGLANG_STEP_TRACE_PREFIX_ORACLE).

Not covered: KV loaded from host memory or storage (hierarchical cache,
retraction backups) is copied into slots, not computed there, so those slots
keep a stale label. Run the check without those features.
"""

from __future__ import annotations


def _as_list(values) -> list:
    return values.tolist() if hasattr(values, "tolist") else list(values)


class SlotOracle:
    def __init__(self) -> None:
        self._writer: dict[int, str] = {}

    def record(self, slots, writer: str) -> None:
        """writer computed the KV in slots."""
        for slot in _as_list(slots):
            self._writer[slot] = writer

    def sources(self, slots) -> tuple[tuple[str | None, int], ...]:
        """Writers of slots in order, as (writer, tokens) runs; None if unknown."""
        runs: list = []
        for slot in _as_list(slots):
            writer = self._writer.get(slot)
            if runs and runs[-1][0] == writer:
                runs[-1][1] += 1
            else:
                runs.append([writer, 1])
        return tuple((writer, count) for writer, count in runs)


def disagreeing_tokens(traced, actual) -> int:
    """Tokens whose builder differs between two run lists over the same range.

    If the ranges have different lengths, the surplus counts as disagreeing.
    """

    def expand(runs):
        return [builder for builder, count in runs for _ in range(count)]

    a, b = expand(traced), expand(actual)
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
