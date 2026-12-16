"""The provenance index against a naive reference, on random histories.

The reference stores, for every full token prefix, who computed its last
token. That is too slow for serving but obviously right, so any difference
is a bug in the radix tree: in splitting nodes, cutting at range bounds,
or applying the takeover rule to the wrong positions.

This checks the index's logic only. Whether its rules match what SGLang's
cache does is checked against the KV slots (test_prefix_oracle.py and
SGLANG_STEP_TRACE_PREFIX_ORACLE on a real run).
"""

import random
from array import array

import pytest
from test_prefix_provenance import provenance_module


class NaiveProvenance:
    def __init__(self):
        # (namespace, full prefix up to and including the position) -> (builder, step)
        self.at = {}

    def sources(self, namespace, seq, start, end):
        runs = []
        for i in range(start, min(end, len(seq))):
            builder = self.at.get((namespace, tuple(seq[: i + 1])), (None, None))[0]
            if runs and runs[-1][0] == builder:
                runs[-1][1] += 1
            else:
                runs.append([builder, 1])
        return tuple((builder, count) for builder, count in runs)

    def register(self, namespace, seq, start, end, builder, step=None, cached_through=None):
        for i in range(min(end, len(seq))):
            key = (namespace, tuple(seq[: i + 1]))
            old = self.at.get(key)
            if i < start:
                # Someone computed it, but not where we saw it.
                self.at.setdefault(key, (None, None))
            elif (
                old is None
                or step is None
                or cached_through is None
                or old[1] is None
                or old[1] <= cached_through
            ):
                self.at[key] = (builder, step)


def random_history(rng, operations):
    """Registrations over a few namespaces, with heavy prefix sharing.

    A small alphabet and sequences grown from earlier ones produce shared
    prefixes, divergence inside nodes, recomputation (eviction), duplicates
    and ranges that start or end mid-node.
    """
    sequences = [[]]
    step = 0
    for n in range(operations):
        base = rng.choice(sequences)
        seq = base[: rng.randint(0, len(base))] + [rng.randint(0, 3) for _ in range(rng.randint(0, 6))]
        sequences.append(seq)
        start = rng.randint(0, len(seq))
        end = rng.randint(start, len(seq) + 2)  # end may run past the sequence
        step += rng.choice((0, 1, 1, 2))  # same step, adjacent or later
        timing = rng.random()
        if timing < 0.15:
            kwargs = {}  # No step information: always takes over.
        else:
            kwargs = {"step": step, "cached_through": step - rng.choice((1, 2, 2, 3))}
        yield rng.choice(("ns-a", "ns-b")), array("q", seq), start, end, f"r{n}", kwargs


@pytest.mark.parametrize("seed", range(300))
def test_index_matches_naive_reference(seed, monkeypatch):
    rng = random.Random(seed)
    index = provenance_module(monkeypatch).PrefixProvenance()
    naive = NaiveProvenance()
    seen, log = [], []
    for namespace, seq, start, end, builder, kwargs in random_history(rng, 40):
        index.register(namespace, seq, start, end, builder, **kwargs)
        naive.register(namespace, seq, start, end, builder, **kwargs)
        log.append((namespace, list(seq), start, end, builder, kwargs))
        seen.append(seq)
        # The new sequence and a sample of earlier ones, in both namespaces:
        # the whole sequence (and past its end) and a few random ranges.
        for other in [seq, *rng.sample(seen, min(5, len(seen)))]:
            ranges = [(0, len(other) + 1)]
            for _ in range(3):
                lo = rng.randint(0, len(other))
                ranges.append((lo, rng.randint(lo, len(other) + 1)))
            for ns in ("ns-a", "ns-b"):
                for lo, hi in ranges:
                    got = index.sources(ns, other, lo, hi)
                    want = naive.sources(ns, other, lo, hi)
                    assert got == want, (
                        f"seed {seed}: sources({ns!r}, {list(other)}, {lo}, {hi}) "
                        f"= {got}, reference {want}; registrations: {log}"
                    )
