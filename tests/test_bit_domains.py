from itertools import combinations
from random import Random
from types import SimpleNamespace

import networkx as nx

from search import bit_domains
from search.bit_domains import LabelBitsets, bit_search, restart_search
from search.dynamic_dfs import dynamic_search
from search.enumerate import SearchSpace
from search.filter import nlf_filter
from search.graph import Graph


def space(query, target):
    return SearchSpace(query, target, nlf_filter(query, target), list(range(query.n)))


def test_bit_search_matches_dfs_and_networkx():
    rng = Random(72613)
    limits = SimpleNamespace(seconds=None, budget=None)
    for _ in range(120):
        n = rng.randrange(5, 11)
        labels = [rng.choice((-1, 2)) for _ in range(n)]
        target = Graph.from_edges(n, (e for e in combinations(range(n), 2) if rng.random() < .4), labels)
        size = rng.randrange(2, n)
        query = target.induced_subgraph(rng.sample(range(n), size))
        if rng.random() < .7:
            edges = set(query.edges())
            edges.update(e for e in combinations(range(size), 2) if rng.random() < .25)
            query = Graph.from_edges(size, edges, query.labels)
        index = LabelBitsets(target)
        search_space = space(query, target)
        matcher = nx.algorithms.isomorphism.GraphMatcher(
            target.to_networkx(), query.to_networkx(), node_match=lambda a, b: a["label"] == b["label"],
        )
        expected = "sat" if matcher.subgraph_is_monomorphic() else "unsat"
        baseline = dynamic_search(search_space, limits, False)
        assert baseline["outcome"] == expected
        modes = ({}, {"backjump": True}, {"degree_order": True},
                 {"backjump": True, "degree_order": True}, {"memoize": True}, {"lazy_order": True})
        for options in modes:
            result = bit_search(search_space, index, limits, **options)
            assert result["outcome"] == expected
            if not options:
                assert result["steps"] == baseline["steps"]
                assert result["embedding"] == baseline["embedding"]
            if expected == "sat":
                mapping = result["embedding"]
                assert len(set(mapping)) == query.n
                assert all(query.labels[u] == target.labels[v] for u, v in enumerate(mapping))
                assert all(target.has_edge(mapping[u], mapping[v]) for u, v in query.edges())


def test_backjump_skips_unrelated_assignment_and_respects_limits():
    target = Graph.from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 0)], [0, 0, 0, 0, 1, 1])
    query = Graph.from_edges(4, [(0, 1), (1, 2), (2, 0)], [0, 0, 0, 1])
    search_space = space(query, target)
    index = LabelBitsets(target)
    limits = SimpleNamespace(seconds=None, budget=None)
    baseline = bit_search(search_space, index, limits)
    jumped = bit_search(search_space, index, limits, backjump=True)
    assert baseline["outcome"] == jumped["outcome"] == "unsat"
    assert jumped["skipped_siblings"] == 1
    assert jumped["steps"] < baseline["steps"]
    memoized = bit_search(search_space, index, limits, memoize=True)
    assert memoized["outcome"] == "unsat"
    assert memoized["memo_hits"] >= 1
    assert memoized["steps"] < baseline["steps"]
    limited = bit_search(search_space, index, SimpleNamespace(seconds=None, budget=2), backjump=True)
    assert limited["outcome"] == "step_limit"
    assert limited["steps"] == 2
    assert limited["jumps"] == 0


def test_restart_counts_both_passes_against_the_budget(monkeypatch):
    calls = []

    def search(_space, _index, limits, *, degree_order=False):
        calls.append((limits.budget, degree_order))
        if degree_order:
            return dict(outcome="step_limit", steps=limits.budget, fms=None, embedding=None)
        return dict(outcome="sat", steps=12, fms=12, embedding=[0])

    monkeypatch.setattr(bit_domains, "bit_search", search)
    search_space = SimpleNamespace(q=SimpleNamespace(n=16))
    result = restart_search(search_space, None, SimpleNamespace(seconds=None, budget=140))
    assert calls == [(128, True), (12, False)]
    assert result["steps"] == result["fms"] == 140
    assert result["restarts"] == 1
