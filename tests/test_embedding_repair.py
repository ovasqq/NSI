from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from search.bit_domains import LabelBitsets, bit_search
from search.embedding_repair import RepairProblem
from search.enumerate import SearchSpace
from search.graph import Graph


def triangle_problem():
    edges = [(0, 1), (1, 2), (0, 2)]
    query = Graph.from_edges(3, edges, [0, 1, 2])
    target = Graph.from_edges(6, [(0, 1), (1, 2), (3, 4), (4, 5), (3, 5)], [0, 1, 2, 0, 1, 2])
    domains = [np.array([u, u + 3]) for u in range(query.n)]
    return RepairProblem(SearchSpace(query, target, domains, range(query.n)))


def test_local_repair_keeps_boundary_edges_and_requires_a_joint_move():
    problem = triangle_problem()
    initial = (0, 1, 2)
    deadline = perf_counter() + 2
    assert problem.violations(initial) == ((0, 2),)
    assert problem.repair(initial, (0,), deadline, 20).mapping is None
    assert problem.repair(initial, (0, 2), deadline, 20).mapping is None
    limited = problem.repair(initial, (0, 1, 2), deadline, 1)
    assert limited.mapping is None
    assert limited.steps == 1
    repaired = problem.repair(initial, (0, 1, 2), deadline, 20)
    assert repaired.mapping == (3, 4, 5)
    assert problem.valid(repaired.mapping)


def test_greedy_start_charges_each_placement_against_the_budget():
    problem = triangle_problem()
    deadline = perf_counter() + 2
    start = problem.initial(deadline, 2)
    assert start.mapping is None
    assert start.steps == 2
    complete = problem.initial(deadline, 3)
    assert complete.steps == 3
    assert problem.valid(complete.mapping)


def test_dfs_ranker_preserves_exact_search_and_sees_the_active_prefix():
    problem = triangle_problem()
    index = LabelBitsets(problem.space.g)
    limits = SimpleNamespace(seconds=None, budget=None)
    calls = []

    def reorder(depth, u, prefix, candidates):
        assert depth == sum(v != -1 for v in prefix)
        assert prefix[u] == -1
        calls.append(depth)
        return list(reversed(candidates))

    reorder.max_depth = 1
    result = bit_search(problem.space, index, limits, backjump=True, degree_order=True, reorder=reorder)
    assert calls == [0]
    assert result["outcome"] == "sat"
    assert problem.valid(result["embedding"])
    with pytest.raises(ValueError, match="permute"):
        bit_search(problem.space, index, limits, reorder=lambda *_: [])
