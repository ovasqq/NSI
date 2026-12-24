from time import perf_counter
from types import SimpleNamespace

import numpy as np

from experiments.benchmark_mapping_beam import beam, trial
from search.embedding_repair import RepairProblem
from search.enumerate import SearchSpace
from search.graph import Graph


def test_mapping_beam_can_cross_a_plateau_without_an_exact_solver(monkeypatch):
    query = Graph.from_edges(3, [(0, 1), (1, 2)], [0, 1, 2])
    target = Graph.from_edges(5, [(0, 1), (3, 4), (4, 2)], [0, 1, 2, 0, 1])
    domains = [np.array([0, 3]), np.array([1, 4]), np.array([2])]
    problem = RepairProblem(SearchSpace(query, target, domains, range(3)))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Mapping beam called the exact block solver")

    monkeypatch.setattr(problem, "repair", forbidden)
    initial = (0, 1, 2)
    state = (initial, problem.violations(initial))
    assert len(state[1]) == len(problem.violations((0, 4, 2))) == 1
    solution, steps, expanded, calls = beam(problem, state, perf_counter() + 1, 16, 4, 10)
    assert solution == (3, 4, 2)
    assert problem.valid(solution)
    assert 2 <= steps <= 16 and expanded >= 2 and calls == 0
    assert beam(problem, state, perf_counter() + 1, 1, 4, 10)[:2] == (None, 1)


def test_mapping_beam_exhaustion_is_not_an_unsat_proof():
    query = Graph.from_edges(2, [(0, 1)], [0, 1])
    target = Graph.from_edges(2, [], [0, 1])
    problem = RepairProblem(SearchSpace(query, target, [np.array([0]), np.array([1])], range(2)))
    result = trial(problem, SimpleNamespace(seconds=1, steps=10, beam=4, moves=10), None)
    assert result["outcome"] == "exhausted"
    assert result["steps"] == 2
    assert result["fms"] is None
