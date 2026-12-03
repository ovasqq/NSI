from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("sklearn")

from experiments.nell_ac3_predict import label_branch, select_thresholds, threshold_stats
from search.enumerate import SearchSpace
from search.graph import Graph
from search.pruning import ResidualPruner


def test_ac3_can_leave_an_infeasible_branch_open():
    triangle = Graph.from_edges(3, [(0, 1), (1, 2), (2, 0)], [0] * 3)
    square = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)], [0] * 4)
    space = SearchSpace(triangle, square, [np.arange(4)] * 3, list(range(3)))
    pruner = ResidualPruner(space, "forward")
    domains = dict(enumerate(space.cand_set))
    verdict = label_branch(space, pruner, domains, SimpleNamespace(seconds=None, budget=100))
    assert verdict["ac3_conflict"] is False
    assert verdict["branch_unsat"] is True

    limited = label_branch(space, pruner, domains, SimpleNamespace(seconds=None, budget=0))
    assert limited["ac3_conflict"] is False
    assert limited["branch_unsat"] is None

    domains[0], domains[1] = frozenset({0}), frozenset({2})
    verdict = label_branch(space, pruner, domains, SimpleNamespace(seconds=None, budget=100))
    assert verdict["ac3_conflict"] is verdict["branch_unsat"] is True
    assert verdict["residual_steps"] == 0


def test_strict_threshold_counts_unknowns_and_ties_conservatively():
    rows = [dict(branch_unsat=y, ac3_conflict=False) for y in (True, True, None, False)]
    values = np.array([.9, .8, .8, .1])
    assert select_thresholds(rows, "branch_unsat", values, 2)["1.0"] is None
    assert select_thresholds(rows, "branch_unsat", values, 1)["1.0"] == .9
    assert threshold_stats(rows, "branch_unsat", values >= .8)["precision_lower"] == 2/3
