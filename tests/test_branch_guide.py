from types import SimpleNamespace

import numpy as np
import torch

from experiments.benchmark_engine_guide import fit_cost_tree, restore_isolates, tree_action
from experiments.benchmark_search_portfolio import CostModel, freeze
from models.branch_guide import (ARCHITECTURES, CORE_FEATURES, NEIGHBOR_FEATURES,
                                 BranchGuideModel, frozen_ranker)
from search.bit_domains import LabelBitsets, bit_search
from search.enumerate import SearchSpace
from search.filter import nlf_filter
from search.graph import Graph


def test_frozen_scores_match_torch():
    rng = np.random.default_rng(58)
    for kind in ARCHITECTURES:
        model = BranchGuideModel(kind).eval()
        score = frozen_ranker(model)
        for width, neighbors in ((2, 1), (8, 5)):
            core = rng.normal(size=(width, CORE_FEATURES)).astype(np.float32)
            rows = rng.normal(size=(width, neighbors, NEIGHBOR_FEATURES)).astype(np.float32)
            with torch.no_grad():
                expected = model(torch.from_numpy(core[None]), torch.from_numpy(rows[None]),
                                 torch.ones((1, width, neighbors), dtype=torch.bool),
                                 torch.ones((1, width), dtype=torch.bool))[0]
            np.testing.assert_allclose(score(core, rows), expected.numpy(), rtol=1e-5, atol=1e-6)


def test_frozen_portfolio_matches_torch():
    model = CostModel().eval()
    rng = np.random.default_rng(124)
    tokens = rng.normal(size=(8, 5)).astype(np.float32)
    context = rng.normal(size=9).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(tokens[None]), torch.from_numpy(context[None]),
                         torch.ones((1, len(tokens)), dtype=torch.bool))[0]
    np.testing.assert_allclose(freeze(model)(tokens, context), expected.numpy(), rtol=1e-5, atol=1e-6)


def test_pathlad_compact_witness_restores_isolated_vertices():
    query = Graph.from_edges(4, [(0, 2)], [0] * 4)
    assert restore_isolates(query, (1,), 5, (0, 4), [0, 2]) == [0, 4, 2, 1]
    assert restore_isolates(query, (1,), 5, (0, 2), [0, 2]) is None


def test_cost_rule_splits_cases_by_best_exact_engine():
    inputs = np.arange(20, dtype=float).reshape(-1, 1)
    costs = np.tile([.1, .3, .2], (20, 1))
    costs[10:] = [.3, .2, .1]
    rule = fit_cost_tree(inputs, costs, 1)
    assert tree_action(rule, inputs[0]) == 0
    assert tree_action(rule, inputs[-1]) == 2


class SnapshotGuide:
    def __init__(self, candidate):
        self.candidate = candidate
        self.snapshots = []

    def eligible(self, _steps, _remaining, _width):
        return not self.snapshots

    def choose(self, state):
        self.snapshots.append(state)
        return self.candidate


def test_guide_permutations_and_forced_replays_keep_symbolic_outcomes():
    graph = Graph.from_edges(7, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (4, 6)], [0] * 7)
    q = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0] * 3)
    space = SearchSpace(q, graph, nlf_filter(q, graph), range(q.n))
    index = LabelBitsets(graph)
    limits = SimpleNamespace(seconds=None, budget=None)
    guide = SnapshotGuide(1)
    expected = bit_search(space, index, limits, backjump=True, degree_order=True)
    result = bit_search(space, index, limits, backjump=True, degree_order=True, guide=guide)
    assert result['embedding'] == expected['embedding']
    state = guide.snapshots[0]
    failed = bit_search(space, index, limits, backjump=True, forced_branch=(state, 0))
    success = bit_search(space, index, limits, backjump=True, forced_branch=(state, 4))
    assert failed['outcome'] == 'unsat'
    assert success['outcome'] == 'sat'
    assert success['embedding'][state.vertex] == 4
    assert all(graph.has_edge(success['embedding'][u], success['embedding'][v]) for u, v in q.edges())


class ProbeGuide(SnapshotGuide):
    probe_seconds = 5.

    def __init__(self, candidate, steps):
        super().__init__(candidate)
        self.probe_steps = steps
        self.probes = []

    def record_probe(self, result):
        self.probes.append(result)


def test_neural_probe_charges_its_steps_and_preserves_search_after_a_miss():
    graph = Graph.from_edges(7, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (4, 6)], [0] * 7)
    q = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0] * 3)
    space = SearchSpace(q, graph, nlf_filter(q, graph), range(q.n))
    index = LabelBitsets(graph)
    limits = SimpleNamespace(seconds=None, budget=None)
    baseline = bit_search(space, index, limits, backjump=True, degree_order=True)

    short = ProbeGuide(4, 1)
    result = bit_search(space, index, limits, backjump=True, degree_order=True, guide=short)
    assert short.probes[0]['outcome'] == 'step_limit'
    assert result['steps'] == baseline['steps'] + 1
    assert result['embedding'] == baseline['embedding']

    long = ProbeGuide(4, 64)
    result = bit_search(space, index, SimpleNamespace(seconds=None, budget=3),
                        backjump=True, degree_order=True, guide=long)
    assert long.probes[0]['outcome'] == result['outcome'] == 'sat'
    assert result['steps'] == result['fms'] == 3
    assert result['embedding'][0] == 4
