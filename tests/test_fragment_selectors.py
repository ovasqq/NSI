from itertools import combinations
from random import Random
from types import SimpleNamespace

import networkx as nx
import numpy as np
import torch

from experiments.check_policy_report import proof_step_report
from models.fragment_portfolio import PointerModel, ProofModel, freeze, freeze_pointer
from search.bit_domains import BitSuffix, LabelBitsets, bit_positions, bit_search, pack_positions
from search.bit_proofs import CHECKS, BitChecks, BitProofCache
from search.enumerate import SearchSpace
from search.filter import nlf_filter
from search.fragment_portfolio import FEATURE_COUNT, POINTER_FEATURE_COUNT, menu, remaining_domains, verify_action
from search.graph import Graph
from search.pruning import ResidualPruner, check_fragment
from search.selector_dfs import search


def make_space(q, g):
    return SearchSpace(q, g, nlf_filter(q, g), range(q.n))


def test_proof_step_report_separates_matches_proofs_and_censoring():
    trials = [
        ('off', 'a', 'sat', 7, 7), ('hall', 'a', 'sat', 5, 5),
        ('off', 'b', 'unsat', 8, None), ('hall', 'b', 'unsat', 3, None),
        ('off', 'c', 'step_limit', 8, None), ('hall', 'c', 'timeout', 4, None),
    ]
    rows = [dict(mode=mode, query=query, repeat=0, group='24/edited', outcome=outcome, steps=steps, fms=fms)
            for mode, query, outcome, steps, fms in trials]
    report = proof_step_report(rows, 8)['cohorts']['edited']
    assert report['modes']['off']['coverage']['8'] == dict(found_by_k=1, censored_before_k=0)
    assert report['modes']['hall']['coverage']['8'] == dict(found_by_k=1, censored_before_k=1)
    paired = report['paired_vs_off']['hall']
    assert (paired['both_sat'], paired['fms_sum'], paired['baseline_fms_sum']) == (1, 5, 7)
    assert (paired['both_unsat'], paired['unsat_steps_sum'], paired['baseline_unsat_steps_sum']) == (1, 3, 8)


def test_delayed_frontier_includes_live_child_and_every_untried_image():
    q = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0] * 3)
    g = Graph.from_edges(7, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 4)], [0] * 7)
    space = make_space(q, g)
    events = []

    def visit(probe):
        root = probe.continuation[0]
        live_child = len(probe.continuation) > 1
        cursor = root.cursor - int(live_child)
        assert probe.frontier_vertex == root.vertex
        assert probe.frontier == tuple(root.candidates[cursor:])
        if live_child:
            assert probe.continuation[1].incoming == (root.vertex, probe.frontier[0])
        domains = remaining_domains(probe, True)
        assert domains[root.vertex] == frozenset(probe.frontier)
        assert domains[root.vertex] <= probe.domains[root.vertex]
        events.append(cursor)
        pruner = ResidualPruner(space, 'forward')
        for action in menu(space, domains, probe):
            status, proof = verify_action(space, pruner, domains, action, 320)
            if status == 'proof':
                assert check_fragment(space, domains, proof, 10000) is False
        return False

    result = search(space, seconds=1., step_limit=1000, delay=4, depths=(0, 1), policy=visit, include_frontier=True)
    assert result['outcome'] == 'sat'
    assert any(cursor > 0 for cursor in events)


def test_bit_triangle_refutes_cycle_with_nonempty_single_edge_supports():
    q = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0] * 3)
    g = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)], [0] * 4)
    space = make_space(q, g)
    index = LabelBitsets(g)
    domains = tuple(pack_positions(sorted(row)) for row in space.cand_set)
    state = BitSuffix(0, 0b111, domains, (-1, -1, -1), 10, 10, 1)
    checks = BitChecks(space, index)
    assert checks('triangle', state) == (0, 1, 2)
    assert checks('hall', state) is None
    assert checks('star', state) is None


def test_bit_certificate_requires_a_live_scope_and_subset_domains():
    cache = BitProofCache()
    original = BitSuffix(0, 0b111, (0b001, 0b001, 0b110), (-1, -1, -1), 5, 5, 1)
    cache.add(original, (0, 1))
    assert cache.conflict(BitSuffix(2, 0b111, (0b001, 0b001, 0b010), (-1, -1, -1), 8, 6, 1)) == (0, 1)
    assert cache.conflict(BitSuffix(2, 0b111, (0b011, 0b001, 0b010), (-1, -1, -1), 8, 6, 1)) is None
    assert cache.conflict(BitSuffix(2, 0b101, (0b001, 0b001, 0b010), (-1, 0, -1), 8, 6, 1)) is None


def test_bit_proofs_integrate_with_backjump_and_keep_exact_verdicts():
    rng = Random(728)
    limits = SimpleNamespace(seconds=None, budget=None)
    total_cuts = 0

    class Policy:
        def __init__(self, space, index):
            self.space, self.index, self.checks = space, index, BitChecks(space, index)

        def eligible(self, _steps, _work, active, _width):
            return active > 1

        def check(self, state):
            nonlocal total_cuts
            for kind in CHECKS:
                scope = self.checks(kind, state)
                if scope is not None:
                    actual = {u: frozenset(self.index.images[self.checks.labels[u]][p]
                                           for p in bit_positions(state.domains[u])) for u in scope}
                    assert check_fragment(self.space, actual, scope, 100000) is False
                    replay = bit_search(self.space, self.index, limits, backjump=True, degree_order=True, suffix=state)
                    assert replay['outcome'] == 'unsat'
                    total_cuts += 1
                    return scope
            return None

    for _ in range(80):
        n = rng.randrange(7, 13)
        labels = [rng.randrange(2) for _ in range(n)]
        target = Graph.from_edges(n, [e for e in combinations(range(n), 2) if rng.random() < .42], labels)
        size = rng.randrange(3, 7)
        q = target.induced_subgraph(rng.sample(range(n), size))
        if rng.random() < .8:
            edges = set(q.edges()) | {e for e in combinations(range(size), 2) if rng.random() < .25}
            q = Graph.from_edges(size, edges, q.labels)
        space, index = make_space(q, target), LabelBitsets(target)
        expected = nx.algorithms.isomorphism.GraphMatcher(target.to_networkx(), q.to_networkx(),
                                                         node_match=lambda a, b: a['label'] == b['label'])
        result = bit_search(space, index, limits, backjump=True, degree_order=True, proof_policy=Policy(space, index))
        assert result['outcome'] == ('sat' if expected.subgraph_is_monomorphic() else 'unsat')
        if result['outcome'] == 'sat':
            images = result['embedding']
            assert len(set(images)) == size
            assert all(target.has_edge(images[u], images[v]) for u, v in q.edges())
    assert total_cuts > 0


def test_frozen_fragment_models_match_torch():
    rng = np.random.default_rng(44)
    for target_n in (None, 14):
        model = ProofModel(target_n).eval()
        features = rng.normal(size=(6, FEATURE_COUNT)).astype(np.float32)
        ids = rng.integers(-1, 14, size=(6, 24))
        expected = model(torch.from_numpy(features), torch.from_numpy(ids)).detach().numpy()
        np.testing.assert_allclose(freeze(model)(features, ids), expected, atol=1e-6)
        pointer = PointerModel(target_n).eval()
        nodes = rng.normal(size=(8, POINTER_FEATURE_COUNT)).astype(np.float32)
        ids = rng.integers(-1, 14, size=(8, 4))
        scores, head = pointer(torch.from_numpy(nodes[None]), torch.from_numpy(ids[None]),
                               torch.ones((1, 8), dtype=torch.bool))
        k = 2 + int(head[0, 1:].argmax())
        gate, picked = freeze_pointer(pointer)(nodes, ids)
        assert abs(gate - float(head[0, 0].detach())) < 1e-6
        assert picked == torch.argsort(-scores[0], stable=True)[:k].tolist()
