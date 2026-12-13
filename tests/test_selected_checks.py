from collections import deque
from itertools import combinations, product
from random import Random
from types import SimpleNamespace

import numpy as np

from experiments.joint_search import indexed_space
from experiments.nell_frontier import Kernel, explore
from experiments.proof_selector import add_query_edges, trial
from queries.random_walk import Query
from search.check_gates import CheckTiming, PairTopology
from search.enumerate import SearchSpace
from search.graph import Graph
from search.nlf_index import NLFIndex
from search.pruning import ResidualPruner
from search.residual_proofs import local_lad_conflict
from search.selected_checks import (
    Check, ParityIndex, ProofSelector, Refutation, SupportCache, forced_refutation, lift_forced_refutation,
    proposals, support,
)


def test_pair_checks_injectivity_beyond_arc_matching_and_local_lad():
    q = Graph.from_edges(5, product(range(2), range(2, 5)), [0, 0, 1, 1, 1])
    edges = [(a, b + 4) for a, b in product(range(4), repeat=2) if a != b]
    g = Graph.from_edges(8, edges, [0] * 4 + [1] * 4)
    space = indexed_space(q, NLFIndex(g))
    domains = dict(enumerate(space.cand_set))
    pruner = ResidualPruner(space, "forward")
    assert pruner.check_arcs(domains.copy())
    assert pruner.covers_matching(domains)
    assert not local_lad_conflict(pruner, domains)
    checks = proposals(space, domains, [2], 4096)
    pair, = (c for c in checks if c.vertices == (0, 1, 2, 3, 4))
    assert support(space, domains, pair) is None


def test_all_proposed_relaxations_match_brute_force():
    rng = Random(74)
    all_families = set()
    for _ in range(70):
        q = Graph.from_edges(5, (p for p in combinations(range(5), 2) if rng.random() < .7), [0] * 5)
        g = Graph.from_edges(6, (p for p in combinations(range(6), 2) if rng.random() < .5), [0] * 6)
        space = SimpleNamespace(q=q, g=g)
        domains = {u: frozenset(rng.sample(range(6), rng.randint(1, 4))) for u in range(q.n)}
        for check in proposals(space, domains, [0, 2], 4096):
            all_families.add(check.family)
            vertices = check.vertices
            edges = []
            if check.family != "hall":
                edges = [(i, j) for i, j in combinations(range(len(vertices)), 2)
                         if i < 2 and q.has_edge(vertices[i], vertices[j])]

            def valid(images):
                return (len(set(images)) == len(images)
                        and all(g.has_edge(images[i], images[j]) for i, j in edges))

            found = support(space, domains, check)
            assert (found is not None) == any(valid(images) for images in product(*(domains[u] for u in vertices)))
            if found is not None:
                assert valid(found)
                assert all(v in domains[u] for u, v in zip(vertices, found, strict=True))
    assert all_families == {"hall", "edge", "pair"}


def test_pair_topology_follows_the_residual_query():
    q = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)], [0] * 5)
    gate = PairTopology(q)
    domains = {u: frozenset({u}) for u in range(q.n)}
    assert gate.allows(domains, [0])
    assert not gate.allows(domains, [4])
    assert not gate.allows({u: d for u, d in domains.items() if u != 2}, [0])


def test_two_forced_assignments_expose_a_conflict():
    q = Graph.from_edges(3, [(0, 1), (1, 2)], [0] * 3)
    g = Graph.from_edges(4, [(0, 1), (2, 3)], [0] * 4)
    space = SimpleNamespace(q=q, g=g)
    domains = {0: frozenset({0}), 1: frozenset({1, 2}), 2: frozenset({3})}
    assert forced_refutation(space, domains, 0, 128) is None
    proof = forced_refutation(space, domains, 0, 128, follow=True)
    assert proof.vertices == (0, 1, 2)
    assert proof.applies(domains)
    assert not proof.applies({**domains, 0: frozenset({0, 2})})
    assert forced_refutation(space, domains, 0, 1, follow=True) is None


def test_lifting_checks_all_images_before_refuting_wider_domain():
    q = Graph.from_edges(3, [(0, 1), (1, 2)], [0] * 3)
    parent = {0: frozenset({0, 1}), 1: frozenset({2, 3}), 2: frozenset({4})}
    child = {**parent, 0: frozenset({0})}
    blocked = SimpleNamespace(q=q, g=Graph.from_edges(5, [(0, 2), (1, 3)], [0] * 5))
    proof = forced_refutation(blocked, child, 0, 128, follow=True)
    lifted = lift_forced_refutation(blocked, parent, proof, 128)
    assert lifted.applies(parent)
    feasible = SimpleNamespace(q=q, g=Graph.from_edges(5, [(0, 2), (1, 3), (3, 4)], [0] * 5))
    proof = forced_refutation(feasible, child, 0, 128, follow=True)
    assert proof is not None
    assert lift_forced_refutation(feasible, parent, proof, 128) is None


def test_forced_refutations_are_sound_with_adjacency_and_injectivity():
    rng = Random(122)
    proofs = set()
    for _ in range(90):
        q = Graph.from_edges(4, (p for p in combinations(range(4), 2) if rng.random() < .5), [0] * 4)
        g = Graph.from_edges(5, (p for p in combinations(range(5), 2) if rng.random() < .5), [0] * 5)
        space = SimpleNamespace(q=q, g=g)
        domains = {0: frozenset({rng.randrange(5)})}
        domains.update({u: frozenset(rng.sample(range(5), rng.randint(1, 3))) for u in range(1, 4)})
        proof = forced_refutation(space, domains, 0, 128, follow=True)
        if proof is None:
            continue
        proofs.add(len(proof.vertices))
        for images in product(*proof.domains):
            if len(set(images)) != len(images):
                continue
            assert any(q.has_edge(proof.vertices[i], proof.vertices[j]) and not g.has_edge(images[i], images[j])
                       for i, j in combinations(range(len(images)), 2))
    assert proofs == {2, 3}


def test_witness_and_refutation_reused_only_in_valid_scope():
    cache = SupportCache(replay_limit=1)
    check = Check("hall", (0, 1), 4)
    blocked = {0: frozenset({1}), 1: frozenset({1})}
    expanded = {**blocked, 1: frozenset({1, 2})}
    proof = Refutation(check.vertices, tuple(blocked.values()))
    cache.save(check, proof)
    cache.save(check, (1, 2))
    assert cache.lookup(check, blocked) is proof
    assert cache.lookup(check, expanded) is True
    assert cache.lookup(check, {**expanded, 0: frozenset({3})}) is None
    assert cache.recent(blocked, blocked, 4096) == (proof, None)
    assert cache.recent({0: blocked[0]}, blocked, 4096) == (None, None)
    assert cache.recent(expanded, expanded, 4096) == (None, None)
    hit, retry = cache.recent(expanded, {**expanded, 0: frozenset({1, 3})}, 4096)
    assert not hit and retry.vertices == (0, 1)


def test_frontier_matches_baseline_first_embedding_with_selected_checks():
    rng = Random(83)
    for _ in range(50):
        g = Graph.from_edges(8, (p for p in combinations(range(8), 2) if rng.random() < .48), [0] * 8)
        edges = {(0, 1), (1, 2), (2, 3), (3, 4)}
        edges.update(p for p in combinations(range(5), 2) if rng.random() < .3)
        q = Graph.from_edges(5, edges, [0] * 5)
        space = indexed_space(q, NLFIndex(g))
        for ranker in ("dfs", "dynamic"):
            kernel = Kernel(space, ranker, None, None, None, "cpu")
            args = kernel, "base", None
            base = explore(*args, [("expand", kernel.root)], deque(), 10_000, 10.)
            for options in ({}, {"watch": True}, {"replay": True},
                            {"replay": True, "backjump": True}, {"spacing": 2, "fraction": .1},
                            {"forced_steps": 1}, {"forced_steps": 2},
                            {"forced_steps": 2, "backjump": True},
                            {"forced_steps": 2, "screen": True, "sibling_delay": 1},
                            {"replay": True, "forced_steps": 2, "screen": True}):
                selector = ProofSelector(space, grace=0, **options)
                result = explore(*args, [("expand", kernel.root)], deque(), 10_000, 10.,
                                 proof_selector=selector)
                assert result["outcome"] == base["outcome"]
                assert result["mapping"] == base["mapping"]
                assert result.get("steps", 0) <= base.get("steps", 0)


def test_backjump_uses_parent_refutation_and_preserves_root_alternative():
    q = Graph.from_edges(5, [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2)], [0, 1, 2, 2, 2])
    g = Graph.from_edges(10, [(0, 2), (0, 3), (0, 4), (0, 5), (2, 4), (3, 5),
                              (1, 6), (1, 7), (1, 8), (1, 9), (6, 7)],
                         [0, 0, 1, 1, 2, 2, 1, 2, 2, 2])
    candidates = [np.array(x) for x in ([0, 1], [2, 3, 6], *([[4, 5, 7, 8, 9]] * 3))]
    space = SearchSpace(q, g, candidates, list(range(q.n)))
    kernel = Kernel(space, "dfs", None, None, None, "cpu")
    selector = ProofSelector(space, grace=1, replay=True, backjump=True)
    base = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.)
    actual = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.,
                     proof_selector=selector)
    assert actual["proof_backjump_frames"] == actual["proof_widened_cuts"] == 1
    assert actual["mapping"] == base["mapping"] == (1, 6, 7, 8, 9)
    assert actual["steps"] < base["steps"]


def test_delayed_suffix_refutation_keeps_other_frames():
    q = Graph.from_edges(3, [(0, 1), (0, 2), (1, 2)], [0, 1, 2])
    g = Graph.from_edges(7, [(0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (5, 6)],
                         [0, 0, 1, 1, 2, 1, 2])
    candidates = [np.array(x) for x in ([0, 1], [2, 3, 5], [4, 6])]
    space = SearchSpace(q, g, candidates, [0, 1, 2])
    kernel = Kernel(space, "dfs", None, None, None, "cpu")
    selector = ProofSelector(space, grace=0, forced_steps=2, screen=True, sibling_delay=1)
    observations = {}

    def observe(node, step, work):
        def finish(end_step, end_work, complete):
            observations[node.mapping] = end_step - step, end_work - work, complete
        return finish

    base = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.,
                   branch_observer=observe)
    actual = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.,
                     proof_selector=selector)
    assert actual["proof_suffix_cuts"] == actual["proof_suffix_images"] == 1
    assert actual["mapping"] == base["mapping"] == (1, 5, 6)
    assert actual["steps"] == base["steps"] - 1
    assert observations[(0, -1, -1)][0::2] == (2, True)
    assert observations[(1, -1, -1)][0::2] == (2, False)
    assert observations[(0, -1, -1)][1] >= 0

    disabled = CheckTiming(space, "forced", "learned_yield", spacing=4, fraction=.1,
                           work_limit=128, model=dict(bias=.25, stumps=[], threshold=.5))
    actual = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.,
                     proof_selector=disabled)
    assert actual["mapping"] == base["mapping"]
    assert actual["steps"] == base["steps"]
    assert actual["proof_gate_static_off"] == 1
    assert "proof_dispatches" not in actual


def test_parity_cuts_odd_cycle_and_incompatible_orientation():
    g = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)], [0] * 4)
    index = ParityIndex(g)
    edge = Graph.from_edges(2, [(0, 1)], [0, 0])
    space = SearchSpace(edge, g, [np.array([0, 2, 3]), np.array([3])], [0, 1])
    kernel = Kernel(space, "dfs", None, None, None, "cpu")
    base = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.)
    actual = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.,
                     parity=index.check(space))
    assert actual["proof_parity_root_images"] == 1
    assert actual["mapping"] == base["mapping"] == (2, 3)

    triangle = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0] * 3)
    space = SearchSpace(triangle, g, [np.arange(g.n)] * 3, [0, 1, 2])
    kernel = Kernel(space, "dfs", None, None, None, "cpu")
    actual = explore(kernel, "base", None, [("expand", kernel.root)], deque(), 100, 10.,
                     parity=index.check(space))
    assert actual["outcome"] == "unsat"
    assert actual["proof_parity_root_cuts"] == 1
    assert "steps" not in actual
    # No model was supplied to this deliberately impossible NeuGN trial.
    checked = trial(space, "parity", "neugn", None, None, None, None, 10., parity_index=index)
    assert checked["outcome"] == "unsat"
    assert checked["neugn_calls"] == 0
    disconnected = Graph.from_edges(2, [], [0, 0])
    space = SearchSpace(disconnected, g, [np.array([0]), np.array([1])], [0, 1])
    assert index.check(space) is None


def test_extra_edge_fixture_can_certify_negative_with_nonempty_initial_domains():
    g = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)], [0] * 4)
    q = g.induced_subgraph([0, 1, 2])
    index = NLFIndex(g)
    source = (3, "sparse", 0, Query(q, [0, 1, 2]))
    cases, added = add_query_edges([source], index, 17, odd_cycle=True)
    assert list(added.values()) == [[(0, 2)]]
    harder = cases[0][-1].graph
    space = indexed_space(harder, index)
    assert all(space.cand_set)
    assert ParityIndex(g).check(space).orientations == 0
