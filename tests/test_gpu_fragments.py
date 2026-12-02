from itertools import combinations, product
from random import Random

import pytest
import torch

from experiments.gpu_selector import proposals
from models.triple_pointer import TriplePointer
from search.enumerate import SearchSpace
from search.gpu_fragments import FIXED_EDGES, FragmentCheck
from search.graph import Graph


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_batched_fragments_agree_with_exhaustive_support(device):
    rng = Random(91)
    n = 8
    graph = Graph.from_edges(
        n, [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < .35], [0] * n)
    checker = FragmentCheck(graph, device, budget=400_000, batch_size=8)
    for family, size in (("edge", 2), ("star", 6), ("triangle", 3), ("triple", 3), ("subset", 5)):
        if family in ("triple", "subset"):
            edge_sets = [tuple(edge for edge in combinations(range(size), 2) if rng.random() < .4)
                         for _ in range(40)]
            exact = True
        else:
            edges = tuple((0, i) for i in range(1, size)) if family == "star" else FIXED_EDGES[family]
            edge_sets = [edges] * 40
            exact = False
        tasks = [tuple(frozenset(rng.sample(range(n), rng.randrange(1, n + 1)))
                       for _ in range(size)) for _ in range(40)]
        expected = [
            any((not exact or len(set(assignment)) == size)
                and all(graph.has_edge(assignment[a], assignment[b]) for a, b in edges)
                for assignment in product(*domains))
            for domains, edges in zip(tasks, edge_sets, strict=True)
        ]
        assert checker(family, tasks, required_edges=edge_sets if exact else None) == expected
        if family == "triangle":
            assert checker(family, tasks, triangle_kernel="intersection") == expected


def test_star_proposal_includes_every_residual_neighbor():
    graph = Graph.from_edges(6, [(0, v) for v in range(1, 6)], [0] * 6)
    space = SearchSpace(graph, graph, graph.adj, list(range(6)))
    domains = {u: frozenset({u}) for u in range(5)}
    domains[5] = frozenset({0})
    selected = proposals(space, domains, "star", 2, 100)
    assert selected == [((0, 1, 2, 3, 4, 5), 5)]
    checker = FragmentCheck(graph, "cpu", budget=100, batch_size=2)
    fragment = selected[0][0]
    assert checker("star", [tuple(domains[u] for u in fragment)]) == [False]


def test_triangle_checks_consistent_support_across_all_three_edges():
    graph = Graph.from_edges(6, [(u, (u + 1) % 6) for u in range(6)], [0] * 6)
    checker = FragmentCheck(graph, "cpu", budget=100, batch_size=2)
    domains = tuple(frozenset({u, u + 3}) for u in range(3))
    assert checker("edge", list(combinations(domains, 2))) == [True] * 3
    assert checker("triangle", [domains]) == [False]
    assert checker("triple", [domains], required_edges=[FIXED_EDGES["triangle"]]) == [False]


def test_subset_proposes_every_feasible_size_including_disconnected_full_set():
    graph = Graph.from_edges(6, [], [0] * 6)
    space = SearchSpace(graph, graph, graph.adj, list(range(6)))
    domains = {u: frozenset({u}) for u in range(6)}
    options = proposals(space, domains, "subset", 2, 100)
    assert {len(fragment) for fragment, _ in options} == {2, 3, 4, 5, 6}
    checker = FragmentCheck(graph, "cpu", budget=100, batch_size=2)
    assert checker("subset", [tuple(domains.values())], required_edges=[()]) == [True]
    assert checker("subset", [(frozenset({0}),) * 6], required_edges=[()]) == [False]


def test_fragment_budget_is_unknown_and_empty_domain_is_contradiction():
    graph = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0] * 3)
    checker = FragmentCheck(graph, "cpu", budget=1, batch_size=2)
    domain = frozenset(range(3))
    tasks = [(domain, domain, domain), (domain, domain, frozenset())]
    assert checker("triangle", tasks) == [None, False]
    assert checker("subset", tasks, required_edges=[(), ()]) == [None, False]


def test_injective_star_distinguishes_independent_support_from_distinct_images():
    graph = Graph.from_edges(5, [(0, 2), (0, 3), (1, 2), (1, 3), (1, 4)], [0] * 5)
    checker = FragmentCheck(graph, "cpu", budget=1000, batch_size=8)
    leaves = (frozenset({2, 3, 4}),) * 3
    tasks = [(frozenset({0}), *leaves), (frozenset({0, 1}), *leaves)]
    assert checker("star", tasks) == [True, True]
    assert checker("injective_star", tasks) == [False, True]


def test_subset_refinement_can_prove_hall_and_reach_exact_stage_under_budget():
    graph = Graph.from_edges(9, [(0, 1), (1, 2)], [0] * 9)
    checker = FragmentCheck(graph, "cpu", budget=20, batch_size=8)
    tasks = [
        (frozenset({0, 1}),) * 4,
        (frozenset({0, 3, 6}), frozenset({1, 4, 7}), frozenset({2, 5, 8})),
        (frozenset({0, 3, 6}), frozenset({1, 4, 7}), frozenset({5, 6, 8})),
    ]
    edges = [(), ((0, 1), (1, 2)), ((0, 1), (1, 2))]
    from collections import Counter

    stats = Counter()
    assert checker("subset", tasks, required_edges=edges, subset_refinement=False) == [None] * 3
    assert checker("subset", tasks, required_edges=edges, stats=stats) == [False, True, False]
    assert stats == {"subset_hall_cuts": 1, "subset_arc_cuts": 1,
                     "subset_refined_to_exact": 1, "subset_exact_calls": 1}


def test_pointer_can_force_skip_or_select_disconnected_subset():
    graph = Graph.from_edges(5, [], [0] * 5)
    space = SearchSpace(graph, graph, graph.adj, list(range(5)))
    domains = {u: frozenset({u}) for u in range(5)}
    pointer = TriplePointer("cpu", variable_size=True, allow_skip=True)
    for arguments, expected in (({"forced": ()}, ()), ({"witness": ()}, ()),
                                ({"forced": (4, 0, 2)}, (4, 0, 2)),
                                ({"forced": (4, 3, 2, 1, 0)}, (4, 3, 2, 1, 0))):
        subset, logprob = pointer(space, domains, None, **arguments)
        assert subset == expected
        assert torch.isfinite(logprob)
        (-logprob).backward()
    pointer.eval()
    with torch.no_grad():
        _, logprob = pointer(space, domains, None)
        assert torch.isfinite(logprob)


def test_pointer_three_can_stop_at_two_and_is_capped_at_three():
    graph = Graph.from_edges(5, [], [0] * 5)
    space = SearchSpace(graph, graph, graph.adj, list(range(5)))
    domains = {u: frozenset({u}) for u in range(5)}
    pointer = TriplePointer("cpu", variable_size=True, allow_skip=True, max_size=3).eval()
    with torch.no_grad():
        pointer.pointer.weight.zero_()
        pointer.skip.weight.zero_()
        pointer.stop.weight.zero_()
        pointer.skip.bias.fill_(-100)
        pointer.stop.bias.fill_(100)
        pair, _ = pointer(space, domains, None)
        assert len(pair) == len(set(pair)) == 2
        pointer.stop.bias.fill_(-100)
        triple, _ = pointer(space, domains, None)
        assert len(triple) == len(set(triple)) == 3
        pair, _ = pointer(space, {u: domains[u] for u in (0, 1)}, None)
        assert len(pair) == 2
        pointer.skip.bias.fill_(100)
        assert pointer(space, domains, None)[0] == ()
        assert len(pointer(space, domains, None, allow_skip=False)[0]) == 3
        with pytest.raises(ValueError, match="size limit"):
            pointer(space, domains, None, forced=(0, 1, 2, 3))


def test_call_gate_skips_before_pointer_and_checks_when_allowed():
    from collections import Counter
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    from experiments.gpu_selector import Policy

    graph = Graph.from_edges(2, [], [0, 0])
    space = SearchSpace(graph, graph, graph.adj, list(range(2)))
    domains = {u: frozenset({0}) for u in range(2)}
    checker = FragmentCheck(graph, "cpu", budget=100, batch_size=1)
    args = SimpleNamespace(proposals=1, decision_events=True)
    pointer = Mock(return_value=((0, 1), None))
    weights = tuple(np.zeros(shape, dtype=np.float32) for shape in ((1, 6), (1,), (1, 1), (1,)))
    policy = Policy("subset", checker, args, None, pointer=pointer, call_gate=(weights, 1))
    stats = Counter()
    assert policy(space, domains, None, stats) is False
    pointer.assert_not_called()
    assert (stats["gate_calls"], stats["gate_skips"], stats["decisions"], stats["checker_calls"]) == (1, 1, 0, 0)
    assert policy.records[0]["decision"] == "gate_skip"

    policy.call_gate = (weights, 0)
    assert policy(space, domains, None, stats) is True
    pointer.assert_called_once_with(space, domains, None, allow_skip=False)
    assert (stats["gate_calls"], stats["gate_skips"], stats["decisions"], stats["checker_calls"]) == (2, 1, 1, 1)
    assert policy.records[1]["decision"] == "contradiction"


def test_ac3_predicted_conflict_defers_a_satisfiable_branch():
    from types import SimpleNamespace

    import numpy as np

    from search.dynamic_dfs import dynamic_search

    graph = Graph.from_edges(5, [(u, u + 1) for u in range(4)], list(range(5)))
    space = SearchSpace(graph, graph, [np.array([u]) for u in range(5)], list(range(5)))

    def defer(_space, _child, _parent):
        return True

    args = SimpleNamespace(seconds=None, budget=None)
    baseline = dynamic_search(space, args, False)
    restored = dynamic_search(space, args, False, ac3_mode="defer", predict_ac3=defer)
    assert restored["embedding"] == baseline["embedding"] == list(range(5))
    assert restored["steps"] == baseline["steps"] == 5
    assert restored["defer_saved"] == restored["defer_resumed"] == 1
    assert restored["defer_first_match"] == 1
    assert restored["check_ac3"] == 1

    args.budget = 1
    stopped = dynamic_search(space, args, False, ac3_mode="defer", predict_ac3=defer)
    assert stopped["outcome"] == "step_limit"
    assert stopped["defer_remaining"] == 1
    assert stopped.get("defer_resumed", 0) == 0

    args.budget = None
    overflow = dynamic_search(space, args, False, ac3_mode="defer", predict_ac3=defer, deferred_limit=0)
    assert overflow["embedding"] == baseline["embedding"]
    assert overflow["defer_overflow"] == 1
    assert overflow.get("defer_saved", 0) == 0
