from itertools import combinations, product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.triple_pointer import TriplePointer
from search.graph import Graph
from search.triple_check import TripleCheck


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_triples_against_exhaustive_reference(device):
    graph = Graph.from_edges(5, [(0,1),(1,2),(2,0),(3,4)], [0]*5)
    q = Graph.from_edges(5, [(0,1),(1,2),(0,2),(2,3)], [0]*5)
    space = SimpleNamespace(q=q)
    triples = list(combinations(range(5), 3))
    checker = TripleCheck(graph, device, 125)
    rng = np.random.default_rng(27)
    for _ in range(15):
        domains = {u:frozenset(np.where(rng.random(5)<.5)[0].tolist()) for u in range(5)}
        expected = [any(len(set(images)) == 3 and all(
            triple[j] not in q.adj_set[triple[i]] or images[j] in graph.adj_set[images[i]]
            for i,j in combinations(range(3),2)) for images in product(*(domains[u] for u in triple)))
                    for triple in triples]
        assert checker.many(space, domains, triples) == expected
    checker.budget = 1
    assert checker.many(space, {u:frozenset(range(5)) for u in range(5)}, [(0,1,2)]) == [None]


def test_pointer_selects_distinct_vertices_and_replays_log_probability():
    graph = Graph.from_edges(4, [(0,1),(1,2),(2,3)], [0]*4)
    domains = {u:frozenset([0,u+1]) for u in range(4)}
    space = SimpleNamespace(q=graph, cand_set=domains)
    model = TriplePointer("cpu", 4)
    anchor = np.ones(4, np.float32)
    triple, lp = model(space, domains, anchor, sample=True)
    assert len(set(triple)) == 3
    _, actual = model(space, domains, anchor, forced=triple)
    torch.testing.assert_close(lp, actual)
    selected, imitation = model(space, domains, anchor, witness=(0,2,3))
    assert set(selected) == {0,2,3}
    (-imitation-actual).backward()
    assert model.relations.weight.grad is not None


def test_variable_pointer_replays_stop_and_can_select_the_whole_residual():
    graph = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3)], [0]*5)
    domains = {u: frozenset([0, u+1]) for u in range(5)}
    space = SimpleNamespace(q=graph, cand_set=domains)
    model = TriplePointer("cpu", variable_size=True)
    with torch.no_grad():
        model.stop.weight.zero_()
        model.stop.bias.fill_(100.)
    subset, logprob = model(space, domains, None)
    assert len(set(subset)) == 2
    _, replayed = model(space, domains, None, forced=subset)
    torch.testing.assert_close(logprob, replayed)
    whole, imitation = model(space, domains, None, witness=tuple(domains))
    assert set(whole) == set(domains)
    assert imitation.isfinite()


def test_fragment_larger_than_four_handles_conflict_and_budget():
    from search.pruning import check_fragment

    graph = Graph.from_edges(5, [], [0]*5)
    space = SimpleNamespace(q=graph, g=graph)
    vertices = tuple(range(5))
    domains = {u: frozenset(range(4)) for u in vertices}
    assert check_fragment(space, domains, vertices, 1) is None
    assert check_fragment(space, domains, vertices, 4096) is False
    domains[4] = frozenset({4})
    assert check_fragment(space, domains, vertices, 4096) is True


@pytest.mark.parametrize("first_match_seconds", [None, .15])
def test_fallback_combines_search_phases(monkeypatch, first_match_seconds):
    from experiments import coverage_portfolio as portfolio

    clock = iter([10., 10.25, 10.5])
    monkeypatch.setattr(portfolio, "perf_counter", lambda: next(clock))
    first = dict(steps=2, fms=None, first_match_seconds=None, solved=False, outcome="timeout")
    second = dict(steps=3, fms=3 if first_match_seconds else None,
                  first_match_seconds=first_match_seconds, rank_seconds=.05)
    monkeypatch.setattr(portfolio, "dynamic_search", lambda *args: first)
    monkeypatch.setattr(portfolio, "run", lambda *args, **kwargs: second)

    result = portfolio.solve(None, None, None, SimpleNamespace(seconds=1., budget=10), "fallback",
                             graph_model=None, policy=None, schedule=("dynamic", "graph_triple"),
                             first_share=.2)
    assert result["steps"] == 5
    assert result["fms"] == (5 if first_match_seconds else None)
    assert result["first_match_seconds"] == (pytest.approx(.4) if first_match_seconds else None)
    assert result["rank_seconds"] == .05


def test_enumeration_respects_short_first_match_deadline(monkeypatch):
    from experiments import coverage_portfolio as portfolio
    from search import dynamic_dfs

    clock = iter([10., 10.3, 10.31])
    monkeypatch.setattr(dynamic_dfs, "perf_counter", lambda: next(clock))
    graph = Graph.from_edges(1, [], [0])
    space = SimpleNamespace(q=graph, g=graph, cand_set=(frozenset({0}),))
    result = portfolio.dynamic_search(space, SimpleNamespace(seconds=1., budget=None), False,
                                      count_matches=True, first_match_seconds=.2)
    assert result["timed_out"]
    assert result["first_match_seconds"] is None
    assert result["steps"] == 0


def test_benchmark_resume_reuses_records_and_preserves_shuffle(tmp_path, monkeypatch):
    from experiments import joint_search

    queries = [(16, "sparse", i, SimpleNamespace(graph=i)) for i in range(3)]
    modes = {name: (name, {}) for name in ("a", "b", "c")}
    args = SimpleNamespace(seed=19, progress=False, seconds=1.)
    monkeypatch.setattr(joint_search, "indexed_space", lambda query, _: query)
    calls = []

    def solver(space, teacher, data, args, mode):
        calls.append((space, mode))
        return {"seconds": .05, "fms": None}

    def benchmark(name, previous=()):
        return joint_search.benchmark(queries, modes, None, None, None, args, {}, tmp_path / name,
                                      2, solver=solver, previous_records=previous)

    full = benchmark("full.jsonl")
    expected_calls = calls[6:]
    calls.clear()
    resumed = benchmark("resumed.jsonl", full[:1])
    assert calls == expected_calls
    assert resumed[0] == full[0]
    assert len(resumed) == len(queries)
    with pytest.raises(ValueError, match="Resume record 1"):
        benchmark("invalid.jsonl", full[1:])


def test_nell_resume_loads_checkpoints_and_reuses_branch_records(tmp_path):
    import json

    from experiments.triple_search import replay_summary, resume_nell
    from models.joint_dfs import JointModel

    source = tmp_path / "failed" / "results"
    source.mkdir(parents=True)
    target = tmp_path / "resumed"
    target.mkdir()
    for tag in ("pointer", "pointer_subset"):
        model = TriplePointer("cpu", variable_size=tag == "pointer_subset")
        for stage in ("imitation", "reward"):
            torch.save(model.state_dict(), source / f"{tag}_{stage}.pt")
    joint = JointModel(4, 5, 6)
    torch.save(joint.state_dict(), source / "joint_graph.pt")
    row = {"seconds": .1, "steps": 9, "complete": True, "pointer_imitation": {
        "proved": True, "decision_seconds": .01, "check_seconds": .02, "proved_subset_size_3": 1}}
    for name in ("training_traces.jsonl", "validation_branches.jsonl", "test_branches.jsonl"):
        (source / name).write_text(json.dumps(row) + "\n")
    (source.parent / "run.log").write_text("{'model': 'pointer', 'epoch': 1}\n")

    learned, runtime, history = resume_nell(SimpleNamespace(resume_from=source, out=target, device="cpu"))
    assert not learned["pointer_imitation"].training
    assert learned["pointer_subset_reward"].stop is not None
    np.testing.assert_array_equal(runtime["graph_model"].rank_weight, joint.rank.weight.detach().numpy())
    assert history == [{"model": "pointer", "epoch": 1}]
    summary = replay_summary(target / "test_branches.jsonl", learned)
    assert summary["pointer_imitation"]["closed_1ms_or_more"]["observed_saved_steps"] == 9
