from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.dblp import DIGEST
from experiments.train_branch_selector import (describe_replay, fresh_cases, initialize_shared_weights,
                                               query_keys, read_cases, step_gain_loss)
from models.branch_selector import BranchSelector, candidate_indices, prepare_query
from queries.random_walk import Query
from queries.storage import save_query_set
from search.dynamic_dfs import dynamic_search
from search.enumerate import SearchSpace
from search.graph import Graph
from search.selector_checks import CPUChecks, DeviceChecks, DeviceGraph, check_local_arcs, has_cover
from search.selector_dfs import search


def example(target_edges, target_size=4):
    query = Graph.from_edges(3, [(0, 1), (1, 2), (2, 0)], [0]*3)
    target = Graph.from_edges(target_size, target_edges, [0]*target_size)
    return SearchSpace(query, target, [np.arange(target_size) for _ in range(query.n)], list(range(query.n)))


def test_resume_cursor_and_cut_the_active_ancestor():
    space = example([(0, 1), (1, 2), (2, 3), (3, 0)])
    bounds = dict(seconds=5, step_limit=1000)
    base = dynamic_search(space, SimpleNamespace(seconds=5, budget=1000), False)
    observed = []
    result = search(space, **bounds, delay=1, depths=(1, 1), max_probes=1, policy=observed.append)
    assert result['outcome'] == base['outcome'] == 'unsat'
    assert result['steps'] == base['steps']
    (probe,) = observed
    assert (probe.depth, probe.step, probe.branch_steps) == (1, 2, 1)
    replay = search(space, **bounds, continuation=probe.continuation)
    assert replay['outcome'] == 'unsat'
    assert replay['steps'] == 1
    cut = search(space, **bounds, delay=1, depths=(1, 1), max_probes=1,
                 policy=lambda p: CPUChecks(space, 100)(p, 'FULL')[0] == 'unsat')
    assert cut['outcome'] == 'unsat'
    assert base['steps'] - cut['steps'] == replay['steps']
    estimate = describe_replay(replay, True, .01)
    assert estimate['saved_steps'] == 1
    assert not estimate['savings_lower_bound']
    assert describe_replay(replay, False, .01)['saved_seconds'] == -.01


def test_training_probes_can_sample_entry_and_later_cursor_in_one_search():
    space = example([(0, 1), (1, 2), (2, 3), (3, 0)])
    probes = []
    result = search(space, seconds=5, step_limit=1000, depths=(1, 1), max_probes=2,
                    probe_delays=(0, 1), policy=probes.append)
    assert result['outcome'] == 'unsat'
    assert [(probe.probe_delay, probe.branch_steps) for probe in probes] == [(0, 0), (1, 1)]
    assert [search(space, seconds=5, step_limit=1000, continuation=p.continuation)['steps']
            for p in probes] == [2, 1]


def test_probe_filter_preserves_dfs_and_observes_unmaterialized_frames():
    space = example([(0, 1), (1, 2), (2, 3), (3, 0)])
    options = dict(seconds=5, step_limit=1000, depths=(1, 1), max_probes=20, probe_delays=(0, 1))
    all_probes, visits = [], []
    full = search(space, **options, policy=all_probes.append)
    sampled = search(space, **options, policy=lambda _: pytest.fail('Filtered probe was materialized'),
                     probe_filter=lambda delay, depth: visits.append((delay, depth)))
    assert visits == [(p.probe_delay, p.depth) for p in all_probes]
    assert sampled['outcome'] == full['outcome'] == 'unsat'
    assert sampled['steps'] == full['steps']


def test_propagation_on_fragment_can_refute_above_cartesian_budget():
    space = example([(0, 1), (1, 2), (2, 3), (3, 0)])
    space = SearchSpace(space.q, space.g, [np.array([0]), np.array([2]), np.array([1, 3])], space.order)
    graph = DeviceGraph(space.g, 'cpu')
    query = prepare_query(space.q, 'cpu', 1)
    probe = SimpleNamespace(mapping=(-1, -1, -1), domains=dict(enumerate(space.cand_set)))
    action = (0, 1, 2)
    assert DeviceChecks(space, graph, query, 1)(probe, action) == ('unknown', None)
    assert DeviceChecks(space, graph, query, 1, fragment_check='propagate')(probe, action) == ('unsat', 'arc')
    assert CPUChecks(space, 1, fragment_check='propagate')(probe, action) == ('unsat', 'arc')


def test_local_arc_rule_checks_shrunk_support_without_mutating_domains():
    space = example([(0, 1), (1, 2), (2, 3), (3, 0)])
    domains = {0: frozenset({0}), 1: frozenset({2}), 2: frozenset({1, 3})}
    probe = SimpleNamespace(domains=domains, parent_domains=domains | {1: frozenset({1, 2})})
    before = domains.copy()
    assert check_local_arcs(space, probe) == ('unsat', 'arc')
    assert domains == before
    probe.parent_domains = domains
    assert check_local_arcs(space, probe) == ('skip', None)


def test_selector_matches_candidate_bank_and_has_sparse_image_gradient():
    space = example([(0, 1), (1, 2), (2, 0)])
    query = prepare_query(space.q, 'cpu', 1)
    model = BranchSelector(space.g.degree, 1, width=16, layers=1, heads=4)
    packed = torch.tensor([[0, 0, 0, 12, 3], [2, 0, 0, 20, 6]])
    scores, buckets, indices, valid = model(query, packed)
    assert scores.shape == (2, 2)
    assert buckets.shape == (2, 5)
    assert torch.equal(indices, candidate_indices(query, (packed[:, :-2] != 0).float()))
    assert valid.tolist() == [[True], [False]]
    (scores[:, 0].sum() + buckets.sum()).backward()
    assert model.image.weight.grad.is_sparse
    assert model.image.weight.grad.coalesce().indices().tolist() == [[2]]


def test_step_gain_supervision_masks_censored_and_unavailable_actions():
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    steps = torch.tensor([[512, 0, 0]])
    lower_bounds = torch.tensor([[True, False, False]])
    available = torch.tensor([[True, True, False]])
    step_gain_loss(logits, steps, lower_bounds, available, torch.tensor([128, 512, 2048])).backward()
    assert logits.grad.sign().tolist() == [[[-1, -1, 0], [1, 1, 1], [0, 0, 0]]]


def test_initialize_from_legacy_seconds_transfers_shared_layers_only():
    source = BranchSelector([2, 2, 2], 1, width=16, layers=1)
    model = BranchSelector([2, 2, 2], 1, width=16, layers=1, gain_buckets=3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    state = dict(model=source.state_dict(), graph='dblp_proxy15', graph_sha256=DIGEST, image_embeddings=True)
    transferred = set(initialize_shared_weights(model, state))
    assert {'image.weight', 'blocks.0.qkv.weight', 'fragment.0.weight'} <= transferred
    assert set(before) - transferred == {'full.weight', 'full.bias', 'fragment.2.weight', 'fragment.2.bias',
                                        'steps.weight', 'steps.bias'}
    for name, actual in model.state_dict().items():
        reference = state['model'][name] if name in transferred else before[name]
        assert torch.equal(actual, reference)


def test_held_out_queries_do_not_depend_on_training_sizes(tmp_path):
    for size in (3, 4):
        for density_index, density in enumerate(('dense', 'sparse')):
            base = 100*size + 10*density_index
            queries = [Query(Graph.from_edges(size, [(0, 1)], [base+i]*size), [100*(base+i)])
                       for i in range(6)]
            save_query_set(tmp_path/f'size{size}_{density}.json', queries, {'graph': 'dblp_proxy15'})
    params = dict(query_dir=tmp_path, offset=0, validation_offset=2, validation_queries=1,
                  test_sizes=[4], test_offset=3, test_queries=2)
    small, _ = read_cases(SimpleNamespace(**params, train_sizes=[3], validation_sizes=[3], train_queries=1))
    large, _ = read_cases(SimpleNamespace(**params, train_sizes=[4], validation_sizes=[4], train_queries=2))
    assert [q.key for q in small['test']] == [q.key for q in large['test']]
    assert {q.query.n for q in small['train'] + small['validation']} == {3}
    assert {q.query.n for q in small['test']} == {4}


def test_fresh_training_queries_avoid_held_out_and_previous_epochs(monkeypatch, tmp_path):
    def query(label, origin, dense):
        edges = [(0, 1), (1, 2), (2, 3)]
        if dense:
            edges += [(0, 2), (0, 3), (1, 3)]
        return Query(Graph.from_edges(4, edges, [label]*4), list(range(origin, origin+4)))

    held_out = query(0, 0, True)
    dense_first, sparse_first = query(1, 10, True), query(2, 20, False)
    candidates = iter([query(0, 100, True), dense_first, sparse_first,
                       query(3, 10, True), query(4, 30, True), sparse_first, query(5, 40, False)])
    monkeypatch.setattr('experiments.train_branch_selector.sample_query', lambda *_: next(candidates))
    args = SimpleNamespace(train_queries=1, train_sizes=[4], seed=19)
    seen = set(query_keys(held_out))
    first = fresh_cases(None, args, 1, seen, tmp_path/'epoch1.json')
    second = fresh_cases(None, args, 2, seen, tmp_path/'epoch2.json')
    assert [case.query.labels[0] for case in first] == [1, 2]
    assert [case.query.labels[0] for case in second] == [4, 5]


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
def test_device_proofs_and_matching(device):
    for edges in ([(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 1), (1, 2), (2, 0)]):
        space = example(edges)
        query = prepare_query(space.q, device, 1)
        graph = DeviceGraph(space.g, device)
        check = DeviceChecks(space, graph, query, fragment_budget=100)
        probe = SimpleNamespace(mapping=(-1, -1, -1), domains=dict(enumerate(space.cand_set)))
        assert check(probe, 'FULL')[0] == CPUChecks(space, 100)(probe, 'FULL')[0]
        assert check(probe, (0, 1, 2))[0] == CPUChecks(space, 100)(probe, (0, 1, 2))[0]
        assert DeviceChecks(space, graph, query, 1)(probe, (0, 1, 2))[0] == 'unknown'
        anchored = SimpleNamespace(mapping=(0, -1, -1))
        assert [set(d.tolist()) for d in check.domains(anchored, (1, 2))] == [space.g.adj_set[0]] * 2
    rng = np.random.default_rng(10)
    for _ in range(25):
        allowed = rng.random((3, 4)) > .55
        exact = any(all(allowed[row, col] for row, col in enumerate(cols)) for cols in permutations(range(4), 3))
        assert has_cover(torch.as_tensor(allowed, device=device)) == exact
    # The third vertex forces a reassignment of an earlier greedy match.
    assert has_cover(torch.tensor([[1, 1, 0], [0, 1, 1], [1, 0, 0]], device=device, dtype=torch.bool))
