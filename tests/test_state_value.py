from time import perf_counter

import numpy as np
import torch

from experiments.benchmark_embedding_repair import pack, state_features
from models.state_value import WORK_BINS, StateValue
from search.embedding_repair import RepairProblem
from search.enumerate import SearchSpace
from search.graph import Graph
from search.state_moves import neighbors


def problem():
    q = Graph.from_edges(3, [(0, 1), (1, 2), (0, 2)], [0, 1, 2])
    g = Graph.from_edges(6, [(0, 1), (1, 2), (3, 4), (3, 5), (4, 5)], [0, 1, 2, 0, 1, 2])
    domains = [np.array([u, u + 3]) for u in range(q.n)]
    return RepairProblem(SearchSpace(q, g, domains, range(q.n)))


def test_neighbors_account_for_candidate_work_and_stop_at_exact_match():
    p = problem()
    mapping = (0, 1, 2)
    broken = p.violations(mapping)
    deadline = perf_counter() + 2
    limited, spent = neighbors(p, mapping, broken, {mapping}, deadline, 1, 10, 20)
    assert spent <= 1
    assert all(defects for _, defects in limited)
    moves, spent = neighbors(p, mapping, broken, {mapping}, deadline, 40, 10, 20)
    assert 0 < spent <= 40
    assert moves[-1] == ((3, 4, 5), ())
    assert all(len(set(f)) == p.space.q.n for f, _ in moves)
    assert all(all(v in p.domains[u] for u, v in enumerate(f)) for f, _ in moves)
    assert all(p.violations(f) == defects for f, defects in moves)
    assert len({f for f, _ in moves}) == len(moves)


def test_state_value_encodes_candidate_mappings_and_caps_expected_work():
    p = problem()
    mappings = [(0, 1, 2), (3, 4, 5)]
    batch = pack([state_features(p, f, p.violations(f), []) for f in mappings])[:5]
    model = StateValue(3, width=128).eval()
    with torch.no_grad():
        logits = model(torch.zeros(6, 128), *batch)
    assert logits.shape == (len(mappings), len(WORK_BINS) + 1)
    assert torch.isfinite(logits).all()
    small = model.capped_work(logits, 64)
    large = model.capped_work(logits, 256)
    assert ((0 <= small) & (small <= 64) & (small <= large) & (large <= 256)).all()
