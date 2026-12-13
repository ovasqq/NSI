"""Inductive model checks: features, forward, inductivity, learning, hook."""

import random

import networkx as nx
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models.inductive import InductiveConfig, InductiveNeuGN, g_features
from models.inductive_hook import InductiveReorder
from queries.random_walk import sample_query
from search.enumerate import SearchSpace, enumerate_matches
from search.filter import nlf_filter
from search.graph import Graph
from search.order import gql_order
from train.train_inductive import _candidate_extra, collate_inductive, load_model, make_examples


@pytest.fixture(scope="module")
def g() -> Graph:
    nxg = nx.connected_watts_strogatz_graph(120, 6, 0.3, seed=2)
    rng = random.Random(2)
    for v in nxg.nodes:
        nxg.nodes[v]["label"] = rng.randrange(3)
    return Graph.from_networkx(nxg)


def small_model(g: Graph, **kw) -> InductiveNeuGN:
    torch.manual_seed(0)
    cfg = InductiveConfig(num_labels=3, d=32, layers=1, heads=4, ffn=64, **kw)
    return InductiveNeuGN(cfg, *g_features(g)).eval()


def test_g_features(g):
    labels, logdeg = g_features(g)
    assert (labels == g.labels).all()
    assert np.allclose(logdeg, np.log1p(g.degree))
    assert logdeg.shape == (g.n,)


def test_model_has_no_vertex_id_parameters(g):
    model = small_model(g)
    for p in model.parameters():
        for dim in p.shape:
            assert dim != g.n, f"trainable parameter {tuple(p.shape)} depends on |V(G)|"


def test_forward_shapes_and_padding_invariance(g):
    model = small_model(g)
    rng = np.random.default_rng(0)
    items = []
    while len(items) < 4:
        items.extend(make_examples(g, rng, 4, 6, label_depth=2, budget=10_000_000))
    batch = collate_inductive(items)
    s = model(batch)
    assert s.shape == (len(items), 32)
    scores = model.score(s, batch["cand"], batch["extra"])
    assert scores.shape == batch["cand"].shape
    alone = collate_inductive(items[:1])
    assert torch.allclose(model(alone), s[:1], atol=1e-5)


def test_learning(g):
    model = small_model(g).train()
    rng = np.random.default_rng(1)
    items = []
    while len(items) < 8:
        items.extend(make_examples(g, rng, 4, 6, label_depth=2, budget=10_000_000))
    batch = collate_inductive(items)

    def loss_fn():
        s = model(batch)
        scores = model.score(s, batch["cand"], batch["extra"])
        m = batch["cand_mask"]
        return F.mse_loss(scores[m], batch["target"][m])

    first = loss_fn().item()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(30):
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss_fn().item() < 0.9 * first


def test_hook_preserves_completeness(g):
    model = small_model(g)
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = sample_query(g, int(rng.integers(4, 8)), rng).graph
        cand = nlf_filter(q, g)
        order = gql_order(q, cand)
        base = enumerate_matches(q, g, cand, order, store_embeddings=True)
        hook = InductiveReorder(model, q, max_depth=3)
        res = enumerate_matches(q, g, cand, order, hook, store_embeddings=True)
        assert set(res.embeddings) == set(base.embeddings)
        assert res.steps == base.steps


def test_hook_ranks_by_scores(g):
    model = small_model(g)
    rng = np.random.default_rng(4)
    q = sample_query(g, 6, rng).graph
    hook = InductiveReorder(model, q, max_depth=3)
    cands = list(range(0, 40, 3))
    out = hook(0, 0, [-1] * q.n, cands)
    s = hook.scores(0, [-1] * q.n, 0, cands)
    assert sorted(out) == cands
    assert [s[cands.index(v)].item() for v in out] == sorted(s.tolist(), reverse=True)
    assert hook(3, 0, [-1] * q.n, cands) == cands  # beyond max_depth


def test_candidate_features_and_scores_survive_data_vertex_relabeling(g):
    q = Graph.from_edges(3, [(0, 1), (1, 2)], [0, 0, 0])
    cand = nlf_filter(q, g)
    order = gql_order(q, cand)
    space = SearchSpace(q, g, cand, order)
    depth = 1
    mapping = [-1] * q.n
    mapping[order[0]] = int(cand[order[0]][0])
    u = order[depth]
    cands = space.local_candidates(depth, mapping, {mapping[order[0]]})
    assert len(cands) > 1
    model = small_model(g)
    hook = InductiveReorder(model, q, cand=cand, space=space)
    extra = hook._extra(depth, u, mapping, cands)[0].cpu().numpy()
    expected_ratio = np.log1p(g.degree[cands]) - np.log1p(q.degree[u])
    assert np.allclose(extra[:, 0], expected_ratio)
    training_extra = _candidate_extra(g, space, order, depth, u, mapping, cands)
    assert np.allclose(extra, training_extra)

    perm = np.random.default_rng(42).permutation(g.n)  # old id -> new id
    labels = np.empty_like(g.labels)
    labels[perm] = g.labels
    renamed = Graph.from_edges(g.n, [(int(perm[a]), int(perm[b])) for a, b in g.edges()], labels)
    renamed_cand = [np.sort(perm[c]) for c in cand]
    renamed_space = SearchSpace(q, renamed, renamed_cand, order)
    renamed_model = small_model(renamed)
    renamed_model.load_state_dict(model.state_dict())
    renamed_hook = InductiveReorder(renamed_model, q, cand=renamed_cand, space=renamed_space)
    renamed_mapping = [int(perm[v]) if v >= 0 else -1 for v in mapping]
    renamed_cands = [int(perm[v]) for v in cands]
    renamed_extra = renamed_hook._extra(depth, u, renamed_mapping, renamed_cands)[0].cpu().numpy()
    assert np.allclose(extra, renamed_extra)
    renamed_training_extra = _candidate_extra(
        renamed, renamed_space, order, depth, u, renamed_mapping, renamed_cands)
    assert np.allclose(training_extra, renamed_training_extra)
    assert torch.allclose(hook.scores(depth, mapping, u, cands),
                          renamed_hook.scores(depth, renamed_mapping, u, renamed_cands), atol=1e-5)


def test_make_examples_skips_states_without_candidates(g, monkeypatch):
    monkeypatch.setattr("train.train_inductive.label_subtrees",
                        lambda *args: ({(): []}, 0, True))
    assert make_examples(g, np.random.default_rng(0), 4, 6, 2, 10_000) == []


def test_load_model_rejects_missing_weights(g, tmp_path):
    model = small_model(g)
    checkpoint = {"config": model.cfg.to_dict(), "model": model.state_dict()}
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    loaded = load_model(path, g)
    assert torch.equal(loaded.W, model.W)
    del checkpoint["model"]["W"]
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_model(path, g)
