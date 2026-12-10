"""Stage-3 checks: token format, training examples, model, search hook."""

import random

import networkx as nx
import numpy as np
import pytest
import torch

from models.encoding import cls_id, collate, encode_query, encode_state, pad_id
from models.hook import NeuGNReorder
from models.neugn import NeuGN, NeuGNConfig
from models.neugn_gate import CandidateGate
from queries.euler import euler_sequence
from queries.random_walk import sample_query
from search.enumerate import BranchState, enumerate_matches
from search.filter import nlf_filter
from search.graph import Graph
from search.order import gql_order
from train.dataset import TrainingStream, collate_examples, make_example


@pytest.fixture(scope="module")
def g() -> Graph:
    nxg = nx.connected_watts_strogatz_graph(200, 6, 0.3, seed=1)
    rng = random.Random(1)
    for v in nxg.nodes:
        nxg.nodes[v]["label"] = rng.randrange(3)
    return Graph.from_networkx(nxg)


def small_model(g: Graph, **kw) -> NeuGN:
    torch.manual_seed(0)
    cfg = NeuGNConfig(num_g=g.n, num_labels=3, d=32, layers=1, heads=4, ffn=64, **kw)
    return NeuGN(cfg).eval()


def test_encode_state_tokens(g):
    rng = np.random.default_rng(0)
    q = sample_query(g, 8, rng)
    seq = euler_sequence(q.graph, rng)
    mapping = list(q.origin)
    mapping[3] = mapping[5] = -1
    s = encode_state(encode_query(q.graph, seq), mapping, target=3, shift=60, num_g=g.n)
    for j, w in enumerate(seq):
        if w == 3:
            assert s["content"][j] == cls_id(g.n)
        elif w == 5:
            assert s["content"][j] == pad_id(g.n)
        else:
            assert s["content"][j] == q.origin[w]
        assert s["qvert"][j] == (w + 60) % 64
        assert s["tok_label"][j] == q.graph.labels[w]
    # Normalised GCN adjacency is symmetric with self-loops.
    a = s["q_adj"]
    assert np.allclose(a, a.T) and (np.diag(a) > 0).all()


def test_training_examples_are_consistent(g):
    rng = np.random.default_rng(0)
    for _ in range(200):
        start = int(rng.integers(g.n))
        state, target_id = make_example(g, start, g.n, rng)
        content = state["content"]
        assert (content == cls_id(g.n)).any()
        # The target is never revealed, and mapped tokens are real G ids
        # with the right label.
        assert target_id not in content.tolist()
        real = content < g.n
        assert (g.labels[content[real]] == state["tok_label"][real]).all()
        # CLS positions carry the target's label.
        assert (state["tok_label"][content == cls_id(g.n)] == g.labels[target_id]).all()


def test_paper_input_embeddings(g):
    # Figure 2 walk a,c,b,d,c,d,e. First-visit IDs follow Appendix B.3.
    q = Graph.from_edges(5, [(0, 2), (2, 1), (1, 3), (2, 3), (3, 4)], [0, 1, 2, 1, 2])
    seq = [0, 2, 1, 3, 2, 3, 4]
    qenc = encode_query(q, seq, paper_input=True)
    state = encode_state(qenc, [6, 5, 4, 3, -1], target=3, shift=62, num_g=g.n)
    cls, pad = cls_id(g.n), pad_id(g.n)
    assert state["content"].tolist() == [6, 4, 5, cls, 4, cls, pad]
    assert state["qvert"].tolist() == [62, 63, 0, 1, 63, 1, 2]
    assert state["anchor_qvert"] == 1

    singleton = Graph.from_edges(1, [], [0])
    short = encode_state(encode_query(singleton, [0], paper_input=True), [-1], 0, 0, g.n)
    batch = collate([state, short])
    model = NeuGN(NeuGNConfig(g.n, 3, d=64, layers=1, ffn=64, input_variant="paper")).eval()
    weights = model.qvert_emb.weight
    torch.testing.assert_close(weights @ weights.T, torch.eye(64), atol=1e-6, rtol=1e-6)
    assert model.label_emb is None and all(layer.bias is None for layer in model.qs.layers)
    assert (model.qs.vertices(batch["q_labels"], batch["q_adj"]) >= 0).all()

    received = {}

    def capture_input(module, args, kwargs):
        received["input"] = args[0]
        received["padding"] = kwargs["src_key_padding_mask"]

    h_q = model.query_vector(batch)
    with model.encoder.register_forward_pre_hook(capture_input, with_kwargs=True):
        model(batch, h_q)
    absolute = model.pos_emb.weight[:9]
    x = received["input"][0] - absolute
    torch.testing.assert_close(x[0], h_q[0])
    torch.testing.assert_close(x[1], model.content_emb.weight[cls] + weights[1])
    torch.testing.assert_close(x[2:], model.content_emb(batch["content"][0]) + weights[batch["qvert"][0]])
    torch.testing.assert_close(x[1], x[5])
    torch.testing.assert_close(x[1], x[7])
    assert received["padding"].tolist() == [[False] * 9, [False] * 3 + [True] * 6]


def test_stream_skips_small_components():
    nxg = nx.disjoint_union(nx.path_graph(10), nx.path_graph(3))
    for v in nxg.nodes:
        nxg.nodes[v]["label"] = 0
    small = Graph.from_networkx(nxg)
    stream = TrainingStream(small, seed=0)
    assert set(stream.starts.tolist()) == set(range(10))
    batch = collate_examples([next(iter(stream)) for _ in range(4)])
    assert batch["content"].shape[0] == 4


@pytest.mark.parametrize("kw", [{}, {"use_gcn": False}, {"token_labels": False}, {"input_variant": "paper"}])
def test_model_forward_and_learning(g, kw):
    model = small_model(g, **kw).train()
    rng = np.random.default_rng(0)
    items = [make_example(g, int(rng.integers(g.n)), g.n, rng,
                          paper_input=model.cfg.paper_input) for _ in range(16)]
    batch = collate_examples(items)
    logits = model(batch)
    assert logits.shape == (16, g.n)
    # Padding must not change the result: a sample alone vs inside a batch.
    model.eval()
    alone = model(collate_examples(items[:1]))
    together = model(batch)[:1]
    assert torch.allclose(alone, together, atol=1e-5)
    # A few steps on one batch reduce the loss (gradients flow everywhere).
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        loss = torch.nn.functional.cross_entropy(model(batch), batch["target"])
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


@pytest.mark.parametrize("input_variant", ["legacy", "paper"])
def test_hook_preserves_completeness(g, input_variant):
    model = small_model(g, input_variant=input_variant)
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = sample_query(g, int(rng.integers(4, 9)), rng).graph
        cand = nlf_filter(q, g)
        order = gql_order(q, cand)
        base = enumerate_matches(q, g, cand, order, store_embeddings=True)
        hook = NeuGNReorder(model, q, max_depth=10)
        res = enumerate_matches(q, g, cand, order, hook, store_embeddings=True)
        assert set(res.embeddings) == set(base.embeddings)
        assert res.steps == base.steps


def test_candidate_gate_follows_ranked_candidates(g):
    class CheckByEmbedding(torch.nn.Module):
        def forward(self, state, candidates):
            return candidates[..., 0]

    model = small_model(g)
    q = sample_query(g, 6, np.random.default_rng(1)).graph
    candidates = [0, 1, 2, 3]
    with torch.no_grad():
        model.content_emb.weight[candidates, 0] = torch.tensor([-1., 1., -1., 1.])
        model.out.weight.zero_()
        model.out.bias[candidates] = torch.tensor([2., 4., 3., 1.])
    hook = NeuGNReorder(model, q, max_depth=2, check_head=CheckByEmbedding())
    assert hook(0, 0, [-1] * q.n, candidates) == [1, 2, 0, 3]
    policy = CandidateGate.for_query(hook, g, q)
    decisions = [policy(BranchState(0, 0, v, i, 4, i + 1, None, 0, 0))
                 for i, v in enumerate([1, 2, 0, 3])]
    assert decisions == [True, False, False, True]
    assert policy(BranchState(2, 0, 0, 0, 4, 5, None, 0, 0))
    assert policy(BranchState(0, 0, 0, 0, 1, 6, None, 0, 0))
    assert (hook.gate_decisions, hook.gate_skips) == (4, 2)


def test_hook_ranks_by_model_scores(g):
    model = small_model(g)
    rng = np.random.default_rng(4)
    q = sample_query(g, 6, rng).graph
    hook = NeuGNReorder(model, q)
    cands = list(range(0, 40, 3))
    out = hook(0, 0, [-1] * q.n, cands)
    s = hook.scores([-1] * q.n, 0, cands)
    assert sorted(out) == cands
    assert [s[cands.index(v)] for v in out] == sorted(s.tolist(), reverse=True)
    traced = NeuGNReorder(model, q, capture_state=True)
    assert traced(0, 0, [-1] * q.n, cands) == out
    anchor, ranked_scores = traced.ranking_context[0]
    assert anchor.shape == (model.cfg.d,)
    torch.testing.assert_close(ranked_scores, s.sort(descending=True).values)
    # Beyond max_depth the baseline order is kept.
    assert hook(10, 0, [-1] * q.n, cands) == cands
