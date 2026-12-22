from types import SimpleNamespace

import torch

from experiments.benchmark_graph_check_selector import local_check, local_plan, pack
from models.graph_check_selector import GraphCheckSelector, predicted_gain, selector_loss
from search.graph import Graph


def test_local_check_rejects_only_lack_of_edge_support():
    query = Graph.from_edges(2, [(0, 1)], [0, 0])
    target = Graph.from_edges(3, [(0, 1)], [0, 0, 0])
    space = SimpleNamespace(q=query, g=target)
    for domains, verdict in [
        ({0: frozenset({0}), 1: frozenset({1})}, "open"),
        ({0: frozenset({0}), 1: frozenset({2})}, "unsat"),
    ]:
        probe = SimpleNamespace(domains=domains)
        assert local_check(space, probe, local_plan(space, probe)) == verdict
        assert probe.domains == domains


def test_graph_policy_has_finite_gradients_and_is_permutation_invariant():
    torch.manual_seed(14)
    model = GraphCheckSelector(graph=True, context=True)
    nodes = torch.rand(1, 4, 5)
    edges = torch.tensor([[[0., 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]])
    active = torch.tensor([[True, True, True, False]])
    summary = torch.rand(1, 11)
    context = torch.rand(1, 3)
    prediction = model(nodes, edges, active, summary, context)
    index = [1, 3, 0, 2]
    torch.testing.assert_close(prediction, model(nodes[:, index], edges[:, index][:, :, index],
                                                active[:, index], summary, context))
    target = torch.tensor([[[1., .5, 10., 1.], [0., 2., 0., 0.]]])
    selector_loss(prediction, target).backward()
    assert torch.isfinite(model.message.weight.grad).all()
    assert predicted_gain(prediction).shape == (1, 2)


def test_pack_masks_assigned_vertices_in_messages():
    row = dict(query="q", nodes=[[1.] * 5, [0.] * 5], active=[True, False],
               summary=[0.] * 11, context=[0.] * 3)
    _, edges, active, _, _ = pack([row], {"q": torch.ones(2, 2).numpy()}, 3, "cpu")
    assert active.tolist() == [[True, False, False]]
    assert edges.sum() == 1


def test_fitted_variants_can_be_reloaded(tmp_path):
    from experiments.benchmark_graph_check_selector import fit_models

    query = Graph.from_edges(3, [(0, 1), (1, 2)], [0, 0, 0])
    case = SimpleNamespace(key="train", query=query)
    args = SimpleNamespace(seed=9, epochs=1, device="cpu", out=tmp_path)
    bench = SimpleNamespace(args=args, predictors={})
    labels = [
        dict(query="train", rank=rank, age=256, nodes=[[1.] * 5] * 3,
             active=[True] * 3, summary=[float(i)] * 11, context=[1., .2, .3],
             outcomes=[[i == 0, .1, 2. if i == 0 else 0., False],
                       [i == 1, .4, 3. if i == 1 else 0., False]])
        for rank in ("dfs", "neugn") for i in range(2)
    ]
    gates, _ = fit_models(bench, labels, [(case, None)])
    assert all(gate is not None for gate in gates.values())
    assert set(bench.predictors) == {("dfs", "flat"), ("dfs", "graph"),
                                    ("neugn", "flat"), ("neugn", "graph"), ("neugn", "context")}
    resumed = SimpleNamespace(args=args, predictors={})
    assert fit_models(resumed, labels, [(case, None)])[0] == gates
    for key, model in bench.predictors.items():
        for name, values in model.state_dict().items():
            torch.testing.assert_close(resumed.predictors[key].state_dict()[name], values)
