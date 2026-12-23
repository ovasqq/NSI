from math import inf
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.benchmark_completion import image_cache, teach, trace_loss
from models.completion import CompletionModel, QueryGraph, TargetGraph
from search.completion import propose, verify_completion
from search.enumerate import SearchSpace
from search.graph import Graph
from search.selector_dfs import search


def path_case():
    query = Graph.from_edges(3, [(0, 1), (1, 2)], [0, 0, 0])
    target = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3)], [0] * 5)
    return SearchSpace(query, target, [np.arange(target.n)] * query.n, [0, 1, 2])


def test_completion_miss_preserves_exact_search_and_invalid_output_is_rejected():
    space = path_case()
    options = dict(seconds=1, step_limit=100)
    baseline = search(space, **options)
    missed = search(space, **options, delay=0, depths=(0, 0), completion=lambda probe, deadline: None)
    assert missed['trigger_calls'] == 1
    assert (missed['embedding'], missed['steps']) == (baseline['embedding'], baseline['steps'])
    with pytest.raises(AssertionError, match='invalid embedding'):
        search(space, **options, delay=0, depths=(0, 0), completion=lambda probe, deadline: (0, 1, 3))


def test_teacher_pointer_and_exact_verification():
    space = path_case()
    probes = []
    search(space, seconds=1, step_limit=100, delay=0, depths=(0, 0), policy=probes.append)
    probe, = probes
    args = SimpleNamespace(teacher_seconds=1, steps=100, teacher_solutions=2, shortlist=5)
    trace, stats = teach(space, probe, args)
    assert stats['witnesses'] == stats['covered_witnesses'] == 2
    target = TargetGraph(space.g, 'cpu', fanout=3)
    model = CompletionModel(labels=1, width=16)
    loss = trace_loss(model, target, QueryGraph(space, 'cpu'), trace)
    loss.backward()
    assert torch.isfinite(loss) and model.target_layers[0].weight.grad.abs().sum() > 0
    images = image_cache(model.eval(), target)
    assert torch.allclose(images[[4, 0]], model.encode_images(target, torch.tensor([4, 0])), atol=1e-6)
    cached_loss = trace_loss(model, target, QueryGraph(space, 'cpu'), trace, image_embeddings=images)
    torch.testing.assert_close(cached_loss, loss)
    for learned in (None, model):
        witness = propose(space, probe.mapping, probe.domains, inf, 5, 5, learned, images)
        assert verify_completion(space, probe.mapping, probe.domains, witness)
