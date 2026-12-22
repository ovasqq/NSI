"""Parity and soundness checks for the native proof-gate search."""

from pathlib import Path
import json
import random
import shutil
import subprocess

import pytest

from search.enumerate import SearchSpace
from search.graph import Graph
from search.nlf_index import NLFIndex
from search.selector_dfs import search


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('C++ compiler unavailable')
    program = tmp_path_factory.mktemp('native') / 'adaptive_dfs'
    source = Path(__file__).resolve().parents[1] / 'cpp' / 'adaptive_dfs.cpp'
    subprocess.run([compiler, '-std=c++17', '-O2', str(source), '-o', str(program)], check=True)
    return program


def write_edges(path, graph):
    with path.open('w') as stream:
        stream.write(f'{graph.n} {graph.m}\n')
        stream.write(' '.join(map(str, graph.labels)) + '\n')
        for u, v in graph.edges():
            stream.write(f'{u} {v}\n')


def run(binary, q, g, *options):
    output = subprocess.check_output(
        [str(binary), '--query', str(q), '--target', str(g), '--seconds', '5', *options],
        timeout=6,
    )
    return json.loads(output)


def test_steps_and_embedding_match_python(binary, tmp_path):
    rng = random.Random(404)
    counts = set()
    for i in range(36):
        n = rng.randrange(3, 18)
        k = rng.randrange(1, n+1)
        labels = [rng.randrange(2 if i%2 else 1) for _ in range(n)]
        target = Graph.from_edges(n, [(u, v) for u in range(n) for v in range(u+1, n)
                                      if rng.random() < .4], labels)
        query = target.induced_subgraph(rng.sample(range(n), k))
        if i % 3 == 0:
            edges = set(query.edges())
            edges.update((u, v) for u in range(k) for v in range(u+1, k) if rng.random() < .18)
            query = Graph.from_edges(k, edges, query.labels)
        q, g = tmp_path / 'query', tmp_path / 'target'
        write_edges(q, query)
        write_edges(g, target)
        space = SearchSpace(query, target, NLFIndex(target).filter(query), range(query.n))
        step_limit = 1 if i % 4 == 0 else 100_000
        expected = search(space, seconds=5, step_limit=step_limit)
        native = run(binary, q, g, '--format', 'edges', '--steps', str(step_limit))
        assert {key: native[key] for key in ('outcome', 'steps', 'embedding')} == {
            key: expected[key] for key in ('outcome', 'steps', 'embedding')
        }
        counts.add(expected['outcome'])
        hall = run(binary, q, g, '--format', 'edges', '--policy', 'heuristic', '--delay', '0')
        assert hall['outcome'] == search(space, seconds=5, step_limit=100_000)['outcome']
    assert counts == {'sat', 'unsat', 'step_limit'}


def test_learned_score_cannot_prune_without_a_proof(binary, tmp_path):
    q, g = tmp_path / 'query', tmp_path / 'target'
    q.write_text('3\n1 0\n0\n0\n')
    g.write_text('3\n2 0 1\n1 0\n0\n')
    model = tmp_path / 'model'
    model.write_text('nsi-hall-gate-v1\n100 0 0 0 0 0 0\n')
    options = ('--policy', 'learned', '--delay', '0', '--model', str(model))
    result = run(binary, q, g, *options)
    assert result['outcome'] == 'sat' and result['checks'] > 0 and result['cuts'] == 0
    q.write_text('3\n1 0\n1 1\n0\n')
    result = run(binary, q, g, *options)
    assert result['outcome'] == 'unsat' and result['cuts'] == 1 and result['steps'] == 0
    bounded = run(binary, q, g, *options, '--matching-budget', '0')
    assert bounded['outcome'] == 'unsat'
    assert bounded['matching_aborts'] > 0 and bounded['cuts'] == 0


def test_arc_worker_uses_only_unassigned_edges(tmp_path):
    pytest.importorskip('torch')
    from experiments.benchmark_pathlad_five import ArcWorker

    pair = dict(pattern='query', target='target')
    (tmp_path / 'query').write_text('2\n1 1\n1 0\n')
    (tmp_path / 'target').write_text('2\n1 1\n1 0\n')
    worker = ArcWorker(tmp_path, 'cpu', rounds=2)
    assert worker.check(pair, [[], [1]]) == 0
    assert worker.check(pair, [[0], [1]]) == 0
    assert worker.check(pair, [[0], [0]]) == 1


def test_dual_policy_uses_local_check_without_discarding_valid_embeddings(binary, tmp_path):
    q, g = tmp_path / 'query', tmp_path / 'target'
    q.write_text('2\n1 1\n1 0\n')
    g.write_text('3\n1 1\n2 0 2\n1 1\n')
    full, local = tmp_path / 'full', tmp_path / 'local'
    full.write_text('nsi-arc-gate-v1\n0 0 0 0 0 0 0\n')
    local.write_text('nsi-arc-gate-v1\n100 0 0 0 0 0 0\n')
    result = run(binary, q, g, '--check', 'arcs-cpu', '--delay', '0', '--policy', 'dual',
                 '--model', str(full), '--local-model', str(local))
    assert result['outcome'] == 'sat'
    assert result['local_calls'] == 1 and result['local_cuts'] == 0
