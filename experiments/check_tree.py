"""Learn a small cost-sensitive check selector from a shared-state audit."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from data.loaders import load
from experiments.check_audit import apply_check
from experiments.check_ranges import local_gain, query_key
from queries.storage import load_query_set
from search.dynamic_dfs import dynamic_search
from search.enumerate import SearchSpace
from search.joint_checks import CHECK_ACTIONS
from search.nlf_index import NLFIndex
from search.order import gql_order
from search.pruning import ResidualPruner


FEATURES = ('depth', 'domains_min', 'domains_median', 'domains_max', 'domains_sum')


def train_tree(states, actions, horizon, depth, margin):
    features = np.array([[row[key] for key in FEATURES] for row in states])
    gains = np.zeros((len(states), len(actions)))
    query_counts = Counter(map(query_key, states))
    weights = np.array([1 / query_counts[query_key(row)] for row in states])
    for i, state in enumerate(states):
        checks = {check['action']: check for check in state['checks']}
        for j, action in enumerate(actions[1:], 1):
            gains[i, j] = weights[i] * (local_gain(checks[action], horizon) - margin)

    def grow(indices, remaining):
        sums = gains[indices].sum(axis=0)
        best = dict(action=actions[int(sums.argmax())])
        improvement = 0.
        if remaining:
            for column in range(features.shape[1]):
                values = features[indices, column]
                for threshold in np.unique(np.quantile(values, (.1, .25, .5, .75, .9))):
                    mask = values <= threshold
                    left, right = indices[mask], indices[~mask]
                    if min(len(left), len(right)) < 16:
                        continue
                    left_sums = gains[left].sum(axis=0)
                    gain = left_sums.max() + (sums - left_sums).max() - sums.max()
                    if gain > improvement:
                        improvement = gain
                        best = dict(feature=column, threshold=float(threshold),
                                    left=left, right=right)
        if improvement:
            for side in ('left', 'right'):
                best[side] = grow(best[side], remaining - 1)
        return best

    return grow(np.arange(len(states)), depth)


def choose(tree, features):
    while 'action' not in tree:
        tree = tree['left' if features[tree['feature']] <= tree['threshold'] else 'right']
    return tree['action']


def run(space, setup, config, selector):
    pruner = ResidualPruner(space, 'forward')
    counts = Counter()

    def policy(_space, domains, _anchor, _stats):
        tick = perf_counter()
        if isinstance(selector, str):
            action = selector
        else:
            widths = sorted(map(len, domains.values()))
            action = choose(selector, (space.q.n - len(widths), widths[0],
                                       median(widths), widths[-1], sum(widths)))
        counts['selector_seconds'] += perf_counter() - tick
        counts[f'select_{action}'] += 1
        if action == 'skip':
            return False
        reduced, proof, elapsed, _unknown = apply_check(
            pruner, domains, action, config['fragment_budget'],
        )
        counts['check_seconds'] += elapsed
        if proof:
            counts[f'proof_{proof}'] += 1
        elif reduced is not domains:
            domains.update(reduced)
        return proof is not None

    policy.min_size = 2
    bounds = SimpleNamespace(budget=config['steps'], seconds=max(0., config['seconds'] - setup))
    result = dynamic_search(space, bounds, False, policy=None if selector == 'skip' else policy)
    result['seconds'] += setup
    return dict(result, **counts)


def benchmark(graph, index, query_dir, config, indices, policies, stream, stage, repeats):
    rng = Random(config['seed'])
    records = []
    for density in ('dense', 'sparse'):
        for size in config['sizes']:
            queries, meta = load_query_set(query_dir / f'size{size}_{density}.json')
            if meta.get('graph') != config['graph'] or max(indices) >= len(queries):
                raise ValueError(f'invalid query bank for {size} {density}')
            for identifier in indices:
                query = queries[identifier].graph
                tick = perf_counter()
                candidates = index.filter(query)
                space = SearchSpace(query, graph, candidates, gql_order(query, candidates))
                setup = perf_counter() - tick
                for repeat in range(repeats):
                    for name in rng.sample(list(policies), len(policies)):
                        result = run(space, setup, config, policies[name])
                        row = dict(stage=stage, size=size, density=density, query=identifier,
                                   repeat=repeat, policy=name, **result)
                        records.append(row)
                        print(json.dumps(row), file=stream)
            print(stage, size, density, len(indices), flush=True)
    return records


def summarize(rows):
    summary = {}
    for policy in sorted({row['policy'] for row in rows}):
        runs = [row for row in rows if row['policy'] == policy]
        summary[policy] = dict(
            solved=sum(row['solved'] for row in runs), runs=len(runs),
            seconds=sum(row['seconds'] for row in runs),
            selector_seconds=sum(row.get('selector_seconds', 0.) for row in runs),
            check_seconds=sum(row.get('check_seconds', 0.) for row in runs),
            outcomes=dict(Counter(row['outcome'] for row in runs)),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation-count', type=int, default=6, help='Queries per group')
    parser.add_argument('--test-offset', type=int, default=80)
    parser.add_argument('--test-count', type=int, default=30, help='Queries per group')
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    config = json.loads((args.audit / 'protocol.json').read_text())
    if (not 0 < args.validation_count < config['queries'] or args.test_count < 1
            or args.repeats < 1 or args.test_offset < config['offset'] + config['queries']):
        parser.error('training, validation and test queries must be disjoint')
    if not config['actions'] or not set(config['actions']).issubset(CHECK_ACTIONS[1:]):
        parser.error('audit must contain symbolic checks supported by run_check')
    states = [json.loads(line) for line in (args.audit / 'states.jsonl').read_text().splitlines()]
    end = config['offset'] + config['queries']
    validation = range(end - args.validation_count, end)
    train = [row for row in states if row['query'] < validation.start]
    if not train:
        parser.error('audit has no sampled training states')
    test = range(args.test_offset, args.test_offset + args.test_count)
    actions = ('skip', *config['actions'])
    trees = {f'tree_{margin}us': train_tree(train, actions, config['replay_seconds'], 2, margin / 1e6)
             for margin in (0, 50, 200)}
    args.out.mkdir(parents=True, exist_ok=False)
    graph = load(config['graph'])
    index = NLFIndex(graph)
    torch.set_num_threads(1)
    query_dir = Path(config['query_dir'])
    with (args.out / 'records.jsonl').open('w', buffering=1) as stream:
        val_rows = benchmark(graph, index, query_dir, config, validation,
                             {**dict(zip(actions, actions)), **trees}, stream, 'validation', 1)
        scores = summarize(val_rows)

        def score(name):
            row = scores[name]
            return -row['solved'], row['seconds']

        fixed = min(actions[1:], key=score)
        learned = min(trees, key=score)
        print('validation', json.dumps(scores), flush=True)
        print('selected', fixed, learned, trees[learned], flush=True)
        modes = {'skip': 'skip', fixed: fixed, learned: trees[learned]}
        test_rows = benchmark(graph, index, query_dir, config, test,
                              modes, stream, 'test', args.repeats)
    summary = dict(
        audit=str(args.audit), graph=config['graph'], validation=list(validation), test=list(test),
        train_states=len(train), train_queries=len({query_key(row) for row in train}),
        features=FEATURES, trees=trees, baseline=fixed, selected=learned,
        validation_summary=scores, test_summary=summarize(test_rows),
    )
    (args.out / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('test', json.dumps(summary['test_summary']), flush=True)


if __name__ == '__main__':
    main()
