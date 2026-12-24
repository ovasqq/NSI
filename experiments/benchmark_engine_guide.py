"""Learn which exact native solver to launch on a Classic graph pair."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from math import ceil, log1p
from pathlib import Path
from random import Random
import re
import subprocess
from time import perf_counter

import numpy as np
import torch

from experiments.benchmark_branch_guide import SPLITS, classic_banks, get_classic_target, store_rows
from experiments.benchmark_pathlad_classic import verify
from experiments.benchmark_search_portfolio import SOLVED, freeze, train
from experiments.check_policy_report import paired_report


ENGINES = ('cpp', 'cpp-hall', 'pathlad')


def degree_rows(path, limit=None):
    with path.open('rb') as stream:
        size = int(next(stream))
        rows = stream if limit is None else islice(stream, limit)
        return size, np.array([int(line.split(maxsplit=1)[0]) for line in rows], dtype=np.float32)


def inputs(pattern, target):
    n, degree = degree_rows(pattern)
    m, sample = degree_rows(target, limit=48)
    mean = float(degree.mean())
    tokens = np.stack((np.log1p(degree), np.log1p(degree) - log1p(mean), degree / n,
                       degree <= 1, degree >= max(2., mean)), axis=-1).astype(np.float32)
    context = np.array((log1p(n), log1p(m), log1p(mean), log1p(float(sample.mean())),
                        log1p(float(degree.std())), log1p(float(sample.std())), float(degree.max()) / n,
                        float((degree <= 1).mean()), log1p(m / n)), dtype=np.float32)
    return tokens, context


def exact(args, engine, pattern, target, seconds):
    if seconds <= 0:
        return 'timeout', None
    if engine == 'pathlad':
        command = [str(args.pathlad), '-p', str(pattern), '-t', str(target), '-f', '-v', '-s', str(ceil(seconds))]
    else:
        command = [str(args.cpp), '--query', str(pattern), '--target', str(target), '--seconds', str(seconds)]
        if engine == 'cpp-hall':
            command.extend(['--policy', 'heuristic', '--check', 'hall', '--delay', '32'])
    try:
        proc = subprocess.run(command, text=True, capture_output=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        return 'timeout', None
    if engine != 'pathlad':
        proc.check_returncode()
        result = json.loads(proc.stdout)
        return result['outcome'], result['embedding']
    status = re.search(r'^(Run completed|CPU time exceeded): (\d+) solutions;', proc.stdout, re.M)
    if proc.returncode not in (0, 1) or status is None:
        raise RuntimeError(f'Unexpected PathLAD+ exit for {pattern.name}:{target.name}: {proc.stderr.strip()}')
    if not int(status[2]):
        return ('unsat' if status[1] == 'Run completed' else 'timeout'), None
    line = re.search(r'^Solution 1: (.*)$', proc.stdout, re.M)
    if line is None:
        raise RuntimeError('PathLAD+ reported a solution without its mapping')
    mapping = {int(u): int(v) for u, v in re.findall(r'(\d+)=(\d+)', line[1])}
    return 'sat', [mapping[u] for u in range(len(mapping))]


def restore_isolates(query, required_loops, target_size, target_loops, compact):
    """PathLAD+ prints its mapping for the compacted, nonisolated pattern."""
    active = np.flatnonzero(query.degree)
    if len(active) != len(compact):
        raise ValueError('Unexpected PathLAD+ mapping length')
    if target_size < query.n:
        return None
    restored = [-1] * query.n
    for u, v in zip(active, compact):
        restored[u] = v
    used = set(compact)
    for u in required_loops:
        if restored[u] < 0:
            image = next((v for v in sorted(target_loops) if v not in used), None)
            if image is None:
                return None
            restored[u] = image
            used.add(image)
    free = (v for v in range(target_size) if v not in used)
    for u, v in enumerate(restored):
        if v < 0:
            restored[u] = next(free)
    return restored


def timed_trial(case, args, policy):
    pattern_name, target_name = case.key.split(':', 1)
    pattern, target = args.classic_data / pattern_name, args.classic_data / target_name
    started = perf_counter()
    engine = policy(*inputs(pattern, target)) if callable(policy) else policy
    policy_seconds = perf_counter() - started if callable(policy) else 0.
    outcome, embedding = exact(args, engine, pattern, target, args.seconds - policy_seconds)
    if engine == 'pathlad' and outcome == 'sat' and len(embedding) != case.graph.n:
        with target.open('rb') as stream:
            target_size = int(next(stream))
        target_loops = get_classic_target(target)[1] if case.loops else ()
        embedding = restore_isolates(case.graph, case.loops, target_size, target_loops, embedding)
        if embedding is None:
            outcome, embedding = exact(args, 'cpp', pattern, target, args.seconds - (perf_counter() - started))
    elapsed = perf_counter() - started
    if outcome == 'sat':
        graph, loops, _ = get_classic_target(target)
        try:
            verify(case.graph, graph, case.loops, loops, embedding)
        except ValueError as error:
            raise ValueError(f'{engine} returned an invalid embedding for {case.key}') from error
    return dict(engine=engine, seconds=elapsed, decision_seconds=policy_seconds, outcome=outcome)


def examples(cases, args):
    rows = []
    for case in cases:
        order = list(ENGINES)
        Random(case.key).shuffle(order)
        measured = {k: timed_trial(case, args, k) for k in order}
        outcomes = [measured[k]['outcome'] for k in ENGINES]
        if {'sat', 'unsat'} <= set(outcomes):
            raise AssertionError(f'Exact verdicts disagree for {case.key}')
        costs = [min(measured[k]['seconds'], args.seconds) if measured[k]['outcome'] in SOLVED else args.seconds
                 for k in ENGINES]
        pattern, target = (args.classic_data / name for name in case.key.split(':', 1))
        tokens, context = inputs(pattern, target)
        rows.append(dict(query=case.key, group=case.group, tokens=tokens, context=context,
                         costs=np.asarray(costs, dtype=np.float32), outcomes=outcomes))
    return rows


def fit_cost_tree(context, costs, depth, leaf_size=8):
    """Fit a small interpretable rule by minimizing aggregate completion cost."""
    means = costs.mean(0)
    best_cost = float(costs.sum(0).min())
    best = None
    if depth and len(costs) >= 2 * leaf_size:
        for feature in range(context.shape[1]):
            for threshold in np.unique(np.quantile(context[:, feature], (.15, .3, .5, .7, .85))):
                left = context[:, feature] <= threshold
                if min(left.sum(), (~left).sum()) < leaf_size:
                    continue
                cost = float(costs[left].sum(0).min() + costs[~left].sum(0).min())
                if cost < best_cost:
                    best_cost, best = cost, (feature, float(threshold), left)
    if best is None:
        return {'mean_costs': means.tolist()}
    feature, threshold, left = best
    return dict(feature=feature, threshold=threshold,
                low=fit_cost_tree(context[left], costs[left], depth - 1, leaf_size),
                high=fit_cost_tree(context[~left], costs[~left], depth - 1, leaf_size))


def tree_action(tree, context):
    while 'feature' in tree:
        tree = tree['low'] if context[tree['feature']] <= tree['threshold'] else tree['high']
    return int(np.argmin(tree['mean_costs']))


def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    banks = {split: [] for split in SPLITS}
    for split, case in classic_banks(args):
        banks[split].append(case)
    settings = dict(**vars(args), counts={s: len(b) for s, b in banks.items()}, engines=ENGINES)
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=2, default=str) + '\n')
    labels = {}
    for split in SPLITS[:2]:
        labels[split] = examples(banks[split], args)
        store_rows(args.out / f'{split}-costs.jsonl.gz', labels[split])
        print(f'{split} measured {len(labels[split])} query portfolios', flush=True)

    model, trace = train(labels['train'], labels['validation'], args)
    predict = freeze(model)
    val_costs = np.stack([r['costs'] for r in labels['validation']])
    predicted = [predict(r['tokens'], r['context']) for r in labels['validation']]
    fallback = int(val_costs.sum(0).argmin())

    def choose(scores, margin):
        action = int(scores.argmin())
        return action if scores[fallback] - scores[action] > margin else fallback

    margin = min((0., .08, .2, float('inf')),
                 key=lambda m: sum(costs[choose(pred, m)] for costs, pred in zip(val_costs, predicted)))
    train_context = np.stack([r['context'] for r in labels['train']])
    train_costs = np.stack([r['costs'] for r in labels['train']])
    trees = [fit_cost_tree(train_context, train_costs, depth) for depth in (0, 1, 2)]
    tree = min(trees, key=lambda rule: sum(r['costs'][tree_action(rule, r['context'])] for r in labels['validation']))
    families = defaultdict(list)
    for row in labels['train']:
        families[row['group']].append(row['costs'])
    family_pick = {group: ENGINES[int(np.sum(costs, axis=0).argmin())] for group, costs in families.items()}

    def learned(tokens, context):
        return ENGINES[choose(predict(tokens, context), margin)]

    def raw(tokens, context):
        return ENGINES[int(predict(tokens, context).argmin())]

    def tree_policy(_tokens, context):
        return ENGINES[tree_action(tree, context)]

    torch.save(dict(model=model.state_dict(), fallback=ENGINES[fallback], margin=margin), args.out / 'model.pt')
    rng = Random(args.seed)
    modes = {**{name: name for name in ENGINES}, 'learned': learned, 'learned-raw': raw,
             'rule-tree': tree_policy, 'family-rule': None}
    trials = []
    for case in banks['test']:
        for repeat in range(args.repeats):
            order = list(modes)
            rng.shuffle(order)
            outcomes = set()
            for mode in order:
                policy = family_pick.get(case.group, ENGINES[fallback]) if mode == 'family-rule' else modes[mode]
                trial = timed_trial(case, args, policy)
                trials.append(dict(query=case.key, group=case.group, repeat=repeat, mode=mode,
                                   deadline=args.seconds, **trial))
                outcomes.add(trial['outcome'])
            if {'sat', 'unsat'} <= outcomes:
                raise AssertionError(f'Exact verdicts disagree for {case.key}')
    store_rows(args.out / 'test-records.jsonl.gz', trials)
    contrasts = [(mode, base) for mode in ('learned', 'learned-raw', 'rule-tree', 'family-rule') for base in ENGINES]
    contrasts.extend((mode, base) for mode in ('learned', 'learned-raw') for base in ('rule-tree', 'family-rule'))
    report = paired_report(trials, contrasts, bootstrap=6000)
    report['calibration'] = dict(fallback=ENGINES[fallback], margin=None if np.isinf(margin) else margin,
                                 trace=trace, tree=tree, family=family_pick)
    for mode, values in report['modes'].items():
        subset = [t for t in trials if t['mode'] == mode]
        values['engines'] = dict(Counter(t['engine'] for t in subset))
        values['decision_seconds'] = sum(t['decision_seconds'] for t in subset)
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('cpp', 'pathlad', 'classic_data', 'classic_instances', 'out'):
        parser.add_argument(f'--{path.replace("_", "-")}', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=.12)
    for name, value in dict(train=20, validation=8, test=12, repeats=2, epochs=36, seed=14891).items():
        parser.add_argument(f'--{name}', type=int, default=value)
    args = parser.parse_args()
    if min(args.seconds, args.train, args.validation, args.test, args.epochs, args.repeats) <= 0 or args.seed < 0:
        parser.error('Use positive counts and budgets and a nonnegative seed')
    args.cpp, args.pathlad = args.cpp.resolve(strict=True), args.pathlad.resolve(strict=True)
    run(args)


if __name__ == '__main__':
    main()
