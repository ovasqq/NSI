"""Evaluate low-overhead proof selection inside bitset DFS after failed siblings."""

import argparse
from collections import Counter
import json
from math import isfinite, log1p
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from data.loaders import load
from experiments.benchmark_branch_guide import store_rows
from experiments.benchmark_engine_guide import fit_cost_tree, tree_action
from experiments.benchmark_fragment_portfolio import SPLITS, banks, prepare
from experiments.benchmark_pathlad_classic import verify
from experiments.check_policy_report import paired_report, proof_step_report
from search.bit_domains import LabelBitsets, bit_positions, bit_search
from search.bit_proofs import CHECKS, BitChecks, BitProofCache
from search.nlf_index import NLFIndex


ACTIONS = ('skip', *CHECKS)
DEFAULT_MODES = ('off', *CHECKS, 'rule', 'tree', 'mlp')
EXTRA_MODES = ('hall-cache', 'cascade', 'cascade-cache')
WIDTH = 11


def context(space, checks, state):
    widths = [state.domains[u].bit_count() for u in bit_positions(state.active)]
    n = len(widths)
    small_groups = Counter(checks.labels[u] for u, width in zip(bit_positions(state.active), widths) if width < 8)
    return (n / space.q.n, log1p(state.domains[state.vertex].bit_count()), log1p(min(widths)),
            sum(w == 1 for w in widths) / n, sum(w <= 4 for w in widths) / n,
            log1p(max(small_groups.values(), default=0)), log1p(sum(widths) / n),
            log1p(state.work), log1p(state.tried), log1p(state.steps),
            (checks.query_rows[state.vertex] & state.active).bit_count() / n)


class Policy:
    def __init__(self, space, index, args, mode, selector=None):
        self.space, self.args = space, args
        self.checks = BitChecks(space, index)
        self.mode, self.selector = mode, selector
        self.cache = BitProofCache() if mode.endswith('-cache') else None
        self.calls = 0
        self.next_step = 0
        self.counts = Counter()
        self.snapshots = []

    def eligible(self, step, work, active, _width):
        return self.calls < self.args.probes and work >= self.args.delay and active >= 2 and step >= self.next_step

    def check(self, state):
        self.calls += 1
        self.next_step = state.steps + self.args.spacing
        if self.mode == 'audit':
            self.snapshots.append(state)
            return None
        started = perf_counter()
        scope = self.cache.conflict(state) if self.cache is not None else None
        if scope is not None:
            self.counts['cache_hits'] += 1
            self.counts['cuts'] += 1
            self.counts['proof_seconds'] += perf_counter() - started
            return scope
        if self.selector is not None:
            action = self.selector(context(self.space, self.checks, state))
        elif self.mode == 'rule':
            action = 'chain' if state.domains[state.vertex].bit_count() == 1 else 'hall'
        elif self.mode.startswith(('hall-', 'cascade')):
            action = 'hall'
        else:
            action = self.mode
        scope = self.checks(action, state) if action != 'skip' else None
        self.counts[f'action_{action}'] += 1
        if scope is None and self.mode.startswith('cascade') and state.domains[state.vertex].bit_count() <= 3:
            scope = self.checks('star', state)
            self.counts['action_star'] += 1
        if scope is not None and self.cache is not None:
            self.cache.add(state, scope)
        self.counts['proof_seconds'] += perf_counter() - started
        if scope is not None:
            self.counts['cuts'] += 1
        return scope


def audit(cases, nlf, args):
    rows = []
    limit = SimpleNamespace(seconds=args.seconds, budget=args.steps)
    replay = SimpleNamespace(seconds=args.replay_seconds, budget=args.replay_steps)
    for case in cases:
        space = prepare(case, nlf)
        index = LabelBitsets(space.g)
        marker = Policy(space, index, args, 'audit')
        bit_search(space, index, limit, backjump=True, degree_order=True, proof_policy=marker)
        for state in marker.snapshots:
            costs, scopes = [], []
            for action in CHECKS:
                tick = perf_counter()
                scope = marker.checks(action, state)
                costs.append((perf_counter() - tick) * 1e6)
                scopes.append(scope)
            saved = 0.
            tail_steps = 0
            if any(scope is not None for scope in scopes):
                tail = bit_search(space, index, replay, backjump=True, degree_order=True, suffix=state)
                if tail['outcome'] == 'sat':
                    raise AssertionError('Exact suffix verifier contradicts an embedding')
                saved = min(tail['seconds'], args.replay_seconds) * 1e6
                tail_steps = tail['steps']
            rows.append(dict(query=case.key, group=case.group, work=state.work, choices=state.tried,
                             features=context(space, marker.checks, state), proofs=[p is not None for p in scopes],
                             scopes=scopes, costs_us=costs, saved_us=saved, tail_steps=tail_steps,
                             gains=[0., *(saved * (p is not None) - c for p, c in zip(scopes, costs))]))
    return rows


def fit_mlp(train_x, train_y, val_x, val_y, seed):
    torch.manual_seed(seed)
    x = torch.tensor(train_x, dtype=torch.float32)
    y = torch.tensor(train_y[:, 1:] / 50, dtype=torch.float32).asinh()
    mean, sd = x.mean(0), x.std(0, unbiased=False).clamp_min(.05)
    x = (x - mean) / sd
    xv = (torch.tensor(val_x, dtype=torch.float32) - mean) / sd
    yv = torch.tensor(val_y[:, 1:] / 50, dtype=torch.float32).asinh()
    model = nn.Sequential(nn.Linear(WIDTH, 12), nn.ReLU(), nn.Linear(12, len(CHECKS)))
    opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    best, weights = float('inf'), None
    for _ in range(32):
        for ix in torch.randperm(len(x)).split(64):
            loss = nn.functional.smooth_l1_loss(model(x[ix]), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = float(nn.functional.smooth_l1_loss(model(xv), yv))
        if score < best:
            best = score
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    a, b = weights['0.weight'].numpy().T, weights['0.bias'].numpy()
    c, d = weights['2.weight'].numpy().T, weights['2.bias'].numpy()
    center, scale = mean.numpy(), sd.numpy()

    def score(inputs):
        features = (np.asarray(inputs, dtype=np.float32) - center) / scale
        return np.maximum(features @ a + b, 0) @ c + d

    return score, dict(center=mean, scale=sd, weights=weights)


def fit(train, validation, args):
    x = np.asarray([r['features'] for r in train])
    y = np.asarray([r['gains'] for r in train])
    xv = np.asarray([r['features'] for r in validation])
    yv = np.asarray([r['gains'] for r in validation])
    # Include the cost of dispatch when selecting validation hyperparameters.
    adjusted = y.copy()
    adjusted[:, 1:] -= 15
    trees = [fit_cost_tree(x, -adjusted, n, leaf_size=12) for n in (0, 1, 2, 3)]
    tree = max(trees, key=lambda t: sum(row[tree_action(t, f)] for row, f in zip(yv, xv)))
    score, weights = fit_mlp(x, y, xv, yv, args.seed)
    scored = [(score(f), row) for f, row in zip(xv, yv)]

    def action(values, margin):
        winner = int(values.argmax())
        return winner + 1 if values[winner] > margin else 0

    margins = (-.6, -.3, -.1, 0., .15, .35, .6, float('inf'))
    threshold = max(margins, key=lambda m: (sum(row[action(values, m)] - 15 * bool(action(values, m))
                                                for values, row in scored), m))
    selectors = {'tree': lambda f: ACTIONS[tree_action(tree, f)],
                 'mlp': lambda f: ACTIONS[action(score(f), threshold)]}
    return selectors, dict(tree=tree, threshold=threshold if isfinite(threshold) else None), weights


def offline(rows, selectors):
    return dict(states=len(rows), proof_states=sum(any(r['proofs']) for r in rows),
                oracle_ms=sum(max(r['gains']) for r in rows) / 1000,
                checks={k: dict(proofs=sum(r['proofs'][i] for r in rows),
                                median_us=float(np.median([r['costs_us'][i] for r in rows])))
                        for i, k in enumerate(CHECKS)},
                selectors={k: sum(r['gains'][ACTIONS.index(selector(r['features']))] for r in rows) / 1000
                           for k, selector in selectors.items()})


def trials(cases, nlf, args, selectors):
    rng = Random(args.seed)
    limit = SimpleNamespace(seconds=args.seconds, budget=args.steps)
    shared_indices = {mode: LabelBitsets(nlf.graph) for mode in args.modes}
    for case in cases:
        space = prepare(case, nlf)
        for repeat in range(args.repeats):
            order = list(args.modes)
            rng.shuffle(order)
            outcomes = set()
            for mode in order:
                index = shared_indices[mode]
                tick = perf_counter()
                policy = None if mode == 'off' else Policy(space, index, args, mode, selectors.get(mode))
                result = bit_search(space, index, limit, backjump=True, degree_order=True, proof_policy=policy)
                elapsed = perf_counter() - tick
                embedding = result.pop('embedding')
                outcome = result['outcome']
                outcomes.add(outcome)
                if outcome == 'sat':
                    verify(space.q, space.g, (), (), embedding)
                    if any(v not in space.cand_set[u] for u, v in enumerate(embedding)):
                        raise AssertionError('Invalid embedding labels or domains')
                if outcome == 'unsat' and case.group.endswith('/walk'):
                    raise AssertionError('A sampled query has an embedding')
                if elapsed > args.seconds and outcome in ('sat', 'unsat'):
                    result.update(outcome='timeout', fms=None)
                yield (dict(query=case.key, group=case.group, repeat=repeat, mode=mode, deadline=args.seconds,
                            considered=policy.calls if policy else 0) | result | {'seconds': elapsed} |
                       (dict(policy.counts) if policy else {}))
            if {'sat', 'unsat'} <= outcomes:
                raise AssertionError('Exact search outcomes disagree')


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    graph = load('wikics')
    index = NLFIndex(graph)
    data = {s: [] for s in SPLITS}
    for split, case in banks(graph, args):
        data[split].append(case)
    settings = dict(**vars(args), graph='wikics', counts={s: len(rows) for s, rows in data.items()})
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=2, default=str) + '\n')
    labeled = {}
    for split, cases in data.items():
        labeled[split] = audit(cases, index, args)
        store_rows(args.out / f'{split}-audit.jsonl.gz', labeled[split])
        print(split, len(labeled[split]), 'states', sum(any(r['proofs']) for r in labeled[split]), 'verified proofs', flush=True)
    if not all(labeled.values()):
        raise ValueError('Need traces at the chosen delay in all three splits')
    selectors, configuration, weights = fit(labeled['train'], labeled['validation'], args)
    torch.save(weights, args.out / 'mlp.pt')
    (args.out / 'selection.json').write_text(json.dumps(configuration, indent=2) + '\n')
    benchmark = list(trials(data['test'], index, args, selectors))
    store_rows(args.out / 'records.jsonl.gz', benchmark)
    step_metrics = proof_step_report(benchmark, args.steps)
    (args.out / 'fms.json').write_text(json.dumps(step_metrics, indent=2) + '\n')
    contrasts = [(mode, 'off') for mode in args.modes if mode != 'off']
    contrasts.extend((m, 'hall') for m in ('hall-cache', 'cascade', 'cascade-cache', 'tree', 'mlp')
                     if m in args.modes and 'hall' in args.modes)
    summary = paired_report(benchmark, contrasts)
    summary['offline'] = {s: offline(labeled[s], selectors) for s in SPLITS}
    for mode, values in summary['modes'].items():
        rows = [r for r in benchmark if r['mode'] == mode]
        keys = ('considered', 'proof_seconds', 'cuts', 'cache_hits', *('action_' + a for a in ACTIONS))
        values.update({k: sum(r.get(k, 0) for r in rows) for k in keys})
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', choices=(*DEFAULT_MODES, *EXTRA_MODES), default=DEFAULT_MODES)
    parser.add_argument('--sizes', nargs='+', type=int, default=(24, 32, 40))
    parser.add_argument('--test-sizes', nargs='+', type=int, default=(28, 36, 44))
    for name, default in dict(train=28, validation=10, test=12, seed=46013, delay=24, spacing=12,
                              probes=32, steps=25000, replay_steps=1500, repeats=2, edit_edges=2).items():
        parser.add_argument(f'--{name.replace("_", "-")}', type=int, default=default)
    parser.add_argument('--seconds', type=float, default=.13)
    parser.add_argument('--replay-seconds', type=float, default=.010)
    args = parser.parse_args()
    if (min(args.train, args.validation, args.test, args.delay, args.spacing, args.probes, args.steps,
            args.replay_steps, args.repeats, args.edit_edges) <= 0 or args.seed < 0
            or min(args.seconds, args.replay_seconds) <= 0 or min((*args.sizes, *args.test_sizes)) < 2):
        parser.error('Use positive counts, sizes and budgets and a nonnegative seed')
    if 'off' not in args.modes or len(set(args.modes)) != len(args.modes):
        parser.error('Select distinct modes and include off')
    run(args)


if __name__ == '__main__':
    main()
