"""Select a symbolic branching strategy after a short, exact DFS scout."""

import argparse
import json
from collections import Counter
from math import log1p
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from data.loaders import load
from experiments.benchmark_branch_guide import (SPLITS, classic_banks, get_classic_target, labeled_banks,
                                                make_space, store_rows)
from experiments.benchmark_pathlad_classic import verify
from experiments.check_policy_report import paired_report
from search.bit_domains import LabelBitsets, bit_search, restart_search
from search.nlf_index import NLFIndex


ACTIONS = {'degree': {'degree_order': True}, 'support': {}, 'lazy': {'lazy_order': True}}
SOLVED = {'sat', 'unsat'}


class Scout:
    def __init__(self, size):
        self.next_check = 0
        self.gap = max(8, size // 4)
        self.latest = None
        self.deepest = 0

    def eligible(self, steps, _remaining, _width):
        return steps >= self.next_check

    def choose(self, decision):
        self.latest = decision
        self.deepest = max(self.deepest, len(decision.prefix) - decision.active.bit_count())
        self.next_check = decision.steps + self.gap
        return None


def features(space, scout, first):
    query, graph = space.q, space.g
    widths = [len(c) for c in space.cand_set]
    latest = scout.latest
    if latest is None:
        recent = widths
        active = [1] * query.n
    else:
        active = [(latest.active >> u) & 1 for u in range(query.n)]
        recent = [mask.bit_count() if live else 0 for mask, live in zip(latest.domains, active)]
    tokens = [(log1p(initial), log1p(current), log1p(degree), log1p(len(graph.by_label[int(label)])), live)
              for initial, current, degree, label, live in zip(widths, recent, query.degree, query.labels, active)]
    context = (log1p(query.n), log1p(graph.n), log1p(query.m / query.n), log1p(graph.m / graph.n),
               log1p(query.num_labels), scout.deepest / query.n, log1p(first['jumps']),
               log1p(first['skipped_siblings']), log1p(1000 * first['seconds']))
    return np.asarray(tokens, dtype=np.float32), np.asarray(context, dtype=np.float32)


def scout_query(space, index, args):
    scout = Scout(space.q.n)
    limits = SimpleNamespace(seconds=min(args.seconds, args.scout_seconds),
                             budget=min(args.steps, max(args.scout_steps, 2 * space.q.n)))
    first = bit_search(space, index, limits, backjump=True, degree_order=True, guide=scout)
    return first, scout


def finish(space, index, args, started, first, action):
    remaining = SimpleNamespace(seconds=args.seconds - (perf_counter() - started),
                                budget=args.steps - first['steps'])
    if remaining.seconds <= 0 or remaining.budget <= 0:
        return first
    result = bit_search(space, index, remaining, backjump=True, **ACTIONS[action])
    result['steps'] += first['steps']
    if result['outcome'] == 'sat':
        result['fms'] = result['steps']
    return result


def portfolio_trial(space, index, args, choose):
    started = perf_counter()
    if choose in ('direct-degree', 'direct-support', 'direct-restart'):
        limits = SimpleNamespace(seconds=args.seconds, budget=args.steps)
        if choose == 'direct-restart':
            result = restart_search(space, index, limits)
        else:
            result = bit_search(space, index, limits, backjump=True, degree_order=choose == 'direct-degree')
        return result, None, None
    first, scout = scout_query(space, index, args)
    if first['outcome'] in SOLVED:
        return first, None, None
    inputs = features(space, scout, first) if callable(choose) else None
    action = choose(*inputs) if callable(choose) else choose
    return finish(space, index, args, started, first, action), action, inputs


def replay_actions(cases, get_target, args):
    examples = []
    for case in cases:
        space = make_space(case, get_target(case))
        costs, tokens, context = [], None, None
        actions = list(ACTIONS)
        Random(case.key).shuffle(actions)
        times = {}
        for action in actions:
            index = LabelBitsets(space.g)
            started = perf_counter()
            result, selected, inputs = portfolio_trial(space, index, args, lambda *_: action)
            elapsed = perf_counter() - started
            if selected is None:
                break
            if tokens is None:
                tokens, context = inputs
            times[action] = min(elapsed, args.seconds) if result['outcome'] in SOLVED else args.seconds
        if len(times) == len(ACTIONS):
            costs = np.array([times[action] for action in ACTIONS], dtype=np.float32)
            examples.append(dict(query=case.key, tokens=tokens, context=context, costs=costs))
    return examples


class CostModel(nn.Module):
    def __init__(self, actions=len(ACTIONS)):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(5, 12), nn.ReLU(), nn.Linear(12, 12), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(33, 24), nn.ReLU(), nn.Linear(24, actions))

    def forward(self, tokens, context, mask):
        encoded = self.encoder(tokens)
        weight = mask.unsqueeze(-1)
        average = (encoded * weight).sum(1) / weight.sum(1)
        largest = encoded.masked_fill(~weight, -1e3).amax(1)
        return self.head(torch.cat((context, average, largest), dim=1))


def as_batch(examples, seconds):
    size = max(len(row['tokens']) for row in examples)
    tokens = np.zeros((len(examples), size, 5), dtype=np.float32)
    mask = np.zeros((len(examples), size), dtype=bool)
    for i, row in enumerate(examples):
        tokens[i, :len(row['tokens'])] = row['tokens']
        mask[i, :len(row['tokens'])] = True
    context = np.stack([r['context'] for r in examples])
    costs = np.stack([r['costs'] for r in examples]) / seconds
    return tuple(torch.from_numpy(a) for a in (tokens, context, mask, costs))


def train(train_rows, validation, args):
    torch.manual_seed(args.seed)
    model = CostModel(len(train_rows[0]['costs']))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    tokens, context, mask, costs = as_batch(train_rows, args.seconds)
    val_tokens, val_context, val_mask, val_costs = as_batch(validation, args.seconds)
    history = []
    best, weights = float('inf'), None
    for _ in range(args.epochs):
        for selection in torch.randperm(len(train_rows)).split(24):
            predictions = model(tokens[selection], context[selection], mask[selection])
            regrets = costs[selection] - costs[selection].amin(dim=1, keepdim=True)
            # Optimize expected end-to-end regret, with the smooth L1 cost as a regularizer.
            loss = (regrets * (-predictions * 5).softmax(1)).sum(1).mean()
            loss = loss + .25 * nn.functional.smooth_l1_loss(predictions, costs[selection])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_prediction = model(val_tokens, val_context, val_mask)
            score = float((val_costs * (-val_prediction * 5).softmax(1)).sum(1).mean())
        history.append(score)
        if score < best:
            best = score
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), history


def freeze(model):
    def params(module):
        return [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                for m in module if isinstance(m, nn.Linear)]

    encoder, head = params(model.encoder), params(model.head)

    def rank(tokens, context):
        hidden = np.maximum(tokens @ encoder[0][0] + encoder[0][1], 0.)
        hidden = np.maximum(hidden @ encoder[1][0] + encoder[1][1], 0.)
        joined = np.concatenate((context, hidden.mean(0), hidden.max(0)))
        decoded = np.maximum(joined @ head[0][0] + head[0][1], 0.)
        return decoded @ head[1][0] + head[1][1]

    return rank


def diagnostics(rows):
    if not rows:
        raise ValueError('The scout finished every query; no remaining cases to compare')
    costs = np.stack([r['costs'] for r in rows])
    return dict(queries=len(rows), choice_can_help=int((np.ptp(costs, axis=1) > .01).sum()),
                oracle_seconds=float(costs.min(1).sum()),
                fixed_seconds=dict(zip(ACTIONS, map(float, costs.sum(0)))))


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.suite == 'wikics':
        graph = load('wikics')
        target = graph, (), NLFIndex(graph)

        def get_target(_case):
            return target

        entries = labeled_banks(args, graph)
    else:
        def get_target(case):
            return get_classic_target(args.classic_data / case.target)

        entries = classic_banks(args)
    banks = {s: [] for s in SPLITS}
    for split, case in entries:
        banks[split].append(case)
    settings = dict(**vars(args), counts={s: len(b) for s, b in banks.items()})
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=2, default=str) + '\n')
    labels = {}
    for split in SPLITS[:2]:
        labels[split] = replay_actions(banks[split], get_target, args)
        store_rows(args.out / f'{split}-costs.jsonl.gz', labels[split])
        print(split, diagnostics(labels[split]), flush=True)
    model, history = train(labels['train'], labels['validation'], args)
    predict = freeze(model)
    validation = labels['validation']
    fixed = int(np.stack([r['costs'] for r in validation]).sum(0).argmin())
    predicted = [(r['costs'], predict(r['tokens'], r['context'])) for r in validation]
    margins = (0., .04, .12, float('inf'))

    def select(costs, margin):
        best = int(costs.argmin())
        return best if costs[fixed] - costs[best] > margin else fixed

    margin = min(margins, key=lambda m: sum(costs[select(pred, m)] for costs, pred in predicted))

    def learned(tokens, context):
        return tuple(ACTIONS)[select(predict(tokens, context), margin)]

    def raw(tokens, context):
        return tuple(ACTIONS)[int(predict(tokens, context).argmin())]

    torch.save(dict(model=model.state_dict(), fallback=tuple(ACTIONS)[fixed], margin=margin), args.out / 'model.pt')
    direct = ('direct-degree', 'direct-support', 'direct-restart')
    modes = {**{m: m for m in direct}, **{f'fixed-{action}': action for action in ACTIONS},
             'learned': learned, 'learned-raw': raw}
    rng = Random(args.seed)
    trials = []
    indices = None
    for case in banks['test']:
        target = get_target(case)
        space = make_space(case, target)
        if indices is None or args.suite == 'classic':
            indices = {mode: LabelBitsets(space.g) for mode in modes}
        for repeat in range(args.repeats):
            order = list(modes)
            rng.shuffle(order)
            definite = set()
            for mode in order:
                started = perf_counter()
                result, action, _ = portfolio_trial(space, indices[mode], args, modes[mode])
                seconds = perf_counter() - started
                if result['outcome'] == 'sat':
                    verify(space.q, space.g, case.loops, target[1], result['embedding'])
                    if any(v not in space.cand_set[u] for u, v in enumerate(result['embedding'])):
                        raise AssertionError('Invalid embedding domains')
                if result['outcome'] in SOLVED:
                    definite.add(result['outcome'])
                trials.append(dict(query=case.key, group=case.group, repeat=repeat, mode=mode, action=action,
                                   outcome=result['outcome'], seconds=seconds, steps=result['steps']))
            if len(definite) > 1 or (args.suite == 'wikics' and 'unsat' in definite):
                raise AssertionError(f'Invalid exact verdict for {case.key}')
    store_rows(args.out / 'test-records.jsonl.gz', trials)
    results = {}
    for mode in modes:
        subset = [r for r in trials if r['mode'] == mode]
        results[mode] = dict(outcomes=dict(Counter(r['outcome'] for r in subset)),
                             seconds=sum(r['seconds'] for r in subset),
                             actions=dict(Counter(r['action'] for r in subset if r['action'] is not None)))
    summary = dict(calibration=dict(fallback=tuple(ACTIONS)[fixed], margin=None if np.isinf(margin) else margin,
                                    trace=history), offline={s: diagnostics(r) for s, r in labels.items()}, online=results)
    contrasts = [(m, control) for m in ('learned', 'learned-raw')
                 for control in ('direct-degree', 'direct-restart', *(f'fixed-{a}' for a in ACTIONS))]
    paired = paired_report([dict(row, deadline=args.seconds) for row in trials], contrasts)
    (args.out / 'paired.json').write_text(json.dumps(paired['paired'], indent=2) + '\n')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('classic', 'wikics'), default='classic')
    parser.add_argument('--classic-data', type=Path)
    parser.add_argument('--classic-instances', type=Path)
    parser.add_argument('--sizes', type=int, nargs='+', default=(16, 24, 32))
    parser.add_argument('--densities', nargs='+', choices=('dense', 'sparse'), default=('dense', 'sparse'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=.16)
    parser.add_argument('--scout-seconds', type=float, default=.018)
    parser.add_argument('--test-seed', type=int)
    for name, default in dict(train=26, validation=10, test=14, repeats=2, seed=63849,
                              steps=100000, scout_steps=96, epochs=32).items():
        parser.add_argument(f'--{name.replace("_", "-")}', type=int, default=default)
    args = parser.parse_args()
    if args.suite == 'classic' and not (args.classic_data and args.classic_instances):
        parser.error('Classic requires its data and instance list')
    if min(args.seconds, args.scout_seconds, args.steps, args.scout_steps, args.train, args.validation,
           args.test, args.repeats, args.epochs, *args.sizes) <= 0:
        parser.error('Use positive counts and budgets')
    run(args)


if __name__ == '__main__':
    main()
