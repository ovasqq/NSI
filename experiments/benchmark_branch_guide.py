"""Train on bounded symbolic branch replays and benchmark a CPU branch guide."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from data.loaders import load
from experiments.benchmark_cpu_search import fingerprint
from experiments.benchmark_pathlad_classic import UnsupportedGraph, classic_pairs, load_graph, verify
from experiments.check_policy_report import paired_report
from models.branch_guide import (ARCHITECTURES, CORE_FEATURES, NEIGHBOR_FEATURES,
                                 BranchGuideModel, candidate_features, frozen_ranker)
from queries.random_walk import generate_query_set
from search.bit_domains import LabelBitsets, bit_search, restart_search
from search.enumerate import SearchSpace
from search.graph import Graph
from search.nlf_index import NLFIndex


SPLITS = ('train', 'validation', 'test')
BASELINES = ('degree-jump', 'support-jump', 'restart', 'local-support')


@dataclass
class Case:
    group: str
    key: str
    graph: Graph
    loops: tuple[int, ...] = ()
    target: str = ''


def labeled_banks(args, graph):
    seen = set()
    for split_id, split in enumerate(SPLITS):
        for size in args.sizes:
            for density in args.densities:
                density_id = ('dense', 'sparse').index(density)
                bank_seed = args.test_seed if split == 'test' and args.test_seed is not None else args.seed
                seed = bank_seed * 1000003 + split_id * 10000 + size * 10 + density_id
                count = getattr(args, split)
                queries = generate_query_set(graph, size, density, count + 8, seed, max_attempts=20000)
                selected = 0
                for query in queries:
                    digest = fingerprint(query.graph)
                    if digest in seen:
                        continue
                    seen.add(digest)
                    yield split, Case(f'{size}/{density}', digest, query.graph)
                    selected += 1
                    if selected == count:
                        break
                if selected != count:
                    raise ValueError(f'Insufficient distinct queries for {split}/{size}/{density}')


def classic_banks(args):
    by_family = defaultdict(lambda: defaultdict(list))
    for family, pattern, target in classic_pairs(args.classic_instances, args.classic_data):
        by_family[family][pattern].append(target)
    rng = Random(args.seed)
    owner = {}
    for family, pairs in sorted(by_family.items()):
        patterns = sorted(pairs)
        rng.shuffle(patterns)
        train_end = max(1, int(len(patterns) * .55))
        validation_end = min(len(patterns) - 1, max(train_end + 1, int(len(patterns) * .75)))
        groups = (patterns[:train_end], patterns[train_end:validation_end], patterns[validation_end:])

        @lru_cache(maxsize=64)
        def read_pattern(pattern):
            query, loops = load_graph(args.classic_data / pattern)
            return query, tuple(sorted(loops)), fingerprint(query)

        for split, patterns_in_split in zip(SPLITS, groups):
            pairs_in_split = sorted({(pattern, target) for pattern in patterns_in_split for target in pairs[pattern]})
            rng.shuffle(pairs_in_split)
            selected = 0
            for pattern, target in pairs_in_split:
                try:
                    query, loops, digest = read_pattern(pattern)
                    get_classic_target(args.classic_data / target)
                except UnsupportedGraph:
                    continue
                if owner.setdefault((digest, loops), split) != split:
                    continue
                yield split, Case(family, f'{pattern}:{target}', query, loops, target)
                selected += 1
                if selected == getattr(args, split):
                    break
            if selected == 0:
                raise ValueError(f'No supported Classic pairs for {family}/{split}')


@lru_cache(maxsize=4)
def get_classic_target(path):
    graph, loops = load_graph(path)
    return graph, loops, NLFIndex(graph)


def make_space(case, target):
    graph, loops, nlf = target
    rows = nlf.filter(case.graph)
    for u in case.loops:
        rows[u] = rows[u][[v in loops for v in rows[u]]]
    return SearchSpace(case.graph, graph, rows, range(case.graph.n))


class Guide:
    """A bounded number of choices between valid images, after search stalls."""

    def __init__(self, space, index, args, scorer=None, margin=0., collect=False):
        self.space, self.index, self.limit = space, index, args.shortlist
        self.after = max(space.q.n, args.after)
        self.gap = max(4, space.q.n // 4)
        self.max_calls = args.calls
        self.calls = self.changes = 0
        self.next_step = self.after
        self.seconds = 0.
        self.probe_steps = self.probe_seconds = 0
        self.probes = self.probe_hits = self.probe_work = 0
        self.probe_elapsed = 0.
        self.scorer, self.margin, self.collect = scorer, margin, collect
        self.snapshots = []

    def eligible(self, steps, remaining, width):
        return self.calls < self.max_calls and steps >= self.next_step and remaining >= 4 and width >= 2

    def choose(self, decision):
        self.calls += 1
        self.next_step = decision.steps + self.gap
        if self.collect:
            self.snapshots.append(decision)
            return None
        started = perf_counter()
        picked, core, rows, priorities = candidate_features(self.space, self.index, decision, self.limit)
        if self.scorer is None:
            choose = max(range(len(picked)), key=priorities.__getitem__)
        else:
            scores = self.scorer(core, rows)
            choose = int(scores.argmax())
            if scores[choose] - scores[0] <= self.margin:
                choose = 0
        self.seconds += perf_counter() - started
        self.changes += choose != 0
        return picked[choose]

    def record_probe(self, result):
        self.probes += 1
        self.probe_hits += result['outcome'] == 'sat'
        self.probe_work += result['steps']
        self.probe_elapsed += result['seconds']


def collect_labels(cases, suite_target, args):
    offline = []
    trajectory_limits = SimpleNamespace(seconds=args.collect_seconds, budget=args.collect_steps)
    teacher_limits = SimpleNamespace(seconds=args.teacher_seconds, budget=args.teacher_steps)
    for case in cases:
        space = make_space(case, suite_target(case))
        index = LabelBitsets(space.g)
        guide = Guide(space, index, args, collect=True)
        bit_search(space, index, trajectory_limits, backjump=True, degree_order=True, guide=guide)
        for state in guide.snapshots:
            picked, core, neighbors, priorities = candidate_features(space, index, state, args.shortlist)
            trials = [bit_search(space, index, teacher_limits, backjump=True, degree_order=True,
                                 forced_branch=(state, image)) for image in picked]
            offline.append(dict(group=case.group, query=case.key, steps=state.steps,
                                remaining=state.active.bit_count(), candidates=picked,
                                core=core, neighbors=neighbors, manual=max(range(len(picked)), key=priorities.__getitem__),
                                outcomes=[r['outcome'] for r in trials], costs=[r['steps'] for r in trials]))
    return offline


def batches(examples):
    width = max(len(r['costs']) for r in examples)
    neighbors = max(r['neighbors'].shape[1] for r in examples)
    count = len(examples)
    core = np.zeros((count, width, CORE_FEATURES), dtype=np.float32)
    edge_rows = np.zeros((count, width, neighbors, NEIGHBOR_FEATURES), dtype=np.float32)
    edge_mask = np.zeros((count, width, neighbors), dtype=bool)
    candidate_mask = np.zeros((count, width), dtype=bool)
    targets = np.zeros((count, width), dtype=np.float32)
    weights = np.ones(count, dtype=np.float32)
    for b, row in enumerate(examples):
        k, n, _ = row['neighbors'].shape
        core[b, :k], edge_rows[b, :k, :n] = row['core'], row['neighbors']
        edge_mask[b, :k, :n] = True
        candidate_mask[b, :k] = True
        success = np.asarray(row['outcomes']) == 'sat'
        costs = np.asarray(row['costs'])
        values = np.where(success, 1 / np.maximum(1, costs), 0.)
        targets[b, :k] = values / values.sum()
        weights[b] = 1 + min(2., np.log1p(max(0, costs[0] / costs[success].min() - 1)))
    return tuple(torch.from_numpy(a) for a in (core, edge_rows, edge_mask, candidate_mask, targets, weights))


def informative(examples):
    return [r for r in examples if 'sat' in r['outcomes'] and
            (len(set(r['outcomes'])) > 1 or len(set(r['costs'])) > 1)]


def fit(architecture, train, validation, args):
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    model = BranchGuideModel(architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    if not train or not validation:
        raise ValueError('Training and validation each need informative branch replays')
    validation_batches = [batches(validation[i:i + 32]) for i in range(0, len(validation), 32)]

    def loss(batch):
        core, rows, edge_mask, candidate_mask, targets, weights = batch
        log_prob = model(core, rows, edge_mask, candidate_mask).log_softmax(-1)
        return -(weights * (log_prob * targets).sum(-1)).mean()

    traces = []
    best, best_epoch, weights = float('inf'), 0, None
    for epoch in range(args.epochs):
        rng.shuffle(train)
        model.train()
        losses = []
        for start in range(0, len(train), 32):
            current = loss(batches(train[start:start + 32]))
            optimizer.zero_grad()
            current.backward()
            optimizer.step()
            losses.append(float(current.detach()))
        model.eval()
        with torch.no_grad():
            score = float(np.mean([float(loss(batch)) for batch in validation_batches]))
        traces.append(dict(train=float(np.mean(losses)), validation=score))
        if score < best:
            best, best_epoch = score, epoch + 1
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model, best_epoch, traces


def calibrate(scorer, validation, budget):
    scored = [(row, scorer(row['core'], row['neighbors'])) for row in validation]
    limits = (0., .15, .4, 1., float('inf'))
    measurements = []
    for margin in limits:
        total = successes = changes = 0
        for row, scores in scored:
            chosen = int(scores.argmax())
            if scores[chosen] - scores[0] <= margin:
                chosen = 0
            hit = row['outcomes'][chosen] == 'sat'
            successes += hit
            changes += chosen != 0
            total += row['costs'][chosen] if hit else budget
        measurements.append(dict(margin=None if np.isinf(margin) else margin,
                                 successes=successes, capped_steps=total, changes=changes))
    best = min(measurements, key=lambda m: (m['capped_steps'], -m['successes'], m['changes']))
    return float('inf') if best['margin'] is None else best['margin'], measurements


def offline_summary(examples, guides, budget):
    def total(choices):
        pairs = list(zip(examples, choices))
        return dict(successes=sum(r['outcomes'][j] == 'sat' for r, j in pairs),
                    capped_steps=sum(r['costs'][j] if r['outcomes'][j] == 'sat' else budget for r, j in pairs),
                    changes=sum(j != 0 for _, j in pairs))

    def select(score, margin, row):
        scores = score(row['core'], row['neighbors'])
        winner = int(scores.argmax())
        return winner if scores[winner] - scores[0] > margin else 0

    oracle = [min(range(len(r['costs'])), key=lambda j: (r['outcomes'][j] != 'sat', r['costs'][j]))
              for r in examples]
    return dict(decisions=len(examples), informative=len(informative(examples)),
                degree=total([0] * len(examples)), local_support=total([r['manual'] for r in examples]),
                oracle=total(oracle), models={name: total([select(score, margin, r) for r in examples])
                                            for name, (score, margin) in guides.items()})


def online_trials(cases, suite_target, args, models):
    modes = args.modes or (*BASELINES, *models)
    available = {*BASELINES, 'local-probe', *models, *(f'{name}-probe' for name in ARCHITECTURES)}
    if 'degree-jump' not in modes or len(set(modes)) != len(modes) or not set(modes) <= available:
        raise ValueError('Select distinct known modes and include degree-jump')
    limits = SimpleNamespace(seconds=args.seconds, budget=args.steps)
    rng = Random(args.seed)
    shared_indices = None
    for case in cases:
        target = suite_target(case)
        space = make_space(case, target)
        if shared_indices is None or args.suite == 'classic':
            shared_indices = {mode: LabelBitsets(space.g) for mode in modes}
        for repeat in range(args.repeats):
            order = list(modes)
            rng.shuffle(order)
            outcomes = set()
            for mode in order:
                index = shared_indices[mode]
                started = perf_counter()
                guide = None
                if mode == 'local-support' or mode in models or mode.endswith('-probe'):
                    score, margin = models.get(mode.removesuffix('-probe'), (None, 0.))
                    guide = Guide(space, index, args, scorer=score, margin=margin)
                    if mode.endswith('-probe'):
                        guide.probe_steps, guide.probe_seconds = args.probe_steps, args.probe_seconds
                if mode == 'restart':
                    result = restart_search(space, index, limits)
                else:
                    result = bit_search(space, index, limits, backjump=True,
                                        degree_order=mode != 'support-jump', guide=guide)
                elapsed = perf_counter() - started
                embedding = result.pop('embedding')
                outcomes.add(result['outcome'])
                if result['outcome'] == 'sat':
                    verify(space.q, space.g, case.loops, target[1], embedding)
                    if any(v not in space.cand_set[u] for u, v in enumerate(embedding)):
                        raise AssertionError('Invalid embedding labels or domains')
                if result['outcome'] == 'unsat' and args.suite == 'wikics':
                    raise AssertionError('Generated WikiCS queries have an embedding')
                yield dict(group=case.group, query=case.key, query_n=space.q.n, repeat=repeat, mode=mode,
                           guide_calls=guide.calls if guide else 0, guide_changes=guide.changes if guide else 0,
                           guide_seconds=guide.seconds if guide else 0., probes=guide.probes if guide else 0,
                           probe_hits=guide.probe_hits if guide else 0, probe_work=guide.probe_work if guide else 0,
                           probe_seconds=guide.probe_elapsed if guide else 0., **dict(result, seconds=elapsed))
            if {'sat', 'unsat'} <= outcomes:
                raise AssertionError(f'Exact solvers disagree for {case.key}')


def summarize(rows, args):
    solved = {'sat', 'unsat'}
    baseline = {(r['query'], r['repeat']): r for r in rows if r['mode'] == 'degree-jump'}
    result = {}
    for mode in sorted({r['mode'] for r in rows}):
        pairs = [(r, baseline[r['query'], r['repeat']]) for r in rows if r['mode'] == mode]
        hard = [(r, b) for r, b in pairs if b['steps'] >= max(args.after, b['query_n'])]
        result[mode] = dict(outcomes=dict(Counter(r['outcome'] for r, _ in pairs)),
                            seconds=sum(r['seconds'] for r, _ in pairs),
                            median_ms=1000 * median(r['seconds'] for r, _ in pairs),
                            hard_trials=len(hard), hard_seconds=sum(r['seconds'] for r, _ in hard),
                            hard_baseline_seconds=sum(b['seconds'] for _, b in hard),
                            extra=sum(r['outcome'] in solved and b['outcome'] not in solved for r, b in pairs),
                            lost=sum(r['outcome'] not in solved and b['outcome'] in solved for r, b in pairs),
                            calls=sum(r['guide_calls'] for r, _ in pairs),
                            changes=sum(r['guide_changes'] for r, _ in pairs),
                            guide_seconds=sum(r['guide_seconds'] for r, _ in pairs),
                            probes=sum(r.get('probes', 0) for r, _ in pairs),
                            probe_hits=sum(r.get('probe_hits', 0) for r, _ in pairs),
                            probe_work=sum(r.get('probe_work', 0) for r, _ in pairs),
                            probe_seconds=sum(r.get('probe_seconds', 0.) for r, _ in pairs),
                            steps=sum(r['steps'] for r, _ in pairs))
    return result


def json_value(value):
    return value.tolist() if isinstance(value, np.ndarray) else str(value)


def store_rows(path, rows):
    with gzip.open(path, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row, default=json_value) + '\n')


def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.suite == 'wikics':
        graph = load('wikics')
        target = graph, (), NLFIndex(graph)

        def suite_target(_case):
            return target

        entries = labeled_banks(args, graph)
    else:
        def suite_target(case):
            return get_classic_target(args.classic_data / case.target)

        entries = classic_banks(args)

    banks = {split: [] for split in SPLITS}
    for split, case in entries:
        banks[split].append(case)
    settings = {**vars(args), 'bank_counts': {s: dict(Counter(c.group for c in b)) for s, b in banks.items()}}
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=2, default=str) + '\n')
    (args.out / 'banks.json').write_text(json.dumps({s: [c.key for c in b] for s, b in banks.items()}, indent=2) + '\n')
    labels = {}
    guides, training = {}, {}
    if not args.checkpoints:
        for split in SPLITS[:2]:
            labels[split] = collect_labels(banks[split], suite_target, args)
            store_rows(args.out / f'{split}-labels.jsonl.gz', labels[split])
            print(f'{split}: {len(labels[split])} decision states, '
                  f'{len(informative(labels[split]))} informative', flush=True)
    for name in ARCHITECTURES:
        if args.checkpoints:
            checkpoint = torch.load(args.checkpoints / f'{name}.pt', map_location='cpu', weights_only=True)
            model = BranchGuideModel(name).eval()
            model.load_state_dict(checkpoint['state'])
            rank, margin = frozen_ranker(model), checkpoint['margin']
        else:
            model, epoch, trace = fit(name, informative(labels['train']), informative(labels['validation']), args)
            rank = frozen_ranker(model)
            margin, calibration = calibrate(rank, labels['validation'], args.teacher_steps)
            training[name] = dict(epoch=epoch, trace=trace, calibration=calibration)
            torch.save(dict(architecture=name, state=model.state_dict(), margin=margin), args.out / f'{name}.pt')
        guides[name] = rank, margin
    guides['deepsets-raw'] = guides['deepsets'][0], 0.
    if training:
        (args.out / 'training.json').write_text(json.dumps(training, indent=2) + '\n')

    results = []
    with gzip.open(args.out / 'test-records.jsonl.gz', 'wt') as stream:
        for row in online_trials(banks['test'], suite_target, args, guides):
            results.append(row)
            stream.write(json.dumps(row) + '\n')
    labels['test'] = collect_labels(banks['test'], suite_target, args)
    store_rows(args.out / 'test-labels.jsonl.gz', labels['test'])
    summary = dict(offline={s: offline_summary(r, guides, args.teacher_steps) for s, r in labels.items()},
                   online=summarize(results, args))
    compared = [(mode, 'degree-jump') for mode in summary['online'] if mode != 'degree-jump']
    pairs = paired_report([dict(row, deadline=args.seconds) for row in results], compared)
    (args.out / 'paired.json').write_text(json.dumps(pairs['paired'], indent=2) + '\n')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('wikics', 'classic'), default='wikics')
    parser.add_argument('--classic-data', type=Path)
    parser.add_argument('--classic-instances', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path)
    parser.add_argument('--modes', nargs='+')
    parser.add_argument('--test-seed', type=int, help='Independent test bank on WikiCS.')
    parser.add_argument('--sizes', type=int, nargs='+', default=(16, 24, 32))
    parser.add_argument('--densities', nargs='+', choices=('dense', 'sparse'), default=('dense', 'sparse'))
    for name, default in dict(train=36, validation=12, test=18, after=24, calls=4, shortlist=8,
                              teacher_steps=128, collect_steps=2000, steps=100000,
                              epochs=24, repeats=2, seed=63849, probe_steps=64).items():
        parser.add_argument(f'--{name.replace("_", "-")}', type=int, default=default)
    parser.add_argument('--seconds', type=float, default=.25)
    parser.add_argument('--collect-seconds', type=float, default=.10)
    parser.add_argument('--teacher-seconds', type=float, default=.025)
    parser.add_argument('--probe-seconds', type=float, default=.003)
    args = parser.parse_args()
    if args.suite == 'classic' and not (args.classic_data and args.classic_instances):
        parser.error('Classic requires its data and instance list')
    if min(args.train, args.validation, args.test, args.calls, args.epochs, args.repeats, args.steps,
           args.teacher_steps, args.collect_steps, *args.sizes) <= 0 or args.shortlist < 2 or args.seed < 0:
        parser.error('Use positive counts and budgets and a shortlist of at least two')
    if min(args.seconds, args.collect_seconds, args.teacher_seconds, args.probe_seconds, args.probe_steps) <= 0 or args.after < 0:
        parser.error('Use positive deadlines and a nonnegative trigger')
    if args.test_seed is not None and (args.suite != 'wikics' or args.test_seed < 0):
        parser.error('An independent test seed is only available for WikiCS')
    run(args)


if __name__ == '__main__':
    main()
