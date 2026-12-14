"""Run the DFS fragment pilot or compare frozen NeuGN variants on DBLP."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import inf, isfinite, log1p
from pathlib import Path
from random import Random
from statistics import median
from types import SimpleNamespace

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.audit_dblp_full_depths import matches_prefix, sample_probes
from experiments.benchmark_dblp_night import (
    GATE_AGES, fit, load_bank, load_ranker, measure_fragment, rank_hook, run_timed, score,
)
from experiments.run_dblp_night import bank, dump
from experiments.train_branch_selector import json_line, measure_check, prepare, query_keys
from queries.storage import load_query_set
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph

SELECTOR_SIZES = (48, 64)
RANK_SIZES = (16, 24, 32)
DELAYS = (128, 256)
MAX_LEN = 512


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def fragment_options(query, domains):
    """Bound the cost of proposals using domain sizes and small domain unions."""
    tight = sorted(domains, key=lambda u: (len(domains[u]), u))
    if len(tight) < 3:
        return []
    width = min(16, len(tight)-1)
    seed = tight[0]
    neighbors = [u for u in tight[1:] if u in query.adj_set[seed]]
    neighborhood = tuple(sorted([seed, *neighbors[:width-1]]))
    smallest = tuple(sorted(tight[:width]))
    small = [u for u in tight[:width] if len(domains[u]) <= 32]
    frequency = Counter(image for u in small for image in domains[u])
    overlap = tuple(sorted(u for u in small if any(frequency[v] > 1 for v in domains[u])))
    options = []
    for kind, vertices in enumerate((neighborhood, smallest, overlap)):
        if len(vertices) < 2 or any(previous == vertices for previous, _ in options):
            continue
        sizes = [len(domains[u]) for u in vertices]
        edges = sum(v in query.adj_set[u] for i, u in enumerate(vertices) for v in vertices[i+1:])
        features = [float(kind == k) for k in range(3)]
        features += [len(vertices)/32, len(vertices)/len(domains), edges/len(vertices),
                     log1p(min(sizes))/12, log1p(max(sizes))/12, log1p(sum(sizes))/12]
        options.append((vertices, features))
    return options


def collect(args, path, index, device_graph, output, seed, *, delays=DELAYS, teacher=None, propose=None, ranker=None):
    rng = Random(seed)
    cases, entries = load_bank(path)
    rows = []
    with output.open('w', buffering=1) as stream, torch.inference_mode():
        for i, (case, entry) in enumerate(zip(cases, entries, strict=True), 1):
            space, _, checker, _, _ = prepare(case, index, args, torch.device(args.device),
                                               device_graph, index.graph.num_labels)
            config = SimpleNamespace(steps=args.label_steps, depths=(0, case.query.n-2),
                                     delays=delays, samples_per_depth=1)
            reorder = rank_hook(ranker, case, args) if ranker is not None else None
            baseline, _, pools = sample_probes(space, config, rng, reorder=reorder)
            for delay in delays:
                pool = [probe for (age, _), bucket in pools.items() if age == delay for probe in bucket]
                for probe in rng.sample(pool, min(args.samples, len(pool))):
                    choices = (fragment_options(case.query, probe.domains) if propose is None
                               else propose(space, probe))
                    timings = defaultdict(list)
                    verdicts = {}
                    full_reason = None
                    actions = ['FULL', *(vertices for vertices, _ in choices)]
                    for _ in range(args.check_repeats):
                        for action in rng.sample(actions, len(actions)):
                            measure = measure_check if action == 'FULL' else measure_fragment
                            verdict, reason, seconds = measure(checker, probe, action)
                            if action == 'FULL':
                                full_reason = reason
                            if verdicts.setdefault(action, verdict) != verdict:
                                raise RuntimeError('Proof verdict changed across repetitions')
                            if verdict == 'unsat' and (
                                matches_prefix(probe.mapping, entry.origin)
                                or matches_prefix(probe.mapping, baseline['embedding'])
                            ):
                                raise AssertionError('Exact check rejected a known embedding')
                            timings[action].append(seconds)
                    full_seconds = median(timings['FULL'])
                    candidates = []
                    for vertices, inputs in choices:
                        seconds = median(timings[vertices])
                        proof = verdicts[vertices] == 'unsat'
                        gain = (full_seconds if proof else 0.) - seconds
                        candidates.append(dict(vertices=vertices, features=inputs, useful=gain > 0.,
                                               gain=gain, verdict=verdicts[vertices], seconds=seconds))
                    row = dict(query=case.key, size=case.query.n, density=entry.density, delay=delay,
                               depth=probe.depth, full_seconds=full_seconds,
                               full_verdict=verdicts['FULL'], full_reason=full_reason, candidates=candidates)
                    if teacher is not None:
                        row['proof_fragments'] = teacher(space, checker, probe, verdicts['FULL'])
                    rows.append(row)
                    json_line(stream, row)
            if i % 10 == 0 or i == len(cases):
                print(f'{output.stem}: {i}/{len(cases)} queries', flush=True)
    return rows


def fit_fragment(train, validation):
    model = fit([candidate for row in train for candidate in row['candidates']])
    scored = []
    for row in validation:
        if not row['candidates']:
            continue
        confidence, winner = max(((score(model, c['features']), c) for c in row['candidates']),
                                 key=lambda pair: pair[0])
        scored.append((confidence, winner['gain']))
    thresholds = sorted({1e30, -1e30, *(confidence for confidence, _ in scored)})
    trials = []
    for threshold in thresholds:
        gains = [gain for confidence, gain in scored if confidence > threshold]
        trials.append(dict(threshold=threshold, calls=len(gains), seconds_saved=sum(gains)))
    best = max(trials, key=lambda trial: (trial['seconds_saved'], -trial['calls']))
    return model, best, trials


def comparisons(directory, contrasts):
    with (directory/'trials.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    groups = defaultdict(list)
    for row in rows:
        groups['all'].append(row)
        groups[f"{row['size']}_{row['density']}"].append(row)
    result = {}
    for group, selected in groups.items():
        indexed = {(row['mode'], row['query'], row['repeat']): row for row in selected}
        result[group] = {}
        for mode, control in contrasts:
            pairs = [(row, indexed[control, row['query'], row['repeat']])
                     for row in selected if row['mode'] == mode]
            common = [(row, base) for row, base in pairs if row['solved'] and base['solved']]
            result[group][f'{mode}_vs_{control}'] = dict(
                gained=sum(row['solved'] and not base['solved'] for row, base in pairs),
                lost=sum(base['solved'] and not row['solved'] for row, base in pairs),
                seconds_saved=sum(base['seconds']-row['seconds'] for row, base in pairs),
                common_solved=len(common),
                median_fms_ratio=median(row['fms']/base['fms'] for row, base in common) if common else None,
            )
    dump(directory/'paired.json', result)


def prior_signatures(paths):
    return {key for path in paths for entry in load_query_set(path)[0] for key in query_keys(entry)}


def selectors(args, graph, index, device_graph):
    seen = prior_signatures(args.exclude_bank)
    for split, count in [('test', args.queries), ('train', args.train_queries), ('validation', args.validation_queries)]:
        bank(graph, args.out, split, SELECTOR_SIZES, count, args.seed, MAX_LEN, seen)
    train = collect(args, args.out/'train.json', index, device_graph, args.out/'train_labels.jsonl', args.seed)
    validation = collect(args, args.out/'validation.json', index, device_graph,
                         args.out/'validation_labels.jsonl', args.seed+1)
    model, best, grid = fit_fragment(train, validation)
    dump(args.out/'fragment_calibration.json', dict(model=model, best=best, grid=grid,
                                                    train_states=len(train), validation_states=len(validation)))

    def choose(name, space, probe):
        options = fragment_options(space.q, probe.domains)
        if not options:
            return 'FULL'
        if name == 'manual_fragment256':
            return options[0][0]
        vertices, inputs = max(options, key=lambda candidate: score(model, candidate[1]))
        return vertices if score(model, inputs) > best['threshold'] else 'FULL'

    modes = [('dfs', 'dfs', 'skip', 256, False),
             *((f'dfs_full{delay}', 'dfs', 'full', delay, False) for delay in DELAYS),
             ('dfs_light', 'dfs', 'light', GATE_AGES, False),
             ('manual_fragment256', 'dfs', 'fragment', 256, False),
             ('learned_fragment256', 'dfs', 'fragment', 256, False)]
    calibration = json.loads(args.calibration.read_text())
    directory = args.out/'timed'
    run_timed(args.out/'test.json', index, device_graph, None, None,
              modes, args, directory, calibration, choose_fragment=choose)
    comparisons(directory, [(name, 'dfs_full256') for name, *_ in modes if name != 'dfs_full256']
                + [('learned_fragment256', 'manual_fragment256')])


def rankers(args, graph, index, device_graph):
    models = {}
    checkpoints = {}
    for variant in ('legacy', 'paper'):
        path = getattr(args, variant)
        saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if saved['args']['graph'] != 'dblp_proxy15' or saved['config'].get('input_variant', 'legacy') != variant:
            raise ValueError(f'{path}: expected a DBLP {variant} checkpoint')
        checkpoints[variant] = dict(path=path, sha256=checksum(path), epochs=saved['epoch']+1,
                                   training_sizes=[saved['args']['min_size'], saved['args']['max_size']])
        del saved
        models[variant] = load_ranker(path, graph, args.device)
    query_digest = checksum(args.query_bank)
    dump(args.out/'checkpoints.json', dict(query_bank_sha256=query_digest, checkpoints=checkpoints))
    modes = [(name, name, 'skip', 256, False) for name in ('dfs', 'legacy', 'paper')]
    modes += [(f'{name}_full256', name, 'full', 256, False) for name in ('dfs', 'legacy', 'paper')]
    contrasts = [(name, control) for suffix in ('', '_full256') for name, control in (
        (f'legacy{suffix}', f'dfs{suffix}'), (f'paper{suffix}', f'dfs{suffix}'),
        (f'paper{suffix}', f'legacy{suffix}'),
    )]
    for phase, config in [('timed', args), ('step_only', SimpleNamespace(**(vars(args) | dict(seconds=inf, repeats=1))))]:
        directory = args.out/phase
        run_timed(args.query_bank, index, device_graph, models, None, modes, config, directory)
        comparisons(directory, contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('selectors', 'bank', 'rankers'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0', choices=('cpu', 'cuda:0'))
    parser.add_argument('--queries', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=74261)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--label-steps', type=int, default=6000)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--check-repeats', type=int, default=3)
    parser.add_argument('--train-queries', type=int, default=24)
    parser.add_argument('--validation-queries', type=int, default=20)
    parser.add_argument('--rank-depth', type=int, default=10)
    parser.add_argument('--arc-rounds', type=int, default=16)
    parser.add_argument('--fragment-budget', type=int, default=256)
    parser.add_argument('--exclude-bank', type=Path, action='append', default=[])
    for name in ('calibration', 'legacy', 'paper', 'query-bank'):
        parser.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    args.queries = args.queries if args.queries is not None else (40 if args.phase == 'selectors' else 60)
    if not isfinite(args.seconds) or any(v <= 0 for k, v in vars(args).items()
                                         if isinstance(v, (int, float)) and k != 'seed') or args.seed < 0:
        parser.error('Counts and budgets must be positive and the seed nonnegative')
    inputs = {'selectors': ('calibration',), 'bank': (), 'rankers': ('legacy', 'paper', 'query_bank')}
    for name in inputs[args.phase]:
        path = getattr(args, name)
        if path is None or not path.is_file():
            parser.error(f'{args.phase} requires an existing --{name.replace("_", "-")}')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    graph = load_dblp_proxy15()
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out/'manifest.json', dict(parameters=vars(args), graph_sha256=DIGEST))
    if args.phase == 'bank':
        bank(graph, args.out, 'queries', RANK_SIZES, args.queries, args.seed,
             MAX_LEN, prior_signatures(args.exclude_bank))
    else:
        index = NLFIndex(graph)
        device_graph = DeviceGraph(graph, args.device) if args.device != 'cpu' else None
        action = selectors if args.phase == 'selectors' else rankers
        action(args, graph, index, device_graph)
    print(f'Completed {args.phase}: {args.out}', flush=True)


if __name__ == '__main__':
    main()
