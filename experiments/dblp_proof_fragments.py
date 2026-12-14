"""Compare learned fragment selection with and without supervision from exact conflicts."""

import argparse
from collections import Counter
import json
from math import isfinite, log1p
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.dblp import DIGEST, load_dblp_proxy15
from data.loaders import RAW_DIR, load_wikics
from experiments.benchmark_dblp_night import load_ranker, measure_fragment, run_timed
from experiments.run_dblp_followup import (
    MAX_LEN, SELECTOR_SIZES, checksum, collect, comparisons, fit_fragment, fragment_options, prior_signatures, score,
)
from experiments.run_dblp_fragment_and_light import discover_fragments
from experiments.run_dblp_night import bank, dump
from search.nlf_index import NLFIndex
from search.pruning import ResidualPruner, hall_conflict
from search.selector_checks import DeviceGraph


def proof_teacher(budget, seed):
    rng = Random(seed)

    def explain(space, checker, probe, full_verdict):
        if full_verdict != 'unsat':
            return []
        domains = probe.domains.copy()
        scopes = {}
        if ResidualPruner(space, 'forward').check_arcs(domains):
            witness = hall_conflict(domains)
            if witness is not None:
                vertices = tuple(sorted(witness[0]))
                if 2 <= len(vertices) < len(domains):
                    verdict, _, _ = measure_fragment(checker, probe, vertices)
                    if verdict == 'unsat':
                        scopes[vertices] = 'hall'
        discovered, _ = discover_fragments(space, probe, checker, budget, rng)
        for vertices in discovered:
            scopes.setdefault(vertices, 'deletion')
        return [dict(vertices=vertices, source=source) for vertices, source in scopes.items()]

    return explain


def proposal_features(space, probe):
    options = fragment_options(space.q, probe.domains)
    for vertices, features in options:
        widths = [len(probe.domains[u]) for u in vertices]
        shrinkage = sum(len(probe.parent_domains[u]) - len(probe.domains[u]) for u in vertices)
        narrow = [u for u, width in zip(vertices, widths, strict=True) if width <= 32]
        images = {image for u in narrow for image in probe.domains[u]}
        collisions = sum(len(probe.domains[u]) for u in narrow) - len(images)
        features.extend((log1p(shrinkage)/12, log1p(collisions)/8, widths.count(1)/len(vertices)))
    return options


def fit_mlp(rows, auxiliary, seed):
    inputs, gains, overlaps, explained = [], [], [], []
    for row in rows:
        cores = [set(core['vertices']) for core in row['proof_fragments']]
        for candidate in row['candidates']:
            vertices = set(candidate['vertices'])
            inputs.append(candidate['features'])
            gains.append(candidate['gain'])
            overlaps.append(max((len(vertices & core) / len(vertices | core) for core in cores), default=0.))
            explained.append(bool(cores))
    if not inputs:
        raise RuntimeError('No training candidates. Increase --train-queries or --label-steps.')
    x = np.asarray(inputs, dtype=np.float32)
    scale = np.maximum(x.std(axis=0), 0.01)
    y = np.asarray(gains, dtype=np.float32)
    gain_scale = max(float(np.quantile(np.abs(y), 0.9)), 1e-6)
    x = torch.from_numpy((x - x.mean(axis=0)) / scale)
    target = torch.from_numpy(np.clip(y / gain_scale, -4., 4.))
    overlaps = torch.tensor(overlaps, dtype=torch.float32)
    explained = torch.tensor(explained)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.ReLU(), nn.Linear(24, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(30):
        for batch in torch.randperm(len(x), generator=rng).split(64):
            output = model(x[batch])
            loss = F.smooth_l1_loss(output[:, 0], target[batch])
            if auxiliary and explained[batch].any():
                mask = explained[batch]
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(output[mask, 1], overlaps[batch][mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    first, last = model[0], model[-1]
    raw = np.asarray(inputs, dtype=np.float32)
    # Fold standardization into the first affine layer for CPU inference.
    weights = first.weight.detach().numpy() / scale
    bias = first.bias.detach().numpy() - weights @ raw.mean(axis=0)
    return dict(first=weights.tolist(), bias=bias.tolist(), last=last.weight[0].detach().tolist(),
                intercept=last.bias[0].item(), training_candidates=len(inputs),
                explained_candidates=int(explained.sum()), gain_scale=gain_scale)


def predict_mlp(model):
    first, bias, last = (np.asarray(model[key], dtype=np.float32) for key in ('first', 'bias', 'last'))
    intercept = model['intercept']

    def predict(x):
        return np.maximum(np.asarray(x, dtype=np.float32) @ first.T + bias, 0.) @ last + intercept

    return predict


def winner(predict, candidates):
    scores = predict([candidate['features'] for candidate in candidates])
    best = int(np.argmax(scores))
    return float(scores[best]), candidates[best]


def calibrate(predict, rows):
    pairs = [winner(predict, row['candidates']) for row in rows if row['candidates']]
    best = dict(threshold=1e30, seconds_saved=0., calls=0)
    savings = 0.
    calls = 0
    ranked = sorted(pairs, key=lambda pair: pair[0], reverse=True)
    for i, (confidence, candidate) in enumerate(ranked):
        savings += candidate['gain']
        calls += 1
        next_score = ranked[i+1][0] if i+1 < len(ranked) else -1e30
        if next_score < confidence and savings > best['seconds_saved']:
            best = dict(threshold=next_score, seconds_saved=savings, calls=calls)
    return best


def audit(rows, policies):
    summary = dict(states=len(rows), full_proofs=sum(row['full_verdict'] == 'unsat' for row in rows),
                   explained_states=sum(bool(row['proof_fragments']) for row in rows),
                   proposal_proof_states=sum(any(c['verdict'] == 'unsat' for c in row['candidates'])
                                             for row in rows),
                   profitable_proposal_states=sum(any(c['useful'] for c in row['candidates']) for row in rows),
                   full_seconds=sum(row['full_seconds'] for row in rows))
    selected = dict(manual=[], oracle=[])
    selected.update({name: [] for name in policies})
    for row in rows:
        options = row['candidates']
        if not options:
            continue
        selected['manual'].append(options[0])
        best = max(options, key=lambda c: c['gain'])
        if best['useful']:
            selected['oracle'].append(best)
        for name, (predict, threshold) in policies.items():
            confidence, candidate = winner(predict, options)
            if confidence > threshold:
                selected[name].append(candidate)
    summary['policies'] = {name: dict(calls=len(choices), proofs=sum(c['verdict'] == 'unsat' for c in choices),
                                     profitable=sum(c['useful'] for c in choices),
                                     seconds_saved=sum(c['gain'] for c in choices))
                           for name, choices in selected.items()}
    return summary


def label_counts(rows, ages):
    stats = {age: Counter(states=0, states_with_candidates=0, full_unsat=0, full_open=0,
                          full_unknown=0, verified_core_states=0, supervised_candidates=0) for age in ages}
    for row in rows:
        candidates = len(row['candidates'])
        explained = bool(row.get('proof_fragments'))
        stats[row['delay']].update(
            states=1, states_with_candidates=bool(candidates), verified_core_states=explained,
            supervised_candidates=candidates if explained else 0,
        )
        stats[row['delay']][f"full_{row['full_verdict']}"] += 1
        if row.get('full_reason'):
            stats[row['delay']][f"reason_{row['full_reason']}"] += 1
    return {age: dict(counts) for age, counts in stats.items()}


def capped_pairs(directory, modes, deadline):
    with (directory / 'trials.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    keys = {(r['mode'], r['query'], r['repeat']): r for r in rows}

    def charged(row):
        return row['seconds'] if row['solved'] else deadline

    output = {}
    for name in modes:
        for control in ('full', 'manual', *(['mlp'] if 'mlp' in modes else [])):
            if name == control:
                continue
            pairs = [(r, keys[control, r['query'], r['repeat']]) for r in rows if r['mode'] == name]
            output[f'{name}_vs_{control}'] = dict(
                trials=len(pairs), mean_capped_seconds_saved=sum(charged(b) - charged(a) for a, b in pairs)/len(pairs),
                gained=sum(a['solved'] and not b['solved'] for a, b in pairs),
                lost=sum(b['solved'] and not a['solved'] for a, b in pairs))
    dump(directory / 'capped_pairs.json', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--graph', choices=('dblp_proxy15', 'wikics'), default='dblp_proxy15')
    parser.add_argument('--neugn', type=Path, help='Frozen WikiCS checkpoint')
    parser.add_argument('--rank-depth', type=int, default=10)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--exclude-bank', type=Path, action='append', default=[])
    for name, default in (
        ('train-queries', 48), ('validation-queries', 24), ('test-queries', 48),
        ('teacher-budget', 16), ('delay', 128), ('samples', 4), ('label-steps', 12000),
        ('check-repeats', 3), ('repeats', 3), ('steps', 100000), ('arc-rounds', 16),
        ('fragment-budget', 256), ('seed', 75901),
    ):
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--train-delays', type=int, nargs='+', metavar='AGE',
                        help='Additional training-only branch ages. The timed age is always included.')
    args = parser.parse_args()
    if not isfinite(args.seconds) or any(v <= 0 for v in vars(args).values() if isinstance(v, (int, float))):
        parser.error('Counts and budgets must be positive and finite')
    if args.train_delays is not None and min(args.train_delays) < 1:
        parser.error('--train-delays must be positive')
    auxiliary_delays = args.train_delays
    if auxiliary_delays is None:
        auxiliary_delays = (4, 16, 64) if args.graph == 'wikics' else ()
    train_delays = tuple(sorted({args.delay, *auxiliary_delays}))
    torch.set_num_threads(1)
    args.fragment_check = 'propagate'
    if args.graph == 'wikics':
        if args.neugn is None or not args.neugn.is_file():
            parser.error('WikiCS requires an existing --neugn checkpoint')
        graph = load_wikics()
        graph_digest = checksum(RAW_DIR / 'wikics.json')
        ranker = load_ranker(args.neugn, graph, args.device)
        rank_name, sizes = 'neugn', (24, 32)
        max_len = min(MAX_LEN, ranker.cfg.max_len - 2)
    else:
        if args.neugn is not None:
            parser.error('This DBLP experiment uses dynamic DFS. Use --graph wikics with --neugn.')
        graph = load_dblp_proxy15()
        graph_digest = DIGEST
        ranker = None
        rank_name, sizes, max_len = 'dfs', SELECTOR_SIZES, MAX_LEN
    index = NLFIndex(graph)
    device_graph = DeviceGraph(graph, args.device) if args.device != 'cpu' else None
    args.out.mkdir(parents=True, exist_ok=False)
    seen = prior_signatures(args.exclude_bank)
    hashes = {}
    for split in ('test', 'train', 'validation'):
        hashes[split] = bank(graph, args.out, split, sizes, getattr(args, f'{split}_queries'),
                             args.seed, max_len, seen, graph_name=args.graph)
    dump(args.out / 'manifest.json', dict(parameters=vars(args), graph_sha256=graph_digest, bank_sha256=hashes,
                                          ranker=rank_name, train_delays=train_delays, checkpoint_sha256=checksum(args.neugn) if ranker else None))

    def label(split, offset, teacher=None, *, delays=(args.delay,)):
        return collect(args, args.out / f'{split}.json', index, device_graph,
                       args.out / f'{split}_labels.jsonl', args.seed + offset,
                       delays=delays, teacher=teacher, propose=proposal_features, ranker=ranker)

    train = label('train', 1, proof_teacher(args.teacher_budget, args.seed), delays=train_delays)
    train_counts = label_counts(train, train_delays)
    print(f'Training label counts: {json.dumps(train_counts)}', flush=True)
    validation = label('validation', 2)
    validation_counts = label_counts(validation, (args.delay,))
    supervised = sum(counts['supervised_candidates'] for counts in train_counts.values())
    fitted = any(row['candidates'] for row in train) and any(row['candidates'] for row in validation)
    skipped = {}
    if not fitted:
        skipped.update(dict.fromkeys(('legacy', 'mlp', 'proof_mlp'), 'no train or validation candidates'))
    elif not supervised:
        skipped['proof_mlp'] = 'no verified cores with training candidates'
    dump(args.out / 'label_counts.json', dict(train=train_counts, validation=validation_counts, skipped=skipped))
    if skipped:
        print(f'Skipped policies: {json.dumps(skipped)}. Continuing with available controls.', flush=True)

    policies = {}
    if fitted:
        legacy, baseline, _ = fit_fragment(train, validation)

        def legacy_predict(rows):
            return [score(legacy, row) for row in rows]

        models = {'mlp': fit_mlp(train, False, args.seed)}
        if supervised:
            models['proof_mlp'] = fit_mlp(train, True, args.seed)
        predictions = {name: predict_mlp(model) for name, model in models.items()}
        gates = {name: calibrate(predict, validation) for name, predict in predictions.items()}
        dump(args.out / 'models.json', dict(legacy=legacy, legacy_calibration=baseline, models=models, gates=gates))
        policies = {name: (predict, gates[name]['threshold']) for name, predict in predictions.items()}
        policies['legacy'] = (legacy_predict, baseline['threshold'])

    def choose(name, space, probe):
        if name in policies and policies[name][1] == 1e30:
            return 'FULL'
        options = (fragment_options(space.q, probe.domains) if name == 'manual'
                   else proposal_features(space, probe))
        if not options:
            return 'FULL'
        if name == 'manual':
            return options[0][0]
        predict, threshold = policies[name]
        scores = predict([features for _, features in options])
        best = int(np.argmax(scores))
        return options[best][0] if scores[best] > threshold else 'FULL'

    variants = ('manual', *policies)
    modes = [(rank_name, rank_name, 'skip', args.delay, False), ('full', rank_name, 'full', args.delay, False)]
    modes += [(name, rank_name, 'fragment', args.delay, False) for name in variants]
    directory = args.out / 'timed'
    run_timed(args.out / 'test.json', index, device_graph, ranker, None, modes, args, directory,
              choose_fragment=choose)
    contrasts = [(name, 'full') for name in variants]
    if 'proof_mlp' in policies:
        contrasts.extend((('proof_mlp', 'manual'), ('proof_mlp', 'mlp')))
    comparisons(directory, contrasts)
    capped_pairs(directory, variants, args.seconds)
    test = label('test', 3, proof_teacher(args.teacher_budget, args.seed + 3))
    dump(args.out / 'fragment_audit.json', audit(test, policies))
    print(f'Completed proof-fragment experiment: {args.out}', flush=True)


if __name__ == '__main__':
    main()
