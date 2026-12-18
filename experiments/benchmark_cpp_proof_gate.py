"""Train a CPU Hall-check gate and compare policies on held-out Classic patterns."""

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path
import random
import subprocess

import numpy as np

from experiments.benchmark_pathlad_classic import pathlad


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def invoke(args, pair, policy, **options):
    query = args.data / pair['pattern']
    target = args.data / pair['target']
    seconds = args.train_seconds if policy == 'collect' else args.seconds
    command = [str(args.binary.resolve()), '--query', str(query), '--target', str(target),
               '--seconds', str(seconds), '--delay', str(args.delay), '--policy', policy]
    for name, value in options.items():
        command.extend((f"--{name.replace('_', '-')}", str(value)))
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=seconds + 2)
    except subprocess.TimeoutExpired:
        return {'outcome': 'timeout', 'seconds': seconds, 'hard_timeout': True}
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'{query} / {target} [{policy}]: {exc.stderr}') from exc
    row = json.loads(result.stdout)
    if row['seconds'] > seconds:
        row['reported_outcome'] = row['outcome']
        row['outcome'] = 'timeout'
    return row


def split_by_pattern(pairs, seed):
    groups = {}
    split = {'train': [], 'test': []}
    for pair in pairs:
        groups.setdefault(pair['family'], {}).setdefault(pair['pattern'], []).append(pair)
    rng = random.Random(seed)
    for family, patterns in sorted(groups.items()):
        names = sorted(patterns)
        if len(names) < 2:
            raise ValueError(f'Need at least two patterns in {family}')
        rng.shuffle(names)
        for i, name in enumerate(names):
            split['train' if i < len(names)//2 else 'test'].extend(patterns[name])
    return split


def fit_model(rows, path, version="nsi-hall-gate-v1"):
    if not rows or not any(row['proof'] for row in rows):
        raise RuntimeError('No proofs observed. Try --delay 0 or a larger training bank.')
    if all(row['proof'] for row in rows):
        raise RuntimeError('No failed checks observed. Add mixed training cases.')
    x = np.array([row['x'] for row in rows], dtype=float)
    # Clip the tails so that a few censored expensive branches cannot dominate the fit.
    y = np.clip([row['gain_ms'] for row in rows], -5, 5)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = (x - center) / scale
    standardized = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean()))
    weights = standardized / scale
    bias = y.mean() - center @ weights
    path.write_text(version + '\n' + ' '.join(f'{v:.17g}' for v in [bias, *weights]) + '\n')


def summarize(records, modes, seconds):
    outcomes = {}
    for mode in modes:
        rows = [row[mode] for row in records]
        solved = [row for row in rows if row['outcome'] in ('sat', 'unsat')]
        outcomes[mode] = {
            'outcomes': dict(Counter(row['outcome'] for row in rows)),
            'capped_seconds': sum(min(row['seconds'], seconds) for row in solved)
                              + seconds * (len(rows) - len(solved)),
            'steps_on_completed': sum(row.get('steps', 0) for row in solved),
            **{key: sum(row.get(key, 0) for row in rows)
               for key in ('probes', 'checks', 'cuts', 'matching_aborts', 'check_seconds', 'decision_seconds')},
        }
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pairs', 'data', 'binary', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--pathlad', type=Path)
    parser.add_argument('--seconds', type=float, default=.5)
    parser.add_argument('--train-seconds', type=float, default=.6)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--delay', type=int, default=8)
    parser.add_argument('--seed', type=int, default=27023)
    args = parser.parse_args()
    if (not isfinite(args.seconds) or args.seconds <= 0 or not isfinite(args.train_seconds)
            or args.train_seconds <= 0 or args.delay < 0 or args.repeats < 1):
        parser.error('Time limits and repeats must be positive and delay must be nonnegative')
    pairs = [{key: row[key] for key in ('family', 'pattern', 'target')} for row in read_jsonl(args.pairs)]
    if len({(r['pattern'], r['target']) for r in pairs}) != len(pairs):
        parser.error('Expected unique pattern/target pairs')
    split = split_by_pattern(pairs, args.seed)
    args.out.mkdir(parents=True)
    (args.out / 'split.json').write_text(json.dumps(split, indent=2) + '\n')

    training = []
    with (args.out / 'training.jsonl').open('w') as stream:
        sample_path = args.out / 'current-samples.jsonl'
        for pair in split['train']:
            sample_path.unlink(missing_ok=True)
            invoke(args, pair, 'collect', samples=sample_path)
            if not sample_path.exists():
                continue
            for row in read_jsonl(sample_path):
                training.append(row)
                stream.write(json.dumps({**pair, **row}) + '\n')
    sample_path.unlink(missing_ok=True)
    model = args.out / 'model.txt'
    fit_model(training, model)
    print(f"Training: {len(training)} events, {sum(r['proof'] for r in training)} proofs", flush=True)

    modes = ['base', 'heuristic', 'learned']
    if args.pathlad:
        modes.append('pathlad')
    records = []
    rng = random.Random(args.seed)
    with (args.out / 'records.jsonl').open('w', buffering=1) as stream:
        trials = [(repeat, pair) for repeat in range(args.repeats) for pair in split['test']]
        for i, (repeat, pair) in enumerate(trials):
            row = dict(pair, repeat=repeat)
            for mode in rng.sample(modes, len(modes)):
                if mode == 'pathlad':
                    row[mode] = pathlad(args.pathlad.resolve(), args.data / pair['pattern'],
                                        args.data / pair['target'], args.seconds)
                    if row[mode]['outcome'] == 'error':
                        raise RuntimeError(f'PathLAD+ error: {row[mode]}')
                    if row[mode]['seconds'] > args.seconds:
                        row[mode]['outcome'] = 'timeout'
                else:
                    extra = {'model': model} if mode == 'learned' else {}
                    row[mode] = invoke(args, pair, mode, **extra)
            if {row[mode]['outcome'] for mode in modes} >= {'sat', 'unsat'}:
                raise AssertionError(f'Solvers disagree: {row}')
            records.append(row)
            stream.write(json.dumps(row) + '\n')
            if (i+1) % 10 == 0:
                print(f'Test: {i+1}/{len(trials)} attempts per policy', flush=True)
    report = {
        'settings': {'seconds': args.seconds, 'train_seconds': args.train_seconds, 'delay': args.delay,
                     'seed': args.seed, 'repeats': args.repeats, 'pairs_sha256': hashlib.sha256(args.pairs.read_bytes()).hexdigest()},
        'training': {'pairs': len(split['train']), 'events': len(training),
                     'proofs': sum(row['proof'] for row in training)},
        'test_pairs': len(split['test']),
        'all': summarize(records, modes, args.seconds),
        'families': {family: summarize([row for row in records if row['family'] == family],
                                       modes, args.seconds)
                     for family in sorted({row['family'] for row in records})},
    }
    per_pair = {}
    for row in records:
        def capped(mode):
            run = row[mode]
            return min(run['seconds'], args.seconds) if run['outcome'] in ('sat', 'unsat') else args.seconds

        per_pair.setdefault((row['pattern'], row['target']), []).append(
            1000 * (capped('heuristic') - capped('learned')))
    gains = np.array([np.mean(values) for values in per_pair.values()])
    bootstrap = np.random.default_rng(args.seed).choice(gains, (3000, len(gains))).mean(axis=1)
    report['learned_gain_vs_heuristic_ms'] = {
        'mean': float(gains.mean()), 'bootstrap95': np.quantile(bootstrap, [.025, .975]).tolist(),
    }
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
