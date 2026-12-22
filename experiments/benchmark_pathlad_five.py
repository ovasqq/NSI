"""Run a paired five-arm Classic benchmark with a persistent AC worker."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
import random
import selectors
import sqlite3
import subprocess
from time import perf_counter

import numpy as np
import torch

from experiments.benchmark_cpp_proof_gate import fit_model
from experiments.check_policy_report import paired_report
from experiments.benchmark_pathlad_classic import classic_pairs, load_graph, pathlad
from search.batched_arcs import propagate, sparse_adjacency
from search.graph import Graph


MODES = ('pathlad', 'cpu_heuristic', 'cpu_learned', 'gpu_heuristic', 'gpu_learned')
SOLVED = {'sat', 'unsat'}
DELAYS = (0, 8, 32, 128)
LONG_FAMILIES = {'phase', 'scalefree', 'LargerLV', 'meshes-CVIU11'}


class ArcWorker:
    def __init__(self, data, device, rounds):
        self.data, self.device, self.rounds = data, torch.device(device), rounds
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in the selected Python environment')
        # Exercise CSR multiplication and rejection on the actual selected device.
        graph = Graph.from_edges(3, [(0, 1)], [0, 0, 0])
        target = sparse_adjacency(graph).to(self.device)
        edges = torch.tensor([[[0., 1.], [1., 0.]]], device=self.device)
        active = torch.ones((1, 2), dtype=torch.bool, device=self.device)
        masks = torch.tensor([[[True, False, False], [False, True, False]]], device=self.device)
        _, rejected = propagate(target, masks, edges, active, self.rounds)
        if rejected.item():
            raise RuntimeError('Arc worker rejected a supported pair')
        masks[0, 1] = torch.tensor([False, False, True], device=self.device)
        _, rejected = propagate(target, masks, edges, active, self.rounds)
        if not rejected.item():
            raise RuntimeError('Arc worker did not reject an unsupported pair')

    @lru_cache(maxsize=4)
    def target(self, name):
        graph, _ = load_graph(self.data / name)
        return graph.n, sparse_adjacency(graph).to(self.device)

    @lru_cache(maxsize=8)
    def query(self, name):
        graph, _ = load_graph(self.data / name)
        adjacency = np.zeros((graph.n, graph.n), dtype=np.float32)
        for u, vertices in enumerate(graph.adj):
            adjacency[u, vertices] = 1
        return torch.from_numpy(adjacency).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def check(self, pair, domains):
        n, graph = self.target(pair['target'])
        edges = self.query(pair['pattern'])
        masks = np.zeros((1, len(domains), n), dtype=bool)
        active = np.zeros((1, len(domains)), dtype=bool)
        for u, domain in enumerate(domains):
            if domain:
                masks[0, u, domain] = True
                active[0, u] = True
        active_mask = torch.from_numpy(active).to(self.device)
        residual_edges = edges * (active_mask[:, :, None] & active_mask[:, None, :])
        _, rejected = propagate(graph, torch.from_numpy(masks).to(self.device), residual_edges,
                                active_mask, self.rounds)
        return int(rejected.item())


def native(args, pair, timeout, delay, policy, *, worker=None, model=None, samples=None, threshold=0.,
           check=None, local_model=None):
    command = [str(args.binary), '--query', str(args.data / pair['pattern']),
               '--target', str(args.data / pair['target']), '--seconds', str(timeout),
               '--delay', str(delay), '--policy', policy, '--arc-rounds', str(args.arc_rounds),
               '--check', check or ('arcs-worker' if worker else 'arcs-cpu')]
    if model:
        command.extend(['--model', str(model), '--threshold-ms', str(threshold)])
    if local_model:
        command.extend(['--local-model', str(local_model)])
    grace = .25 if getattr(args, 'policy_matrix', False) else 0.
    if samples:
        command.extend(['--samples', str(samples)])
    started = perf_counter()
    if worker is None:
        try:
            process = subprocess.run(command, capture_output=True, check=True, timeout=timeout + grace)
        except subprocess.TimeoutExpired:
            return {'outcome': 'timeout', 'seconds': timeout, 'censored_counters': True}
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'{pair}: {exc.stderr.decode(errors="replace")}') from exc
        result = json.loads(process.stdout)
    else:
        deadline = started + timeout
        hard_deadline = deadline + grace
        buffer = bytearray()
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    result = None
                    while result is None:
                        remaining = hard_deadline - perf_counter()
                        if remaining <= 0 or not selector.select(remaining):
                            break
                        data = os.read(process.stdout.fileno(), 65536)
                        if not data:
                            raise RuntimeError(f'Arc client exited without a result: {pair}')
                        buffer.extend(data)
                        while b'\n' in buffer:
                            line, _, buffer = buffer.partition(b'\n')
                            if line.startswith(b'arc '):
                                cut = worker.check(pair, json.loads(line[4:])) if perf_counter() < deadline else 0
                                if grace == 0 and perf_counter() >= deadline:
                                    break
                                if process.poll() is None:
                                    try:
                                        process.stdin.write(f'{cut}\n'.encode())
                                        process.stdin.flush()
                                    except BrokenPipeError:
                                        pass
                            else:
                                result = json.loads(line)
                    if result is None:
                        return {'outcome': 'timeout', 'seconds': timeout,
                                'actual_seconds': perf_counter() - started, 'censored_counters': True}
                    try:
                        status = process.wait(timeout=max(0., hard_deadline - perf_counter()))
                    except subprocess.TimeoutExpired:
                        # Keep counters from the final record, but charge the deadline.
                        result['outcome'] = 'timeout'
                        result['teardown_timeout'] = True
                    else:
                        if status != 0:
                            raise RuntimeError(f'Arc client failed: {pair}')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    elapsed = perf_counter() - started
    result['internal_seconds'] = result['seconds']
    result['seconds'] = elapsed
    if elapsed > timeout:
        result['outcome'] = 'timeout'
    if result['outcome'] == 'timeout' and 'steps' not in result:
        result['censored_counters'] = True
    return result


def verify_classic(data, pairs):
    sizes = {}
    for name in sorted({p[k] for p in pairs for k in ('pattern', 'target')}):
        with (data / name).open() as stream:
            n = int(next(stream))
            rows = [list(map(int, line.split())) for line in stream]
        if any(row[0] >= n for row in rows):
            raise ValueError(f'Original PathLAD+ rejects this adjacency row: {name}')
        ordinary = any(any(w != v for w in row[1:]) for v, row in enumerate(rows))
        loop_only = any(row == [1, v] for v, row in enumerate(rows))
        sizes[name] = (n, ordinary, loop_only)
    for pair in pairs:
        n, ordinary, loop_only = sizes[pair['pattern']]
        if n > 1500 or sizes[pair['target']][0] > 6671 or not ordinary or loop_only:
            raise ValueError(f'Pair outside the audited PathLAD+ input domain: {pair}')


def split_bank(pairs, args):
    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair['family']].append(pair)

    @lru_cache(maxsize=None)
    def fingerprint(pattern):
        return hashlib.sha256((args.data / pattern).read_bytes()).hexdigest()

    train, validation, test, long = [], [], [], []
    development = set()
    for family, rows in sorted(groups.items()):
        by_pattern = defaultdict(list)
        for row in rows:
            by_pattern[fingerprint(row['pattern'])].append(row)
        keys = sorted(set(by_pattern) - development)
        rng.shuffle(keys)
        if len(keys) < 4:
            raise ValueError(f'{family} needs at least four distinct patterns')
        n_train = min(12, max(1, len(keys)//4))
        n_valid = min(6, max(1, len(keys)//6))
        train_keys, valid_keys = keys[:n_train], keys[n_train:n_train+n_valid]
        development.update(train_keys + valid_keys)
        for dest, partition, cap in ((train, train_keys, 24), (validation, valid_keys, 8)):
            pool = [row for key in partition for row in by_pattern[key]]
            dest.extend(rng.sample(pool, min(cap, len(pool))))
    screen = []
    for family, rows in sorted(groups.items()):
        held_out = [r for r in rows if fingerprint(r['pattern']) not in development]
        test.extend(held_out)
        long_rows = []
        if (family in LONG_FAMILIES or args.policy_matrix) and args.long_per_family:
            long_rows = rng.sample(held_out, min(args.long_per_family, len(held_out)))
            long.extend(long_rows)
        if args.policy_matrix and args.screen_per_family:
            reserved = {r['id'] for r in long_rows}
            available = [r for r in held_out if r['id'] not in reserved]
            screen.extend(rng.sample(available, min(args.screen_per_family, len(available))))
        else:
            screen.extend(rng.sample(held_out, min(args.screen_per_family, len(held_out)))
                          if args.screen_per_family else rows)
    return dict(train=train, validation=validation, held_out_ids=[r['id'] for r in test],
                screen=screen, long=long)


def atomic_json(path, value):
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(value, indent=2) + '\n')
    draft.replace(path)


class BudgetExhausted(Exception):
    pass


class Progress:
    def __init__(self, out, budget_seconds):
        self.path = out / 'progress.json'
        self.started = perf_counter()
        self.budget_seconds = budget_seconds
        self.state = {}

    def require(self, seconds):
        if self.budget_seconds is not None and perf_counter() - self.started + seconds > self.budget_seconds:
            raise BudgetExhausted

    def update(self, stage, done, total, *, counts=None, active=None, log=True):
        self.state = dict(stage=stage, done=done, total=total, active=active, per_method=counts or {})
        self.write('running', log)

    def write(self, status, log=True):
        elapsed = perf_counter() - self.started
        remaining = None if self.budget_seconds is None else max(0, self.budget_seconds - elapsed)
        atomic_json(self.path, dict(**self.state, status=status,
                                   elapsed_seconds=round(elapsed, 1),
                                   remaining_seconds=None if remaining is None else round(remaining, 1)))
        if log:
            state = self.state
            counts = ' | '.join(
                f"{name} {row['done']}/{row['total']} (solved={row['solved']}, timeout={row['timeouts']})"
                for name, row in state['per_method'].items())
            limit = f' | {remaining:.0f}s left' if remaining is not None else ''
            print(f"{state['stage']}: {state['done']}/{state['total']} [{status}]{limit}"
                  + (f' | {counts}' if counts else ''), flush=True)


def cap(row, timeout):
    return min(row['seconds'], timeout) if row['outcome'] in SOLVED else timeout


def calibrate(args, bank, out, progress, worker):
    model = out / 'model.txt'
    tuning = out / 'calibration.json'
    if model.is_file() and tuning.is_file():
        progress.update('calibration_cached', 1, 1)
        return json.loads(tuning.read_text()), model
    rule_path = out / 'heuristic_validation.json'
    if rule_path.is_file():
        costs = {int(delay): cost for delay, cost in json.loads(rule_path.read_text()).items()}
        progress.update('validation_cached', 1, 1)
    else:
        costs = {}
        done, total = 0, len(DELAYS) * len(bank['validation'])
        progress.update('validation', done, total)
        for delay in DELAYS:
            costs[delay] = 0.0
            for pair in bank['validation']:
                progress.require(args.screen_seconds)
                result = native(args, pair, args.screen_seconds, delay, 'heuristic')
                costs[delay] += cap(result, args.screen_seconds)
                done += 1
                progress.update('validation', done, total, log=done % 10 == 0 or done == total)
        atomic_json(rule_path, costs)
    delay = min(DELAYS, key=costs.get)
    # Older runs write the fitted model only after the training file is complete.
    training_path = out / 'training.jsonl'
    if training_path.is_file() and model.is_file():
        training = [json.loads(line) for line in training_path.read_text().splitlines()]
        progress.update('train_labels_cached', 1, 1)
    else:
        samples = out / 'collect.tmp'
        training = []
        done, total = 0, len(DELAYS) * len(bank['train'])
        progress.update('train_labels', done, total)
        for train_delay in DELAYS:
            for pair in bank['train']:
                progress.require(args.train_seconds)
                samples.unlink(missing_ok=True)
                native(args, pair, args.train_seconds, train_delay, 'collect', samples=samples)
                if samples.is_file():
                    # A forced deadline may leave a partial trailing record.
                    content = samples.read_bytes().splitlines(keepends=True)
                    training.extend({**json.loads(line), 'pair_id': pair['id'], 'delay': train_delay}
                                    for line in content if line.endswith(b'\n'))
                done += 1
                progress.update('train_labels', done, total, log=done % 10 == 0 or done == total)
        samples.unlink(missing_ok=True)
        draft = training_path.with_suffix('.tmp')
        draft.write_text(''.join(json.dumps(row)+'\n' for row in training))
        draft.replace(training_path)
    progress.update('fit', 0, 1)
    proofs = sum(row['proof'] for row in training)
    trainable = 0 < proofs < len(training)
    settings = dict(delay=delay, validation_capped_seconds=costs, events=len(training), proofs=proofs,
                    thresholds={})
    if not args.policy_matrix or trainable:
        fit_model(training, model, version='nsi-arc-gate-v1')
    else:
        # Preserve the arm and record why it could not learn a policy.
        # adaptive_dfs uses an intercept followed by six coefficients.
        model.write_text('nsi-arc-gate-v1\n0 0 0 0 0 0 0\n')
        settings['fallback'] = 'insufficient_training_class_contrast'
    if args.policy_matrix and trainable:
        backends = (('cpu', None), ('gpu', worker))
        thresholds = (-.5, -.1, 0., .05, .15, .5, 1e9)
        done, total = 0, len(backends) * len(thresholds) * len(bank['validation'])
        progress.update('learned_validation', done, total)
        for backend, bridge in backends:
            grid = []
            for threshold in thresholds:
                total_seconds = calls = solved = 0
                for pair in bank['validation']:
                    progress.require(args.screen_seconds)
                    row = native(args, pair, args.screen_seconds, delay, 'learned',
                                 worker=bridge, model=model, threshold=threshold)
                    total_seconds += cap(row, args.screen_seconds)
                    calls += row.get('checks', 0)
                    solved += row['outcome'] in SOLVED
                    done += 1
                    if done % 10 == 0 or done == total:
                        progress.update('learned_validation', done, total)
                grid.append(dict(threshold=threshold, capped_seconds=total_seconds, calls=calls, solved=solved))
            settings.setdefault('learned_validation', {})[backend] = grid
            eligible = [row for row in grid if row['calls']]
            best = min(eligible, key=lambda r: (r['capped_seconds'], -r['solved'], r['calls']), default=None)
            settings['thresholds'][backend] = best['threshold'] if best else 1e9
    elif args.policy_matrix:
        settings['thresholds'] = {'cpu': 1e9, 'gpu': 1e9}
    atomic_json(tuning, settings)
    progress.update('fit', 1, 1)
    return settings, model


def calibrate_portfolio(args, bank, out, progress, model, delay):
    path = out / 'portfolio_calibration.json'
    labels = out / 'portfolio_training.jsonl'
    local_model = out / 'local_model.txt'
    if path.is_file() and local_model.is_file():
        return json.loads(path.read_text())
    if labels.is_file():
        training = [json.loads(row) for row in labels.read_text().splitlines()]
    else:
        training = []
        samples = out / 'local_collect.tmp'
        for i, pair in enumerate(bank['train'], 1):
            progress.require(args.train_seconds)
            samples.unlink(missing_ok=True)
            native(args, pair, args.train_seconds, delay, 'collect', samples=samples, check='local-cpu')
            if samples.is_file():
                training.extend({**json.loads(line), 'pair_id': pair['id']}
                                for line in samples.read_bytes().splitlines(keepends=True) if line.endswith(b'\n'))
            progress.update('portfolio_labels', i, len(bank['train']), log=i % 10 == 0 or i == len(bank['train']))
        draft = labels.with_suffix('.tmp')
        draft.write_text(''.join(json.dumps(row) + '\n' for row in training))
        draft.replace(labels)
        samples.unlink(missing_ok=True)
    proofs = sum(row['proof'] for row in training)
    if 0 < proofs < len(training):
        fit_model(training, local_model, version='nsi-arc-gate-v1')
    else:
        local_model.write_text('nsi-arc-gate-v1\n-1000000000 0 0 0 0 0 0\n')
    grid = []
    thresholds = (-.5, 0., .1, .5)
    for threshold in thresholds:
        saved = solved = calls = 0
        for pair in bank['validation']:
            progress.require(args.screen_seconds)
            row = native(args, pair, args.screen_seconds, delay, 'dual',
                         model=model, local_model=local_model, threshold=threshold)
            saved += cap(row, args.screen_seconds)
            solved += row['outcome'] in SOLVED
            calls += row.get('checks', 0)
        grid.append(dict(threshold=threshold, seconds=saved, solved=solved, checks=calls))
        progress.update('portfolio_validation', len(grid), len(thresholds))
    best = min(grid, key=lambda row: (row['seconds'], -row['solved'], row['checks']))
    result = dict(threshold=best['threshold'], local_labels=len(training), local_proofs=proofs, validation=grid)
    atomic_json(path, result)
    return result


def evaluate(args, bank, worker, db, model, calibration, phase, timeout, repetitions, progress):
    modes = args.modes
    delay = calibration['delay']
    pairs = bank[phase]
    per_method = len(pairs) * repetitions
    total = per_method * len(modes)
    counts = {mode: dict(done=0, total=per_method, solved=0, timeouts=0) for mode in modes}
    jobs = 0
    for mode, payload in db.execute('SELECT mode,result FROM runs WHERE phase=?', (phase,)):
        outcome = json.loads(payload)['outcome']
        counts[mode]['done'] += 1
        counts[mode]['solved'] += outcome in SOLVED
        counts[mode]['timeouts'] += outcome == 'timeout'
        jobs += 1
    progress.update(phase, jobs, total, counts=counts)
    for repeat in range(repetitions):
        rng = random.Random(f'{args.seed}/{phase}/{repeat}')
        for pair in pairs:
            seen = {}
            before = jobs
            for mode in rng.sample(modes, len(modes)):
                key = (phase, pair['id'], repeat, mode)
                previous = db.execute('SELECT result FROM runs WHERE phase=? AND pair=? AND repeat=? AND mode=?',
                                      key).fetchone()
                if previous:
                    seen[mode] = json.loads(previous[0])
                    continue
                progress.require(timeout)
                progress.update(phase, jobs, total, counts=counts, log=False,
                                active=dict(pair=pair['id'], repeat=repeat + 1, method=mode))
                if mode == 'pathlad':
                    result = pathlad(args.pathlad, args.data / pair['pattern'], args.data / pair['target'], timeout)
                    if result['outcome'] == 'error':
                        raise RuntimeError(f'PathLAD+ failed on {pair}: {result}')
                    if result['seconds'] > timeout:
                        result['outcome'] = 'timeout'
                else:
                    backend, policy = mode.split('_')
                    threshold = calibration['thresholds'].get(backend, 0.)
                    local_model = None
                    if policy == 'dual':
                        threshold = calibration['portfolio']['threshold']
                        local_model = args.out / 'local_model.txt'
                    result = native(args, pair, timeout, delay, policy,
                                    worker=worker if backend == 'gpu' else None,
                                    model=model if policy in ('learned', 'dual') else None,
                                    threshold=threshold, local_model=local_model)
                    if 'checks' in result:
                        result['full_calls'] = result['checks'] - result.get('local_calls', 0)
                        result['full_cuts'] = result['cuts'] - result.get('local_cuts', 0)
                    if result['outcome'] == 'sat' and 'steps' in result:
                        result['fms'] = result['steps']
                    if 'checks' in result:
                        result['censored_counters'] = False
                seen[mode] = result
                if {v['outcome'] for v in seen.values()} >= SOLVED:
                    raise AssertionError(f'SAT/UNSAT disagreement for {pair}: {seen}')
                db.execute('INSERT INTO runs VALUES (?, ?, ?, ?, ?)', (*key, json.dumps(result)))
                db.commit()
                jobs += 1
                counts[mode]['done'] += 1
                counts[mode]['solved'] += result['outcome'] in SOLVED
                counts[mode]['timeouts'] += result['outcome'] == 'timeout'
                progress.update(phase, jobs, total, counts=counts, log=phase == 'long')
            if {v['outcome'] for v in seen.values()} >= SOLVED:
                raise AssertionError(f'SAT/UNSAT disagreement for {pair}: {seen}')
            if phase != 'long' and jobs != before:
                progress.update(phase, jobs, total, counts=counts)


def report(args, bank, db):
    held_out = set(bank['held_out_ids'])
    stats = defaultdict(lambda: dict(outcomes=Counter(), capped_seconds=0.0,
                                     with_counters=0, checks=0, cuts=0))
    times = defaultdict(list)
    paired_rows = defaultdict(list)
    pair_map = {r['id']: r for r in bank['screen'] + bank['long']}
    complete = set(db.execute('SELECT phase,pair,repeat FROM runs GROUP BY phase,pair,repeat '
                              'HAVING COUNT(*)=?', (len(args.modes),)))
    with (args.out / 'records.jsonl').open('w') as stream:
        for phase, pair_id, repeat, mode, payload in db.execute('SELECT * FROM runs ORDER BY phase,pair,repeat,mode'):
            result = json.loads(payload)
            pair = pair_map[pair_id]
            stream.write(json.dumps({**pair, 'phase': phase, 'repeat': repeat, 'mode': mode, **result})+'\n')
            if (phase, pair_id, repeat) not in complete:
                continue
            groups = ['all', pair['family']]
            if pair_id in held_out:
                groups += ['held_out', 'held_out/'+pair['family']]
            timeout = args.screen_seconds if phase == 'screen' else args.long_seconds
            for group in groups:
                if args.policy_matrix:
                    paired_rows[(phase, group)].append(dict(
                        query=pair_id, repeat=repeat, mode=mode, deadline=timeout, **result))
                s = stats[(phase, group, mode)]
                s['outcomes'][result['outcome']] += 1
                elapsed = cap(result, timeout)
                s['capped_seconds'] += elapsed
                times[(phase, group, mode)].append(elapsed)
                if 'checks' in result:
                    s['with_counters'] += 1
                    s['checks'] += result['checks']
                    s['cuts'] += result['cuts']
    output = {}
    for (phase, group, mode), metrics in stats.items():
        metrics['p50_capped_seconds'], metrics['p95_capped_seconds'] = np.quantile(
            times[phase, group, mode], [.5, .95]).tolist()
        output.setdefault(phase, {}).setdefault(group, {})[mode] = metrics
    atomic_json(args.out / 'summary.json', output)
    if args.policy_matrix:
        contrasts = [(arm, 'cpu_base') for arm in args.modes if arm != 'cpu_base']
        contrasts.extend((f'{backend}_learned', f'{backend}_heuristic') for backend in ('cpu', 'gpu'))
        if args.action_portfolio:
            contrasts.extend([('cpu_dual', 'cpu_portfolio'), ('cpu_dual', 'cpu_learned'),
                              ('cpu_portfolio', 'cpu_heuristic')])
        paired = {}
        for (phase, group), rows in paired_rows.items():
            full_bank = group == 'all' and phase == 'screen' and args.screen_per_family == 0
            paired.setdefault(phase, {})[group] = paired_report(
                rows, contrasts, bootstrap=0 if full_bank else 1000)
        atomic_json(args.out / 'paired.json', paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'instances', 'binary', 'pathlad', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    parser.add_argument('--screen-seconds', type=float, default=1.0)
    parser.add_argument('--long-seconds', type=float, default=900.0)
    parser.add_argument('--train-seconds', type=float, default=1.0)
    parser.add_argument('--budget-seconds', type=float)
    parser.add_argument('--long-per-family', type=int, default=16)
    parser.add_argument('--screen-per-family', type=int, default=0,
                        help='0 screens all paper instances; otherwise sample held-out cases')
    parser.add_argument('--screen-repeats', type=int, default=1)
    parser.add_argument('--long-repeats', type=int, default=1)
    parser.add_argument('--arc-rounds', type=int, default=8)
    parser.add_argument('--seed', type=int, default=70191)
    parser.add_argument('--policy-matrix', action='store_true',
                        help='Add the no-check control, validation calibration, and paired reports')
    parser.add_argument('--action-portfolio', action='store_true',
                        help='Add CPU rule and learned choice of local or full arc propagation')
    args = parser.parse_args()
    if args.action_portfolio and not args.policy_matrix:
        parser.error('--action-portfolio requires --policy-matrix')
    args.modes = (*MODES, 'cpu_base') if args.policy_matrix else MODES
    if args.action_portfolio:
        args.modes = (*args.modes, 'cpu_portfolio', 'cpu_dual')
    if args.budget_seconds is not None and (not isfinite(args.budget_seconds) or args.budget_seconds <= 0):
        parser.error('Run budget must be positive and finite')
    if any(not isfinite(v) or v <= 0 for v in (args.screen_seconds, args.long_seconds, args.train_seconds)):
        parser.error('Time limits must be positive and finite')
    if min(args.screen_repeats, args.long_repeats, args.arc_rounds) < 1 or min(
            args.screen_per_family, args.long_per_family) < 0:
        parser.error('Repeat counts and arc rounds must be positive, sample sizes nonnegative')
    for key in ('data', 'instances', 'binary', 'pathlad', 'out'):
        setattr(args, key, getattr(args, key).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.out, args.budget_seconds)
    progress.update('prepare_bank', 0, 1)
    torch.set_num_threads(1)
    worker = ArcWorker(args.data, args.device, args.arc_rounds)
    pairs = [dict(id=i, family=f, pattern=p, target=t)
             for i, (f, p, t) in enumerate(classic_pairs(args.instances, args.data))]
    if len(pairs) != 15396 or len({(r['pattern'], r['target']) for r in pairs}) != len(pairs):
        raise ValueError('Expected the original 15,396 unique Classic pairs')
    verify_classic(args.data, pairs)
    bank = split_bank(pairs, args)
    settings = {k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items() if k != 'budget_seconds'}
    for key in ('binary', 'pathlad', 'instances'):
        settings[key+'_sha256'] = hashlib.sha256(getattr(args, key).read_bytes()).hexdigest()
    # Store a list so manifests round-trip through JSON when resuming.
    settings['modes'] = list(args.modes)
    if not args.action_portfolio:
        del settings['action_portfolio']
    if not args.policy_matrix:
        del settings['modes'], settings['policy_matrix']
    settings['torch'] = torch.__version__
    settings['gpu'] = torch.cuda.get_device_name(worker.device) if worker.device.type == 'cuda' else None
    settings['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    settings['device_mode'] = 'cuda' if worker.device.type == 'cuda' else 'cpu_bridge_smoke_only'
    manifest = args.out / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings or json.loads((args.out/'bank.json').read_text()) != bank:
            raise ValueError('Resume requires the same executable contents and bank')
    else:
        atomic_json(args.out/'bank.json', bank)
        atomic_json(manifest, settings)
    print({key: len(value) for key, value in bank.items()}, flush=True)
    progress.update('prepare_bank', 1, 1)
    with sqlite3.connect(args.out/'runs.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS runs (phase TEXT, pair INTEGER, repeat INTEGER, mode TEXT, '
                   'result TEXT, PRIMARY KEY (phase,pair,repeat,mode))')
        try:
            calibration, model = calibrate(args, bank, args.out, progress, worker)
            calibration.setdefault('thresholds', {})
            if args.action_portfolio:
                calibration['portfolio'] = calibrate_portfolio(args, bank, args.out, progress, model, calibration['delay'])
            evaluate(args, bank, worker, db, model, calibration, 'screen', args.screen_seconds,
                     args.screen_repeats, progress)
            evaluate(args, bank, worker, db, model, calibration, 'long', args.long_seconds,
                     args.long_repeats, progress)
        except BudgetExhausted:
            status = 'budget_exhausted'
        except Exception:
            progress.write('failed')
            raise
        else:
            status = 'completed'
        finally:
            report(args, bank, db)
    progress.write(status)


if __name__ == '__main__':
    main()
