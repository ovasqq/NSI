"""Train and time proof-only fragment selection on a fixed target graph."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from data.loaders import load
from experiments.benchmark_branch_guide import store_rows
from experiments.benchmark_cpu_search import fingerprint
from experiments.benchmark_pathlad_classic import verify
from experiments.check_policy_report import paired_report, proof_step_report
from models.fragment_portfolio import freeze, freeze_pointer, train_gate, train_model, train_pointer
from queries.random_walk import generate_query_set
from search.enumerate import SearchSpace
from search.fragment_portfolio import (FAMILIES, action_features, direct_hall, gate_features, menu,
                                       pointer_features, priority, remaining_domains, target_ids, verify_action)
from search.graph import Graph
from search.nlf_index import NLFIndex
from search.pruning import ResidualPruner, check_fragment
from search.residual_proofs import ProofCache
from search.selected_checks import ProofSelector
from search.selector_dfs import search


SPLITS = ('train', 'validation', 'test')
MODES = ('off', *FAMILIES, 'legacy', 'rule', 'rule-ancestor', 'rule-event', 'direct-hall',
         'structure', 'fixed', 'fixed-cache', 'fixed-raw', 'gated', 'gated-cache', 'gated-small')
POINTER_MODES = ('pointer', 'pointer-fixed')


@dataclass(frozen=True, slots=True)
class Case:
    query: Graph
    key: str
    group: str


def banks(graph, args):
    seen = set()
    owners = {}
    rng = Random(args.seed)
    for split_id, split in enumerate(SPLITS):
        sizes = args.test_sizes if split == 'test' and args.test_sizes else args.sizes
        for n in sizes:
            count = getattr(args, split)
            seed = args.seed * 100003 + split_id * 1009 + n
            pool = generate_query_set(graph, n, 'dense', count * 2 + 12, seed, max_attempts=30000)
            for group in ('walk', 'edited'):
                selected = 0
                for item in pool:
                    q = item.graph
                    original = fingerprint(q)
                    if owners.setdefault(original, split) != split:
                        continue
                    edges = set(q.edges())
                    if group == 'edited':
                        missing = [edge for edge in combinations(range(n), 2) if edge not in edges]
                        if len(missing) < args.edit_edges:
                            continue
                        edges.update(rng.sample(missing, args.edit_edges))
                        q = Graph.from_edges(n, sorted(edges), q.labels)
                    key = fingerprint(q)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield split, Case(q, key, f'{n}/{group}')
                    selected += 1
                    if selected == count:
                        break
                if selected != count:
                    raise ValueError(f'Insufficient distinct cases for {split}/{n}/{group}')


def prepare(case, index):
    return SearchSpace(case.query, index.graph, index.filter(case.query), range(case.query.n))


def search_limits(space, args, *, audit=False):
    return dict(seconds=args.seconds, step_limit=args.steps, delay=args.delay,
                depths=(0, max(0, space.q.n - 4)), include_frontier=True,
                keep_continuations=audit, max_probes=args.probes)


def shrink_proof(space, domains, scope, budget):
    """Measure how far a verified scope can be shrunk by greedy deletions."""
    if len(scope) > 9:
        return scope
    current = tuple(scope)
    for u in sorted(scope, key=lambda u: (-len(domains[u]), u)):
        subset = tuple(v for v in current if v != u)
        if len(subset) >= 2 and check_fragment(space, domains, subset, budget) is False:
            current = subset
    return current


def audit_case(space, case, args, pointer_rows=None):
    probes = []
    search(space, policy=lambda probe: probes.append(probe) or False, **search_limits(space, args, audit=True))
    rows = []
    pruner = ResidualPruner(space, 'forward')
    for number, probe in enumerate(probes):
        domains = remaining_domains(probe, True)
        started = perf_counter()
        actions = menu(space, domains, probe)
        menu_us = 1e6 * (perf_counter() - started)
        gate = gate_features(space, probe, domains)
        measured = []
        for action in actions:
            tick = perf_counter()
            verdict, scope = verify_action(space, pruner, domains, action, args.check_steps)
            measured.append((action, verdict, scope, 1e6 * (perf_counter() - tick)))
        proofs = [r for r in measured if r[1] == 'proof']
        saved_us, tail_steps, narrowed, core = 0., None, 0, None
        if proofs:
            tail = search(space, seconds=args.replay_seconds, step_limit=args.replay_steps,
                          continuation=probe.continuation)
            if tail['outcome'] == 'sat':
                raise AssertionError('A verified proof contradicts the exact continuation')
            saved_us = 1e6 * min(tail['seconds'], args.replay_seconds)
            tail_steps = tail['steps']
            best_action, _, scope, _ = min(proofs, key=lambda r: r[3])
            core = len(shrink_proof(space, domains, scope, args.check_steps))
            narrowed = len(scope) - core
            original, _ = verify_action(space, pruner, probe.domains, best_action, args.check_steps)
            suffix_only = original != 'proof'
        else:
            suffix_only = False
        if pointer_rows is not None:
            teacher = ()
            for action, _, scope, cost in sorted(proofs, key=lambda r: (len(r[2]), r[3])):
                if len(scope) <= 8 and saved_us > cost and (
                        action.family == 'fragment' or check_fragment(space, domains, scope, args.check_steps) is False):
                    teacher = shrink_proof(space, domains, scope, args.check_steps)
                    break
            vertices, nodes, ids = pointer_features(space, domains, probe, True)
            pointer_rows.append(dict(query=case.key, probe=number, vertices=vertices, nodes=nodes, ids=ids, scope=teacher))
        for action, verdict, scope, check_us in measured:
            rows.append(dict(query=case.key, group=case.group, probe=number, depth=probe.depth,
                             family=action.family, scope=action.vertices, work=action.work,
                             verdict=verdict, check_us=check_us, menu_us=menu_us,
                             saved_us=saved_us if verdict == 'proof' else 0., tail_steps=tail_steps,
                             features=action_features(space, domains, probe, action), gate=gate,
                             ids=target_ids(domains, action.vertices), priority=priority(action)[0],
                             frontier_removed=len(probe.domains[probe.frontier_vertex]) - len(probe.frontier),
                             core=core, shrink=narrowed, suffix_only=suffix_only))
    return rows


def groups(rows):
    by_state = defaultdict(list)
    for r in rows:
        by_state[r['query'], r['probe']].append(r)
    return list(by_state.values())


def gain(row):
    return row['saved_us'] - row['check_us']


def scores_for(score, rows, fixed):
    x = np.asarray([r['features'] for r in rows], dtype=np.float32)
    ids = np.asarray([r['ids'] for r in rows]) if fixed else None
    return score(x, ids)[:, 0]


def calibrate(score, rows, fixed):
    choices = []
    for state in groups(rows):
        scores = scores_for(score, state, fixed)
        top = int(scores.argmax())
        choices.append((float(scores[top]), state[top]))
    thresholds = (-.2, 0., .15, .4, .8, float('inf'))
    table = [dict(threshold=None if not isfinite(t) else t,
                  calls=sum(score > t for score, _ in choices),
                  saved_us=sum(gain(row) - 30. for score, row in choices if score > t)) for t in thresholds]
    best = max(table, key=lambda row: (row['saved_us'], -row['calls']))
    return float('inf') if best['threshold'] is None else best['threshold'], table


def gate_rows(rows, fixed_model):
    score, threshold, fixed = fixed_model
    result = []
    for state in groups(rows):
        values = scores_for(score, state, fixed)
        top = int(values.argmax())
        saving = gain(state[top]) if values[top] > threshold else 0.
        result.append((state[0]['gate'], saving - state[0]['menu_us'] - 80.))
    return result


def propose_scope(space, domains, probe, model, fixed):
    vertices, nodes, ids = pointer_features(space, domains, probe, fixed)
    score, picks = model(nodes, ids)
    return score, tuple(sorted(vertices[i] for i in picks))


def calibrate_pointer(cases, index, args, model, fixed):
    measured = []
    for case in cases:
        space = prepare(case, index)
        probes = []
        search(space, policy=lambda p: probes.append(p) or False, **search_limits(space, args, audit=True))
        for probe in probes:
            domains = remaining_domains(probe, True)
            score, scope = propose_scope(space, domains, probe, model, fixed)
            started = perf_counter()
            proof = check_fragment(space, domains, scope, args.check_steps) is False
            cost = 1e6 * (perf_counter() - started)
            saved = 0.
            if proof:
                tail = search(space, seconds=args.replay_seconds, step_limit=args.replay_steps,
                              continuation=probe.continuation)
                if tail['outcome'] == 'sat':
                    raise AssertionError('Pointer proof contradicts exact continuation')
                saved = 1e6 * min(tail['seconds'], args.replay_seconds)
            measured.append((score, saved - cost, proof))
    grid = (-3., -2., -1., 0., 1., float('inf'))
    table = [dict(threshold=t if isfinite(t) else None, calls=sum(s > t for s, _, _ in measured),
                  proofs=sum(s > t and proof for s, _, proof in measured),
                  saved_us=sum(g for s, g, _ in measured if s > t)) for t in grid]
    best = max(table, key=lambda r: (r['saved_us'], -r['calls']))
    return float('inf') if best['threshold'] is None else best['threshold'], table


def diagnostics(rows, models):
    states = groups(rows)
    cut_states = [[r for r in state if r['verdict'] == 'proof'] for state in states]
    official = [min(proofs, key=lambda r: r['check_us']) for proofs in cut_states if proofs]
    results = {}
    for family in FAMILIES:
        relevant = [r for r in rows if r['family'] == family]
        results[family] = dict(candidates=len(relevant), proofs=sum(r['verdict'] == 'proof' for r in relevant),
                               proof_states=sum(any(r['family'] == family for r in p) for p in cut_states),
                               median_us=float(np.median([r['check_us'] for r in relevant])) if relevant else None)
    controls = {'rule': [min(state, key=lambda r: (r['priority'], r['work'])) for state in states],
                'oracle': [max(state, key=gain) for state in states if max(map(gain, state)) > 0]}
    for mode, (score, threshold, fixed) in models.items():
        selected = []
        for state in states:
            values = scores_for(score, state, fixed)
            top = int(values.argmax())
            if values[top] > threshold:
                selected.append(state[top])
        controls[mode] = selected
    return dict(states=len(states), proofs=len(official), suffix_only=sum(r['suffix_only'] for r in official),
                shrunk=sum(r['shrink'] > 0 for r in official), families=results,
                policies={k: dict(calls=len(v), proofs=sum(r['verdict'] == 'proof' for r in v),
                                  saved_ms=sum(gain(r) for r in v) / 1000) for k, v in controls.items()})


class Policy:
    def __init__(self, space, mode, args, learned=None, gate=None, pointer=None):
        self.space, self.mode, self.args = space, mode, args
        self.pruner = ResidualPruner(space, 'forward')
        self.cache = ProofCache() if mode in ('fixed-cache', 'gated-cache', 'gated-small') else None
        self.legacy = ProofSelector(space, grace=0, watch=True, work_limit=4096) if mode == 'legacy' else None
        self.learned = learned
        self.gate = gate
        self.pointer = pointer
        self.stats = Counter()
        self.started = perf_counter()

    def __call__(self, probe):
        started = perf_counter()
        self.stats['considered'] += 1
        cut = self.try_proof(probe)
        self.stats['policy_seconds'] += perf_counter() - started
        return cut

    def try_proof(self, probe):
        if self.legacy is not None:
            self.stats['checks'] += 1
            proof = self.legacy.check(probe.domains, probe.parent_domains, probe.step, self.started)
            self.stats['cuts'] += proof is not None
            return proof is not None
        domains = remaining_domains(probe, self.mode != 'rule-ancestor')
        if self.cache is not None and self.cache.conflict(domains) is not None:
            self.stats['cache_hits'] += 1
            self.stats['cuts'] += 1
            return True
        if self.mode == 'rule-event' and probe.branch_returns < 2:
            return False
        if self.mode == 'direct-hall':
            tick = perf_counter()
            scope = direct_hall(self.space, domains)
            self.stats['check_seconds'] += perf_counter() - tick
            self.stats['checks'] += 1
            self.stats['cuts'] += scope is not None
            return scope is not None
        if self.pointer is not None:
            model, threshold, fixed = self.pointer
            if threshold == float('inf'):
                return False
            score, scope = propose_scope(self.space, domains, probe, model, fixed)
            if score <= threshold:
                return False
            tick = perf_counter()
            verdict = check_fragment(self.space, domains, scope, self.args.check_steps)
            self.stats['check_seconds'] += perf_counter() - tick
            self.stats['checks'] += 1
            self.stats['cuts'] += verdict is False
            self.stats['unknown_checks'] += verdict is None
            return verdict is False
        if self.gate is not None:
            predictor, threshold = self.gate
            if predictor(gate_features(self.space, probe, domains)) <= threshold:
                self.stats['gate_skips'] += 1
                return False
        if self.learned is not None and self.learned[1] == float('inf'):
            return False
        actions = menu(self.space, domains, probe)
        self.stats['menus'] += 1
        if self.mode in FAMILIES:
            actions = [a for a in actions if a.family == self.mode]
        if not actions:
            return False
        if self.learned is None:
            best = min(actions, key=priority)
        else:
            score, margin, fixed = self.learned
            x = np.asarray([action_features(self.space, domains, probe, a) for a in actions], dtype=np.float32)
            ids = np.asarray([target_ids(domains, a.vertices) for a in actions]) if fixed else None
            values = score(x, ids)[:, 0]
            top = int(values.argmax())
            if values[top] <= margin:
                return False
            best = actions[top]
        tick = perf_counter()
        verdict, scope = verify_action(self.space, self.pruner, domains, best, self.args.check_steps)
        self.stats['check_seconds'] += perf_counter() - tick
        self.stats['checks'] += 1
        self.stats['unknown_checks'] += verdict == 'unknown'
        if verdict != 'proof':
            return False
        if self.cache is not None:
            if self.mode == 'gated-small':
                scope = shrink_proof(self.space, domains, scope, self.args.check_steps)
            self.cache.add_fragment(scope, domains)
        self.stats['cuts'] += 1
        return True


def online(cases, index, args, models, gate, pointers):
    rng = Random(args.seed)
    gated_modes = ('gated', 'gated-cache', 'gated-small')
    mode_models = models | {mode: models['fixed'] for mode in ('fixed-cache', *gated_modes)} | {
                            'fixed-raw': (models['fixed'][0], -float('inf'), True)}
    for case in cases:
        space = prepare(case, index)
        for repeat in range(args.repeats):
            modes = list(args.modes)
            rng.shuffle(modes)
            outcomes = set()
            for mode in modes:
                limits = search_limits(space, args)
                started = perf_counter()
                policy = None if mode == 'off' else Policy(space, mode, args, mode_models.get(mode),
                                                            gate if mode in gated_modes else None, pointers.get(mode))
                result = search(space, policy=policy, **limits)
                elapsed = perf_counter() - started
                outcomes.add(result['outcome'])
                embedding = result.pop('embedding')
                if result['outcome'] == 'sat':
                    verify(space.q, space.g, (), (), embedding)
                    if any(v not in space.cand_set[u] for u, v in enumerate(embedding)):
                        raise AssertionError('Invalid embedding labels or initial domains')
                if result['outcome'] == 'unsat' and case.group.endswith('/walk'):
                    raise AssertionError('A sampled subgraph has a known embedding')
                if elapsed > args.seconds and result['outcome'] in ('sat', 'unsat'):
                    result.update(outcome='timeout', fms=None)
                counters = dict(policy.stats) if policy else {}
                yield (dict(query=case.key, group=case.group, mode=mode, repeat=repeat,
                            deadline=args.seconds) | result | {'seconds': elapsed} | counters)
            if {'sat', 'unsat'} <= outcomes:
                raise AssertionError(f'Conflicting exact verdicts for {case.key}')


def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    graph = load(args.graph)
    index = NLFIndex(graph)
    cases = {s: [] for s in SPLITS}
    for split, case in banks(graph, args):
        cases[split].append(case)
    settings = dict(**vars(args), target_fingerprint=fingerprint(graph), target_vertices=graph.n,
                    target_edges=graph.m, banks={s: dict(Counter(c.group for c in cases[s])) for s in SPLITS})
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=2, default=str) + '\n')
    audited = {}
    pointer_data = {s: [] for s in SPLITS[:2]} if set(POINTER_MODES) & set(args.modes) else {}
    for split in SPLITS:
        audited[split] = [r for case in cases[split]
                          for r in audit_case(prepare(case, index), case, args, pointer_data.get(split))]
        store_rows(args.out / f'{split}-audit.jsonl.gz', audited[split])
        print(split, len(audited[split]), 'checks,', sum(r['verdict'] == 'proof' for r in audited[split]), 'proofs', flush=True)
    if not audited['train'] or not audited['validation']:
        raise ValueError('Need train and validation decisions. Increase the number of queries or reduce the delay.')

    models, training = {}, {}
    for name, n in [('structure', None), ('fixed', graph.n)]:
        model, trace = train_model(audited['train'], audited['validation'], n, args.epochs, args.seed)
        scorer = freeze(model)
        threshold, calibration = calibrate(scorer, audited['validation'], n is not None)
        training[name] = dict(validation_loss=trace, calibration=calibration,
                              threshold=threshold if isfinite(threshold) else None)
        models[name] = scorer, threshold, n is not None
        torch.save(dict(graph=args.graph, target_fingerprint=settings['target_fingerprint'],
                        target_n=n, model=model.state_dict(), threshold=threshold), args.out / f'{name}.pt')
    train_states = gate_rows(audited['train'], models['fixed'])
    validation_states = gate_rows(audited['validation'], models['fixed'])
    predict, gate_model = train_gate(train_states, validation_states, args.seed)
    scored = [(predict(x), y) for x, y in validation_states]
    thresholds = (-float('inf'), -.5, -.2, 0., .2, .5, float('inf'))
    threshold = max(thresholds, key=lambda t: (sum(y for x, y in scored if x > t), t))
    gate = predict, threshold
    training['gate'] = dict(threshold=threshold if isfinite(threshold) else str(threshold),
                            validation_calls=sum(x > threshold for x, _ in scored))
    torch.save(dict(gate_model, threshold=threshold), args.out / 'gate.pt')
    pointers = {}
    for name in POINTER_MODES:
        if name not in args.modes:
            continue
        fixed = name == 'pointer-fixed'
        model, trace = train_pointer(pointer_data['train'], pointer_data['validation'], graph.n if fixed else None,
                                     args.seed, args.epochs)
        rank = freeze_pointer(model)
        threshold, calibration = calibrate_pointer(cases['validation'], index, args, rank, fixed)
        pointers[name] = rank, threshold, fixed
        training[name] = dict(trace=trace, calibration=calibration,
                              training_positive=sum(bool(r['scope']) for r in pointer_data['train']),
                              training_states=len(pointer_data['train']), threshold=threshold if isfinite(threshold) else None)
        torch.save(dict(model=model.state_dict(), target_fingerprint=settings['target_fingerprint'],
                        target_n=graph.n if fixed else None, threshold=threshold), args.out / f'{name}.pt')
    for split, rows in pointer_data.items():
        store_rows(args.out / f'{split}-pointer.jsonl.gz', rows)
    (args.out / 'training.json').write_text(json.dumps(training, indent=2) + '\n')
    offline = {s: diagnostics(audited[s], models) for s in SPLITS}
    (args.out / 'offline.json').write_text(json.dumps(offline, indent=2) + '\n')

    trials = list(online(cases['test'], index, args, models, gate, pointers))
    store_rows(args.out / 'records.jsonl.gz', trials)
    step_metrics = proof_step_report(trials, args.steps)
    (args.out / 'fms.json').write_text(json.dumps(step_metrics, indent=2) + '\n')
    contrasts = [(mode, 'off') for mode in args.modes if mode != 'off']
    contrasts.extend((mode, 'rule') for mode in ('fixed', 'structure', 'fixed-cache') if mode in args.modes and 'rule' in args.modes)
    result = paired_report(trials, contrasts)
    for mode, metrics in result['modes'].items():
        for key in ('considered', 'menus', 'gate_skips', 'checks', 'cuts', 'unknown_checks', 'cache_hits',
                    'policy_seconds', 'check_seconds'):
            metrics[key] = sum(r.get(key, 0) for r in trials if r['mode'] == mode)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', choices=('hamster', 'wikics'), default='wikics')
    parser.add_argument('--sizes', type=int, nargs='+', default=(24, 32, 40))
    parser.add_argument('--test-sizes', type=int, nargs='+')
    parser.add_argument('--modes', nargs='+', choices=(*MODES, *POINTER_MODES), default=MODES)
    parser.add_argument('--out', type=Path, required=True)
    for name, value in dict(train=22, validation=8, test=10, seed=70819, delay=16, probes=14,
                            steps=12000, check_steps=320, replay_steps=1200, repeats=2,
                            epochs=18, edit_edges=2).items():
        parser.add_argument(f'--{name.replace("_", "-")}', type=int, default=value)
    parser.add_argument('--seconds', type=float, default=.16)
    parser.add_argument('--replay-seconds', type=float, default=.012)
    args = parser.parse_args()
    if (min(args.train, args.validation, args.test, args.probes, args.steps, args.check_steps, args.replay_steps,
            args.repeats, args.epochs, args.edit_edges) <= 0 or min((*args.sizes, *(args.test_sizes or []))) < 2
            or args.delay < 0 or args.seed < 0 or min(args.seconds, args.replay_seconds) <= 0):
        parser.error('Use positive budgets, query sizes and counts')
    if 'off' not in args.modes or len(set(args.modes)) != len(args.modes):
        parser.error('Select distinct modes and include off')
    run(args)


if __name__ == '__main__':
    main()
