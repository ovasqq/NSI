"""Measure exact checks and the cascade from shared dynamic-DFS states."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from data.dblp import load_dblp_proxy15
from data.loaders import LOADERS, load
from experiments.gpu_selector import Policy
from queries.storage import load_query_set
from search.dynamic_dfs import dynamic_search
from search.enumerate import SearchSpace
from search.gpu_fragments import FragmentCheck
from search.joint_checks import CHECK_ACTIONS, run_check
from search.nlf_index import NLFIndex
from search.order import gql_order
from search.pruning import ResidualPruner


TENSOR_ACTIONS = ('star', 'injective_star', 'triangle', 'triple', 'subset')
ACTIONS = ('forest', 'edge', 'arc', 'matching', 'lad', 'triangle_join', 'fragment',
           *TENSOR_ACTIONS, 'cascade')
ONLINE = ('skip', 'arc', 'cascade')


def apply_check(pruner, domains, action, budget, stage_seconds=None):
    frame = SimpleNamespace(domains=domains, matching=None, arc_consistent=False)
    stats = Counter()
    start = perf_counter()
    reason = run_check(pruner, frame, action, budget=budget, stats=stats,
                       stage_seconds=stage_seconds)
    return frame.domains, reason, perf_counter() - start, stats['unknown_' + action]


def search_trial(space, pruner, setup_seconds, args, action, policies):
    counts = Counter()

    def policy(_space, domains, _anchor, _stats):
        reduced, reason, elapsed, unknown = apply_check(pruner, domains, action, args.fragment_budget)
        counts.update(calls=1, check_seconds=elapsed, unknown=unknown)
        if reason is not None:
            counts.update({f'proof_{reason}': 1})
            return True
        if reduced is not domains:
            domains.update(reduced)
        return False

    policy.min_size = 2
    selected_policy = policies.get(action, policy) if action != 'skip' else None
    bounds = SimpleNamespace(budget=args.steps, seconds=max(0., args.seconds - setup_seconds))
    result = dynamic_search(space, bounds, False, policy=selected_policy)
    result['seconds'] += setup_seconds
    if result['first_match_seconds'] is not None:
        result['first_match_seconds'] += setup_seconds
    return dict(action=action, setup_seconds=setup_seconds, **result, **counts)


def sample_states(space, args, rng):
    seen, samples = Counter(), defaultdict(list)

    def observe(domains, depth, step):
        seen[depth] += 1
        pool = samples[depth]
        if len(pool) < args.samples:
            pool.append((step, domains))
        else:
            slot = rng.randrange(seen[depth])
            if slot < args.samples:
                pool[slot] = (step, domains)

    bounds = SimpleNamespace(budget=args.steps, seconds=args.seconds)
    trace = dynamic_search(space, bounds, False, observe=observe)
    return trace, seen, samples


def replay(space, limits, domains, spent=0.):
    if spent >= limits.seconds:
        return ('timeout', 0, 0.)
    bounds = SimpleNamespace(budget=limits.budget, seconds=limits.seconds - spent)
    result = dynamic_search(space, bounds, False, initial_domains=domains)
    return result['outcome'], result['steps'], result['seconds']


def width_band(width):
    for upper in (1, 4, 16, 64, 256, 1024):
        if width <= upper:
            return f'<={upper}'
    return '>1024'


def audit_state(space, pruner, args, rng, domains, fields, policies):
    limits = SimpleNamespace(budget=args.replay_steps, seconds=args.replay_seconds)
    base_outcome, base_steps, base_seconds = replay(space, limits, domains)
    outcomes = {}
    stages = []
    for action in rng.sample(args.actions, len(args.actions)):
        times = {} if action == 'cascade' else None
        if action in policies:
            stats = Counter()
            tick = perf_counter()
            proof = action if policies[action](space, domains, None, stats) else None
            reduced, elapsed = domains, perf_counter() - tick
            unknown, called = stats['unknown'], bool(stats['checker_calls'])
        else:
            reduced, proof, elapsed, unknown = apply_check(pruner, domains, action, args.fragment_budget, times)
            called = True
        if times is not None:
            stages.extend(dict(fields, stage=stage, seconds=seconds, proof=proof == stage)
                          for stage, seconds in times.items())
        if proof:
            outcome, steps, continuation = 'unsat', 0, 0.
        elif (elapsed + base_seconds < limits.seconds and base_outcome != 'timeout'
              and reduced == domains):
            outcome, steps, continuation = base_outcome, base_steps, base_seconds
        else:
            outcome, steps, continuation = replay(space, limits, reduced, elapsed)
        outcomes[action] = dict(fields, action=action, proof=proof, unknown=unknown, called=called,
                                outcome=outcome, steps=steps, check_seconds=elapsed,
                                domain_values_removed=(fields['domains_sum'] - sum(map(len, reduced.values()))),
                                continuation_seconds=continuation)
    finished = ({base_outcome} | {r['outcome'] for r in outcomes.values()}) & {'sat', 'unsat'}
    if len(finished) > 1:
        raise AssertionError(f'Conflicting SAT and UNSAT results at {fields}')
    standalone_proofs = sum(bool(r['proof']) for action, r in outcomes.items()
                            if action not in ('both', 'cascade'))
    for action, row in outcomes.items():
        paired = base_outcome == row['outcome'] and base_outcome in finished
        lower_bound = bool(row['proof']) and base_outcome not in finished
        comparable = paired or lower_bound
        row.update(baseline_outcome=base_outcome, baseline_steps=base_steps,
                   baseline_seconds=base_seconds, paired=paired,
                   lower_bound=lower_bound, sole_proof=bool(row['proof']) and standalone_proofs == 1
                   and action not in ('both', 'cascade'),
                   saved_steps=base_steps - row['steps'] if comparable else None,
                   net_seconds=base_seconds - row['continuation_seconds']
                   - row['check_seconds'] if comparable else None)
    return list(outcomes.values()), stages


def write_groups(path, rows, group_fields, summarize):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    with path.open('w', newline='') as stream:
        writer = None
        for key, group in sorted(groups.items()):
            row = dict(zip(group_fields, key, strict=True), **summarize(group))
            if writer is None:
                writer = csv.DictWriter(stream, row.keys())
                writer.writeheader()
            writer.writerow(row)


def summarize_checks(rows):
    seconds = [r['net_seconds'] for r in rows if r['paired']]
    steps = [r['saved_steps'] for r in rows if r['paired']]
    bounds = [r for r in rows if r['lower_bound']]
    return dict(attempts=len(rows), calls=sum(r['called'] for r in rows),
                direct_proofs=sum(bool(r['proof']) for r in rows),
                sole_standalone_proofs=sum(r['sole_proof'] for r in rows),
                budget_unknowns=sum(r['unknown'] for r in rows), paired=len(steps),
                paired_wins=sum(s > 0 for s in seconds),
                paired_steps_improved=sum(s > 0 for s in steps),
                max_paired_steps_saved=max(steps) if steps else None,
                states_with_domain_reduction=sum(r['domain_values_removed'] > 0 for r in rows),
                median_check_us=1e6 * median(r['check_seconds'] for r in rows),
                median_saved_steps=median(steps) if steps else None,
                median_net_us=1e6 * median(seconds) if seconds else None,
                censored_direct_proofs=len(bounds),
                censored_observed_steps=sum(r['saved_steps'] for r in bounds),
                censored_known_wins=sum(r['net_seconds'] > 0 for r in bounds))


def summarize_stages(rows):
    return dict(calls=len(rows), first_proofs=sum(r['proof'] for r in rows),
                median_us=1e6 * median(r['seconds'] for r in rows),
                total_seconds=sum(r['seconds'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', choices=(*LOADERS, 'dblp_proxy15', 'nell_planetoid'), required=True)
    parser.add_argument('--query-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sizes', nargs='+', type=int, default=(32,))
    parser.add_argument('--actions', nargs='+', choices=(*CHECK_ACTIONS[1:], *TENSOR_ACTIONS), default=ACTIONS)
    parser.add_argument('--online-actions', nargs='+', choices=(*CHECK_ACTIONS, *TENSOR_ACTIONS), default=ONLINE,
                        help='Checks to run on whole queries under one common budget')
    parser.add_argument('--fragment-device', default='cpu')
    parser.add_argument('--seconds', type=float, default=1.)
    parser.add_argument('--replay-seconds', type=float, default=.05)
    for name, default in dict(queries=8, offset=0, samples=2, steps=30_000,
                              replay_steps=2_000, fragment_budget=256, work_budget=4096, seed=19).items():
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=default)
    args = parser.parse_args()
    if (min(args.queries, args.samples, args.steps, args.replay_steps, args.fragment_budget, args.work_budget) < 1
            or args.offset < 0 or min(args.sizes) < 3 or len(set(args.sizes)) != len(args.sizes)
            or len(set(args.actions)) != len(args.actions) or len(set(args.online_actions)) != len(args.online_actions)
            or any(t <= 0 or not isfinite(t) for t in (args.seconds, args.replay_seconds))):
        parser.error('invalid count, query range, or budget')
    items = []
    for size in args.sizes:
        for density in ('dense', 'sparse'):
            path = args.query_dir / f'size{size}_{density}.json'
            queries, meta = load_query_set(path)
            end = args.offset + args.queries
            if meta.get('graph') != args.graph or len(queries) < end:
                parser.error(f'wrong graph or insufficient queries in {path}')
            items.extend((size, density, i, queries[i].graph) for i in range(args.offset, end))
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error('output directory must be empty')
    graph = load_dblp_proxy15() if args.graph == 'dblp_proxy15' else load(args.graph)
    index = NLFIndex(graph)
    torch.set_num_threads(1)
    policies = {}
    selected_actions = set(args.actions) | set(args.online_actions)
    if selected_actions.intersection(TENSOR_ACTIONS):
        checker = FragmentCheck(graph, args.fragment_device, args.work_budget, batch_size=1)
        config = SimpleNamespace(proposals=12, decision_events=False)
        policies = {action: Policy(action, checker, config, 1.)
                    for action in TENSOR_ACTIONS if action in selected_actions}
    rng = Random(args.seed)
    rows, stages = [], []
    (args.out / 'protocol.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    with ((args.out / 'states.jsonl').open('w', buffering=1) as states,
          (args.out / 'queries.jsonl').open('w', buffering=1) as trials):
        for size, density, identifier, query in items:
            tick = perf_counter()
            candidates = index.filter(query)
            space = SearchSpace(query, graph, candidates, gql_order(query, candidates))
            setup = perf_counter() - tick
            key = dict(size=size, density=density, query=identifier)
            pruner = ResidualPruner(space, 'forward')
            for action in rng.sample(args.online_actions, len(args.online_actions)):
                result = search_trial(space, pruner, setup, args, action, policies)
                print(json.dumps(dict(key, **result)), file=trials)
            trace, seen, samples = sample_states(space, args, rng)
            print(json.dumps(dict(key, action='trace', eligible_by_depth=seen, **trace)), file=trials)
            for depth, pool in sorted(samples.items()):
                for step, domains in pool:
                    widths = sorted(map(len, domains.values()))
                    fields = dict(key, depth=depth, entry_step=step, residual=len(domains),
                                  domains_min=widths[0], domains_median=median(widths),
                                  domains_max=widths[-1], domains_sum=sum(widths),
                                  width_band=width_band(widths[-1]), eligible=seen[depth], sampled=len(pool))
                    checks, stage_times = audit_state(space, pruner, args, rng, domains, fields, policies)
                    rows.extend(checks)
                    stages.extend(stage_times)
                    print(json.dumps(dict(fields, checks=checks, cascade_stages=stage_times)), file=states)
            print(f'{size} {density} #{identifier}: {sum(map(len, samples.values()))} states', flush=True)
    write_groups(args.out / 'by_depth.csv', rows, ('action', 'depth'), summarize_checks)
    write_groups(args.out / 'by_depth_width.csv', rows,
                 ('action', 'size', 'density', 'depth', 'width_band'), summarize_checks)
    write_groups(args.out / 'cascade_stages.csv', stages,
                 ('stage', 'depth', 'width_band'), summarize_stages)


if __name__ == '__main__':
    main()
