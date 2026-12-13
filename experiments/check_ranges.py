"""Select check ranges on calibration queries and score them on held-out queries."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median


WIDTH_LIMITS = {
    'domains_max': (0, 16, 64, 256, 1024, 4096, None),
    'domains_median': (0, 1, 4, 16, 64, 256, None),
}
FINISHED = {'sat', 'unsat'}


def query_key(row):
    return row['size'], row['density'], row['query']


def partition(states, calibration_per_group):
    groups = defaultdict(set)
    for row in states:
        size, density, index = query_key(row)
        groups[size, density].add(index)
    if not groups or any(len(indices) <= calibration_per_group for indices in groups.values()):
        raise ValueError('each size and density needs both calibration and held-out queries')
    calibration = {(size, density, index) for (size, density), indices in groups.items()
                   for index in sorted(indices)[:calibration_per_group]}
    return calibration


def local_gain(row, horizon):
    """Time saved for the bounded replay, treating an unresolved replay as a full budget."""
    base = min(row['baseline_seconds'], horizon) if row['baseline_outcome'] in FINISHED else horizon
    checked = (min(row['check_seconds'] + row['continuation_seconds'], horizon)
               if row['outcome'] in FINISHED else horizon)
    return base - checked


def intervals(boundaries):
    for lower, upper in combinations(boundaries, 2):
        yield lower, upper


def contains(row, box):
    low_depth, high_depth, width, low_width, high_width = box
    return (low_depth < row['depth'] <= high_depth and low_width < row[width]
            and (high_width is None or row[width] <= high_width))


def score(entries, query_counts, box, horizon):
    gain_by_query = defaultdict(float)
    measured = Counter()
    for row in entries:
        if not contains(row, box):
            continue
        key = query_key(row)
        gain_by_query[key] += local_gain(row, horizon) / query_counts[key]
        measured['states'] += 1
        measured['calls'] += row['called']
        measured['proofs'] += bool(row['proof'])
        measured['exact_proofs'] += bool(row['proof']) and row['baseline_outcome'] == 'unsat'
        measured['censored_proofs'] += row['lower_bound']
        measured['solved_with_check_only'] += (row['baseline_outcome'] not in FINISHED
                                               and row['outcome'] in FINISHED
                                               and row['check_seconds'] + row['continuation_seconds'] < horizon)
        measured['solved_with_dfs_only'] += (row['baseline_outcome'] in FINISHED and row['baseline_seconds'] < horizon and
                                             (row['outcome'] not in FINISHED or
                                              row['check_seconds'] + row['continuation_seconds'] >= horizon))
    measured.update(queries=len(gain_by_query), positive_queries=sum(x > 0 for x in gain_by_query.values()),
                    mean_gain_us=1e6 * sum(gain_by_query.values()) / len(query_counts))
    return measured


def rank_ranges(rows, calibration, args, horizon):
    by_action = defaultdict(list)
    counts = Counter(query_key(row) for row in rows)
    for state in rows:
        for check in state['checks']:
            by_action[check['action']].append(check)
    deepest = max(state['depth'] for state in rows)
    depths = (*range(0, deepest, 8), deepest)
    boxes = [(d0, d1, width, w0, w1)
             for d0, d1 in intervals(depths)
             for width, bounds in WIDTH_LIMITS.items() for w0, w1 in intervals(bounds)]
    fit_counts = {key: n for key, n in counts.items() if key in calibration}
    test_counts = {key: n for key, n in counts.items() if key not in calibration}
    for action, entries in sorted(by_action.items()):
        fit = [row for row in entries if query_key(row) in calibration]
        test = [row for row in entries if query_key(row) not in calibration]
        best = None
        for box in boxes:
            stats = score(fit, fit_counts, box, horizon)
            if passes(stats, args) and (best is None or stats['mean_gain_us'] > best[1]['mean_gain_us']):
                best = box, stats
        if best is None:
            yield dict(action=action, status='no_calibration_range')
            continue
        (d0, d1, width, w0, w1), fit_stats = best
        test_stats = score(test, test_counts, best[0], horizon)
        yield dict(action=action, status='positive_on_holdout' if passes(test_stats, args) else 'not_confirmed',
                   depth_from=d0 + 1, depth_to=d1, width=width, width_gt=w0, width_le=w1,
                   **prefixed('calibration', fit_stats), **prefixed('holdout', test_stats))


def passes(stats, args):
    return (stats['queries'] >= args.min_queries and stats['positive_queries'] >= args.min_positive
            and stats['mean_gain_us'] > 0 and stats['solved_with_check_only'] >= stats['solved_with_dfs_only'])


def prefixed(prefix, stats):
    return {f'{prefix}_{key}': stats[key] for key in (
        'queries', 'positive_queries', 'states', 'calls', 'proofs', 'exact_proofs', 'censored_proofs',
        'solved_with_check_only', 'solved_with_dfs_only', 'mean_gain_us')}


def summarize_proofs(states, fields):
    groups = defaultdict(list)
    for state in states:
        for row in state['checks']:
            label = tuple(row[field] for field in fields)
            groups[label].append(row)
    for key, rows in sorted(groups.items()):
        proofs = [row for row in rows if row['proof']]
        exact = [row for row in proofs if row['baseline_outcome'] == 'unsat']
        censored = [row for row in proofs if row['lower_bound']]
        yield dict(zip(fields, key, strict=True), states=len(rows),
                   calls=sum(row['called'] for row in rows), proofs=len(proofs),
                   queries_with_proof=len({query_key(row) for row in proofs}),
                   baseline_exact=len(exact),
                   baseline_median_steps=median(row['baseline_steps'] for row in exact) if exact else None,
                   baseline_max_steps=max((row['baseline_steps'] for row in exact), default=None),
                   baseline_censored=len(censored),
                   baseline_max_observed_censored_steps=max((row['baseline_steps'] for row in censored), default=None),
                   mean_check_us=1e6 * mean(row['check_seconds'] for row in rows),
                   mean_proof_check_us=1e6 * mean(row['check_seconds'] for row in proofs) if proofs else None,
                   exact_net_wins=sum(row['net_seconds'] > 0 for row in exact),
                   known_net_wins_censored=sum(row['net_seconds'] > 0 for row in censored))


def write_csv(path, rows):
    rows = list(rows)
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--calibration-per-group', type=int, required=True)
    parser.add_argument('--min-queries', type=int, default=8)
    parser.add_argument('--min-positive', type=int, default=3)
    args = parser.parse_args()
    if min(args.calibration_per_group, args.min_queries, args.min_positive) < 1:
        parser.error('sample sizes must be positive')
    protocol = json.loads((args.audit / 'protocol.json').read_text())
    with (args.audit / 'states.jsonl').open() as stream:
        states = [json.loads(line) for line in stream]
    calibration = partition(states, args.calibration_per_group)
    ranges = list(rank_ranges(states, calibration, args, protocol['replay_seconds']))
    write_csv(args.audit / 'ranges.csv', ranges)
    write_csv(args.audit / 'proofs.csv', summarize_proofs(states, ('action', 'depth', 'width_band')))
    write_csv(args.audit / 'proof_summary.csv', summarize_proofs(states, ('action',)))
    (args.audit / 'ranges_protocol.json').write_text(json.dumps({
        **vars(args), 'calibration': sorted(calibration),
        'holdout': sorted({query_key(row) for row in states} - calibration),
        'score': 'Mean budget-clipped gain per sampled state, averaged equally over queries.',
        'width_limits': WIDTH_LIMITS,
    }, default=str, indent=2) + '\n')
    for row in ranges:
        print(row['action'], row['status'], row.get('holdout_mean_gain_us', ''))


if __name__ == '__main__':
    main()
