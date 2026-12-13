"""Benchmark depth and delay ablations for exact FULL checks on fresh DBLP queries."""

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median, quantiles
from types import SimpleNamespace

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.train_branch_selector import evaluate, fresh_cases, json_line, prepare
from queries.storage import load_query_set
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph


MODES = {
    'dfs': (0, None),
    'full_entry_all': (0, None),
    'full_entry_10_32': (0, (10, 32)),
    'full_delay128_all': (128, None),
    'full_delay128_10_32': (128, (10, 32)),
}
LABELS = ['DFS', 'FULL при входе', 'FULL при входе, 10–32', 'FULL после 128', 'FULL после 128, 10–32']
BINS = ['<−50%', '−50…−10%', '−10…0%', '0%', '0…10%', '10…50%', '≥50%']


def step_bin(value):
    if value < -50:
        return 0
    if value < -10:
        return 1
    if value < 0:
        return 2
    if value == 0:
        return 3
    if value < 10:
        return 4
    if value < 50:
        return 5
    return 6


def solved(row):
    return row['in_budget'] and row['outcome'] == 'sat'


def summarize(rows):
    base = {(r['query'], r['repeat']): r for r in rows if r['mode'] == 'dfs'}
    report = {}
    for mode in MODES:
        current = [r for r in rows if r['mode'] == mode]
        times, savings, gains, time_gains = (defaultdict(list) for _ in range(4))
        gained, lost, common = 0, 0, 0
        for r in current:
            ref = base[r['query'], r['repeat']]
            times[r['query']].append(r['seconds'])
            gained += solved(r) and not solved(ref)
            lost += solved(ref) and not solved(r)
            if solved(r) and solved(ref):
                common += 1
                savings[r['query']].append(ref['steps']-r['steps'])
                gains[r['query']].append(100*(ref['steps']-r['steps'])/ref['steps'])
                time_gains[r['query']].append(ref['seconds']-r['seconds'])
        by_query = [median(v) for v in times.values()]
        paired_steps = [median(v) for v in savings.values()]
        bins = Counter(step_bin(median(values)) for values in gains.values())
        checks = sum(r.get('checks', 0) for r in current)
        cuts = sum(r.get('cuts', 0) for r in current)
        check_seconds = sum(r.get('check_seconds', 0.) for r in current)
        report[mode] = dict(trials=len(current), queries=len(by_query), solved=sum(map(solved, current)),
                            outcomes=Counter(r['outcome'] for r in current), gained=gained, lost=lost, common_solved_trials=common,
                            seconds=sum(r['seconds'] for r in current), median_query_seconds=median(by_query),
                            p90_query_seconds=quantiles(by_query, n=10, method='inclusive')[8] if len(by_query)>1 else by_query[0],
                            steps=sum(r['steps'] for r in current), checks=checks, cuts=cuts,
                            queries_with_checks=len({r['query'] for r in current if r.get('checks', 0)}),
                            check_seconds=check_seconds, mean_check_ms=1000*check_seconds/checks if checks else None,
                            cut_rate=cuts/checks if checks else None,
                            seconds_saved_vs_dfs=sum(base[r['query'], r['repeat']]['seconds']-r['seconds'] for r in current),
                            median_time_saved_on_common_queries=median(map(median, time_gains.values())) if time_gains else None,
                            paired_queries=len(paired_steps),
                            median_saved_steps_on_common_queries=median(paired_steps) if paired_steps else None,
                            saved_step_histogram=[bins[b] for b in range(len(BINS))])
    return report


def plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table = json.loads(path.read_text())['all']
    run = [table[mode] for mode in MODES]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), layout='constrained')
    fig.suptitle('DBLP 48/64 · абляции точной проверки FULL', fontsize=17, weight='bold')
    for ax, field, label in zip(axes.flat, ('seconds', 'median_query_seconds', 'check_seconds', 'solved'),
                               ('Суммарное время, с', 'Медианное время запроса, мс', 'Время проверок, с', 'Решено в бюджете')):
        scale = 1000 if field == 'median_query_seconds' else 1
        values = [scale*r[field] for r in reversed(run)]
        bars = ax.barh(LABELS[::-1], values, color='#247c79')
        labels = [f'{v:,.0f}' if field == 'solved' else f'{v:,.1f}' for v in values]
        ax.bar_label(bars, labels=[v.replace(',', '\u202f').replace('.', ',') for v in labels], padding=4)
        ax.margins(x=.22)
        ax.set_title(label, loc='left')
        ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    fig.savefig(path.with_name('full_policy_timing.png'), dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), layout='constrained', sharey=True)
    fig.suptitle('Распределение экономии шагов относительно DFS\n'
                 'По запросам с парными успешными запусками', fontsize=16, weight='bold')
    has_losses = any(sum(r['saved_step_histogram'][:3]) for r in run[1:])
    labels = BINS if has_losses else ['Столько же', '<10%', '10–50%', '≥50%']
    for ax, label, r in zip(axes.flat, LABELS[1:], run[1:]):
        n = r['paired_queries']
        vals = [100*c/n if n else 0 for c in r['saved_step_histogram']]
        colors = ['#b35c36']*3+['#aab6c3']+['#087f72']*3
        bars = ax.bar(labels, vals if has_losses else vals[3:], color=colors if has_losses else colors[3:])
        if not has_losses:
            vals = vals[3:]
        ax.bar_label(bars, labels=[f'{v:.1f}%' if v else '' for v in vals], padding=3, fontsize=9)
        ax.set_ylim(0, 111)
        ax.set_title(f'{label} · {n} запросов', loc='left')
        ax.set_ylabel('Доля запросов, %')
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.savefig(path.with_name('full_policy_step_savings.png'), dpi=155)
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--plot-from', type=Path, help='Create PNG charts from a completed summary.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--queries', type=int, default=40, help='Per size and density')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=74049)
    args = parser.parse_args()
    if args.plot_from:
        plot(args.plot_from)
        return
    if args.out is None or not isfinite(args.seconds) or min(args.queries, args.repeats, args.seconds, args.steps) <= 0:
        parser.error('A fresh --out and positive counts and budgets are required')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    graph = load_dblp_proxy15()
    index = NLFIndex(graph)
    device_graph = DeviceGraph(graph, device)
    args.out.mkdir(parents=True, exist_ok=False)
    bank = args.out/'query_bank.json'
    cases = fresh_cases(graph, SimpleNamespace(train_sizes=(48, 64), train_queries=args.queries, seed=args.seed),
                        1, set(), bank)
    entries, _ = load_query_set(bank)
    config = SimpleNamespace(seconds=args.seconds, steps=args.steps, max_calls=args.steps+1, arc_rounds=16,
                             fragment_budget=1, objective='steps')
    (args.out/'manifest.json').write_text(json.dumps(dict(params=vars(args), graph_sha256=DIGEST, modes=MODES,
        all_depths='0 through |Q|-2, including root', calls='at most one per eligible frame, no additional cap',
        savings_bins=BINS, savings_unit='percent_of_dfs_steps', paired='median of successful paired repeats'),
        default=str, indent=2)+'\n')
    rows = []
    rng = Random(args.seed)
    with (args.out/'trials.jsonl').open('w', buffering=1) as log:
        for i, (case, entry) in enumerate(zip(cases, entries, strict=True), 1):
            space, query, checker, setup, check_setup = prepare(case, index, config, device, device_graph, graph.num_labels)
            for repeat in range(args.repeats):
                for mode in rng.sample(list(MODES), len(MODES)):
                    delay, depths = MODES[mode]
                    config.delay, config.depths = delay, depths or (0, case.query.n-2)
                    row = evaluate(case, space, query, checker, None, config, 'dfs' if mode=='dfs' else 'always_full',
                                   0, setup, check_setup, None)
                    if row['outcome'] == 'unsat':
                        raise AssertionError(f'{mode} rejected a query with a known embedding: {case.key}')
                    row.update(mode=mode, repeat=repeat, size=case.query.n, density=entry.density)
                    rows.append(row)
                    json_line(log, row)
            print(f'{i}/{len(cases)} queries', flush=True)
    groups = {f'{size}_{density}': summarize([r for r in rows if r['size']==size and r['density']==density])
              for size in (48, 64) for density in ('dense', 'sparse')}
    result = dict(all=summarize(rows), by_size_density=groups, savings_bins=BINS)
    (args.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f'Completed. Reports: {args.out}', flush=True)


if __name__ == '__main__':
    main()
