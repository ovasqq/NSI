"""Time a saved DBLP steps selector and audit its decisions on held-out queries."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.train_branch_selector import (BUCKETS, GAIN_STEP_EDGES, MODES, compare, decide, evaluate,
                                               json_line, prepare, read_cases)
from models.branch_selector import BranchSelector, prepare_query
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph


def action_key(action):
    return action if isinstance(action, str) else tuple(action)


@torch.inference_mode()
def calibrate(path, cases, model, device, label_count, thresholds):
    by_key = {case.key: case.query for case in cases}
    results = {t: Counter() for t in thresholds}
    current = None
    useful = GAIN_STEP_EDGES[0]
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if current != row['query']:
                current = row['query']
                query = prepare_query(by_key[current], device, label_count)
            *images, steps, returns = row['inputs']
            probe = SimpleNamespace(mapping=tuple(v-1 for v in images), branch_steps=steps, branch_returns=returns)
            action, info = decide(model, query, probe, 0., 'steps')
            score = max(v for v in info['predicted_steps'] if v is not None)
            measured = {action_key(a['action']): a['saved_steps'] for a in row['actions'] if a is not None}
            best_can_cut = max(measured.values()) >= useful
            selected_steps = measured[action_key(action)] if action != 'SKIP' else 0
            for threshold, counts in results.items():
                called = score > threshold
                true = called and selected_steps >= useful
                counts.update(states=1, calls=called, useful_available=best_can_cut, true_positive=true,
                              false_positive=called and not true, false_negative=best_can_cut and not true)
    if not any(row['states'] for row in results.values()):
        raise ValueError('Validation label file is empty')
    for row in results.values():
        denominator = 2*row['true_positive'] + row['false_positive'] + row['false_negative']
        row['f1'] = 2*row['true_positive']/denominator if denominator else 0.
    return max(thresholds, key=lambda t: (results[t]['f1'], -results[t]['calls'], t)), results


def distribution(values):
    if not values:
        return None
    p10, median, p90 = np.quantile(values, (.1, .5, .9)).tolist()
    return dict(p10=p10, median=median, p90=p90, max=max(values))


def audit_summary(path):
    groups = defaultdict(list)
    confusion = defaultdict(Counter)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            n, density, _ = row['query'].split('_')
            steps = row['baseline_steps']
            bucket = int(np.searchsorted(BUCKETS, steps, side='right'))
            known = row['baseline_complete'] or bucket == len(BUCKETS)
            actual = str(bucket) if known else f'>={bucket} (censored)'
            confusion[actual][row['predicted_steps_bucket']] += 1
            action = row['action'] if isinstance(row['action'], str) else 'FRAGMENT'
            width_bucket = int(np.searchsorted(BUCKETS, row['domain_median'], side='right'))
            for group in ('all', f'size/{n}', f'group/{n}_{density}', f'depth/{row["depth"]}',
                          f'action/{action}', f'dfs_bucket/{actual}', f'domain_width_bucket/{width_bucket}'):
                groups[group].append(row)
    report = {}
    for group, rows in groups.items():
        counts = Counter()
        for r in rows:
            options = r['alternatives']
            skip = r['action'] == 'SKIP'
            easy = r['baseline_complete'] and r['baseline_steps'] < GAIN_STEP_EDGES[0]
            proofs = [a for a in options if a['outcome'] == 'unsat']
            selected_proof = r['outcome'] == 'unsat'
            locally_profitable = any(a['saved_seconds'] > 0 for a in proofs)
            unresolved_profit = (not locally_profitable and
                                 any(a['savings_lower_bound'] for a in proofs))
            full = options[0]
            fragments = options[1:]
            a_better_check_proved = any(a['saved_seconds'] > max(0., r['saved_seconds']) for a in proofs
                                        if a['action'] != r['action'])
            counts.update(opportunities=1, skips=skip, checks=not skip, selected_proofs=selected_proof,
                          selected_unknown=r['outcome'] == 'unknown', full_available_proof=full['outcome']=='unsat',
                          any_fragment_proof=any(a['outcome']=='unsat' for a in fragments),
                          full_only_proof=full['outcome']=='unsat' and not any(a['outcome']=='unsat' for a in fragments),
                          fragment_only_proof=full['outcome']!='unsat' and any(a['outcome']=='unsat' for a in fragments),
                          easy=easy, easy_skips=easy and skip, easy_with_proof=easy and bool(proofs),
                          easy_with_proof_skips=easy and bool(proofs) and skip,
                          proven_profitable_available=locally_profitable, proven_profitable_skips=locally_profitable and skip,
                          paid_for_check_with_better_proven_alternative=not skip and a_better_check_proved,
                          selected_profitable=r['saved_seconds'] > 0, profit_unresolved=unresolved_profit,
                          selected_censored=r['savings_lower_bound'], replay_censored=not r['baseline_complete'])
            for level in GAIN_STEP_EDGES:
                has = any(a['saved_steps'] >= level for a in proofs)
                got = r['saved_steps'] >= level
                counts.update({f'available_{level}': has, f'taken_{level}': got,
                               f'missed_by_skip_{level}': has and skip,
                               f'missed_by_action_{level}': has and not skip and not got,
                               f'costly_call_without_{level}': not skip and not got})
        report[group] = dict(**counts, queries=len({r['query'] for r in rows}),
                             actual_dfs_steps=distribution([r['baseline_steps'] for r in rows if r['baseline_complete']]),
                             censored_dfs_step_lower_bounds=distribution([r['baseline_steps'] for r in rows if not r['baseline_complete']]),
                             net_seconds_per_call=distribution([r['saved_seconds'] for r in rows]),
                             selector_seconds_per_call=distribution([r['selector_seconds'] for r in rows]),
                             check_seconds_when_called=distribution([r['check_seconds'] for r in rows if r['action']!='SKIP']))
    return dict(groups=report, dfs_bucket_confusion=confusion, bucket_edges=BUCKETS, saved_step_thresholds=GAIN_STEP_EDGES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, help='Default: baseline.pt in the replay run')
    parser.add_argument('--query-dir', type=Path, help='Override the original fixed query bank location')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--test-repeats', type=int, default=3)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[0, 64, 128, 256, 512, 1024, 2048])
    args = parser.parse_args()
    if args.test_repeats < 1 or any(not np.isfinite(x) or x < 0 for x in args.thresholds):
        parser.error('Invalid test repeats or thresholds')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    source = json.loads((args.replay_run/'manifest.json').read_text())
    protocol = json.loads((Path(source['source'])/'manifest.json').read_text())
    config = SimpleNamespace(**protocol['params'])
    config.query_dir = args.query_dir or Path(config.query_dir)
    cases, digests = read_cases(config, include_train=False)
    if (protocol['graph_sha256'] != DIGEST or config.objective != 'steps'
            or any(protocol['splits'][split] != [case.key for case in cases[split]] for split in ('validation', 'test'))
            or any(protocol['query_sha256'].get(name) != digest for name, digest in digests.items())):
        parser.error('Original DBLP steps protocol and held-out query banks are required')
    checkpoint = args.checkpoint or args.replay_run/'baseline.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (state['graph_sha256'] != DIGEST or state['objective'] != 'steps'
            or state.get('fragment_check', 'enumerate') != getattr(config, 'fragment_check', 'enumerate')
            or tuple(state['gain_step_edges']) != GAIN_STEP_EDGES):
        parser.error('Expected a DBLP steps checkpoint')
    graph = load_dblp_proxy15()
    model = BranchSelector(graph.degree, graph.num_labels, image_embeddings=state['image_embeddings'],
                           gain_buckets=len(GAIN_STEP_EDGES))
    model.load_state_dict(state['model'])
    epoch = state['epoch']
    del state
    model.to(device).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    threshold, tuning = calibrate(args.replay_run/'validation_labels.jsonl', cases['validation'], model,
                                  device, graph.num_labels, args.thresholds)
    parameters = dict(checkpoint=str(checkpoint.resolve()), epoch=epoch, selected_threshold_steps=threshold,
                      validation=dict(min_saved_steps=GAIN_STEP_EDGES[0], criterion='f1', thresholds=tuning),
                      test_repeats=args.test_repeats, test_queries=len(cases['test']),
                      source=str(Path(source['source']).resolve()), query_sha256=digests,
                      search_budget=dict(seconds=config.seconds, steps=config.steps, delay=config.delay,
                                         depths=config.depths, max_calls=config.max_calls, replay_steps=config.replay_steps))
    (args.out/'manifest.json').write_text(json.dumps(parameters, indent=2)+'\n')
    print(f'Calibrated threshold {threshold} steps on archived validation labels', flush=True)
    index = NLFIndex(graph)
    use_prefix = config.checks == 'prefix' or (config.checks == 'auto' and device.type == 'cuda')
    device_graph = DeviceGraph(graph, device) if use_prefix else None
    rng = Random(config.seed)
    rows = []
    with (args.out/'test_queries.jsonl').open('w', buffering=1) as stream:
        for i, case in enumerate(cases['test'], 1):
            space, query, checker, setup, model_setup = prepare(case, index, config, device, device_graph, graph.num_labels)
            for repeat in range(args.test_repeats):
                for mode in rng.sample(MODES, len(MODES)):
                    row = evaluate(case, space, query, checker, model, config, mode,
                                   threshold if mode == 'transformer' else 0, setup, model_setup, None)
                    row.update(repeat=repeat, size=case.query.n, density=case.key.split('_')[1])
                    rows.append(row)
                    json_line(stream, row)
            if i % 20 == 0:
                print(f'Timed {i}/{len(cases["test"])} queries', flush=True)
    metrics = dict(all=compare(rows), by_size={size: compare([r for r in rows if r['size']==size]) for size in config.test_sizes},
                   by_size_density={f'{size}_{d}': compare([r for r in rows if r['size']==size and r['density']==d])
                                    for size in config.test_sizes for d in ('dense', 'sparse')})
    (args.out/'test_summary.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print('Timed test complete. Starting separate step-budget audit.', flush=True)
    query_rows = []
    with (args.out/'test_calls.jsonl').open('w', buffering=1) as calls:
        for i, case in enumerate(cases['test'], 1):
            space, query, checker, setup, model_setup = prepare(case, index, config, device, device_graph, graph.num_labels)
            query_rows.append(evaluate(case, space, query, checker, model, config, 'transformer',
                                       threshold, setup, model_setup, calls, alternatives=True))
            if i % 20 == 0:
                print(f'Audited {i}/{len(cases["test"])} queries', flush=True)
    report = audit_summary(args.out/'test_calls.jsonl')
    report.update(queries=len(query_rows), queries_with_calls=sum(r['trigger_calls'] > 0 for r in query_rows))
    (args.out/'audit_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Completed. Reports: {args.out}', flush=True)


if __name__ == '__main__':
    main()
