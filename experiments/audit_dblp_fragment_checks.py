"""Compare FULL and fragment propagation on already audited DBLP prefixes."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby, islice
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.train_branch_selector import json_line, measure_check, prepare, read_cases
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, help='Limit to this many stored trigger calls')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    benchmark = json.loads((args.benchmark_run/'manifest.json').read_text())
    original = json.loads((Path(benchmark['source'])/'manifest.json').read_text())
    config = SimpleNamespace(**original['params'])
    config.query_dir = Path(config.query_dir)
    config.fragment_check = 'propagate'
    cases, digests = read_cases(config, include_train=False)
    if (original['graph_sha256'] != DIGEST or digests != benchmark['query_sha256']
            or original['splits']['test'] != [case.key for case in cases['test']]):
        parser.error('Stored benchmark and current test bank do not match')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    graph = load_dblp_proxy15()
    index = NLFIndex(graph)
    device_graph = DeviceGraph(graph, device)
    by_key = {case.key: case for case in cases['test']}
    args.out.mkdir(parents=True, exist_ok=False)
    totals = defaultdict(Counter)
    times = defaultdict(list)
    with ((args.benchmark_run/'test_calls.jsonl').open() as source,
          (args.out/'calls.jsonl').open('w', buffering=1) as output):
        rows = islice(map(json.loads, source), args.limit)
        for i, (key, group) in enumerate(groupby(rows, key=lambda row: row['query']), 1):
            case = by_key[key]
            _, _, checker, _, _ = prepare(case, index, config, device, device_graph, graph.num_labels)
            for row in group:
                mapping = row['prefix']
                probe = SimpleNamespace(mapping=mapping, domains={u: None for u, v in enumerate(mapping) if v < 0})
                actions = ['FULL', *(tuple(v) for v in row['fragment_options'] if v and all(mapping[u] < 0 for u in v))]
                if row['call'] % 2:
                    actions.reverse()
                checked = {}
                for action in actions:
                    verdict, proof, cost = measure_check(checker, probe, action)
                    if verdict == 'unsat' and row['baseline_outcome'] == 'sat':
                        raise AssertionError(f'A check rejected a branch with a known embedding: {key}')
                    checked[action] = dict(action=action, outcome=verdict, proof=proof, seconds=cost)
                full = checked.pop('FULL')
                fragments = list(checked.values())
                proofs = [a for a in fragments if a['outcome'] == 'unsat']
                fastest = min(proofs, key=lambda a: a['seconds'], default=None)
                saved = row['baseline_steps']
                for label in ('all', f'size/{case.query.n}', f'depth/{row["depth"]}'):
                    totals[label].update(states=1, full_proofs=full['outcome']=='unsat', any_fragment_proofs=bool(proofs),
                                         both_prove=full['outcome']=='unsat' and bool(proofs), fragment_calls=len(fragments),
                                         fragment_proofs=len(proofs), fragment_unknown=sum(a['outcome']=='unknown' for a in fragments))
                    if fastest is not None and full['outcome'] == 'unsat':
                        totals[label]['fragment_faster_when_both_prove'] += fastest['seconds'] < full['seconds']
                        times[label, 'fastest_fragment_seconds_when_both_prove'].append(fastest['seconds'])
                        times[label, 'full_seconds_when_both_prove'].append(full['seconds'])
                    times[label, 'full_seconds'].append(full['seconds'])
                    times[label, 'fragment_seconds'].extend(a['seconds'] for a in fragments)
                    for limit in (128, 512, 2048):
                        totals[label][f'full_proofs_{limit}'] += full['outcome']=='unsat' and saved >= limit
                        totals[label][f'fragment_proofs_{limit}'] += bool(proofs) and saved >= limit
                json_line(output, dict(query=key, call=row['call'], depth=row['depth'], baseline_steps=saved,
                                       baseline_outcome=row['baseline_outcome'], full=full, fragments=fragments))
            if i % 10 == 0:
                print(f'Audited {i} queries and {totals["all"]["states"]} archived prefixes', flush=True)
    report = {k: dict(v) for k, v in totals.items()}
    for (group, metric), values in times.items():
        if values:
            report[group][f'median_{metric}'] = median(values)
    (args.out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report.get('all', {}), indent=2), flush=True)


if __name__ == '__main__':
    main()
