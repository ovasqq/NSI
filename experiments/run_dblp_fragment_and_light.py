"""Measure an offline fragment oracle and benchmark lightweight FULL triggers on DBLP."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.audit_dblp_full_depths import matches_prefix, sample_probes
from experiments.benchmark_dblp_night import GATE_AGES, fit, labels, load_bank, load_ranker, run_timed, score, tune
from experiments.run_dblp_night import bank, dump
from experiments.train_branch_selector import json_line, prepare, query_keys
from models.fragment import proposals
from queries.storage import load_query_set
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph


def measure_full(checker, probe, action):
    started = perf_counter()
    if action != 'FULL':
        probe = SimpleNamespace(mapping=probe.mapping, domains={u: probe.domains[u] for u in action})
    verdict, reason = checker(probe, 'FULL')
    return verdict, reason, perf_counter()-started


def discover_fragments(space, probe, checker, budget, rng):
    """Collect proof-preserving subsets with small proposals and bounded deletion."""
    full = tuple(sorted(probe.domains))
    tried = {}
    proofs = {}

    def try_fragment(vertices):
        fragment = tuple(sorted(vertices))
        if len(fragment) < 2 or len(fragment) == len(full):
            return False
        if fragment not in tried and len(tried) < budget:
            verdict, reason, seconds = measure_full(checker, probe, fragment)
            tried[fragment] = verdict == 'unsat'
            if tried[fragment]:
                proofs[fragment] = dict(reason=reason, discovery_seconds=seconds)
        return tried.get(fragment, False)

    proposal_limit = min(6, budget//4)
    for fragment in proposals(space, probe.domains, proposal_limit) if proposal_limit else ():
        try_fragment(fragment)
    residual = list(full)
    rng.shuffle(residual)
    stride = max(1, len(residual)//2)
    while len(residual) > 2 and len(tried) < budget:
        offset = 0
        while offset < len(residual) and len(tried) < budget:
            candidate = residual[:offset] + residual[offset+stride:]
            if try_fragment(candidate):
                residual = candidate
            else:
                offset += stride
        if stride == 1:
            break
        stride = max(1, stride//2)
    return proofs, len(tried)


def oracle_summary(rows):
    both = [row for row in rows if row['fragment'] is not None]
    faster = [row for row in both if row['fragment']['seconds'] < row['full']['seconds']]
    proofs = sum(row['full']['verdict'] == 'unsat' for row in rows)
    full_seconds = sum(row['full']['seconds'] for row in rows)
    saved_seconds = sum(row['full']['seconds']-row['fragment']['seconds'] for row in faster)
    return dict(
        sampled_states=len(rows), unique_prefixes=len({(row['query'], row['prefix']) for row in rows}),
        queries_with_samples=len({row['query'] for row in rows}),
        full_proofs=proofs,
        full_unknown=sum(row['full']['verdict'] == 'unknown' for row in rows),
        fragment_proofs=len(both), faster_fragment_proofs=len(faster),
        full_proofs_with_fragment_fraction=len(both)/proofs if proofs else None,
        full_proofs_with_faster_fragment_fraction=len(faster)/proofs if proofs else None,
        median_fragment_vertices=median(len(row['fragment']['vertices']) for row in both) if both else None,
        median_full_ms_when_both_prove=1000*median(row['full']['seconds'] for row in both) if both else None,
        median_fragment_ms_when_both_prove=1000*median(row['fragment']['seconds'] for row in both) if both else None,
        median_paired_speedup=median(row['full']['seconds']/row['fragment']['seconds'] for row in both) if both else None,
        median_paired_ms_saved=1000*median(row['full']['seconds']-row['fragment']['seconds'] for row in both) if both else None,
        full_seconds=full_seconds, ideal_fallback_seconds=full_seconds-saved_seconds,
        ideal_fraction_saved=saved_seconds/full_seconds if full_seconds else None,
    )


@torch.inference_mode()
def run_oracle(args, index, device_graph):
    cases, entries = load_bank(args.source/'banks/test_large.json')
    sample_rng, timing_rng = Random(args.seed), Random(args.seed+1)
    rows, cohorts = [], Counter()
    by_group = defaultdict(list)
    with (args.out/'checks.jsonl').open('w', buffering=1) as stream:
        for case, entry in zip(cases, entries, strict=True):
            cohort = case.query.n, entry.density
            if cohorts[cohort] >= args.queries:
                continue
            cohorts[cohort] += 1
            space, _, checker, _, _ = prepare(case, index, args, torch.device(args.device), device_graph,
                                              index.graph.num_labels)
            config = SimpleNamespace(steps=args.steps, depths=(0, case.query.n-2),
                                     delays=(128, 256), samples_per_depth=1)
            baseline, eligible, pools = sample_probes(space, config, sample_rng)
            timings = {}
            for delay in config.delays:
                pool = [probe for (age, _), subset in pools.items() if age == delay for probe in subset]
                for probe in sample_rng.sample(pool, min(args.samples, len(pool))):
                    if probe.mapping not in timings:
                        verdict, reason, _ = measure_full(checker, probe, 'FULL')
                        proofs, tried = ({}, 0)
                        if verdict == 'unsat':
                            if matches_prefix(probe.mapping, baseline['embedding']) or matches_prefix(probe.mapping, entry.origin):
                                raise AssertionError(f'FULL rejected a known embedding: {case.key}')
                            proofs, tried = discover_fragments(space, probe, checker, args.fragment_budget, timing_rng)
                        best = min(proofs, key=lambda vertices: proofs[vertices]['discovery_seconds'], default=None)
                        samples = defaultdict(list)
                        actions = [('FULL', verdict, reason)]
                        if best is not None:
                            actions.append((best, 'unsat', proofs[best]['reason']))
                        for _ in range(args.repeats):
                            for action, expected, proof in timing_rng.sample(actions, len(actions)):
                                result, cause, elapsed = measure_full(checker, probe, action)
                                if (result, cause) != (expected, proof):
                                    raise AssertionError(f'Nonrepeatable proof: {case.key}, {action}')
                                samples[action].append(elapsed)
                        full = dict(verdict=verdict, reason=reason, seconds=median(samples['FULL']), samples=samples['FULL'])
                        fragment = None if best is None else dict(vertices=best, reason=proofs[best]['reason'],
                                                                  seconds=median(samples[best]), samples=samples[best])
                        timings[probe.mapping] = dict(full=full, fragment=fragment, candidates_checked=tried,
                                                      candidates_proving=len(proofs))
                    row = dict(query=case.key, size=cohort[0], density=cohort[1], delay=delay, depth=probe.depth,
                               prefix=probe.mapping, residual_vertices=len(probe.domains),
                               eligible_at_depth=eligible[delay, probe.depth], **timings[probe.mapping])
                    json_line(stream, row)
                    rows.append(row)
                    by_group[f'{cohort[0]}_{cohort[1]}/{delay}'].append(row)
            print(f'{case.key}: {len(rows)} sampled states so far', flush=True)
    result = dict(all=oracle_summary(rows), by_size_density_delay={k: oracle_summary(v) for k, v in by_group.items()},
                  queries_by_size_density={f'{n}_{d}': count for (n, d), count in cohorts.items()})
    dump(args.out/'summary.json', result)
    print(json.dumps(result['all'], indent=2), flush=True)


def calibrate_light(train, validation, old):
    gates, thresholds = old['gates'].copy(), old['thresholds'].copy()
    reports = {}
    for ranker in ('dfs', 'neugn'):
        for variant in ('refit', 'domains', 'cost'):
            mode = f'{ranker}_light_{variant}'
            feature_key = 'features' if variant == 'refit' else 'domain_features'
            training = train[ranker]
            gate = (gates[f'{ranker}_light_domains'] if variant == 'cost' else
                    fit([dict(features=row[feature_key], useful=row['useful']) for row in training]))
            gates[mode] = gate
            thresholds[mode] = 1e30
            reports[mode] = []
            if not 0 < sum(row['useful'] for row in training) < len(training):
                continue
            rows = validation[ranker]
            scored = [(score(gate, row[feature_key]), row) for row in rows]
            binary = [(s, row['useful'], row['useful']) for s, row in scored]
            threshold, report = tune(binary, [-50, -3, -2, -1, 0, 1, 2, 50, 1e30])
            if variant == 'cost':
                for item in report:
                    item['net_seconds_lower_estimate'] = sum(
                        (row['baseline_seconds'] if row['verdict'] == 'unsat' else 0.)-row['check_seconds']
                        for s, row in scored if s > item['threshold']
                    )
                if report:
                    threshold = max(report, key=lambda item: (item['net_seconds_lower_estimate'], -item['calls'],
                                                              item['threshold']))['threshold']
            thresholds[mode], reports[mode] = threshold, report
    return dict(gates=gates, thresholds=thresholds, reports=reports,
                counts={key: {split: dict(rows=len(rows[key]), useful=sum(r['useful'] for r in rows[key]))
                              for split, rows in [('train', train), ('validation', validation)]} for key in ('dfs', 'neugn')})


def run_gate(args, index, device_graph):
    graph = index.graph
    weights = args.source/'rank/best.pt'
    ranker = load_ranker(weights, graph, args.device)
    seen = set()
    for path in sorted((args.source/'banks').glob('*.json')):
        prior, _ = load_query_set(path)
        for entry in prior:
            seen.update(query_keys(entry))
    specs = [('train', (16, 24, 32, 40, 48, 64), args.train_queries),
             ('validation', (48, 64), args.validation_queries), ('test', (48, 64), args.queries)]
    banks = args.out/'banks'
    banks.mkdir()
    hashes = {split: bank(graph, banks, split, sizes, count, args.seed+i, ranker.cfg.max_len, seen)
              for i, (split, sizes, count) in enumerate(specs)}
    dump(args.out/'banks_sha256.json', hashes)
    labeled = {}
    for split in ('train', 'validation'):
        cases, _ = load_bank(banks/f'{split}.json')
        with (args.out/f'{split}_labels.jsonl').open('w', buffering=1) as stream:
            labeled[split] = labels(cases, index, device_graph, ranker, None, args, stream,
                                    validation=split == 'validation', record_domain_cost=True)
    with (args.source/'calibration.json').open() as stream:
        old = json.load(stream)
    calibration = calibrate_light(labeled['train'], labeled['validation'], old)
    dump(args.out/'calibration.json', calibration)
    modes = []
    for ranker_name in ('dfs', 'neugn'):
        modes.extend([(ranker_name, ranker_name, 'skip', 128, False),
                      (f'{ranker_name}_full128', ranker_name, 'full', 128, False),
                      (f'{ranker_name}_full256', ranker_name, 'full', 256, False),
                      (f'{ranker_name}_light', ranker_name, 'light', GATE_AGES, False),
                      (f'{ranker_name}_light_refit', ranker_name, 'light', GATE_AGES, False),
                      *((f'{ranker_name}_light_{variant}', ranker_name, 'light_domains', GATE_AGES, False)
                        for variant in ('domains', 'cost'))])
    run_timed(banks/'test.json', index, device_graph, ranker, None, modes, args, args.out/'test', calibration)
    with (args.out/'test/trials.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    indexed = {(row['mode'], row['query'], row['repeat']): row for row in rows}
    comparisons = {}
    for mode, ranker_name, policy, *_ in modes:
        if policy not in ('light', 'light_domains'):
            continue
        selected = [row for row in rows if row['mode'] == mode]
        comparisons[mode] = {}
        for control in (f'{ranker_name}_light', f'{ranker_name}_full256'):
            if mode == control:
                continue
            pairs = [(row, indexed[control, row['query'], row['repeat']]) for row in selected]
            comparisons[mode][control] = dict(
                gained=sum(row['solved'] and not base['solved'] for row, base in pairs),
                lost=sum(base['solved'] and not row['solved'] for row, base in pairs),
                seconds_saved=sum(base['seconds']-row['seconds'] for row, base in pairs),
            )
    dump(args.out/'paired_light_comparison.json', comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('oracle', 'gate'))
    parser.add_argument('--source', type=Path, required=True, help='Completed DBLP night run')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--queries', type=int, help='Number of queries per size and density')
    parser.add_argument('--samples', type=int, default=3, help='Sampled prefixes per query and delay')
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--fragment-budget', type=int, default=28, help='Maximum subset trials per FULL proof in the oracle')
    parser.add_argument('--seed', type=int, default=74151)
    for name, default in [('train-queries', 16), ('validation-queries', 20), ('label-steps', 6000),
                          ('replay-steps', 4096), ('rank-depth', 10), ('arc-rounds', 16)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    args = parser.parse_args()
    oracle = args.experiment == 'oracle'
    for name, default in [('queries', 8 if oracle else 40), ('repeats', 5 if oracle else 2),
                          ('steps', 6000 if oracle else 100000)]:
        if getattr(args, name) is None:
            setattr(args, name, default)
    if any(value <= 0 for value in vars(args).values() if isinstance(value, (int, float))):
        parser.error('Counts and budgets must be positive')
    with (args.source/'manifest.json').open() as stream:
        source = json.load(stream)
    if source['graph_sha256'] != DIGEST:
        parser.error('Source run uses a different DBLP graph')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    graph = load_dblp_proxy15()
    index = NLFIndex(graph)
    device_graph = DeviceGraph(graph, args.device) if args.device != 'cpu' else None
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out/'manifest.json', dict(parameters=vars(args), graph_sha256=DIGEST))
    (run_oracle if oracle else run_gate)(args, index, device_graph)


if __name__ == '__main__':
    main()
