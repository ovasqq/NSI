"""Compare GQL and dynamic DFS with and without the original NeuGN on fresh DBLP queries."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from math import inf, isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.benchmark_dblp_night import load_bank, load_ranker, rank_hook
from experiments.run_dblp_night import bank, dump
from experiments.train_branch_selector import json_line, verify_embedding
from search.enumerate import SearchSpace
from search.nlf_index import NLFIndex
from search.order import gql_order
from search.selector_dfs import search


MODES = {
    'gql': (True, False),
    'gql_neugn': (True, True),
    'dynamic': (False, False),
    'dynamic_neugn': (False, True),
}


@torch.inference_mode()
def run_trial(case, index, ranker, args, mode, seconds, steps):
    static, use_ranker = MODES[mode]
    start = perf_counter()
    candidates = index.filter(case.query)
    order = gql_order(case.query, candidates) if static else list(range(case.query.n))
    space = SearchSpace(case.query, index.graph, candidates, order)
    reorder = rank_hook(ranker, case, args) if use_ranker else None
    setup = perf_counter()-start
    if setup >= seconds:
        result = dict(outcome='timeout', steps=0, embedding=None)
    else:
        result = search(space, seconds=seconds-setup, step_limit=steps, reorder=reorder, fixed_order=static)
    elapsed = perf_counter()-start
    solved = result['outcome'] == 'sat' and elapsed <= seconds
    if result['outcome'] == 'unsat':
        raise AssertionError(f'{mode} rejected a query with a known embedding: {case.key}')
    if result['embedding'] is not None:
        verify_embedding(space, result['embedding'])
    return dict(mode=mode, outcome=result['outcome'], solved=solved, steps=result['steps'],
                fms=result['steps'] if solved else None, seconds=elapsed, setup_seconds=setup,
                rank_calls=reorder.calls if reorder else 0, rank_seconds=reorder.seconds if reorder else 0.)


def summarize(rows):
    by_mode = {mode: [row for row in rows if row['mode'] == mode] for mode in MODES}
    indexed = {(row['mode'], row['query'], row['repeat']): row for row in rows}
    results = {}
    for mode, selected in by_mode.items():
        outcomes = Counter('late_sat' if r['outcome'] == 'sat' and not r['solved'] else r['outcome'] for r in selected)
        fms = median(r['fms'] if r['solved'] else inf for r in selected)
        results[mode] = dict(
            attempts=len(selected), solved=sum(r['solved'] for r in selected), outcomes=dict(outcomes),
            median_fms=fms if isfinite(fms) else None,
            steps=sum(r['steps'] for r in selected), seconds=sum(r['seconds'] for r in selected),
            median_seconds=median(r['seconds'] for r in selected),
            setup_seconds=sum(r['setup_seconds'] for r in selected),
            rank_calls=sum(r['rank_calls'] for r in selected), rank_seconds=sum(r['rank_seconds'] for r in selected),
        )
    for mode in ('gql_neugn', 'dynamic_neugn'):
        control = mode.removesuffix('_neugn')
        pairs = [(indexed[control, r['query'], r['repeat']], r) for r in by_mode[mode]]
        common = [(base, r) for base, r in pairs if base['solved'] and r['solved']]
        results[mode]['vs_baseline'] = dict(
            mode=control, gained=sum(r['solved'] and not base['solved'] for base, r in pairs),
            lost=sum(base['solved'] and not r['solved'] for base, r in pairs), common_solved=len(common),
            fewer_steps=sum(r['fms'] < base['fms'] for base, r in common),
            same_steps=sum(r['fms'] == base['fms'] for base, r in common),
            more_steps=sum(r['fms'] > base['fms'] for base, r in common),
            common_fms_baseline=sum(base['fms'] for base, r in common),
            common_fms_neugn=sum(r['fms'] for base, r in common),
            common_median_paired_fms_ratio=median(r['fms']/base['fms'] for base, r in common) if common else None,
            seconds_delta=sum(r['seconds']-base['seconds'] for base, r in pairs),
        )
    return results


def run_phase(cases, index, ranker, args, phase, repeats, seconds):
    rng = Random(args.seed)
    rows = []
    with (args.out/f'{phase}_trials.jsonl').open('w', buffering=1) as stream:
        for i, (case, entry) in enumerate(rng.sample(cases, len(cases)), 1):
            for repeat in range(repeats):
                for mode in rng.sample(list(MODES), len(MODES)):
                    row = run_trial(case, index, ranker, args, mode, seconds, args.steps)
                    row.update(query=case.key, density=entry.density, repeat=repeat)
                    json_line(stream, row)
                    rows.append(row)
            if i % 10 == 0 or i == len(cases):
                print(f'{phase}: {i}/{len(cases)} queries', flush=True)
    result = dict(all=summarize(rows), by_density={
        density: summarize([r for r in rows if r['density'] == density])
        for density in ('dense', 'sparse')
    })
    dump(args.out/f'{phase}_summary.json', result)
    print(json.dumps(result['all'], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--queries-per-density', type=int, default=100)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--repeats', type=int, default=3, help='Timed phase repeats per query and mode')
    parser.add_argument('--rank-depth', type=int, default=10)
    parser.add_argument('--seed', type=int, default=74920)
    args = parser.parse_args()
    if min(args.queries_per_density, args.steps, args.repeats, args.rank_depth) < 1 or args.seed < 0:
        parser.error('Counts and step limits must be positive and seed must be nonnegative')
    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be positive and finite')

    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    checkpoint_args, config, epoch = saved['args'], saved['config'], saved['epoch']
    if checkpoint_args['graph'] != 'dblp_proxy15' or checkpoint_args['max_size'] >= 20:
        parser.error('Use the original DBLP Proxy15 checkpoint trained on queries smaller than 20')
    del saved
    graph = load_dblp_proxy15()
    index = NLFIndex(graph)
    ranker = load_ranker(args.checkpoint, graph, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    queries_digest = bank(graph, args.out, 'queries', (20,), args.queries_per_density, args.seed,
                          config['max_len'], set())
    with args.checkpoint.open('rb') as stream:
        checkpoint_digest = file_digest(stream, 'sha256').hexdigest()
    device = torch.device(args.device)
    dump(args.out/'manifest.json', dict(
        parameters=vars(args), graph_sha256=DIGEST, queries_sha256=queries_digest,
        checkpoint_sha256=checkpoint_digest, checkpoint_epoch_index=epoch,
        checkpoint_training_sizes=[checkpoint_args['min_size'], checkpoint_args['max_size']],
        checkpoint_config=config, torch_version=str(torch.__version__),
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type,
        modes=MODES, step_only_repeats=1,
    ))
    cases, entries = load_bank(args.out/'queries.json')
    cases = list(zip(cases, entries, strict=True))
    run_trial(cases[0][0], index, ranker, args, 'gql_neugn', inf, 32)
    run_phase(cases, index, ranker, args, 'timed', args.repeats, args.seconds)
    run_phase(cases, index, ranker, args, 'step_only', 1, inf)
    print(f'Completed. Reports: {args.out}', flush=True)


if __name__ == '__main__':
    main()
