"""Measure DBLP first-match steps for fixed GQL and dynamic DFS orders."""

import argparse
from collections import Counter, defaultdict
import json
from math import inf, isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.benchmark_dblp_night import load_ranker
from experiments.joint_search import indexed_space
from experiments.run_dblp_followup import checksum, prior_signatures
from experiments.run_dblp_night import bank, dump
from experiments.train_branch_selector import json_line, verify_embedding
from models.hook import NeuGNReorder
from queries.storage import load_query_set, save_query_set
from search.nlf_index import NLFIndex
from search.selector_dfs import search

MODES = ('dfs_gql', 'dfs_dynamic', 'neugn_gql')
PAPER_TABLE = {
    'url': 'https://arxiv.org/html/2511.17939',
    'query_size': 20,
    'dense': {'gql': 55, 'gql_neugn': 21},
    'sparse': {'gql': 61, 'gql_neugn': 37},
}


def prepare_queries(graph, out, excluded_bank, max_len, args):
    path = out / 'queries.json'
    if path.exists():
        entries, meta = load_query_set(path)
        return list(zip(meta['keys'], entries, strict=True))

    entries, meta = load_query_set(excluded_bank)
    if meta.get('graph') != 'dblp_proxy15':
        raise ValueError(f'Expected a DBLP query bank: {excluded_bank}')
    held = [(key, q) for key, q in zip(meta['keys'], entries, strict=True)
            if q.graph.n in (24, 32)]
    groups = {(q.graph.n, q.density) for _, q in held}
    if groups != {(size, density) for size in (24, 32) for density in ('dense', 'sparse')}:
        raise ValueError('The excluded query bank must contain dense and sparse DBLP 24/32 queries')

    with TemporaryDirectory(dir=out, prefix='sample_') as temporary:
        sampled = Path(temporary)
        bank(graph, sampled, 'paper20', (20,), args.paper_queries, args.seed, max_len,
             prior_signatures([excluded_bank]))
        fresh, meta = load_query_set(sampled / 'paper20.json')
    queries = list(zip(meta['keys'], fresh, strict=True)) + held
    keys, items = zip(*queries, strict=True)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate keys in the combined test bank')
    temporary = path.with_suffix('.tmp')
    save_query_set(temporary, list(items), dict(
        graph='dblp_proxy15', keys=list(keys), seed=args.seed, excluded_bank=str(excluded_bank),
        fresh_size20=True,
    ))
    temporary.replace(path)
    return queries


def summarize(rows, queries):
    expected = Counter((query.graph.n, query.density) for _, query in queries)
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row['size'], row['density']].append(row)

    results = {}
    for (size, density), count in sorted(expected.items()):
        observations = cohorts[size, density]
        methods = {mode: [r for r in observations if r['mode'] == mode] for mode in MODES}
        modes = {}
        for mode, bucket in methods.items():
            pending = count - len(bucket)
            lower = median([r['fms'] if r['fms'] is not None else max(size, r['steps'] + 1)
                            for r in bucket] + [size] * pending)
            upper = median([r['fms'] if r['fms'] is not None else inf for r in bucket] + [inf] * pending)
            modes[mode] = dict(
                outcomes=dict(Counter(r['outcome'] for r in bucket)), pending=pending,
                median_fms=lower if lower == upper else None,
                median_fms_lower=lower, median_fms_upper=upper if isfinite(upper) else None,
            )

        indexed = {mode: {r['query']: r['fms'] for r in bucket if r['fms'] is not None}
                   for mode, bucket in methods.items()}
        comparisons = {}
        for method, baseline in (('neugn_gql', 'dfs_gql'), ('neugn_gql', 'dfs_dynamic'),
                                 ('dfs_dynamic', 'dfs_gql')):
            a, b = indexed[method], indexed[baseline]
            pairs = [(a[key], b[key]) for key in sorted(a.keys() & b.keys())]
            comparisons[f'{method}_vs_{baseline}'] = dict(
                common=len(pairs), fewer_steps=sum(i < j for i, j in pairs),
                same_steps=sum(i == j for i, j in pairs), more_steps=sum(i > j for i, j in pairs),
                median_step_ratio=median(i / j for i, j in pairs) if pairs else None,
            )
        results[f'{size}_{density}'] = dict(queries=count, modes=modes, pairs=comparisons)
    return dict(paper_reference=PAPER_TABLE, cohorts=results)


def write_summary(out, rows, queries):
    temporary = out / 'summary.tmp'
    dump(temporary, summarize(rows, queries))
    temporary.replace(out / 'summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    parser.add_argument('--paper-queries', type=int, default=100, help='Number of new size-20 queries per density')
    parser.add_argument('--seed', type=int, default=38177)
    parser.add_argument('--step-limit', type=int, help='Optional per-query step cap. Default is unlimited.')
    parser.add_argument('--seconds', type=float, help='Per-attempt wall limit. Resumes inherit the saved limit by default.')
    args = parser.parse_args()
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be finite and positive')
    if args.paper_queries < 1 or args.seed < 0 or (args.step_limit is not None and args.step_limit < 1):
        parser.error('Invalid query count, seed, or step limit')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if saved['args']['graph'] != 'dblp_proxy15' or saved['config'].get('input_variant') != 'paper':
        raise ValueError('Expected a DBLP Paper NeuGN checkpoint')
    excluded = saved['args'].get('exclude_query_bank')
    if not excluded:
        raise ValueError('Checkpoint does not identify the query bank excluded from training')
    excluded_bank = Path(excluded)
    epochs = saved['epoch'] + 1
    config, training = saved['config'], saved['args']
    del saved

    manifest_path = out / 'manifest.json'
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if existing is not None and args.seconds is None:
        args.seconds = existing['settings']['wall_limit']
    settings = dict(graph_sha256=DIGEST, checkpoint_sha256=checksum(args.checkpoint), completed_epochs=epochs,
                    excluded_bank_sha256=checksum(excluded_bank), training_max_size=training['max_size'],
                    navigation_depth=10, seed=args.seed, paper_queries=args.paper_queries,
                    device=args.device, step_limit=args.step_limit, wall_limit=args.seconds)
    if existing is not None:
        previous_settings = existing['settings']
        if ((previous_settings | {'wall_limit': settings['wall_limit']}) != settings
                or not (out / 'queries.json').is_file()
                or checksum(out / 'queries.json') != existing['query_bank_sha256']):
            raise ValueError('Resume requires the original query bank and identical settings except --seconds')
    elif (out / 'records.jsonl').exists() or (out / 'queries.json').exists():
        raise ValueError('Use a fresh output directory or one with its original manifest')

    records_path = out / 'records.jsonl'
    if records_path.exists():
        with records_path.open() as stream:
            records = [json.loads(line) for line in stream]
    else:
        records = []
    finished = {(row['query'], row['mode']) for row in records}
    if len(finished) != len(records):
        raise ValueError('Duplicate records in the existing run')
    graph = load_dblp_proxy15()
    queries = prepare_queries(graph, out, excluded_bank, config.get('max_len', 512)-2, args)
    if existing is None:
        manifest = dict(
            settings=settings, checkpoint=args.checkpoint, excluded_bank=excluded_bank,
            query_bank_sha256=checksum(out / 'queries.json'),
            query_groups={f'{size}_{density}': count for (size, density), count in
                          Counter((q.graph.n, q.density) for _, q in queries).items()},
        )
    else:
        manifest = existing
        if previous_settings['wall_limit'] != args.seconds:
            manifest.setdefault('wall_limit_changes', []).append(dict(
                after_records=len(records), before=previous_settings['wall_limit'], after=args.seconds,
            ))
            manifest['settings'] = settings
    temporary = manifest_path.with_suffix('.tmp')
    dump(temporary, manifest)
    temporary.replace(manifest_path)
    index = NLFIndex(graph)
    model = load_ranker(args.checkpoint, graph, args.device).requires_grad_(False)
    write_summary(out, records, queries)
    print(f'{epochs} saved epochs; {len(queries)} queries; {len(finished)} completed runs', flush=True)

    with records_path.open('a', buffering=1) as stream:
        try:
            for mode in MODES:
                fixed = mode != 'dfs_dynamic'
                for i, (key, query) in enumerate(queries, 1):
                    if (key, mode) in finished:
                        continue
                    space = indexed_space(query.graph, index)
                    verify_embedding(space, query.origin)
                    reorder = (NeuGNReorder(model, query.graph, 10, args.device, domain_only=True)
                               if mode == 'neugn_gql' else None)
                    result = search(space, seconds=args.seconds or inf, step_limit=args.step_limit or inf,
                                    fixed_order=fixed, rank_fixed_candidates=fixed, reorder=reorder)
                    if result['outcome'] == 'unsat':
                        raise AssertionError(f'{mode} rejected a query with a known embedding: {key}')
                    if result['outcome'] == 'sat':
                        verify_embedding(space, result['embedding'])
                    row = dict(query=key, size=query.graph.n, density=query.density, mode=mode,
                               outcome=result['outcome'], fms=result['fms'], steps=result['steps'],
                               wall_limit=args.seconds)
                    json_line(stream, row)
                    records.append(row)
                    if result['outcome'] == 'timeout':
                        print(f"{mode}: {key} timed out after {result['steps']} steps", flush=True)

                    if i % 10 == 0 or i == len(queries):
                        write_summary(out, records, queries)
                        print(f'{mode}: {i}/{len(queries)} queries', flush=True)
        finally:
            write_summary(out, records, queries)
    print(f'Completed DBLP FMS: {out}', flush=True)


if __name__ == '__main__':
    main()
