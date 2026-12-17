"""Compare DBLP Paper NeuGN with dynamic DFS on an excluded query bank."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.benchmark_dblp_night import load_ranker, run_timed
from experiments.run_dblp_followup import checksum
from experiments.run_dblp_night import dump
from queries.storage import load_query_set, save_query_set
from search.nlf_index import NLFIndex


def report(directory, phase_args):
    with (directory/'trials.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    def cost(row):
        return row['seconds'] if row['solved'] else phase_args.seconds

    cohorts = defaultdict(list)
    for row in rows:
        cohorts['all'].append(row)
        cohorts[str(row['size'])].append(row)
        cohorts[f"{row['size']}_{row['density']}"].append(row)

    output = {}
    for group, group_rows in cohorts.items():
        indexed = {(row['query'], row['repeat'], row['mode']): row for row in group_rows}
        pairs = [(dfs, indexed[dfs['query'], dfs['repeat'], 'neugn'])
                 for dfs in group_rows if dfs['mode'] == 'dfs']
        shared = [(dfs, model) for dfs, model in pairs if dfs['solved'] and model['solved']]
        gains = defaultdict(list)
        for dfs, neugn in pairs:
            gains[dfs['query']].append(1000 * (cost(dfs) - cost(neugn)))
        per_query = np.array([np.mean(repeats) for repeats in gains.values()])
        rng = np.random.default_rng(76732)
        samples = rng.choice(per_query, size=(2500, len(per_query))).mean(axis=1)
        output[group] = dict(
            queries=len(gains), trials=len(pairs),
            dfs_solved=sum(dfs['solved'] for dfs, _ in pairs),
            neugn_solved=sum(model['solved'] for _, model in pairs),
            gained=sum(model['solved'] and not dfs['solved'] for dfs, model in pairs),
            lost=sum(dfs['solved'] and not model['solved'] for dfs, model in pairs),
            dfs_capped_mean_ms=1000*float(np.mean([cost(dfs) for dfs, _ in pairs])),
            neugn_capped_mean_ms=1000*float(np.mean([cost(model) for _, model in pairs])),
            neugn_capped_gain_ms=float(per_query.mean()),
            bootstrap95_gain_ms=np.quantile(samples, [.025, .975]).tolist(),
            common_solved=len(shared),
            common_median_step_ratio=median(model['fms']/dfs['fms'] for dfs, model in shared) if shared else None,
            common_fewer_steps=sum(model['fms'] < dfs['fms'] for dfs, model in shared),
            common_more_steps=sum(model['fms'] > dfs['fms'] for dfs, model in shared),
            dfs_wall_censored=sum(dfs['outcome'] == 'timeout' or
                                  dfs['outcome'] == 'sat' and not dfs['solved'] for dfs, _ in pairs),
            neugn_wall_censored=sum(model['outcome'] == 'timeout' or
                                    model['outcome'] == 'sat' and not model['solved'] for _, model in pairs),
            rank_calls=sum(model['rank_calls'] for _, model in pairs),
            rank_seconds=sum(model['rank_seconds'] for _, model in pairs),
        )
    dump(directory/'comparison.json', output)
    for group in ('24', '32', 'all'):
        print(f'{directory.name} {group}: {json.dumps(output[group])}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0', choices=('cuda:0', 'cpu'))
    options = parser.parse_args()
    checkpoint, out = options.checkpoint, options.out
    out.mkdir(parents=True, exist_ok=True)
    if any((out / phase).exists() for phase in ('timed', 'step_diagnostic')):
        parser.error('--out must be a fresh benchmark directory')

    torch.set_num_threads(1)

    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    config = saved['args']
    if config['graph'] != 'dblp_proxy15' or saved['config'].get('input_variant') != 'paper':
        raise ValueError(f'Expected a DBLP NeuGN Paper checkpoint: {checkpoint}')
    epochs = saved['epoch'] + 1
    source = config.get('exclude_query_bank')
    if not source:
        raise ValueError('Checkpoint metadata does not identify the query bank excluded from training.')
    source = Path(source)
    del saved

    entries, metadata = load_query_set(source)
    if metadata.get('graph') != 'dblp_proxy15':
        raise ValueError(f'Expected a DBLP query bank: {source}')
    chosen = [(key, entry) for key, entry in zip(metadata['keys'], entries, strict=True)
              if entry.graph.n in (24, 32)]
    groups = Counter((entry.graph.n, entry.density) for _, entry in chosen)
    if set(groups) != {(size, density) for size in (24, 32) for density in ('dense', 'sparse')}:
        raise ValueError(f'Excluded bank does not contain all four requested groups: {groups}')
    keys, queries = zip(*chosen, strict=True)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate query keys in the excluded bank.')
    bank = out/'queries_24_32.json'
    save_query_set(bank, list(queries), dict(metadata, keys=list(keys)))
    print(f'Checkpoint: {checkpoint}, {epochs} completed epochs', flush=True)
    print(f'Queries excluded from training: {len(queries)}, {dict(groups)}', flush=True)

    graph = load_dblp_proxy15()
    index = NLFIndex(graph)
    model = load_ranker(checkpoint, graph, options.device)
    if options.device.startswith('cuda'):
        torch.cuda.synchronize(options.device)
    modes = [(name, name, 'skip', 128, False) for name in ('dfs', 'neugn')]
    args = SimpleNamespace(device=options.device, rank_depth=10, repeats=3, steps=100_000,
                           seconds=2., fragment_budget=256, seed=76732)
    diagnostic = SimpleNamespace(**(vars(args) | dict(seconds=20., repeats=1)))
    dump(out/'manifest.json', dict(
        graph_sha256=DIGEST, checkpoint=checkpoint, checkpoint_sha256=checksum(checkpoint),
        completed_epochs=epochs, excluded_bank=source, query_bank_sha256=checksum(bank),
        queries_by_group={f'{n}_{density}': count for (n, density), count in sorted(groups.items())},
        timed=vars(args), step_diagnostic=vars(diagnostic),
    ))

    for name, phase_args in [('timed', args), ('step_diagnostic', diagnostic)]:
        directory = out/name
        run_timed(bank, index, None, model, None, modes, phase_args, directory)
        report(directory, phase_args)
    print(f'Completed DBLP Paper vs dynamic DFS: {out}', flush=True)


if __name__ == '__main__':
    main()
