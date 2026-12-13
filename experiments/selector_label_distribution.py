"""Summarize DBLP selector label archives without loading models or PyTorch."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path


STEP_BUCKETS = (16, 64, 256, 1024)
SAVE_THRESHOLDS = (128, 512, 2048)


def summarize(path, through_epoch):
    def rows(stream):
        for line in stream:
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            tag = row['query'].split('_', 1)[0]
            epoch = int(tag.removeprefix('epoch')) if tag.startswith('epoch') else None
            if through_epoch is not None and epoch is None:
                raise ValueError('--through-epoch requires fresh-query epoch IDs')
            if through_epoch is not None and epoch > through_epoch:
                break
            yield row

    tables = defaultdict(Counter)
    with path.open() as stream:
        for query, batch in groupby(rows(stream), key=lambda row: row['query']):
            parts = query.split('_')
            epoch = parts.pop(0) if parts[0].startswith('epoch') else None
            size, density, _ = parts
            group = f'{size}_{density}'
            total = Counter(queries_with_states=1)
            for row in batch:
                counts = Counter(states=1)
                steps = row['baseline_steps']
                complete = row['baseline_outcome'] in ('unsat', 'sat')
                bucket = bisect_right(STEP_BUCKETS, steps)
                counts[f'dfs_bucket_{bucket}' if complete or bucket == len(STEP_BUCKETS)
                       else f'dfs_bucket_at_least_{bucket}_censored'] += 1
                counts['dfs_censored'] += not complete
                counts['dfs_complete_below_128'] += complete and steps < 128
                counts[f'dfs_outcome_{row["baseline_outcome"]}'] += 1
                proofs = set()
                for action in row['actions']:
                    if action is None:
                        counts['masked_candidate_slots'] += 1
                        continue
                    family = 'full' if action['action'] == 'FULL' else 'fragment'
                    counts[f'{family}_calls'] += 1
                    counts[f'{family}_{action["outcome"]}'] += 1
                    if action['outcome'] == 'unsat':
                        proofs.add(family)
                        counts[f'{family}_positive_measured_time'] += action['saved_seconds'] > 0
                    for threshold in SAVE_THRESHOLDS:
                        if action['saved_steps'] >= threshold:
                            label = 'positive'
                        elif action['savings_lower_bound']:
                            label = 'censored'
                        else:
                            label = 'negative'
                        counts[f'{family}_{label}_{threshold}'] += 1
                proof_type = {0: 'none', 2: 'both'}.get(len(proofs))
                if proof_type is None:
                    proof_type = next(iter(proofs)) + '_only'
                counts[f'proof_{proof_type}'] += 1
                counts['proof_but_dfs_below_128'] += bool(proofs) and complete and steps < 128
                for threshold in SAVE_THRESHOLDS:
                    counts[f'any_proof_{threshold}'] += bool(proofs) and steps >= threshold
                    counts[f'cannot_reach_{threshold}_with_measured_actions'] += (
                        not proofs or (complete and steps < threshold))
                total.update(counts)
                tables[f'depth/{row["depth"]}'].update(counts)
                tables[f'size_density_depth/{group}/{row["depth"]}'].update(counts)
            tables['all'].update(total)
            tables[f'size_density/{group}'].update(total)
            if epoch is not None:
                tables[f'epoch/{epoch}'].update(total)
    return dict(source=str(path), through_epoch=through_epoch, thresholds=SAVE_THRESHOLDS,
                bucket_edges=STEP_BUCKETS, groups=dict(sorted(tables.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='Original train_labels.jsonl')
    parser.add_argument('--through-epoch', type=int, help='Include this epoch and all earlier epochs')
    args = parser.parse_args()
    result = summarize(args.path, args.through_epoch)
    if not result['groups']:
        parser.error('No complete label records in the selected range')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
