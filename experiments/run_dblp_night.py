"""Phases of the DBLP checkpoint, ranking and selector comparison."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.benchmark_dblp_night import (
    MODES, calibrate, labels, load_bank, load_ranker, load_selector, run_timed,
)
from experiments.train_branch_selector import json_line, query_keys
from models.encoding import NUM_QVERT, encode_query, encode_state
from models.neugn import NeuGN, NeuGNConfig
from queries.euler import euler_sequence
from queries.random_walk import sample_query
from queries.storage import load_query_set, save_query_set
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph
from train.dataset import collate_examples
from train.train_neugn import save_checkpoint, train_step


CORE = MODES[:4]
RANK_SIZES = (32, 48, 64)


def dump(path, value):
    path.write_text(json.dumps(value, default=str, indent=2) + '\n')


def bank(graph, out, name, sizes, count, seed, max_len, seen, *, graph_name='dblp_proxy15'):
    entries, keys = [], []
    for size in sizes:
        for density in ('dense', 'sparse'):
            rng = np.random.default_rng([seed, size, int(density == 'sparse')])
            added = 0
            for _ in range(200_000):
                query = sample_query(graph, size, rng)
                if query is None or query.density != density:
                    continue
                if query.graph.m + 1 > max_len or (
                    2 * query.graph.m + 1 > max_len and len(euler_sequence(query.graph)) > max_len
                ):
                    continue
                signatures = query_keys(query)
                if any(key in seen for key in signatures):
                    continue
                entries.append(query)
                keys.append(f'{name}_{size}_{density}_{added}')
                seen.update(signatures)
                added += 1
                if added == count:
                    break
            if added != count:
                raise ValueError(f'{name}: sampled {added}/{count} queries for {size} {density}')
    path = out/f'{name}.json'
    save_query_set(path, entries, dict(keys=keys, seed=seed, max_len=max_len, graph=graph_name))
    print(f'{name}: {len(entries)} queries', flush=True)
    return sha256(path.read_bytes()).hexdigest()


def banks(graph, args):
    cfg = torch.load(args.neugn, weights_only=True, map_location='cpu', mmap=True)['config']
    if (cfg['num_g'], cfg['num_labels']) != (graph.n, graph.num_labels):
        raise ValueError('NeuGN vocabulary does not match DBLP')
    specs = [
        ('test32', (32,), args.test32_queries),
        ('test_large', (48, 64), args.test_queries),
        ('rank_validation', RANK_SIZES, args.rank_validation_queries),
        ('gate_validation', (48, 64), args.validation_queries),
        ('gate_train', (16, 24, 32, 40, 48, 64), args.train_queries),
    ]
    args.out.joinpath('banks').mkdir()
    seen = set()
    digests = {name: bank(graph, args.out/'banks', name, sizes, count, args.seed+i, cfg['max_len'], seen)
               for i, (name, sizes, count) in enumerate(specs)}
    dump(args.out/'manifest.json', dict(parameters=vars(args), graph_sha256=DIGEST, modes=MODES,
         rank_sizes=RANK_SIZES, rank_train_seed_base=args.seed+len(specs),
         banks_sha256=digests, dfs_label_clock='steps_only',
         positives='FULL proves UNSAT and saves >=128 DFS steps or >=16 NeuGN calls'))


def masked_examples(entries, num_g, rng, masks=1, *, paper_input=False):
    examples = []
    for query in entries:
        sequence = euler_sequence(query.graph)
        # A closed Euler circuit can start at a randomly chosen occurrence.
        cycle = sequence[:-1]
        if not cycle:
            cycle = sequence
        for _ in range(masks):
            start = int(rng.integers(len(cycle)))
            rotated = cycle[start:] + cycle[:start] + [cycle[start]]
            encoded = encode_query(query.graph, rotated, paper_input=paper_input)
            n = query.graph.n
            k = int(rng.integers(1, n+1))
            hidden = rng.choice(n, k, replace=False)
            target = int(hidden[0])
            mapping = list(query.origin)
            for u in hidden:
                mapping[u] = -1
            state = encode_state(encoded, mapping, target, int(rng.integers(NUM_QVERT)), num_g)
            examples.append((len(rotated), (state, query.origin[target])))
    return examples


def batches(examples, size, rng):
    # Shuffle locally length-sorted batches, limiting wasted attention on padding.
    rng.shuffle(examples)
    for offset in range(0, len(examples), size*8):
        group = sorted(examples[offset:offset+size*8], key=lambda example: example[0])
        packed = [group[i:i+size] for i in range(0, len(group), size)]
        rng.shuffle(packed)
        for batch in packed:
            yield collate_examples([item for _, item in batch])


def pick_batch(model, optimizer, examples, args):
    size = min(args.rank_batch, len(examples))
    if torch.device(args.device).type != 'cuda':
        return size
    worst = sorted(examples, key=lambda example: example[0], reverse=True)
    while size:
        try:
            batch = collate_examples([item for _, item in worst[:size]])
            batch = {key: tensor.to(args.device) for key, tensor in batch.items()}
            loss = F.cross_entropy(model(batch), batch['target'])
            loss.backward()
        except torch.OutOfMemoryError:
            print(f'NeuGN memory pilot: batch {size} exceeded GPU budget', flush=True)
        else:
            optimizer.zero_grad(set_to_none=True)
            print(f'NeuGN memory pilot: batch {size}', flush=True)
            return size
        finally:
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        size //= 2
    raise RuntimeError('NeuGN memory pilot could not fit a single example')


@torch.inference_mode()
def masked_loss(model, examples, size, device):
    total = 0.
    for batch in batches(list(examples), size, np.random.default_rng(0)):
        batch = {key: tensor.to(device) for key, tensor in batch.items()}
        total += F.cross_entropy(model(batch), batch['target'], reduction='sum').item()
    loss = total / len(examples)
    if not isfinite(loss):
        raise ValueError('NeuGN validation loss is non-finite')
    return loss


def finetune(graph, args):
    out = args.out/'rank'
    out.mkdir()
    source = torch.load(args.neugn, map_location='cpu', weights_only=True, mmap=True)
    if source['args']['graph'] != 'dblp_proxy15':
        raise ValueError('Source optimizer is not a DBLP checkpoint')
    model = NeuGN(NeuGNConfig(**source['config']))
    model.load_state_dict(source['model'])
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=source['args']['lr'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=source['sched']['gamma'])
    optimizer.load_state_dict(source['opt'])
    scheduler.load_state_dict(source['sched'])
    start = source['epoch'] + 1
    checkpoint_args = SimpleNamespace(**(source['args'] | dict(min_size=32, max_size=64, sizes=RANK_SIZES)))
    del source
    bank_dir = args.out/'banks'
    manifest = json.loads((args.out/'manifest.json').read_text())
    seen = set()
    for name in manifest['banks_sha256']:
        queries, _ = load_query_set(bank_dir/f'{name}.json')
        seen.update(key for query in queries for key in query_keys(query))
    entries, _ = load_query_set(bank_dir/'rank_validation.json')
    validation = masked_examples(entries, graph.n, np.random.default_rng(args.seed), masks=4,
                                 paper_input=model.cfg.paper_input)
    validation_batch = min(16, args.rank_batch)
    model.eval()
    initial_loss = masked_loss(model, validation, validation_batch, args.device)
    reference_loss = initial_loss
    best = None
    stale = 0
    stop_reason = 'epoch_limit'

    with (out/'progress.jsonl').open('w', buffering=1) as log:
        def record(event):
            json_line(log, event)
            print(json.dumps(event), flush=True)

        record(dict(event='validation', epoch=start, fine_tune_epochs=0, validation_loss=initial_loss))
        for offset in range(1, args.rank_epochs+1):
            epoch = start+offset
            tick = perf_counter()
            rng = np.random.default_rng([args.seed, epoch])
            name = f'rank_train_{offset:02d}'
            digest = bank(graph, bank_dir, name, RANK_SIZES, args.rank_train_queries,
                          manifest['rank_train_seed_base']+offset-1, model.cfg.max_len, seen)
            entries, _ = load_query_set(bank_dir/f'{name}.json')
            examples = masked_examples(entries, graph.n, rng, args.rank_masks,
                                       paper_input=model.cfg.paper_input)
            model.train()
            size = pick_batch(model, optimizer, examples, args)
            scores = [train_step(model, optimizer, batch, args.device) for batch in batches(examples, size, rng)]
            scheduler.step()
            record(dict(event='train', epoch=epoch, fine_tune_epochs=offset, samples=len(examples),
                        batch=size, lr=scheduler.get_last_lr()[0], bank_sha256=digest,
                        train_loss=sum(s[1] for s in scores)/len(examples), train_seconds=perf_counter()-tick))
            if offset % args.rank_validate_every != 0 and offset != args.rank_epochs:
                continue
            model.eval()
            loss = masked_loss(model, validation, validation_batch, args.device)
            improved = reference_loss - loss >= args.rank_min_delta
            if improved:
                reference_loss = loss
                stale = 0
            else:
                stale += 1
            new_best = best is None or loss < best['validation_loss']
            if new_best:
                save_checkpoint(out/'best.pt', model, optimizer, scheduler, epoch-1, checkpoint_args)
                best = dict(epoch=epoch, fine_tune_epochs=offset, validation_loss=loss)
            record(dict(event='validation', epoch=epoch, fine_tune_epochs=offset, validation_loss=loss,
                        saved_best=new_best, significant_improvement=improved, validations_without_improvement=stale))
            if stale >= args.rank_patience:
                stop_reason = 'validation_plateau'
                break
        selection = dict(selected=best, checkpoint=str(out/'best.pt'), initial_validation_loss=initial_loss,
                         completed_fine_tune_epochs=offset, stop_reason=stop_reason)
        dump(out/'selection.json', selection)
        record(dict(event='stopped', **selection))


def compare_rankers(before, after):
    def trials(folder):
        with (folder/'trials.jsonl').open() as stream:
            rows = map(json.loads, stream)
            return {(r['query'], r['repeat'], r['mode']): r for r in rows if r['mode'].startswith('neugn')}

    old, new = trials(before), trials(after)
    if old.keys() != new.keys():
        raise ValueError('NeuGN comparison requires identical trials')
    result = {}
    for _, _, mode in old:
        if mode in result:
            continue
        pairs = [(row, new[key]) for key, row in old.items() if row['mode'] == mode]
        cohorts = sorted({(a['size'], a['density']) for a, _ in pairs})
        groups = {'all': pairs}
        groups.update({f'{z}_{d}': [(a,b) for a,b in pairs if (a['size'], a['density']) == (z,d)]
                       for z, d in cohorts})
        result[mode] = {name: dict(
            trials=len(group), gained=sum(b['solved'] and not a['solved'] for a,b in group),
            lost=sum(a['solved'] and not b['solved'] for a,b in group),
            seconds_before=sum(a['seconds'] for a,_ in group),
            seconds_after=sum(b['seconds'] for _,b in group),
            median_trial_seconds_saved=median(a['seconds']-b['seconds'] for a,b in group))
            for name, group in groups.items()}
    return result


def collect(args, index, device_graph, ranker, selector, split, ranking):
    cases, _ = load_bank(args.out/f'banks/gate_{split}.json')
    name = f'{ranking}_{split}_labels.jsonl'
    with (args.out/name).open('w', buffering=1) as stream:
        return labels(cases, index, device_graph, ranker, selector, args, stream,
                      validation=split == 'validation', rankings=(ranking,))[ranking]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('banks', 'before', 'fit', 'dfs-labels', 'final'))
    for name in ('neugn', 'selector', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--rank-min-delta', type=float, default=.001,
                        help='Minimum cumulative improvement in validation loss that resets patience.')
    for name, default in dict(rank_depth=10, test32_queries=120, test_queries=80, train_queries=16,
                              validation_queries=20, rank_validation_queries=8, rank_train_queries=512,
                              rank_masks=8, rank_epochs=100, rank_batch=256, rank_validate_every=10,
                              rank_patience=2,
                              repeats=2, label_steps=6000, replay_steps=4096, samples=3, steps=100000,
                              seed=74051).items():
        parser.add_argument('--'+name.replace('_', '-'), type=int, default=default)
    args = parser.parse_args()
    if any(value <= 0 for value in vars(args).values() if isinstance(value, (int, float))):
        parser.error('Counts and budgets must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.arc_rounds, args.fragment_budget = 16, 4096
    graph = load_dblp_proxy15()
    if args.phase == 'banks':
        banks(graph, args)
        return
    if args.phase == 'fit':
        if torch.device(args.device).type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(.82, args.device)
            torch.set_float32_matmul_precision('high')
        finetune(graph, args)
        return
    index = NLFIndex(graph)
    device_graph = DeviceGraph(graph, args.device)
    bank32 = args.out/'banks/test32.json'
    large = args.out/'banks/test_large.json'
    if args.phase == 'before':
        ranker = load_ranker(args.neugn, graph, args.device)
        for bank_path in (bank32, large):
            run_timed(bank_path, index, device_graph, ranker, None, CORE, args,
                      args.out/f'before_{bank_path.stem}')
    elif args.phase == 'dfs-labels':
        selector = load_selector(args.selector, graph, args)
        collect(args, index, device_graph, None, None, 'train', 'dfs')
        collect(args, index, device_graph, None, selector, 'validation', 'dfs')
    else:
        ranker = load_ranker(args.out/'rank/best.pt', graph, args.device)
        selector = load_selector(args.selector, graph, args)
        run_timed(bank32, index, device_graph, ranker, None, CORE, args, args.out/'after_test32')
        run_timed(large, index, device_graph, ranker, None, CORE, args, args.out/'after_large_core')
        dump(args.out/'rank_comparison.json', dict(
            size32=compare_rankers(args.out/'before_test32', args.out/'after_test32'),
            sizes48_64=compare_rankers(args.out/'before_test_large', args.out/'after_large_core')))
        sets = {}
        for split in ('train', 'validation'):
            dfs = (args.out/f'dfs_{split}_labels.jsonl').read_text().splitlines()
            sets[split] = dict(dfs=[json.loads(line) for line in dfs],
                               neugn=collect(args, index, device_graph, ranker, None, split, 'neugn'))
        calibration = calibrate(sets['train'], sets['validation'])
        dump(args.out/'calibration.json', calibration)
        run_timed(large, index, device_graph, ranker, selector, MODES, args, args.out/'after_test_large', calibration)


if __name__ == '__main__':
    main()
