"""Continue a DBLP steps selector on archived training labels with fixed validation."""

import argparse
from itertools import groupby
import json
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import torch

from data.dblp import DIGEST, load_dblp_proxy15
from experiments.train_branch_selector import (BUCKETS, GAIN_STEP_EDGES, collect, json_line, label_tensors,
                                               prepare, query_keys, read_cases, selector_losses)
from models.branch_selector import BranchSelector, prepare_query
from queries.storage import load_query_set
from search.nlf_index import NLFIndex
from search.selector_checks import DeviceGraph


def archived_batches(source, through_epoch, seen, label_count):
    def completed_rows(stream):
        for line in stream:
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            if int(row['query'].split('_', 1)[0].removeprefix('epoch')) > through_epoch:
                break
            yield row

    batches = []
    current_epoch = None
    with (source/'train_labels.jsonl').open() as stream:
        for key, rows in groupby(completed_rows(stream), key=lambda row: row['query']):
            epoch = key.split('_', 1)[0]
            if epoch != current_epoch:
                entries, meta = load_query_set(source/'training_queries'/f'{epoch}.json')
                if meta['graph'] != 'dblp_proxy15':
                    raise ValueError(f'Unexpected graph in {epoch}')
                catalog = dict(zip(meta['keys'], entries, strict=True))
                current_epoch = epoch
            entry = catalog[key]
            if any(k in seen for k in query_keys(entry)):
                raise ValueError(f'Training query overlaps held-out queries: {key}')
            batches.append((prepare_query(entry.graph, 'cpu', label_count), label_tensors(list(rows), 'steps', 'cpu')))
    if not batches:
        raise ValueError('No archived training states in the completed epochs')
    return batches


@torch.inference_mode()
def validate(model, batches, device, edges, levels):
    model.eval()
    total = torch.zeros(2, device=device)
    count = 0
    for query, batch in batches:
        gain, bucket = selector_losses(model, query, batch, 'steps', edges, levels)
        count += len(batch[0])
        total += torch.stack((gain, bucket)) * len(batch[0])
    gain, bucket = (total / count).tolist()
    return dict(loss=gain + .15 * bucket, gain_loss=gain, bucket_loss=bucket, states=count, queries=len(batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='One online training directory, e.g. train_48_64')
    parser.add_argument('--query-dir', type=Path, help='Override the query bank path from the original manifest')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--validate-every', type=int, default=20)
    parser.add_argument('--validation-states', type=int, default=8, help='Maximum labeled validation states per query')
    parser.add_argument('--lr', type=float, default=.0001)
    args = parser.parse_args()
    if min(args.epochs, args.validate_every, args.validation_states, args.lr) <= 0:
        parser.error('Epochs, validation interval, sample count and learning rate must be positive')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    previous = json.loads((args.source/'manifest.json').read_text())
    config = SimpleNamespace(**previous['params'])
    if (previous['graph_sha256'] != DIGEST or config.objective != 'steps' or not config.fresh_train_queries
            or config.train_example_limit is not None):
        parser.error('Expected an online DBLP steps run with its full archived labels')
    config.query_dir = args.query_dir or Path(config.query_dir)
    checkpoint = torch.load(args.source/'selector.pt', map_location='cpu', weights_only=True)
    if (checkpoint['graph_sha256'] != DIGEST or checkpoint['objective'] != 'steps'
            or checkpoint.get('fragment_check', 'enumerate') != getattr(config, 'fragment_check', 'enumerate')
            or tuple(checkpoint['gain_step_edges']) != GAIN_STEP_EDGES):
        parser.error('Checkpoint does not match the DBLP steps objective')
    source_epoch = checkpoint['epoch']
    seen = set()
    cases, digests = read_cases(config, include_train=False, seen=seen)
    if (any(previous['splits'][split] != [case.key for case in cases[split]] for split in ('validation', 'test'))
            or any(previous['query_sha256'].get(name) != digest for name, digest in digests.items())):
        parser.error('The original validation and test banks must match their hashes and split IDs')
    graph = load_dblp_proxy15()
    torch.manual_seed(config.seed)
    model = BranchSelector(graph.degree, graph.num_labels, image_embeddings=checkpoint['image_embeddings'],
                           gain_buckets=len(GAIN_STEP_EDGES))
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    model.to(device)
    batches = archived_batches(args.source, source_epoch, seen, graph.num_labels)
    train_states = sum(len(batch[0]) for _, batch in batches)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(source=str(args.source.resolve()), source_epoch=source_epoch, training_states=train_states,
                    training_queries=len(batches), lr=args.lr, epochs=args.epochs, validation_queries=previous['splits']['validation'],
                    validation_states_per_query=args.validation_states, validation_seed=config.seed+1,
                    optimizer='fresh AdamW and SparseAdam')
    (args.out/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(f'Loaded epoch {source_epoch}: {train_states} archived states from {len(batches)} queries', flush=True)
    index = NLFIndex(graph)
    use_prefix = config.checks == 'prefix' or (config.checks == 'auto' and device.type == 'cuda')
    device_graph = DeviceGraph(graph, device) if use_prefix else None
    config.train_states = args.validation_states
    validation = []
    rng = Random(config.seed+1)
    with (args.out/'validation_labels.jsonl').open('w', buffering=1) as stream:
        for case in cases['validation']:
            space, query, checker, _, _ = prepare(case, index, config, device, device_graph, graph.num_labels)
            rows = collect(case, space, query, checker, config, stream, rng)
            if rows:
                validation.append((query, label_tensors(rows, 'steps', device)))
            print(f'validation trace {case.key}: {len(rows)} states', flush=True)
    if not validation:
        raise ValueError('No validation states reached the original trigger')
    del index, device_graph
    embedding = model.image.weight if model.image is not None else None
    optimizers = [torch.optim.AdamW([p for p in model.parameters() if p is not embedding], lr=args.lr)]
    if embedding is not None:
        optimizers.append(torch.optim.SparseAdam([embedding], lr=args.lr))
    edges = torch.tensor(BUCKETS, device=device)
    levels = torch.tensor(GAIN_STEP_EDGES, device=device)
    rng = Random(config.seed)
    best = float('inf')
    first = None
    with (args.out/'loss.jsonl').open('w', buffering=1) as log:
        for epoch in range(args.epochs+1):
            if epoch:
                model.train()
                started = perf_counter()
                train_loss = torch.zeros((), device=device)
                for query, batch in rng.sample(batches, len(batches)):
                    for optimizer in optimizers:
                        optimizer.zero_grad(set_to_none=True)
                    gain, bucket = selector_losses(model, query.to(device), tuple(x.to(device) for x in batch),
                                                   'steps', edges, levels)
                    loss = gain + .15 * bucket
                    loss.backward()
                    for optimizer in optimizers:
                        optimizer.step()
                    train_loss += loss.detach() * len(batch[0])
                print(f'replay epoch {epoch}: train_loss={float(train_loss/train_states):.6f} '
                      f'seconds={perf_counter()-started:.1f}', flush=True)
            if epoch % args.validate_every == 0 or epoch == args.epochs:
                result = dict(epoch=epoch, **validate(model, validation, device, edges, levels))
                json_line(log, result)
                print(json.dumps(result), flush=True)
                state = dict(model=model.state_dict(), epoch=source_epoch+epoch, replay_epochs=epoch,
                             objective='steps', gain_step_edges=GAIN_STEP_EDGES, graph='dblp_proxy15',
                             graph_sha256=DIGEST, image_embeddings=embedding is not None,
                             fragment_check=getattr(config, 'fragment_check', 'enumerate'))
                names = ['selector.pt']
                if not epoch:
                    first = result
                    names.append('baseline.pt')
                if result['loss'] < best:
                    names.append('best.pt')
                for name in names:
                    temporary = args.out/(name+'.tmp')
                    torch.save(state, temporary)
                    temporary.replace(args.out/name)
                best = min(best, result['loss'])
    report = dict(before=first, after=result, best_loss=best, loss_delta=result['loss']-first['loss'])
    (args.out/'validation_comparison.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
