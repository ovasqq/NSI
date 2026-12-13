"""Evaluate a DBLP NeuGN checkpoint on a fixed masked-query sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data.dblp import DIGEST, load_dblp_proxy15
from models.neugn import NeuGN, NeuGNConfig
from train.dataset import TrainingStream, collate_examples, make_example


@torch.inference_mode()
def evaluate(model, stream, count, batch_size, seed, device):
    rng = np.random.default_rng(seed)
    digest = sha256()
    examples = 0
    loss = top1 = top10 = 0.
    pending = []
    for start in rng.permutation(stream.starts):
        sample = make_example(stream.g, int(start), int(stream.comp[start]), rng,
                              stream.min_size, stream.max_size, paper_input=model.cfg.paper_input)
        if sample is None:
            continue
        pending.append(sample)
        if len(pending) != batch_size and examples + len(pending) < count:
            continue
        batch = collate_examples(pending)
        for tensor in batch.values():
            digest.update(tensor.numpy().tobytes())
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
        logits = model(batch)
        truth = batch['target']
        hits = logits.topk(min(10, logits.shape[1]), dim=1).indices == truth[:, None]
        loss += F.cross_entropy(logits, truth, reduction='sum').item()
        top1 += hits[:, 0].sum().item()
        top10 += hits.any(dim=1).sum().item()
        examples += len(pending)
        pending.clear()
        if examples == count:
            break
    if examples != count:
        raise ValueError(f'Collected only {examples}/{count} validation examples')
    return dict(examples=examples, loss=loss/examples, top1=top1/examples, top10=top10/examples,
                validation_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--examples', type=int, default=4096)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--seed', type=int, default=74109)
    args = parser.parse_args()
    if min(args.examples, args.batch) < 1:
        parser.error('--examples and --batch must be positive')
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved = checkpoint['args']
    if saved['graph'] != 'dblp_proxy15' or args.seed == saved['seed']:
        parser.error('Expected a DBLP checkpoint and a validation seed distinct from training')
    epoch = checkpoint['epoch'] + 1
    model = NeuGN(NeuGNConfig(**checkpoint['config']))
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    graph = load_dblp_proxy15()
    stream = TrainingStream(graph, args.seed, min_size=saved['min_size'], max_size=saved['max_size'])
    result = evaluate(model.to(args.device).eval(), stream, args.examples, args.batch, args.seed, args.device)
    result.update(epoch=epoch, seed=args.seed, graph_sha256=DIGEST, checkpoint=str(args.checkpoint.resolve()),
                  input_variant=model.cfg.input_variant,
                  sizes=[stream.min_size, stream.max_size])
    text = json.dumps(result, indent=2) + '\n'
    args.out.write_text(text)
    print(text, end='', flush=True)


if __name__ == '__main__':
    main()
