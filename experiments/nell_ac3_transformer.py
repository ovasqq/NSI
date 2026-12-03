"""A graph-aware, multi-task transformer for shallow DFS states."""

import json
from collections import Counter
from itertools import islice
from math import log1p
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.nell_ac3_predict import TARGETS, dump, select_thresholds, threshold_stats


TOKEN_FEATURES = (
    "assigned", "just_assigned", "log_query_degree", "log_residual_degree",
    "log_initial_domain_size", "log_current_domain_size", "log_last_domain_drop",
    "log_mean_target_degree", "log_max_target_degree", "domain_is_singleton",
)


def vertex_encoding(space):
    """Reuse static query structure across states from the same query."""
    q = space.q
    initial_widths = [log1p(len(domain)) for domain in space.cand_set]
    degrees = [log1p(int(degree)) for degree in q.degree]

    def encode(domains, parent, mapping):
        tokens = []
        for u in range(q.n):
            domain = domains.get(u)
            if domain is None:
                images = (mapping[u],)
                width, drop = 0, 0
            else:
                images = tuple(islice(domain, 8))
                width, drop = len(domain), len(parent[u]) - len(domain)
            image_degrees = [int(space.g.degree[v]) for v in images]
            tokens.append([int(domain is None), int(domain is None and u in parent),
                           degrees[u], log1p(len(q.adj_set[u] & domains.keys())),
                           initial_widths[u], log1p(width), log1p(drop),
                           log1p(sum(image_degrees) / len(image_degrees)),
                           log1p(max(image_degrees)), int(width == 1)])
        return {"tokens": tokens}

    return encode


class BranchAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.relation = nn.Embedding(4, heads)
        self.norm_attention = nn.LayerNorm(width)
        self.norm_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(2 * width, width))

    def forward(self, tokens, relations, valid):
        batch, length, width = tokens.shape
        q, k, v = self.qkv(self.norm_attention(tokens)).reshape(
            batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.relation(relations).permute(0, 3, 1, 2).to(q.dtype)
        bias = bias.masked_fill(~valid[:, None, None, :], float("-inf"))
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                                 dropout_p=.1 if self.training else 0.)
        tokens = tokens + self.out(context.transpose(1, 2).reshape(batch, length, width))
        return tokens + self.ffn(self.norm_ffn(tokens))


class BranchTransformer(nn.Module):
    def __init__(self, labels, state_width, width=64, heads=4, layers=3):
        super().__init__()
        self.label_embedding = nn.Embedding(labels, width)
        self.token_input = nn.Linear(len(TOKEN_FEATURES), width)
        self.layers = nn.ModuleList(BranchAttention(width, heads) for _ in range(layers))
        self.state_input = nn.Sequential(nn.Linear(state_width, width), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width),
                                  nn.GELU(), nn.Linear(width, len(TARGETS)))

    def forward(self, tokens, labels, relations, valid, state):
        hidden = self.token_input(tokens) + self.label_embedding(labels)
        for layer in self.layers:
            hidden = layer(hidden, relations, valid)
        pooled = (hidden * valid[:, :, None]).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return self.head(torch.cat((pooled, self.state_input(state)), dim=1))


def query_structure(query, width):
    adjacency = np.zeros((query.n, query.n), dtype=np.int32)
    for u, neighbors in enumerate(query.adj):
        adjacency[u, neighbors] = 1
    relations = np.full((width, width), 3, dtype=np.uint8)
    core = relations[:query.n, :query.n]
    core[(adjacency @ adjacency) > 0] = 2
    core[adjacency > 0] = 1
    np.fill_diagonal(core, 0)
    labels = np.zeros(width, dtype=np.int64)
    labels[:query.n] = query.labels
    return labels, relations, np.arange(width) < query.n


class BranchData:
    def __init__(self, path, structures):
        self.rows, tokens, states, targets = [], [], [], []
        width = len(next(iter(structures.values()))[0])
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                values = np.asarray(row.pop("tokens"), dtype=np.float32)
                padded = np.zeros((width, len(TOKEN_FEATURES)), dtype=np.float32)
                padded[:len(values)] = values
                tokens.append(padded)
                states.append(row.pop("features"))
                targets.append([float(row[name]) if row[name] is not None else -1. for name in TARGETS])
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No sampled states in {path}")
        self.tokens = torch.from_numpy(np.stack(tokens))
        self.states = torch.tensor(states, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        keys = tuple(structures)
        by_key = {key: i for i, key in enumerate(keys)}
        self.query_ids = torch.tensor([by_key[row["query"]] for row in self.rows])
        self.query_data = tuple(torch.from_numpy(np.stack(x)) for x in zip(*structures.values(), strict=True))

    def batches(self, order, size, device):
        for indices in order.split(size):
            qids = self.query_ids[indices]
            labels, relations, valid = (value[qids].to(device) for value in self.query_data)
            yield ((self.tokens[indices].to(device), labels, relations.long(), valid,
                    self.states[indices].to(device)), self.targets[indices].to(device))


def average_precision(rows, target, scores):
    known = [i for i, row in enumerate(rows) if row[target] is not None]
    ranked = sorted(known, key=lambda i: scores[i], reverse=True)
    positives = sum(rows[i][target] is True for i in ranked)
    if not positives:
        return None
    hits, last_hits, result = 0, 0, 0.
    for j, i in enumerate(ranked):
        hits += rows[i][target] is True
        if j + 1 == len(ranked) or scores[i] != scores[ranked[j + 1]]:
            result += (hits - last_hits) * hits / (j + 1)
            last_hits = hits
    return result / positives


def loss(logits, targets, positive_weight):
    known = targets >= 0
    errors = F.binary_cross_entropy_with_logits(
        logits, targets.clamp_min(0), pos_weight=positive_weight, reduction="none")
    head_losses = (errors * known).sum(dim=0) / known.sum(dim=0).clamp_min(1)
    # TARGETS order: AC-3 auxiliary, branch infeasibility primary.
    return head_losses[1] + .35 * head_losses[0]


@torch.inference_mode()
def predict(model, data, device, batch_size, positive_weight):
    model.eval()
    output = []
    total_loss = 0.
    for batch, targets in data.batches(torch.arange(len(data.rows)), batch_size, device):
        logits = model(*batch)
        output.append(logits.cpu().numpy())
        total_loss += float(loss(logits, targets, positive_weight)) * len(targets)
    return np.concatenate(output), total_loss / len(data.rows)


def train_transformer(sets, num_labels, args):
    from experiments.gpu_selector import query_id

    device = torch.device(args.device)
    width = max(args.sizes)
    data = {}
    for split, items in sets.items():
        structures = {query_id(item): query_structure(item[-1].graph, width) for item in items}
        data[split] = BranchData(args.out / f"{split}_labels.jsonl", structures)
    train, validation, test = (data[x] for x in ("train", "validation", "test"))
    config = dict(labels=num_labels, state_width=train.states.shape[1], width=64, heads=4, layers=3)
    model = BranchTransformer(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    pos, neg = (train.targets == 1).sum(dim=0), (train.targets == 0).sum(dim=0)
    # Cap class reweighting so a handful of conflicts cannot dominate a batch.
    weights = torch.where(pos > 0, (neg / pos.clamp_min(1)).clamp(1., 50.), 1.).to(device)
    rng = torch.Generator().manual_seed(args.seed)
    best, best_epoch = None, None
    path = args.out / "branch_transformer.pt"
    with (args.out / "training.jsonl").open("w", buffering=1) as stream:
        for epoch in range(1, args.transformer_epochs + 1):
            start = perf_counter()
            model.train()
            total = 0.
            for batch, targets in train.batches(torch.randperm(len(train.rows), generator=rng),
                                                 args.transformer_batch, device):
                optimizer.zero_grad(set_to_none=True)
                error = loss(model(*batch), targets, weights)
                error.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total += float(error.detach()) * len(targets)
            val_scores, val_loss = predict(model, validation, device, args.transformer_batch, weights)
            ap = {name: average_precision(validation.rows, name, val_scores[:, i])
                  for i, name in enumerate(TARGETS)}
            branch_ap = ap["branch_unsat"]
            priority = (branch_ap if branch_ap is not None else -1., -val_loss)
            if best is None or priority > best:
                best, best_epoch = priority, epoch
                temp = path.with_suffix(".tmp")
                torch.save(dict(config=config, epoch=epoch, model=model.state_dict(),
                                token_features=TOKEN_FEATURES, targets=TARGETS), temp)
                temp.replace(path)
            print(json.dumps(dict(epoch=epoch, train_loss=total / len(train.rows), validation_loss=val_loss,
                                  validation_ap=ap, best_epoch=best_epoch, seconds=perf_counter() - start)),
                  file=stream)
            print(f"epoch {epoch:2d} validation loss={val_loss:.4f} AP={ap}", flush=True)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device)["model"])
    val_scores, _ = predict(model, validation, device, args.transformer_batch, weights)
    test_scores, _ = predict(model, test, device, args.transformer_batch, weights)
    results = {}
    for i, target in enumerate(TARGETS):
        cutoffs = select_thresholds(validation.rows, target, val_scores[:, i], args.min_predictions)
        for rate in (.01, .05, .10):
            cutoffs[f"top_{rate:g}"] = float(np.quantile(val_scores[:, i], 1 - rate))
        thresholds = {}
        for level, cutoff in cutoffs.items():
            thresholds[level] = {"threshold": cutoff}
            for name, values in (("validation", val_scores), ("test", test_scores)):
                rows = data[name].rows
                selected = values[:, i] >= cutoff if cutoff is not None else np.zeros(len(rows), bool)
                thresholds[level][name] = threshold_stats(rows, target, selected)
        results[target] = dict(test_ap_known=average_precision(test.rows, target, test_scores[:, i]),
                               thresholds=thresholds)
    with (args.out / "test_scores.jsonl").open("w") as stream:
        for row, values in zip(test.rows, test_scores, strict=True):
            print(json.dumps({**row, "scores": dict(zip(TARGETS, map(float, values), strict=True))}), file=stream)
    dump(args.out / "summary.json", dict(device=str(device), architecture=config, best_epoch=best_epoch,
        counts={name: dict(Counter(r["branch_outcome"] for r in split.rows)) for name, split in data.items()},
        results=results))
