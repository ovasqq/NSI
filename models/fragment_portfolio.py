"""Predict the utility of a candidate exact proof, optionally for one fixed G."""

import numpy as np
import torch
from torch import nn

from search.fragment_portfolio import FEATURE_COUNT, GATE_FEATURE_COUNT, POINTER_FEATURE_COUNT


class ProofModel(nn.Module):
    def __init__(self, target_n=None, embedding_dim=8):
        super().__init__()
        self.table = nn.Embedding(target_n + 1, embedding_dim, padding_idx=0) if target_n is not None else None
        self.register_buffer('center', torch.zeros(FEATURE_COUNT))
        self.register_buffer('scale', torch.ones(FEATURE_COUNT))
        width = FEATURE_COUNT + (embedding_dim if self.table is not None else 0)
        self.hidden = nn.Linear(width, 24)
        self.out = nn.Linear(24, 2)

    def forward(self, features, ids):
        states = (features - self.center) / self.scale
        if self.table is not None:
            count = (ids >= 0).sum(-1, keepdim=True).clamp_min(1)
            mean = self.table(ids + 1).sum(1) / count
            states = torch.cat((states, mean), dim=1)
        return self.out(self.hidden(states).relu())


def train_model(rows, validation, target_n, epochs, seed):
    def samples(data):
        x = torch.tensor([r['features'] for r in data], dtype=torch.float32)
        ids = torch.tensor([r['ids'] for r in data], dtype=torch.long)
        gain = torch.tensor([r['saved_us'] - r['check_us'] for r in data], dtype=torch.float32)
        y = (gain / 100).asinh()
        proof = torch.tensor([r['verdict'] == 'proof' for r in data], dtype=torch.float32)
        return x, ids, y, proof

    torch.manual_seed(seed)
    model = ProofModel(target_n)
    x, ids, gain, proof = samples(rows)
    xv, iv, yv, pv = samples(validation)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.004)

    def objective(pred, y, p):
        return (nn.functional.smooth_l1_loss(pred[:, 0], y) +
                .5 * nn.functional.binary_cross_entropy_with_logits(pred[:, 1], p))

    best, state, trace = float('inf'), None, []
    for _ in range(epochs):
        for ix in torch.randperm(len(x)).split(128):
            loss = objective(model(x[ix], ids[ix]), gain[ix], proof[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = float(objective(model(xv, iv), yv, pv))
        trace.append(score)
        if score < best:
            best = score
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), trace


def freeze(model):
    center = model.center.detach().numpy().copy()
    scale = model.scale.detach().numpy().copy()
    w1 = model.hidden.weight.detach().numpy().T.copy()
    b1 = model.hidden.bias.detach().numpy().copy()
    w2 = model.out.weight.detach().numpy().T.copy()
    b2 = model.out.bias.detach().numpy().copy()
    table = model.table.weight.detach().numpy().copy() if model.table is not None else None

    def score(features, ids=None):
        states = (features - center) / scale
        if table is not None:
            count = np.maximum(1, (ids >= 0).sum(1, keepdims=True))
            pooled = (table[ids + 1].sum(1) / count).astype(np.float32)
            states = np.concatenate((states, pooled), axis=1)
        return np.maximum(states @ w1 + b1, 0) @ w2 + b2

    return score


def train_gate(rows, validation, seed):
    """Approximate the selector's conditional value before generating its menu."""
    torch.manual_seed(seed)
    x = torch.tensor([features for features, _ in rows], dtype=torch.float32)
    y = torch.tensor([gain for _, gain in rows], dtype=torch.float32).div(100).asinh()
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(.07)
    x = (x - center) / scale
    xv = (torch.tensor([features for features, _ in validation], dtype=torch.float32) - center) / scale
    yv = torch.tensor([gain for _, gain in validation], dtype=torch.float32).div(100).asinh()
    model = nn.Sequential(nn.Linear(GATE_FEATURE_COUNT, 12), nn.ReLU(), nn.Linear(12, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    best, weights = float('inf'), None
    for _ in range(28):
        for ix in torch.randperm(len(x)).split(64):
            loss = nn.functional.smooth_l1_loss(model(x[ix]).squeeze(-1), y[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = float(nn.functional.smooth_l1_loss(model(xv).squeeze(-1), yv))
        if score < best:
            best = score
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    w1, b1 = weights['0.weight'].numpy().T, weights['0.bias'].numpy()
    w2, b2 = weights['2.weight'].numpy().ravel(), float(weights['2.bias'][0])
    center_np, scale_np = center.numpy(), scale.numpy()

    def predict(features):
        states = (np.asarray(features, dtype=np.float32) - center_np) / scale_np
        return float(np.maximum(states @ w1 + b1, 0) @ w2 + b2)

    return predict, dict(weights=weights, center=center, scale=scale)


class PointerModel(nn.Module):
    def __init__(self, target_n=None):
        super().__init__()
        self.table = nn.Embedding(target_n + 1, 8, padding_idx=0) if target_n is not None else None
        self.node = nn.Linear(POINTER_FEATURE_COUNT + (8 if self.table is not None else 0), 16)
        self.context = nn.Linear(32, 16)
        self.pointer = nn.Linear(16, 1)
        self.global_head = nn.Linear(16, 8)  # gate and fragment sizes 2..8

    def forward(self, nodes, ids, mask):
        if self.table is not None:
            count = (ids >= 0).sum(-1, keepdim=True).clamp_min(1)
            nodes = torch.cat((nodes, self.table(ids + 1).sum(-2) / count), dim=-1)
        encoded = self.node(nodes).relu()
        visible = mask.unsqueeze(-1)
        mean = (encoded * visible).sum(1) / visible.sum(1)
        largest = encoded.masked_fill(~visible, -1e3).amax(1)
        context = self.context(torch.cat((mean, largest), dim=-1)).relu()
        return self.pointer((encoded + context.unsqueeze(1)).relu()).squeeze(-1), self.global_head(context)


def batch_pointers(examples):
    b = len(examples)
    n = max(len(row['vertices']) for row in examples)
    nodes = np.zeros((b, n, POINTER_FEATURE_COUNT), np.float32)
    ids = np.full((b, n, 4), -1, dtype=np.int64)
    mask = np.zeros((b, n), dtype=bool)
    included = np.zeros((b, n), np.float32)
    sizes = np.zeros(b, np.int64)
    for i, row in enumerate(examples):
        size = len(row['vertices'])
        nodes[i, :size], ids[i, :size], mask[i, :size] = row['nodes'], row['ids'], True
        scope = set(row['scope'])
        included[i, :size] = [u in scope for u in row['vertices']]
        sizes[i] = len(scope)
    return tuple(torch.from_numpy(a) for a in (nodes, ids, mask, included, sizes))


def train_pointer(examples, validation, target_n, seed, epochs):
    torch.manual_seed(seed)
    model = PointerModel(target_n)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.006)
    validation_batch = batch_pointers(validation)

    def objective(batch):
        nodes, ids, mask, included, sizes = batch
        scores, head = model(nodes, ids, mask)
        success = sizes >= 2
        loss = nn.functional.binary_cross_entropy_with_logits(head[:, 0], success.float())
        if success.any():
            chosen = scores[success].masked_fill(~mask[success], -1e4).log_softmax(-1)
            targets = included[success] / sizes[success, None]
            loss = loss - (chosen * targets).sum(-1).mean()
            loss = loss + .35 * nn.functional.cross_entropy(head[success, 1:], sizes[success] - 2)
        return loss

    best, weights, trace = float('inf'), None, []
    for _ in range(epochs):
        for selection in torch.randperm(len(examples)).split(64):
            loss = objective(batch_pointers([examples[i] for i in selection.tolist()]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = float(objective(validation_batch))
        trace.append(score)
        if score < best:
            best = score
            weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), trace


def freeze_pointer(model):
    def params(layer):
        return layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy()

    nw, nb = params(model.node)
    cw, cb = params(model.context)
    pw, pb = params(model.pointer)
    gw, gb = params(model.global_head)
    table = model.table.weight.detach().numpy().copy() if model.table is not None else None

    def rank(nodes, ids):
        x = np.asarray(nodes, dtype=np.float32)
        if table is not None:
            ids = np.asarray(ids)
            denominator = np.maximum(1, (ids >= 0).sum(1, keepdims=True))
            mean = (table[ids + 1].sum(1) / denominator).astype(np.float32)
            x = np.concatenate((x, mean), axis=-1)
        encoded = np.maximum(x @ nw + nb, 0.)
        context = np.maximum(np.concatenate((encoded.mean(0), encoded.max(0))) @ cw + cb, 0.)
        head = context @ gw + gb
        k = min(len(nodes), 2 + int(head[1:].argmax()))
        scores = (encoded + context) @ pw + pb
        return float(head[0]), np.argsort(-scores.ravel(), kind='stable')[:k].tolist()

    return rank
