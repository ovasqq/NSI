"""GraphSAGE target vectors and a relation-aware Transformer for repair."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.completion import TargetGraph


class GraphVectors(nn.Module):
    def __init__(self, size, labels, width=64):
        super().__init__()
        id_width = width // 4
        hidden = width - id_width
        self.label = nn.Embedding(labels, 15)
        self.ids = nn.Embedding(size + 1, id_width, padding_idx=size)
        self.layers = nn.ModuleList((nn.Linear(32, hidden), nn.Linear(2 * hidden, hidden)))

    def forward(self, target):
        rows = target.neighbors
        padding = len(rows) - 1
        indices = torch.arange(len(rows), device=rows.device)
        h = torch.cat((self.label(target.labels), target.degree[:, None]), dim=-1)
        for layer in self.layers:
            neighbors = F.embedding_bag(rows, h, mode="mean", padding_idx=padding)
            h = F.gelu(layer(torch.cat((h, neighbors), dim=-1)))
        return F.normalize(torch.cat((h, self.ids(indices)), dim=-1), dim=-1)


def pretrain_vectors(graph, steps, seed, *, width=64, device="cpu"):
    """Predict a short-walk endpoint against distractors with the same label."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    target = TargetGraph(graph, device, fanout=10, seed=seed)
    model = GraphVectors(graph.n, int(graph.labels.max()) + 1, width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    flat = np.concatenate(graph.adj)
    offsets = np.r_[0, graph.degree.cumsum()]
    starts = np.flatnonzero(graph.degree)
    trace = []

    def walk(vertices):
        positions = offsets[vertices] + (rng.random(len(vertices)) * graph.degree[vertices]).astype(int)
        return flat[positions]

    for iteration in range(steps):
        src = rng.choice(starts, 256)
        dst = walk(src)
        if iteration % 2:
            dst = walk(dst)
        negative = np.empty((len(src), 6), dtype=np.int64)
        for label in np.unique(graph.labels[dst]):
            mask = graph.labels[dst] == label
            negative[mask] = rng.choice(graph.by_label[int(label)], size=(mask.sum(), negative.shape[1]))
        options = np.column_stack((dst, negative))
        z = model(target)
        src_index = torch.as_tensor(src, device=device)
        option_index = torch.as_tensor(options, device=device)
        scores = (z[src_index, None] * z[option_index]).sum(-1) * 10
        repeat_positive = torch.as_tensor(options == dst[:, None], device=device)
        repeat_positive[:, 0] = False
        scores = scores.masked_fill(repeat_positive, -1e4)
        loss = F.cross_entropy(scores, torch.zeros(len(src), dtype=torch.long, device=device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
    with torch.no_grad():
        vectors = model(target)[:graph.n].detach()
    return vectors, trace


class RelationLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.relation = nn.Embedding(5, heads)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)

    def forward(self, x, relation, keep):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.relation(relation).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~keep[:, None, None, :], float("-inf"))
        encoded = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.output(encoded.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.ffn_norm(x))


class MappingEncoder(nn.Module):
    def __init__(self, num_labels, embedding_width, width, layers, heads, scalar_features=4):
        super().__init__()
        self.label = nn.Embedding(num_labels, 16)
        self.input = nn.Linear(embedding_width + 16 + scalar_features, width)
        self.query = nn.Parameter(torch.zeros(1, 1, width))
        self.layers = nn.ModuleList(RelationLayer(width, heads) for _ in range(layers))

    def encode(self, vectors, images, labels, scalars, relations, keep):
        nodes = torch.cat((vectors[images], self.label(labels), scalars), dim=-1)
        x = torch.cat((self.query.expand(len(nodes), -1, -1), self.input(nodes)), dim=1)
        for layer in self.layers:
            x = layer(x, relations, keep)
        return x[:, 1:], x[:, 0]


class RepairTransformer(MappingEncoder):
    def __init__(self, num_labels, width=64):
        super().__init__(num_labels, 64, width, 2, 4)
        self.scope = nn.Sequential(nn.Linear(3 * width + 3, width), nn.GELU(), nn.Linear(width, 1))
        self.image_context = nn.Linear(2 * width, 64)
        self.image_key = nn.Linear(64, 64, bias=False)

    def scope_scores(self, nodes, context, groups, stats):
        mask = groups >= 0
        gathered = nodes[torch.arange(len(nodes))[:, None, None], groups.clamp_min(0)]
        mean = (gathered * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
        largest = gathered.masked_fill(~mask[..., None], -1e3).amax(2)
        features = torch.cat((mean, largest, context[:, None].expand_as(mean), stats), dim=-1)
        return self.scope(features).squeeze(-1).masked_fill(~mask.any(2), -1e4)

    def candidate_context(self, nodes, groups, targets):
        mask = groups >= 0
        row = torch.arange(len(nodes))
        scoped = nodes[row[:, None], groups.clamp_min(0)]
        aggregate = (scoped * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        target = nodes[row[:, None], targets.clamp_min(0)]
        return self.image_context(torch.cat((target, aggregate[:, None].expand_as(target)), dim=-1)) / 8

    def candidate_scores(self, vectors, nodes, groups, targets, candidates):
        context = self.candidate_context(nodes, groups, targets)
        keys = self.image_key(vectors[candidates.clamp_min(0)])
        raw = (context[:, :, None] * keys).sum(-1)
        return raw.masked_fill(candidates < 0, -1e4)
