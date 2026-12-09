"""Independent, graph-specific Transformer for choosing exact branch checks."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class QueryInput:
    adjacency: torch.Tensor
    labels: torch.Tensor
    bank: torch.Tensor
    boundary: torch.Tensor
    internal: torch.Tensor
    fragments: tuple

    def to(self, device):
        return QueryInput(self.adjacency.to(device), self.labels.to(device), self.bank.to(device),
                          self.boundary.to(device), self.internal.to(device), self.fragments)


def prepare_query(query, device, label_count):
    adjacency = torch.zeros(query.n, query.n, dtype=torch.float32)
    for u, v in query.edges():
        adjacency[u, v] = adjacency[v, u] = 1
    found = {}
    for seed in range(query.n):
        members = {seed}
        boundary = set(query.adj_set[seed])
        while boundary and len(members) < 6:
            vertex = max(boundary, key=lambda u: (len(query.adj_set[u] & members), query.degree[u], -u))
            members.add(vertex)
            boundary.update(query.adj_set[vertex])
            boundary.difference_update(members)
            if len(members) >= 3:
                found[tuple(sorted(members))] = None
    fragments = tuple(found) or ((),)
    bank = torch.zeros(len(fragments), query.n)
    for i, fragment in enumerate(fragments):
        bank[i, list(fragment)] = 1
    boundary = bank @ adjacency
    internal = (boundary * bank).sum(-1) / 2
    labels = torch.as_tensor([label_count, *query.labels.tolist()], dtype=torch.long)
    return QueryInput(adjacency.to(device), labels.to(device), bank.to(device),
                      boundary.to(device), internal.to(device), fragments)


def candidate_indices(query, assigned):
    valid = (assigned @ query.bank.T == 0) & (query.bank.sum(-1) > 0)
    priority = (assigned @ query.boundary.T).masked_fill(~valid, -torch.inf)
    return priority.argsort(descending=True, stable=True, dim=-1)[..., :8]


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.relations = nn.Linear(4, heads, bias=False)
        self.mix = nn.Linear(width, width)
        self.feed_norm = nn.LayerNorm(width)
        self.feed = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, tokens, relations):
        batch, n, width = tokens.shape
        q, k, v = self.qkv(self.attention_norm(tokens)).reshape(batch, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        bias = self.relations(relations).permute(0, 3, 1, 2)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        hidden = tokens + self.mix(mixed.transpose(1, 2).reshape(batch, n, width))
        return hidden + self.feed(self.feed_norm(hidden))


class BranchSelector(nn.Module):
    def __init__(self, degrees, labels, width=128, layers=4, heads=4, image_width=64, image_embeddings=True,
                 gain_buckets=1):
        super().__init__()
        self.register_buffer('degrees', F.pad(torch.as_tensor(degrees, dtype=torch.float32).log1p(), (1, 0)),
                             persistent=False)
        self.image = nn.Embedding(len(degrees)+1, image_width, padding_idx=0, sparse=True) if image_embeddings else None
        self.image_projection = nn.Linear(image_width, width, bias=False) if image_embeddings else None
        self.features = nn.Linear(8, width)
        self.labels = nn.Embedding(labels+1, width)
        self.blocks = nn.ModuleList(AttentionBlock(width, heads) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.full = nn.Linear(width, gain_buckets)
        self.steps = nn.Linear(width, 5)
        self.fragment = nn.Sequential(nn.Linear(3*width+3, width), nn.GELU(), nn.Linear(width, gain_buckets))

    def forward(self, query, packed):
        """packed has [mapped image+1 or 0 for each vertex, branch steps, branch returns]."""
        mapping = packed[:, :-2]
        assigned = (mapping != 0).float()
        neighboring_assigned = assigned @ query.adjacency.T
        degree = query.adjacency.sum(-1).expand_as(assigned)
        zero = torch.zeros_like(assigned)
        vertex_features = torch.stack((assigned, degree.log1p(), neighboring_assigned.log1p(),
                                       (degree-neighboring_assigned).log1p(), self.degrees[mapping],
                                       zero, zero, zero), dim=-1)
        state_features = F.pad(torch.cat((assigned.mean(-1, keepdim=True), packed[:, -2:].float().log1p()), -1), (5, 0))
        tokens = self.features(torch.cat((state_features[:, None], vertex_features), 1)) + self.labels(query.labels)
        if self.image is not None:
            tokens = tokens + self.image_projection(self.image(F.pad(mapping, (1, 0))))
        active = F.pad(assigned, (1, 0))
        adj = F.pad(query.adjacency, (1, 0, 1, 0)).expand(len(packed), -1, -1)
        state = torch.arange(adj.size(-1), device=adj.device) == 0
        relations = torch.stack((adj, adj*(1-active[:, :, None])*active[:, None, :],
                                 adj*active[:, :, None]*(1-active[:, None, :]),
                                 (state[:, None] | state[None, :]).expand_as(adj)), -1)
        for block in self.blocks:
            tokens = block(tokens, relations)
        tokens = self.final_norm(tokens)
        state = tokens[:, 0]
        indices = candidate_indices(query, assigned)
        bank = query.bank[indices]
        width = bank.sum(-1)
        valid = ((bank @ assigned.unsqueeze(-1)).squeeze(-1) == 0) & (width > 0)
        pooled = (bank @ tokens[:, 1:]) / width.clamp_min(1).unsqueeze(-1)
        shared = state[:, None].expand_as(pooled)
        boundary = (query.boundary[indices] @ assigned.unsqueeze(-1)).squeeze(-1).log1p()
        features = torch.stack((width/6, query.internal[indices]/15, boundary), -1)
        fragments = self.fragment(torch.cat((pooled, shared, pooled*shared, features), -1))
        scores = torch.cat((self.full(state)[:, None], fragments), dim=1).squeeze(-1)
        return scores, self.steps(state), indices, valid
