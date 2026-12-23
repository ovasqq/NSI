"""Graph encoders and an autoregressive pointer for exact matching proposals."""

from math import log1p

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TargetGraph:
    def __init__(self, graph, device, fanout=12, seed=0):
        rng = np.random.default_rng(seed)
        neighbors = np.full((graph.n, fanout), graph.n, dtype=np.int64)
        for v, row in enumerate(graph.adj):
            sampled = rng.choice(row, fanout, replace=False) if len(row) > fanout else row
            neighbors[v, :len(sampled)] = sampled
        neighbors = np.pad(neighbors, ((0, 1), (0, 0)), constant_values=graph.n)
        self.neighbors = torch.as_tensor(neighbors, device=device)
        self.labels = torch.as_tensor(np.append(graph.labels, 0), device=device)
        self.degree = torch.as_tensor(np.log1p(np.append(graph.degree, 0)), dtype=torch.float32, device=device)


class QueryGraph:
    def __init__(self, space, device):
        self.labels = torch.as_tensor(space.q.labels, device=device)
        self.degree = torch.as_tensor(np.log1p(space.q.degree), dtype=torch.float32, device=device)
        adjacency = np.zeros((space.q.n, space.q.n), dtype=np.float32)
        for u, row in enumerate(space.q.adj):
            adjacency[u, row] = 1
        adjacency /= np.maximum(1, space.q.degree[:, None])
        self.mean = torch.as_tensor(adjacency, device=device)
        self.widths = tuple(log1p(len(row)) for row in space.cand_set)


class CompletionModel(nn.Module):
    def __init__(self, labels, width=128):
        super().__init__()
        self.label = nn.Embedding(labels, 24)
        self.target_layers = nn.ModuleList((nn.Linear(50, width), nn.Linear(2 * width, width)))
        self.query_input = nn.Linear(width + 28, width)
        self.query_layers = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(3))
        self.decoder = nn.GRUCell(2 * width, width)
        self.pointer = nn.Linear(2 * width + 1, width)
        self.candidate = nn.Linear(width, width, bias=False)
        self.rank_bias = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.rank_bias.weight)
        self.scale = width ** -.5

    def encode_images(self, target, ids):
        """Compute two sampled mean-aggregation layers only where needed."""
        first, inverse = torch.unique(target.neighbors[ids].flatten(), sorted=True, return_inverse=True)
        needed = torch.cat((ids, first))
        second = target.neighbors[needed]
        padding_id = len(target.labels) - 1
        feature_ids, inverse_features = torch.unique(
            torch.cat((needed, second.flatten(), needed.new_tensor([padding_id]))),
            sorted=True, return_inverse=True,
        )
        features = torch.cat((self.label(target.labels[feature_ids]), target.degree[feature_ids, None]), dim=-1)
        neighbor_rows = inverse_features[len(needed):-1].view_as(second)
        mean = F.embedding_bag(neighbor_rows, features, mode='mean', padding_idx=len(features) - 1)
        hidden = F.gelu(self.target_layers[0](torch.cat((features[inverse_features[:len(needed)]], mean), dim=-1)))
        neighbor_hidden = hidden[len(ids):]
        adjacent = inverse.view(len(ids), -1)
        # The padding vertex is the largest ID, if it occurs in this batch.
        weights = target.neighbors[ids] != padding_id
        mean = (neighbor_hidden[adjacent] * weights[..., None]).sum(dim=1)
        mean = mean / weights.sum(dim=1, keepdim=True).clamp_min(1)
        return F.gelu(self.target_layers[1](torch.cat((hidden[:len(ids)], mean), dim=-1)))

    def encode_query(self, query, mapping, domain_sizes, assigned):
        device = assigned.device
        mapped = assigned.new_zeros((len(mapping), assigned.size(-1)))
        ids = torch.tensor([u for u, v in enumerate(mapping) if v >= 0], dtype=torch.long, device=device)
        mapped = mapped.index_copy(0, ids, assigned)
        widths = [log1p(domain_sizes.get(u, 0)) for u in range(len(mapping))]
        stats = torch.tensor([(float(v >= 0), widths[u], query.widths[u] - widths[u])
                              for u, v in enumerate(mapping)], dtype=mapped.dtype, device=device)
        h = F.gelu(self.query_input(torch.cat((self.label(query.labels), query.degree[:, None], stats, mapped), dim=-1)))
        for layer in self.query_layers:
            h = h + F.gelu(layer(torch.cat((h, query.mean @ h), dim=-1)))
        return h, h.mean(dim=0)

    def logits(self, query_vertex, state, domain_size, images):
        context = torch.cat((query_vertex, state, state.new_tensor([log1p(domain_size)])))
        ranks = torch.arange(len(images), device=images.device, dtype=images.dtype).log1p()
        return self.candidate(images) @ self.pointer(context) * self.scale + self.rank_bias(ranks[:, None]).flatten()

    def advance(self, query_vertex, image, state):
        return self.decoder(torch.cat((query_vertex, image)), state)
