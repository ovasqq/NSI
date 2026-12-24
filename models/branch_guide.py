"""Small CPU rankers for an exact solver's short list of branch images."""

from math import log1p

import numpy as np
import torch
from torch import nn

from search.bit_domains import bit_positions


CORE_FEATURES = 9
NEIGHBOR_FEATURES = 6
ARCHITECTURES = ('linear', 'mlp', 'deepsets')


def candidate_features(space, index, decision, limit):
    """Keep the heuristic head and sample the tail across degree ranks."""
    candidates = decision.candidates
    width = len(candidates)
    if width <= limit:
        ranks = list(range(width))
    else:
        head = limit // 2
        ranks = list(range(head)) + np.linspace(head, width - 1, limit - head, dtype=int).tolist()

    q = space.q
    neighbors = list(bit_positions(decision.adjacent))
    remaining = list(bit_positions(decision.active))
    domain_widths = [mask.bit_count() for mask in decision.domains]
    labels = q.labels.tolist()
    node_context = (len(remaining) / q.n, log1p(width), log1p(decision.steps / q.n),
                    len(neighbors) / len(remaining), sum(domain_widths[u] == 1 for u in remaining) / len(remaining),
                    log1p(q.m / q.n))
    neighbor_context = [(labels[u], domain_widths[u],
                         sum(bool(decision.active & (1 << v)) for v in q.adj_set[u])) for u in neighbors]
    head_degree = index.degrees[candidates[0]]
    picked, core, rows, priorities = [], [], [], []
    for rank in ranks:
        image = candidates[rank]
        degree = index.degrees[image]
        core.append((log1p(degree), log1p(degree) - log1p(head_degree), rank / (width - 1), *node_context))
        local = []
        counts = []
        for u, (label, count, residual_degree) in zip(neighbors, neighbor_context):
            support = (decision.domains[u] & index.neighbors(image, label)).bit_count()
            counts.append(support)
            local.append((log1p(count), log1p(support), support / count,
                          float(label == labels[decision.vertex]), log1p(residual_degree), float(count == 1)))
        picked.append(image)
        rows.append(local)
        priorities.append((min(counts), sum(counts), -image))
    return picked, np.asarray(core, dtype=np.float32), np.asarray(rows, dtype=np.float32), priorities


class BranchGuideModel(nn.Module):
    """Score candidates using statistics or a learned set of residual constraints."""

    def __init__(self, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f'Unknown architecture {architecture}')
        self.architecture = architecture
        hidden = 16
        if architecture == 'deepsets':
            self.edge_encoder = nn.Sequential(nn.Linear(NEIGHBOR_FEATURES, hidden), nn.ReLU(),
                                              nn.Linear(hidden, hidden), nn.ReLU())
            self.candidate_encoder = nn.Sequential(nn.Linear(CORE_FEATURES + 2 * hidden, hidden), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        else:
            width = CORE_FEATURES + 3 * NEIGHBOR_FEATURES
            self.head = (nn.Linear(width, 1) if architecture == 'linear'
                         else nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 16),
                                            nn.ReLU(), nn.Linear(16, 1)))

    def forward(self, core, rows, neighbor_mask, candidate_mask):
        mask = neighbor_mask.unsqueeze(-1)
        values = self.edge_encoder(rows) if self.architecture == 'deepsets' else rows
        average = (values * mask).sum(dim=-2) / mask.sum(dim=-2).clamp_min(1)
        largest = values.masked_fill(~mask, -1e3).amax(dim=-2)
        if self.architecture == 'deepsets':
            encoded = self.candidate_encoder(torch.cat((core, average, largest), dim=-1))
            candidate_weights = candidate_mask.unsqueeze(-1)
            context = (encoded * candidate_weights).sum(dim=-2, keepdim=True)
            context = context / candidate_weights.sum(dim=-2, keepdim=True).clamp_min(1)
            features = torch.cat((encoded, context.expand_as(encoded)), dim=-1)
        else:
            smallest = values.masked_fill(~mask, 1e3).amin(dim=-2)
            features = torch.cat((core, average, largest, smallest), dim=-1)
        return self.head(features).squeeze(-1).masked_fill(~candidate_mask, -1e4)


def frozen_ranker(model):
    """Export fixed weights to NumPy for one small, variable-width forward pass."""
    def layers(module):
        sequence = module if isinstance(module, nn.Sequential) else [module]
        return [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
                if isinstance(layer, nn.Linear) else None for layer in sequence]

    def evaluate(value, sequence):
        for layer in sequence:
            if layer is None:
                value = np.maximum(value, 0.)
            else:
                weight, bias = layer
                value = value @ weight + bias
        return value

    head = layers(model.head)
    if model.architecture != 'deepsets':
        def rank(core, rows):
            features = np.concatenate((core, rows.mean(1), rows.max(1), rows.min(1)), axis=-1)
            return evaluate(features, head).ravel()
        return rank

    edge_encoder = layers(model.edge_encoder)
    candidate_encoder = layers(model.candidate_encoder)

    def rank(core, rows):
        values = evaluate(rows, edge_encoder)
        encoded = evaluate(np.concatenate((core, values.mean(1), values.max(1)), axis=-1), candidate_encoder)
        context = np.broadcast_to(encoded.mean(0), encoded.shape)
        return evaluate(np.concatenate((encoded, context), axis=-1), head).ravel()

    return rank
