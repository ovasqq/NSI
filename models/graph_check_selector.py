"""A small action scorer with optional message passing on the residual query."""

import torch
from torch import nn
from torch.nn import functional as F


class GraphCheckSelector(nn.Module):
    def __init__(self, graph: bool, context: bool = False, width: int = 24):
        super().__init__()
        self.graph = graph
        self.context = context
        self.nodes = nn.Linear(5, width)
        if graph:
            self.message = nn.Linear(2 * width, width)
        self.head = nn.Sequential(nn.Linear(2 * width + 14, width), nn.ReLU(), nn.Linear(width, 6))

    def forward(self, nodes, edges, active, summary, context):
        x = F.relu(self.nodes(nodes))
        if self.graph:
            neighbors = edges @ x / edges.sum(-1, keepdim=True).clamp_min(1)
            x = F.relu(self.message(torch.cat((x, neighbors), dim=-1)))
        else:
            x = torch.zeros_like(x)
        mask = active.unsqueeze(-1)
        average = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
        largest = x.masked_fill(~mask, 0).amax(1)
        if not self.context:
            context = torch.zeros_like(context)
        # An action gives a proof logit, log check cost and log continuation cost.
        return self.head(torch.cat((summary, average, largest, context), dim=-1)).reshape(-1, 2, 3)


def predicted_gain(predictions):
    proof, cost, replay = predictions.unbind(-1)
    return proof.sigmoid() * replay.clamp(0, 8).expm1() - cost.clamp(0, 8).expm1()


def selector_loss(predictions, labels):
    proof, cost, replay = predictions.unbind(-1)
    expected, check_ms, remaining_ms, censored = labels.unbind(-1)
    proof_loss = F.binary_cross_entropy_with_logits(proof, expected)
    cost_loss = F.smooth_l1_loss(cost, check_ms.log1p())
    error = replay - remaining_ms.log1p()
    error = torch.where(censored.bool(), error.clamp_max(0), error)
    replay_loss = (F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none") * expected).sum()
    return proof_loss + cost_loss + replay_loss / expected.sum().clamp_min(1)
