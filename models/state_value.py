"""Predict the remaining first-match work of a trial embedding."""

import torch
from torch import nn

from models.embedding_repair import MappingEncoder


WORK_BINS = (0, 32, 48, 64, 96, 128, 256, 512, 1024)


class StateValue(MappingEncoder):
    def __init__(self, num_labels, width=128):
        super().__init__(num_labels, width, width, layers=3, heads=4)
        self.value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                   nn.Linear(width, len(WORK_BINS) + 1))

    def forward(self, vectors, images, labels, scalars, relations, keep):
        _, summary = self.encode(vectors, images, labels, scalars, relations, keep)
        return self.value(summary)

    @staticmethod
    def capped_work(logits, budget):
        """Expected work with uncompleted rollouts charged the current cap."""
        estimates = logits.new_tensor((*WORK_BINS, WORK_BINS[-1]))
        return logits.softmax(-1) @ estimates.clamp(max=budget)
