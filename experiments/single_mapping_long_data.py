"""Reversible trajectories and tensor batches for long-run policy learning."""

from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from experiments.benchmark_embedding_repair import space_for
from experiments.train_single_mapping import NEGATIVES, candidate_pool
from models.single_mapping import features, move_row
from search.embedding_repair import RepairProblem
from search.single_mapping import MappingSpace, corrupted_start, move


def varied_states(cases, nlf, args, copies, seed):
    rng = Random(seed)
    for case in cases:
        if not case.origin:
            continue
        problem = RepairProblem(space_for(case, nlf))
        space = MappingSpace(problem)
        if not problem.valid(case.origin):
            raise AssertionError("Invalid witness in the reversible bank")
        for k in args.distances:
            for copy in range(copies):
                for pivots in ((), tuple(space.order[:args.pivots])):
                    mapping, inverse = corrupted_start(problem, case.origin, pivots, k, rng)
                    broken = problem.violations(mapping)
                    if not inverse or not broken:
                        continue
                    restored = mapping
                    for action in inverse:
                        restored = move(problem, restored, action, pivots)
                    if restored != case.origin:
                        raise AssertionError("The inverse path did not reconstruct the witness")
                    yield case, problem, mapping, broken, pivots, inverse, k, copy


def available_images(problem, mapping, pivots):
    used = set(mapping)
    return {u: free for u, domain in enumerate(problem.domains)
            if u not in pivots and (free := domain - used)}


def wide_step_data(cases, nlf, args, copies, seed):
    rng = Random(seed + 73)
    data, histogram = [], Counter()
    for _, problem, f, broken, pivots, inverse, requested, _ in varied_states(cases, nlf, args, copies, seed):
        available = available_images(problem, f, pivots)
        # Each inverse action uses a distinct free image of the same witness.
        choices = tuple(inverse)
        examples = [(u, candidate_pool(available[u], v, rng)) for u, v in choices]
        row = move_row(problem, f, broken, pivots, available)
        data.append((row, examples, tuple(available)))
        histogram[f"requested={requested}/actual={len(inverse)}/pivots={bool(pivots)}"] += 1
    return data, dict(histogram)


def tensorize(rows, device, *, step):
    """Pack the whole fixed-size bank once, including multi-positive move targets."""
    if not rows:
        raise ValueError("Expected a nonempty training or validation bank")
    inputs = features([row for row, _, _ in rows], device)
    n = inputs[0].shape[1]
    pools = torch.full((len(rows), n, NEGATIVES + 1), -1, dtype=torch.long)
    allowed = torch.zeros((len(rows), n), dtype=torch.bool)
    for i, (_, examples, vertices) in enumerate(rows):
        for u, images in examples:
            pools[i, u, :len(images)] = torch.tensor(images)
        if step:
            allowed[i, list(vertices)] = True
    return inputs, pools.to(device), allowed.to(device)


def loss(model, vectors, bank, indices):
    inputs, pools, allowed = bank
    nodes, contexts = model.contexts(vectors, tuple(x[indices] for x in inputs))
    images = pools[indices]
    valid = images[..., 0] >= 0
    picked = images[valid]
    keys = model.image_key(vectors[picked.clamp_min(0)])
    logits = (contexts[valid][:, None] * keys).sum(-1).masked_fill(picked < 0, -1e4)
    targets = torch.zeros(len(picked), device=logits.device, dtype=torch.long)
    image_term = F.cross_entropy(logits, targets)
    if model.vertex is None:
        return image_term
    scores = model.vertex(nodes).squeeze(-1).masked_fill(~allowed[indices], -1e4)
    positive = scores.masked_fill(~valid, -1e4)
    vertex_term = (scores.logsumexp(-1) - positive.logsumexp(-1)).mean()
    return image_term + vertex_term
