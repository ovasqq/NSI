"""Bounded proposals over exact forward domains."""

from math import exp, log1p
from time import perf_counter

import torch

from models.completion import QueryGraph
from search.dynamic_dfs import ordered_candidates
from search.pruning import ResidualPruner


def verify_completion(space, prefix, domains, embedding):
    return (len(embedding) == space.q.n and len(set(embedding)) == space.q.n
            and all(v in (domains[u] if u in domains else (prefix[u],)) and v in space.cand_set[u]
                    for u, v in enumerate(embedding))
            and all(space.g.has_edge(embedding[u], embedding[v]) for u, v in space.q.edges()))


@torch.inference_mode()
def propose(space, prefix, domains, deadline, width, shortlist, model=None, images=None, *, root=None):
    """Return a verified witness, or None if this bounded attempt misses."""
    pruner = ResidualPruner(space, 'forward')
    initial = None
    if model is not None:
        query = QueryGraph(space, images.device)
        assigned = [v for v in prefix if v >= 0]
        nodes, initial = model.encode_query(query, prefix, {u: len(row) for u, row in domains.items()}, images[assigned])
    beam = [(0., prefix, domains, initial)]
    for depth in range(len(domains)):
        options = []
        for score, mapping, residual, state in beam:
            if perf_counter() >= deadline:
                return None
            if depth == 0 and root is not None:
                vertex, candidates = root.vertex, root.candidates[:shortlist]
            else:
                vertex, candidates = ordered_candidates(space, residual, limit=shortlist)
            if model is None:
                # Use the same accumulation of log probabilities as the pointer.
                normalizer = log1p(sum(exp(-rank) for rank in range(1, len(candidates))))
                scores = [-rank - normalizer for rank in range(len(candidates))]
            else:
                logits = model.logits(nodes[vertex], state, len(residual[vertex]), images[candidates])
                scores = logits.log_softmax(dim=0).tolist()
            options.extend((score + gain, vertex, image, mapping, residual, state)
                           for image, gain in zip(candidates, scores, strict=True))
        beam = []
        for score, vertex, image, mapping, residual, state in sorted(options, key=lambda item: -item[0]):
            if perf_counter() >= deadline:
                return None
            child = pruner.extend_domains(residual, vertex, image)
            if child is None:
                continue
            extension = (*mapping[:vertex], image, *mapping[vertex + 1:])
            if not child:
                if not verify_completion(space, prefix, domains, extension):
                    raise AssertionError('proposal failed exact verification')
                return extension if perf_counter() < deadline else None
            next_state = None if model is None else model.advance(nodes[vertex], images[image], state)
            beam.append((score, extension, child, next_state))
            if len(beam) == width:
                break
        if not beam:
            break
    return None
