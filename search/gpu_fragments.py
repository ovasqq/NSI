"""Bounded compatibility checks over compact candidate domains on a resident graph."""

from collections import defaultdict
from itertools import islice
from math import prod

import numpy as np
import torch


# The order of the vertices defines the edges of each fragment.
FIXED_EDGES = {
    "edge": ((0, 1),),
    "triangle": ((0, 1), (1, 2), (0, 2)),
}
FRAGMENT_SIZE = {"edge": 2, "star": 4, "injective_star": 4, "triangle": 3, "triple": 3, "subset": 2}


class FragmentCheck:
    """Return supported, contradicted or unknown (work limit) for each task.

    Stars use independent support at each leaf. Triples and subsets enforce
    all-different and every required edge on the chosen vertices.
    """

    def __init__(self, graph, device, budget, batch_size):
        self.n = graph.n
        self.device = torch.device(device)
        self.budget = budget
        self.batch_size = batch_size
        keys = np.concatenate([row + u * self.n for u, row in enumerate(graph.adj)])
        self.edge_keys = torch.as_tensor(keys, device=self.device)
        self.edge_keys = torch.cat((self.edge_keys, self.edge_keys.new_tensor([self.n**2])))

    @staticmethod
    def work(family, widths):
        if family == "star":
            return widths[0] * sum(widths[1:])
        if family == "injective_star":
            leaves = len(widths) - 1
            return ((1 << leaves) - 1) * (leaves + widths[0]) * sum(widths[1:])
        if family == "subset":
            return sum(widths)
        if family == "triple":
            return FragmentCheck.assignment_work(widths)
        pairs = sum(widths[a] * widths[b] for a, b in FIXED_EDGES[family])
        if family == "triangle":
            return pairs + prod(widths)
        return pairs

    @staticmethod
    def assignment_work(widths):
        return prod(widths) * len(widths) * (len(widths) - 1) // 2

    def has_edge(self, left, right):
        keys = left.clamp_min(0) * self.n + right.clamp_min(0)
        return self.edge_keys[torch.searchsorted(self.edge_keys, keys)] == keys

    def compatible(self, left, right):
        return (self.has_edge(left[:, :, None], right[:, None, :]) &
                (left[:, :, None] >= 0) & (right[:, None, :] >= 0))

    def pack_domains(self, rows, widths):
        ids = []
        for axis, width in enumerate(widths):
            padded = np.full((len(rows), width), -1, dtype=np.int64)
            for i, domains in enumerate(rows):
                padded[i, :len(domains[axis])] = sorted(domains[axis])
            ids.append(torch.as_tensor(padded, device=self.device))
        return ids

    def batch(self, family, rows, widths, triangle_kernel):
        ids = self.pack_domains(rows, widths)
        if family == "star":
            viable = ids[0] >= 0
            for leaf in ids[1:]:
                viable &= self.compatible(ids[0], leaf).any(2)
            return viable.any(1)
        edges = [self.compatible(ids[a], ids[b]) for a, b in FIXED_EDGES[family]]
        if family == "edge":
            return edges[0].flatten(1).any(1)
        if triangle_kernel == "intersection":
            # Only existing pairs on the closing edge enter the intersection.
            batch, left, right = edges[2].nonzero(as_tuple=True)
            supports = (edges[0][batch, left] & edges[1].transpose(1, 2)[batch, right]).any(1)
            counts = torch.zeros(len(rows), dtype=torch.int32, device=self.device)
            counts.index_add_(0, batch, supports.to(torch.int32))
            return counts > 0
        first = torch.bmm(edges[0].float(), edges[1].float()) > 0
        return (first & edges[2]).flatten(1).any(1)

    def injective_star(self, rows, widths):
        """Test Hall's condition on all nonempty subsets of the leaves."""
        universes = [sorted(set().union(*row[1:])) for row in rows]
        leaves = len(widths) - 1
        width = max(map(len, universes))
        images = np.full((len(rows), width), -1, dtype=np.int64)
        centers = np.full((len(rows), widths[0]), -1, dtype=np.int64)
        domains = np.zeros((len(rows), leaves, width), dtype=np.bool_)
        for i, (row, universe) in enumerate(zip(rows, universes, strict=True)):
            images[i, :len(universe)] = universe
            centers[i, :len(row[0])] = sorted(row[0])
            index = {image: j for j, image in enumerate(universe)}
            for j, domain in enumerate(row[1:]):
                domains[i, j, [index[image] for image in domain]] = True
        center_ids = torch.as_tensor(centers, device=self.device)
        adjacent = self.compatible(center_ids, torch.as_tensor(images, device=self.device))
        bits = torch.arange(1, 1 << leaves, device=self.device)[:, None]
        axes = torch.arange(leaves, device=self.device)
        members = ((bits >> axes) & 1).float()
        unions = members @ torch.as_tensor(domains, device=self.device).float() > 0
        counts = adjacent.float() @ unions.float().transpose(1, 2)
        return ((center_ids >= 0) & (counts >= members.sum(1)).all(2)).any(1)

    def refine(self, rows, widths, edges, do_arcs, stats):
        ids = self.pack_domains(rows, widths)
        images = torch.cat(ids, dim=1).sort(dim=1).values
        distinct = (images[:, 0] >= 0).int() + ((images[:, 1:] >= 0) &
                    (images[:, 1:] != images[:, :-1])).sum(1)
        hall = (distinct < len(widths)).cpu().tolist()
        if do_arcs and not all(hall):
            compatible = [(a, b, self.compatible(ids[a], ids[b])) for a, b in edges]
            keep = [domain >= 0 for domain in ids]
            for _ in range(2):
                next_keep = [mask.clone() for mask in keep]
                for a, b, rule in compatible:
                    next_keep[a] &= (rule & keep[b][:, None, :]).any(2)
                    next_keep[b] &= (rule & keep[a][:, :, None]).any(1)
                keep = next_keep
            masks = [mask.cpu().numpy() for mask in keep]
        else:
            masks = None
        results, narrowed = {}, []
        for i, row in enumerate(rows):
            if hall[i]:
                results[i] = False
                if stats is not None:
                    stats["subset_hall_cuts"] += 1
                continue
            reduced = (row if masks is None else
                       tuple(frozenset(image for image, valid in zip(sorted(domain), mask[i]) if valid)
                             for domain, mask in zip(row, masks, strict=True)))
            if not all(reduced):
                results[i] = False
                if stats is not None:
                    stats["subset_arc_cuts"] += 1
            elif self.assignment_work(tuple(map(len, reduced))) <= self.budget:
                narrowed.append((i, reduced))
                if stats is not None:
                    stats["subset_refined_to_exact"] += self.assignment_work(tuple(map(len, row))) > self.budget
            elif stats is not None:
                stats["subset_exact_over_budget"] += 1
        return results, narrowed

    def assignments(self, rows, required_edges):
        """Enumerate each complete domain product by mixed-radix indexing."""
        lengths = np.asarray([list(map(len, domains)) for domains in rows], dtype=np.int64)
        ends = np.cumsum(lengths, axis=1)
        offsets = ends - lengths
        counts = np.cumprod(lengths, axis=1)
        strides = counts // lengths
        packed = np.full((len(rows), int(ends[:, -1].max())), -1, dtype=np.int64)
        for i, domains in enumerate(rows):
            for j, domain in enumerate(domains):
                packed[i, offsets[i, j]:ends[i, j]] = sorted(domain)
        rank = torch.arange(int(counts[:, -1].max()), device=self.device)[None, :, None]
        sizes = torch.as_tensor(lengths, device=self.device)[:, None, :]
        radix = torch.as_tensor(strides, device=self.device)[:, None, :]
        indices = rank // radix % sizes + torch.as_tensor(offsets, device=self.device)[:, None, :]
        selected = torch.as_tensor(packed, device=self.device).gather(1, indices.flatten(1))
        selected = selected.reshape(indices.shape)
        ordered = selected.sort(dim=-1).values
        within = rank.squeeze(-1) < torch.as_tensor(counts[:, -1:].copy(), device=self.device)
        valid = within & (ordered[..., 1:] != ordered[..., :-1]).all(dim=-1)
        if required_edges:
            left, right = torch.tensor(required_edges, device=self.device).T
            valid &= self.has_edge(selected[..., left], selected[..., right]).all(dim=-1)
        return valid.any(1)

    @torch.no_grad()
    def __call__(self, family, tasks, *, triangle_kernel="matrix", required_edges=None,
                 subset_refinement=True, stats=None):
        exact = family in ("triple", "subset")
        if exact and (required_edges is None or len(tasks) != len(required_edges)):
            raise ValueError("Provide the required query edges for each triple or subset")
        results = [None] * len(tasks)
        groups = defaultdict(list)
        for i, domains in enumerate(tasks):
            widths = tuple(map(len, domains))
            if min(widths) == 0:
                results[i] = False
            elif (self.assignment_work(widths) if family == "subset" and not subset_refinement
                  else self.work(family, widths)) <= self.budget:
                bucket = tuple((width - 1).bit_length() for width in widths)
                edges = required_edges[i] if exact else ()
                do_arcs = bool(edges) and sum(widths[a] * widths[b] for a, b in edges) <= self.budget
                groups[bucket, edges, do_arcs].append((i, domains))
        for (_, edges, do_arcs), group in groups.items():
            pending = iter(group)
            while chunk := list(islice(pending, self.batch_size)):
                rows = [domains for _, domains in chunk]
                if family == "subset" and subset_refinement:
                    widths = tuple(max(map(len, column)) for column in zip(*rows, strict=True))
                    proofs, narrowed = self.refine(rows, widths, edges, do_arcs, stats)
                    for i, supported in proofs.items():
                        results[chunk[i][0]] = supported
                    if narrowed:
                        exact_rows = [row for _, row in narrowed]
                        supported = self.assignments(exact_rows, edges).cpu().tolist()
                        for (i, _), verdict in zip(narrowed, supported, strict=True):
                            results[chunk[i][0]] = verdict
                            if stats is not None:
                                stats["subset_exact_calls"] += 1
                    continue
                if exact:
                    result = self.assignments(rows, edges)
                else:
                    widths = tuple(max(map(len, column)) for column in zip(*rows, strict=True))
                    result = (self.injective_star(rows, widths) if family == "injective_star"
                              else self.batch(family, rows, widths, triangle_kernel))
                for (i, _), supported in zip(chunk, result.cpu().tolist(), strict=True):
                    results[i] = supported
        return results
