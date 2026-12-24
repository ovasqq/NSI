"""Learn the initial images and the two decisions in a single-image move."""

import torch
from torch import nn

from experiments.benchmark_embedding_repair import pack, state_features
from models.embedding_repair import MappingEncoder


def start_row(problem, unknown, fixed=None):
    fixed = fixed or {}
    row = state_features(problem, (0,) * len(problem.domains), (), [])
    row["images"] = tuple(fixed.get(u, unknown) for u in range(len(problem.domains)))
    row["scalars"] = [(degree, 0., domain, 0., float(u in fixed), 0.)
                      for u, (degree, _, domain, _) in enumerate(row["scalars"])]
    return row


def move_row(problem, mapping, broken, pivots, available):
    row = state_features(problem, mapping, broken, [])
    scalars = []
    for u, values in enumerate(row["scalars"]):
        free = available.get(u)
        if free:
            domains = [free, *(problem.target[mapping[w]] for w in problem.neighbors[u])]
            domains.sort(key=len)
            exact = any(all(v in domain for domain in domains[1:]) for v in domains[0])
        else:
            exact = False
        scalars.append((*values, float(u in pivots), float(exact)))
    row["scalars"] = scalars
    return row


class ImagePolicy(MappingEncoder):
    def __init__(self, num_labels, vector_width, width, *, step):
        super().__init__(num_labels, vector_width, width, layers=2, heads=4, scalar_features=6)
        self.image_query = nn.Linear(width, width, bias=False)
        self.image_key = nn.Linear(vector_width, width, bias=False)
        self.vertex = nn.Linear(width, 1) if step else None

    def contexts(self, vectors, batch):
        nodes, _ = self.encode(vectors, *batch)
        return nodes, self.image_query(nodes) / self.image_query.out_features ** .5


def features(rows, device):
    return tuple(t.to(device) for t in pack(rows, scalar_features=6)[:5])


class StartPolicy:
    def __init__(self, model, vectors):
        self.model = model.eval()
        self.vectors = torch.cat((vectors, torch.zeros_like(vectors[:1])))
        self.keys = self.model.image_key(vectors).detach()

    @torch.inference_mode()
    def __call__(self, problem, fixed):
        x = features([start_row(problem, len(self.keys), fixed)], self.keys.device)
        _, contexts = self.model.contexts(self.vectors, x)
        return (contexts[0] @ self.keys.T).cpu().numpy()


class StepPolicy:
    def __init__(self, model, vectors):
        self.model = model.eval()
        self.vectors = vectors
        self.keys = self.model.image_key(vectors).detach()

    @torch.inference_mode()
    def __call__(self, problem, mapping, broken, pivots, available, vertex_limit, image_limit):
        return self.ranked(problem, mapping, broken, pivots, available, vertex_limit, image_limit)

    @torch.inference_mode()
    def ranked(self, problem, mapping, broken, pivots, available, vertex_limit, image_limit, *, vertex=None):
        row = move_row(problem, mapping, broken, pivots, available)
        nodes, contexts = self.model.contexts(self.vectors, features([row], self.keys.device))
        logits = self.model.vertex(nodes[0]).squeeze(-1).tolist()
        vertices = [vertex] if vertex is not None else sorted(available, key=lambda u: (-logits[u], u))[:vertex_limit]
        ranked = []
        for u in vertices:
            domain = torch.tensor(sorted(available[u]), device=self.keys.device)
            scores = (self.keys[domain] @ contexts[0, u]).log_softmax(0)
            best = torch.argsort(scores, descending=True, stable=True)[:image_limit]
            for v, score in zip(domain[best].tolist(), scores[best].tolist()):
                ranked.append((logits[u] + score, u, v))
        return [(u, v) for _, u, v in sorted(ranked, key=lambda item: (-item[0], item[1], item[2]))]
