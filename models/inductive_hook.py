"""Inductive scorer as a reorder hook for search.enumerate.enumerate_matches.

At search depth < max_depth, computes for every local candidate v three
training-free state-candidate features (degree_ratio, degree_rank, lookahead)
and sorts by the model's per-candidate score. Only permutes, so completeness is
untouched.
"""

from __future__ import annotations

import math
import time

import torch

from models.encoding import collate, encode_query, encode_state
from models.inductive import InductiveNeuGN
from queries.euler import euler_sequence
from search.enumerate import SearchSpace
from search.graph import Graph


class InductiveReorder:
    def __init__(self, model: InductiveNeuGN, q: Graph, max_depth: int = 3,
                 device: str | torch.device = "cpu", shift: int = 0, cand=None,
                 space: SearchSpace | None = None):
        self.model, self.max_depth, self.device, self.shift = model, max_depth, device, shift
        self.num_g = model.num_g
        self.space = space
        self.q_logdeg = torch.tensor(q.degree, dtype=torch.float32, device=device).log1p()
        cand_count = [len(c) for c in cand] if cand is not None else None
        self.qenc = encode_query(q, euler_sequence(q), cand_count)
        self.calls = 0
        self.seconds = 0.0
        with torch.inference_mode():
            probe = self._batch([-1] * q.n, 0)
            self.h_q = model.query_vector(probe)

    def _batch(self, mapping: list[int], target: int) -> dict[str, torch.Tensor]:
        state = encode_state(self.qenc, mapping, target, self.shift, self.num_g)
        return {k: v.to(self.device) for k, v in collate([state]).items()}

    def _extra(self, depth: int, u: int, mapping: list[int], cands: list[int]) -> torch.Tensor:
        """(1, K, 3) = [degree_ratio, degree_rank, log1p(lookahead)]."""
        gld = self.model.g_logdeg  # (n,)
        ld = gld[torch.tensor(cands, dtype=torch.long, device=self.device)].float()
        ratio = ld - self.q_logdeg[u]
        # fraction of candidates with degree <= deg(v) (logdeg is monotone in deg)
        rank = (ld[None, :] <= ld[:, None]).float().mean(dim=1)
        lookahead = torch.zeros_like(ld)
        if self.space is not None and depth + 1 < len(self.space.order):
            used = {x for x in mapping if x >= 0}
            for k, v in enumerate(cands):
                m2 = list(mapping); m2[u] = v
                lookahead[k] = self.space.local_candidates(depth + 1, m2, used | {v}).__len__()
        extra = torch.stack([ratio, rank, torch.log1p(lookahead)], dim=-1)
        return extra.unsqueeze(0)  # (1, K, 3)

    def scores(self, depth: int, mapping: list[int], u: int, cands: list[int]) -> torch.Tensor:
        with torch.inference_mode():
            s = self.model(self._batch(mapping, u), self.h_q)[0]  # (d,)
            vids = torch.tensor([cands], device=self.device)
            extra = self._extra(depth, u, mapping, cands)
            return self.model.score(s.unsqueeze(0), vids, extra)[0].cpu()

    def __call__(self, depth: int, u: int, mapping: list[int], cands: list[int]) -> list[int]:
        if depth >= self.max_depth:
            return cands
        t0 = time.perf_counter()
        s = self.scores(depth, mapping, u, cands)
        order = torch.argsort(-s, stable=True).tolist()
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return [cands[i] for i in order]
