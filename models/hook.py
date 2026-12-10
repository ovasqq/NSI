"""NeuGN as a reorder hook for search.enumerate.enumerate_matches.

At search depth < max_depth the local candidates C_M(u) are sorted by the
model's logit for "u ↦ v", descending (ties: smaller id first, via a stable
sort of the id-ordered list). Deeper levels keep the baseline id order.
The hook only permutes, so completeness is untouched.
"""

from __future__ import annotations

import time

import torch

from models.encoding import collate, encode_query, encode_state
from models.neugn import NeuGN
from queries.euler import euler_sequence
from search.graph import Graph


class NeuGNReorder:
    def __init__(self, model: NeuGN, q: Graph, max_depth: int | None = 10,
                 device: str | torch.device = "cpu", shift: int = 0,
                 *, capture_state: bool = False, capture_scores: bool = False,
                 check_head: torch.nn.Module | None = None, check_threshold: float = 0.0,
                 domain_only: bool = False):
        self.model, self.max_depth, self.device, self.shift = model, max_depth, device, shift
        self.num_g = model.cfg.num_g
        # Fixed per query: Euler sequence from vertex 0, shift 0.
        self.qenc = encode_query(q, euler_sequence(q), paper_input=model.cfg.paper_input)
        self.calls = 0
        self.seconds = 0.0
        self.capture_state = capture_state
        self.capture_scores = capture_scores or capture_state
        self.check_head, self.check_threshold = check_head, check_threshold
        self.domain_only = domain_only
        self.check_decisions: dict[int, list[bool]] = {}
        self.gate_decisions = self.gate_skips = 0
        # Sibling candidates share a parent anchor. Descending only changes deeper entries.
        self.ranking_context: dict[int, tuple[torch.Tensor | None, torch.Tensor]] = {}
        with torch.inference_mode():
            probe = self._batch([-1] * q.n, 0)
            self.h_q = model.query_vector(probe)

    def _batch(self, mapping: list[int], target: int) -> dict[str, torch.Tensor]:
        state = encode_state(self.qenc, mapping, target, self.shift, self.num_g)
        return {k: v.to(self.device) for k, v in collate([state]).items()}

    def scores(self, mapping: list[int], u: int, cands: list[int]) -> torch.Tensor:
        with torch.inference_mode():
            if self.domain_only:
                state = self.model.state_vector(self._batch(mapping, u), self.h_q)
                indices = torch.tensor(cands, device=state.device)
                return self.model.candidate_logits(state, indices)[0].cpu()
            logits = self.model(self._batch(mapping, u), self.h_q)[0]
            return logits[torch.tensor(cands, device=logits.device)].cpu()

    def __call__(self, depth: int, u: int, mapping: list[int], cands: list[int]) -> list[int]:
        if self.max_depth is not None and depth >= self.max_depth:
            return cands
        t0 = time.perf_counter()
        state = None
        if self.check_head is not None:
            with torch.inference_mode():
                indices = torch.tensor([cands], device=self.device)
                logits, checks = self.model.rank_and_check(
                    self._batch(mapping, u), indices, self.check_head, self.h_q,
                    domain_only=self.domain_only,
                )
                ranks = logits if self.domain_only else logits.gather(1, indices)
                s, decisions = torch.stack(
                    (ranks[0], (checks[0] > self.check_threshold)),
                ).cpu()
        elif self.capture_state:
            with torch.inference_mode():
                state = self.model.state_vector(self._batch(mapping, u), self.h_q)
                indices = torch.tensor(cands, device=state.device)
                ranks = (self.model.candidate_logits(state, indices) if self.domain_only
                         else self.model.out(state)[:, indices])
                packed = torch.cat((ranks[0], state[0])).cpu()
                s, state = packed.split((len(cands), state.shape[-1]))
        else:
            s = self.scores(mapping, u, cands)
        order = torch.argsort(-s, stable=True).tolist()
        if self.check_head is not None:
            self.check_decisions[depth] = decisions[order].bool().tolist()
        if self.capture_scores:
            self.ranking_context[depth] = (state, s[order])
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return [cands[i] for i in order]
