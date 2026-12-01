"""Autoregressive selection of distinct residual query vertices."""
from math import log1p

import torch
from torch import nn
from torch.distributions import Categorical


class TriplePointer(nn.Module):
    def __init__(self, device, anchor_dim=0, width=32, architecture="attention", variable_size=False,
                 allow_skip=False, max_size=None):
        super().__init__()
        if max_size is not None and (not variable_size or max_size < 2):
            raise ValueError("max_size requires variable_size and must be at least two")
        self.max_size = max_size
        self.token = nn.Linear(5, width)
        self.architecture = architecture
        if architecture == "attention":
            self.relations = nn.Linear(2, 1)
            self.encoder = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0., batch_first=True)
        else:
            self.relations = nn.Sequential(nn.Linear(2, width), nn.ReLU())
            self.encoder = nn.Sequential(nn.Linear(width*2, width*2), nn.ReLU(),
                                         nn.Linear(width*2, width))
            if architecture == "message":
                self.message = nn.Linear(width, width)
        self.anchor = nn.Linear(anchor_dim, width, bias=False) if anchor_dim else None
        self.pointer = nn.Linear(width, width, bias=False)
        self.stop = nn.Linear(width, 1) if variable_size else None
        self.skip = nn.Linear(width, 1) if allow_skip else None
        self.update = nn.GRUCell(width, width)
        self.to(device)

    def forward(self, space, domains, anchor, *, sample=False, witness=None, forced=None, allow_skip=True):
        vertices = sorted(domains)
        sizes = [len(domains[u]) for u in vertices]
        device = self.token.weight.device
        pairs = [[(float(v in space.q.adj_set[u]),
                   len(domains[u] & domains[v]) / min(len(domains[u]), len(domains[v])))
                  for v in vertices] for u in vertices]
        tokens = [[log1p(w), log1p(space.q.degree[u]), log1p(len(space.q.adj_set[u] & domains.keys())),
                   log1p(len(space.cand_set[u])), len(vertices)/space.q.n] for u,w in zip(vertices,sizes)]
        h = self.token(torch.tensor(tokens, device=device, dtype=torch.float32))
        relations = self.relations(torch.tensor(pairs, device=device))
        if self.architecture == "attention":
            # The unbatched path preserves the additive mask during inference.
            h = self.encoder(h, src_mask=relations.squeeze(-1))
        else:
            if self.architecture == "message":
                relations = relations * self.message(h).unsqueeze(0)
            h = self.encoder(torch.cat((h, relations.mean(dim=1)), dim=-1))
        state = h.mean(0)
        if self.anchor is not None and anchor is not None:
            state = state + self.anchor(torch.as_tensor(anchor, device=device))
        selected = []
        logprob = h.new_zeros(())
        mask = torch.zeros(len(vertices), device=device, dtype=torch.bool)
        steps = min(len(vertices), self.max_size or len(vertices)) if self.stop is not None else 3
        for target in (witness, forced):
            if target is not None and len(target) > steps:
                raise ValueError("Target subset exceeds the Pointer size limit")
        for step in range(steps):
            logits = (h @ self.pointer(state)).masked_fill(mask, float('-inf'))
            can_stop = self.stop is not None and step >= 2
            can_skip = allow_skip and self.skip is not None and step == 0
            if can_skip:
                logits = torch.cat((logits, self.skip(state)))
            if can_stop:
                logits = torch.cat((logits, self.stop(state)))
            dist = Categorical(logits=logits)
            if can_skip:
                if witness == () or forced == ():
                    return (), dist.logits[-1]
                if witness is None and forced is None:
                    first = dist.sample() if sample else logits.argmax()
                    if first.item() == len(vertices):
                        return (), dist.logits[-1]
            if witness is not None:
                valid = torch.tensor([u in witness for u in vertices], device=device) & ~mask
                if can_skip:
                    valid = torch.cat((valid, valid.new_tensor([False])))
                if can_stop:
                    valid = torch.cat((valid, valid.new_tensor([step == len(witness)])))
                logprob = logprob + torch.logsumexp(dist.logits.masked_fill(~valid, float('-inf')), dim=0)
                if step == len(witness):
                    break
                choice = Categorical(logits=logits.detach().masked_fill(~valid, float('-inf'))).sample()
            else:
                if forced is not None:
                    index = len(vertices) if step == len(forced) else vertices.index(forced[step])
                    choice = logits.new_tensor(index, dtype=torch.long)
                else:
                    choice = first if can_skip else dist.sample() if sample else logits.argmax()
                logprob = logprob + dist.log_prob(choice)
                if can_stop and choice.item() == len(vertices):
                    break
            selected.append(choice)
            mask = mask.scatter(0, choice.reshape(1), True)
            state = self.update(h.index_select(0, choice.reshape(1)), state.unsqueeze(0))[0]
        return tuple(vertices[i] for i in torch.stack(selected).tolist()), logprob
