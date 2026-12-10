"""NeuGN: QSExtractor (GCN over Q) + GGNavigator (bidirectional Transformer
over the Euler sequence). Output: logits over all vertices of G for the
vertex marked CLS.

Input sequence: [h_Q] [anchor] tok_1 … tok_L. The paper variant shares the
anchor's content and vertex-position embeddings with the target CLS tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models.encoding import NUM_QVERT, cls_id


@dataclass
class NeuGNConfig:
    num_g: int  # |V(G)|: size of the ID vocabulary and of the output layer
    num_labels: int
    d: int = 256
    layers: int = 2  # paper: 2 for Hamster/LastFM, 4 otherwise
    heads: int = 8
    ffn: int = 1024
    gcn_layers: int = 2
    dropout: float = 0.1
    max_len: int = 512  # max Euler-sequence length (+2 for h_Q and anchor)
    token_labels: bool = True
    use_gcn: bool = True  # False = ablation "without GCN"
    input_variant: str = "legacy"

    def __post_init__(self):
        if self.input_variant not in ("legacy", "paper"):
            raise ValueError(f"Unknown NeuGN input variant: {self.input_variant}")
        if self.paper_input:
            self.token_labels = False

    @property
    def paper_input(self) -> bool:
        return self.input_variant == "paper"

    def to_dict(self) -> dict:
        config = asdict(self)
        if self.input_variant == "legacy":
            del config["input_variant"]
        return config


class QSExtractor(nn.Module):
    """Label embedding -> GCN layers -> max-pooling -> h_Q."""

    def __init__(self, cfg, *, paper_input: bool = False):
        super().__init__()
        self.paper_input = paper_input
        self.label_emb = nn.Embedding(cfg.num_labels, cfg.d)
        self.layers = nn.ModuleList(
            nn.Linear(cfg.d, cfg.d, bias=not self.paper_input) for _ in range(cfg.gcn_layers)
        )

    def vertices(self, q_labels, q_adj):
        h = self.label_emb(q_labels)  # (B, n, d)
        for i, lin in enumerate(self.layers):
            h = q_adj @ lin(h)
            if self.paper_input or i + 1 < len(self.layers):
                h = torch.relu(h)
        return h

    def forward(self, q_labels, q_adj, q_mask):
        h = self.vertices(q_labels, q_adj)
        return h.masked_fill(~q_mask[..., None], float("-inf")).max(dim=1).values


class NeuGN(nn.Module):
    def __init__(self, cfg: NeuGNConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.qs = QSExtractor(cfg, paper_input=cfg.paper_input) if cfg.use_gcn else None
        self.content_emb = nn.Embedding(cfg.num_g + 2, d)  # + PAD, CLS
        self.qvert_emb = nn.Embedding(NUM_QVERT, d)
        self.pos_emb = nn.Embedding(cfg.max_len + 2, d)
        self.label_emb = nn.Embedding(cfg.num_labels, d) if cfg.token_labels else None
        self.anchor = None if cfg.paper_input else nn.Parameter(torch.randn(d) * 0.02)
        self.no_query = nn.Parameter(torch.zeros(d))  # stands in for h_Q without GCN
        self.norm_in = nn.Identity() if cfg.paper_input else nn.LayerNorm(d)
        if cfg.paper_input:
            nn.init.orthogonal_(self.qvert_emb.weight)
        layer = nn.TransformerEncoderLayer(
            d, cfg.heads, cfg.ffn, cfg.dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, cfg.num_g)

    def query_vector(self, batch) -> torch.Tensor:
        b = batch["content"].shape[0]
        if self.qs is None:
            return self.no_query.expand(b, -1)
        return self.qs(batch["q_labels"], batch["q_adj"], batch["q_mask"])

    def forward(self, batch, h_q: torch.Tensor | None = None) -> torch.Tensor:
        """Returns logits (B, |V(G)|). `h_q` may be passed in precomputed
        (it depends only on Q, so search computes it once per query)."""
        return self.out(self.state_vector(batch, h_q))

    def rank_and_check(
        self, batch, candidates: torch.Tensor, check_head: nn.Module,
        h_q: torch.Tensor | None = None, *, domain_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ranking logits over G and check logits for the requested (B, C) IDs."""
        state = self.state_vector(batch, h_q)
        ranks = self.candidate_logits(state, candidates) if domain_only else self.out(state)
        checks = check_head(state, self.content_emb(candidates))
        return ranks, checks

    def candidate_logits(self, state: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Project onto shared (C,) indices or batched (B, C) indices."""
        if candidates.ndim == 1:
            return F.linear(state, self.out.weight.index_select(0, candidates),
                            self.out.bias.index_select(0, candidates))
        weights = self.out.weight[candidates]
        return torch.bmm(weights, state.unsqueeze(-1)).squeeze(-1) + self.out.bias[candidates]

    def state_vector(self, batch, h_q: torch.Tensor | None = None) -> torch.Tensor:
        """Transformer anchor before the vertex-ranking projection."""
        content = batch["content"]
        b, L = content.shape
        if L + 2 > self.pos_emb.num_embeddings:
            raise ValueError(f"sequence of length {L} exceeds max_len={self.cfg.max_len}")
        if h_q is None:
            h_q = self.query_vector(batch)

        tok = self.mapping_tokens(batch)
        if self.cfg.paper_input:
            anchor = self.content_emb.weight[cls_id(self.cfg.num_g)] + self.qvert_emb(batch["anchor_qvert"])
        else:
            anchor = self.anchor.expand(b, -1)
        x = torch.cat([h_q[:, None], anchor[:, None], tok], dim=1)
        x = x + self.pos_emb(torch.arange(L + 2, device=x.device))[None]
        x = self.norm_in(x)

        keep = torch.cat(
            [torch.ones(b, 2, dtype=torch.bool, device=x.device), batch["tok_mask"]], dim=1
        )
        x = self.encoder(x, src_key_padding_mask=~keep)
        return x[:, 1]

    def mapping_tokens(self, batch) -> torch.Tensor:
        tok = self.content_emb(batch["content"]) + self.qvert_emb(batch["qvert"])
        if self.label_emb is not None:
            tok = tok + self.label_emb(batch["tok_label"])
        return tok
