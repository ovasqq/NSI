"""Inductive candidate scorer (idea 2).

Same query-state encoding as NeuGN (the `content` field still carries a G
vertex id, or PAD/CLS), but the model interprets `content` through a
*feature encoder* instead of an id-embedding table, and the output is a
per-candidate bilinear score instead of a softmax over V(G).

Candidate features are all **training-free** (zero-shot: nothing is fitted per
graph): label (embedding), log-degree, and three state-candidate signals
computed from the search state:

  * degree_ratio = logdeg(v) - logdeg(u)      (candidate vs query vertex);
  * degree_rank  = fraction of candidates with degree <= deg(v);
  * lookahead    = log1p(|C_M(phi(i+1))| if u -> v), the next-step branching
                   factor (a cheap, 1-step version of the p/c "cost").

No neighbour-label histogram (NLF): it is structure-dependent and its learned
correlation does not transfer across rewired graphs. The token *content* for a
matched vertex uses only (label, logdeg); the other three are zero there.

Outputs:
  * `forward(batch, h_q)` -> s (B, d)          : query-state vector;
  * `score(s, vids, extra)` -> (B, K)          : per-candidate score.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from models.encoding import NUM_QVERT
from models.neugn import QSExtractor
from search.graph import Graph

NUM_EXTRA = 4  # logdeg, degree_ratio, degree_rank, lookahead


@dataclass
class InductiveConfig:
    num_labels: int
    d: int = 256
    layers: int = 2
    heads: int = 8
    ffn: int = 1024
    gcn_layers: int = 2
    dropout: float = 0.1
    max_len: int = 512
    feat_dim: int = 64
    token_labels: bool = True
    use_gcn: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def g_features(g: Graph) -> tuple[np.ndarray, np.ndarray]:
    """Raw, graph-independent per-vertex features: (labels, log-degree).
    Recomputed on demand, so no vertex-level parameters are stored."""
    labels = g.labels.astype(np.int64)
    logdeg = np.log1p(g.degree.astype(np.float32))
    return labels, logdeg


class FeatureEncoder(nn.Module):
    """(label embedding, numeric features) -> f(v) in R^d."""

    def __init__(self, num_labels: int, d: int, feat_dim: int = 64):
        super().__init__()
        self.label_emb = nn.Embedding(num_labels, feat_dim)
        self.mlp = nn.Sequential(nn.Linear(feat_dim + NUM_EXTRA, d), nn.ReLU(),
                                 nn.Linear(d, d))

    def forward(self, label_idx: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([self.label_emb(label_idx), numeric], dim=-1))


class InductiveNeuGN(nn.Module):
    def __init__(self, cfg: InductiveConfig, g_label: np.ndarray, g_logdeg: np.ndarray):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.num_g = int(g_label.shape[0])
        self.qs = QSExtractor(cfg) if cfg.use_gcn else None
        self.feat = FeatureEncoder(cfg.num_labels, d, cfg.feat_dim)
        self.pad_vec = nn.Parameter(torch.zeros(d))
        self.cls_vec = nn.Parameter(torch.zeros(d))
        self.qvert_emb = nn.Embedding(NUM_QVERT, d)
        self.pos_emb = nn.Embedding(cfg.max_len + 2, d)
        self.label_emb = nn.Embedding(cfg.num_labels, d) if cfg.token_labels else None
        self.cand_proj = nn.Linear(1, d)  # log1p(|C(u)|) scalar -> d
        self.anchor = nn.Parameter(torch.randn(d) * 0.02)
        self.no_query = nn.Parameter(torch.zeros(d))
        self.norm_in = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d, cfg.heads, cfg.ffn, cfg.dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.W = nn.Parameter(torch.randn(d, d) * 0.02)
        self.bias = nn.Parameter(torch.zeros(1))

        self.register_buffer("g_label", torch.from_numpy(g_label), persistent=False)
        self.register_buffer("g_logdeg", torch.from_numpy(g_logdeg), persistent=False)

    def query_vector(self, batch) -> torch.Tensor:
        b = batch["content"].shape[0]
        if self.qs is None:
            return self.no_query.expand(b, -1)
        return self.qs(batch["q_labels"], batch["q_adj"], batch["q_mask"])

    def _content_features(self, content: torch.Tensor) -> torch.Tensor:
        """content (B, L): G vertex ids, PAD = num_g, CLS = num_g + 1 -> f (B, L, d)."""
        is_pad = content == self.num_g
        is_cls = content == self.num_g + 1
        vid = content.clamp(max=self.num_g - 1)
        logdeg = self.g_logdeg[vid]
        zero = torch.zeros_like(logdeg)
        numeric = torch.stack([logdeg, zero, zero, zero], dim=-1)
        f = self.feat(self.g_label[vid], numeric)
        f = torch.where(is_pad[..., None], self.pad_vec.expand_as(f), f)
        f = torch.where(is_cls[..., None], self.cls_vec.expand_as(f), f)
        return f

    def forward(self, batch, h_q: torch.Tensor | None = None) -> torch.Tensor:
        content = batch["content"]
        b, L = content.shape
        if L + 2 > self.pos_emb.num_embeddings:
            raise ValueError(f"sequence of length {L} exceeds max_len={self.cfg.max_len}")
        if h_q is None:
            h_q = self.query_vector(batch)
        tok = self._content_features(content) + self.qvert_emb(batch["qvert"])
        if self.label_emb is not None:
            tok = tok + self.label_emb(batch["tok_label"])
        if batch.get("cand_count") is not None:
            c = batch["cand_count"].float().log1p().unsqueeze(-1)
            tok = tok + self.cand_proj(c)
        x = torch.cat([h_q[:, None], self.anchor.expand(b, 1, -1), tok], dim=1)
        x = x + self.pos_emb(torch.arange(L + 2, device=x.device))[None]
        x = self.norm_in(x)
        keep = torch.cat(
            [torch.ones(b, 2, dtype=torch.bool, device=x.device), batch["tok_mask"]], dim=1
        )
        x = self.encoder(x, src_key_padding_mask=~keep)
        return x[:, 1]

    def score(self, s: torch.Tensor, vids: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        """Per-candidate score. `s` (B,d); `vids` (B,K); `extra` (B,K,3) =
        [degree_ratio, degree_rank, lookahead]."""
        logdeg = self.g_logdeg[vids]
        numeric = torch.cat([logdeg.unsqueeze(-1), extra], dim=-1)  # (B,K,4)
        f = self.feat(self.g_label[vids], numeric)  # (B,K,d)
        return torch.einsum("bd,bkd->bk", s @ self.W, f) + self.bias
