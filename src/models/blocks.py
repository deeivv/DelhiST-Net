"""Reusable neural blocks: temporal encoders, dynamic graph builder, graph conv, fusion."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Temporal encoders
# --------------------------------------------------------------------------- #
class MultiScaleTCN(nn.Module):
    """Dilated causal convolutions at several scales, fused by learned gates.

    Implemented as gated residual blocks (``tanh`` x ``sigmoid``) with dilation
    ``1, 2, 4`` hours so that 3 h, 6 h and 12 h periodicities can be captured
    inside the 12 h encoder window.
    """

    def __init__(self, dim: int, scales: Tuple[int, ...] = (1, 2, 4), dropout: float = 0.1):
        super().__init__()
        self.scales = tuple(scales)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(dim, 2 * dim, kernel_size=3, dilation=s, padding=s),
                    nn.GLU(dim=1),
                )
                for s in self.scales
            ]
        )
        self.gate = nn.Parameter(torch.zeros(len(self.scales)))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """``h``: [B, T, N, d] -> [B, N, d] (last time step summary)."""
        b, t, n, d = h.shape
        x = h.permute(0, 2, 3, 1).reshape(b * n, d, t)
        weights = torch.softmax(self.gate, dim=0)
        out = 0.0
        for w, branch in zip(weights, self.branches):
            out = out + w * branch(x)
        out = out[..., -1]
        out = self.drop(self.norm(out))
        return out.view(b, n, d)


class TemporalTransformer(nn.Module):
    """Transformer encoder over the history window, per node (weights shared)."""

    def __init__(self, dim: int, layers: int = 2, heads: int = 4, dropout: float = 0.1,
                 max_len: int = 64):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=2 * dim, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, n, d = h.shape
        x = h.permute(0, 2, 1, 3).reshape(b * n, t, d)
        x = x + self.pos[:, :t]
        x = self.encoder(x)
        return self.norm(x[:, -1]).view(b, n, d)


class RecurrentTemporal(nn.Module):
    """LSTM/GRU over the history window, per node (weights shared)."""

    def __init__(self, dim: int, kind: str = "lstm", layers: int = 1, dropout: float = 0.1):
        super().__init__()
        rnn_cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn_cls(dim, dim, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, n, d = h.shape
        x = h.permute(0, 2, 1, 3).reshape(b * n, t, d)
        out, _ = self.rnn(x)
        return self.norm(out[:, -1]).view(b, n, d)


class NodeTemporalEncoder(nn.Module):
    """Summarize the history window per node with a multi-scale or attention stack."""

    def __init__(self, dim: int, kind: str = "transformer", layers: int = 2,
                 heads: int = 4, scales: Tuple[int, ...] = (1, 2, 4), dropout: float = 0.1):
        super().__init__()
        self.kind = kind
        if kind == "transformer":
            self.net = TemporalTransformer(dim, layers, heads, dropout)
        elif kind in {"lstm", "gru"}:
            self.net = RecurrentTemporal(dim, kind, layers, dropout)
        elif kind == "tcn":
            self.net = MultiScaleTCN(dim, scales, dropout)
        else:
            raise ValueError(f"unknown temporal encoder {kind!r}")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


# --------------------------------------------------------------------------- #
# Dynamic graph construction
# --------------------------------------------------------------------------- #
class GraphBuilder(nn.Module):
    """Build a sparse, per-sample adjacency with an optional static prior.

    Modes
    -----
    ``static``           fixed physical graph (no learning).
    ``adaptive``         ``softmax(ReLU(E1 E2^T))`` node-embedding graph.
    ``dynamic``          adaptive prior gated by attention over traffic state.
    ``context_dynamic``  static prior + attention over *traffic state and context*.

    The contextual score is low-rank (``rank`` latent factors), so the cost is
    ``O(B N^2 rank)`` instead of ``O(B N^2 d)``.
    """

    def __init__(self, dim: int, n_nodes: int, rank: int = 8, topk: int = 6,
                 mode: str = "context_dynamic", ctx_dim: int = 0):
        super().__init__()
        assert mode in {"static", "adaptive", "dynamic", "context_dynamic"}
        self.mode = mode
        self.topk = topk
        self.rank = rank
        self.n_nodes = n_nodes
        if mode in {"adaptive", "dynamic", "context_dynamic"}:
            self.e1 = nn.Parameter(torch.randn(n_nodes, rank) * 0.1)
            self.e2 = nn.Parameter(torch.randn(n_nodes, rank) * 0.1)
        qk_in = dim + (ctx_dim if mode == "context_dynamic" else 0)
        if mode in {"dynamic", "context_dynamic"}:
            self.q = nn.Linear(qk_in, rank, bias=False)
            self.k = nn.Linear(qk_in, rank, bias=False)
        self.temp = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        z: torch.Tensor,            # [B, N, d] node summaries
        ctx: torch.Tensor | None,   # [B, C] window-level context
        prior: torch.Tensor,        # [N, N] static prior
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = z.shape
        device = z.device
        eps = 1e-6

        log_prior = torch.zeros(n, n, device=device)
        if self.mode in {"static"}:
            log_prior = log_prior + torch.log(prior + eps)
        elif self.mode in {"adaptive", "dynamic", "context_dynamic"}:
            ad = F.relu(self.e1 @ self.e2.t())
            ad = ad / (ad.sum(dim=1, keepdim=True) + eps)
            log_prior = log_prior + torch.log(ad + eps)
            if self.mode == "context_dynamic":
                log_prior = log_prior + torch.log(prior + eps)

        if self.mode in {"dynamic", "context_dynamic"}:
            if self.mode == "context_dynamic":
                assert ctx is not None
                feat = torch.cat([z, ctx.unsqueeze(1).expand(-1, n, -1)], dim=-1)
            else:
                feat = z
            q = self.q(feat)                      # [B, N, r]
            k = self.k(feat)                      # [B, N, r]
            scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.rank)
            log_prior = log_prior.unsqueeze(0) + self.temp.clamp(0.1, 5.0) * scores
        else:
            log_prior = log_prior.unsqueeze(0).expand(b, -1, -1)

        k = min(self.topk, n)
        vals, idx = torch.topk(log_prior, k, dim=-1)
        vals = torch.softmax(vals, dim=-1)
        return vals, idx


class SparseGraphConv(nn.Module):
    """Message passing over a per-sample top-k adjacency (no dense N x N matmul)."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor, vals: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        b, n, d = z.shape
        k = idx.shape[-1]
        neigh = z.gather(1, idx.reshape(b, n * k, 1).expand(-1, -1, d)).view(b, n, k, d)
        msg = (vals.unsqueeze(-1) * neigh).sum(dim=2)
        out = self.lin(msg)
        return self.norm(z + self.drop(F.gelu(out)))


# --------------------------------------------------------------------------- #
# Context / fusion
# --------------------------------------------------------------------------- #
class ContextEncoder(nn.Module):
    def __init__(self, ctx_dim: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(ctx)


class AttentionFusion(nn.Module):
    """Learned attention over a small set of modality vectors.

    ``concat`` and ``gate`` variants are provided so the fusion choice is
    ablatable rather than asserted.
    """

    def __init__(self, dim: int, n_modalities: int, mode: str = "attention"):
        super().__init__()
        self.mode = mode
        self.n = n_modalities
        if mode == "attention":
            self.score = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        elif mode == "gate":
            self.gate = nn.Linear(dim, 1)
        else:
            self.proj = nn.Linear(n_modalities * dim, dim)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        if self.mode == "concat":
            return self.proj(torch.cat(feats, dim=-1))
        stack = torch.stack(feats, dim=1)               # [B, M, d] or [B, M, N, d]
        if self.mode == "attention":
            w = torch.softmax(self.score(stack).squeeze(-1), dim=1)
            return (w.unsqueeze(-1) * stack).sum(dim=1)
        if self.mode == "gate":
            # scalar gate per modality (shared linear scorer)
            g = torch.softmax(self.gate(stack).squeeze(-1), dim=1)
            return (g.unsqueeze(-1) * stack).sum(dim=1)
        raise ValueError(f"unknown fusion mode {self.mode!r}")


class HorizonDecoder(nn.Module):
    """Per-node decoder producing ``H`` speed values and ``H x K`` class logits."""

    def __init__(self, dim: int, horizon: int, n_classes: int, cal_dim: int = 0,
                 dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.n_classes = n_classes
        self.cal = nn.Linear(cal_dim, dim) if cal_dim else None
        self.body = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Dropout(dropout))
        self.speed = nn.Linear(dim, 1)
        self.cls = nn.Linear(dim, n_classes)

    def forward(self, z: torch.Tensor, ctx_future: torch.Tensor | None,
                base: torch.Tensor | None = None):
        # z: [B, N, d]; ctx_future: [B, H, cal_dim]
        if self.cal is not None and ctx_future is not None:
            cal = self.cal(ctx_future)                        # [B, H, d]
            z = z.unsqueeze(1) + cal.unsqueeze(2)             # [B, H, N, d]
        else:
            z = z.unsqueeze(1).expand(-1, self.horizon, -1, -1)
        h = self.body(z)
        delta = self.speed(h).squeeze(-1)                     # [B, H, N]
        if base is not None:
            # anchored (residual) parameterisation: predict the change from the
            # last known standardised value instead of the absolute level
            delta = delta + base.unsqueeze(1)
        logits = self.cls(h)                                  # [B, H, N, K]
        return delta, logits
