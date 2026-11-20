"""DelhiST-Net: context-aware dynamic spatio-temporal graph network.

Pipeline
--------
``x`` -> node-wise temporal encoder -> dynamic graph builder (traffic state +
context + static prior) -> sparse spatial message passing -> context fusion ->
shared representation -> multi-task heads (speed regression, congestion class).

Every component is switchable so the ablation ladder in the paper is produced by
the same code path (see ``configs/experiments.yaml``).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .blocks import (
    AttentionFusion,
    ContextEncoder,
    GraphBuilder,
    HorizonDecoder,
    NodeTemporalEncoder,
    SparseGraphConv,
)


class DelhiSTNet(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        n_classes: int,
        static_dim: int,
        ctx_dim: int,
        cal_dim: int,
        horizon: int,
        history: int = 12,
        in_dim: int = 10,
        hidden: int = 40,
        graph_layers: int = 2,
        temporal_layers: int = 2,
        heads: int = 4,
        rank: int = 8,
        topk: int = 6,
        temporal: str = "transformer",
        scales: Sequence[int] = (1, 2, 4),
        fusion: str = "attention",
        graph_mode: str = "context_dynamic",
        use_context: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.use_context = use_context
        self.graph_mode = graph_mode
        self.in_proj = nn.Linear(in_dim, hidden)
        # Node identity. Because the target is standardised per node, two nodes with
        # identical local dynamics are otherwise indistinguishable to a weight-shared
        # encoder, and the decoder cannot recover a node-specific level. The learned
        # identity embedding (as in AGCRN / STAEformer) plus a projection of the static
        # road attributes supplies it.
        self.node_emb = nn.Parameter(torch.zeros(n_nodes, hidden))
        nn.init.trunc_normal_(self.node_emb, std=0.02)
        self.static_proj = nn.Linear(static_dim, hidden) if static_dim > 0 else None
        self.temporal = NodeTemporalEncoder(
            hidden, kind=temporal, layers=temporal_layers, heads=heads,
            scales=tuple(scales), dropout=dropout,
        )
        self.ctx_encoder = ContextEncoder(ctx_dim, hidden, dropout) if use_context and ctx_dim else None
        self.graph = (
            GraphBuilder(
                dim=hidden, n_nodes=n_nodes, rank=rank, topk=topk, mode=graph_mode,
                ctx_dim=ctx_dim if use_context else 0,
            )
            if graph_mode != "none"
            else None
        )
        self.spatial = nn.ModuleList([SparseGraphConv(hidden, dropout) for _ in range(graph_layers)])

        n_modalities = 2 if self.ctx_encoder is not None else 1
        if fusion == "concat" and n_modalities == 1:
            fusion = "gate"
        self.fusion = AttentionFusion(hidden, n_modalities, fusion) if fusion else None
        self.decoder = HorizonDecoder(hidden, horizon, n_classes, cal_dim, dropout)
        self.last_graph: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_future: torch.Tensor,
        static: torch.Tensor,
        prior: torch.Tensor,
    ):
        # x: [B, T, N, 2 + C_cal]
        h = self.in_proj(x)                          # [B, T, N, d]
        h = h + self.node_emb.unsqueeze(0).unsqueeze(0)
        if self.static_proj is not None and static is not None:
            h = h + self.static_proj(static).unsqueeze(0).unsqueeze(0)
        z = self.temporal(h)                         # [B, N, d]
        ctx_vec = ctx.mean(dim=1) if ctx.numel() else None  # [B, C]
        if self.graph is not None:
            vals, idx = self.graph(z, ctx_vec if self.use_context else None, prior)
            self.last_graph = (vals.detach(), idx.detach())
            zs = z
            for layer in self.spatial:
                zs = layer(zs, vals, idx)
        else:
            zs = z
        if self.ctx_encoder is not None and ctx_vec is not None:
            c = self.ctx_encoder(ctx_vec).unsqueeze(1).expand(-1, zs.shape[1], -1)
            z = self.fusion([zs, c]) if self.fusion is not None else torch.cat([zs, c], dim=-1)
        else:
            z = zs
        # Identity skip. Message passing mixes each node with its neighbours, so the
        # pooled vector no longer isolates the node's own level. Re-injecting the
        # identity (and static) embedding keeps the decoder able to emit a
        # node-specific baseline while the graph path supplies the dynamics.
        z = z + self.node_emb.unsqueeze(0)
        if self.static_proj is not None and static is not None:
            z = z + self.static_proj(static).unsqueeze(0)
        speed, logits = self.decoder(z, ctx_future if self.use_context else None)
        return speed, logits, {"adjacency": self.last_graph}
