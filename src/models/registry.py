"""Model zoo: one architecture family instantiated with different inductive biases.

Baselines deliberately share the training harness, the input tensors and the
decoder so that the only difference between them is the modelling assumption
under test (graph type, temporal encoder, context, fusion).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class LinearAR(nn.Module):
    """Per-node linear autoregression (a VAR-style baseline) with the same heads."""

    def __init__(self, history: int, horizon: int, n_classes: int, cal_dim: int,
                 in_dim: int = 2, **_):
        super().__init__()
        self.history = history
        self.horizon = horizon
        self.n_classes = n_classes
        feat = history * in_dim
        self.speed = nn.Linear(feat, horizon)
        self.cls = nn.Linear(feat, horizon * n_classes)

    def forward(self, x, ctx, ctx_future, static, prior):
        b, t, n, f = x.shape
        z = x.permute(0, 2, 1, 3).reshape(b, n, t * f)
        speed = self.speed(z).permute(0, 2, 1)            # [B, H, N]
        logits = self.cls(z).view(b, self.horizon, n, self.n_classes)
        return speed, logits, {"adjacency": None}


# name -> kwargs for DelhiSTNet (see models/delhist.py)
MODEL_ZOO: Dict[str, Dict] = {
    # --- non-graph temporal baselines -------------------------------------
    "lstm":        dict(temporal="lstm", graph_mode="none", use_context=False, fusion=None, temporal_layers=1),
    "gru":         dict(temporal="gru", graph_mode="none", use_context=False, fusion=None, temporal_layers=1),
    "tcn":         dict(temporal="tcn", graph_mode="none", use_context=False, fusion=None),
    "transformer": dict(temporal="transformer", graph_mode="none", use_context=False, fusion=None),
    # --- graph baselines ---------------------------------------------------
    "stgcn":       dict(temporal="tcn", graph_mode="static", use_context=False, fusion=None),
    "agcrn":       dict(temporal="gru", graph_mode="adaptive", use_context=False, fusion=None),
    "gwnet":       dict(temporal="tcn", graph_mode="adaptive", use_context=False, fusion=None),
    "astgcn":      dict(temporal="transformer", graph_mode="dynamic", use_context=False, fusion=None),
    "staeformer":  dict(temporal="transformer", graph_mode="adaptive", use_context=False, fusion=None),
    # --- context baseline (no dynamic graph) -------------------------------
    "context_static": dict(temporal="transformer", graph_mode="static", use_context=True, fusion="attention"),
    # --- DelhiST-Net and ablation variants ---------------------------------
    "delhist_static":   dict(temporal="transformer", graph_mode="static", use_context=True, fusion="attention"),
    "delhist_adaptive": dict(temporal="transformer", graph_mode="adaptive", use_context=True, fusion="attention"),
    "delhist_dynamic":  dict(temporal="transformer", graph_mode="dynamic", use_context=True, fusion="attention"),
    "delhist_concat":   dict(temporal="transformer", graph_mode="context_dynamic", use_context=True, fusion="concat"),
    "delhist_gate":     dict(temporal="transformer", graph_mode="context_dynamic", use_context=True, fusion="gate"),
    "delhist_scale1":   dict(temporal="tcn", graph_mode="context_dynamic", use_context=True, fusion="attention", scales=(1,)),
    "delhist_tcn":      dict(temporal="tcn", graph_mode="context_dynamic", use_context=True, fusion="attention"),
    "delhist_nocontext": dict(temporal="transformer", graph_mode="dynamic", use_context=False, fusion=None),
    "delhist":          dict(temporal="transformer", graph_mode="context_dynamic", use_context=True, fusion="attention"),
}

MULTI_TASK_MODELS = {"delhist", "delhist_static", "delhist_adaptive", "delhist_dynamic",
                     "delhist_concat", "delhist_gate", "delhist_scale1", "delhist_tcn",
                     "context_static"}


def build_model(name: str, *, n_nodes: int, n_classes: int, static_dim: int,
                ctx_dim: int, cal_dim: int, horizon: int, history: int, in_dim: int = 10,
                hidden: int = 40, dropout: float = 0.1, graph_layers: int = 2,
                temporal_layers: int = 2, heads: int = 4, rank: int = 8,
                topk: int = 6) -> nn.Module:
    from .delhist import DelhiSTNet

    if name == "linear_ar":
        return LinearAR(history, horizon, n_classes, cal_dim, in_dim=in_dim)
    if name not in MODEL_ZOO:
        raise KeyError(f"unknown model {name!r}; available: {sorted(MODEL_ZOO)}")
    kwargs = dict(
        n_nodes=n_nodes, n_classes=n_classes, static_dim=static_dim, ctx_dim=ctx_dim,
        cal_dim=cal_dim, horizon=horizon, history=history, hidden=hidden, in_dim=in_dim,
        graph_layers=graph_layers, temporal_layers=temporal_layers, heads=heads,
        rank=rank, topk=topk, dropout=dropout,
    )
    # model-specific settings win over the shared defaults, never duplicate them
    kwargs.update(MODEL_ZOO[name])
    return DelhiSTNet(**kwargs)
