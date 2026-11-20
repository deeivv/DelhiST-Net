"""Model shape, gradient and multi-task loss tests."""
from __future__ import annotations

import numpy as np
import torch

from src.models.registry import MODEL_ZOO, build_model
from src.training.losses import MultiTaskLoss


def _batch(b=2, t=12, n=20, c=15, h=6, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "x": torch.randn(b, t, n, 10, generator=g),
        "ctx": torch.randn(b, t, c, generator=g),
        "ctx_future": torch.randn(b, h, 8, generator=g),
        "y": torch.randn(b, h, n, generator=g),
        "mask": (torch.rand(b, h, n, generator=g) > 0.2).float(),
        "cls": torch.randint(0, k, (b, h, n), generator=g),
        "prior": torch.softmax(torch.randn(n, n, generator=g), dim=-1),
    }


def test_all_models_forward_shape_and_gradients():
    for name in MODEL_ZOO:
        batch = _batch()
        n_classes = 3
        model = build_model(name, n_nodes=20, n_classes=n_classes, static_dim=5,
                            ctx_dim=15, cal_dim=8, horizon=6, history=12, hidden=16)
        speed, logits, _ = model(batch["x"], batch["ctx"], batch["ctx_future"], None, batch["prior"])
        assert speed.shape == (2, 6, 20), name
        assert logits.shape == (2, 6, 20, n_classes), name
        loss = speed.mean() + logits.mean()
        loss.backward()
        grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
        assert any(grads), name


def test_multitask_loss_masks_missing_cells():
    crit = MultiTaskLoss(lambda_speed=1.0, lambda_class=0.5)
    pred = torch.zeros(1, 2, 2)
    true = torch.ones(1, 2, 2) * 100.0
    mask = torch.zeros(1, 2, 2)
    logits = torch.zeros(1, 2, 2, 3)
    cls = torch.full((1, 2, 2), -1, dtype=torch.long)
    loss, parts = crit(pred, true, mask, logits, cls)
    assert float(loss) == 0.0
    assert parts["loss_speed"] == 0.0


def test_classification_loss_respects_ignore_index():
    crit = MultiTaskLoss(lambda_speed=0.0, lambda_class=1.0, mode="both")
    logits = torch.zeros(1, 1, 3, 3)
    cls = torch.tensor([[[0, 1, -1]]])
    mask = torch.ones(1, 1, 3)
    loss, parts = crit(logits, logits, mask, logits, cls)
    expected = float(torch.nn.functional.cross_entropy(logits.reshape(-1, 3)[[0, 1]],
                                                       torch.tensor([0, 1])))
    assert abs(parts["loss_class"] - expected) < 1e-5


def test_graph_modes_produce_distinct_adjacency():
    torch.manual_seed(0)
    batch = _batch(b=4, n=30)
    adj = {}
    for mode in ("static", "adaptive", "dynamic", "context_dynamic"):
        model = build_model(
            {"static": "delhist_static", "adaptive": "delhist_adaptive",
             "dynamic": "delhist_dynamic", "context_dynamic": "delhist"}[mode],
            n_nodes=30, n_classes=3, static_dim=5, ctx_dim=15, cal_dim=8,
            horizon=6, history=12, hidden=16,
        )
        model(batch["x"], batch["ctx"], batch["ctx_future"], None, batch["prior"])
        vals, idx = model.last_graph
        adj[mode] = idx[0].cpu().numpy()
    assert not np.array_equal(adj["static"], adj["adaptive"])
    assert not np.array_equal(adj["adaptive"], adj["dynamic"])


def test_topk_rows_are_normalized():
    model = build_model("delhist", n_nodes=30, n_classes=3, static_dim=5, ctx_dim=15,
                        cal_dim=8, horizon=6, history=12, hidden=16)
    batch = _batch(b=3, n=30)
    model(batch["x"], batch["ctx"], batch["ctx_future"], None, batch["prior"])
    vals, idx = model.last_graph
    assert torch.allclose(vals.sum(-1), torch.ones_like(vals.sum(-1)), atol=1e-5)
    assert idx.shape[-1] == 6
