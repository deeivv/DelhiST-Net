"""Regression and classification metrics computed on observed cells only."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def masked_regression(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray,
                      min_speed: float = 5.0) -> Dict[str, float]:
    """MAE / RMSE / MAPE / WMAPE / R² on the cells where ``mask == 1``."""
    yt = np.asarray(y_true)[mask > 0].astype(np.float64)
    yp = np.asarray(y_pred)[mask > 0].astype(np.float64)
    if yt.size == 0:
        return {k: float("nan") for k in ("mae", "rmse", "mape", "wmape", "r2", "n")}
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    nz = yt > min_speed
    mape = float(np.mean(np.abs(err[nz]) / yt[nz]) * 100.0) if nz.sum() else float("nan")
    wmape = float(np.sum(np.abs(err)) / max(np.sum(np.abs(yt)), 1e-8) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "mape": mape, "wmape": wmape, "r2": r2, "n": int(yt.size)}


def masked_classification(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int,
                          probs: Optional[np.ndarray] = None) -> Dict[str, object]:
    yt = np.asarray(y_true).ravel().astype(int)
    yp = np.asarray(y_pred).ravel().astype(int)
    valid = yt >= 0
    yt, yp = yt[valid], yp[valid]
    if yt.size == 0:
        return {"accuracy": float("nan"), "macro_f1": float("nan"), "n": 0}
    labels = list(range(n_classes))
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)
    out: Dict[str, object] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "mcc": float(matthews_corrcoef(yt, yp)) if len(np.unique(yt)) > 1 else float("nan"),
        "precision_per_class": p.tolist(),
        "recall_per_class": r.tolist(),
        "f1_per_class": f.tolist(),
        "support_per_class": s.tolist(),
        "confusion_matrix": cm.tolist(),
        "n": int(yt.size),
    }
    if probs is not None:
        pr = np.asarray(probs)
        pr = pr.reshape(-1, pr.shape[-1])[valid]
        present = [c for c in labels if (yt == c).sum() > 0]
        try:
            if len(present) > 1:
                out["roc_auc_macro"] = float(
                    roc_auc_score(yt, pr[:, present], multi_class="ovr", average="macro", labels=present)
                )
            out["pr_auc_macro"] = float(
                average_precision_score(
                    np.eye(n_classes)[yt][:, present], pr[:, present], average="macro"
                )
            )
        except Exception:
            out["roc_auc_macro"] = float("nan")
            out["pr_auc_macro"] = float("nan")
    return out


def per_horizon(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> list:
    """Regression metrics for each forecast step ``h = 1..H``."""
    out = []
    for h in range(y_true.shape[0]):
        m = masked_regression(y_true[h], y_pred[h], mask[h])
        m["horizon"] = h + 1
        out.append(m)
    return out
