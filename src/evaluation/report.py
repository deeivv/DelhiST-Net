"""Aggregation of experiment JSONs into paper-ready tables and statistics."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..utils.config import dump_json

MODEL_LABELS = {
    "persistence": "Persistence",
    "historical_average": "Historical average",
    "class_prior": "Class prior",
    "linear_ar": "Linear AR (VAR-style)",
    "lstm": "LSTM",
    "gru": "GRU",
    "tcn": "Multi-scale TCN",
    "transformer": "Temporal Transformer",
    "stgcn": "STGCN*",
    "agcrn": "AGCRN*",
    "gwnet": "Graph WaveNet*",
    "astgcn": "ASTGCN*",
    "staeformer": "STAEformer*",
    "context_static": "Context + static graph",
    "delhist_static": "DelhiST-Net (static graph)",
    "delhist_adaptive": "DelhiST-Net (adaptive graph)",
    "delhist_dynamic": "DelhiST-Net (traffic-only dynamic)",
    "delhist_nocontext": "DelhiST-Net (dynamic, no context)",
    "delhist_concat": "DelhiST-Net (concat fusion)",
    "delhist_gate": "DelhiST-Net (gated fusion)",
    "delhist_scale1": "DelhiST-Net (single-scale TCN)",
    "delhist_tcn": "DelhiST-Net (multi-scale TCN)",
    "delhist": "DelhiST-Net (full)",
}


def label_of(model: str, suffix: str = "") -> str:
    base = MODEL_LABELS.get(model, model)
    return f"{base}{(' ' + suffix) if suffix else ''}"


def collect(results_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in glob.glob(str(Path(results_dir) / "metrics" / "*.json")):
        try:
            d = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        if "regression" not in d:
            continue
        reg = d.get("regression", {})
        cls = d.get("classification", {})
        rows.append({
            "file": Path(path).name,
            "dataset": d.get("dataset"),
            "model": d.get("model"),
            "seed": d.get("seed"),
            "task_mode": d.get("task_mode"),
            "context": d.get("context_groups"),
            "tag": d.get("tag", ""),
            "mae": reg.get("mae"),
            "rmse": reg.get("rmse"),
            "mape": reg.get("mape"),
            "wmape": reg.get("wmape"),
            "r2": reg.get("r2"),
            "macro_f1": cls.get("macro_f1"),
            "accuracy": cls.get("accuracy"),
            "balanced_accuracy": cls.get("balanced_accuracy"),
            "mcc": cls.get("mcc"),
            "roc_auc": cls.get("roc_auc_macro"),
            "pr_auc": cls.get("pr_auc_macro"),
            "n_params": d.get("n_params"),
            "train_seconds": d.get("train_seconds"),
            "best_epoch": d.get("best_epoch"),
            "epochs_run": d.get("epochs_run"),
            "n_test_windows": d.get("n_test_windows"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["model_label"] = df.apply(lambda r: label_of(r["model"], r.get("tag") or ""), axis=1)
    return df


def aggregate(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return sub
    keys = ["model", "task_mode", "context", "tag"]
    agg = sub.groupby(keys, dropna=False).agg(
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        mape_mean=("mape", "mean"),
        r2_mean=("r2", "mean"),
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        acc_mean=("accuracy", "mean"),
        bal_acc_mean=("balanced_accuracy", "mean"),
        mcc_mean=("mcc", "mean"),
        auc_mean=("roc_auc", "mean"),
        n_params=("n_params", "max"),
        seconds_mean=("train_seconds", "mean"),
        seeds=("seed", "nunique"),
        windows=("n_test_windows", "max"),
    ).reset_index()
    agg["label"] = [
        label_of(m, "weather-only" if c == "weather" else
                 "calendar-only" if c == "calendar" else
                 "speed-only" if t == "speed" else
                 "classification-only" if t == "class" else "")
        for m, t, c in zip(agg["model"], agg["task_mode"], agg["context"])
    ]
    return agg.sort_values("mae_mean", na_position="last")


def to_markdown(agg: pd.DataFrame, caption: str) -> str:
    cols = [
        ("label", "Model"), ("mae_mean", "MAE"), ("mae_std", "MAE sd"),
        ("rmse_mean", "RMSE"), ("mape_mean", "MAPE (%)"), ("r2_mean", "R²"),
        ("f1_mean", "Macro F1"), ("bal_acc_mean", "Bal. acc."),
        ("n_params", "Params"), ("seeds", "Seeds"),
    ]
    lines = [f"**{caption}**", "", "| " + " | ".join(c[1] for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in agg.iterrows():
        cells = []
        for key, _ in cols:
            v = r.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("–")
            elif key == "n_params":
                cells.append(f"{int(v):,}" if v else "–")
            elif key == "seeds":
                cells.append(f"{int(v)}")
            elif key == "label":
                cells.append(str(v))
            else:
                cells.append(f"{v:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Paired statistics on saved test predictions
# --------------------------------------------------------------------------- #
def per_window_mae(pred_path: Path) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Per-window MAE and the forecast origins, so comparisons can be aligned."""
    if not pred_path.exists():
        return None
    z = np.load(pred_path)
    y, p, m = z["y_raw"], z["speed"], z["mask"]
    err = np.abs(y - p) * m
    denom = m.sum(axis=(1, 2))
    mae = np.where(denom > 0, err.sum(axis=(1, 2)) / np.maximum(denom, 1), np.nan)
    return mae, z["origin"]


def paired_comparison(pred_dir: Path, stem_a: str, stem_b: str,
                      n_boot: int = 1000, seed: int = 0) -> Dict:
    ra = per_window_mae(pred_dir / f"{stem_a}.npz")
    rb = per_window_mae(pred_dir / f"{stem_b}.npz")
    if ra is None or rb is None:
        return {"available": False}
    a, oa = ra
    b, ob = rb
    # Align by forecast origin: a paired test is only valid on identical windows.
    if oa.shape == ob.shape and np.array_equal(oa, ob):
        pass
    else:
        common, ia, ib = np.intersect1d(oa, ob, assume_unique=True, return_indices=True)
        if common.size == 0:
            return {"available": False, "reason": "no common forecast origins"}
        a, b = a[ia], b[ib]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    diff = a - b
    try:
        stat, p_value = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    except ValueError:  # all differences are zero
        stat, p_value = float("nan"), 1.0
    rng = np.random.default_rng(seed)
    boot = np.array([np.mean(rng.choice(diff, size=diff.size, replace=True)) for _ in range(n_boot)])
    lo, hi = np.quantile(boot, [0.025, 0.975])

    # Diebold-Mariano with a Newey-West (lag = 0) variance on the loss differential
    d = diff
    dm = float(np.mean(d) / np.sqrt(np.var(d, ddof=1) / len(d))) if len(d) > 2 else float("nan")
    dm_p = float(2 * (1 - stats.norm.cdf(abs(dm)))) if np.isfinite(dm) else float("nan")
    return {
        "available": True,
        "n_windows": int(len(diff)),
        "mae_a": float(np.mean(a)),
        "mae_b": float(np.mean(b)),
        "delta": float(np.mean(diff)),
        "ci95": [float(lo), float(hi)],
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p_value),
        "dm_stat": dm,
        "dm_p": dm_p,
        "rel_improvement_pct": float(100.0 * np.mean(diff) / np.mean(a)) if np.mean(a) else float("nan"),
    }
