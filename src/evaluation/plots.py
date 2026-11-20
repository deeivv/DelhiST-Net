"""Figure generation from recorded experiment outputs (no synthetic data)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})

CLASS_COLORS = ["#2b8cbe", "#fdae61", "#d7191c"]


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def training_curves(results_dir: Path, out: Path, dataset: str, models: Sequence[str]) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for model in models:
        for path in sorted((results_dir / "metrics").glob(f"{dataset}__{model}__*__s*.json")):
            d = json.load(open(path, encoding="utf-8"))
            hist = pd.DataFrame(d.get("history", []))
            if hist.empty:
                continue
            ax[0].plot(hist["epoch"], hist["train_loss"], alpha=0.7, lw=1,
                       label=f"{model} s{d['seed']}")
            ax[1].plot(hist["epoch"], hist["mae"], alpha=0.85, lw=1.2,
                       label=f"{model} s{d['seed']}")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation MAE")
    ax[0].set_title("Optimisation"); ax[1].set_title("Validation error")
    ax[1].legend(fontsize=6, frameon=False)
    return _save(fig, out)


def mae_by_horizon(df: pd.DataFrame, results_dir: Path, out: Path, dataset: str,
                   models: Sequence[str]) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for model in models:
        vals = []
        for path in sorted((results_dir / "metrics").glob(f"{dataset}__{model}__*__s*.json")):
            d = json.load(open(path, encoding="utf-8"))
            ph = d.get("per_horizon", [])
            if ph:
                vals.append([p.get("reg_mae", np.nan) for p in ph])
        if not vals:
            continue
        arr = np.array(vals, dtype=float)
        ax.plot(np.arange(1, arr.shape[1] + 1), np.nanmean(arr, axis=0), marker="o",
                lw=1.4, label=model)
    ax.set_xlabel("forecast horizon (h)")
    ax.set_ylabel("MAE")
    ax.legend(fontsize=7, frameon=False)
    return _save(fig, out)


def confusion_matrix_figure(cm: List[List[int]], class_names: Sequence[str], out: Path,
                            title: str) -> Path:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}\n({norm[i, j]:.2f})", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("observed"); ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, out)


def predicted_vs_actual(pred_file: Path, out: Path, unit: str, limit: Optional[float] = None) -> Path:
    z = np.load(pred_file)
    y = z["y_raw"].reshape(-1)
    p = z["speed"].reshape(-1)
    m = z["mask"].reshape(-1) > 0
    y, p = y[m], p[m]
    idx = np.random.default_rng(0).choice(len(y), size=min(20000, len(y)), replace=False)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.scatter(y[idx], p[idx], s=1.5, alpha=0.25, color="#2b8cbe", rasterized=True)
    hi = limit or float(np.quantile(y, 0.995))
    ax.plot([0, hi], [0, hi], color="black", lw=0.8, ls="--")
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel(f"observed ({unit})"); ax.set_ylabel(f"predicted ({unit})")
    return _save(fig, out)


def spatial_error_map(meta: pd.DataFrame, node_mae: Sequence[float], out: Path, city: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    sc = ax.scatter(meta["lon"], meta["lat"], c=node_mae, s=10, cmap="magma_r")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title(f"{city}: node MAE")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="MAE")
    return _save(fig, out)


def error_by_group(groups: Dict[str, Dict], out: Path, xlabel: str, ylabel: str) -> Path:
    items = sorted(((k, v.get("mae")) for k, v in groups.items() if v.get("mae") is not None),
                   key=lambda kv: str(kv[0]))
    labels = [str(k) for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(max(3.4, 0.42 * len(labels) + 1.4), 2.8))
    ax.bar(labels, vals, color="#2b8cbe")
    ax.set_ylabel(ylabel); ax.set_xlabel(xlabel)
    ax.tick_params(axis="x", rotation=45 if len(labels) > 8 else 0, labelsize=7)
    return _save(fig, out)


def ablation_bar(labels: Sequence[str], values: Sequence[float], errs: Sequence[float],
                 out: Path, ylabel: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = np.arange(len(labels))
    ax.bar(x, values, yerr=errs, capsize=2, color="#2b8cbe")
    ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    return _save(fig, out)


def adjacency_heatmap(values: np.ndarray, index: np.ndarray, n_show: int, out: Path,
                      title: str) -> Path:
    n = int(max(index.max(), values.shape[1])) + 1
    dense = np.zeros((n, n))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            dense[i, index[i, j]] = values[i, j]
    k = min(n_show, n)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(dense[:k, :k], cmap="viridis")
    ax.set_title(title); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, out)


def graph_rewiring(values: np.ndarray, index: np.ndarray, congestion: np.ndarray,
                   out: Path) -> Path:
    """Fraction of top-k neighbours that change between low- and high-demand windows."""
    n = int(index.max()) + 1
    low = congestion <= np.quantile(congestion, 0.25)
    high = congestion >= np.quantile(congestion, 0.75)
    sets_low = [set(index[i].ravel()) for i in np.where(low)[0]]
    sets_high = [set(index[i].ravel()) for i in np.where(high)[0]]
    base = sets_low[0] if sets_low else set()
    overlap = [len(base & s) / max(len(base), 1) for s in sets_high]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.plot(range(len(overlap)), overlap, marker="o", ms=3, lw=1)
    ax.set_xlabel("high-demand window index")
    ax.set_ylabel("neighbour overlap with a low-demand window")
    ax.set_ylim(0, 1.05)
    return _save(fig, out)
