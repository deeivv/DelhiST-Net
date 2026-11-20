"""Execute one (dataset, model, seed) experiment end-to-end."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.bbsr import build_bbsr
from ..data.dataset import TrafficDataset
from ..data.delhi import build_delhi
from ..data.window import PreparedData, WindowDataset, collate, prepare
from ..evaluation.metrics import masked_classification, masked_regression
from ..models.registry import MULTI_TASK_MODELS, build_model
from ..training.trainer import Trainer
from ..utils.config import dump_json, resolve
from ..utils.seeding import seed_everything

WEATHER_PREFIX = "weather:"
CALENDAR_PREFIX = "calendar:"


# --------------------------------------------------------------------------- #
# Dataset caching
# --------------------------------------------------------------------------- #
def get_dataset(name: str, cfg: Dict) -> TrafficDataset:
    cache_dir = resolve(cfg, "processed")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{name}.npz"
    if cache.exists():
        return _load_npz_dataset(cache)
    ds = build_bbsr(cfg) if name.startswith("bbsr") else build_delhi(cfg)
    _save_npz_dataset(ds, cache)
    return ds


def _save_npz_dataset(ds: TrafficDataset, path: Path) -> None:
    meta_csv = path.with_suffix(".meta.csv")
    ds.meta.to_csv(meta_csv, index=False)
    np.savez_compressed(
        path,
        values=ds.values, static=ds.static, adjacency=ds.adjacency,
        connectivity=ds.connectivity, labels=ds.labels, weather=ds.weather,
        calendar=ds.calendar,
        # store seconds since the epoch, not ``asi8``: pandas >= 3 preserves the
        # index unit, so ``asi8`` may be microseconds and silently round-trip to
        # 1970 when read back as nanoseconds.
        timestamps=ds.timestamps.as_unit("s").asi8,
        class_names=np.array(ds.class_names), static_names=np.array(ds.static_names),
        weather_names=np.array(ds.weather_names), calendar_names=np.array(ds.calendar_names),
        splits=np.array([ds.splits[k] for k in ("train", "val", "test")]),
        name=np.array([ds.name]), city=np.array([ds.city]), task=np.array([ds.task]),
        target_unit=np.array([ds.target_unit]),
    )


def _load_npz_dataset(path: Path) -> TrafficDataset:
    z = np.load(path, allow_pickle=False)
    meta = pd.read_csv(path.with_suffix(".meta.csv"))
    raw_ts = z["timestamps"]
    if raw_ts.dtype.kind == "M":
        timestamps = pd.DatetimeIndex(raw_ts.astype("datetime64[s]")).tz_localize("UTC")
    elif raw_ts.dtype.kind in "iu":
        mag = float(np.abs(raw_ts).max()) if raw_ts.size else 0.0
        unit = "s" if mag < 1e12 else ("us" if mag < 1e17 else "ns")
        timestamps = pd.to_datetime(raw_ts.astype("int64"), unit=unit, utc=True)
    else:  # legacy object arrays of datetimes
        timestamps = pd.to_datetime(raw_ts, utc=True)
    return TrafficDataset(
        name=str(z["name"][0]), city=str(z["city"][0]), values=z["values"],
        timestamps=timestamps,
        static=z["static"], static_names=list(z["static_names"]),
        adjacency=z["adjacency"], connectivity=z["connectivity"],
        labels=z["labels"], class_names=list(z["class_names"]),
        weather=z["weather"], weather_names=list(z["weather_names"]),
        calendar=z["calendar"], calendar_names=list(z["calendar_names"]),
        meta=meta, target_unit=str(z["target_unit"][0]), task=str(z["task"][0]),
        splits={k: tuple(int(v) for v in row) for k, row in
                zip(("train", "val", "test"), z["splits"])},
    )


# --------------------------------------------------------------------------- #
# Context column selection (weather / calendar ablations)
# --------------------------------------------------------------------------- #
def context_columns(prep: PreparedData, groups: str) -> List[int]:
    names = prep.ctx_names
    if groups == "none":
        return []
    cols = []
    for i, n in enumerate(names):
        if groups in {"both", "weather"} and n.startswith(WEATHER_PREFIX):
            cols.append(i)
        if groups in {"both", "calendar"} and n.startswith(CALENDAR_PREFIX):
            cols.append(i)
    return cols


def _class_weights(labels: np.ndarray, lo: int, hi: int, n_classes: int,
                   mode: str = "balanced") -> Optional[np.ndarray]:
    block = labels[lo:hi]
    counts = np.array([(block == k).sum() for k in range(n_classes)], dtype=np.float64)
    if mode == "none" or counts.sum() == 0:
        return None
    w = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    return (w / w.mean()).astype(np.float32)


# --------------------------------------------------------------------------- #
# Rich evaluation
# --------------------------------------------------------------------------- #
def _group_metrics(y: np.ndarray, pred: np.ndarray, mask: np.ndarray,
                   groups: np.ndarray, name: str) -> Dict[str, Dict]:
    out = {}
    for g in pd.unique(groups):
        sel = groups == g
        if sel.sum() == 0:
            continue
        out[str(g)] = masked_regression(y[sel], pred[sel], mask[sel])
    return out


def evaluate_predictions(pred: Dict[str, np.ndarray], prep: PreparedData,
                         out: Dict) -> Dict:
    y = pred["y_raw"]                                    # [B, H, N]
    p = pred["speed"]
    m = pred["mask"]
    cls_pred = pred["logits"].argmax(-1)
    cls_true = pred["cls"]

    reg = masked_regression(y, p, m)
    cl = masked_classification(cls_true, cls_pred, pred["logits"].shape[-1],
                               probs=_softmax(pred["logits"]))
    out["regression"] = reg
    out["classification"] = cl

    # per forecast horizon
    per_h = []
    for h in range(y.shape[1]):
        r = masked_regression(y[:, h], p[:, h], m[:, h])
        c = masked_classification(cls_true[:, h], cls_pred[:, h],
                                  pred["logits"].shape[-1])
        per_h.append({"horizon": h + 1, **{f"reg_{k}": v for k, v in r.items()},
                      **{f"cls_{k}": v for k, v in c.items() if np.isscalar(v)}})
    out["per_horizon"] = per_h

    # time-of-day / weekday / weather / congestion regime stratification
    ts = prep.ds.timestamps
    origins = pred["origin"]
    h_idx = np.arange(y.shape[1])
    stamps = np.array([ts[o + prep.history + h] for o in origins for h in h_idx])
    stamps = stamps.reshape(len(origins), len(h_idx))
    yd = y.reshape(-1, y.shape[-1])
    pd_ = p.reshape(-1, p.shape[-1])
    md = m.reshape(-1, m.shape[-1])
    outs = stamps.reshape(-1)
    hour = np.array([t.hour for t in outs])
    weekend = np.array([t.dayofweek >= 5 for t in outs])
    out["by_hour"] = _group_metrics(yd, pd_, md, hour, "hour")
    out["by_weekday"] = _group_metrics(yd, pd_, md, weekend, "weekend")
    weather = _weather_group(prep, origins)
    out["by_weather"] = _group_metrics(yd, pd_, md, weather, "weather")

    # error by observed congestion regime (target class)
    cl_flat = cls_true.reshape(-1, cls_true.shape[-1])
    valid = cl_flat >= 0
    per_regime = {}
    for k, cname in enumerate(prep.ds.class_names):
        sel = cl_flat == k
        sel2 = valid & sel
        if sel2.any():
            per_regime[cname] = masked_regression(yd, pd_, md * sel2.astype(np.float32))
    out["by_congestion_regime"] = per_regime

    # per-node error (for spatial maps)
    node_mae = []
    for n in range(y.shape[-1]):
        r = masked_regression(y[:, :, n], p[:, :, n], m[:, :, n])
        node_mae.append(r["mae"])
    out["node_mae"] = node_mae
    out["n_test_windows"] = int(len(origins))
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _weather_group(prep: PreparedData, origins: np.ndarray) -> np.ndarray:
    """Dry / light-rain / rain label for the forecast origin hour."""
    names = prep.ds.weather_names
    idx = {n: i for i, n in enumerate(names)}
    raw = prep.ds.weather
    rows = origins + prep.history
    precip = raw[rows, idx["precipitation"]]
    labels = np.where(precip > 0.0, "light_rain", "dry")
    labels = np.where(precip >= 2.5, "rain", labels)
    return np.repeat(labels, prep.horizon)


# --------------------------------------------------------------------------- #
# Single run
# --------------------------------------------------------------------------- #
def run_experiment(
    dataset_name: str,
    model_name: str,
    seed: int,
    cfg: Dict,
    task_mode: str = "both",
    context_groups: str = "both",
    tag: str = "",
    save: bool = True,
    epochs: Optional[int] = None,
    quiet: bool = False,
) -> Dict:
    seed_everything(seed)
    cfg = json.loads(json.dumps(cfg))
    if epochs is not None:
        cfg["training"]["epochs"] = int(epochs)

    ds = get_dataset(dataset_name, cfg)
    prep = prepare(ds, cfg)
    n_classes = len(ds.class_names)

    cols = context_columns(prep, context_groups)
    use_ctx = len(cols) > 0
    cal_dim = prep.ctx_future.shape[1] if context_groups in {"both", "calendar"} else 0

    train_ds = WindowDataset(prep, "train", cols)
    val_ds = WindowDataset(prep, "val", cols)
    test_ds = WindowDataset(prep, "test", cols)
    bs = int(cfg["training"]["batch_size"])
    g = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate, generator=g),
        "val": DataLoader(val_ds, batch_size=bs * 2, shuffle=False, collate_fn=collate),
        "test": DataLoader(test_ds, batch_size=bs * 2, shuffle=False, collate_fn=collate),
    }

    weights = _class_weights(prep.labels, *ds.splits["train"], n_classes,
                             cfg["training"]["class_weighting"])
    model = build_model(
        model_name, n_nodes=prep.n_nodes, n_classes=n_classes,
        static_dim=ds.static.shape[1], ctx_dim=len(cols), cal_dim=cal_dim,
        horizon=prep.horizon, history=prep.history, in_dim=prep.x_in.shape[-1],
        hidden=int(cfg["model"]["hidden"]), dropout=float(cfg["model"]["dropout"]),
        graph_layers=int(cfg["model"]["graph_layers"]),
        temporal_layers=int(cfg["model"]["temporal_layers"]),
        heads=int(cfg["model"]["attention_heads"]), rank=int(cfg["model"]["graph_rank"]),
        topk=int(cfg["model"]["topk"]),
    )
    if model_name not in MULTI_TASK_MODELS:
        task_mode_model = task_mode
    else:
        task_mode_model = task_mode

    prior = torch.tensor(ds.adjacency, dtype=torch.float32)
    trainer = Trainer(model, cfg, n_classes, prior, prep.y_mean, prep.y_std,
                      class_weights=weights, task_mode=task_mode_model,
                      static=ds.static, seed=seed, transform=prep.transform,
                      profile_anchor=bool(cfg["training"].get("profile_anchor", True)),
                      prior_anchor=bool(cfg["training"].get("prior_anchor", True)))

    log_fn = None
    if not quiet:
        def log_fn(rec):
            print(f"  ep{rec['epoch']:02d} loss={rec['train_loss']:.4f} "
                  f"val_mae={rec['mae']:.3f} f1={rec['macro_f1']:.3f}", flush=True)

    t0 = time.time()
    state = trainer.fit(loaders["train"], loaders["val"], log=log_fn)
    val_pred = trainer.predict(loaders["val"])
    t_pred0 = time.time()
    test_pred = trainer.predict(loaders["test"], keep_adjacency=True)
    inference_seconds = time.time() - t_pred0

    result: Dict = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(seed),
        "task_mode": task_mode,
        "context_groups": context_groups,
        "tag": tag,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(state.best_epoch),
        "epochs_run": int(len(state.history)),
        "train_seconds": float(state.seconds),
        "wall_seconds": float(time.time() - t0),
        "inference_seconds": float(inference_seconds),
        "n_test_windows": int(len(test_ds)),
        "val": {"regression": masked_regression(val_pred["y_raw"], val_pred["speed"], val_pred["mask"]),
                "classification": masked_classification(val_pred["cls"], val_pred["logits"].argmax(-1),
                                                        val_pred["logits"].shape[-1])},
        "history": state.history,
    }
    result = evaluate_predictions(test_pred, prep, result)

    if save:
        tag_s = f"_{tag}" if tag else ""
        stem = f"{dataset_name}__{model_name}__{task_mode}__{context_groups}{tag_s}__s{seed}"
        out_dir = resolve(cfg, "results")
        dump_json(result, out_dir / "metrics" / f"{stem}.json")
        np.savez_compressed(
            out_dir / "predictions" / f"{stem}.npz",
            speed=test_pred["speed"].astype(np.float32),
            y_raw=test_pred["y_raw"].astype(np.float32),
            mask=test_pred["mask"].astype(np.float32),
            cls=test_pred["cls"].astype(np.int16),
            logits=test_pred["logits"].astype(np.float32),
            origin=test_pred["origin"],
        )
    if not quiet:
        r = result["regression"]
        c = result["classification"]
        print(f"[{dataset_name}/{model_name}/s{seed}] test MAE={r['mae']:.3f} "
              f"RMSE={r['rmse']:.3f} macroF1={c['macro_f1']:.3f} "
              f"balAcc={c['balanced_accuracy']:.3f} ({state.seconds:.1f}s)", flush=True)
    return result
