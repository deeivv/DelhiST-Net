"""Non-learned reference forecasts (persistence, seasonal mean, class prior).

These are intentionally simple, but they are the baselines a reviewer expects to
see for urban speed series and they are evaluated on exactly the same windows as
the learned models.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..data.window import PreparedData


def persistence(prep: PreparedData, split: str) -> Dict[str, np.ndarray]:
    """Repeat the last observed value of the input window over the horizon."""
    origins = prep.index[split]
    h = prep.history
    out = np.zeros((len(origins), prep.horizon, prep.n_nodes), dtype=np.float32)
    y = np.zeros_like(out)
    mask = np.zeros_like(out)
    cls = np.full(out.shape, -1, dtype=np.int64)
    for i, o in enumerate(origins):
        last = prep.y_raw[o + h - 1]
        out[i] = last[None, :]
        y[i] = prep.y_raw[o + h:o + h + prep.horizon]
        mask[i] = np.isfinite(y[i])
        cls[i] = np.where(mask[i] > 0, prep.labels[o + h:o + h + prep.horizon], -1)
    return {"speed": np.nan_to_num(out, nan=np.nanmean(out)), "y_raw": y,
            "mask": mask, "cls": cls, "origin": origins}


def historical_average(prep: PreparedData, split: str) -> Dict[str, np.ndarray]:
    """Per node x hour-of-day mean computed on the training block only."""
    ds = prep.ds
    lo, hi = ds.splits["train"]
    hours = ds.timestamps.hour.to_numpy()
    n_nodes = prep.n_nodes
    table = np.full((24, n_nodes), np.nan, dtype=np.float64)
    raw = prep.y_raw[lo:hi]
    for hr in range(24):
        sel = hours[lo:hi] == hr
        if sel.sum():
            table[hr] = np.nanmean(raw[sel], axis=0)
    global_mean = np.nanmean(raw, axis=0)
    table = np.where(np.isfinite(table), table, global_mean[None, :])

    origins = prep.index[split]
    h = prep.history
    out = np.zeros((len(origins), prep.horizon, n_nodes), dtype=np.float32)
    y = np.zeros_like(out)
    mask = np.zeros_like(out)
    cls = np.full(out.shape, -1, dtype=np.int64)
    for i, o in enumerate(origins):
        tgt = o + h
        for k in range(prep.horizon):
            hr = ds.timestamps[tgt + k].hour
            out[i, k] = table[hr]
        y[i] = prep.y_raw[tgt:tgt + prep.horizon]
        mask[i] = np.isfinite(y[i])
        cls[i] = np.where(mask[i] > 0, prep.labels[tgt:tgt + prep.horizon], -1)
    return {"speed": np.nan_to_num(out, nan=np.nanmean(table)), "y_raw": y,
            "mask": mask, "cls": cls, "origin": origins}


def class_prior(prep: PreparedData, split: str) -> Dict[str, np.ndarray]:
    """Modal congestion class per node x hour-of-day from the training block."""
    ds = prep.ds
    lo, hi = ds.splits["train"]
    n_classes = len(ds.class_names)
    hours = ds.timestamps.hour.to_numpy()
    labels = prep.labels[lo:hi]
    table = np.zeros((24, prep.n_nodes), dtype=np.int64)
    for hr in range(24):
        sel = hours[lo:hi] == hr
        block = labels[sel]
        counts = np.stack([(block == c).sum(axis=0) for c in range(n_classes)], axis=0)
        table[hr] = counts.argmax(axis=0)

    origins = prep.index[split]
    h = prep.history
    out = np.full((len(origins), prep.horizon, prep.n_nodes, n_classes), -1e3, dtype=np.float32)
    for i, o in enumerate(origins):
        tgt = o + h
        for k in range(prep.horizon):
            hr = ds.timestamps[tgt + k].hour
            out[i, k, np.arange(prep.n_nodes), table[hr]] = 1e3
    return {"logits": out, "origin": origins}
