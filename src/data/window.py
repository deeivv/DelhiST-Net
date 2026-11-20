"""Leakage-safe preprocessing and sliding-window construction.

Every statistic that touches the target (per-node mean/std, demand quantiles) is
computed on the training block only. Missing values are *not* imputed in the
stored target; the encoder input uses a causal forward-fill plus a binary
observation mask, so the model can distinguish "no data" from "zero speed".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .dataset import TrafficDataset


@dataclass
class PreparedData:
    ds: TrafficDataset
    x_in: np.ndarray          # [T, N, 2 + 1 + C_cal] (value, mask, profile, calendar)
    profile_z: np.ndarray     # [T, N] standardized seasonal (node x hour) profile
    prior_log: np.ndarray     # [T, N, K] log train class frequency per node x hour
    y_z: np.ndarray           # [T, N] standardized target, NaN where unobserved
    y_raw: np.ndarray         # [T, N] target in original units, NaN where unobserved
    labels: np.ndarray        # [T, N] int8
    ctx: np.ndarray           # [T, C] standardized exogenous context
    ctx_names: List[str]
    ctx_future: np.ndarray    # [T, Cf] deterministic future calendar
    ctx_future_names: List[str]
    profile_raw: np.ndarray   # [T, N] node x hour-of-day mean, training block only
    y_mean: np.ndarray        # [N]
    y_std: np.ndarray         # [N]
    transform: str
    history: int
    horizon: int
    index: Dict[str, np.ndarray]

    @property
    def n_nodes(self) -> int:
        return int(self.x_in.shape[1])

    def inverse(self, z: np.ndarray) -> np.ndarray:
        out = z * self.y_std[None, None, :] + self.y_mean[None, None, :]
        if self.transform == "log1p":
            out = np.clip(np.expm1(out), 0.0, None)
        return out

    def forward_raw(self, raw: np.ndarray) -> np.ndarray:
        out = raw
        if self.transform == "log1p":
            out = np.log1p(np.clip(out, 0, None))
        return (out - self.y_mean[None, None, :]) / self.y_std[None, None, :]


def _causal_fill(values: np.ndarray, train_hi: int) -> np.ndarray:
    """Forward-fill only (no future information), then training-mean fallback."""
    frame = pd.DataFrame(values)
    filled = frame.ffill()
    fallback = np.nanmean(values[:train_hi], axis=0)
    fallback = np.where(np.isfinite(fallback), fallback, 0.0)
    filled = filled.to_numpy(dtype=np.float32).copy()
    missing = ~np.isfinite(filled)
    if missing.any():
        filled[missing] = np.take(fallback, np.where(missing)[1])
    return filled.astype(np.float32)


def prepare(ds: TrafficDataset, cfg: Dict) -> PreparedData:
    spec = cfg["data"]["bbsr"] if ds.task == "speed" else cfg["data"]["delhi"]
    history = int(spec["history"])
    horizon = int(spec["horizon"])
    transform = "identity" if ds.task == "speed" else "log1p"

    train_lo, train_hi = ds.splits["train"]
    raw = ds.values.astype(np.float64)
    if transform == "log1p":
        raw = np.log1p(np.clip(raw, 0, None))

    y_mean = np.nanmean(raw[train_lo:train_hi], axis=0)
    y_std = np.nanstd(raw[train_lo:train_hi], axis=0)
    y_mean = np.where(np.isfinite(y_mean), y_mean, 0.0)
    y_std = np.where(np.isfinite(y_std) & (y_std > 1e-6), y_std, 1.0)

    y_z = (raw - y_mean[None, :]) / y_std[None, :]
    y_z = y_z.astype(np.float32)
    y_raw = ds.values.astype(np.float32)

    observed = np.isfinite(ds.values).astype(np.float32)
    filled = _causal_fill(y_z, train_hi)
    cal_feats = ds.calendar.astype(np.float32)                     # [T, 8]
    n_nodes = y_z.shape[1]

    # ---- seasonal profile (node x hour-of-day), training block only -----------
    hours = ds.timestamps.hour.to_numpy()
    prof = np.full((24, n_nodes), np.nan, dtype=np.float64)
    train_hours = hours[train_lo:train_hi]
    for hr in range(24):
        sel = train_hours == hr
        if sel.any():
            prof[hr] = np.nanmean(raw[train_lo:train_hi][sel], axis=0)
    prof = np.where(np.isfinite(prof), prof, y_mean[None, :])
    profile_raw = prof[hours].astype(np.float32)                   # [T, N]

    # ---- class prior (node x hour-of-day), training block only ----------------
    n_classes = len(ds.class_names)
    counts = np.full((24, n_nodes, n_classes), 0.5, dtype=np.float64)
    labels = ds.labels
    for hr in range(24):
        sel = train_hours == hr
        if not sel.any():
            continue
        block = labels[train_lo:train_hi][sel]
        valid = block >= 0
        for c in range(n_classes):
            counts[hr, :, c] += ((block == c) & valid).sum(axis=0)
    prob = counts / counts.sum(axis=-1, keepdims=True)
    prior_log = np.log(prob)[hours].astype(np.float32)             # [T, N, K]
    profile_z = ((profile_raw - y_mean[None, :]) / y_std[None, :]).astype(np.float32)

    # Time-of-day / weekday are legitimate *inputs*: they are deterministic and
    # available at prediction time. They are broadcast to every node.
    cal_b = np.repeat(cal_feats[:, None, :], n_nodes, axis=1)      # [T, N, 8]
    # channel 0 = causally imputed standardised value (known at forecast time),
    # channel 1 = observation mask, channel 2 = seasonal profile,
    # channels 3.. = deterministic calendar.
    x_in = np.concatenate(
        [np.stack([filled, observed, profile_z], axis=-1), cal_b], axis=-1
    ).astype(np.float32)

    # ---- exogenous context: weather statistics from train rows only
    weather = ds.weather.astype(np.float32)
    w_mu = np.nanmean(weather[train_lo:train_hi], axis=0)
    w_sd = np.nanstd(weather[train_lo:train_hi], axis=0)
    w_mu = np.where(np.isfinite(w_mu), w_mu, 0.0)
    w_sd = np.where(np.isfinite(w_sd) & (w_sd > 1e-6), w_sd, 1.0)
    weather_z = (weather - w_mu[None, :]) / w_sd[None, :]
    weather_z = np.where(np.isfinite(weather_z), weather_z, 0.0).astype(np.float32)

    ctx = np.concatenate([weather_z, ds.calendar], axis=1).astype(np.float32)
    ctx_names = [f"weather:{n}" for n in ds.weather_names] + [f"calendar:{n}" for n in ds.calendar_names]

    index = _window_index(ds.splits, history, horizon)
    return PreparedData(
        ds=ds,
        x_in=x_in,
        y_z=y_z,
        y_raw=y_raw,
        labels=ds.labels,
        ctx=ctx,
        ctx_names=ctx_names,
        ctx_future=ds.calendar.astype(np.float32),
        ctx_future_names=list(ds.calendar_names),
        profile_z=profile_z,
        profile_raw=profile_raw,
        prior_log=prior_log,
        y_mean=y_mean.astype(np.float32),
        y_std=y_std.astype(np.float32),
        transform=transform,
        history=history,
        horizon=horizon,
        index=index,
    )


def _window_index(splits: Dict[str, Tuple[int, int]], history: int, horizon: int) -> Dict[str, np.ndarray]:
    """Forecast origins per split, with a guard band so blocks never overlap."""
    out: Dict[str, np.ndarray] = {}
    for name in ("train", "val", "test"):
        lo, hi = splits[name]
        start = lo
        stop = hi - history - horizon + 1
        if stop <= start:
            raise ValueError(f"split {name} too short for history={history}, horizon={horizon}")
        out[name] = np.arange(start, stop, dtype=np.int64)
    return out


class WindowDataset(Dataset):
    """Sliding windows over a :class:`PreparedData` split."""

    def __init__(self, prep: PreparedData, split: str, ctx_cols: Sequence[int] | None = None):
        self.prep = prep
        self.split = split
        self.origins = prep.index[split]
        self.ctx_cols = np.arange(prep.ctx.shape[1]) if ctx_cols is None else np.asarray(ctx_cols)

    def __len__(self) -> int:
        return int(len(self.origins))

    def __getitem__(self, i: int):
        p = self.prep
        t0 = int(self.origins[i])
        t1 = t0 + p.history
        t2 = t1 + p.horizon
        x = p.x_in[t0:t1]
        c = p.ctx[t0:t1][:, self.ctx_cols]
        cf = p.ctx_future[t1:t2]
        base = p.profile_z[t1:t2]
        plog = p.prior_log[t1:t2]
        y = p.y_z[t1:t2]
        yraw = p.y_raw[t1:t2]
        m = np.isfinite(p.y_raw[t1:t2]).astype(np.float32)
        cls = p.labels[t1:t2].astype(np.int64)
        cls = np.where(np.isfinite(p.y_raw[t1:t2]), cls, -1)
        return {
            "x": torch.from_numpy(x.copy()),
            "ctx": torch.from_numpy(c.copy()),
            "ctx_future": torch.from_numpy(cf.copy()),
            "base": torch.from_numpy(base.copy()),
            "prior_log": torch.from_numpy(plog.copy()),
            "y": torch.from_numpy(np.nan_to_num(y, nan=0.0)),
            "y_raw": torch.from_numpy(np.nan_to_num(yraw, nan=0.0)),
            "mask": torch.from_numpy(m),
            "cls": torch.from_numpy(cls),
            "origin": torch.tensor(t0, dtype=torch.long),
        }


def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
