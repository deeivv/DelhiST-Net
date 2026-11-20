"""Common in-memory dataset container shared by both study cities."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class TrafficDataset:
    """Graph-structured traffic time series plus aligned context.

    Attributes
    ----------
    values : ``[T, N]`` float32
        Target series (km/h for Bhubaneswar, probe count/h for Delhi). ``NaN``
        marks an unobserved cell; missingness is never silently imputed in the
        stored array.
    timestamps : hourly UTC index of length ``T``.
    static : ``[N, Fs]`` standardized node attributes.
    adjacency : ``[N, N]`` distance-based static prior.
    connectivity : ``[N, N]`` road-topology adjacency (0 if unavailable).
    labels : ``[T, N]`` int8 congestion/demand class, ``-1`` = unknown.
    weather : ``[T, Cw]`` raw weather context (standardized later, train-only).
    calendar : ``[T, Cc]`` deterministic calendar context.
    """

    name: str
    city: str
    values: np.ndarray
    timestamps: pd.DatetimeIndex
    static: np.ndarray
    static_names: List[str]
    adjacency: np.ndarray
    connectivity: np.ndarray
    labels: np.ndarray
    class_names: List[str]
    weather: np.ndarray
    weather_names: List[str]
    calendar: np.ndarray
    calendar_names: List[str]
    meta: pd.DataFrame
    target_unit: str
    task: str  # "speed" or "volume"
    splits: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    # ------------------------------------------------------------------ utils
    @property
    def n_nodes(self) -> int:
        return int(self.values.shape[1])

    @property
    def n_steps(self) -> int:
        return int(self.values.shape[0])

    def observed_rate(self) -> float:
        return float(np.isfinite(self.values).mean())

    def summary(self) -> Dict[str, object]:
        finite = self.values[np.isfinite(self.values)]
        return {
            "name": self.name,
            "city": self.city,
            "task": self.task,
            "target_unit": self.target_unit,
            "n_nodes": self.n_nodes,
            "n_steps": int(self.n_steps),
            "start": str(self.timestamps[0]),
            "end": str(self.timestamps[-1]),
            "observed_rate": self.observed_rate(),
            "target_mean": float(finite.mean()) if finite.size else float("nan"),
            "target_std": float(finite.std()) if finite.size else float("nan"),
            "target_min": float(finite.min()) if finite.size else float("nan"),
            "target_max": float(finite.max()) if finite.size else float("nan"),
            "splits": {k: [int(v[0]), int(v[1])] for k, v in self.splits.items()},
            "class_names": self.class_names,
            "class_counts": {
                c: int((self.labels == i).sum()) for i, c in enumerate(self.class_names)
            },
            "adjacency_density": float((self.adjacency > 0).mean()),
            "connectivity_edges": int((self.connectivity > 0).sum() // 2),
        }

    def node_class_distribution(self, split: str) -> np.ndarray:
        lo, hi = self.splits[split]
        block = self.labels[lo:hi]
        counts = np.array([(block == k).sum() for k in range(len(self.class_names))], dtype=float)
        return counts / max(counts.sum(), 1.0)


def hourly_index(start: str | pd.Timestamp, periods: int) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tz is None
                         else pd.Timestamp(start), periods=periods, freq="h")


def contiguous_splits(n_steps: int, fracs: Sequence[float]) -> Dict[str, Tuple[int, int]]:
    """Split the time axis into contiguous train/val/test blocks (no shuffling)."""
    f0, f1, f2 = fracs
    total = f0 + f1 + f2
    n_train = int(round(n_steps * f0 / total))
    n_val = int(round(n_steps * f1 / total))
    n_test = n_steps - n_train - n_val
    return {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, n_train + n_val + n_test),
    }
