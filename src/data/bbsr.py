"""Bhubaneswar speed dataset (TomTom Traffic Flow API snapshot, CC BY 4.0).

Source: Kaggle ``shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset``.
The snapshot is a full hourly grid (segment x hour) with an explicit
``is_observed`` flag; missing cells are NaN, never interpolated.

Congestion labels reproduce the provider tiers exactly, which were verified
against the released ``congestion_level`` column:

===========================  ==========================
provider label               speed ratio (v / v_free)
===========================  ==========================
free_flow                    >= 0.90
mild                         0.70 .. 0.90
moderate                     0.40 .. 0.70
severe                       <  0.40
===========================  ==========================

``severe`` contains only 54 of 246,399 observations (0.02 %) and is merged into
``heavy`` so that per-class statistics remain estimable; the merge is ablated in
the paper and documented in DATASET.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..graph.static_graph import knn_gaussian_graph, connectivity_from_segments
from ..utils.config import resolve
from ..data.calendar_features import build_calendar
from ..data.dataset import TrafficDataset, contiguous_splits
from ..data.weather import load_weather

PROVIDER_LABELS = ["free_flow", "mild", "moderate", "severe"]
LABEL_MAP = {"free_flow": 0, "mild": 1, "moderate": 2, "severe": 2}
CLASS_NAMES = ["free_flow", "mild", "heavy"]


def _load_raw(cfg: Dict) -> pd.DataFrame:
    parquet = resolve(cfg, "raw_bbsr_csv").with_suffix(".parquet")
    if parquet.exists():
        return pd.read_parquet(parquet)
    df = pd.read_csv(resolve(cfg, "raw_bbsr_csv"))
    df["hour"] = pd.to_datetime(df["hour"], utc=True)
    return df


def build_bbsr(cfg: Dict, verbose: bool = True) -> TrafficDataset:
    spec = cfg["data"]["bbsr"]
    df = _load_raw(cfg)
    df = df[df["is_observed"].astype(bool)].copy()
    df["hour"] = pd.to_datetime(df["hour"], utc=True)

    timestamps = pd.date_range(df["hour"].min(), df["hour"].max(), freq="h")
    segments = np.sort(df["segment_id"].unique())
    seg_pos = {s: i for i, s in enumerate(segments)}
    time_pos = {t: i for i, t in enumerate(timestamps)}

    n_t, n_n = len(timestamps), len(segments)
    values = np.full((n_t, n_n), np.nan, dtype=np.float32)
    ratios = np.full((n_t, n_n), np.nan, dtype=np.float32)

    ti = df["hour"].map(time_pos).to_numpy()
    si = df["segment_id"].map(seg_pos).to_numpy()
    values[ti, si] = df["currentSpeed"].to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios[ti, si] = (
            df["currentSpeed"].to_numpy(dtype=np.float32)
            / df["freeFlowSpeed"].replace(0, np.nan).to_numpy(dtype=np.float32)
        )

    # ---- node filtering (observed-rate based, no target statistics involved)
    observed_rate = np.isfinite(values).mean(axis=0)
    keep = observed_rate >= float(spec["min_observed_frac"])
    if keep.sum() < 2:
        raise RuntimeError("fewer than two segments survived the observation-rate filter")
    values, ratios = values[:, keep], ratios[:, keep]
    segments = segments[keep]

    # ---- congestion labels from the provider tiers (verified, see module docstring)
    labels = np.full(values.shape, -1, dtype=np.int8)
    ok = np.isfinite(ratios)
    labels[ok & (ratios >= 0.90)] = 0
    labels[ok & (ratios >= 0.70) & (ratios < 0.90)] = 1
    labels[ok & (ratios < 0.70)] = 2

    # ---- static node features
    first = df.drop_duplicates("segment_id").set_index("segment_id").loc[segments]
    road_type = first["road_type"].fillna("unknown").astype(str)
    top_types = road_type.value_counts().index[:7].tolist()
    onehot = np.stack([(road_type == t).to_numpy(dtype=np.float32) for t in top_types], axis=1)
    other = 1.0 - onehot.sum(axis=1, keepdims=True)
    length = first["length_m"].astype(float).to_numpy()
    freeflow = np.nanmedian(
        np.where(np.isfinite(ratios) & (ratios > 0), values / np.maximum(ratios, 1e-3), np.nan), axis=0
    )
    freeflow = np.where(np.isfinite(freeflow), freeflow, np.nanmedian(values, axis=0))
    lat = first["lat"].astype(float).to_numpy()
    lon = first["lon"].astype(float).to_numpy()

    static = np.concatenate(
        [
            onehot,
            other,
            np.log1p(np.clip(length, 0, None))[:, None],
            np.log1p(np.clip(freeflow, 0, None))[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    static_names = [f"road_type_{t}" for t in top_types] + ["road_type_other",
                                                            "log_length", "log_freeflow"]

    # ---- graphs
    adjacency = knn_gaussian_graph(lat, lon, k=int(cfg["graph"]["k_neighbors"]),
                                   sigma_quantile=float(cfg["graph"]["gaussian_sigma_quantile"]))
    # Connectivity proxy: consecutive segments that share an OSM way id.
    connectivity = _connectivity_from_way(first["osmid"], lat, lon)
    adjacency = np.maximum(adjacency, connectivity).astype(np.float32)
    deg = adjacency.sum(axis=1, keepdims=True)
    adjacency = adjacency / np.maximum(deg, 1e-8)

    # ---- context
    weather, weather_names = load_weather(resolve(cfg, "weather_bbsr"), timestamps)
    calendar, calendar_names = build_calendar(timestamps)

    meta = pd.DataFrame(
        {
            "node_id": segments,
            "lat": lat,
            "lon": lon,
            "road_type": road_type.to_numpy(),
            "length_m": length,
            "free_flow_kmh": freeflow,
            "degree": connectivity.sum(axis=1),
        }
    )

    ds = TrafficDataset(
        name="bbsr_speed",
        city="Bhubaneswar",
        values=values,
        timestamps=timestamps,
        static=_zscore(static),
        static_names=static_names,
        adjacency=adjacency,
        connectivity=connectivity,
        labels=labels,
        class_names=list(CLASS_NAMES),
        weather=weather,
        weather_names=weather_names,
        calendar=calendar,
        calendar_names=calendar_names,
        meta=meta,
        target_unit="km/h",
        task="speed",
        splits=contiguous_splits(n_t, spec["split_frac"]),
    )
    if verbose:
        s = ds.summary()
        print(f"[bbsr] nodes={s['n_nodes']} steps={s['n_steps']} "
              f"observed={s['observed_rate']:.3f} classes={s['class_counts']}")
    return ds


def _connectivity_from_way(osmid: pd.Series, lat: np.ndarray, lon: np.ndarray,
                           max_km: float = 2.0) -> np.ndarray:
    """Connect segments that belong to the same OSM way and are spatially near."""
    n = len(osmid)
    A = np.zeros((n, n), dtype=np.float32)
    frame = pd.DataFrame({"way": osmid.to_numpy(), "i": np.arange(n)})
    for _, grp in frame.groupby("way"):
        idx = grp["i"].to_numpy()
        if len(idx) < 2 or len(idx) > 200:
            continue
        la, lo = np.deg2rad(lat[idx]), np.deg2rad(lon[idx])
        dlat = la[:, None] - la[None, :]
        dlon = lo[:, None] - lo[None, :]
        a = np.sin(dlat / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlon / 2) ** 2
        d = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        close = d < max_km
        ii, jj = np.where(close)
        A[idx[ii], idx[jj]] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def _zscore(arr: np.ndarray) -> np.ndarray:
    mu = np.nanmean(arr, axis=0, keepdims=True)
    sd = np.nanstd(arr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((arr - mu) / sd).astype(np.float32)
