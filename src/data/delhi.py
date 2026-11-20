"""Delhi road-network probe-count dataset (TomTom Area-Analysis export, CC BY 4.0).

Source: Kaggle ``rawsi18/new-delhi-traffic-probe-and-analytics-2024``.
Each daily GeoJSON contains 24,938 Delhi-NCR road segments with one integer
count per hourly time set (hours 0-23, local ``Asia/Kolkata``).

**What this dataset does and does not measure.** It records *probe counts* (the
number of navigation devices observed on a segment in an hour), i.e. a sampled
demand/volume signal. It contains no speed or travel-time observation, so no
speed target can be constructed from it without fabrication. The Delhi study
therefore evaluates **probe-volume forecasting** and **relative demand-regime
classification**, and the speed task is evaluated on the Bhubaneswar speed
benchmark. This is stated explicitly in the paper's limitations.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..graph.static_graph import knn_gaussian_graph, connectivity_from_segments
from ..utils.config import resolve
from ..data.calendar_features import build_calendar
from ..data.dataset import TrafficDataset, contiguous_splits
from ..data.weather import load_weather

CLASS_NAMES = ["low_demand", "medium_demand", "high_demand"]
_MIN_HOURS = 24


def _parse_delhi(raw_dir: Path, cache_dir: Path) -> Dict[str, np.ndarray]:
    cache = cache_dir / "delhi_probe_raw.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return {k: data[k] for k in data.files}

    files = sorted(glob.glob(str(raw_dir / "*.geojson")))
    if not files:
        raise FileNotFoundError(f"no Delhi GeoJSON files under {raw_dir}")
    files = [f for f in files if Path(f).stat().st_size > 1000]

    first = json.load(open(files[0], encoding="utf-8"))
    segs = [f for f in first["features"] if f.get("geometry")]
    ids = np.array([s["properties"]["segmentId"] for s in segs], dtype=np.int64)
    n = len(ids)
    n_days = len(files)
    volume = np.full((n_days, 24, n), np.nan, dtype=np.float32)
    frc = np.array([s["properties"].get("frc", np.nan) for s in segs], dtype=np.float32)
    speed_limit = np.array([s["properties"].get("speedLimit", np.nan) for s in segs], dtype=np.float32)
    distance = np.array([s["properties"].get("distance", np.nan) for s in segs], dtype=np.float32)
    names = [str(s["properties"].get("streetName", "")) for s in segs]
    starts = np.zeros((n, 2), dtype=np.float64)
    ends = np.zeros((n, 2), dtype=np.float64)
    centroids = np.zeros((n, 2), dtype=np.float64)
    dates = []
    for i, s in enumerate(segs):
        coords = np.asarray(s["geometry"]["coordinates"], dtype=np.float64)
        starts[i] = coords[0]
        ends[i] = coords[-1]
        centroids[i] = coords.mean(axis=0)

    for d, path in enumerate(files):
        payload = json.load(open(path, encoding="utf-8"))
        feats = [f for f in payload["features"] if f.get("geometry")]
        if len(feats) != n:
            raise RuntimeError(f"{path}: expected {n} segments, found {len(feats)}")
        file_ids = np.array([f["properties"]["segmentId"] for f in feats], dtype=np.int64)
        if not np.array_equal(file_ids, ids):
            order = {v: k for k, v in enumerate(file_ids)}
            perm = np.array([order[v] for v in ids])
        else:
            perm = None
        for j, f in enumerate(feats):
            row = perm[j] if perm is not None else j
            for entry in f["properties"]["segmentProbeCounts"]:
                hour = int(entry["timeSet"]) - 2
                if 0 <= hour < 24:
                    volume[d, hour, row] = entry["probeCount"]
        dates.append(Path(path).stem.split("__")[1].split("_to_")[0])

    out = {
        "ids": ids,
        "volume": volume,
        "frc": frc,
        "speed_limit": speed_limit,
        "distance": distance,
        "starts": starts,
        "ends": ends,
        "centroids": centroids,
        "dates": np.array(dates),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def eligible_segments(volume: np.ndarray, raw: Dict, splits: Dict[str, tuple],
                      spec: Dict) -> tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Quality filter + FRC-stratified node sampling, in one place.

    Returns ``(eligible, keep, stats)`` where ``stats`` records the counts that
    the manuscript reports, so they are computed from the same rule that builds
    the dataset rather than from a hand-copied number.
    """
    train_lo, train_hi = splits["train"]
    observed = np.isfinite(volume)
    obs_rate_train = observed[train_lo:train_hi].mean(axis=0)
    dist = raw["distance"]
    eligible = (obs_rate_train >= float(spec["min_observed_frac"])) & (
        dist >= float(spec["min_distance_m"])
    )
    if eligible.sum() < 2:
        raise RuntimeError("no Delhi segment survived the quality filter")

    # Stratified node sampling by functional road class (FRC): a pure top-volume
    # selection collapses the graph onto motorways, which is not representative
    # of the urban network. Within each class we rank by TRAIN-period mean volume.
    keep = np.zeros_like(eligible)
    train_volume = np.nanmean(volume[train_lo:train_hi], axis=0)
    frc_raw = raw["frc"]
    classes, counts = np.unique(frc_raw[eligible], return_counts=True)
    budget = int(min(spec["max_nodes"], eligible.sum()))
    quota = counts / counts.sum() * budget
    alloc = np.floor(quota).astype(int)
    remainder = budget - alloc.sum()
    for idx in np.argsort(-(quota - alloc))[:remainder]:
        alloc[idx] += 1
    for cls, n_cls in zip(classes, alloc):
        pool = np.where(eligible & (frc_raw == cls))[0]
        if n_cls <= 0 or pool.size == 0:
            continue
        chosen = pool[np.argsort(-np.nan_to_num(train_volume[pool]))[:n_cls]]
        keep[chosen] = True
    stats = {
        "total_segments": int(volume.shape[1]),
        "eligible": int(eligible.sum()),
        "selected": int(keep.sum()),
        "frc_classes": int(classes.size),
    }
    return eligible, keep, stats


def build_delhi(cfg: Dict, verbose: bool = True) -> TrafficDataset:
    spec = cfg["data"]["delhi"]
    raw = _parse_delhi(resolve(cfg, "raw_delhi_dir"), resolve(cfg, "processed"))

    volume = raw["volume"].reshape(-1, raw["volume"].shape[-1])  # [T, N] hourly
    dates = raw["dates"]
    start = pd.Timestamp(str(dates[0])).tz_localize("Asia/Kolkata").tz_convert("UTC").floor("h")
    timestamps = pd.date_range(start, periods=volume.shape[0], freq="h")

    n_t = volume.shape[0]
    splits = contiguous_splits(n_t, spec["split_frac"])
    train_lo, train_hi = splits["train"]

    _, keep, selection = eligible_segments(volume, raw, splits, spec)
    dist = raw["distance"]
    ids = raw["ids"][keep]
    frc = raw["frc"][keep]
    speed_limit = raw["speed_limit"][keep]
    distance = dist[keep]
    starts, ends = raw["starts"][keep], raw["ends"][keep]
    centroids = raw["centroids"][keep]
    lat, lon = centroids[:, 1], centroids[:, 0]

    # ---- demand-regime labels: per-node terciles of log volume learned ONLY on train
    labels = np.full(volume.shape, -1, dtype=np.int8)
    logv = np.log1p(volume)
    for j in range(volume.shape[1]):
        train_vals = logv[train_lo:train_hi, j]
        train_vals = train_vals[np.isfinite(train_vals)]
        if train_vals.size < _MIN_HOURS:
            continue
        q1, q2 = np.quantile(train_vals, [1 / 3, 2 / 3])
        col = logv[:, j]
        ok = np.isfinite(col)
        labels[ok & (col <= q1)] = 0
        labels[ok & (col > q1) & (col <= q2)] = 1
        labels[ok & (col > q2)] = 2

    # ---- graph
    adjacency = knn_gaussian_graph(lat, lon, k=int(cfg["graph"]["k_neighbors"]),
                                   sigma_quantile=float(cfg["graph"]["gaussian_sigma_quantile"]))
    seg_coords = np.stack([starts, ends], axis=1)  # [N, 2, 2] (lon, lat)
    connectivity, degree = connectivity_from_segments(seg_coords, tolerance_m=25.0)
    adjacency = np.maximum(adjacency, connectivity)
    adjacency = adjacency / np.maximum(adjacency.sum(axis=1, keepdims=True), 1e-8)

    # ---- static features
    frc_vals = [1, 2, 3, 4, 5, 6]
    onehot = np.stack([(frc == v).astype(np.float32) for v in frc_vals], axis=1)
    static = np.concatenate(
        [
            onehot,
            np.clip(np.nan_to_num(speed_limit, nan=40.0) / 80.0, 0, 2)[:, None],
            np.log1p(np.clip(distance, 0, None))[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    static_names = [f"frc_{v}" for v in frc_vals] + ["speed_limit_scaled", "log_length"]

    weather, weather_names = load_weather(resolve(cfg, "weather_delhi"), timestamps)
    calendar, calendar_names = build_calendar(timestamps)

    meta = pd.DataFrame(
        {
            "node_id": ids,
            "lat": lat,
            "lon": lon,
            "frc": frc,
            "speed_limit": speed_limit,
            "length_m": distance,
            "degree": degree,
        }
    )

    ds = TrafficDataset(
        name="delhi_volume",
        city="Delhi",
        values=volume,
        timestamps=timestamps,
        static=_zscore(static),
        static_names=static_names,
        adjacency=adjacency.astype(np.float32),
        connectivity=connectivity,
        labels=labels,
        class_names=list(CLASS_NAMES),
        weather=weather,
        weather_names=weather_names,
        calendar=calendar,
        calendar_names=calendar_names,
        meta=meta,
        target_unit="probes/h",
        task="volume",
        splits=splits,
    )
    if verbose:
        s = ds.summary()
        print(f"[delhi] nodes={s['n_nodes']} steps={s['n_steps']} "
              f"observed={s['observed_rate']:.3f} classes={s['class_counts']}")
    return ds


def _zscore(arr: np.ndarray) -> np.ndarray:
    mu = np.nanmean(arr, axis=0, keepdims=True)
    sd = np.nanstd(arr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((arr - mu) / sd).astype(np.float32)
