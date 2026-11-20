"""Tests for the data layer: alignment, missingness, leakage, windowing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.dataset import contiguous_splits
from src.data.window import WindowDataset, _window_index, prepare, _causal_fill
from src.utils.config import load_config
from src.experiments.run import get_dataset


def test_contiguous_splits_cover_full_range():
    splits = contiguous_splits(100, [0.6, 0.2, 0.2])
    assert splits["train"][0] == 0
    assert splits["test"][1] == 100
    assert splits["train"][1] == splits["val"][0]
    assert splits["val"][1] == splits["test"][0]


def test_window_index_respects_split_boundaries():
    splits = {"train": (0, 100), "val": (100, 130), "test": (130, 160)}
    idx = _window_index(splits, history=12, horizon=6)
    for name in ("train", "val", "test"):
        lo, hi = splits[name]
        assert idx[name].min() >= lo
        assert idx[name].max() + 12 + 6 <= hi, "window would leak across split boundary"


def test_causal_fill_has_no_lookahead():
    x = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, np.nan], [5.0, 4.0]])
    filled = _causal_fill(x.astype(np.float64), train_hi=2)
    assert filled[0, 0] == filled[1, 0]  # forward fill from the future value is impossible
    assert filled[1, 0] == 2.0
    assert np.isfinite(filled).all()


def test_prepared_windows_shapes_and_mask():
    cfg = load_config()
    ds = get_dataset("bbsr_speed", cfg)
    prep = prepare(ds, cfg)
    train = WindowDataset(prep, "train")
    b = train[0]
    assert b["x"].shape == (prep.history, prep.n_nodes, prep.x_in.shape[-1])
    assert b["y"].shape == (prep.horizon, prep.n_nodes)
    assert b["ctx_future"].shape[0] == prep.horizon
    assert torch.all((b["mask"] == 0) | (b["mask"] == 1))
    # standardized target must be finite wherever observed
    assert torch.isfinite(b["y"][b["mask"] > 0]).all()


def test_target_statistics_use_training_block_only():
    cfg = load_config()
    ds = get_dataset("bbsr_speed", cfg)
    prep = prepare(ds, cfg)
    lo, hi = ds.splits["train"]
    expected_mean = np.nanmean(ds.values[lo:hi], axis=0)
    assert np.allclose(prep.y_mean, expected_mean, atol=1e-4)


def test_labels_not_from_future():
    """Delhi demand terciles are learned on the train block; test labels still
    exist for every observed cell but the thresholds must not depend on test."""
    cfg = load_config()
    ds = get_dataset("delhi_volume", cfg)
    hi = ds.splits["train"][1]
    assert (ds.labels[:hi] >= 0).all()
    assert (ds.labels[ds.splits["test"][0]:] >= 0).all()
    # tercile construction must balance the classes inside the training block
    train = ds.labels[:hi].ravel()
    counts = np.bincount(train, minlength=3)
    assert counts.max() / counts.min() < 1.02

def test_dataset_cache_preserves_hourly_timestamps(tmp_path):
    """The cache must round-trip the time axis, including microsecond-unit indexes.

    pandas >= 3 keeps the index unit, so storing ``DatetimeIndex.asi8`` wrote
    microseconds for the Delhi build and the loader read them back as nanoseconds,
    collapsing every hour to 1970-01-20. The cache now stores seconds explicitly;
    this test is the regression guard for that failure.
    """
    from src.data.dataset import TrafficDataset
    from src.experiments.run import _load_npz_dataset, _save_npz_dataset

    ts = pd.date_range("2024-08-10 18:00", periods=30, freq="h", tz="UTC").as_unit("us")
    n = len(ts)
    ds = TrafficDataset(
        name="toy", city="Test", values=np.zeros((n, 2), dtype=np.float32),
        timestamps=ts, static=np.zeros((2, 1), dtype=np.float32),
        static_names=["s"], adjacency=np.eye(2, dtype=np.float32),
        connectivity=np.eye(2, dtype=np.float32),
        labels=np.full((n, 2), -1, dtype=np.int8), class_names=["a", "b", "c"],
        weather=np.zeros((n, 1), dtype=np.float32), weather_names=["w"],
        calendar=np.zeros((n, 1), dtype=np.float32), calendar_names=["c"],
        meta=pd.DataFrame({"lon": [77.0, 77.1], "lat": [28.5, 28.6]}),
        target_unit="km/h", task="speed",
        splits={"train": (0, 18), "val": (18, 24), "test": (24, 30)},
    )
    path = tmp_path / "toy.npz"
    _save_npz_dataset(ds, path)
    back = _load_npz_dataset(path)

    assert str(back.timestamps.tz) == "UTC"
    assert back.timestamps.equals(pd.DatetimeIndex(ts))
    assert len(set(back.timestamps.hour)) == 24
    assert back.timestamps[0].year == 2024
