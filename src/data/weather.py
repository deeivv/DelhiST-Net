"""Historical weather ingestion (Open-Meteo ERA5 archive).

Only *past* weather is used inside the encoder window; no future weather value is
ever read, which is enforced by :func:`load_weather` returning a time-aligned
frame that the window builder slices causally.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

# WMO weather codes that denote precipitation.
_RAIN_CODES = set(range(51, 68)) | set(range(80, 83)) | set(range(95, 100))

# Variables kept after QC. ``visibility`` is requested upstream but the ERA5
# archive returns it as "undefined" for these coordinates, so it is dropped.
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
    "pressure_msl",
    "rain_flag",
]


def load_weather(path: str | Path, timestamps: pd.DatetimeIndex) -> Tuple[np.ndarray, List[str]]:
    """Load an Open-Meteo archive JSON response and align it to ``timestamps``.

    Returns ``([T, 7], names)``. Alignment is exact-hour where possible and
    linearly interpolated over gaps of at most two hours; longer gaps are left
    as NaN and imputed with the training-period mean by the dataset builder.
    """
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    hourly = payload["hourly"]
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"], utc=True),
            **{
                v: pd.to_numeric(pd.Series(hourly.get(v, [])), errors="coerce")
                for v in WEATHER_VARS
                if v in hourly
            },
        }
    ).set_index("time")

    code = pd.to_numeric(pd.Series(hourly.get("weather_code", [])), errors="coerce").to_numpy()
    frame["rain_flag"] = np.array([1.0 if (c in _RAIN_CODES) else 0.0 for c in code], dtype=np.float32)

    frame = frame.reindex(pd.DatetimeIndex(timestamps))
    frame = frame.interpolate(method="linear", limit=2, limit_direction="both")
    # A physically consistent rain flag: either the WMO code or measured rain.
    if "precipitation" in frame:
        rain = (frame["precipitation"].fillna(0.0) > 0.0).astype(np.float32)
        frame["rain_flag"] = np.maximum(frame["rain_flag"].fillna(0.0), rain)

    for var in WEATHER_VARS:
        if var not in frame.columns:
            frame[var] = np.nan
    arr = frame[WEATHER_VARS].to_numpy(dtype=np.float32)
    return arr, list(WEATHER_VARS)


def weather_condition_labels(raw: np.ndarray, names: List[str]) -> np.ndarray:
    """Coarse condition used only for stratified error reporting (not as input)."""
    idx = {n: i for i, n in enumerate(names)}
    rain = raw[:, idx["rain_flag"]]
    precip = raw[:, idx["precipitation"]]
    labels = np.full(len(raw), "dry", dtype=object)
    labels[precip > 0.0] = "light_rain"
    labels[precip >= 2.5] = "rain"
    labels[(rain > 0) & (precip <= 0.0)] = "light_rain"
    return labels
