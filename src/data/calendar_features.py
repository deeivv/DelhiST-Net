"""Calendar / temporal context features.

Cyclical encodings follow the standard practice of representing periodic time
variables on a unit circle so that 23:00 and 00:00 are adjacent in feature space.
"""
from __future__ import annotations

from datetime import date
from typing import Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

# Indian gazetted / festival dates relevant to the two study windows.
# Sources are recorded in DATASET_SOURCES.md; every entry below is an official
# public holiday in the respective state during the observed window.
HOLIDAYS = {
    # Bhubaneswar window (Dec 2025 - Jan 2026): New Year's Day only.
    date(2026, 1, 1),
    date(2026, 1, 14),   # Makar Sankranti (Odisha)
    date(2026, 1, 26),   # Republic Day
    # Delhi window (Aug 2024)
    date(2024, 8, 15),   # Independence Day
    date(2024, 8, 19),   # Raksha Bandhan
    date(2024, 8, 26),   # Janmashtami
}

CALENDAR_NAMES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "month_sin",
    "month_cos",
]


def build_calendar(
    timestamps: pd.DatetimeIndex,
    holidays: Iterable[date] = HOLIDAYS,
) -> Tuple[np.ndarray, List[str]]:
    """Return ``[T, 8]`` calendar features and their names."""
    ts = pd.DatetimeIndex(timestamps)
    holiday_set: Set[date] = set(holidays)
    hour = ts.hour.to_numpy(dtype=np.float32)
    dow = ts.dayofweek.to_numpy(dtype=np.float32)
    month = ts.month.to_numpy(dtype=np.float32)
    is_weekend = (dow >= 5).astype(np.float32)
    is_holiday = np.array([1.0 if d in holiday_set else 0.0 for d in ts.date], dtype=np.float32)

    feats = np.stack(
        [
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            np.sin(2 * np.pi * dow / 7.0),
            np.cos(2 * np.pi * dow / 7.0),
            is_weekend,
            is_holiday,
            np.sin(2 * np.pi * (month - 1) / 12.0),
            np.cos(2 * np.pi * (month - 1) / 12.0),
        ],
        axis=1,
    ).astype(np.float32)
    return feats, list(CALENDAR_NAMES)


def calendar_frame(timestamps: Sequence) -> pd.DataFrame:
    feats, names = build_calendar(pd.DatetimeIndex(timestamps))
    return pd.DataFrame(feats, index=pd.DatetimeIndex(timestamps), columns=names)
