"""Download the raw study data from their legitimate public sources.

Sources
-------
* Bhubaneswar hourly traffic snapshot (CC BY 4.0), Kaggle dataset
  ``shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset``.
* Delhi probe-count snapshot (CC BY 4.0), Kaggle dataset
  ``rawsi18/new-delhi-traffic-probe-and-analytics-2024``.
* ERA5 historical weather via the Open-Meteo archive API (CC BY 4.0).

No credentials are used or stored. If a source requires authentication on your
network, download it manually and place the files where this script expects them
(see ``DATASET_SOURCES.md``).
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

KAGGLE = {
    "bhubaneswar-city-hourly-traffic-dataset": "shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset",
    "new-delhi-traffic-probe-and-analytics-2024": "rawsi18/new-delhi-traffic-probe-and-analytics-2024",
}

WEATHER = {
    "weather_bhubaneswar.json": dict(latitude=20.2961, longitude=85.8245,
                                     start_date="2025-12-31", end_date="2026-01-17"),
    "weather_delhi.json": dict(latitude=28.6139, longitude=77.2090,
                               start_date="2024-08-09", end_date="2024-08-31"),
}
WEATHER_VARS = ("temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,rain,"
                "cloud_cover,wind_speed_10m,wind_gusts_10m,visibility,weather_code,pressure_msl")


def _download(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "DelhiST-Net/1.0 (research)"})
    with urlopen(req, timeout=120) as resp:
        return resp.read()


def fetch_kaggle() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, ref in KAGGLE.items():
        url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
        print(f"[fetch] {name}")
        payload = _download(url)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            if name.startswith("bhubaneswar"):
                members = [m for m in zf.namelist() if m.endswith((".csv", ".parquet"))]
                for m in members:
                    target = RAW / Path(m).name
                    if not target.exists():
                        target.write_bytes(zf.read(m))
                        print(f"        -> {target.name}")
            else:
                target_dir = RAW / "delhi_probe"
                target_dir.mkdir(exist_ok=True)
                for m in zf.namelist():
                    if m.endswith(".geojson"):
                        out = target_dir / Path(m).name
                        if not out.exists():
                            out.write_bytes(zf.read(m))
                print(f"        -> {target_dir} ({len(list(target_dir.glob('*.geojson')))} files)")


def fetch_weather() -> None:
    for filename, params in WEATHER.items():
        query = "&".join(f"{k}={v}" for k, v in params.items())
        url = f"https://archive-api.open-meteo.com/v1/archive?{query}&hourly={WEATHER_VARS}&timezone=UTC"
        out = RAW / filename
        if out.exists():
            print(f"[skip] {filename}")
            continue
        print(f"[fetch] {filename}")
        out.write_bytes(_download(url))


def verify() -> bool:
    ok = True
    checks = [
        RAW / "traffic_bhubaneswar.parquet",
        RAW / "weather_bhubaneswar.json",
        RAW / "weather_delhi.json",
        RAW / "delhi_probe",
    ]
    for c in checks:
        exists = c.exists() and (c.is_dir() and any(c.iterdir()) or c.is_file())
        print(("OK   " if exists else "MISS ") + str(c.relative_to(ROOT)))
        ok &= exists
    return ok


if __name__ == "__main__":
    if "--verify-only" in sys.argv:
        raise SystemExit(0 if verify() else 1)
    fetch_kaggle()
    fetch_weather()
    print(json.dumps({"verified": verify()}))
