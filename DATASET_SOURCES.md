# Dataset sources, licences and provenance

This study uses **two real Indian urban traffic datasets**, both CC BY 4.0, plus one
public weather archive. Raw data are **not redistributed**; `scripts/fetch_data.py`
reproduces them from their original locations. All download endpoints are public and
require no credentials, scraping of authenticated pages, or circumvention of any
access control.

---

## 1. Bhubaneswar hourly traffic (primary speed + congestion study)

| Field | Value |
|---|---|
| Title | Bhubaneswar City Hourly Traffic Dataset |
| Author / publisher | Shibham Routaray (Kaggle) |
| Identifier | `shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset` |
| URL | https://www.kaggle.com/datasets/shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset |
| Licence | **CC BY 4.0** |
| Retrieved | 2026-11 (build date), via the public Kaggle dataset API |
| Files | `traffic_bhubaneswar.csv` (with provider congestion labels), `traffic_bhubaneswar.parquet` (with road attributes) |
| Content | TomTom Traffic Flow snapshot: per road segment × hour speed, free-flow speed, travel times, confidence, observation flag |
| Attribution | "Bhubaneswar City Hourly Traffic Dataset", Shibham Routaray, CC BY 4.0, via Kaggle |

Verified properties of the raw file (not assumed):

* 700 segments × 394 hourly steps, 2025-12-31 19:00 UTC → 2026-01-17 04:00 UTC.
* 246,399 of 275,800 cells observed (89.3 %); the rest carry `is_observed = false`.
* `congestion_level` is exactly reproducible from `currentSpeed / freeFlowSpeed`
  using the provider tiers (≥0.90 free-flow, 0.70–0.90 mild, 0.40–0.70 moderate,
  <0.40 severe); `severe` contains 54 cells and is merged into `heavy`.

**Limitation.** The snapshot shows 66.1 % of consecutive hourly *observations* identical
and 61.2 % of observed cells at the segment's own maximum observed speed, i.e. the provider reports a
smoothed/cached flow estimate rather than a raw detector count. This is a property of
the source, is reported in the paper, and is one reason a per-segment × hour-of-day
profile is a very strong baseline.

## 2. New Delhi traffic probe and analytics (second study)

| Field | Value |
|---|---|
| Title | New Delhi Traffic Probe and Analytics 2024 |
| Author / publisher | R. Madhuwala (Garudex Labs), Kaggle |
| Identifier | `rawsi18/new-delhi-traffic-probe-and-analytics-2024` |
| URL | https://www.kaggle.com/datasets/rawsi18/new-delhi-traffic-probe-and-analytics-2024 |
| Licence | **CC BY 4.0** |
| Retrieved | 2026-11, public Kaggle dataset API |
| Files | 20 daily GeoJSON files, ≈600 MB, `new_delhi__<date>_to_<date>_.geojson` |
| Content | TomTom Area-Analysis export: per road segment and hour, **probe count**, `speedLimit`, `frc`, length, geometry |
| Period | 2024-08-11 … 2024-08-30 (480 hourly steps, local time `Asia/Kolkata`) |
| Attribution | "New Delhi Traffic Probe and Analytics 2024", R. Madhuwala, CC BY 4.0, via Kaggle |

### What this dataset does and does not contain

It contains **no speed, travel-time or congestion observation**. The only traffic
variable is an hourly count of navigation probes observed on a segment. Every result
obtained from it in this project is therefore reported as:

* **probe-volume regression** (unit: probes/h), and
* **relative demand-regime classification** (per-segment terciles of `log1p(count)`,
  thresholds fitted on the training block only).

It is *never* presented as speed, and no speed value is inferred from it.

### Delhi speed ground truth: acquisition status

A Delhi **road-segment speed** benchmark could not be obtained from any public source
during this study. The audit performed:

| Candidate | Status |
|---|---|
| TRIPP / IIT Delhi traffic data portal | no public, bulk-downloadable segment-speed dataset found |
| Zenodo "Delhi emissions" datasets | modelled emissions on a grid, not observed segment speed |
| 2026 Delhi "1,523 intersections" study | proprietary / request-only, no public release |
| HERE and TomTom commercial APIs | licensed, quota-restricted, not redistributable → not used |
| OpenStreetMap | geometry and speed limits only, no observations |
| Kaggle / data.gov.in Delhi traffic sets | counts or incident logs, no segment speed |

Consequently the speed and congestion tasks are validated on the Bhubaneswar dataset,
and the Delhi dataset carries the network-scale and monsoon-weather analyses. This is
stated as an explicit limitation in the manuscript; it is **PENDING** work, not
simulated.

## 3. Weather (both cities)

| Field | Value |
|---|---|
| Source | Open-Meteo historical archive, ERA5 reanalysis |
| Endpoint | `https://archive-api.open-meteo.com/v1/archive` |
| Licence | **CC BY 4.0** |
| Coordinates | Bhubaneswar 20.2961 N, 85.8245 E · Delhi 28.6139 N, 77.2090 E |
| Variables | temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, rain, cloud_cover, wind_speed_10m, wind_gusts_10m, weather_code, pressure_msl |
| Dropped | `visibility` — the archive returns `undefined` for these coordinates; it is dropped, not zero-filled |
| Alignment | exact UTC hour; gaps ≤ 2 h linearly interpolated; longer gaps fall back to the training mean |

Only **past** weather enters the encoder. Future weather is never requested by the
model (the future context contains calendar features only), which is enforced in
`src/data/window.py` and covered by a test.

## 4. Calendar

Public holidays inside the observed windows are encoded as a binary feature:
2024-08-15 (Independence Day), 2024-08-19 (Raksha Bandhan), 2024-08-26 (Janmashtami),
2026-01-01 (New Year), 2026-01-14 (Makar Sankranti, Odisha), 2026-01-26 (Republic Day).
Calendar features are deterministic and therefore legitimately known at forecast time.

## 5. Redistribution and ethics

* No raw data, derived arrays or model weights trained on the data are shipped in
  `dist/` beyond aggregate metrics and figures.
* Both datasets are used within their CC BY 4.0 terms; attribution is reproduced
  above and in the manuscript.
* No personal data, no user identifiers, no device identifiers are present in the
  retained features. Segment identifiers are anonymised to integer node indices before
  modelling.
* No authenticated endpoint was accessed; no rate limit or terms of service was
  bypassed.
