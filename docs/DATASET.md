# Datasets

This project uses **two real Indian urban traffic datasets**. Both are publicly
released under CC BY 4.0. Raw files are kept in `data/raw/` locally and are not part
of the redistributable bundle; `scripts/fetch_data.py` reproduces them.

---

## 1. Delhi probe-count dataset (network-scale study)

| Property | Value |
|---|---|
| Source | Kaggle `rawsi18/new-delhi-traffic-probe-and-analytics-2024` |
| Provider | TomTom Area-Analysis export, curated by R. Madhuwala (Garudex Labs) |
| Licence | CC BY 4.0 (attribution required) |
| Raw size | 20 daily GeoJSON files, ≈600 MB uncompressed |
| Spatial unit | road segment (TomTom `segmentId`, LineString geometry) |
| Coverage | 24,938 segments; 1,404 km of the Delhi-NCR network |
| Period | 2024-08-11 … 2024-08-30 (480 hourly steps, `Asia/Kolkata`) |
| Variables | hourly **probe count** per segment, `speedLimit`, `frc` (functional road class), length, geometry |
| Festival context | Independence Day (15 Aug), Raksha Bandhan (19 Aug), Janmashtami (26 Aug) |
| Weather | monsoon; 230 rain hours in the extracted window |

### What it is, and what it is not

The dataset records the number of navigation devices observed on each segment per
hour. It is a **sampled demand/volume signal**. It contains **no speed, travel-time or
congestion observation**. Therefore this dataset supports:

* probe-volume regression (target: probes/hour),
* relative demand-regime classification (per-segment terciles learned on the training
  block only),
* weather/festival context analysis, network-scale graph learning.

It cannot support a speed target, and no speed value is ever imputed from it.

### Preprocessing

| Step | Rule | Reason |
|---|---|---|
| Timestamp construction | local 00:00 day start → UTC, floored to the hour | raw file stores local dates, hourly buckets are UTC-aligned. IST is UTC+5:30, so the first row (local 2024-08-11 00:00) maps to 2024-08-10 18:00 UTC. Time-of-day features are therefore derived from UTC hours, consistently for both cities. |
| Segment quality filter | observed in ≥ 90 % of training hours **and** length ≥ 40 m | removes intermittent and micro-segments whose counts are noise-dominated |
| Node sampling | stratified by `frc` (1–6), 500 of 11,005 eligible segments, ranked by **training-period** mean count | a pure top-volume sample collapses the graph onto motorways |
| Demand classes | per-segment terciles of `log1p(count)` fitted on the training block | relative demand regimes; thresholds never see validation/test data |
| Missing data | none in the retained set (every retained cell has ≥ 6 probes) | verified, not assumed |
| Static features | FRC one-hot, speed limit, log length | available at prediction time, no target leakage |

Retained graph: 500 nodes, 571 physical-connectivity edges (endpoint matching within
25 m), 8-NN geometric graph, mean degree 5.7.

---

## 2. Bhubaneswar speed dataset (primary speed/congestion benchmark)

| Property | Value |
|---|---|
| Source | Kaggle `shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset` |
| Provider | TomTom Traffic Flow API snapshot, released by S. R. Ray |
| Licence | CC BY 4.0 |
| Spatial unit | road segment (OSM way + TomTom segment id) |
| Coverage | 700 segments |
| Period | 2025-12-31 19:00 UTC … 2026-01-17 04:00 UTC (394 hourly steps, 16.4 days) |
| Variables | `currentSpeed`, `freeFlowSpeed`, `currentTravelTime`, `freeFlowTravelTime`, `confidence`, `is_observed` |
| Observed cells | 246,399 / 275,800 = 89.3 % |
| Per-segment coverage | median 358 of 394 hours (91 %) |
| Weather | winter; 7 rain hours only |

### Congestion labels (provider tiers, verified)

`congestion_level` in the released CSV is exactly reproducible from
`speed_ratio = currentSpeed / freeFlowSpeed`:

| provider label | speed ratio | observations | share |
|---|---|---|---|
| free-flow | ≥ 0.90 | 180,661 | 73.3 % |
| mild | 0.70 – 0.90 | 61,403 | 24.9 % |
| moderate | 0.40 – 0.70 | 4,281 | 1.74 % |
| severe | < 0.40 | 54 | 0.02 % |

`severe` has 54 observations in 246,399 cells and yields unstable per-class statistics.
It is therefore merged into a single `heavy` class (`ratio < 0.70`, 4,335 cells,
1.76 %), giving **three classes: free-flow / mild / heavy**. The merge is documented,
class-weighted cross-entropy is used, and per-class recall is reported so the merge
cannot hide poor minority-class performance.

### Missing data policy

The released snapshot is a full `segment × hour` grid with an explicit `is_observed`
flag and no interpolation. We preserve that: the stored target keeps `NaN` for
unobserved cells, the loss is masked, and the encoder input uses **causal
forward-fill only** (never backward or linear interpolation across the gap) plus a
binary observation channel so the model can tell "missing" from "zero".

---

## 3. Weather

Source: Open-Meteo **ERA5 archive** (`archive-api.open-meteo.com`), CC BY 4.0, no key.
Requested hourly: temperature, relative humidity, dew point, precipitation, rain,
cloud cover, wind speed, gusts, visibility, WMO weather code, pressure.

* `visibility` is returned as `undefined` by ERA5 for these coordinates and is
  dropped (documented rather than silently zero-filled).
* Values are aligned to the traffic timestamps by exact UTC hour, with linear
  interpolation limited to gaps of ≤ 2 hours; longer gaps fall back to the training
  mean. Standardisation uses **training rows only**.
* `rain_flag` is derived from the WMO code and `precipitation > 0`.
* Only **past** weather enters the encoder. No future weather is read; a unit test and
  a code-level causal slice enforce this.

## 4. Calendar and holidays

Cyclical hour, day-of-week and month encodings, weekend flag, holiday flag.

Holidays used (all official public holidays in the observed windows):
2026-01-01, 2026-01-14 (Makar Sankranti, Odisha), 2026-01-26; 2024-08-15,
2024-08-19, 2024-08-26. Calendar features for the forecast horizon are deterministic
and therefore legitimately available at prediction time; they are fed only through
the decoder, never as a substitute for observed traffic.

## 5. Splits

| Dataset | Train | Val | Test |
|---|---|---|---|
| Bhubaneswar (394 h) | 0–255 (10.7 d) | 256–324 (2.9 d) | 325–393 (2.9 d) |
| Delhi (480 h) | 0–287 (12 d) | 288–383 (4 d) | 384–479 (4 d) |

Splits are contiguous blocks. A window belongs to a split when its **forecast origin**
falls in that block, and window construction guarantees the whole window fits inside
the block, so no window straddles a boundary and no test hour is ever seen during
training or model selection.

## 6. Leakage audit

| Risk | Control | Verified by |
|---|---|---|
| Future traffic in input | fixed causal window, origin-based splits | `tests/test_data.py::test_window_index_respects_split_boundaries` |
| Future traffic in imputation | forward-fill only | `test_causal_fill_has_no_lookahead` |
| Test statistics in normalisation | per-node mean/std from train block | `test_target_statistics_use_training_block_only` |
| Test statistics in class thresholds | Delhi terciles from train block | `test_labels_not_from_future` |
| Dynamic graph leakage | graph built only from the *input* window state + context | model code path; graph takes `z` from the encoder window |
| Future weather | never requested into the model | `window.py` returns only `ctx[:T]`, future calendar only |

## 7. Known limitations

1. **No Delhi speed ground truth is publicly available.** Documented in
   `DATASET_SOURCES.md`; the speed task is validated on Bhubaneswar.
2. Bhubaneswar covers 16.4 days, so weekly periodicity cannot be isolated (only one
   full week plus 9 days); the model uses 12 h history and 6 h horizon.
3. Delhi probe counts are device samples, not vehicle counts; they are treated as a
   relative demand signal and are never converted into volume/speed claims.
4. Bhubaneswar's window has 7 rain hours, so weather effects cannot be estimated
   there; the Delhi monsoon window is used for the weather analysis instead.
5. Both datasets are TomTom-derived; the network topology is the provider's segment
   graph, not an independently surveyed lane-level network.
