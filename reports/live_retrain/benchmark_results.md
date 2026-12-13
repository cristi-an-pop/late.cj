# Benchmark Results — `late.cj` (real · Rule B)

- **Cutoffs (H=6h):** 13 (2026-12-09T02:00:00+00:00 -> 2026-12-13T02:00:00+00:00)
- **Clean Trips:** 2356 | **Observed Corridor-Hours:** 381

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 132.7 | 129.5 | 296.7 | 387.7 | 614.5 | +0.043 | 2.124 | 40.8% | 206.4 | 65.2% |
| `historical_quantiles` | 72.0 | 64.4 | 179.8 | 279.6 | 416.2 | +0.052 | 1.287 | 23.8% | 94.1 | 17.8% |
| `seasonal_naive_24h` | 71.2 | 63.9 | 182.0 | 276.4 | 420.9 | +0.049 | 1.302 | 27.3% | 88.0 | 25.8% |
| `lgbm_trip_residual` | 63.0 | 58.7 | 152.6 | 222.6 | 364.2 | +0.027 | 1.092 | 26.7% | 90.2 | 18.4% |
| `lgbm_trip_raw` | 61.6 | 55.0 | 144.2 | 211.3 | 327.5 | +0.017 | 1.032 | 24.6% | 88.5 | 21.0% |
| `lgbm_hourly_residual` | 65.8 | 60.9 | 145.7 | 209.9 | 338.4 | +0.009 | 1.043 | 32.1% | 91.2 | 26.6% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 120.5 | 114.3 | 303.5 | 389.8 | +0.093 | 2.173 | 35.4% | 194.8 |
| `historical_quantiles` | 59.2 | 52.4 | 150.5 | 249.4 | +0.058 | 1.077 | 17.2% | 82.5 |
| `seasonal_naive_24h` | 58.1 | 51.7 | 151.8 | 245.8 | +0.054 | 1.087 | 22.3% | 78.6 |
| `lgbm_trip_residual` | 48.2 | 45.7 | 117.4 | 179.3 | +0.024 | 0.841 | 21.3% | 77.4 |
| `lgbm_trip_raw` | 47.6 | 42.1 | 111.8 | 167.4 | +0.020 | 0.800 | 18.6% | 77.1 |
| `lgbm_hourly_residual` | 50.8 | 48.2 | 115.4 | 171.0 | +0.010 | 0.826 | 28.2% | 74.8 |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 131.6 | 298.6 | 118.7 | 305.4 |
| `historical_quantiles` | 71.2 | 177.5 | 57.7 | 146.1 |
| `lgbm_trip_residual` | 65.4 | 155.5 | 52.9 | 125.6 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **18.96 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 132.7 | 133.2 | 120.5 | 120.9 |
| `lgbm_trip_residual` | 63.0 | 64.0 | 48.2 | 49.7 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_trip_raw`
- **Noise Margin (`2 * std` across cutoffs):** `53.64 s`
- **Gate Result:** `promoted=True` (initial_champion: trip_pinball_p75=61.6046)
