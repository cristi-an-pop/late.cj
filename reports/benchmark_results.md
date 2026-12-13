# Benchmark Results — `late.cj` (real · Rule B)

- **Cutoffs (H=6h):** 15 (2026-12-09T02:00:00+00:00 -> 2026-12-13T14:00:00+00:00)
- **Clean Trips:** 2602 | **Observed Corridor-Hours:** 430

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 126.5 | 122.1 | 296.5 | 386.6 | 613.0 | +0.061 | 2.111 | 38.2% | 206.4 | 65.2% |
| `historical_quantiles` | 66.9 | 59.8 | 168.2 | 264.8 | 386.7 | +0.050 | 1.197 | 23.1% | 94.1 | 17.8% |
| `seasonal_naive_24h` | 66.3 | 59.5 | 170.0 | 261.8 | 389.8 | +0.047 | 1.211 | 26.2% | 88.0 | 25.8% |
| `lgbm_trip_residual` | 59.0 | 55.0 | 142.6 | 211.1 | 339.7 | +0.026 | 1.016 | 25.5% | 90.2 | 18.4% |
| `lgbm_trip_raw` | 57.6 | 51.5 | 135.1 | 200.5 | 307.2 | +0.016 | 0.962 | 24.2% | 88.5 | 21.0% |
| `lgbm_hourly_residual` | 61.4 | 56.8 | 136.3 | 199.1 | 315.2 | +0.009 | 0.970 | 32.2% | 91.2 | 26.6% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 114.1 | 106.7 | 301.8 | 388.7 | +0.112 | 2.149 | 32.9% | 194.8 |
| `historical_quantiles` | 53.7 | 47.6 | 136.9 | 232.3 | +0.055 | 0.974 | 15.3% | 82.5 |
| `seasonal_naive_24h` | 52.9 | 47.1 | 138.1 | 229.0 | +0.051 | 0.983 | 19.7% | 78.6 |
| `lgbm_trip_residual` | 44.3 | 42.2 | 106.4 | 167.0 | +0.023 | 0.758 | 18.8% | 77.4 |
| `lgbm_trip_raw` | 43.3 | 38.7 | 100.1 | 155.6 | +0.019 | 0.713 | 16.8% | 77.1 |
| `lgbm_hourly_residual` | 45.7 | 43.5 | 103.8 | 159.0 | +0.010 | 0.739 | 27.1% | 74.8 |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 125.7 | 298.2 | 112.8 | 303.5 |
| `historical_quantiles` | 66.3 | 166.4 | 52.6 | 133.7 |
| `lgbm_trip_residual` | 61.5 | 145.7 | 48.8 | 114.1 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **17.56 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 126.5 | 127.1 | 114.1 | 114.8 |
| `lgbm_trip_residual` | 59.0 | 59.8 | 44.3 | 45.1 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_trip_raw`
- **Noise Margin (`2 * std` across cutoffs):** `50.71 s`
- **Gate Result:** `promoted=True` (initial_champion: trip_pinball_p75=57.5946)
