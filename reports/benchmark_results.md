# Benchmark Results — `late.cj` (real · Rule B)

- **Cutoffs (H=6h):** 20 (2026-12-15T02:00:00+00:00 -> 2026-12-21T08:00:00+00:00)
- **Clean Trips:** 5899 | **Observed Corridor-Hours:** 971

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 135.3 | 133.3 | 291.5 | 389.7 | 596.0 | +0.028 | 1.955 | 42.0% | 204.2 | 62.2% |
| `historical_quantiles` | 61.2 | 56.1 | 139.7 | 214.7 | 327.2 | -0.017 | 0.937 | 33.2% | 86.9 | 22.9% |
| `seasonal_naive_24h` | 79.7 | 74.0 | 180.0 | 268.4 | 404.8 | +0.009 | 1.208 | 33.9% | 106.6 | 37.5% |
| `lgbm_trip_residual` | 59.9 | 53.7 | 135.3 | 202.0 | 304.1 | -0.013 | 0.907 | 31.6% | 87.2 | 26.0% |
| `lgbm_trip_raw` | 58.8 | 52.4 | 135.1 | 201.7 | 310.1 | -0.013 | 0.906 | 30.7% | 81.5 | 26.0% |
| `lgbm_hourly_residual` | 64.8 | 59.4 | 137.1 | 205.1 | 313.8 | -0.018 | 0.920 | 41.4% | 88.9 | 34.2% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 123.4 | 118.7 | 293.9 | 381.6 | +0.069 | 1.971 | 32.8% | 194.6 |
| `historical_quantiles` | 42.0 | 38.4 | 98.4 | 160.9 | -0.019 | 0.660 | 29.2% | 70.1 |
| `seasonal_naive_24h` | 62.7 | 57.6 | 144.6 | 224.2 | +0.017 | 0.970 | 29.6% | 89.0 |
| `lgbm_trip_residual` | 42.9 | 37.7 | 96.9 | 151.2 | -0.012 | 0.650 | 27.1% | 70.8 |
| `lgbm_trip_raw` | 41.4 | 37.2 | 94.6 | 147.9 | -0.011 | 0.635 | 24.4% | 65.7 |
| `lgbm_hourly_residual` | 45.3 | 41.2 | 97.4 | 153.5 | -0.016 | 0.653 | 40.3% | 69.0 |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 134.3 | 293.6 | 121.8 | 297.9 |
| `historical_quantiles` | 60.6 | 138.3 | 41.6 | 97.4 |
| `lgbm_trip_residual` | 59.2 | 134.9 | 41.8 | 95.5 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **16.27 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 135.3 | 136.1 | 123.4 | 124.4 |
| `lgbm_trip_residual` | 59.9 | 59.7 | 42.9 | 41.8 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_trip_raw`
- **Noise Margin (`2 * std` across cutoffs):** `15.70 s`
- **Gate Result:** `promoted=False` (rejected: eval_window_trip_pinball_p75 58.789 vs 62.698 (v1), gain 3.909 <= min_gain 15.697)
