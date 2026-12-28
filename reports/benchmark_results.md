# Benchmark Results — `late.cj` (real · Rule B)

- **Cutoffs (H=6h):** 20 (2026-12-22T02:00:00+00:00 -> 2026-12-28T08:00:00+00:00)
- **Clean Trips:** 8611 | **Observed Corridor-Hours:** 1465

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 87.4 | 74.4 | 304.1 | 385.5 | 638.4 | +0.209 | 2.185 | 17.1% | 81.8 | 23.4% |
| `historical_quantiles` | 80.1 | 70.1 | 207.1 | 289.9 | 495.7 | +0.140 | 1.488 | 6.9% | 142.7 | 4.3% |
| `seasonal_naive_24h` | 47.8 | 43.5 | 115.0 | 177.5 | 247.4 | +0.030 | 0.826 | 25.5% | 55.6 | 23.2% |
| `lgbm_trip_residual` | 45.2 | 41.2 | 106.8 | 155.3 | 226.6 | +0.038 | 0.767 | 16.2% | 61.6 | 7.7% |
| `lgbm_trip_raw` | 47.7 | 44.5 | 111.4 | 162.0 | 236.3 | +0.047 | 0.800 | 13.9% | 67.1 | 8.0% |
| `lgbm_hourly_residual` | 43.1 | 39.6 | 105.6 | 152.1 | 223.0 | +0.036 | 0.758 | 21.7% | 57.0 | 12.0% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 88.3 | 73.5 | 325.3 | 406.0 | +0.255 | 2.337 | 10.4% | 81.4 |
| `historical_quantiles` | 69.8 | 61.5 | 176.6 | 259.0 | +0.133 | 1.269 | 3.0% | 132.9 |
| `seasonal_naive_24h` | 38.6 | 35.2 | 90.5 | 161.9 | +0.028 | 0.650 | 21.0% | 48.9 |
| `lgbm_trip_residual` | 37.3 | 34.9 | 79.9 | 132.6 | +0.033 | 0.574 | 11.3% | 57.7 |
| `lgbm_trip_raw` | 39.2 | 37.3 | 83.7 | 137.9 | +0.042 | 0.601 | 8.3% | 61.1 |
| `lgbm_hourly_residual` | 33.7 | 31.9 | 80.8 | 131.6 | +0.034 | 0.580 | 16.6% | 53.0 |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 87.9 | 307.6 | 89.3 | 330.3 |
| `historical_quantiles` | 79.0 | 204.3 | 68.0 | 171.7 |
| `lgbm_trip_residual` | 49.7 | 127.6 | 41.8 | 99.6 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **14.18 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 87.4 | 87.5 | 88.3 | 88.1 |
| `lgbm_trip_residual` | 45.2 | 45.7 | 37.3 | 37.5 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_hourly_residual`
- **Noise Margin (`2 * std` across cutoffs):** `44.50 s`
- **Gate Result:** `promoted=False` (rejected: eval_window_trip_pinball_p75 43.098 vs 72.390 (v1), gain 29.292 <= min_gain 44.498)
