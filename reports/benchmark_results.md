# Benchmark Results — `late.cj` (real · Rule B)

- **Cutoffs (H=6h):** 18 (2026-12-09T02:00:00+00:00 -> 2026-12-14T14:00:00+00:00)
- **Clean Trips:** 3091 | **Observed Corridor-Hours:** 504

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 130.1 | 126.3 | 297.3 | 392.4 | 610.5 | +0.052 | 2.112 | 39.3% | 212.3 | 63.9% |
| `historical_quantiles` | 64.6 | 57.3 | 161.3 | 253.1 | 366.1 | +0.042 | 1.145 | 23.0% | 90.7 | 20.1% |
| `seasonal_naive_24h` | 91.3 | 87.0 | 194.5 | 300.7 | 452.5 | -0.000 | 1.382 | 36.8% | 151.8 | 42.2% |
| `lgbm_trip_residual` | 61.8 | 57.2 | 144.1 | 220.2 | 332.7 | +0.010 | 1.023 | 28.3% | 101.4 | 26.2% |
| `lgbm_trip_raw` | 59.0 | 52.8 | 136.0 | 205.1 | 308.4 | +0.008 | 0.966 | 24.7% | 92.9 | 25.2% |
| `lgbm_hourly_residual` | 65.7 | 61.3 | 140.6 | 215.5 | 318.2 | -0.006 | 0.999 | 35.3% | 108.7 | 35.5% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 118.9 | 112.2 | 304.2 | 397.3 | +0.100 | 2.161 | 34.1% | 203.0 |
| `historical_quantiles` | 51.7 | 45.4 | 129.3 | 221.7 | +0.046 | 0.918 | 15.1% | 79.8 |
| `seasonal_naive_24h` | 73.5 | 69.6 | 159.4 | 266.8 | +0.010 | 1.132 | 29.8% | 140.5 |
| `lgbm_trip_residual` | 47.1 | 44.2 | 108.6 | 180.7 | +0.010 | 0.771 | 21.2% | 88.4 |
| `lgbm_trip_raw` | 45.1 | 40.5 | 101.3 | 164.9 | +0.011 | 0.720 | 17.6% | 82.4 |
| `lgbm_hourly_residual` | 49.7 | 47.4 | 108.0 | 179.9 | -0.003 | 0.767 | 30.0% | 92.4 |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 129.2 | 299.0 | 117.4 | 306.4 |
| `historical_quantiles` | 64.0 | 159.5 | 50.6 | 126.3 |
| `lgbm_trip_residual` | 67.6 | 148.9 | 53.7 | 117.7 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **18.22 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 130.1 | 130.7 | 118.9 | 119.6 |
| `lgbm_trip_residual` | 61.8 | 61.9 | 47.1 | 47.2 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_trip_raw`
- **Noise Margin (`2 * std` across cutoffs):** `30.57 s`
- **Gate Result:** `promoted=False` (rejected: eval_window_trip_pinball_p75 58.986 vs 41.067 (v1), gain -17.920 <= min_gain 30.570)
