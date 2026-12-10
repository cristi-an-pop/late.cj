# Benchmark Results — `late.cj` Phase 2 (real · Rule B)

- **Cutoffs (H=6h):** 6 (2026-12-09T02:00:00+00:00 -> 2026-12-10T14:00:00+00:00)
- **Clean Trips:** 1438 | **Observed Corridor-Hours:** 213

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 149.7 | 150.2 | 294.9 | 392.1 | 604.5 | -0.006 | 1.973 | 48.5% | 229.1 | 71.5% |
| `historical_quantiles` | 65.6 | 57.9 | 160.1 | 261.4 | 356.8 | +0.026 | 1.071 | 25.7% | 94.2 | 19.5% |
| `seasonal_naive_24h` | 68.1 | 61.6 | 164.7 | 267.9 | 361.0 | +0.023 | 1.102 | 29.6% | 90.8 | 28.0% |
| `lgbm_trip_residual` | 65.0 | 61.1 | 159.1 | 231.8 | 376.1 | +0.031 | 1.065 | 25.6% | 89.6 | 19.9% |
| `lgbm_trip_raw` | 63.8 | 56.5 | 146.6 | 212.5 | 320.9 | +0.012 | 0.981 | 25.5% | 87.7 | 21.1% |
| `lgbm_hourly_residual` | 66.9 | 61.4 | 149.6 | 216.4 | 340.3 | +0.003 | 1.001 | 32.0% | 93.1 | 24.8% |
| `chronos_univariate` | 68.1 | 62.3 | 159.6 | 243.0 | 379.1 | -0.011 | 1.068 | 22.4% | 79.8 | 28.9% |
| `chronos_covariates` | 62.4 | 56.5 | 155.8 | 245.7 | 336.3 | +0.010 | 1.042 | 25.0% | 82.1 | 24.0% |
| `chronos_cross_learning` | 62.6 | 56.5 | 156.4 | 245.4 | 346.3 | +0.010 | 1.047 | 25.2% | 82.2 | 23.6% |
| `chronos_cross_learning_calibrated` | 65.6 | 61.6 | 156.4 | 245.4 | 346.3 | +0.010 | 1.047 | 14.1% | 85.9 | 15.4% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 141.6 | 139.7 | 302.1 | 391.9 | +0.027 | 2.021 | 44.4% | 212.1 |
| `historical_quantiles` | 48.5 | 41.3 | 122.1 | 219.1 | +0.025 | 0.817 | 20.7% | 84.8 |
| `seasonal_naive_24h` | 52.1 | 46.9 | 123.9 | 225.7 | +0.021 | 0.829 | 24.4% | 85.4 |
| `lgbm_trip_residual` | 47.8 | 45.1 | 121.7 | 183.4 | +0.025 | 0.814 | 19.3% | 80.2 |
| `lgbm_trip_raw` | 49.3 | 42.9 | 113.8 | 167.8 | +0.013 | 0.761 | 20.7% | 79.9 |
| `lgbm_hourly_residual` | 49.0 | 45.6 | 117.3 | 172.6 | +0.002 | 0.785 | 28.9% | 77.1 |
| `chronos_univariate` | 55.8 | 51.9 | 125.6 | 196.9 | -0.006 | 0.840 | 17.0% | 73.7 |
| `chronos_covariates` | 48.0 | 43.5 | 119.2 | 203.5 | +0.014 | 0.798 | 18.5% | 73.7 |
| `chronos_cross_learning` | 47.9 | 43.2 | 119.1 | 202.3 | +0.014 | 0.797 | 18.5% | 72.7 |
| `chronos_cross_learning_calibrated` | 54.5 | 51.4 | 119.1 | 202.3 | +0.014 | 0.797 | 8.9% | 78.3 |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 149.1 | 296.5 | 140.4 | 304.9 |
| `historical_quantiles` | 65.1 | 159.1 | 47.8 | 120.2 |
| `lgbm_trip_residual` | 64.2 | 152.2 | 48.3 | 116.8 |
| `chronos_cross_learning` | 62.8 | 141.7 | 51.0 | 107.1 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **20.15 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 149.7 | 150.5 | 141.6 | 142.3 |
| `lgbm_trip_residual` | 65.0 | 68.3 | 47.8 | 51.1 |
| `chronos_cross_learning` | 62.6 | 62.3 | 47.9 | 47.8 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_trip_raw`
- **Noise Margin (`2 * std` across cutoffs):** `13.73 s`
- **Gate Result:** `promoted=True` (initial_champion: trip_pinball_p75=63.8212)
