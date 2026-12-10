# Benchmark Results — `late.cj` Phase 2 (synthetic · Rule B)

- **Cutoffs (H=6h):** 6 (2026-12-05T02:00:00+00:00 -> 2026-12-06T14:00:00+00:00)
- **Clean Trips:** 9304 | **Observed Corridor-Hours:** 1517

## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 71.0 | 73.2 | 120.5 | 154.8 | 247.1 | -0.028 | 0.755 | 58.6% | nan | nan% |
| `historical_quantiles` | 51.3 | 45.3 | 131.6 | 168.7 | 277.2 | +0.030 | 0.824 | 16.6% | nan | nan% |
| `seasonal_naive_24h` | 71.6 | 61.8 | 209.2 | 289.9 | 482.9 | +0.082 | 1.310 | 21.4% | nan | nan% |
| `lgbm_trip_residual` | 41.2 | 36.0 | 104.0 | 132.8 | 209.7 | +0.003 | 0.651 | 25.5% | nan | nan% |
| `lgbm_trip_raw` | 40.9 | 36.3 | 104.4 | 133.3 | 212.1 | +0.002 | 0.654 | 22.9% | nan | nan% |
| `lgbm_hourly_residual` | 43.6 | 39.2 | 104.5 | 133.3 | 211.4 | +0.005 | 0.655 | 34.8% | nan | nan% |
| `chronos_univariate` | 46.0 | 40.5 | 117.6 | 152.8 | 250.8 | +0.014 | 0.737 | 25.0% | nan | nan% |
| `chronos_covariates` | 45.0 | 39.7 | 116.0 | 151.7 | 258.5 | +0.025 | 0.726 | 20.3% | nan | nan% |
| `chronos_cross_learning` | 45.2 | 40.0 | 116.9 | 152.2 | 253.1 | +0.026 | 0.732 | 19.4% | nan | nan% |
| `chronos_cross_learning_calibrated` | 54.7 | 51.1 | 116.9 | 152.2 | 253.1 | +0.026 | 0.732 | 7.9% | nan | nan% |

## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)

| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 48.6 | 50.7 | 76.3 | 105.0 | -0.028 | 0.478 | 63.1% | nan |
| `historical_quantiles` | 40.8 | 36.2 | 93.7 | 122.7 | +0.029 | 0.587 | 10.0% | nan |
| `seasonal_naive_24h` | 59.9 | 51.4 | 178.4 | 256.4 | +0.078 | 1.118 | 14.6% | nan |
| `lgbm_trip_residual` | 25.7 | 23.8 | 55.6 | 70.3 | +0.002 | 0.348 | 12.3% | nan |
| `lgbm_trip_raw` | 26.7 | 25.6 | 58.6 | 73.0 | +0.002 | 0.367 | 11.5% | nan |
| `lgbm_hourly_residual` | 24.2 | 21.9 | 56.3 | 71.6 | +0.005 | 0.353 | 23.1% | nan |
| `chronos_univariate` | 32.0 | 28.6 | 77.4 | 103.0 | +0.012 | 0.485 | 14.6% | nan |
| `chronos_covariates` | 31.9 | 28.8 | 75.6 | 101.6 | +0.023 | 0.473 | 13.1% | nan |
| `chronos_cross_learning` | 32.3 | 29.5 | 77.6 | 101.6 | +0.023 | 0.486 | 12.3% | nan |
| `chronos_cross_learning_calibrated` | 46.8 | 45.4 | 77.6 | 101.6 | +0.023 | 0.486 | 3.8% | nan |

## 3. Next-Day Horizon Check (H=24h)

| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 70.3 | 119.2 | 48.0 | 75.4 |
| `historical_quantiles` | 51.3 | 130.6 | 41.4 | 93.6 |
| `lgbm_trip_residual` | 41.0 | 103.5 | 25.4 | 56.0 |
| `chronos_cross_learning` | 46.5 | 120.0 | 34.9 | 82.3 |

## 4. Rule B vs. Rule A Sensitivity Check

- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: **7.32 s**

| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |
| :--- | ---: | ---: | ---: | ---: |
| `gtfs_timetable` | 71.0 | 69.6 | 48.6 | 47.7 |
| `lgbm_trip_residual` | 41.2 | 40.6 | 25.7 | 26.4 |
| `chronos_cross_learning` | 45.2 | 45.0 | 32.3 | 32.8 |

## 5. MLflow Packaging & Champion Gate

- **Selected Deployable Model:** `lgbm_trip_raw`
- **Noise Margin (`2 * std` across cutoffs):** `7.77 s`
- **Gate Result:** `promoted=True` (initial_champion: trip_pinball_p75=40.9322)
