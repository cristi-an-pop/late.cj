# Decisions Log (`late.cj`)

| Date | Author | Decision | Rationale | Discarded Alternatives |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-06 | Cristian Pop | Save raw snapshots on a separate `data-snapshots` branch | Keeps automated data commits out of `main` without needing a database | Committing to `main`; setting up S3/Postgres |
| 2026-12-07 | Cristian Pop | Use polyline projection (Rule B) as main labeller, geofence (Rule A) as backup | Geofence sometimes mixed up turnarounds (e.g. a 71-min fake trip on tram 102); polyline stays cleaner and matches Rule A within ~0.4s | Geofence only; dropping `*_1` trips globally (broke 24B/35 arrivals) |
| 2026-12-07 | Cristian Pop | Keep `trip_id = null` pings instead of dropping them | Most turned out to be parked buses, so keeping them lets us verify nothing real is lost | Filtering null `trip_id` at collection time |
| 2026-12-07 | Cristian Pop | Run 4-hour collector jobs via `cron-job.org` instead of hourly runs | Hourly runs left a ~6 min gap every hour (~30% of trips); 4-hour jobs cut that to ~6% | Hourly runs; GitHub's built-in cron |
| 2026-12-08 | Cristian Pop | Split snow from `is_raining` | Snow was getting flagged as rain too | Single precipitation flag |
| 2026-12-09 | Razvan Pop | Filter real training and eval to `>= 2026-12-08` | Dec 6–7 were burn-in days with ~30% gapped trips; keeping raw files untouched and starting at Dec 8 gives clean data | Training on all snapshots; deleting Dec 6–7 raw files |
| 2026-12-09 | Razvan Pop | Guard causal lags with `arrival_utc <= origin_utc` and origin-issued weather | A 35-min bus leaving before cutoff hasn't finished yet, and `fc_1h_*` leaks future weather forecasts for `h > 1` | Filtering only by `departure_utc`; using observed weather or `fc_1h_*` for all horizons |
| 2026-12-09 | Razvan Pop | Evaluate on both single trips (primary) and hourly medians (secondary) | Commuters experience single trips (30–60s within-hour spread), while hourly medians give a fair comparison with Chronos-2 | Hourly-only eval; trip-only without Chronos-2 parity |
| 2026-12-10 | Razvan Pop | Serve Quantile LightGBM (`trip raw`) as `@champion` and keep Chronos-2 in a separate `foundation` extra | LightGBM cuts Pinball P75 by ~57% vs GTFS (`63.8s` vs `149.7s`) without needing PyTorch in Streamlit's 1 GB RAM container; Chronos-2 stays available for 24h batch checks | Deploying Chronos-2 live in Streamlit; using GTFS residual target (`65.0s` vs `63.8s` raw) |
| 2026-12-10 | Razvan Pop | Gate `@champion` promotions on `2 * std` across rolling cutoffs | Prevents noisy single-split gains from replacing a stable model | Always promoting the lowest score; manual-only promotion |
