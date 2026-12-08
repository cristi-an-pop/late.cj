# Decisions Log (`late.cj`)

| Date | Author | Decision | Rationale | Discarded Alternatives |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-06 | Cristian Pop | Save raw snapshots on a separate `data-snapshots` branch | Keeps automated data commits out of `main` without needing a database | Committing to `main`; setting up S3/Postgres |
| 2026-12-07 | Cristian Pop | Use polyline projection (Rule B) as main labeller, geofence (Rule A) as backup | Geofence sometimes mixed up turnarounds (e.g. a 71-min fake trip on tram 102); polyline stays cleaner and matches Rule A within ~0.4s | Geofence only; dropping `*_1` trips globally (broke 24B/35 arrivals) |
| 2026-12-07 | Cristian Pop | Keep `trip_id = null` pings instead of dropping them | Most turned out to be parked buses, so keeping them lets us verify nothing real is lost | Filtering null `trip_id` at collection time |
| 2026-12-07 | Cristian Pop | Run 4-hour collector jobs via `cron-job.org` instead of hourly runs | Hourly runs left a ~6 min gap every hour (~30% of trips); 4-hour jobs cut that to ~6% | Hourly runs; GitHub's built-in cron |
| 2026-12-08 | Cristian Pop | Split snow from `is_raining` | Snow was getting flagged as rain too | Single precipitation flag |
