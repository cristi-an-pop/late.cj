# `late.cj` — When Does the Bus Really Arrive?

Predicting real segment travel times on Cluj-Napoca public transport (CTP) better than the official GTFS timetable, using live vehicle GPS data from the Tranzy OpenData API, Open-Meteo weather forecasts, and local Cluj calendar features.

---

## Client Story & Evaluation Framing

- **Target Client:** A daily Cluj-Napoca commuter (e.g., a UBB student or office worker) deciding when to leave home to arrive on time.
- **Asymmetric Cost & Metrics:** Arriving late hurts roughly 3× more than arriving a few minutes early. Our primary decision metric is **Pinball Loss at $\tau = 0.75$** (with $\tau = 0.80$ evaluated alongside for stricter commuters), complemented by **MAE**, **RMSE**, **P90 Absolute Error**, **WPE (signed bias)**, and **MASE** stratified across weekday rush hours vs. off-peak hours.
