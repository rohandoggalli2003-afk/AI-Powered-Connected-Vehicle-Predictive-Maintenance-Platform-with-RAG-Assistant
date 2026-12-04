# Connected Vehicle Fleet Profiles, ML Risk Scoring & Data Quality Handbook

## 1. Fleet Risk Classification & ML Scoring
The predictive maintenance engine combines calibrated Machine Learning subsystem models (**Engine**: Logistic Regression; **Brake**: Random Forest; **Battery**: Random Forest) with physical safety threshold overrides:
- **HEALTHY**: `failure_probability` from `0%` to `29%` (`< 0.30`). All subsystems operating within nominal tolerances.
- **WARNING**: `failure_probability` from `30%` to `59%` (`0.30 – 0.59`). Early wear or threshold warning; schedule preventive workshop inspection.
- **CRITICAL**: `failure_probability` from `60%` to `100%` (`>= 0.60`). Failure imminent or critical physical safety threshold breached; prioritize immediate dispatch hold/maintenance.
- **UNAVAILABLE**: Mandatory core sensors (`engine_temp_c`, `oil_pressure_psi`, `brake_pad_wear_mm`, `battery_voltage_v`) missing without valid causal history, or ML artifacts unavailable. The system never silently defaults failed predictions to `HEALTHY`.

### Subsystem Probability & Joint Failure Estimate
- `overall_risk_score` / `failure_probability` equals the **peak severity** (`max`) across Engine, Brake, and Battery subsystem probabilities (including safety-net overrides).
- `estimated_joint_failure_probability` uses `1 - (1 - P_engine)(1 - P_brake)(1 - P_battery)` and is explicitly labeled `UNCALIBRATED_HEURISTIC_ESTIMATE` because subsystems can share physical dependencies.

---

## 2. Vehicle Configuration Profiles (50-Vehicle Fleet: `VH-1001` to `VH-1050`)
| Profile | Category | Fleet Count | Electrical | Brake Configuration | Engine Warn / Crit | Brake Warn / Crit | Battery Warn / Crit |
|---|---|---:|---|---|---|---|---|
| **Profile A** | Passenger cars & SUVs | 27 | 12V | Hydraulic Disc | 105.0°C / 112.0°C (VH-1002 XUV700: 113.0°C / 115.0°C) | 3.2 mm / 2.2 mm | 11.8 V / 11.0 V |
| **Profile B** | Pickups & utility vehicles | 8 | 12V | Hydraulic Disc/Drum | 105.0°C / 115.0°C | 4.0 mm / 2.0 mm | 11.8 V / 11.0 V |
| **Profile C** | Medium commercial trucks | 7 | 12V | Pneumatic/Hydraulic Disc | 105.0°C / 115.0°C | 3.2 mm / 1.6 mm | 11.8 V / 11.0 V |
| **Profile D** | Heavy commercial trucks | 8 | 24V | Pneumatic S-Cam/Disc | 105.0°C / 115.0°C | 6.4 mm / 3.2 mm | 23.6 V / 22.0 V |

### Governance Notice
All thresholds in `config/vehicle_thresholds.json` and `config/safety_thresholds.json` are `conservative_prototype_heuristic` values pending formal OEM automotive engineer sign-off, except `VH-1002` (Mahindra XUV700) coolant warning behavior (`113°C` / `115°C`) which is marked `documented_manual_heuristic`.

---

## 3. Causal Data Quality & Sensor Auditing
Each incoming telemetry ping passes through the `LiveCausalVehicleBuffer` before inference:
- **HIGH**: 100% CAN-bus direct telemetry with zero imputations and all readings inside physical bounds.
- **DEGRADED**: One or more missing or out-of-bounds readings were causally imputed using the vehicle's past rolling median (up to 3 prior valid readings within 600 seconds) — zero lookahead leakage.
- **POOR**: Out-of-bounds sensor errors flagged (e.g., negative wear, impossible temperature spikes).
- **STALE**: Prior reading expired beyond the 600-second causal window.
- **UNAVAILABLE**: Mandatory core sensor missing with no valid recent vehicle history.

