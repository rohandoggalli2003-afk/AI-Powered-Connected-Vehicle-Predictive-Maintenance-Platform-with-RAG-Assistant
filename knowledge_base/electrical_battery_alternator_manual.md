# Electrical, Battery & Charging System Manual (12V & 24V)

## 1. Architecture-Specific Voltage Thresholds
Commercial and passenger fleets operate across two distinct DC electrical bus standards. Applying 12V limits to a 24V heavy truck (or vice versa) causes false critical alerts; therefore all rules check `electrical_system`:

### 12V Architecture (Profiles A, B, C — 42 Fleet Vehicles)
- **Nominal Running Voltage (Alternator Active)**: 13.6 V – 14.4 V (`alternator_output_v` ~13.8 V – 14.4 V)
- **Battery Resting Warning**: `<= 11.8 V` (approx. 20% State-of-Charge; accelerated plate sulfation risk per SAE J537)
- **Battery Critical Voltage**: `<= 11.0 V` (deep discharge or shorted cell; risk of no-start / ECU brownout)
- **Alternator Undervoltage Warning**: `<= 12.8 V` (insufficient charging bus output)
- **Alternator Charging Malfunction (Critical)**: `<= 12.2 V`

### 24V Architecture (Profile D Heavy Commercial Trucks — 8 Fleet Vehicles)
- **Nominal Running Voltage (Alternator Active)**: 27.2 V – 28.8 V
- **Battery Resting Warning**: `<= 23.6 V`
- **Battery Critical Voltage**: `<= 22.0 V`
- **Alternator Undervoltage Warning**: `<= 25.6 V`
- **Alternator Charging Malfunction (Critical)**: `<= 24.4 V`

### Unknown Electrical System Policy
- If `electrical_system` is not `"12V"` or `"24V"` (for example, `48V`, `400V`, or `None`), `configuration_status` is set to `UNKNOWN_CONFIGURATION`, a `CONFIGURATION WARNING` alert is emitted, and 12V/24V voltage thresholds are suspended.

---

## 2. Battery State-of-Health & Degradation (`Battery_Degraded`)
- **SOH Warning Threshold**: `battery_health_percent <= 50.0%`
- **SOH Critical Threshold**: `battery_health_percent <= 40.0%`
- **Engineering Considerations**:
  - Terminal voltage drops transiently during engine cranking (down to ~8.5V–9.5V for ~500 ms on 12V systems) without indicating failure. Evaluate steady-state running or resting (>30 min rest) readings.
  - Cold ambient temperatures (`ambient_temp_c < 0°C`) increase internal resistance and reduce cranking amps.
  - High `battery_temp_c` (> 50°C) accelerates electrolyte evaporation and grid corrosion.
- **Workshop Action**:
  - Perform conductance / carbon-pile load test.
  - Clean terminal sulfation/corrosion, verify tight ground straps, and replace auxiliary/starter battery if SOH <= 50% or cell imbalance is confirmed.
  - **Required Parts**: OEM Heavy-Duty Battery, Terminal Anti-Corrosion Spray.
  - **Estimated Service Downtime**: ~0.8 hours.

---

## 3. Alternator Charging Failure (`Alternator_Failure`)
- **Trigger Conditions**: `alternator_output_v <= 12.8V` (12V systems) or `<= 25.6V` (24V systems) while engine is running (`engine_rpm > 500`).
- **Root Causes**:
  1. **Serpentine Drive Belt Slip or Breakage**: Glazed belt or seized spring tensioner.
  2. **Diode Rectifier Bridge Failure**: Causes AC ripple and undervoltage, draining the battery during operation.
  3. **Worn Alternator Brushes or Voltage Regulator Fault**.
  4. **Corroded B+ Output Cable or Blown Mega-Fuse**.
- **Workshop Action**:
  - Inspect serpentine belt tensioner and belt ribs.
  - Measure voltage drop across alternator B+ terminal to battery positive and engine block ground.
  - Test alternator AC ripple and full-field output; replace alternator assembly if regulator/rectifier fails.
  - **Required Parts**: High-Output Alternator, Serpentine Drive Belt.
  - **Estimated Service Downtime**: ~2.0 hours.

