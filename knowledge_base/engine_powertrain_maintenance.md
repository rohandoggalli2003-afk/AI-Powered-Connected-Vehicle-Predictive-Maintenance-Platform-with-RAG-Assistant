# Engine & Powertrain Maintenance Manual

## 1. Engine Thermal Management & Overheating (`Engine_Overheat`)

### Operating Envelopes & Thresholds
- **Nominal Engine Temperature**: 85.0°C to 100.0°C under steady-state cruising (`coolant_temp_c` typically 82.0°C to 95.0°C).
- **Standard Warning Threshold**: Engine temperature `>= 105.0°C` (or Coolant temperature `>= 108.0°C`) triggers an Engine Temperature Warning (ML subsystem floor override `0.48`).
- **Standard Critical Threshold**:
  - **Profile A (Passenger Cars & SUVs)**: `>= 112.0°C` triggers Engine Overheating Critical Alert (`0.94`).
  - **Profiles B, C, D (Pickups, Medium & Heavy Commercial Trucks)**: `>= 115.0°C` triggers Engine Overheating Critical Alert (`0.94`).
  - **Mahindra XUV700 (`VH-1002`) Documented Manual Heuristic**: Warning at `113.0°C`, continuous buzzer/critical at `115.0°C`.

### Root Causes of Overheating
1. **Thermostat Stuck Closed**: Commercial diesel and gasoline thermostats begin opening at 82°C–88°C and reach full stroke around 98°C–100°C. Coolant exceeding 105°C indicates cooling loop capacity saturation.
2. **Coolant Loss or Air Pocket**: Leaks in radiator hoses, water pump weep hole, or degraded radiator cap pressure seal lower the boiling point and starve circulation.
3. **Water Pump Impeller Degradation**: Cavitation or sheared impeller fins prevent coolant circulation under high `engine_load_percent`.
4. **Radiator Airflow Obstruction / Fan Clutch Failure**: Clogged cooling fins or failed viscous/electric cooling fan causes rapid temperature rise during low-speed urban driving or heavy climb.
5. **Cylinder Head Gasket Breach**: Combustion gases entering the cooling jacket cause sudden thermal spikes and pressurized hoses.

### Diagnostic & Workshop Action Checklist
- Inspect radiator coolant level (only after cooling down), check expansion tank for oil/coolant emulsion.
- Pressure-test the cooling system and radiator cap to OEM spec.
- Verify thermostat opening temperature and inspect upper/lower radiator hose temperature differential.
- Inspect water pump belt tension, bearing play, and impeller flow.
- Check cooling fan engagement and radiator fin cleanliness.
- **Required Parts**: Engine Coolant 50/50, Thermostat Assembly, Water Pump Gasket.
- **Estimated Service Downtime**: ~3.5 hours.

---

## 2. Engine Lubrication & Low Oil Pressure (`Low_Oil_Pressure`)

### Operating Envelopes & Thresholds
- **Nominal Oil Pressure**: 30.0 to 65.0 PSI during warm operation depending on RPM and oil grade (e.g., 5W-30 passenger vs 15W-40 heavy diesel).
- **Warning Threshold**: `oil_pressure_psi <= 22.0 PSI` (subsystem risk floor `0.50`).
- **Critical Threshold**: `oil_pressure_psi <= 15.0 PSI` (subsystem risk floor `0.96`). Minimum hydrodynamic journal bearing oil film preservation requires ~20–25 PSI; under 15 PSI risks metal-to-metal boundary friction and crankshaft seizure.

### Root Causes & Workshop Action
1. **Low Engine Oil Level**: External leaks or excessive oil consumption.
2. **Clogged Oil Filter or Pickup Screen**: Sludge accumulation starving the oil pump.
3. **Oil Pump Wear or Pressure Relief Valve Stuck Open**: Prevents pressure build-up at idle and load.
4. **Faulty Oil Pressure Sender / Harness**: Electrical open/short producing false low readings (must verify with mechanical gauge).
5. **Immediate Driver Protocol**: **Immediate engine shutdown required** on Critical Low Oil Pressure (`<= 15 PSI`) to prevent catastrophic bearing damage.
- **Required Parts**: Synthetic Engine Oil 5W-30 (or 15W-40 for diesel heavy trucks), OEM Oil Filter, Oil Pressure Sensor.
- **Estimated Service Downtime**: ~2.5 hours.

---

## 3. Excessive Engine Vibration
- **Threshold**: `engine_vibration >= 3.2 mm/s` RMS (adapted from ISO 10816 Class II/III machinery reference; note that road roughness/potholes can cause transient spikes).
- **Inspection Items**: Check engine and transmission mounts, misfiring cylinders, injector balance rates, harmonic balancer/damper, and flywheel/clutch alignment.

