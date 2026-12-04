"""
Generates a searchable PDF automotive diagnostic reference manual in knowledge_base/
so the RAG pipeline indexes PDF, TXT, and MD maintenance documents out of the box.
"""

import os
from fpdf import FPDF

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_PDF = os.path.join(
    PROJECT_ROOT, "knowledge_base", "automotive_diagnostic_procedures_manual.pdf"
)

SECTIONS = [
    (
        "1. Connected Fleet Diagnostic Triage Protocol",
        [
            "When a connected vehicle enters CRITICAL status (failure_probability >= 60%), dispatchers must prioritize immediate safety triage:",
            "- Engine_Overheat or Low_Oil_Pressure: Instruct the driver to pull over safely and shut down the engine immediately if oil pressure <= 15 PSI or engine temperature exceeds the profile critical limit (112C for Profile A, 115C for Profiles B/C/D and VH-1002).",
            "- Brake_Pad_Worn or Brake_Overheat: Restrict high-speed highway dispatch. If brake_temp_c >= 240C-260C, allow rotor cooling before inspection and inspect caliper slide pins and DOT-4 brake fluid.",
            "- Battery_Degraded or Alternator_Failure: Verify electrical architecture (12V vs 24V) before jump-starting or replacing parts. Undervoltage during engine operation indicates alternator charging failure.",
        ],
    ),
    (
        "2. Subsystem Repair & Parts Reference Matrix",
        [
            "Standardized workshop repair actions and replacement parts from the TelematicsIQ Diagnostic Catalog:",
            "- Engine_Overheat (Powertrain / Cooling, CRITICAL, ~3.5h): Inspect radiator coolant flow, water pump impeller, thermostat valve opening, and cylinder head gasket. Parts: Engine Coolant 50/50, Thermostat Assembly, Water Pump Gasket.",
            "- Low_Oil_Pressure (Powertrain / Lubrication, CRITICAL, ~2.5h): Immediate shutdown. Check oil pan level, pickup screen sludge, oil pressure sensor harness, and main bearings. Parts: Synthetic Engine Oil 5W-30, OEM Oil Filter, Oil Pressure Sensor.",
            "- Brake_Overheat (Chassis / Braking & Friction, CRITICAL, ~3.0h): Inspect caliper sliding pins, brake hose restriction, replace glazed pads and warped rotors, flush fluid. Parts: Vented Brake Rotors (Pair), Heavy-Duty Brake Caliper Assembly, High-Temp Ceramic Brake Pads, DOT-4 Synthetic Brake Fluid.",
            "- Brake_Pad_Worn (Chassis / Braking, HIGH, ~2.0h): Replace worn front/rear pads, machine/replace rotors, inspect hydraulic or pneumatic brake lines. Parts: Heavy-Duty Friction Pad Set, Brake Rotors / Drums, Brake Fluid / Air Valves.",
            "- ABS_Malfunction (Chassis / Safety Electronics, HIGH, ~1.5h): Clean reluctor tone rings, inspect wheel speed sensor harness, run ECU ABS scan. Parts: ABS Wheel Speed Sensor, Sensor Wiring Harness.",
            "- Battery_Degraded (Electrical / Energy Storage, MEDIUM, ~0.8h): Conductance load test, clean terminal corrosion, replace starter/auxiliary battery. Parts: OEM Heavy-Duty Battery, Terminal Anti-Corrosion Spray.",
            "- Alternator_Failure (Electrical / Charging System, HIGH, ~2.0h): Inspect serpentine belt tensioner, test diode bridge rectifier, replace alternator. Parts: High-Output Alternator, Serpentine Drive Belt.",
        ],
    ),
    (
        "3. Telemetry Sensor Sanity Bounds & Causal Imputation Rules",
        [
            "Physical sanity limits enforced by LiveCausalVehicleBuffer:",
            "- engine_temp_c: -40C to 180C | coolant_temp_c: -40C to 160C | oil_pressure_psi: 0 to 150 PSI",
            "- brake_pad_wear_mm: 0 to 25 mm | brake_temp_c: -40C to 900C | vehicle_speed_kph: 0 to 220 km/h",
            "- battery_voltage_v: 5.0V to 36.0V | battery_health_percent: 0% to 100%",
            "If a secondary sensor is missing or exceeds physical bounds, the causal cleaner imputes from the vehicle's past 3 valid readings within 600 seconds (status: DEGRADED) without future lookahead. If a mandatory core sensor is missing with no valid history, prediction_valid is False and status is UNAVAILABLE.",
        ],
    ),
]


def build_pdf(output_path: str = OUTPUT_PDF) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Automotive Predictive Maintenance & Diagnostic Manual", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, "Connected Vehicle Analytics Platform (TelematicsIQ) - Reference PDF", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    for title, paragraphs in SECTIONS:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for p in paragraphs:
            pdf.multi_cell(0, 5.5, p)
            pdf.ln(1.5)
        pdf.ln(2)

    pdf.output(output_path)
    return output_path


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated PDF manual at: {out}")

