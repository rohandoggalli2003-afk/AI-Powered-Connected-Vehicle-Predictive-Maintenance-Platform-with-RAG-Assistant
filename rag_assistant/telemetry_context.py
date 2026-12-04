"""
Grounded Telemetry & Threshold Context Builder for the AI Vehicle Health Assistant.
Extracts real-time vehicle sensor readings, ML failure predictions, alerts,
and vehicle/fleet configurations without inventing any values.
"""

import ast
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from rag_assistant.config import PROJECT_ROOT
from reports.report_generator import DIAGNOSTIC_ACTIONS


_VEHICLE_ID_PATTERN = re.compile(r"\bVH-\d{3,6}\b", re.IGNORECASE)
_FLEET_KEYWORDS = (
    "fleet",
    "all vehicles",
    "how many",
    "which vehicles",
    "critical vehicles",
    "warning vehicles",
    "healthy vehicles",
    "summary",
    "overview",
    "highest risk",
    "top risk",
    "compare",
    "hub",
    "across",
    "overall",
)


def _fmt_num(val: Any, decimals: int = 2, unit: str = "") -> str:
    if val is None:
        return "N/A"
    try:
        if pd.isna(val):
            return "N/A"
        num = float(val)
        formatted = f"{num:.{decimals}f}"
        return f"{formatted} {unit}".strip() if unit else formatted
    except (TypeError, ValueError):
        return str(val)


def _fmt_pct(val: Any, already_percent: bool = False) -> str:
    if val is None:
        return "N/A"
    try:
        if pd.isna(val):
            return "N/A"
        num = float(val)
        pct = num if already_percent else num * 100.0
        return f"{pct:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def _parse_list_field(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x) for x in val if str(x).strip()]
    if isinstance(val, str):
        s = val.strip()
        if not s or s == "[]":
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if str(x).strip()]
            except (ValueError, SyntaxError):
                pass
        return [s]
    return [str(val)]


def load_threshold_catalog(config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Load vehicle_thresholds.json and safety_thresholds.json for factual threshold grounding."""
    cfg_dir = config_dir or os.path.join(PROJECT_ROOT, "config")
    catalog: Dict[str, Any] = {
        "vehicles": {},
        "profiles": {},
        "safety_subsystems": {},
    }

    vt_path = os.path.join(cfg_dir, "vehicle_thresholds.json")
    if os.path.exists(vt_path):
        try:
            with open(vt_path, "r", encoding="utf-8") as f:
                vt = json.load(f)
            catalog["profiles"] = vt.get("profiles", {})
            for item in vt.get("vehicles", []):
                vid = item.get("vehicle_id")
                if vid:
                    catalog["vehicles"][str(vid).upper()] = item
        except (OSError, json.JSONDecodeError):
            pass

    st_path = os.path.join(cfg_dir, "safety_thresholds.json")
    if os.path.exists(st_path):
        try:
            with open(st_path, "r", encoding="utf-8") as f:
                st = json.load(f)
            catalog["safety_subsystems"] = st.get("subsystems", {})
        except (OSError, json.JSONDecodeError):
            pass

    return catalog


def _get_vehicle_thresholds_summary(row: Dict[str, Any], catalog: Dict[str, Any]) -> str:
    vid = str(row.get("vehicle_id", "")).upper()
    profile_id = str(row.get("profile", "A")).upper()
    cfg_status = str(row.get("configuration_status", "VALID"))

    vt = catalog.get("vehicles", {}).get(vid) or catalog.get("profiles", {}).get(profile_id, {})
    safety = catalog.get("safety_subsystems", {})
    eng_safety = safety.get("engine", {})
    bat_safety = safety.get("battery", {})

    eng_warn = vt.get("engine_warning_temp_c", eng_safety.get("overheat_warning_temp_c", 105.0))
    eng_crit = vt.get("engine_critical_temp_c", eng_safety.get("overheat_critical_temp_c", 112.0))
    oil_warn = eng_safety.get("low_oil_warning_psi", 22.0)
    oil_crit = eng_safety.get("low_oil_critical_psi", 15.0)

    if cfg_status == "UNKNOWN_CONFIGURATION":
        elec = str(row.get("electrical_system", "UNKNOWN"))
        brk = str(row.get("brake_configuration", "UNKNOWN"))
        return (
            f"Thresholds: Engine Temp Warn/Crit={eng_warn}/{eng_crit} deg C | "
            f"Oil Warn/Crit={oil_warn}/{oil_crit} PSI | "
            f"Electrical ({elec}) & Brake ({brk}) thresholds SUSPENDED due to UNKNOWN_CONFIGURATION"
        )

    brk_warn = vt.get("brake_warning_thickness_mm", "N/A")
    brk_crit = vt.get("brake_critical_thickness_mm", "N/A")
    bat_warn = vt.get("battery_warning_voltage_v", bat_safety.get("voltage_warning_v", "N/A"))
    bat_crit = vt.get("battery_critical_voltage_v", bat_safety.get("voltage_critical_v", "N/A"))
    thresh_note = vt.get("threshold_status", "prototype_simulation_threshold")

    return (
        f"Thresholds ({thresh_note}): Engine Temp Warn/Crit={eng_warn}/{eng_crit} deg C | "
        f"Oil Pressure Warn/Crit={oil_warn}/{oil_crit} PSI | "
        f"Brake Pad Warn/Crit={brk_warn}/{brk_crit} mm | "
        f"Battery Voltage Warn/Crit={bat_warn}/{bat_crit} V"
    )


def format_vehicle_context(row: Dict[str, Any], catalog: Optional[Dict[str, Any]] = None) -> str:
    """Format complete factual context for a single vehicle record."""
    cat = catalog or load_threshold_catalog()
    vid = row.get("vehicle_id", "UNKNOWN")
    brand = row.get("brand", "Unknown")
    model = row.get("model", "Unknown")
    year = row.get("vehicle_year", "N/A")
    fuel = row.get("fuel_type", "N/A")
    hub = row.get("base_hub", "N/A")
    profile = row.get("profile", "A")
    elec = row.get("electrical_system", "N/A")
    brake_cfg = row.get("brake_configuration", "N/A")
    cfg_status = row.get("configuration_status", "VALID")

    status = row.get("status", "UNKNOWN")
    fail_prob = _fmt_pct(row.get("failure_probability"), already_percent=False)
    pred_fault = row.get("predicted_failure_type", "Unknown")
    eng_risk = _fmt_pct(row.get("engine_risk_score"), already_percent=True)
    brk_risk = _fmt_pct(row.get("brake_risk_score"), already_percent=True)
    bat_risk = _fmt_pct(row.get("battery_risk_score"), already_percent=True)

    alerts = _parse_list_field(row.get("safety_alerts"))
    cfg_flags = _parse_list_field(row.get("configuration_flags"))
    imputed = _parse_list_field(row.get("imputed_sensors"))
    sensor_errs = _parse_list_field(row.get("sensor_errors"))

    diag = DIAGNOSTIC_ACTIONS.get(str(pred_fault), DIAGNOSTIC_ACTIONS.get("Healthy", {}))

    lines = [
        f"### Vehicle {vid}: {year} {brand} {model} ({fuel})",
        f"- Operational Hub: {hub} | GPS: ({_fmt_num(row.get('latitude', row.get('gps_latitude')), 4)}, {_fmt_num(row.get('longitude', row.get('gps_longitude')), 4)})",
        f"- Architecture: Profile {profile} | Electrical={elec} | Brake={brake_cfg} | Config Status={cfg_status}",
        f"- Health Status: {status} | Overall Failure Probability={fail_prob} | Predicted Fault={pred_fault}",
        f"- Subsystem Risk Scores: Engine={eng_risk} | Brake={brk_risk} | Battery={bat_risk}",
        f"- ML Status: {row.get('ml_status', 'AVAILABLE')} | Prediction Valid={row.get('prediction_valid', True)}",
        f"- Timestamp: {row.get('timestamp', 'N/A')}",
        f"- {_get_vehicle_thresholds_summary(row, cat)}",
        "- Live Sensor Readings:",
        (
            f"  * Powertrain: engine_temp={_fmt_num(row.get('engine_temp_c'), 1, 'deg C')}, "
            f"coolant_temp={_fmt_num(row.get('coolant_temp_c'), 1, 'deg C')}, "
            f"oil_pressure={_fmt_num(row.get('oil_pressure_psi'), 1, 'PSI')}, "
            f"rpm={_fmt_num(row.get('engine_rpm'), 0)}, "
            f"engine_load={_fmt_num(row.get('engine_load_percent'), 1, '%')}, "
            f"vibration={_fmt_num(row.get('engine_vibration'), 2, 'mm/s')}, "
            f"exhaust_temp={_fmt_num(row.get('exhaust_gas_temp_c'), 1, 'deg C')}"
        ),
        (
            f"  * Braking: brake_pad_wear={_fmt_num(row.get('brake_pad_wear_mm'), 2, 'mm')}, "
            f"brake_temp={_fmt_num(row.get('brake_temp_c'), 1, 'deg C')}, "
            f"brake_fluid={_fmt_num(row.get('brake_fluid_level'), 1, '%')}, "
            f"abs_fault={row.get('abs_fault_indicator', 'N/A')}"
        ),
        (
            f"  * Electrical: battery_voltage={_fmt_num(row.get('battery_voltage_v'), 2, 'V')}, "
            f"alternator_output={_fmt_num(row.get('alternator_output_v'), 2, 'V')}, "
            f"battery_soh={_fmt_num(row.get('battery_health_percent'), 1, '%')}, "
            f"battery_charge={_fmt_num(row.get('battery_charge_percent'), 1, '%')}, "
            f"battery_temp={_fmt_num(row.get('battery_temp_c'), 1, 'deg C')}"
        ),
        (
            f"  * Kinematics & Usage: speed={_fmt_num(row.get('vehicle_speed_kph'), 1, 'km/h')}, "
            f"odometer={_fmt_num(row.get('odometer_km'), 0, 'km')}, "
            f"engine_hours={_fmt_num(row.get('engine_hours'), 1, 'h')}, "
            f"fuel_level={_fmt_num(row.get('fuel_level_percent'), 1, '%')}, "
            f"ambient_temp={_fmt_num(row.get('ambient_temp_c'), 1, 'deg C')}"
        ),
        f"- Active Safety Alerts: {', '.join(alerts) if alerts else 'None'}",
        f"- Data Quality: {row.get('data_quality_status', 'HIGH')} | Imputed Sensors: {', '.join(imputed) if imputed else 'None'} | Sensor Errors: {', '.join(sensor_errs) if sensor_errs else 'None'}",
    ]
    if cfg_flags:
        lines.append(f"- Configuration Flags: {', '.join(cfg_flags)}")
    if diag and str(pred_fault) != "Healthy":
        lines.append(
            f"- Catalog Action ({pred_fault}): {diag.get('action', '')} | Parts: {', '.join(diag.get('parts', []))} | Est Downtime: {diag.get('estimated_downtime_hours', 'N/A')}h"
        )
    return "\n".join(lines)


def format_fleet_summary(df_fleet: pd.DataFrame) -> str:
    """Format factual fleet-wide aggregates and priority risk queue."""
    if df_fleet is None or df_fleet.empty:
        return "FLEET STATUS: No telemetry data is currently loaded."

    total = len(df_fleet)
    status_counts = df_fleet["status"].astype(str).value_counts().to_dict() if "status" in df_fleet.columns else {}
    crit_cnt = status_counts.get("CRITICAL", 0)
    warn_cnt = status_counts.get("WARNING", 0)
    heal_cnt = status_counts.get("HEALTHY", 0)
    unavail_cnt = status_counts.get("UNAVAILABLE", 0)

    avg_risk = (
        pd.to_numeric(df_fleet["failure_probability"], errors="coerce").mean() * 100.0
        if "failure_probability" in df_fleet.columns
        else 0.0
    )

    lines = [
        "### Fleet-Wide Summary",
        f"- Total Monitored Vehicles: {total}",
        f"- Status Breakdown: CRITICAL={crit_cnt}, WARNING={warn_cnt}, HEALTHY={heal_cnt}, UNAVAILABLE={unavail_cnt}",
        f"- Mean Fleet Failure Risk: {avg_risk:.1f}%",
    ]

    if "predicted_failure_type" in df_fleet.columns:
        fault_counts = df_fleet["predicted_failure_type"].value_counts().to_dict()
        fault_str = ", ".join(f"{k}: {v}" for k, v in fault_counts.items())
        lines.append(f"- Predicted Fault Distribution: {fault_str}")

    if "base_hub" in df_fleet.columns:
        hub_parts = []
        for hub_name, grp in df_fleet.groupby("base_hub"):
            c = int((grp["status"] == "CRITICAL").sum())
            w = int((grp["status"] == "WARNING").sum())
            hub_parts.append(f"{hub_name} (total={len(grp)}, crit={c}, warn={w})")
        lines.append(f"- Hub Breakdown: {'; '.join(hub_parts)}")

    if "data_quality_status" in df_fleet.columns:
        dq_counts = df_fleet["data_quality_status"].value_counts().to_dict()
        lines.append(f"- Data Quality Distribution: {', '.join(f'{k}: {v}' for k, v in dq_counts.items())}")

    # Priority queue: list all CRITICAL & WARNING vehicles (or top 10 highest risk)
    sorted_df = df_fleet.sort_values(by="failure_probability", ascending=False)
    at_risk = sorted_df[sorted_df["status"].isin(["CRITICAL", "WARNING", "UNAVAILABLE"])]
    if at_risk.empty:
        at_risk = sorted_df.head(5)

    lines.append("- Priority Risk & At-Risk Vehicles:")
    for _, r in at_risk.head(20).iterrows():
        alerts = _parse_list_field(r.get("safety_alerts"))
        alert_txt = f" | Alerts: {'; '.join(alerts)}" if alerts else ""
        lines.append(
            f"  * {r.get('vehicle_id')} ({r.get('brand')} {r.get('model')}, Hub={r.get('base_hub')}, "
            f"Profile {r.get('profile', 'A')}/{r.get('electrical_system', '12V')}): "
            f"status={r.get('status')}, risk={_fmt_pct(r.get('failure_probability'))}, "
            f"fault={r.get('predicted_failure_type')}, "
            f"eng_temp={_fmt_num(r.get('engine_temp_c'), 1)}C, "
            f"oil={_fmt_num(r.get('oil_pressure_psi'), 1)}PSI, "
            f"brake_pad={_fmt_num(r.get('brake_pad_wear_mm'), 2)}mm, "
            f"batt={_fmt_num(r.get('battery_voltage_v'), 2)}V"
            f"{alert_txt}"
        )

    return "\n".join(lines)


def _find_query_matched_vehicles(df_fleet: pd.DataFrame, query: str, exclude_ids: set[str]) -> List[Dict[str, Any]]:
    if df_fleet is None or df_fleet.empty or not query:
        return []

    q_lower = query.lower()
    matched_ids: List[str] = []

    # 1. Explicit vehicle IDs (e.g., VH-1002)
    for vid_match in _VEHICLE_ID_PATTERN.findall(query):
        vid_upper = vid_match.upper()
        if vid_upper not in exclude_ids and vid_upper not in matched_ids:
            if (df_fleet["vehicle_id"].astype(str).str.upper() == vid_upper).any():
                matched_ids.append(vid_upper)

    # 2. Brand, model, or hub mentions if no explicit IDs matched
    if not matched_ids:
        for _, r in df_fleet.iterrows():
            vid = str(r.get("vehicle_id", "")).upper()
            if vid in exclude_ids:
                continue
            brand = str(r.get("brand", "")).lower()
            model = str(r.get("model", "")).lower()
            hub = str(r.get("base_hub", "")).lower()
            if (brand and brand in q_lower) or (model and model in q_lower) or (hub and hub in q_lower):
                matched_ids.append(vid)

    matched_rows: List[Dict[str, Any]] = []
    if matched_ids:
        sub = df_fleet[df_fleet["vehicle_id"].astype(str).str.upper().isin(matched_ids)].sort_values(
            by="failure_probability", ascending=False
        )
        for _, r in sub.head(5).iterrows():
            matched_rows.append(r.to_dict())
    return matched_rows


def build_grounded_context(
    query: str,
    df_fleet: pd.DataFrame,
    selected_vehicle_id: Optional[str] = None,
    catalog: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[str], str]:
    """
    Assemble live telemetry context covering selected vehicle, query-matched vehicles,
    and fleet-wide summary. Returns (context_text, referenced_vehicle_ids, scope_label).
    """
    if df_fleet is None or df_fleet.empty:
        return "No live fleet telemetry is currently available.", [], "UNAVAILABLE"

    cat = catalog or load_threshold_catalog()
    sections: List[str] = []
    referenced_ids: List[str] = []

    # Always include fleet-wide summary so fleet-level questions can always be answered accurately
    sections.append(format_fleet_summary(df_fleet))

    # Selected vehicle context
    selected_upper = str(selected_vehicle_id).strip().upper() if selected_vehicle_id else ""
    if selected_upper and selected_upper != "FLEET OVERVIEW (ALL VEHICLES)":
        match = df_fleet[df_fleet["vehicle_id"].astype(str).str.upper() == selected_upper]
        if not match.empty:
            sections.append(format_vehicle_context(match.iloc[0].to_dict(), cat))
            referenced_ids.append(selected_upper)

    # Query-referenced vehicles (e.g., user asks about VH-1006 while inspecting VH-1001)
    matched_rows = _find_query_matched_vehicles(df_fleet, query, exclude_ids=set(referenced_ids))
    for row_dict in matched_rows:
        vid = str(row_dict.get("vehicle_id", "")).upper()
        sections.append(format_vehicle_context(row_dict, cat))
        referenced_ids.append(vid)

    q_lower = (query or "").lower()
    is_fleet_query = any(kw in q_lower for kw in _FLEET_KEYWORDS) or not referenced_ids
    scope_label = "Fleet-Wide + Vehicle" if (referenced_ids and is_fleet_query) else (
        f"Vehicle ({', '.join(referenced_ids)})" if referenced_ids else "Fleet-Wide"
    )

    return "\n\n".join(sections), referenced_ids, scope_label

