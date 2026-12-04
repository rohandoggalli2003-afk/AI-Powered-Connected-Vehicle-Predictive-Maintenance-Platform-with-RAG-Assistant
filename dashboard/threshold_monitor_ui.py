"""
Shared Live Telemetry Threshold Monitor UI (3 live sensor graphs: Engine Temp,
Battery Voltage, Brake Pad Wear) for dashboard/app.py and dashboard_filter_update.py.
"""

import datetime
from typing import Callable, Tuple

import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:
    go = None


LIVE_SENSOR_CONFIG = {
    "engine_temp_c": {"label": "Engine Temperature (°C)", "warning": 100.0, "critical": 110.0, "direction": "high"},
    "brake_pad_wear_mm": {"label": "Brake Pad Wear (mm)", "warning": 5.0, "critical": 3.0, "direction": "low"},
}


def live_threshold_state(sensor: str, value: float, electrical_system: str = "12V") -> str:
    """Return NORMAL, WARNING, CRITICAL, or NO DATA for a live sensor value."""
    if pd.isna(value):
        return "NO DATA"
    if sensor == "battery_voltage_v":
        is_24v = "24" in str(electrical_system)
        low_critical, low_warning = (23.6, 24.4) if is_24v else (11.8, 12.2)
        high_warning, high_critical = (28.8, 29.6) if is_24v else (14.7, 15.0)
        if value <= low_critical or value >= high_critical:
            return "CRITICAL"
        if value <= low_warning or value >= high_warning:
            return "WARNING"
        return "NORMAL"
    cfg = LIVE_SENSOR_CONFIG[sensor]
    if cfg["direction"] == "high":
        if value >= cfg["critical"]:
            return "CRITICAL"
        if value >= cfg["warning"]:
            return "WARNING"
    else:
        if value <= cfg["critical"]:
            return "CRITICAL"
        if value <= cfg["warning"]:
            return "WARNING"
    return "NORMAL"


def render_live_threshold_monitor_body(
    load_fleet_data_fn: Callable[[], Tuple[pd.DataFrame, int, float]],
    filter_brand: str,
    filter_status: str,
    filter_hub: str,
) -> None:
    """Render the 3-column live telemetry threshold graphs for a filtered vehicle."""
    live_df, _, _ = load_fleet_data_fn()
    if live_df.empty:
        st.info(
            "Live sensor plots will appear when telemetry is available. "
            "Enable Live Auto-Refresh to watch readings update automatically."
        )
        return

    filtered_df = live_df.copy()
    if filter_brand != "All Brands" and "brand" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["brand"] == filter_brand]
    if filter_status != "All Statuses" and "status" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["status"] == filter_status]
    if filter_hub != "All Hubs" and "base_hub" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["base_hub"] == filter_hub]

    if filtered_df.empty:
        st.info(
            "No vehicles match the selected brand, status, and hub filters. "
            "Update the sidebar filters to view sensor graphs."
        )
        return

    sensor_configs = {
        "engine_temp_c": {"label": "Engine Temperature (°C)", "unit": "°C"},
        "battery_voltage_v": {"label": "Battery Voltage (V)", "unit": "V"},
        "brake_pad_wear_mm": {"label": "Brake Pad Wear (mm)", "unit": "mm"},
    }
    sensors = [
        sensor
        for sensor in sensor_configs
        if sensor in filtered_df.columns
        and pd.to_numeric(filtered_df[sensor], errors="coerce").notna().any()
    ]
    if not sensors:
        st.warning(
            "No numeric engine temperature, battery voltage, or brake pad wear readings "
            "were found in the latest telemetry."
        )
        return

    vehicles = sorted(filtered_df["vehicle_id"].dropna().astype(str).unique()) if "vehicle_id" in filtered_df else []
    current_selection = st.session_state.get("live_threshold_vehicle")
    if vehicles and current_selection not in vehicles:
        st.session_state["live_threshold_vehicle"] = vehicles[0]
    selected_vehicle = (
        st.selectbox(
            "Vehicle to monitor",
            vehicles,
            key="live_threshold_vehicle",
        )
        if vehicles
        else None
    )

    if selected_vehicle is None:
        st.info("No vehicle IDs are available in the current telemetry.")
        return

    source = filtered_df[filtered_df["vehicle_id"].astype(str) == selected_vehicle]
    if source.empty:
        st.info("No current reading is available for this vehicle.")
        return

    vehicle_row = source.iloc[0]
    electrical = str(vehicle_row.get("electrical_system", "12V"))
    colors = {"NORMAL": "#16a34a", "WARNING": "#f59e0b", "CRITICAL": "#dc2626", "NO DATA": "#64748b"}

    chart_columns = st.columns(3)
    for index, sensor in enumerate(sensor_configs):
        cfg_label = sensor_configs[sensor]["label"]
        unit = sensor_configs[sensor]["unit"]
        with chart_columns[index]:
            st.markdown(f"**{cfg_label}**")
            if sensor not in source.columns:
                st.info("Sensor data unavailable.")
                continue

            value = pd.to_numeric(source[sensor], errors="coerce").mean()
            state = live_threshold_state(sensor, value, electrical)
            st.metric("Latest reading", "—" if pd.isna(value) else f"{value:.2f} {unit}")
            st.caption(f"Status: {state}")

            key = f"live_plot_{selected_vehicle}_{sensor}"
            points = st.session_state.get(key, [])
            if not pd.isna(value):
                points.append(
                    {
                        "time": datetime.datetime.now(datetime.timezone.utc),
                        "value": float(value),
                    }
                )
                points = points[-120:]
                st.session_state[key] = points

            if sensor == "battery_voltage_v":
                is24 = "24" in electrical
                wl, cl = (24.4, 23.6) if is24 else (12.2, 11.8)
                wh, ch = (28.8, 29.6) if is24 else (14.7, 15.0)
                thresholds = [
                    (wl, "Warning low"),
                    (cl, "Critical low"),
                    (wh, "Warning high"),
                    (ch, "Critical high"),
                ]
            else:
                cfg = LIVE_SENSOR_CONFIG[sensor]
                thresholds = [
                    (cfg["warning"], "Warning threshold"),
                    (cfg["critical"], "Critical threshold"),
                ]

            if not points:
                st.info("Waiting for the next numeric reading.")
                continue

            chart = pd.DataFrame(points).sort_values("time").reset_index(drop=True)
            if go is not None:
                fig = go.Figure()
                for i, row in chart.iterrows():
                    point_state = live_threshold_state(sensor, row["value"], electrical)
                    fig.add_trace(
                        go.Scatter(
                            x=[row["time"]],
                            y=[row["value"]],
                            mode="markers",
                            marker={"color": colors[point_state], "size": 7},
                            name=point_state,
                            showlegend=point_state not in [trace.name for trace in fig.data],
                            hovertemplate="Time: %{x}<br>Value: %{y:.2f}<extra>" + point_state + "</extra>",
                        )
                    )
                    if i > 0:
                        prev = chart.iloc[i - 1]
                        fig.add_trace(
                            go.Scatter(
                                x=[prev["time"], row["time"]],
                                y=[prev["value"], row["value"]],
                                mode="lines",
                                line={"color": colors[point_state], "width": 2},
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )
                for limit, label in thresholds:
                    fig.add_hline(
                        y=limit,
                        line_dash="dash",
                        line_color="#f59e0b" if "Warning" in label else "#dc2626",
                        annotation_text=label,
                    )
                fig.update_layout(
                    height=330,
                    margin={"l": 8, "r": 8, "t": 25, "b": 8},
                    xaxis_title="Time",
                    yaxis_title=cfg_label,
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig, width="stretch")
            else:
                st.line_chart(chart.set_index("time"), y="value", x_label="Time")

