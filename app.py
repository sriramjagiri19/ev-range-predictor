"""Streamlit dashboard for EV range prediction and charging planning."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train import ARTIFACT_PATH, FEATURE_COLUMNS, train_and_save_model


TRAFFIC_LEVELS = {"Light": 0.15, "Moderate": 0.55, "Heavy": 0.90}
USABLE_BATTERY_KWH = 55 * 0.92
HOME_CHARGER_KW = 7.2


@st.cache_resource
def load_artifact() -> dict:
    """Load the trained model, creating it on first run."""
    if not Path(ARTIFACT_PATH).exists():
        train_and_save_model()
    return joblib.load(ARTIFACT_PATH)


def estimate_charge_time(charge_needed_percent: float) -> int:
    """Estimate minutes on a nominal 7.2 kW AC charger."""
    energy_needed_kwh = USABLE_BATTERY_KWH * charge_needed_percent / 100
    return round(energy_needed_kwh / HOME_CHARGER_KW * 60)


def predict_range(model, values: dict) -> float:
    frame = pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    return float(model.predict(frame)[0])


st.set_page_config(page_title="EV Range Planner", page_icon="⚡", layout="wide")
st.title("⚡ EV Range Prediction & Charging Planner")
st.caption("A demo ML project using simulated telemetry. Predictions are estimates, not vehicle operating guidance.")

artifact = load_artifact()
model = artifact["model"]

with st.sidebar:
    st.header("Vehicle & trip")
    battery_percent = st.slider("Battery level (%)", 5, 100, 62)
    route_distance_km = st.slider("Planned route (km)", 5, 500, 150)
    average_speed_kmph = st.slider("Average speed (km/h)", 15, 120, 60)
    temperature_c = st.slider("Outside temperature (°C)", -5, 45, 28)
    traffic_label = st.selectbox("Traffic", list(TRAFFIC_LEVELS))
    ac_on = st.toggle("Climate control on", value=True)
    elevation_gain_m = st.slider("Net elevation gain (m)", -250, 1_200, 120)

inputs = {
    "battery_percent": battery_percent,
    "average_speed_kmph": average_speed_kmph,
    "temperature_c": temperature_c,
    "traffic_index": TRAFFIC_LEVELS[traffic_label],
    "ac_on": int(ac_on),
    "elevation_gain_m": elevation_gain_m,
}

predicted_range = predict_range(model, inputs)
full_battery_inputs = {**inputs, "battery_percent": 100}
full_battery_range = predict_range(model, full_battery_inputs)
safety_buffer_km = max(15, route_distance_km * 0.10)
safe_range_km = max(predicted_range - safety_buffer_km, 0)
charge_target = min(100, ((route_distance_km + safety_buffer_km) / full_battery_range) * 100)
charge_needed = max(charge_target - battery_percent, 0)

first, second, third = st.columns(3)
first.metric("Predicted remaining range", f"{predicted_range:.0f} km")
second.metric("Range after safety buffer", f"{safe_range_km:.0f} km", help=f"Includes a {safety_buffer_km:.0f} km buffer.")
third.metric("Model holdout MAE", f"{artifact['metrics']['mae_km']} km", help="Measured on simulated holdout data.")

st.divider()
if route_distance_km <= safe_range_km:
    st.success(f"Trip looks feasible. Your {route_distance_km} km route fits within the estimated safe range.")
    spare_range = safe_range_km - route_distance_km
    st.write(f"Estimated buffer remaining after the trip: **{spare_range:.0f} km**.")
else:
    target_display = max(round(charge_target), battery_percent)
    st.warning("Charge before leaving: the planned route is beyond the estimated safe range.")
    st.write(f"Charge to about **{target_display}%** before departure to retain the safety buffer.")
    if charge_needed > 0:
        st.info(
            f"That is roughly **{charge_needed:.0f}%** extra charge, or **{estimate_charge_time(charge_needed)} minutes** on a 7.2 kW AC charger."
        )

st.subheader("Trip inputs")
display_inputs = pd.DataFrame(
    {
        "Input": ["Battery", "Route", "Speed", "Temperature", "Traffic", "Climate control", "Elevation gain"],
        "Value": [
            f"{battery_percent}%",
            f"{route_distance_km} km",
            f"{average_speed_kmph} km/h",
            f"{temperature_c} °C",
            traffic_label,
            "On" if ac_on else "Off",
            f"{elevation_gain_m} m",
        ],
    }
)
st.table(display_inputs)

with st.expander("How this demo works"):
    st.write(
        "The model is a Random Forest trained on deterministic simulated EV telemetry. "
        "It estimates range from battery level, driving speed, temperature, traffic, climate-control use, and elevation gain."
    )
