"""Train the demo EV range prediction model.

The project uses deterministic synthetic data so that it can run without an
external dataset. Replace ``make_demo_data`` with a real telematics dataset
when one is available.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "battery_percent",
    "average_speed_kmph",
    "temperature_c",
    "traffic_index",
    "ac_on",
    "elevation_gain_m",
]
TARGET_COLUMN = "remaining_range_km"
ARTIFACT_PATH = Path("artifacts/ev_range_model.joblib")


def make_demo_data(rows: int = 5_000, random_state: int = 42) -> pd.DataFrame:
    """Create realistic-looking EV telemetry for a reproducible demonstration."""
    rng = np.random.default_rng(random_state)

    battery = rng.uniform(8, 100, rows)
    speed = rng.uniform(15, 120, rows)
    temperature = rng.uniform(-5, 45, rows)
    traffic = rng.uniform(0, 1, rows)
    ac_on = rng.integers(0, 2, rows)
    elevation_gain = rng.uniform(-250, 1_200, rows)

    # A small physics-inspired consumption model creates the training target.
    # It is intentionally simple and not a substitute for vehicle telemetry.
    speed_penalty = 0.000012 * (speed - 55) ** 2
    cold_penalty = np.maximum(18 - temperature, 0) * 0.0022
    heat_penalty = np.maximum(temperature - 30, 0) * 0.0014
    consumption_kwh_per_km = (
        0.125
        + speed_penalty
        + cold_penalty
        + heat_penalty
        + traffic * 0.035
        + ac_on * 0.012
        + elevation_gain * 0.000018
    )
    usable_energy_kwh = 55 * 0.92 * (battery / 100)
    range_km = usable_energy_kwh / consumption_kwh_per_km
    range_km += rng.normal(0, 4, rows)

    return pd.DataFrame(
        {
            "battery_percent": battery,
            "average_speed_kmph": speed,
            "temperature_c": temperature,
            "traffic_index": traffic,
            "ac_on": ac_on,
            "elevation_gain_m": elevation_gain,
            TARGET_COLUMN: np.clip(range_km, 3, 420),
        }
    )


def train_and_save_model(artifact_path: Path = ARTIFACT_PATH) -> dict[str, float]:
    """Train a model, save it, and return holdout-set metrics."""
    data = make_demo_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURE_COLUMNS], data[TARGET_COLUMN], test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=220, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": FEATURE_COLUMNS, "metrics": {
            "mae_km": round(mean_absolute_error(y_test, predictions), 2),
            "r2": round(r2_score(y_test, predictions), 3),
        }},
        artifact_path,
    )

    return {"mae_km": round(mean_absolute_error(y_test, predictions), 2), "r2": round(r2_score(y_test, predictions), 3)}


if __name__ == "__main__":
    metrics = train_and_save_model()
    print(f"Model saved to {ARTIFACT_PATH}")
    print(f"Holdout MAE: {metrics['mae_km']} km")
    print(f"Holdout R²: {metrics['r2']}")
