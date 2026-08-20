# EV Range Prediction & Charging Planner

A Python machine-learning project that estimates an electric vehicle's remaining range and recommends whether to charge before a planned trip.

> This is a portfolio demo. It uses deterministic **synthetic telemetry** and must not be used for real-world vehicle-operation decisions.

## Features

- Predicts remaining EV range using a Random Forest regressor.
- Considers battery level, speed, temperature, traffic, climate-control use, and elevation gain.
- Calculates a safety buffer for the selected route.
- Recommends a target charge percentage and an approximate 7.2 kW AC charging time.
- Provides a clean Streamlit dashboard.

## Tech stack

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit

## Run locally

```bash
git clone <your-repository-url>
cd ev-range-predictor
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies and launch the dashboard:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The model is trained automatically on its first run. To train it manually:

```bash
python train.py
```

## Project structure

```text
ev-range-predictor/
├── app.py              # Streamlit dashboard and trip planner
├── train.py            # Synthetic data generation and ML training
├── requirements.txt
└── README.md
```

## Future improvements

- Train with real anonymized EV telemetry.
- Add maps and public charging-station data.
- Compare several regression models and track experiments.
- Add an API endpoint for mobile or in-vehicle applications.
