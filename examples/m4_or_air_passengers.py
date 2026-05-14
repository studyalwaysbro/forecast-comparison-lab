"""Rolling one-step comparison on the classic monthly AirPassengers series.

Run:
    python examples/m4_or_air_passengers.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from forecast_compare import compare_models, stability_diagnostic
from forecast_compare.loss import squared_error


def load_air_passengers() -> tuple[list[str], np.ndarray]:
    path = Path(__file__).with_name("air_passengers.csv")
    months: list[str] = []
    values: list[float] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            months.append(row["month"])
            values.append(float(row["passengers"]))
    return months, np.asarray(values, dtype=float)


def exp_smooth_forecast(history: np.ndarray, smoothing: float = 0.35) -> float:
    level = float(history[0])
    for value in history[1:]:
        level = smoothing * float(value) + (1.0 - smoothing) * level
    return level


def rolling_forecasts(y: np.ndarray, start: int = 48) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    actual: list[float] = []
    forecasts = {"seasonal_naive": [], "drift": [], "exp_smooth": []}
    for t in range(start, y.size):
        history = y[:t]
        actual.append(float(y[t]))
        forecasts["seasonal_naive"].append(float(history[-12]))
        drift = float(history[-1] + (history[-1] - history[0]) / (history.size - 1))
        forecasts["drift"].append(drift)
        forecasts["exp_smooth"].append(exp_smooth_forecast(history))

    return np.asarray(actual, dtype=float), {
        name: np.asarray(values, dtype=float) for name, values in forecasts.items()
    }


def main() -> None:
    months, y = load_air_passengers()
    actual, forecasts = rolling_forecasts(y)
    losses = {
        name: squared_error(actual, forecast)
        for name, forecast in forecasts.items()
    }

    print(f"Rolling one-step forecasts: {months[48]} to {months[-1]} (n={actual.size})")
    print("Mean squared error by model:")
    for name, values in losses.items():
        print(f"  {name:>14}  {values.mean():>10.2f}")

    report = compare_models(
        losses,
        dependence="stationary",
        block_length="auto",
        family_method="maxT_stepdown",
        n_bootstrap=2_000,
        seed=7,
    )
    print("\nStationary-bootstrap comparison:")
    print(report.summary())
    for warning in report.warnings:
        print(f"warning: {warning}")

    stability = stability_diagnostic(
        losses["seasonal_naive"],
        losses["exp_smooth"],
        n_bootstrap=1_000,
        seed=7,
    )
    print("\nStability diagnostic: seasonal_naive vs exp_smooth")
    print(stability.summary())


if __name__ == "__main__":
    main()
