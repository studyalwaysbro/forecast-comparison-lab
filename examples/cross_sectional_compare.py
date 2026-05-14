"""IID model comparison on the scikit-learn diabetes regression dataset.

Three regressors:
    - LinearRegression
    - RandomForestRegressor
    - GradientBoostingRegressor

Run:
    pip install "forecast-compare[examples]"
    python examples/cross_sectional_compare.py
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from forecast_compare import compare_models
from forecast_compare.loss import squared_error


def main() -> None:
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)

    models = {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=0),
        "grad_boost": GradientBoostingRegressor(random_state=0),
    }

    losses: dict[str, np.ndarray] = {}
    for name, mdl in models.items():
        mdl.fit(X_tr, y_tr)
        pred = mdl.predict(X_te)
        losses[name] = squared_error(y_te, pred)

    print(f"\nTest set: n = {y_te.size}")
    print("Mean squared error by model:")
    for name, l in losses.items():
        print(f"  {name:>14}  {l.mean():>10.2f}")

    report = compare_models(
        losses,
        dependence="iid",
        family_method="bh_fdr",
        n_bootstrap=10_000,
        seed=0,
    )
    print("\nPairwise comparisons:")
    print(report.summary())


if __name__ == "__main__":
    main()
