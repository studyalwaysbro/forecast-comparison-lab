"""Pairwise model comparison on the scikit-learn diabetes regression dataset.

Three regressors:
    - LinearRegression
    - RandomForestRegressor
    - GradientBoostingRegressor

Pipeline:
    1. Single train/test split (random_state=0).
    2. Per-observation squared error on the test set.
    3. Pairwise Diebold-Mariano test (h=1, no serial correlation expected
       since rows are iid here, so the HAC bandwidth degenerates to the
       sample variance).
    4. Pairwise paired bootstrap CI on mean squared-error difference.
    5. Benjamini-Hochberg FDR correction on the family of 3 pairwise
       p-values.

Run:
    pip install "forecast-compare[examples]"
    python examples/sklearn_diabetes_compare.py
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from forecast_compare import bh_fdr, dm_test, paired_bootstrap_ci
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

    pairs = list(combinations(models, 2))
    raw_pvals: list[tuple[str, float]] = []

    print("\nPairwise comparisons (positive stat means first model is worse):")
    print(f"  {'pair':<30} {'mean_diff':>10} {'DM stat':>9} {'DM p':>10} "
          f"{'CI95 lo':>9} {'CI95 hi':>9} {'boot p':>9}")

    for a, b in pairs:
        dm = dm_test(losses[a], losses[b], h=1)
        ci = paired_bootstrap_ci(losses[a], losses[b], n_bootstrap=10_000, seed=0)
        label = f"{a} vs {b}"
        raw_pvals.append((label, dm.pvalue))
        print(
            f"  {label:<30} {dm.mean_loss_diff:>10.2f} {dm.statistic:>9.3f} "
            f"{dm.pvalue:>10.4f} {ci.ci_lower:>9.2f} {ci.ci_upper:>9.2f} {ci.pvalue:>9.4f}"
        )

    print("\nBH-FDR correction across the family of 3 pairwise DM tests (alpha=0.05):")
    print(f"  {'pair':<30} {'raw p':>10} {'adj p':>10} {'sig?':>6}")
    for r in bh_fdr(raw_pvals, alpha=0.05):
        print(f"  {r.name:<30} {r.raw_p:>10.4f} {r.adjusted_p:>10.4f} {str(r.significant):>6}")


if __name__ == "__main__":
    main()
