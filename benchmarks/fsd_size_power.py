"""Empirical size, power, and break-localization of the Forecast Stability
Diagnostic.

Three scenarios:
    1. Stationary differential (null) — bootstrap p should be uniform; size
       at the 5% level should be near 0.05.
    2. Single mean break — power should rise rapidly with effect size.
    3. Break localization accuracy — when a break exists, the estimated
       `break_index` should be close to the true break.

Writes a markdown summary to `benchmarks/results/fsd_size_power.md`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from forecast_compare import stability_diagnostic


ALPHA = 0.05
N_SIMS = 200
N_BOOT = 200
SAMPLE_SIZES = (120, 240)
EFFECT_SIZES = (0.0, 0.50, 1.00)
SEED = 2026


def run_one_size_power(
    n: int, effect: float, rng: np.random.Generator
) -> tuple[float, float]:
    """Return (rejection rate, mean break-localization error in fraction of n)."""
    rejections = 0
    loc_errors: list[float] = []
    for _ in range(N_SIMS):
        if effect == 0.0:
            d = rng.standard_normal(n)
            true_break = None
        else:
            true_break = n // 2
            d = np.r_[
                rng.standard_normal(true_break),
                rng.standard_normal(n - true_break) + effect,
            ]
        res = stability_diagnostic(d, np.zeros_like(d), n_bootstrap=N_BOOT, seed=int(rng.integers(0, 1 << 31)))
        if res.bootstrap_pvalue <= ALPHA:
            rejections += 1
        if true_break is not None:
            loc_errors.append(abs(res.break_index - true_break) / n)
    rate = rejections / N_SIMS
    loc = float(np.mean(loc_errors)) if loc_errors else float("nan")
    return rate, loc


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    print(
        f"FSD size+power+localization | {N_SIMS} sims/cell | "
        f"{N_BOOT} bootstrap | alpha={ALPHA}\n"
    )
    header = f"{'n':>5}  {'effect':>7}  {'reject':>8}  {'loc_err_frac':>13}"
    print(header)
    for n in SAMPLE_SIZES:
        for effect in EFFECT_SIZES:
            rate, loc = run_one_size_power(n, effect, rng)
            rows.append((n, effect, rate, loc))
            print(f"{n:>5}  {effect:>7.2f}  {rate:>8.3f}  {loc:>13.4f}")

    out = Path(__file__).parent / "results" / "fsd_size_power.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("# FSD size + power + break localization\n\n")
        f.write(
            f"Monte-Carlo at alpha={ALPHA}, {N_SIMS} sims/cell, "
            f"{N_BOOT} stationary-bootstrap reps, seed={SEED}. "
            "Null: d_t ~ N(0,1) iid. Alt: piecewise mean shift of `effect` at n/2.\n\n"
        )
        f.write("| n | effect | empirical rejection | mean break-localization error (fraction of n) |\n")
        f.write("|---|--------|---------------------|------------------------------------------------|\n")
        for n, effect, rate, loc in rows:
            loc_s = "n/a (null)" if effect == 0.0 else f"{loc:.4f}"
            f.write(f"| {n} | {effect:.2f} | {rate:.3f} | {loc_s} |\n")
        f.write(
            "\nInterpretation: `effect=0` rows are size — should land near "
            f"{ALPHA:.2f}. Other rows are power and should rise with both "
            "`n` and `effect`. Localization error is the average absolute "
            "distance between the estimated break and the true break, "
            "normalized by `n`. Lower is better.\n"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
