"""Empirical size and power of the Diebold-Mariano test.

Generates two iid Gaussian loss series with mean differential `delta` and
checks the empirical rejection rate at the nominal 5% level. `delta == 0`
exercises the null (should land near 0.05); `delta > 0` exercises power.

Writes a markdown summary to `benchmarks/results/dm_size_power.md`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from forecast_compare import dm_test


ALPHA = 0.05
N_SIMS = 2_000
SAMPLE_SIZES = (50, 200, 800)
DELTAS = (0.0, 0.05, 0.10, 0.25, 0.50)
SEED = 2026


def rejection_rate(n: int, delta: float, rng: np.random.Generator) -> float:
    rejections = 0
    for _ in range(N_SIMS):
        d = rng.standard_normal(n) + delta
        loss_a = d
        loss_b = np.zeros(n)
        res = dm_test(loss_a, loss_b)
        if res.pvalue <= ALPHA:
            rejections += 1
    return rejections / N_SIMS


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    print(f"DM size+power | {N_SIMS} sims per cell | alpha={ALPHA}\n")
    print(f"{'n':>5}  {'delta':>6}  {'reject_rate':>12}")
    for n in SAMPLE_SIZES:
        for delta in DELTAS:
            rate = rejection_rate(n, delta, rng)
            rows.append((n, delta, rate))
            print(f"{n:>5}  {delta:>6.2f}  {rate:>12.4f}")

    out = Path(__file__).parent / "results" / "dm_size_power.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("# DM size + power\n\n")
        f.write(
            f"Monte-Carlo at alpha={ALPHA}, {N_SIMS} sims/cell, "
            f"seed={SEED}. Loss A = N(delta, 1) iid, Loss B = 0.\n\n"
        )
        f.write("| n | delta | empirical rejection rate |\n")
        f.write("|---|-------|--------------------------|\n")
        for n, delta, rate in rows:
            f.write(f"| {n} | {delta:.2f} | {rate:.4f} |\n")
        f.write(
            "\nInterpretation: the `delta=0` rows should land near 0.05 "
            "(nominal size). Power should rise monotonically with `delta` "
            "and `n`.\n"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
