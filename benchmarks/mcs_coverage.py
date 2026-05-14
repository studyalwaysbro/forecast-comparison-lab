"""Coverage study for `model_confidence_set`.

Setup: K models with loss = N(mu_k, 1) iid. The true best model has the
smallest `mu_k`. Across many simulations, count the fraction of times the
true best model is in the returned MCS at the chosen alpha.

Coverage target: at least `1 - alpha` of the time.

Writes a markdown summary to `benchmarks/results/mcs_coverage.md`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from forecast_compare import model_confidence_set


ALPHA = 0.05
N_SIMS = 400
N_BOOT = 400
N = 250
MU_SCENARIOS = [
    ("4 models, well separated", [0.0, 0.30, 0.60, 0.90]),
    ("4 models, tight cluster", [0.0, 0.05, 0.10, 0.15]),
    ("6 models, mixed", [0.0, 0.05, 0.20, 0.40, 0.60, 0.80]),
]
SEED = 2026


def run_scenario(mus: list[float], rng: np.random.Generator) -> tuple[float, float]:
    """Return (coverage, mean MCS size)."""
    best = int(np.argmin(mus))
    in_set = 0
    sizes: list[int] = []
    for _ in range(N_SIMS):
        losses = {
            f"m{k}": rng.standard_normal(N) + mu
            for k, mu in enumerate(mus)
        }
        res = model_confidence_set(
            losses,
            alpha=ALPHA,
            n_bootstrap=N_BOOT,
            block_length=1,  # iid losses; no serial correlation
            seed=int(rng.integers(0, 1 << 31)),
        )
        if f"m{best}" in res.included:
            in_set += 1
        sizes.append(len(res.included))
    return in_set / N_SIMS, float(np.mean(sizes))


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    print(f"MCS coverage | {N_SIMS} sims/scenario | {N_BOOT} bootstrap | alpha={ALPHA}\n")
    print(f"{'scenario':<32}  {'best_in_set':>11}  {'mean_set_size':>14}")
    for label, mus in MU_SCENARIOS:
        coverage, mean_size = run_scenario(mus, rng)
        rows.append((label, mus, coverage, mean_size))
        print(f"{label:<32}  {coverage:>11.3f}  {mean_size:>14.2f}")

    out = Path(__file__).parent / "results" / "mcs_coverage.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("# MCS coverage\n\n")
        f.write(
            f"Hansen-Lunde-Nason (2011) model confidence set, alpha={ALPHA}, "
            f"{N_SIMS} sims/scenario, {N_BOOT} bootstrap reps, n={N} loss "
            f"observations per model, seed={SEED}. Losses ~ N(mu_k, 1) iid; "
            "true best model = argmin mu_k.\n\n"
        )
        f.write("| scenario | mu | true best in MCS (fraction) | mean MCS size |\n")
        f.write("|----------|----|-----------------------------|----------------|\n")
        for label, mus, coverage, mean_size in rows:
            f.write(
                f"| {label} | {mus} | {coverage:.3f} | {mean_size:.2f} |\n"
            )
        f.write(
            f"\nInterpretation: coverage should land at or above "
            f"`1 - alpha = {1 - ALPHA:.2f}`. Mean MCS size shrinks toward 1 "
            "as the spread between models grows and toward K as the spread "
            "shrinks.\n"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
