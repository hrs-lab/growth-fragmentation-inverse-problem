"""Monte Carlo recovery of K_uniform under the oracle parameter rule (Table 4).

For each noise level delta and each of eight realizations, the two estimators
    spectral cutoff  K^{Omega}   (eq. 6.9)
    nonlinear Tikhonov K^{t*, alpha}  (eq. 6.12, alpha = 4 |Gamma(3 + i t*)|^2)
are evaluated with their oracle band limits Omega and t* chosen on the grid
Omega in [2, 16] (step 0.5), t* in [2, 15] (step 0.02).  Noise is complex
Gaussian on the Mellin grid t in [-128, 128] with N = 512 points, normalised
by sum_j |eps_j|^2 dt = delta^2.  Random seed 2026.

Outputs:
    results/table4_oracle_recovery.csv       (8-realization means and standard errors)
    results/table4_oracle_recovery_raw.csv   (all 48 realization-level rows)
The standard error is the sample standard deviation divided by sqrt(8).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gfip.numerics import (  # noqa: E402
    complex_gaussian_noise,
    l2_weighted,
    make_mellin_grid,
    spectral_cutoff_estimate,
    tikhonov_estimate,
)
from gfip.reference_model import gamma_c  # noqa: E402

T_MAX = 128.0
N_POINTS = 512
N_SEEDS = 8
DELTAS = [0.3, 0.1, 1e-2, 1e-3, 1e-4, 1e-5]
OMEGA_GRID = np.arange(2.0, 16.0001, 0.5)
TSTAR_GRID = np.arange(2.0, 15.0001, 0.02)
ALPHA_GRID = 4.0 * np.abs(gamma_c(3.0 + 1j * TSTAR_GRID)) ** 2


def oracle_cutoff(nu_noisy, tilde_R, K_true, t, dt):
    best = (np.inf, 0.0)
    for omega in OMEGA_GRID:
        band = np.abs(t) <= omega + 1e-12
        est = spectral_cutoff_estimate(nu_noisy, tilde_R, band)
        err = l2_weighted(est - K_true, dt)
        if err < best[0]:
            best = (err, float(omega))
    return best[0], best[1]


def oracle_tikhonov(nu_noisy, tilde_R, K_true, dt):
    best = (np.inf, 0.0, 0.0)
    for t_star, alpha in zip(TSTAR_GRID, ALPHA_GRID):
        est = tikhonov_estimate(nu_noisy, tilde_R, alpha)
        err = l2_weighted(est - K_true, dt)
        if err < best[0]:
            best = (err, float(t_star), float(alpha))
    return best


def sem(values):
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def main() -> None:
    t, dt, nu, tilde_R, K_true = make_mellin_grid(N_POINTS, T_MAX)
    rng = np.random.default_rng(2026)

    raw_rows = []
    for delta in DELTAS:
        for seed in range(N_SEEDS):
            eps = complex_gaussian_noise(rng, N_POINTS, delta, dt)
            nu_noisy = nu + eps
            err_c, omega_star = oracle_cutoff(nu_noisy, tilde_R, K_true, t, dt)
            err_t, t_star, alpha_star = oracle_tikhonov(nu_noisy, tilde_R, K_true, dt)
            raw_rows.append(
                {
                    "delta": delta,
                    "seed": seed,
                    "omega_star": omega_star,
                    "err_spectral_cutoff": err_c,
                    "t_star": t_star,
                    "alpha_star": alpha_star,
                    "err_tikhonov": err_t,
                }
            )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / "table4_oracle_recovery_raw.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows = []
    for delta in DELTAS:
        rows = [r for r in raw_rows if r["delta"] == delta]
        omega = [r["omega_star"] for r in rows]
        ec = [r["err_spectral_cutoff"] for r in rows]
        ts = [r["t_star"] for r in rows]
        al = [r["alpha_star"] for r in rows]
        et = [r["err_tikhonov"] for r in rows]
        summary_rows.append(
            {
                "delta": delta,
                "omega_star_mean": float(np.mean(omega)),
                "omega_star_sem": sem(omega),
                "err_spectral_cutoff_mean": float(np.mean(ec)),
                "err_spectral_cutoff_sem": sem(ec),
                "t_star_mean": float(np.mean(ts)),
                "alpha_star_mean": float(np.mean(al)),
                "err_tikhonov_mean": float(np.mean(et)),
                "err_tikhonov_sem": sem(et),
            }
        )

    with open(out_dir / "table4_oracle_recovery.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    for row in summary_rows:
        print(
            f"delta={row['delta']:<8g}  Omega*={row['omega_star_mean']:.2f}"
            f"  err={row['err_spectral_cutoff_mean']:.3e}  t*={row['t_star_mean']:.2f}"
            f"  err_tik={row['err_tikhonov_mean']:.3e}"
        )


if __name__ == "__main__":
    main()