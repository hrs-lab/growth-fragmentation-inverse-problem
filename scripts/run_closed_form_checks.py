"""Closed-form checks for the reference model (high-precision arithmetic).

Outputs: results/closed_form_checks.json
Dependencies: numpy, scipy, mpmath
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gfip.kernels import KERNELS  # noqa: E402
from gfip.numerics import band_minimum_nu  # noqa: E402
from gfip.reference_model import (  # noqa: E402
    gamma_c,
    mellin_R,
    m_omega,
    source_tail,
    tilde_nu_uniform,
)

mp.mp.dps = 40


def main() -> None:
    out = {}

    # 1. Mellin-Plancherel isometry for f(y) = exp(-y): ||f||^2_{L2(y^3 dy)} = 3!/2^4
    lhs = mp.mpf(6) / 16
    rhs = mp.quad(lambda t: abs(mp.gamma(2 + 1j * t)) ** 2, [-mp.inf, mp.inf]) / (2 * mp.pi)
    out["plancherel_exp"] = {
        "lhs": float(lhs),
        "rhs": float(rhs),
        "rel_error": float(abs(lhs - rhs) / lhs),
    }

    # 2. One-sided window ratio rho_[1,3] between uniform and Beta(2,2) kernels
    def nu_un(t):
        return mp.gamma(3 + 1j * t)

    def nu_be(t):
        s = 2 + 1j * t
        return mp.gamma(s) * (s + 1) * (s + 2) / (s + 5)

    def diff2(t):
        return abs(nu_un(t) - nu_be(t)) ** 2

    num = mp.quad(lambda t: diff2(t), [1, 3]) / (2 * mp.pi)
    den = mp.quad(lambda t: diff2(t), [-mp.inf, mp.inf]) / (2 * mp.pi)
    rho2 = num / den
    out["window_ratio"] = {
        "rho_sq": float(rho2),
        "rho": float(mp.sqrt(rho2)),
    }

    # 3. Lattice threshold constants
    out["lattice_thresholds"] = {
        "P_c": float(mp.log(2) / 2),
        "h_c": float(4 * mp.pi / mp.log(2)),
    }

    # 4. Reference-model asymptotics (eq. 6.14) at Omega = 20
    omega = mp.mpf(20)
    c_exact = omega / (2 * (4 + omega ** 2) * abs(mp.gamma(2 + 1j * omega)))
    c_asym = mp.e ** (mp.pi * omega / 2) / (2 * mp.sqrt(2 * mp.pi) * omega ** 2.5)
    m_exact = abs(mp.gamma(3 + 1j * omega))
    m_asym = mp.sqrt(2 * mp.pi) * omega ** 2.5 * mp.e ** (-mp.pi * omega / 2)
    tail_ratio = float(
        np.sqrt(np.arctan(2.0 / 20.0) / (2.0 * np.pi)) * np.sqrt(np.pi * 20.0)
    )
    out["asymptotics_omega20"] = {
        "C_exact_over_asymptotic": float(c_exact / c_asym),
        "m_exact_over_asymptotic": float(m_exact / m_asym),
        "tail_exact_over_asymptotic": tail_ratio,
    }

    # 5. Moment differences between uniform and Beta(2,2) fluxes
    diffs = {}
    for s_val in (2, 3):
        s = mp.mpf(s_val)
        nu_beta = mp.gamma(s) * (s + 1) * (s + 2) / (s + 5)
        diffs[f"s={s_val}"] = float(mp.gamma(s + 1) - nu_beta)
    out["uniform_minus_beta_moments"] = diffs

    # 6. Oracle Tikhonov damping values alpha* = 4 |Gamma(3 + i t*)|^2
    rows = [
        (4.19, 8.15e-2),
        (5.08, 1.19e-2),
        (7.12, 9.71e-5),
        (8.65, 2.07e-6),
        (10.48, 1.69e-8),
        (11.90, 3.61e-10),
    ]
    consistency = []
    for t_star, alpha in rows:
        lo = 4 * abs(mp.gamma(3 + 1j * (t_star - 0.005))) ** 2
        hi = 4 * abs(mp.gamma(3 + 1j * (t_star + 0.005))) ** 2
        lo, hi = min(lo, hi), max(lo, hi)
        consistency.append(
            {
                "t_star": t_star,
                "alpha": alpha,
                "interval": [float(lo), float(hi)],
                "inside": bool(lo <= alpha <= hi),
            }
        )
    out["alpha_consistency"] = consistency

    # 7. Admissibility and band minima of the four kernels
    kernel_checks = {}
    for name, (_, K) in KERNELS.items():
        s2 = np.array([2.0 + 0.0j])
        k2 = float(np.real(np.atleast_1d(K(s2))[0]))
        kernel_checks[name] = {
            "K_at_2": k2,
            "min_abs_nu_on_band_6.3": band_minimum_nu(name),
        }
    out["kernels"] = kernel_checks

    # 8. Linearised multiplier asymptotics at large t (eq. 5.9)
    t_large = 50.0
    exact = t_large / ((4 + t_large ** 2) * abs(gamma_c(2 + 1j * t_large)))
    asym = np.exp(np.pi * t_large / 2) / (np.sqrt(2 * np.pi) * t_large ** 2.5)
    out["multiplier_asymptotic"] = {"t": t_large, "exact_over_asymptotic": float(exact / asym)}

    # 9. Sanity check of the reference flux
    out["reference_values"] = {
        "tilde_nu_2": float(np.real(tilde_nu_uniform(2.0))),
        "m_omega_10": float(m_omega(10.0)),
        "source_tail_10": float(source_tail(10.0)),
        "tilde_R_s_3": float(np.real(mellin_R(3.0))),
    }

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "closed_form_checks.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)

    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()