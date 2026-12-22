"""Discrete Mellin round trip for four admissible kernels (Table 5).

Grid: v = -ln u uniform on [0, V] with N = 800 points, V = ln(40000)
(corresponding to u in [2.5e-5, 1] and a log-grid spacing h = 0.01325).
The round trip is tested for the kernels uniform, triangular, Beta(2,2),
and the cosine hump.

Outputs:
    results/table5_mellin_roundtrip.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gfip.numerics import band_minimum_nu, discrete_mellin_roundtrip  # noqa: E402

N_POINTS = 800
V_MAX = float(np.log(40000.0))
KERNELS = ["uniform", "triangular", "beta22", "cosine_hump"]


def main() -> None:
    rows = []
    for name in KERNELS:
        res = discrete_mellin_roundtrip(name, N_POINTS, V_MAX)
        rows.append(
            {
                "kernel": name,
                "rel_l2_error": res["rel_l2_error"],
                "mass": res["mass"],
                "first_moment": res["first_moment"],
                "closed_form_min_abs_nu_on_band": band_minimum_nu(name),
            }
        )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "table5_mellin_roundtrip.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"{r['kernel']:<12s} rel L2 = {r['rel_l2_error']:.3e}  "
            f"mass = {r['mass']:.6f}  first moment = {r['first_moment']:.6f}  "
            f"min|nu| = {r['closed_form_min_abs_nu_on_band']:.3e}"
        )


if __name__ == "__main__":
    main()