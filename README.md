# Growth–fragmentation inverse problem

Companion code and numerical results for the manuscript

> Rongsheng Huang, *Inverse problem for division mechanisms in growth–fragmentation equations: observation thresholds, stability, and logarithmic rates*.

The repository provides a self-contained reference implementation of the closed-form quantities, the spectral cutoff and nonlinear Tikhonov estimators, and the discrete Mellin inversion used in the numerical section of the manuscript.

## Overview

The model is a size-structured growth–fragmentation equation with division rate `b(y)` and self-similar fragmentation kernel `kappa(u)`. The observation is the division-event flux

\[
\nu(y) = b(y)\,\phi(y),
\]

where `phi` is a normalized steady profile. On the Mellin side (`s = 2 + i t`) the flux and kernel are linked through

\[
\widetilde\nu(s) = \frac{\widetilde R(s)}{2K_\kappa(s)-1},
\qquad
K_\kappa(s) = \int_0^1 u^{s-1}\kappa(u)\,\mathrm du .
\]

The code implements the `q = 2` reference model `g = lambda = 1`, `c = D = 0` with

\[
\phi(y)=e^{-y},\qquad \psi(y)=y e^{-y},\qquad R(y)=(2-y)e^{-y},
\]

and the uniform kernel `kappa = 1` as the primary test case, together with three further admissible kernels (triangular, Beta(2,2), cosine hump).

## Repository layout

| Path | Description |
| --- | --- |
| `gfip/reference_model.py` | Closed-form `q = 2` reference model, Mellin transforms, sharp band constant |
| `gfip/kernels.py` | Admissible kernels and their Mellin symbols |
| `gfip/numerics.py` | Mellin grid, spectral cutoff, nonlinear Tikhonov, discrete Mellin round trip |
| `scripts/run_closed_form_checks.py` | High-precision checks of closed-form identities and asymptotic constants |
| `scripts/run_table4_oracle_recovery.py` | Oracle-parameter recovery experiment (8 seeds, six noise levels) |
| `scripts/run_table5_mellin_roundtrip.py` | Discrete Mellin round trip for four kernels |
| `scripts/run_all.py` | Runs the three scripts in sequence |
| `results/` | Generated CSV and JSON files |
| `data/` | Notes on the synthetic inputs (no biological data are used) |

## Requirements

Python 3.9 or newer, with

```text
numpy>=1.24
scipy>=1.10
mpmath>=1.3
```

Install with `pip install -r requirements.txt`.

## Quick start

```bash
python scripts/run_all.py
```

or run the experiments separately:

```bash
python scripts/run_closed_form_checks.py
python scripts/run_table4_oracle_recovery.py
python scripts/run_table5_mellin_roundtrip.py
```

All scripts are deterministic (the Monte Carlo experiment uses NumPy seed 2026) and write their output to `results/`.

## Generated outputs

- `results/closed_form_checks.json` — Plancherel isometry, window ratio `rho_[1,3]`, lattice thresholds `P_c`, `h_c`, asymptotic ratios, moment differences, consistency of `alpha* = 4|Gamma(3+i t*)|^2`, and band minima of `|tilde nu|`.
- `results/table4_oracle_recovery.csv` — 8-seed means and standard errors of the oracle bandwidth `Omega*`, cutoff error, oracle parameter `t*`, damping `alpha*`, and Tikhonov error at noise levels `delta = 0.3, 0.1, 10^-2, 10^-3, 10^-4, 10^-5`.
- `results/table4_oracle_recovery_raw.csv` — the 48 realization-level rows behind the summary table.
- `results/table5_mellin_roundtrip.csv` — relative `L^2` error, mass, first moment, and closed-form band minimum for each kernel.

## Notes

- All experiments use synthetic data; no biological or patient data are involved.
- Errors are measured in the `L^2(dt / 2 pi)` norm on the Mellin line.
- The discrete Mellin round trip uses `N = 800` points on `v = -ln u` in `[0, ln(40000)]`; the relative error depends on the lower cutoff and is reported as computed.
- The Monte Carlo experiment uses additive complex Gaussian noise on the `N = 512` Mellin grid with `sum_j |eps_j|^2 dt = delta^2`, matching the protocol described in the manuscript.

## Citation

If you use this code, please cite the manuscript and the repository (see `CITATION.cff`).

## License

MIT License; see `LICENSE`.

## Contact

Rongsheng Huang, School of Science, Jimei University, Xiamen 361021, China — hrs@jmu.edu.cn