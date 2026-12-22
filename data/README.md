# Data notes

This repository contains no experimental or clinical data. All numerical
inputs are synthetic and defined by the `q = 2` reference model in
`gfip/reference_model.py`:

- growth rate and division rate: `g = lambda = 1`;
- transport and diffusion coefficients: `c = D = 0`;
- steady profile and flux shape: `phi(y) = exp(-y)`, `psi(y) = y exp(-y)`;
- kernel: one of `uniform`, `triangular`, `Beta(2,2)`, `cosine_hump` on `(0, 1)`.

The only stochastic input is the complex Gaussian noise vector generated in
`scripts/run_table4_oracle_recovery.py` with NumPy seed 2026. Re-running the
script regenerates every noise realization exactly.

Generated tables live in `results/` and are described in `REPORT.md`:
`closed_form_checks.json`, `table4_oracle_recovery.csv`,
`table4_oracle_recovery_raw.csv`, and `table5_mellin_roundtrip.csv`.