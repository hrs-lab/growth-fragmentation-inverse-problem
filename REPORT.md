# Numerical report

This report summarizes the computations reproduced by the repository and the
resulting numbers. It is a companion to the manuscript and does not replace the
proofs given there.

## 1. Model and observation

We consider the `q = 2` reference model with `g = lambda = 1`, `c = D = 0`:

\[
\phi(y) = e^{-y}, \qquad \psi(y) = y e^{-y}, \qquad R(y) = (2-y) e^{-y}.
\]

The observation is the division-event flux `nu = b phi`. On the Mellin line
`s = 2 + i t` the reference flux is

\[
\widetilde\nu(2+it) = \Gamma(3+it),
\qquad
\widetilde R(2+it) = -i t\, \Gamma(2+it),
\qquad
K_\kappa(2+it) = \int_0^1 u^{2+it-1}\kappa(u)\,\mathrm du .
\]

For the uniform kernel `kappa = 1`, `K(2+it) = 1/(2+it)` and
`widetilde R = (2K - 1) widetilde nu`, which gives the exact identity used by
the estimators:

\[
K_\kappa(2+it) = \frac{1}{2}\left(1 + \frac{\widetilde R(2+it)}{\widetilde\nu(2+it)}\right).
\]

## 2. Closed-form checks

`scripts/run_closed_form_checks.py` evaluates the following quantities in
40-digit arithmetic with `mpmath` (results in `results/closed_form_checks.json`):

| Quantity | Value |
| --- | --- |
| Plancherel isometry, `||e^{-y}||^2` | `0.375`, relative error `0.0` |
| Window ratio `rho_[1,3] = ||delta nu||_{[1,3]} / ||delta nu||_R` | `0.502271` |
| `rho_[1,3]^2` | `0.252276` |
| Lattice threshold `P_c = ln 2 / 2` | `0.346574` |
| Lattice spacing threshold `h_c = 4 pi / ln 2` | `18.12944` |
| `C(Omega) / C_asym(Omega)` at `Omega = 20` | `0.988864` |
| `m_Omega / m_asym(Omega)` at `Omega = 20` | `1.006243` |
| Tail ratio at `Omega = 20` | `0.998342` |
| `tilde nu_un(2) - tilde nu_Beta(2)` | `0.285714` |
| `tilde nu_un(3) - tilde nu_Beta(3)` | `1.000000` |

All six oracle damping values `alpha*` in the recovery experiment lie inside
the interval `[4|Gamma(3+i(t*-0.005))|^2, 4|Gamma(3+i(t*+0.005))|^2]`.

The band minima of `|tilde nu|` over `|t| <= 6.3`, computed from the closed
forms, are

| Kernel | `min_{|t|<=6.3} |tilde nu(2+it)|` |
| --- | --- |
| uniform | `1.3363e-2` |
| triangular | `1.0891e-2` |
| Beta(2,2) | `1.1179e-2` |
| cosine hump | `1.1574e-2` |

## 3. Oracle-parameter recovery

`scripts/run_table4_oracle_recovery.py` uses `N = 512` Mellin points on
`t in [-128, 128]`, additive complex Gaussian noise normalized by
`sum_j |eps_j|^2 dt = delta^2`, and eight seeds (`numpy.random.default_rng(2026)`).
For each realization, `Omega` is selected on `[2, 16]` with step `0.5` and `t*`
on `[2, 15]` with step `0.02` to minimize the respective error. The estimators are

\[
\widetilde K^{(\Omega)} = \frac{1}{2}\left(1 + \frac{\widetilde R}{\widetilde\nu_d}\right)\mathbf 1_{\{|t|\le\Omega\}},
\qquad
\widetilde K^{(\alpha)} = \frac{2|\widetilde\nu_d|^2 + 2\overline{\widetilde\nu_d}\,\widetilde R}{4|\widetilde\nu_d|^2 + \alpha},
\quad \alpha = 4|\Gamma(3+it_*)|^2 .
\]

Eight-seed means (standard error of the mean divided by `sqrt(8)` in parentheses):

| `delta` | `Omega*` | cutoff error | `t*` | Tikhonov error |
| --- | --- | --- | --- | --- |
| `3e-1` | `5.25` | `2.440(12)e-1` | `4.12` | `2.600(6)e-1` |
| `1e-1` | `6.25` | `2.236(12)e-1` | `5.05` | `2.359(7)e-1` |
| `1e-2` | `7.81` | `1.990(13)e-1` | `6.86` | `2.040(5)e-1` |
| `1e-3` | `9.62` | `1.7856(53)e-1` | `8.61` | `1.820(3)e-1` |
| `1e-4` | `11.19` | `1.637(5)e-1` | `10.32` | `1.657(2)e-1` |
| `1e-5` | `12.62` | `1.519(4)e-1` | `11.94` | `1.535(2)e-1` |

The errors decrease slowly with `delta` and track the predicted
`(log(1/delta))^{-1/2}` behavior; the bandwidths and damping parameters grow
logarithmically, consistent with the severe conditioning of the inverse
problem. The per-seed values are in `results/table4_oracle_recovery_raw.csv`.

## 4. Discrete Mellin round trip

`scripts/run_table5_mellin_roundtrip.py` uses the `N = 800` log grid
`v = -ln u in [0, ln(40000)]` and reconstructs the kernel from the identity
`K = (1/2)(1 + R/nu)`, with the zero frequency fixed by `K(2) = 1/2`:

| Kernel | relative `L^2` error | `int kappa_rec` | `int u kappa_rec` |
| --- | --- | --- | --- |
| uniform | `7.09e-10` | `0.999975` | `0.500000` |
| triangular | `9.18e-10` | `0.999961` | `0.499951` |
| Beta(2,2) | `7.95e-10` | `0.999942` | `0.499927` |
| cosine hump | `7.54e-10` | `1.000006` | `0.500008` |

The round-trip accuracy is limited by the discrete Mellin sampling; decreasing
the lower cutoff `u_min` (equivalently increasing the grid range `V`) gives
errors in the `1e-11` range, while `V = ln(40000)` gives the values above.
Mass and first moment are computed by trapezoidal quadrature on `u`.

## 5. Scope and limitations

- All inputs are synthetic; no experimental or clinical data are analyzed.
- The noise sample is discrete complex Gaussian on the Mellin line and is not a
  sample from the Hardy-strip noise class; the recovery experiment illustrates
  the conditioning mechanism and the logarithmic scaling rather than verifying
  the asymptotic theorems.
- The oracle bandwidth and damping parameter are chosen per realization; the
  experiment is not an adaptive rule.
- The computations check the discrete formulas and qualitative scaling, not the
  hypotheses of the deterministic error bounds.

## 6. Reproducibility

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

The environment used to produce the checked-in results: Python 3.12, NumPy,
SciPy, mpmath on a 64-bit system. Runtime is below one minute on a laptop.