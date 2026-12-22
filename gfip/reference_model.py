"""Closed-form quantities for the q = 2 reference model.

Model data (Section 2 and Section 6.2 of the manuscript):
    g = lambda = 1, c = D = 0, q = 2,
    phi(y) = exp(-y),  psi(y) = y exp(-y),  R(y) = (2 - y) exp(-y).
For the uniform kernel kappa = 1 on (0, 1):
    K_kappa(s) = 1/s,
    tilde{nu}(2 + i t) = Gamma(3 + i t),
    tilde{R}(2 + i t) = (2 - s) Gamma(s) = -i t Gamma(2 + i t).
"""

from __future__ import annotations

import numpy as np
from scipy.special import loggamma

Q = 2


def gamma_c(z):
    """Complex gamma function evaluated through log-gamma (stable at large |Im z|)."""
    return np.exp(loggamma(z))


def phi(y):
    return np.exp(-y)


def psi(y):
    return y * np.exp(-y)


def R_field(y):
    return (2.0 - y) * np.exp(-y)


def mellin_R(s):
    """Mellin transform of R(y) = (2 - y) exp(-y): tilde{R}(s) = (2 - s) Gamma(s)."""
    return (2.0 - s) * gamma_c(s)


def mellin_psi(s):
    """Mellin transform of psi(y) = y exp(-y): tilde{psi}(s) = Gamma(s + 1)."""
    return gamma_c(s + 1.0)


def mellin_phi(s):
    return gamma_c(s)


def K_uniform(s):
    """Mellin transform K_kappa(s) = int_0^1 u^{s-1} kappa(u) du for kappa = 1."""
    return 1.0 / s


def tilde_nu_uniform(s):
    """Division-event flux on the central line: tilde{nu}(2 + i t) = Gamma(3 + i t)."""
    return gamma_c(s + 1.0)


def sharp_band_constant(t):
    """C(Omega) density: (1/2) |tilde{R}(2+it)| / |tilde{nu}(2+it)|^2."""
    s = 2.0 + 1j * np.asarray(t)
    return 0.5 * np.abs(mellin_R(s)) / np.abs(tilde_nu_uniform(s)) ** 2


def m_omega(omega):
    """m_Omega = inf_{|t| <= Omega} |tilde{nu}(2+it)| for the reference model."""
    return np.abs(gamma_c(3.0 + 1j * omega))


def source_tail(omega):
    """L^2(dt / 2 pi) norm of K_uniform(2 + i .) on |t| > Omega."""
    return np.sqrt(
        (1.0 / (2.0 * np.pi)) * 2.0 * np.arctan(2.0 / omega) / 2.0
    )