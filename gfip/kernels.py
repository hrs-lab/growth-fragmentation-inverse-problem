"""Admissible self-similar fragmentation kernels on (0, 1) with q = 2.

Each kernel satisfies kappa >= 0, int_0^1 kappa(u) du = 1, and
int_0^1 u kappa(u) du = 1/2.  The Mellin symbol is
    K_kappa(s) = int_0^1 u^{s-1} kappa(u) du,
evaluated on the central line s = 2 + i t.
"""

from __future__ import annotations

import numpy as np

# Gauss-Legendre rule used for the cosine hump (integrated in v = -ln u)
_LEG_X, _LEG_W = np.polynomial.legendre.leggauss(600)
_V_MAX = 30.0
_V_NODES = 0.5 * _V_MAX * (_LEG_X + 1.0)
_V_WEIGHTS = 0.5 * _V_MAX * _LEG_W
_U_NODES = np.exp(-_V_NODES)


def uniform(u):
    return np.ones_like(np.asarray(u, dtype=float))


def triangular(u):
    u = np.asarray(u, dtype=float)
    return 4.0 * np.minimum(u, 1.0 - u)


def beta22(u):
    u = np.asarray(u, dtype=float)
    return 6.0 * u * (1.0 - u)


def cosine_hump(u):
    u = np.asarray(u, dtype=float)
    return 1.0 - (4.0 / 7.0) * np.cos(2.0 * np.pi * u)


def K_uniform(s):
    return 1.0 / s


def K_triangular(s):
    return 4.0 * (
        (0.5) ** (s + 1.0) / (s + 1.0)
        + (1.0 - 2.0 ** (-s)) / s
        - (1.0 - 2.0 ** (-(s + 1.0))) / (s + 1.0)
    )


def K_beta22(s):
    return 6.0 / ((s + 1.0) * (s + 2.0))


def K_cosine_hump(s):
    """Mellin symbol of the cosine hump on the line Re s = 2.

    K(s) = int_0^inf exp(-s v) kappa(exp(-v)) dv,  s = 2 + i t.
    """
    s = np.atleast_1d(np.asarray(s, dtype=complex))
    t = np.imag(s)
    integrand = _V_WEIGHTS * np.exp(-2.0 * _V_NODES) * cosine_hump(_U_NODES)
    return np.exp(-1j * t[:, None] * _V_NODES[None, :]) @ integrand


KERNELS = {
    "uniform": (uniform, K_uniform),
    "triangular": (triangular, K_triangular),
    "beta22": (beta22, K_beta22),
    "cosine_hump": (cosine_hump, K_cosine_hump),
}