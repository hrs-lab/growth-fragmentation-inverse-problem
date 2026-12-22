"""Numerical estimators and discrete Mellin inversion for the reference model."""

from __future__ import annotations

import numpy as np

from .kernels import KERNELS
from .reference_model import gamma_c, mellin_R, tilde_nu_uniform


def l2_weighted(err: np.ndarray, dt: float) -> float:
    """L^2(dt / 2 pi) norm of a sampled function on a uniform t-grid."""
    return float(np.sqrt(np.sum(np.abs(err) ** 2) * dt / (2.0 * np.pi)))


def spectral_cutoff_estimate(nu_noisy: np.ndarray, tilde_R: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Spectral cutoff estimator of K_kappa on a Mellin grid (eq. 6.9 of the manuscript).

    K^{Omega}(2 + i t) = (1/2) (1 + tilde{R} / tilde{nu}_d) for |t| <= Omega, and 0 otherwise.
    """
    Kest = np.zeros_like(nu_noisy, dtype=complex)
    Kest[band] = 0.5 * (1.0 + tilde_R[band] / nu_noisy[band])
    return Kest


def tikhonov_estimate(nu_noisy: np.ndarray, tilde_R: np.ndarray, alpha: float) -> np.ndarray:
    """Nonlinear Tikhonov estimator (eq. 6.12 of the manuscript)."""
    abs2 = np.abs(nu_noisy) ** 2
    return (2.0 * abs2 + 2.0 * np.conj(nu_noisy) * tilde_R) / (4.0 * abs2 + alpha)


def make_mellin_grid(n_points: int = 512, t_max: float = 128.0):
    """Uniform symmetric Mellin grid t in [-t_max, t_max] and the reference data on it."""
    t = np.linspace(-t_max, t_max, n_points)
    dt = float(t[1] - t[0])
    s = 2.0 + 1j * t
    nu = tilde_nu_uniform(s)
    tilde_R = mellin_R(s)
    K = 1.0 / s
    return t, dt, nu, tilde_R, K


def complex_gaussian_noise(rng: np.random.Generator, n_points: int, delta: float, dt: float) -> np.ndarray:
    """Complex Gaussian vector normalised by sum_j |eps_j|^2 dt = delta^2."""
    g = (rng.normal(size=n_points) + 1j * rng.normal(size=n_points)) / np.sqrt(2.0)
    return delta * g / np.sqrt(np.sum(np.abs(g) ** 2) * dt)


def discrete_mellin_roundtrip(kernel_name: str, n_points: int = 800, v_max: float = 8.5):
    """Discrete Mellin round trip for one admissible kernel.

    The kernel is sampled on the logarithmic grid u_j = exp(-v_j), v_j = j h,
    h = v_max / n_points.  With f(v) = exp(-2 v) kappa(exp(-v)), the Mellin
    symbol on the line Re s = 2 is the Fourier transform of f:
        K_kappa(2 + i t) = int_0^inf f(v) exp(-i t v) dv .
    The flux is generated from the discrete symbol through
        (2 K - 1) tilde_nu = tilde_R,
    and the kernel is reconstructed from the identity
        K_rec = (1/2) (1 + tilde_R / tilde_nu).
    The zero frequency is fixed by the mean constraint int_0^1 u kappa du = 1/2,
    which in the discrete transform is the grid value of K at t = 0.
    """
    kappa, _ = KERNELS[kernel_name]
    h = v_max / n_points
    v = np.arange(n_points) * h
    u = np.exp(-v)

    f = np.exp(-2.0 * v) * kappa(u)
    K = np.fft.fft(f) * h
    t = 2.0 * np.pi * np.fft.fftfreq(n_points, d=h)
    s = 2.0 + 1j * t
    tilde_R = mellin_R(s)

    tilde_nu = np.empty_like(K)
    tilde_nu[0] = 0.0
    tilde_nu[1:] = tilde_R[1:] / (2.0 * K[1:] - 1.0)

    K_rec = np.empty_like(K)
    K_rec[0] = K[0]
    K_rec[1:] = 0.5 * (1.0 + tilde_R[1:] / tilde_nu[1:])

    f_rec = np.fft.ifft(K_rec) / h
    kappa_rec = np.real(np.exp(2.0 * v) * f_rec)
    kappa_true = kappa(u)

    weight = np.exp(-v)
    rel_l2 = float(
        np.sqrt(h * np.sum(weight * (kappa_rec - kappa_true) ** 2)
                / (h * np.sum(weight * kappa_true ** 2)))
    )

    u_asc = u[::-1]
    k_asc = kappa_rec[::-1]
    mass = float(np.trapezoid(k_asc, u_asc))
    first_moment = float(np.trapezoid(u_asc * k_asc, u_asc))

    band = (np.abs(t) <= 6.3 + 1e-9) & (np.abs(t) > 1e-9)
    grid_min_nu = float(np.min(np.abs(tilde_nu[band])))

    return {
        "kernel": kernel_name,
        "rel_l2_error": rel_l2,
        "mass": mass,
        "first_moment": first_moment,
        "grid_min_abs_nu": grid_min_nu,
        "u": u,
        "kappa_rec": kappa_rec,
        "t": t,
        "tilde_nu": tilde_nu,
    }


def band_minimum_nu(kernel_name: str, t_max: float = 6.3, n_points: int = 6301) -> float:
    """Closed-form minimum of |tilde_nu_kappa(2 + i t)| on |t| <= t_max."""
    _, K = KERNELS[kernel_name]
    t = np.linspace(1e-6, t_max, n_points)
    s = 2.0 + 1j * t
    nu = mellin_R(s) / (2.0 * K(s) - 1.0)
    return float(np.min(np.abs(nu)))