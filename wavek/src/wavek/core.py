"""Coarse grid scan over (k_par, k_perp) and seed point detection."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from bo.backends.jax import eigval_by_matching, make_dense_em3d_matrix

from wavek.coordinates import bo_kx_kz_from_par_perp
from wavek.grid import compute_k_range, make_polar_grid


@dataclass
class SeedPoint:
    k_par: float
    k_perp: float
    k_mag: float
    theta_deg: float
    score: float
    idx_k: int
    idx_theta: int


def scan_grid(
    omega_obs: complex,
    plasma,
    *,
    n_k: int = 25,
    n_theta: int = 25,
    k_range: dict | None = None,
    theta_range: tuple[float, float] = (1e-6, 179.999),
    J: int = 8,
    N_default: int = 1,
    iem: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[SeedPoint]]:
    """Scan log-polar grid for eigenmode matches to omega_obs.

    For each (k_par, k_perp) point, builds M(k) and finds the eigenvalue
    closest to omega_obs. Score = |lambda_nearest - omega_obs|^2.
    Local minima in the score landscape become seed points.

    Returns:
        ks: (n_k,) array of |k| values
        thetas: (n_theta,) array of theta values (degrees)
        scores: (n_k, n_theta) array of |lambda - omega_obs|^2
        seeds: list of SeedPoint local minima
    """
    if k_range is None:
        k_range = compute_k_range(plasma, abs(omega_obs))

    ks, thetas, k_par_perp = make_polar_grid(
        k_range, abs(omega_obs), n_k, n_theta, theta_range
    )

    scores = np.full((n_k, n_theta), np.inf)

    omega_re = float(omega_obs.real)
    omega_im = float(omega_obs.imag)

    for i in range(n_k):
        for j in range(n_theta):
            kpar = float(k_par_perp[i, j, 0])
            kperp = float(k_par_perp[i, j, 1])
            kx, kz = bo_kx_kz_from_par_perp(kpar, kperp)

            M = make_dense_em3d_matrix(
                kx,
                kz,
                plasma,
                J=J,
                N_default=N_default,
                iem=iem,
            )
            w = eigval_by_matching(M, omega_re, omega_im)
            scores[i, j] = float(jnp.abs(w - omega_obs) ** 2)

    seeds = _detect_seeds(scores, ks, thetas, k_par_perp)

    return ks, thetas, scores, seeds


def _detect_seeds(
    scores: np.ndarray,
    ks: np.ndarray,
    thetas: np.ndarray,
    k_par_perp: np.ndarray,
) -> list[SeedPoint]:
    """Find local minima in score landscape via 3x3 neighborhood."""
    n_k, n_theta = scores.shape
    if n_k < 3 or n_theta < 3:
        return []

    score_threshold = np.median(scores[scores < np.inf]) * 0.05
    candidates: list[SeedPoint] = []

    for i in range(1, n_k - 1):
        for j in range(1, n_theta - 1):
            center = scores[i, j]
            neighbors = scores[i - 1 : i + 2, j - 1 : j + 2]
            if center <= neighbors.min() and center < score_threshold:
                candidates.append(
                    SeedPoint(
                        k_par=float(k_par_perp[i, j, 0]),
                        k_perp=float(k_par_perp[i, j, 1]),
                        k_mag=float(ks[i]),
                        theta_deg=float(thetas[j]),
                        score=float(center),
                        idx_k=i,
                        idx_theta=j,
                    )
                )

    candidates.sort(key=lambda s: s.score)
    seeds = _deduplicate_seeds(candidates, ks, thetas)
    return seeds


def _deduplicate_seeds(
    candidates: list[SeedPoint],
    ks: np.ndarray,
    thetas: np.ndarray,
    k_rel_tol: float = 0.1,
    theta_deg_tol: float = 15.0,
) -> list[SeedPoint]:
    """Remove duplicate seeds that are too close in (|k|, theta)."""
    kept: list[SeedPoint] = []
    for c in candidates:
        is_dup = False
        for kp in kept:
            dk = abs(c.k_mag - kp.k_mag) / max(c.k_mag, kp.k_mag, 1e-30)
            dtheta = abs(c.theta_deg - kp.theta_deg)
            if dtheta > 180.0:
                dtheta = 360.0 - dtheta
            if dk < k_rel_tol and dtheta < theta_deg_tol:
                is_dup = True
                break
        if not is_dup:
            kept.append(c)
    return kept
