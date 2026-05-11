"""Verification utilities for wavek: forward-backward consistency checks."""

import numpy as np
import scipy.linalg
from bo.solvers.em3d_jax import make_dense_M_jax

from wavek.coordinates import bo_kx_kz_from_par_perp


def verify_root(
    k_par: float,
    k_perp: float,
    omega: complex,
    species_data: list[dict],
    lcone_data: dict,
    *,
    J: int = 8,
    N_default: int = 1,
    iem: int = 1,
    tolerance: float = 1e-3,
) -> dict:
    """Verify that (k, omega) satisfies the dispersion relation.

    Builds M(k), computes eigenvalues, and checks that omega is
    among them (|omega - closest_eigenvalue| < tolerance).

    Returns:
        dict with:
            verified: bool — whether omega is an eigenvalue at k
            omega_found: complex — the closest eigenvalue
            residual: float — |omega - omega_found|
            all_eigenvalues: list of complex (top 10 by |Im|)
    """
    kx, kz = bo_kx_kz_from_par_perp(k_par, k_perp)
    M = make_dense_M_jax(kx, kz, species_data, lcone_data,
                         J=J, N_default=N_default, iem=iem)
    M_np = np.asarray(M)
    w = scipy.linalg.eigvals(M_np)
    dists = np.abs(w - omega)
    idx_closest = int(np.argmin(dists))
    omega_found = w[idx_closest]
    residual = float(abs(omega_found - omega))

    top_10_idx = np.argsort(-np.abs(w.imag))[:10]
    top_10 = [complex(float(w[i].real), float(w[i].imag)) for i in top_10_idx]

    return {
        "verified": residual < tolerance,
        "omega": omega,
        "omega_found": complex(float(omega_found.real), float(omega_found.imag)),
        "residual": residual,
        "all_eigenvalues": top_10,
        "k_par": k_par,
        "k_perp": k_perp,
    }


def verify_forward_backward(
    k_par: float,
    k_perp: float,
    mode: str,
    species_data: list[dict],
    lcone_data: dict,
    **kwargs,
) -> dict:
    """Full forward-backward verification for a known (k, omega) pair.

    1. Forward: find the eigenvalue at k matching 'growing', 'damped',
       or 'largest_real'.
    2. Verify: ω is an eigenvalue at k (should pass trivially).
    3. Also report the eigenvalue.
    """
    from bo.solvers.em3d_jax import tracked_eigval

    kx, kz = bo_kx_kz_from_par_perp(k_par, k_perp)
    M = make_dense_M_jax(kx, kz, species_data, lcone_data, **kwargs)
    w_mode = tracked_eigval(M, mode)
    omega = complex(float(w_mode.real), float(w_mode.imag))

    result = verify_root(k_par, k_perp, omega, species_data, lcone_data, **kwargs)

    result["mode"] = mode
    result["omega_target"] = omega
    return result


def verify_grid_coverage(
    omega: complex,
    k_par_exact: float,
    k_perp_exact: float,
    species_data: list[dict],
    lcone_data: dict,
    *,
    n_k: int = 25,
    n_theta: int = 25,
    tolerance: float = 1e-3,
    **kwargs,
) -> dict:
    """Check if a log-polar grid has enough resolution near the exact root.

    Scans the grid and checks if any grid point has
    |closest_eigenvalue - omega| < tolerance.

    Returns:
        dict with:
            covered: bool — whether a grid point satisfies tolerance
            best_k_par, best_k_perp: float — best grid point
            best_score: float — min |closest_eigval - omega|^2
            exact_in_grid: bool — whether exact (k_par, k_perp) is near a grid point
            dist_to_nearest_grid: float — distance to nearest grid point
    """
    from wavek.grid import compute_k_range, make_polar_grid

    if "iem" not in kwargs:
        kwargs["iem"] = 1

    k_range = compute_k_range(species_data, abs(omega))
    ks, thetas, k_par_perp = make_polar_grid(k_range, abs(omega), n_k, n_theta)

    best_score = float("inf")
    best_kp = (0.0, 0.0)
    best_residual = float("inf")

    nearest_dist = float("inf")

    for i in range(n_k):
        for j in range(n_theta):
            kp = float(k_par_perp[i, j, 0])
            kt = float(k_par_perp[i, j, 1])
            dist = np.sqrt((kp - k_par_exact)**2 + (kt - k_perp_exact)**2)
            if dist < nearest_dist:
                nearest_dist = dist

            kx, kz = bo_kx_kz_from_par_perp(kp, kt)
            M = make_dense_M_jax(kx, kz, species_data, lcone_data, **kwargs)
            M_np = np.asarray(M)
            w = scipy.linalg.eigvals(M_np)
            dists = np.abs(w - omega)
            score = float(np.min(dists)**2)
            residual = float(np.min(dists))
            if score < best_score:
                best_score = score
                best_kp = (kp, kt)
                best_residual = residual

    covered = best_residual < tolerance

    return {
        "covered": covered,
        "best_k_par": best_kp[0],
        "best_k_perp": best_kp[1],
        "best_residual": best_residual,
        "best_score": best_score,
        "dist_to_nearest_grid_point": float(nearest_dist),
        "tolerance": tolerance,
        "omega": omega,
    }
