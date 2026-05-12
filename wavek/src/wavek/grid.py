"""Automatic k-range derivation and log-polar grid generation."""

import numpy as np


def compute_k_range(plasma, omega_obs: float) -> dict:
    """Derive physically meaningful k-range from plasma parameters.

    k_min = omega / c   (electromagnetic vacuum lower bound)
    k_max = max(k_thermal, k_gyro) * 1.5

    Returns:
        dict with keys: k_min, k_max, k_thermal, k_gyro
    """
    c2 = plasma.units.c2
    c = np.sqrt(c2)
    k_min = omega_obs / c if c > 0 else omega_obs

    k_thermal = 0.0
    k_gyro = 0.0
    for sp in plasma.solver_species:
        wps = sp.plasma_frequency
        vtps = max(sp.thermal_perp, 1e-30)
        k_thermal = max(k_thermal, wps / vtps)
        if abs(sp.gyrofrequency) > 0:
            k_gyro = max(k_gyro, abs(sp.gyrofrequency) / vtps)

    k_max = max(k_thermal, k_gyro, k_min) * 1.5
    if k_max <= k_min:
        k_max = k_min * 10.0

    return {
        "k_min": float(k_min),
        "k_max": float(k_max),
        "k_thermal": float(k_thermal),
        "k_gyro": float(k_gyro),
    }


def make_polar_grid(
    k_range: dict,
    omega_obs: float,
    n_k: int = 25,
    n_theta: int = 25,
    theta_range: tuple[float, float] = (1e-6, 179.999),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate log-polar grid of candidate k vectors.

    Args:
        k_range: from compute_k_range
        omega_obs: observed frequency (rad/s)
        n_k: number of |k| grid points (log-spaced)
        n_theta: number of theta grid points (linear in degrees)
        theta_range: (min_deg, max_deg)

    Returns:
        ks: (n_k,) array — |k| values, log-spaced
        thetas: (n_theta,) array — theta values in degrees, linear
        k_par_perp: (n_k, n_theta, 2) array — [k_par, k_perp] for each grid point
    """
    k_min = max(k_range["k_min"], 1e-30)
    k_max = k_range["k_max"]

    ks = np.logspace(np.log10(k_min), np.log10(k_max), n_k)
    thetas = np.linspace(theta_range[0], theta_range[1], n_theta)

    theta_rad = np.radians(thetas)
    k_par = ks[:, None] * np.cos(theta_rad)[None, :]
    k_perp = ks[:, None] * np.sin(theta_rad)[None, :]

    k_par_perp = np.stack([k_par, k_perp], axis=-1)

    return ks, thetas, k_par_perp
