"""Gradient-descent refinement of seed points to exact roots."""

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from bo.solvers.em3d_jax import eigval_by_matching, make_dense_M_jax
from wavek.core import SeedPoint


@dataclass
class RootSolution:
    k_par: float
    k_perp: float
    k_mag: float
    theta_deg: float
    omega_nearest: complex
    residual: float
    iterations: int
    converged: bool
    seed_idx: int
    seed_k_par: float
    seed_k_perp: float
    seed_score: float
    branch: str | None = None
    polarization: dict | None = None


def refine_root(
    seed: SeedPoint,
    omega_obs: complex,
    species_data: list[dict],
    lcone_data: dict,
    *,
    max_iter: int = 100,
    lr: float = 0.05,
    rtol: float = 1e-6,
    J: int = 8,
    N_default: int = 1,
    iem: int = 1,
) -> RootSolution:
    """Refine a seed point to an exact root using Adam gradient descent.

    Minimizes loss(k) = |eigval_by_matching(M(k), omega_obs) - omega_obs|^2
    over k = (k_par, k_perp), both real-valued.

    Uses jax.grad through the differentiable dispersion matrix and
    eigenvalue extraction. Hand-rolled Adam optimizer (no optax dependency).
    """
    omega_re = float(omega_obs.real)
    omega_im = float(omega_obs.imag)
    J_local = J
    N_local = N_default
    iem_local = iem
    sd_ref = species_data
    lc_ref = lcone_data

    def _loss_fn(k_arr: jnp.ndarray) -> jnp.ndarray:
        kpar = k_arr[0]
        kperp = k_arr[1]
        M = make_dense_M_jax(kpar, kperp, sd_ref, lc_ref,
                             J=J_local, N_default=N_local, iem=iem_local)
        w = eigval_by_matching(M, omega_re, omega_im)
        return jnp.abs(w - omega_obs) ** 2

    grad_fn = jax.grad(_loss_fn)

    k = jnp.array([seed.k_par, seed.k_perp], dtype=jnp.float64)
    m = jnp.zeros(2, dtype=jnp.float64)
    v = jnp.zeros(2, dtype=jnp.float64)
    beta1 = 0.9
    beta2 = 0.999
    eps_adam = 1e-8
    t = 0

    prev_loss = float("inf")
    converged = False
    stale_count = 0

    for it in range(max_iter):
        t += 1
        loss_val = float(_loss_fn(k))
        gk = np.array(grad_fn(k), dtype=np.float64)

        g = jnp.array(gk)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g**2
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        k = k - lr * m_hat / (jnp.sqrt(v_hat) + eps_adam)

        if loss_val > 0:
            rel_change = abs(loss_val - prev_loss) / loss_val
        else:
            rel_change = 0.0

        prev_loss = loss_val

        if rel_change < rtol:
            stale_count += 1
            if stale_count >= 5:
                converged = True
                break
        else:
            stale_count = 0

    final_loss = float(_loss_fn(k))
    k_par_val = float(k[0])
    k_perp_val = float(k[1])
    k_mag_val = float(jnp.sqrt(k[0]**2 + k[1]**2))
    theta_deg_val = float(jnp.degrees(jnp.arctan2(k[1], k[0])))

    if theta_deg_val < 0:
        theta_deg_val += 180.0

    M_final = make_dense_M_jax(k_par_val, k_perp_val, sd_ref, lc_ref,
                               J=J_local, N_default=N_local, iem=iem_local)
    w_final = eigval_by_matching(M_final, omega_re, omega_im)

    return RootSolution(
        k_par=k_par_val,
        k_perp=k_perp_val,
        k_mag=k_mag_val,
        theta_deg=theta_deg_val,
        omega_nearest=complex(float(w_final.real), float(w_final.imag)),
        residual=float(final_loss),
        iterations=it + 1,
        converged=converged,
        seed_idx=seed.idx_k * 10_000 + seed.idx_theta,
        seed_k_par=seed.k_par,
        seed_k_perp=seed.k_perp,
        seed_score=seed.score,
    )


def refine_all(
    seeds: list[SeedPoint],
    omega_obs: complex,
    species_data: list[dict],
    lcone_data: dict,
    **refine_kwargs: Any,
) -> list[RootSolution]:
    """Refine all seeds and deduplicate converged roots."""
    solutions = []
    for idx, seed in enumerate(seeds):
        sol = refine_root(seed, omega_obs, species_data, lcone_data,
                          **refine_kwargs)
        sol.seed_idx = idx
        solutions.append(sol)
    return _deduplicate_solutions(solutions)


def _deduplicate_solutions(
    solutions: list[RootSolution],
    k_rel_tol: float = 0.05,
    theta_deg_tol: float = 5.0,
) -> list[RootSolution]:
    """Merge solutions that collapsed to the same root."""
    kept: list[RootSolution] = []
    for sol in solutions:
        is_dup = False
        for kp in kept:
            dk = abs(sol.k_mag - kp.k_mag) / max(sol.k_mag, kp.k_mag, 1e-30)
            dtheta = abs(sol.theta_deg - kp.theta_deg)
            if dtheta > 180.0:
                dtheta = 360.0 - dtheta
            if dk < k_rel_tol and dtheta < theta_deg_tol:
                if sol.residual < kp.residual:
                    kept.remove(kp)
                    kept.append(sol)
                is_dup = True
                break
        if not is_dup:
            kept.append(sol)
    kept.sort(key=lambda s: s.residual)
    return kept
