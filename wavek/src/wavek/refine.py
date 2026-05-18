"""Gradient-descent refinement of seed points to exact roots."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from bo.backends.jax import eigval_by_matching, make_dense_em3d_matrix

from wavek.coordinates import bo_kx_kz_from_par_perp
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
    plasma,
    *,
    max_iter: int = 100,
    lr: float = 0.01,
    rtol: float = 1e-6,
    J: int = 8,
    N_default: int = 1,
    iem: int = 1,
) -> RootSolution:
    """Refine a seed point using Adam with JAX analytic gradients.

    Minimizes loss = |eigval_by_matching(M(k), omega_obs) - omega_obs|^2
    over k = (k_par, k_perp).

    Uses the custom_jvp through diffable_eigvals_dense for exact gradients.
    Seed should be close to the target so that eigval_by_matching tracks
    the correct eigenvalue index.
    """
    omega_re = float(omega_obs.real)
    omega_im = float(omega_obs.imag)
    plasma_ref = plasma
    J_local = J
    N_local = N_default
    iem_local = iem

    def _loss_fn(k_arr: jnp.ndarray) -> jnp.ndarray:
        kpar = k_arr[0]
        kperp = k_arr[1]
        kx, kz = bo_kx_kz_from_par_perp(kpar, kperp)
        M = make_dense_em3d_matrix(
            kx,
            kz,
            plasma_ref,
            J=J_local,
            N_default=N_local,
            iem=iem_local,
        )
        w = eigval_by_matching(M, omega_re, omega_im)
        return jnp.abs(w - omega_obs) ** 2

    grad_fn = jax.grad(_loss_fn)

    k_par = seed.k_par
    k_perp = seed.k_perp
    m_par, m_perp = 0.0, 0.0
    v_par, v_perp = 0.0, 0.0
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    prev_loss = float("inf")
    converged = False
    stale_count = 0
    it = 0

    for it in range(max_iter):
        k_arr = jnp.array([k_par, k_perp], dtype=jnp.float64)
        loss_val = float(_loss_fn(k_arr))
        gk = np.array(grad_fn(k_arr), dtype=np.float64)

        g_par, g_perp = float(gk[0]), float(gk[1])

        m_par = beta1 * m_par + (1.0 - beta1) * g_par
        m_perp = beta1 * m_perp + (1.0 - beta1) * g_perp
        v_par = beta2 * v_par + (1.0 - beta2) * g_par**2
        v_perp = beta2 * v_perp + (1.0 - beta2) * g_perp**2

        t_eff = it + 1
        m_hat_par = m_par / (1.0 - beta1**t_eff)
        m_hat_perp = m_perp / (1.0 - beta1**t_eff)
        v_hat_par = v_par / (1.0 - beta2**t_eff)
        v_hat_perp = v_perp / (1.0 - beta2**t_eff)

        k_par -= lr * m_hat_par / (np.sqrt(v_hat_par) + eps_adam)
        k_perp -= lr * m_hat_perp / (np.sqrt(v_hat_perp) + eps_adam)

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

    k_mag_val = float(np.sqrt(k_par**2 + k_perp**2))
    theta_deg_val = float(np.degrees(np.arctan2(k_perp, k_par)))
    if theta_deg_val < 0:
        theta_deg_val += 180.0

    kx_final, kz_final = bo_kx_kz_from_par_perp(k_par, k_perp)
    M_final = make_dense_em3d_matrix(
        kx_final,
        kz_final,
        plasma,
        J=J_local,
        N_default=N_local,
        iem=iem_local,
    )
    w_final = eigval_by_matching(M_final, omega_re, omega_im)
    eig_residual = float(jnp.abs(w_final - omega_obs) ** 2)

    return RootSolution(
        k_par=k_par,
        k_perp=k_perp,
        k_mag=k_mag_val,
        theta_deg=theta_deg_val,
        omega_nearest=complex(float(w_final.real), float(w_final.imag)),
        residual=eig_residual,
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
    plasma,
    **refine_kwargs: Any,
) -> list[RootSolution]:
    """Refine all seeds and deduplicate converged roots."""
    solutions = []
    for idx, seed in enumerate(seeds):
        sol = refine_root(seed, omega_obs, plasma, **refine_kwargs)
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
