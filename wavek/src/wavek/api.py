"""Public functions for wave-vector inversion."""

from __future__ import annotations

from typing import Any

import numpy as np
from bo.core.runtime import runtime_config

from wavek.classify import classify_all
from wavek.core import scan_grid
from wavek.grid import compute_k_range
from wavek.models.observation import WaveObservation
from wavek.refine import RootSolution, refine_all


def find_k_for_observation(
    observation: WaveObservation,
    **find_k_kwargs: Any,
) -> list[dict[str, Any]]:
    """Find candidate k vectors from a public BO plasma configuration.

    Role:
        Lets WaveK depend on BO's public config object and typed derived plasma
        state instead of current solver field maps.

    Formula:
        Converts ``SimulationConfig`` to ``DerivedPlasma`` once, then scans
        k-space by minimizing |omega_model(k) - omega_observed|^2.

    Units:
        ``observation.omega`` is an angular frequency in the active BO unit
        system. The plasma config uses BO public-model units.

    Branch assumptions:
        EM3D dense JAX is the current differentiable forward model.

    Reference:
        WaveK public architecture: observation object -> candidate k vectors.
    """
    sim = runtime_config(observation.plasma)
    derived = observation.plasma.to_plasma_state().derive()
    return find_k(
        observation.omega,
        derived,
        J=sim.j_poles,
        N_default=sim.harmonics,
        iem=sim.model_id,
        **find_k_kwargs,
    )


def find_k(
    omega_obs: float | complex | list[float] | list[complex] | WaveObservation,
    plasma=None,
    *,
    n_k: int = 25,
    n_theta: int = 25,
    grid_shape: tuple[int, int] | None = None,
    k_range: dict | None = None,
    theta_range: tuple[float, float] = (1e-6, 179.999),
    refine: bool = False,
    do_classify: bool = True,
    J: int = 8,
    N_default: int = 1,
    iem: int = 1,
) -> list[dict[str, Any]]:
    """Find candidate wave vectors k for observed frequency omega.

    Args:
        omega_obs: Observed angular frequency. Single value, list, or a
            ``WaveObservation``.
        plasma: Typed ``DerivedPlasma``. Public callers usually pass a
            ``WaveObservation`` instead.
        n_k: Number of |k| grid points.
        n_theta: Number of theta grid points.
        k_range: Pre-computed k range dict, or None for auto-derivation.
        theta_range: (min_deg, max_deg) for theta search.
        refine: Enable gradient-descent refinement of seeds.
        do_classify: Enable branch classification via polarization.
        J: J-pole order for the dispersion solver.
        N_default: Number of gyro-harmonics.
        iem: EM solver mode (1=full, 2=Darwin).

    Returns:
        List of solution dicts with keys:
            k_par, k_perp, k_mag, theta_deg,
            omega_found, residual, converged,
            branch, ellipticity, handedness_sign,
            seed_k_par, seed_k_perp, seed_score
    """
    if isinstance(omega_obs, WaveObservation):
        if grid_shape is not None:
            n_k, n_theta = grid_shape
        return find_k_for_observation(
            omega_obs,
            n_k=n_k,
            n_theta=n_theta,
            k_range=k_range,
            theta_range=theta_range,
            refine=refine,
            do_classify=do_classify,
        )
    if plasma is None:
        raise TypeError("find_k requires a WaveObservation or a DerivedPlasma")
    if grid_shape is not None:
        n_k, n_theta = grid_shape

    if isinstance(omega_obs, (float, int, complex)):
        omega_list = [complex(omega_obs)]
    else:
        omega_list = [complex(w) for w in omega_obs]

    all_solutions = []

    if k_range is None:
        k_range = compute_k_range(plasma, abs(omega_list[0]))

    for w_obs in omega_list:
        _ks, _thetas, _scores, seeds = scan_grid(
            w_obs,
            plasma,
            n_k=n_k,
            n_theta=n_theta,
            k_range=k_range,
            theta_range=theta_range,
            J=J,
            N_default=N_default,
            iem=iem,
        )

        if refine and seeds:
            solutions = refine_all(
                seeds,
                w_obs,
                plasma,
                J=J,
                N_default=N_default,
                iem=iem,
            )
        else:
            solutions = [
                RootSolution(
                    k_par=seed.k_par,
                    k_perp=seed.k_perp,
                    k_mag=seed.k_mag,
                    theta_deg=seed.theta_deg,
                    omega_nearest=w_obs,
                    residual=seed.score,
                    iterations=0,
                    converged=False,
                    seed_idx=idx,
                    seed_k_par=seed.k_par,
                    seed_k_perp=seed.k_perp,
                    seed_score=seed.score,
                )
                for idx, seed in enumerate(seeds)
            ]

        if do_classify:
            classify_all(solutions, w_obs, plasma, J=J, N_default=N_default, iem=iem)

        for sol in solutions:
            pol = sol.polarization or {}
            all_solutions.append(
                {
                    "k_par": sol.k_par,
                    "k_perp": sol.k_perp,
                    "k_mag": sol.k_mag,
                    "theta_deg": sol.theta_deg,
                    "omega_found": sol.omega_nearest,
                    "residual": sol.residual,
                    "converged": sol.converged,
                    "branch": sol.branch if do_classify else None,
                    "ellipticity": pol.get("ellipticity"),
                    "handedness_sign": pol.get("handedness"),
                    "B_parallel_fraction": pol.get("B_parallel_fraction"),
                    "seed_k_par": sol.seed_k_par,
                    "seed_k_perp": sol.seed_k_perp,
                    "seed_score": sol.seed_score,
                }
            )

    all_solutions.sort(key=lambda s: s["residual"])
    return all_solutions


def find_k_from_bins(
    omega_obs: float | complex,
    vdf_bins: np.ndarray,
    energy_edges: np.ndarray,
    pitch_edges: np.ndarray,
    B0: float,
    *,
    species: dict[str, float] | None = None,
    n_components: int = 10,
    optimize: bool = False,
    **find_k_kwargs: Any,
) -> dict[str, Any]:
    """Reserved public entry for joint VDF-parameter and k inference.

    Currently a placeholder that returns empty results. Full implementation
    requires Gaussian mixture fitting + joint optimization.
    """
    return {
        "solutions": [],
        "fitted_species": [],
        "vdf_loss": float("inf"),
        "physics_loss": float("inf"),
        "status": "not_implemented",
    }
