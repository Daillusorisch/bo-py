"""Public API for wave-k inversion.

Layer 1: find_k — given omega_obs and known (species_data, lcone_data),
          find all candidate k vectors.
Layer 2: find_k_from_bins — given omega_obs and VDF bin data,
          jointly fit VDF parameters and find k (future).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from bo.config.constants import KB
from bo.core.public_models import SimulationConfig
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species

from wavek.classify import classify_all
from wavek.core import scan_grid
from wavek.grid import compute_k_range
from wavek.refine import refine_all


@dataclass(frozen=True)
class WaveObservation:
    """Observed wave frequency and plasma model for k inversion."""

    omega: complex
    plasma: SimulationConfig
    polarization: dict[str, float] | None = None


def find_k_for_observation(
    observation: WaveObservation,
    **find_k_kwargs: Any,
) -> list[dict[str, Any]]:
    """Find candidate k vectors from a public BO plasma configuration.

    Role:
        Lets WaveK depend on BO's public config object instead of requiring
        callers to manually compute legacy species/loss-cone dictionaries.

    Formula:
        Converts ``SimulationConfig`` to current BO derived species and
        loss-cone data, then delegates to existing ``find_k``.

    Units:
        ``observation.omega`` is an angular frequency in the active BO unit
        system. The plasma config uses BO public-model units.

    Branch assumptions:
        This is a compatibility layer; the existing WaveK grid/refine pipeline
        still uses legacy dictionaries internally.

    Reference:
        WaveK migration plan from direct BO internals to BO public functions.
    """
    sim = observation.plasma.to_legacy()
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    lcone_data = compute_losscone_params(
        np.array([sp["alphas"] for sp in species_data]),
        np.array([sp["Deltas"] for sp in species_data]),
        np.array([sp["Tps_SI"] for sp in species_data]),
        np.array([sp["ms_SI"] for sp in species_data]),
        np.array([sp["vdsr_SI"] for sp in species_data]),
        np.array([sp["wcs"] for sp in species_data]),
        KB,
    )
    lcone_data["lmdTab"] = (
        np.array([sp["Tzs_SI"] for sp in species_data])[np.newaxis, :]
        / lcone_data["Tpsab"]
    )
    return find_k(
        observation.omega,
        species_data,
        lcone_data,
        J=sim.J,
        N_default=sim.N,
        iem=sim.iem,
        **find_k_kwargs,
    )


def find_k(
    omega_obs: float | complex | list[float] | list[complex],
    species_data: list[dict],
    lcone_data: dict,
    *,
    n_k: int = 25,
    n_theta: int = 25,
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
        omega_obs: Observed angular frequency (rad/s). Single value or list.
        species_data: Species parameters (from bo.physics.species.compute_species).
        lcone_data: Loss-cone parameters (from bo.physics.losscone.compute_losscone_params).
        n_k: Number of |k| grid points.
        n_theta: Number of theta grid points.
        k_range: Pre-computed k range dict, or None for auto-derivation.
        theta_range: (min_deg, max_deg) for theta search.
        refine: Enable gradient-descent refinement of seeds.
        do_classify: Enable branch classification via polarization.
        J: J-pole order for the dispersion solver.
        N_default: Number of gyro-harmonics.
        iem: EM solver mode (1=full, 2=Darwin, 3=fluid).

    Returns:
        List of solution dicts with keys:
            k_par, k_perp, k_mag, theta_deg,
            omega_found, residual, converged,
            branch, ellipticity, handedness_sign,
            seed_k_par, seed_k_perp, seed_score
    """
    if isinstance(omega_obs, (float, int, complex)):
        omega_list = [complex(omega_obs)]
    else:
        omega_list = [complex(w) for w in omega_obs]

    all_solutions = []

    if k_range is None:
        k_range = compute_k_range(species_data, abs(omega_list[0]))

    for w_obs in omega_list:
        ks, thetas, scores, seeds = scan_grid(
            w_obs, species_data, lcone_data,
            n_k=n_k, n_theta=n_theta,
            k_range=k_range, theta_range=theta_range,
            J=J, N_default=N_default, iem=iem,
        )

        if refine and seeds:
            solutions = refine_all(
                seeds, w_obs, species_data, lcone_data,
                J=J, N_default=N_default, iem=iem,
            )
        else:
            from wavek.refine import RootSolution
            solutions = []
            for idx, seed in enumerate(seeds):
                solutions.append(RootSolution(
                    k_par=seed.k_par, k_perp=seed.k_perp,
                    k_mag=seed.k_mag, theta_deg=seed.theta_deg,
                    omega_nearest=w_obs,
                    residual=seed.score,
                    iterations=0, converged=False,
                    seed_idx=idx,
                    seed_k_par=seed.k_par,
                    seed_k_perp=seed.k_perp,
                    seed_score=seed.score,
                ))

        if do_classify:
            classify_all(solutions, w_obs, species_data, lcone_data,
                         J=J, N_default=N_default, iem=iem)

        for sol in solutions:
            pol = sol.polarization or {}
            all_solutions.append({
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
            })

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
    """Layer 2 API: jointly infer VDF parameters and k from binned particle data.

    Currently a placeholder — returns empty results. Full implementation
    requires Gaussian mixture fitting + joint optimization.

    Args:
        omega_obs: Observed angular frequency (rad/s).
        vdf_bins: (n_energy, n_pitch_angle) differential flux array.
        energy_edges: Energy bin edges (eV), length n_energy+1.
        pitch_edges: Pitch angle bin edges (deg), length n_pitch_angle+1.
        B0: Background magnetic field (T).
        species: Dict with 'mass' (proton mass units) and 'charge' (e units).
        n_components: Number of bi-Maxwellian components for fitting.
        optimize: If True, perform joint optimization (future).

    Returns:
        dict with keys: solutions, fitted_species, vdf_loss, physics_loss
    """
    return {
        "solutions": [],
        "fitted_species": [],
        "vdf_loss": float("inf"),
        "physics_loss": float("inf"),
        "status": "not_implemented",
    }
