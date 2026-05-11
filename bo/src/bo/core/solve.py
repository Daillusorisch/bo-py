"""Public single-point solve helpers."""

from __future__ import annotations

import numpy as np

from bo.config.constants import KB
from bo.config.normalize import compute_normalization
from bo.config.params import SimulationParams
from bo.core.public_models import SimulationConfig
from bo.physics.fluid import compute_fluid_params
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species
from bo.solvers.base import _solve_eigenvalues
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix


def solve_at(config: SimulationParams | SimulationConfig, *, kx: float, kz: float) -> dict:
    """Solve one BO dispersion matrix at a concrete wave vector.

    Role:
        Exposes the core solver without requiring a parameter scan or TOML file.
        This is a compatibility facade over the current verified matrix builders.

    Formula:
        Builds M(kx,kz), optionally MB(kx,kz) for Darwin, then solves
            omega X = M X
        or
            omega MB X = M X.

    Units:
        ``kx`` and ``kz`` are physical wavenumbers in the active BO unit system.
        Returned ``omega`` values are in angular-frequency units of that system.

    Branch assumptions:
        Public ``SimulationConfig`` is converted to legacy ``SimulationParams``
        before solving. JAX dense solving is not used by this compatibility
        helper yet.

    Reference:
        Current ``bo.simulation.run_simulation`` setup and ``bo.solvers.base``.
    """
    sim = config.to_legacy() if isinstance(config, SimulationConfig) else config
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(
        species_data,
        sim.norm_mode,
        ion_species_indices=sim.ion_species_indices,
    )

    lcone_data = _compute_losscone_data(species_data)
    matrix, mass_matrix = _build_matrix(sim, species_data, lcone_data, kx, kz)
    nn = matrix.shape[0]
    nw = nn if sim.sp == 0 else min(nn, 10)
    omega = _solve_eigenvalues(
        matrix,
        mass_matrix,
        sim.sp,
        nw,
        sim.wg0 * norm["wn"],
        sim.iem,
        nn,
    )

    return {
        "omega": omega,
        "matrix_shape": matrix.shape,
        "normalization": norm,
        "kx": kx,
        "kz": kz,
    }


def _compute_losscone_data(species_data: list[dict]) -> dict:
    """Compute loss-cone data in the same form used by the legacy solvers."""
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
    return lcone_data


def _build_matrix(
    sim: SimulationParams,
    species_data: list[dict],
    lcone_data: dict,
    kx: float,
    kz: float,
) -> tuple:
    """Build the solver matrix for one legacy simulation mode."""
    if sim.iem in (1, 2):
        return build_em3d_matrix(
            kx,
            kz,
            species_data,
            lcone_data,
            J=sim.J,
            N_default=sim.N,
            iem=sim.iem,
            imethod=sim.imethod,
        )
    if sim.iem == 0:
        return build_es3d_matrix(
            kx,
            kz,
            species_data,
            lcone_data,
            J=sim.J,
            N_default=sim.N,
        )
    if sim.iem == 3:
        fluid_data = compute_fluid_params(
            species_data,
            sim.gamma0_para,
            sim.gamma0_perp,
        )
        return build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)
    raise ValueError(f"Unknown iem={sim.iem}")
