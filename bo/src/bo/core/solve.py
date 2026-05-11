"""Public single-point solve helpers."""

from __future__ import annotations

from bo.core.public_models import SimulationConfig
from bo.core.runtime import RuntimeConfig, runtime_config
from bo.physics.fluid import compute_fluid_params
from bo.solvers.base import _solve_eigenvalues
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix


def solve_at(config: SimulationConfig, *, kx: float, kz: float) -> dict:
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
        The public ``SimulationConfig`` provides the typed plasma derivation.
        A legacy scan config is still produced internally because the verified
        matrix builders have not been replaced yet. JAX dense solving is not
        used by this compatibility helper.

    Reference:
        Current ``bo.simulation.run_simulation`` setup and ``bo.solvers.base``.
    """
    sim = runtime_config(config)
    derived = config.to_plasma_state().derive()
    species_data = list(derived.legacy_species)
    lcone_data = derived.losscone_state.legacy
    norm = {
        "wn": derived.normalization.frequency,
        "kn": derived.normalization.wavenumber,
    }
    matrix, mass_matrix = _build_matrix(sim, species_data, lcone_data, kx, kz)
    nn = matrix.shape[0]
    nw = nn if sim.sparse_mode == 0 else min(nn, 10)
    omega = _solve_eigenvalues(
        matrix,
        mass_matrix,
        sim.sparse_mode,
        nw,
        sim.initial_guess * norm["wn"],
        sim.model_id,
        nn,
    )

    return {
        "omega": omega,
        "matrix_shape": matrix.shape,
        "normalization": norm,
        "kx": kx,
        "kz": kz,
    }


def _build_matrix(
    sim: RuntimeConfig,
    species_data: list[dict],
    lcone_data: dict,
    kx: float,
    kz: float,
) -> tuple:
    """Build the solver matrix for one legacy simulation mode."""
    if sim.model_id in (1, 2):
        return build_em3d_matrix(
            kx,
            kz,
            species_data,
            lcone_data,
            J=sim.j_poles,
            N_default=sim.harmonics,
            iem=sim.model_id,
            imethod=sim.method,
        )
    if sim.model_id == 0:
        return build_es3d_matrix(
            kx,
            kz,
            species_data,
            lcone_data,
            J=sim.j_poles,
            N_default=sim.harmonics,
        )
    if sim.model_id == 3:
        fluid_data = compute_fluid_params(
            species_data,
            sim.gamma_parallel,
            sim.gamma_perp,
        )
        return build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)
    raise ValueError(f"Unknown model_id={sim.model_id}")
