"""Public single-point solve helpers."""

from __future__ import annotations

from bo.core.public_models import SimulationConfig, SolverConfig
from bo.core.runtime import RuntimeConfig, runtime_config
from bo.core.semantics import em3d_formulation_for_model
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix


def solve_at(
    plasma,
    k,
    model=None,
    eigensolver=None,
    options=None,
):
    """Solve one BO dispersion matrix at a concrete wave vector.

    Role:
        Exposes the core solver without requiring a parameter scan or TOML file.
        The public signature receives typed plasma state and a named
        ``WaveVector``.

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
        JAX dense solving is not used by this helper; it builds the selected
        sparse operator and delegates to the configured eigensolver.

    Reference:
        Current ``bo.simulation.run_simulation`` setup and ``bo.solvers.base``.
    """
    from bo.dispersion import DispersionOperator
    from bo.eigensolve import ScipyEigenSolver

    derived = plasma.derive() if hasattr(plasma, "derive") else plasma
    if model is not None:
        operator = model.build_operator(derived, k)
    else:
        config = SimulationConfig(
            B0=derived.B0,
            species=tuple(item.base for item in derived.species),
            solver=SolverConfig(model="em3d"),
            output_level=0,
            units=derived.units,
            normalization_mode=derived.normalization.mode,
            ion_species_indices=derived.normalization.ion_species_indices,
        )
        sim = runtime_config(config)
        matrix, mass_matrix = build_solver_matrix(sim, derived, k.kx, k.kz)
        operator = DispersionOperator(
            matrix=matrix,
            mass_matrix=mass_matrix,
            model_name="em3d",
            backend_name="numpy",
            config=config,
        )
    solver = eigensolver or ScipyEigenSolver(options)
    return solver.solve(operator)


def build_solver_matrix(
    sim: RuntimeConfig,
    plasma,
    kx: float,
    kz: float,
) -> tuple:
    """Build the solver matrix for one runtime mode from typed plasma."""
    if sim.model in ("em3d", "darwin"):
        return build_em3d_matrix(
            kx,
            kz,
            plasma,
            J=sim.j_poles,
            N_default=sim.harmonics,
            formulation=em3d_formulation_for_model(sim.model),
            assembly_method=sim.assembly_method,
        )
    if sim.model == "es3d":
        return build_es3d_matrix(
            kx,
            kz,
            plasma,
            J=sim.j_poles,
            N_default=sim.harmonics,
        )
    if sim.model == "fluid":
        return build_fluid_matrix(
            kx,
            kz,
            plasma,
            sim.B0,
            sim.gamma_parallel,
            sim.gamma_perp,
        )
    raise ValueError(f"Unknown solver model: {sim.model}")
