"""Public dispersion model wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from bo.core.public_models import SimulationConfig
from bo.core.runtime import runtime_config
from bo.core.solve import _build_matrix
from bo.core.wave import WaveVector


@dataclass(frozen=True)
class DispersionOperator:
    """A built dispersion matrix and its metadata."""

    matrix: object
    mass_matrix: object | None
    model_name: str
    backend_name: str
    config: SimulationConfig


class _LegacyModel:
    """Compatibility wrapper for current BO matrix builders."""

    name = "legacy"

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def build_operator(self, k: WaveVector) -> DispersionOperator:
        """Build the operator at one wave vector."""
        sim = runtime_config(self.config)
        derived = self.config.to_plasma_state().derive()
        species_data = list(derived.legacy_species)
        lcone_data = derived.losscone_state.legacy
        matrix, mass_matrix = self._build_matrix(sim, species_data, lcone_data, k)
        return DispersionOperator(
            matrix=matrix,
            mass_matrix=mass_matrix,
            model_name=self.name,
            backend_name=self.config.solver.backend,
            config=self.config,
        )

    def _build_matrix(self, sim, species_data, lcone_data, k: WaveVector):
        """Build the compatibility matrix for this model."""
        return _build_matrix(sim, species_data, lcone_data, k.kx, k.kz)


class EM3DModel(_LegacyModel):
    """Compatibility wrapper for the current EM3D/Darwin matrix builder."""

    name = "em3d"

    def _build_matrix(self, sim, species_data, lcone_data, k: WaveVector):
        """Build EM3D using the requested matrix backend.

        Role:
            Selects NumPy/SciPy or JAX arithmetic for EM3D assembly while
            keeping the public model interface stable.

        Formula:
            Both builders assemble the same first-order dispersion operator
            M(kx,kz). The JAX branch uses the shared EM3D tensor formulas and
            JAX Bessel path before returning a SciPy sparse matrix for solving.

        Units:
            ``kx`` and ``kz`` are physical wavenumbers in the active BO unit
            system; all species/loss-cone arrays are already derived in that
            same system.

        Branch assumptions:
            JAX backend is implemented for EM3D/Darwin only. ES3D and fluid
            remain NumPy compatibility wrappers until their JAX matrix builders
            exist.

        Reference:
            ``bo.solvers.em3d.build_em3d_matrix`` and
            ``bo.solvers.em3d_jax.build_em3d_matrix_jax``.
        """
        if sim.model_id in (1, 2) and self.config.solver.backend == "jax":
            from bo.solvers.em3d_jax import build_em3d_matrix_jax

            return build_em3d_matrix_jax(
                k.kx,
                k.kz,
                species_data,
                lcone_data,
                J=sim.j_poles,
                N_default=sim.harmonics,
                iem=sim.model_id,
                imethod=sim.method,
            )
        return super()._build_matrix(sim, species_data, lcone_data, k)


class ES3DModel(_LegacyModel):
    """Compatibility wrapper for the current ES3D matrix builder."""

    name = "es3d"


class FluidModel(_LegacyModel):
    """Compatibility wrapper for the current fluid matrix builder."""

    name = "fluid"
