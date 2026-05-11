"""Public dispersion model wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from bo.core.public_models import SimulationConfig
from bo.core.solve import _build_matrix, _compute_losscone_data
from bo.core.wave import WaveVector
from bo.physics.species import compute_species


@dataclass(frozen=True)
class DispersionOperator:
    """A built dispersion matrix and its metadata."""

    matrix: object
    mass_matrix: object | None
    model_name: str
    config: SimulationConfig


class _LegacyModel:
    """Compatibility wrapper for current BO matrix builders."""

    name = "legacy"

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def build_operator(self, k: WaveVector) -> DispersionOperator:
        """Build the operator at one wave vector."""
        sim = self.config.to_legacy()
        species_data = compute_species(sim.species, sim.B0, sim.munit)
        lcone_data = _compute_losscone_data(species_data)
        matrix, mass_matrix = _build_matrix(sim, species_data, lcone_data, k.kx, k.kz)
        return DispersionOperator(
            matrix=matrix,
            mass_matrix=mass_matrix,
            model_name=self.name,
            config=self.config,
        )


class EM3DModel(_LegacyModel):
    """Compatibility wrapper for the current EM3D/Darwin matrix builder."""

    name = "em3d"


class ES3DModel(_LegacyModel):
    """Compatibility wrapper for the current ES3D matrix builder."""

    name = "es3d"


class FluidModel(_LegacyModel):
    """Compatibility wrapper for the current fluid matrix builder."""

    name = "fluid"
