"""Public Pythonic configuration models for BO simulations."""

from __future__ import annotations

from dataclasses import dataclass, field

from bo.core.semantics import (
    BackendName,
    EM3DAssemblyMethod,
    ScanAxis,
    SolverModel,
    legacy_model_id,
    normalize_em3d_assembly_method,
)


def _default_units():
    """Return default SI units without importing bo.core at module import time."""
    from bo.core.units import UnitSystem

    return UnitSystem.si()


def _current_units():
    """Return the default public unit-system value object."""
    from bo.core.units import UnitSystem

    return UnitSystem.si()


@dataclass(frozen=True)
class Species:
    """Public species configuration.

    Role:
        Represents user-authored plasma species parameters with physical names
        instead of MATLAB column names.

    Formula:
        This object is an input model; derived quantities such as plasma
        frequency, gyrofrequency, and thermal speeds are computed later by the
        existing physics layer.

    Units:
        The fields use the active unit convention selected by ``UnitSystem``:
        density in m^-3 for SI runs, temperatures in eV for SI runs, and drifts
        in the selected speed unit.

    Branch assumptions:
        ``magnetized=False`` selects the unmagnetized kinetic branch.

    Reference:
        Public architecture's typed species input model.
    """

    charge_number: float
    mass_number: float
    density: float
    temperature_parallel: float
    temperature_perp: float
    losscone_alpha: float = 1.0
    losscone_delta: float = 1.0
    drift_parallel: float = 0.0
    drift_x: float = 0.0
    drift_y: float = 0.0
    ring_drift: float = 0.0
    collision_frequency: float = 0.0
    magnetized: bool = True

@dataclass(frozen=True)
class SolverConfig:
    """Public solver configuration.

    Role:
        Names solver choices without exposing the integer backend branch id as
        the primary user-facing option.

    Formula:
        ``model`` maps to backend model ids: es3d -> 0, em3d -> 1, darwin -> 2,
        fluid -> 3.

    Units:
        Solver options are dimensionless controls.

    Branch assumptions:
        ``backend`` selects the matrix assembly backend where implemented.

    Reference:
        BO backend model selection.
    """

    model: SolverModel = "em3d"
    backend: BackendName = "numpy"
    harmonics: int = 3
    j_poles: int = 8
    assembly_method: EM3DAssemblyMethod = "magnetized_correction"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "assembly_method",
            normalize_em3d_assembly_method(self.assembly_method),
        )

    def legacy_model_id(self) -> int:
        """Return the legacy integer solver code for MATLAB fixtures."""
        return legacy_model_id(self.model)


@dataclass(frozen=True)
class ScanConfig:
    """Public scan-grid configuration.

    Role:
        Describes the two BO scan axes with named fields.

    Formula:
        ``a_range`` and ``b_range`` are (start, stop, step) triples for
        ``axis_a`` and ``axis_b`` name the scan axes.

    Units:
        Ranges use the normalized scan units expected by existing BO configs.

    Branch assumptions:
        Legacy TOML scan-axis codes are converted at the config loader boundary.

    Reference:
        Current BO scan-grid semantics.
    """

    axis_a: ScanAxis = "wavenumber"
    axis_b: ScanAxis = "wavenumber"
    a_range: tuple[float, float, float] = (0.01, 1.0, 0.01)
    b_range: tuple[float, float, float] = (0.0, 0.0, 1.0)
    log_a: bool = False
    log_b: bool = False


@dataclass(frozen=True)
class SimulationConfig:
    """Public top-level simulation configuration.

    Role:
        Allows users to construct BO simulations directly in Python without
        writing a TOML file, while still running through the existing verified
        numerical backend.

    Formula:
        This is an input aggregate. Runtime-only backend controls are derived
        from it by ``bo.core.runtime.runtime_config``.

    Units:
        Uses the same unit convention as ``Species`` and the selected
        ``UnitSystem``.

    Branch assumptions:
        File loading and manual construction both create this same object.

    Reference:
        Architecture document's config-object requirement.
    """

    B0: float
    species: tuple[Species, ...]
    solver: SolverConfig = field(default_factory=SolverConfig)
    scan: ScanConfig = field(default_factory=ScanConfig)
    output_level: int = 2
    savepath: str = "./output/"
    munit: float | None = None
    units: object = field(default_factory=_default_units)
    normalization_mode: str = "default"
    ion_species_indices: tuple[int, ...] | None = None
    sparse_mode: int = 0
    initial_guess: complex = 0.0j
    gamma_parallel: float = 1.0
    gamma_perp: float = 1.0

    def __post_init__(self) -> None:
        """Fill mass unit from the selected unit system.

        Role:
            Keeps ``SimulationConfig`` internally consistent when callers choose
            a non-SI ``UnitSystem``.

        Formula:
            If no explicit ``munit`` is provided, set

                munit = units.munit.

        Units:
            ``munit`` is the physical mass represented by species mass_number=1
            in the selected unit convention.

        Branch assumptions:
            An explicit ``munit`` still wins for manually normalized cases.

        Reference:
            Existing BO munit convention.
        """
        if self.munit is None:
            object.__setattr__(self, "munit", self.units.munit)

    def to_plasma_state(self):
        """Return this config's plasma-only state."""
        from bo.core.plasma import PlasmaState

        return PlasmaState(
            B0=self.B0,
            species=self.species,
            units=self.units,
            normalization_mode=self.normalization_mode,
            ion_species_indices=self.ion_species_indices or (),
        )
