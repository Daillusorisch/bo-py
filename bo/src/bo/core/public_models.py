"""Public Pythonic configuration models for BO simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from bo.config.params import SimulationParams, SpeciesParams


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
        The fields use the same active unit convention as existing TOML inputs:
        density in m^-3 for SI runs, temperatures in eV for SI runs, and drifts
        as fractions of c in current compatibility mode.

    Branch assumptions:
        ``magnetized=False`` maps to the legacy unmagnetized branch.

    Reference:
        Legacy ``SpeciesParams`` columns from ``bo.in`` and TOML ``[[species]]``.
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

    def to_legacy(self) -> SpeciesParams:
        """Convert to the current solver's legacy species parameter object."""
        return SpeciesParams(
            q=self.charge_number,
            m=self.mass_number,
            n=self.density,
            Tz=self.temperature_parallel,
            Tp=self.temperature_perp,
            alpha=self.losscone_alpha,
            Delta=self.losscone_delta,
            vdz=self.drift_parallel,
            vdx=self.drift_x,
            vdy=self.drift_y,
            vdr=self.ring_drift,
            nu=self.collision_frequency,
            magnetized=1 if self.magnetized else 0,
        )

@dataclass(frozen=True)
class SolverConfig:
    """Public solver configuration.

    Role:
        Names solver choices without exposing the legacy ``iem`` integer as the
        primary user-facing option.

    Formula:
        ``model`` maps to legacy iem: es3d -> 0, em3d -> 1, darwin -> 2,
        fluid -> 3.

    Units:
        Solver options are dimensionless controls.

    Branch assumptions:
        ``backend`` is currently advisory for compatibility; the legacy runner
        uses NumPy/SciPy matrix assembly.

    Reference:
        Legacy ``SimulationParams`` solver fields.
    """

    model: Literal["em3d", "es3d", "darwin", "fluid"] = "em3d"
    backend: Literal["numpy", "jax"] = "numpy"
    harmonics: int = 3
    j_poles: int = 8
    method: Literal[0, 1] = 1

    def legacy_iem(self) -> int:
        """Return the legacy integer solver mode."""
        return {"es3d": 0, "em3d": 1, "darwin": 2, "fluid": 3}[self.model]


@dataclass(frozen=True)
class ScanConfig:
    """Public scan-grid configuration.

    Role:
        Describes the two legacy BO scan axes with named fields.

    Formula:
        ``a_range`` and ``b_range`` are legacy (start, stop, step) triples for
        parameter codes ``parameter_a`` and ``parameter_b``.

    Units:
        Ranges use the normalized scan units expected by existing BO configs.

    Branch assumptions:
        This compatibility layer preserves legacy parameter codes for now.

    Reference:
        Legacy ``ipa``, ``ipb``, ``pa_range``, and ``pb_range`` fields.
    """

    parameter_a: int = 1
    parameter_b: int = 1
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
        This is an input aggregate. ``to_legacy`` maps it to the current
        ``SimulationParams`` object consumed by ``bo.simulation.run_simulation``.

    Units:
        Uses the same compatibility units as ``Species`` and existing TOML
        files. Full unit-system value objects will be introduced in a later
        migration phase.

    Branch assumptions:
        The conversion is intentionally one-way for now: public config ->
        legacy config. File loading still returns ``SimulationParams``.

    Reference:
        Architecture document's config-object requirement.
    """

    B0: float
    species: tuple[Species, ...]
    solver: SolverConfig = field(default_factory=SolverConfig)
    scan: ScanConfig = field(default_factory=ScanConfig)
    output_level: int = 2
    savepath: str = "./output/"
    munit: float = 1.6726219e-27
    normalization_mode: str = "default"
    ion_species_indices: tuple[int, ...] | None = None

    def to_legacy(self) -> SimulationParams:
        """Convert this public config to the existing solver config."""
        return SimulationParams(
            iem=self.solver.legacy_iem(),
            B0=self.B0,
            savepath=self.savepath,
            N=self.solver.harmonics,
            J=self.solver.j_poles,
            imethod=self.solver.method,
            ipa=self.scan.parameter_a,
            ipb=self.scan.parameter_b,
            iloga=self.scan.log_a,
            ilogb=self.scan.log_b,
            pa_range=self.scan.a_range,
            pb_range=self.scan.b_range,
            iout=self.output_level,
            munit=self.munit,
            norm_mode=self.normalization_mode,
            ion_species_indices=list(self.ion_species_indices)
            if self.ion_species_indices is not None
            else None,
            species=[sp.to_legacy() for sp in self.species],
        )

    def to_plasma_state(self):
        """Return this config's plasma-only state."""
        from bo.core.plasma import PlasmaState

        return PlasmaState(
            B0=self.B0,
            species=self.species,
            normalization_mode=self.normalization_mode,
            ion_species_indices=self.ion_species_indices or (),
        )
