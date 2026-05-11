"""Public Pythonic configuration models for BO simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from bo.config.params import SimulationParams, SpeciesParams


def _default_units():
    """Return default SI units without importing bo.core at module import time."""
    from bo.core.units import UnitSystem

    return UnitSystem.si()


def _current_units():
    """Capture currently active legacy constants as a unit-system value object."""
    from bo.core.units import UnitSystem

    return UnitSystem.from_current_globals()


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

    @classmethod
    def from_legacy(cls, params: SpeciesParams) -> Species:
        """Create a public species model from a legacy species record.

        Role:
            Provides the inverse boundary adapter to ``to_legacy`` so TOML and
            legacy ``bo.in`` inputs can become the same typed object users build
            manually.

        Formula:
            This is a field-preserving mapping from legacy symbols
            q,m,n,Tz,Tp,alpha,Delta,vdz,vdx,vdy,vdr,nu,m_or_u into named
            public fields. No derived plasma physics is computed here.

        Units:
            Values are copied without conversion and therefore keep the unit
            convention of the source config.

        Branch assumptions:
            Any nonzero legacy ``magnetized`` flag maps to ``True``.

        Reference:
            Legacy ``SpeciesParams`` and the public config-object requirement.
        """
        return cls(
            charge_number=params.q,
            mass_number=params.m,
            density=params.n,
            temperature_parallel=params.Tz,
            temperature_perp=params.Tp,
            losscone_alpha=params.alpha,
            losscone_delta=params.Delta,
            drift_parallel=params.vdz,
            drift_x=params.vdx,
            drift_y=params.vdy,
            ring_drift=params.vdr,
            collision_frequency=params.nu,
            magnetized=bool(params.magnetized),
        )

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

    @classmethod
    def from_legacy(cls, params: SimulationParams) -> SolverConfig:
        """Create a public solver config from legacy simulation controls.

        Role:
            Converts old integer model selection into named solver choices for
            public code while preserving numerical controls.

        Formula:
            Legacy iem maps as 0 -> es3d, 1 -> em3d, 2 -> darwin, 3 -> fluid.

        Units:
            Solver controls are dimensionless.

        Branch assumptions:
            File-loaded configs currently select the NumPy compatibility
            backend because TOML does not yet encode backend choice.

        Reference:
            Legacy ``SimulationParams.iem/N/J/imethod`` fields.
        """
        model = {0: "es3d", 1: "em3d", 2: "darwin", 3: "fluid"}[params.iem]
        return cls(
            model=model,
            backend="numpy",
            harmonics=params.N,
            j_poles=params.J,
            method=params.imethod,
        )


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

    @classmethod
    def from_legacy(cls, params: SimulationParams) -> ScanConfig:
        """Create a public scan config from legacy scan controls.

        Role:
            Names the two BO scan axes without changing the legacy scan
            semantics.

        Formula:
            The triples pa_range and pb_range are copied as
            (start, stop, step) for parameters ipa and ipb.

        Units:
            Values keep the normalized scan units expected by legacy BO.

        Branch assumptions:
            Parameter codes are intentionally preserved during this migration
            phase because the matrix scan implementation still consumes them.

        Reference:
            Legacy ``SimulationParams`` scan fields.
        """
        return cls(
            parameter_a=params.ipa,
            parameter_b=params.ipb,
            a_range=params.pa_range,
            b_range=params.pb_range,
            log_a=params.iloga,
            log_b=params.ilogb,
        )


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
    munit: float | None = None
    units: object = field(default_factory=_default_units)
    normalization_mode: str = "default"
    ion_species_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Fill compatibility mass unit from the selected unit system.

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
            An explicit ``munit`` still wins for legacy compatibility cases.

        Reference:
            Existing BO ``SimulationParams.munit`` convention.
        """
        if self.munit is None:
            object.__setattr__(self, "munit", self.units.munit)

    @classmethod
    def from_legacy(cls, params: SimulationParams) -> SimulationConfig:
        """Create a public simulation config from legacy TOML/bo.in params.

        Role:
            Makes file-loaded and manually constructed simulations share the
            same public structure.

        Formula:
            The conversion preserves user-authored inputs only:
            plasma species, B0, solver controls, scan controls, output path,
            unit mass, and normalization selection. No dispersion matrix is
            built and no derived quantities are evaluated.

        Units:
            Values keep the same unit convention as the loaded file. Unit
            conversion remains explicit in later physics derivation steps.

        Branch assumptions:
            Legacy fields that are not yet represented publicly, such as
            sparse eigensolver mode and plotting y-limits, stay available on
            ``SimulationParams`` but are outside this typed compatibility
            surface for now.

        Reference:
            Architecture requirement that configs can come from files or manual
            construction.
        """
        return cls(
            B0=params.B0,
            species=tuple(Species.from_legacy(sp) for sp in params.species),
            solver=SolverConfig.from_legacy(params),
            scan=ScanConfig.from_legacy(params),
            output_level=params.iout,
            savepath=params.savepath,
            munit=params.munit,
            units=_current_units(),
            normalization_mode=params.norm_mode,
            ion_species_indices=tuple(params.ion_species_indices)
            if params.ion_species_indices is not None
            else None,
        )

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
            munit=float(self.munit),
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
            units=self.units,
            normalization_mode=self.normalization_mode,
            ion_species_indices=self.ion_species_indices or (),
        )
