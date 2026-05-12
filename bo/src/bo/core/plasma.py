"""Typed plasma-state models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bo.config.normalize import compute_normalization
from bo.core.public_models import Species
from bo.core.units import UnitSystem
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species


@dataclass(frozen=True)
class Normalization:
    """Frequency/wavenumber normalization values."""

    frequency: float
    wavenumber: float
    mode: str
    ion_species_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class DerivedSpecies:
    """Typed view of one computed species."""

    base: Species
    charge: float
    mass: float
    density: float
    plasma_frequency: float
    gyrofrequency: float
    thermal_parallel: float
    thermal_perp: float
    debye_length: float
    temperature_ratio: float


@dataclass(frozen=True)
class SolverSpecies:
    """Backend-facing derived species values with explicit names."""

    charge_number: float
    mass_number: float
    density: float
    temperature_parallel: float
    temperature_perp: float
    drift_parallel: float
    drift_x: float
    drift_y: float
    ring_drift: float
    collision_frequency: float
    magnetized: bool
    losscone_alpha: float
    losscone_delta: float
    charge: float
    mass: float
    plasma_frequency: float
    gyrofrequency: float
    thermal_parallel: float
    thermal_perp: float
    debye_length: float
    beta_parallel: float
    beta_perp: float
    alfven_speed: float
    mass_density: float
    pressure_parallel: float
    pressure_perp: float
    temperature_ratio: float
    units_c2: float
    units_epsilon0: float
    units_mu0: float
    units_kB: float
    units_qe: float

    def to_solver_dict(self) -> dict:
        """Return the current solver field map at the core/solver boundary."""
        return {
            "qs": self.charge_number,
            "ms": self.mass_number,
            "ns": self.density,
            "Tzs": self.temperature_parallel,
            "Tps": self.temperature_perp,
            "vdsz": self.drift_parallel,
            "vdsx": self.drift_x,
            "vdsy": self.drift_y,
            "vdsr": self.ring_drift,
            "nus": self.collision_frequency,
            "magnetized": int(self.magnetized),
            "alphas": self.losscone_alpha,
            "Deltas": self.losscone_delta,
            "qs_SI": self.charge,
            "ms_SI": self.mass,
            "Tzs_SI": self.temperature_parallel * self.units_qe / self.units_kB,
            "Tps_SI": self.temperature_perp * self.units_qe / self.units_kB,
            "vdsz_SI": self.drift_parallel * np.sqrt(self.units_c2),
            "vdsx_SI": self.drift_x * np.sqrt(self.units_c2),
            "vdsy_SI": self.drift_y * np.sqrt(self.units_c2),
            "vdsr_SI": self.ring_drift * np.sqrt(self.units_c2),
            "wps": self.plasma_frequency,
            "wcs": self.gyrofrequency,
            "vtzs": self.thermal_parallel,
            "vtps": self.thermal_perp,
            "lambdaD": self.debye_length,
            "kD": 1.0 / self.debye_length,
            "rhocs": np.where(
                self.gyrofrequency != 0.0,
                self.thermal_perp / np.sqrt(2.0) / self.gyrofrequency,
                0.0,
            ),
            "betasz": self.beta_parallel,
            "betasp": self.beta_perp,
            "cAs": self.alfven_speed,
            "rhoms": self.mass_density,
            "Psz": self.pressure_parallel,
            "Psp": self.pressure_perp,
            "lmdT": self.temperature_ratio,
            "units_c2": self.units_c2,
            "units_epsilon0": self.units_epsilon0,
            "units_mu0": self.units_mu0,
            "units_kB": self.units_kB,
            "units_qe": self.units_qe,
        }


@dataclass(frozen=True)
class DistributionState:
    """Typed two-branch loss-cone/ring-beam distribution arrays.

    Role:
        Centralizes the two-component loss-cone/ring-beam distribution data
        needed by EM3D and ES3D matrix builders.

    Formula:
        For each species s, the loss-cone decomposition has ratios r_sa and
        r_sb, perpendicular temperatures T_perp,sa/T_perp,sb, and

            lambda_T,ab = T_parallel,s / T_perp,ab.

        Carries nrsab, rsab, Tpsab, vtpsab, rhocsab, bsab, Asab, and lmdTab.

    Units:
        Temperature arrays are in Kelvin-equivalent units used by the existing
        BO physics layer; velocities are in the active BO speed unit.

    Branch assumptions:
        The first branch is always present. The second branch contributes only
        when alpha != 1 and Delta != 1 for the species.

    Reference:
        Legacy ``bo_initialize.m`` loss-cone setup and current
        ``bo.physics.losscone.compute_losscone_params``.
    """

    nrsab: np.ndarray
    rsab: np.ndarray
    Tpsab: np.ndarray
    vtpsab: np.ndarray
    rhocsab: np.ndarray
    bsab: np.ndarray
    Asab: np.ndarray
    lmdTab: np.ndarray

    @property
    def lmdT(self) -> np.ndarray:
        """Return lambda_T,ab = T_parallel,s / T_perp,ab."""
        return self.lmdTab

    def to_solver_dict(self) -> dict:
        """Return the current solver field map at the core/solver boundary."""
        return {
            "nrsab": self.nrsab,
            "rsab": self.rsab,
            "Tpsab": self.Tpsab,
            "vtpsab": self.vtpsab,
            "rhocsab": self.rhocsab,
            "bsab": self.bsab,
            "Asab": self.Asab,
            "lmdTab": self.lmdTab,
        }


@dataclass(frozen=True)
class DerivedPlasma:
    """Typed derived plasma and distribution state."""

    species: tuple[DerivedSpecies, ...]
    B0: float
    units: UnitSystem
    normalization: Normalization
    distribution_state: DistributionState
    solver_species: tuple[SolverSpecies, ...]


@dataclass(frozen=True)
class PlasmaState:
    """Typed user-authored plasma state.

    Role:
        Separates physical plasma input from solver/scan configuration.

    Formula:
        ``derive`` computes solver species quantities using the verified
        physics layer, then wraps the important values in typed dataclasses.

    Units:
        Uses the supplied ``UnitSystem`` for all derived quantities.

    Branch assumptions:
        The explicit unit system is carried into backend-facing state.

    Reference:
        Architecture document's PlasmaState/DerivedPlasma design.
    """

    B0: float
    species: tuple[Species, ...]
    units: UnitSystem = field(default_factory=UnitSystem.si)
    normalization_mode: str = "default"
    ion_species_indices: tuple[int, ...] = ()

    def derive(self) -> DerivedPlasma:
        """Compute typed derived species and normalization."""
        species_values = compute_species(
            self.species,
            self.B0,
            self.units.munit,
            units=self.units,
        )
        solver_species = tuple(_solver_species_from_dict(item) for item in species_values)
        distribution_state = compute_losscone_state(list(solver_species), units=self.units)
        norm = compute_normalization(
            [item.to_solver_dict() for item in solver_species],
            self.normalization_mode,
            ion_species_indices=list(self.ion_species_indices)
            if self.ion_species_indices
            else None,
            c2=self.units.c2,
        )
        derived_species = tuple(
            DerivedSpecies(
                base=base,
                charge=solver.charge,
                mass=solver.mass,
                density=solver.density,
                plasma_frequency=solver.plasma_frequency,
                gyrofrequency=solver.gyrofrequency,
                thermal_parallel=solver.thermal_parallel,
                thermal_perp=solver.thermal_perp,
                debye_length=solver.debye_length,
                temperature_ratio=solver.temperature_ratio,
            )
            for base, solver in zip(self.species, solver_species)
        )
        return DerivedPlasma(
            species=derived_species,
            B0=self.B0,
            units=self.units,
            normalization=Normalization(
                frequency=norm["wn"],
                wavenumber=norm["kn"],
                mode=self.normalization_mode,
                ion_species_indices=self.ion_species_indices,
            ),
            distribution_state=distribution_state,
            solver_species=solver_species,
        )


def compute_losscone_state(species_data: list[SolverSpecies], units: UnitSystem | None = None) -> DistributionState:
    """Compute the typed loss-cone state from derived species values.

    Role:
        Provides one canonical bridge from derived species quantities into the
        loss-cone arrays consumed by current matrix builders.

    Formula:
        The helper delegates the branch ratios and perpendicular temperatures to
        ``compute_losscone_params``, then fills the physical anisotropy array

            lmdTab[a, s] = T_parallel,s / T_perp,ab[a, s].

    Units:
        Inputs must be the dictionaries returned by ``compute_species`` in the
        same unit system as the target solve.

    Branch assumptions:
        This uses BO's two-branch loss-cone representation while making the
        construction a single typed core operation.

    Reference:
        The duplicate setup previously present in ``bo.simulation`` and
        ``bo.core.solve``.
    """
    raw = compute_losscone_params(
        np.array([sp.losscone_alpha for sp in species_data]),
        np.array([sp.losscone_delta for sp in species_data]),
        np.array([sp.temperature_perp * sp.units_qe / sp.units_kB for sp in species_data]),
        np.array([sp.mass for sp in species_data]),
        np.array([sp.ring_drift * np.sqrt(sp.units_c2) for sp in species_data]),
        np.array([sp.gyrofrequency for sp in species_data]),
        UnitSystem.si().kB if units is None else units.kB,
    )
    raw["lmdTab"] = (
        np.array([sp.temperature_parallel * sp.units_qe / sp.units_kB for sp in species_data])[np.newaxis, :]
        / raw["Tpsab"]
    )
    return DistributionState(**raw)


def _solver_species_from_dict(raw: dict) -> SolverSpecies:
    return SolverSpecies(
        charge_number=raw["qs"],
        mass_number=raw["ms"],
        density=raw["ns"],
        temperature_parallel=raw["Tzs"],
        temperature_perp=raw["Tps"],
        drift_parallel=raw["vdsz"],
        drift_x=raw["vdsx"],
        drift_y=raw["vdsy"],
        ring_drift=raw["vdsr"],
        collision_frequency=raw["nus"],
        magnetized=bool(raw["magnetized"]),
        losscone_alpha=raw["alphas"],
        losscone_delta=raw["Deltas"],
        charge=raw["qs_SI"],
        mass=raw["ms_SI"],
        plasma_frequency=raw["wps"],
        gyrofrequency=raw["wcs"],
        thermal_parallel=raw["vtzs"],
        thermal_perp=raw["vtps"],
        debye_length=raw["lambdaD"],
        beta_parallel=raw["betasz"],
        beta_perp=raw["betasp"],
        alfven_speed=raw["cAs"],
        mass_density=raw["rhoms"],
        pressure_parallel=raw["Psz"],
        pressure_perp=raw["Psp"],
        temperature_ratio=raw["lmdT"],
        units_c2=raw["units_c2"],
        units_epsilon0=raw["units_epsilon0"],
        units_mu0=raw["units_mu0"],
        units_kB=raw["units_kB"],
        units_qe=raw["units_qe"],
    )
