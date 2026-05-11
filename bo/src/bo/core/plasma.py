"""Typed plasma-state models."""

from __future__ import annotations

from dataclasses import dataclass, field

from bo.config.normalize import compute_normalization
from bo.core.public_models import Species
from bo.core.units import UnitSystem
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
class DerivedPlasma:
    """Typed derived plasma plus legacy compatibility data."""

    species: tuple[DerivedSpecies, ...]
    B0: float
    units: UnitSystem
    normalization: Normalization
    legacy_species: tuple[dict, ...]


@dataclass(frozen=True)
class PlasmaState:
    """Typed user-authored plasma state.

    Role:
        Separates physical plasma input from solver/scan configuration.

    Formula:
        ``derive`` computes legacy species quantities using the existing
        verified physics layer, then wraps the important values in typed
        dataclasses.

    Units:
        Uses the supplied ``UnitSystem`` as metadata. Current compatibility
        derivation still follows the active legacy constants.

    Branch assumptions:
        Full constant injection into solvers is not complete; this class is a
        typed facade while migration proceeds.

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
        legacy_species = compute_species(
            [sp.to_legacy() for sp in self.species],
            self.B0,
            self.units.munit,
        )
        norm = compute_normalization(
            legacy_species,
            self.normalization_mode,
            ion_species_indices=list(self.ion_species_indices)
            if self.ion_species_indices
            else None,
        )
        derived_species = tuple(
            DerivedSpecies(
                base=base,
                charge=legacy["qs_SI"],
                mass=legacy["ms_SI"],
                density=legacy["ns"],
                plasma_frequency=legacy["wps"],
                gyrofrequency=legacy["wcs"],
                thermal_parallel=legacy["vtzs"],
                thermal_perp=legacy["vtps"],
                debye_length=legacy["lambdaD"],
                temperature_ratio=legacy["lmdT"],
            )
            for base, legacy in zip(self.species, legacy_species)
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
            legacy_species=tuple(legacy_species),
        )
