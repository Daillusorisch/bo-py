"""Typed plasma-state models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bo.config.constants import KB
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
class LossConeState:
    """Typed loss-cone distribution state plus compatibility arrays.

    Role:
        Centralizes the two-component loss-cone/ring-beam distribution data
        needed by EM3D and ES3D matrix builders.

    Formula:
        For each species s, the loss-cone decomposition has ratios r_sa and
        r_sb, perpendicular temperatures T_perp,sa/T_perp,sb, and

            lambda_T,ab = T_parallel,s / T_perp,ab.

        The legacy dictionary contains the full array set produced by
        ``compute_losscone_params``: nrsab, rsab, Tpsab, vtpsab, rhocsab, bsab,
        Asab, and lmdTab.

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

    legacy: dict

    @property
    def lmdT(self) -> np.ndarray:
        """Return lambda_T,ab = T_parallel,s / T_perp,ab."""
        return self.legacy["lmdTab"]


@dataclass(frozen=True)
class DerivedPlasma:
    """Typed derived plasma plus legacy compatibility data."""

    species: tuple[DerivedSpecies, ...]
    B0: float
    units: UnitSystem
    normalization: Normalization
    losscone_state: LossConeState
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
            units=self.units,
        )
        losscone_state = compute_losscone_state(list(legacy_species), units=self.units)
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
            losscone_state=losscone_state,
            legacy_species=tuple(legacy_species),
        )


def compute_losscone_state(species_data: list[dict], units: UnitSystem | None = None) -> LossConeState:
    """Compute the typed loss-cone state from derived species dictionaries.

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
        This retains the legacy two-branch loss-cone representation while
        making the construction a single typed core operation.

    Reference:
        The duplicate setup previously present in ``bo.simulation`` and
        ``bo.core.solve``.
    """
    legacy = compute_losscone_params(
        np.array([sp["alphas"] for sp in species_data]),
        np.array([sp["Deltas"] for sp in species_data]),
        np.array([sp["Tps_SI"] for sp in species_data]),
        np.array([sp["ms_SI"] for sp in species_data]),
        np.array([sp["vdsr_SI"] for sp in species_data]),
        np.array([sp["wcs"] for sp in species_data]),
        KB if units is None else units.kB,
    )
    legacy["lmdTab"] = (
        np.array([sp["Tzs_SI"] for sp in species_data])[np.newaxis, :]
        / legacy["Tpsab"]
    )
    return LossConeState(legacy=legacy)
