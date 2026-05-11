"""Tests for typed plasma and unit-system core models."""

from __future__ import annotations

import numpy as np
from bo.core.plasma import LossConeState, PlasmaState
from bo.core.public_models import Species
from bo.core.units import UnitSystem
from bo.public import PlasmaState as PublicPlasmaState
from bo.public import UnitSystem as PublicUnitSystem


def test_unit_system_factories_are_value_objects():
    si = UnitSystem.si()
    normalized = UnitSystem.normalized_c300_mass_ratio_900()

    assert si.c2 > normalized.c2
    assert normalized.c2 == 300.0**2
    assert normalized.epsilon0 == 1.0
    assert normalized.kB == 1.0
    assert normalized.qe == 1.0
    assert normalized.mp == 1.0
    assert normalized.me == 1.0 / 900.0


def test_plasma_state_uses_explicit_unit_system_without_global_mutation():
    from bo.config import constants
    from bo.config.constants import reset_to_si

    reset_to_si()
    before_c2 = constants.C2
    normalized = UnitSystem.normalized_c300_mass_ratio_900()
    plasma = PlasmaState(
        B0=1.0,
        units=normalized,
        species=(Species(1.0, 1.0, 1.0, 1.0, 1.0),),
    )

    derived = plasma.derive()

    assert constants.C2 == before_c2
    assert derived.species[0].charge == 1.0
    assert derived.species[0].mass == 1.0
    assert derived.species[0].thermal_parallel == np.sqrt(2.0)


def test_compute_species_default_units_follow_current_legacy_globals():
    from bo.config.constants import apply_normalized_units, reset_to_si
    from bo.config.params import SpeciesParams
    from bo.physics.species import compute_species

    try:
        apply_normalized_units()
        derived = compute_species([SpeciesParams(1.0, 1.0, 1.0, 1.0, 1.0)], 1.0, 1.0)

        assert derived[0]["qs_SI"] == 1.0
        assert derived[0]["ms_SI"] == 1.0
        assert derived[0]["vtzs"] == np.sqrt(2.0)
    finally:
        reset_to_si()


def test_plasma_state_derives_typed_species_and_normalization():
    plasma = PlasmaState(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        normalization_mode="default",
    )

    derived = plasma.derive()

    assert len(derived.species) == 2
    assert derived.species[0].plasma_frequency > 0.0
    assert derived.species[0].gyrofrequency > 0.0
    assert derived.species[1].gyrofrequency < 0.0
    assert derived.normalization.frequency > 0.0
    assert derived.normalization.wavenumber > 0.0
    assert derived.losscone_state.legacy["nrsab"].shape == (2,)
    assert derived.losscone_state.lmdT.shape == (2, 2)
    np.testing.assert_allclose(
        derived.legacy_species[0]["wps"],
        derived.species[0].plasma_frequency,
    )


def test_core_models_are_publicly_exported():
    assert PublicUnitSystem.si().qe == UnitSystem.si().qe
    assert PublicPlasmaState is PlasmaState

    from bo.core import LossConeState as CoreLossConeState

    assert CoreLossConeState is LossConeState
