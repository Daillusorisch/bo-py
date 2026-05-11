"""Unit tests for extracted fluid solver mathematical blocks."""

from __future__ import annotations

import numpy as np
from bo.solvers.fluid_math import FluidSpeciesBlockInputs, fluid_species_block


def test_fluid_species_block_matches_legacy_entries():
    """The extracted fluid species block should preserve matrix coefficients."""
    inputs = FluidSpeciesBlockInputs(
        kx=0.31,
        kz=-0.27,
        vdsx=0.04,
        vdsy=-0.02,
        vdsz=0.08,
        gyrofrequency=-1.7,
        charge_to_mass=2.3,
        density=1.2,
        csp=0.9,
        csz=1.1,
        psp_over_b0=0.07,
        psz_over_b0=0.11,
        mass_density=0.6,
        gamma_perp=1.4,
        gamma_parallel=1.8,
        fluid_model=2,
    )

    block = fluid_species_block(inputs)
    kvds = inputs.kx * inputs.vdsx + inputs.kz * inputs.vdsz

    assert block.dn_dn == kvds
    assert block.dn_dvx == inputs.kx * inputs.density
    assert block.dn_dvz == inputs.kz * inputs.density
    assert block.dvx_dn == inputs.kx * inputs.csp**2 / inputs.density
    assert block.dvz_dn == inputs.kz * inputs.csz**2 / inputs.density
    assert block.dvy_dvx == -1j * inputs.gyrofrequency
    assert block.dvx_dvy == 1j * inputs.gyrofrequency
    assert block.dvx_ex == 1j * inputs.charge_to_mass
    assert block.dvz_ez == 1j * inputs.charge_to_mass
    np.testing.assert_allclose(
        block.dvx_bz,
        1j * inputs.charge_to_mass * inputs.vdsy
        + inputs.kx
        * inputs.psp_over_b0
        * (inputs.gamma_perp - 1.0)
        / inputs.mass_density,
    )
    np.testing.assert_allclose(
        block.dvz_bz,
        -inputs.kz
        * inputs.psz_over_b0
        * (inputs.gamma_parallel - 1.0)
        / inputs.mass_density,
    )
