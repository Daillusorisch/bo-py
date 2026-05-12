"""
Multi-fluid electromagnetic dispersion relation matrix builder (iem=3).

Implements the Xie2014 PDRF formulation for magnetized multi-fluid plasma.
Each species contributes 4 equations: dn_s, dvx_s, dvy_s, dvz_s.
Plus 6 field equations: Ex, Ey, Ez, Bx, By, Bz.

Reference: bo_fluid_matrix.m
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix


@dataclass(frozen=True)
class FluidSpeciesBlockInputs:
    """Inputs for one species block in the multi-fluid EM matrix."""

    kx: float
    kz: float
    vdsx: float
    vdsy: float
    vdsz: float
    gyrofrequency: float
    charge_to_mass: float
    density: float
    csp: float
    csz: float
    psp_over_b0: float
    psz_over_b0: float
    mass_density: float
    gamma_perp: float
    gamma_parallel: float
    fluid_model: int


@dataclass(frozen=True)
class FluidSpeciesBlock:
    """Matrix coefficients for one species in the multi-fluid solver."""

    dn_dn: complex
    dn_dvx: complex
    dn_dvz: complex
    dvx_dn: complex
    dvz_dn: complex
    dvx_dvx: complex
    dvy_dvy: complex
    dvz_dvz: complex
    dvy_dvx: complex
    dvx_dvy: complex
    dvx_ex: complex
    dvy_ey: complex
    dvz_ez: complex
    dvx_bx: complex
    dvx_by: complex
    dvx_bz: complex
    dvy_bx: complex
    dvy_by: complex
    dvy_bz: complex
    dvz_bx: complex
    dvz_by: complex
    dvz_bz: complex


def fluid_species_block(inputs: FluidSpeciesBlockInputs) -> FluidSpeciesBlock:
    """Compute one species block for the multi-fluid EM matrix."""
    kvds = inputs.kx * inputs.vdsx + inputs.kz * inputs.vdsz
    model2 = inputs.fluid_model == 2
    pressure_delta = inputs.psz_over_b0 - inputs.psp_over_b0

    return FluidSpeciesBlock(
        dn_dn=kvds,
        dn_dvx=inputs.kx * inputs.density,
        dn_dvz=inputs.kz * inputs.density,
        dvx_dn=inputs.kx * inputs.csp**2 / inputs.density,
        dvz_dn=inputs.kz * inputs.csz**2 / inputs.density,
        dvx_dvx=kvds,
        dvy_dvy=kvds,
        dvz_dvz=kvds,
        dvy_dvx=-1j * inputs.gyrofrequency,
        dvx_dvy=1j * inputs.gyrofrequency,
        dvx_ex=1j * inputs.charge_to_mass,
        dvy_ey=1j * inputs.charge_to_mass,
        dvz_ez=1j * inputs.charge_to_mass,
        dvx_bx=inputs.kz * pressure_delta / inputs.mass_density,
        dvx_by=-1j * inputs.charge_to_mass * inputs.vdsz,
        dvx_bz=(
            1j * inputs.charge_to_mass * inputs.vdsy
            + model2
            * inputs.kx
            * inputs.psp_over_b0
            * (inputs.gamma_perp - 1.0)
            / inputs.mass_density
        ),
        dvy_bx=1j * inputs.charge_to_mass * inputs.vdsz,
        dvy_by=inputs.kz * pressure_delta / inputs.mass_density,
        dvy_bz=-1j * inputs.charge_to_mass * inputs.vdsx,
        dvz_bx=(
            -1j * inputs.charge_to_mass * inputs.vdsy
            + inputs.kx * pressure_delta / inputs.mass_density
        ),
        dvz_by=1j * inputs.charge_to_mass * inputs.vdsx,
        dvz_bz=(
            -model2
            * inputs.kz
            * inputs.psz_over_b0
            * (inputs.gamma_parallel - 1.0)
            / inputs.mass_density
        ),
    )


def build_fluid_matrix(
    kx: float,
    kz: float,
    plasma,
    sim_B0: float,
    gamma_parallel: float = 1.0,
    gamma_perp: float = 1.0,
) -> tuple:
    """Build the fluid eigenvalue matrix M (λX = MX).

    Matrix size: NN = 4*S + 6.

    Eigenvector structure:
        dn_0, dvx_0, dvy_0, dvz_0, dn_1, dvx_1, ...
        Ex, Ey, Ez, Bx, By, Bz

    Args:
        kx: Perpendicular wavenumber (1/m).
        kz: Parallel wavenumber (1/m).
        plasma: Typed derived plasma state.
        sim_B0: Background magnetic field (Tesla).
        gamma_parallel: Parallel polytropic exponent.
        gamma_perp: Perpendicular polytropic exponent.

    Returns:
        (M, None) — M is csr_matrix.
    """
    solver_species = plasma.solver_species
    S = len(solver_species)
    SJ = 4 * S  # 4 equations per species
    NN = SJ + 6
    c2 = plasma.units.c2
    epsilon0 = plasma.units.epsilon0

    M = lil_matrix((NN, NN), dtype=complex)

    csz, csp = _fluid_sound_speeds(solver_species, gamma_parallel, gamma_perp)
    ifluidmodel = 1

    for s in range(S):
        sp = solver_species[s]
        ind = s * 4

        wcs_s = sp.gyrofrequency
        qs_SI = sp.charge
        ms_SI = sp.mass
        ns0 = sp.density
        Psz = sp.pressure_parallel
        Psp = sp.pressure_perp
        rhoms = sp.mass_density
        vdsx_si = sp.drift_x * np.sqrt(sp.units_c2)
        vdsy_si = sp.drift_y * np.sqrt(sp.units_c2)
        vdsz_si = sp.drift_parallel * np.sqrt(sp.units_c2)

        if sim_B0 != 0.0:
            PspB0 = Psp / sim_B0
            PszB0 = Psz / sim_B0
        else:
            PspB0 = 0.0
            PszB0 = 0.0
        block = fluid_species_block(
            FluidSpeciesBlockInputs(
                kx=kx,
                kz=kz,
                vdsx=vdsx_si,
                vdsy=vdsy_si,
                vdsz=vdsz_si,
                gyrofrequency=wcs_s,
                charge_to_mass=qs_SI / ms_SI,
                density=ns0,
                csp=csp[s],
                csz=csz[s],
                psp_over_b0=PspB0,
                psz_over_b0=PszB0,
                mass_density=rhoms,
                gamma_perp=gamma_perp,
                gamma_parallel=gamma_parallel,
                fluid_model=ifluidmodel,
            )
        )

        # dn ~ n & v
        M[ind, ind] = block.dn_dn
        M[ind, ind + 1] = block.dn_dvx
        M[ind, ind + 3] = block.dn_dvz

        # dv ~ n
        M[ind + 1, ind] = block.dvx_dn
        M[ind + 3, ind] = block.dvz_dn

        # dv ~ v (diagonal)
        M[ind + 1, ind + 1] = block.dvx_dvx
        M[ind + 2, ind + 2] = block.dvy_dvy
        M[ind + 3, ind + 3] = block.dvz_dvz

        # dv ~ v (wcs coupling)
        M[ind + 2, ind + 1] = block.dvy_dvx
        M[ind + 1, ind + 2] = block.dvx_dvy

        _set_species_field_blocks(M, ind, SJ, block)

        # dE ~ n
        M[SJ + 0, ind] = -1j * qs_SI * vdsx_si / epsilon0
        M[SJ + 1, ind] = -1j * qs_SI * vdsy_si / epsilon0
        M[SJ + 2, ind] = -1j * qs_SI * vdsz_si / epsilon0

        # dE ~ v
        M[SJ + 0, ind + 1] = -1j * qs_SI * ns0 / epsilon0
        M[SJ + 1, ind + 2] = -1j * qs_SI * ns0 / epsilon0
        M[SJ + 2, ind + 3] = -1j * qs_SI * ns0 / epsilon0

    # E(B) — Ampere coupling
    M[SJ + 0, SJ + 4] = c2 * kz
    M[SJ + 1, SJ + 3] = -c2 * kz
    M[SJ + 1, SJ + 5] = c2 * kx
    M[SJ + 2, SJ + 4] = -c2 * kx

    # B(E) — Faraday coupling
    M[SJ + 3, SJ + 1] = -kz
    M[SJ + 4, SJ + 0] = kz
    M[SJ + 4, SJ + 2] = -kx
    M[SJ + 5, SJ + 1] = kx

    return csr_matrix(M), None


def _set_species_field_blocks(M, species_offset: int, field_offset: int, block: FluidSpeciesBlock) -> None:
    """Insert dv~E and dv~B species couplings as dense matrix blocks."""
    velocity_rows = (species_offset + 1, species_offset + 2, species_offset + 3)
    electric_cols = (field_offset, field_offset + 1, field_offset + 2)
    magnetic_cols = (field_offset + 3, field_offset + 4, field_offset + 5)

    M[np.ix_(velocity_rows, electric_cols)] = np.asarray(
        [
            [block.dvx_ex, 0.0, 0.0],
            [0.0, block.dvy_ey, 0.0],
            [0.0, 0.0, block.dvz_ez],
        ],
        dtype=complex,
    )
    M[np.ix_(velocity_rows, magnetic_cols)] = np.asarray(
        [
            [block.dvx_bx, block.dvx_by, block.dvx_bz],
            [block.dvy_bx, block.dvy_by, block.dvy_bz],
            [block.dvz_bx, block.dvz_by, block.dvz_bz],
        ],
        dtype=complex,
    )


def _fluid_sound_speeds(solver_species, gamma_parallel: float, gamma_perp: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute parallel/perpendicular fluid sound speeds for typed species."""
    csz = np.zeros(len(solver_species))
    csp = np.zeros(len(solver_species))
    for idx, sp in enumerate(solver_species):
        if sp.mass_density > 0.0:
            csz[idx] = np.sqrt(gamma_parallel * sp.pressure_parallel / sp.mass_density)
            csp[idx] = np.sqrt(gamma_perp * sp.pressure_perp / sp.mass_density)
    return csz, csp
