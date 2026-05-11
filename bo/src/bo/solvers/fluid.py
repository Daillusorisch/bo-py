"""
Multi-fluid electromagnetic dispersion relation matrix builder (iem=3).

Implements the Xie2014 PDRF formulation for magnetized multi-fluid plasma.
Each species contributes 4 equations: dn_s, dvx_s, dvy_s, dvz_s.
Plus 6 field equations: Ex, Ey, Ez, Bx, By, Bz.

Reference: bo_fluid_matrix.m
"""

from scipy.sparse import csr_matrix, lil_matrix

from bo.config import constants
from bo.solvers.fluid_math import FluidSpeciesBlockInputs, fluid_species_block


def build_fluid_matrix(
    kx: float,
    kz: float,
    species_data: list[dict],
    fluid_data: dict,
    sim_B0: float,
) -> tuple:
    """Build the fluid eigenvalue matrix M (λX = MX).

    Matrix size: NN = 4*S + 6.

    Eigenvector structure:
        dn_0, dvx_0, dvy_0, dvz_0, dn_1, dvx_1, ...
        Ex, Ey, Ez, Bx, By, Bz

    Args:
        kx: Perpendicular wavenumber (1/m).
        kz: Parallel wavenumber (1/m).
        species_data: List of computed species dicts.
        fluid_data: Fluid parameters from physics/fluid.py.
        sim_B0: Background magnetic field (Tesla).

    Returns:
        (M, None) — M is csr_matrix.
    """
    S = len(species_data)
    SJ = 4 * S  # 4 equations per species
    NN = SJ + 6

    M = lil_matrix((NN, NN), dtype=complex)

    csz = fluid_data["csz"]
    csp = fluid_data["csp"]
    gammazs = fluid_data["gammazs"]
    gammaps = fluid_data["gammaps"]
    ifluidmodel = fluid_data.get("ifluidmodel", 1)

    for s in range(S):
        sp = species_data[s]
        ind = s * 4

        wcs_s = sp["wcs"]
        qs_SI = sp["qs_SI"]
        ms_SI = sp["ms_SI"]
        ns0 = sp["ns"]
        Psz = sp["Psz"]
        Psp = sp["Psp"]
        rhoms = sp["rhoms"]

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
                vdsx=sp["vdsx_SI"],
                vdsy=sp["vdsy_SI"],
                vdsz=sp["vdsz_SI"],
                gyrofrequency=wcs_s,
                charge_to_mass=qs_SI / ms_SI,
                density=ns0,
                csp=csp[s],
                csz=csz[s],
                psp_over_b0=PspB0,
                psz_over_b0=PszB0,
                mass_density=rhoms,
                gamma_perp=gammaps[s],
                gamma_parallel=gammazs[s],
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

        # dv ~ E
        M[ind + 1, SJ + 0] = block.dvx_ex
        M[ind + 2, SJ + 1] = block.dvy_ey
        M[ind + 3, SJ + 2] = block.dvz_ez

        # dv ~ B
        M[ind + 1, SJ + 3] = block.dvx_bx
        M[ind + 1, SJ + 4] = block.dvx_by
        M[ind + 1, SJ + 5] = block.dvx_bz
        M[ind + 2, SJ + 3] = block.dvy_bx
        M[ind + 2, SJ + 4] = block.dvy_by
        M[ind + 2, SJ + 5] = block.dvy_bz
        M[ind + 3, SJ + 3] = block.dvz_bx
        M[ind + 3, SJ + 4] = block.dvz_by
        M[ind + 3, SJ + 5] = block.dvz_bz

        # dE ~ n
        M[SJ + 0, ind] = -1j * qs_SI * sp["vdsx_SI"] / constants.EPSILON0
        M[SJ + 1, ind] = -1j * qs_SI * sp["vdsy_SI"] / constants.EPSILON0
        M[SJ + 2, ind] = -1j * qs_SI * sp["vdsz_SI"] / constants.EPSILON0

        # dE ~ v
        M[SJ + 0, ind + 1] = -1j * qs_SI * ns0 / constants.EPSILON0
        M[SJ + 1, ind + 2] = -1j * qs_SI * ns0 / constants.EPSILON0
        M[SJ + 2, ind + 3] = -1j * qs_SI * ns0 / constants.EPSILON0

    # E(B) — Ampere coupling
    M[SJ + 0, SJ + 4] = constants.C2 * kz
    M[SJ + 1, SJ + 3] = -constants.C2 * kz
    M[SJ + 1, SJ + 5] = constants.C2 * kx
    M[SJ + 2, SJ + 4] = -constants.C2 * kx

    # B(E) — Faraday coupling
    M[SJ + 3, SJ + 1] = -kz
    M[SJ + 4, SJ + 0] = kz
    M[SJ + 4, SJ + 2] = -kx
    M[SJ + 5, SJ + 1] = kx

    return csr_matrix(M), None
