"""
Multi-fluid electromagnetic dispersion relation matrix builder (iem=3).

Implements the Xie2014 PDRF formulation for magnetized multi-fluid plasma.
Each species contributes 4 equations: dn_s, dvx_s, dvy_s, dvz_s.
Plus 6 field equations: Ex, Ey, Ez, Bx, By, Bz.

Reference: bo_fluid_matrix.m
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix

from bo.config import constants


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
    k = np.sqrt(kx**2 + kz**2)

    csz = fluid_data["csz"]
    csp = fluid_data["csp"]
    gammazs = fluid_data["gammazs"]
    gammaps = fluid_data["gammaps"]
    ifluidmodel = fluid_data.get("ifluidmodel", 1)

    for s in range(S):
        sp = species_data[s]
        ind = s * 4

        kvds = kx * sp["vdsx_SI"] + kz * sp["vdsz_SI"]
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

        # dn ~ n & v
        M[ind, ind] = kvds
        M[ind, ind + 1] = kx * ns0
        M[ind, ind + 3] = kz * ns0

        # dv ~ n
        M[ind + 1, ind] = kx * csp[s] ** 2 / ns0
        M[ind + 3, ind] = kz * csz[s] ** 2 / ns0

        # dv ~ v (diagonal)
        M[ind + 1, ind + 1] = kvds
        M[ind + 2, ind + 2] = kvds
        M[ind + 3, ind + 3] = kvds

        # dv ~ v (wcs coupling)
        M[ind + 2, ind + 1] = -1j * wcs_s
        M[ind + 1, ind + 2] = 1j * wcs_s

        # dv ~ E
        M[ind + 1, SJ + 0] = 1j * qs_SI / ms_SI
        M[ind + 2, SJ + 1] = 1j * qs_SI / ms_SI
        M[ind + 3, SJ + 2] = 1j * qs_SI / ms_SI

        # dv ~ B
        M[ind + 1, SJ + 3] = kz * (PszB0 - PspB0) / rhoms
        M[ind + 1, SJ + 4] = -1j * qs_SI / ms_SI * sp["vdsz_SI"]
        M[ind + 1, SJ + 5] = (
            1j * qs_SI / ms_SI * sp["vdsy_SI"]
            + (ifluidmodel == 2) * kx * PspB0 * (gammaps[s] - 1.0) / rhoms
        )
        M[ind + 2, SJ + 3] = 1j * qs_SI / ms_SI * sp["vdsz_SI"]
        M[ind + 2, SJ + 4] = kz * (PszB0 - PspB0) / rhoms
        M[ind + 2, SJ + 5] = -1j * qs_SI / ms_SI * sp["vdsx_SI"]
        M[ind + 3, SJ + 3] = (
            -1j * qs_SI / ms_SI * sp["vdsy_SI"]
            + kx * (PszB0 - PspB0) / rhoms * 1
        )
        M[ind + 3, SJ + 4] = 1j * qs_SI / ms_SI * sp["vdsx_SI"]
        M[ind + 3, SJ + 5] = (
            -(ifluidmodel == 2) * kz * PszB0 * (gammazs[s] - 1.0) / rhoms
        )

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
