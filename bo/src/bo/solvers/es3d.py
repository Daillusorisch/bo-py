"""
ES3D (Electrostatic 3D) kinetic dispersion relation matrix builder.

Builds the eigenvalue matrix M for the electrostatic case (iem=0).
The ES3D formulation is simpler than EM3D: a scalar potential equation
with a single field variable E.

Reference: bo_es3d_matrix.m
"""

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

from bo.solvers.em3d_math import (
    bessel_harmonic_coefficients,
    integral_harmonic_coefficients,
)
from bo.solvers.es3d_math import (
    es3d_magnetized_response,
    es3d_unmagnetized_response,
)
from bo.utils.jpole import get_jpole_coeffs


def build_es3d_matrix(
    kx: float,
    kz: float,
    species_data: list[dict],
    lcone_data: dict,
    J: int = 8,
    N_default: int = 3,
) -> tuple:
    """Build the ES3D eigenvalue matrix M (λX = MX).

    For electrostatic case, the matrix is size NN = SNJ + 1, where
    SNJ = sum(Ns) * J.

    Args:
        kx: Perpendicular wavenumber (1/m).
        kz: Parallel wavenumber (1/m).
        species_data: List of per-species computed dicts.
        lcone_data: Loss cone parameters from physics/losscone.py.
        J: J-pole order.
        N_override: Optional per-species N override.

    Returns:
        (M, None) — M is scipy.sparse.csr_matrix, None means no MB matrix.
    """
    S = len(species_data)
    bj, cj = get_jpole_coeffs(J)
    k = np.sqrt(kx**2 + kz**2)

    if kx == 0.0:
        kx = 1e-30

    # Determine magnetized/unmagnetized indices
    jds = [s for s in range(S) if species_data[s]["magnetized"] == 0]
    jds_set = set(jds)

    # Number of harmonics per species
    N_harm = N_default
    Ns = np.zeros(S, dtype=int)
    Nss = np.zeros(S, dtype=int)  # half-width of harmonics

    for s in range(S):
        if s in jds_set:
            Ns[s] = lcone_data["nrsab"][s]
            Nss[s] = 0
        else:
            Ns[s] = 2 * N_harm + 1
            Nss[s] = N_harm

    SNJ = int(np.sum(Ns)) * J
    NN = SNJ + 1

    M = lil_matrix((NN, NN), dtype=complex)
    csnj = np.zeros(SNJ, dtype=complex)
    bsnj = np.zeros(SNJ, dtype=complex)

    snj = 0

    # Handle kz < 0 by flipping cj sign
    if kz < 0:
        czjj = -cj
    else:
        czjj = cj.copy()

    for s in range(S):
        sp = species_data[s]
        wps2 = sp["wps"] ** 2
        vtzs = sp["vtzs"]
        wcs_s = sp["wcs"]
        vdsx_si = sp["vdsx_SI"]
        vdsz_si = sp["vdsz_SI"]
        nus = sp["nus"]

        vtpsab = lcone_data["vtpsab"]
        kvtsab2 = lcone_data.get("kvtsab2", None)

        rsab = lcone_data["rsab"]
        Asab = lcone_data["Asab"]

        if kvtsab2 is None:
            kvtsab2_0 = (kx * vtpsab[0, :]) ** 2 + (kz * vtzs) ** 2
            kvtsab2_1 = (kx * vtpsab[1, :]) ** 2 + (kz * vtzs) ** 2
            kvtsab2_arr = np.array([kvtsab2_0, kvtsab2_1])
            kvtsab_arr = np.sqrt(kvtsab2_arr)
        else:
            kvtsab_arr = np.sqrt(kvtsab2)

        if s in jds_set:
            # --- Unmagnetized species ---
            n_iter = range(Ns[s])  # 1 or 2
            for n_idx in n_iter:
                iab = n_idx
                for j in range(J):
                    # snj determines position in csnj/bsnj arrays
                    kvts_val = kvtsab_arr[iab, s]
                    csnj[snj] = (
                        cj[j] * kvts_val
                        + kz * vdsz_si
                        + kx * vdsx_si
                        - 1j * nus
                    )
                    bsnj[snj] = es3d_unmagnetized_response(
                        branch_weight=rsab[iab, s],
                        plasma_frequency_squared=wps2,
                        pole_weight=bj[j],
                        pole=cj[j],
                        projected_thermal_speed=kvts_val,
                    )
                    snj += 1
        else:
            # --- Magnetized species ---
            asab_val = kx * lcone_data["rhocsab"][:, s] * np.sqrt(2.0)
            n_iter = range(-Nss[s], Nss[s] + 1)

            for n in n_iter:
                for j in range(J):
                    csnj[snj] = (
                        czjj[j] * kz * vtzs
                        + kz * vdsz_si
                        + kx * vdsx_si
                        - 1j * nus
                        + n * wcs_s
                    )
                    # Accumulate over loss cone sub-distributions
                    for iab in range(lcone_data["nrsab"][s]):
                        Anab0 = _compute_An(
                            n, asab_val[iab],
                            lcone_data["bsab"][iab, s],
                            Asab[iab, s],
                            ring_beam=(sp["vdsr"] != 0.0),
                        )

                        bsnj[snj] += es3d_magnetized_response(
                            branch_weight=rsab[iab, s],
                            plasma_frequency_squared=wps2,
                            pole_weight=bj[j],
                            harmonic_coefficient=Anab0,
                            kz=kz,
                            vt_parallel=vtzs,
                            pole=czjj[j],
                            n=n,
                            gyrofrequency=wcs_s,
                            vt_perp=vtpsab[iab, s],
                            k_squared=k**2,
                        )
                    snj += 1

    # --- Assemble the sparse matrix M ---
    for idx in range(SNJ):
        # (n_snj, n_snj) diagonal
        M[idx, idx] = csnj[idx]
        # (n_snj, E) — coupling to the last row/column
        M[idx, NN - 1] = bsnj[idx]
        # (E, n_snj)
        M[NN - 1, idx] = -csnj[idx]

    # (E, E) diagonal term
    M[NN - 1, NN - 1] = -np.sum(bsnj)

    return csr_matrix(M), None


def _compute_An(n, asab_val, bs_val, As_val, ring_beam=False):
    """Compute A_n coefficient for magnetized species."""
    if not ring_beam:
        return bessel_harmonic_coefficients(n, asab_val, As_val).An
    return integral_harmonic_coefficients(n, asab_val, bs_val, As_val).An
