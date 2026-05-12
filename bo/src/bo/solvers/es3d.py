"""
ES3D (Electrostatic 3D) kinetic dispersion relation matrix builder.

Builds the eigenvalue matrix M for the electrostatic case (iem=0).
The ES3D formulation is simpler than EM3D: a scalar potential equation
with a single field variable E.

Reference: bo_es3d_matrix.m
"""

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

from bo.solvers.em3d import (
    bessel_harmonic_coefficients,
    integral_harmonic_coefficients,
)
from bo.utils.jpole import get_jpole_coeffs


def es3d_unmagnetized_response(
    branch_weight: float,
    plasma_frequency_squared: float,
    pole_weight: complex,
    pole: complex,
    projected_thermal_speed: float,
) -> complex:
    """Compute the ES3D scalar response for one unmagnetized pole."""
    return (
        2.0
        * branch_weight
        * plasma_frequency_squared
        * pole_weight
        * pole
        / projected_thermal_speed
    )


def es3d_magnetized_response(
    branch_weight: float,
    plasma_frequency_squared: float,
    pole_weight: complex,
    harmonic_coefficient: float,
    kz: float,
    vt_parallel: float,
    pole: complex,
    n: int,
    gyrofrequency: float,
    vt_perp: float,
    k_squared: float,
) -> complex:
    """Compute the ES3D scalar response for one magnetized pole."""
    return (
        branch_weight
        * plasma_frequency_squared
        * pole_weight
        * (
            harmonic_coefficient * kz / vt_parallel * pole
            + harmonic_coefficient * n * gyrofrequency / (vt_perp**2)
        )
        / k_squared
    )


def build_es3d_matrix(
    kx: float,
    kz: float,
    plasma,
    J: int = 8,
    N_default: int = 3,
) -> tuple:
    """Build the ES3D eigenvalue matrix M (λX = MX).

    For electrostatic case, the matrix is size NN = SNJ + 1, where
    SNJ = sum(Ns) * J.

    Args:
        kx: Perpendicular wavenumber (1/m).
        kz: Parallel wavenumber (1/m).
        plasma: Typed derived plasma state.
        J: J-pole order.
        N_default: Harmonic half-width for magnetized species.

    Returns:
        (M, None) — M is scipy.sparse.csr_matrix, None means no MB matrix.
    """
    solver_species = plasma.solver_species
    distribution = plasma.distribution_state
    S = len(solver_species)
    bj, cj = get_jpole_coeffs(J)
    k = np.sqrt(kx**2 + kz**2)

    if kx == 0.0:
        kx = 1e-30

    # Determine magnetized/unmagnetized indices
    jds = [s for s in range(S) if not solver_species[s].magnetized]
    jds_set = set(jds)

    # Number of harmonics per species
    N_harm = N_default
    Ns = np.zeros(S, dtype=int)
    Nss = np.zeros(S, dtype=int)  # half-width of harmonics

    for s in range(S):
        if s in jds_set:
            Ns[s] = distribution.nrsab[s]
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
        sp = solver_species[s]
        wps2 = sp.plasma_frequency**2
        vtzs = sp.thermal_parallel
        wcs_s = sp.gyrofrequency
        vdsx_si = sp.drift_x * np.sqrt(sp.units_c2)
        vdsz_si = sp.drift_parallel * np.sqrt(sp.units_c2)
        nus = sp.collision_frequency

        vtpsab = distribution.vtpsab
        rsab = distribution.rsab
        Asab = distribution.Asab
        kvtsab_arr = np.array(
            [
                np.sqrt((kx * vtpsab[0, :]) ** 2 + (kz * vtzs) ** 2),
                np.sqrt((kx * vtpsab[1, :]) ** 2 + (kz * vtzs) ** 2),
            ]
        )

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
            asab_val = kx * distribution.rhocsab[:, s] * np.sqrt(2.0)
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
                    for iab in range(distribution.nrsab[s]):
                        Anab0 = _compute_An(
                            n, asab_val[iab],
                            distribution.bsab[iab, s],
                            Asab[iab, s],
                            ring_beam=(sp.ring_drift != 0.0),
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
