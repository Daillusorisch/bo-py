"""
Derived plasma quantities from input species parameters.

Computes cyclotron frequency, plasma frequency, thermal velocity, Debye length,
plasma beta, Alfven speed, and other derived quantities for each species.

Reference: bo_initialize.m lines 50-136
"""

import numpy as np
from numpy import sqrt

from bo.config.params import SpeciesParams
from bo.config import constants


def compute_species(
    species_list: list[SpeciesParams],
    B0: float,
    munit: float,
) -> list[dict]:
    """Compute all derived plasma quantities for each species.

    Args:
        species_list: List of SpeciesParams (raw input).
        B0: Background magnetic field (Tesla).
        munit: Unit mass (kg), for converting dimensionless mass to kg.

    Returns:
        List of dicts, one per species, containing all computed quantities.
        Keys include:
            qs, ms, ns, Tzs, Tps, vdsz, vdsx, vdsy, vdsr, nus, magnetized
            wps, wcs, vtzs, vtps, lambdaD, kD, rhocs
            betasz, betasp, cAs, rhoms, Psz, Psp
            lmdT (Tzs / Tps)
    """
    S = len(species_list)
    # Arrays
    qs = np.zeros(S, dtype=float)
    ms = np.zeros(S, dtype=float)
    ns = np.zeros(S, dtype=float)
    Tzs = np.zeros(S, dtype=float)
    Tps = np.zeros(S, dtype=float)
    vdsz = np.zeros(S, dtype=float)
    vdsx = np.zeros(S, dtype=float)
    vdsy = np.zeros(S, dtype=float)
    vdsr = np.zeros(S, dtype=float)
    nus = np.zeros(S, dtype=float)
    magnetized = np.zeros(S, dtype=int)
    alphas = np.zeros(S, dtype=float)
    Deltas = np.zeros(S, dtype=float)

    for s, sp in enumerate(species_list):
        qs[s] = sp.q
        ms[s] = sp.m
        ns[s] = sp.n
        Tzs[s] = sp.Tz
        Tps[s] = sp.Tp
        vdsz[s] = sp.vdz
        vdsx[s] = sp.vdx
        vdsy[s] = sp.vdy
        vdsr[s] = sp.vdr
        nus[s] = sp.nu
        magnetized[s] = sp.magnetized if B0 != 0.0 else 0
        alphas[s] = sp.alpha
        Deltas[s] = sp.Delta

    # Convert to SI (or normalized) using dynamic constants
    qs_SI = qs * constants.QE
    ms_SI = ms * munit
    Tzs_SI = Tzs * constants.QE / constants.KB
    Tps_SI = Tps * constants.QE / constants.KB
    vdsz_SI = vdsz * sqrt(constants.C2)
    vdsx_SI = vdsx * sqrt(constants.C2)
    vdsy_SI = vdsy * sqrt(constants.C2)
    vdsr_SI = vdsr * sqrt(constants.C2)

    # Derived quantities
    vtzs = sqrt(2.0 * constants.KB * Tzs_SI / ms_SI)
    vtps = sqrt(2.0 * constants.KB * Tps_SI / ms_SI)
    lambdaDs = sqrt(constants.EPSILON0 * constants.KB * Tzs_SI / (ns * qs_SI**2))
    kDs = 1.0 / lambdaDs
    wps = sqrt(ns * qs_SI**2 / ms_SI / constants.EPSILON0)
    wcs = B0 * qs_SI / ms_SI
    with np.errstate(divide="ignore", invalid="ignore"):
        rhocs = np.where(wcs != 0.0, sqrt(constants.KB * Tps_SI / ms_SI) / wcs, 0.0)

    # Beta values
    betasz = np.zeros(S, dtype=float)
    betasp = np.zeros(S, dtype=float)
    if B0 != 0.0:
        betasz = 2.0 * constants.MU0 * constants.KB * ns * Tzs_SI / (B0**2)
        betasp = 2.0 * constants.MU0 * constants.KB * ns * Tps_SI / (B0**2)

    # Alfven speed
    total_rhom = np.sum(ms_SI * ns)
    vA = 0.0
    if total_rhom > 0.0:
        vA = B0 / sqrt(constants.MU0 * total_rhom)

    rhoms = ms_SI * ns
    Psz = constants.KB * ns * Tzs_SI
    Psp = constants.KB * ns * Tps_SI
    cAs = np.zeros(S, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cAs = B0 / sqrt(constants.MU0 * ms_SI * ns)

    lmdT = Tzs_SI / Tps_SI

    result = []
    for s in range(S):
        result.append(
            {
                "qs": qs[s],
                "ms": ms[s],
                "ns": ns[s],
                "Tzs": Tzs[s],
                "Tps": Tps[s],
                "vdsz": vdsz[s],
                "vdsx": vdsx[s],
                "vdsy": vdsy[s],
                "vdsr": vdsr[s],
                "nus": nus[s],
                "magnetized": int(magnetized[s]),
                "alphas": alphas[s],
                "Deltas": Deltas[s],
                # SI quantities
                "qs_SI": qs_SI[s],
                "ms_SI": ms_SI[s],
                "Tzs_SI": Tzs_SI[s],
                "Tps_SI": Tps_SI[s],
                "vdsz_SI": vdsz_SI[s],
                "vdsx_SI": vdsx_SI[s],
                "vdsy_SI": vdsy_SI[s],
                "vdsr_SI": vdsr_SI[s],
                # Derived
                "wps": wps[s],
                "wcs": wcs[s],
                "vtzs": vtzs[s],
                "vtps": vtps[s],
                "lambdaD": lambdaDs[s],
                "kD": kDs[s],
                "rhocs": rhocs[s],
                "betasz": betasz[s],
                "betasp": betasp[s],
                "cAs": cAs[s],
                "rhoms": rhoms[s],
                "Psz": Psz[s],
                "Psp": Psp[s],
                "lmdT": lmdT[s],
            }
        )

    return result
