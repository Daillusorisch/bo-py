"""
Derived plasma quantities from input species parameters.

Computes cyclotron frequency, plasma frequency, thermal velocity, Debye length,
plasma beta, Alfven speed, and other derived quantities for each species.

Reference: bo_initialize.m lines 50-136
"""

import numpy as np
from numpy import sqrt


def compute_species(
    species_list,
    B0: float,
    munit: float,
    units=None,
) -> list[dict]:
    """Compute all derived plasma quantities for each species.

    Args:
        species_list: Iterable of public Species input models.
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
    if units is None:
        from bo.core.units import UnitSystem

        units = UnitSystem.si()
    c2 = units.c2
    epsilon0 = units.epsilon0
    mu0 = units.mu0
    kB = units.kB
    qe = units.qe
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
        qs[s] = sp.charge_number
        ms[s] = sp.mass_number
        ns[s] = sp.density
        Tzs[s] = sp.temperature_parallel
        Tps[s] = sp.temperature_perp
        vdsz[s] = sp.drift_parallel
        vdsx[s] = sp.drift_x
        vdsy[s] = sp.drift_y
        vdsr[s] = sp.ring_drift
        nus[s] = sp.collision_frequency
        magnetized[s] = int(sp.magnetized) if B0 != 0.0 else 0
        alphas[s] = sp.losscone_alpha
        Deltas[s] = sp.losscone_delta

    # Convert to SI (or normalized) using the explicit unit-system value.
    qs_SI = qs * qe
    ms_SI = ms * munit
    Tzs_SI = Tzs * qe / kB
    Tps_SI = Tps * qe / kB
    vdsz_SI = vdsz * sqrt(c2)
    vdsx_SI = vdsx * sqrt(c2)
    vdsy_SI = vdsy * sqrt(c2)
    vdsr_SI = vdsr * sqrt(c2)

    # Derived quantities
    vtzs = sqrt(2.0 * kB * Tzs_SI / ms_SI)
    vtps = sqrt(2.0 * kB * Tps_SI / ms_SI)
    lambdaDs = sqrt(epsilon0 * kB * Tzs_SI / (ns * qs_SI**2))
    kDs = 1.0 / lambdaDs
    wps = sqrt(ns * qs_SI**2 / ms_SI / epsilon0)
    wcs = B0 * qs_SI / ms_SI
    with np.errstate(divide="ignore", invalid="ignore"):
        rhocs = np.where(wcs != 0.0, sqrt(kB * Tps_SI / ms_SI) / wcs, 0.0)

    # Beta values
    betasz = np.zeros(S, dtype=float)
    betasp = np.zeros(S, dtype=float)
    if B0 != 0.0:
        betasz = 2.0 * mu0 * kB * ns * Tzs_SI / (B0**2)
        betasp = 2.0 * mu0 * kB * ns * Tps_SI / (B0**2)

    rhoms = ms_SI * ns
    Psz = kB * ns * Tzs_SI
    Psp = kB * ns * Tps_SI
    cAs = np.zeros(S, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cAs = B0 / sqrt(mu0 * ms_SI * ns)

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
                "units_c2": c2,
                "units_epsilon0": epsilon0,
                "units_mu0": mu0,
                "units_kB": kB,
                "units_qe": qe,
            }
        )

    return result
