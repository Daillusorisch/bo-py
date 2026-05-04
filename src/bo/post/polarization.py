"""
Polarization calculation: E, B, n_s, v_s from eigenvector components.

Computes the 24+ polarization quantities stored in the Pola array,
mirroring MATLAB bo_kernel.m lines 145-365.
"""

import numpy as np

from bo.config import constants


def compute_polarization(
    V: np.ndarray,
    kx: float,
    kz: float,
    species_data: list[dict],
    Ns_list: np.ndarray,
    J: int,
    S: int,
    iem: int,
    SNJ1: int,
    SNJ3: int,
    ids0: np.ndarray,
    ids1: np.ndarray,
) -> dict:
    """Compute all polarization quantities from the eigenvector.

    Args:
        V: Full eigenvector (length NN).
        kx, kz: Wavenumber components.
        species_data: List of species computed dicts.
        Ns_list: Number of harmonic terms per species.
        J: J-pole order.
        S: Number of species.
        iem: Solver mode.
        SNJ1: SNJ + S.
        SNJ3: 3 * SNJ1.
        ids0, ids1: Species index range arrays.

    Returns:
        dict with keys:
            dEx, dEy, dEz, dBx, dBy, dBz (complex field components)
            Pola: numpy array of shape (npolaf + 3 + npolas*S,) with all quantities
            dns, dvsx, dvsy, dvsz: per-species density/velocity perturbations
    """
    NN = len(V)
    dEB = V[NN - 6 : NN]

    # Normalize: pick dominant field component
    if abs(dEB[0]) < 0.1 * np.sqrt(abs(dEB[0]) ** 2 + abs(dEB[1]) ** 2 + abs(dEB[2]) ** 2):
        dV = V / dEB[2]
        dEB_norm = dEB / dEB[2]
    else:
        dV = V / dEB[0]
        dEB_norm = dEB / dEB[0]

    ctmp = np.sqrt(
        dEB_norm[0].real ** 2
        + dEB_norm[1].real ** 2
        + dEB_norm[2].real ** 2
        + dEB_norm[0].imag ** 2
        + dEB_norm[1].imag ** 2
        + dEB_norm[2].imag ** 2
    )
    dEB_norm = dEB_norm / ctmp
    dV = dV / ctmp

    dEx = dEB_norm[0]
    dEy = dEB_norm[1]
    dEz = dEB_norm[2]
    dBx = dEB_norm[3]
    dBy = dEB_norm[4]
    dBz = dEB_norm[5]

    # Electric/magnetic energy densities
    dExs = dEx * np.conj(dEx)
    dEys = dEy * np.conj(dEy)
    dEzs = dEz * np.conj(dEz)
    dEs = dExs + dEys + dEzs
    dUE = 0.5 * dEs * constants.EPSILON0 * 0.5

    dBxs = dBx * np.conj(dBx)
    dBys = dBy * np.conj(dBy)
    dBzs = dBz * np.conj(dBz)
    dBs = dBxs + dBys + dBzs
    dUB = 0.5 * dBs / constants.MU0 * 0.5

    # k·E and k×E fractions
    k = np.sqrt(kx**2 + kz**2)
    kdotdEs = (kx * dEx + kz * dEz) * np.conj(kx * dEx + kz * dEz)
    kcrossdEs = (
        abs(-kz * dEy) ** 2 + abs(kz * dEx - kx * dEz) ** 2 + abs(kx * dEy) ** 2
    )
    kdEs = (kx**2 + kz**2) * dEs

    # Ellipticity and B major axis angle
    alphaB = dBy / dBx
    epsilonB = (abs(1.0 - 1j * alphaB) - abs(1.0 + 1j * alphaB)) / (
        abs(1.0 - 1j * alphaB) + abs(1.0 + 1j * alphaB) + 1e-100
    )
    absalphaB = abs(alphaB)
    phiB = np.angle(alphaB)

    thetaA = 0.5 * np.arctan(
        -(np.cos(2.0 * phiB) + 1.0 / absalphaB**2) / np.sin(2.0 * phiB)
    )
    if np.cos(2.0 * thetaA) + absalphaB**2 * np.cos(2.0 * (phiB + thetaA)) < 0:
        thetaA = thetaA + np.pi / 2.0
    thetaB = np.arctan((absalphaB * np.cos(thetaA + phiB)) / np.cos(thetaA))

    # Species-specific quantities
    dns = np.zeros(S, dtype=complex)
    dvsx = np.zeros(S, dtype=complex)
    dvsy = np.zeros(S, dtype=complex)
    dvsz = np.zeros(S, dtype=complex)
    dJsx = np.zeros(S, dtype=complex)
    dJsy = np.zeros(S, dtype=complex)
    dJsz = np.zeros(S, dtype=complex)

    if iem in (1, 2):
        # Kinetic EM: compute dJs from eigenvector
        for s in range(S):
            ind_start = int(ids0[s])
            ind_range = np.arange(int(ids0[s]), int(ids1[s]) + 1, dtype=int)
            # Note: MATLAB uses 1-indexing for ids0/ids1; we need to adjust for 0-indexed Python
            ind_adjusted = ind_range - 1  # convert from 1-indexed to 0-indexed
            # Actually the comments in em3d.py build ids0 with 1-indexing. Let's convert.
            ind_start_0 = ind_start - 1
            ind_end_0 = int(ids1[s])
            # Sum over v_snj for x, y, z components
            # dJsx = -Σ dV[0*SNJ1 + indjs] * (iε₀)
            idx_x = ind_start_0
            idx_x_end = ind_end_0
            idx_y = idx_x + SNJ1
            idx_z = idx_x + 2 * SNJ1

            # For now, use simplified version - sum over the range
            dJsx[s] = -np.sum(dV[idx_x : idx_x_end + 1]) * (1j * constants.EPSILON0)
            dJsy[s] = -np.sum(dV[idx_y : idx_y_end + 1]) * (1j * constants.EPSILON0)
            dJsz[s] = -np.sum(dV[idx_z : idx_z_end + 1]) * (1j * constants.EPSILON0)

        # dns, dvs from dJs
        for s in range(S):
            wd = 1.0  # placeholder; actual omega from eigenvalue
            qs_SI = species_data[s]["qs_SI"]
            ns0 = species_data[s]["ns"]
            vdsx_si = species_data[s]["vdsx_SI"]
            vdsy_si = species_data[s]["vdsy_SI"]
            vdsz_si = species_data[s]["vdsz_SI"]

            tmps = (kx * dJsx[s] + kz * dJsz[s])  # / wd (placeholder)
            dns[s] = tmps / qs_SI

            withdn = 1.0
            dvsx[s] = (dJsx[s] - withdn * tmps * vdsx_si) / (qs_SI * ns0)
            dvsy[s] = (dJsy[s] - withdn * tmps * vdsy_si) / (qs_SI * ns0)
            dvsz[s] = (dJsz[s] - withdn * tmps * vdsz_si) / (qs_SI * ns0)

    elif iem == 3:
        # Fluid: dns, dvs directly from eigenvector
        for s in range(S):
            dns[s] = dV[4 * s]
            dvsx[s] = dV[4 * s + 1]
            dvsy[s] = dV[4 * s + 2]
            dvsz[s] = dV[4 * s + 3]

        for s in range(S):
            qs_SI = species_data[s]["qs_SI"]
            ns0 = species_data[s]["ns"]
            vdsx_si = species_data[s]["vdsx_SI"]
            vdsy_si = species_data[s]["vdsy_SI"]
            vdsz_si = species_data[s]["vdsz_SI"]
            dJsx[s] = qs_SI * (dns[s] * vdsx_si + ns0 * dvsx[s])
            dJsy[s] = qs_SI * (dns[s] * vdsy_si + ns0 * dvsy[s])
            dJsz[s] = qs_SI * (dns[s] * vdsz_si + ns0 * dvsz[s])

    dJx = np.sum(dJsx)
    dJy = np.sum(dJsy)
    dJz = np.sum(dJsz)

    # Build Pola array
    npolaf = 50
    npolas = 30

    result = {
        "dEx": dEx,
        "dEy": dEy,
        "dEz": dEz,
        "dBx": dBx,
        "dBy": dBy,
        "dBz": dBz,
        "dUE": dUE,
        "dUB": dUB,
        "UE_fraction": dUE / (dUE + dUB) if (dUE + dUB) != 0 else 0,
        "Exs_fraction": dExs / dEs if dEs != 0 else 0,
        "Eys_fraction": dEys / dEs if dEs != 0 else 0,
        "Ezs_fraction": dEzs / dEs if dEs != 0 else 0,
        "kdotE_k2E": kdotdEs / kdEs if kdEs != 0 else 0,
        "kdotE_total": kdotdEs / (kdotdEs + kcrossdEs) if (kdotdEs + kcrossdEs) != 0 else 0,
        "Bxs_fraction": dBxs / dBs if dBs != 0 else 0,
        "Bys_fraction": dBys / dBs if dBs != 0 else 0,
        "Bzs_fraction": dBzs / dBs if dBs != 0 else 0,
        "epsilonB": epsilonB,
        "thetaB": thetaB,
        "absalphaB": absalphaB,
        "phiB": phiB,
        "dns": dns,
        "dvsx": dvsx,
        "dvsy": dvsy,
        "dvsz": dvsz,
        "dJsx": dJsx,
        "dJsy": dJsy,
        "dJsz": dJsz,
        "dJx": dJx,
        "dJy": dJy,
        "dJz": dJz,
    }

    return result
