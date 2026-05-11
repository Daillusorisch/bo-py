"""
Loss cone distribution parameters.

Computes the two-component distribution ratios (r_sa, r_sb) and normalization
coefficients (A_sab) for the loss cone distribution model.

Reference: bo_initialize.m lines 26-37, 95-105
"""

import numpy as np
from numpy import pi, sqrt
from scipy.special import erfc


def compute_losscone_params(
    alphas: np.ndarray,
    Deltas: np.ndarray,
    Tps: np.ndarray,
    ms: np.ndarray,
    vdsr: np.ndarray,
    wcs: np.ndarray,
    kB: float,
) -> dict:
    """Compute loss cone distribution parameters for all species.

    Args:
        alphas: Loss-cone size/anisotropy per species, shape (S,).
        Deltas: Loss-cone depth per species, shape (S,).
        Tps: Perpendicular temperature per species (K), shape (S,).
        ms: Mass per species (kg), shape (S,).
        vdsr: Ring beam drift velocity per species (m/s), shape (S,).
        wcs: Cyclotron frequency per species (rad/s), shape (S,).
        kB: Boltzmann constant.

    Returns:
        dict with keys:
            nrsab: shape (S,), number of sub-distributions (1 or 2).
            rsab: shape (2, S), distribution ratios.
            Tpsab: shape (2, S), perp temperature for sub-distributions a and b.
            vtpsab: shape (2, S), perp thermal velocity for sub-distributions.
            lmdTab: shape (2, S), T_para / T_perp for sub-distributions.
            rhocsab: shape (2, S), cyclotron radius for sub-distributions.
            bsab: shape (2, S), vdr / vtpsab for ring beam calculation.
            Asab: shape (2, S), normalization coefficient for F(v_perp).
    """
    S = len(alphas)
    nrsab = np.ones(S, dtype=int)
    rsab = np.zeros((2, S))
    rsab[0, :] = 1.0

    for s in range(S):
        if alphas[s] == 1.0 or Deltas[s] == 1.0:
            # No loss cone
            rsab[0, s] = 1.0
            rsab[1, s] = 0.0
            nrsab[s] = 1
        else:
            rsab[0, s] = (1.0 - alphas[s] * Deltas[s]) / (1.0 - alphas[s])
            rsab[1, s] = alphas[s] * (Deltas[s] - 1.0) / (1.0 - alphas[s])
            nrsab[s] = 2

    Tpsab = np.zeros((2, S))
    Tpsab[0, :] = Tps
    Tpsab[1, :] = alphas * Tps

    vtpsab = sqrt(2.0 * kB * Tpsab / ms[np.newaxis, :])

    rhocsab = np.zeros((2, S))
    with np.errstate(divide="ignore", invalid="ignore"):
        rhocsab[0, :] = sqrt(kB * Tpsab[0, :] / ms) / wcs
        rhocsab[1, :] = sqrt(kB * Tpsab[1, :] / ms) / wcs

    bsab = np.zeros((2, S))
    with np.errstate(divide="ignore", invalid="ignore"):
        bsab[0, :] = vdsr / vtpsab[0, :]
        bsab[1, :] = vdsr / vtpsab[1, :]

    Asab = np.zeros((2, S))
    for iab in range(2):
        for s in range(S):
            b_val = bsab[iab, s]
            Asab[iab, s] = np.exp(-(b_val**2)) + sqrt(pi) * b_val * erfc(-b_val)

    return {
        "nrsab": nrsab,
        "rsab": rsab,
        "Tpsab": Tpsab,
        "vtpsab": vtpsab,
        "lmdTab": _compute_lmdTab(Tpsab),
        "rhocsab": rhocsab,
        "bsab": bsab,
        "Asab": Asab,
    }


def _compute_lmdTab(Tpsab: np.ndarray) -> np.ndarray:
    """Compute T_para/T_perp ratio placeholder.
    The actual Tzs tensor is expected to be broadcast-conformable.
    This returns a shape-(2,S) array where the caller fills actual values.
    """
    return np.zeros_like(Tpsab)
