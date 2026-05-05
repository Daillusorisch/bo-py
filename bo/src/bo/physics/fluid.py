"""
Fluid model parameters for the multi-fluid electromagnetic solver (iem=3).

Computes sound speeds and polytrope exponent arrays from species data.

Reference: bo_initialize.m lines 111-136
"""

import numpy as np
from numpy import sqrt


def compute_fluid_params(
    species_computed: list[dict],
    gamma_para: float,
    gamma_perp: float,
) -> dict:
    """Compute fluid-specific parameters: sound speeds, polytrope exponents.

    Args:
        species_computed: List of per-species dicts from physics/species.py.
        gamma_para: Default parallel polytrope exponent.
        gamma_perp: Default perpendicular polytrope exponent.

    Returns:
        dict with keys:
            gammazs: shape (S,), parallel polytrope exponents.
            gammaps: shape (S,), perpendicular polytrope exponents.
            csz: shape (S,), parallel sound speed (m/s).
            csp: shape (S,), perpendicular sound speed (m/s).
            ifluidmodel: int, fluid closure model (=1 Xie2014 adiabatic).
    """
    S = len(species_computed)
    gammazs = np.full(S, gamma_para)
    gammaps = np.full(S, gamma_perp)

    csz = np.zeros(S)
    csp = np.zeros(S)

    for i, sp in enumerate(species_computed):
        Psz = sp["Psz"]
        Psp = sp["Psp"]
        rhoms = sp["rhoms"]
        if rhoms > 0:
            csz[i] = sqrt(gammazs[i] * Psz / rhoms)
            csp[i] = sqrt(gammaps[i] * Psp / rhoms)

    return {
        "gammazs": gammazs,
        "gammaps": gammaps,
        "csz": csz,
        "csp": csp,
        "ifluidmodel": 1,  # Xie2014 adiabatic model
    }
