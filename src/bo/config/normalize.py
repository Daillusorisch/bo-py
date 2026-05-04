"""
Normalization strategy for ω and k.

Provides the same defaults as bo_knwn.m:
    ω_n = |ω_c| of first species
    k_n = ω_{p1} / c
"""

import numpy as np
from numpy import sqrt

from bo.config.params import SimulationParams
from bo.config.constants import C2, EPSILON0


def compute_normalization(sim: SimulationParams, species_computed: list[dict]) -> dict:
    """Compute normalized frequency ω_n and wavenumber k_n.

    Args:
        sim: Simulation parameters.
        species_computed: List of per-species computed quantities (from physics/species.py).
            Each dict contains at least: wcs, wps, n, q.

    Returns:
        dict with keys:
            wn: normalized frequency (rad/s), default = |ω_c| of 1st species
            kn: normalized wavenumber (1/m), default = ω_{p1} / c
    """
    if len(species_computed) == 0:
        return {"wn": 1.0, "kn": 1.0}

    s0 = species_computed[0]
    wcs1 = abs(s0["wcs"])
    wps1 = s0["wps"]

    if wcs1 < 1e-30:
        # Unmagnetized case: normalize by ω_p and ω_p/c
        wn = wps1
    else:
        wn = wcs1

    kn = wps1 / sqrt(C2)

    return {"wn": wn, "kn": kn}
