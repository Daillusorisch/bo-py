"""
Normalization strategy for omega and k.

Mirrors bo_knwn.m from MATLAB. Supports multiple normalization modes:
  - default: wn = |wc(1)|, kn = wp(1)/c (most common)
  - total_wp: wn = sqrt(sum(wp^2)), kn = sqrt(sum(1/lambdaD^2)) (ES1D beam)
  - lambdaD1: kn = 1/lambdaD(1) (ES3D loss cone)
  - lambdaD_total: kn = 1/lambdaD_total (ring beam)
  - wc_kn: kn = |wc(1)|/c (Darwin model)
  - wpi_kn: kn = sqrt(sum(wp_i^2))/c (ion plasma frequency)
"""

import numpy as np
from numpy import sqrt


def compute_normalization(
    species_computed: list[dict],
    norm_mode: str = "default",
    ion_species_indices: list[int] | None = None,
    c2: float | None = None,
) -> dict:
    """Compute normalized frequency wn and wavenumber kn.

    Args:
        species_computed: List of per-species computed quantities.
        norm_mode: One of "default", "total_wp", "lambdaD1", "lambdaD_total", "wc_kn", "wpi_kn".
        ion_species_indices: Indices of ion species for "wpi_kn" mode.

    Returns:
        dict with keys: wn, kn
    """
    if len(species_computed) == 0:
        return {"wn": 1.0, "kn": 1.0}
    if c2 is None:
        c2 = species_computed[0].get("units_c2")
    if c2 is None:
        from bo.core.units import UnitSystem

        c2 = UnitSystem.si().c2

    s0 = species_computed[0]
    wcs1 = abs(s0["wcs"])
    wps1 = s0["wps"]

    # --- wn (frequency normalization) ---
    if norm_mode == "total_wp":
        wps_all = np.array([sp["wps"] for sp in species_computed])
        wn = sqrt(np.sum(wps_all**2))
    elif wcs1 < 1e-30:
        wn = wps1
    else:
        wn = wcs1

    # --- kn (wavenumber normalization) ---
    if norm_mode == "total_wp":
        lds = np.array([sp["lambdaD"] for sp in species_computed])
        kn = sqrt(np.sum(1.0 / lds**2))
    elif norm_mode == "lambdaD1":
        kn = 1.0 / s0["lambdaD"]
    elif norm_mode == "lambdaD_total":
        lds = np.array([sp["lambdaD"] for sp in species_computed])
        ld_total = 1.0 / sqrt(np.sum(1.0 / lds**2))
        kn = 1.0 / ld_total
    elif norm_mode == "wc_kn":
        kn = wcs1 / sqrt(c2)
    elif norm_mode == "wpi_kn":
        if ion_species_indices is None:
            ion_species_indices = [0]
        wps_ions = np.array([species_computed[i]["wps"] for i in ion_species_indices])
        wpi = sqrt(np.sum(wps_ions**2))
        kn = wpi / sqrt(c2)
    else:
        kn = wps1 / sqrt(c2)

    return {"wn": wn, "kn": kn}
