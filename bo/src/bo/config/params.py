"""
Data-class definitions for simulation and species parameters.

Corresponds to inputs from bo.in (species data) and bo_setup.m (simulation control).
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpeciesParams:
    """Parameters for a single plasma species.

    Mirrors the 13 columns of the original bo.in file.
    """

    q: float  # charge in units of e
    m: float  # mass in units of munit
    n: float  # density, m^-3
    Tz: float  # parallel temperature, eV
    Tp: float  # perpendicular temperature, eV
    alpha: float = 1.0  # loss-cone size / anisotropy parameter
    Delta: float = 1.0  # loss-cone depth (0 = max loss cone, 1 = no loss cone)
    vdz: float = 0.0  # parallel drift velocity, vdz/c
    vdx: float = 0.0  # perpendicular drift velocity x, vdx/c
    vdy: float = 0.0  # perpendicular drift velocity y, vdy/c
    vdr: float = 0.0  # ring beam drift velocity, vdr/c
    nu: float = 0.0  # Krook collision frequency, s^-1
    magnetized: int = 1  # 1 = magnetized, 0 = unmagnetized


@dataclass
class FluidParams:
    """Extra parameters for fluid mode (iem=3)."""

    gammaz: float = 1.0  # parallel polytrope exponent
    gammap: float = 1.0  # perpendicular polytrope exponent


@dataclass
class SimulationParams:
    """Top-level simulation configuration.

    Maps to the parameters set in bo_setup.m.
    """

    # --- Solver mode ---
    iem: int = 1  # 0=ES3D, 1=EM3D, 2=Darwin, 3=Fluid
    sp: int = 0  # 0=eig(all), 1=eigs(nw around wg), 2=eigs(one per wg)
    B0: float = 0.0  # background magnetic field, Tesla
    savepath: str = "./output/"

    # --- Kinetic mode parameters (iem ≠ 3) ---
    N: int = 3  # number of harmonics
    J: int = 8  # J-pole order: 2, 3, 4, 8, 12, 16, 24
    imethod: int = 1  # 0=add wps2 to all species diag; 1=only unmagnetized (faster convergence)
    sp_N_override: np.ndarray | None = None  # per-species N overrides [species_idx, N]
    wg0: complex = 0.0j  # initial guess omega / omega_n (for sp=1,2)
    wg0_list: list[complex] | None = None  # multiple initial guesses (for sp=2)

    # --- Fluid mode parameters (iem = 3) ---
    gamma0_para: float = 1.0  # default parallel polytrope exponent
    gamma0_perp: float = 1.0  # default perpendicular polytrope exponent
    sp_gamma_override: np.ndarray | None = None  # per-species gamma overrides

    # --- Parameter scan ---
    ipa: int = 1  # parameter a: 1=k, 2=theta, 3=kz, 4=kx
    ipb: int = 1  # parameter b: same coding
    iloga: bool = False  # log scale for parameter a
    ilogb: bool = False  # log scale for parameter b
    pa_range: tuple[float, float, float] = (0.01, 1.0, 0.01)  # (start, stop, step)
    pb_range: tuple[float, float, float] = (0.0, 0.0, 1.0)  # (start, stop, step)

    # --- Output ---
    iout: int = 2  # 0=skip, 1=omega only, 2=omega + polarizations
    jsetplot: bool = False  # manual y-axis limits
    yrmin: float = -1.0
    yrmax: float = 1.0
    yimin: float = -0.02
    yimax: float = 0.05

    # --- Normalization ---
    munit: float = 1.6726219e-27  # unit mass, default proton mass
    norm_mode: str = "default"
    ion_species_indices: list[int] | None = None

    # --- Species list ---
    species: list[SpeciesParams] = field(default_factory=list)

    @property
    def S(self) -> int:
        """Number of species."""
        return len(self.species)
