"""Public BO entry functions.

This module intentionally exposes only the functions users should need for the
current compatibility layer. It is a thin facade over the existing
configuration loader and simulation runner while the internals are refactored.
"""

from bo.config.io import load_config, load_simulation_config
from bo.config.params import SimulationParams, SpeciesParams
from bo.core.plasma import DerivedPlasma, DerivedSpecies, LossConeState, Normalization, PlasmaState
from bo.core.public_models import ScanConfig, SimulationConfig, SolverConfig, Species
from bo.core.solve import solve_at
from bo.core.units import UnitSystem
from bo.core.wave import WaveVector
from bo.dispersion import DispersionOperator, EM3DModel, ES3DModel, FluidModel
from bo.eigensolve import EigenResult, EigenSolveOptions, Mode, ModeMatcher, ScipyEigenSolver
from bo.scan import DispersionScanner, ScanPoint, ScanResult
from bo.simulation import run_simulation

__all__ = [
    "DispersionOperator",
    "DispersionScanner",
    "EM3DModel",
    "DerivedPlasma",
    "DerivedSpecies",
    "ES3DModel",
    "EigenResult",
    "EigenSolveOptions",
    "FluidModel",
    "LossConeState",
    "Mode",
    "ModeMatcher",
    "Normalization",
    "PlasmaState",
    "ScanConfig",
    "ScanPoint",
    "ScanResult",
    "ScipyEigenSolver",
    "SimulationConfig",
    "SimulationParams",
    "SolverConfig",
    "Species",
    "SpeciesParams",
    "UnitSystem",
    "WaveVector",
    "load_config",
    "load_simulation_config",
    "run_simulation",
    "solve_at",
]
