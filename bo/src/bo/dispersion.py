"""Public dispersion model wrappers."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

from bo.backends.numpy import NumpyBackend
from bo.core.public_models import SimulationConfig
from bo.core.runtime import runtime_config
from bo.core.semantics import EM3DAssemblyMethod, EM3DFormulation, em3d_formulation_for_model
from bo.core.solve import build_solver_matrix
from bo.core.wave import WaveVector


@dataclass(frozen=True)
class DispersionOperator:
    """A built dispersion matrix and its metadata."""

    matrix: object
    mass_matrix: object | None
    model_name: str
    backend_name: str
    config: SimulationConfig


class _BaseModel:
    """Base wrapper for current BO matrix builders."""

    name = "base"

    def __init__(self, config: SimulationConfig | None = None, *, backend=None, options=None) -> None:
        self.config = config
        self.backend = backend or NumpyBackend()
        self.options = options

    def build_operator(self, plasma_or_k, k: WaveVector | None = None) -> DispersionOperator:
        """Build the operator at one wave vector."""
        if k is None:
            if self.config is None:
                raise TypeError("build_operator requires plasma and k when no config was supplied")
            config = self.config
            k = plasma_or_k
            derived = config.to_plasma_state().derive()
        else:
            derived = plasma_or_k.derive() if hasattr(plasma_or_k, "derive") else plasma_or_k
            config = _config_from_derived_plasma(
                derived,
                model=self.name,
                backend=getattr(self.backend, "name", "numpy"),
                options=self.options,
            )
        sim = runtime_config(config)
        matrix, mass_matrix = self._build_matrix(sim, derived, k)
        return DispersionOperator(
            matrix=matrix,
            mass_matrix=mass_matrix,
            model_name=self.name,
            backend_name=config.solver.backend,
            config=config,
        )

    def _build_matrix(self, sim, plasma, k: WaveVector):
        """Build the solver matrix for this model."""
        return build_solver_matrix(sim, plasma, k.kx, k.kz)


class EM3DModel(_BaseModel):
    """Public wrapper for the current EM3D/Darwin matrix builder."""

    name = "em3d"

    def _build_matrix(self, sim, plasma, k: WaveVector):
        """Build EM3D using the requested matrix backend.

        Role:
            Selects NumPy/SciPy or JAX arithmetic for EM3D assembly while
            keeping the public model interface stable.

        Formula:
            Both builders assemble the same first-order dispersion operator
            M(kx,kz). The JAX branch uses the shared EM3D tensor formulas and
            JAX Bessel path before returning a SciPy sparse matrix for solving.

        Units:
            ``kx`` and ``kz`` are physical wavenumbers in the active BO unit
            system; all species/loss-cone arrays are already derived in that
            same system.

        Branch assumptions:
            JAX backend is implemented for EM3D/Darwin only. ES3D and fluid
            remain on the NumPy matrix builder until their JAX builders exist.

        Reference:
            ``bo.solvers.em3d.build_em3d_matrix`` and the JAX backend matrix
            builder exposed from ``bo.backends.jax``.
        """
        if sim.model in ("em3d", "darwin") and sim.backend == "jax" and getattr(self.options, "dense", False):
            from bo.backends.jax import make_dense_em3d_operator

            return make_dense_em3d_operator(
                k.kx,
                k.kz,
                plasma,
                J=sim.j_poles,
                N_default=sim.harmonics,
                assembly_method=sim.assembly_method,
                formulation=em3d_formulation_for_model(sim.model),
            )
        if sim.model in ("em3d", "darwin") and sim.backend == "jax":
            from bo.backends.jax import build_sparse_em3d_matrix

            return build_sparse_em3d_matrix(
                k.kx,
                k.kz,
                plasma,
                J=sim.j_poles,
                N_default=sim.harmonics,
                formulation=em3d_formulation_for_model(sim.model),
                assembly_method=sim.assembly_method,
            )
        return super()._build_matrix(sim, plasma, k)


class ES3DModel(_BaseModel):
    """Public wrapper for the current ES3D matrix builder."""

    name = "es3d"


class FluidModel(_BaseModel):
    """Public wrapper for the current fluid matrix builder."""

    name = "fluid"


@dataclass(frozen=True)
class EM3DOptions:
    """Public EM3D model options."""

    j_poles: int = 8
    harmonics: int = 3
    assembly_method: EM3DAssemblyMethod = "magnetized_correction"
    formulation: EM3DFormulation = "full_em"
    dense: bool = False


@dataclass(frozen=True)
class ES3DOptions:
    """Public ES3D model options."""

    j_poles: int = 8
    harmonics: int = 3


@dataclass(frozen=True)
class FluidOptions:
    """Public fluid model options."""

    gamma_parallel: float = 3.0
    gamma_perp: float = 2.0


def _config_from_derived_plasma(derived, *, model: str, backend: str, options) -> SimulationConfig:
    from bo.core.public_models import ScanConfig, SolverConfig

    solver = SolverConfig(
        model="darwin" if getattr(options, "formulation", "full_em") == "darwin" else model,
        backend=backend,
        harmonics=getattr(options, "harmonics", 3),
        j_poles=getattr(options, "j_poles", 8),
        assembly_method=getattr(options, "assembly_method", "magnetized_correction"),
    )
    return SimulationConfig(
        B0=derived.B0,
        species=tuple(item.base for item in derived.species),
        solver=solver,
        scan=ScanConfig(),
        output_level=0,
        units=derived.units,
        normalization_mode=derived.normalization.mode,
        ion_species_indices=derived.normalization.ion_species_indices,
        gamma_parallel=getattr(options, "gamma_parallel", 1.0),
        gamma_perp=getattr(options, "gamma_perp", 1.0),
    )


def _register_public_submodules() -> None:
    for suffix, names in {
        "em3d": ("EM3DModel", "EM3DOptions"),
        "es3d": ("ES3DModel", "ES3DOptions"),
        "fluid": ("FluidModel", "FluidOptions"),
    }.items():
        module = types.ModuleType(f"{__name__}.{suffix}")
        for name in names:
            setattr(module, name, globals()[name])
        sys.modules[module.__name__] = module


_register_public_submodules()
