"""Internal runtime controls for current BO matrix and scan backends."""

from __future__ import annotations

from dataclasses import dataclass

from bo.core.public_models import SimulationConfig
from bo.core.semantics import BackendName, EM3DAssemblyMethod, ScanAxis, SolverModel


@dataclass(frozen=True)
class RuntimeConfig:
    """Backend-facing solver and scan controls.

    Role:
        Carries only the scalar controls required by the current scan and
        matrix backend. It replaces the old MATLAB-shaped parameter object at
        internal boundaries.

    Formula:
        ``model`` names the solver branch directly.

        Scan axes are named directly.

    Units:
        Scan ranges are normalized by the supplied normalization constants.
        ``initial_guess`` is stored as the normalized config value and scaled
        by the caller when building the eigensolver target.

    Branch assumptions:
        Sparse solve flags and fluid gamma defaults are retained for the
        verified backend while the public API stays typed and Pythonic.
    """

    model: SolverModel
    backend: BackendName
    sparse_mode: int
    B0: float
    savepath: str
    harmonics: int
    j_poles: int
    assembly_method: EM3DAssemblyMethod
    initial_guess: complex
    axis_a: ScanAxis
    axis_b: ScanAxis
    log_a: bool
    log_b: bool
    a_range: tuple[float, float, float]
    b_range: tuple[float, float, float]
    output_level: int
    gamma_parallel: float
    gamma_perp: float


def runtime_config(config: SimulationConfig) -> RuntimeConfig:
    """Create backend runtime controls from public simulation config."""
    return RuntimeConfig(
        model=config.solver.model,
        backend=config.solver.backend,
        sparse_mode=config.sparse_mode,
        B0=config.B0,
        savepath=config.savepath,
        harmonics=config.solver.harmonics,
        j_poles=config.solver.j_poles,
        assembly_method=config.solver.assembly_method,
        initial_guess=config.initial_guess,
        axis_a=config.scan.axis_a,
        axis_b=config.scan.axis_b,
        log_a=config.scan.log_a,
        log_b=config.scan.log_b,
        a_range=config.scan.a_range,
        b_range=config.scan.b_range,
        output_level=config.output_level,
        gamma_parallel=config.gamma_parallel,
        gamma_perp=config.gamma_perp,
    )
