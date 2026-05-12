"""Internal runtime controls for current BO matrix and scan backends."""

from __future__ import annotations

from dataclasses import dataclass

from bo.core.public_models import SimulationConfig


@dataclass(frozen=True)
class RuntimeConfig:
    """Backend-facing solver and scan controls.

    Role:
        Carries only the scalar controls required by the current scan and
        matrix backend. It replaces the old MATLAB-shaped parameter object at
        internal boundaries.

    Formula:
        ``model_id`` follows the existing BO solver branch encoding:

            0 = ES3D, 1 = EM3D, 2 = Darwin, 3 = fluid.

        Scan parameter codes keep the current mapping:

            1 = |k|/kn, 2 = theta, 3 = kz/kn, 4 = kx/kn.

    Units:
        Scan ranges are normalized by the supplied normalization constants.
        ``initial_guess`` is stored as the normalized config value and scaled
        by the caller when building the eigensolver target.

    Branch assumptions:
        Sparse solve flags and fluid gamma defaults are retained for the
        verified backend while the public API stays typed and Pythonic.
    """

    model_id: int
    backend: str
    sparse_mode: int
    B0: float
    savepath: str
    harmonics: int
    j_poles: int
    method: int
    initial_guess: complex
    parameter_a: int
    parameter_b: int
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
        model_id=config.solver.model_id(),
        backend=config.solver.backend,
        sparse_mode=config.sparse_mode,
        B0=config.B0,
        savepath=config.savepath,
        harmonics=config.solver.harmonics,
        j_poles=config.solver.j_poles,
        method=config.solver.method,
        initial_guess=config.initial_guess,
        parameter_a=config.scan.parameter_a,
        parameter_b=config.scan.parameter_b,
        log_a=config.scan.log_a,
        log_b=config.scan.log_b,
        a_range=config.scan.a_range,
        b_range=config.scan.b_range,
        output_level=config.output_level,
        gamma_parallel=config.gamma_parallel,
        gamma_perp=config.gamma_perp,
    )
