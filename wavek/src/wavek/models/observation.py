"""Public WaveK observation and candidate models."""

from __future__ import annotations

from dataclasses import dataclass

from bo.core.public_models import SimulationConfig


@dataclass(frozen=True)
class WaveObservation:
    """Observed wave frequency and plasma model for k inversion."""

    omega: complex
    plasma: SimulationConfig
    B0: float | None = None
    polarization: dict[str, float] | None = None


@dataclass(frozen=True)
class KCandidate:
    """One candidate wave-vector inversion result."""

    k_parallel: float
    k_perp: float
    omega_model: complex
    residual: float
    branch: str | None
    verified: bool
