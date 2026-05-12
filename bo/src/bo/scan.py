"""Public scan wrappers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from bo.core.wave import WaveVector
from bo.dispersion import EM3DModel
from bo.eigensolve import EigenResult, Mode, ModeMatcher, ScipyEigenSolver


@dataclass(frozen=True)
class ScanPoint:
    """One wave-vector scan result."""

    k: WaveVector
    mode: Mode


@dataclass(frozen=True)
class ScanResult:
    """Collection of selected modes along a scan."""

    points: tuple[ScanPoint, ...]
    normalization: object | None = None

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return k magnitude, real omega, and imaginary omega arrays."""
        k = np.asarray([point.k.magnitude for point in self.points], dtype=float)
        wr = np.asarray([point.mode.omega.real for point in self.points], dtype=float)
        wi = np.asarray([point.mode.omega.imag for point in self.points], dtype=float)
        return k, wr, wi


class DispersionScanner:
    """Run a model/eigensolver/matcher across a sequence of wave vectors."""

    def __init__(
        self,
        model: EM3DModel,
        eigensolver: ScipyEigenSolver,
        matcher: ModeMatcher,
    ) -> None:
        self.model = model
        self.eigensolver = eigensolver
        self.matcher = matcher

    def scan_magnitude(
        self,
        plasma=None,
        *,
        k_values: Sequence[float],
        theta_deg: float,
        selector: Callable[[EigenResult], Mode],
    ) -> ScanResult:
        """Scan wave-vector magnitudes at a fixed angle."""
        points = []
        for k_value in k_values:
            k = WaveVector.from_magnitude_angle(float(k_value), theta_deg)
            operator = self.model.build_operator(plasma, k) if plasma is not None else self.model.build_operator(k)
            result = self.eigensolver.solve(operator)
            points.append(ScanPoint(k=k, mode=selector(result)))
        normalization = getattr(plasma, "normalization", None)
        return ScanResult(points=tuple(points), normalization=normalization)
