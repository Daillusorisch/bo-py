"""Wave-vector value objects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaveVector:
    """BO-native wave vector with perpendicular/parallel components.

    Role:
        Names the solver convention explicitly: ``kx`` is perpendicular to B0
        and ``kz`` is parallel to B0.

    Formula:
        magnitude = sqrt(kx^2 + kz^2), theta = atan2(kx, kz).

    Units:
        Components are physical wavenumbers in the active BO unit system.

    Branch assumptions:
        This object does not normalize values; callers pass already-scaled k.

    Reference:
        Legacy BO ``kx``/``kz`` convention.
    """

    kx: float
    kz: float

    @classmethod
    def from_parallel_perp(cls, k_parallel: float, k_perp: float) -> WaveVector:
        """Build from physically named parallel/perpendicular components."""
        return cls(kx=k_perp, kz=k_parallel)

    @classmethod
    def from_magnitude_angle(cls, k: float, theta_deg: float) -> WaveVector:
        """Build from magnitude and angle from B0 in degrees."""
        theta = np.radians(theta_deg)
        return cls(kx=float(k * np.sin(theta)), kz=float(k * np.cos(theta)))

    @property
    def magnitude(self) -> float:
        """Return sqrt(kx^2 + kz^2)."""
        return float(np.sqrt(self.kx**2 + self.kz**2))

    @property
    def theta_deg(self) -> float:
        """Return atan2(kx, kz) in degrees."""
        return float(np.degrees(np.arctan2(self.kx, self.kz)))
