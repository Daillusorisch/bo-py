"""NumPy backend marker and shared backend protocol surface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ive, jv


@dataclass(frozen=True)
class NumpyBackend:
    """NumPy/SciPy backend selector for public model construction."""

    name: str = "numpy"

    def asarray(self, value, dtype=None):
        return np.asarray(value, dtype=dtype)

    def sqrt(self, value):
        return np.sqrt(value)

    def exp(self, value):
        return np.exp(value)

    def abs(self, value):
        return np.abs(value)

    def bessel_i_scaled(self, n: int, x):
        return ive(n, x)

    def bessel_j(self, n: int, x):
        return jv(n, x)
