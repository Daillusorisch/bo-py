"""
Special functions wrappers.
Provides scipy-based implementations of Bessel and other special functions
used in plasma dispersion relation calculations.
"""

import numpy as np
from scipy.special import iv as besseli


def scaled_besseli(n: int, x: float) -> float:
    """Compute exp(-|x|) * I_n(x) using scipy's exponentially scaled Bessel I.

    This mirrors MATLAB's besseli(n, as2, 1) where the third argument
    enables the exponentially scaled version.
    """
    return besseli(n, x) * np.exp(-abs(x))
