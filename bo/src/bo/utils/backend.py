"""
Backend abstraction layer for NumPy vs JAX switching.

Usage:
    from bo.utils.backend import backend
    np = backend.np
    # All array operations use np, which is either numpy or jax.numpy
"""

from typing import Literal

BackendName = Literal["numpy", "jax"]


class Backend:
    """Unified interface for numerical backends.

    Attributes:
        np: numpy or jax.numpy
        linalg: numpy.linalg or jax.numpy.linalg
        scipy_special: scipy.special or jax.scipy.special
    """

    _instance: "Backend | None" = None

    def __init__(self, name: BackendName = "numpy"):
        self._name = name
        if name == "jax":
            import jax.numpy as jnp
            from jax import scipy as jsp

            self.np = jnp
            self.linalg = jnp.linalg
            self.scipy_special = jsp.special
        else:
            import numpy as np
            import scipy.special

            self.np = np
            self.linalg = np.linalg
            self.scipy_special = scipy.special

    @property
    def name(self) -> str:
        return self._name

    @classmethod
    def default(cls) -> "Backend":
        """Return the global default backend (numpy)."""
        if cls._instance is None:
            cls._instance = cls("numpy")
        return cls._instance

    @classmethod
    def set_default(cls, name: BackendName) -> "Backend":
        """Set the global default backend."""
        cls._instance = cls(name)
        return cls._instance


# Module-level default backend instance
backend = Backend.default()
