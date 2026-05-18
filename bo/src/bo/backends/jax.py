"""JAX backend functions used by EM3D and WaveK.

This module is the backend boundary for JAX-specific arithmetic. Public
dispersion wrappers and WaveK may depend on this package, while EM3D solver
modules should not expose ``*_jax`` names at their layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import jax.scipy.special as jsp_special

from bo.backends.jax_em3d import (
    diffable_eigvals_dense,
    eigval_by_matching,
    eigvals_dense_darwin_reduced_standard,
    eigvals_dense_generalized,
    make_dense_darwin_reduced_standard_operator,
    make_dense_em3d_eigvals_function,
    make_dense_em3d_matrix,
    make_dense_em3d_operator,
    tracked_eigval,
)
from bo.backends.jax_em3d_sparse import build_sparse_em3d_matrix
from bo.backends.jax_special import modified_bessel_i


@dataclass(frozen=True)
class JaxBackend:
    """JAX backend selector for public model construction."""

    name: str = "jax"

    def asarray(self, value, dtype=None):
        return jnp.asarray(value, dtype=dtype)

    def sqrt(self, value):
        return jnp.sqrt(value)

    def exp(self, value):
        return jnp.exp(value)

    def abs(self, value):
        return jnp.abs(value)

    def bessel_i_scaled(self, n: int, x):
        return modified_bessel_i(n, x) * jnp.exp(-jnp.abs(x))

    def bessel_j(self, n: int, x):
        return jsp_special.bessel_jn(x, v=n + 1)[n]


__all__ = [
    "JaxBackend",
    "build_sparse_em3d_matrix",
    "diffable_eigvals_dense",
    "eigvals_dense_darwin_reduced_standard",
    "eigvals_dense_generalized",
    "eigval_by_matching",
    "make_dense_darwin_reduced_standard_operator",
    "make_dense_em3d_eigvals_function",
    "make_dense_em3d_matrix",
    "make_dense_em3d_operator",
    "tracked_eigval",
]
