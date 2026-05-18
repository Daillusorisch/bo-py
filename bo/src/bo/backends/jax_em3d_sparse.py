"""Sparse EM3D matrix builder using JAX backend arithmetic."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from bo.backends.jax_em3d_math import (
    an_bn_cn,
    integral_harmonic_coefficients_as_jax,
)
from bo.core.semantics import EM3DAssemblyMethod, EM3DFormulation
from bo.solvers.em3d import (
    build_em3d_matrix_with_backend,
    magnetized_pole_tensor,
    unmagnetized_pole_tensor,
)

jax.config.update("jax_enable_x64", True)


class JaxSparseEM3DBackend:
    """JAX scalar-formula hooks for shared SciPy sparse EM3D assembly."""

    def sqrt(self, value):
        return jnp.sqrt(value)

    def to_numpy(self, value):
        return np.asarray(value)

    def bessel_coefficients(self, n, as_value, normalization):
        coeffs = an_bn_cn(n, 0.5 * as_value**2, normalization, as_value)
        return (*coeffs, *coeffs)

    def integral_coefficients(self, n, as_value, ring_center, normalization):
        return integral_harmonic_coefficients_as_jax(n, as_value, ring_center, normalization)

    def unmagnetized_pole_tensor(self, inputs, weight):
        return unmagnetized_pole_tensor(inputs).scaled(weight).as_tuple()

    def magnetized_pole_tensor(self, inputs, weight):
        return magnetized_pole_tensor(inputs).scaled(weight).as_tuple()


def build_sparse_em3d_matrix(
    kx,
    kz,
    plasma,
    J=8,
    N_default=3,
    formulation: EM3DFormulation = "full_em",
    assembly_method: EM3DAssemblyMethod = "magnetized_correction",
):
    """Build a SciPy sparse EM3D matrix with JAX-backed scalar formulas."""
    return build_em3d_matrix_with_backend(
        kx,
        kz,
        plasma,
        backend=JaxSparseEM3DBackend(),
        J=J,
        N_default=N_default,
        formulation=formulation,
        assembly_method=assembly_method,
    )
