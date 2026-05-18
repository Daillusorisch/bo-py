"""Backend-owned numerical functions for BO.

Public solver and WaveK code should import backend-specific numerical
capabilities from this package instead of reaching into solver-internal modules.
"""

from bo.backends.jax import (
    JaxBackend,
    build_sparse_em3d_matrix,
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
from bo.backends.numpy import NumpyBackend

__all__ = [
    "JaxBackend",
    "NumpyBackend",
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
