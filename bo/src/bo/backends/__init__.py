"""Backend-owned numerical functions for BO.

Public solver and WaveK code should import backend-specific numerical
capabilities from this package instead of reaching into solver-internal modules.
"""

from bo.backends.jax import (
    JaxBackend,
    build_sparse_em3d_matrix,
    diffable_eigvals_dense,
    eigval_by_matching,
    make_dense_em3d_matrix,
    tracked_eigval,
)
from bo.backends.numpy import NumpyBackend

__all__ = [
    "JaxBackend",
    "NumpyBackend",
    "build_sparse_em3d_matrix",
    "diffable_eigvals_dense",
    "eigval_by_matching",
    "make_dense_em3d_matrix",
    "tracked_eigval",
]
