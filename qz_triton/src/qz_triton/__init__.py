"""Experimental Triton kernels for BO generalized QZ stages."""

from qz_triton.active_hessenberg import generalized_hessenberg_active_gpu
from qz_triton.active_qz import hessenberg_to_qz_active_eigvals_gpu
from qz_triton.generalized import generalized_eigvals_gpu, generalized_eigvals_homogeneous_gpu
from qz_triton.givens import lapack_lartg
from qz_triton.lapack import generalized_hessenberg_lapack, zhgeqz
from qz_triton.reference import (
    active_hessenberg_step,
    apply_col_rotation,
    apply_row_rotation,
    generalized_hessenberg_active,
    hessenberg_to_qz_active_eigvals,
)
from qz_triton.runtime import TritonUnavailableError, triton_available

__all__ = [
    "TritonUnavailableError",
    "active_hessenberg_step",
    "apply_col_rotation",
    "apply_row_rotation",
    "generalized_hessenberg_active",
    "generalized_hessenberg_active_gpu",
    "generalized_hessenberg_lapack",
    "generalized_eigvals_gpu",
    "generalized_eigvals_homogeneous_gpu",
    "hessenberg_to_qz_active_eigvals",
    "hessenberg_to_qz_active_eigvals_gpu",
    "lapack_lartg",
    "triton_available",
    "zhgeqz",
]
