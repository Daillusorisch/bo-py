"""Experimental Triton kernels for BO generalized QZ stages."""

from qz_triton.active_hessenberg import generalized_hessenberg_active_gpu
from qz_triton.givens import lapack_lartg
from qz_triton.reference import (
    active_hessenberg_step,
    apply_col_rotation,
    apply_row_rotation,
    generalized_hessenberg_active,
)
from qz_triton.runtime import TritonUnavailableError, triton_available

__all__ = [
    "TritonUnavailableError",
    "active_hessenberg_step",
    "apply_col_rotation",
    "apply_row_rotation",
    "generalized_hessenberg_active",
    "generalized_hessenberg_active_gpu",
    "lapack_lartg",
    "triton_available",
]
