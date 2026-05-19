"""JAX-Triton eigvals-only active QZ entry points."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.kernels import active_qz_eigvals_fused_planes, planes_to_numpy, to_planes
from qz_triton.runtime import require_triton

ComplexMatrix = NDArray[np.complex128]


def hessenberg_to_qz_active_eigvals_gpu(
    h: ComplexMatrix,
    t: ComplexMatrix,
    ilo: int,
    ihi: int,
) -> tuple[ComplexMatrix, ComplexMatrix, NDArray[np.complex128], NDArray[np.complex128]]:
    """Run the eigvals-only active QZ stage through JAX-Triton."""
    h_np = np.array(h, dtype=np.complex128, order="C", copy=True)
    t_np = np.array(t, dtype=np.complex128, order="C", copy=True)
    _validate_inputs(h_np, t_np, ilo, ihi)

    require_triton()
    h_real, h_imag = to_planes(h_np)
    t_real, t_imag = to_planes(t_np)
    h_real, h_imag, t_real, t_imag, ar, ai, br, bi = active_qz_eigvals_fused_planes(
        h_real, h_imag, t_real, t_imag, ilo=ilo, ihi=ihi
    )
    alpha = planes_to_numpy(ar, ai)
    beta = planes_to_numpy(br, bi)
    return planes_to_numpy(h_real, h_imag), planes_to_numpy(t_real, t_imag), alpha, beta


def _validate_inputs(h: ComplexMatrix, t: ComplexMatrix, ilo: int, ihi: int) -> None:
    n = h.shape[0]
    if h.shape != (n, n) or t.shape != (n, n):
        raise ValueError(f"expected square matching matrices, got {h.shape} and {t.shape}")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")
