# qz-triton

Experimental Triton kernels for BO generalized QZ stages.

This package is intentionally separate from `bo`.  It ports the current
faer-aligned QZ path in small, testable pieces instead of making BO depend on an
unfinished GPU eigensolver.

Current scope:

- LAPACK-style complex Givens rotation (`ZLARTG`) reference implementation.
- NumPy reference row/column rotations matching the local faer fork.
- JAX-Triton row/column rotation kernels for complex128 data represented as real
  and imaginary float64 planes.
- Functional rotation entry points for JAX real/imag planes, so BO can call the
  package from JAX code.
- A NumPy reference for the active generalized-Hessenberg stage used before QZ.
- A NumPy reference for the faer/LAPACK-active eigvals-only complex QZ loop.
- LAPACK-compatible QR/generalized-Hessenberg setup stages for raw generalized
  pencils.
- A ctypes LAPACK `ZHGEQZ` oracle for validating the GPU QZ port against the
  same active-block contract BO needs.
- A GPU active-Hessenberg stage that keeps matrix planes in JAX device arrays
  and dispatches coarse fused JAX-Triton kernels.
- A GPU eigvals-only active-QZ stage that returns Schur-like `(S, T)` and
  homogeneous eigenvalue arrays `(alpha, beta)`.
- A public generalized-eigvals API,
  `generalized_eigvals_homogeneous_gpu(A, B)` / `generalized_eigvals_gpu(A, B)`,
  which runs CPU LAPACK setup followed by the JAX-Triton QZ stage.

The GPU active-QZ path matches the LAPACK Darwin finite/infinite classification and finite spectrum;
`qz_triton.lapack.zhgeqz` remains the authoritative oracle while Q/Z
eigenvector accumulation is added later.

The active-Hessenberg GPU path is structural: on the 156-by-156 BO Darwin case
it produces finite Hessenberg/triangular output in a small number of fused
JAX-Triton launches.  Pathological tiny Givens pivots can choose different
phases than LAPACK/faer, so large singular pencils are validated by structure
and eigenvalue residuals rather than entrywise equality of the intermediate
Hessenberg matrices.

On the saved 156-by-156 Darwin fixture, current GPU timings on the local CUDA
runtime are roughly 1.5s for active-Hessenberg and 3.7s for active-QZ after
compilation, with active-QZ finite-spectrum relative error around `1e-12`
against LAPACK `ZHGEQZ`.
