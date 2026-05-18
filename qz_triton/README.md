# qz-triton

Experimental Triton kernels for BO generalized QZ stages.

This package is intentionally separate from `bo`.  It ports the current
faer-aligned QZ path in small, testable pieces instead of making BO depend on an
unfinished GPU eigensolver.

Current scope:

- LAPACK-style complex Givens rotation (`ZLARTG`) reference implementation.
- NumPy reference row/column rotations matching the local faer fork.
- Triton row/column rotation kernels for complex128 data represented as real
  and imaginary float64 planes.
- In-place rotation entry points for torch CUDA real/imag planes, so future QZ
  stages can stay on device across many rotations.
- A NumPy reference for the active generalized-Hessenberg stage used before QZ.
- A GPU active-Hessenberg stage that keeps matrix planes on device and dispatches
  Triton rotation kernels while host code still computes scalar `ZLARTG`
  coefficients.

The full QZ iteration is not wired into BO yet.  The intended path is to replace
the active-Hessenberg and active-QZ row/column update loops stage by stage, with
CPU/faer/LAPACK comparisons kept in `qz_lab`.
