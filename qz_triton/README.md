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
- A GPU active-Hessenberg stage that keeps matrix planes in JAX device arrays
  and dispatches JAX-Triton kernels.

The full QZ iteration is not wired into BO yet.  The intended path is to replace
the active-Hessenberg and active-QZ row/column update loops stage by stage, with
CPU/faer/LAPACK comparisons kept in `qz_lab`.

The current active-Hessenberg GPU path is correctness-first: it dispatches one
JAX-Triton call per scalar write or row/column rotation.  This aligns with the
CPU reference on small active blocks, but it is too fine-grained for the full
156-by-156 BO Darwin case.  The next implementation step is a fused
active-Hessenberg kernel or a small set of persistent kernels that run the loop
on device.
