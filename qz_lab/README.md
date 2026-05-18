# QZ Lab

Experimental workspace for aligning BO Darwin generalized eigenvalue pencils
against LAPACK/SciPy before porting QZ pieces to `jax-triton`.

The immediate goal is not to provide a production solver.  It is to make the
failure mode explicit:

- random nonsingular complex pencils align between faer and SciPy;
- BO Darwin pencils have singular mass matrices and currently do not align.

## Layout

- `faer_gevd/` - small Rust runner around faer `gevd_cplx`.
- `scripts/compare_faer_scipy.py` - generates cases, runs faer, compares with
  `scipy.linalg.eig`.
- `cases/` - generated `.npy` matrices and outputs.  These are scratch files and
  should not be committed.

## Run

```bash
uv run python qz_lab/scripts/compare_faer_scipy.py --case random
uv run python qz_lab/scripts/compare_faer_scipy.py --case darwin
```

The Rust runner is built via Cargo from `qz_lab/faer_gevd`.

## Acceptance Target

Before using faer as a reference for a Triton port, the Darwin case should match
SciPy/LAPACK on:

- finite/infinite eigenvalue classification;
- nearest-neighbor finite spectrum;
- homogeneous residuals `|| beta A x - alpha B x ||`;
- left/right eigenvectors needed by the custom JVP.

## Current Darwin Diagnosis

For the BO Darwin pencil at `theta=30`, SciPy `eig` and SciPy `qz` both produce
`152` finite and `4` infinite modes. faer aligns with SciPy on nonsingular
random pencils, but on this singular pencil it currently produces different
finite/infinite classification:

- faer without eigenvectors can create many zero `beta` entries;
- faer with eigenvectors gives small homogeneous residuals, but still reports
  `154` finite and `2` infinite modes;
- the faer `alpha/beta` output matches the diagonal of the triangular matrices
  left in `A/B`, so the mismatch occurs in QZ/Schur reduction rather than in
  eigenvector back-substitution or output conversion.

LAPACK `ZGGEV` differs structurally from faer's GEVD entry point: it scales,
calls `ZGGBAL('P')` to isolate eigenvalues, reduces only the active block, and
then calls `ZHGEQZ`. A partial permutation-only experiment is not sufficient to
recover LAPACK behavior, so the next target is direct alignment of the
`ZHGEQZ` deflation and zero-`beta` handling rules.

The local `faer_src/` fork adds an experimental active-block path that applies
permutation, active-block QR/Hessenberg, and active-block QZ. This still reports
`154` finite and `2` infinite modes on the Darwin case, while keeping tiny
homogeneous residuals. That narrows the remaining mismatch to the complex QZ
iteration/deflation rules themselves rather than the surrounding active-block
pipeline.
