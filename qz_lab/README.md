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
