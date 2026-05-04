# BO Python Migration — Implementation Plan

Migrate MATLAB-based plasma wave/instability analysis tool BO (PDRK & PDRF) to Python.

## Architecture

| # | Stage | Tasks |
|---|-------|-------|
| 1 | Environment & Skeleton | uv init, package structure, constants, params dataclasses, TOML IO |
| 2 | Physics & Utils | J-pole coeffs, integrals (funAn/Bn/Cn), backend abstraction, species physics, normalize |
| 3 | ES3D Solver | Electrostatic matrix builder (simplest, verify first) |
| 4 | EM3D Solver | EM kinetic matrix (most complex: unmagnetized + magnetized + Darwin) |
| 5 | Fluid Solver | Multi-fluid EM matrix |
| 6 | Post-processing | Plot all/select, polarization, surface tracing, output |
| 7 | Orchestration | Simulation class, CLI entry point |
| 8 | Full Verification | All 10 example cases against MATLAB reference |
| 9 | JAX Backend | Differentiable solver via custom_jvp (post-v1) |

Backend: NumPy by default; JAX optional (post-v1) with implicit function theorem gradients via `custom_jvp`.

Verification: L1 (unit), L2 (matrix), L3 (end-to-end) against MATLAB reference exports.
