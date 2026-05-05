# BO Python Migration — Implementation Plan

Migrate MATLAB-based plasma wave/instability analysis tool BO (PDRK & PDRF) to Python.

## Architecture

| # | Stage | Tasks | Status |
|---|-------|-------|--------|
| 1 | Environment & Skeleton | uv init, package structure, constants, params dataclasses, TOML IO | Done |
| 2 | Physics & Utils | J-pole coeffs, integrals (funAn/Bn/Cn), backend abstraction, species physics, normalize | Done |
| 3 | ES3D Solver | Electrostatic matrix builder (simplest, verify first) | Done |
| 4 | EM3D Solver | EM kinetic matrix (most complex: unmagnetized + magnetized + Darwin) | Done |
| 5 | Fluid Solver | Multi-fluid EM matrix | Done |
| 6 | Post-processing | Plot all/select, polarization, surface tracing, output | Done |
| 7 | Orchestration | Simulation class, CLI entry point | Done |
| 8 | Full Verification | All 10 example cases against MATLAB reference | Done |
| 9 | JAX Backend | Differentiable solver via custom_jvp | Done |
| 10 | wavek Package | Differentiable k-inversion from omega observation | Done |

## Package Structure

```
mva_demo/                    # uv workspace root
├── pyproject.toml           # [tool.uv.workspace] members = ["bo", "wavek"]
├── bo/
│   ├── pyproject.toml       # name = "bo", package from src/
│   └── src/bo/
│       ├── cli.py
│       ├── config/          # constants, TOML IO, normalize, params
│       ├── physics/         # species, losscone, fluid
│       ├── solvers/         # em3d, es3d, fluid, em3d_jax, jax_bessel
│       ├── post/            # plot, polarization, tracing, output
│       └── utils/           # jpole, integrals, special, backend
├── wavek/                   # k-inversion package
│   ├── pyproject.toml       # name = "wavek", depends on bo
│   └── src/wavek/
│       ├── api.py           # find_k, find_k_from_bins (L1/L2 API)
│       ├── grid.py          # k-range derivation + log-polar grid
│       ├── core.py          # coarse grid scan + seed detection
│       ├── refine.py        # Adam gradient descent (JAX FD)
│       ├── classify.py      # table-driven polarization classification
│       ├── verify.py        # forward-backward consistency checks
│       └── visualize.py     # polar |det D| heatmap
├── examples/
├── tests/                   # 40 tests (1 skipped)
└── bo-matlab/               # original MATLAB reference
```

## Verification

The wavek pipeline is verified at three levels:

1. **Forward consistency** (`verify_root`): omega computed by forward solver IS an eigenvalue of M(k) at that k (residual < 1e-8)
2. **Grid coverage** (`verify_grid_coverage`): the log-polar grid has at least one point within tolerance of the exact root
3. **Classifier stability** (`test_verify_classifier_consistency`): same mode at nearby k gets same branch label

## Known Limitations

- `eigval_by_matching` with `stop_gradient` loses eigenvalue tracking when k shifts significantly — gradient descent refinement unreliable for large perturbations. Mitigation: use guided seeds or soft-matching (future).
- Parallel propagation (theta ~ 0) causes eigenvector degeneracy in polarization classification.

## Demo

Run `uv run python examples/wavek_demo.py` for an end-to-end demonstration of:
1. Forward compute (k -> omega)
2. Inverse grid scan (omega -> candidate k)
3. Verification and classification
4. Visualization
