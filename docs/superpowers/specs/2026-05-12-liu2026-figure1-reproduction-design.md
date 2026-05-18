# Liu 2026 Figure 1 Reproduction — Design Spec

## Objective

Reproduce Figure 1 from Liu et al. 2026 ApJ 998, 103 (*Evidence for a Mixture of Mirror Mode and Electromagnetic Ion Cyclotron Waves in the Martian Magnetosheath*).

## Plasma Setup

- **Composition:** Simple electron + proton, both bi-Maxwellian (electrons isotropic).
- **B₀:** 10 nT
- **Density nᵢ:** Derived from c/v_A = 1000 constraint → ≈ 0.53 cm⁻³
- **Electrons:** Isotropic, T_e = T_{∥,p} at each point.

## Parameter Scan

3 × 3 grid:

|           | A = 2 | A = 4 | A = 8 |
|-----------|-------|-------|-------|
| β = 0.5   | (a)   | (b)   | (c)   |
| β = 2     | (d)   | (e)   | (f)   |
| β = 8     | (g)   | (h)   | (i)   |

Per point:
- β_name = β_{∥,p} (parallel proton beta)
- T_∥ = β_∥ · B₀² / (2 μ₀ n k_B)
- T_⊥ = A · T_∥
- k range: k/k_n = 0.01 → 1.0, logarithmic, ~40 points
- θ = 30°

## Mode Identification Strategy

**Dual-σ approach** (two eigenvalue solves per k/β/A point):

1. **EMIC mode:** `eigs(M, sigma=1j, k=20)` → select mode with largest Im(ω) among Re(ω) > 0.02·ω_cp
2. **MM mode:** `eigs(M, sigma=0, k=20)` → select mode with largest Im(ω) among |Re(ω)| < 0.02·ω_cp

Return both ω_r and ω_i for each mode at each k point.

## Additional Panels (j)–(l)

For each A ∈ {2, 4, 8}, scan β from 0.1 → 32 (log grid, ~20 points), record the maximum Im(ω) across all k for both EMIC and MM modes.

## Implementation File

Single script: `examples/reproduce_liu2026.py`

Reuses from `reproduce_jin2024.py`:
- `bo.solvers.em3d.build_em3d_matrix` (NumPy backend)
- `scipy.sparse.linalg.eigs` with `maxiter=300`
- `SimulationConfig` / `Species` / `PlasmaState` typing
- Normalization (ω_cp, k_n)

## Output

- `output/Liu2026_fig1_reproduction.png`
- 3×4 subplot layout matching paper panels (a)–(l)

## Validation

- Low β (0.5): EMIC growth dominates, MM weak/damped
- Moderate β (2): Both modes comparable
- High β (8): MM dominates
- Panels (j)–(l): curves cross at intermediate β
