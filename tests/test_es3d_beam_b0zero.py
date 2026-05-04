"""Test ES3D beam instability with B0=0 (all unmagnetized)."""
import numpy as np
from bo.config.params import SimulationParams, SpeciesParams
from bo.config.constants import KB, C2
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.base import _solve_eigenvalues

# Two electron species: background + beam, B0=0 (unmagnetized)
sim = SimulationParams(
    iem=0, B0=0.0, N=3, J=8, sp=0,
    species=[
        SpeciesParams(q=-1.0, m=0.0005447, n=0.9e6, Tz=1.0, Tp=1.0, vdz=0.0),
        SpeciesParams(q=-1.0, m=0.0005447, n=0.1e6, Tz=1.0, Tp=1.0, vdz=0.0098913),
    ],
    munit=1.6726219e-27
)
species_data = compute_species(sim.species, sim.B0, sim.munit)

# Normalization
wps = np.array([sp["wps"] for sp in species_data])
wn = np.sqrt(np.sum(wps**2))
lambdaDs = np.array([sp["lambdaD"] for sp in species_data])
kn = 1.0 / np.sqrt(np.sum(1.0 / lambdaDs**2))
print(f"wn={wn:.4e}, kn={kn:.4e}")

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

# Test at a few k values
for k_norm in [0.01, 0.02, 0.05, 0.1]:
    kz = k_norm * kn
    M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8)
    omega = _solve_eigenvalues(M, None, sp=0, nw=1, wg=0, iem=0, NN=M.shape[0])
    
    # Find growing modes
    growing = [(w.real/wn, w.imag/wn) for w in omega if w.imag > 1e-10]
    print(f"k/kn={k_norm:.3f}: {len(omega)} eigenvalues, {len(growing)} growing")
    for wr, wi in growing[:3]:
        print(f"  wr/wn={wr:.6f}, wi/wn={wi:.6f}")
    if not growing:
        # Print top damped
        idx = np.argsort(-omega.imag)
        for i in range(3):
            w = omega[idx[i]]
            print(f"  [damped] wr/wn={w.real/wn:.6f}, wi/wn={w.imag/wn:.6e}")
