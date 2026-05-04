"""Detailed ES3D beam analysis — search all eigenvalues for any growing mode."""
import numpy as np
from bo.config.params import SimulationParams, SpeciesParams
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.base import _solve_eigenvalues

sim = SimulationParams(
    iem=0, B0=143.5e-9, N=1, J=8, sp=0,
    species=[
        SpeciesParams(q=-1.0, m=0.0005447, n=0.9e6, Tz=1.0, Tp=1.0, vdz=0.0),
        SpeciesParams(q=-1.0, m=0.0005447, n=0.1e6, Tz=1.0, Tp=1.0, vdz=0.0098913),
    ],
    munit=1.6726219e-27,
)
species_data = compute_species(sim.species, sim.B0, sim.munit)
wps = np.array([sp["wps"] for sp in species_data])
wn = np.sqrt(np.sum(wps**2))
lambdaDs = np.array([sp["lambdaD"] for sp in species_data])
kn = 1.0 / np.sqrt(np.sum(1.0 / lambdaDs**2))

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

k_norm = 0.01
kz = k_norm * kn
M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8)
print(f"NN = {M.shape[0]}")
M_dense = M.toarray()
omega = np.linalg.eigvals(M_dense)

# Search all eigenvalues for any growing mode
growing = [w for w in omega if w.imag > 1e-14]
print(f"Total eigenvalues: {len(omega)}")
print(f"Growing (Im>1e-14): {len(growing)}")
for w in sorted(growing, key=lambda x: -x.imag)[:10]:
    print(f"  wr/wn={w.real/wn:.6e}, wi/wn={w.imag/wn:.6e}")

# Search for mode near wr/wn=0.064
print("\nModes near wr/wn=0.064:")
for w in omega:
    if abs(w.real/wn - 0.064) < 0.01:
        print(f"  wr/wn={w.real/wn:.6e}, wi/wn={w.imag/wn:.6e}")

# Search near beam resonance wr/wn=3.9
print("\nModes near wr/wn=3.9:")
for w in omega:
    if abs(w.real/wn - 3.9) < 0.5:
        print(f"  wr/wn={w.real/wn:.6e}, wi/wn={w.imag/wn:.6e}")
