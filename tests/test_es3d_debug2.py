"""Detailed ES3D beam debug with N=1."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix

sim = load_config("examples/es1d_beam/parameters.toml")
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
M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8, N_default=1)
print(f"NN = {M.shape[0]}")
M_dense = M.toarray()
omega = np.linalg.eigvals(M_dense)

growing = [w for w in omega if w.imag > 1e-12]
print(f"Total eigenvalues: {len(omega)}")
print(f"Growing: {len(growing)}")
for w in growing[:10]:
    print(f"  wr/wn={w.real/wn:.10e}, wi/wn={w.imag/wn:.10e}")

# Print ALL eigenvalues sorted by imag
idx = np.argsort(-omega.imag)
print("\nAll eigenvalues (sorted by Im desc):")
for i in range(len(omega)):
    w = omega[idx[i]]
    marker = "  <<< GROWING" if w.imag > 1e-12 else ""
    print(f"  [{i:3d}] wr/wn={w.real/wn:12.6e}, wi/wn={w.imag/wn:12.6e}{marker}")
