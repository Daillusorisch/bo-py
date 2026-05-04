"""Test ES3D with negative kz."""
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

# Test with kz>0
kz_pos = k_norm * kn
M_pos, _ = build_es3d_matrix(1e-30, kz_pos, species_data, lc, J=8, N_default=1)
omega_pos = np.linalg.eigvals(M_pos.toarray())
g_pos = [w for w in omega_pos if w.imag > 1e-12]
print(f"kz>0: NN={M_pos.shape[0]}, {len(omega_pos)} evals, {len(g_pos)} growing")

# Test with kz<0
kz_neg = -k_norm * kn
M_neg, _ = build_es3d_matrix(1e-30, kz_neg, species_data, lc, J=8, N_default=1)
omega_neg = np.linalg.eigvals(M_neg.toarray())
g_neg = [w for w in omega_neg if w.imag > 1e-12]
print(f"kz<0: NN={M_neg.shape[0]}, {len(omega_neg)} evals, {len(g_neg)} growing")
for w in sorted(g_neg, key=lambda x: -x.imag)[:5]:
    print(f"  wr/wn={w.real/wn:.6e}, wi/wn={w.imag/wn:.6e}")

# Test with swapped beam sign
kz_swap = k_norm * kn
sp_swap = [dict(s) for s in species_data]
sp_swap[1]["vdsz_SI"] = -sp_swap[1]["vdsz_SI"]
sp_swap[1]["vdsz"] = -sp_swap[1]["vdsz"]
M_swap, _ = build_es3d_matrix(1e-30, kz_swap, sp_swap, lc, J=8, N_default=1)
omega_swap = np.linalg.eigvals(M_swap.toarray())
g_swap = [w for w in omega_swap if w.imag > 1e-12]
print(f"\nvdsz swapped: {len(omega_swap)} evals, {len(g_swap)} growing")
for w in sorted(g_swap, key=lambda x: -x.imag)[:5]:
    print(f"  wr/wn={w.real/wn:.6e}, wi/wn={w.imag/wn:.6e}")
