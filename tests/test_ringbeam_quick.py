"""Quick ringbeam test at theta=40."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix

sim = load_config("examples/ringbeam/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(species_data, "lambdaD_total")
wn = norm["wn"]
kn = norm["kn"]

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms_arr = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

# MATLAB reference: k/kn=0.01, theta=40, wr/wn=0.226603, wi/wn=0.064780
theta = 40
k_norm = 0.01
tr = theta * np.pi / 180.0
kz = np.cos(tr) * k_norm * kn
kx = np.sin(tr) * k_norm * kn

print(f"theta={theta} deg, k/kn={k_norm}: kx={kx:.6e}, kz={kz:.6e}")
print(f"MATLAB ref: wr/wn=0.226603, wi/wn=0.064780")

M, _ = build_em3d_matrix(kx, kz, species_data, lc, J=8, N_default=8)
omega = np.linalg.eigvals(M.toarray())
growing = [w for w in omega if w.imag > 1e-6]
if growing:
    best = max(growing, key=lambda w: w.imag)
    w_norm = best / wn
    diff = abs(w_norm.real - 0.226603) + abs(w_norm.imag - 0.064780)
    print(f"Python: wr/wn={w_norm.real:.6f}, wi/wn={w_norm.imag:.6e}, diff={diff:.2e}")
else:
    # Find closest match
    best = sorted(omega, key=lambda w: abs(w.real/wn - 0.226603))[0]
    print(f"Python (no growth): wr/wn={best.real/wn:.6f}, wi/wn={best.imag/wn:.6e}")
