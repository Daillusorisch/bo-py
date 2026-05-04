"""Debug Muschietti17: compare unmagnetized vs forced-magnetized code paths."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import apply_normalized_units, reset_to_si
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix

# Load with normalized units
reset_to_si()
sim = load_config("examples/Muschietti17/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(species_data, "wpi_kn", ion_species_indices=[0, 1])
wn = norm["wn"]
kn = norm["kn"]
print(f"wn={wn:.6e}, kn={kn:.6e}")

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms_arr = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
from bo.config import constants
lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

theta = 50
k_norm = 10.0
tr = theta * np.pi / 180.0
kz = np.cos(tr) * k_norm * kn
kx = np.sin(tr) * k_norm * kn

# Test 1: Normal (unmagnetized species 0,1; magnetized species 2)
M1, _ = build_em3d_matrix(kx, kz, species_data, lc, J=8, N_default=3)
omega1 = np.linalg.eigvals(M1.toarray())
g1 = [w for w in omega1 if w.imag > 1e-4]
best1 = max(g1, key=lambda w: w.imag) if g1 else sorted(omega1, key=lambda w: -w.imag)[0]
print(f"\nNormal (unmag 0,1): NN={M1.shape[0]}, best wr/wn={best1.real/wn:.6f}, wi/wn={best1.imag/wn:.6e}")

# Test 2: Force all species magnetized
species_data2 = []
for sp_dict in species_data:
    sp2 = dict(sp_dict)
    sp2["magnetized"] = 1
    species_data2.append(sp2)

M2, _ = build_em3d_matrix(kx, kz, species_data2, lc, J=8, N_default=3)
omega2 = np.linalg.eigvals(M2.toarray())
g2 = [w for w in omega2 if w.imag > 1e-4]
best2 = max(g2, key=lambda w: w.imag) if g2 else sorted(omega2, key=lambda w: -w.imag)[0]
print(f"Forced magnetized all: NN={M2.shape[0]}, best wr/wn={best2.real/wn:.6f}, wi/wn={best2.imag/wn:.6e}")

# Test 3: Force only species 0 unmagnetized, rest magnetized
species_data3 = [dict(species_data[0])]
species_data3[0]["magnetized"] = 0
species_data3.append(dict(species_data[1]))
species_data3[1]["magnetized"] = 1
species_data3.append(dict(species_data[2]))
species_data3[2]["magnetized"] = 1

M3, _ = build_em3d_matrix(kx, kz, species_data3, lc, J=8, N_default=3)
omega3 = np.linalg.eigvals(M3.toarray())
g3 = [w for w in omega3 if w.imag > 1e-4]
best3 = max(g3, key=lambda w: w.imag) if g3 else sorted(omega3, key=lambda w: -w.imag)[0]
print(f"Only sp0 unmagnetized: NN={M3.shape[0]}, best wr/wn={best3.real/wn:.6f}, wi/wn={best3.imag/wn:.6e}")

print(f"\nMATLAB: wr/wn=63.3183, wi/wn=4.4827")
print(f"Note: if forced-magnetized gives ~63, issue is in unmagnetized code path")
print(f"      if all cases give ~31, issue is elsewhere")
