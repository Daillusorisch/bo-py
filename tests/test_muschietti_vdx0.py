"""Test Muschietti17 vdx=0 to isolate beam effect."""
import numpy as np
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.config import constants
from bo.config.constants import reset_to_si

reset_to_si()
sim = load_config("examples/Muschietti17/parameters.toml")
for sp in sim.species:
    sp.vdx = 0.0

sd = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sd, "wpi_kn", ion_species_indices=[0, 1])
wn = norm["wn"]
kn = norm["kn"]

alphas = np.array([sp["alphas"] for sp in sd])
Deltas = np.array([sp["Deltas"] for sp in sd])
Tps = np.array([sp["Tps_SI"] for sp in sd])
ms_arr = np.array([sp["ms_SI"] for sp in sd])
vdsr = np.array([sp["vdsr_SI"] for sp in sd])
wcs_arr = np.array([sp["wcs"] for sp in sd])
lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

theta = 50
k_norm = 10.0
tr = theta * np.pi / 180
kz = np.cos(tr) * k_norm * kn
kx = np.sin(tr) * k_norm * kn

M, _ = build_em3d_matrix(kx, kz, sd, lc, J=8, N_default=3, imethod=0)
omega = np.linalg.eigvals(M.toarray())

growing = [w for w in omega if w.imag / wn > 1e-4]
print(f"vdx=0: {len(growing)} growing modes")
for w in sorted(growing, key=lambda x: -x.imag)[:5]:
    print(f"  wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")

em = [w for w in omega if 50 < w.real / wn < 70]
print(f"Modes near wr/wn=63: {len(em)}")
for w in em[:5]:
    print(f"  wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")

# Also check all eigenvalues near the MATLAB mode
matlab_wr = 63.3183
near = [w for w in omega if abs(w.real/wn - matlab_wr) < 10]
print(f"All modes within 10 of {matlab_wr}: {len(near)}")
for w in sorted(near, key=lambda x: -abs(x.real))[:5]:
    print(f"  wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")

print(f"\nMATLAB vdx!=0: wr/wn=63.3183, wi/wn=4.4827 (growing)")
print(f"Cold EM prediction: wr/wn=sqrt({(10/norm['wn'])**2}+{(sd[2]['wps'])**2})={np.sqrt(100+(sd[2]['wps'])**2)/wn:.2f}")
