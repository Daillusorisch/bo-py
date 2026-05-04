"""Test imethod=0 vs imethod=1 for Muschietti17."""
import numpy as np
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
import bo.solvers.em3d as em3d_mod
from bo.config import constants
from bo.config.constants import reset_to_si

reset_to_si()
sim = load_config("examples/Muschietti17/parameters.toml")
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

# Check what imethod value is used in em3d
print("em3d module imethod value:", em3d_mod.build_em3d_matrix.__globals__.get("imethod", "not found"))

# Build with imethod=1 (current default)
M1, _ = em3d_mod.build_em3d_matrix(kx, kz, sd, lc, J=8, N_default=3)
omega1 = np.linalg.eigvals(M1.toarray())

# Find modes in the range [30, 70] (where MATLAB has 63.3)
em1 = [w for w in omega1 if 30 < abs(w.real / wn) < 70]
growing1 = [w for w in omega1 if w.imag / wn > 0.01]
print(f"\nimethod=1: {len(em1)} modes in [30,70] range, {len(growing1)} modes with wi>0.01")
for w in em1[:5]:
    print(f"  wr/wn={w.real / wn:.4f}, wi/wn={w.imag / wn:.4e}")
for w in growing1[:5]:
    print(f"  GROWING: wr/wn={w.real / wn:.4f}, wi/wn={w.imag / wn:.4e}")

# Show all modes with wi>0
all_growing = [w for w in omega1 if w.imag > 0]
all_growing.sort(key=lambda w: -w.imag)
print(f"\nAll modes with wi>0: {len(all_growing)}")
for w in all_growing[:20]:
    print(f"  wr/wn={w.real/wn:12.4f}, wi/wn={w.imag/wn:12.4e}")

# Show modes near 63
near63 = [w for w in omega1 if 55 < w.real/wn < 75]
print(f"\nModes near wr/wn=63: {len(near63)}")
for w in near63[:10]:
    print(f"  wr/wn={w.real/wn:12.6f}, wi/wn={w.imag/wn:12.6e}")

# Show TOTAL eigenvalue stats
print(f"\nTotal: {len(omega1)} eigenvalues")
print(f"  Max Re: {omega1.real.max()/wn:.4f}")
print(f"  Min Re: {omega1.real.min()/wn:.4f}")
print(f"  Max Im: {omega1.imag.max()/wn:.4e}")
print(f"  Min Im: {omega1.imag.min()/wn:.4e}")
