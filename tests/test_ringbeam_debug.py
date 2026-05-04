"""Debug ringbeam: compare vdr=0 (Bessel) vs vdr=0.05 (integral) and check integrals."""
import numpy as np
from scipy.special import jv, iv as besseli, erfc

from bo.config.io import load_config
from bo.config.constants import KB, C2
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.utils.integrals import funAn, funBn, funCn

sim = load_config("examples/ringbeam/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(species_data, "lambdaD_total")
wn = norm["wn"]
kn = norm["kn"]
print(f"wn={wn:.6e}, kn={kn:.6e}")

# Check Debye lengths
for s_idx, sp in enumerate(species_data):
    print(f"  sp{s_idx}: lambdaD={sp['lambdaD']:.4f}, wp={sp['wps']:.4e}, wc={sp['wcs']:.4e}")
    print(f"         vtz={sp['vtzs']:.4e}, vdsz_si={sp['vdsz_SI']:.4e}, vdsr_si={sp['vdsr_SI']:.4e}")

# Manual integral check
s0 = species_data[0]
vdr_si = s0["vdsr_SI"]
vtps = s0["vtps"]
b_val = vdr_si / vtps
print(f"\nRing beam integral test: b = vdr/vtp = {vdr_si:.4e}/{vtps:.4e} = {b_val:.4f}")

# Test funAn at a=0.001 (small kx)
a_test = 0.001
An_bb = funAn(0, a_test, b_val, b_val)[0]
An_0b = funAn(0, a_test, b_val, 0.0)[0]
Bn_bb = funBn(0, a_test, b_val, b_val)[0]
Cn_bb = funCn(0, a_test, b_val, b_val)[0]
print(f"  funAn(n=0,a={a_test},b={b_val:.1f},c=b) = {An_bb:.6e}")
print(f"  funAn(n=0,a={a_test},b={b_val:.1f},c=0) = {An_0b:.6e}")
print(f"  funBn(n=0,a={a_test},b={b_val:.1f},c=b) = {Bn_bb:.6e}")
print(f"  funCn(n=0,a={a_test},b={b_val:.1f},c=b) = {Cn_bb:.6e}")

# Asab normalization
As_val = np.exp(-b_val**2) + np.sqrt(np.pi) * b_val * erfc(-b_val)
print(f"  As(b={b_val:.1f}) = {As_val:.6e}")

# Bessel comparison (vdr=0 limit)
as2 = 0.5 * a_test**2
gamn0 = besseli(0, as2) * np.exp(-abs(as2))
gamn1 = besseli(1, as2) * np.exp(-abs(as2))
gamn_n1 = besseli(-1, as2) * np.exp(-abs(as2))
gamnp = (besseli(1, as2) + besseli(-1, as2) - 2.0 * besseli(0, as2)) * np.exp(-abs(as2)) / 2.0
An_bessel = 4.0 / 1.0 * gamn0 / 2.0  # As=1 for vdr=0
print(f"\nBessel at a=0: An(n=0)={An_bessel:.6f}, gamn0={gamn0:.6f}")

# Direct scipy.quad check vs funAn
from scipy.integrate import quad
def manual_fAn(y):
    return jv(0, a_test * y)**2 * np.exp(-(y - b_val)**2) * (y - b_val)
ym = 5.0
ymin = max(0.0, b_val - ym)
ymax = ym + b_val
val_manual, _ = quad(manual_fAn, ymin, ymax)
print(f"\nManual quad check: funAn(0,{a_test},{b_val:.1f},{b_val:.1f}) = {val_manual:.6e}")
print(f"  Our funAn = {An_bb:.6e}")

# Now test with vdr=0 (clear vdr)
sim2 = load_config("examples/ringbeam/parameters.toml")
for sp in sim2.species:
    sp.vdr = 0.0
species_data2 = compute_species(sim2.species, sim2.B0, sim2.munit)
alphas = np.array([sp["alphas"] for sp in species_data2])
Deltas = np.array([sp["Deltas"] for sp in species_data2])
Tps = np.array([sp["Tps_SI"] for sp in species_data2])
ms_arr = np.array([sp["ms_SI"] for sp in species_data2])
vdsr2 = np.array([sp["vdsr_SI"] for sp in species_data2])
wcs_arr = np.array([sp["wcs"] for sp in species_data2])
lc2 = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr2, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data2])
lc2["lmdTab"] = Tzs_arr[np.newaxis, :] / lc2["Tpsab"]

kz = 0.01 * kn
M_vdr0, _ = build_em3d_matrix(1e-30, kz, species_data2, lc2, J=8, N_default=8)
omega_vdr0 = np.linalg.eigvals(M_vdr0.toarray())

# Find growing mode
growing0 = [w for w in omega_vdr0 if w.imag > 1e-6]
if growing0:
    best0 = max(growing0, key=lambda w: w.imag)
    print(f"\nvdr=0: growing wr/wn={best0.real/wn:.6f}, wi/wn={best0.imag/wn:.6e}")

# With vdr=0.05
alphas2 = np.array([sp["alphas"] for sp in species_data])
Deltas2 = np.array([sp["Deltas"] for sp in species_data])
Tps2 = np.array([sp["Tps_SI"] for sp in species_data])
ms2 = np.array([sp["ms_SI"] for sp in species_data])
vdsr_orig = np.array([sp["vdsr_SI"] for sp in species_data])
wcs2 = np.array([sp["wcs"] for sp in species_data])
lc_orig = compute_losscone_params(alphas2, Deltas2, Tps2, ms2, vdsr_orig, wcs2, KB)
Tzs2 = np.array([sp["Tzs_SI"] for sp in species_data])
lc_orig["lmdTab"] = Tzs2[np.newaxis, :] / lc_orig["Tpsab"]

M_vdr05, _ = build_em3d_matrix(1e-30, kz, species_data, lc_orig, J=8, N_default=8)
omega_vdr05 = np.linalg.eigvals(M_vdr05.toarray())
growing05 = [w for w in omega_vdr05 if w.imag > 1e-6]
if growing05:
    best05 = max(growing05, key=lambda w: w.imag)
    print(f"vdr=0.05: growing wr/wn={best05.real/wn:.6f}, wi/wn={best05.imag/wn:.6e}")

print(f"\nMATLAB vdr=0.05: wr/wn=0.226603, wi/wn=0.064780")
