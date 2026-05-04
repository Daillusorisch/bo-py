"""Print detailed csnj/bsnj for ES3D beam to identify formula errors."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.utils.jpole import get_jpole_coeffs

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
kx = 1e-30
k = np.sqrt(kx**2 + kz**2)

bj, cj = get_jpole_coeffs(J=8)
J = 8

# Magnetized species setup
jds_set = set()
for s in range(len(species_data)):
    if species_data[s]["magnetized"] == 0:
        jds_set.add(s)

S = len(species_data)
N_harm = 1
Ns = np.zeros(S, dtype=int); Nss = np.zeros(S, dtype=int)
for s in range(S):
    if s in jds_set: Ns[s] = lc["nrsab"][s]
    else: Ns[s] = 2*N_harm+1; Nss[s] = N_harm

SNJ = int(np.sum(Ns)) * J
print(f"S={S}, N_harm={N_harm}, Ns={Ns}, SNJ={SNJ}, NN={SNJ+1}")
print(f"kz={kz:.6e}, kx={kx:.6e}, k^2={k**2:.6e}")
print(f"wn={wn:.4e}")

# Print csnj and bsnj for first few poles of both species
if kz < 0: czjj = -cj
else: czjj = cj.copy()

ktab = lc["vtpsab"]
rhocsab = lc["rhocsab"]
rsab = lc["rsab"]
Asab = lc["Asab"]

snj = 0
for s in range(S):
    sp = species_data[s]
    wps2 = sp["wps"] ** 2
    vtz = sp["vtzs"]
    vtps_val = sp["vtps"]
    wcs_s = sp["wcs"]
    vdsz_si = sp["vdsz_SI"]
    print(f"\n=== Species {s}: q={sp['qs']}, m/me={sp['ms']/9.1094e-31:.3f}, n={sp['ns']:.1e}")
    print(f"    wps2={wps2:.4e}, wcs={wcs_s:.4e}, vtz={vtz:.4e}, vdsz={vdsz_si:.4e}")
    
    if s in jds_set:
        # Unmagnetized
        n_iter_range = range(1, Ns[s]+1)
    else:
        n_iter_range = range(-Nss[s], Nss[s]+1)
    
    for n in n_iter_range:
        csnj_n0 = None
        for j_idx in range(min(J, 2)):  # first 2 J-poles
            if s in jds_set:
                iab = n-1
                kv = np.sqrt((kx*lc["vtpsab"][iab,s])**2 + (kz*vtz)**2)
                csnj_val = cj[j_idx] * kv + kz*vdsz_si
                bsnj_val = 2.0 * rsab[iab,s] * wps2 * bj[j_idx] * cj[j_idx] / kv
                print(f"  n={n:2d} j={j_idx}: csnj=({csnj_val.real:12.4e},{csnj_val.imag:12.4e})  bsnj=({bsnj_val.real:12.4e},{bsnj_val.imag:12.4e})")
            else:
                as_val = kx * rhocsab[0, s] * np.sqrt(2.0)
                from scipy.special import iv as besseli
                as2 = 0.5 * as_val**2
                gamn = besseli(n, as2) * np.exp(-abs(as2))
                An_val = 4.0 / Asab[0, s] * gamn / 2.0
                csnj_val = czjj[j_idx] * kz * vtz + kz*vdsz_si + n*wcs_s
                term1 = An_val * kz / vtz * czjj[j_idx]
                term2 = An_val * n * wcs_s / (ktab[0, s]**2)
                bsnj_val = rsab[0, s] * wps2 * bj[j_idx] * (term1 + term2) / k**2
                print(f"  n={n:2d} j={j_idx}: An={An_val:.4e}")
                print(f"    term1=({term1.real:12.4e},{term1.imag:12.4e}) term2={term2:12.4e}")
                print(f"    csnj=({csnj_val.real:12.4e},{csnj_val.imag:12.4e})")
                print(f"    bsnj=({bsnj_val.real:12.4e},{bsnj_val.imag:12.4e})")
        snj += 1
