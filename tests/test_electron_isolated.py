"""Isolate electron species in Muschietti17 - single magnetized electron test."""
import numpy as np
from bo.config.params import SimulationParams, SpeciesParams
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.config import constants
from bo.config.constants import apply_normalized_units, reset_to_si
from bo.config.normalize import compute_normalization

def test_electron():
    reset_to_si()
    apply_normalized_units()
    
    # Single electron species matching Muschietti17 sp2
    sim = SimulationParams(
        iem=1, B0=1.0, N=3, J=8, sp=0,
        species=[SpeciesParams(q=-1.0, m=0.0011111, n=1.0, Tz=0.010, Tp=0.010)],
        munit=1.0  # normalized
    )
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(species_data, "default")
    wn = norm["wn"]
    kn = norm["kn"]
    print(f"Electron only: wn={wn:.4f}, kn={kn:.4f}")
    print(f"  wpe={species_data[0]['wps']:.4f}, wce={species_data[0]['wcs']:.4f}")
    print(f"  vtz={species_data[0]['vtzs']:.4f}, vtps={species_data[0]['vtps']:.4f}")
    
    alphas = np.array([sp["alphas"] for sp in species_data])
    Deltas = np.array([sp["Deltas"] for sp in species_data])
    Tps = np.array([sp["Tps_SI"] for sp in species_data])
    ms_arr = np.array([sp["ms_SI"] for sp in species_data])
    vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
    wcs_arr = np.array([sp["wcs"] for sp in species_data])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]
    
    # Test at theta=50, k/kn=10 (same as Muschietti17)
    theta = 50
    k_norm = 10.0
    tr = theta * np.pi / 180
    kz = np.cos(tr) * k_norm * kn
    kx = np.sin(tr) * k_norm * kn
    print(f"\n  theta={theta}, k/kn={k_norm}: kx={kx:.6e}, kz={kz:.6e}")
    
    # Test imethod=0
    M0, _ = build_em3d_matrix(kx, kz, species_data, lc, J=8, N_default=3, imethod=0)
    omega0 = np.linalg.eigvals(M0.toarray())
    em0 = [w for w in omega0 if 0.1 < w.real/wn < 1.0]
    print(f"\n  imethod=0: {len(em0)} modes in [0.1, 1.0]")
    for w in sorted(em0, key=lambda x: -x.real)[:5]:
        print(f"    wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")
    
    # Test imethod=1
    M1, _ = build_em3d_matrix(kx, kz, species_data, lc, J=8, N_default=3, imethod=1)
    omega1 = np.linalg.eigvals(M1.toarray())
    em1 = [w for w in omega1 if 0.1 < w.real/wn < 1.0]
    print(f"\n  imethod=1: {len(em1)} modes in [0.1, 1.0]")
    for w in sorted(em1, key=lambda x: -x.real)[:5]:
        print(f"    wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")
    
    # Find prominent modes
    print(f"\n  NN={M0.shape[0]}")
    
    # Cold theory predictions
    wpe = species_data[0]['wps']
    wce = abs(species_data[0]['wcs'])
    kc = np.sqrt(kx**2 + kz**2) * np.sqrt(constants.C2)
    em_cold = np.sqrt(wpe**2 + kc**2)
    r_cutoff = (wce + np.sqrt(wce**2 + 4*wpe**2)) / 2
    
    print(f"  Cold EM branch: wr={em_cold:.2f}, wr/wn={em_cold/wn:.2f}")
    print(f"  R-wave cutoff: wr={r_cutoff:.2f}, wr/wn={r_cutoff/wn:.2f}")
    print(f"  Upper hybrid: wr={np.sqrt(wpe**2+wce**2):.2f}, wr/wn={np.sqrt(wpe**2+wce**2)/wn:.2f}")
    
    # Find growing modes with imethod=0
    growing0 = [w for w in omega0 if w.imag > 1e-4]
    print(f"\n  imethod=0 growing modes: {len(growing0)}")
    for w in sorted(growing0, key=lambda x: -x.imag)[:5]:
        print(f"    wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")
    
    # Top modes
    top0 = sorted(omega0, key=lambda x: -abs(x.real))[:5]
    print(f"\n  imethod=0 top modes by |wr|:")
    for w in top0:
        print(f"    wr/wn={w.real/wn:.2f}, wi/wn={w.imag/wn:.4e}")

test_electron()
reset_to_si()
