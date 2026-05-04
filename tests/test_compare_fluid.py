"""Compare Fluid solver results with MATLAB fhmm output."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB, C2
from bo.physics.species import compute_species
from bo.physics.fluid import compute_fluid_params
from bo.solvers.fluid import build_fluid_matrix
from bo.solvers.base import _solve_eigenvalues

sim = load_config("examples/fluid/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)
S = len(species_data)

# Normalization: wn = |wcs(1)|, kn = wps(1)/c
wn = abs(species_data[0]["wcs"])
kn = species_data[0]["wps"] / np.sqrt(C2)
print(f"wn={wn:.4e}, kn={kn:.4e}")

fluid_data = compute_fluid_params(species_data, sim.gamma0_para, sim.gamma0_perp)

# Load MATLAB reference
matlab_path = "bo-matlab/output/fhmm/bo_kwout_iem=3_S=2_fluid.txt"
matlab_data = np.loadtxt(matlab_path, skiprows=1)
matlab_k = matlab_data[:, 0]
matlab_wr1 = matlab_data[:, 1]
matlab_wi1 = matlab_data[:, 2]
matlab_wr2 = matlab_data[:, 3]
matlab_wi2 = matlab_data[:, 4]

print(f"\n{'k/kn':>10s}  {'Py wr1/wn':>14s}  {'ML wr1/wn':>14s}  {'|diff|':>12s}")
print("-" * 60)

for i in range(min(len(matlab_k), 5)):
    k_norm = matlab_k[i]
    kz = k_norm * kn
    M, _ = build_fluid_matrix(1e-30, kz, species_data, fluid_data, sim.B0)
    omega = _solve_eigenvalues(M, None, sp=0, nw=1, wg=0, iem=3, NN=M.shape[0])
    
    # Fluid has 4*S + 6 eigenvalues; find the three positive real branches
    pos_w = [(w.real/wn, w.imag/wn) for w in omega if w.real > 0]
    pos_w.sort(key=lambda x: x[0])  # sort by real frequency
    
    wr1_py, wi1_py = pos_w[0] if len(pos_w) > 0 else (0, 0)
    
    diff = abs(wr1_py - matlab_wr1[i])
    print(f"{k_norm:10.5f}  {wr1_py:14.6f}  {matlab_wr1[i]:14.6f}  {diff:12.4e}")

# More detailed debug: print all eigenvalues at first k point
k_norm = matlab_k[0]
kz = k_norm * kn
M, _ = build_fluid_matrix(1e-30, kz, species_data, fluid_data, sim.B0)
omega = np.linalg.eigvals(M.toarray())
print(f"\nAll eigenvalues at k/kn={k_norm:.5f}:")
for w in sorted(omega, key=lambda x: -x.imag)[:14]:
    print(f"  wr/wn={w.real/wn:12.6f}, wi/wn={w.imag/wn:12.6e}")
print(f"\nMATLAB at k/kn={k_norm:.5f}: wr1={matlab_wr1[0]:.6f}, wr2={matlab_wr2[0]:.6f}, wr3={matlab_data[0, 5]:.6f}")
