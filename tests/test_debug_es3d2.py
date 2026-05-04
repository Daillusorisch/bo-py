"""Debug ES3D with B0=0."""
import numpy as np
from bo.config.params import SimulationParams, SpeciesParams
from bo.config.normalize import compute_normalization
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.base import _solve_eigenvalues

sim = SimulationParams(
    iem=0, B0=0.0, N=3, J=8, sp=0,
    species=[SpeciesParams(q=1.0, m=1.0, n=1.0e10, Tz=100.0, Tp=100.0, alpha=1.0, Delta=1.0)],
    munit=1.6726219e-27
)
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sim, species_data)
wn = norm['wn']
kn = norm['kn']
print(f'wn={wn:.4e}, kn={kn:.4e}')
wp = species_data[0]['wps']
print(f'wp={wp:.4e}, wp/wn={wp/wn:.4f}')

alphas = np.array([sp['alphas'] for sp in species_data])
Deltas = np.array([sp['Deltas'] for sp in species_data])
Tps = np.array([sp['Tps_SI'] for sp in species_data])
ms = np.array([sp['ms_SI'] for sp in species_data])
vdsr = np.array([sp['vdsr_SI'] for sp in species_data])
wcs = np.array([sp['wcs'] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs, KB)
lmdT = np.array([sp['lmdT'] for sp in species_data])
lc['lmdTab'] = np.broadcast_to(lmdT[np.newaxis, :], (2, len(species_data))).copy()

for k_norm in [0.1, 0.5, 1.0, 2.0]:
    kz = k_norm * kn
    M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8)
    print(f'\nk/kn={k_norm:.1f}: NN={M.shape[0]}')
    M_dense = M.toarray()
    omega = _solve_eigenvalues(M, None, sp=0, nw=1, wg=0, iem=0, NN=M.shape[0])
    idx = np.argsort(-omega.imag)
    omega = omega[idx]
    w_langmuir = np.sqrt(wp**2 + 3.0 * (k_norm*kn)**2 * species_data[0]['vtzs']**2 / 2.0)
    print(f'  Top 3 eigen ω/ω_n:')
    for i in range(min(3, len(omega))):
        print(f'    {i}: ω_r/ω_n={omega[i].real/wn:.6f}, ω_i/ω_n={omega[i].imag/wn:.6e}')
    print(f'  Expected Langmuir: ω_r/ω_n={w_langmuir/wn:.6f}')
