"""Debug ES3D matrix construction."""
import numpy as np
from bo.config.params import SimulationParams, SpeciesParams
from bo.config.normalize import compute_normalization
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix
from bo.utils.jpole import get_jpole_coeffs

sim = SimulationParams(
    iem=0, B0=1e-30, N=3, J=8, sp=0,
    species=[SpeciesParams(q=1.0, m=1.0, n=1.0e10, Tz=100.0, Tp=100.0, alpha=1.0, Delta=1.0)],
    munit=1.6726219e-27
)
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sim, species_data)
wn = norm['wn']
kn = norm['kn']
print(f'wn={wn:.4e}, kn={kn:.4e}')
print(f'wp={species_data[0]["wps"]:.4e}')

alphas = np.array([sp['alphas'] for sp in species_data])
Deltas = np.array([sp['Deltas'] for sp in species_data])
Tps = np.array([sp['Tps_SI'] for sp in species_data])
ms = np.array([sp['ms_SI'] for sp in species_data])
vdsr = np.array([sp['vdsr_SI'] for sp in species_data])
wcs = np.array([sp['wcs'] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs, KB)
lmdT = np.array([sp['lmdT'] for sp in species_data])
lc['lmdTab'] = np.broadcast_to(lmdT[np.newaxis, :], (2, len(species_data))).copy()

for k_norm in [0.5]:
    kz = k_norm * kn
    M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8)
    M_dense = M.toarray()
    
    print(f'\nk/kn={k_norm}: NN={M.shape[0]}')
    print('csnj (diagonal):', np.diag(M_dense)[:-1].real)
    print('bsnj (last col):', M_dense[:-1, -1].real)
    print('last row (except corner):', M_dense[-1, :-1].real)
    print('corner:', M_dense[-1, -1].real, M_dense[-1, -1].imag)
    
    # Check manual computation
    bj, cj = get_jpole_coeffs(8)
    vtzs = species_data[0]['vtzs']
    wps2 = species_data[0]['wps']**2
    kv = kz * vtzs  # kx≈0
    print(f'\nManual check: vtzs={vtzs:.4e}, kz={kz:.4e}, kv={kv:.4e}')
    for j in range(8):
        csnj_j = cj[j] * kv
        bsnj_j = 2.0 * 1.0 * wps2 * bj[j] * cj[j] / kv
        print(f'  j={j}: csnj={csnj_j:.6e}, bsnj={bsnj_j:.6e}')
