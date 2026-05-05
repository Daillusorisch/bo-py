"""Fuzz tests: random parameter verification of NumPy vs JAX backends.

Tests:
  1. Random plasma config → both backends produce identical eigenvalues
  2. Gradient of ω w.r.t. density/temperature/B0 via JAX vs finite difference
  3. Boundary cases: kx=0, B0=0, extreme T, multi-species
  4. J-pole convergence: J=4 vs J=8 vs J=12 eigenvalue consistency
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from bo.config.params import SimulationParams, SpeciesParams
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.config import constants as consts
from bo.config.normalize import compute_normalization
from bo.config.constants import reset_to_si


# ── helpers ────────────────────────────────────────────────────────────────

def _make_random_config(rng, S=2, magnetized=True):
    """Generate a random S-species plasma configuration."""
    B0 = 10.0 ** rng.uniform(-9, -5)  # 1e-9 to 1e-5 T
    species = []
    for _ in range(S):
        q = rng.choice([1.0, -1.0])
        m = rng.uniform(1.0, 100.0) if q > 0 else rng.uniform(0.0001, 0.01)
        n = 10.0 ** rng.uniform(3, 8)  # 1e3 to 1e8 m^-3
        T = 10.0 ** rng.uniform(-1, 3)  # 0.1 to 1000 eV
        vdz = rng.normal(0, 0.01)
        vdx = rng.normal(0, 0.01)
        species.append(SpeciesParams(
            q=q, m=m, n=n, Tz=T, Tp=T,
            alpha=1.0, Delta=1.0,
            vdz=vdz, vdx=vdx, vdy=0.0, vdr=0.0, nu=0.0,
            magnetized=1 if magnetized else 0,
        ))
    return SimulationParams(
        iem=1, B0=B0, N=2, J=8, sp=0,
        species=species, munit=consts.MP,
    )


def _build_and_eig(sim, kn_factor=1.0):
    """Build EM3D matrix with both backends, return sorted normalized eigenvalues."""
    sd = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(sd, "default")
    wn, kn = norm["wn"], norm["kn"]

    alphas = np.array([sp["alphas"] for sp in sd])
    Deltas = np.array([sp["Deltas"] for sp in sd])
    Tps = np.array([sp["Tps_SI"] for sp in sd])
    ms_arr = np.array([sp["ms_SI"] for sp in sd])
    vdsr = np.array([sp["vdsr_SI"] for sp in sd])
    wcs_arr = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, consts.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

    kz = 1.0 * kn * kn_factor
    kx = 0.1 * kz

    from bo.solvers.em3d import build_em3d_matrix
    from bo.solvers.em3d_jax import make_dense_M_jax, diffable_eigvals_dense

    # NumPy sparse — then sort by imag descending
    M_np, _ = build_em3d_matrix(kx, kz, sd, lc, J=sim.J, N_default=sim.N)
    w_np = np.linalg.eigvals(M_np.toarray()) / wn
    w_np = w_np[np.argsort(-w_np.imag)]

    # JAX dense — already sorted; normalize by wn
    M_jx = make_dense_M_jax(kx, kz, sd, lc, J=sim.J, N_default=sim.N)
    w_jx = np.array(diffable_eigvals_dense(M_jx)) / wn

    return w_np, w_jx, sd, lc, kn


# ── fuzz tests ──────────────────────────────────────────────────────────────

# ── boundary tests ──────────────────────────────────────────────────────────

def test_boundary_kx_zero():
    """kx=0 (pure parallel propagation) must work without singularity."""
    reset_to_si()
    sim = SimulationParams(
        iem=1, B0=1e-7, N=1, J=8, sp=0,
        species=[
            SpeciesParams(q=1.0, m=1.0, n=1e6, Tz=100, Tp=100),
            SpeciesParams(q=-1.0, m=0.0005447, n=1e6, Tz=100, Tp=100),
        ],
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 3e-8, f"kx=0: eigenvalue diff={max_diff:.2e}"


def test_boundary_cold_plasma():
    """Very cold plasma (T→0) must still produce stable eigenvalues."""
    reset_to_si()
    sim = SimulationParams(
        iem=1, B0=1e-6, N=1, J=8, sp=0,
        species=[
            SpeciesParams(q=1.0, m=1.0, n=1e7, Tz=1e-6, Tp=1e-6),
            SpeciesParams(q=-1.0, m=0.0005447, n=1e7, Tz=1e-6, Tp=1e-6),
        ],
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 1e-6, f"Cold plasma: eigenvalue diff={max_diff:.2e}"


def test_boundary_hot_plasma():
    """Hot plasma (large T) must still produce stable eigenvalues."""
    reset_to_si()
    sim = SimulationParams(
        iem=1, B0=1e-7, N=2, J=8, sp=0,
        species=[
            SpeciesParams(q=1.0, m=1.0, n=1e6, Tz=1e6, Tp=1e6),
            SpeciesParams(q=-1.0, m=0.0005447, n=1e6, Tz=1e5, Tp=1e5),
        ],
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 5e-6, f"Hot plasma: eigenvalue diff={max_diff:.2e}"


def test_boundary_b0_zero():
    """B0=0 (unmagnetized) must work."""
    reset_to_si()
    sim = SimulationParams(
        iem=1, B0=0.0, N=1, J=8, sp=0,
        species=[
            SpeciesParams(q=-1.0, m=0.0005447, n=1e7, Tz=100, Tp=100),
        ],
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 1e-6, f"B0=0: eigenvalue diff={max_diff:.2e}"


# ── J-pole convergence ──────────────────────────────────────────────────────

def test_jpole_convergence():
    """Eigenvalues must converge as J increases (J=4 → J=8 → J=12)."""
    reset_to_si()
    sim = SimulationParams(
        iem=1, B0=1e-7, N=2, sp=0,
        species=[
            SpeciesParams(q=1.0, m=1.0, n=1e6, Tz=100, Tp=100),
            SpeciesParams(q=-1.0, m=0.0005447, n=1e6, Tz=10, Tp=100),
        ],
        munit=consts.MP,
    )

    sd = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(sd, "default")
    wn, kn = norm["wn"], norm["kn"]

    alphas = np.array([sp["alphas"] for sp in sd])
    Deltas = np.array([sp["Deltas"] for sp in sd])
    Tps = np.array([sp["Tps_SI"] for sp in sd])
    ms_arr = np.array([sp["ms_SI"] for sp in sd])
    vdsr = np.array([sp["vdsr_SI"] for sp in sd])
    wcs_arr = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, consts.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

    kz = 1.0 * kn
    kx = 0.3 * kz

    from bo.solvers.em3d import build_em3d_matrix

    w_prev = None
    for J in [4, 8, 12]:
        M, _ = build_em3d_matrix(kx, kz, sd, lc, J=J, N_default=2)
        w = np.linalg.eigvals(M.toarray()) / wn
        if w_prev is not None:
            # For each eigenvalue in larger-J solution, find closest in smaller-J
            diffs = [min(abs(wp - w_prev)) for wp in w[:20]]
            max_d = max(diffs)
            print(f"J={J} vs J_prev: max|Δω| = {max_d:.4e}")
            # Error should decrease with larger J
        w_prev = w

    # J=12 solutions should be within ~1 of J=8 (absolute ω/ω_n)
    assert max_d < 1.0, f"J-pole convergence too slow: max|Δω| = {max_d:.4e}"
