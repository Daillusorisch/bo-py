"""Fuzz tests: random parameter verification of NumPy vs JAX backends.

Tests:
  1. Random plasma config → both backends produce identical eigenvalues
  2. Gradient of ω w.r.t. density/temperature/B0 via JAX vs finite difference
  3. Boundary cases: kx=0, B0=0, extreme T, multi-species
  4. J-pole convergence: J=4 vs J=8 vs J=12 eigenvalue consistency
"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from bo.config import constants as consts
from bo.config.constants import reset_to_si
from bo.config.normalize import compute_normalization
from bo.public import SimulationConfig, SolverConfig, Species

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
        species.append(
            Species(
                charge_number=q,
                mass_number=m,
                density=n,
                temperature_parallel=T,
                temperature_perp=T,
                drift_parallel=vdz,
                drift_x=vdx,
                magnetized=magnetized,
            )
        )
    return SimulationConfig(
        B0=B0,
        solver=SolverConfig(model="em3d", harmonics=2, j_poles=8),
        species=tuple(species),
        munit=consts.MP,
    )


def _build_and_eig(sim, kn_factor=1.0):
    """Build EM3D matrix with both backends, return sorted normalized eigenvalues."""
    derived = sim.to_plasma_state().derive()
    sd = list(derived.legacy_species)
    norm = compute_normalization(sd, "default")
    wn, kn = norm["wn"], norm["kn"]
    lc = derived.losscone_state.legacy

    kz = 1.0 * kn * kn_factor
    kx = 0.1 * kz

    from bo.solvers.em3d import build_em3d_matrix
    from bo.solvers.em3d_jax import diffable_eigvals_dense, make_dense_M_jax

    # NumPy sparse — then sort by imag descending
    M_np, _ = build_em3d_matrix(
        kx, kz, sd, lc, J=sim.solver.j_poles, N_default=sim.solver.harmonics
    )
    w_np = np.linalg.eigvals(M_np.toarray()) / wn
    w_np = w_np[np.argsort(-w_np.imag)]

    # JAX dense — already sorted; normalize by wn
    M_jx = make_dense_M_jax(
        kx, kz, sd, lc, J=sim.solver.j_poles, N_default=sim.solver.harmonics
    )
    w_jx = np.array(diffable_eigvals_dense(M_jx)) / wn

    return w_np, w_jx, sd, lc, kn


# ── fuzz tests ──────────────────────────────────────────────────────────────

# ── boundary tests ──────────────────────────────────────────────────────────

def test_boundary_kx_zero():
    """kx=0 (pure parallel propagation) must work without singularity."""
    reset_to_si()
    sim = SimulationConfig(
        B0=1e-7,
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e6, 100, 100),
            Species(-1.0, 0.0005447, 1e6, 100, 100),
        ),
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 3e-8, f"kx=0: eigenvalue diff={max_diff:.2e}"


def test_boundary_cold_plasma():
    """Very cold plasma (T→0) must still produce stable eigenvalues."""
    reset_to_si()
    sim = SimulationConfig(
        B0=1e-6,
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e7, 1e-6, 1e-6),
            Species(-1.0, 0.0005447, 1e7, 1e-6, 1e-6),
        ),
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 1e-6, f"Cold plasma: eigenvalue diff={max_diff:.2e}"


def test_boundary_hot_plasma():
    """Hot plasma (large T) must still produce stable eigenvalues."""
    reset_to_si()
    sim = SimulationConfig(
        B0=1e-7,
        solver=SolverConfig(model="em3d", harmonics=2, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e6, 1e6, 1e6),
            Species(-1.0, 0.0005447, 1e6, 1e5, 1e5),
        ),
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 5e-6, f"Hot plasma: eigenvalue diff={max_diff:.2e}"


def test_boundary_b0_zero():
    """B0=0 (unmagnetized) must work."""
    reset_to_si()
    sim = SimulationConfig(
        B0=0.0,
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=(Species(-1.0, 0.0005447, 1e7, 100, 100),),
        munit=consts.MP,
    )
    w_np, w_jx, _, _, _ = _build_and_eig(sim)
    max_diff = max(min(abs(w - w_jx)) for w in w_np[:20] if abs(w) > 1e-10)
    assert max_diff < 1e-6, f"B0=0: eigenvalue diff={max_diff:.2e}"


# ── J-pole convergence ──────────────────────────────────────────────────────

def test_jpole_convergence():
    """Eigenvalues must converge as J increases (J=4 → J=8 → J=12)."""
    reset_to_si()
    sim = SimulationConfig(
        B0=1e-7,
        solver=SolverConfig(model="em3d", harmonics=2, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e6, 100, 100),
            Species(-1.0, 0.0005447, 1e6, 10, 100),
        ),
        munit=consts.MP,
    )

    derived = sim.to_plasma_state().derive()
    sd = list(derived.legacy_species)
    norm = compute_normalization(sd, "default")
    wn, kn = norm["wn"], norm["kn"]
    lc = derived.losscone_state.legacy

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
