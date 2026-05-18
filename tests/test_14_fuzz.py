"""Boundary and fuzz-style checks for NumPy/JAX EM3D alignment."""

from __future__ import annotations

import numpy as np
import pytest
from bo.core.units import UnitSystem
from bo.public import SimulationConfig, SolverConfig, Species

pytestmark = pytest.mark.backend("jax")


def _make_random_config(rng: np.random.Generator, species_count: int = 2) -> SimulationConfig:
    """Generate a bounded random EM3D plasma configuration.

    Role:
        Exercises a small sample of ordinary magnetized multi-species inputs
        without depending on external fixture files.

    Formula:
        The helper draws density and temperature in log space, then compares
        eigenvalue sets after both backends build M(kx,kz).

    Units:
        SI BO inputs: B0 in Tesla, density in m^-3, temperature in eV, and
        drifts in v/c.

    Branch assumptions:
        Species are magnetized. Charge signs and masses are sampled from broad
        but numerically moderate ranges to avoid pathological singular cases.
    """
    species = []
    for _ in range(species_count):
        charge_number = float(rng.choice([1.0, -1.0]))
        mass_number = (
            float(rng.uniform(1.0, 100.0))
            if charge_number > 0.0
            else float(rng.uniform(1e-4, 1e-2))
        )
        temperature = 10.0 ** float(rng.uniform(-1.0, 3.0))
        species.append(
            Species(
                charge_number=charge_number,
                mass_number=mass_number,
                density=10.0 ** float(rng.uniform(3.0, 8.0)),
                temperature_parallel=temperature,
                temperature_perp=temperature,
                drift_parallel=float(rng.normal(0.0, 0.01)),
                drift_x=float(rng.normal(0.0, 0.01)),
            )
        )

    return SimulationConfig(
        B0=10.0 ** float(rng.uniform(-9.0, -5.0)),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=tuple(species),
        munit=UnitSystem.si().mp,
    )


def _build_and_eig(
    config: SimulationConfig,
    *,
    kn_factor: float = 1.0,
    kx_over_kz: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build NumPy and JAX EM3D matrices and return normalized eigenvalues."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from bo.backends.jax import diffable_eigvals_dense, make_dense_em3d_matrix
    from bo.solvers.em3d import build_em3d_matrix

    plasma = config.to_plasma_state().derive()
    wn = plasma.normalization.frequency
    kn = plasma.normalization.wavenumber
    kz = kn_factor * kn
    kx = kx_over_kz * kz

    matrix_np, _ = build_em3d_matrix(
        kx,
        kz,
        plasma,
        J=config.solver.j_poles,
        N_default=config.solver.harmonics,
    )
    omega_np = np.linalg.eigvals(matrix_np.toarray()) / wn
    omega_np = omega_np[np.argsort(-omega_np.imag)]

    matrix_jax = make_dense_em3d_matrix(
        kx,
        kz,
        plasma,
        J=config.solver.j_poles,
        N_default=config.solver.harmonics,
    )
    omega_jax = np.asarray(diffable_eigvals_dense(matrix_jax)) / wn
    return omega_np, omega_jax


def _max_closest_match(reference: np.ndarray, candidate: np.ndarray, count: int = 20) -> float:
    """Return the largest nearest-neighbor eigenvalue mismatch."""
    return max(min(abs(value - candidate)) for value in reference[:count] if abs(value) > 1e-10)


def test_random_magnetized_configs_match_between_numpy_and_jax():
    """A small deterministic random sample should align across backends."""
    rng = np.random.default_rng(1234)
    for _ in range(3):
        config = _make_random_config(rng)
        omega_np, omega_jax = _build_and_eig(config)
        assert _max_closest_match(omega_np, omega_jax, count=12) < 5e-6


def test_boundary_kx_zero():
    """Pure parallel propagation should work without singular matrix assembly."""
    config = SimulationConfig(
        B0=1e-7,
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e6, 100.0, 100.0),
            Species(-1.0, 0.0005447, 1e6, 100.0, 100.0),
        ),
        munit=UnitSystem.si().mp,
    )

    omega_np, omega_jax = _build_and_eig(config, kx_over_kz=0.0)

    assert _max_closest_match(omega_np, omega_jax) < 1e-7


def test_boundary_cold_plasma():
    """Very cold finite-temperature plasma should produce stable eigenvalues."""
    config = SimulationConfig(
        B0=1e-6,
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e7, 1e-6, 1e-6),
            Species(-1.0, 0.0005447, 1e7, 1e-6, 1e-6),
        ),
        munit=UnitSystem.si().mp,
    )

    omega_np, omega_jax = _build_and_eig(config)

    assert _max_closest_match(omega_np, omega_jax) < 1e-6


def test_boundary_hot_plasma():
    """Large temperatures should remain numerically aligned across backends."""
    config = SimulationConfig(
        B0=1e-7,
        solver=SolverConfig(model="em3d", harmonics=2, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e6, 1e6, 1e6),
            Species(-1.0, 0.0005447, 1e6, 1e5, 1e5),
        ),
        munit=UnitSystem.si().mp,
    )

    omega_np, omega_jax = _build_and_eig(config)

    assert _max_closest_match(omega_np, omega_jax) < 5e-6


def test_boundary_b0_zero():
    """Unmagnetized B0=0 input should still assemble and solve."""
    config = SimulationConfig(
        B0=0.0,
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        species=(Species(-1.0, 0.0005447, 1e7, 100.0, 100.0),),
        munit=UnitSystem.si().mp,
    )

    omega_np, omega_jax = _build_and_eig(config)

    assert _max_closest_match(omega_np, omega_jax) < 1e-6


def test_jpole_convergence():
    """Eigenvalue sets should remain close as J-pole order increases."""
    from bo.solvers.em3d import build_em3d_matrix

    config = SimulationConfig(
        B0=1e-7,
        solver=SolverConfig(model="em3d", harmonics=2, j_poles=8),
        species=(
            Species(1.0, 1.0, 1e6, 100.0, 100.0),
            Species(-1.0, 0.0005447, 1e6, 10.0, 100.0),
        ),
        munit=UnitSystem.si().mp,
    )
    plasma = config.to_plasma_state().derive()
    wn = plasma.normalization.frequency
    kz = plasma.normalization.wavenumber
    kx = 0.3 * kz

    previous = None
    max_diff = 0.0
    for j_poles in (4, 8, 12):
        matrix, _ = build_em3d_matrix(kx, kz, plasma, J=j_poles, N_default=2)
        omega = np.linalg.eigvals(matrix.toarray()) / wn
        if previous is not None:
            max_diff = _max_closest_match(omega, previous)
        previous = omega

    assert max_diff < 1.0
