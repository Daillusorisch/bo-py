"""Tests for public dispersion/eigensolve/scan wrappers."""

from __future__ import annotations

import numpy as np
import pytest
from bo.public import (
    DispersionScanner,
    EigenSolveOptions,
    EM3DModel,
    ES3DModel,
    FluidModel,
    ModeMatcher,
    ScipyEigenSolver,
    SimulationConfig,
    SolverConfig,
    Species,
    WaveVector,
)


def _cold_config() -> SimulationConfig:
    return SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        output_level=0,
    )


def test_wave_vector_construction():
    k = WaveVector.from_magnitude_angle(2.0, 30.0)

    np.testing.assert_allclose(k.magnitude, 2.0)
    np.testing.assert_allclose(k.theta_deg, 30.0)
    np.testing.assert_allclose(k.kx, 1.0)
    np.testing.assert_allclose(k.kz, np.sqrt(3.0))


def test_em3d_model_and_eigensolver_solve_one_point():
    config = _cold_config()
    model = EM3DModel(config)
    operator = model.build_operator(WaveVector(kx=1e-30, kz=1e-4))
    result = ScipyEigenSolver().solve(operator)

    assert result.omega.size > 0
    assert operator.matrix.shape == result.matrix_shape
    assert np.isfinite(result.omega).all()


def test_scipy_eigensolver_accepts_explicit_options():
    config = _cold_config()
    operator = EM3DModel(config).build_operator(WaveVector(kx=1e-30, kz=1e-4))

    result = ScipyEigenSolver(
        EigenSolveOptions(max_modes=4, sigma=1.0j, use_sparse=False)
    ).solve(operator)

    assert result.omega.size == operator.matrix.shape[0]


@pytest.mark.backend("jax")
def test_em3d_model_uses_jax_backend_when_requested():
    numpy_config = _cold_config()
    jax_config = SimulationConfig(
        B0=numpy_config.B0,
        species=numpy_config.species,
        solver=SolverConfig(model="em3d", backend="jax", harmonics=1, j_poles=8),
        output_level=0,
    )

    k = WaveVector(kx=1e-30, kz=1e-4)
    numpy_operator = EM3DModel(numpy_config).build_operator(k)
    jax_operator = EM3DModel(jax_config).build_operator(k)

    assert jax_operator.backend_name == "jax"
    max_matrix_diff = np.max(
        np.abs(jax_operator.matrix.toarray() - numpy_operator.matrix.toarray())
    )
    assert max_matrix_diff < 0.01

    jax_result = ScipyEigenSolver().solve(jax_operator)
    assert jax_result.omega.size > 0
    assert np.isfinite(jax_result.omega).all()


def test_es3d_model_and_fluid_model_solve_one_point():
    es3d_config = SimulationConfig(
        B0=1.435e-7,
        species=(
            Species(1.0, 1.0, 1.0e6, 10.0, 10.0, magnetized=False),
            Species(-1.0, 0.0005447, 1.0e6, 10.0, 10.0, magnetized=False),
        ),
        solver=SolverConfig(model="es3d", harmonics=1, j_poles=8),
        output_level=0,
    )
    es3d_result = ScipyEigenSolver().solve(
        ES3DModel(es3d_config).build_operator(WaveVector(kx=1e-30, kz=1e-4))
    )
    assert es3d_result.omega.size > 0

    fluid_config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="fluid", harmonics=1, j_poles=8),
        output_level=0,
    )
    fluid_result = ScipyEigenSolver().solve(
        FluidModel(fluid_config).build_operator(WaveVector(kx=1e-30, kz=1e-4))
    )
    assert fluid_result.omega.size > 0


def test_dispersion_scanner_scans_wave_vectors():
    config = _cold_config()
    scanner = DispersionScanner(
        model=EM3DModel(config),
        eigensolver=ScipyEigenSolver(),
        matcher=ModeMatcher(),
    )

    scan = scanner.scan_magnitude(
        k_values=[1e-4, 2e-4],
        theta_deg=0.0,
        selector=lambda result: ModeMatcher().select_growing(result),
    )

    k_values, wr, wi = scan.arrays()
    assert k_values.shape == (2,)
    assert wr.shape == (2,)
    assert wi.shape == (2,)
    assert np.all(np.isfinite(wr))
