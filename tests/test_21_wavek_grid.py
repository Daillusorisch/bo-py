"""Tests for wavek.grid k-range derivation and polar grid generation."""

from types import SimpleNamespace

import numpy as np
import pytest
from bo.core.units import UnitSystem
from wavek.grid import compute_k_range, make_polar_grid


@pytest.fixture
def cold_plasma():
    return _derived_plasma_stub(
        [
            (1.0e6, 1.0e5, 1.0e5),
            (1.0e6, 1.0e5, -1.0e5),
        ]
    )


@pytest.fixture
def hot_plasma():
    return _derived_plasma_stub([(3.0e4, 1.0e7, 3.0e2)])


def _derived_plasma_stub(rows):
    return SimpleNamespace(
        units=UnitSystem.si(),
        solver_species=tuple(
            SimpleNamespace(
                plasma_frequency=wps,
                thermal_perp=vtps,
                gyrofrequency=wcs,
            )
            for wps, vtps, wcs in rows
        ),
    )


def test_k_range_cold(cold_plasma):
    rng = compute_k_range(cold_plasma, omega_obs=1.0e4)
    assert rng["k_min"] > 0
    assert rng["k_max"] >= rng["k_min"]
    assert rng["k_thermal"] >= rng["k_gyro"]


def test_k_range_hot(hot_plasma):
    rng = compute_k_range(hot_plasma, omega_obs=1.0e4)
    assert rng["k_gyro"] > 0
    assert rng["k_max"] >= rng["k_gyro"]


def test_make_polar_grid(cold_plasma):
    rng = compute_k_range(cold_plasma, omega_obs=1.0e4)
    ks, thetas, kpp = make_polar_grid(rng, 1.0e4, n_k=10, n_theta=15)

    assert ks.shape == (10,)
    assert thetas.shape == (15,)
    assert kpp.shape == (10, 15, 2)

    assert ks[0] < ks[-1]
    assert 0 < thetas[0] < 10
    assert 170 < thetas[-1] < 180

    k_par = kpp[:, :, 0]
    k_perp = kpp[:, :, 1]
    computed_mag = np.sqrt(k_par**2 + k_perp**2)
    np.testing.assert_allclose(computed_mag[0, :], ks[0], rtol=1e-10)
