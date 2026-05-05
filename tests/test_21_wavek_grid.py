"""Tests for wavek.grid — k-range derivation and polar grid generation."""
import numpy as np
import pytest

from wavek.grid import compute_k_range, make_polar_grid


@pytest.fixture
def cold_species():
    return [
        {"wps": 1.0e6, "vtps": 1.0e5, "wcs": 1.0e5},
        {"wps": 1.0e6, "vtps": 1.0e5, "wcs": -1.0e5},
    ]


@pytest.fixture
def hot_species():
    return [
        {"wps": 3.0e4, "vtps": 1.0e7, "wcs": 3.0e2},
    ]


def test_k_range_cold(cold_species):
    rng = compute_k_range(cold_species, omega_obs=1.0e4)
    assert rng["k_min"] > 0
    assert rng["k_max"] >= rng["k_min"]
    assert rng["k_thermal"] >= rng["k_gyro"]  # cold → thermal dominates


def test_k_range_hot(hot_species):
    rng = compute_k_range(hot_species, omega_obs=1.0e4)
    assert rng["k_gyro"] > 0
    assert rng["k_max"] >= rng["k_gyro"]


def test_make_polar_grid(cold_species):
    rng = compute_k_range(cold_species, omega_obs=1.0e4)
    ks, thetas, kpp = make_polar_grid(rng, 1.0e4, n_k=10, n_theta=15)

    assert ks.shape == (10,)
    assert thetas.shape == (15,)
    assert kpp.shape == (10, 15, 2)

    assert ks[0] < ks[-1]  # log-spaced
    assert 0 < thetas[0] < 10
    assert 170 < thetas[-1] < 180

    k_par = kpp[:, :, 0]
    k_perp = kpp[:, :, 1]
    computed_mag = np.sqrt(k_par**2 + k_perp**2)
    np.testing.assert_allclose(computed_mag[0, :], ks[0], rtol=1e-10)
