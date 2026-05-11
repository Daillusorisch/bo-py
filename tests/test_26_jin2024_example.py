"""Smoke tests for the Jin et al. 2024 reproduction example."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


def _load_jin_module():
    path = Path(__file__).resolve().parents[1] / "examples" / "reproduce_jin2024.py"
    spec = importlib.util.spec_from_file_location("reproduce_jin2024", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_jin2024_dispersion_smoke_is_finite_and_growing():
    jin = _load_jin_module()
    species_data, losscone_data, wn, kn = jin.build_table1_species(6.5e-9)
    k_norm = np.array([0.10, 0.19, 0.30])
    omega_r, omega_i = jin.compute_dispersion(
        species_data,
        losscone_data,
        k_norm * kn,
        theta_deg=25.0,
        J=8,
        N=1,
        imethod=1,
    )

    wr_n = omega_r / wn
    wi_n = omega_i / wn

    assert np.isfinite(wr_n).all()
    assert np.isfinite(wi_n).all()
    assert np.max(wi_n) > 0.0
