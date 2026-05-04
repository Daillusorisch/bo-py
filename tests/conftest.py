"""Shared pytest fixtures and utilities for BO verification tests."""
import os
import numpy as np
import pytest
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.config.constants import reset_to_si
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.physics.fluid import compute_fluid_params
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix
from bo.solvers.base import _solve_eigenvalues
from bo.config import constants as consts

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(autouse=True)
def reset_constants():
    """Reset physical constants to SI before each test."""
    reset_to_si()


def load_kwout(filename):
    """Load MATLAB kwout file: (k_norm, wr_norm, wi_norm) for first traced branch."""
    path = os.path.join(FIXTURES_DIR, filename)
    raw = np.loadtxt(path, skiprows=1)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    return raw[:, 0], raw[:, 1], raw[:, 2]


def load_mat_eigenvalues(filename):
    """Load MATLAB .mat file with eigenvalues. Returns (wr_norm, wi_norm) arrays."""
    from scipy.io import loadmat
    path = os.path.join(FIXTURES_DIR, filename)
    ml = loadmat(path)
    omega = ml["omega"].flatten()
    wn = ml["wn"][0, 0]
    return omega.real / wn, omega.imag / wn


def solve_at_point(sim, species_data, lc, k_norm, kn, theta_deg=0, wn=None):
    """Build matrix and solve eigenvalues at a single (k, theta) point.
    Returns complex eigenvalues normalized by wn.
    """
    if wn is None:
        wn = compute_normalization(species_data, "default")["wn"]
    theta_rad = theta_deg * np.pi / 180.0
    kz = np.cos(theta_rad) * k_norm * kn
    kx = np.sin(theta_rad) * k_norm * kn
    if kx < 1e-30:
        kx = 1e-30

    if sim.iem in (1, 2):
        M, MB = build_em3d_matrix(kx, kz, species_data, lc, J=sim.J,
                                  N_default=sim.N, iem=sim.iem,
                                  imethod=sim.imethod)
    elif sim.iem == 0:
        M, _ = build_es3d_matrix(kx, kz, species_data, lc, J=sim.J,
                                 N_default=sim.N)
        MB = None
    elif sim.iem == 3:
        fluid_data = compute_fluid_params(species_data, sim.gamma0_para,
                                          sim.gamma0_perp)
        M, _ = build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)
        MB = None
    else:
        raise ValueError(f"Unknown iem={sim.iem}")

    NN = M.shape[0]
    omega = _solve_eigenvalues(M, MB, sim.sp, nw=min(NN, 100),
                               wg=0.0, iem=sim.iem, NN=NN)
    return omega / wn


def find_best_match(omega_norm, target_wr, target_wi=0.0, use_imag=False):
    """Find eigenvalue closest to target."""
    best, best_diff = None, float("inf")
    for w in omega_norm:
        diff = abs(w.real - target_wr)
        if use_imag and abs(target_wi) > 1e-8:
            diff += abs(w.imag - target_wi)
        if diff < best_diff:
            best_diff, best = diff, w
    return best, best_diff


def build_species_lc(config_path, norm_mode="default", ion_indices=None,
                     iem_override=None):
    """Load config, compute species, loss cone. Returns (sim, sd, lc, wn, kn)."""
    sim = load_config(config_path)
    if iem_override is not None:
        sim.iem = iem_override
    sd = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(sd, norm_mode, ion_species_indices=ion_indices)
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

    return sim, sd, lc, wn, kn
