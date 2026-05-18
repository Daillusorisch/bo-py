"""Jin 2024 MATLAB/Python backend alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from bo.solvers.base import _solve_eigenvalues
from bo.solvers.em3d import build_em3d_matrix
from conftest import FIXTURES_DIR

JIN2024_MATLAB_FIXTURE = Path(FIXTURES_DIR) / "jin2024_matlab_results.mat"


@pytest.mark.backend("numpy")
def test_jin2024_numpy_backend_matches_matlab_export():
    import importlib.util
    from pathlib import Path

    import scipy.io

    path = Path("examples/reproduce_jin2024.py").resolve()
    spec = importlib.util.spec_from_file_location("reproduce_jin2024", path)
    jin = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(jin)

    matlab = scipy.io.loadmat(JIN2024_MATLAB_FIXTURE)
    ml_k = np.ravel(matlab["k_norm"])
    idx = int(np.argmin(np.abs(ml_k - 0.19)))

    plasma, wn, kn = jin.build_table1_plasma(6.5e-9)
    theta = np.radians(30.0)
    k = float(ml_k[idx] * kn)
    matrix, mass_matrix = build_em3d_matrix(
        k * np.sin(theta),
        k * np.cos(theta),
        plasma,
        J=8,
        N_default=3,
        formulation="full_em",
        assembly_method="magnetized_correction",
    )
    omega = _solve_eigenvalues(
        matrix,
        mass_matrix,
        0,
        nw=min(matrix.shape[0], 100),
        wg=0.0,
        model="em3d",
        NN=matrix.shape[0],
    )
    mask = (np.abs(omega.real) < 3.0) & (omega.imag > 1e-10)
    mode = omega[mask][np.argmax(omega[mask].imag)] / wn

    assert abs(mode.real - float(np.ravel(matlab["wr_n"])[idx])) < 5e-5
    assert abs(mode.imag - float(np.ravel(matlab["wi_n"])[idx])) < 5e-5


@pytest.mark.backend("jax")
def test_jin2024_jax_backend_matches_matlab_export():
    import importlib.util
    from pathlib import Path

    import scipy.io
    from bo.backends.jax import build_sparse_em3d_matrix

    path = Path("examples/reproduce_jin2024.py").resolve()
    spec = importlib.util.spec_from_file_location("reproduce_jin2024", path)
    jin = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(jin)

    matlab = scipy.io.loadmat(JIN2024_MATLAB_FIXTURE)
    ml_k = np.ravel(matlab["k_norm"])
    idx = int(np.argmin(np.abs(ml_k - 0.19)))

    plasma, wn, kn = jin.build_table1_plasma(6.5e-9)
    theta = np.radians(30.0)
    k = float(ml_k[idx] * kn)
    matrix, mass_matrix = build_sparse_em3d_matrix(
        k * np.sin(theta),
        k * np.cos(theta),
        plasma,
        J=8,
        N_default=3,
        formulation="full_em",
        assembly_method="magnetized_correction",
    )
    omega = _solve_eigenvalues(
        matrix,
        mass_matrix,
        0,
        nw=min(matrix.shape[0], 100),
        wg=0.0,
        model="em3d",
        NN=matrix.shape[0],
    )
    mask = (np.abs(omega.real) < 3.0) & (omega.imag > 1e-10)
    mode = omega[mask][np.argmax(omega[mask].imag)] / wn

    assert abs(mode.real - float(np.ravel(matlab["wr_n"])[idx])) < 5e-5
    assert abs(mode.imag - float(np.ravel(matlab["wi_n"])[idx])) < 5e-5
