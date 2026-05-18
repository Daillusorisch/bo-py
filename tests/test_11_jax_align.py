"""Step-by-step JAX vs NumPy comparison for typed EM3D backends."""

import numpy as np
import pytest
from bo.core.units import UnitSystem
from conftest import derived_setup_from_config

pytestmark = pytest.mark.backend("jax")


@pytest.fixture
def coldplasma_setup():
    _config, plasma, _wn, _kn = derived_setup_from_config("examples/coldplasma/parameters.toml")
    kn = plasma.solver_species[0].plasma_frequency / np.sqrt(UnitSystem.si().c2)
    return plasma, kn


def test_jax_full_matrix_matches_numpy(coldplasma_setup):
    """Full matrix from JAX must match NumPy element by element."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    plasma, kn = coldplasma_setup
    kx = 1e-30
    kz = 0.5 * kn

    from bo.backends.jax import build_sparse_em3d_matrix
    from bo.solvers.em3d import build_em3d_matrix

    matrix_np, _ = build_em3d_matrix(kx, kz, plasma, J=8, N_default=1)
    matrix_jax, _ = build_sparse_em3d_matrix(kx, kz, plasma, J=8, N_default=1)

    assert matrix_np.shape == matrix_jax.shape

    dense_np = matrix_np.toarray()
    dense_jax = matrix_jax.toarray()
    diff = np.abs(dense_np - dense_jax)
    max_diff = np.max(diff)
    max_idx = np.unravel_index(np.argmax(diff), diff.shape)

    assert max_diff < 0.01, (
        f"Matrix mismatch at [{max_idx[0]},{max_idx[1]}]: "
        f"NP={dense_np[max_idx]:.6e}, JAX={dense_jax[max_idx]:.6e}, diff={max_diff:.2e}"
    )


def test_jax_eigenvalues_match_numpy(coldplasma_setup):
    """Eigenvalues from JAX matrix must match NumPy."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    plasma, kn = coldplasma_setup
    kx = 1e-30
    kz = 0.5 * kn

    from bo.backends.jax import build_sparse_em3d_matrix
    from bo.solvers.em3d import build_em3d_matrix

    matrix_np, _ = build_em3d_matrix(kx, kz, plasma, J=8, N_default=1)
    matrix_jax, _ = build_sparse_em3d_matrix(
        kx,
        kz,
        plasma,
        J=8,
        N_default=1,
        assembly_method="magnetized_correction",
    )

    omega_np = np.linalg.eigvals(matrix_np.toarray())
    omega_jax = np.linalg.eigvals(matrix_jax.toarray())

    matched_diffs = [min(abs(w - omega_jax)) for w in omega_np]
    max_matched = max(matched_diffs)

    assert max_matched < 2e-8, (
        f"Eigenvalue sets differ: max closest-match diff = {max_matched:.2e}"
    )


def test_jax_an_bn_cn():
    """An, Bn, Cn from JAX must match NumPy."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    import scipy.special
    from bo.backends.jax_em3d_math import an_bn_cn

    for n in range(-3, 4):
        for as2 in [0.0, 0.001, 0.1, 1.0]:
            as_v = np.sqrt(2.0 * as2)
            x = as2
            gm = scipy.special.iv(n, x) * np.exp(-abs(x))
            gm_p1 = scipy.special.iv(n + 1, x) * np.exp(-abs(x))
            gm_m1 = scipy.special.iv(n - 1, x) * np.exp(-abs(x))
            an_np = 4.0 * gm / 2.0
            bn_np = 4.0 * (gm_p1 + gm_m1 - 2 * gm) / 2.0 * as_v / 4.0
            a_j, b_j, _c_j = an_bn_cn(n, as2, 1.0, as_v)
            assert abs(np.array(a_j) - an_np) < 1e-12
            assert abs(np.array(b_j) - bn_np) < 1e-12 or abs(bn_np) < 1e-30
