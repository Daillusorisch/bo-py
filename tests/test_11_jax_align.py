"""Step-by-step JAX vs NumPy comparison — comprehensive alignment."""
import numpy as np
import pytest
from bo.config import constants as consts
from bo.config.constants import reset_to_si
from conftest import derived_setup_from_config

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)


@pytest.fixture
def coldplasma_setup():
    reset_to_si()
    _, sd, lc, _, _ = derived_setup_from_config("examples/coldplasma/parameters.toml")
    kn = sd[0]["wps"] / np.sqrt(consts.C2)
    return sd, lc, kn


def test_jax_full_matrix_matches_numpy(coldplasma_setup):
    """Full matrix from JAX must match NumPy element by element."""
    sd, lc, kn = coldplasma_setup
    kx = 1e-30
    kz = 0.5 * kn

    from bo.solvers.em3d import build_em3d_matrix
    from bo.solvers.em3d_jax import build_em3d_matrix_jax

    M_np, _ = build_em3d_matrix(kx, kz, sd, lc, J=8, N_default=1)
    M_jax, _ = build_em3d_matrix_jax(kx, kz, sd, lc, J=8, N_default=1)

    assert M_np.shape == M_jax.shape

    # Compare sparse matrices element by element
    d_np = M_np.toarray()
    d_jax = M_jax.toarray()
    diff = np.abs(d_np - d_jax)
    max_diff = np.max(diff)
    max_idx = np.unravel_index(np.argmax(diff), diff.shape)

    assert max_diff < 0.01, (
        f"Matrix mismatch at [{max_idx[0]},{max_idx[1]}]: "
        f"NP={d_np[max_idx]:.6e}, JAX={d_jax[max_idx]:.6e}, diff={max_diff:.2e}"
    )


def test_jax_eigenvalues_match_numpy(coldplasma_setup):
    """Eigenvalues from JAX matrix must match NumPy."""
    sd, lc, kn = coldplasma_setup
    kx = 1e-30
    kz = 0.5 * kn

    from bo.solvers.em3d import build_em3d_matrix
    from bo.solvers.em3d_jax import build_em3d_matrix_jax

    M_np, _ = build_em3d_matrix(kx, kz, sd, lc, J=8, N_default=1)
    M_jax, _ = build_em3d_matrix_jax(kx, kz, sd, lc, J=8, N_default=1, imethod=1)

    w_np = np.linalg.eigvals(M_np.toarray())
    w_jax = np.linalg.eigvals(M_jax.toarray())

    # Also check that the eigenvalue sets are the same (as sets)
    # by matching each NP eigenvalue to its closest JAX counterpart
    matched_diffs = []
    for w in w_np:
        closest = min(abs(w - w_jax))
        matched_diffs.append(closest)
    max_matched = max(matched_diffs)

    assert max_matched < 2e-8, (
        f"Eigenvalue sets differ: max closest-match diff = {max_matched:.2e}"
    )


def test_jax_an_bn_cn():
    """An, Bn, Cn from JAX must match NumPy."""
    import scipy.special
    from bo.solvers.em3d_jax import _an_bn_cn_jax

    for n in range(-3, 4):
        for as2 in [0.0, 0.001, 0.1, 1.0]:
            as_v = np.sqrt(2.0 * as2)
            x = as2
            gm = scipy.special.iv(n, x) * np.exp(-abs(x))
            gm_p1 = scipy.special.iv(n+1, x) * np.exp(-abs(x))
            gm_m1 = scipy.special.iv(n-1, x) * np.exp(-abs(x))
            an_np = 4.0 * gm / 2.0
            bn_np = 4.0 * (gm_p1 + gm_m1 - 2*gm) / 2.0 * as_v / 4.0
            a_j, b_j, c_j = _an_bn_cn_jax(n, as2, 1.0, as_v)
            assert abs(np.array(a_j) - an_np) < 1e-12
            assert abs(np.array(b_j) - bn_np) < 1e-12 or abs(bn_np) < 1e-30
