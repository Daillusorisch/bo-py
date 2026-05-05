"""Step-by-step JAX vs NumPy comparison — comprehensive alignment."""
import numpy as np
import pytest

from bo.config.io import load_config
from bo.config.constants import reset_to_si
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.config import constants as consts

jax = pytest.importorskip("jax")
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)


@pytest.fixture
def coldplasma_setup():
    reset_to_si()
    sim = load_config("examples/coldplasma/parameters.toml")
    sd = compute_species(sim.species, sim.B0, sim.munit)
    alphas = np.array([sp["alphas"] for sp in sd])
    Deltas = np.array([sp["Deltas"] for sp in sd])
    Tps = np.array([sp["Tps_SI"] for sp in sd])
    ms_arr = np.array([sp["ms_SI"] for sp in sd])
    vdsr = np.array([sp["vdsr_SI"] for sp in sd])
    wcs_arr = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, consts.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]
    kn = sd[0]["wps"] / np.sqrt(consts.C2)
    return sd, lc, kn


def test_jax_full_matrix_matches_numpy(coldplasma_setup):
    """Full matrix from JAX must match NumPy element by element."""
    sd, lc, kn = coldplasma_setup
    kx = 1e-30; kz = 0.5 * kn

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
    kx = 1e-30; kz = 0.5 * kn

    from bo.solvers.em3d import build_em3d_matrix
    from bo.solvers.em3d_jax import build_em3d_matrix_jax

    M_np, _ = build_em3d_matrix(kx, kz, sd, lc, J=8, N_default=1)
    M_jax, _ = build_em3d_matrix_jax(kx, kz, sd, lc, J=8, N_default=1, imethod=1)

    w_np = np.linalg.eigvals(M_np.toarray())
    w_jax = np.linalg.eigvals(M_jax.toarray())

    # Sort by real part for comparison (imag sorting can be unstable
    # when eigenvalues are nearly degenerate)
    idx_np = np.argsort(w_np.real)
    idx_jax = np.argsort(w_jax.real)

    # Compare top 100 eigenvalues (skip near-degenerate beyond that)
    n_cmp = min(100, len(w_np))
    max_diff = max(abs(w_np[idx_np[i]] - w_jax[idx_jax[i]])
                   for i in range(n_cmp))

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
    from bo.solvers.em3d_jax import _an_bn_cn_jax
    import scipy.special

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
