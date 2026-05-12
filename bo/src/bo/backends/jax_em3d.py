"""Dense differentiable EM3D matrix using JAX backend arithmetic.

This module owns the WaveK-facing differentiable path: dense JAX matrix
assembly, custom-JVP eigenvalues, and mode/eigenvalue selection.
"""
import jax
import jax.numpy as jnp
import numpy as onp

from bo.backends.jax_em3d_math import (
    an_bn_cn,
    integral_harmonic_coefficients_as_jax,
)
from bo.solvers.em3d import (
    MagnetizedPoleInputs,
    UnmagnetizedPoleInputs,
    magnetized_pole_tensor,
    unmagnetized_pole_tensor,
)
from bo.utils.jpole import get_jpole_coeffs

jax.config.update("jax_enable_x64", True)


# ============================================================
# Differentiable eigenvalue solver via implicit function theorem
# ============================================================

@jax.custom_jvp
def diffable_eigvals_dense(M_dense):
    """Compute eigenvalues of dense matrix M, sorted by imag descending.

    Forward pass uses scipy.linalg.eig (on numpy-converted M).
    Backward pass uses implicit function theorem for gradients.
    """
    from scipy.linalg import eig as scipy_eig
    M_np = onp.array(M_dense)
    w, VL, VR = scipy_eig(M_np, left=True, right=True)
    # Sort by imaginary part (descending) for consistent ordering
    idx = onp.argsort(-w.imag)
    w = w[idx]
    return jnp.array(w)


@diffable_eigvals_dense.defjvp
def _diffable_eigvals_jvp(primals, tangents):
    """Custom JVP: domega = (y^H @ dM @ x) / (y^H @ x)."""
    M, = primals
    dM, = tangents

    from scipy.linalg import eig as scipy_eig
    M_np = onp.array(M)
    w, VL, VR = scipy_eig(M_np, left=True, right=True)

    # Compute JVP for each eigenvalue
    dw_list = []
    for i in range(len(w)):
        y = jnp.array(VL[:, i].conj())  # concrete numpy to JAX constant
        x = jnp.array(VR[:, i])         # concrete numpy to JAX constant
        denom = jnp.dot(y, x)
        num = jnp.dot(y, jnp.dot(dM, x))
        dw_i = jnp.where(jnp.abs(denom) > 1e-30, num / denom, 0.0)
        dw_list.append(dw_i)

    dw = jnp.array(dw_list)
    return jnp.array(w), dw


def make_dense_em3d_matrix(kx, kz, plasma, J=8, N_default=3, iem=1, imethod=1):
    """Build dense M matrix entirely in JAX (differentiable).

    Mirrors the NumPy assembly but builds a dense NN-by-NN JAX array
    instead of a scipy sparse matrix.
    """
    solver_species = plasma.solver_species
    distribution = plasma.distribution_state
    S = len(solver_species)
    c2 = plasma.units.c2
    bj_np, cj_np = get_jpole_coeffs(J)
    bj_j = jnp.array(bj_np)
    cj_j = jnp.array(cj_np)

    if kx == 0.0:
        kx = 1e-30
    k = jnp.sqrt(kx**2 + kz**2)

    jds_list = [s for s in range(S) if not solver_species[s].magnetized]
    jds_set = set(jds_list)

    Ns_arr = onp.zeros(S, dtype=int)
    Nss_arr = onp.zeros(S, dtype=int)
    for s in range(S):
        if s in jds_set:
            Ns_arr[s] = distribution.nrsab[s]
        else:
            Ns_arr[s] = 2 * N_default + 1
            Nss_arr[s] = N_default

    SNJ = int(onp.sum(Ns_arr)) * J
    SNJ1 = SNJ + S
    SNJ3 = 3 * SNJ1
    NN = SNJ3 + 6

    if kz < 0:
        czjj = -cj_j
    else:
        czjj = cj_j

    vtpsab = distribution.vtpsab
    rhocsab = distribution.rhocsab
    rsab = distribution.rsab
    Asab = distribution.Asab
    bsab = distribution.bsab
    nrsab_arr = distribution.nrsab

    # Pre-allocate JAX arrays for matrix elements (use list for in-place updates)
    csnj_j = jnp.zeros(SNJ, dtype=jnp.complex128)
    b_j = [jnp.zeros(SNJ, dtype=jnp.complex128) for _ in range(9)]
    b_s_j = [jnp.zeros(S, dtype=jnp.complex128) for _ in range(9)]

    # Compute kvtsab for unmagnetized species only
    kvtsab_arr = onp.zeros((2, S))
    for s in jds_list:
        vt = solver_species[s].thermal_parallel
        kvtsab_arr[0, s] = onp.sqrt((float(kx) * vtpsab[0, s])**2 + (kz * vt)**2)
        kvtsab_arr[1, s] = onp.sqrt((float(kx) * vtpsab[1, s])**2 + (kz * vt)**2)

    snj = 0
    for s in range(S):
        sp = solver_species[s]
        wps2 = sp.plasma_frequency**2
        vtz = sp.thermal_parallel
        wcs_s = sp.gyrofrequency
        vdx = sp.drift_x * jnp.sqrt(sp.units_c2)
        vdy = sp.drift_y * jnp.sqrt(sp.units_c2)
        vdz = sp.drift_parallel * jnp.sqrt(sp.units_c2)
        vdsr = sp.ring_drift * jnp.sqrt(sp.units_c2)
        nus_v = sp.collision_frequency

        if s in jds_set:
            n_iter = range(1, Ns_arr[s] + 1)
        else:
            n_iter = range(-int(Nss_arr[s]), int(Nss_arr[s]) + 1)

        # Pre-compute An/Bn/Cn for magnetized
        an_dict = {}
        if s not in jds_set:
            for n in n_iter:
                for iab in range(nrsab_arr[s]):
                    as_v = kx * rhocsab[iab, s] * jnp.sqrt(2.0)
                    if vdsr == 0.0:
                        as2_val = 0.5 * as_v**2
                        an, bn, cn = an_bn_cn(n, as2_val, Asab[iab, s], as_v)
                        an0, bn0, cn0 = an, bn, cn
                    else:
                        an, bn, cn, an0, bn0, cn0 = integral_harmonic_coefficients_as_jax(
                            n, as_v, bsab[iab, s], Asab[iab, s]
                        )
                    an_dict[(iab, n)] = (an, bn, cn, an0, bn0, cn0)
                    if imethod == 1:
                        nw = n * wcs_s
                        nk = nw / kx
                        p11b = (nk + vdx) * nk * an / vtpsab[iab, s]**2
                        p22b = cn + 1j * vdy * bn / vtpsab[iab, s]
                        p33b = an0 / 2.0
                        b_s_j[0] = b_s_j[0].at[s].add(-rsab[iab, s] * wps2 * p11b)
                        b_s_j[4] = b_s_j[4].at[s].add(-rsab[iab, s] * wps2 * p22b)
                        b_s_j[8] = b_s_j[8].at[s].add(-rsab[iab, s] * wps2 * p33b)

        for n in n_iter:
            for j in range(J):
                if s in jds_set:
                    iab = n - 1
                    kv = kvtsab_arr[iab, s]
                    cn_val = cj_j[j] * kv + kz * vdz + kx * vdx - 1j * nus_v
                    csnj_j = csnj_j.at[snj].set(cn_val)
                    tmp = rsab[iab, s] * wps2 * 2.0 * bj_j[j] / cn_val
                    p = unmagnetized_pole_tensor(
                        UnmagnetizedPoleInputs(
                            kx=kx,
                            kz=kz,
                            k=k,
                            kv2=(kx * vtpsab[iab, s])**2 + (kz * vtz)**2,
                            kv=kv,
                            vt_perp=vtpsab[iab, s],
                            vt_parallel=vtz,
                            drift_x=vdx,
                            drift_y=vdy,
                            drift_z=vdz,
                            collision_frequency=nus_v,
                            pole=cj_j[j],
                            temperature_ratio=jnp.array(distribution.lmdTab[iab, s]),
                        )
                    ).scaled(tmp).as_tuple()
                else:
                    cn_val = czjj[j] * kz * vtz + kz * vdz + kx * vdx - 1j * nus_v + n * wcs_s
                    csnj_j = csnj_j.at[snj].set(cn_val)
                    p = None
                    for iab in range(nrsab_arr[s]):
                        tmp = rsab[iab, s] * wps2 * bj_j[j] / cn_val
                        an, bn, cn, an0, bn0, cn0 = an_dict[(iab, n)]
                        pp = magnetized_pole_tensor(
                            MagnetizedPoleInputs(
                                n=n,
                                wcs=wcs_s,
                                kx=kx,
                                kz=kz,
                                vt_perp=vtpsab[iab, s],
                                vt_parallel=vtz,
                                drift_x=vdx,
                                drift_y=vdy,
                                drift_z=vdz,
                                collision_frequency=nus_v,
                                pole=czjj[j],
                                An=an,
                                Bn=bn,
                                Cn=cn,
                                An0=an0,
                                Bn0=bn0,
                                Cn0=cn0,
                            )
                        ).scaled(tmp).as_tuple()
                        if p is None:
                            p = pp
                        else:
                            p = tuple(a + b for a, b in zip(p, pp))

                for idx_p in range(9):
                    b_j[idx_p] = b_j[idx_p].at[snj].set(p[idx_p])
                for idx_s in range(9):
                    b_s_j[idx_s] = b_s_j[idx_s].at[s].add(-p[idx_s])

                snj += 1

    # wps2 diagonal
    if imethod == 0:
        for s in range(S):
            w2 = solver_species[s].plasma_frequency**2
            b_s_j[0] = b_s_j[0].at[s].add(-w2)
            b_s_j[4] = b_s_j[4].at[s].add(-w2)
            b_s_j[8] = b_s_j[8].at[s].add(-w2)
    else:
        for s in jds_list:
            w2 = solver_species[s].plasma_frequency**2
            b_s_j[0] = b_s_j[0].at[s].add(-w2)
            b_s_j[4] = b_s_j[4].at[s].add(-w2)
            b_s_j[8] = b_s_j[8].at[s].add(-w2)

    # Build dense matrix M
    M = jnp.zeros((NN, NN), dtype=jnp.complex128)

    # v_snj diagonal and v_snj-E coupling
    for idx in range(SNJ):
        jjx = idx
        jjy = idx + SNJ1
        jjz = idx + 2 * SNJ1
        velocity_rows = (jjx, jjy, jjz)
        Ex, Ey, Ez = SNJ3, SNJ3 + 1, SNJ3 + 2
        electric_field_cols = (Ex, Ey, Ez)

        M = M.at[velocity_rows, velocity_rows].set(csnj_j[idx])
        M = _set_response_block(
            M,
            velocity_rows,
            electric_field_cols,
            [component[idx] for component in b_j],
        )

    # E(J) coupling
    tp = -1.0
    for idx in range(SNJ1):
        M = M.at[Ex, idx].set(tp)
        M = M.at[Ey, SNJ1 + idx].set(tp)
        M = M.at[Ez, 2 * SNJ1 + idx].set(tp)

    # Per-species J
    for s in range(S):
        rx = SNJ + s
        ry = SNJ1 + SNJ + s
        rz = 2 * SNJ1 + SNJ + s
        current_rows = (rx, ry, rz)
        electric_field_cols = (Ex, Ey, Ez)
        M = _set_response_block(
            M,
            current_rows,
            electric_field_cols,
            [component[s] for component in b_s_j],
        )

    # E(B)/B(E) coupling
    Bx, By, Bz = SNJ3 + 3, SNJ3 + 4, SNJ3 + 5
    M = M.at[Ex, By].set(c2 * kz)
    M = M.at[Ey, Bx].set(-c2 * kz)
    M = M.at[Ey, Bz].set(c2 * kx)
    M = M.at[Ez, By].set(-c2 * kx)
    M = M.at[Bx, Ey].set(-kz)
    M = M.at[By, Ex].set(kz)
    M = M.at[By, Ez].set(-kx)
    M = M.at[Bz, Ey].set(kx)

    return M


def _set_response_block(M, rows, field_cols, values):
    """Insert one response tensor into a dense JAX EM3D matrix.

    Role:
        Keeps dense differentiable assembly consistent with the sparse NumPy
        path while using JAX indexed updates.

    Formula:
        ``values`` are in row-major p11,p12,...,p33 order and are reshaped into

            [[p11, p12, p13],
             [p21, p22, p23],
             [p31, p32, p33]]

        before writing M[rows, field_cols].

    Units:
        Values are already weighted by the pole/species prefactor before this
        helper is called.

    Branch assumptions:
        The response block is not symmetric; row-major order must be preserved.
    """
    block = jnp.asarray(values, dtype=jnp.complex128).reshape((3, 3))
    return M.at[jnp.ix_(jnp.asarray(rows), jnp.asarray(field_cols))].set(block)


def tracked_eigval(M_dense, mode="growing"):
    """Return a specific eigenvalue, differentiable via custom_jvp.

    Uses `jax.lax.stop_gradient` to freeze the selection index,
    so the gradient flows through the eigenvalue value at that index.

    Args:
        M_dense: Dense matrix (JAX array).
        mode: "growing" (largest Im), "damped" (smallest Im),
              "largest_real", or integer index.

    Returns:
        A single complex eigenvalue, differentiable w.r.t. M.
    """
    w = diffable_eigvals_dense(M_dense)
    if mode == "growing":
        idx = jnp.argmax(jax.lax.stop_gradient(w.imag))
    elif mode == "damped":
        idx = jnp.argmin(jax.lax.stop_gradient(w.imag))
    elif mode == "largest_real":
        idx = jnp.argmax(jax.lax.stop_gradient(w.real))
    elif isinstance(mode, int):
        idx = mode
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return w[idx]


def eigval_by_matching(M_dense, target_wr, target_wi=0.0):
    """Return the eigenvalue closest to (target_wr, target_wi), differentiable.

    The selection index is frozen via stop_gradient, so matching
    is done in the forward pass but does not affect gradients.
    """
    w = diffable_eigvals_dense(M_dense)
    dist = jnp.abs(w.real - target_wr) + jnp.abs(w.imag - target_wi)
    idx = jnp.argmin(jax.lax.stop_gradient(dist))
    return w[idx]
