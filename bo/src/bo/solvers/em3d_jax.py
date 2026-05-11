"""
JAX-powered EM3D matrix builder.

Computes matrix elements using JAX for arithmetic (enabling GPU acceleration
and automatic differentiation), then assembles the scipy sparse matrix.

Design:
  - Bessel functions use scipy.special.iv (wrapped as JAX constants)
  - All arithmetic (p11-p33, csnj, matrix assembly) uses JAX operations
  - Final sparse matrix uses scipy (JAX has no sparse eigensolver)

Usage:
    from bo.solvers.em3d_jax import build_em3d_matrix_jax
    M, MB = build_em3d_matrix_jax(kx, kz, sd, lc, J=8, N_default=3)
"""

import jax
import jax.numpy as jnp
import numpy as onp

from bo.config import constants
from bo.solvers.jax_bessel import bessel_i_jax
from bo.utils.integrals import funAn, funBn, funCn
from bo.utils.jpole import get_jpole_coeffs

jax.config.update("jax_enable_x64", True)


# ---- JAX arithmetic for Bessel-based coefficients ----

def _an_bn_cn_jax(n, as2, As_val, as_val):
    """Compute An, Bn, Cn for magnetized species using JAX-differentiable Bessel."""
    x = jnp.maximum(as2, 1e-300)  # avoid exact zero
    gm_n = bessel_i_jax(n, x) * jnp.exp(-jnp.abs(x))
    gm_p1 = bessel_i_jax(n + 1, x) * jnp.exp(-jnp.abs(x))
    gm_m1 = bessel_i_jax(n - 1, x) * jnp.exp(-jnp.abs(x))

    gamn = gm_n
    gamnp = (gm_p1 + gm_m1 - 2.0 * gm_n) / 2.0

    An = 4.0 / As_val * gamn / 2.0
    Bn = 4.0 / As_val * gamnp * as_val / 4.0
    Cn = 4.0 / As_val * (gamn * n**2 / x / 4.0 - gamnp * x / 2.0)
    return An, Bn, Cn


def _an_bn_cn_integral_constants(n, as_val, b_val, As_val):
    """Compute MATLAB ring-beam integral coefficients as JAX constants.

    The quadrature path matches the NumPy/MATLAB implementation for vdsr != 0.
    These coefficients are constants with respect to JAX autodiff.
    """
    as_np = onp.atleast_1d(float(as_val))
    b_float = float(b_val)
    scale = 4.0 / float(As_val)
    An = scale * funAn(n, as_np, b_float, b_float)[0]
    Bn = scale * funBn(n, as_np, b_float, b_float)[0]
    Cn = scale * funCn(n, as_np, b_float, b_float)[0]
    An0 = scale * funAn(n, as_np, b_float, 0.0)[0]
    Bn0 = scale * funBn(n, as_np, b_float, 0.0)[0]
    Cn0 = scale * funCn(n, as_np, b_float, 0.0)[0]
    return tuple(jnp.asarray(v, dtype=jnp.float64) for v in (An, Bn, Cn, An0, Bn0, Cn0))


# ---- Unmagnetized pole terms (JAX) ----

def _unmag_poles_jax(tmp, kx, kz, k, kv2, kv, vtps_v, vtzs, vdsx, vdsy, vdsz,
                     nus, cj_v, lmdT):
    czj2 = cj_v**2; czj3 = cj_v**3
    k2 = k**2; kx2 = kx**2; kz2 = kz**2

    p11 = (-1j*nus*((kx*vtps_v)**2*czj2 + kx*vdsx*kv*cj_v + 0.5*(kz*vtzs)**2)/kv2
           + (k*kx*vtps_v**2)**2/kv**3*czj3
           + 2*k2*kx*vtps_v**2/kv2*vdsx*czj2
           + (0.5*vtps_v**2*k2*kz2*vtzs**2/kv**3 + k2*vdsx**2/kv
              + (lmdT-1)*kx2*kz2*vtps_v**4/kv**3)*cj_v
           + (lmdT-1)*kx*kz2/kv2*vtps_v**2*vdsx)

    p12 = vdsy*(k2*kx*vtps_v**2*czj2 + k2*vdsx*kv*cj_v + 0.5*(lmdT-1)*kx*kz2*vtps_v**2)/kv2
    p21 = vdsy*(-1j*nus*kx*kv*cj_v + k2*kx*vtps_v**2*czj2 + k2*vdsx*kv*cj_v
                + 0.5*(lmdT-1)*kx*kz2*vtps_v**2)/kv2
    p22 = -0.5*1j*nus + (0.5*vtps_v**2+vdsy**2)*k2/kv*cj_v

    p13 = (-1j*nus*kz*(kx*vtps_v**2*czj2+vdsx*kv*cj_v-0.5*kx*vtps_v**2)/kv2
           + k2*kx*kz*vtzs**2*vtps_v**2/kv**3*czj3
           + k2*(kx*vtps_v**2*vdsz+kz*vtzs**2*vdsx)/kv2*czj2
           + (k2*vdsx*vdsz*kv2-0.5*k2*kx*kz*vtzs**2*vtps_v**2
              -0.5*(lmdT-1)*(kx2*vtps_v**2-kz2*vtzs**2)*kx*kz*vtps_v**2)/kv**3*cj_v
           + 0.5*(lmdT-1)*kx*kz*vtps_v**2*(kz*vdsz-kx*vdsx)/kv2)

    p31 = (-1j*nus*kx*(kz*vtzs**2*czj2+vdsz*kv*cj_v-0.5*kz*vtzs**2)/kv2
           + k2*kx*kz*vtzs**2*vtps_v**2/kv**3*czj3
           + k2*(kx*vtps_v**2*vdsz+kz*vtzs**2*vdsx)/kv2*czj2
           + (k2*vdsx*vdsz*kv2-0.5*k2*kx*kz*vtzs**2*vtps_v**2
              -0.5*(lmdT-1)*(kx2*vtps_v**2-kz2*vtzs**2)*kx*kz*vtps_v**2)/kv**3*cj_v
           + 0.5*(lmdT-1)*kx*kz*vtps_v**2*(kz*vdsz-kx*vdsx)/kv2)

    p23 = vdsy*(-1j*nus*kz/kv*cj_v + k2*kz*vtzs**2*czj2 + k2*vdsz*kv*cj_v
                - 0.5*(lmdT-1)*kx2*kz*vtps_v**2)/kv2
    p32 = vdsy*(k2*kz*vtzs**2*czj2 + k2*vdsz*kv*cj_v - 0.5*(lmdT-1)*kx2*kz*vtps_v**2)/kv2

    p33 = (-1j*nus*(kz2*vtzs**2*czj2+kz*vdsz*kv*cj_v+0.5*kx2*vtps_v**2)/kv2
           + k2*kz2*vtzs**4/kv**3*czj3 + 2*k2*kz*vtzs**2*vdsz/kv2*czj2
           + (k2*vdsz**2*kv2+0.5*k2*kx2*vtzs**2*vtps_v**2
              -(lmdT-1)*kx2*kz2*vtzs**2*vtps_v**2)/kv**3*cj_v
           - (lmdT-1)*kx2*kz*vtps_v**2*vdsz/kv2)

    return (tmp*p11, tmp*p12, tmp*p13, tmp*p21, tmp*p22, tmp*p23,
            tmp*p31, tmp*p32, tmp*p33)


# ---- Magnetized pole terms (JAX) ----

def _mag_poles_jax(tmp, n, wcs, kx, kz, vtps_v, vtzs, vdsx, vdsy, vdsz,
                   nus, cz_val, An, Bn, Cn, An0, Bn0, Cn0, vtps_t):
    nwcs = n*wcs; nk = nwcs/kx

    p11 = (nk+vdsx)*(nk*(nwcs+kx*vdsx-1j*nus)*An/vtps_v**2
                     + An0*(nk+vdsx)*kz*cz_val/vtzs)
    p12 = (nk+vdsx)*(vdsy*(nwcs*An/vtps_v**2+An0*kz*cz_val/vtzs)
                     + 1j*((nwcs-1j*nus)*Bn/vtps_t+Bn0*vtps_t/vtzs*kz*cz_val))
    p21 = nk*(nwcs+kx*vdsx-1j*nus)*(-1j*vtps_t*Bn+vdsy*An)/vtps_v**2 \
          + (nk+vdsx)/vtzs*(-1j*vtps_t*Bn0+vdsy*An0)*kz*cz_val
    p22 = (vdsy*nwcs*(-1j*vtps_t*Bn+vdsy*An)/vtps_v**2
           + vdsy*(-1j*vtps_t*Bn0+vdsy*An0)/vtzs*kz*cz_val
           + (nwcs-1j*nus)*(Cn+1j*vdsy*Bn/vtps_t)
           + vtps_t/vtzs*(vtps_t*Cn0+1j*vdsy*Bn0)*kz*cz_val)
    p13 = (nk+vdsx)*(nwcs*(cz_val*vtzs+vdsz)*An/vtps_v**2
                     + An0*(kz*cz_val**2+(kz*vdsz-1j*nus)/vtzs*cz_val))
    p31 = nk*(nwcs+kx*vdsx-1j*nus)*(cz_val*vtzs+vdsz)*An/vtps_v**2 \
          + An0*(nk+vdsx)*(cz_val+vdsz/vtzs)*kz*cz_val
    p23 = ((vdsy*An-1j*vtps_t*Bn)*(cz_val*vtzs+vdsz)*nwcs/vtps_v**2
           + (vdsy*An0-1j*vtps_t*Bn0)*(kz*cz_val+(kz*vdsz-1j*nus)/vtzs)*cz_val)
    p32 = (vdsy*(nwcs*An*cz_val*vtzs/vtps_v**2+An0*kz*cz_val**2)
           + vdsy*vdsz*(nwcs*An/vtps_v**2+An0*kz*cz_val/vtzs)
           + 1j*((nwcs-1j*nus)*Bn*vtzs/vtps_t+Bn0*kz*vtps_t*cz_val)*(cz_val+vdsz/vtzs))
    p33 = ((nwcs*(vtzs**2*cz_val+vtzs*vdsz)*An/vtps_v**2
            + An0*cz_val*(cz_val*kz*vtzs+(kz*vdsz-1j*nus)))*(cz_val+vdsz/vtzs))

    return (tmp*p11, tmp*p12, tmp*p13, tmp*p21, tmp*p22, tmp*p23,
            tmp*p31, tmp*p32, tmp*p33)


# ---- Main builder ----

def build_em3d_matrix_jax(
    kx, kz, species_data, lcone_data, J=8, N_default=3, iem=1, imethod=1,
):
    """Build EM3D matrix with JAX arithmetic. Same API as NumPy version."""
    from scipy.sparse import csr_matrix, lil_matrix
    from scipy.sparse import eye as speye

    S = len(species_data)
    bj_np, cj_np = get_jpole_coeffs(J)
    bj = jnp.array(bj_np); cj = jnp.array(cj_np)

    if kx == 0.0:
        kx = 1e-30
    k = jnp.sqrt(kx**2 + kz**2)

    jds = [s for s in range(S) if species_data[s]["magnetized"] == 0]
    jds_set = set(jds)

    Ns_arr = onp.zeros(S, dtype=int); Nss_arr = onp.zeros(S, dtype=int)
    for s in range(S):
        if s in jds_set:
            Ns_arr[s] = lcone_data["nrsab"][s]
        else:
            Ns_arr[s] = 2 * N_default + 1; Nss_arr[s] = N_default

    SNJ = int(onp.sum(Ns_arr)) * J; SNJ1 = SNJ + S; SNJ3 = 3 * SNJ1; NN = SNJ3 + 6
    if kz < 0: czjj = -cj
    else: czjj = cj

    vtpsab = lcone_data["vtpsab"]; rhocsab = lcone_data["rhocsab"]
    rsab = lcone_data["rsab"]; Asab = lcone_data["Asab"]
    bsab = lcone_data["bsab"]
    nrsab_arr = lcone_data["nrsab"]

    kvtsab2 = onp.zeros((2, S)); kvtsab_a = onp.zeros((2, S))
    for s in range(S):
        vt = species_data[s]["vtzs"]
        kvtsab2[0,s] = (kx*vtpsab[0,s])**2 + (kz*vt)**2
        kvtsab2[1,s] = (kx*vtpsab[1,s])**2 + (kz*vt)**2
        kvtsab_a[0,s] = onp.sqrt(kvtsab2[0,s])
        kvtsab_a[1,s] = onp.sqrt(kvtsab2[1,s])

    # Pre-allocate numpy arrays (same structure as NumPy version)
    csnj_np = onp.zeros(SNJ, dtype=onp.complex128)
    b_ij_np = [onp.zeros(SNJ, dtype=onp.complex128) for _ in range(9)]
    (b11snj, b12snj, b13snj, b21snj, b22snj, b23snj,
     b31snj, b32snj, b33snj) = b_ij_np

    b_s_np = [onp.zeros(S, dtype=onp.complex128) for _ in range(9)]
    (b11s, b12s, b13s, b21s, b22s, b23s, b31s, b32s, b33s) = b_s_np

    snj = 0
    for s in range(S):
        sp = species_data[s]
        wps2 = sp["wps"]**2; vtz = sp["vtzs"]; wcs_s = sp["wcs"]
        vdx = sp["vdsx_SI"]; vdy = sp["vdsy_SI"]; vdz = sp["vdsz_SI"]
        vdsr = sp["vdsr_SI"]
        nus_v = sp["nus"]

        if s in jds_set: n_iter = range(1, Ns_arr[s]+1)
        else: n_iter = range(-int(Nss_arr[s]), int(Nss_arr[s])+1)

        # Pre-compute An/Bn/Cn for magnetized
        an_dict = {}
        if s not in jds_set:
            for n in n_iter:
                for iab in range(nrsab_arr[s]):
                    as_v = kx * rhocsab[iab,s] * onp.sqrt(2.0)
                    if vdsr == 0.0:
                        as2 = 0.5 * as_v**2
                        an, bn, cn = _an_bn_cn_jax(n, as2, Asab[iab,s], as_v)
                        an0, bn0, cn0 = an, bn, cn
                    else:
                        an, bn, cn, an0, bn0, cn0 = _an_bn_cn_integral_constants(
                            n, as_v, bsab[iab, s], Asab[iab, s]
                        )
                    an_dict[(iab,n)] = (an, bn, cn, an0, bn0, cn0)
                    if imethod == 1:
                        nw = n * wcs_s; nk = nw / kx
                        p11b = (nk+vdx) * nk * an / vtpsab[iab,s]**2
                        p22b = cn + 1j * vdy * bn / vtpsab[iab,s]
                        p33b = an0 / 2.0
                        b11s[s] -= rsab[iab,s] * wps2 * onp.array(p11b)
                        b22s[s] -= rsab[iab,s] * wps2 * onp.array(p22b)
                        b33s[s] -= rsab[iab,s] * wps2 * onp.array(p33b)

        for n in n_iter:
            for j in range(J):
                if s in jds_set:
                    iab = n-1; kv_v = kvtsab_a[iab,s]
                    cn_val = cj[j]*kv_v + kz*vdz + kx*vdx - 1j*nus_v
                    csnj_np[snj] = onp.array(cn_val)
                    tmp = rsab[iab,s]*wps2*2*bj[j]/cn_val
                    p = _unmag_poles_jax(tmp, kx, kz, k, kvtsab2[iab,s], kv_v,
                                         vtpsab[iab,s], vtz, vdx, vdy, vdz,
                                         nus_v, cj[j],
                                         jnp.array(lcone_data["lmdTab"][iab,s]))
                else:
                    cn_val = czjj[j]*kz*vtz + kz*vdz + kx*vdx - 1j*nus_v + n*wcs_s
                    csnj_np[snj] = onp.array(cn_val)
                    p = None
                    for iab in range(nrsab_arr[s]):
                        tmp = rsab[iab,s]*wps2*bj[j]/cn_val
                        an, bn, cn, an0, bn0, cn0 = an_dict[(iab,n)]
                        pp = _mag_poles_jax(tmp, n, wcs_s, kx, kz,
                                            vtpsab[iab,s], vtz, vdx, vdy, vdz,
                                            nus_v, czjj[j],
                                            an, bn, cn, an0, bn0, cn0, vtpsab[iab,s])
                        if p is None:
                            p = pp
                        else:
                            p = tuple(a+b for a, b in zip(p, pp))

                # Convert JAX arrays to numpy floats and store
                b11snj[snj] = onp.array(p[0]); b12snj[snj] = onp.array(p[1])
                b13snj[snj] = onp.array(p[2]); b21snj[snj] = onp.array(p[3])
                b22snj[snj] = onp.array(p[4]); b23snj[snj] = onp.array(p[5])
                b31snj[snj] = onp.array(p[6]); b32snj[snj] = onp.array(p[7])
                b33snj[snj] = onp.array(p[8])

                for idx, arr in enumerate(b_s_np):
                    arr[s] -= onp.array(p[idx])

                snj += 1

    # wps2 diagonal
    if imethod == 0:
        for s in range(S):
            w2 = species_data[s]["wps"]**2
            b11s[s] -= w2; b22s[s] -= w2; b33s[s] -= w2
    else:
        for s in jds:
            w2 = species_data[s]["wps"]**2
            b11s[s] -= w2; b22s[s] -= w2; b33s[s] -= w2

    # Assemble scipy sparse matrix
    M = lil_matrix((NN, NN), dtype=onp.complex128)
    for idx in range(SNJ):
        jjx = idx; jjy = idx+SNJ1; jjz = idx+2*SNJ1
        Ex, Ey, Ez = SNJ3, SNJ3+1, SNJ3+2
        M[jjx,jjx] = csnj_np[idx]
        M[jjx,Ex]=b11snj[idx]; M[jjx,Ey]=b12snj[idx]; M[jjx,Ez]=b13snj[idx]
        M[jjy,jjy] = csnj_np[idx]
        M[jjy,Ex]=b21snj[idx]; M[jjy,Ey]=b22snj[idx]; M[jjy,Ez]=b23snj[idx]
        M[jjz,jjz] = csnj_np[idx]
        M[jjz,Ex]=b31snj[idx]; M[jjz,Ey]=b32snj[idx]; M[jjz,Ez]=b33snj[idx]

    tp = -1.0
    for idx in range(SNJ1):
        M[SNJ3, idx] = tp; M[SNJ3+1, SNJ1+idx] = tp; M[SNJ3+2, 2*SNJ1+idx] = tp

    for s in range(S):
        rx, ry, rz = SNJ+s, SNJ1+SNJ+s, 2*SNJ1+SNJ+s
        M[rx,Ex]=b11s[s]; M[rx,Ey]=b12s[s]; M[rx,Ez]=b13s[s]
        M[ry,Ex]=b21s[s]; M[ry,Ey]=b22s[s]; M[ry,Ez]=b23s[s]
        M[rz,Ex]=b31s[s]; M[rz,Ey]=b32s[s]; M[rz,Ez]=b33s[s]

    Bx, By, Bz = SNJ3+3, SNJ3+4, SNJ3+5
    M[Ex,By]=constants.C2*kz; M[Ey,Bx]=-constants.C2*kz; M[Ey,Bz]=constants.C2*kx; M[Ez,By]=-constants.C2*kx
    M[Bx,Ey]=-kz; M[By,Ex]=kz; M[By,Ez]=-kx; M[Bz,Ey]=kx

    MB = None
    if iem == 2:
        MB = speye(NN, format="lil")
        MB[Ex,Ex] += kx**2/k**2 - 1; MB[Ez,Ex] += kx*kz/k**2
        MB[Ex,Ez] += kx*kz/k**2; MB[Ez,Ez] += kz**2/k**2 - 1
        MB[Ey,Ey] -= 1.0
        MB = csr_matrix(MB)

    return csr_matrix(M), MB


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
    """Custom JVP: dω = (y^H · dM · x) / (y^H · x)."""
    M, = primals
    dM, = tangents

    from scipy.linalg import eig as scipy_eig
    M_np = onp.array(M)
    w, VL, VR = scipy_eig(M_np, left=True, right=True)

    # Compute JVP for each eigenvalue
    dw_list = []
    for i in range(len(w)):
        y = jnp.array(VL[:, i].conj())  # concrete numpy → JAX constant
        x = jnp.array(VR[:, i])         # concrete numpy → JAX constant
        denom = jnp.dot(y, x)
        num = jnp.dot(y, jnp.dot(dM, x))
        dw_i = jnp.where(jnp.abs(denom) > 1e-30, num / denom, 0.0)
        dw_list.append(dw_i)

    dw = jnp.array(dw_list)
    return jnp.array(w), dw


def make_dense_M_jax(kx, kz, species_data, lcone_data, J=8, N_default=3, iem=1, imethod=1):
    """Build dense M matrix entirely in JAX (differentiable).

    Mirrors the NumPy assembly but builds a dense NN×NN JAX array
    instead of a scipy sparse matrix.
    """
    S = len(species_data)
    bj_np, cj_np = get_jpole_coeffs(J)
    bj_j = jnp.array(bj_np)
    cj_j = jnp.array(cj_np)

    if kx == 0.0:
        kx = 1e-30
    k = jnp.sqrt(kx**2 + kz**2)

    jds_list = [s for s in range(S) if species_data[s]["magnetized"] == 0]
    jds_set = set(jds_list)

    Ns_arr = onp.zeros(S, dtype=int)
    Nss_arr = onp.zeros(S, dtype=int)
    for s in range(S):
        if s in jds_set:
            Ns_arr[s] = lcone_data["nrsab"][s]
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

    vtpsab = lcone_data["vtpsab"]
    rhocsab = lcone_data["rhocsab"]
    rsab = lcone_data["rsab"]
    Asab = lcone_data["Asab"]
    bsab = lcone_data["bsab"]
    nrsab_arr = lcone_data["nrsab"]

    # Pre-allocate JAX arrays for matrix elements (use list for in-place updates)
    csnj_j = jnp.zeros(SNJ, dtype=jnp.complex128)
    b_j = [jnp.zeros(SNJ, dtype=jnp.complex128) for _ in range(9)]
    b_s_j = [jnp.zeros(S, dtype=jnp.complex128) for _ in range(9)]

    # Compute kvtsab for unmagnetized species only
    kvtsab_arr = onp.zeros((2, S))
    for s in jds_list:
        vt = species_data[s]["vtzs"]
        kvtsab_arr[0, s] = onp.sqrt((float(kx) * vtpsab[0, s])**2 + (kz * vt)**2)
        kvtsab_arr[1, s] = onp.sqrt((float(kx) * vtpsab[1, s])**2 + (kz * vt)**2)

    snj = 0
    for s in range(S):
        sp = species_data[s]
        wps2 = sp["wps"]**2
        vtz = sp["vtzs"]
        wcs_s = sp["wcs"]
        vdx = sp["vdsx_SI"]
        vdy = sp["vdsy_SI"]
        vdz = sp["vdsz_SI"]
        vdsr = sp["vdsr_SI"]
        nus_v = sp["nus"]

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
                        an, bn, cn = _an_bn_cn_jax(n, as2_val, Asab[iab, s], as_v)
                        an0, bn0, cn0 = an, bn, cn
                    else:
                        an, bn, cn, an0, bn0, cn0 = _an_bn_cn_integral_constants(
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
                    p = _unmag_poles_jax(tmp, kx, kz, k,
                                         (kx * vtpsab[iab, s])**2 + (kz * vtz)**2,
                                         kv, vtpsab[iab, s], vtz,
                                         vdx, vdy, vdz, nus_v, cj_j[j],
                                         jnp.array(lcone_data["lmdTab"][iab, s]))
                else:
                    cn_val = czjj[j] * kz * vtz + kz * vdz + kx * vdx - 1j * nus_v + n * wcs_s
                    csnj_j = csnj_j.at[snj].set(cn_val)
                    p = None
                    for iab in range(nrsab_arr[s]):
                        tmp = rsab[iab, s] * wps2 * bj_j[j] / cn_val
                        an, bn, cn, an0, bn0, cn0 = an_dict[(iab, n)]
                        pp = _mag_poles_jax(tmp, n, wcs_s, kx, kz,
                                            vtpsab[iab, s], vtz, vdx, vdy, vdz,
                                            nus_v, czjj[j],
                                            an, bn, cn, an0, bn0, cn0, vtpsab[iab, s])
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
            w2 = species_data[s]["wps"] ** 2
            b_s_j[0] = b_s_j[0].at[s].add(-w2)
            b_s_j[4] = b_s_j[4].at[s].add(-w2)
            b_s_j[8] = b_s_j[8].at[s].add(-w2)
    else:
        for s in jds_list:
            w2 = species_data[s]["wps"] ** 2
            b_s_j[0] = b_s_j[0].at[s].add(-w2)
            b_s_j[4] = b_s_j[4].at[s].add(-w2)
            b_s_j[8] = b_s_j[8].at[s].add(-w2)

    # Build dense matrix M
    M = jnp.zeros((NN, NN), dtype=jnp.complex128)

    # v_snj diagonal and v_snj-E coupling
    for idx in range(SNJ):
        jjx = idx; jjy = idx + SNJ1; jjz = idx + 2 * SNJ1
        Ex, Ey, Ez = SNJ3, SNJ3 + 1, SNJ3 + 2

        M = M.at[jjx, jjx].set(csnj_j[idx])
        M = M.at[jjx, Ex].set(b_j[0][idx]); M = M.at[jjx, Ey].set(b_j[1][idx]); M = M.at[jjx, Ez].set(b_j[2][idx])
        M = M.at[jjy, jjy].set(csnj_j[idx])
        M = M.at[jjy, Ex].set(b_j[3][idx]); M = M.at[jjy, Ey].set(b_j[4][idx]); M = M.at[jjy, Ez].set(b_j[5][idx])
        M = M.at[jjz, jjz].set(csnj_j[idx])
        M = M.at[jjz, Ex].set(b_j[6][idx]); M = M.at[jjz, Ey].set(b_j[7][idx]); M = M.at[jjz, Ez].set(b_j[8][idx])

    # E(J) coupling
    tp = -1.0
    for idx in range(SNJ1):
        M = M.at[Ex, idx].set(tp)
        M = M.at[Ey, SNJ1 + idx].set(tp)
        M = M.at[Ez, 2 * SNJ1 + idx].set(tp)

    # Per-species J
    for s in range(S):
        rx = SNJ + s; ry = SNJ1 + SNJ + s; rz = 2 * SNJ1 + SNJ + s
        M = M.at[rx, Ex].set(b_s_j[0][s]); M = M.at[rx, Ey].set(b_s_j[1][s]); M = M.at[rx, Ez].set(b_s_j[2][s])
        M = M.at[ry, Ex].set(b_s_j[3][s]); M = M.at[ry, Ey].set(b_s_j[4][s]); M = M.at[ry, Ez].set(b_s_j[5][s])
        M = M.at[rz, Ex].set(b_s_j[6][s]); M = M.at[rz, Ey].set(b_s_j[7][s]); M = M.at[rz, Ez].set(b_s_j[8][s])

    # E(B)/B(E) coupling
    Bx, By, Bz = SNJ3 + 3, SNJ3 + 4, SNJ3 + 5
    M = M.at[Ex, By].set(constants.C2 * kz)
    M = M.at[Ey, Bx].set(-constants.C2 * kz)
    M = M.at[Ey, Bz].set(constants.C2 * kx)
    M = M.at[Ez, By].set(-constants.C2 * kx)
    M = M.at[Bx, Ey].set(-kz)
    M = M.at[By, Ex].set(kz)
    M = M.at[By, Ez].set(-kx)
    M = M.at[Bz, Ey].set(kx)

    return M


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
