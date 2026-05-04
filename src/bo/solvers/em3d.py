"""
EM3D (Electromagnetic 3D) kinetic dispersion relation matrix builder.

Builds the eigenvalue matrix M (λX = MX) for the full electromagnetic kinetic case.
This is the most complex module, handling magnetized and unmagnetized species with
bi-Maxwellian, parallel/perpendicular drifts, ring beam, loss cone, and Krook collision.

Reference: bo_em3d_matrix.m (426 lines of MATLAB)
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, eye as speye

from bo.utils.jpole import get_jpole_coeffs
from bo.utils.integrals import funAn, funBn, funCn
from bo.config import constants


def build_em3d_matrix(
    kx: float,
    kz: float,
    species_data: list[dict],
    lcone_data: dict,
    J: int = 8,
    N_default: int = 3,
    iem: int = 1,
    N_override: dict | None = None,
) -> tuple:
    """Build the EM3D eigenvalue matrix M and optionally MB (Darwin mass matrix).

    Matrix size:
        SNJ = sum(Ns) * J
        SNJ1 = SNJ + S
        SNJ3 = 3 * SNJ1
        NN = SNJ3 + 6

    The eigenvector structure (3*SNJ1 + 6 components):
        v_snj_x:   0..SNJ1-1        (SNJ1 elements, including js current eqs)
        v_snj_y:   SNJ1..2*SNJ1-1
        v_snj_z:   2*SNJ1..3*SNJ1-1
        Ex:        3*SNJ1 + 1
        Ey:        3*SNJ1 + 2
        Ez:        3*SNJ1 + 3
        Bx:        3*SNJ1 + 4
        By:        3*SNJ1 + 5
        Bz:        3*SNJ1 + 6

    Returns:
        (M, MB) — M is csr_matrix, MB is None (or csr_matrix for iem=2 Darwin).
    """
    S = len(species_data)
    bj, cj = get_jpole_coeffs(J)

    if kx == 0.0:
        kx = 1e-30  # remove singularity at kx=0

    k = np.sqrt(kx**2 + kz**2)

    # Determine magnetized/unmagnetized indices
    jds = [s for s in range(S) if species_data[s]["magnetized"] == 0]
    jds_set = set(jds)

    # Ns: number of terms in the harmonic sum per species
    # For magnetized: 2*N+1; for unmagnetized: nrsab (1 or 2)
    Ns = np.zeros(S, dtype=int)
    Nss = np.zeros(S, dtype=int)  # half-width
    for s in range(S):
        if s in jds_set:
            Ns[s] = lcone_data["nrsab"][s]
        else:
            Ns[s] = 2 * N_default + 1
            Nss[s] = N_default

    SNJ = int(np.sum(Ns)) * J
    SNJ1 = SNJ + S
    SNJ3 = 3 * SNJ1
    NN = SNJ3 + 6

    M = lil_matrix((NN, NN), dtype=complex)

    # Handle kz < 0: flip cj sign for Z function convention
    if kz < 0:
        czjj = -cj.copy()
    else:
        czjj = cj.copy()

    vtpsab = lcone_data["vtpsab"]
    rhocsab = lcone_data["rhocsab"]
    rsab = lcone_data["rsab"]
    Asab = lcone_data["Asab"]
    bsab = lcone_data["bsab"]
    nrsab = lcone_data["nrsab"]

    # Compute k*vts^2 factors for unmagnetized species
    kvtsab2 = np.zeros((2, S))
    kvtsab_arr = np.zeros((2, S))
    for s in range(S):
        vtzs = species_data[s]["vtzs"]
        kvtsab2[0, s] = (kx * vtpsab[0, s]) ** 2 + (kz * vtzs) ** 2
        kvtsab2[1, s] = (kx * vtpsab[1, s]) ** 2 + (kz * vtzs) ** 2
        kvtsab_arr[0, s] = np.sqrt(kvtsab2[0, s])
        kvtsab_arr[1, s] = np.sqrt(kvtsab2[1, s])

    # Storage arrays
    csnj = np.zeros(SNJ, dtype=complex)
    b11snj = np.zeros(SNJ, dtype=complex)
    b12snj = np.zeros(SNJ, dtype=complex)
    b13snj = np.zeros(SNJ, dtype=complex)
    b21snj = np.zeros(SNJ, dtype=complex)
    b22snj = np.zeros(SNJ, dtype=complex)
    b23snj = np.zeros(SNJ, dtype=complex)
    b31snj = np.zeros(SNJ, dtype=complex)
    b32snj = np.zeros(SNJ, dtype=complex)
    b33snj = np.zeros(SNJ, dtype=complex)

    b11s = np.zeros(S, dtype=complex)
    b12s = np.zeros(S, dtype=complex)
    b13s = np.zeros(S, dtype=complex)
    b21s = np.zeros(S, dtype=complex)
    b22s = np.zeros(S, dtype=complex)
    b23s = np.zeros(S, dtype=complex)
    b31s = np.zeros(S, dtype=complex)
    b32s = np.zeros(S, dtype=complex)
    b33s = np.zeros(S, dtype=complex)

    ids0 = np.zeros(S, dtype=int)
    ids1 = np.zeros(S, dtype=int)
    ids2 = np.zeros(S, dtype=int)

    imethod = 1  # 1: faster convergence with smaller N (default in MATLAB post-2019)

    snj = 0

    for s in range(S):
        # Compute species index range
        if s == 0:
            ids0[s] = 1
        else:
            ids0[s] = int(np.sum(Ns[:s])) * J + 1
        ids1[s] = ids0[s] - 1 + Ns[s] * J
        ids2[s] = int(np.sum(Ns)) * J + s

        sp = species_data[s]
        wps2 = sp["wps"] ** 2
        vtzs = sp["vtzs"]
        vtps = sp["vtps"]
        wcs_s = sp["wcs"]
        vdsx_si = sp["vdsx_SI"]
        vdsy_si = sp["vdsy_SI"]
        vdsz_si = sp["vdsz_SI"]
        vdsr_si = sp["vdsr_SI"]
        nus = sp["nus"]
        Tzs_SI = sp["Tzs_SI"]
        Tps_SI = sp["Tps_SI"]
        lmdT = sp["lmdT"]

        if s in jds_set:
            # ===== Unmagnetized species =====
            n_iter = range(1, Ns[s] + 1)
        else:
            # ===== Magnetized species =====
            n_low = -int(Nss[s])
            n_high = int(Nss[s])
            n_iter = range(n_low, n_high + 1)

        # Pre-compute An, Bn, Cn for magnetized species
        An_vals = np.zeros((2, len(n_iter)), dtype=float)
        Bn_vals = np.zeros((2, len(n_iter)), dtype=float)
        Cn_vals = np.zeros((2, len(n_iter)), dtype=float)
        An0_vals = np.zeros((2, len(n_iter)), dtype=float)
        Bn0_vals = np.zeros((2, len(n_iter)), dtype=float)
        Cn0_vals = np.zeros((2, len(n_iter)), dtype=float)

        if s not in jds_set:
            for iab in range(nrsab[s]):
                as_val = kx * rhocsab[iab, s] * np.sqrt(2.0)
                b_val = bsab[iab, s]
                As_val = Asab[iab, s]
                for ni, n in enumerate(n_iter):
                    if vdsr_si == 0.0:
                        _compute_AnBnCn_bessel(n, as_val, As_val, iab, An_vals, Bn_vals, Cn_vals, An0_vals, Bn0_vals, Cn0_vals, ni)
                    else:
                        _compute_AnBnCn_integral(n, as_val, b_val, As_val, iab, An_vals, Bn_vals, Cn_vals, An0_vals, Bn0_vals, Cn0_vals, ni)
                    
                    # imethod=1: extra diagonal correction terms (j==1 in MATLAB)
                    if imethod == 1:
                        nwcs = n * wcs_s
                        nwcskx = nwcs / kx
                        vtps_val = vtpsab[iab, s]
                        p11snj_b = (nwcskx + vdsx_si) * nwcskx * An_vals[iab, ni] / vtps_val ** 2
                        p22snj_b = Cn_vals[iab, ni] + 1j * vdsy_si * Bn_vals[iab, ni] / vtps_val
                        p33snj_b = An0_vals[iab, ni] / 2.0
                        b11s[s] -= rsab[iab, s] * wps2 * p11snj_b
                        b22s[s] -= rsab[iab, s] * wps2 * p22snj_b
                        b33s[s] -= rsab[iab, s] * wps2 * p33snj_b

        n_idx = 0
        for n in n_iter:
            for j in range(J):
                if s in jds_set:
                    # ===== Unmagnetized species: pole terms =====
                    iab = n - 1  # n starts at 1, iab=0,1
                    kv2 = kvtsab2[iab, s]
                    kv = kvtsab_arr[iab, s]

                    csnj[snj] = cj[j] * kv + kz * vdsz_si + kx * vdsx_si - 1j * nus
                    cn_val = csnj[snj]

                    tmp = rsab[iab, s] * wps2 * 2.0 * bj[j] / cn_val

                    # p11-p33 for unmagnetized (expressions from bo_em3d_matrix.m lines 82-159)
                    _fill_unmagnetized_poles(
                        snj, tmp, kx, kz, k, kv2, kv,
                        vtpsab[iab, s], vtzs, vdsx_si, vdsy_si, vdsz_si,
                        nus, cj[j], lmdT,
                        b11snj, b12snj, b13snj,
                        b21snj, b22snj, b23snj,
                        b31snj, b32snj, b33snj,
                    )
                else:
                    # ===== Magnetized species: pole terms =====
                    csnj[snj] = czjj[j] * kz * vtzs + kz * vdsz_si + kx * vdsx_si - 1j * nus + n * wcs_s
                    cn_val = csnj[snj]

                    for iab in range(nrsab[s]):
                        tmp = rsab[iab, s] * wps2 * bj[j] / cn_val

                        An = An_vals[iab, n_idx]
                        Bn = Bn_vals[iab, n_idx]
                        Cn = Cn_vals[iab, n_idx]
                        An0 = An0_vals[iab, n_idx]
                        Bn0 = Bn0_vals[iab, n_idx]
                        Cn0 = Cn0_vals[iab, n_idx]

                        _fill_magnetized_poles(
                            snj, tmp, n, wcs_s, kx, kz,
                            vtpsab[iab, s], vtzs, vdsx_si, vdsy_si, vdsz_si,
                            nus, czjj[j], cj[j],
                            An, Bn, Cn, An0, Bn0, Cn0, vtpsab[iab, s],
                            b11snj, b12snj, b13snj,
                            b21snj, b22snj, b23snj,
                            b31snj, b32snj, b33snj,
                        )

                b11s[s] -= b11snj[snj]
                b12s[s] -= b12snj[snj]
                b13s[s] -= b13snj[snj]
                b21s[s] -= b21snj[snj]
                b22s[s] -= b22snj[snj]
                b23s[s] -= b23snj[snj]
                b31s[s] -= b31snj[snj]
                b32s[s] -= b32snj[snj]
                b33s[s] -= b33snj[snj]

                snj += 1
            n_idx += 1

    # --- Add diagonal wps2/S terms ---
    if imethod == 0:
        for s in range(S):
            wps2_s = species_data[s]["wps"] ** 2
            b11s[s] -= wps2_s
            b22s[s] -= wps2_s
            b33s[s] -= wps2_s
    else:
        for s in jds:
            wps2_s = species_data[s]["wps"] ** 2
            b11s[s] -= wps2_s
            b22s[s] -= wps2_s
            b33s[s] -= wps2_s

    # --- Assemble the sparse matrix M ---
    # v_snj diagonal and v_snj -> E coupling
    for idx in range(SNJ):
        jjx = idx
        jjy = idx + SNJ1
        jjz = idx + 2 * SNJ1
        E_x = SNJ3
        E_y = SNJ3 + 1
        E_z = SNJ3 + 2

        M[jjx, jjx] = csnj[idx]
        M[jjx, E_x] = b11snj[idx]
        M[jjx, E_y] = b12snj[idx]
        M[jjx, E_z] = b13snj[idx]

        M[jjy, jjy] = csnj[idx]
        M[jjy, E_x] = b21snj[idx]
        M[jjy, E_y] = b22snj[idx]
        M[jjy, E_z] = b23snj[idx]

        M[jjz, jjz] = csnj[idx]
        M[jjz, E_x] = b31snj[idx]
        M[jjz, E_y] = b32snj[idx]
        M[jjz, E_z] = b33snj[idx]

    # E(J), J_{x,y,z} = sum(v_snj_{x,y,z}) for snj in 0..SNJ1-1
    tp = -1.0
    # v_snj_x: columns 0..SNJ1-1, row SNJ3+0 (Jx equation)
    for idx in range(SNJ1):
        M[SNJ3 + 0, idx] = tp
    # v_snj_y: columns SNJ1..2*SNJ1-1, row SNJ3+1 (Jy equation)
    for idx in range(SNJ1):
        M[SNJ3 + 1, SNJ1 + idx] = tp
    # v_snj_z: columns 2*SNJ1..3*SNJ1-1, row SNJ3+2 (Jz equation)
    for idx in range(SNJ1):
        M[SNJ3 + 2, 2 * SNJ1 + idx] = tp

    # Per-species J terms: jsx, jsy, jsz at rows (SNJ..SNJ+S-1) in each block
    # and SNJ..SNJ+S-1 + SNJ1, + 2*SNJ1

    # Per-species J terms (jsx, jsy, jsz)
    for s in range(S):
        row_jsx = SNJ + s
        row_jsy = SNJ1 + SNJ + s
        row_jsz = 2 * SNJ1 + SNJ + s

        M[row_jsx, SNJ3 + 0] = b11s[s]
        M[row_jsx, SNJ3 + 1] = b12s[s]
        M[row_jsx, SNJ3 + 2] = b13s[s]
        M[row_jsy, SNJ3 + 0] = b21s[s]
        M[row_jsy, SNJ3 + 1] = b22s[s]
        M[row_jsy, SNJ3 + 2] = b23s[s]
        M[row_jsz, SNJ3 + 0] = b31s[s]
        M[row_jsz, SNJ3 + 1] = b32s[s]
        M[row_jsz, SNJ3 + 2] = b33s[s]

    # E(B) and B(E) — Faraday and Ampere coupling
    # E(B): ∂B/∂t = ∇×E → in frequency domain: -iωB = ∇×E → B = ...
    B_x = SNJ3 + 3
    B_y = SNJ3 + 4
    B_z = SNJ3 + 5

    # Ampere: J = ∇×B/μ₀, in matrix: E ∝ c² k × B / ω
    M[SNJ3 + 0, B_y] = constants.C2 * kz
    M[SNJ3 + 1, B_x] = -constants.C2 * kz
    M[SNJ3 + 1, B_z] = constants.C2 * kx
    M[SNJ3 + 2, B_y] = -constants.C2 * kx

    # Faraday: B ∝ k × E / ω
    M[B_x, SNJ3 + 1] = -kz
    M[B_y, SNJ3 + 0] = kz
    M[B_y, SNJ3 + 2] = -kx
    M[B_z, SNJ3 + 1] = kx

    MB = None
    if iem == 2:
        # Darwin model: modify mass matrix MB instead of M
        MB = speye(NN, format="lil")
        MB[SNJ3 + 0, SNJ3 + 0] += kx**2 / k**2 - 1.0
        MB[SNJ3 + 2, SNJ3 + 0] += kx * kz / k**2
        MB[SNJ3 + 0, SNJ3 + 2] += kx * kz / k**2
        MB[SNJ3 + 2, SNJ3 + 2] += kz**2 / k**2 - 1.0
        MB[SNJ3 + 1, SNJ3 + 1] -= 1.0
        MB = csr_matrix(MB)

    return csr_matrix(M), MB


def _fill_unmagnetized_poles(
    snj, tmp, kx, kz, k, kv2, kv,
    vtps_val, vtzs, vdsx, vdsy, vdsz,
    nus, czj_val, lmdT,
    b11snj, b12snj, b13snj,
    b21snj, b22snj, b23snj,
    b31snj, b32snj, b33snj,
):
    """Fill p11-p33 pole contributions for unmagnetized species.
    Equations from bo_em3d_matrix.m lines 82-159.
    """
    czj2 = czj_val**2
    czj3 = czj_val**3
    k2 = k**2
    kx2 = kx**2
    kz2 = kz**2

    p11snj = (
        -1j * nus
        * (
            (kx * vtps_val) ** 2 * czj2
            + kx * vdsx * kv * czj_val
            + 0.5 * (kz * vtzs) ** 2
        )
        / kv2
        + (k * kx * vtps_val**2) ** 2 / kv**3 * czj3
        + 2.0 * k2 * kx * vtps_val**2 / kv2 * vdsx * czj2
        + (
            0.5 * vtps_val**2 * k2 * kz2 * vtzs**2 / kv**3
            + k2 * vdsx**2 / kv
            + (lmdT - 1.0) * kx2 * kz2 * vtps_val**4 / kv**3
        )
        * czj_val
        + (lmdT - 1.0) * kx * kz2 / kv2 * vtps_val**2 * vdsx
    )

    p12snj = (
        vdsy
        * (
            k2 * kx * vtps_val**2 * czj2
            + k2 * vdsx * kv * czj_val
            + 0.5 * (lmdT - 1.0) * kx * kz2 * vtps_val**2
        )
        / kv2
    )

    p21snj = (
        vdsy
        * (
            -1j * nus * kx * kv * czj_val
            + k2 * kx * vtps_val**2 * czj2
            + k2 * vdsx * kv * czj_val
            + 0.5 * (lmdT - 1.0) * kx * kz2 * vtps_val**2
        )
        / kv2
    )

    p22snj = (
        -0.5 * 1j * nus
        + (0.5 * vtps_val**2 + vdsy**2) * k2 / kv * czj_val
    )

    p13snj = (
        -1j
        * nus
        * kz
        * (
            kx * vtps_val**2 * czj2
            + vdsx * kv * czj_val
            - 0.5 * kx * vtps_val**2
        )
        / kv2
        + k2 * kx * kz * vtzs**2 * vtps_val**2 / kv**3 * czj3
        + k2
        * (kx * vtps_val**2 * vdsz + kz * vtzs**2 * vdsx)
        / kv2
        * czj2
        + (
            k2 * vdsx * vdsz * kv2
            - 0.5 * k2 * kx * kz * vtzs**2 * vtps_val**2
            - 0.5
            * (lmdT - 1.0)
            * (kx2 * vtps_val**2 - kz2 * vtzs**2)
            * kx
            * kz
            * vtps_val**2
        )
        / kv**3
        * czj_val
        + 0.5
        * (lmdT - 1.0)
        * kx
        * kz
        * vtps_val**2
        * (kz * vdsz - kx * vdsx)
        / kv2
    )

    p31snj = (
        -1j
        * nus
        * kx
        * (
            kz * vtzs**2 * czj2
            + vdsz * kv * czj_val
            - 0.5 * kz * vtzs**2
        )
        / kv2
        + k2 * kx * kz * vtzs**2 * vtps_val**2 / kv**3 * czj3
        + k2
        * (kx * vtps_val**2 * vdsz + kz * vtzs**2 * vdsx)
        / kv2
        * czj2
        + (
            k2 * vdsx * vdsz * kv2
            - 0.5 * k2 * kx * kz * vtzs**2 * vtps_val**2
            - 0.5
            * (lmdT - 1.0)
            * (kx2 * vtps_val**2 - kz2 * vtzs**2)
            * kx
            * kz
            * vtps_val**2
        )
        / kv**3
        * czj_val
        + 0.5
        * (lmdT - 1.0)
        * kx
        * kz
        * vtps_val**2
        * (kz * vdsz - kx * vdsx)
        / kv2
    )

    p23snj = (
        vdsy
        * (
            -1j * nus * kz / kv * czj_val
            + k2 * kz * vtzs**2 * czj2
            + k2 * vdsz * kv * czj_val
            - 0.5 * (lmdT - 1.0) * kx2 * kz * vtps_val**2
        )
        / kv2
    )

    p32snj = (
        vdsy
        * (
            k2 * kz * vtzs**2 * czj2
            + k2 * vdsz * kv * czj_val
            - 0.5 * (lmdT - 1.0) * kx2 * kz * vtps_val**2
        )
        / kv2
    )

    p33snj = (
        -1j
        * nus
        * (
            kz2 * vtzs**2 * czj2
            + kz * vdsz * kv * czj_val
            + 0.5 * kx2 * vtps_val**2
        )
        / kv2
        + k2 * kz2 * vtzs**4 / kv**3 * czj3
        + 2.0 * k2 * kz * vtzs**2 * vdsz / kv2 * czj2
        + (
            k2 * vdsz**2 * kv2
            + 0.5 * k2 * kx2 * vtzs**2 * vtps_val**2
            - (lmdT - 1.0) * kx2 * kz2 * vtzs**2 * vtps_val**2
        )
        / kv**3
        * czj_val
        - (lmdT - 1.0) * kx2 * kz * vtps_val**2 * vdsz / kv2
    )

    b11snj[snj] = tmp * p11snj
    b12snj[snj] = tmp * p12snj
    b13snj[snj] = tmp * p13snj
    b21snj[snj] = tmp * p21snj
    b22snj[snj] = tmp * p22snj
    b23snj[snj] = tmp * p23snj
    b31snj[snj] = tmp * p31snj
    b32snj[snj] = tmp * p32snj
    b33snj[snj] = tmp * p33snj


def _fill_magnetized_poles(
    snj, tmp, n, wcs, kx, kz,
    vtps_val, vtzs, vdsx, vdsy, vdsz,
    nus, czjj_j, czj_j,
    An, Bn, Cn, An0, Bn0, Cn0, vtps_t,
    b11snj, b12snj, b13snj,
    b21snj, b22snj, b23snj,
    b31snj, b32snj, b33snj,
):
    """Fill p11-p33 pole contributions for magnetized species.
    Equations from bo_em3d_matrix.m lines 189-316.
    """
    nwcs = n * wcs
    nwcskx = nwcs / kx

    p11snj = (nwcskx + vdsx) * (
        nwcskx
        * (nwcs + kx * vdsx - 1j * nus)
        * An
        / vtps_val**2
        + An0 * (nwcskx + vdsx) * kz * czjj_j / vtzs
    )

    p12snj = (nwcskx + vdsx) * (
        vdsy * (nwcs * An / vtps_val**2 + An0 * kz * czjj_j / vtzs)
        + 1j
        * (
            (nwcs - 1j * nus) * Bn / vtps_t
            + Bn0 * vtps_t / vtzs * kz * czjj_j
        )
    )

    p21snj = (
        nwcskx
        * (nwcs + kx * vdsx - 1j * nus)
        * (-1j * vtps_t * Bn + vdsy * An)
        / vtps_val**2
        + (nwcskx + vdsx)
        / vtzs
        * (-1j * vtps_t * Bn0 + vdsy * An0)
        * kz
        * czjj_j
    )

    p22snj = (
        vdsy
        * nwcs
        * (-1j * vtps_t * Bn + vdsy * An)
        / vtps_val**2
        + vdsy
        * (-1j * vtps_t * Bn0 + vdsy * An0)
        / vtzs
        * kz
        * czjj_j
        + (nwcs - 1j * nus) * (Cn + 1j * vdsy * Bn / vtps_t)
        + vtps_t
        / vtzs
        * (vtps_t * Cn0 + 1j * vdsy * Bn0)
        * kz
        * czjj_j
    )

    p13snj = (nwcskx + vdsx) * (
        nwcs * (czjj_j * vtzs + vdsz) * An / vtps_val**2
        + An0 * (kz * czjj_j**2 + (kz * vdsz - 1j * nus) / vtzs * czjj_j)
    )

    p31snj = (
        nwcskx
        * (nwcs + kx * vdsx - 1j * nus)
        * (czjj_j * vtzs + vdsz)
        * An
        / vtps_val**2
        + An0 * (nwcskx + vdsx) * (czjj_j + vdsz / vtzs) * kz * czjj_j
    )

    p23snj = (
        (vdsy * An - 1j * vtps_t * Bn)
        * (czjj_j * vtzs + vdsz)
        * nwcs
        / vtps_val**2
        + (vdsy * An0 - 1j * vtps_t * Bn0)
        * (kz * czjj_j + (kz * vdsz - 1j * nus) / vtzs)
        * czjj_j
    )

    p32snj = (
        vdsy * (nwcs * An * czjj_j * vtzs / vtps_val**2 + An0 * kz * czjj_j**2)
        + vdsy
        * vdsz
        * (nwcs * An / vtps_val**2 + An0 * kz * czjj_j / vtzs)
        + 1j
        * ((nwcs - 1j * nus) * Bn * vtzs / vtps_t + Bn0 * kz * vtps_t * czjj_j)
        * (czjj_j + vdsz / vtzs)
    )

    p33snj = (
        (
            nwcs
            * (vtzs**2 * czjj_j + vtzs * vdsz)
            * An
            / vtps_val**2
            + An0
            * czjj_j
            * (czjj_j * kz * vtzs + (kz * vdsz - 1j * nus))
        )
        * (czjj_j + vdsz / vtzs)
    )

    b11snj[snj] += tmp * p11snj
    b12snj[snj] += tmp * p12snj
    b13snj[snj] += tmp * p13snj
    b21snj[snj] += tmp * p21snj
    b22snj[snj] += tmp * p22snj
    b23snj[snj] += tmp * p23snj
    b31snj[snj] += tmp * p31snj
    b32snj[snj] += tmp * p32snj
    b33snj[snj] += tmp * p33snj


def _compute_AnBnCn_bessel(n, as_val, As_val, iab, An_vals, Bn_vals, Cn_vals, An0_vals, Bn0_vals, Cn0_vals, n_idx):
    """Compute An, Bn, Cn using Bessel function expansion (vdsr=0 case).
    
    Gamn  = exp(-|as2|) * I_n(as2)           (scaled Bessel I)
    Gamnp = exp(-|as2|) * (I_{n+1}+I_{n-1}-2I_n) / 2  (related to I_n derivative)
    """
    from scipy.special import iv as besseli
    as2 = 0.5 * as_val**2
    gamn = besseli(n, as2) * np.exp(-abs(as2))
    gamnp = (
        besseli(n + 1, as2) + besseli(n - 1, as2) - 2.0 * besseli(n, as2)
    ) * np.exp(-abs(as2)) / 2.0
    An = 4.0 / As_val * gamn / 2.0
    Bn = 4.0 / As_val * gamnp * as_val / 4.0
    Cn = 4.0 / As_val * (gamn * n**2 / as2 / 4.0 - gamnp * as2 / 2.0)
    An_vals[iab, n_idx] = An
    Bn_vals[iab, n_idx] = Bn
    Cn_vals[iab, n_idx] = Cn
    An0_vals[iab, n_idx] = An
    Bn0_vals[iab, n_idx] = Bn
    Cn0_vals[iab, n_idx] = Cn


def _compute_AnBnCn_integral(n, as_val, b_val, As_val, iab, An_vals, Bn_vals, Cn_vals, An0_vals, Bn0_vals, Cn0_vals, n_idx):
    """Compute An, Bn, Cn using numerical integration (ring beam, vdsr≠0 case)."""
    An_vals[iab, n_idx] = 4.0 / As_val * funAn(n, np.atleast_1d(as_val), b_val, b_val)[0]
    Bn_vals[iab, n_idx] = 4.0 / As_val * funBn(n, np.atleast_1d(as_val), b_val, b_val)[0]
    Cn_vals[iab, n_idx] = 4.0 / As_val * funCn(n, np.atleast_1d(as_val), b_val, b_val)[0]
    An0_vals[iab, n_idx] = 4.0 / As_val * funAn(n, np.atleast_1d(as_val), b_val, 0.0)[0]
    Bn0_vals[iab, n_idx] = 4.0 / As_val * funBn(n, np.atleast_1d(as_val), b_val, 0.0)[0]
    Cn0_vals[iab, n_idx] = 4.0 / As_val * funCn(n, np.atleast_1d(as_val), b_val, 0.0)[0]
