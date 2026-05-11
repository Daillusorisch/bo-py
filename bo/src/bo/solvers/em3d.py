"""
EM3D (Electromagnetic 3D) kinetic dispersion relation matrix builder.

Builds the eigenvalue matrix M (λX = MX) for the full electromagnetic kinetic case.
This is the most complex module, handling magnetized and unmagnetized species with
bi-Maxwellian, parallel/perpendicular drifts, ring beam, loss cone, and Krook collision.

Reference: bo_em3d_matrix.m (426 lines of MATLAB)
"""

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse import eye as speye

from bo.config import constants
from bo.solvers.em3d_math import (
    HarmonicCoefficients,
    MagnetizedPoleInputs,
    ResponseTensorArrays,
    UnmagnetizedPoleInputs,
    bessel_harmonic_coefficients,
    integral_harmonic_coefficients,
    magnetized_pole_tensor,
    unmagnetized_pole_tensor,
)
from bo.utils.jpole import get_jpole_coeffs


def build_em3d_matrix(
    kx: float,
    kz: float,
    species_data: list[dict],
    lcone_data: dict,
    J: int = 8,
    N_default: int = 3,
    iem: int = 1,
    imethod: int = 1,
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
    pole_response = ResponseTensorArrays.zeros(SNJ)
    species_response = ResponseTensorArrays.zeros(S)

    ids0 = np.zeros(S, dtype=int)
    ids1 = np.zeros(S, dtype=int)
    ids2 = np.zeros(S, dtype=int)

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
        wcs_s = sp["wcs"]
        vdsx_si = sp["vdsx_SI"]
        vdsy_si = sp["vdsy_SI"]
        vdsz_si = sp["vdsz_SI"]
        vdsr_si = sp["vdsr_SI"]
        nus = sp["nus"]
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
                        coeffs = bessel_harmonic_coefficients(n, as_val, As_val)
                    else:
                        coeffs = integral_harmonic_coefficients(n, as_val, b_val, As_val)
                    _store_harmonic_coefficients(
                        coeffs,
                        iab,
                        ni,
                        An_vals,
                        Bn_vals,
                        Cn_vals,
                        An0_vals,
                        Bn0_vals,
                        Cn0_vals,
                    )

                    # imethod=1: extra diagonal correction terms (j==1 in MATLAB)
                    if imethod == 1:
                        nwcs = n * wcs_s
                        nwcskx = nwcs / kx
                        vtps_val = vtpsab[iab, s]
                        p11snj_b = (nwcskx + vdsx_si) * nwcskx * An_vals[iab, ni] / vtps_val ** 2
                        p22snj_b = Cn_vals[iab, ni] + 1j * vdsy_si * Bn_vals[iab, ni] / vtps_val
                        p33snj_b = An0_vals[iab, ni] / 2.0
                        species_response.b11[s] -= rsab[iab, s] * wps2 * p11snj_b
                        species_response.b22[s] -= rsab[iab, s] * wps2 * p22snj_b
                        species_response.b33[s] -= rsab[iab, s] * wps2 * p33snj_b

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
                        *pole_response.as_tuple(),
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
                            *pole_response.as_tuple(),
                        )

                species_response.subtract(s, pole_response.at(snj))

                snj += 1
            n_idx += 1

    # --- Add diagonal wps2/S terms ---
    if imethod == 0:
        for s in range(S):
            wps2_s = species_data[s]["wps"] ** 2
            species_response.b11[s] -= wps2_s
            species_response.b22[s] -= wps2_s
            species_response.b33[s] -= wps2_s
    else:
        for s in jds:
            wps2_s = species_data[s]["wps"] ** 2
            species_response.b11[s] -= wps2_s
            species_response.b22[s] -= wps2_s
            species_response.b33[s] -= wps2_s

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
        pole_tensor = pole_response.at(idx)

        M[jjx, E_x] = pole_tensor.p11
        M[jjx, E_y] = pole_tensor.p12
        M[jjx, E_z] = pole_tensor.p13

        M[jjy, jjy] = csnj[idx]
        M[jjy, E_x] = pole_tensor.p21
        M[jjy, E_y] = pole_tensor.p22
        M[jjy, E_z] = pole_tensor.p23

        M[jjz, jjz] = csnj[idx]
        M[jjz, E_x] = pole_tensor.p31
        M[jjz, E_y] = pole_tensor.p32
        M[jjz, E_z] = pole_tensor.p33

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

        species_tensor = species_response.at(s)
        M[row_jsx, SNJ3 + 0] = species_tensor.p11
        M[row_jsx, SNJ3 + 1] = species_tensor.p12
        M[row_jsx, SNJ3 + 2] = species_tensor.p13
        M[row_jsy, SNJ3 + 0] = species_tensor.p21
        M[row_jsy, SNJ3 + 1] = species_tensor.p22
        M[row_jsy, SNJ3 + 2] = species_tensor.p23
        M[row_jsz, SNJ3 + 0] = species_tensor.p31
        M[row_jsz, SNJ3 + 1] = species_tensor.p32
        M[row_jsz, SNJ3 + 2] = species_tensor.p33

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
    tensor = unmagnetized_pole_tensor(
        UnmagnetizedPoleInputs(
            kx=kx,
            kz=kz,
            k=k,
            kv2=kv2,
            kv=kv,
            vt_perp=vtps_val,
            vt_parallel=vtzs,
            drift_x=vdsx,
            drift_y=vdsy,
            drift_z=vdsz,
            collision_frequency=nus,
            pole=czj_val,
            temperature_ratio=lmdT,
        )
    ).scaled(tmp)
    (
        p11snj,
        p12snj,
        p13snj,
        p21snj,
        p22snj,
        p23snj,
        p31snj,
        p32snj,
        p33snj,
    ) = tensor.as_tuple()

    b11snj[snj] = p11snj
    b12snj[snj] = p12snj
    b13snj[snj] = p13snj
    b21snj[snj] = p21snj
    b22snj[snj] = p22snj
    b23snj[snj] = p23snj
    b31snj[snj] = p31snj
    b32snj[snj] = p32snj
    b33snj[snj] = p33snj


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
    tensor = magnetized_pole_tensor(
        MagnetizedPoleInputs(
            n=n,
            wcs=wcs,
            kx=kx,
            kz=kz,
            vt_perp=vtps_val,
            vt_parallel=vtzs,
            drift_x=vdsx,
            drift_y=vdsy,
            drift_z=vdsz,
            collision_frequency=nus,
            pole=czjj_j,
            An=An,
            Bn=Bn,
            Cn=Cn,
            An0=An0,
            Bn0=Bn0,
            Cn0=Cn0,
        )
    ).scaled(tmp)
    (
        p11snj,
        p12snj,
        p13snj,
        p21snj,
        p22snj,
        p23snj,
        p31snj,
        p32snj,
        p33snj,
    ) = tensor.as_tuple()

    b11snj[snj] += p11snj
    b12snj[snj] += p12snj
    b13snj[snj] += p13snj
    b21snj[snj] += p21snj
    b22snj[snj] += p22snj
    b23snj[snj] += p23snj
    b31snj[snj] += p31snj
    b32snj[snj] += p32snj
    b33snj[snj] += p33snj


def _compute_AnBnCn_bessel(n, as_val, As_val, iab, An_vals, Bn_vals, Cn_vals, An0_vals, Bn0_vals, Cn0_vals, n_idx):
    """Compute An, Bn, Cn using Bessel function expansion (vdsr=0 case)."""
    coeffs = bessel_harmonic_coefficients(n, as_val, As_val)
    _store_harmonic_coefficients(
        coeffs,
        iab,
        n_idx,
        An_vals,
        Bn_vals,
        Cn_vals,
        An0_vals,
        Bn0_vals,
        Cn0_vals,
    )


def _compute_AnBnCn_integral(n, as_val, b_val, As_val, iab, An_vals, Bn_vals, Cn_vals, An0_vals, Bn0_vals, Cn0_vals, n_idx):
    """Compute An, Bn, Cn using numerical integration for ring beams."""
    coeffs = integral_harmonic_coefficients(n, as_val, b_val, As_val)
    _store_harmonic_coefficients(
        coeffs,
        iab,
        n_idx,
        An_vals,
        Bn_vals,
        Cn_vals,
        An0_vals,
        Bn0_vals,
        Cn0_vals,
    )


def _store_harmonic_coefficients(
    coeffs: HarmonicCoefficients,
    iab: int,
    n_idx: int,
    An_vals,
    Bn_vals,
    Cn_vals,
    An0_vals,
    Bn0_vals,
    Cn0_vals,
) -> None:
    """Store named harmonic coefficients into legacy coefficient arrays.

    Role:
        Bridges the new named ``HarmonicCoefficients`` value object to the
        current MATLAB-style coefficient arrays used by matrix assembly.

    Formula:
        An_vals[iab,n] = A_n, Bn_vals[iab,n] = B_n, Cn_vals[iab,n] = C_n,
        and similarly for A_n0, B_n0, C_n0.

    Units:
        Values are copied without conversion.

    Branch assumptions:
        Array indices have already been selected by the caller.

    Reference:
        Transitional compatibility layer for ``bo_em3d_matrix.m`` port.
    """
    An_vals[iab, n_idx] = coeffs.An
    Bn_vals[iab, n_idx] = coeffs.Bn
    Cn_vals[iab, n_idx] = coeffs.Cn
    An0_vals[iab, n_idx] = coeffs.An0
    Bn0_vals[iab, n_idx] = coeffs.Bn0
    Cn0_vals[iab, n_idx] = coeffs.Cn0
