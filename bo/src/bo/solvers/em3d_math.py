"""Mathematical formula blocks for the EM3D kinetic dispersion solver.

This module contains pure formula code only. It does not allocate solver
matrices, inspect species dictionaries, choose harmonic ranges, or branch on
backend-specific behavior. The intent is to keep each plasma-response tensor
small enough to review against the MATLAB equations and unit-test directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import iv as besseli

from bo.utils.integrals import funAn, funBn, funCn


@dataclass(frozen=True)
class MagnetizedPoleInputs:
    """Inputs for one magnetized species, harmonic, pole, and loss-cone branch.

    Role:
        Collects the scalar quantities needed by the magnetized EM3D response
        tensor P_nj. The caller is responsible for computing harmonic
        coefficients and pole locations.

    Formula:
        Each field feeds the tensor elements p_ab listed in
        ``magnetized_pole_tensor``. With q = n * Omega / kx and zeta_j = pole,
        the tensor maps electric-field components into current response terms
        before multiplication by the common pole weight.

    Units:
        Frequencies, wavenumbers, speeds, and collision frequency must already
        be in the active BO normalization. ``pole`` is the J-pole abscissa with
        the sign convention selected by the caller for ``kz``.

    Branch assumptions:
        This block is only for magnetized species. Unmagnetized species use a
        different tensor because their resonance variable is k dot v rather
        than kz * v_parallel + n * Omega.

    Reference:
        MATLAB ``bo_em3d_matrix.m``, magnetized branch, equations that fill
        p11snj through p33snj.
    """

    n: int
    wcs: float
    kx: float
    kz: float
    vt_perp: float
    vt_parallel: float
    drift_x: float
    drift_y: float
    drift_z: float
    collision_frequency: float
    pole: complex
    An: complex
    Bn: complex
    Cn: complex
    An0: complex
    Bn0: complex
    Cn0: complex


@dataclass(frozen=True)
class UnmagnetizedPoleInputs:
    """Inputs for one unmagnetized species pole and loss-cone branch.

    Role:
        Collects scalar quantities needed by the unmagnetized EM3D response
        tensor P_j. This branch models a resonance based on k dot v rather than
        a cyclotron harmonic.

    Formula:
        The tensor entries p11..p33 are listed in ``unmagnetized_pole_tensor``.
        They depend on the J-pole abscissa zeta, total wave number k, projected
        thermal speed kv, perpendicular/parallel thermal speeds, drift velocity,
        collision frequency, and lambda = T_parallel / T_perp.

    Units:
        Inputs must already use the active BO unit system. ``kv2`` must equal
        (kx * vt_perp)^2 + (kz * vt_parallel)^2, and ``kv`` must be sqrt(kv2).

    Branch assumptions:
        This block is only for unmagnetized species/loss-cone branches. It does
        not apply cyclotron harmonic coefficients An/Bn/Cn.

    Reference:
        MATLAB ``bo_em3d_matrix.m``, unmagnetized branch, equations that fill
        p11snj through p33snj.
    """

    kx: float
    kz: float
    k: float
    kv2: float
    kv: float
    vt_perp: float
    vt_parallel: float
    drift_x: float
    drift_y: float
    drift_z: float
    collision_frequency: float
    pole: complex
    temperature_ratio: float


@dataclass(frozen=True)
class HarmonicCoefficients:
    """Velocity-space harmonic coefficients for one cyclotron harmonic.

    Role:
        Carries the A_n, B_n, C_n coefficients used by the magnetized response
        tensor, plus the zero-ring variants A_n0, B_n0, C_n0 used by the
        correction terms.

    Formula:
        For Bessel coefficients, the values are derived from
            Gamma_n = exp(-a^2/2) I_n(a^2/2)
            Gamma'_n = exp(-a^2/2) (I_{n+1}+I_{n-1}-2I_n)/2
        and
            A_n = (4/A_s) Gamma_n / 2
            B_n = (4/A_s) Gamma'_n a / 4
            C_n = (4/A_s) [Gamma_n n^2/(4 a^2/2) - Gamma'_n (a^2/2)/2].

        For ring-beam coefficients, A_n/B_n/C_n come from the quadrature
        definitions in ``funAn``, ``funBn``, and ``funCn``.

    Units:
        Coefficients are dimensionless response weights. ``normalization`` is
        the local loss-cone/ring-beam normalization factor A_s from BO.

    Branch assumptions:
        Bessel coefficients apply when ring drift is zero. Integral
        coefficients apply when ring drift is nonzero.

    Reference:
        MATLAB ``funAn.m``, ``funBn.m``, ``funCn.m`` and
        ``bo_em3d_matrix.m`` coefficient setup before p11snj..p33snj.
    """

    An: float
    Bn: float
    Cn: float
    An0: float
    Bn0: float
    Cn0: float

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        """Return coefficients in legacy An,Bn,Cn,An0,Bn0,Cn0 order.

        Role:
            Provides a positional bridge for existing matrix assembly arrays.

        Formula:
            (A_n, B_n, C_n, A_n0, B_n0, C_n0).

        Units:
            Values are returned unchanged.

        Branch assumptions:
            The ordering matches current ``An_vals`` through ``Cn0_vals`` arrays.

        Reference:
            Current Python port of ``bo_em3d_matrix.m``.
        """
        return (self.An, self.Bn, self.Cn, self.An0, self.Bn0, self.Cn0)


@dataclass(frozen=True)
class PoleTensor:
    """The nine EM3D response-tensor entries for one pole contribution.

    Role:
        Carries p11..p33 as named values so matrix assembly can stay separate
        from the mathematical formula block.

    Formula:
        The tensor is ordered as
            [[p11, p12, p13],
             [p21, p22, p23],
             [p31, p32, p33]].
        These entries are the unweighted response terms. The caller multiplies
        them by the species/pole prefactor when adding them to b_ij arrays.

    Units:
        Same normalized unit system as the input scalars. The tensor is not
        dimensionless in isolation; dimensions are completed by the common pole
        prefactor from the dispersion matrix assembly.

    Branch assumptions:
        ``pij`` values are not assumed symmetric. Drift, collisions, and the
        J-pole expansion make p12 != p21 and p13 != p31 in general.

    Reference:
        MATLAB ``bo_em3d_matrix.m`` p11snj..p33snj assignments.
    """

    p11: complex
    p12: complex
    p13: complex
    p21: complex
    p22: complex
    p23: complex
    p31: complex
    p32: complex
    p33: complex

    def scaled(self, factor: complex) -> PoleTensor:
        """Return the tensor multiplied by a common pole prefactor.

        Role:
            Applies the scalar weight rsab * wps^2 * bj / c_nj outside the
            formula block so the tensor formulas remain readable and testable.

        Formula:
            scaled(P)_ab = factor * P_ab for each a,b in {1,2,3}.

        Units:
            ``factor`` supplies the species plasma-frequency and pole-denominator
            units required by matrix assembly.

        Branch assumptions:
            The same factor applies to all nine entries for one
            species/branch/harmonic/pole contribution.

        Reference:
            MATLAB ``tmp * p11snj`` through ``tmp * p33snj`` assignments.
        """
        return PoleTensor(*(factor * value for value in self.as_tuple()))

    def as_tuple(self) -> tuple[complex, complex, complex, complex, complex, complex, complex, complex, complex]:
        """Return tensor entries in legacy b11,b12,...,b33 order.

        Role:
            Gives existing assembly code a stable positional bridge while the
            internals move from MATLAB-style arrays to named formula objects.

        Formula:
            (p11, p12, p13, p21, p22, p23, p31, p32, p33).

        Units:
            Values are returned unchanged.

        Branch assumptions:
            The ordering matches existing ``b11snj`` through ``b33snj`` arrays.

        Reference:
            Current Python port of ``bo_em3d_matrix.m``.
        """
        return (
            self.p11,
            self.p12,
            self.p13,
            self.p21,
            self.p22,
            self.p23,
            self.p31,
            self.p32,
            self.p33,
        )


@dataclass(frozen=True)
class ResponseTensorArrays:
    """Legacy array storage for many pole/species response tensors.

    Role:
        Groups the nine b11,b12,...,b33 arrays behind named tensor operations so
        matrix assembly can move away from parallel-array boilerplate while
        keeping its current row/column layout.

    Formula:
        For each index m, the stored tensor is
            [[b11[m], b12[m], b13[m]],
             [b21[m], b22[m], b23[m]],
             [b31[m], b32[m], b33[m]]].

    Units:
        Stored values have the same units as the scaled ``PoleTensor`` entries.

    Branch assumptions:
        This is a transitional adapter. It intentionally preserves the legacy
        array order used by ``bo_em3d_matrix.m``.

    Reference:
        Current EM3D matrix assembly arrays in ``bo.solvers.em3d``.
    """

    b11: np.ndarray
    b12: np.ndarray
    b13: np.ndarray
    b21: np.ndarray
    b22: np.ndarray
    b23: np.ndarray
    b31: np.ndarray
    b32: np.ndarray
    b33: np.ndarray

    @classmethod
    def zeros(cls, size: int) -> ResponseTensorArrays:
        """Create zero-filled complex response arrays.

        Role:
            Allocates the grouped replacement for the legacy parallel arrays.

        Formula:
            b_ab[m] = 0 for all tensor entries ab and indices m.

        Units:
            Values are initialized as complex zeros without units.

        Branch assumptions:
            ``size`` is either SNJ for pole responses or S for species sums.

        Reference:
            Legacy ``np.zeros(..., dtype=complex)`` allocations in EM3D.
        """
        arrays = [np.zeros(size, dtype=complex) for _ in range(9)]
        return cls(*arrays)

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return arrays in legacy b11,b12,...,b33 order.

        Role:
            Supports compatibility calls that still expect positional arrays.

        Formula:
            (b11, b12, b13, b21, b22, b23, b31, b32, b33).

        Units:
            Arrays are returned unchanged.

        Branch assumptions:
            Ordering matches the current matrix assembly code.

        Reference:
            Transitional adapter for ``bo.solvers.em3d``.
        """
        return (
            self.b11,
            self.b12,
            self.b13,
            self.b21,
            self.b22,
            self.b23,
            self.b31,
            self.b32,
            self.b33,
        )

    def at(self, index: int) -> PoleTensor:
        """Return the tensor stored at one index.

        Role:
            Converts one legacy parallel-array slice into a named tensor.

        Formula:
            P(index)_ab = b_ab[index].

        Units:
            Values are returned unchanged.

        Branch assumptions:
            ``index`` is a valid pole/species index for all arrays.

        Reference:
            Current b11snj[idx]...b33snj[idx] reads in EM3D assembly.
        """
        return PoleTensor(*(array[index] for array in self.as_tuple()))

    def set(self, index: int, tensor: PoleTensor) -> None:
        """Store a tensor at one index.

        Role:
            Replaces nine repeated assignments in the unmagnetized branch.

        Formula:
            b_ab[index] = P_ab.

        Units:
            Values are copied without conversion.

        Branch assumptions:
            Use when a pole contribution should overwrite the current value.

        Reference:
            Legacy ``b11snj[snj] = ...`` assignments.
        """
        for array, value in zip(self.as_tuple(), tensor.as_tuple()):
            array[index] = value

    def add(self, index: int, tensor: PoleTensor) -> None:
        """Add a tensor to one index.

        Role:
            Replaces nine repeated ``+=`` assignments in the magnetized branch.

        Formula:
            b_ab[index] <- b_ab[index] + P_ab.

        Units:
            Values are added without conversion.

        Branch assumptions:
            Use when multiple loss-cone branches contribute to one pole.

        Reference:
            Legacy ``b11snj[snj] += ...`` assignments.
        """
        for array, value in zip(self.as_tuple(), tensor.as_tuple()):
            array[index] += value

    def subtract(self, index: int, tensor: PoleTensor) -> None:
        """Subtract a tensor from one index.

        Role:
            Replaces repeated species-sum updates ``bijs[s] -= bijsnj[snj]``.

        Formula:
            b_ab[index] <- b_ab[index] - P_ab.

        Units:
            Values are subtracted without conversion.

        Branch assumptions:
            Use for species-level response accumulation.

        Reference:
            Current species sum updates in EM3D assembly.
        """
        for array, value in zip(self.as_tuple(), tensor.as_tuple()):
            array[index] -= value


def bessel_harmonic_coefficients(
    n: int,
    as_value: float,
    normalization: float,
) -> HarmonicCoefficients:
    """Compute magnetized harmonic coefficients for the zero-ring branch.

    Role:
        Evaluates A_n, B_n, and C_n from scaled modified Bessel functions when
        ring drift is zero. The zero-ring correction coefficients equal the
        main coefficients in this branch.

    Formula:
        Let x = as_value^2 / 2 and scale = 4 / normalization.
        Define
            Gamma_n = I_n(x) exp(-|x|)
            Gamma'_n = [I_{n+1}(x) + I_{n-1}(x) - 2 I_n(x)] exp(-|x|) / 2.
        Then
            A_n = scale * Gamma_n / 2
            B_n = scale * Gamma'_n * as_value / 4
            C_n = scale * [Gamma_n * n^2 / (4*x) - Gamma'_n * x / 2].
        The zero-ring values are A_n0=A_n, B_n0=B_n, C_n0=C_n.

    Units:
        ``as_value`` is the dimensionless perpendicular argument
        kx*rho*sqrt(2). ``normalization`` is the branch normalization A_s.

    Branch assumptions:
        Use only when ring drift is exactly zero. For nonzero ring drift, call
        ``integral_harmonic_coefficients``.

    Reference:
        MATLAB ``bo_em3d_matrix.m`` Bessel coefficient branch.
    """
    x = 0.5 * as_value**2
    if x == 0.0:
        if n == 0:
            scale = 4.0 / normalization
            An = scale / 2.0
            return HarmonicCoefficients(An=An, Bn=0.0, Cn=0.0, An0=An, Bn0=0.0, Cn0=0.0)
        return HarmonicCoefficients(An=0.0, Bn=0.0, Cn=0.0, An0=0.0, Bn0=0.0, Cn0=0.0)
    gamma_n = besseli(n, x) * np.exp(-abs(x))
    gamma_prime_n = (
        besseli(n + 1, x) + besseli(n - 1, x) - 2.0 * besseli(n, x)
    ) * np.exp(-abs(x)) / 2.0
    scale = 4.0 / normalization
    An = scale * gamma_n / 2.0
    Bn = scale * gamma_prime_n * as_value / 4.0
    Cn = scale * (gamma_n * n**2 / x / 4.0 - gamma_prime_n * x / 2.0)
    return HarmonicCoefficients(An=An, Bn=Bn, Cn=Cn, An0=An, Bn0=Bn, Cn0=Cn)


def integral_harmonic_coefficients(
    n: int,
    as_value: float,
    ring_center: float,
    normalization: float,
) -> HarmonicCoefficients:
    """Compute magnetized harmonic coefficients for a ring-beam branch.

    Role:
        Evaluates A_n, B_n, C_n and their zero-ring correction variants using
        the same one-dimensional quadrature functions as the MATLAB port.

    Formula:
        With scale = 4 / normalization and b = ring_center:
            A_n  = scale * funAn(n, as_value, b, b)
            B_n  = scale * funBn(n, as_value, b, b)
            C_n  = scale * funCn(n, as_value, b, b)
            A_n0 = scale * funAn(n, as_value, b, 0)
            B_n0 = scale * funBn(n, as_value, b, 0)
            C_n0 = scale * funCn(n, as_value, b, 0).

    Units:
        ``as_value`` is dimensionless. ``ring_center`` is the normalized ring
        center used by the BO quadrature. ``normalization`` is A_s.

    Branch assumptions:
        Use when ring drift is nonzero. The quadrature path is not JAX
        differentiable; JAX callers may treat these values as constants.

    Reference:
        MATLAB ``funAn.m``, ``funBn.m``, ``funCn.m`` and Python
        ``bo.utils.integrals``.
    """
    a = np.atleast_1d(as_value)
    scale = 4.0 / normalization
    return HarmonicCoefficients(
        An=scale * funAn(n, a, ring_center, ring_center)[0],
        Bn=scale * funBn(n, a, ring_center, ring_center)[0],
        Cn=scale * funCn(n, a, ring_center, ring_center)[0],
        An0=scale * funAn(n, a, ring_center, 0.0)[0],
        Bn0=scale * funBn(n, a, ring_center, 0.0)[0],
        Cn0=scale * funCn(n, a, ring_center, 0.0)[0],
    )


def magnetized_pole_tensor(inputs: MagnetizedPoleInputs) -> PoleTensor:
    """Compute p11..p33 for one magnetized EM3D pole contribution.

    Role:
        Evaluates the magnetized kinetic susceptibility block for one species
        branch, cyclotron harmonic n, and J-pole index j. This is the dense
        mathematical core that used to be embedded directly in matrix assembly.

    Formula:
        Let
            Omega = inputs.wcs
            q = n * Omega / kx
            zeta = inputs.pole
            nu = inputs.collision_frequency
            u = (ux, uy, uz)
            vtp = inputs.vt_perp
            vtz = inputs.vt_parallel
            A = An, B = Bn, C = Cn
            A0 = An0, B0 = Bn0, C0 = Cn0.

        The returned tensor entries are:
            p11 = (q + ux) * [
                q * (n*Omega + kx*ux - i*nu) * A / vtp^2
                + A0 * (q + ux) * kz*zeta / vtz
            ]

            p12 = (q + ux) * [
                uy * (n*Omega*A/vtp^2 + A0*kz*zeta/vtz)
                + i * ((n*Omega - i*nu)*B/vtp + B0*vtp*kz*zeta/vtz)
            ]

            p21 = q * (n*Omega + kx*ux - i*nu)
                * (-i*vtp*B + uy*A) / vtp^2
                + (q + ux) * (-i*vtp*B0 + uy*A0) * kz*zeta / vtz

            p22 = uy*n*Omega*(-i*vtp*B + uy*A)/vtp^2
                + uy*(-i*vtp*B0 + uy*A0)*kz*zeta/vtz
                + (n*Omega - i*nu)*(C + i*uy*B/vtp)
                + vtp*(vtp*C0 + i*uy*B0)*kz*zeta/vtz

            p13 = (q + ux) * [
                n*Omega*(zeta*vtz + uz)*A/vtp^2
                + A0*(kz*zeta^2 + (kz*uz - i*nu)*zeta/vtz)
            ]

            p31 = q*(n*Omega + kx*ux - i*nu)*(zeta*vtz + uz)*A/vtp^2
                + A0*(q + ux)*(zeta + uz/vtz)*kz*zeta

            p23 = (uy*A - i*vtp*B)*(zeta*vtz + uz)*n*Omega/vtp^2
                + (uy*A0 - i*vtp*B0)
                  *(kz*zeta + (kz*uz - i*nu)/vtz) * zeta

            p32 = uy*(n*Omega*A*zeta*vtz/vtp^2 + A0*kz*zeta^2)
                + uy*uz*(n*Omega*A/vtp^2 + A0*kz*zeta/vtz)
                + i*((n*Omega - i*nu)*B*vtz/vtp + B0*kz*vtp*zeta)
                  *(zeta + uz/vtz)

            p33 = [
                n*Omega*(vtz^2*zeta + vtz*uz)*A/vtp^2
                + A0*zeta*(zeta*kz*vtz + kz*uz - i*nu)
            ] * (zeta + uz/vtz)

    Units:
        All inputs are in the selected BO unit system. No SI conversion or
        normalization occurs here.

    Branch assumptions:
        The caller has already selected the sign-adjusted pole ``zeta`` for
        negative kz, and has already chosen Bessel/integral harmonic
        coefficients for the current branch.

    Reference:
        MATLAB ``bo_em3d_matrix.m`` magnetized-species p11snj..p33snj block.
    """
    n_omega = inputs.n * inputs.wcs
    q = n_omega / inputs.kx
    q_plus_ux = q + inputs.drift_x
    pole = inputs.pole
    vt_perp2 = inputs.vt_perp**2

    # p11 maps Ex -> Jx. It contains the perpendicular cyclotron response
    # q*(n*Omega + kx*ux - i*nu)*An/vtp^2 plus the zero-ring branch correction
    # An0*(q+ux)*kz*zeta/vtz. The leading (q+ux) converts the harmonic velocity
    # response into x-directed current.
    p11 = q_plus_ux * (
        q * (n_omega + inputs.kx * inputs.drift_x - 1j * inputs.collision_frequency)
        * inputs.An
        / vt_perp2
        + inputs.An0 * q_plus_ux * inputs.kz * pole / inputs.vt_parallel
    )

    # p12 maps Ey -> Jx. The first term is y-drift coupling to the An response:
    # uy*(n*Omega*An/vtp^2 + An0*kz*zeta/vtz). The imaginary term is the
    # gyrotropic Bn contribution and its zero-ring correction Bn0.
    p12 = q_plus_ux * (
        inputs.drift_y
        * (n_omega * inputs.An / vt_perp2 + inputs.An0 * inputs.kz * pole / inputs.vt_parallel)
        + 1j
        * (
            (n_omega - 1j * inputs.collision_frequency) * inputs.Bn / inputs.vt_perp
            + inputs.Bn0 * inputs.vt_perp / inputs.vt_parallel * inputs.kz * pole
        )
    )

    # p21 maps Ex -> Jy. It is the y-current counterpart to p12, but it is not
    # symmetric because the x response starts from q while the zero-ring term
    # starts from q+ux:
    # q*(n*Omega+kx*ux-i*nu)*(-i*vtp*Bn+uy*An)/vtp^2
    # + (q+ux)*(-i*vtp*Bn0+uy*An0)*kz*zeta/vtz.
    p21 = (
        q
        * (n_omega + inputs.kx * inputs.drift_x - 1j * inputs.collision_frequency)
        * (-1j * inputs.vt_perp * inputs.Bn + inputs.drift_y * inputs.An)
        / vt_perp2
        + q_plus_ux
        / inputs.vt_parallel
        * (-1j * inputs.vt_perp * inputs.Bn0 + inputs.drift_y * inputs.An0)
        * inputs.kz
        * pole
    )

    # p22 maps Ey -> Jy. It combines y-drift coupling, gyrotropic Cn response,
    # collisional damping, and the zero-ring Cn0/Bn0 correction:
    # uy*nOmega*(-i*vtp*Bn+uy*An)/vtp^2
    # + uy*(-i*vtp*Bn0+uy*An0)*kz*zeta/vtz
    # + (nOmega-i*nu)*(Cn+i*uy*Bn/vtp)
    # + vtp*(vtp*Cn0+i*uy*Bn0)*kz*zeta/vtz.
    p22 = (
        inputs.drift_y
        * n_omega
        * (-1j * inputs.vt_perp * inputs.Bn + inputs.drift_y * inputs.An)
        / vt_perp2
        + inputs.drift_y
        * (-1j * inputs.vt_perp * inputs.Bn0 + inputs.drift_y * inputs.An0)
        / inputs.vt_parallel
        * inputs.kz
        * pole
        + (n_omega - 1j * inputs.collision_frequency)
        * (inputs.Cn + 1j * inputs.drift_y * inputs.Bn / inputs.vt_perp)
        + inputs.vt_perp
        / inputs.vt_parallel
        * (inputs.vt_perp * inputs.Cn0 + 1j * inputs.drift_y * inputs.Bn0)
        * inputs.kz
        * pole
    )

    # p13 maps Ez -> Jx. It couples x current to parallel velocity through
    # zeta*vtz+uz:
    # (q+ux)*[nOmega*(zeta*vtz+uz)*An/vtp^2
    # + An0*(kz*zeta^2 + (kz*uz-i*nu)*zeta/vtz)].
    p13 = q_plus_ux * (
        n_omega * (pole * inputs.vt_parallel + inputs.drift_z) * inputs.An / vt_perp2
        + inputs.An0
        * (
            inputs.kz * pole**2
            + (inputs.kz * inputs.drift_z - 1j * inputs.collision_frequency)
            / inputs.vt_parallel
            * pole
        )
    )

    # p31 maps Ex -> Jz. It is the parallel-current counterpart to p13:
    # q*(nOmega+kx*ux-i*nu)*(zeta*vtz+uz)*An/vtp^2
    # + An0*(q+ux)*(zeta+uz/vtz)*kz*zeta.
    p31 = (
        q
        * (n_omega + inputs.kx * inputs.drift_x - 1j * inputs.collision_frequency)
        * (pole * inputs.vt_parallel + inputs.drift_z)
        * inputs.An
        / vt_perp2
        + inputs.An0
        * q_plus_ux
        * (pole + inputs.drift_z / inputs.vt_parallel)
        * inputs.kz
        * pole
    )

    # p23 maps Ez -> Jy. It combines gyrotropic y response with parallel
    # streaming:
    # (uy*An-i*vtp*Bn)*(zeta*vtz+uz)*nOmega/vtp^2
    # + (uy*An0-i*vtp*Bn0)*(kz*zeta+(kz*uz-i*nu)/vtz)*zeta.
    p23 = (
        (inputs.drift_y * inputs.An - 1j * inputs.vt_perp * inputs.Bn)
        * (pole * inputs.vt_parallel + inputs.drift_z)
        * n_omega
        / vt_perp2
        + (inputs.drift_y * inputs.An0 - 1j * inputs.vt_perp * inputs.Bn0)
        * (
            inputs.kz * pole
            + (inputs.kz * inputs.drift_z - 1j * inputs.collision_frequency)
            / inputs.vt_parallel
        )
        * pole
    )

    # p32 maps Ey -> Jz. The first two terms are y-drift coupling to parallel
    # streaming; the final term is the Bn/Bn0 gyrotropic correction:
    # uy*(nOmega*An*zeta*vtz/vtp^2 + An0*kz*zeta^2)
    # + uy*uz*(nOmega*An/vtp^2 + An0*kz*zeta/vtz)
    # + i*((nOmega-i*nu)*Bn*vtz/vtp + Bn0*kz*vtp*zeta)*(zeta+uz/vtz).
    p32 = (
        inputs.drift_y
        * (n_omega * inputs.An * pole * inputs.vt_parallel / vt_perp2 + inputs.An0 * inputs.kz * pole**2)
        + inputs.drift_y
        * inputs.drift_z
        * (n_omega * inputs.An / vt_perp2 + inputs.An0 * inputs.kz * pole / inputs.vt_parallel)
        + 1j
        * (
            (n_omega - 1j * inputs.collision_frequency)
            * inputs.Bn
            * inputs.vt_parallel
            / inputs.vt_perp
            + inputs.Bn0 * inputs.kz * inputs.vt_perp * pole
        )
        * (pole + inputs.drift_z / inputs.vt_parallel)
    )

    # p33 maps Ez -> Jz. It is the parallel response:
    # [nOmega*(vtz^2*zeta+vtz*uz)*An/vtp^2
    # + An0*zeta*(zeta*kz*vtz + kz*uz - i*nu)]*(zeta+uz/vtz).
    p33 = (
        (
            n_omega
            * (inputs.vt_parallel**2 * pole + inputs.vt_parallel * inputs.drift_z)
            * inputs.An
            / vt_perp2
            + inputs.An0
            * pole
            * (
                pole * inputs.kz * inputs.vt_parallel
                + (inputs.kz * inputs.drift_z - 1j * inputs.collision_frequency)
            )
        )
        * (pole + inputs.drift_z / inputs.vt_parallel)
    )

    return PoleTensor(
        p11=p11,
        p12=p12,
        p13=p13,
        p21=p21,
        p22=p22,
        p23=p23,
        p31=p31,
        p32=p32,
        p33=p33,
    )


def unmagnetized_pole_tensor(inputs: UnmagnetizedPoleInputs) -> PoleTensor:
    """Compute p11..p33 for one unmagnetized EM3D pole contribution.

    Role:
        Evaluates the unmagnetized kinetic susceptibility block for one
        species, loss-cone branch, and J-pole index. This isolates the dense
        p_ab formula from matrix assembly and backend branching.

    Formula:
        Let
            zeta = inputs.pole
            nu = inputs.collision_frequency
            lambda = inputs.temperature_ratio
            ux, uy, uz = drift components
            vtp = inputs.vt_perp
            vtz = inputs.vt_parallel
            K^2 = kx^2 + kz^2
            kv^2 = (kx*vtp)^2 + (kz*vtz)^2.

        The returned tensor entries are:
            p11 =
                -i*nu*((kx*vtp)^2*zeta^2 + kx*ux*kv*zeta
                       + 1/2*(kz*vtz)^2)/kv^2
                + (k*kx*vtp^2)^2*zeta^3/kv^3
                + 2*k^2*kx*vtp^2*ux*zeta^2/kv^2
                + [1/2*vtp^2*k^2*kz^2*vtz^2/kv^3
                   + k^2*ux^2/kv
                   + (lambda-1)*kx^2*kz^2*vtp^4/kv^3] * zeta
                + (lambda-1)*kx*kz^2*vtp^2*ux/kv^2

            p12 = uy*(k^2*kx*vtp^2*zeta^2 + k^2*ux*kv*zeta
                      + 1/2*(lambda-1)*kx*kz^2*vtp^2)/kv^2

            p21 = uy*(-i*nu*kx*kv*zeta + k^2*kx*vtp^2*zeta^2
                      + k^2*ux*kv*zeta
                      + 1/2*(lambda-1)*kx*kz^2*vtp^2)/kv^2

            p22 = -1/2*i*nu + (1/2*vtp^2 + uy^2)*k^2*zeta/kv

            p13 =
                -i*nu*kz*(kx*vtp^2*zeta^2 + ux*kv*zeta
                          - 1/2*kx*vtp^2)/kv^2
                + k^2*kx*kz*vtz^2*vtp^2*zeta^3/kv^3
                + k^2*(kx*vtp^2*uz + kz*vtz^2*ux)*zeta^2/kv^2
                + [k^2*ux*uz*kv^2 - 1/2*k^2*kx*kz*vtz^2*vtp^2
                   - 1/2*(lambda-1)*(kx^2*vtp^2-kz^2*vtz^2)
                     *kx*kz*vtp^2] * zeta/kv^3
                + 1/2*(lambda-1)*kx*kz*vtp^2*(kz*uz-kx*ux)/kv^2

            p31 has the same non-collisional terms as p13, but its collisional
            term starts from kx*(kz*vtz^2*zeta^2 + uz*kv*zeta
            - 1/2*kz*vtz^2)/kv^2.

            p23 = uy*(-i*nu*kz*zeta/kv + k^2*kz*vtz^2*zeta^2
                      + k^2*uz*kv*zeta
                      - 1/2*(lambda-1)*kx^2*kz*vtp^2)/kv^2

            p32 = uy*(k^2*kz*vtz^2*zeta^2 + k^2*uz*kv*zeta
                      - 1/2*(lambda-1)*kx^2*kz*vtp^2)/kv^2

            p33 =
                -i*nu*(kz^2*vtz^2*zeta^2 + kz*uz*kv*zeta
                       + 1/2*kx^2*vtp^2)/kv^2
                + k^2*kz^2*vtz^4*zeta^3/kv^3
                + 2*k^2*kz*vtz^2*uz*zeta^2/kv^2
                + [k^2*uz^2*kv^2 + 1/2*k^2*kx^2*vtz^2*vtp^2
                   - (lambda-1)*kx^2*kz^2*vtz^2*vtp^2] * zeta/kv^3
                - (lambda-1)*kx^2*kz*vtp^2*uz/kv^2

    Units:
        All values are in the active BO unit system. No conversion or
        normalization occurs inside this function.

    Branch assumptions:
        The caller has already selected the loss-cone branch and J-pole
        coefficient. The common pole prefactor is applied outside this function.

    Reference:
        MATLAB ``bo_em3d_matrix.m`` unmagnetized-species p11snj..p33snj block.
    """
    zeta = inputs.pole
    zeta2 = zeta**2
    zeta3 = zeta**3
    k2 = inputs.k**2
    kx2 = inputs.kx**2
    kz2 = inputs.kz**2
    vtp2 = inputs.vt_perp**2
    vtz2 = inputs.vt_parallel**2
    anisotropy = inputs.temperature_ratio - 1.0

    # p11 maps Ex -> Jx. It contains collisional damping, cubic/linear J-pole
    # terms in zeta, x-drift coupling, and the anisotropic temperature
    # correction (lambda-1)*kx*kz^2*vtp^2*ux/kv^2.
    p11 = (
        -1j
        * inputs.collision_frequency
        * (
            (inputs.kx * inputs.vt_perp) ** 2 * zeta2
            + inputs.kx * inputs.drift_x * inputs.kv * zeta
            + 0.5 * (inputs.kz * inputs.vt_parallel) ** 2
        )
        / inputs.kv2
        + (inputs.k * inputs.kx * vtp2) ** 2 / inputs.kv**3 * zeta3
        + 2.0 * k2 * inputs.kx * vtp2 / inputs.kv2 * inputs.drift_x * zeta2
        + (
            0.5 * vtp2 * k2 * kz2 * vtz2 / inputs.kv**3
            + k2 * inputs.drift_x**2 / inputs.kv
            + anisotropy * kx2 * kz2 * inputs.vt_perp**4 / inputs.kv**3
        )
        * zeta
        + anisotropy * inputs.kx * kz2 / inputs.kv2 * vtp2 * inputs.drift_x
    )

    # p12 maps Ey -> Jx. Formula:
    # uy*(k^2*kx*vtp^2*zeta^2 + k^2*ux*kv*zeta
    # + 0.5*(lambda-1)*kx*kz^2*vtp^2)/kv^2.
    p12 = (
        inputs.drift_y
        * (
            k2 * inputs.kx * vtp2 * zeta2
            + k2 * inputs.drift_x * inputs.kv * zeta
            + 0.5 * anisotropy * inputs.kx * kz2 * vtp2
        )
        / inputs.kv2
    )

    # p21 maps Ex -> Jy. It is p12 plus a collisional term:
    # uy*(-i*nu*kx*kv*zeta + k^2*kx*vtp^2*zeta^2
    # + k^2*ux*kv*zeta + 0.5*(lambda-1)*kx*kz^2*vtp^2)/kv^2.
    p21 = (
        inputs.drift_y
        * (
            -1j * inputs.collision_frequency * inputs.kx * inputs.kv * zeta
            + k2 * inputs.kx * vtp2 * zeta2
            + k2 * inputs.drift_x * inputs.kv * zeta
            + 0.5 * anisotropy * inputs.kx * kz2 * vtp2
        )
        / inputs.kv2
    )

    # p22 maps Ey -> Jy. Formula:
    # -0.5*i*nu + (0.5*vtp^2 + uy^2)*k^2*zeta/kv.
    p22 = -0.5 * 1j * inputs.collision_frequency + (
        0.5 * vtp2 + inputs.drift_y**2
    ) * k2 / inputs.kv * zeta

    # p13 maps Ez -> Jx. It couples x current to parallel electric response:
    # collisional kz term + cubic zeta thermal term + drift cross term
    # + anisotropic temperature correction.
    p13 = (
        -1j
        * inputs.collision_frequency
        * inputs.kz
        * (
            inputs.kx * vtp2 * zeta2
            + inputs.drift_x * inputs.kv * zeta
            - 0.5 * inputs.kx * vtp2
        )
        / inputs.kv2
        + k2 * inputs.kx * inputs.kz * vtz2 * vtp2 / inputs.kv**3 * zeta3
        + k2
        * (inputs.kx * vtp2 * inputs.drift_z + inputs.kz * vtz2 * inputs.drift_x)
        / inputs.kv2
        * zeta2
        + (
            k2 * inputs.drift_x * inputs.drift_z * inputs.kv2
            - 0.5 * k2 * inputs.kx * inputs.kz * vtz2 * vtp2
            - 0.5
            * anisotropy
            * (kx2 * vtp2 - kz2 * vtz2)
            * inputs.kx
            * inputs.kz
            * vtp2
        )
        / inputs.kv**3
        * zeta
        + 0.5
        * anisotropy
        * inputs.kx
        * inputs.kz
        * vtp2
        * (inputs.kz * inputs.drift_z - inputs.kx * inputs.drift_x)
        / inputs.kv2
    )

    # p31 maps Ex -> Jz. It shares p13's non-collisional terms but uses the
    # z-current collisional factor:
    # -i*nu*kx*(kz*vtz^2*zeta^2 + uz*kv*zeta - 0.5*kz*vtz^2)/kv^2.
    p31 = (
        -1j
        * inputs.collision_frequency
        * inputs.kx
        * (
            inputs.kz * vtz2 * zeta2
            + inputs.drift_z * inputs.kv * zeta
            - 0.5 * inputs.kz * vtz2
        )
        / inputs.kv2
        + k2 * inputs.kx * inputs.kz * vtz2 * vtp2 / inputs.kv**3 * zeta3
        + k2
        * (inputs.kx * vtp2 * inputs.drift_z + inputs.kz * vtz2 * inputs.drift_x)
        / inputs.kv2
        * zeta2
        + (
            k2 * inputs.drift_x * inputs.drift_z * inputs.kv2
            - 0.5 * k2 * inputs.kx * inputs.kz * vtz2 * vtp2
            - 0.5
            * anisotropy
            * (kx2 * vtp2 - kz2 * vtz2)
            * inputs.kx
            * inputs.kz
            * vtp2
        )
        / inputs.kv**3
        * zeta
        + 0.5
        * anisotropy
        * inputs.kx
        * inputs.kz
        * vtp2
        * (inputs.kz * inputs.drift_z - inputs.kx * inputs.drift_x)
        / inputs.kv2
    )

    # p23 maps Ez -> Jy. Formula:
    # uy*(-i*nu*kz*zeta/kv + k^2*kz*vtz^2*zeta^2
    # + k^2*uz*kv*zeta - 0.5*(lambda-1)*kx^2*kz*vtp^2)/kv^2.
    p23 = (
        inputs.drift_y
        * (
            -1j * inputs.collision_frequency * inputs.kz / inputs.kv * zeta
            + k2 * inputs.kz * vtz2 * zeta2
            + k2 * inputs.drift_z * inputs.kv * zeta
            - 0.5 * anisotropy * kx2 * inputs.kz * vtp2
        )
        / inputs.kv2
    )

    # p32 maps Ey -> Jz. It is p23 without the collisional contribution:
    # uy*(k^2*kz*vtz^2*zeta^2 + k^2*uz*kv*zeta
    # - 0.5*(lambda-1)*kx^2*kz*vtp^2)/kv^2.
    p32 = (
        inputs.drift_y
        * (
            k2 * inputs.kz * vtz2 * zeta2
            + k2 * inputs.drift_z * inputs.kv * zeta
            - 0.5 * anisotropy * kx2 * inputs.kz * vtp2
        )
        / inputs.kv2
    )

    # p33 maps Ez -> Jz. It contains parallel collisional damping, cubic zeta
    # thermal response, z-drift coupling, and anisotropic temperature correction.
    p33 = (
        -1j
        * inputs.collision_frequency
        * (
            kz2 * vtz2 * zeta2
            + inputs.kz * inputs.drift_z * inputs.kv * zeta
            + 0.5 * kx2 * vtp2
        )
        / inputs.kv2
        + k2 * kz2 * inputs.vt_parallel**4 / inputs.kv**3 * zeta3
        + 2.0 * k2 * inputs.kz * vtz2 * inputs.drift_z / inputs.kv2 * zeta2
        + (
            k2 * inputs.drift_z**2 * inputs.kv2
            + 0.5 * k2 * kx2 * vtz2 * vtp2
            - anisotropy * kx2 * kz2 * vtz2 * vtp2
        )
        / inputs.kv**3
        * zeta
        - anisotropy * kx2 * inputs.kz * vtp2 * inputs.drift_z / inputs.kv2
    )

    return PoleTensor(
        p11=p11,
        p12=p12,
        p13=p13,
        p21=p21,
        p22=p22,
        p23=p23,
        p31=p31,
        p32=p32,
        p33=p33,
    )
