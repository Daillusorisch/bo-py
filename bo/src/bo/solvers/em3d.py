"""EM3D/Darwin sparse matrix builder and formula blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse import eye as speye
from scipy.special import iv as besseli

from bo.utils.integrals import funAn, funBn, funCn
from bo.utils.jpole import get_jpole_coeffs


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

    def as_tuple(
        self,
    ) -> tuple[complex, complex, complex, complex, complex, complex, complex, complex, complex]:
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

    def as_matrix(self):
        """Return tensor entries as the physical 3x3 response block.

        Role:
            Lets matrix assembly insert one response tensor as a block instead
            of manually assigning p11 through p33 one entry at a time.

        Formula:
            P =
                [[p11, p12, p13],
                 [p21, p22, p23],
                 [p31, p32, p33]]
            Rows are the x/y/z velocity or current equations. Columns are the
            Ex/Ey/Ez electric-field components.

        Units:
            Values are returned unchanged.

        Branch assumptions:
            The tensor is not assumed symmetric; row-major order is preserved.

        Reference:
            MATLAB ``bo_em3d_matrix.m`` b11..b33 matrix insertion.
        """
        return np.asarray(
            [
                [self.p11, self.p12, self.p13],
                [self.p21, self.p22, self.p23],
                [self.p31, self.p32, self.p33],
            ],
            dtype=complex,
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

    def as_tuple(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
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
        (besseli(n + 1, x) + besseli(n - 1, x) - 2.0 * besseli(n, x)) * np.exp(-abs(x)) / 2.0
    )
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
        q
        * (n_omega + inputs.kx * inputs.drift_x - 1j * inputs.collision_frequency)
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
        + inputs.An0 * q_plus_ux * (pole + inputs.drift_z / inputs.vt_parallel) * inputs.kz * pole
    )

    # p23 maps Ez -> Jy. It combines gyrotropic y response with parallel
    # streaming:
    # (uy*An-i*vtp*Bn)*(zeta*vtz+uz)*nOmega/vtp^2
    # + (uy*An0-i*vtp*Bn0)*(kz*zeta+(kz*uz-i*nu)/vtz)*zeta.
    p23 = (inputs.drift_y * inputs.An - 1j * inputs.vt_perp * inputs.Bn) * (
        pole * inputs.vt_parallel + inputs.drift_z
    ) * n_omega / vt_perp2 + (inputs.drift_y * inputs.An0 - 1j * inputs.vt_perp * inputs.Bn0) * (
        inputs.kz * pole
        + (inputs.kz * inputs.drift_z - 1j * inputs.collision_frequency) / inputs.vt_parallel
    ) * pole

    # p32 maps Ey -> Jz. The first two terms are y-drift coupling to parallel
    # streaming; the final term is the Bn/Bn0 gyrotropic correction:
    # uy*(nOmega*An*zeta*vtz/vtp^2 + An0*kz*zeta^2)
    # + uy*uz*(nOmega*An/vtp^2 + An0*kz*zeta/vtz)
    # + i*((nOmega-i*nu)*Bn*vtz/vtp + Bn0*kz*vtp*zeta)*(zeta+uz/vtz).
    p32 = (
        inputs.drift_y
        * (
            n_omega * inputs.An * pole * inputs.vt_parallel / vt_perp2
            + inputs.An0 * inputs.kz * pole**2
        )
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
    ) * (pole + inputs.drift_z / inputs.vt_parallel)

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
    p22 = (
        -0.5 * 1j * inputs.collision_frequency
        + (0.5 * vtp2 + inputs.drift_y**2) * k2 / inputs.kv * zeta
    )

    # p13 maps Ez -> Jx. It couples x current to parallel electric response:
    # collisional kz term + cubic zeta thermal term + drift cross term
    # + anisotropic temperature correction.
    p13 = (
        -1j
        * inputs.collision_frequency
        * inputs.kz
        * (inputs.kx * vtp2 * zeta2 + inputs.drift_x * inputs.kv * zeta - 0.5 * inputs.kx * vtp2)
        / inputs.kv2
        + k2 * inputs.kx * inputs.kz * vtz2 * vtp2 / inputs.kv**3 * zeta3
        + k2
        * (inputs.kx * vtp2 * inputs.drift_z + inputs.kz * vtz2 * inputs.drift_x)
        / inputs.kv2
        * zeta2
        + (
            k2 * inputs.drift_x * inputs.drift_z * inputs.kv2
            - 0.5 * k2 * inputs.kx * inputs.kz * vtz2 * vtp2
            - 0.5 * anisotropy * (kx2 * vtp2 - kz2 * vtz2) * inputs.kx * inputs.kz * vtp2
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
        * (inputs.kz * vtz2 * zeta2 + inputs.drift_z * inputs.kv * zeta - 0.5 * inputs.kz * vtz2)
        / inputs.kv2
        + k2 * inputs.kx * inputs.kz * vtz2 * vtp2 / inputs.kv**3 * zeta3
        + k2
        * (inputs.kx * vtp2 * inputs.drift_z + inputs.kz * vtz2 * inputs.drift_x)
        / inputs.kv2
        * zeta2
        + (
            k2 * inputs.drift_x * inputs.drift_z * inputs.kv2
            - 0.5 * k2 * inputs.kx * inputs.kz * vtz2 * vtp2
            - 0.5 * anisotropy * (kx2 * vtp2 - kz2 * vtz2) * inputs.kx * inputs.kz * vtp2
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
        * (kz2 * vtz2 * zeta2 + inputs.kz * inputs.drift_z * inputs.kv * zeta + 0.5 * kx2 * vtp2)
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


class EM3DBackend(Protocol):
    """Numerical backend hooks used by the shared EM3D sparse builder."""

    def sqrt(self, value): ...

    def to_numpy(self, value) -> np.ndarray: ...

    def bessel_coefficients(
        self,
        n: int,
        as_value,
        normalization,
    ) -> HarmonicCoefficients | tuple: ...

    def integral_coefficients(
        self,
        n: int,
        as_value,
        ring_center,
        normalization,
    ) -> HarmonicCoefficients | tuple: ...

    def unmagnetized_pole_tensor(
        self, inputs: UnmagnetizedPoleInputs, weight
    ) -> PoleTensor | tuple: ...

    def magnetized_pole_tensor(
        self, inputs: MagnetizedPoleInputs, weight
    ) -> PoleTensor | tuple: ...


@dataclass(frozen=True)
class NumpyEM3DBackend:
    """NumPy backend hooks for the shared EM3D sparse builder."""

    def sqrt(self, value):
        return np.sqrt(value)

    def to_numpy(self, value):
        return np.asarray(value)

    def bessel_coefficients(self, n: int, as_value, normalization):
        return bessel_harmonic_coefficients(n, float(as_value), float(normalization))

    def integral_coefficients(self, n: int, as_value, ring_center, normalization):
        return integral_harmonic_coefficients(
            n,
            float(as_value),
            float(ring_center),
            float(normalization),
        )

    def unmagnetized_pole_tensor(self, inputs: UnmagnetizedPoleInputs, weight):
        return unmagnetized_pole_tensor(inputs).scaled(weight)

    def magnetized_pole_tensor(self, inputs: MagnetizedPoleInputs, weight):
        return magnetized_pole_tensor(inputs).scaled(weight)


def build_em3d_matrix_with_backend(
    kx: float,
    kz: float,
    plasma,
    *,
    backend: EM3DBackend,
    J: int = 8,
    N_default: int = 3,
    iem: int = 1,
    imethod: int = 1,
) -> tuple:
    """Build the EM3D sparse matrix using shared control flow.

    Role:
        Owns the species, harmonic, pole, response accumulation, and sparse
        assembly flow for EM3D/Darwin. NumPy and JAX sparse paths differ only
        through ``backend`` hooks for scalar formulas.

    Formula:
        Assembles the first-order eigenvalue operator M(kx,kz) and, for Darwin,
        the mass matrix MB. Pole-response tensors P_ab are computed by backend
        hooks and inserted into the same sparse layout.

    Units:
        Inputs are already in the active BO unit system.

    Branch assumptions:
        This builder targets SciPy sparse output. Differentiable dense JAX uses
        a separate assembler until dense and sparse assemblers are unified.
    """
    species_data = plasma.solver_species
    distribution = plasma.distribution_state
    species_count = len(species_data)
    c2 = plasma.units.c2
    bj, cj = get_jpole_coeffs(J)
    bj = backend.to_numpy(bj)
    cj = backend.to_numpy(cj)

    if kx == 0.0:
        kx = 1e-30

    k = backend.sqrt(kx**2 + kz**2)
    k_np = complex(backend.to_numpy(k))

    unmagnetized_species = [s for s in range(species_count) if not species_data[s].magnetized]
    unmagnetized_set = set(unmagnetized_species)

    terms_per_species = np.zeros(species_count, dtype=int)
    harmonic_half_width = np.zeros(species_count, dtype=int)
    for s in range(species_count):
        if s in unmagnetized_set:
            terms_per_species[s] = distribution.nrsab[s]
        else:
            terms_per_species[s] = 2 * N_default + 1
            harmonic_half_width[s] = N_default

    pole_count = int(np.sum(terms_per_species)) * J
    pole_plus_species_count = pole_count + species_count
    field_offset = 3 * pole_plus_species_count
    matrix_size = field_offset + 6

    signed_poles = -cj.copy() if kz < 0 else cj.copy()

    vtpsab = distribution.vtpsab
    rhocsab = distribution.rhocsab
    rsab = distribution.rsab
    Asab = distribution.Asab
    bsab = distribution.bsab
    nrsab = distribution.nrsab

    kvtsab2 = np.zeros((2, species_count))
    kvtsab = np.zeros((2, species_count))
    for s in range(species_count):
        vtzs = species_data[s].thermal_parallel
        kvtsab2[0, s] = (kx * vtpsab[0, s]) ** 2 + (kz * vtzs) ** 2
        kvtsab2[1, s] = (kx * vtpsab[1, s]) ** 2 + (kz * vtzs) ** 2
        kvtsab[0, s] = np.sqrt(kvtsab2[0, s])
        kvtsab[1, s] = np.sqrt(kvtsab2[1, s])

    resonance_frequency = np.zeros(pole_count, dtype=complex)
    pole_response = ResponseTensorArrays.zeros(pole_count)
    species_response = ResponseTensorArrays.zeros(species_count)

    pole_index = 0
    for s in range(species_count):
        species = species_data[s]
        wps2 = species.plasma_frequency**2
        vtzs = species.thermal_parallel
        wcs = species.gyrofrequency
        drift_x = species.drift_x * np.sqrt(species.units_c2)
        drift_y = species.drift_y * np.sqrt(species.units_c2)
        drift_z = species.drift_parallel * np.sqrt(species.units_c2)
        ring_drift = species.ring_drift * np.sqrt(species.units_c2)
        collision_frequency = species.collision_frequency

        if s in unmagnetized_set:
            harmonics = range(1, terms_per_species[s] + 1)
        else:
            half_width = int(harmonic_half_width[s])
            harmonics = range(-half_width, half_width + 1)

        coefficient_cache = {}
        if s not in unmagnetized_set:
            for branch_index in range(nrsab[s]):
                as_value = kx * rhocsab[branch_index, s] * backend.sqrt(2.0)
                ring_center = bsab[branch_index, s]
                normalization = Asab[branch_index, s]
                for harmonic_index, n in enumerate(harmonics):
                    coeffs = _harmonic_coefficients(
                        backend,
                        n,
                        as_value,
                        ring_center,
                        normalization,
                        ring_drift,
                    )
                    coefficient_cache[(branch_index, n)] = coeffs
                    if imethod == 1:
                        _add_magnetized_method_one_correction(
                            species_response,
                            s,
                            n,
                            wcs,
                            kx,
                            vtpsab[branch_index, s],
                            drift_x,
                            drift_y,
                            rsab[branch_index, s],
                            wps2,
                            coeffs,
                        )

        for n in harmonics:
            for pole_index_j in range(J):
                if s in unmagnetized_set:
                    tensor = _unmagnetized_response(
                        backend,
                        s,
                        n,
                        pole_index_j,
                        kx,
                        kz,
                        k_np,
                        species,
                        distribution,
                        vtpsab,
                        rsab,
                        kvtsab2,
                        kvtsab,
                        bj,
                        cj,
                    )
                    resonance_frequency[pole_index] = tensor[0]
                    pole_response.set(pole_index, tensor[1])
                else:
                    resonance_frequency[pole_index] = (
                        signed_poles[pole_index_j] * kz * vtzs
                        + kz * drift_z
                        + kx * drift_x
                        - 1j * collision_frequency
                        + n * wcs
                    )
                    cn_value = resonance_frequency[pole_index]
                    for branch_index in range(nrsab[s]):
                        weight = rsab[branch_index, s] * wps2 * bj[pole_index_j] / cn_value
                        coeffs = coefficient_cache[(branch_index, n)]
                        inputs = MagnetizedPoleInputs(
                            n=n,
                            wcs=wcs,
                            kx=kx,
                            kz=kz,
                            vt_perp=vtpsab[branch_index, s],
                            vt_parallel=vtzs,
                            drift_x=drift_x,
                            drift_y=drift_y,
                            drift_z=drift_z,
                            collision_frequency=collision_frequency,
                            pole=signed_poles[pole_index_j],
                            An=coeffs.An,
                            Bn=coeffs.Bn,
                            Cn=coeffs.Cn,
                            An0=coeffs.An0,
                            Bn0=coeffs.Bn0,
                            Cn0=coeffs.Cn0,
                        )
                        pole_response.add(
                            pole_index,
                            _to_pole_tensor(
                                backend.magnetized_pole_tensor(inputs, weight), backend
                            ),
                        )

                species_response.subtract(s, pole_response.at(pole_index))
                pole_index += 1

    _add_species_diagonal_terms(
        species_response,
        species_data,
        imethod,
        unmagnetized_species,
    )

    matrix = lil_matrix((matrix_size, matrix_size), dtype=complex)
    _assemble_sparse_matrix(
        matrix,
        resonance_frequency,
        pole_response,
        species_response,
        pole_count,
        pole_plus_species_count,
        field_offset,
        species_count,
        kx,
        kz,
        c2,
    )

    mass_matrix = None
    if iem == 2:
        mass_matrix = _build_darwin_mass_matrix(matrix_size, field_offset, kx, kz, k_np)

    return csr_matrix(matrix), mass_matrix


def _harmonic_coefficients(
    backend: EM3DBackend,
    n: int,
    as_value,
    ring_center,
    normalization,
    ring_drift,
) -> HarmonicCoefficients:
    if ring_drift == 0.0:
        raw = backend.bessel_coefficients(n, as_value, normalization)
    else:
        raw = backend.integral_coefficients(n, as_value, ring_center, normalization)
    if isinstance(raw, HarmonicCoefficients):
        return raw
    return HarmonicCoefficients(*(complex(backend.to_numpy(value)) for value in raw))


def _add_magnetized_method_one_correction(
    species_response: ResponseTensorArrays,
    species_index: int,
    n: int,
    wcs: float,
    kx: float,
    vt_perp: float,
    drift_x: float,
    drift_y: float,
    branch_weight: float,
    wps2: float,
    coeffs: HarmonicCoefficients,
) -> None:
    harmonic_frequency = n * wcs
    harmonic_over_kx = harmonic_frequency / kx
    p11 = (harmonic_over_kx + drift_x) * harmonic_over_kx * coeffs.An / vt_perp**2
    p22 = coeffs.Cn + 1j * drift_y * coeffs.Bn / vt_perp
    p33 = coeffs.An0 / 2.0
    species_response.b11[species_index] -= branch_weight * wps2 * p11
    species_response.b22[species_index] -= branch_weight * wps2 * p22
    species_response.b33[species_index] -= branch_weight * wps2 * p33


def _unmagnetized_response(
    backend: EM3DBackend,
    species_index: int,
    harmonic: int,
    pole_index: int,
    kx: float,
    kz: float,
    k: complex,
    species,
    distribution,
    vtpsab,
    rsab,
    kvtsab2,
    kvtsab,
    bj,
    cj,
) -> tuple[complex, PoleTensor]:
    branch_index = harmonic - 1
    kv2 = kvtsab2[branch_index, species_index]
    kv = kvtsab[branch_index, species_index]
    drift_x = species.drift_x * np.sqrt(species.units_c2)
    drift_y = species.drift_y * np.sqrt(species.units_c2)
    drift_z = species.drift_parallel * np.sqrt(species.units_c2)
    collision_frequency = species.collision_frequency
    resonance = cj[pole_index] * kv + kz * drift_z + kx * drift_x - 1j * collision_frequency
    weight = (
        rsab[branch_index, species_index] * species.plasma_frequency**2 * 2.0 * bj[pole_index] / resonance
    )
    inputs = UnmagnetizedPoleInputs(
        kx=kx,
        kz=kz,
        k=k,
        kv2=kv2,
        kv=kv,
        vt_perp=vtpsab[branch_index, species_index],
        vt_parallel=species.thermal_parallel,
        drift_x=drift_x,
        drift_y=drift_y,
        drift_z=drift_z,
        collision_frequency=collision_frequency,
        pole=cj[pole_index],
        temperature_ratio=distribution.lmdTab[branch_index, species_index],
    )
    return resonance, _to_pole_tensor(backend.unmagnetized_pole_tensor(inputs, weight), backend)


def _to_pole_tensor(raw, backend: EM3DBackend) -> PoleTensor:
    if isinstance(raw, PoleTensor):
        return raw
    return PoleTensor(*(complex(backend.to_numpy(value)) for value in raw))


def _add_species_diagonal_terms(
    species_response: ResponseTensorArrays,
    species_data,
    imethod: int,
    unmagnetized_species: list[int],
) -> None:
    if imethod == 0:
        species_indices = range(len(species_data))
    else:
        species_indices = unmagnetized_species
    for s in species_indices:
        wps2 = species_data[s].plasma_frequency**2
        species_response.b11[s] -= wps2
        species_response.b22[s] -= wps2
        species_response.b33[s] -= wps2


def _assemble_sparse_matrix(
    matrix,
    resonance_frequency,
    pole_response: ResponseTensorArrays,
    species_response: ResponseTensorArrays,
    pole_count: int,
    pole_plus_species_count: int,
    field_offset: int,
    species_count: int,
    kx: float,
    kz: float,
    c2: float,
) -> None:
    electric_cols = (field_offset, field_offset + 1, field_offset + 2)
    for idx in range(pole_count):
        rows = (idx, idx + pole_plus_species_count, idx + 2 * pole_plus_species_count)
        matrix[rows, rows] = resonance_frequency[idx]
        _set_response_block(matrix, rows, electric_cols, pole_response.at(idx))

    for idx in range(pole_plus_species_count):
        matrix[field_offset, idx] = -1.0
        matrix[field_offset + 1, pole_plus_species_count + idx] = -1.0
        matrix[field_offset + 2, 2 * pole_plus_species_count + idx] = -1.0

    for s in range(species_count):
        rows = (
            pole_count + s,
            pole_plus_species_count + pole_count + s,
            2 * pole_plus_species_count + pole_count + s,
        )
        _set_response_block(matrix, rows, electric_cols, species_response.at(s))

    b_x, b_y, b_z = field_offset + 3, field_offset + 4, field_offset + 5
    matrix[field_offset, b_y] = c2 * kz
    matrix[field_offset + 1, b_x] = -c2 * kz
    matrix[field_offset + 1, b_z] = c2 * kx
    matrix[field_offset + 2, b_y] = -c2 * kx
    matrix[b_x, field_offset + 1] = -kz
    matrix[b_y, field_offset] = kz
    matrix[b_y, field_offset + 2] = -kx
    matrix[b_z, field_offset + 1] = kx


def _set_response_block(matrix, rows, cols, tensor: PoleTensor) -> None:
    matrix[np.ix_(rows, cols)] = tensor.as_matrix()


def _build_darwin_mass_matrix(
    matrix_size: int, field_offset: int, kx: float, kz: float, k: complex
):
    mass_matrix = speye(matrix_size, format="lil")
    mass_matrix[field_offset, field_offset] += kx**2 / k**2 - 1.0
    mass_matrix[field_offset + 2, field_offset] += kx * kz / k**2
    mass_matrix[field_offset, field_offset + 2] += kx * kz / k**2
    mass_matrix[field_offset + 2, field_offset + 2] += kz**2 / k**2 - 1.0
    mass_matrix[field_offset + 1, field_offset + 1] -= 1.0
    return csr_matrix(mass_matrix)


def build_em3d_matrix(
    kx: float,
    kz: float,
    plasma,
    J: int = 8,
    N_default: int = 3,
    iem: int = 1,
    imethod: int = 1,
) -> tuple:
    """Build the EM3D/Darwin sparse matrix using the NumPy backend."""
    return build_em3d_matrix_with_backend(
        kx,
        kz,
        plasma,
        backend=NumpyEM3DBackend(),
        J=J,
        N_default=N_default,
        iem=iem,
        imethod=imethod,
    )
