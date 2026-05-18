"""Dense differentiable EM3D matrix using JAX backend arithmetic.

This module owns the WaveK-facing differentiable path: dense JAX matrix
assembly, custom-JVP eigenvalues, and mode/eigenvalue selection.
"""
from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as onp
from scipy.linalg import eig as scipy_dense_eig

from bo.backends.jax_em3d_math import (
    an_bn_cn,
    integral_harmonic_coefficients_as_jax,
)
from bo.core.semantics import EM3DAssemblyMethod, EM3DFormulation
from bo.solvers.em3d import magnetized_pole_tensor_values, unmagnetized_pole_tensor_values
from bo.utils.jpole import get_jpole_coeffs

jax.config.update("jax_enable_x64", True)

ArrayLike = Any


@jax.tree_util.register_pytree_node_class
class _DenseEM3DPlasmaData:
    """JAX pytree representation of fixed-structure derived plasma data."""

    __slots__ = (
        "plasma_frequency",
        "gyrofrequency",
        "thermal_parallel",
        "drift_x",
        "drift_y",
        "drift_parallel",
        "collision_frequency",
        "vtpsab",
        "rhocsab",
        "rsab",
        "Asab",
        "bsab",
        "lmdTab",
        "magnetized",
        "ring_drift_zero",
        "nrsab",
        "c2",
    )

    def __init__(
        self,
        *,
        plasma_frequency: jax.Array,
        gyrofrequency: jax.Array,
        thermal_parallel: jax.Array,
        drift_x: jax.Array,
        drift_y: jax.Array,
        drift_parallel: jax.Array,
        collision_frequency: jax.Array,
        vtpsab: jax.Array,
        rhocsab: jax.Array,
        rsab: jax.Array,
        Asab: jax.Array,
        bsab: jax.Array,
        lmdTab: jax.Array,
        magnetized: tuple[bool, ...],
        ring_drift_zero: tuple[bool, ...],
        nrsab: tuple[int, ...],
        c2: float,
    ) -> None:
        self.plasma_frequency = plasma_frequency
        self.gyrofrequency = gyrofrequency
        self.thermal_parallel = thermal_parallel
        self.drift_x = drift_x
        self.drift_y = drift_y
        self.drift_parallel = drift_parallel
        self.collision_frequency = collision_frequency
        self.vtpsab = vtpsab
        self.rhocsab = rhocsab
        self.rsab = rsab
        self.Asab = Asab
        self.bsab = bsab
        self.lmdTab = lmdTab
        self.magnetized = magnetized
        self.ring_drift_zero = ring_drift_zero
        self.nrsab = nrsab
        self.c2 = c2

    @classmethod
    def from_plasma(cls, plasma: Any) -> _DenseEM3DPlasmaData:
        solver_species = plasma.solver_species
        distribution = plasma.distribution_state
        return cls(
            plasma_frequency=jnp.asarray(
                [sp.plasma_frequency for sp in solver_species],
                dtype=jnp.float64,
            ),
            gyrofrequency=jnp.asarray(
                [sp.gyrofrequency for sp in solver_species],
                dtype=jnp.float64,
            ),
            thermal_parallel=jnp.asarray(
                [sp.thermal_parallel for sp in solver_species],
                dtype=jnp.float64,
            ),
            drift_x=jnp.asarray([sp.drift_x for sp in solver_species], dtype=jnp.float64),
            drift_y=jnp.asarray([sp.drift_y for sp in solver_species], dtype=jnp.float64),
            drift_parallel=jnp.asarray(
                [sp.drift_parallel for sp in solver_species],
                dtype=jnp.float64,
            ),
            collision_frequency=jnp.asarray(
                [sp.collision_frequency for sp in solver_species],
                dtype=jnp.float64,
            ),
            vtpsab=jnp.asarray(distribution.vtpsab, dtype=jnp.float64),
            rhocsab=jnp.asarray(distribution.rhocsab, dtype=jnp.float64),
            rsab=jnp.asarray(distribution.rsab, dtype=jnp.float64),
            Asab=jnp.asarray(distribution.Asab, dtype=jnp.float64),
            bsab=jnp.asarray(distribution.bsab, dtype=jnp.float64),
            lmdTab=jnp.asarray(distribution.lmdTab, dtype=jnp.float64),
            magnetized=tuple(bool(sp.magnetized) for sp in solver_species),
            ring_drift_zero=tuple(sp.ring_drift == 0.0 for sp in solver_species),
            nrsab=tuple(int(value) for value in distribution.nrsab),
            c2=float(plasma.units.c2),
        )

    def tree_flatten(self):
        children = (
            self.plasma_frequency,
            self.gyrofrequency,
            self.thermal_parallel,
            self.drift_x,
            self.drift_y,
            self.drift_parallel,
            self.collision_frequency,
            self.vtpsab,
            self.rhocsab,
            self.rsab,
            self.Asab,
            self.bsab,
            self.lmdTab,
        )
        aux_data = (self.magnetized, self.ring_drift_zero, self.nrsab, self.c2)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        magnetized, ring_drift_zero, nrsab, c2 = aux_data
        (
            plasma_frequency,
            gyrofrequency,
            thermal_parallel,
            drift_x,
            drift_y,
            drift_parallel,
            collision_frequency,
            vtpsab,
            rhocsab,
            rsab,
            Asab,
            bsab,
            lmdTab,
        ) = children
        return cls(
            plasma_frequency=plasma_frequency,
            gyrofrequency=gyrofrequency,
            thermal_parallel=thermal_parallel,
            drift_x=drift_x,
            drift_y=drift_y,
            drift_parallel=drift_parallel,
            collision_frequency=collision_frequency,
            vtpsab=vtpsab,
            rhocsab=rhocsab,
            rsab=rsab,
            Asab=Asab,
            bsab=bsab,
            lmdTab=lmdTab,
            magnetized=magnetized,
            ring_drift_zero=ring_drift_zero,
            nrsab=nrsab,
            c2=c2,
        )


@jax.jit
def _magnetized_pole_block(
    n: int,
    wcs: ArrayLike,
    kx: ArrayLike,
    kz: ArrayLike,
    vt_perp: ArrayLike,
    vt_parallel: ArrayLike,
    drift_x: ArrayLike,
    drift_y: ArrayLike,
    drift_z: ArrayLike,
    collision_frequency: ArrayLike,
    poles: ArrayLike,
    An: ArrayLike,
    Bn: ArrayLike,
    Cn: ArrayLike,
    An0: ArrayLike,
    Bn0: ArrayLike,
    Cn0: ArrayLike,
    weights: ArrayLike,
) -> jax.Array:
    """Return the scaled magnetized response tensor for all J-poles."""
    return _tensor_tuple_to_block(
        magnetized_pole_tensor_values(
            n,
            wcs,
            kx,
            kz,
            vt_perp,
            vt_parallel,
            drift_x,
            drift_y,
            drift_z,
            collision_frequency,
            poles,
            An,
            Bn,
            Cn,
            An0,
            Bn0,
            Cn0,
        )
    ) * weights[:, None]


@jax.jit
def _unmagnetized_pole_block(
    kx: ArrayLike,
    kz: ArrayLike,
    k: ArrayLike,
    kv2: ArrayLike,
    kv: ArrayLike,
    vt_perp: ArrayLike,
    vt_parallel: ArrayLike,
    drift_x: ArrayLike,
    drift_y: ArrayLike,
    drift_z: ArrayLike,
    collision_frequency: ArrayLike,
    poles: ArrayLike,
    temperature_ratio: ArrayLike,
    weights: ArrayLike,
) -> jax.Array:
    """Return the scaled unmagnetized response tensor for all J-poles."""
    return _tensor_tuple_to_block(
        unmagnetized_pole_tensor_values(
            kx,
            kz,
            k,
            kv2,
            kv,
            vt_perp,
            vt_parallel,
            drift_x,
            drift_y,
            drift_z,
            collision_frequency,
            poles,
            temperature_ratio,
        )
    ) * weights[:, None]


# ============================================================
# Differentiable eigenvalue solver via implicit function theorem
# ============================================================

@jax.custom_jvp
def diffable_eigvals_dense(M_dense: ArrayLike) -> jax.Array:
    """Compute eigenvalues of dense matrix M, sorted by imag descending.

    Forward pass stays on the active JAX device. The custom JVP uses the
    implicit eigenvalue formula from JAX-computed eigenvectors.
    """
    w = jnp.linalg.eigvals(M_dense)
    idx = jnp.argsort(-w.imag)
    return w[idx]


def _scipy_generalized_eigenpairs(
    mass_matrix: onp.ndarray,
    matrix: onp.ndarray,
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    omega, left, right = scipy_dense_eig(matrix, mass_matrix, left=True, right=True)
    sort_key = -onp.nan_to_num(
        omega.imag,
        nan=-onp.inf,
        posinf=onp.inf,
        neginf=-onp.inf,
    )
    idx = onp.argsort(sort_key)
    return (
        omega[idx].astype(onp.complex128),
        left[:, idx].astype(onp.complex128),
        right[:, idx].astype(onp.complex128),
    )


def _generalized_eigenpairs(
    M_dense: ArrayLike,
    mass_matrix: ArrayLike,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    matrix_shape = jnp.shape(M_dense)
    if len(matrix_shape) != 2 or matrix_shape[0] != matrix_shape[1]:
        raise ValueError(f"Expected square matrix, got shape {matrix_shape}")
    size = matrix_shape[0]
    result_shape = (
        jax.ShapeDtypeStruct((size,), jnp.complex128),
        jax.ShapeDtypeStruct((size, size), jnp.complex128),
        jax.ShapeDtypeStruct((size, size), jnp.complex128),
    )
    return jax.pure_callback(
        _scipy_generalized_eigenpairs,
        result_shape,
        mass_matrix,
        M_dense,
        vmap_method="sequential",
    )


@jax.custom_jvp
def eigvals_dense_generalized(
    M_dense: ArrayLike,
    mass_matrix: ArrayLike,
) -> jax.Array:
    """Solve ``M x = omega B x`` for dense Darwin operators.

    The Darwin mass matrix is singular and the EM3D operator can be extremely
    ill-conditioned, so this uses a generalized eigensolver instead of forming
    ``inv(M) @ B``. The custom JVP implements the generalized eigenvalue
    differential, keeping gradients with respect to JAX-built matrices.
    """
    omega, _left, _right = _generalized_eigenpairs(M_dense, mass_matrix)
    return omega


def make_dense_darwin_reduced_standard_operator(
    M_dense: ArrayLike,
    kx: ArrayLike,
    kz: ArrayLike,
) -> tuple[jax.Array, jax.Array]:
    """Build an experimental standard Darwin operator by eliminating field constraints.

    The Darwin generalized pencil has the structure

        M [y, E, B] = omega B_d [y, E, B],

    where ``y`` contains all pole/current variables.  The singular part of
    ``B_d`` is limited to the electric field block: in a wave-vector-aligned
    basis only the longitudinal electric field has a mass term, while the two
    transverse electric fields are algebraic.  The magnetic longitudinal mode is
    a constraint/zero mode, and the two transverse magnetic fields can be
    eliminated through Ampere's transverse rows and Faraday's transverse rows.

    This helper is intentionally private/experimental: it tests whether Darwin
    can be reduced to

        A_red q = omega G_red q

    with nonsingular ``G_red``.  Callers may then use ``solve(G_red, A_red)``
    and ordinary ``eigvals``.  We keep ``A_red`` and ``G_red`` separate so tests
    can inspect conditioning instead of hiding it inside an inverse.
    """
    matrix = jnp.asarray(M_dense, dtype=jnp.complex128)
    matrix_size = matrix.shape[0]
    field_offset = matrix_size - 6
    kinetic_size = field_offset

    kx = jnp.where(jnp.asarray(kx) == 0.0, 1e-30, kx)
    kz = jnp.asarray(kz)
    k = jnp.sqrt(kx**2 + kz**2)

    # Rotate both E and B from Cartesian (x, y, z) into
    # (longitudinal along k, transverse in the kx-kz plane, y transverse).
    e_longitudinal = jnp.asarray((kx / k, 0.0, kz / k), dtype=jnp.complex128)
    e_transverse_plane = jnp.asarray((kz / k, 0.0, -kx / k), dtype=jnp.complex128)
    e_transverse_y = jnp.asarray((0.0, 1.0, 0.0), dtype=jnp.complex128)
    rotation = jnp.stack((e_longitudinal, e_transverse_plane, e_transverse_y), axis=1)
    rotation_h = jnp.conj(rotation.T)

    kinetic = slice(0, kinetic_size)
    electric = slice(field_offset, field_offset + 3)
    magnetic = slice(field_offset + 3, field_offset + 6)

    rotated = matrix
    rotated = rotated.at[:, electric].set(matrix[:, electric] @ rotation)
    rotated = rotated.at[:, magnetic].set(matrix[:, magnetic] @ rotation)
    rotated = rotated.at[electric, :].set(rotation_h @ rotated[electric, :])
    rotated = rotated.at[magnetic, :].set(rotation_h @ rotated[magnetic, :])

    e_l = field_offset
    e_t = field_offset + 1
    e_y = field_offset + 2
    b_t = field_offset + 4
    b_y = field_offset + 5

    # Transverse Ampere rows are algebraic:
    #   M_a,y y + D [B_t, B_y]^T = 0.
    # Hence [B_t, B_y]^T = R y.  Longitudinal B is a zero/constraint mode and
    # is dropped from the finite-frequency reduced system.
    transverse_ampere_rows = jnp.asarray((e_t, e_y))
    transverse_b_cols = jnp.asarray((b_t, b_y))
    coupling_d = rotated[jnp.ix_(transverse_ampere_rows, transverse_b_cols)]
    transverse_b_from_y = -jnp.linalg.solve(coupling_d, rotated[transverse_ampere_rows, kinetic])

    # Transverse Faraday rows give omega [B_t, B_y]^T = F [E_t, E_y]^T.
    # Combining with [B_t, B_y]^T = R y yields [E_t, E_y]^T = omega H y.
    # This moves transverse-electric response terms into the reduced mass
    # matrix instead of keeping algebraic electric variables.
    transverse_e_cols = jnp.asarray((e_t, e_y))
    faraday_e = rotated[jnp.ix_(transverse_b_cols, transverse_e_cols)]
    transverse_e_mass_from_y = jnp.linalg.solve(faraday_e, transverse_b_from_y)

    reduced_size = kinetic_size + 1
    A_red = jnp.zeros((reduced_size, reduced_size), dtype=jnp.complex128)
    G_red = jnp.zeros((reduced_size, reduced_size), dtype=jnp.complex128)

    A_red = A_red.at[:kinetic_size, :kinetic_size].set(rotated[kinetic, kinetic])
    A_red = A_red.at[:kinetic_size, kinetic_size].set(rotated[kinetic, e_l])
    A_red = A_red.at[kinetic_size, :kinetic_size].set(rotated[e_l, kinetic])

    response_to_transverse_e = rotated[kinetic, transverse_e_cols]
    G_yy = jnp.eye(kinetic_size, dtype=jnp.complex128) - (
        response_to_transverse_e @ transverse_e_mass_from_y
    )
    G_red = G_red.at[:kinetic_size, :kinetic_size].set(G_yy)
    G_red = G_red.at[kinetic_size, kinetic_size].set(1.0 + 0.0j)
    return A_red, G_red


def eigvals_dense_darwin_reduced_standard(
    M_dense: ArrayLike,
    kx: ArrayLike,
    kz: ArrayLike,
) -> jax.Array:
    """Experimental Darwin eigensolver using block elimination plus ordinary eigvals."""
    A_red, G_red = make_dense_darwin_reduced_standard_operator(M_dense, kx, kz)
    operator = jnp.linalg.solve(G_red, A_red)
    omega = jnp.linalg.eigvals(operator)
    idx = jnp.argsort(-omega.imag)
    return omega[idx]


@eigvals_dense_generalized.defjvp
def _eigvals_dense_generalized_jvp(
    primals: tuple[ArrayLike, ArrayLike],
    tangents: tuple[ArrayLike, ArrayLike],
) -> tuple[jax.Array, jax.Array]:
    matrix, mass_matrix = primals
    dmatrix, dmass_matrix = tangents
    omega, left, right = _generalized_eigenpairs(matrix, mass_matrix)

    left_h = jnp.conj(left)
    dmatrix_x = dmatrix @ right
    dmass_matrix_x = dmass_matrix @ right
    mass_matrix_x = mass_matrix @ right
    numerator = jnp.sum(left_h * (dmatrix_x - omega[None, :] * dmass_matrix_x), axis=0)
    denominator = jnp.sum(left_h * mass_matrix_x, axis=0)
    domega = numerator / denominator
    return omega, domega


@diffable_eigvals_dense.defjvp
def _diffable_eigvals_jvp(
    primals: tuple[ArrayLike],
    tangents: tuple[ArrayLike],
) -> tuple[jax.Array, jax.Array]:
    """Custom JVP: domega = (y^H @ dM @ x) / (y^H @ x)."""
    M, = primals
    dM, = tangents

    w, VR = jnp.linalg.eig(M)
    idx = jnp.argsort(-w.imag)
    w = w[idx]
    VR = VR[:, idx]

    # Rows of inv(VR) are the left eigenvectors normalized so that y_i^H x_i = 1.
    dw = jnp.diag(jnp.linalg.inv(VR) @ dM @ VR)
    return w, dw


def make_dense_em3d_matrix(
    kx: ArrayLike,
    kz: ArrayLike,
    plasma: Any,
    J: int = 8,
    N_default: int = 3,
    assembly_method: EM3DAssemblyMethod = "magnetized_correction",
) -> jax.Array:
    """Build the dense full-EM EM3D matrix entirely in JAX."""
    matrix, _mass_matrix = make_dense_em3d_operator(
        kx,
        kz,
        plasma,
        J=J,
        N_default=N_default,
        assembly_method=assembly_method,
        formulation="full_em",
    )
    return matrix


def make_dense_em3d_operator(
    kx: ArrayLike,
    kz: ArrayLike,
    plasma: Any,
    J: int = 8,
    N_default: int = 3,
    assembly_method: EM3DAssemblyMethod = "magnetized_correction",
    formulation: EM3DFormulation = "full_em",
) -> tuple[jax.Array, jax.Array | None]:
    """Build dense JAX EM3D/Darwin operator matrices.

    ``formulation="darwin"`` returns the same M matrix plus the Darwin mass
    matrix B for ``omega B x = M x``.
    """
    data = _DenseEM3DPlasmaData.from_plasma(plasma)
    matrix = _make_dense_em3d_matrix_from_data(
        kx,
        kz,
        data,
        J=J,
        N_default=N_default,
        assembly_method=assembly_method,
    )
    if formulation == "full_em":
        return matrix, None
    if formulation == "darwin":
        field_offset = matrix.shape[0] - 6
        return matrix, _make_dense_darwin_mass_matrix(matrix.shape[0], field_offset, kx, kz)
    raise ValueError(f"Unknown dense EM3D formulation: {formulation}")


def _make_dense_em3d_matrix_from_data(
    kx: ArrayLike,
    kz: ArrayLike,
    plasma: _DenseEM3DPlasmaData,
    J: int = 8,
    N_default: int = 3,
    assembly_method: EM3DAssemblyMethod = "magnetized_correction",
) -> jax.Array:
    """Build the optimized dense EM3D matrix from pre-extracted plasma data."""
    magnetized = plasma.magnetized
    ring_drift_zero = plasma.ring_drift_zero
    nrsab_static = plasma.nrsab
    S = len(magnetized)
    c2 = plasma.c2
    bj_np, cj_np = get_jpole_coeffs(J)
    bj_j = jnp.array(bj_np)
    cj_j = jnp.array(cj_np)

    kx = jnp.where(jnp.asarray(kx) == 0.0, 1e-30, kx)
    k = jnp.sqrt(kx**2 + kz**2)

    jds_list = [s for s in range(S) if not magnetized[s]]
    jds_set = set(jds_list)

    Ns_arr = onp.zeros(S, dtype=int)
    Nss_arr = onp.zeros(S, dtype=int)
    for s in range(S):
        if s in jds_set:
            Ns_arr[s] = nrsab_static[s]
        else:
            Ns_arr[s] = 2 * N_default + 1
            Nss_arr[s] = N_default

    SNJ = int(onp.sum(Ns_arr)) * J
    SNJ1 = SNJ + S
    SNJ3 = 3 * SNJ1
    NN = SNJ3 + 6

    czjj = jnp.where(jnp.asarray(kz) < 0.0, -cj_j, cj_j)

    vtpsab = plasma.vtpsab
    rhocsab = plasma.rhocsab
    rsab = plasma.rsab
    Asab = plasma.Asab
    bsab = plasma.bsab
    lmdTab = plasma.lmdTab
    plasma_frequency = plasma.plasma_frequency
    gyrofrequency = plasma.gyrofrequency
    thermal_parallel = plasma.thermal_parallel
    drift_x = plasma.drift_x
    drift_y = plasma.drift_y
    drift_parallel = plasma.drift_parallel
    collision_frequency = plasma.collision_frequency

    resonance_blocks = []
    response_blocks = []
    species_response: list[list[ArrayLike]] = [[0.0j for _ in range(S)] for _ in range(9)]

    kvtsab_arr = jnp.zeros((2, S), dtype=jnp.float64)
    for s in jds_list:
        vt = thermal_parallel[s]
        kvtsab_arr = kvtsab_arr.at[0, s].set(
            jnp.sqrt((kx * vtpsab[0, s]) ** 2 + (kz * vt) ** 2)
        )
        kvtsab_arr = kvtsab_arr.at[1, s].set(
            jnp.sqrt((kx * vtpsab[1, s]) ** 2 + (kz * vt) ** 2)
        )

    for s in range(S):
        wps2 = plasma_frequency[s] ** 2
        vtz = thermal_parallel[s]
        wcs_s = gyrofrequency[s]
        vdx = drift_x[s] * jnp.sqrt(c2)
        vdy = drift_y[s] * jnp.sqrt(c2)
        vdz = drift_parallel[s] * jnp.sqrt(c2)
        nus_v = collision_frequency[s]

        if s in jds_set:
            n_iter = range(1, Ns_arr[s] + 1)
        else:
            n_iter = range(-int(Nss_arr[s]), int(Nss_arr[s]) + 1)

        an_dict = {}
        if s not in jds_set:
            for n in n_iter:
                for iab in range(nrsab_static[s]):
                    as_v = kx * rhocsab[iab, s] * jnp.sqrt(2.0)
                    if ring_drift_zero[s]:
                        as2_val = 0.5 * as_v**2
                        an, bn, cn = an_bn_cn(n, as2_val, Asab[iab, s], as_v)
                        an0, bn0, cn0 = an, bn, cn
                    else:
                        an, bn, cn, an0, bn0, cn0 = integral_harmonic_coefficients_as_jax(
                            n, as_v, bsab[iab, s], Asab[iab, s]
                        )
                    an_dict[(iab, n)] = (an, bn, cn, an0, bn0, cn0)
                    if assembly_method == "magnetized_correction":
                        nw = n * wcs_s
                        nk = nw / kx
                        p11b = (nk + vdx) * nk * an / vtpsab[iab, s] ** 2
                        p22b = cn + 1j * vdy * bn / vtpsab[iab, s]
                        p33b = an0 / 2.0
                        species_response[0][s] += -rsab[iab, s] * wps2 * p11b
                        species_response[4][s] += -rsab[iab, s] * wps2 * p22b
                        species_response[8][s] += -rsab[iab, s] * wps2 * p33b

        for n in n_iter:
            if s in jds_set:
                iab = n - 1
                kv = kvtsab_arr[iab, s]
                cn_values = cj_j * kv + kz * vdz + kx * vdx - 1j * nus_v
                weights = rsab[iab, s] * wps2 * 2.0 * bj_j / cn_values
                pole_block = _unmagnetized_pole_block(
                    kx,
                    kz,
                    k,
                    (kx * vtpsab[iab, s]) ** 2 + (kz * vtz) ** 2,
                    kv,
                    vtpsab[iab, s],
                    vtz,
                    vdx,
                    vdy,
                    vdz,
                    nus_v,
                    cj_j,
                    lmdTab[iab, s],
                    weights,
                )
            else:
                cn_values = czjj * kz * vtz + kz * vdz + kx * vdx - 1j * nus_v + n * wcs_s
                pole_block = jnp.zeros((J, 9), dtype=jnp.complex128)
                for iab in range(nrsab_static[s]):
                    weights = rsab[iab, s] * wps2 * bj_j / cn_values
                    an, bn, cn, an0, bn0, cn0 = an_dict[(iab, n)]
                    branch_block = _magnetized_pole_block(
                        n,
                        wcs_s,
                        kx,
                        kz,
                        vtpsab[iab, s],
                        vtz,
                        vdx,
                        vdy,
                        vdz,
                        nus_v,
                        czjj,
                        an,
                        bn,
                        cn,
                        an0,
                        bn0,
                        cn0,
                        weights,
                    )
                    pole_block = pole_block + branch_block

            resonance_blocks.append(cn_values)
            response_blocks.append(pole_block)
            species_pole_sum = jnp.sum(pole_block, axis=0)
            for idx_s in range(9):
                species_response[idx_s][s] += -species_pole_sum[idx_s]

    if assembly_method == "full_diagonal":
        for s in range(S):
            w2 = plasma_frequency[s] ** 2
            species_response[0][s] += -w2
            species_response[4][s] += -w2
            species_response[8][s] += -w2
    else:
        for s in jds_list:
            w2 = plasma_frequency[s] ** 2
            species_response[0][s] += -w2
            species_response[4][s] += -w2
            species_response[8][s] += -w2

    csnj_j = _concat_complex_blocks(resonance_blocks)
    response_matrix = jnp.concatenate(
        [jnp.asarray(block, dtype=jnp.complex128) for block in response_blocks],
        axis=0,
    )
    species_response_matrix = jnp.stack(
        [_stack_complex(values) for values in species_response],
        axis=1,
    )

    M = jnp.zeros((NN, NN), dtype=jnp.complex128)
    Ex, Ey, Ez = SNJ3, SNJ3 + 1, SNJ3 + 2
    velocity_rows = jnp.stack(
        (
            jnp.arange(SNJ),
            jnp.arange(SNJ) + SNJ1,
            jnp.arange(SNJ) + 2 * SNJ1,
        ),
        axis=1,
    )
    M = M.at[velocity_rows, velocity_rows].set(csnj_j[:, None])
    field_cols = jnp.asarray((Ex, Ey, Ez))
    response_blocks = response_matrix.reshape((SNJ, 3, 3))
    M = M.at[velocity_rows[:, :, None], field_cols[None, None, :]].set(response_blocks)

    tp = -1.0
    field_current_cols = jnp.arange(SNJ1)
    M = M.at[Ex, field_current_cols].set(tp)
    M = M.at[Ey, field_current_cols + SNJ1].set(tp)
    M = M.at[Ez, field_current_cols + 2 * SNJ1].set(tp)

    species_rows = jnp.stack(
        (
            jnp.arange(SNJ, SNJ + S),
            jnp.arange(SNJ1 + SNJ, SNJ1 + SNJ + S),
            jnp.arange(2 * SNJ1 + SNJ, 2 * SNJ1 + SNJ + S),
        ),
        axis=1,
    )
    species_blocks = species_response_matrix.reshape((S, 3, 3))
    M = M.at[species_rows[:, :, None], field_cols[None, None, :]].set(species_blocks)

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


def _make_dense_darwin_mass_matrix(
    matrix_size: int,
    field_offset: int,
    kx: ArrayLike,
    kz: ArrayLike,
) -> jax.Array:
    kx = jnp.where(jnp.asarray(kx) == 0.0, 1e-30, kx)
    k = jnp.sqrt(kx**2 + kz**2)
    mass_matrix = jnp.eye(matrix_size, dtype=jnp.complex128)
    mass_matrix = mass_matrix.at[field_offset, field_offset].add(kx**2 / k**2 - 1.0)
    mass_matrix = mass_matrix.at[field_offset + 2, field_offset].add(kx * kz / k**2)
    mass_matrix = mass_matrix.at[field_offset, field_offset + 2].add(kx * kz / k**2)
    mass_matrix = mass_matrix.at[field_offset + 2, field_offset + 2].add(kz**2 / k**2 - 1.0)
    mass_matrix = mass_matrix.at[field_offset + 1, field_offset + 1].add(-1.0)
    return mass_matrix


def make_dense_em3d_eigvals_function(
    plasma: Any,
    J: int = 8,
    N_default: int = 3,
    assembly_method: EM3DAssemblyMethod = "magnetized_correction",
    formulation: EM3DFormulation = "full_em",
):
    """Return a JIT-compiled JAX function mapping ``(kx, kz)`` to EM3D eigenvalues.

    Role:
        Keeps dense JAX matrix assembly and ``jnp.linalg.eigvals`` in one compiled
        GPU program. Calling ``make_dense_em3d_matrix`` eagerly launches many
        small JAX operations from Python before the eigensolve; this helper traces
        those static loops once for the supplied plasma and reuses the compiled
        graph for each wave vector.

    Formula:
        For each ``(kx, kz)``, build the dense EM3D operator and return

            sort_by_growth(eigvals(M(kx, kz))).

    Units:
        ``kx`` and ``kz`` are physical wavenumbers in the active BO unit system.

    Branch assumptions:
        The plasma object and solver controls are fixed for the returned function.
    """

    data = _DenseEM3DPlasmaData.from_plasma(plasma)

    def build_matrix(kx: ArrayLike, kz: ArrayLike) -> jax.Array:
        matrix = _make_dense_em3d_matrix_from_data(
            kx,
            kz,
            data,
            J=J,
            N_default=N_default,
            assembly_method=assembly_method,
        )
        return matrix

    if formulation == "full_em":

        @jax.jit
        def solve(kx: ArrayLike, kz: ArrayLike) -> jax.Array:
            return diffable_eigvals_dense(build_matrix(kx, kz))

        return solve

    if formulation == "darwin":

        @jax.jit
        def solve(kx: ArrayLike, kz: ArrayLike) -> jax.Array:
            matrix = build_matrix(kx, kz)
            field_offset = matrix.shape[0] - 6
            mass_matrix = _make_dense_darwin_mass_matrix(matrix.shape[0], field_offset, kx, kz)
            return eigvals_dense_generalized(matrix, mass_matrix)

        return solve

    raise ValueError(f"Unknown dense EM3D formulation: {formulation}")


def _set_response_block(
    M: ArrayLike,
    rows: ArrayLike,
    field_cols: ArrayLike,
    values: ArrayLike,
) -> jax.Array:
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


def _stack_complex(values: list[ArrayLike]) -> jax.Array:
    """Stack JAX/Python complex scalars with a stable complex128 dtype."""
    return jnp.stack([jnp.asarray(value, dtype=jnp.complex128) for value in values])


def _concat_complex_blocks(values: list[ArrayLike]) -> jax.Array:
    """Concatenate one-dimensional JAX/Python complex blocks as complex128."""
    return jnp.concatenate([jnp.asarray(value, dtype=jnp.complex128) for value in values])


def _tensor_tuple_to_block(values: tuple[ArrayLike, ...]) -> jax.Array:
    """Convert nine pole-tensor arrays into a row-major (J, 9) block."""
    return jnp.stack([jnp.asarray(value, dtype=jnp.complex128) for value in values], axis=1)


def tracked_eigval(
    M_dense: ArrayLike,
    mode: Literal["growing", "damped", "largest_real"] | int = "growing",
) -> jax.Array:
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


def eigval_by_matching(
    M_dense: ArrayLike,
    target_wr: float,
    target_wi: float = 0.0,
) -> jax.Array:
    """Return the eigenvalue closest to (target_wr, target_wi), differentiable.

    The selection index is frozen via stop_gradient, so matching
    is done in the forward pass but does not affect gradients.
    """
    w = diffable_eigvals_dense(M_dense)
    dist = jnp.abs(w.real - target_wr) + jnp.abs(w.imag - target_wi)
    idx = jnp.argmin(jax.lax.stop_gradient(dist))
    return w[idx]
