"""Unit tests for extracted EM3D mathematical formula blocks."""

from __future__ import annotations

import numpy as np
import pytest
from bo.solvers.em3d import _fill_magnetized_poles, _fill_unmagnetized_poles
from bo.solvers.em3d_jax import _mag_poles_jax, _unmag_poles_jax
from bo.solvers.em3d_math import (
    MagnetizedPoleInputs,
    ResponseTensorArrays,
    UnmagnetizedPoleInputs,
    bessel_harmonic_coefficients,
    integral_harmonic_coefficients,
    magnetized_pole_tensor,
    unmagnetized_pole_tensor,
)


def test_magnetized_pole_tensor_matches_legacy_fill_formula():
    """The extracted magnetized tensor must preserve the legacy MATLAB port."""
    inputs = MagnetizedPoleInputs(
        n=2,
        wcs=-0.45,
        kx=0.37,
        kz=0.21,
        vt_perp=1.13,
        vt_parallel=0.91,
        drift_x=0.03,
        drift_y=-0.07,
        drift_z=0.11,
        collision_frequency=0.005,
        pole=0.42 - 0.31j,
        An=0.8,
        Bn=-0.17,
        Cn=0.23,
        An0=0.74,
        Bn0=-0.13,
        Cn0=0.19,
    )
    tmp = -0.63 + 0.18j

    tensor = magnetized_pole_tensor(inputs)

    legacy_arrays = [np.zeros(1, dtype=complex) for _ in range(9)]
    _fill_magnetized_poles(
        0,
        tmp,
        inputs.n,
        inputs.wcs,
        inputs.kx,
        inputs.kz,
        inputs.vt_perp,
        inputs.vt_parallel,
        inputs.drift_x,
        inputs.drift_y,
        inputs.drift_z,
        inputs.collision_frequency,
        inputs.pole,
        inputs.pole,
        inputs.An,
        inputs.Bn,
        inputs.Cn,
        inputs.An0,
        inputs.Bn0,
        inputs.Cn0,
        inputs.vt_perp,
        *legacy_arrays,
    )

    np.testing.assert_allclose(
        np.asarray(tensor.scaled(tmp).as_tuple()),
        np.asarray([array[0] for array in legacy_arrays]),
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.filterwarnings("ignore:Explicitly requested dtype.*:UserWarning")
def test_magnetized_pole_tensor_matches_jax_formula_wrapper():
    """The JAX EM3D path must use the same extracted magnetized tensor."""
    inputs = MagnetizedPoleInputs(
        n=-1,
        wcs=0.29,
        kx=0.41,
        kz=-0.33,
        vt_perp=0.83,
        vt_parallel=1.27,
        drift_x=-0.05,
        drift_y=0.04,
        drift_z=-0.09,
        collision_frequency=0.002,
        pole=-0.26 + 0.58j,
        An=0.31,
        Bn=0.12,
        Cn=-0.44,
        An0=0.29,
        Bn0=0.10,
        Cn0=-0.38,
    )
    tmp = 0.71 - 0.16j

    tensor = magnetized_pole_tensor(inputs).scaled(tmp)
    jax_values = _mag_poles_jax(
        tmp,
        inputs.n,
        inputs.wcs,
        inputs.kx,
        inputs.kz,
        inputs.vt_perp,
        inputs.vt_parallel,
        inputs.drift_x,
        inputs.drift_y,
        inputs.drift_z,
        inputs.collision_frequency,
        inputs.pole,
        inputs.An,
        inputs.Bn,
        inputs.Cn,
        inputs.An0,
        inputs.Bn0,
        inputs.Cn0,
        inputs.vt_perp,
    )

    np.testing.assert_allclose(
        np.asarray(jax_values, dtype=complex),
        np.asarray(tensor.as_tuple(), dtype=complex),
        rtol=0.0,
        atol=1e-13,
    )


def test_unmagnetized_pole_tensor_matches_legacy_fill_formula():
    """The extracted unmagnetized tensor must preserve the legacy MATLAB port."""
    inputs = UnmagnetizedPoleInputs(
        kx=0.37,
        kz=-0.22,
        k=0.4301162633521313,
        kv2=0.1947,
        kv=0.4412482280416174,
        vt_perp=0.73,
        vt_parallel=1.11,
        drift_x=-0.06,
        drift_y=0.08,
        drift_z=0.04,
        collision_frequency=0.003,
        pole=-0.17 + 0.46j,
        temperature_ratio=1.19,
    )
    tmp = -0.27 - 0.53j

    tensor = unmagnetized_pole_tensor(inputs)

    legacy_arrays = [np.zeros(1, dtype=complex) for _ in range(9)]
    _fill_unmagnetized_poles(
        0,
        tmp,
        inputs.kx,
        inputs.kz,
        inputs.k,
        inputs.kv2,
        inputs.kv,
        inputs.vt_perp,
        inputs.vt_parallel,
        inputs.drift_x,
        inputs.drift_y,
        inputs.drift_z,
        inputs.collision_frequency,
        inputs.pole,
        inputs.temperature_ratio,
        *legacy_arrays,
    )

    np.testing.assert_allclose(
        np.asarray(tensor.scaled(tmp).as_tuple()),
        np.asarray([array[0] for array in legacy_arrays]),
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.filterwarnings("ignore:Explicitly requested dtype.*:UserWarning")
def test_unmagnetized_pole_tensor_matches_jax_formula_wrapper():
    """The JAX unmagnetized EM3D path must use the same tensor."""
    inputs = UnmagnetizedPoleInputs(
        kx=-0.31,
        kz=0.47,
        k=0.5630275304098492,
        kv2=0.3184,
        kv=0.5642694396273167,
        vt_perp=0.92,
        vt_parallel=0.66,
        drift_x=0.07,
        drift_y=-0.03,
        drift_z=0.13,
        collision_frequency=0.004,
        pole=0.21 - 0.39j,
        temperature_ratio=0.81,
    )
    tmp = 0.44 + 0.19j

    tensor = unmagnetized_pole_tensor(inputs).scaled(tmp)
    jax_values = _unmag_poles_jax(
        tmp,
        inputs.kx,
        inputs.kz,
        inputs.k,
        inputs.kv2,
        inputs.kv,
        inputs.vt_perp,
        inputs.vt_parallel,
        inputs.drift_x,
        inputs.drift_y,
        inputs.drift_z,
        inputs.collision_frequency,
        inputs.pole,
        inputs.temperature_ratio,
    )

    np.testing.assert_allclose(
        np.asarray(jax_values, dtype=complex),
        np.asarray(tensor.as_tuple(), dtype=complex),
        rtol=0.0,
        atol=1e-13,
    )


def test_bessel_harmonic_coefficients_match_legacy_helper():
    """Bessel harmonic coefficients should be independent of matrix assembly."""
    from bo.solvers.em3d import _compute_AnBnCn_bessel

    values = bessel_harmonic_coefficients(n=2, as_value=0.83, normalization=1.7)

    arrays = [np.zeros((1, 1), dtype=float) for _ in range(6)]
    _compute_AnBnCn_bessel(2, 0.83, 1.7, 0, *arrays, 0)
    legacy = np.asarray([array[0, 0] for array in arrays])

    np.testing.assert_allclose(
        np.asarray(values.as_tuple(), dtype=float),
        legacy,
        rtol=0.0,
        atol=1e-14,
    )


def test_bessel_harmonic_coefficients_handle_zero_argument_without_warning():
    """The n=0 zero-argument limit should be explicit, not a divide warning."""
    values = bessel_harmonic_coefficients(n=0, as_value=0.0, normalization=2.0)

    np.testing.assert_allclose(
        np.asarray(values.as_tuple(), dtype=float),
        np.asarray((1.0, 0.0, 0.0, 1.0, 0.0, 0.0)),
        rtol=0.0,
        atol=0.0,
    )


def test_integral_harmonic_coefficients_match_legacy_helper():
    """Ring-beam integral coefficients should be independent of assembly."""
    from bo.solvers.em3d import _compute_AnBnCn_integral

    values = integral_harmonic_coefficients(
        n=1,
        as_value=0.42,
        ring_center=0.31,
        normalization=1.9,
    )

    arrays = [np.zeros((1, 1), dtype=float) for _ in range(6)]
    _compute_AnBnCn_integral(1, 0.42, 0.31, 1.9, 0, *arrays, 0)
    legacy = np.asarray([array[0, 0] for array in arrays])

    np.testing.assert_allclose(
        np.asarray(values.as_tuple(), dtype=float),
        legacy,
        rtol=0.0,
        atol=1e-14,
    )


def test_response_tensor_arrays_store_and_accumulate_named_tensors():
    """Legacy b11...b33 arrays should be writable through named tensor objects."""
    arrays = ResponseTensorArrays.zeros(3)
    tensor = magnetized_pole_tensor(
        MagnetizedPoleInputs(
            n=1,
            wcs=0.2,
            kx=0.5,
            kz=0.3,
            vt_perp=0.9,
            vt_parallel=1.1,
            drift_x=0.01,
            drift_y=0.02,
            drift_z=-0.03,
            collision_frequency=0.004,
            pole=0.2 + 0.7j,
            An=0.5,
            Bn=0.1,
            Cn=-0.2,
            An0=0.45,
            Bn0=0.08,
            Cn0=-0.17,
        )
    )

    arrays.set(1, tensor)
    arrays.add(1, tensor)
    arrays.subtract(2, tensor)

    np.testing.assert_allclose(
        np.asarray(arrays.at(1).as_tuple()),
        2.0 * np.asarray(tensor.as_tuple()),
        rtol=0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(arrays.at(2).as_tuple()),
        -np.asarray(tensor.as_tuple()),
        rtol=0.0,
        atol=1e-13,
    )
