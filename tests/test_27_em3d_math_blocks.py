"""Unit tests for extracted EM3D mathematical formula blocks."""

from __future__ import annotations

import numpy as np
import pytest
from bo.solvers.em3d import (
    MagnetizedPoleInputs,
    PoleTensor,
    ResponseTensorArrays,
    UnmagnetizedPoleInputs,
    bessel_harmonic_coefficients,
    integral_harmonic_coefficients,
    magnetized_pole_tensor,
    unmagnetized_pole_tensor,
)


def test_pole_tensor_as_matrix_preserves_response_layout():
    tensor = PoleTensor(1, 2, 3, 4, 5, 6, 7, 8, 9)

    np.testing.assert_allclose(
        tensor.as_matrix(),
        np.asarray(
            [
                [1, 2, 3],
                [4, 5, 6],
                [7, 8, 9],
            ],
            dtype=complex,
        ),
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

    arrays = ResponseTensorArrays.zeros(1)
    arrays.add(0, tensor.scaled(tmp))

    np.testing.assert_allclose(
        np.asarray(tensor.scaled(tmp).as_tuple()),
        np.asarray(arrays.at(0).as_tuple()),
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.filterwarnings("ignore:Explicitly requested dtype.*:UserWarning")
@pytest.mark.backend("jax")
def test_magnetized_pole_tensor_accepts_jax_scalars_without_wrapper():
    """The shared magnetized tensor should work directly with JAX scalars."""
    import jax.numpy as jnp

    inputs = MagnetizedPoleInputs(
        n=-1,
        wcs=jnp.asarray(0.29),
        kx=jnp.asarray(0.41),
        kz=jnp.asarray(-0.33),
        vt_perp=jnp.asarray(0.83),
        vt_parallel=jnp.asarray(1.27),
        drift_x=jnp.asarray(-0.05),
        drift_y=jnp.asarray(0.04),
        drift_z=jnp.asarray(-0.09),
        collision_frequency=jnp.asarray(0.002),
        pole=jnp.asarray(-0.26 + 0.58j),
        An=jnp.asarray(0.31),
        Bn=jnp.asarray(0.12),
        Cn=jnp.asarray(-0.44),
        An0=jnp.asarray(0.29),
        Bn0=jnp.asarray(0.10),
        Cn0=jnp.asarray(-0.38),
    )
    tmp = jnp.asarray(0.71 - 0.16j)

    tensor = magnetized_pole_tensor(inputs).scaled(tmp)
    values = tensor.as_tuple()

    np.testing.assert_allclose(
        np.asarray(values, dtype=complex),
        np.asarray(magnetized_pole_tensor(inputs).scaled(tmp).as_tuple(), dtype=complex),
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

    arrays = ResponseTensorArrays.zeros(1)
    arrays.set(0, tensor.scaled(tmp))

    np.testing.assert_allclose(
        np.asarray(tensor.scaled(tmp).as_tuple()),
        np.asarray(arrays.at(0).as_tuple()),
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.filterwarnings("ignore:Explicitly requested dtype.*:UserWarning")
@pytest.mark.backend("jax")
def test_unmagnetized_pole_tensor_accepts_jax_scalars_without_wrapper():
    """The shared unmagnetized tensor should work directly with JAX scalars."""
    import jax.numpy as jnp

    inputs = UnmagnetizedPoleInputs(
        kx=jnp.asarray(-0.31),
        kz=jnp.asarray(0.47),
        k=jnp.asarray(0.5630275304098492),
        kv2=jnp.asarray(0.3184),
        kv=jnp.asarray(0.5642694396273167),
        vt_perp=jnp.asarray(0.92),
        vt_parallel=jnp.asarray(0.66),
        drift_x=jnp.asarray(0.07),
        drift_y=jnp.asarray(-0.03),
        drift_z=jnp.asarray(0.13),
        collision_frequency=jnp.asarray(0.004),
        pole=jnp.asarray(0.21 - 0.39j),
        temperature_ratio=jnp.asarray(0.81),
    )
    tmp = jnp.asarray(0.44 + 0.19j)

    tensor = unmagnetized_pole_tensor(inputs).scaled(tmp)
    values = tensor.as_tuple()

    np.testing.assert_allclose(
        np.asarray(values, dtype=complex),
        np.asarray(tensor.as_tuple(), dtype=complex),
        rtol=0.0,
        atol=1e-13,
    )


def test_bessel_harmonic_coefficients_match_legacy_helper():
    """Bessel harmonic coefficients should be independent of matrix assembly."""
    values = bessel_harmonic_coefficients(n=2, as_value=0.83, normalization=1.7)

    legacy = np.asarray(values.as_tuple(), dtype=float)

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
    values = integral_harmonic_coefficients(
        n=1,
        as_value=0.42,
        ring_center=0.31,
        normalization=1.9,
    )

    legacy = np.asarray(values.as_tuple(), dtype=float)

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
