"""Mathematical formula blocks for the ES3D kinetic dispersion solver."""

from __future__ import annotations


def es3d_unmagnetized_response(
    branch_weight: float,
    plasma_frequency_squared: float,
    pole_weight: complex,
    pole: complex,
    projected_thermal_speed: float,
) -> complex:
    """Compute the ES3D scalar response for one unmagnetized pole.

    Role:
        Evaluates the scalar b_snj coupling between one unmagnetized
        distribution branch and the electrostatic field variable.

    Formula:
        b_snj = 2 * r_ab * omega_p^2 * b_j * c_j / kv,
        where r_ab is the branch weight, omega_p^2 is the species plasma
        frequency squared, b_j is the J-pole residue, c_j is the J-pole
        abscissa, and kv is the projected thermal speed.

    Units:
        Inputs must already be in BO's active unit system. ``kv`` has velocity
        times wavenumber units; the returned value has the coupling units used
        by the ES3D eigenmatrix.

    Branch assumptions:
        This branch is for unmagnetized species only; cyclotron harmonics do not
        appear.

    Reference:
        MATLAB ``bo_es3d_matrix.m`` unmagnetized b_snj assignment.
    """
    return (
        2.0
        * branch_weight
        * plasma_frequency_squared
        * pole_weight
        * pole
        / projected_thermal_speed
    )


def es3d_magnetized_response(
    branch_weight: float,
    plasma_frequency_squared: float,
    pole_weight: complex,
    harmonic_coefficient: float,
    kz: float,
    vt_parallel: float,
    pole: complex,
    n: int,
    gyrofrequency: float,
    vt_perp: float,
    k_squared: float,
) -> complex:
    """Compute the ES3D scalar response for one magnetized pole.

    Role:
        Evaluates the scalar b_snj coupling for one magnetized species, harmonic
        n, J-pole index j, and loss-cone branch.

    Formula:
        Let A_n be the harmonic coefficient and Omega be the gyrofrequency.
        The scalar response is
            b_snj = r_ab * omega_p^2 * b_j
                * [A_n * kz * c_j / vt_parallel
                   + A_n * n * Omega / vt_perp^2] / k^2.

    Units:
        Inputs must already be normalized consistently with BO. ``k_squared``
        is kx^2 + kz^2.

    Branch assumptions:
        This branch applies only to magnetized species. The caller supplies the
        sign-adjusted pole c_j for negative kz.

    Reference:
        MATLAB ``bo_es3d_matrix.m`` magnetized b_snj accumulation.
    """
    return (
        branch_weight
        * plasma_frequency_squared
        * pole_weight
        * (
            harmonic_coefficient * kz / vt_parallel * pole
            + harmonic_coefficient * n * gyrofrequency / (vt_perp**2)
        )
        / k_squared
    )
