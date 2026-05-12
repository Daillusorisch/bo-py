"""Ring-beam harmonic coefficient provider."""

from __future__ import annotations

from dataclasses import dataclass

from bo.solvers.em3d import HarmonicCoefficients, integral_harmonic_coefficients


@dataclass(frozen=True)
class RingBeamIntegralCoefficients:
    """Compute ring-beam harmonic coefficients through the shared EM3D formula."""

    def coefficients(self, n, kx, species, component, backend=None) -> HarmonicCoefficients:
        """Return An/Bn/Cn coefficients for one ring-beam component.

        Role:
            Provides the public distribution-layer entry point while reusing the
            verified EM3D integral coefficient formula.

        Formula:
            a = kx * component.rho_c * sqrt(2), b = component.ring_center, and
            An/Bn/Cn are the quadrature moments used by BO's ring-beam branch.

        Units:
            Inputs must already use the active BO normalization.

        Branch assumptions:
            This provider is for nonzero ring drift components.
        """
        sqrt = backend.sqrt if backend is not None else _sqrt
        a = kx * component.rho_c * sqrt(2.0)
        return integral_harmonic_coefficients(
            n=n,
            as_value=a,
            ring_center=component.ring_center,
            normalization=component.normalization,
        )


def _sqrt(value):
    return value**0.5
