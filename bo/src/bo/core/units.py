"""Unit-system value objects."""

from __future__ import annotations

from dataclasses import dataclass

from bo.config import constants


@dataclass(frozen=True)
class UnitSystem:
    """Physical constants for one BO unit system.

    Role:
        Captures constants as an immutable value object instead of requiring
        solver code to mutate module globals.

    Formula:
        mu0 = 1 / (c2 * epsilon0) for the built-in factories.

    Units:
        SI factory returns SI constants. The normalized factory returns the
        c=300, epsilon0=1, kB=1, qe=1, mp=1, me=1/900 convention.

    Branch assumptions:
        Current compatibility solvers still read module globals. This value
        object is used by typed core models first; full solver injection is a
        later migration step.

    Reference:
        Architecture document's UnitSystem design.
    """

    c2: float
    epsilon0: float
    mu0: float
    kB: float
    qe: float
    mp: float
    me: float
    munit: float

    @classmethod
    def si(cls) -> UnitSystem:
        """Return an SI unit-system value object."""
        return cls(
            c2=(2.99792458e8) ** 2,
            epsilon0=8.854187817e-12,
            mu0=1.0 / ((2.99792458e8) ** 2 * 8.854187817e-12),
            kB=1.38064852e-23,
            qe=1.60217662e-19,
            mp=1.6726219e-27,
            me=9.1094e-31,
            munit=1.6726219e-27,
        )

    @classmethod
    def normalized_c300_mass_ratio_900(cls) -> UnitSystem:
        """Return the normalized c=300, mp/me=900 unit system."""
        c2 = 300.0**2
        epsilon0 = 1.0
        return cls(
            c2=c2,
            epsilon0=epsilon0,
            mu0=1.0 / (c2 * epsilon0),
            kB=1.0,
            qe=1.0,
            mp=1.0,
            me=1.0 / 900.0,
            munit=1.0,
        )

    @classmethod
    def from_current_globals(cls) -> UnitSystem:
        """Capture the currently active legacy constants as a value object."""
        return cls(
            c2=constants.C2,
            epsilon0=constants.EPSILON0,
            mu0=constants.MU0,
            kB=constants.KB,
            qe=constants.QE,
            mp=constants.MP,
            me=constants.ME,
            munit=constants.MUNIT_DEFAULT,
        )
