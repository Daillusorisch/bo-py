"""Coordinate conversions between WaveK and BO solver conventions."""


def bo_kx_kz_from_par_perp(k_par, k_perp):
    """Return BO-native ``(kx, kz)`` from WaveK public ``(k_par, k_perp)``.

    BO uses x as the perpendicular direction and z as the background-field
    direction. WaveK exposes the physically named parallel/perpendicular pair.
    """
    return k_perp, k_par
