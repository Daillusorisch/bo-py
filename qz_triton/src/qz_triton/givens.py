"""Complex Givens rotations matching the local faer LAPACK-active path."""

from __future__ import annotations

import sys

import numpy as np


def lapack_lartg(f: complex, g: complex) -> tuple[float, complex, complex]:
    """Return ``(c, s, r)`` for a LAPACK-style complex Givens rotation.

    This is a direct Python transcription of the local faer fork's
    ``lapack_lartg_c64`` helper.  It follows LAPACK ``ZLARTG`` scaling rules,
    which matter for BO's singular Darwin pencil because tiny residual phases
    can alter later QZ deflation decisions.
    """
    f = complex(f)
    g = complex(g)
    if g == 0.0:
        return 1.0, 0.0j, f
    if f == 0.0:
        if g.real == 0.0:
            r_abs = abs(g.imag)
            return 0.0, np.conj(g) / r_abs, complex(r_abs, 0.0)
        if g.imag == 0.0:
            r_abs = abs(g.real)
            return 0.0, np.conj(g) / r_abs, complex(r_abs, 0.0)
        g1 = max(abs(g.real), abs(g.imag))
        rtmin = np.sqrt(sys.float_info.min)
        rtmax = np.sqrt(sys.float_info.max / 2.0)
        if rtmin < g1 < rtmax:
            g2 = g.real * g.real + g.imag * g.imag
            d = np.sqrt(g2)
            return 0.0, np.conj(g) / d, complex(d, 0.0)
        u = min(sys.float_info.max, max(sys.float_info.min, g1))
        gs = g / u
        g2 = gs.real * gs.real + gs.imag * gs.imag
        d = np.sqrt(g2)
        return 0.0, np.conj(gs) / d, complex(d * u, 0.0)

    f1 = max(abs(f.real), abs(f.imag))
    g1 = max(abs(g.real), abs(g.imag))
    rtmin = np.sqrt(sys.float_info.min)
    rtmax = np.sqrt(sys.float_info.max / 4.0)
    if rtmin < f1 < rtmax and rtmin < g1 < rtmax:
        f2 = f.real * f.real + f.imag * f.imag
        g2 = g.real * g.real + g.imag * g.imag
        h2 = f2 + g2
        if f2 >= h2 * sys.float_info.min:
            c = np.sqrt(f2 / h2)
            r = f / c
            s = _stable_s(f, g, r, f2, h2, rtmin, rtmax * 2.0)
            return float(c), s, r
        d = np.sqrt(f2 * h2)
        c = f2 / d
        r = f / c if c >= sys.float_info.min else f * (h2 / d)
        s = np.conj(g) * f / d
        return float(c), s, r

    u = min(sys.float_info.max, max(sys.float_info.min, max(f1, g1)))
    gs = g / u
    g2 = gs.real * gs.real + gs.imag * gs.imag
    if f1 / u < rtmin:
        v = min(sys.float_info.max, max(sys.float_info.min, f1))
        w = v / u
        fs = f / v
        f2 = fs.real * fs.real + fs.imag * fs.imag
        h2 = f2 * w * w + g2
    else:
        w = 1.0
        fs = f / u
        f2 = fs.real * fs.real + fs.imag * fs.imag
        h2 = f2 + g2

    if f2 >= h2 * sys.float_info.min:
        c = np.sqrt(f2 / h2)
        r = fs / c
        s = _stable_s(fs, gs, r, f2, h2, rtmin, rtmax * 2.0)
    else:
        d = np.sqrt(f2 * h2)
        c = f2 / d
        r = fs / c if c >= sys.float_info.min else fs * (h2 / d)
        s = np.conj(gs) * fs / d
    if w != 1.0:
        c *= w
    return float(c), s, r * u


def _stable_s(
    f: complex,
    g: complex,
    r: complex,
    f2: float,
    h2: float,
    rtmin: float,
    rtmax: float,
) -> complex:
    if f2 > rtmin and h2 < rtmax:
        return np.conj(g) * f / np.sqrt(f2 * h2)
    return np.conj(g) * r / h2
