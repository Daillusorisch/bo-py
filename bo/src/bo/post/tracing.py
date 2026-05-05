"""
Dispersion surface tracing module.

Given all computed solutions ω(k,θ) and a starting point, traces
specific dispersion surfaces using interpolation and nearest-neighbor
matching across the scan grid.

Reference: bo_plot_select.m
"""

import numpy as np
from scipy.interpolate import PchipInterpolator


def trace_dispersion_surface(
    wwn: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    start_data: np.ndarray,
) -> np.ndarray:
    """Trace a single dispersion surface from a starting point.

    wwn shape: (npa, npb, nw)
    start_data: (pa_start, pb_start, w_ref) where w_ref is the reference ω/ω_n
                (either real or imag for matching).

    Returns:
        wws: shape (npa, npb), the traced surface ω values.
    """
    npa, npb, nw = wwn.shape
    pa_start = start_data[0]
    pb_start = start_data[1]
    w_ref = start_data[2]

    # Find starting indices
    indpa = np.argmin(np.abs(pa - pa_start))
    indpb = np.argmin(np.abs(pb - pb_start))

    if npb == 1:
        # ===== 1D scan =====
        return _trace_1d(wwn, pa, indpa, w_ref, npa, npb)
    else:
        # ===== 2D scan =====
        return _trace_2d(wwn, pa, pb, indpa, indpb, w_ref, npa, npb)


def _trace_1d(wwn, pa, indpa_start, w_ref, npa, npb):
    """Trace along pa (1D scan, pb fixed)."""
    wws = np.zeros((npa, npb), dtype=complex)

    # Find starting mode
    if w_ref.real == 0.0:
        # Match by imag part
        indww = np.argmin(np.abs(wwn[indpa_start, 0, :].imag - w_ref.imag))
    else:
        indww = np.argmin(np.abs(wwn[indpa_start, 0, :].real - w_ref.real))

    ww_start = wwn[indpa_start, 0, indww]
    ws = np.zeros(npa, dtype=complex)
    ws[indpa_start] = ww_start

    jjpa = [indpa_start]
    jjww = [indww]

    # Trace right, then left
    while len(jjpa) < npa:
        if max(jjpa) < npa - 1:
            # Search right
            indm = max(jjpa)
            indpa = indm + 1
            jjpa.append(indpa)
        else:
            # Search left
            indm = min(jjpa)
            indpa = indm - 1
            jjpa = [indpa] + jjpa

        if len(jjpa) <= 2:
            wpred = ws[indm]  # nearest neighbor
        else:
            # Interpolation prediction
            pas_known = np.array([pa[idx] for idx in sorted(set(jjpa) - {indpa})])
            ws_known = np.array([ws[idx] for idx in sorted(set(jjpa) - {indpa})])
            if len(pas_known) >= 2:
                try:
                    interp_real = PchipInterpolator(pas_known, ws_known.real, extrapolate=True)
                    interp_imag = PchipInterpolator(pas_known, ws_known.imag, extrapolate=True)
                    wpred = interp_real(pa[indpa]) + 1j * interp_imag(pa[indpa])
                except Exception:
                    wpred = ws[indm]
            else:
                wpred = ws[indm]

        indww = np.argmin(np.abs(wwn[indpa, 0, :] - wpred))
        ws[indpa] = wwn[indpa, 0, indww]

    wws[:, 0] = ws
    return wws


def _trace_2d(wwn, pa, pb, indpa_start, indpb_start, w_ref, npa, npb):
    """Trace along both pa and pb (2D scan)."""
    wws = np.zeros((npa, npb), dtype=complex)

    # Find starting mode
    if w_ref.real == 0.0:
        indww = np.argmin(np.abs(wwn[indpa_start, indpb_start, :].imag - w_ref.imag))
    else:
        indww = np.argmin(np.abs(wwn[indpa_start, indpb_start, :].real - w_ref.real))

    ww_start = wwn[indpa_start, indpb_start, indww]
    wws[indpa_start, indpb_start] = ww_start

    jjpb = [indpb_start]
    wpredb = ww_start
    indpa0 = indpa_start
    indpb0 = indpb_start

    while len(jjpb) < npb:
        # Trace one pa row at current indpb
        indpa = indpa0
        jjpa = [indpa]
        jstart = True
        ws_row = np.zeros(npa, dtype=complex)
        ws_row[indpa0] = wws[indpa0, indpb0]

        while len(jjpa) < npa:
            if jstart:
                wpred = wpredb
                jstart = False
            else:
                if max(jjpa) < npa - 1:
                    indm = max(jjpa)
                    indpa_n = indm + 1
                    jjpa.append(indpa_n)
                else:
                    indm = min(jjpa)
                    indpa_n = indm - 1
                    jjpa = [indpa_n] + jjpa

                if len(jjpa) <= 2:
                    wpred = ws_row[indm]
                else:
                    known_idx = sorted(set(jjpa) - {indpa_n})
                    pas_known = np.array([pa[idx] for idx in known_idx])
                    ws_known = np.array([ws_row[idx] for idx in known_idx])
                    if len(pas_known) >= 2:
                        try:
                            interp = PchipInterpolator(pas_known, ws_known, extrapolate=True)
                            wpred = interp(pa[indpa_n])
                        except Exception:
                            wpred = ws_row[indm]
                    else:
                        wpred = ws_row[indm]

                indpa = indpa_n

            indww = np.argmin(np.abs(wwn[indpa, indpb0, :] - wpred))
            ws_row[indpa] = wwn[indpa, indpb0, indww]

        wws[:, indpb0] = ws_row

        # Step to next pb
        if max(jjpb) < npb - 1:
            indbm = max(jjpb)
            indpb_n = indbm + 1
            jjpb.append(indpb_n)
        else:
            indbm = min(jjpb)
            indpb_n = indbm - 1
            jjpb = [indpb_n] + jjpb

        indpb0 = indpb_n

        if len(jjpb) > 2:
            pb_known = np.array([pb[idx] for idx in sorted(set(jjpb) - {indpb0})])
            ws_col = np.array([wws[indpa0, idx] for idx in sorted(set(jjpb) - {indpb0})])
            try:
                interp = PchipInterpolator(pb_known, ws_col, extrapolate=True)
                wpredb = interp(pb[indpb0])
            except Exception:
                wpredb = wws[indpa0, indbm]

    return wws
