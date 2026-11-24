"""Measured band edges, two independent ways.

1. Step method (needs the on-chip test DAC). A square wave of half-period T is applied; edges are found in the data.
   - HP corner: after an edge the AC-coupled output decays to the channel's DC level as exp(-t/tau);
     a log-linear fit over the decaying part gives tau, and f_hp = 1 / (2 pi tau).
   - LP corner and |H(f)|: the edge-aligned, sign-aligned average step response is differentiated (= impulse
     response) and Fourier-transformed. |H| is normalized to its passband peak; f_lp is the -3 dB crossing above it.
     Edges are aligned to whole samples, so on real silicon a step lands anywhere inside a sample period; that
     smears |H| by sinc(f/fs) (-0.9 dB at fs/4). Set subsample_correction=True to divide it out.
2. Noise method (any tier, inputs shorted). The amplifier's own noise is the test signal: PSD(f) =
   A (1 + fk/f) / (1 + (f/fc)^(2n)) + Q, fitted per channel on log-binned spectra for n = 1, 2, 3.
   Corners above 0.8 x Nyquist are reported as NaN (aliased, not measurable).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from ..recording import Recording
from . import signal as sg


# ---------------------------------------------------------------- step method
def step_response(rec: Recording, half_period_s: float, pre_s: float = 0.002):
    """-> dict(t_s, avg (n, ch) sign-aligned & centred on each channel's DC level, n_edges, fs) or ok=False."""
    x, _ = sg.remove_pingpong(rec.data)
    fs = rec.fs
    edges = sg.find_edges(x, fs, 0.5 * half_period_s)
    if len(edges) < 3:
        return {"ok": False, "message": f"only {len(edges)} edges found", "n_edges": len(edges)}
    sep = int(np.median(np.diff(edges))) if len(edges) > 1 else int(half_period_s * fs)
    pre = max(2, int(pre_s * fs))
    L = max(8, sep - pre - 2)
    xc = x - np.median(x, 0)                       # DC level = asymptote of the decay (square wave is symmetric)
    signs = sg.edge_signs(x, edges)
    segs = [s * xc[k - pre:k + L] for k, s in zip(edges, signs) if k - pre >= 0 and k + L <= len(x)]
    if len(segs) < 2:
        return {"ok": False, "message": "edges too close to the ends of the recording", "n_edges": len(segs)}
    avg = np.mean(segs, 0)
    return {"ok": True, "t_s": (np.arange(-pre, L)) / fs, "avg": avg, "pre": pre, "n_edges": len(segs), "fs": fs}


def hp_from_step(sr: dict, f_lp_hint_hz: float | None = None, min_frac: float = 0.08) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tau (s), f_hp (Hz), r2 per channel from the decaying part of the averaged step response."""
    t, y, pre, fs = sr["t_s"], sr["avg"], sr["pre"], sr["fs"]
    start = pre + max(3, int(5 / (2 * np.pi * (f_lp_hint_hz or fs / 4)) * fs))   # 5 LP time constants past the edge
    n_ch = y.shape[1]
    tau, r2 = np.full(n_ch, np.nan), np.full(n_ch, np.nan)
    for k in range(n_ch):
        seg, tt = y[start:, k], t[start:]
        if not len(seg) or seg[0] <= 0:
            continue
        m = seg > min_frac * seg[0]
        idx = np.argmin(m) if not m.all() else len(m)          # contiguous run from the start
        if idx < 6:
            continue
        fit = sg.linfit(tt[:idx], np.log(seg[:idx]))
        if fit["slope"] < 0:
            tau[k], r2[k] = -1 / fit["slope"], fit["r2"]
    return tau, 1 / (2 * np.pi * tau), r2


def h_from_step(sr: dict, subsample_correction: bool = False):
    """-> f (Hz), |H| normalized per channel (n_f, ch), passband index. Uses the impulse response = d(step)/dt."""
    y, fs = sr["avg"], sr["fs"]
    h = np.diff(y, axis=0)
    n = len(h)
    w = np.ones(n)
    tail = n // 4                                   # taper the end so the HP tail doesn't ring
    w[-tail:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, tail)))
    H = np.abs(np.fft.rfft(h * w[:, None], axis=0))
    f = np.fft.rfftfreq(n, 1 / fs)
    if subsample_correction:
        H = H / np.maximum(np.sinc(f / fs), 1e-3)[:, None]
    return f, H


def lp_from_h(f, H, f_min_hz: float):
    """-3 dB crossing above the passband peak, per channel (NaN if |H| never drops 3 dB below Nyquist)."""
    out = np.full(H.shape[1], np.nan)
    m0 = f >= f_min_hz
    for k in range(H.shape[1]):
        hk = H[:, k]
        if not m0.any():
            continue
        i_pk = np.argmax(np.where(m0, hk, -np.inf))
        band = m0 & (f >= f[i_pk] / 2) & (f <= f[i_pk] * 2)
        ref = np.median(hk[band]) if band.sum() >= 3 else hk[i_pk]
        target = ref / np.sqrt(2)
        below = np.where((f > f[i_pk]) & (hk < target))[0]
        if below.size:
            j = below[0]
            f0, f1, h0, h1 = f[j - 1], f[j], hk[j - 1], hk[j]
            out[k] = f0 + (h0 - target) / (h0 - h1) * (f1 - f0) if h0 != h1 else f1
    return out


def curve_rows(f, mag, fmin, n_bins=80):
    """mag (n_f, ch) linear, normalized -> rows of median / p5 / p95 in dB on log bins."""
    db = 20 * np.log10(np.maximum(mag, 1e-12))
    m = f >= fmin
    fc, med = sg.log_bins(f[m], np.nanmedian(db[m], 1), n_bins)
    _, lo = sg.log_bins(f[m], np.nanpercentile(db[m], 5, axis=1), n_bins)
    _, hi = sg.log_bins(f[m], np.nanpercentile(db[m], 95, axis=1), n_bins)
    return [{"freq_hz": float(a), "mag_db_median": float(b), "mag_db_p5": float(c), "mag_db_p95": float(d)}
            for a, b, c, d in zip(fc, med, lo, hi)]


# ---------------------------------------------------------------- noise method
def _model(logf, logA, logfk, logfc, logQ, n):
    f = np.exp(logf)
    return np.log(np.exp(logA) * (1 + np.exp(logfk) / f) / (1 + (f / np.exp(logfc)) ** (2 * n)) + np.exp(logQ))


def _fit(lf, ly, n, p0, lo, hi):
    g = lambda lf_, a, b, c, d: _model(lf_, a, b, c, d, n)   # noqa: E731
    popt, _ = curve_fit(g, lf, ly, p0=p0, bounds=(lo, hi), maxfev=2000)
    return popt, float(np.sum((g(lf, *popt) - ly) ** 2))


def lp_from_noise(rec: Recording, f_hp_hz: float | None = None, resolution_hz: float = 2.0, n_bins: int = 70,
                  orders=(1, 2, 3), fit_max_frac_nyq: float = 0.75, valid_max_frac_nyq: float = 0.6):
    """-> f_lp (Hz), order, (f_bins, median_psd, median_fit, fc, order) per channel.
    The order is chosen on the median channel (lowest order unless a higher one cuts the error by > 10 %), then every
    channel is fitted with that order. The fit stops at fit_max_frac_nyq because near Nyquist the sampled spectrum stops
    looking like the analog filter (aliasing on silicon); corners above valid_max_frac_nyq x Nyquist come back NaN."""
    x, _ = sg.remove_pingpong(rec.data)
    f, p = sg.psd(x, rec.fs, resolution_hz)
    nyq = rec.fs / 2
    fmin = max(4 * (f_hp_hz or 1.0), 20.0, f[1])
    m = (f >= fmin) & (f <= fit_max_frac_nyq * nyq)
    fb, pb = sg.log_bins(f[m], p[m], n_bins)
    lf = np.log(fb)
    n_ch = p.shape[1]
    fc_out, n_out = np.full(n_ch, np.nan), np.full(n_ch, -1)
    lo = [-50, np.log(0.01), np.log(fmin), -60]
    hi = [50, np.log(nyq), np.log(5 * nyq), 50]
    med = np.nanmedian(pb, 1)
    if not np.all(np.isfinite(med)) or np.any(med <= 0):
        return fc_out, n_out, None
    lym = np.log(med)
    best = None
    for n in orders:
        fits = []
        for fc0 in (3 * fmin, 0.15 * nyq, 0.4 * nyq):            # multi-start: the log model has local minima
            p0 = list(np.clip([lym[:5].mean(), np.log(fmin), np.log(fc0), lym.min() - 2], np.array(lo) + 1e-6, np.array(hi) - 1e-6))
            try:
                fits.append(_fit(lf, lym, n, p0, lo, hi))
            except Exception:
                continue
        if not fits:
            continue
        popt, sse = min(fits, key=lambda t: t[1])
        if best is None or sse < best[0] * 0.9:
            best = (sse, n, popt)
    if best is None:
        return fc_out, n_out, None
    _, n, pmed = best
    fc_med = float(np.exp(pmed[2]))
    best_med = (fb, med, np.exp(_model(lf, *pmed, n)), fc_med, n)
    for k in range(n_ch):
        y = pb[:, k]
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            continue
        ly = np.log(y)
        p0k = [pmed[0] + (ly[:5].mean() - lym[:5].mean()), pmed[1], pmed[2], pmed[3] + (ly[-3:].mean() - lym[-3:].mean())]
        p0k = list(np.clip(p0k, np.array(lo) + 1e-6, np.array(hi) - 1e-6))
        try:
            popt, _ = _fit(lf, ly, n, p0k, lo, hi)
        except Exception:
            continue
        fc = float(np.exp(popt[2]))
        if fc < valid_max_frac_nyq * nyq:
            fc_out[k], n_out[k] = fc, n
    return fc_out, n_out, best_med
