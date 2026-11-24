"""Noise spectrum on log bins, and narrow-band spurs.

psd_rows   median / 5th / 95th percentile ASD across channels on log-spaced bins (input-referred when gain is
           known, always in codes), plus the coherent (common-mode) fraction per bin.
spurs      bins that stand `prominence_db` above a running-median floor, either in the mean PSD across channels or in
           at least 10 % of channels individually (so a tone on one panel still shows). For each:
           amplitude (power above the floor, integrated over the peak, median over the channels that show it),
           prevalence (share of channels where the same bin stands >= half the prominence above that channel's own floor), coherent fraction (how much of
           it is identical on every channel: supply / reference / pickup vs per-channel), and a family guess:
           mains harmonic, fs/n, or unknown. Ping-pong (fs/2) is removed before the PSD and reported by `noise`.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from . import signal as sg


def psd_rows(f, p_codes, coh, codes_per_v=None, n_bins=150, fmin=1.0):
    """p_codes: (n_f, ch) codes^2/Hz. -> noise_psd rows."""
    m = f >= fmin
    asd_c = np.sqrt(p_codes[m])
    fc, med_c = sg.log_bins(f[m], np.nanmedian(asd_c, 1), n_bins)
    _, coh_b = sg.log_bins(f[m], coh[m], n_bins)
    if codes_per_v is not None:
        cpv = np.broadcast_to(np.asarray(codes_per_v, float), (p_codes.shape[1],))
        asd_v = asd_c / cpv[None, :] * 1e9
        _, med = sg.log_bins(f[m], np.nanmedian(asd_v, 1), n_bins)
        _, lo = sg.log_bins(f[m], np.nanpercentile(asd_v, 5, axis=1), n_bins)
        _, hi = sg.log_bins(f[m], np.nanpercentile(asd_v, 95, axis=1), n_bins)
    else:
        med = lo = hi = np.full(len(fc), np.nan)
    return [{"freq_hz": float(a), "asd_nv_rthz_median": float(b), "asd_nv_rthz_p5": float(c), "asd_nv_rthz_p95": float(d),
             "asd_codes_rthz_median": float(e), "coherent_frac": float(g)}
            for a, b, c, d, e, g in zip(fc, med, lo, hi, med_c, coh_b)]


def family(freq, fs, mains_hz=60.0, df=1.0, max_harm=60):
    tol = max(1.0, 1.5 * df)
    k = round(freq / mains_hz)
    if 1 <= k <= max_harm and abs(freq - k * mains_hz) <= tol:
        return f"mains x{k}" if k > 1 else "mains"
    for n in (2, 3, 4, 5, 6, 8, 10, 12, 16, 32):
        if abs(freq - fs / n) <= tol:
            return f"fs/{n}"
    return "unknown"


def spurs(f, p_codes, coh, fs, codes_per_v=None, prominence_db=10.0, floor_bins=41, max_spurs=25, mains_hz=60.0,
          fmin=2.0, nyq_guard=0.02):
    """-> spur rows sorted by prominence (rank 1 = strongest)."""
    df = f[1] - f[0]
    mean_p = np.nanmean(p_codes, 1)
    floor = np.exp(median_filter(np.log(np.maximum(mean_p, 1e-30)), size=floor_bins, mode="nearest"))
    prom_mean = 10 * np.log10(np.maximum(mean_p, 1e-30) / floor)
    ch_floor = np.exp(median_filter(np.log(np.maximum(p_codes, 1e-30)), size=(floor_bins, 1), mode="nearest"))
    ch_prom = 10 * np.log10(np.maximum(p_codes, 1e-30) / ch_floor)
    prom = np.maximum(prom_mean, np.percentile(ch_prom, 90, axis=1))
    ok = (f >= fmin) & (f <= fs / 2 * (1 - nyq_guard))
    peaks, _ = find_peaks(np.where(ok, prom, 0), height=prominence_db, distance=3)
    if not len(peaks):
        return []
    cpv = np.broadcast_to(np.asarray(codes_per_v, float), (p_codes.shape[1],)) if codes_per_v is not None else None
    rows = []
    for i in peaks:
        sl = slice(max(0, i - 2), i + 3)
        excess = np.maximum(p_codes[sl] - ch_floor[sl], 0).sum(0) * df          # per channel, codes^2
        has = ch_prom[i] >= prominence_db / 2                                   # amplitude where the tone is present
        has = has if has.any() else np.ones_like(has)
        amp_c = float(np.sqrt(np.median(excess[has])))
        amp_v = float(np.median(np.sqrt(excess[has]) / cpv[has]) * 1e6) if cpv is not None else np.nan
        rows.append({"freq_hz": float(f[i]), "family": family(f[i], fs, mains_hz, df), "prominence_db": float(prom[i]),
                     "amp_codes_rms": amp_c, "amp_uvrms": amp_v,
                     "prevalence_frac": float(np.mean(ch_prom[i] >= prominence_db / 2)), "coherent_frac": float(coh[i])})
    rows.sort(key=lambda r: -r["prominence_db"])
    rows = rows[:max_spurs]
    for k, r in enumerate(rows, 1):
        r["rank"] = k
    return rows
