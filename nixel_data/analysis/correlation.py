"""Channel-to-channel structure of the noise, and test-DAC crosstalk.

correlation  (any tier; best with inputs shorted) — band-pass each channel, then:
  r matrix          Pearson correlation between every pair of channels
  common-mode share fraction of each channel's variance that is shared by all channels,
                    estimated as (N var(mean) / mean(var) - 1) / (N - 1): 0 = independent, 1 = identical
  pc1               variance share of the first principal component (common mode or a large group)
  per channel       correlation with the leave-one-out mean of all others, and the most-correlated partner
  Neighbour pairs are measuring electrodes within 2 grid steps on the same panel.

crosstalk  (registers) — aggressors driven by the test DAC square wave, victims with inputs shorted to substrate.
  The aggressor waveform (median over aggressor channels) is the reference; each victim is projected onto it
  (lock-in, so host timing doesn't matter). coupling = victim codes per aggressor code = input-referred ratio when
  both sides run at the same gain. The floor comes from the spread of the same projection over 8 time segments.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from ..recording import Recording
from . import signal as sg


def _band(x, fs, band):
    lo, hi = band
    hi = min(hi or fs / 2 * 0.95, fs / 2 * 0.95)
    lo = max(lo or 0.5, 0.1)
    sos = signal.butter(4, [lo, hi], "bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=0)
    trim = int(min(len(y) // 6, 1.0 / lo * fs))              # filter edge transients differ per channel: drop them
    return y[trim:len(y) - trim]


def _neighbors(eids, layout, max_steps=2):
    n = len(eids)
    pos = np.array([layout.rc_of(int(e)) for e in eids])     # (panel, row, col)
    same = pos[:, 0][:, None] == pos[:, 0][None, :]
    d = np.maximum(np.abs(pos[:, 1][:, None] - pos[:, 1][None, :]), np.abs(pos[:, 2][:, None] - pos[:, 2][None, :]))
    nb = same & (d <= max_steps) & ~np.eye(n, dtype=bool)
    return nb, same & ~np.eye(n, dtype=bool)


def correlation(rec: Recording, band=(1, None), layout=None, codes_per_v=None, skip_s: float = 0.5):
    """-> (summary dict, channel rows, R matrix, used mask)."""
    x, _ = sg.remove_pingpong(rec.data)
    x = x[int(skip_s * rec.fs):]
    used = (rec.data.std(0) > 0)
    xb = _band(x[:, used], rec.fs, band)
    n = int(used.sum())
    var = xb.var(0)
    R = np.corrcoef(xb, rowvar=False)
    off = ~np.eye(n, dtype=bool)
    absr = np.abs(R[off])
    cm = xb.mean(1)
    cm_share = float(np.clip((n * cm.var() / var.mean() - 1) / (n - 1), 0, 1)) if n > 1 else np.nan
    ev = np.linalg.eigvalsh(R)
    summ = {"n_used": n, "mean_abs_r": float(absr.mean()), "median_abs_r": float(np.median(absr)),
            "cm_var_frac": cm_share, "pc1_var_frac": float(ev[-1] / n),
            "mean_abs_r_neighbor": np.nan, "mean_abs_r_same_panel": np.nan, "mean_abs_r_other_panel": np.nan, "cm_uvrms": np.nan}
    eids = np.asarray(rec.electrode_ids)[used]
    if layout is not None:
        nb, same = _neighbors(eids, layout)
        other = ~same & off
        A = np.abs(R)
        summ.update(mean_abs_r_neighbor=float(A[nb].mean()) if nb.any() else np.nan,
                    mean_abs_r_same_panel=float(A[same].mean()) if same.any() else np.nan,
                    mean_abs_r_other_panel=float(A[other].mean()) if other.any() else np.nan)
    if codes_per_v is not None:
        cpv = np.broadcast_to(np.asarray(codes_per_v, float), (rec.n_channels,))[used]
        summ["cm_uvrms"] = float(np.sqrt(cm_share * np.nanmean(var / cpv ** 2)) * 1e6)
    z = (xb - xb.mean(0)) / np.sqrt(var)
    tot = z.sum(1)
    rows, idx = [], np.where(used)[0]
    Rm = np.where(off, np.abs(R), -1)
    for j, k in enumerate(idx):
        others = tot - z[:, j]
        r_cm = float(np.corrcoef(z[:, j], others)[0, 1])
        p = int(np.argmax(Rm[j]))
        e = int(rec.electrode_ids[k])
        rows.append({"channel": int(k), "electrode_id": e, "nixel": layout.nixel_of(e) if layout else None,
                     "is_lfp": layout.is_lfp(e) if layout else None, "r_to_cm": r_cm, "max_abs_r": float(Rm[j, p]),
                     "partner_electrode_id": int(eids[p])})
    return summ, rows, R, used


def cm_spectrum(rec: Recording, resolution_hz: float = 1.0):
    """-> f, mean channel PSD, PSD of the channel mean, coherent fraction per frequency (codes^2/Hz)."""
    x, _ = sg.remove_pingpong(rec.data)
    used = rec.data.std(0) > 0
    x = x[:, used]
    n = x.shape[1]
    f, p = sg.psd(x, rec.fs, resolution_hz)
    _, pm = sg.psd(x.mean(1), rec.fs, resolution_hz)
    mean_p = p.mean(1)
    coh = np.clip((n * pm / np.maximum(mean_p, 1e-30) - 1) / max(n - 1, 1), 0, 1)
    return f, mean_p, pm, coh, p


def crosstalk(rec: Recording, aggressor: np.ndarray, n_segments: int = 8, hp_hz: float = 1.0):
    """aggressor: bool mask over channels. -> per-victim dict(coupling_ratio, coupling_db, floor_db, resolved) + ref amplitude."""
    x, _ = sg.remove_pingpong(rec.data)
    sos = signal.butter(2, hp_hz, "high", fs=rec.fs, output="sos")
    x = signal.sosfiltfilt(sos, x, axis=0)
    live = rec.data.std(0) > 0
    agg = aggressor & live
    vic = ~aggressor & live
    if agg.sum() == 0 or vic.sum() == 0:
        raise ValueError("need live aggressor and victim channels")
    ref = np.median(x[:, agg], 1)
    rr = float(ref @ ref)
    out = {}
    seg = np.array_split(np.arange(len(ref)), n_segments)
    for k in np.where(vic)[0]:
        v = x[:, k]
        beta = float(v @ ref / rr)
        bs = [float(v[s] @ ref[s] / max(ref[s] @ ref[s], 1e-30)) for s in seg]
        sd = float(np.std(bs, ddof=1) / np.sqrt(len(bs)))
        floor = 3 * sd
        out[int(k)] = {"coupling_ratio": beta, "coupling_db": 20 * np.log10(max(abs(beta), 1e-12)),
                       "floor_db": 20 * np.log10(max(floor, 1e-12)), "resolved": bool(abs(beta) > floor)}
    return out, float(np.sqrt(rr / len(ref)))
