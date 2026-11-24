"""Input-referred noise per channel from a Recording.

Pipeline: remove ping-pong offset -> Welch PSD per channel -> divide by gain^2 (codes/V, per channel or scalar)
-> integrate bands -> white floor. Returns rows for the `noise_channel` table and a median spectrum.
"""
from __future__ import annotations

import numpy as np

from ..recording import Recording
from . import signal as sg

DEFAULT_BANDS = {"lfp": (1, 300), "spike": (300, 5000), "full": (1, None)}


def codes_per_v_from(rec: Recording, per_channel=None, nominal_gain_vv=None, adc_fs_v=1.6, bits=None):
    """Pick the best gain available: per-channel measured > device lsb_uv > nominal. Returns (array, source)."""
    n = rec.n_channels
    if per_channel is not None:
        a = np.asarray(per_channel, float)
        return np.where(a > 0, a, np.nan), "internal_dac"
    if rec.lsb_uv:
        return np.full(n, 1 / (rec.lsb_uv * 1e-6)), rec.lsb_source if rec.lsb_source != "unknown" else "device"
    if nominal_gain_vv:
        return np.full(n, nominal_gain_vv * 2 ** bits / adc_fs_v), "nominal"
    raise ValueError("no gain information: supply per_channel, lsb_uv or nominal_gain_vv")


def noise_rows(rec: Recording, codes_per_v, band_hz=(None, None), bands=None, psd_resolution_hz=1.0, layout=None):
    """-> (rows, (f, median_asd_v_per_rthz)). band_hz = read-back (low, high) cutoffs bound the 'full' band."""
    bands = bands or DEFAULT_BANDS
    x, pp = sg.remove_pingpong(rec.data)
    f, p = sg.psd(x, rec.fs, psd_resolution_hz)
    cpv = np.broadcast_to(np.asarray(codes_per_v, float), (rec.n_channels,))
    p_in = p / cpv[None, :] ** 2
    lo_bw = band_hz[0] or 0.5
    hi_bw = band_hz[1] or rec.fs / 2
    vr = {}
    for name, (lo, hi) in bands.items():
        vr[name] = sg.band_rms(f, p_in, max(lo, lo_bw, 0.5), min(hi or hi_bw, hi_bw), fs=rec.fs) * 1e6
    m = (f > 0.1 * hi_bw) & (f < 0.3 * hi_bw)
    floor = np.sqrt(np.mean(p_in[m], 0)) * 1e9 if m.any() else np.full(rec.n_channels, np.nan)
    raw_std = rec.data.std(0)
    refs = rec.reference_ids if rec.reference_ids is not None else np.full(rec.n_channels, -1)
    rows = []
    for k in range(rec.n_channels):
        e = int(rec.electrode_ids[k])
        rows.append({"channel": k, "electrode_id": e, "reference_id": int(refs[k]),
                     "nixel": layout.nixel_of(e) if layout else None, "is_lfp": layout.is_lfp(e) if layout else None,
                     "codes_per_uv": float(cpv[k]) * 1e-6, **{f"vrms_{n}_uv": float(v[k]) for n, v in vr.items()},
                     "white_floor_nv_rthz": float(floor[k]), "pingpong_codes": float(pp[k]), "flat": bool(raw_std[k] == 0)})
    return rows, (f, np.nanmedian(np.sqrt(p_in), 1))


def flag_rows(rows, z_limit=4.0, key="vrms_full_uv"):
    """Adds 'flag' in place: flat/dead, noisy, low (robust z of log noise)."""
    v = np.array([r[key] for r in rows], float)
    z = sg.robust_z(np.log10(np.where(v > 0, v, np.nan)))
    for r, zz in zip(rows, z):
        r["flag"] = "flat/dead" if r["flat"] else ("noisy" if zz > z_limit else ("low" if zz < -z_limit else ""))
    return [r for r in rows if r["flag"]]
