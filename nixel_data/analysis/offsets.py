"""DC output offset per channel, and how it splits into a constant part and a part that scales with gain.

The NYX1 LNA is AC-coupled, so the mean output code (after the HP corner has settled) is the channel's offset
at the ADC: amplifier output offset + ADC offset + anything injected before the gain. Measuring it at several
gains and fitting   offset_at_adc = const + gain x v_in   separates the two:
  const_mv_adc        doesn't scale with gain (output stage / ADC)
  gain_scaling_uv_in  scales with gain, so it's input-referred (charge injection, leakage, switch mismatch)
Ping-pong (dual S/H) offset is reported separately: half the even/odd mean difference.
Headroom = distance from the mean to the nearer rail, minus 4 sigma of noise, as % of full scale.
"""
from __future__ import annotations

import numpy as np

from ..recording import Recording
from . import signal as sg


def offset_rows(rec: Recording, bits: int, adc_fs_v: float = 1.6, settle_s: float = 1.0, layout=None,
                rail_frac: float = 0.4, z_limit: float = 4.0) -> list[dict]:
    x = rec.data[int(settle_s * rec.fs):].astype(float)
    if len(x) < 16:
        x = rec.data.astype(float)
    fs_codes = 2 ** bits
    mean, ev, od, sd = x.mean(0), x[0::2].mean(0), x[1::2].mean(0), x.std(0)
    pp = (ev - od) / 2
    head = (fs_codes / 2 - np.abs(mean) - 4 * sd) / fs_codes * 100
    z = sg.robust_z(mean)
    rows = []
    for k in range(rec.n_channels):
        e = int(rec.electrode_ids[k])
        flag = "flat/dead" if sd[k] == 0 else ("near rail" if abs(mean[k]) > rail_frac * fs_codes else
                                               ("outlier" if abs(z[k]) > z_limit else ""))
        rows.append({"channel": k, "electrode_id": e, "nixel": layout.nixel_of(e) if layout else None,
                     "is_lfp": layout.is_lfp(e) if layout else None, "mean_codes": float(mean[k]),
                     "offset_pct_fs": float(mean[k] / fs_codes * 100), "offset_mv_adc": float(mean[k] * adc_fs_v / fs_codes * 1e3),
                     "even_mean_codes": float(ev[k]), "odd_mean_codes": float(od[k]), "pingpong_codes": float(pp[k]),
                     "std_codes": float(sd[k]), "headroom_pct_fs": float(head[k]), "flag": flag})
    return rows


def offset_model(rows: list[dict]) -> list[dict]:
    """rows: offset_channel rows across >= 2 gains (needs gain_rb). -> offset_model_channel rows."""
    by = {}
    for r in rows:
        if r.get("gain_rb") is not None and np.isfinite(r["offset_mv_adc"]) and r.get("flag") != "flat/dead":
            by.setdefault(r["channel"], []).append(r)
    out = []
    for ch, rs in sorted(by.items()):
        g = np.array([r["gain_rb"] for r in rs], float)
        y = np.array([r["offset_mv_adc"] for r in rs], float)
        if len(np.unique(g)) < 2:
            continue
        f = sg.linfit(g, y)
        r0 = rs[0]
        out.append({"channel": ch, "electrode_id": r0["electrode_id"], "nixel": r0.get("nixel"), "is_lfp": r0.get("is_lfp"),
                    "const_mv_adc": float(f["intercept"]), "gain_scaling_uv_in": float(f["slope"] * 1e3),
                    "gain_scaling_se_uv": float(f["slope_se"] * 1e3), "r2": float(f["r2"]), "n_gains": int(len(np.unique(g)))})
    return out
