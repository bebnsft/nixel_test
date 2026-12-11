"""DC output offset per channel, and how it splits into a constant part and a part that scales with gain.

The NYX1 LNA is AC-coupled, so the mean output code (after the HP corner has settled) is the channel's offset
at the ADC: amplifier output offset + ADC offset + anything injected before the gain. Measuring it at several
gains and fitting   offset_at_adc = const + gain x v_in   separates the two:
  const_mv_adc        doesn't scale with gain (output stage / ADC)
  gain_scaling_uv_in  scales with gain, so it's input-referred (charge injection, leakage, switch mismatch)
Ping-pong (dual S/H) offset is reported separately: half the even/odd mean difference.
Headroom = distance from the mean to the nearer rail, minus 4 sigma of noise, as % of full scale.

Code range. The real NYX1 on the SciFi streams UNSIGNED codes whose span is not 2^bits: at 16 kHz / 12-bit with an
80 MHz FPGA clock codes run ~75-5078 (single-slope ADC: the span follows the line time, clk/fs). Treating them as
signed around 0 flags every channel "near rail". code_range="auto" detects unsigned data and uses
[0, max(2^bits - 1, highest code seen)] with mid-scale in the middle; that upper end is an estimate (a lower bound).
"Clipped" is the real rail test: a channel whose samples pile up at one extreme value (>= clip_frac of samples at its
own min or max, with that value in the outer 2 % of the range).
"""
from __future__ import annotations

import numpy as np

from ..recording import Recording
from . import signal as sg


def code_range(x: np.ndarray, bits: int, spec="auto") -> tuple[float, float, str]:
    """(lo, hi, how) of the ADC code range. spec: "auto" | "signed" | [lo, hi] (hi may be None = estimate)."""
    full = 2 ** bits
    if isinstance(spec, (list, tuple)):
        lo, hi = spec
        hi = max(full - 1, float(np.max(x))) if hi is None else hi
        return float(lo), float(hi), "config"
    if spec == "signed" or (spec == "auto" and (np.min(x) < 0 or np.median(x) < full / 8)):
        return -full / 2, full / 2, "signed ±2^bits/2"
    return 0.0, float(max(full - 1, np.max(x))), "unsigned, upper end estimated from data"


def clip_stats(x: np.ndarray, lo: float, hi: float, clip_frac: float = 0.01) -> np.ndarray:
    """Per channel: True if samples pile up at one extreme value (a real rail)."""
    span = hi - lo
    mx, mn = x.max(0), x.min(0)
    at_hi = (x == mx).mean(0) * (mx >= hi - 0.02 * span)
    at_lo = (x == mn).mean(0) * (mn <= lo + 0.02 * span)
    return np.maximum(at_hi, at_lo) >= clip_frac


def offset_rows(rec: Recording, bits: int, adc_fs_v: float = 1.6, settle_s: float = 1.0, layout=None,
                rail_frac: float = 0.4, z_limit: float = 4.0, range_spec="auto", clip_frac: float = 0.01,
                adc_lsb_uv: float | None = None) -> list[dict]:
    """Offsets are relative to mid-scale of the code range (see module doc). adc_lsb_uv (e.g. the self-test's ADC
    LSB) converts codes to mV at the ADC; otherwise adc_fs_v / span is assumed."""
    x = rec.data[int(settle_s * rec.fs):].astype(float)
    if len(x) < 16:
        x = rec.data.astype(float)
    lo, hi, _how = code_range(x, bits, range_spec)
    span, mid = hi - lo, (hi + lo) / 2
    mv_per_code = adc_lsb_uv * 1e-3 if adc_lsb_uv else adc_fs_v / span * 1e3
    mean, ev, od, sd = x.mean(0), x[0::2].mean(0), x[1::2].mean(0), x.std(0)
    pp = (ev - od) / 2
    head = (np.minimum(mean - lo, hi - mean) - 4 * sd) / span * 100
    clipped = clip_stats(x, lo, hi, clip_frac)
    off = mean - mid
    z = sg.robust_z(mean)
    rows = []
    for k in range(rec.n_channels):
        e = int(rec.electrode_ids[k])
        flag = ("flat/dead" if sd[k] == 0 else "clipped" if clipped[k] else
                "near rail" if abs(off[k]) > rail_frac * span else "outlier" if abs(z[k]) > z_limit else "")
        rows.append({"channel": k, "electrode_id": e, "nixel": layout.nixel_of(e) if layout else None,
                     "is_lfp": layout.is_lfp(e) if layout else None, "mean_codes": float(mean[k]),
                     "offset_pct_fs": float(off[k] / span * 100), "offset_mv_adc": float(off[k] * mv_per_code),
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
