"""Transfer-curve linearity from test-DAC square waves of increasing amplitude (one recording per level).

The LNA is AC-coupled, so DC levels can't be held: each level is a square wave whose edges step the input by
`dac_step_codes x 540 µV`. Step heights are measured in the data (gain.step_codes_per_channel, droop-corrected),
so each level gives one (input µV, output codes) point per channel. Then per channel:
  gain          least-squares slope through every unclipped level (codes per µV)
  INL           largest residual from that line, as % of ADC full scale (2^bits codes)
  compression   top unclipped level vs the small-signal slope (levels <= 30 % FS); negative = gain drops at large signals
Limits: the DAC's own linearity is part of the result; a 1-code DAC step at high gain is already a big fraction of FS.
"""
from __future__ import annotations

import numpy as np

from ..recording import Recording
from . import gain as gain_an
from . import signal as sg


def clipped_channels(rec: Recording, bits: int, margin_codes: int = 1) -> np.ndarray:
    hi, lo = 2 ** (bits - 1) - 1 - margin_codes, -(2 ** (bits - 1)) + margin_codes
    return (rec.data >= hi).any(0) | (rec.data <= lo).any(0)


def level_points(rec: Recording, dac_step_codes: int, half_period_s: float, f_hp_hz: float, bits: int,
                 guard_s=0.0005, window_s=0.001) -> tuple[list[dict], str]:
    """One recording at one DAC level -> per-channel points. Returns (rows, message); rows empty on failure."""
    res = gain_an.step_codes_per_channel(rec, half_period_s, f_hp_hz, guard_s, window_s)
    if not res["ok"]:
        return [], res["message"]
    clip = clipped_channels(rec, bits)
    fs_codes = 2 ** bits
    vin_uv = dac_step_codes * gain_an.DAC_V_PER_CODE * 1e6
    rows = [{"channel": k, "electrode_id": int(rec.electrode_ids[k]), "dac_step_codes": int(dac_step_codes), "input_uv": vin_uv,
             "output_codes": float(res["codes"][k]), "output_frac_fs": float(res["codes"][k] / fs_codes), "clipped": bool(clip[k])}
            for k in range(rec.n_channels)]
    return rows, ""


def fit_channel(input_uv, output_codes, clipped, bits: int, small_frac: float = 0.3) -> dict:
    x, y, c = np.asarray(input_uv, float), np.asarray(output_codes, float), np.asarray(clipped, bool)
    m = ~c & np.isfinite(y) & (x > 0)
    fs_codes = 2 ** bits
    out = {"n_levels": int(m.sum()), "max_level_frac_fs": float(np.nanmax(y[m]) / fs_codes) if m.any() else np.nan}
    if m.sum() < 3:
        return {**out, "codes_per_uv": np.nan, "intercept_codes": np.nan, "inl_pct_fs": np.nan, "max_dev_codes": np.nan,
                "compression_pct": np.nan, "flag": "too few unclipped levels"}
    xs, ys = x[m], y[m]
    fit = sg.linfit(xs, ys)
    res = ys - (fit["slope"] * xs + fit["intercept"])
    small = ys / fs_codes <= small_frac
    if small.sum() >= 2:
        g0 = sg.linfit(xs[small], ys[small])["slope"]
    else:
        g0 = ys[np.argmin(xs)] / xs[np.argmin(xs)]
    top = np.argmax(xs)
    comp = (ys[top] / (g0 * xs[top]) - 1) * 100 if g0 else np.nan
    return {**out, "codes_per_uv": float(fit["slope"]), "intercept_codes": float(fit["intercept"]),
            "inl_pct_fs": float(np.max(np.abs(res)) / fs_codes * 100), "max_dev_codes": float(np.max(np.abs(res))),
            "compression_pct": float(comp), "flag": ""}


def channel_rows(points: list[dict], bits: int, adc_fs_v: float, layout=None, inl_limit_pct=1.0) -> list[dict]:
    """points: linearity_point rows for one config (all levels). -> linearity_channel rows."""
    by = {}
    for p in points:
        by.setdefault(p["channel"], []).append(p)
    rows = []
    for ch, ps in sorted(by.items()):
        f = fit_channel([p["input_uv"] for p in ps], [p["output_codes"] for p in ps], [p["clipped"] for p in ps], bits)
        e = ps[0]["electrode_id"]
        cpv = f["codes_per_uv"] * 1e6
        if not f["flag"] and f["inl_pct_fs"] > inl_limit_pct:
            f["flag"] = "inl"
        rows.append({"channel": ch, "electrode_id": e, "nixel": layout.nixel_of(e) if layout else None,
                     "is_lfp": layout.is_lfp(e) if layout else None, **f,
                     "gain_vv_est": cpv * adc_fs_v / 2 ** bits if np.isfinite(cpv) else np.nan})
    return rows


def plan_levels(fracs, gain_vv: float, bits: int, adc_fs_v: float, base_code: int,
                code_min: int = 371, code_max: int = 3703) -> list[tuple[float, int]]:
    """Target fractions of the largest clip-free step -> distinct DAC step sizes (codes) the DAC can make.
    Largest clip-free step = half the ADC span: once the HP corner has settled between edges, the output jumps from
    its DC level by the full step, so a step bigger than FS/2 hits a rail. Fractions > 1 overdrive on purpose."""
    room = code_max - base_code
    out, seen = [], set()
    for fr in fracs:
        step = int(round(fr * adc_fs_v / 2 / (gain_vv * gain_an.DAC_V_PER_CODE)))
        step = int(np.clip(step, 1, room))
        if step not in seen:
            seen.add(step)
            out.append((fr, step))
    return out
