"""Per-channel gain from a recording of on-chip test-DAC steps (vDAC7 stepped against vDAC8, 540 µV/code).

Edges are found in the data (median normalized |diff| across channels), so host timing jitter doesn't matter.
Step height = mean(after) - mean(before) in short windows; first-order HP droop at the window centre is undone
with the read-back HP corner.
"""
from __future__ import annotations

import numpy as np

from ..recording import Recording
from . import signal as sg

DAC_V_PER_CODE = 540e-6


def gain_from_steps(rec: Recording, step_codes: int, half_period_s: float, f_hp_hz: float,
                    guard_s=0.0005, window_s=0.001) -> dict:
    x, _ = sg.remove_pingpong(rec.data)
    fs = rec.fs
    edges = sg.find_edges(x, fs, 0.5 * half_period_s)
    w, guard = max(2, int(window_s * fs)), max(1, int(guard_s * fs))
    h = sg.step_heights(x, edges, guard=guard, win=w)
    if len(h) < 4:
        return {"ok": False, "message": f"only {len(h)} usable edges", "n_edges": len(h)}
    droop = float(np.exp((guard + w / 2) / fs * 2 * np.pi * f_hp_hz))
    codes = np.median(np.abs(h), 0) * droop
    cpv = codes / (step_codes * DAC_V_PER_CODE)
    return {"ok": True, "codes_per_v": cpv, "n_edges": len(h), "droop_corr": droop, "step_codes": step_codes, "hp_used_hz": f_hp_hz}


def gain_rows(rec: Recording, result: dict, bits: int, adc_fs_v: float = 1.6):
    rows = []
    for k in range(rec.n_channels):
        cpv = float(result["codes_per_v"][k])
        rows.append({"channel": k, "electrode_id": int(rec.electrode_ids[k]), "codes_per_uv": cpv * 1e-6,
                     "gain_vv_est": cpv * adc_fs_v / 2 ** bits, "step_codes": result["step_codes"],
                     "n_edges": result["n_edges"], "hp_used_hz": result["hp_used_hz"], "droop_corr": result["droop_corr"]})
    return rows


def step_codes_per_channel(rec: Recording, half_period_s: float, f_hp_hz: float, guard_s=0.0005, window_s=0.001) -> dict:
    """Droop-corrected step height per channel (codes) for a square-wave test-DAC recording of unknown amplitude."""
    res = gain_from_steps(rec, 1, half_period_s, f_hp_hz, guard_s, window_s)
    if not res["ok"]:
        return res
    return {**res, "codes": res["codes_per_v"] * DAC_V_PER_CODE}
