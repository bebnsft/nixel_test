"""A-B-A power deltas from meter readings (rows of power_reading) and their conversion to chip power.

Board = LDOs + USB bridge + NYX1, so a mA at VBUS ~ a mA at the chip rails.
  analog knobs (gain, cutoffs) -> 2.5 V rails only -> P = 2.5 V x dI (exact)
  mode / channel count         -> mixed 1.2/2.5 V rails -> range [1.2, 2.5] V x dI, point at 1.94 V (datasheet split)
"""
from __future__ import annotations

import numpy as np

ANALOG = {"gain", "low_cutoff_hz", "high_cutoff_hz"}
V_MIXED_POINT = 1.94


def detection_limit_ma(resolution_ma: float, readings_per_point: int, a_values) -> tuple[float, float]:
    a = np.asarray(a_values, float)
    scatter = float(np.std(np.diff(a)) / np.sqrt(2)) if len(a) > 2 else 0.0
    q = resolution_ma / np.sqrt(12)
    return float(2 * np.sqrt(1.5) * np.sqrt(q ** 2 + scatter ** 2) / np.sqrt(readings_per_point)), scatter


def aba_deltas(readings: list[dict], limit_ma: float) -> list[dict]:
    """readings in measurement order; every 'B' must sit between two 'A' readings."""
    out = []
    for i, b in enumerate(readings):
        if b["kind"] != "B":
            continue
        a0 = next(r for r in reversed(readings[:i]) if r["kind"] == "A")
        a1 = next((r for r in readings[i + 1:] if r["kind"] == "A"), a0)
        d = b["i_ma"] - (a0["i_ma"] + a1["i_ma"]) / 2
        e = float(np.sqrt(b["i_std_ma"] ** 2 / b["n"] + (a0["i_std_ma"] ** 2 + a1["i_std_ma"] ** 2) / (4 * a0["n"])))
        row = {"param": b["param"], "value": b["value"], "config_key": b.get("config_key"), "delta_ma": d, "delta_err_ma": e,
               "resolved": bool(abs(d) > max(limit_ma, 2 * e)), "detection_limit_ma": limit_ma,
               "a_drift_ma": a1["i_ma"] - a0["i_ma"], "payload_mbps": b.get("payload_mbps")}
        out.append({**row, **chip_power(b["param"], d)})
    return out


def chip_power(param: str, delta_ma: float) -> dict:
    if param in ANALOG:
        p = 2.5 * delta_ma
        return {"chip_p_mw": p, "chip_p_lo_mw": p, "chip_p_hi_mw": p, "rail_basis": "2.5 V analog (exact)"}
    lo, hi = sorted([1.2 * delta_ma, 2.5 * delta_ma])
    return {"chip_p_mw": V_MIXED_POINT * delta_ma, "chip_p_lo_mw": lo, "chip_p_hi_mw": hi,
            "rail_basis": "mixed 1.2/2.5 V (range; point = datasheet split)"}
