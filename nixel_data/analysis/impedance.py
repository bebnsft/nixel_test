"""Per-electrode impedance summary + QC flags from individual measurements (rows of impedance_measurement)."""
from __future__ import annotations

import numpy as np

from .signal import robust_z

DEFAULT_QC = {"open_above_ohm": 2e7, "short_below_ohm": 1e4, "outlier_z": 4.0, "cv_max": 0.15}


def summarize(measurements: list[dict], layout, medium: str = "unknown", qc: dict | None = None) -> list[dict]:
    q = {**DEFAULT_QC, **(qc or {})}
    per = {}
    for r in measurements:
        per.setdefault(int(r["electrode_id"]), []).append(r)
    stats = []
    for e, rs in sorted(per.items()):
        ok = [r for r in rs if r["ok"] and np.isfinite(r["magnitude_ohm"])]
        m = np.array([r["magnitude_ohm"] for r in ok], float)
        ph = np.array([r["phase_deg"] for r in ok], float)
        p, loc = layout.split(e)
        stats.append({"electrode_id": e, "panel": p, "local": loc, "nixel": layout.nixel_of(e), "is_lfp": layout.is_lfp(e),
                      "n_ok": int(m.size), "mag_median_ohm": float(np.median(m)) if m.size else np.nan,
                      "mag_cv": float(m.std() / m.mean()) if m.size > 1 else np.nan,
                      "phase_median_deg": float(np.median(ph)) if ph.size else np.nan, "medium": medium})
    logm = np.log10([s["mag_median_ohm"] for s in stats])
    for pnl in {s["panel"] for s in stats}:
        idx = [i for i, s in enumerate(stats) if s["panel"] == pnl]
        for i, z in zip(idx, robust_z(logm[idx])):
            stats[i]["panel_z"] = float(z)
    by_e = {s["electrode_id"]: s for s in stats}
    dry = medium.lower() in ("dry", "air", "open")
    for s in stats:
        f, m = [], s["mag_median_ohm"]
        mate = by_e.get(layout.electrode_id(s["panel"], s["local"] ^ 1))
        short = "short (pair)" if mate and mate["mag_median_ohm"] < q["short_below_ohm"] else "short"
        if s["n_ok"] == 0:
            f.append("no data")
        elif dry:
            if m < q["short_below_ohm"]:
                f.append(short)
            elif m < q["open_above_ohm"]:
                f.append("leaky (not open when dry)")
        else:
            if m > q["open_above_ohm"]:
                f.append("open")
            if m < q["short_below_ohm"]:
                f.append(short)
            if abs(s.get("panel_z", 0) or 0) > q["outlier_z"] and not f:
                f.append("panel outlier")
            if np.isfinite(s["mag_cv"]) and s["mag_cv"] > q["cv_max"]:
                f.append("unstable")
        s["flags"] = ", ".join(f)
    return stats
