"""Impedance of all 512 electrodes through Synapse's impedance query (the chip's own vimp drive/read buses).

Panel by panel (the chip can only drive one panel's impedance bus at a time), N repeats, streaming results,
failed electrodes retried one at a time. QC flags: open, short (and shorted neighbour pairs), panel outlier,
unstable across repeats. Absolute accuracy can't be checked without known loads on the inputs; repeatability,
open/short detection and panel uniformity can, and that's what this reports.
"""
from __future__ import annotations

import time

import numpy as np

from ..analysis import robust_z
from ..report import heatmap, hist, md_table, write_csv


def run(ctx):
    ic, rig, lay = ctx.cfg["impedance"], ctx.rig, ctx.layout
    rig.stop()
    ctx.pause(f"Impedance run. Medium: '{ic['medium']}', reference: '{ic['reference']}'. "
              "Set the array up that way (see SETUP.md §3).")
    rows, t_start = [], time.time()
    for rep in range(ic["repeats"]):
        for p in ic["panels"]:
            ids = lay.panel_ids(p)
            t0 = time.time()
            got = {}
            for e, mag, ph, ok, msg in rig.impedance(ids):
                got[e] = (mag, ph, ok, msg)
            failed = [e for e in ids if e not in got or not got[e][2]]
            for e in failed:                                     # retry one at a time
                for e2, mag, ph, ok, msg in rig.impedance([e]):
                    got[e2] = (mag, ph, ok, msg + " (retry)")
            for e in ids:
                mag, ph, ok, msg = got.get(e, (np.nan, np.nan, False, "no result"))
                pnl, loc = lay.split(e)
                rows.append({"repeat": rep, "electrode": e, "panel": pnl, "local": loc, "nixel": lay.nixel_of(e),
                             "lfp": lay.is_lfp(e), "magnitude_ohm": mag, "phase_deg": ph, "ok": ok, "message": msg})
            ctx.log(f"  repeat {rep} panel {p}: {len(ids)} electrodes, {len(failed)} retried, {time.time() - t0:.1f}s")

    # per-electrode stats
    per = {}
    for r in rows:
        per.setdefault(r["electrode"], []).append(r)
    stats = []
    for e, rs in per.items():
        m = np.array([r["magnitude_ohm"] for r in rs if r["ok"]], float)
        ph = np.array([r["phase_deg"] for r in rs if r["ok"]], float)
        stats.append({"electrode": e, "panel": rs[0]["panel"], "local": rs[0]["local"], "nixel": rs[0]["nixel"], "lfp": rs[0]["lfp"],
                      "n_ok": int(m.size), "mag_median_ohm": float(np.median(m)) if m.size else np.nan,
                      "mag_cv": float(m.std() / m.mean()) if m.size > 1 else np.nan,
                      "phase_median_deg": float(np.median(ph)) if ph.size else np.nan})
    q = ic["qc"]
    logm = np.log10([s["mag_median_ohm"] for s in stats])
    for pnl in ic["panels"]:
        idx = [i for i, s in enumerate(stats) if s["panel"] == pnl]
        z = robust_z(logm[idx])
        for i, zz in zip(idx, z):
            stats[i]["panel_z"] = float(zz)
    by_e = {s["electrode"]: s for s in stats}
    dry = ic["medium"].lower() in ("dry", "air", "open")
    for s in stats:
        f = []
        m = s["mag_median_ohm"]
        if s["n_ok"] == 0:
            f.append("no data")
        elif dry:                       # dry/open array: every site should read open; anything lower is a leak or short
            if m < q["short_below_ohm"]:
                mate = by_e.get(lay.electrode_id(s["panel"], s["local"] ^ 1))
                f.append("short (pair)" if mate and mate["mag_median_ohm"] < q["short_below_ohm"] else "short")
            elif m < q["open_above_ohm"]:
                f.append("leaky (not open when dry)")
        else:
            if m > q["open_above_ohm"]:
                f.append("open")
            if m < q["short_below_ohm"]:
                mate = by_e.get(lay.electrode_id(s["panel"], s["local"] ^ 1))   # even/odd partner, same nixel
                f.append("short (pair)" if mate and mate["mag_median_ohm"] < q["short_below_ohm"] else "short")
            if abs(s.get("panel_z", 0)) > q["outlier_z"] and not f:
                f.append("panel outlier")
            if s["mag_cv"] > q["cv_max"]:
                f.append("unstable")
        s["flags"] = ", ".join(f)
    flagged = [s for s in stats if s["flags"]]

    write_csv(rows, ctx.out / "impedance_raw.csv")
    write_csv(stats, ctx.out / "impedance_per_electrode.csv")
    heatmap(lay, {s["electrode"]: s["mag_median_ohm"] for s in stats}, ctx.out / "impedance_map.png",
            f"|Z| median of {ic['repeats']} ({ic['medium']})", "|Z| (Ω)", log10=True, flags=[s["electrode"] for s in flagged])
    heatmap(lay, {s["electrode"]: s["phase_median_deg"] for s in stats}, ctx.out / "impedance_phase_map.png",
            f"Phase ({ic['medium']})", "phase (deg)")
    hist({f"panel {p}": [s["mag_median_ohm"] for s in stats if s["panel"] == p] for p in ic["panels"]},
         ctx.out / "impedance_hist.png", "|Z| distribution per panel", "|Z| (Ω)", logx=True)
    if ic["repeats"] > 1:
        import matplotlib.pyplot as plt

        r0 = {r["electrode"]: r["magnitude_ohm"] for r in rows if r["repeat"] == 0 and r["ok"]}
        r1 = {r["electrode"]: r["magnitude_ohm"] for r in rows if r["repeat"] == 1 and r["ok"]}
        common = sorted(set(r0) & set(r1))
        fig, ax = plt.subplots(figsize=(4.2, 4))
        a, b = np.array([r0[e] for e in common]), np.array([r1[e] for e in common])
        ax.loglog(a, b, ".", ms=3)
        lim = [np.nanmin([a.min(), b.min()]) * 0.8, np.nanmax([a.max(), b.max()]) * 1.2]
        ax.plot(lim, lim, "k-", lw=0.6)
        ax.set_xlabel("|Z| repeat 1 (Ω)")
        ax.set_ylabel("|Z| repeat 2 (Ω)")
        ax.set_title("Repeatability", fontsize=10)
        fig.tight_layout()
        fig.savefig(ctx.out / "impedance_repeatability.png", dpi=140)
        plt.close(fig)

    panel_rows = []
    for p in ic["panels"]:
        ss = [s for s in stats if s["panel"] == p and np.isfinite(s["mag_median_ohm"])]
        m = np.array([s["mag_median_ohm"] for s in ss])
        panel_rows.append({"panel": p, "median_ohm": float(np.median(m)), "p5_ohm": float(np.percentile(m, 5)),
                           "p95_ohm": float(np.percentile(m, 95)), "median_cv": float(np.nanmedian([s["mag_cv"] for s in ss])),
                           "flagged": sum(1 for s in ss if s["flags"])})
    counts = {}
    for s in flagged:
        for f in s["flags"].split(", "):
            counts[f] = counts.get(f, 0) + 1
    lines = ["# Impedance", "",
             f"{len(stats)} electrodes × {ic['repeats']} repeats in {(time.time() - t_start) / 60:.1f} min · medium **{ic['medium']}** · "
             f"reference **{ic['reference']}** · notes: {ic.get('notes', '')}", "",
             "Measured through Synapse's impedance query (on-chip vimp drive). Drive level and frequency are set by the "
             "firmware and not reported, so compare runs only with the same firmware.", "",
             md_table(panel_rows, ["panel", "median_ohm", "p5_ohm", "p95_ohm", "median_cv", "flagged"]), "",
             "Flags: " + (", ".join(f"{k}: {v}" for k, v in counts.items()) or "none"), "",
             md_table(flagged[:60], ["electrode", "panel", "local", "nixel", "mag_median_ohm", "phase_median_deg", "mag_cv", "flags"]), "",
             (f"Dry run: every electrode should read open (> {q['open_above_ohm']:.3g} Ω); flags are shorts (< "
              f"{q['short_below_ohm']:.3g} Ω) and leaky sites. Repeatability is not flagged dry (very high |Z| is noisy by nature)."
              if dry else
              f"QC thresholds: open > {q['open_above_ohm']:.3g} Ω, short < {q['short_below_ohm']:.3g} Ω, "
              f"|panel z| > {q['outlier_z']}, CV > {q['cv_max']}.")]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
    return stats
