"""Impedance of all 512 electrodes via Synapse's impedance query (QC logic in nixel_data.analysis.impedance).

Panel by panel (the chip drives one panel's impedance bus at a time), N repeats, streaming results, failed electrodes
retried one at a time. Medium-aware QC: dry = everything should be open (flags shorts/leaks); wet = flags opens,
shorts, panel outliers and unstable sites. Absolute accuracy can't be checked without known loads on the inputs.
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np

from nixel_data.analysis.impedance import summarize

from ..report import heatmap, hist, md_table


def run(ctx):
    ic, rig, lay = ctx.cfg["impedance"], ctx.rig, ctx.layout
    rig.stop()
    ctx.pause(f"Impedance run. Medium: '{ic['medium']}', reference: '{ic['reference']}'. Set the array up that way (SETUP.md §3).")
    meas, t_start = [], time.time()
    retry = ic.get("retry_failed", "auto")
    retry = retry == "always" or (retry == "auto" and str(ic["medium"]).lower() != "dry")
    if not retry:
        ctx.log(f"  failed electrodes are not retried (retry_failed={ic.get('retry_failed', 'auto')}, medium {ic['medium']})")
    for rep in range(ic["repeats"]):
        for p in ic["panels"]:
            ids, t0, got = lay.panel_ids(p), time.time(), {}
            for e, mag, ph, ok, msg in rig.impedance(ids):
                got[e] = (mag, ph, ok, msg)
            failed = [e for e in ids if e not in got or not got[e][2]]
            for e in (failed if retry else []):
                for e2, mag, ph, ok, msg in rig.impedance([e]):
                    got[e2] = (mag, ph, ok, (msg + " (retry)").strip())
            now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            for e in ids:
                mag, ph, ok, msg = got.get(e, (np.nan, np.nan, False, "no result"))
                pnl, loc = lay.split(e)
                meas.append({"repeat": rep, "electrode_id": e, "panel": pnl, "local": loc, "nixel": lay.nixel_of(e), "is_lfp": lay.is_lfp(e),
                             "magnitude_ohm": float(mag), "phase_deg": float(ph), "ok": bool(ok), "message": msg,
                             "medium": ic["medium"], "reference": ic["reference"], "t_utc": now})
            ctx.log(f"  repeat {rep} panel {p}: {len(ids)} electrodes, {len(failed)} failed in batch"
                    f"{', retried' if retry and failed else ''}, {time.time() - t0:.1f}s"
                    + (f"; first message: {got[failed[0]][3]!r}" if failed and failed[0] in got else ""))

    ctx.run.add("impedance_measurement", meas)
    if meas and not any(m["ok"] for m in meas):
        # The device flagged every measurement (on a dry array: "Bad waveform", values ~4.7 MOhm at -81 deg on every
        # electrode, i.e. the on-chip path, not the electrodes). There is nothing valid to summarise per electrode, and
        # the schema rightly refuses an empty magnitude column, so report it instead of producing a table error.
        reasons = sorted({m["message"] for m in meas})
        mags = np.array([m["magnitude_ohm"] for m in meas], float)
        phs = np.array([m["phase_deg"] for m in meas], float)
        fin = np.isfinite(mags)
        ctx.flag_invalid(f"the device flagged all {len(meas)} impedance measurements as failed ({'; '.join(reasons)[:200]}); "
                         "raw values kept in impedance_measurement for reference, no per-electrode QC")
        lines = ["# Impedance", "", f"Medium: {ic['medium']}. **No valid measurements**: the device flagged every one.", "",
                 *[f"- Device reason: {r}" for r in reasons], "",
                 (f"Raw values despite the flag: median {np.median(mags[fin]) / 1e6:.2f} MOhm "
                  f"(5-95 %: {np.percentile(mags[fin], 5) / 1e6:.2f}-{np.percentile(mags[fin], 95) / 1e6:.2f}), "
                  f"phase median {np.nanmedian(phs):.1f} deg. Uniform, capacitive values on a dry array most likely "
                  "measure the chip and carrier, not the electrodes.") if fin.any() else "No values returned.", "",
                 f"Duration {time.time() - t_start:.0f} s."]
        (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
        return meas
    stats = summarize(meas, lay, ic["medium"], ic["qc"])
    ctx.run.add("impedance_electrode", stats)
    _report(ctx, meas, stats, time.time() - t_start)
    return stats


def _report(ctx, meas, stats, elapsed):
    ic, lay, out = ctx.cfg["impedance"], ctx.layout, ctx.out
    flagged = [s for s in stats if s["flags"]]
    heatmap(lay, {s["electrode_id"]: s["mag_median_ohm"] for s in stats}, out / "impedance_map.png",
            f"|Z| median of {ic['repeats']} ({ic['medium']})", "|Z| (Ω)", log10=True, flags=[s["electrode_id"] for s in flagged])
    heatmap(lay, {s["electrode_id"]: s["phase_median_deg"] for s in stats}, out / "impedance_phase_map.png", f"Phase ({ic['medium']})", "phase (deg)")
    hist({f"panel {p}": [s["mag_median_ohm"] for s in stats if s["panel"] == p] for p in ic["panels"]},
         out / "impedance_hist.png", "|Z| distribution per panel", "|Z| (Ω)", logx=True)
    if ic["repeats"] > 1:
        import matplotlib.pyplot as plt

        r0 = {r["electrode_id"]: r["magnitude_ohm"] for r in meas if r["repeat"] == 0 and r["ok"]}
        r1 = {r["electrode_id"]: r["magnitude_ohm"] for r in meas if r["repeat"] == 1 and r["ok"]}
        common = sorted(set(r0) & set(r1))
        if common:
            a, b = np.array([r0[e] for e in common]), np.array([r1[e] for e in common])
            fig, ax = plt.subplots(figsize=(4.2, 4))
            ax.loglog(a, b, ".", ms=3)
            lim = [min(a.min(), b.min()) * 0.8, max(a.max(), b.max()) * 1.2]
            ax.plot(lim, lim, "k-", lw=0.6)
            ax.set_xlabel("|Z| repeat 1 (Ω)")
            ax.set_ylabel("|Z| repeat 2 (Ω)")
            ax.set_title("Repeatability", fontsize=10)
            fig.tight_layout()
            fig.savefig(out / "impedance_repeatability.png", dpi=140)
            plt.close(fig)
    panel_rows = []
    for p in ic["panels"]:
        m = np.array([s["mag_median_ohm"] for s in stats if s["panel"] == p and np.isfinite(s["mag_median_ohm"])])
        if m.size:
            panel_rows.append({"panel": p, "median_ohm": float(np.median(m)), "p5_ohm": float(np.percentile(m, 5)),
                               "p95_ohm": float(np.percentile(m, 95)),
                               "median_cv": float(np.nanmedian([s["mag_cv"] for s in stats if s["panel"] == p])),
                               "flagged": sum(1 for s in stats if s["panel"] == p and s["flags"])})
    counts = {}
    for s in flagged:
        for f in s["flags"].split(", "):
            counts[f] = counts.get(f, 0) + 1
    q = ic["qc"]
    dry = ic["medium"].lower() in ("dry", "air", "open")
    lines = ["# Impedance", "",
             f"Run `{ctx.run.id}` · {len(stats)} electrodes × {ic['repeats']} repeats in {elapsed / 60:.1f} min · medium **{ic['medium']}** · "
             f"reference **{ic['reference']}** · {ic.get('notes', '')}", "",
             "Measured through Synapse's impedance query (on-chip vimp drive). Drive level and frequency are set by the firmware "
             "and not reported, so compare runs only on the same firmware.", "",
             md_table(panel_rows, ["panel", "median_ohm", "p5_ohm", "p95_ohm", "median_cv", "flagged"]), "",
             "Flags: " + (", ".join(f"{k}: {v}" for k, v in counts.items()) or "none"), "",
             md_table(flagged[:60], ["electrode_id", "panel", "local", "nixel", "mag_median_ohm", "phase_median_deg", "mag_cv", "flags"]), "",
             (f"Dry run: every site should read open (> {q['open_above_ohm']:.3g} Ω); flags are shorts (< {q['short_below_ohm']:.3g} Ω) and leaky sites."
              if dry else f"QC: open > {q['open_above_ohm']:.3g} Ω, short < {q['short_below_ohm']:.3g} Ω, |panel z| > {q['outlier_z']}, CV > {q['cv_max']}."),
             "", "Data: `tables/impedance_measurement/` (every reading), `tables/impedance_electrode/` (per electrode + flags)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
