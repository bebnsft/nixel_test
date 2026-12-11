"""Linearity — transfer curve per channel from the on-chip test DAC (register access required).

For each gain in linearity.gains, square waves of increasing amplitude are applied (vDAC7 vs vDAC8, 540 µV/code) at
the lowest HP corner; step heights are measured in the data, so host timing doesn't matter. Each channel gets a
gain, INL (% FS) and compression at the largest unclipped level. The top level deliberately overdrives the ADC so
the clipping point shows up too. Analysis: nixel_data.analysis.linearity.
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import linearity as lin

from .. import nyx1
from ..report import heatmap, md_table
from .common import fs_v, needs_registers, record, route_test_dac, square_wave


def run(ctx):
    if not needs_registers(ctx, "linearity"):
        ctx.skipped = "needs register access (on-chip test DAC)"
        _report(ctx, [], [], {})
        return []
    lc, regs = ctx.cfg["linearity"], ctx.regs
    base = lc["dac_base_code"]
    all_pts, all_fit, curves = [], [], {}
    for g in lc["gains"]:
        if not ctx.accepted("gain", g):
            continue
        bb = ctx.bb(gain=g, low_cutoff_hz=lc["low_cutoff_hz"])
        ok, msg, rb = ctx.start(bb)
        if not ok:
            ctx.note(f"linearity G={g}: rejected: {msg}")
            continue
        bits = rb.get("bit_width") or bb.bit_width
        g_rb = rb.get("gain") or g
        f_hp = rb.get("low_cutoff_hz") or lc["low_cutoff_hz"]
        route_test_dac(ctx, base)
        ctx.settle(lc["settle_s"])
        levels = lin.plan_levels(lc["output_fractions"], g_rb, bits, fs_v(ctx), base)
        cc = ctx.config_cols(bb, rb, "gain")
        pts = []
        for i, (frac, step) in enumerate(levels):
            rec = record(ctx, bb, rb, lc["capture_s"], {"test": "linearity", "input_condition": "test_dac", "dac_step_codes": step,
                                                       "target_frac_fs": frac}, hook=square_wave(ctx, base, step, lc["half_period_s"]))
            regs.write(nyx1.VTEST, base)                            # vDAC7 back to base between levels
            rows, err = lin.level_points(rec, step, lc["half_period_s"], f_hp, bits, lc["guard_s"], lc["window_s"])
            if not rows:
                ctx.note(f"G={g_rb:g} level {step} codes: {err}")
                continue
            rid = ctx.run.save_recording(rec, f"G{g_rb:g}_L{i}", extra=cc) if lc.get("save_raw", True) else None
            for r in rows:
                r.update(cc, recording_id=rid, level=i)
            pts += rows
            ctx.log(f"  G={g_rb:g} step {step:4d} codes ({step * 0.54:.1f} mV in): median out {np.median([r['output_frac_fs'] for r in rows]) * 100:5.1f} % FS, "
                    f"clipped {sum(r['clipped'] for r in rows)}")
        fits = lin.channel_rows(pts, bits, fs_v(ctx), ctx.layout, lc["inl_limit_pct"])
        for r in fits:
            r.update(cc)
        all_pts += pts
        all_fit += fits
        curves[float(g_rb)] = pts
        if fits:
            ctx.log(f"  G={g_rb:g}: gain {np.nanmedian([r['gain_vv_est'] for r in fits]):.1f} V/V, INL median "
                    f"{np.nanmedian([r['inl_pct_fs'] for r in fits]):.3f} % FS, compression median {np.nanmedian([r['compression_pct'] for r in fits]):+.2f} %")
    ctx.rig.stop()
    ctx.run.add("linearity_point", all_pts)
    ctx.run.add("linearity_channel", all_fit)
    _report(ctx, all_pts, all_fit, curves)
    return all_fit


def _report(ctx, pts, fits, curves):
    out = ctx.out
    lines = ["# Linearity", "", f"Run `{ctx.run.id}` · input: on-chip test DAC square waves (vDAC7 vs vDAC8, 540 µV/code).", ""]
    if not fits:
        lines += ["No results: " + ("no register access." if not ctx.regs.can_write else "see notes.")]
    else:
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for g, ps in curves.items():
            lv = sorted({p["level"] for p in ps})
            x = np.array([np.median([p["input_uv"] for p in ps if p["level"] == l]) / 1e3 for l in lv])
            y = np.array([np.median([p["output_frac_fs"] for p in ps if p["level"] == l]) * 100 for l in lv])
            clip = np.array([np.mean([p["clipped"] for p in ps if p["level"] == l]) > 0.5 for l in lv])
            l0, = axs[0].plot(x[~clip], y[~clip], "o-", label=f"G={g:g}")
            if clip.any():
                axs[0].plot(x[clip], y[clip], "x", color=l0.get_color(), ms=7, label=f"G={g:g} clipped")
            fit = [r for r in fits if r["gain_rb"] == g]
            if fit and (~clip).any():
                s_ = np.nanmedian([r["codes_per_uv"] for r in fit])
                b = np.nanmedian([r["intercept_codes"] for r in fit])
                bits = fit[0]["bit_width"]
                res = y[~clip] - (s_ * x[~clip] * 1e3 + b) / 2 ** bits * 100
                axs[1].plot(x[~clip], res, "o-", color=l0.get_color(), label=f"G={g:g}")
        axs[0].set_xlabel("input step (mV)")
        axs[0].set_ylabel("output step (% FS, median channel)")
        axs[1].set_xlabel("input step (mV)")
        axs[1].set_ylabel("deviation from line (% FS), unclipped levels")
        axs[1].axhline(0, color="k", lw=0.6)
        for a in axs:
            a.grid(alpha=0.3, which="both")
            a.legend(fontsize=7)
        fig.suptitle("Transfer curve and deviation (median channel; clipped levels excluded from fits)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "linearity.png", dpi=140)
        plt.close(fig)
        g0 = fits[0]["gain_rb"]
        sub = [r for r in fits if r["gain_rb"] == g0]
        heatmap(ctx.layout, {r["electrode_id"]: r["inl_pct_fs"] for r in sub}, out / "inl_map.png",
                f"INL at G={g0:g} (% FS)", "% FS", flags=[r["electrode_id"] for r in sub if r["flag"]])
        summ = []
        for g in sorted({r["gain_rb"] for r in fits}):
            s = [r for r in fits if r["gain_rb"] == g]
            summ.append({"gain_rb": g, "channels": len(s), "gain V/V (median)": float(np.nanmedian([r["gain_vv_est"] for r in s])),
                         "gain spread % (p95-p5)": float(np.subtract(*np.nanpercentile([r["gain_vv_est"] for r in s], [95, 5]))
                                                         / np.nanmedian([r["gain_vv_est"] for r in s]) * 100),
                         "INL % FS (median)": float(np.nanmedian([r["inl_pct_fs"] for r in s])),
                         "INL % FS (p95)": float(np.nanpercentile([r["inl_pct_fs"] for r in s], 95)),
                         "compression % (median)": float(np.nanmedian([r["compression_pct"] for r in s])),
                         "top level % FS": float(np.nanmedian([r["max_level_frac_fs"] for r in s]) * 100),
                         "flagged": sum(1 for r in s if r["flag"])})
        lines += [md_table(summ, list(summ[0])), "",
                  "Gain spread here is channel-to-channel matching at that setting. INL includes the test DAC's own "
                  "nonlinearity, so treat it as an upper bound for the channel.", "",
                  "Data: `tables/linearity_point/` (every channel × level), `tables/linearity_channel/` (fits)."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
