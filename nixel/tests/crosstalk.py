"""Crosstalk and channel correlation.

Part 1, correlation (any tier): a quiet-input capture, band-passed into each band in crosstalk.bands; correlation
matrix, common-mode share, first principal component, per-channel correlation with everyone else, neighbour vs
same-panel vs other-panel structure.
Part 2, crosstalk (registers): the test DAC drives one nixel type while the other has its inputs shorted to
substrate. Both directions: LFP -> spike (16 aggressors, 240 victims) and spike -> LFP (240 aggressors, 16 victims:
worst case, many-to-few). Coupling per victim by lock-in against the aggressors' own waveform.
Analysis: nixel_data.analysis.correlation.
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import correlation as co

from ..report import heatmap, md_table
from .common import codes_per_v, input_method, needs_registers, record, route_test_dac, square_wave, start_quiet


def run(ctx):
    xc, lay = ctx.cfg["crosstalk"], ctx.layout
    method = input_method(ctx)
    bb = ctx.bb()
    ok, msg, rb, bbq = start_quiet(ctx, bb, method)
    summ_rows, ch_rows, xt_rows, R_keep = [], [], [], None
    if not ok:
        ctx.note(f"crosstalk: baseline rejected: {msg}")
    else:
        ctx.settle(xc["settle_s"])
        rec = record(ctx, bbq, rb, xc["capture_s"], {"test": "crosstalk/correlation", "input_condition": method})
        cc = ctx.config_cols(bb, rb, "baseline")
        rid = ctx.run.save_recording(rec, "quiet", extra=cc) if xc.get("save_raw", True) else None
        cpv, gsrc = codes_per_v(ctx, rec, rb, bb)
        for name, band in xc["bands_hz"].items():
            s, rows, R, used = co.correlation(rec, tuple(band), lay, cpv)
            summ_rows.append({**cc, "recording_id": rid, "input_condition": method, "band": name, **s})
            ch_rows += [{**cc, "recording_id": rid, "band": name, **r} for r in rows]
            if name == xc.get("map_band", "full"):
                R_keep = (R, rec.electrode_ids[used])
            ctx.log(f"  correlation {name:6s}: mean |r| {s['mean_abs_r']:.3f} (neighbour {s['mean_abs_r_neighbor']:.3f}, "
                    f"other panel {s['mean_abs_r_other_panel']:.3f}), common-mode share {s['cm_var_frac'] * 100:.1f} %, "
                    f"PC1 {s['pc1_var_frac'] * 100:.1f} %")
        f, mean_p, pm, coh, _ = co.cm_spectrum(rec, xc.get("psd_resolution_hz", 1.0))
        _cm_plot(ctx, f, mean_p, pm, coh, len(rec.electrode_ids))

    if needs_registers(ctx, "crosstalk (test-DAC part)"):
        base = xc["dac_base_code"]
        for direction, lfp, spike in (("lfp->spike", "test", "short"), ("spike->lfp", "short", "test")):
            ok, msg, rb = ctx.start(bb)
            if not ok:
                ctx.note(f"crosstalk {direction}: rejected: {msg}")
                continue
            route_test_dac(ctx, base, lfp=lfp, spike=spike)
            ctx.settle(xc["settle_s"])
            g = rb.get("gain") or bb.gain
            step = int(np.clip(round(xc["aggressor_fraction_fs"] * ctx.cfg["chip"]["adc_full_scale_v"] / (g * 540e-6)), 1, 1300))
            rec = record(ctx, bb, rb, xc["dac_capture_s"], {"test": "crosstalk/dac", "direction": direction, "dac_step_codes": step,
                                                           "input_condition": "test_dac+internal_short"},
                         hook=square_wave(ctx, base, step, xc["half_period_s"]))
            cc = ctx.config_cols(bb, rb, "crosstalk")
            rid = ctx.run.save_recording(rec, direction.replace("->", "_to_"), extra=cc) if xc.get("save_raw", True) else None
            agg = np.array([lay.is_lfp(int(e)) for e in rec.electrode_ids]) if lfp == "test" else \
                np.array([not lay.is_lfp(int(e)) for e in rec.electrode_ids])
            try:
                res, amp = co.crosstalk(rec, agg)
            except ValueError as e:
                ctx.note(f"crosstalk {direction}: {e}")
                continue
            for k, v in res.items():
                e = int(rec.electrode_ids[k])
                xt_rows.append({**cc, "recording_id": rid, "direction": direction, "channel": k, "electrode_id": e,
                                "nixel": lay.nixel_of(e), "is_lfp": lay.is_lfp(e), "panel": lay.split(e)[0], **v})
            sub = [r for r in xt_rows if r["direction"] == direction]
            res_db = [r["coupling_db"] for r in sub if r["resolved"]]
            ctx.log(f"  crosstalk {direction}: {len(res_db)}/{len(sub)} victims resolved, median "
                    f"{np.median(res_db) if res_db else float('nan'):.1f} dB, worst {max(res_db) if res_db else float('nan'):.1f} dB, "
                    f"floor median {np.median([r['floor_db'] for r in sub]):.1f} dB")
    ctx.rig.stop()
    ctx.run.add("correlation_summary", summ_rows)
    ctx.run.add("correlation_channel", ch_rows)
    ctx.run.add("crosstalk_channel", xt_rows)
    _report(ctx, summ_rows, ch_rows, xt_rows, R_keep, method)
    return summ_rows


def _cm_plot(ctx, f, mean_p, pm, coh, n):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
    axs[0].loglog(f[1:], np.sqrt(mean_p[1:]), lw=1, label="mean channel")
    axs[0].loglog(f[1:], np.sqrt(pm[1:] * n), lw=1, label="channel mean × √N (= mean channel if fully common)")
    axs[0].set_ylabel("ASD (codes/√Hz)")
    axs[0].legend(fontsize=7)
    axs[1].semilogx(f[1:], coh[1:] * 100, lw=1)
    axs[1].set_ylabel("common to all channels (%)")
    axs[1].set_xlabel("Hz")
    for a in axs:
        a.grid(alpha=0.3, which="both")
    fig.suptitle("Common-mode content of the quiet-input noise", fontsize=9)
    fig.tight_layout()
    fig.savefig(ctx.out / "common_mode_spectrum.png", dpi=140)
    plt.close(fig)


def _report(ctx, summ, ch_rows, xt_rows, R_keep, method):
    import matplotlib.pyplot as plt

    out, lay = ctx.out, ctx.layout
    if R_keep is not None:
        R, eids = R_keep
        order = np.argsort([lay.nixel_of(int(e)) for e in eids])
        fig, ax = plt.subplots(figsize=(5.6, 5))
        lim = np.nanpercentile(np.abs(R[np.triu_indices_from(R, 1)]), 99)
        im = ax.imshow(R[np.ix_(order, order)], cmap="RdBu_r", vmin=-lim, vmax=lim)
        n = len(order)
        for p in range(1, 4):
            ax.axhline(p * n / 4 - 0.5, color="k", lw=0.5)
            ax.axvline(p * n / 4 - 0.5, color="k", lw=0.5)
        ax.set_title("Channel correlation (nixel order; lines = panels)", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8, label="r (99th pct range)")
        fig.tight_layout()
        fig.savefig(out / "correlation_matrix.png", dpi=140)
        plt.close(fig)
        full = [r for r in ch_rows if r["band"] == ctx.cfg["crosstalk"].get("map_band", "full")]
        heatmap(lay, {r["electrode_id"]: r["r_to_cm"] for r in full}, out / "r_to_common_map.png",
                "Correlation with all other channels", "r")
    for d in dict.fromkeys(r["direction"] for r in xt_rows):
        sub = [r for r in xt_rows if r["direction"] == d]
        heatmap(lay, {r["electrode_id"]: r["coupling_db"] if r["resolved"] else np.nan for r in sub},
                out / f"crosstalk_{d.replace('->', '_to_')}.png", f"Crosstalk {d} (victims; blank = below floor)", "dB")
    xs = []
    for d in dict.fromkeys(r["direction"] for r in xt_rows):
        sub = [r for r in xt_rows if r["direction"] == d]
        res = [r["coupling_db"] for r in sub if r["resolved"]]
        by_panel = {p: [r["coupling_db"] for r in sub if r["resolved"] and r["panel"] == p] for p in range(4)}
        xs.append({"direction": d, "victims": len(sub), "resolved": len(res),
                   "median dB": float(np.median(res)) if res else np.nan, "worst dB": float(max(res)) if res else np.nan,
                   "floor dB (median)": float(np.median([r["floor_db"] for r in sub])),
                   **{f"panel {p} median dB": float(np.median(v)) if v else np.nan for p, v in by_panel.items()}})
    lines = ["# Crosstalk and channel correlation", "", f"Run `{ctx.run.id}` · quiet input: {method}", "",
             "## Correlation of the noise", "",
             md_table(summ, ["band", "n_used", "mean_abs_r", "median_abs_r", "mean_abs_r_neighbor", "mean_abs_r_same_panel",
                             "mean_abs_r_other_panel", "cm_var_frac", "pc1_var_frac", "cm_uvrms"]), "",
             "cm_var_frac = share of each channel's noise that is identical on every channel (0 = independent). "
             "A high value points at supply/reference/ground; neighbour >> other-panel points at local coupling.", ""]
    if xs:
        lines += ["## Test-DAC crosstalk", "", md_table(xs, list(xs[0])), "",
                  "Coupling is victim codes per aggressor code at the same gain (≈ input-referred). The floor is the "
                  "3σ spread of the same projection across 8 time segments."]
    elif not ctx.regs.can_write:
        lines += ["Test-DAC crosstalk: skipped (no register access)."]
    lines += ["", "Data: `tables/correlation_summary/`, `tables/correlation_channel/`, `tables/crosstalk_channel/`."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
