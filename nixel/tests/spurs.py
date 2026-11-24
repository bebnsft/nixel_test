"""Spurs and noise PSD — high-resolution spectrum of the quiet-input noise, tones listed and classified.

For each condition in spurs.conditions (default: one, "as-is") the bench pauses so you can change one thing, e.g. how
the SciFi is powered (laptop USB, wall brick, battery pack): a cheap PSRR proxy. Each capture gives:
  noise_psd  median / 5–95 % ASD across channels on log bins, input-referred when gain is known, + coherent fraction
  spur       tones >= spurs.prominence_db above the local floor: frequency, amplitude, how many channels, how common-mode,
             and a family guess (mains harmonic, fs/n, unknown)
Analysis: nixel_data.analysis.spectrum (+ correlation.cm_spectrum for the coherent fraction).
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import correlation as co
from nixel_data.analysis import spectrum as sp

from ..report import md_table
from .common import codes_per_v, input_method, record, start_quiet


def run(ctx):
    sc = ctx.cfg["spurs"]
    method = input_method(ctx)
    conds = sc.get("conditions") or ["as-is"]
    spur_rows, psd_rows, plots = [], [], {}
    for cond in conds:
        if len(conds) > 1:
            ctx.pause(f"Spurs condition '{cond}': set it up now (e.g. change how the SciFi is powered).")
        bb = ctx.bb(**sc.get("config", {}))
        ok, msg, rb, bbq = start_quiet(ctx, bb, method)
        if not ok:
            ctx.note(f"spurs {cond}: rejected: {msg}")
            continue
        ctx.settle(sc["settle_s"])
        rec = record(ctx, bbq, rb, sc["capture_s"], {"test": "spurs", "input_condition": method, "condition": cond})
        cc = ctx.config_cols(bb, rb, "condition")
        rid = ctx.run.save_recording(rec, cond, extra=cc) if sc.get("save_raw", True) else None
        cpv, gsrc = codes_per_v(ctx, rec, rb, bb)
        f, mean_p, pm, coh, p = co.cm_spectrum(rec, sc["resolution_hz"])
        live = rec.data.std(0) > 0
        cpv_live = np.asarray(cpv)[live] if np.ndim(cpv) else cpv
        sr = sp.spurs(f, p, coh, rec.fs, cpv_live, sc["prominence_db"], max_spurs=sc["max_spurs"], mains_hz=sc["mains_hz"])
        pr = sp.psd_rows(f, p, coh, cpv_live, sc["psd_bins"])
        extra = {**cc, "recording_id": rid, "input_condition": method, "condition": cond}
        spur_rows += [{**extra, **r} for r in sr]
        psd_rows += [{**extra, **r} for r in pr]
        plots[cond] = (f, p, cpv_live, sr, coh)
        top = ", ".join(f"{r['freq_hz']:.1f} Hz ({r['family']}, {r['amp_uvrms']:.2f} µV, {r['prevalence_frac'] * 100:.0f} % ch)" for r in sr[:5])
        ctx.log(f"  {cond}: {len(sr)} spurs ≥ {sc['prominence_db']} dB (gain: {gsrc}); top: {top or 'none'}")
    ctx.rig.stop()
    ctx.run.add("spur", spur_rows)
    ctx.run.add("noise_psd", psd_rows)
    _report(ctx, spur_rows, plots, method)
    return spur_rows


def _report(ctx, spur_rows, plots, method):
    import matplotlib.pyplot as plt

    out = ctx.out
    if plots:
        fig, axs = plt.subplots(2, 1, figsize=(7.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
        for cond, (f, p, cpv, sr, coh) in plots.items():
            asd = np.sqrt(p) / np.asarray(cpv)[None, :] * 1e9 if cpv is not None else np.sqrt(p)
            med = np.nanmedian(asd, 1)
            l, = axs[0].loglog(f[1:], med[1:], lw=0.8, label=cond)
            axs[0].fill_between(f[1:], np.nanpercentile(asd, 5, 1)[1:], np.nanpercentile(asd, 95, 1)[1:], color=l.get_color(), alpha=0.12)
            for r in sr[:12]:
                i = np.argmin(np.abs(f - r["freq_hz"]))
                axs[0].plot(f[i], med[i], "v", color=l.get_color(), ms=4)
                axs[0].annotate(f"{r['freq_hz']:.0f}", (f[i], med[i]), textcoords="offset points", xytext=(0, 5), fontsize=5,
                                ha="center", color=l.get_color())
            axs[1].semilogx(f[1:], coh[1:] * 100, lw=0.8, color=l.get_color())
        axs[0].set_ylabel("ASD, nV/√Hz input-referred\n(median, 5–95 % band)")
        axs[1].set_ylabel("common-mode %")
        axs[1].set_xlabel("Hz")
        for a in axs:
            a.grid(alpha=0.3, which="both")
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "noise_psd_spurs.png", dpi=140)
        plt.close(fig)
    lines = ["# Spurs and noise PSD", "", f"Run `{ctx.run.id}` · input: {method}", ""]
    for cond in dict.fromkeys(r["condition"] for r in spur_rows):
        s = [r for r in spur_rows if r["condition"] == cond]
        lines += [f"## {cond}", "", md_table(s, ["rank", "freq_hz", "family", "prominence_db", "amp_uvrms", "amp_codes_rms",
                                                  "prevalence_frac", "coherent_frac"]), ""]
    if not spur_rows:
        lines += ["No spurs above the prominence threshold.", ""]
    lines += ["prevalence = share of channels showing the tone; coherent = share of it that is identical on every channel "
              "(supply / reference / pickup) vs per-channel or per-panel. Ping-pong (fs/2) is removed first; see `noise`.", "",
              "Data: `tables/spur/`, `tables/noise_psd/` (compare conditions with SQL)."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
