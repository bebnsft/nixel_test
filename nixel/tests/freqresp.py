"""Frequency response — measured HP and LP corners per channel vs what the device reports back.

Two methods (nixel_data.analysis.freqresp):
  noise  any tier: the amplifier's own noise (inputs shorted where possible) is the test signal; a filter model is
         fitted to each channel's PSD -> LP corner + order. Needs the corner below ~0.8 x Nyquist.
  step   registers: test-DAC square wave -> HP corner from the decay, LP corner and |H(f)| from the averaged step.
Run for the baseline plus every bandwidth in freqresp.bandwidths, so read-back vs measured can be compared.
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import freqresp as fr

from ..report import md_table
from .common import input_method, record, route_test_dac, square_wave, start_quiet


def run(ctx):
    fc, regs, lay = ctx.cfg["freqresp"], ctx.regs, ctx.layout
    method = input_method(ctx)
    use_step = regs.can_write
    medium = str(ctx.cfg["noise"].get("medium", "")).lower()
    if not use_step and method == "as_is" and medium == "dry" and not fc.get("allow_floating_inputs", False):
        why = ("no register access (no step method) and no quiet input: on floating dry electrodes mains pickup hides the "
               "filter shape, so the noise method can't measure the corners (2026-12-10: 228 Hz 'found' for a 4365 Hz "
               "corner). Set freqresp.allow_floating_inputs: true to run it anyway.")
        ctx.skipped = "not meaningful on floating dry inputs without registers"
        ctx.log(f"  freqresp skipped: {why}")
        (ctx.out / "summary.md").write_text(f"# Frequency response\n\nSkipped: {why}\n")
        return
    if not use_step:
        ctx.note("No register access: step method (HP corner, |H(f)|) skipped; LP corner from noise shape only.")
    configs = [ctx.bb()] + [ctx.bb(low_cutoff_hz=lo, high_cutoff_hz=hi) for lo, hi in fc["bandwidths"]]
    configs = list(dict.fromkeys(configs))
    rows, curves, nfits = [], [], {}
    for bb in configs:
        ok, msg, rb, bbq = start_quiet(ctx, bb, method)
        if not ok:
            ctx.note(f"freqresp {bb.key()}: rejected: {msg}")
            continue
        ctx.settle(fc["settle_s"])
        cc = ctx.config_cols(bb, rb, "bandwidth")
        f_hp_rb, f_lp_rb = rb.get("low_cutoff_hz"), rb.get("high_cutoff_hz")
        rec_n = record(ctx, bbq, rb, fc["noise_capture_s"], {"test": "freqresp/noise", "input_condition": method})
        f_lp_n, order_n, med = fr.lp_from_noise(rec_n, f_hp_rb, fc["psd_resolution_hz"])
        rid_n = ctx.run.save_recording(rec_n, "noise", extra=cc) if fc.get("save_raw", False) else None
        if med is not None:
            nfits[bb.key()] = (med, f_lp_rb, rec_n.fs)
        per = {k: {"f_lp_noise_hz": float(f_lp_n[k]), "lp_order_noise": int(order_n[k]) if order_n[k] > 0 else None}
               for k in range(rec_n.n_channels)}
        rid_s = None
        if use_step:
            base = fc["dac_base_code"]
            route_test_dac(ctx, base)
            ctx.settle(fc["settle_s"])
            g = rb.get("gain") or bb.gain
            step = int(np.clip(round(fc["target_fraction_fs"] * ctx.cfg["chip"]["adc_full_scale_v"] / (g * 540e-6)), 1, 1300))
            rec_s = record(ctx, bb, rb, fc["step_capture_s"], {"test": "freqresp/step", "input_condition": "test_dac",
                                                              "dac_step_codes": step}, hook=square_wave(ctx, base, step, fc["half_period_s"]))
            sr = fr.step_response(rec_s, fc["half_period_s"])
            if sr["ok"]:
                tau, f_hp, r2 = fr.hp_from_step(sr, f_lp_rb)
                f, H = fr.h_from_step(sr, fc.get("subsample_correction", False))
                f_lp_s = fr.lp_from_h(f, H, max(3 * np.nanmedian(f_hp), 2 * f[1]))
                pk = np.nanmax(H[f >= 3 * np.nanmedian(f_hp)], 0)
                live = pk > 0
                Hn = H[:, live] / pk[live][None, :]
                rid_s = ctx.run.save_recording(rec_s, "step", extra=cc) if fc.get("save_raw", True) else None
                curves += [{**cc, "recording_id": rid_s, "source": "step", **r} for r in fr.curve_rows(f, Hn, 2 * f[1])]
                for k in range(rec_s.n_channels):
                    per[k].update(f_hp_step_hz=float(f_hp[k]), tau_ms=float(tau[k] * 1e3), hp_fit_r2=float(r2[k]), f_lp_step_hz=float(f_lp_s[k]))
            else:
                ctx.note(f"{bb.key()}: step method failed ({sr['message']})")
        for k in range(rec_n.n_channels):
            e = int(rec_n.electrode_ids[k])
            p = per[k]
            meth = "both" if "f_hp_step_hz" in p else "noise"
            flag = ""
            if not np.isfinite(p["f_lp_noise_hz"]) and f_lp_rb and f_lp_rb > 0.8 * rec_n.fs / 2:
                flag = "LP corner above 0.8 x Nyquist"
            rows.append({**cc, "recording_id": rid_s or rid_n, "channel": k, "electrode_id": e, "nixel": lay.nixel_of(e),
                         "is_lfp": lay.is_lfp(e), "method": meth, "flag": flag, **p})
        sub = [r for r in rows if r["config_key"] == bb.key()]
        ctx.log(f"  {bb.key()}: read-back {f_hp_rb}–{f_lp_rb} Hz | measured HP {_med(sub, 'f_hp_step_hz'):.3g} Hz, "
                f"LP step {_med(sub, 'f_lp_step_hz'):.4g} Hz, LP noise {_med(sub, 'f_lp_noise_hz'):.4g} Hz")
    ctx.rig.stop()
    ctx.run.add("freqresp_channel", rows)
    ctx.run.add("freqresp_curve", curves)
    _report(ctx, rows, curves, nfits, method)
    return rows


def _med(rows, k):
    v = np.array([r.get(k, np.nan) for r in rows], float)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")


def _report(ctx, rows, curves, nfits, method):
    import matplotlib.pyplot as plt

    out = ctx.out
    if curves or nfits:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for key in dict.fromkeys(c["config_key"] for c in curves):
            cs = [c for c in curves if c["config_key"] == key]
            f = [c["freq_hz"] for c in cs]
            l, = axs[0].semilogx(f, [c["mag_db_median"] for c in cs], label=key)
            axs[0].fill_between(f, [c["mag_db_p5"] for c in cs], [c["mag_db_p95"] for c in cs], color=l.get_color(), alpha=0.15)
            r0 = next(r for r in rows if r["config_key"] == key)
            for fc in (r0["high_cutoff_rb_hz"],):
                if fc:
                    axs[0].axvline(fc, color=l.get_color(), ls=":", lw=1)
        axs[0].axhline(-3, color="k", lw=0.6, ls="--")
        axs[0].set_ylim(-30, 5)
        axs[0].set_xlabel("Hz")
        axs[0].set_ylabel("|H| dB (step method; dotted = read-back LP)")
        for key, ((fb, med, fit, fc, n), f_lp_rb, fs) in nfits.items():
            l, = axs[1].loglog(fb, med, lw=1, label=f"{key} (fit {fc:.0f} Hz, n={n})")
            axs[1].loglog(fb, fit, color=l.get_color(), ls="--", lw=1)
        axs[1].set_xlabel("Hz")
        axs[1].set_ylabel("noise PSD, median channel (codes²/Hz)")
        for a in axs:
            a.grid(alpha=0.3, which="both")
            if a.get_legend_handles_labels()[0]:
                a.legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(out / "freqresp.png", dpi=140)
        plt.close(fig)
    summ = []
    for key in dict.fromkeys(r["config_key"] for r in rows):
        s = [r for r in rows if r["config_key"] == key]
        summ.append({"config": key, "HP read-back Hz": s[0]["low_cutoff_rb_hz"], "HP measured Hz": _med(s, "f_hp_step_hz"),
                     "LP read-back Hz": s[0]["high_cutoff_rb_hz"], "LP step Hz": _med(s, "f_lp_step_hz"),
                     "LP noise Hz": _med(s, "f_lp_noise_hz"),
                     "LP spread % (noise, p95-p5)": float(np.subtract(*np.nanpercentile([r["f_lp_noise_hz"] for r in s], [95, 5]))
                                                         / _med(s, "f_lp_noise_hz") * 100) if np.isfinite(_med(s, "f_lp_noise_hz")) else np.nan})
    lines = ["# Frequency response", "", f"Run `{ctx.run.id}` · noise method input: {method}"
             + (" · step method: on-chip test DAC" if ctx.regs.can_write else " · step method: skipped (no registers)"), "",
             md_table(summ, list(summ[0]) if summ else []), "",
             "NaN under 'LP noise' means the corner sits too close to Nyquist to see in a sampled spectrum. "
             "Step-method LP uses whole-sample edge alignment; on silicon that can read slightly low near fs/4 "
             "(set freqresp.subsample_correction: true to compensate).", "",
             "Data: `tables/freqresp_channel/`, `tables/freqresp_curve/`."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
