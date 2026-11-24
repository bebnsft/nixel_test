"""Noise without touching the inputs.

Input condition (best available, chosen automatically unless noise.method is set):
  internal_short  - registers: both LNA inputs of every nixel switched to `sub` -> amplifier-only noise
  same_electrode  - Synapse channels with electrode_id == reference_id -> both inputs on one pad -> amplifier noise
                    (+ any mismatch-converted common mode)
  as_is           - normal pairs: electrode + medium + amplifier noise (label the medium!)
Gain used to refer noise to the input (also reported):
  internal_dac    - registers: vDAC7/vDAC8 routed through the test bus into every LNA, vDAC7 stepped, step
                    heights measured per channel -> measured codes per input volt (at the lowest HP corner)
  lsb_uv          - input-referred LSB from a DiskWriter recording of the same config (HDF5 root attr lsb_uv)
  nominal         - Synapse read-back gain x 2^bits / ADC full scale (datasheet assumption, least trustworthy)
The ping-pong offset (dual S/H) is removed per channel before any spectrum, and reported.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .. import analysis as an
from .. import nyx1
from ..report import heatmap, md_table, series_plot, write_csv


def pick_method(ctx):
    m = ctx.cfg["noise"]["method"]
    if m != "auto":
        return m
    if ctx.regs.can_write:
        return "internal_short"
    if ctx.caps.get("schemes", {}).get("same_electrode"):
        return "same_electrode"
    return "as_is"


def pick_gain_source(ctx):
    g = ctx.cfg["noise"]["gain_source"]
    if g != "auto":
        return g
    if ctx.regs.can_write:
        return "internal_dac"
    return "lsb_uv" if ctx.cfg["noise"].get("lsb_uv") else "nominal"


def measure_gain(ctx, bb, rb):
    """Codes per input volt per channel, via the on-chip test DAC (vDAC7 stepped against vDAC8)."""
    nc, regs, rig = ctx.cfg["noise"]["gain_cal"], ctx.regs, ctx.rig
    cal = type(bb)(bb.gain, bb.sample_rate_hz, bb.bit_width, nc["low_cutoff_hz"], bb.high_cutoff_hz, bb.channels)
    ok, msg, crb = ctx.start(cal)
    if not ok:
        return None, f"gain cal config rejected: {msg}"
    g_nom = crb.get("gain") or bb.gain
    step = int(np.clip(round(nc["target_fraction_fs"] * ctx.cfg["chip"]["adc_full_scale_v"] / (g_nom * nyx1.DAC_UV_PER_CODE * 1e-6)),
                       1, 400))
    base = nc["dac_base_code"]
    regs.write_many(nyx1.test_signal_routing_writes(base), verify=regs.can_read)
    half = nc["half_period_s"]
    state = {"k": -1}

    def hook(t):
        k = int(t / half)
        if k != state["k"]:
            state["k"] = k
            regs.write(nyx1.VTEST, base + (step if k % 2 else 0))
            return f"vtest {'hi' if k % 2 else 'lo'}"

    cap = rig.capture(nc["capture_s"], hook=hook)
    regs.write(nyx1.VTEST, base)
    x, _ = an.remove_pingpong(cap.data)
    fs = cap.fs
    d = np.abs(np.diff(x, axis=0))
    trace = np.median(d / (np.median(d, 0) + 1e-9), 1)
    peaks, _ = find_peaks(trace, height=np.percentile(trace, 99.5) * 0.5, distance=max(1, int(0.5 * half * fs)))
    edges = [p + 1 for p in peaks]
    w = max(2, int(nc["window_s"] * fs))
    guard = max(1, int(nc["guard_s"] * fs))
    h = an.step_heights(x, edges, guard=guard, win=w)
    if len(h) < 4:
        return None, f"only {len(h)} usable edges in gain cal"
    f_hp = crb.get("low_cutoff_hz") or nc["low_cutoff_hz"]
    droop = np.exp((guard + w / 2) / fs * 2 * np.pi * f_hp)        # undo first-order HP decay at window centre
    codes_per_step = np.median(np.abs(h), 0) * droop
    cpv = codes_per_step / (step * nyx1.DAC_UV_PER_CODE * 1e-6)
    return {"codes_per_v": cpv, "step_codes": step, "n_edges": len(h), "droop_corr": droop, "hp_used_hz": f_hp}, ""


def run(ctx):
    nc, rig, regs, lay = ctx.cfg["noise"], ctx.rig, ctx.regs, ctx.layout
    method, gsrc = pick_method(ctx), pick_gain_source(ctx)
    ctx.log(f"noise: input condition = {method}, gain source = {gsrc}")
    if method == "as_is":
        ctx.pause(f"Inputs as-is: noise includes the electrodes and medium ('{nc['medium']}'). Set the medium, then continue.")
    scheme = "same_electrode" if method == "same_electrode" else ctx.cfg["baseline"]["channel_scheme"]
    configs = [("baseline", ctx.bb(channel_scheme=scheme))]
    for g in nc["sweep"]["gain"]:
        if ctx.accepted("gain", g):
            configs.append(("gain", ctx.bb(channel_scheme=scheme, gain=g)))
    for lo, hi in nc["sweep"]["bandwidth"]:
        configs.append(("bandwidth", ctx.bb(channel_scheme=scheme, low_cutoff_hz=lo, high_cutoff_hz=hi)))
    seen, uniq = set(), []
    for s, bb in configs:
        if bb not in seen:
            seen.add(bb)
            uniq.append((s, bb))

    rows, psds, gains = [], {}, {}
    for swept, bb in uniq:
        g = None
        if gsrc == "internal_dac":
            g, err = measure_gain(ctx, bb, None)
            if g is None:
                ctx.notes.append(f"{bb.key()}: {err}; fell back to nominal gain")
        ok, msg, rb = ctx.start(bb)
        if not ok:
            ctx.notes.append(f"noise: {bb.key()} rejected: {msg}")
            continue
        if method == "internal_short":
            regs.write_many(nyx1.internal_short_writes("sub"), verify=regs.can_read)
        ctx.settle(nc["settle_s"])
        cap = rig.capture(nc["capture_s"])
        x, pp = an.remove_pingpong(cap.data)
        fs = cap.fs
        bits = rb.get("bit_width") or bb.bit_width
        if g is not None:
            cpv, gsrc_used = np.where(g["codes_per_v"] > 0, g["codes_per_v"], np.nan), "internal_dac"
        elif gsrc == "lsb_uv" and nc.get("lsb_uv"):
            cpv, gsrc_used = np.full(x.shape[1], 1 / (nc["lsb_uv"] * 1e-6)), "lsb_uv"
        else:
            gv = rb.get("gain") or bb.gain
            cpv, gsrc_used = np.full(x.shape[1], gv * 2 ** bits / ctx.cfg["chip"]["adc_full_scale_v"]), "nominal"
        f, p = an.psd(x, fs, nc["psd_resolution_hz"])
        p_in = p / cpv[None, :] ** 2
        lo_rb, hi_rb = rb.get("low_cutoff_hz") or bb.low_cutoff_hz, rb.get("high_cutoff_hz") or bb.high_cutoff_hz
        bands = {name: an.band_rms(f, p_in, max(lo, 0.5), min(hi or hi_rb, hi_rb), fs=fs) * 1e6
                 for name, (lo, hi) in nc["bands_hz"].items()}
        psds[(swept, bb.key())] = (f, np.median(np.sqrt(p_in), 1))
        raw_std = cap.data.std(0)
        for k, (_, e, r) in enumerate(bb.channels):
            rows.append({"swept": swept, "config": bb.key(), "gain_req": bb.gain, "gain_rb": rb.get("gain"),
                         "low_rb": lo_rb, "high_rb": hi_rb, "fs": fs, "bits": bits, "channel": k, "electrode": e, "reference": r,
                         "nixel": lay.nixel_of(e), "lfp": lay.is_lfp(e), "method": method, "gain_source": gsrc_used,
                         "codes_per_uv": cpv[k] * 1e-6, **{f"vrms_{n}_uv": float(v[k]) for n, v in bands.items()},
                         "pingpong_codes": float(pp[k]), "flat": bool(raw_std[k] == 0)})
        med = np.nanmedian(bands["full"])
        ctx.log(f"  {bb.key()}: median full-band {med:.2f} µVrms (gain via {gsrc_used})")

    rig.stop()
    base = [r for r in rows if r["swept"] == "baseline"]
    full = np.array([r["vrms_full_uv"] for r in base])
    z = an.robust_z(np.log10(np.where(full > 0, full, np.nan)))
    flagged = []
    for r, zz in zip(base, z):
        r["flag"] = "flat/dead" if r["flat"] else ("noisy" if zz > nc["outlier_z"] else ("low" if zz < -nc["outlier_z"] else ""))
        if r["flag"]:
            flagged.append(r)
    write_csv(rows, ctx.out / "noise.csv")
    vals = {}
    for r in base:
        vals[r["electrode"]] = r["vrms_full_uv"]
        if r["reference"] != r["electrode"] and r["reference"] is not None:
            vals.setdefault(r["reference"], r["vrms_full_uv"])
    heatmap(lay, vals, ctx.out / "noise_map.png", f"Input-referred noise, full band ({method}, gain: {base[0]['gain_source'] if base else '?'})",
            "µVrms", flags=[r["electrode"] for r in flagged])

    def series(sw, xkey):
        groups = {}
        for lfp, name in ((False, "spike nixels"), (True, "LFP nixels")):
            sub = [r for r in rows if r["swept"] in (sw, "baseline") and r["lfp"] == lfp and not r["flat"]]
            xs = sorted({r[xkey] for r in sub})
            if len(xs) < 2:
                continue
            v = [np.array([r["vrms_full_uv"] for r in sub if r[xkey] == x]) for x in xs]
            groups[name] = (xs, [np.median(a) for a in v], [np.percentile(a, 5) for a in v], [np.percentile(a, 95) for a in v])
        return groups

    gs = series("gain", "gain_rb")
    if gs:
        series_plot(gs, ctx.out / "noise_vs_gain.png", "Input-referred noise vs gain", "gain read-back (V/V)", "µVrms", logx=True, logy=True)
    bw = series("bandwidth", "high_rb")
    if bw:
        series_plot(bw, ctx.out / "noise_vs_bandwidth.png", "Input-referred noise vs LP corner", "high cutoff read-back (Hz)", "µVrms", logx=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for (sw, key), (f, asd) in list(psds.items())[:8]:
        ax.loglog(f[1:], asd[1:] * 1e9, lw=1, label=key)
    ax.set_xlabel("Hz")
    ax.set_ylabel("nV/√Hz (input-referred, median channel)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(ctx.out / "noise_spectra.png", dpi=140)
    plt.close(fig)

    summ = []
    for key in dict.fromkeys(r["config"] for r in rows):
        sub = [r for r in rows if r["config"] == key and not r["flat"]]
        if not sub:
            continue
        summ.append({"config": key, "gain_rb": sub[0]["gain_rb"], "band": f"{sub[0]['low_rb']:.3g}–{sub[0]['high_rb']:.4g} Hz",
                     **{f"{n} µVrms (median)": float(np.median([r[f'vrms_{n}_uv'] for r in sub])) for n in nc["bands_hz"]},
                     "p95 full": float(np.percentile([r["vrms_full_uv"] for r in sub], 95)), "gain source": sub[0]["gain_source"]})
    label = {"internal_short": "**amplifier noise** (inputs shorted on-chip to substrate)",
             "same_electrode": "**amplifier noise** (both inputs on the same electrode)",
             "as_is": f"**electrode + medium + amplifier noise** (medium: {nc['medium']}) — not amplifier-only"}[method]
    lines = ["# Noise", "", f"Measured: {label}.", "",
             "Datasheet: 4.5 µVrms at 200 V/V, 27 µVrms at 12.5 V/V.", "",
             md_table(summ, list(summ[0].keys()) if summ else []), "",
             f"Flagged channels at baseline: {len(flagged)}", "",
             md_table(flagged[:40], ["channel", "electrode", "nixel", "lfp", "vrms_full_uv", "flag"]), "",
             "Ping-pong offset removed per channel before spectra (see `pingpong_codes` in noise.csv)."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
    return summ
