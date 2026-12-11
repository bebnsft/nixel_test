"""Noise without touching the inputs. Recording + analysis live in nixel_data; this file only drives the bench.

Input condition (best available unless noise.method is set):
  internal_short  registers: both LNA inputs -> substrate            -> amplifier-only noise
  same_electrode  Synapse channel with electrode_id == reference_id  -> amplifier-only noise
  as_is           normal pairs                                       -> electrode + medium + amplifier (labelled)
Gain used to refer to the input (best available unless noise.gain_source is set):
  internal_dac  per-channel, measured with the on-chip test DAC (registers)
  device        lsb_uV the firmware reports for the running broadband node
  lsb_uv        a value you put in config (e.g. from a DiskWriter file)
  nominal       read-back gain x 2^bits / ADC full scale (assumption)
Amplifier noise without registers: the firmware self-test's "On Chip Inputs Grounded Noise Measurement Test"
(both LNA inputs to substrate, done by the firmware) gives one µVrms value per nixel. It is reported first, as the
amplifier-only result, from this run's self-test (or another self_test.json in the same session).
Raw recordings are saved per config (noise.save_raw: all | baseline | none) in Science's HDF5 layout.
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import gain as gain_an
from nixel_data.analysis import noise as noise_an
from nixel_data.recording import Recording

from .. import nyx1
from .common import check_sweep_applied
from ..report import heatmap, md_table, series_plot


SELF_TEST_GROUNDED = "On Chip Inputs Grounded Noise Measurement Test"


def self_test_amp_noise(ctx):
    """Per-nixel amplifier noise from the firmware self-test (inputs grounded on-chip). Returns (rows, source) or (None, why).
    Assumes the self-test's data[] is in nixel order (panel*64 + nixel), 256 values, µVrms."""
    import json

    st, src = getattr(ctx.rig, "_self_test_result", None), "self-test from this run"
    if st is None:
        found = sorted(ctx.out.parent.glob("*/self_test.json"), key=lambda p: p.stat().st_mtime)
        if found:
            st, src = json.loads(found[-1].read_text()), f"self-test in {found[-1].parent.name}"
    if not st:
        return None, "no self-test in this session (run triage first, in the same command, on a freshly booted SciFi)"
    t = next((t for t in st.get("tests", []) if t.get("name") == SELF_TEST_GROUNDED), None)
    if not t or len(t.get("data") or []) != 256:
        return None, f"self-test has no 256-value '{SELF_TEST_GROUNDED}' result"
    lay = ctx.layout
    rows = [{"nixel": n, "panel": n // 64, "electrode_even": e0, "electrode_odd": e1, "is_lfp": lay.is_lfp(e0),
             "vrms_uv": float(v), "passed": bool(t.get("passed"))} for n, ((e0, e1), v) in enumerate(zip(lay.pairs(), t["data"]))]
    return rows, src


def _amp_section(ctx, rows, src):
    """Write amp_noise_selftest.csv + map; return summary.md lines."""
    import csv

    out, lay = ctx.out, ctx.layout
    with open(out / "amp_noise_selftest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    vals = {}
    for r in rows:
        vals[r["electrode_even"]] = vals[r["electrode_odd"]] = r["vrms_uv"]
    v = np.array([r["vrms_uv"] for r in rows])
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) or 1.0
    flagged = [r for r in rows if (r["vrms_uv"] - med) / (1.4826 * mad) > ctx.cfg["noise"]["outlier_z"]
               and r["vrms_uv"] >= 1.5 * med]       # whole-µV values: z alone would flag 7 µV
    heatmap(lay, vals, out / "amp_noise_selftest_map.png", "Amplifier noise (self-test, inputs grounded on-chip)", "µVrms",
            flags=[r["electrode_even"] for r in flagged])
    per_panel = {f"panel {p}": float(np.median([r["vrms_uv"] for r in rows if r["panel"] == p])) for p in range(4)}
    summ = [{"nixels": len(v), "median µVrms": med, "p95": float(np.percentile(v, 95)), "max": float(v.max()),
             **{k: x for k, x in per_panel.items()}, "spike median": float(np.median([r["vrms_uv"] for r in rows if not r["is_lfp"]])),
             "LFP median": float(np.median([r["vrms_uv"] for r in rows if r["is_lfp"]]))}]
    return ["## Amplifier noise (headline): firmware self-test, inputs grounded on-chip", "",
            f"Source: {src}. Both LNA inputs switched to substrate by the firmware, so no electrode or pickup is included. "
            "Gain/bandwidth during the self-test are set by the firmware and not reported, and values are rounded to 1 µV.", "",
            md_table(summ, list(summ[0])), "", f"Outliers (> {ctx.cfg['noise']['outlier_z']} robust z): {len(flagged)}", "",
            md_table(flagged[:40], ["nixel", "panel", "electrode_even", "electrode_odd", "is_lfp", "vrms_uv"]), "",
            "Map: `amp_noise_selftest_map.png` · data: `amp_noise_selftest.csv`", ""]


def pick_method(ctx):
    m = ctx.cfg["noise"]["method"]
    if m != "auto":
        return m
    if ctx.regs.can_write:
        return "internal_short"
    return "same_electrode" if ctx.caps.get("schemes", {}).get("same_electrode") else "as_is"


def measure_gain(ctx, bb):
    """Step vDAC7 against vDAC8 while streaming; returns (gain result, None) or (None, message)."""
    gc, regs = ctx.cfg["noise"]["gain_cal"], ctx.regs
    cal = type(bb)(bb.gain, bb.sample_rate_hz, bb.bit_width, gc["low_cutoff_hz"], bb.high_cutoff_hz, bb.channels)
    ok, msg, crb = ctx.start(cal)
    if not ok:
        return None, f"gain-cal config rejected: {msg}"
    g_nom = crb.get("gain") or bb.gain
    step = int(np.clip(round(gc["target_fraction_fs"] * ctx.cfg["chip"]["adc_full_scale_v"] / (g_nom * gain_an.DAC_V_PER_CODE)), 1, 400))
    base, half, st = gc["dac_base_code"], gc["half_period_s"], {"k": -1}
    regs.write_many(nyx1.test_signal_routing_writes(base), verify=regs.can_read)

    def hook(t):
        k = int(t / half)
        if k != st["k"]:
            st["k"] = k
            regs.write(nyx1.VTEST, base + (step if k % 2 else 0))
            return "vtest hi" if k % 2 else "vtest lo"

    cap = ctx.rig.capture(gc["capture_s"], hook=hook)
    regs.write(nyx1.VTEST, base)
    rec = Recording.from_capture(cap, bb.channels, meta={"test": "noise/gain_cal", "config_key": cal.key(), "readback": crb,
                                                         "input_condition": "test_dac", "dac_step_codes": step})
    res = gain_an.gain_from_steps(rec, step, half, crb.get("low_cutoff_hz") or gc["low_cutoff_hz"], gc["guard_s"], gc["window_s"])
    if not res["ok"]:
        return None, res["message"]
    rid = ctx.run.save_recording(rec, "gaincal", extra=ctx.config_cols(cal, crb, "gain_cal"))
    ctx.run.add("gain_cal_channel", [{**ctx.config_cols(bb, crb, "gain_cal"), "recording_id": rid, **r}
                                     for r in gain_an.gain_rows(rec, res, crb.get("bit_width") or bb.bit_width,
                                                                ctx.cfg["chip"]["adc_full_scale_v"])])
    return res, None


def run(ctx):
    nc, rig, regs, lay = ctx.cfg["noise"], ctx.rig, ctx.regs, ctx.layout
    method = pick_method(ctx)
    want_gain = nc["gain_source"]
    use_dac = want_gain == "internal_dac" or (want_gain == "auto" and regs.can_write)
    medium = nc["medium"] if method == "as_is" else "n/a (inputs shorted)"
    ctx.log(f"noise: input condition = {method}; gain via {'internal DAC' if use_dac else want_gain}")
    if method == "as_is":
        ctx.pause(f"Inputs as-is: noise includes electrodes + medium ('{nc['medium']}'). Set the medium, then continue.")
    scheme = "same_electrode" if method == "same_electrode" else ctx.cfg["baseline"]["channel_scheme"]
    configs = [("baseline", ctx.bb(channel_scheme=scheme))]
    configs += [("gain", ctx.bb(channel_scheme=scheme, gain=g)) for g in nc["sweep"]["gain"] if ctx.accepted("gain", g)]
    configs += [("bandwidth", ctx.bb(channel_scheme=scheme, low_cutoff_hz=lo, high_cutoff_hz=hi)) for lo, hi in nc["sweep"]["bandwidth"]]
    seen, plan = set(), []
    for s, bb in configs:
        if bb not in seen:
            seen.add(bb)
            plan.append((s, bb))

    all_rows, psds = [], {}
    for swept, bb in plan:
        gres = None
        if use_dac:
            gres, err = measure_gain(ctx, bb)
            if gres is None:
                ctx.note(f"{bb.key()}: gain cal failed ({err}); falling back")
        ok, msg, rb = ctx.start(bb)
        if not ok:
            ctx.note(f"noise: {bb.key()} rejected: {msg}")
            continue
        if method == "internal_short":
            regs.write_many(nyx1.internal_short_writes("sub"), verify=regs.can_read)
        ctx.settle(nc["settle_s"])
        dev_lsb = rig.device_lsb_uv() if hasattr(rig, "device_lsb_uv") else None
        cap = rig.capture(nc["capture_s"])
        if want_gain in ("auto", "device") and dev_lsb:
            lsb, lsb_src = dev_lsb, "device"
        elif want_gain in ("auto", "lsb_uv") and nc.get("lsb_uv"):
            lsb, lsb_src = nc["lsb_uv"], "lsb_uv (config)"
        else:
            lsb, lsb_src = None, "unknown"
        rec = Recording.from_capture(cap, bb.channels, lsb_uv=lsb, lsb_source=lsb_src,
                                     meta={"test": "noise", "config_key": bb.key(), "readback": rb, "swept": swept,
                                           "input_condition": method, "medium": medium})
        bits = rb.get("bit_width") or bb.bit_width
        cpv, gsrc = noise_an.codes_per_v_from(rec, per_channel=gres["codes_per_v"] if gres else None,
                                              nominal_gain_vv=rb.get("lna_gain_applied") or rb.get("gain") or bb.gain,
                                              adc_fs_v=ctx.cfg["chip"]["adc_full_scale_v"], bits=bits)
        rows, (f, med_asd) = noise_an.noise_rows(rec, cpv, (rb.get("lna_low_applied_hz", rb.get("low_cutoff_hz")),
                                                       rb.get("lna_high_applied_hz", rb.get("high_cutoff_hz"))),
                                                 {k: tuple(v) for k, v in nc["bands_hz"].items()}, nc["psd_resolution_hz"], lay)
        save = nc.get("save_raw", "baseline")
        rid = None
        if save == "all" or (save == "baseline" and swept == "baseline"):
            rid = ctx.run.save_recording(rec, swept, extra=ctx.config_cols(bb, rb, swept))
        cc = ctx.config_cols(bb, rb, swept)
        for r in rows:
            r.update(cc, recording_id=rid, input_condition=method, medium=medium, gain_source=gsrc)
        all_rows += rows
        psds[bb.key()] = (f, med_asd)
        ctx.log(f"  {bb.key()}: median full-band {np.nanmedian([r['vrms_full_uv'] for r in rows]):.2f} µVrms (gain: {gsrc})")
    rig.stop()

    check_sweep_applied(ctx, all_rows, "gain")
    base = [r for r in all_rows if r["swept"] == "baseline"]
    flagged = noise_an.flag_rows(base, nc["outlier_z"])
    for r in all_rows:
        r.setdefault("flag", "")
    ctx.run.add("noise_channel", all_rows)
    _report(ctx, all_rows, base, flagged, psds, method)
    amp, src = self_test_amp_noise(ctx)
    summ = ctx.out / "summary.md"
    text = summ.read_text()
    head, _, rest = text.partition("\n\n")                # keep the "# Noise" title first
    if amp and method == "as_is" and base:
        a_med = float(np.median([r["vrms_uv"] for r in amp]))
        m_med = float(np.nanmedian([r["vrms_full_uv"] for r in base]))
        lim = nc.get("pickup_ratio", 1.5)
        if a_med > 0 and m_med > lim * a_med:
            ctx.flag_invalid(f"as-is noise ({m_med:.1f} µVrms median) is {m_med / a_med:.1f}x the self-test amplifier noise "
                             f"({a_med:.1f} µVrms): it measures electrode pickup, not the amplifier. Use the self-test value "
                             "for amplifier noise.")
    if amp:
        ctx.log(f"  amplifier noise (self-test, grounded): median {np.median([r['vrms_uv'] for r in amp]):.2f} µVrms ({src})")
        extra = _amp_section(ctx, amp, src) + (["## Measured through the electrodes", ""] if method == "as_is" else [])
    else:
        ctx.log(f"  amplifier noise from self-test: not available ({src})")
        extra = [f"Amplifier noise from self-test: not available ({src}).", ""]
    if ctx.invalid:
        extra = ["## Validity", ""] + [f"- **Invalid:** {m}" for m in ctx.invalid] + [""] + extra
    summ.write_text(head + "\n\n" + "\n".join(extra) + "\n" + rest)
    return all_rows


def _report(ctx, rows, base, flagged, psds, method):
    nc, lay, out = ctx.cfg["noise"], ctx.layout, ctx.out
    vals = {}
    for r in base:
        vals[r["electrode_id"]] = r["vrms_full_uv"]
        if r["reference_id"] not in (r["electrode_id"], None, -1):
            vals.setdefault(r["reference_id"], r["vrms_full_uv"])
    if base:
        heatmap(lay, vals, out / "noise_map.png", f"Input-referred noise, full band ({method}, gain: {base[0]['gain_source']})",
                "µVrms", flags=[r["electrode_id"] for r in flagged])

    def series(sw, xkey):
        groups = {}
        for lfp, name in ((False, "spike nixels"), (True, "LFP nixels")):
            sub = [r for r in rows if r["swept"] in (sw, "baseline") and r["is_lfp"] == lfp and not r["flat"] and r[xkey] is not None]
            xs = sorted({r[xkey] for r in sub})
            if len(xs) >= 2:
                v = [np.array([r["vrms_full_uv"] for r in sub if r[xkey] == x]) for x in xs]
                groups[name] = (xs, [np.nanmedian(a) for a in v], [np.nanpercentile(a, 5) for a in v], [np.nanpercentile(a, 95) for a in v])
        return groups

    if (g := series("gain", "gain_rb")):
        series_plot(g, out / "noise_vs_gain.png", "Input-referred noise vs gain", "gain read-back (V/V)", "µVrms", logx=True, logy=True)
    if (g := series("bandwidth", "high_cutoff_rb_hz")):
        series_plot(g, out / "noise_vs_bandwidth.png", "Input-referred noise vs LP corner", "high cutoff read-back (Hz)", "µVrms", logx=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for key, (f, asd) in list(psds.items())[:8]:
        ax.loglog(f[1:], asd[1:] * 1e9, lw=1, label=key)
    ax.set_xlabel("Hz")
    ax.set_ylabel("nV/√Hz (input-referred, median channel)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(out / "noise_spectra.png", dpi=140)
    plt.close(fig)
    summ = []
    for key in dict.fromkeys(r["config_key"] for r in rows):
        sub = [r for r in rows if r["config_key"] == key and not r["flat"]]
        if sub:
            summ.append({"config": key, "gain_rb": sub[0]["gain_rb"],
                         "band_hz": f"{sub[0]['low_cutoff_rb_hz'] or 0:.3g}–{sub[0]['high_cutoff_rb_hz'] or 0:.4g}",
                         **{f"{n} µVrms": float(np.nanmedian([r[f'vrms_{n}_uv'] for r in sub])) for n in nc["bands_hz"]},
                         "p95 full": float(np.nanpercentile([r["vrms_full_uv"] for r in sub], 95)), "gain source": sub[0]["gain_source"]})
    label = {"internal_short": "**amplifier noise** (inputs shorted on-chip to substrate)",
             "same_electrode": "**amplifier noise** (both inputs on the same electrode)",
             "as_is": f"**electrode + medium + amplifier noise** (medium: {nc['medium']}), not amplifier-only"}[method]
    lines = ["# Noise", "", f"Run `{ctx.run.id}` · measured: {label}.", "", "Datasheet: 4.5 µVrms at 200 V/V, 27 µVrms at 12.5 V/V.", "",
             md_table(summ, list(summ[0]) if summ else []), "", f"Flagged channels at baseline: {len(flagged)}", "",
             md_table(flagged[:40], ["channel", "electrode_id", "nixel", "is_lfp", "vrms_full_uv", "flag"]), "",
             "Data: `tables/noise_channel/`, `tables/gain_cal_channel/`, raw in `raw/` (Science HDF5). "
             "Ping-pong offset removed per channel before spectra."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
