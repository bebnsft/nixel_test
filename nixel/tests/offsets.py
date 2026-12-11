"""Offsets — DC output offset map, ping-pong offset, headroom, and the constant vs gain-scaling split.

Synapse tier is enough: the LNA is AC-coupled, so the settled mean code is the channel's own offset whatever the
electrodes see. Measured at every gain in offsets.gains; the gain sweep separates an offset that scales with gain
(input-referred) from one that doesn't (output stage / ADC). Doubles as a dead-chip triage: flat channels, channels
at a rail and whole-panel patterns all show on the map. Analysis: nixel_data.analysis.offsets.
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import offsets as off

from ..report import heatmap, hist, md_table
from .common import code_range_spec, fs_v, input_method, record, start_quiet


def _selftest_lsb(ctx):
    """Median ADC LSB (µV) from this run's self-test, if one ran; used to turn codes into mV at the ADC."""
    st = getattr(ctx.rig, "_self_test_result", None) or {}
    t = next((t for t in st.get("tests", []) if t.get("name") == "ADC Calibration Test" and t.get("data")), None)
    return float(np.median(t["data"])) if t else None


def run(ctx):
    oc, lay = ctx.cfg["offsets"], ctx.layout
    method = input_method(ctx)
    gains = [g for g in oc["gains"] if ctx.accepted("gain", g)]
    if not gains:                                   # never produce a silently empty report
        g0 = float(ctx.cfg["baseline"]["gain"])
        msg = (f"offsets: none of the requested gains {oc['gains']} is usable per the probe "
               f"(accepted: {ctx.caps.get('accepted', {}).get('gain')}); measuring at the baseline gain {g0:g} only")
        ctx.log("  " + msg)
        ctx.note(msg)
        gains = [g0]
    rows, base_key = [], None
    for g in gains:
        bb = ctx.bb(gain=g)
        ok, msg, rb, bbq = start_quiet(ctx, bb, method)
        if not ok:
            ctx.note(f"offsets G={g}: rejected: {msg}")
            continue
        ctx.settle(oc["settle_s"])
        rec = record(ctx, bbq, rb, oc["capture_s"], {"test": "offsets", "input_condition": method})
        bits = rb.get("bit_width") or bb.bit_width
        cc = ctx.config_cols(bb, rb, "gain")
        rid = ctx.run.save_recording(rec, f"G{g:g}", extra=cc) if oc.get("save_raw", False) else None
        rs = off.offset_rows(rec, bits, fs_v(ctx), oc["discard_s"], lay, oc["rail_frac"], oc["outlier_z"],
                             range_spec=code_range_spec(ctx, bb.sample_rate_hz), clip_frac=oc.get("clip_frac", 0.01),
                             adc_lsb_uv=_selftest_lsb(ctx))
        for r in rs:
            r.update(cc, recording_id=rid, input_condition=method)
        rows += rs
        if g == ctx.cfg["baseline"]["gain"] or base_key is None:
            base_key = bb.key()
        flags = {}
        for r in rs:
            if r["flag"]:
                flags[r["flag"]] = flags.get(r["flag"], 0) + 1
        ctx.log(f"  G={rb.get('gain') or g:g}: offset median {np.median([r['offset_mv_adc'] for r in rs]):+.1f} mV at ADC, "
                f"spread (p95-p5) {np.subtract(*np.percentile([r['offset_mv_adc'] for r in rs], [95, 5])):.1f} mV, "
                f"min headroom {min(r['headroom_pct_fs'] for r in rs):.1f} % FS, flags {flags or 'none'}")
    ctx.rig.stop()
    from .common import check_sweep_applied
    if not check_sweep_applied(ctx, rows, "gain"):
        ctx.note("constant vs gain-scaling split skipped: the gain never changed")
    model = off.offset_model(rows)
    for m in model:
        m.setdefault("nixel", lay.nixel_of(m["electrode_id"]))
    ctx.run.add("offset_channel", rows)
    ctx.run.add("offset_model_channel", model)
    _report(ctx, rows, model, base_key, method)
    return rows


def _report(ctx, rows, model, base_key, method):
    out, lay = ctx.out, ctx.layout
    base = [r for r in rows if r["config_key"] == base_key]
    if base:
        heatmap(lay, {r["electrode_id"]: r["offset_mv_adc"] for r in base}, out / "offset_map.png",
                f"DC offset at the ADC ({base[0]['gain_rb'] or base[0]['gain_req']:g} V/V)", "mV",
                flags=[r["electrode_id"] for r in base if r["flag"]])
        heatmap(lay, {r["electrode_id"]: r["pingpong_codes"] for r in base}, out / "pingpong_map.png",
                "Ping-pong offset (half even/odd difference)", "codes")
    if model:
        heatmap(lay, {m["electrode_id"]: m["gain_scaling_uv_in"] for m in model}, out / "offset_input_referred_map.png",
                "Offset part that scales with gain (input-referred)", "µV")
        hist({"constant (mV at ADC)": [m["const_mv_adc"] for m in model]}, out / "offset_const_hist.png",
             "Constant offset component", "mV at ADC")
    summ = []
    for key in dict.fromkeys(r["config_key"] for r in rows):
        s = [r for r in rows if r["config_key"] == key]
        v = [r["offset_mv_adc"] for r in s if r["flag"] != "flat/dead"]
        summ.append({"config": key, "gain_rb": s[0]["gain_rb"], "median mV": float(np.median(v)) if v else np.nan,
                     "p5 mV": float(np.percentile(v, 5)) if v else np.nan, "p95 mV": float(np.percentile(v, 95)) if v else np.nan,
                     "min headroom % FS": float(min(r["headroom_pct_fs"] for r in s)),
                     "|ping-pong| median codes": float(np.median([abs(r["pingpong_codes"]) for r in s])),
                     "flat/dead": sum(r["flag"] == "flat/dead" for r in s), "clipped": sum(r["flag"] == "clipped" for r in s), "near rail": sum(r["flag"] == "near rail" for r in s),
                     "outliers": sum(r["flag"] == "outlier" for r in s)})
    panel = []
    for p in range(4):
        s = [r for r in base if lay.split(r["electrode_id"])[0] == p]
        if s:
            panel.append({"panel": p, "channels": len(s), "median mV": float(np.median([r["offset_mv_adc"] for r in s])),
                          "flat/dead": sum(r["flag"] == "flat/dead" for r in s), "clipped": sum(r["flag"] == "clipped" for r in s),
                          "near rail": sum(r["flag"] == "near rail" for r in s)})
    dead_all = base and all(r["flag"] in ("flat/dead", "clipped") for r in base)
    lines = ["# Offsets", "", f"Run `{ctx.run.id}` · input: {method}", ""]
    if dead_all:
        lines += ["**Every channel is flat or at a rail.** The data path works but the front end doesn't: check chip power "
                  "(meter), the probe's self-test, and whether the SciFi still reports the peripheral.", ""]
    lines += [md_table(summ, list(summ[0]) if summ else []), "", "## By panel (baseline)", "", md_table(panel, list(panel[0]) if panel else []), ""]
    if model:
        lines += ["## Constant vs gain-scaling split", "",
                  md_table([{"channels": len(model), "const mV at ADC (median)": float(np.median([m["const_mv_adc"] for m in model])),
                             "const spread mV (p95-p5)": float(np.subtract(*np.percentile([m["const_mv_adc"] for m in model], [95, 5]))),
                             "gain-scaling µV in (median)": float(np.median([m["gain_scaling_uv_in"] for m in model])),
                             "gain-scaling spread µV (p95-p5)": float(np.subtract(*np.percentile([m["gain_scaling_uv_in"] for m in model], [95, 5])))}],
                           ["channels", "const mV at ADC (median)", "const spread mV (p95-p5)", "gain-scaling µV in (median)",
                            "gain-scaling spread µV (p95-p5)"]), "",
                  "A constant part that dominates points at the output stage / ADC; a part that scales with gain is "
                  "input-referred (switch charge injection, leakage, mismatch before the gain)."]
    lines += ["", "Data: `tables/offset_channel/`, `tables/offset_model_channel/`."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
