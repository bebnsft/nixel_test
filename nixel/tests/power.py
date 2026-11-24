"""Power — KWS-2303C between SciFi 2 and the Nixel board (board = LDOs + USB bridge + NYX1).

I_meter = I_LDO_q + I_bridge(link, traffic) + I_chip.  Through LDOs, a mA at the meter is a mA at the chip.

1. link check: the stream runs with the meter inline (no fall-back/drops that would change board power)
2. reference states: stopped (chip in reset defaults), streaming baseline, and with register access
   chip-off (everything powered down, host clock still running) + a block-by-block ladder
3. one-factor sweeps as an A-B-A chain (baseline between every point) -> deltas immune to drift
4. deltas -> chip power: analog knobs (gain, cutoffs) live on the 2.5 V rails, P = 2.5 V x dI exactly;
   mode / channel count mix 1.2 V and 2.5 V rails, reported as a range + point estimate
"""
from __future__ import annotations

import numpy as np

from .. import nyx1
from ..analysis import linfit
from ..report import delta_plot, md_table, write_csv

ANALOG = {"gain", "low_cutoff_hz", "high_cutoff_hz"}
V_MIXED_POINT = 1.94      # datasheet: 30 mW from (22/2.5 + 8/1.2) mA


def _read(ctx, label, kind, extra=None):
    ctx.settle(ctx.cfg["power"]["settle_s"])
    r = ctx.meter.read(label)
    st = ctx.rig.state()
    row = {"label": label, "kind": kind, "v": r.v, "i_ma": r.i_ma, "i_std_ma": r.i_std_ma, "n": r.n,
           "p_meter_mw": r.p_mw, "state_after": st, **(extra or {})}
    ctx.log(f"  {label:38s} {r.i_ma:8.3f} mA  ({r.p_mw:7.1f} mW at meter)  state={st}")
    return row


def run(ctx):
    pc, rig, regs = ctx.cfg["power"], ctx.rig, ctx.rig.regs
    rows, base = [], ctx.bb()
    sweep = []
    for param, values in pc["sweep"].items():
        for v in values:
            if param == "mode":
                ov, key, ok = {"sample_rate_hz": v[0], "bit_width": v[1]}, f"{v[0]},{v[1]}", ctx.accepted("mode", f"{v[0]},{v[1]}")
            else:
                ov, key, ok = {param: v}, str(v), ctx.accepted(param, v)
            bb = ctx.bb(**ov)
            if bb == base:
                continue
            if not ok:
                ctx.notes.append(f"power: skipped {param}={key} (rejected in probe)")
                continue
            sweep.append((param, key, bb))
    n_reads = 3 + (2 + len(nyx1.LADDER) if regs.can_write else 0) + 2 * len(sweep)
    per = pc["settle_s"] + ctx.meter.n * ctx.meter.gap
    ctx.log(f"power: {len(sweep)} sweep points, ~{n_reads} meter readings, ~{n_reads * per / 60:.0f} min")

    # 1. link check
    ok, msg, rb = ctx.start(base)
    if not ok:
        raise RuntimeError(f"baseline would not start: {msg}")
    cap = rig.capture(pc["link_check_s"], keep_data=False)
    gaps = int(np.sum(np.diff(cap.seq) != 1)) if len(cap.seq) > 1 else -1
    link = {"frames": len(cap.seq), "seq_gaps": gaps, "expected": int(base.sample_rate_hz * cap.wall_s)}
    ctx.log(f"link check with meter inline: {link}")
    if link["frames"] < 0.9 * link["expected"]:
        ctx.notes.append(f"LINK CHECK: only {link['frames']}/{link['expected']} frames with meter inline — "
                         "board power may not represent normal operation (USB fallback?)")

    # 2. reference states
    rig.stop()
    rows.append(_read(ctx, "stopped (chip reset defaults)", "reference"))
    ctx.start(base)
    rows.append(_read(ctx, "streaming baseline", "reference", {"config": base.key()}))
    ladder = []
    if regs.can_write:
        snap = regs.snapshot()
        regs.write_many(nyx1.chip_off_writes(snap), verify=regs.can_read)
        off = _read(ctx, "chip off (regs, clock running)", "reference")
        rows.append(off)
        if snap:
            prev = off
            for name, addrs in nyx1.LADDER:
                regs.write_many([(a, snap[a]) for a in addrs], verify=True)
                r = _read(ctx, f"ladder + {name}", "ladder")
                r["block_delta_ma"] = r["i_ma"] - prev["i_ma"]
                rows.append(r)
                ladder.append(r)
                prev = r
        ctx.start(base)
    else:
        ctx.notes.append("No register access: 'chip off' baseline and ladder skipped; absolute chip power is relative "
                         "to the reset state (serializers and DACs default ON), so it under-reads.")

    # 3. A-B-A sweep chain
    a_prev = _read(ctx, "A baseline", "A", {"config": base.key()})
    rows.append(a_prev)
    deltas = []
    for param, key, bb in sweep:
        ok, msg, rb = ctx.start(bb)
        if not ok:
            ctx.notes.append(f"power: {param}={key} failed to start: {msg}")
            ctx.start(base)
            continue
        b = _read(ctx, f"{param}={key}", "B", {"param": param, "value": key, "config": bb.key(),
                                               **{f"rb_{k}": v for k, v in rb.items()}, "mbps": bb.n_channels * bb.bit_width * bb.sample_rate_hz / 1e6})
        rows.append(b)
        ctx.start(base)
        a_next = _read(ctx, "A baseline", "A", {"config": base.key()})
        rows.append(a_next)
        d = b["i_ma"] - (a_prev["i_ma"] + a_next["i_ma"]) / 2
        e = np.sqrt(b["i_std_ma"] ** 2 / b["n"] + (a_prev["i_std_ma"] ** 2 + a_next["i_std_ma"] ** 2) / (4 * a_prev["n"]))
        deltas.append({"param": param, "value": key, "label": f"{param}={key}", "delta_ma": d, "delta_err_ma": e,
                       "a_drift_ma": a_next["i_ma"] - a_prev["i_ma"], "mbps": b["mbps"],
                       **{k: v for k, v in b.items() if k.startswith("rb_")}})
        a_prev = a_next

    # 4. analysis
    a_vals = np.array([r["i_ma"] for r in rows if r["kind"] == "A"])
    scatter = float(np.std(np.diff(a_vals)) / np.sqrt(2)) if len(a_vals) > 2 else 0.0
    dl = ctx.meter.detection_limit_ma(scatter)
    for d in deltas:
        d["resolved"] = abs(d["delta_ma"]) > max(dl, 2 * d["delta_err_ma"])
        if d["param"] in ANALOG:
            d["chip_p_mw"] = 2.5 * d["delta_ma"]
            d["chip_p_lo_mw"] = d["chip_p_hi_mw"] = d["chip_p_mw"]
        else:
            d["chip_p_mw"] = V_MIXED_POINT * d["delta_ma"]
            lo, hi = sorted([1.2 * d["delta_ma"], 2.5 * d["delta_ma"]])
            d["chip_p_lo_mw"], d["chip_p_hi_mw"] = lo, hi
    ref = {r["label"]: r for r in rows if r["kind"] == "reference"}
    base_i = np.mean(a_vals) if len(a_vals) else ref["streaming baseline"]["i_ma"]
    absolute = []

    def ab(label, i):
        absolute.append({"quantity": label, "i_ma": i, "chip_p_mw_range": f"{1.2 * i:.1f}–{2.5 * i:.1f}",
                         "chip_p_mw_point": V_MIXED_POINT * i})

    floor_key = "chip off (regs, clock running)" if "chip off (regs, clock running)" in ref else "stopped (chip reset defaults)"
    if ladder:
        core = next(r for r in ladder if r["label"].endswith("adc"))
        ab("chip core, serializers off (ladder 'adc' – chip off)", core["i_ma"] - ref[floor_key]["i_ma"])
        ab("serializers + USB-bridge traffic (baseline – ladder 'adc')", base_i - core["i_ma"])
    ab(f"total: baseline – {floor_key} (includes bridge traffic)", base_i - ref[floor_key]["i_ma"])
    if "chip off (regs, clock running)" in ref:
        r0 = ref["stopped (chip reset defaults)"]["i_ma"] - ref["chip off (regs, clock running)"]["i_ma"]
        absolute.append({"quantity": "reset-state chip current (what 'stopped' still burns)", "i_ma": r0,
                         "chip_p_mw_range": f"{1.2 * r0:.1f}–{2.5 * r0:.1f}", "chip_p_mw_point": V_MIXED_POINT * r0})
    models = []
    for param, x_key in (("n_channels", "value"), ("mode", "mbps")):
        pts = [d for d in deltas if d["param"] == param]
        if len(pts) >= 2:
            x0 = base.n_channels if param == "n_channels" else base.n_channels * base.bit_width * base.sample_rate_hz / 1e6
            xs = [x0] + [float(d[x_key]) for d in pts]
            ys = [0.0] + [d["delta_ma"] for d in pts]
            f = linfit(xs, ys)
            unit = "mA per channel" if param == "n_channels" else "mA per Mbps"
            models.append({"model": f"ΔI vs {'channels' if param == 'n_channels' else 'payload Mbps'}", "slope": f["slope"],
                           "slope_se": f["slope_se"], "unit": unit, "r2": f["r2"], "n_points": len(xs)})

    write_csv(rows, ctx.out / "power_readings.csv")
    write_csv(deltas, ctx.out / "power_deltas.csv")
    for param in dict.fromkeys(d["param"] for d in deltas):
        delta_plot([d for d in deltas if d["param"] == param], ctx.out / f"power_{param}.png",
                   f"Probe-board current change vs {param} (A-B-A, grey = not resolved)", limit=dl)
    if ladder:
        delta_plot([{**r, "delta_ma": r["block_delta_ma"], "delta_err_ma": r["i_std_ma"], "label": r["label"].replace("ladder + ", "")}
                    for r in ladder], ctx.out / "power_ladder.png", "Current added by each block (chip-off ladder)", limit=dl)

    lines = ["# Power", "", f"Meter: {ctx.meter.name}, {ctx.meter.n} readings/point. Baseline `{base.key()}`.", "",
             f"Link check with meter inline: {link}", "",
             f"**Detection limit:** {dl:.2f} mA (display resolution {ctx.meter.res_ma} mA, A-to-A scatter {scatter:.2f} mA). "
             "Deltas below it are greyed out, not fitted.", "",
             "## Absolute chip current", "", md_table(absolute, ["quantity", "i_ma", "chip_p_mw_range", "chip_p_mw_point"]), "",
             "Chip power from VBUS current is a range (rails are 1.2 V and 2.5 V); the point estimate uses the datasheet's "
             "analog/digital split. Datasheet: ≤ 30 mW at 32 kHz / 12-bit / 160 MHz clock; ~15 mW at 16 kHz / 10-bit / 20 MHz.", "",
             "## Reference states", "", md_table(list(ref.values()), ["label", "i_ma", "i_std_ma", "p_meter_mw", "state_after"]), ""]
    if ladder:
        lines += ["## Block-by-block ladder (from chip-off)", "", md_table(ladder, ["label", "i_ma", "block_delta_ma"]), "",
                  "The serializer step also restarts data flow, so it contains the USB bridge's traffic current. Chip-only "
                  "serializer power and bridge traffic can't be split from VBUS alone; use the bridge datasheet's "
                  "current-vs-throughput figure for an estimate.", ""]
    lines += ["## Sweep deltas vs baseline", "",
              "Gain/cutoffs: chip power = 2.5 V × ΔI (analog rails). Mode/channels: range 1.2–2.5 V × ΔI, point at 1.94 V.", "",
              md_table(deltas, ["label", "delta_ma", "delta_err_ma", "resolved", "chip_p_mw", "chip_p_lo_mw", "chip_p_hi_mw", "a_drift_ma"]
                       + [k for k in (deltas[0] if deltas else {}) if k.startswith("rb_")][:4]), ""]
    if models:
        lines += ["## Fitted models", "", md_table(models, ["model", "slope", "slope_se", "unit", "r2", "n_points"]), "",
                  "Channel-count slope includes the extra USB-bridge traffic for each channel; the mode slope is "
                  "chip ADC/serializer + bridge per Mbps. Separate them with register access (chip-off ladder).", ""]
    if ctx.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
    rig.stop()
    return {"deltas": deltas, "absolute": absolute}
