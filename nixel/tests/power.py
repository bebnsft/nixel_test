"""Power — KWS-2303C between SciFi 2 and the Nixel board (board = LDOs + USB bridge + NYX1).
Delta maths and rail conversion live in nixel_data.analysis.power.

1. link check with the meter inline
2. reference states: stopped (chip reset defaults), streaming baseline; with registers: chip-off + block ladder
3. one-factor sweeps as an A-B-A chain -> drift-immune deltas
4. deltas -> chip power (2.5 V exact for analog knobs; 1.2–2.5 V range for mode/channels)
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from nixel_data.analysis.power import V_MIXED_POINT, aba_deltas, detection_limit_ma
from nixel_data.analysis.signal import linfit

from .. import nyx1
from ..report import delta_plot, md_table

OFF = "chip off (regs, clock running)"
STOPPED = "stopped (chip reset defaults)"


def _read(ctx, readings, label, kind, param=None, value=None, bb=None, payload=None):
    ctx.settle(ctx.cfg["power"]["settle_s"])
    r = ctx.meter.read(label)
    st = ctx.rig.state()
    row = {"label": label, "kind": kind, "param": param, "value": value, "config_key": bb.key() if bb else None,
           "v": r.v, "i_ma": r.i_ma, "i_std_ma": r.i_std_ma, "n": r.n, "p_meter_mw": r.p_mw, "state_after": st,
           "t_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    readings.append(row)
    ctx.log(f"  {label:38s} {r.i_ma:8.3f} mA  ({r.p_mw:7.1f} mW at meter)  state={st}")
    return {**row, "payload_mbps": payload}


def run(ctx):
    pc, rig, regs = ctx.cfg["power"], ctx.rig, ctx.rig.regs
    base, readings, chain = ctx.bb(), [], []
    sweep = []
    for param, values in pc["sweep"].items():
        for v in values:
            if param == "mode":
                ov, key = {"sample_rate_hz": v[0], "bit_width": v[1]}, f"{v[0]},{v[1]}"
            else:
                ov, key = {param: v}, str(v)
            bb = ctx.bb(**ov)
            if bb == base:
                continue
            if not ctx.accepted(param, key):
                ctx.note(f"power: skipped {param}={key} (rejected in probe)")
                continue
            sweep.append((param, key, bb))
    n_reads = 3 + (2 + len(nyx1.LADDER) if regs.can_write else 0) + 2 * len(sweep)
    ctx.log(f"power: {len(sweep)} sweep points, ~{n_reads} meter readings, "
            f"~{n_reads * (pc['settle_s'] + ctx.meter.n * ctx.meter.gap) / 60:.0f} min")

    ok, msg, rb = ctx.start(base)
    if not ok:
        raise RuntimeError(f"baseline would not start: {msg}")
    cap = rig.capture(pc["link_check_s"], keep_data=False)
    link = {"frames": len(cap.seq), "seq_gaps": int(np.sum(np.diff(cap.seq) != 1)) if len(cap.seq) > 1 else -1,
            "expected": int(base.sample_rate_hz * cap.wall_s)}
    ctx.log(f"link check with meter inline: {link}")
    if link["frames"] < 0.9 * link["expected"]:
        ctx.note(f"LINK CHECK: only {link['frames']}/{link['expected']} frames with the meter inline; board power may not be normal operation")

    rig.stop()
    ref = {STOPPED: _read(ctx, readings, STOPPED, "reference")}
    ctx.start(base)
    ref["streaming baseline"] = _read(ctx, readings, "streaming baseline", "reference", bb=base)
    ladder = []
    if regs.can_write:
        snap = regs.snapshot()
        regs.write_many(nyx1.chip_off_writes(snap), verify=regs.can_read)
        prev = ref[OFF] = _read(ctx, readings, OFF, "reference")
        if snap:
            for name, addrs in nyx1.LADDER:
                regs.write_many([(a, snap[a]) for a in addrs], verify=True)
                r = _read(ctx, readings, f"ladder + {name}", "ladder")
                ladder.append({**r, "block": name, "block_delta_ma": r["i_ma"] - prev["i_ma"]})
                prev = r
        ctx.start(base)
    else:
        ctx.note("No register access: chip-off baseline and ladder skipped; absolute chip power is relative to the reset state "
                 "(serializers and DACs default ON), so it under-reads.")

    chain.append(_read(ctx, readings, "A baseline", "A", bb=base))
    for param, key, bb in sweep:
        ok, msg, rb = ctx.start(bb)
        if not ok:
            ctx.note(f"power: {param}={key} failed to start: {msg}")
            ctx.start(base)
            continue
        pay = bb.n_channels * bb.bit_width * bb.sample_rate_hz / 1e6
        chain.append(_read(ctx, readings, f"{param}={key}", "B", param, key, bb, pay))
        ctx.start(base)
        chain.append(_read(ctx, readings, "A baseline", "A", bb=base))

    dl, scatter = detection_limit_ma(ctx.meter.res_ma, ctx.meter.n, [r["i_ma"] for r in chain if r["kind"] == "A"])
    deltas = aba_deltas(chain, dl)
    ctx.run.add("power_reading", readings)
    ctx.run.add("power_delta", deltas)
    rig.stop()
    _report(ctx, base, ref, ladder, chain, deltas, dl, scatter, link)
    return deltas


def _report(ctx, base, ref, ladder, chain, deltas, dl, scatter, link):
    out = ctx.out
    base_i = float(np.mean([r["i_ma"] for r in chain if r["kind"] == "A"])) if chain else ref["streaming baseline"]["i_ma"]
    floor = OFF if OFF in ref else STOPPED
    absolute = []

    def ab(label, i):
        absolute.append({"quantity": label, "i_ma": i, "chip_p_mw_range": f"{1.2 * i:.1f}–{2.5 * i:.1f}", "chip_p_mw_point": V_MIXED_POINT * i})

    if ladder:
        core = next(r for r in ladder if r["block"] == "adc")
        ab("chip core, serializers off (ladder 'adc' – chip off)", core["i_ma"] - ref[floor]["i_ma"])
        ab("serializers + USB-bridge traffic (baseline – ladder 'adc')", base_i - core["i_ma"])
    ab(f"total: baseline – {floor} (includes bridge traffic)", base_i - ref[floor]["i_ma"])
    if OFF in ref:
        ab("reset-state chip current (what 'stopped' still burns)", ref[STOPPED]["i_ma"] - ref[OFF]["i_ma"])
    models = []
    for param, xk in (("n_channels", "value"), ("mode", "payload_mbps")):
        pts = [d for d in deltas if d["param"] == param]
        if len(pts) >= 2:
            x0 = base.n_channels if param == "n_channels" else base.n_channels * base.bit_width * base.sample_rate_hz / 1e6
            f = linfit([x0] + [float(d[xk]) for d in pts], [0.0] + [d["delta_ma"] for d in pts])
            models.append({"model": f"ΔI vs {'channels' if param == 'n_channels' else 'payload Mbps'}", "slope": f["slope"],
                           "slope_se": f["slope_se"], "unit": "mA/channel" if param == "n_channels" else "mA/Mbps", "r2": f["r2"]})
    for param in dict.fromkeys(d["param"] for d in deltas):
        delta_plot([{**d, "label": f"{d['param']}={d['value']}"} for d in deltas if d["param"] == param], out / f"power_{param}.png",
                   f"Probe-board current change vs {param} (A-B-A, grey = not resolved)", limit=dl)
    if ladder:
        delta_plot([{"label": r["block"], "delta_ma": r["block_delta_ma"], "delta_err_ma": r["i_std_ma"]} for r in ladder],
                   out / "power_ladder.png", "Current added by each block (chip-off ladder)", limit=dl)
    lines = ["# Power", "", f"Run `{ctx.run.id}` · meter: {ctx.meter.name}, {ctx.meter.n} readings/point · baseline `{base.key()}`", "",
             f"Link check with meter inline: {link}", "",
             f"**Detection limit:** {dl:.2f} mA (display {ctx.meter.res_ma} mA, A-to-A scatter {scatter:.2f} mA). Grey = below it.", "",
             "## Absolute chip current", "", md_table(absolute, ["quantity", "i_ma", "chip_p_mw_range", "chip_p_mw_point"]), "",
             "Chip power from VBUS current is a range (1.2 V and 2.5 V rails); the point estimate uses the datasheet split. "
             "Datasheet: ≤ 30 mW at 32 kHz / 12-bit / 160 MHz; ~15 mW at 16 kHz / 10-bit / 20 MHz.", "",
             "## Reference states", "", md_table(list(ref.values()), ["label", "i_ma", "i_std_ma", "p_meter_mw", "state_after"]), ""]
    if ladder:
        lines += ["## Block-by-block ladder (from chip-off)", "", md_table(ladder, ["block", "i_ma", "block_delta_ma"]), "",
                  "The serializer step restarts data flow, so it includes the USB bridge's traffic current.", ""]
    lines += ["## Sweep deltas vs baseline", "", md_table([{**d, "point": f"{d['param']}={d['value']}"} for d in deltas],
              ["point", "delta_ma", "delta_err_ma", "resolved", "chip_p_mw", "chip_p_lo_mw", "chip_p_hi_mw", "rail_basis", "a_drift_ma"]), ""]
    if models:
        lines += ["## Fitted models", "", md_table(models, ["model", "slope", "slope_se", "unit", "r2"]), "",
                  "Both slopes include USB-bridge traffic for the extra data.", ""]
    lines.append("Data: `tables/power_reading/` (every reading), `tables/power_delta/`.")
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
