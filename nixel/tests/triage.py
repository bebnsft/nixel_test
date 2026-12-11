"""Triage — walk the chain chip -> SciFi -> host one link at a time and stop at the first one that breaks.

  1 SciFi reachable          info() answers (run.py records it even when it doesn't)
  2 NYX1 peripheral listed   a broadband peripheral whose name matches synapse.peripheral_name_contains
  3 SciFi self-test          all six firmware tests pass; run before configure on a freshly booted SciFi
                             (refused while recording; after a configure the register-default test fails)
  4 configure                baseline accepted (the device's own error message is kept)
  5 start                    device state is kRunning afterwards
  6 tap listed               a BroadbandFrame tap exists while running
  7 frames arrive            frames within triage.capture_s, with the expected width
  8 data alive               not all-zero / constant / railed; how many channels are live
  9 smallest config          if 7 or 8 failed: 64 channels at the lowest-rate mode — is it load or the chip?
 10 meter                    optional: current now vs the median of earlier good power runs (same labels)
Everything goes to `triage_step`, so a chip's history of triage results can be queried later.
"""
from __future__ import annotations

import json

import numpy as np

from ..report import md_table
from .common import self_test_first, self_test_vs_reference

HINTS = {
    "self-test vs reference": "Self-test numbers far from the known-good run: if the SciFi was not power-cycled since its last "
                              "self-test/configure, power-cycle and rerun; if still off, suspect chip supply/reference or the connection.",
    "SciFi reachable": "Check the SciFi is on, the IP/name in synapse.uri, the network (ping it), and that nothing else holds it.",
    "NYX1 peripheral listed": "The SciFi doesn't see the Nixel: reseat the USB-C between Nixel and SciFi, take the power meter out of "
                              "the path, try another cable. If it still isn't listed, the probe board's bridge or the chip's supply "
                              "is the suspect (compare meter current with history).",
    "SciFi self-test": "A failing self-test points at the SciFi/bridge side; read the test reports in this summary.",
    "configure": "The SciFi refused the configuration: the message above is the firmware's own. Try the smallest config "
                 "(step 9) and check firmware version vs earlier sessions.",
    "start": "Configure worked but it won't run: power-cycle the SciFi with the Nixel attached, then re-run triage.",
    "tap listed": "Running but no broadband tap: firmware/app issue on the SciFi rather than the chip.",
    "frames arrive": "Running but no data: either the chip's serializers aren't producing frames (chip dead or unpowered) or the "
                     "bridge isn't forwarding them. Step 9 and the meter reading separate the two.",
    "data alive": "Frames arrive but the front end is silent or stuck: the digital path works, the analog side (bias, LNAs, ADC "
                  "ramp) doesn't. Run `offsets` for the per-channel picture once frames flow.",
}


def run(ctx):
    tc, rig = ctx.cfg["triage"], ctx.rig
    steps: list[dict] = []

    def step(name, ok, detail="", value=None):
        steps.append({"step": len(steps) + 1, "name": name, "ok": bool(ok), "detail": str(detail)[:500], "value": value,
                      "hint": "" if ok else HINTS.get(name, "")})
        ctx.log(f"  {len(steps):2d} {'PASS' if ok else 'FAIL'}  {name:24s} {detail}")
        return ok

    def finish():
        rig_stop()
        _meter(ctx, step)
        ctx.run.add("triage_step", steps)
        _report(ctx, steps)
        return steps

    def rig_stop():
        try:
            rig.stop()
        except Exception:
            pass

    info = rig.info() or {}
    if not step("SciFi reachable", bool(info), f"{info.get('name')} serial {info.get('serial')} fw {info.get('firmware_version')}"
                if info else f"{ctx.cfg['synapse']['uri']}: {getattr(rig, 'err', 'no response')}"):
        return finish()
    pers = info.get("peripherals") or []
    want = [w.lower() for w in ctx.cfg["synapse"].get("peripheral_name_contains", ["nyx", "nixel"])]
    match = [p for p in pers if any(w in (str(p.get("name", "")) + str(p.get("vendor", ""))).lower() for w in want)]
    if not step("NYX1 peripheral listed", bool(match) or rig.peripheral_id is not None and any(
            p.get("peripheral_id") == rig.peripheral_id for p in pers),
            f"peripherals: {[(p.get('name'), p.get('peripheral_id')) for p in pers] or 'none'}"
            + (f" ({rig.peripheral_error})" if getattr(rig, "peripheral_error", None) else "")):
        return finish()

    def attempt(bb, label):
        if label == "baseline":             # before configure (see common.self_test_first)
            st = self_test_first(ctx)
            bad = [t["name"] for t in st.get("tests", []) if not t.get("passed")]
            step("SciFi self-test", st.get("ok") and not bad, f"failed: {bad}" if bad else (st.get("message") or "all passed"))
            if tc.get("self_test_reference") and st.get("tests"):
                ok_ref, detail, rows = self_test_vs_reference(st, tc["self_test_reference"], tc.get("self_test_max_ratio", 2.0),
                                                              exclude=tc.get("self_test_reference_exclude", []))
                (ctx.out / "self_test_vs_reference.json").write_text(json.dumps(rows, indent=1))
                if ok_ref is None:
                    ctx.log(f"      self-test vs reference skipped: {detail}")
                else:
                    step("self-test vs reference", ok_ref, detail)
        ok, msg, rb = rig.configure(bb)
        if not step("configure", ok, f"{label}: {msg or 'accepted'}; read-back {rb}"):
            return False, None
        ok = rig.start()
        state = rig.state()
        if not step("start", ok and state == "kRunning", f"{label}: start {'ok' if ok else 'failed'}, state {state}"):
            return False, None
        ctx.settle(tc["settle_s"])
        taps = rig.taps()
        bbt = [t for t in taps if "BroadbandFrame" in t.get("message_type", "") or "broadband" in t.get("name", "").lower()]
        if not step("tap listed", bool(bbt), f"{[t.get('name') for t in taps]}"):
            return False, None
        cap = rig.capture(tc["capture_s"])
        n = len(cap.seq)
        exp = bb.sample_rate_hz * (cap.wall_s or tc["capture_s"])
        width_ok = n and int(np.bincount(np.asarray(cap.frame_lengths, int)).argmax()) == bb.n_channels
        if not step("frames arrive", n > 0.5 * exp and width_ok,
                    f"{label}: {n} frames in {cap.wall_s or tc['capture_s']:.1f} s (expected ~{exp:.0f}), "
                    f"width {int(np.bincount(np.asarray(cap.frame_lengths, int)).argmax()) if n else '-'} vs {bb.n_channels}", n):
            return False, cap
        x = cap.data
        bits = rb.get("bit_width") or bb.bit_width
        sd = x.std(0)
        live = int(np.sum(sd > 0))
        from nixel_data.analysis.offsets import clip_stats, code_range   # unsigned codes, span ~clk/fs, not 2^bits
        from .common import code_range_spec
        lo, hi, _ = code_range(x, bits, code_range_spec(ctx, bb.sample_rate_hz))
        rail = int(np.sum(clip_stats(x, lo, hi, ctx.cfg.get("offsets", {}).get("clip_frac", 0.01))))
        allzero = bool(np.all(x == 0))
        detail = (f"{label}: {live}/{x.shape[1]} channels with signal, {rail} clipped at a rail, all-zero={allzero}, "
                  f"median std {np.median(sd):.2f} codes")
        step("data alive", live >= tc["min_live_frac"] * x.shape[1] and not allzero, detail, live)
        return True, cap

    bb = ctx.bb()
    ok, cap = attempt(bb, "baseline")
    if not ok or not steps[-1]["ok"]:
        failed = next(s["name"] for s in steps if not s["ok"])
        if failed in ("frames arrive", "data alive", "start", "configure"):
            small = ctx.bb(sample_rate_hz=tc["small"]["sample_rate_hz"], bit_width=tc["small"]["bit_width"], n_channels=tc["small"]["n_channels"])
            rig_stop()
            n0 = len(steps)
            ok2, _ = attempt(small, "smallest config")
            for s in steps[n0:]:
                s["name"] = f"{s['name']} (smallest)"
            steps.append({"step": len(steps) + 1, "name": "smallest config", "ok": bool(ok2 and steps[-1]["ok"]),
                          "detail": "works at low load -> suspect link bandwidth/bridge, not the chip" if ok2 and steps[-1]["ok"]
                          else "fails at low load too -> chip, its supply or the bridge", "value": None, "hint": ""})
            ctx.log(f"  {len(steps):2d} {'PASS' if steps[-1]['ok'] else 'FAIL'}  smallest config          {steps[-1]['detail']}")
    return finish()


def _meter(ctx, step):
    if ctx.sim or ctx.yes:
        return
    try:
        s = input("\n>>> Optional: meter current now, in mA, with the device configured as above (Enter to skip): ").strip()
    except EOFError:
        return
    if not s:
        return
    try:
        i_now = float(s)
    except ValueError:
        return
    from nixel_data.store import load

    hist = load(ctx.cfg.get("results_root", "results"), "power_reading")
    good = hist[hist["label"].isin(["streaming baseline", "stopped (chip reset defaults)"])] if len(hist) else hist
    if len(good):
        ref = {k: float(v) for k, v in good.groupby("label")["i_ma"].median().items()}
        txt = ", ".join(f"{k}: {v:.1f} mA" for k, v in ref.items())
        step("meter vs history", True, f"now {i_now:.1f} mA; earlier medians: {txt}", i_now)
    else:
        step("meter vs history", True, f"now {i_now:.1f} mA; no earlier power runs in results/ to compare", i_now)


def _report(ctx, steps):
    first = next((s for s in steps if not s["ok"]), None)
    lines = ["# Triage", "", f"Run `{ctx.run.id}`", "",
             f"**Verdict: {'everything up to data works' if not first else 'first failure at step ' + str(first['step']) + ': ' + first['name']}**", ""]
    if first and first["hint"]:
        lines += [first["hint"], ""]
    lines += [md_table(steps, ["step", "name", "ok", "detail"]), "", "Data: `tables/triage_step/`."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
