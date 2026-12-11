"""Helpers shared by the 1.1 tests: quiet inputs, best-available gain, test-DAC square waves."""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import noise as noise_an
from nixel_data.recording import Recording

from .. import nyx1


def self_test_first(ctx) -> dict:
    """Run the SciFi self-test BEFORE any configure in this test, save it as self_test.json and log each test.

    The Nixel512 firmware refuses it while recording, and after a configure its "Register Default Test" fails
    (all six tests pass on a freshly booted SciFi). It walks one nixel at a time: ~6 min on the real chip."""
    import json

    rig = ctx.rig
    st = getattr(rig, "_self_test_result", None)   # one run.py invocation shares the rig: reuse the first result,
    if st is not None:                             # since a re-run after another test's configure fails anyway
        ctx.log("      SciFi self-test: reusing the result from earlier in this run (taken before any configure)")
    else:
        if rig.state() == "kRunning":
            rig.stop()
        ctx.log("      SciFi self-test running (before configure): one nixel at a time, ~6 min on the real chip ...")
        st = rig.self_test()
        rig._self_test_result = st
        try:
            from .. import selftest_report

            tc = ctx.cfg.get("triage", {})
            log, key = selftest_report.write(ctx.out, st, ctx.layout, selftest_report.load_reference(tc.get("self_test_reference")),
                                             z_limit=ctx.cfg["noise"]["outlier_z"], ref_ratio=tc.get("self_test_max_ratio", 2.0))
            st["per_nixel_summary"] = key
            for line in log:
                ctx.log(line)
        except Exception as e:                      # the analysis must never break the bench run
            ctx.log(f"      self-test per-nixel report failed: {e}")
    (ctx.out / "self_test.json").write_text(json.dumps(st, indent=1, default=str))
    for t in st.get("tests", []):
        ctx.log(f"      {'pass' if t.get('passed') else 'FAIL'}  {t.get('name')}: {t.get('report')}"
                + (f"  data[{len(t['data'])}]" if t.get("data") else ""))
    if not st.get("tests"):
        ctx.log(f"      self-test: {st.get('message')}")
    return st


def code_range_spec(ctx, fs_hz: float):
    """What to pass as range_spec for the offsets/triage code range. 'clock' -> [0, clk/fs - 1] (datasheet line time);
    the simulator streams signed codes, so it always gets 'auto'."""
    spec = ctx.cfg["chip"].get("code_range", "auto")
    if ctx.sim or spec != "clock":
        return "auto" if spec == "clock" else spec
    clk = float(ctx.cfg["chip"].get("fpga_clock_hz") or 0)
    return [0, clk / float(fs_hz) - 1] if clk > 0 else "auto"


def check_sweep_applied(ctx, rows, swept: str, req_key: str = "gain_req", applied_key: str = "gain_rb") -> bool:
    """Flag a sweep whose requested values changed but whose applied values didn't (e.g. firmware ignoring gain).
    Returns True if the sweep really varied."""
    rs = [r for r in rows if r.get("swept") in (swept, "baseline")]
    req = {r.get(req_key) for r in rs if r.get(req_key) is not None}
    app = {round(float(r[applied_key]), 3) for r in rs if r.get(applied_key) is not None}
    if len(req) > 1 and len(app) == 1:
        ctx.flag_invalid(f"{swept} sweep: requested {sorted(req)} but the firmware applied {app.pop():g} every time; "
                         f"rows labelled by {swept} are all the same setting")
        return False
    return True


def self_test_vs_reference(st: dict, ref_path, max_ratio: float, exclude=()) -> tuple[bool, str, list]:
    """Compare per-test medians of a self-test with a known-good one. Returns (ok, detail, rows); ok None = nothing to compare."""
    import json
    from pathlib import Path

    p = Path(ref_path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parents[2] / p
    if not p.exists():
        return None, f"reference not found: {ref_path}", []
    ref = {t["name"]: t.get("data") or [] for t in json.load(open(p)).get("tests", [])}
    rows, bad = [], []
    for t in st.get("tests", []):
        if t["name"] in exclude:                   # e.g. floating-input pickup: measures the room, not the chip
            continue
        a, b = ref.get(t["name"]) or [], t.get("data") or []
        if not a or not b:
            continue
        m0, m1 = float(np.median(a)), float(np.median(b))
        r = m1 / m0 if m0 else float("inf")
        off = not (1 / max_ratio <= r <= max_ratio)
        rows.append({"test": t["name"], "reference_median": m0, "median": m1, "ratio": round(r, 2), "off": off})
        if off:
            bad.append(f"{t['name']} x{r:.1f}")
    if not rows:
        return None, "no comparable test data (e.g. simulator)", rows
    return not bad, (f"off by >{max_ratio:g}x: {', '.join(bad)}" if bad else
                     "medians within " + f"{max_ratio:g}x of reference: " + ", ".join(f"x{r['ratio']}" for r in rows)), rows


def input_method(ctx) -> str:
    """Best way to get a quiet input on this firmware (same order as the noise test)."""
    from .noise import pick_method

    return pick_method(ctx)


def start_quiet(ctx, bb, method: str):
    """Configure + start + short the inputs if we can. -> (ok, msg, rb)."""
    if method == "same_electrode":
        bb = type(bb)(bb.gain, bb.sample_rate_hz, bb.bit_width, bb.low_cutoff_hz, bb.high_cutoff_hz,
                      tuple((i, e, e) for i, e, _ in bb.channels))
    ok, msg, rb = ctx.start(bb)
    if ok and method == "internal_short":
        ctx.regs.write_many(nyx1.internal_short_writes("sub"), verify=ctx.regs.can_read)
    return ok, msg, rb, bb


def lsb_for(ctx):
    dev = ctx.rig.device_lsb_uv() if hasattr(ctx.rig, "device_lsb_uv") else None
    if dev:
        return dev, "device"
    if ctx.cfg["noise"].get("lsb_uv"):
        return ctx.cfg["noise"]["lsb_uv"], "lsb_uv (config)"
    return None, "unknown"


def codes_per_v(ctx, rec, rb, bb):
    """(array, source): device lsb > config lsb > nominal from read-back gain."""
    return noise_an.codes_per_v_from(rec, nominal_gain_vv=rb.get("gain") or bb.gain, adc_fs_v=ctx.cfg["chip"]["adc_full_scale_v"],
                                     bits=rb.get("bit_width") or bb.bit_width)


def record(ctx, bb, rb, seconds, meta, hook=None):
    lsb, src = lsb_for(ctx)
    cap = ctx.rig.capture(seconds, hook=hook)
    return Recording.from_capture(cap, bb.channels, lsb_uv=lsb, lsb_source=src,
                                  meta={"config_key": bb.key(), "readback": rb, **meta})


def square_wave(ctx, base: int, step: int, half_period_s: float):
    """Hook for rig.capture: toggles vDAC7 between base and base+step every half period."""
    st = {"k": -1}
    regs = ctx.regs

    def hook(t):
        k = int(t / half_period_s)
        if k != st["k"]:
            st["k"] = k
            regs.write(nyx1.VTEST, base + (step if k % 2 else 0))
            return "vtest hi" if k % 2 else "vtest lo"
    return hook


def route_test_dac(ctx, base: int, lfp: str = "test", spike: str = "test"):
    """Route the test DAC into LFP and/or spike nixels; the other type can be 'short' (substrate) instead."""
    sw_test, sw_short = nyx1.s_sw("elt_glb1", "elt_glb0"), nyx1.s_sw("sub", "sub")
    writes = [(nyx1.VTEST, base), (nyx1.VREF_TEST, base), (nyx1.ELTEST, nyx1.per_panel(nyx1.ELSRC["internal"])),
              (nyx1.S_SW_LFP, sw_test if lfp == "test" else sw_short), (nyx1.S_SW_SPIKE, sw_test if spike == "test" else sw_short)]
    ctx.regs.write_many(writes, verify=ctx.regs.can_read)


def needs_registers(ctx, what: str) -> bool:
    if ctx.regs.can_write:
        return True
    ctx.note(f"{what}: skipped, no register access (the on-chip test DAC can't be driven). Re-run once registers work.")
    return False


def fs_v(ctx):
    return ctx.cfg["chip"]["adc_full_scale_v"]


def median_or_nan(v):
    v = np.asarray([x for x in v if x is not None], float)
    return float(np.nanmedian(v)) if v.size and np.isfinite(v).any() else float("nan")
