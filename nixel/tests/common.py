"""Helpers shared by the 1.1 tests: quiet inputs, best-available gain, test-DAC square waves."""
from __future__ import annotations

import numpy as np

from nixel_data.analysis import noise as noise_an
from nixel_data.recording import Recording

from .. import nyx1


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
