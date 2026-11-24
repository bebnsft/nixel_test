"""Throughput — end-to-end data integrity from the NYX1 through the SciFi 2 to this laptop.

Always available (Synapse only):
  * frame sequence continuity (gaps, duplicates, reordering) per (mode, channel count)
  * delivered sample rate from device timestamps vs configured fs (ppm), timestamp jitter, max stall
  * frame width == configured channel count
  * SciFi self-test results
With raw SPI words (register access):
  * known-data tests: fixed pattern (0x2301) and incrementing counter from the chip's own serializers,
    every received sample checked -> sample error rate, independent of what the analog side does.
Losses here are END-TO-END (chip -> FPGA/bridge -> SciFi -> WiFi/USB -> host ZMQ). Repeat a lossy point over
the wired USB link (SciFi port 3) to tell radio/host losses from on-device ones.
"""
from __future__ import annotations

import numpy as np

from .. import nyx1
from ..report import md_table, write_csv


def seq_stats(cap, bb):
    s = cap.seq.astype(np.int64)
    n = len(s)
    out = {"frames": n}
    if n < 2:
        return {**out, "loss_frac": 1.0}
    d = np.diff(s)
    expected = int(s[-1] - s[0] + 1)
    ts = cap.ts_ns.astype(np.int64)
    dt = np.diff(ts) / 1e6
    good = d == 1
    span = (ts[-1] - ts[0]) / 1e9
    fs_meas = (s[-1] - s[0]) / span if span > 0 else np.nan
    out.update(expected=expected, missing=int(expected - n), gap_events=int(np.sum(d > 1)), dup_or_reorder=int(np.sum(d <= 0)),
               loss_frac=(expected - n) / expected if expected else np.nan,
               width_mismatch=int(np.sum(cap.frame_lengths != bb.n_channels)),
               fs_from_ts=fs_meas, fs_error_ppm=(fs_meas / bb.sample_rate_hz - 1) * 1e6 if bb.sample_rate_hz else np.nan,
               dt_median_ms=float(np.median(dt[good])) if good.any() else np.nan,
               dt_jitter_us=float(np.std(dt[good]) * 1e3) if good.any() else np.nan,
               max_stall_ms=float(dt.max()) if len(dt) else np.nan,
               host_frames_per_s=n / cap.wall_s if cap.wall_s else np.nan)
    return out


def pattern_check(cap, kind, bits):
    x = cap.data.astype(np.int64)
    if x.size == 0:
        return {"pattern_samples": 0}
    if kind == "fixed":
        vals, counts = np.unique(x, return_counts=True)
        mode = int(vals[counts.argmax()])
        bad = int(np.sum(x != mode))
        return {"pattern_samples": int(x.size), "pattern_value": mode, "pattern_value_hex": hex(mode & 0xFFFF),
                "matches_0x2301": (mode & 0xFFFF) == nyx1.FIXED_PATTERN_VALUE or mode == nyx1.FIXED_PATTERN_VALUE - 2 ** 15,
                "sample_errors": bad, "sample_error_rate": bad / x.size}
    seqd = np.diff(cap.seq.astype(np.int64))[:, None]
    mod = 1 << max(bits, 16)
    dv = np.diff(x, axis=0) % mod
    step_vals, counts = np.unique(dv[(seqd == 1).ravel()], return_counts=True)
    step = int(step_vals[counts.argmax()]) if step_vals.size else 1
    bad = int(np.sum(dv != (step * seqd) % mod))
    return {"pattern_samples": int(x.size), "pattern_step": step, "sample_errors": bad, "sample_error_rate": bad / x.size}


def run(ctx):
    tc, rig, regs = ctx.cfg["throughput"], ctx.rig, ctx.regs
    rows = []
    st = rig.self_test()
    points = []
    for fs, bits in tc["modes"]:
        if not ctx.accepted("mode", f"{fs},{bits}"):
            ctx.notes.append(f"throughput: mode {fs}/{bits} skipped (rejected in probe)")
            continue
        for n in tc["channel_counts"]:
            if ctx.accepted("n_channels", n):
                points.append(ctx.bb(sample_rate_hz=fs, bit_width=bits, n_channels=n))
    for bb in points:
        ok, msg, rb = ctx.start(bb)
        payload = bb.n_channels * bb.bit_width * bb.sample_rate_hz / 1e6
        if not ok:
            rows.append({"config": bb.key(), "test": "stream", "ok": False, "message": msg, "payload_mbps": payload})
            continue
        cap = rig.capture(tc["capture_s"], keep_data=False)
        s = seq_stats(cap, bb)
        rows.append({"config": bb.key(), "test": "stream", "ok": True, "fs": bb.sample_rate_hz, "bits": bb.bit_width,
                     "n_channels": bb.n_channels, "payload_mbps": payload, **s})
        ctx.log(f"  {bb.key()}: {payload:6.1f} Mbps payload, loss {s['loss_frac']:.2e}, gaps {s.get('gap_events')}, "
                f"fs err {s.get('fs_error_ppm', np.nan):.0f} ppm, max stall {s.get('max_stall_ms', np.nan):.1f} ms")

    pattern_rows = []
    if regs.can_write and tc.get("pattern_tests", True):
        for kind, words in (("fixed", nyx1.START_FIXED_PATTERN), ("incrementing", nyx1.START_INCREMENTING)):
            bb = ctx.bb(**tc["pattern_config"])
            ok, msg, rb = ctx.start(bb)
            if not ok:
                ctx.notes.append(f"pattern {kind}: config rejected: {msg}")
                continue
            try:
                regs.send_words(words)
            except NotImplementedError as e:
                ctx.notes.append(f"pattern tests need raw SPI words (soft command): {e}")
                break
            ctx.settle()
            cap = rig.capture(tc["pattern_capture_s"], keep_data=True)
            r = {"config": bb.key(), "test": f"pattern_{kind}", "payload_mbps": bb.n_channels * bb.bit_width * bb.sample_rate_hz / 1e6,
                 **seq_stats(cap, bb), **pattern_check(cap, kind, rb.get("bit_width") or bb.bit_width)}
            pattern_rows.append(r)
            ctx.log(f"  pattern {kind}: {r.get('sample_errors')} bad samples / {r.get('pattern_samples')}"
                    + (f", value {r.get('pattern_value_hex')}" if kind == "fixed" else f", step {r.get('pattern_step')}"))
        ctx.start(ctx.bb())          # back to normal acquisition
    elif not regs.can_write:
        ctx.notes.append("No register access: known-pattern tests skipped; integrity is judged from sequence numbers only.")
    rig.stop()

    write_csv(rows + pattern_rows, ctx.out / "throughput.csv")
    import matplotlib.pyplot as plt

    ok_rows = [r for r in rows if r.get("ok")]
    if ok_rows:
        fig, ax = plt.subplots(figsize=(5.8, 3.6))
        for n in sorted({r["n_channels"] for r in ok_rows}):
            sub = sorted([r for r in ok_rows if r["n_channels"] == n], key=lambda r: r["payload_mbps"])
            ax.plot([r["payload_mbps"] for r in sub], [max(r["loss_frac"], 1e-7) for r in sub], "o-", label=f"{n} ch")
        ax.axhline(tc["loss_limit"], color="#c0392b", ls="--", lw=1, label=f"limit {tc['loss_limit']:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("payload (Mbps) = channels × bits × fs")
        ax.set_ylabel("frame loss fraction (floor 1e-7 = none)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        ax.set_title("End-to-end frame loss vs payload", fontsize=10)
        fig.tight_layout()
        fig.savefig(ctx.out / "throughput_loss.png", dpi=140)
        plt.close(fig)
    lim = tc["loss_limit"]
    for r in ok_rows:
        r["pass"] = r["loss_frac"] <= lim and r["width_mismatch"] == 0 and r["dup_or_reorder"] == 0
    best = max([r for r in ok_rows if r["pass"]], key=lambda r: r["payload_mbps"], default=None)
    lines = ["# Throughput", "", f"End-to-end (chip → SciFi 2 → host). Loss limit {lim:g}. "
             f"Highest clean payload: **{best['payload_mbps']:.1f} Mbps** ({best['config']})" if best else "No clean configuration.", "",
             md_table(ok_rows, ["config", "payload_mbps", "frames", "missing", "gap_events", "loss_frac", "fs_error_ppm",
                                "dt_jitter_us", "max_stall_ms", "width_mismatch", "pass"]), ""]
    bad = [r for r in rows if not r.get("ok")]
    if bad:
        lines += ["Rejected configurations:", "", md_table(bad, ["config", "payload_mbps", "message"]), ""]
    if pattern_rows:
        lines += ["## Known-pattern tests (chip serializers → host)", "",
                  md_table(pattern_rows, ["test", "config", "pattern_samples", "sample_errors", "sample_error_rate", "pattern_value_hex",
                                          "matches_0x2301", "pattern_step", "loss_frac"]), ""]
    lines += ["## SciFi self-test", "", f"all passed: {st.get('ok')}", "", md_table(st.get("tests", []), ["name", "passed", "report"])]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
    return rows
