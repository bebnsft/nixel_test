"""Throughput — end-to-end integrity, chip -> SciFi 2 -> host (analysis in nixel_data.analysis.throughput).

Always: sequence gaps/duplicates, timestamp rate and jitter, stalls, frame width vs payload Mbps; SciFi self-test.
With raw SPI words: fixed 0x2301 / incrementing patterns from the chip's serializers, every sample checked.
Tag the link (`throughput.link: wifi | usb`) — losses are end-to-end, so compare the two to localize them.
"""
from __future__ import annotations

import numpy as np

from nixel_data.analysis.throughput import FIXED_PATTERN_VALUE, pattern_check, seq_stats
from nixel_data.recording import Recording

from .. import nyx1
from ..report import md_table
from .common import self_test_first


def _payload(bb):
    return bb.n_channels * bb.bit_width * bb.sample_rate_hz / 1e6


def run(ctx):
    tc, rig, regs = ctx.cfg["throughput"], ctx.rig, ctx.regs
    link, lim = tc.get("link", "unknown"), tc["loss_limit"]
    rows, st = [], self_test_first(ctx)                        # before any configure below
    points = []
    for fs, bits in tc["modes"]:
        if not ctx.accepted("mode", f"{fs},{bits}"):
            ctx.note(f"throughput: mode {fs}/{bits} skipped (rejected in probe)")
            continue
        points += [ctx.bb(sample_rate_hz=fs, bit_width=bits, n_channels=n) for n in tc["channel_counts"] if ctx.accepted("n_channels", n)]

    for bb in points:
        ok, msg, rb = ctx.start(bb)
        base = {**ctx.config_cols(bb, rb, "mode/channels"), "kind": "stream", "link": link, "payload_mbps": _payload(bb)}
        if not ok:
            rows.append({**base, "passed": False, "message": msg})
            continue
        cap = rig.capture(tc["capture_s"], keep_data=False)
        s = seq_stats(cap.seq, cap.ts_ns, cap.frame_lengths, bb.n_channels, bb.sample_rate_hz, cap.wall_s)
        passed = s["loss_frac"] <= lim and s.get("width_mismatch", 1) == 0 and s.get("dup_or_reorder", 1) == 0
        rid = None
        if tc.get("save_raw", True):                      # sequence numbers + timestamps only (no samples)
            rec = Recording.from_capture(cap, bb.channels, meta={"test": "throughput", "config_key": bb.key(), "readback": rb,
                                                                 "link": link, "samples_saved": False})
            rid = ctx.run.save_recording(rec, "seq", extra=ctx.config_cols(bb, rb, "mode/channels"))
        rows.append({**base, "recording_id": rid, **s, "passed": bool(passed), "message": ""})
        ctx.log(f"  {bb.key()}: {_payload(bb):6.1f} Mbps, loss {s['loss_frac']:.2e}, gaps {s.get('gap_events')}, "
                f"fs err {s.get('fs_error_ppm', np.nan):.0f} ppm, max stall {s.get('max_stall_ms', np.nan):.1f} ms")

    if regs.can_write and tc.get("pattern_tests", True):
        for kind, words in (("fixed", nyx1.START_FIXED_PATTERN), ("incrementing", nyx1.START_INCREMENTING)):
            bb = ctx.bb(**tc["pattern_config"])
            ok, msg, rb = ctx.start(bb)
            if not ok:
                ctx.note(f"pattern {kind}: config rejected: {msg}")
                continue
            try:
                regs.send_words(words)
            except NotImplementedError as e:
                ctx.note(f"pattern tests need raw SPI words (soft command): {e}")
                break
            ctx.settle()
            cap = rig.capture(tc["pattern_capture_s"], keep_data=True)
            s = seq_stats(cap.seq, cap.ts_ns, cap.frame_lengths, bb.n_channels, bb.sample_rate_hz, cap.wall_s)
            p = pattern_check(cap.data, cap.seq, kind, rb.get("bit_width") or bb.bit_width)
            passed = p.get("sample_errors", 1) == 0 and (kind != "fixed" or (p.get("pattern_value", 0) & 0xFFFF) == FIXED_PATTERN_VALUE)
            rows.append({**ctx.config_cols(bb, rb, "pattern"), "kind": f"pattern_{kind}", "link": link, "payload_mbps": _payload(bb),
                         **s, **p, "passed": bool(passed), "message": ""})
            ctx.log(f"  pattern {kind}: {p.get('sample_errors')} bad samples / {p.get('pattern_samples')}"
                    + (f", value 0x{p.get('pattern_value', 0) & 0xFFFF:04X}" if kind == "fixed" else f", step {p.get('pattern_step')}"))
        ctx.start(ctx.bb())
    elif not regs.can_write:
        ctx.note("No register access: known-pattern tests skipped; integrity judged from sequence numbers only.")
    rig.stop()
    ctx.run.add("throughput_run", rows)
    _report(ctx, rows, st, lim, link)
    return rows


def _report(ctx, rows, st, lim, link):
    import matplotlib.pyplot as plt

    streams = [r for r in rows if r["kind"] == "stream" and r.get("frames")]
    if streams:
        fig, ax = plt.subplots(figsize=(5.8, 3.6))
        for n in sorted({r["n_channels"] for r in streams}):
            sub = sorted([r for r in streams if r["n_channels"] == n], key=lambda r: r["payload_mbps"])
            ax.plot([r["payload_mbps"] for r in sub], [max(r["loss_frac"], 1e-7) for r in sub], "o-", label=f"{n} ch")
        ax.axhline(lim, color="#c0392b", ls="--", lw=1, label=f"limit {lim:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("payload (Mbps) = channels × bits × fs")
        ax.set_ylabel("frame loss fraction (1e-7 = none)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        ax.set_title(f"End-to-end frame loss vs payload ({link})", fontsize=10)
        fig.tight_layout()
        fig.savefig(ctx.out / "throughput_loss.png", dpi=140)
        plt.close(fig)
    best = max([r for r in streams if r["passed"]], key=lambda r: r["payload_mbps"], default=None)
    lines = ["# Throughput", "", f"Run `{ctx.run.id}` · link **{link}** · loss limit {lim:g}. "
             + (f"Highest clean payload: **{best['payload_mbps']:.1f} Mbps** ({best['config_key']})" if best else "No clean configuration."), "",
             md_table(streams, ["config_key", "payload_mbps", "frames", "missing", "gap_events", "loss_frac", "fs_error_ppm",
                                "dt_jitter_us", "max_stall_ms", "width_mismatch", "passed"]), ""]
    bad = [r for r in rows if r["kind"] == "stream" and not r.get("frames")]
    if bad:
        lines += ["Rejected configurations:", "", md_table(bad, ["config_key", "payload_mbps", "message"]), ""]
    pats = [r for r in rows if r["kind"].startswith("pattern")]
    if pats:
        lines += ["## Known-pattern tests (chip serializers → host)", "",
                  md_table(pats, ["kind", "config_key", "pattern_samples", "sample_errors", "sample_error_rate", "pattern_value",
                                  "pattern_step", "loss_frac", "passed"]), ""]
    lines += ["## SciFi self-test", "", f"all passed: {st.get('ok')}", "", md_table(st.get("tests", []), ["name", "passed", "report"]),
              "", "Data: `tables/throughput_run/`; sequence/timestamp recordings in `raw/`."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
