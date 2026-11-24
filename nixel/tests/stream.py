"""Stream — SciFi -> host -> chunked objects -> (emulated) uplink -> dummy cloud, while watching capture integrity.

  1. control: a plain capture with nothing else running -> baseline frame loss
  2. each scenario in stream.scenarios: stream for duration_s through nixel_data.stream.Streamer, with the uplink
     emulated in-process (bandwidth, latency, random request failures, an outage window), then drain, seal, read back
  Per scenario: frames lost *while uploading* (vs control), payload vs written vs uploaded Mbps, chunk lag
  (last frame -> object acknowledged), spool growth, drain time after capture stops, encode CPU share, checksums.

Sinks: file:// (default: a folder acting as the cloud), s3://bucket/prefix (AWS, or SeaweedFS etc. via
stream.s3.endpoint_url), null:// (measure the host side only).
No chip needed: `python run.py stream --source synthetic` streams generated frames at the configured rate, so the
upload path can be tested while the Nixel is out of action. Use a real sink to exercise the real network too.
"""
from __future__ import annotations

import datetime as dt
import platform
import shutil

from nixel_data.analysis.throughput import seq_stats
from nixel_data.stream import Link, Streamer, make_sink

from ..report import md_table


def _payload(bb, bits):
    return bb.n_channels * bits * bb.sample_rate_hz / 1e6


def run(ctx):
    sc, rig = ctx.cfg["stream"], ctx.rig
    bb = ctx.bb(**(sc.get("config") or {}))
    ok, msg, rb = ctx.start(bb)
    if not ok:
        ctx.note(f"stream: config rejected: {msg}")
        _report(ctx, [], {}, None)
        return []
    bits = rb.get("bit_width") or bb.bit_width
    fs = rb.get("sample_rate_hz") or bb.sample_rate_hz
    payload = _payload(bb, bits)
    dur, chunk_s = sc["duration_s"], sc["chunk_s"]
    scale = 1.0
    if ctx.source == "sim":                                # dry runs: same shape, compressed in time (synthetic runs real time)
        scale = min(1.0, sc.get("sim_duration_s", 12) / dur)
        dur, chunk_s = dur * scale, max(0.5, chunk_s * scale)
    ctl = None
    if sc.get("control_capture_s"):
        cap = rig.capture(sc["control_capture_s"] * scale, keep_data=False)
        ctl = seq_stats(cap.seq, cap.ts_ns, cap.frame_lengths, bb.n_channels, fs, cap.wall_s)
        ctx.log(f"  control capture (no upload): loss {ctl['loss_frac']:.2e}, gaps {ctl.get('gap_events')}")
    cc = ctx.config_cols(bb, rb, "scenario")
    run_rows, chunk_rows, timelines = [], [], {}
    bench = sc.get("bench_id") or platform.node().split(".")[0] or "bench"
    date = dt.date.today().isoformat()
    for scn in sc["scenarios"]:
        name = scn["name"]
        outage = scn.get("outage")
        if outage and scale < 1:
            outage = [outage[0] * scale, outage[1] * scale]
        sink = make_sink(scn.get("sink") or sc["sink"], **(sc.get("s3") or {}))
        link = Link(scn.get("mbps"), scn.get("latency_ms", 0), scn.get("fail_prob", 0), outage, seed=len(run_rows))
        prefix = f"raw/bench={bench}/date={date}/{ctx.run.session.id}/stream/{name}"
        spool = ctx.out / "spool" / name
        st = Streamer(sink, prefix, chunk_s, bb.channels, fs, spool, link=link, workers=sc["workers"],
                      lsb_uv=None, meta={"session_id": ctx.run.session.id, "scenario": name, "config_key": bb.key()},
                      compression=sc.get("compression", "gzip"), bits=bits)
        ctx.log(f"  [{name}] {payload:.1f} Mbps payload -> {sink.url} | link {scn.get('mbps') or '∞'} Mbps, "
                f"{scn.get('latency_ms', 0)} ms, fail {scn.get('fail_prob', 0)}, outage {outage}")
        st.start()
        rig.stream(dur, st.add, block_s=sc.get("block_s", 0.25))
        st.stop_capture()
        drained = st.drain(sc["drain_timeout_s"])
        sealed = st.seal() if drained else False
        n_ver = st.verify() if sc.get("verify", True) and sealed else 0
        s = st.summary(payload, dur)
        lim = max(sc["loss_limit"], 3 * (ctl or {}).get("loss_frac", 0.0))     # never stricter than what capture alone achieves
        keeps_up = bool(s["lag_p95_s"] <= 2 * chunk_s + (scn.get("latency_ms", 0) / 1e3) + 1.0)
        passed = bool(s["loss_frac"] <= lim and s["chunks_failed"] == 0 and sealed and
                      (n_ver == s["chunks"] or not sink.can_read() or not sc.get("verify", True)))
        msg = "" if drained else f"spool not drained within {sc['drain_timeout_s']} s"
        run_rows.append({**cc, "scenario": name, "sink": sink.url, "link_mbps": scn.get("mbps"), "link_latency_ms": scn.get("latency_ms", 0),
                         "fail_prob": scn.get("fail_prob", 0), "outage_s": outage[1] if outage else 0.0, "duration_s": dur,
                         "chunk_s": chunk_s, "workers": sc["workers"], **s, "keeps_up": keeps_up, "passed": passed, "message": msg})
        chunk_rows += [{**cc, "scenario": name, "sink": sink.url, **r} for r in st.chunk_rows()]
        timelines[name] = (st.timeline, [(c["t_acked_s"], c["lag_s"]) for c in st.chunk_rows() if c["t_acked_s"] is not None], outage)
        ctx.log(f"  [{name}] loss {s['loss_frac']:.1e} | written {s['written_mbps']:.1f} Mbps (×{s['compression_ratio']:.2f} vs payload) | "
                f"upload {s['upload_mbps']:.1f} Mbps | lag p95 {s['lag_p95_s']:.1f} s | spool max {s['spool_max_mb']:.0f} MB | "
                f"drain {s['drain_s']:.1f} s | {s['chunks_verified']}/{s['chunks']} verified | {'PASS' if passed else 'FAIL'}")
        shutil.rmtree(spool, ignore_errors=True)
    rig.stop()
    ctx.run.add("stream_run", run_rows)
    ctx.run.add("stream_chunk", chunk_rows)
    _report(ctx, run_rows, timelines, ctl)
    return run_rows


def _report(ctx, rows, timelines, ctl):
    import matplotlib.pyplot as plt

    out = ctx.out
    if timelines:
        fig, axs = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True)
        for name, (tl, lags, outage) in timelines.items():
            if tl:
                t, mb, _ = zip(*tl)
                l, = axs[0].plot(t, mb, lw=1, label=name)
                c = l.get_color()
            else:
                c = None
            if lags:
                axs[1].plot(*zip(*lags), "o-", ms=3, lw=0.8, color=c, label=name)
            if outage:
                for a in axs:
                    a.axvspan(outage[0], outage[0] + outage[1], color=c, alpha=0.08)
        axs[0].set_ylabel("spool on disk (MB)")
        axs[1].set_ylabel("chunk lag (s)\nlast frame → acknowledged")
        axs[1].set_xlabel("time since start (s)  (shaded = emulated outage)")
        for a in axs:
            a.grid(alpha=0.3)
            a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "stream_timeline.png", dpi=140)
        plt.close(fig)
    lines = ["# Streaming backend", "", f"Run `{ctx.run.id}`" + (f" · source: {ctx.source} (generated frames, no chip)" if ctx.sim else ""), ""]
    if ctl:
        lines += [f"Control capture with nothing uploading: loss {ctl['loss_frac']:.2e}, gap events {ctl.get('gap_events')}.", ""]
    if rows:
        lines += [md_table(rows, ["scenario", "link_mbps", "link_latency_ms", "fail_prob", "outage_s", "payload_mbps", "written_mbps",
                                  "compression_ratio", "upload_mbps", "loss_frac", "lag_p50_s", "lag_p95_s", "spool_max_mb",
                                  "drain_s", "encode_cpu_frac", "chunks", "chunks_verified", "keeps_up", "passed"]), "",
                  f"Sink: `{rows[0]['sink']}`. Objects land under `raw/bench=…/date=…/<session>/stream/<scenario>/`, "
                  "with `_SEALED` (sha256 of every chunk) written last.", "",
                  "How to read it: **loss_frac** above the control means uploading hurt capture (CPU, disk or NIC contention). "
                  "**written_mbps** is what the uplink must sustain long-term (after compression). **keeps_up** = chunk lag stays "
                  "within ~2 chunks; otherwise the spool grows and the bench needs local disk headroom for the backlog. "
                  "**drain_s** is how long after recording stops until everything is safely in the store."]
    else:
        lines += ["No scenarios ran."]
    lines += ["", "Data: `tables/stream_run/`, `tables/stream_chunk/`."]
    if ctx.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in ctx.notes]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
