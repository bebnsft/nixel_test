"""Step 0 — find out what this SciFi/firmware actually lets us do, and save it as capabilities.json.

Every other test reads that file: which (fs, bits) modes and gains are accepted, how cutoffs snap,
whether same-electrode referencing works, and whether raw register access exists.
"""
from __future__ import annotations

import numpy as np

from .. import nyx1
from ..report import md_table, write_json


def run(ctx):
    rig, c, log = ctx.rig, ctx.cfg["probe"], ctx.log
    caps = {"peripheral_id": rig.peripheral_id, "accepted": {}}
    info = rig.info()
    caps["device"] = {k: info.get(k) for k in ("name", "serial", "firmware_version", "synapse_version")}
    caps["peripherals"] = info.get("peripherals")
    caps["power_status"] = info.get("status", {}).get("power")
    log(f"device {caps['device']}  peripheral {rig.peripheral_id}")

    caps["settings_schema"] = rig.settings_schema()
    caps["self_test"] = rig.self_test()
    caps["registers"] = rig.regs.verify()
    log(f"register access: {caps['registers']}")
    if rig.regs.can_read:
        caps["register_snapshot_default"] = {f"0x{a:02X}": f"0x{v:04X}" for a, v in rig.regs.snapshot().items()}

    rows = []

    def attempt(kind, label, bb):
        ok, msg, rb = rig.configure(bb)
        rows.append({"kind": kind, "requested": label, "accepted": ok, "message": msg, **{f"rb_{k}": v for k, v in rb.items()}})
        return ok, rb

    modes_ok = []
    for fs, bits in c["modes"]:
        ok, _ = attempt("mode", f"{fs}Hz/{bits}b", ctx.bb(sample_rate_hz=fs, bit_width=bits))
        if ok:
            modes_ok.append(f"{fs},{bits}")
    caps["accepted"]["mode"] = modes_ok
    gains = {}
    for g in c["gains"]:
        ok, rb = attempt("gain", g, ctx.bb(gain=g))
        if ok:
            gains[str(g)] = rb.get("gain")
    caps["accepted"]["gain"] = list(gains)
    caps["gain_readback"] = gains
    for lo, hi in c["cutoffs"]:
        attempt("cutoff", f"{lo}-{hi}", ctx.bb(low_cutoff_hz=lo, high_cutoff_hz=hi))
    caps["accepted"]["cutoff"] = [r["requested"] for r in rows if r["kind"] == "cutoff" and r["accepted"]]
    schemes = {}
    for s in ("pairs", "single_ended", "same_electrode"):
        ok, _ = attempt("channel_scheme", s, ctx.bb(channel_scheme=s, n_channels=8))
        schemes[s] = ok
    caps["schemes"] = schemes
    nmax = []
    for n in c["channel_counts"]:
        ok, _ = attempt("n_channels", n, ctx.bb(n_channels=n))
        if ok:
            nmax.append(str(n))
    caps["accepted"]["n_channels"] = nmax

    ok, msg, rb = ctx.start(ctx.bb())
    caps["baseline_start"] = {"ok": ok, "message": msg, "readback": rb}
    if ok:
        if caps["settings_schema"] and "error" in caps["settings_schema"][0]:
            caps["settings_schema"] = rig.settings_schema()          # some firmware only answers while running
        caps["taps"] = rig.taps()
        cap = rig.capture(c["capture_s"])
        d = cap.data.astype(float)
        caps["stream"] = {"frames": len(cap.seq), "frame_width": int(np.median(cap.frame_lengths)) if len(cap.seq) else 0,
                          "fs_reported": cap.fs,
                          "fs_from_timestamps": float((len(cap.ts_ns) - 1) / ((cap.ts_ns[-1] - cap.ts_ns[0]) / 1e9)) if len(cap.ts_ns) > 2 else None,
                          "seq_gaps": int(np.sum(np.diff(cap.seq) != 1)) if len(cap.seq) > 1 else None,
                          "code_min": float(d.min()) if d.size else None, "code_max": float(d.max()) if d.size else None,
                          "channels_flat": int(np.sum(d.std(0) == 0)) if d.size else None}
        log(f"stream: {caps['stream']}")
        if rig.regs.can_read:
            caps["register_snapshot_running"] = {f"0x{a:02X}": f"0x{v:04X}" for a, v in rig.regs.snapshot().items()}
            lna = nyx1.decode_s_lna(rig.regs.read(nyx1.S_LNA_SPIKE))
            caps["running_lna"] = lna
    rig.stop()

    write_json(caps, ctx.out / "capabilities.json")
    from ..report import write_csv

    write_csv(rows, ctx.out / "acceptance.csv")
    lines = ["# Probe report", "",
             f"Device: {caps['device']} · NYX1 peripheral id **{rig.peripheral_id}**", "",
             "## What the suite can do on this rig", "",
             md_table(capability_rows(caps), ["capability", "available", "unlocks"]), "",
             "## Acceptance of Synapse settings", "",
             md_table(rows, ["kind", "requested", "accepted", "message"] + [k for k in rows[0] if k.startswith("rb_")] if rows else []),
             "", "## Settings schema (look here for register / clock / test-mode keys)", "",
             md_table(caps["settings_schema"], ["name", "kind", "description", "value"]) if caps["settings_schema"] and "name" in caps["settings_schema"][0] else str(caps["settings_schema"]),
             "", "## Self-test", "", md_table(caps["self_test"].get("tests", []), ["name", "passed", "report"])]
    if "stream" in caps:
        lines += ["", "## Baseline stream", "", "```", str(caps["stream"]), "```"]
    (ctx.out / "summary.md").write_text("\n".join(lines) + "\n")
    return caps


def capability_rows(caps):
    r = caps.get("registers", {})
    return [
        {"capability": "raw register write", "available": r.get("write"), "unlocks": "chip-off power baseline, internal input short, internal test signal"},
        {"capability": "raw register read", "available": r.get("read"), "unlocks": "verified writes, block-by-block power ladder"},
        {"capability": "raw SPI words (soft cmd)", "available": r.get("send_words"), "unlocks": "fixed/incrementing test patterns for throughput"},
        {"capability": "scratch register round-trip", "available": r.get("scratch_roundtrip"), "unlocks": "proves the register path is the real chip"},
        {"capability": "same-electrode reference", "available": caps.get("schemes", {}).get("same_electrode"),
         "unlocks": "amplifier-only noise without register access"},
        {"capability": "streaming tap", "available": bool(caps.get("stream", {}).get("frames")), "unlocks": "noise, throughput"},
    ]
