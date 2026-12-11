#!/usr/bin/env python3
"""Nixel (NYX1-512) test suite — SciFi 2 + Synapse, no external connections except the inline power meter.

  python run.py probe                      # step 0: what this firmware allows -> capabilities.json
  python run.py power                      # KWS-2303C readings, A-B-A sweeps, chip-off calibration if registers
  python run.py noise                      # shorted-input noise (on-chip short / same-electrode / as-is)
  python run.py throughput                 # sequence integrity, timing, known patterns if registers
  python run.py impedance --medium PBS     # all 512 electrodes, repeats, QC map
  python run.py offsets spurs crosstalk    # offset map (+ dead-chip triage), tones + PSD, correlation (+ DAC crosstalk)
  python run.py freqresp linearity         # band edges (noise shape; + test-DAC steps), transfer curve (registers)
  python run.py stream                     # SciFi -> chunks -> emulated uplink -> dummy cloud
  python run.py stream --source synthetic  # same, with generated frames: no chip (or no SciFi) needed
  python run.py all
Dry run: add --sim  (and --sim-no-regs to see what happens without register access)
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import yaml

from nixel.context import Ctx
from nixel.layout import Layout
from nixel.meter import make_meter
from nixel_data.store import Session, _cap_summary as store_caps

TESTS = ["triage", "probe", "power", "noise", "throughput", "impedance", "offsets", "spurs", "crosstalk", "freqresp", "linearity", "stream"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="+", choices=TESTS + ["all"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--uri")
    ap.add_argument("--sim", action="store_true", help="simulated SciFi + NYX1")
    ap.add_argument("--source", choices=["device", "sim", "synthetic"], default="device",
                    help="synthetic = simulated device used only as a frame source (for `stream` without a chip)")
    ap.add_argument("--sim-no-regs", action="store_true", help="simulate firmware without register access")
    ap.add_argument("--sim-no-same-electrode", action="store_true")
    ap.add_argument("--sim-gain-ignored", action="store_true", help="simulate firmware that ignores the gain field and sets gain from the corner pair")
    ap.add_argument("--sim-fault", choices=["no_frames", "flat", "no_peripheral"], help="rehearse triage on a broken sim chip")
    ap.add_argument("--medium", help="impedance/noise medium label (dry, PBS, ...)")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--quick", action="store_true", help="short captures and fewer sweep points")
    ap.add_argument("--yes", action="store_true", help="don't pause for setup prompts")
    ap.add_argument("--notes", help="free-text note stored in the session manifest")
    ap.add_argument("--skip-preflight", action="store_true", help="run even if the pre-run checks fail (recorded)")
    a = ap.parse_args()

    if a.source in ("sim", "synthetic"):
        a.sim = True
    cfg = yaml.safe_load(open(a.config))
    if a.uri:
        cfg["synapse"]["uri"] = a.uri
    if a.medium:
        cfg["impedance"]["medium"] = cfg["noise"]["medium"] = a.medium
    if a.repeats:
        cfg["impedance"]["repeats"] = a.repeats
    if a.quick:
        quicken(cfg)
    # run in the order typed (so e.g. impedance can go last); "all" uses the built-in order
    tests = TESTS if "all" in a.tests else list(dict.fromkeys(a.tests))

    layout = Layout(cfg["layout"])
    if a.sim:
        from nixel.sim import SimRig

        rig = SimRig(cfg, layout, regs_available=not a.sim_no_regs, same_electrode_ok=not a.sim_no_same_electrode,
                     medium={"dry": "dry"}.get(cfg["impedance"]["medium"].lower(), "pbs"), fault=a.sim_fault)
        rig.gain_ignored = a.sim_gain_ignored
    else:
        from nixel.rig import SynapseRig

        try:
            rig = SynapseRig(cfg["synapse"]["uri"], cfg["synapse"], cfg["registers"])
        except Exception as e:                       # unreachable, or no NYX1 peripheral: triage still reports it
            if "triage" not in tests:
                raise
            from nixel.rig import UnreachableRig

            rig = UnreachableRig(cfg["synapse"]["uri"], e)
        if getattr(rig, "peripheral_error", None) and "triage" not in tests:
            print(f"SciFi reachable but no NYX1 peripheral: {rig.peripheral_error}\nRun `python run.py triage` to record it.")
            sys.exit(2)

    root = Path(cfg.get("results_root", "results"))
    root.mkdir(exist_ok=True)
    caps_file = root / ("capabilities_latest_sim.json" if a.sim else "capabilities_latest.json")
    caps = json.loads(caps_file.read_text()) if caps_file.exists() else {}
    info = rig.info()
    device = {k: info.get(k) for k in ("name", "serial", "firmware_version", "synapse_version")}
    device["peripheral_id"] = rig.peripheral_id
    cd = caps.get("device") or {}
    stale = [k for k in ("serial", "firmware_version", "synapse_version") if cd and cd.get(k) != device.get(k)]
    if stale and "probe" not in tests:
        print(f"WARNING: capabilities file is from a different {', '.join(stale)} "
              f"({ {k: cd.get(k) for k in stale} } vs now { {k: device.get(k) for k in stale} }); "
              "tests may pick settings this device rejects. Run `probe` first.")
    tag = ("synthetic" if a.source == "synthetic" else "sim" + ("-noregs" if a.sim_no_regs else "")) if a.sim else ""
    from nixel import preflight

    pf = None
    if not a.sim:
        pf = preflight.run(rig, cfg, tests)
        print("pre-run checks:")
        for c in pf["checks"]:
            print(f"  {c['level'].upper():4s}  {c['check']:17s} {c['detail']}")
        if not pf["ok"] and not a.skip_preflight:
            print("Stopped before touching the device: fix the FAIL items above, or rerun with --skip-preflight.")
            try:
                rig.close()
            except Exception:
                pass
            return 2
    session = Session.create(root, device, caps, cfg, notes=a.notes or "", tag=tag)
    session.manifest["code"] = preflight.code_version(Path(__file__).resolve().parent)
    session.manifest["preflight"] = {**pf, "skipped_failures": bool(pf and not pf["ok"])} if pf else {"ran": False, "why": "sim"}
    session.save()
    if session.manifest["code"].get("dirty"):
        print(f"note: code has uncommitted changes ({len(session.manifest['code']['changed_files'])} files); recorded in the manifest")
    print(f"session {session.id} -> {session.path}")
    status = {}
    try:
        for t in tests:
            if t != "probe" and not caps:
                print(f"[{t}] no capabilities file yet; run `probe` first for best results. Continuing with config values.")
            run = session.new_run(t, **({"medium": cfg["impedance"]["medium"]} if t == "impedance" else {}))
            out = run.report_dir
            logf = open(out / "log.txt", "w")

            def log(msg, _f=logf):
                print(msg)
                _f.write(msg + "\n")
                _f.flush()

            ctx = Ctx(cfg=cfg, rig=rig, layout=layout, out=out, sim=a.sim, log=log, caps=caps, yes=a.yes, run=run,
                      source=a.source if a.source != "device" or not a.sim else "sim")
            ctx.meter = make_meter(cfg["meter"], rig, a.sim) if t == "power" else None
            log(f"===== {t} ({run.id}) -> {out}")
            mod = __import__(f"nixel.tests.{t}", fromlist=["run"])
            st = "error"
            try:
                mod.run(ctx)
                st = "ok"
                if ctx.skipped:
                    st = f"skipped: {ctx.skipped}"
                elif not any(run._buf.values()) and not [f for f in out.iterdir() if f.name not in ("log.txt", "summary.md")]:
                    st = "empty: the test produced no results"
                    log(f"  {t}: no rows were produced; marked empty")
                if t == "probe":
                    caps = json.loads((out / "capabilities.json").read_text())
                    caps["session_id"] = session.id
                    caps_file.write_text(json.dumps(caps, indent=1))
                    session.manifest["capabilities"] = store_caps(caps)
            except KeyboardInterrupt:
                st = "interrupted"
                raise
            except Exception as e:
                st = f"error: {e}"
                log(traceback.format_exc())
            finally:
                regs = rig.regs
                if getattr(regs, "log", None):
                    (out / "register_writes.csv").write_text(
                        "t,op,addr,value\n" + "\n".join(f"{x[0]:.3f},{x[1]},0x{x[2]:02X},0x{x[3]:04X}" for x in regs.log))
                    regs.log.clear()
                try:
                    run.finish("ok" if st == "ok" else st)
                except Exception as e:               # schema violation etc.: keep the run, mark it
                    log(traceback.format_exc())
                    session._entry(run.id).update(status=f"table error: {e}")
                    session.save()
                if ctx.invalid:
                    session._entry(run.id)["invalid"] = list(ctx.invalid)
                    session._entry(run.id)["status"] += f" ({len(ctx.invalid)} invalid)"
                    session.save()
                status[t] = session._entry(run.id)["status"]
                logf.close()
    finally:
        try:
            rig.close()          # always leave the device stopped; the next configure restores everything
        except Exception:
            pass
        print("\n" + "\n".join(f"{k:11s} {v}" for k, v in status.items()))
        if a.sim and a.source != "synthetic" and status:
            from nixel import sim_detection

            det = sim_detection.check(session.path, rig, tests)
            sim_detection.apply_known(det, cfg.get("sim_detection", {}).get("known_failures", {}))
            n_pass, n_fail = sim_detection.write(session.path, det)
            print(f"\nplanted-fault detection: {n_pass} found, {n_fail} missed  -> {session.path / 'detection.md'}")
            for r in det:
                if r["status"] != "n/a":
                    print(f"  {r['status'].upper():5s} {r['fault']:38s} {r['found']}")
            if n_fail:
                status["detection"] = f"failed: {n_fail} planted fault(s) missed"
        print(f"session folder: {session.path}")
    # CI: a deliberate skip ("skipped: ...") or a result marked invalid ("ok (N invalid)") is the suite working as
    # designed; "empty", "error", "interrupted" and table errors fail the job.
    passed = lambda v: v == "ok" or v.startswith("ok (") or v.startswith("skipped")
    return 0 if status and all(passed(v) for v in status.values()) else 1   # non-zero so CI marks the job failed


def quicken(cfg):
    cfg["power"]["settle_s"] = 5
    ps = cfg["power"]["sweep"]
    cfg["power"]["sweep"] = {"gain": ps["gain"][:1], "high_cutoff_hz": ps["high_cutoff_hz"][:1], "mode": ps["mode"][:1],
                             "n_channels": ps["n_channels"][:1]}
    ns = cfg["noise"]["sweep"]
    cfg["noise"].update(capture_s=10, sweep={"gain": ns["gain"][:1], "bandwidth": ns["bandwidth"][:1]})
    cfg["throughput"].update(capture_s=10, channel_counts=[256], pattern_capture_s=5)
    cfg["impedance"]["repeats"] = 2
    cfg["offsets"].update(gains=cfg["offsets"]["gains"][:2], capture_s=3, settle_s=1)
    cfg["spurs"].update(capture_s=10)
    cfg["crosstalk"].update(capture_s=8, dac_capture_s=5)
    cfg["freqresp"].update(bandwidths=cfg["freqresp"]["bandwidths"][:1], noise_capture_s=8, step_capture_s=5)
    cfg["linearity"].update(gains=cfg["linearity"]["gains"][:1], output_fractions=[0.1, 0.3, 0.6, 0.9, 1.3])
    cfg["stream"].update(duration_s=20, chunk_s=5, control_capture_s=5,
                         scenarios=[{"name": "lan"}, {"name": "uplink-20mbps-outage", "mbps": 20, "latency_ms": 30, "outage": [8, 5]}])


if __name__ == "__main__":
    sys.exit(main())
