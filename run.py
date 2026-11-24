#!/usr/bin/env python3
"""Nixel (NYX1-512) test suite — SciFi 2 + Synapse, no external connections except the inline power meter.

  python run.py probe                      # step 0: what this firmware allows -> capabilities.json
  python run.py power                      # KWS-2303C readings, A-B-A sweeps, chip-off calibration if registers
  python run.py noise                      # shorted-input noise (on-chip short / same-electrode / as-is)
  python run.py throughput                 # sequence integrity, timing, known patterns if registers
  python run.py impedance --medium PBS     # all 512 electrodes, repeats, QC map
  python run.py all
Dry run: add --sim  (and --sim-no-regs to see what happens without register access)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import traceback
from pathlib import Path

import yaml

from nixel.context import Ctx
from nixel.layout import Layout
from nixel.meter import make_meter

TESTS = ["probe", "power", "noise", "throughput", "impedance"]
NEEDS_RUNNING = {"power", "noise", "throughput"}     # impedance stops the device on purpose


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="+", choices=TESTS + ["all"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--uri")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--sim-no-regs", action="store_true", help="simulate firmware without register access")
    ap.add_argument("--sim-no-same-electrode", action="store_true")
    ap.add_argument("--medium", help="impedance/noise medium label (dry, PBS, ...)")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--quick", action="store_true", help="short captures and fewer sweep points")
    ap.add_argument("--yes", action="store_true", help="don't pause for setup prompts")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    if a.uri:
        cfg["synapse"]["uri"] = a.uri
    if a.medium:
        cfg["impedance"]["medium"] = cfg["noise"]["medium"] = a.medium
    if a.repeats:
        cfg["impedance"]["repeats"] = a.repeats
    if a.quick:
        quicken(cfg)
    tests = TESTS if "all" in a.tests else [t for t in TESTS if t in a.tests]

    layout = Layout(cfg["layout"])
    if a.sim:
        from nixel.sim import SimRig

        rig = SimRig(cfg, layout, regs_available=not a.sim_no_regs, same_electrode_ok=not a.sim_no_same_electrode,
                     medium={"dry": "dry"}.get(cfg["impedance"]["medium"].lower(), "pbs"))
    else:
        from nixel.rig import SynapseRig

        rig = SynapseRig(cfg["synapse"]["uri"], cfg["synapse"], cfg["registers"])

    root = Path("results")
    root.mkdir(exist_ok=True)
    caps_file = root / ("capabilities_latest_sim.json" if a.sim else "capabilities_latest.json")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_sim" + ("_noregs" if a.sim_no_regs else "") if a.sim else "")
    status = {}
    try:
        for t in tests:
            out = root / f"{stamp}_{t}"
            out.mkdir(parents=True, exist_ok=True)
            caps = json.loads(caps_file.read_text()) if caps_file.exists() and t != "probe" else {}
            if t != "probe" and not caps:
                print(f"[{t}] no capabilities file yet — run `probe` first for best results; continuing with config values")
            logf = open(out / "log.txt", "w")

            def log(msg, _f=logf):
                print(msg)
                _f.write(msg + "\n")
                _f.flush()

            ctx = Ctx(cfg=cfg, rig=rig, layout=layout, out=out, sim=a.sim, log=log, caps=caps, yes=a.yes)
            ctx.meter = make_meter(cfg["meter"], rig, a.sim) if t == "power" else None
            log(f"===== {t} -> {out}")
            mod = __import__(f"nixel.tests.{t}", fromlist=["run"])
            try:
                if t in NEEDS_RUNNING:      # probe ends with the device stopped; bring it back up first
                    rig.log = log
                    ctx.ensure_running(ctx.bb())
                mod.run(ctx)
                status[t] = "ok"
                if t == "probe":
                    shutil.copy(out / "capabilities.json", caps_file)
            except KeyboardInterrupt:
                status[t] = "interrupted"
                raise
            except Exception as e:
                status[t] = f"ERROR: {e}"
                log(traceback.format_exc())
            finally:
                regs = rig.regs
                if getattr(regs, "log", None):
                    (out / "register_writes.csv").write_text(
                        "t,op,addr,value\n" + "\n".join(f"{x[0]:.3f},{x[1]},0x{x[2]:02X},0x{x[3]:04X}" for x in regs.log))
                    regs.log.clear()
                (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                logf.close()
    finally:
        try:
            rig.close()          # always leave the device stopped; next configure restores everything
        except Exception:
            pass
        print("\n" + "\n".join(f"{k:11s} {v}" for k, v in status.items()))
        print(f"results in {root}/{stamp}_*")
    return 0 if status and all(v == "ok" for v in status.values()) else 1   # non-zero so CI marks the job failed


def quicken(cfg):
    cfg["power"]["settle_s"] = 5
    cfg["power"]["sweep"] = {"gain": [25.0, 200.0], "high_cutoff_hz": [1450], "mode": [[32000, 12]], "n_channels": [64]}
    cfg["noise"].update(capture_s=10, sweep={"gain": [25.0], "bandwidth": [[3.8, 1450]]})
    cfg["throughput"].update(capture_s=10, channel_counts=[256], pattern_capture_s=5)
    cfg["impedance"]["repeats"] = 2


if __name__ == "__main__":
    sys.exit(main())
