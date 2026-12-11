"""Checks before a real-device session, so a run doesn't start in a state that is known to give wrong results.

Each lesson here cost a debugging round on 2026-12-10:
  other_clients   Synapse Headstage polls the SciFi (LIST_APPS + QUERY every 5 s). The SciFi serves one query at a
                  time, so the suite's queries fail with kQueryFailed (7) then kFailedPrecondition (3).
  fresh_boot      The firmware self-test only gives valid numbers on a SciFi with no configure (or earlier
                  self-test) since boot; otherwise "Register Default Test" fails or every value is off (ADC x3.4).
  versions        Results depend on firmware behaviour (e.g. gain ignored on 3164583911): record and compare.
  battery, clock  Low battery and a different FPGA clock change what the chip can do.
Levels: "pass", "warn" (recorded, run continues), "fail" (run stops unless --skip-preflight).
"""
from __future__ import annotations

import datetime as dt
import subprocess

SELF_TEST_TESTS = {"triage", "probe", "throughput"}     # tests that start with the firmware self-test


def _fmt_ns(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / 1e9).strftime("%H:%M:%S") if ns else "?"


def _headstage_running() -> bool:
    try:
        return subprocess.run(["pgrep", "-f", "Synapse Headstage"], capture_output=True).returncode == 0
    except Exception:
        return False


def run(rig, cfg: dict, tests: list[str]) -> dict:
    pc = cfg.get("preflight", {})
    checks = []

    def add(name, level, detail):
        checks.append({"check": name, "level": level, "detail": detail})

    # 1. other clients
    lvl = pc.get("other_clients", "fail")
    polling = []
    if _headstage_running():
        polling.append("Synapse Headstage is running on this computer")
    logs = rig.recent_logs(15)
    if logs is None:
        add("other clients", "warn", "couldn't read the SciFi log to check for other clients")
    else:
        n = sum("LIST_APPS" in m for _, m in logs)
        if n:
            polling.append(f"{n} LIST_APPS requests in the last 15 s (another client is polling the SciFi)")
    add("other clients", lvl if polling else "pass", "; ".join(polling) or "nothing else is polling the SciFi")

    # 2. fresh boot, only when a self-test will run
    if SELF_TEST_TESTS & set(tests):
        lvl = pc.get("fresh_boot", "fail")
        logs = rig.recent_logs(12 * 3600)
        if logs is None:
            add("fresh boot", "warn", "couldn't read the SciFi log")
        else:
            boots = [i for i, (_, m) in enumerate(logs) if "Server listening" in m]
            if not boots:
                add("fresh boot", "warn", "no boot in the last 12 h of SciFi log; can't tell if it was configured since")
            else:
                b = boots[-1]
                after = [(t, m) for t, m in logs[b + 1:] if "Received CONFIGURE" in m or "Beginning self test" in m]
                if after:
                    add("fresh boot", lvl, f"SciFi booted {_fmt_ns(logs[b][0])} but was configured/self-tested since "
                                           f"(first at {_fmt_ns(after[0][0])}). Power-cycle it before a self-test.")
                else:
                    add("fresh boot", "pass", f"booted {_fmt_ns(logs[b][0])}, nothing configured since")

    # 3. versions and clock
    exp = pc.get("expected", {})
    info = rig.info() or {}
    for k in ("firmware_version", "synapse_version"):
        if k in exp:
            v = info.get(k)
            add(k.replace("_", " "), "pass" if v == exp[k] else "warn",
                f"{v}" + ("" if v == exp[k] else f" (expected {exp[k]}; firmware-dependent results may differ)"))
    if "fpga_clock_freq_hz" in exp:
        try:
            clk = next((s.get("value") for s in rig.settings_schema() if s.get("name") == "fpga_clock_freq_hz"), None)
        except Exception:
            clk = None
        add("FPGA clock", "pass" if clk == exp["fpga_clock_freq_hz"] else "warn",
            f"{clk} Hz" + ("" if clk == exp["fpga_clock_freq_hz"] else f" (expected {exp['fpga_clock_freq_hz']})"))

    # 4. battery
    bat = (info.get("status", {}) or {}).get("power", {}) or {}
    pct = bat.get("battery_level_percent")
    lo = pc.get("min_battery_pct", 20)
    if pct is None:
        add("battery", "warn", "battery level not reported")
    else:
        add("battery", "pass" if pct >= lo else "fail", f"{pct:.0f} %" + ("" if pct >= lo else f" (below {lo} %)"))

    return {"ok": not any(c["level"] == "fail" for c in checks), "checks": checks}


def code_version(repo_dir) -> dict:
    """Git commit, branch and whether the working tree has uncommitted changes, for the session manifest."""
    def git(*a):
        r = subprocess.run(["git", "-C", str(repo_dir), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"git": None, "note": "not a git checkout"}
    changed = [l[3:] for l in (git("status", "--porcelain") or "").splitlines() if l]
    return {"commit": commit, "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(changed),
            "changed_files": changed[:50]}
