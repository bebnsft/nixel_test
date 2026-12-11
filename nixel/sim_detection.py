"""Planted-fault detection: after a --sim session, check that each test found the faults SimRig planted.

SimRig plants known faults (dead / noisy / railed channels, opens and a shorted pair, spurs, gain mismatch,
offset parts, crosstalk, compression) from a fixed seed. Each one has a test whose job is to find it, so the
simulator works as a test oracle: a test that runs but misses its fault is a program-flow or spec-conformance
bug even though nothing crashed. Results: pass / fail / n/a (test didn't run, or this sim mode can't produce it).
run.py writes detection.md + detection.json into the session folder and exits non-zero on any fail.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np


def _table(session: Path, name: str):
    import pandas as pd

    files = glob.glob(str(session / "tables" / name / "*.parquet"))
    return pd.concat(pd.read_parquet(f) for f in files) if files else None


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else float("nan")


def check(session: Path, rig, tests: list[str]) -> list[dict]:
    session = Path(session)
    off = rig.layout.offset
    out = []

    def add(fault, test, expect, found, status):
        out.append({"fault": fault, "test": test, "expected": expect, "found": found, "status": status})

    def na(fault, test, why):
        add(fault, test, "-", why, "n/a")

    # ---- triage under a planted chain fault
    if getattr(rig, "fault", None):
        t = _table(session, "triage_step")
        want = {"no_frames": "frames arrive", "flat": "data alive", "no_peripheral": "NYX1 peripheral listed"}[rig.fault]
        if t is None:
            na(f"chain fault '{rig.fault}'", "triage", "triage didn't run")
        else:
            failed = t[~t.ok.astype(bool)].sort_values("step")
            first = failed.name.iloc[0] if len(failed) else None
            add(f"chain fault '{rig.fault}'", "triage", f"first FAIL at '{want}'", f"first FAIL at '{first}'",
                "pass" if first == want else "fail")
        return out                                  # the rest of the faults need a working chain

    # ---- offsets: dead + railed
    oc = _table(session, "offset_channel")
    measured = set(oc.electrode_id.astype(int)) if oc is not None else set()
    if oc is None:
        na("dead electrodes", "offsets", "offsets didn't run")
        na("channel near the rail", "offsets", "offsets didn't run")
    else:
        dead = sorted(e + off for e in rig.dead if e + off in measured)
        flagged = set(oc[oc.flag == "flat/dead"].electrode_id.astype(int))
        if dead:
            miss = [e for e in dead if e not in flagged]
            add("dead electrodes", "offsets", f"flat/dead on {dead}", f"flagged {sorted(flagged & set(dead))}",
                "pass" if not miss else "fail")
        else:
            na("dead electrodes", "offsets", "planted dead electrodes aren't measured in this channel scheme")
        rail = rig.railed + off
        fl = set(oc[oc.electrode_id.astype(int) == rail].flag)
        add("channel near the rail", "offsets", f"electrode {rail} near rail/clipped", f"flags {sorted(fl) or 'none'}",
            "pass" if fl & {"near rail", "clipped"} else "fail")

    # ---- noise: noisy channels
    nc = _table(session, "noise_channel")
    if nc is None:
        na("noisy electrodes", "noise", "noise didn't run")
    else:
        base = nc[nc.swept == "baseline"]
        med = float(np.nanmedian(base.vrms_full_uv))
        noisy = sorted(e + off for e in rig.noisy if e + off in set(base.electrode_id.astype(int)))
        if not noisy:
            na("noisy electrodes", "noise", "planted noisy electrodes aren't measured in this channel scheme")
        else:
            ratios = {e: float(base[base.electrode_id == e].vrms_full_uv.iloc[0]) / med for e in noisy}
            dry_asis = (base.input_condition.iloc[0] == "as_is") and rig.medium == "dry"
            if dry_asis:
                na("noisy electrodes", "noise", f"dry as-is input: 2 mV pickup hides a 5x amplifier noise (ratios {ratios})")
            else:
                add("noisy electrodes", "noise", f">= 3x median on {noisy}",
                    ", ".join(f"{e}: {r:.1f}x" for e, r in ratios.items()), "pass" if all(r >= 3 for r in ratios.values()) else "fail")

    # ---- impedance: shorts always, opens only when wet
    ie = _table(session, "impedance_electrode")
    if ie is None:
        na("shorted pair", "impedance", "impedance didn't run")
        na("open electrodes", "impedance", "impedance didn't run")
    else:
        flags = {int(r.electrode_id): str(r.flags) for r in ie.itertuples()}
        shorts = sorted(e + off for e in rig.shorts)
        hit = [e for e in shorts if "short" in flags.get(e, "")]
        add("shorted pair", "impedance", f"'short' on {shorts}", f"flagged {hit}", "pass" if hit == shorts else "fail")
        if rig.medium == "dry":
            na("open electrodes", "impedance", "dry array: every electrode is open")
        else:
            opens = sorted(e + off for e in rig.opens)
            hit = [e for e in opens if "open" in flags.get(e, "")]
            add("open electrodes", "impedance", f"'open' on {opens}", f"flagged {hit}", "pass" if hit == opens else "fail")

    # ---- spurs
    sp = _table(session, "spur")
    if sp is None:
        na("common 1170 Hz tone", "spurs", "spurs didn't run")
        na("panel-2 2730 Hz tone", "spurs", "spurs didn't run")
    else:
        if "input_condition" in sp and (sp.input_condition == "as_is").all() and rig.medium == "dry":
            why = "dry as-is input: 2 mV of 60 Hz + 200 µV pickup buries µV-level tones"
            na("common 1170 Hz tone", "spurs", why)
            na("panel-2 2730 Hz tone", "spurs", why)
            sp = None
    if sp is not None:
        def tone(f0):
            r = sp[(sp.freq_hz - f0).abs() < 3]
            return r.iloc[0] if len(r) else None
        c = tone(rig.spur_cm[0][0])
        add("common 1170 Hz tone", "spurs", "found, prevalence > 0.9",
            "not found" if c is None else f"prevalence {c.prevalence_frac:.2f}, coherent {c.coherent_frac:.2f}",
            "pass" if c is not None and c.prevalence_frac > 0.9 else "fail")
        p = tone(rig.spur_panel[1])
        add("panel-2 2730 Hz tone", "spurs", "found, prevalence 0.15-0.4 (one panel of four)",
            "not found" if p is None else f"prevalence {p.prevalence_frac:.2f}",
            "pass" if p is not None and 0.15 <= p.prevalence_frac <= 0.4 else "fail")

    # ---- offset model: constant vs gain-scaling parts
    om = _table(session, "offset_model_channel")
    if om is None or not len(om):
        na("offset constant / gain-scaling split", "offsets", "no offset model (needs >= 2 applied gains)")
    else:
        el = om.electrode_id.astype(int) - off
        rc = _corr(om.const_mv_adc, rig.adc_off_v[el] * 1e3)
        rg = _corr(om.gain_scaling_uv_in, rig.in_off_v[el] * 1e6)
        add("offset constant / gain-scaling split", "offsets", "corr > 0.9 (constant), > 0.5 (gain-scaling)",
            f"constant r={rc:.2f}, gain-scaling r={rg:.2f}", "pass" if rc > 0.9 and rg > 0.5 else "fail")

    # ---- register tier
    regs = bool(getattr(rig.regs, "can_write", False))
    gc = _table(session, "gain_cal_channel")
    if not regs:
        na("per-channel gain mismatch", "noise (gain cal)", "needs register access")
    elif gc is None:
        na("per-channel gain mismatch", "noise (gain cal)", "gain cal didn't run")
    else:
        rs = []
        for _k, g in gc.groupby("config_key"):          # absolute gain differs per config: compare within each
            rel = g.gain_vv_est / g.gain_vv_est.median()
            rs.append(_corr(rel.values, rig.gain_mm[g.electrode_id.astype(int).values - off]))
        r = float(np.nanmin(rs)) if rs else float("nan")
        add("per-channel gain mismatch", "noise (gain cal)", "corr > 0.8 with planted 3 % mismatch, every config",
            f"worst config r={r:.2f}", "pass" if r > 0.8 else "fail")
    xt = _table(session, "crosstalk_channel")
    if not regs:
        na("near/far crosstalk", "crosstalk", "needs register access")
    elif xt is None or not len(xt):
        na("near/far crosstalk", "crosstalk", "test-DAC crosstalk didn't run")
    else:
        x = xt[xt.resolved.astype(bool)] if "resolved" in xt else xt
        loc = (x.electrode_id.astype(int) - off) % 128
        near, far = x[loc < 20].coupling_db.median(), x[loc >= 20].coupling_db.median()
        add("near/far crosstalk", "crosstalk", "near - far >= 8 dB (planted -52 vs -66)",
            f"near {near:.1f} dB, far {far:.1f} dB", "pass" if near - far >= 8 else "fail")
    li = _table(session, "linearity_channel")
    if not regs:
        na("compression (1 % at half scale)", "linearity", "needs register access")
    elif li is None:
        na("compression (1 % at half scale)", "linearity", "linearity didn't run")
    else:
        m = float(np.nanmedian(li.compression_pct))
        add("compression (1 % at half scale)", "linearity", "median compression -0.05 to -5 % (negative = gain loss)",
            f"{m:.2f} %", "pass" if -5 <= m <= -0.05 else "fail")
    return out


def apply_known(results: list[dict], known: dict) -> None:
    """Downgrade listed faults from fail to 'known' (reported, doesn't fail the run); flag listed ones that now pass."""
    for r in results:
        why = (known or {}).get(r["fault"])
        if why and r["status"] == "fail":
            r["status"], r["found"] = "known", f"{r['found']} — known issue: {why}"
        elif why and r["status"] == "pass":
            r["found"] += " — listed as a known issue but now passes: remove it from sim_detection.known_failures"


def write(session: Path, results: list[dict]) -> tuple[int, int]:
    session = Path(session)
    (session / "detection.json").write_text(json.dumps(results, indent=1))
    n_fail = sum(r["status"] == "fail" for r in results)
    n_pass = sum(r["status"] == "pass" for r in results)
    lines = ["# Planted-fault detection", "", f"{n_pass} found, {n_fail} missed, "
             f"{sum(r['status'] == 'known' for r in results)} known issues, "
             f"{sum(r['status'] == 'n/a' for r in results)} not applicable in this sim mode.", "",
             "| fault | test | expected | found | result |", "|---|---|---|---|---|"]
    lines += [f"| {r['fault']} | {r['test']} | {r['expected']} | {r['found']} | {r['status']} |" for r in results]
    (session / "detection.md").write_text("\n".join(lines) + "\n")
    return n_pass, n_fail
