"""Shared run context for the tests."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .rig import BBConfig, channels_for


@dataclass
class Ctx:
    cfg: dict
    rig: object
    layout: object
    out: Path
    sim: bool
    log: object = print
    meter: object = None
    caps: dict = field(default_factory=dict)
    yes: bool = False
    notes: list = field(default_factory=list)
    run: object = None              # nixel_data.store.Run — tables + raw recordings go here
    source: str = "device"          # device | sim | synthetic
    invalid: list = field(default_factory=list)    # results known to be wrong (marked in the manifest + report)
    skipped: str = ""               # set by a test that decides not to run (reason)

    def note(self, msg: str):
        self.notes.append(msg)
        if self.run is not None:
            self.run.note(msg)

    def flag_invalid(self, msg: str):
        """Mark a result as known-invalid: logged, kept in the report notes and in the manifest entry."""
        if msg not in self.invalid:
            self.invalid.append(msg)
            self.log(f"  INVALID: {msg}")
            self.note(f"INVALID: {msg}")

    def note_once(self, msg: str):
        if msg not in self.notes:
            self.note(msg)

    def config_cols(self, bb: BBConfig, rb: dict | None = None, swept: str = "") -> dict:
        """Schema config columns for a row: requested + device read-back. Read-back prefers what the firmware logged as
        applied at START (lna_*_applied) over the configure echo, which repeats the request even when it's ignored."""
        rb = rb or {}
        return {"config_key": bb.key(), "swept": swept, "gain_req": bb.gain, "gain_rb": rb.get("lna_gain_applied", rb.get("gain")),
                "fs_hz": rb.get("sample_rate_hz") or bb.sample_rate_hz, "bit_width": rb.get("bit_width") or bb.bit_width,
                "low_cutoff_rb_hz": rb.get("lna_low_applied_hz", rb.get("low_cutoff_hz")),
                "high_cutoff_rb_hz": rb.get("lna_high_applied_hz", rb.get("high_cutoff_hz")),
                "n_channels": bb.n_channels}

    @property
    def regs(self):
        return self.rig.regs

    def settle(self, s=None):
        s = self.cfg["bench"]["settle_s"] if s is None else s
        if not self.sim:
            time.sleep(s)

    def pause(self, msg: str):
        if self.sim or self.yes:
            self.log(f"[setup] {msg}")
        else:
            input(f"\n>>> {msg}\n    Press Enter when ready ")

    def bb(self, **ov) -> BBConfig:
        """Baseline + overrides. On this firmware the corner pair sets the gain (nyx1.VALIDATED_PAIRS), so:
        a gain override without corners takes that gain's preset corners (chip.gain_presets), and a corner override
        without gain is labelled with the gain the firmware will apply for that pair."""
        from . import nyx1

        presets = {float(k): v for k, v in (self.cfg.get("chip", {}).get("gain_presets") or {}).items()}
        corners_given = "low_cutoff_hz" in ov or "high_cutoff_hz" in ov
        if presets and "gain" in ov and not corners_given:
            base = self.cfg["baseline"]
            g = float(ov["gain"])
            if nyx1.pair_gain(base["low_cutoff_hz"], base["high_cutoff_hz"]) != round(g, 2) and g in presets:
                ov = {**ov, "low_cutoff_hz": float(presets[g][0]), "high_cutoff_hz": float(presets[g][1])}
        elif presets and corners_given and "gain" not in ov:
            lo = ov.get("low_cutoff_hz", self.cfg["baseline"]["low_cutoff_hz"])
            hi = ov.get("high_cutoff_hz", self.cfg["baseline"]["high_cutoff_hz"])
            pg = nyx1.pair_gain(lo, hi)
            if pg is not None:
                ov = {**ov, "gain": pg}
        b = {**self.cfg["baseline"], **ov}
        scheme = b.pop("channel_scheme")
        n = b.pop("n_channels", None)
        ref = b.pop("reference_electrode", None)
        chans = channels_for(scheme, self.layout, ref, n)
        return BBConfig(gain=float(b["gain"]), sample_rate_hz=int(b["sample_rate_hz"]), bit_width=int(b["bit_width"]),
                        low_cutoff_hz=float(b["low_cutoff_hz"]), high_cutoff_hz=float(b["high_cutoff_hz"]), channels=chans)

    def start(self, bb: BBConfig, settle=True) -> tuple[bool, str, dict]:
        import time

        ok, msg, rb = self.rig.configure(bb)
        if ok:
            t0 = time.time()
            ok = self.rig.start()
            msg = msg or ("" if ok else "start failed")
            if ok:
                try:
                    app = self.rig.applied_lna(time.time() - t0)
                except Exception:
                    app = None
                if app:
                    rb = {**rb, **app}
                    if abs(app["lna_gain_applied"] - bb.gain) > 0.05 * bb.gain:
                        self.note_once(f"gain {bb.gain:g} requested, firmware applied {app['lna_gain_applied']:g} V/V "
                                       "(from its START log); results use the applied gain")
        if ok and settle:
            self.settle()
        if ok and self.rig.state() != "kRunning":
            ok, msg = False, f"device state {self.rig.state()} after start"
        return ok, msg, rb

    def accepted(self, key: str, value) -> bool:
        """Use the probe's acceptance results when available, so sweeps skip values the device rejects."""
        acc = self.caps.get("accepted", {}).get(key)
        return True if acc is None else str(value) in acc
