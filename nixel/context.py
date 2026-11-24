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
        b = {**self.cfg["baseline"], **ov}
        scheme = b.pop("channel_scheme")
        n = b.pop("n_channels", None)
        ref = b.pop("reference_electrode", None)
        chans = channels_for(scheme, self.layout, ref, n)
        return BBConfig(gain=float(b["gain"]), sample_rate_hz=int(b["sample_rate_hz"]), bit_width=int(b["bit_width"]),
                        low_cutoff_hz=float(b["low_cutoff_hz"]), high_cutoff_hz=float(b["high_cutoff_hz"]), channels=chans)

    def start(self, bb: BBConfig, settle=True) -> tuple[bool, str, dict]:
        ok, msg, rb = self.rig.configure(bb)
        if ok:
            ok = self.rig.start()
            msg = msg or ("" if ok else "start failed")
        if ok and not self.rig.wait_running():
            self.log(f"  device state {self.rig.state()} after start — toggling it back on")
            ok = self.rig.ensure_running(bb)
            if not ok:
                msg = f"device state {self.rig.state()} after start"
        if ok and settle:
            self.settle()
        return ok, msg, rb

    def ensure_running(self, bb: BBConfig | None = None, settle=True) -> bool:
        """Turn the SciFi back on (last config, else baseline) if it isn't streaming."""
        if self.rig.state() == "kRunning":
            return True
        self.log(f"device is {self.rig.state()} — toggling it back on")
        ok = self.rig.ensure_running(bb or self.rig.cfg or self.bb())
        if ok and settle:
            self.settle()
        self.log("  device running" if ok else f"  could not restart device (state {self.rig.state()})")
        return ok

    def accepted(self, key: str, value) -> bool:
        """Use the probe's acceptance results when available, so sweeps skip values the device rejects."""
        acc = self.caps.get("accepted", {}).get(key)
        return True if acc is None else str(value) in acc
