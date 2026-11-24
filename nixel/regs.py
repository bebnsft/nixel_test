"""Raw NYX1 register access — the one thing Synapse does not document.

The public Synapse API has no generic SPI/register call. Access can still exist through:
  * "settings":  device settings keys (GetSettingsQuery / UpdateDeviceSettings) that the SciFi firmware
                 exposes for the peripheral. Names come from the probe report; put them in config.yaml.
  * "hook":      your own Python function (e.g. a vendor tool or a custom Synapse app) — `module:function`
                 for write(addr, value) and read(addr) -> int, and optionally send_words(list[int]).
  * "none":      no access. Tests skip or degrade the register-level parts and say so in the report.

Every write is logged and (if reads work) verified. `verify()` round-trips the scratch registers
0x60-0x65, which the datasheet reserves for exactly this.
"""
from __future__ import annotations

import importlib
import time

from . import nyx1


class RegisterPort:
    mode = "none"

    def __init__(self):
        self.log: list[tuple[float, str, int, int]] = []
        self.can_read = False
        self.can_write = False
        self.can_send_words = False

    @property
    def available(self) -> bool:
        return self.can_write

    def write(self, addr: int, value: int):
        raise NotImplementedError("no register access")

    def read(self, addr: int) -> int:
        raise NotImplementedError("no register read")

    def send_words(self, words: list[int]):
        for w in words:
            op, addr, data = w >> 24, (w >> 16) & 0xFF, w & 0xFFFF
            if op == nyx1.OP_WRITE:
                self.write(addr, data)
            elif op == nyx1.OP_NOP:
                continue
            else:
                raise NotImplementedError(f"raw SPI word 0x{w:08X} needs send_words support")

    # -- helpers --
    def write_many(self, writes, verify: bool = True):
        for item in writes:
            addr, val = item[0], item[1]
            self.write(addr, val)
            if verify and self.can_read:
                got = self.read(addr)
                if got != val:
                    raise IOError(f"readback mismatch @0x{addr:02X}: wrote 0x{val:04X}, read 0x{got:04X}")

    def snapshot(self, addrs=nyx1.ALL_REGS) -> dict[int, int]:
        return {a: self.read(a) for a in addrs} if self.can_read else {}

    def verify(self) -> dict:
        res = {"mode": self.mode, "write": self.can_write, "read": self.can_read, "send_words": self.can_send_words}
        if not (self.can_write and self.can_read):
            res["scratch_roundtrip"] = None
            return res
        ok = True
        for i, a in enumerate(nyx1.SCRATCH):
            pat = (0xA5C3 ^ (i * 0x1111)) & 0xFFFF
            self.write(a, pat)
            ok &= self.read(a) == pat
            self.write(a, 0)
        res["scratch_roundtrip"] = bool(ok)
        return res


class NullPort(RegisterPort):
    mode = "none"


class SettingsPort(RegisterPort):
    """Register access through device settings keys. config: registers.settings.{write_key, read_addr_key,
    read_value_key, word_key}. Values are ints: write_key takes (addr<<16)|value, word_key a raw 32-bit
    SPI word. Adjust `_encode` if the firmware's key semantics differ (the probe report shows the schema)."""
    mode = "settings"

    def __init__(self, device, sc: dict):
        super().__init__()
        from synapse.client import settings as S

        self.S, self.dev, self.sc = S, device, sc
        avail = set(S.get_available_settings(device))
        self.can_write = sc.get("write_key") in avail
        self.can_read = sc.get("read_addr_key") in avail and sc.get("read_value_key") in avail
        self.can_send_words = sc.get("word_key") in avail

    def write(self, addr, value):
        self.S.set_setting(self.dev, self.sc["write_key"], (addr << 16) | (value & 0xFFFF))
        self.log.append((time.time(), "W", addr, value))

    def read(self, addr):
        self.S.set_setting(self.dev, self.sc["read_addr_key"], addr)
        v = int(self.S.get_setting(self.dev, self.sc["read_value_key"])) & 0xFFFF
        self.log.append((time.time(), "R", addr, v))
        return v

    def send_words(self, words):
        if not self.can_send_words:
            return super().send_words(words)
        for w in words:
            self.S.set_setting(self.dev, self.sc["word_key"], w)
            self.log.append((time.time(), "S", w >> 16, w & 0xFFFF))


class HookPort(RegisterPort):
    mode = "hook"

    def __init__(self, hc: dict):
        super().__init__()

        def load(spec):
            if not spec:
                return None
            mod, fn = spec.split(":")
            return getattr(importlib.import_module(mod), fn)

        self._w, self._r, self._s = load(hc.get("write")), load(hc.get("read")), load(hc.get("send_words"))
        self.can_write, self.can_read, self.can_send_words = bool(self._w), bool(self._r), bool(self._s)

    def write(self, addr, value):
        self._w(addr, value)
        self.log.append((time.time(), "W", addr, value))

    def read(self, addr):
        v = int(self._r(addr)) & 0xFFFF
        self.log.append((time.time(), "R", addr, v))
        return v

    def send_words(self, words):
        if self._s:
            self._s(list(words))
            self.log.extend((time.time(), "S", w >> 16, w & 0xFFFF) for w in words)
        else:
            super().send_words(words)


def make_port(cfg: dict, device=None) -> RegisterPort:
    mode = cfg.get("mode", "none")
    try:
        if mode == "settings" and device is not None:
            return SettingsPort(device, cfg.get("settings", {}))
        if mode == "hook":
            return HookPort(cfg.get("hook", {}))
    except Exception as e:  # never let register plumbing kill a run
        print(f"[regs] {mode} register port unavailable: {e}")
    return NullPort()
