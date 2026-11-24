"""Simulated SciFi 2 + NYX1 rig: same interface as rig.SynapseRig, so every test can be dry-run.

The chip is modelled at register level (power per block, LNA gain/filters from the datasheet, ping-pong
offset, internal input switches and test-signal routing, test patterns), and a "firmware" layer maps
Synapse configs onto registers the way the real SciFi presumably does. Numbers are plausible, not silicon.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import signal

from . import nyx1
from .regs import RegisterPort
from .rig import BBConfig, Capture, Rig

LP_HZ = {0x0: 13489, 0x1: 4365, 0x3: 2630, 0x7: 1862, 0xF: 1445}
ADC_FS_V = 1.6


def hp_corner(gain_cap: int, hp: int) -> float:
    if hp == 0:
        return 0.0
    r = 10.25e9 * (int(np.log2(hp)) + 1)
    return 1 / (2 * np.pi * r * 34e-15 * (gain_cap + 1))


class SimPort(RegisterPort):
    mode = "sim"

    def __init__(self, rig):
        super().__init__()
        self.rig = rig
        self.can_read = self.can_write = self.can_send_words = True

    def write(self, addr, value):
        self.rig.reg[addr] = value & 0xFFFF
        self.log.append((time.time(), "W", addr, value))

    def read(self, addr):
        return self.rig.reg.get(addr, 0)

    def send_words(self, words):
        for w in words:
            op, a, d = w >> 24, (w >> 16) & 0xFF, w & 0xFFFF
            if op == nyx1.OP_WRITE:
                self.write(a, d)
            elif op == nyx1.OP_SOFT_CMD:
                self.rig.running_chip = True


class SimRig(Rig):
    def __init__(self, cfg: dict, layout, regs_available=True, same_electrode_ok=True, medium="pbs", seed=7, log=print):
        self.c, self.layout, self.log, self.medium = cfg, layout, log, medium
        self.rng = np.random.default_rng(seed)
        self.peripheral_id = 100
        self.same_electrode_ok = same_electrode_ok
        self.reg = dict(nyx1.DEFAULTS)
        self.cfg: BBConfig | None = None
        self._state = "kStopped"
        self.running_chip = False
        self.regs = SimPort(self) if regs_available else RegisterPort()
        n = 256
        self.gain_mm = 1 + self.rng.normal(0, 0.03, 512)
        self.pp_off = self.rng.normal(0, 6, 512)
        self.dead = set(self.rng.choice(512, 2, replace=False).tolist())
        self.noisy = set(self.rng.choice(512, 2, replace=False).tolist())
        z = np.exp(self.rng.normal(np.log(150e3), 0.25, 512))
        self.z_mag, self.z_ph = z, self.rng.normal(-62, 4, 512)
        self.opens = set(self.rng.choice(512, 3, replace=False).tolist())
        self.shorts = {int(e) for e in self.rng.choice(511, 1)}
        self.shorts |= {e + 1 for e in self.shorts}
        self._drift = 0.0
        self._imp_fail_once = True

    # ---------------- "firmware": Synapse config -> registers
    def info(self):
        return {"name": "SimSciFi2", "serial": "SIM0001", "firmware_version": 1, "synapse_version": 2,
                "peripherals": [{"name": "NYX1-512 (sim)", "vendor": "Science Corporation", "peripheral_id": 100, "type": 1}],
                "status": {"state": self._state, "power": {"battery_level_percent": 88.0, "is_charging": False}}}

    def state(self):
        return self._state

    def configure(self, cfg: BBConfig):
        self.stop()
        fs, bits = cfg.sample_rate_hz, cfg.bit_width
        if bits > np.log2(160e6 / fs) + 1e-9 or bits < 10 or fs > 32000:
            return False, f"unsupported sample_rate/bit_width {fs} Hz / {bits} b", {}
        if any(e == r for _, e, r in cfg.channels) and not self.same_electrode_ok:
            return False, "electrode_id == reference_id not allowed", {}
        gc = nyx1.nearest_gain_cap(cfg.gain)
        hp = min(nyx1.HP_CODES, key=lambda h: abs(np.log(hp_corner(gc, h) / max(cfg.low_cutoff_hz, 0.1))))
        lp = min(LP_HZ, key=lambda k: abs(np.log(LP_HZ[k] / cfg.high_cutoff_hz)))
        self.cfg = cfg
        self._fw = dict(gc=gc, hp=hp, lp=lp)
        return True, "", {"gain": nyx1.GAIN_CAP_VV[gc], "sample_rate_hz": fs, "bit_width": bits,
                          "low_cutoff_hz": round(hp_corner(gc, hp), 2), "high_cutoff_hz": LP_HZ[lp],
                          "n_channels": cfg.n_channels, "peripheral_id": 100}

    def start(self):
        if not self.cfg:
            return False
        r, fw = self.reg, self._fw
        r.update(nyx1.DEFAULTS)
        r[nyx1.BGVREF] = 0x0010
        r[nyx1.IDAC[0]] = 0x0020
        r[nyx1.S_LNA_LFP] = r[nyx1.S_LNA_SPIKE] = nyx1.s_lna(fw["lp"], fw["hp"], fw["gc"])
        used = {self.layout.nixel_of(e) for _, e, _ in self.cfg.channels}
        for i, a in enumerate(nyx1.PD):
            r[a] = sum(1 << b for b in range(16) if (i * 16 + b) not in used)
        r[nyx1.S_CMP] = 0
        r[nyx1.ADC_RST] = 0x000F
        r[nyx1.MODE_SELECT_HS] = 0x600F
        lt = int(self.clk() / self.cfg.sample_rate_hz) - 1
        for a in nyx1.LINE_TIME:
            r[a] = lt & 0xFFFF
        self.running_chip, self._state = True, "kRunning"
        return True

    def stop(self):
        self.reg = dict(nyx1.DEFAULTS)
        self.running_chip, self._state = False, "kStopped"
        return True

    def clk(self):
        c = self.cfg
        return min(160e6, max(40e6, c.sample_rate_hz * 2 ** c.bit_width * 1.15)) if c else 160e6

    # ---------------- power model
    def chip_current_ma(self) -> float:
        r = self.reg
        i = 0.25                                                    # clock tree + leakage, always
        if not self.running_chip:
            return i + 0.6                                          # reset state: DACs/serializer default-on
        bg_on = (r[nyx1.BGVREF] & 0x10) and not (r[nyx1.BGVREF] & 0x08)
        i += 0.4 if bg_on else 0
        i += 0.2 if not (r[nyx1.IREFDAC] & 0x8000) else 0
        i += sum(0.08 for k in range(11) if not (r[nyx1.VDAC[k]] & 0x1000))
        i += sum(0.05 for k in range(12) if not (r[nyx1.IDAC[k]] & 0x80))
        ramp_on = not (r[nyx1.RAMP] & 0x10)
        i += 0.3 if ramp_on else 0
        n_on = sum(16 - bin(r[a]).count("1") for a in nyx1.PD)
        lp = nyx1.decode_s_lna(r[nyx1.S_LNA_SPIKE])
        i += n_on * 0.03 * (1 + 0.15 * bin(lp["lp"]).count("1")) * (1 - 0.004 * lp["gain_cap"])
        fs = self.cfg.sample_rate_hz if self.cfg else 0
        adc_on = r[nyx1.ENABLE_ADC_TIMING] and r[nyx1.ADC_RST] & 0xF
        if adc_on:
            i += 1.5 * self.clk() / 160e6 + n_on * 0.004 * fs / 32000
        if r[nyx1.ENABLE_OE_SER]:
            i += 0.3 + 0.02 * self.mbps()
        return i

    def mbps(self):
        c = self.cfg
        return c.n_channels * c.bit_width * c.sample_rate_hz / 1e6 if c and self.running_chip and self.reg[nyx1.ENABLE_OE_SER] else 0.0

    def board_current_ma(self) -> float:
        bridge = 38.0 + (0.35 * self.mbps() if self._state == "kRunning" else 0.0)
        return 0.1 + bridge + self.chip_current_ma()

    def drift_ma(self):
        self._drift += self.rng.normal(0, 0.03)
        return self._drift

    # ---------------- data
    def taps(self):
        return [{"name": "broadband_source_1", "endpoint": "tcp://sim:5555", "message_type": "synapse.BroadbandFrame", "tap_type": 1}]

    def capture(self, seconds, hook=None, keep_data=True) -> Capture:
        if not self.ensure_running():
            raise RuntimeError("not running")
        c = self.cfg
        seconds = min(seconds, self.c.get("sim_max_capture_s", 3.0))
        fs, n_ch = c.sample_rate_hz, c.n_channels
        n = int(seconds * fs)
        t = np.arange(n) / fs
        events, vtest = [], np.zeros(n)
        block = max(1, int(0.01 * fs))
        for k in range(0, n, block):                              # hooks at simulated times
            if hook:
                lab = hook(k / fs)
                if lab:
                    events.append((k / fs, lab))
            vtest[k:k + block] = (self.reg[nyx1.VTEST] - self.reg[nyx1.VREF_TEST]) * nyx1.DAC_UV_PER_CODE * 1e-6
        r = self.reg
        mode = r[nyx1.MODE_SELECT_HS]
        drop_p = 1e-6 + max(0.0, (self.mbps() - 60) / 150) * 0.05
        keep = self.rng.random(n) > drop_p
        seq = np.arange(1, n + 1)[keep]
        ts = (1e9 * t[keep] + self.rng.normal(0, 2e3, keep.sum())).astype(np.int64)
        if mode in (0xF924, 0xF249):
            if mode == 0xF924:
                data = np.full((n, n_ch), nyx1.FIXED_PATTERN_VALUE, np.int32)
            else:
                data = (np.arange(n)[:, None] % 65536).repeat(n_ch, 1).astype(np.int32)
            errs = self.rng.random(data.shape) < 2e-8
            data[errs] ^= 1 << self.rng.integers(0, 16)
            data = data[keep]
            return Capture(data, seq, ts, t[keep], fs, np.full(len(seq), n_ch), events, seconds)
        lna = nyx1.decode_s_lna(r[nyx1.S_LNA_SPIKE])
        G = lna["gain_vv"]
        f_hp, f_lp = hp_corner(lna["gain_cap"], lna["hp"]), LP_HZ.get(lna["lp"], 13489)
        sw = r[nyx1.S_SW_SPIKE]
        shorted = (sw >> 11) & 0x1F == nyx1.SPE["sub"] or any(e == ref for _, e, ref in c.channels)
        test_route = (sw >> 11) & 0x1F == nyx1.SPE["elt_glb1"]
        e_n = 10 ** np.interp(np.log10(G), np.log10([12.5, 200]), np.log10([330e-9, 55e-9]))
        nyq = fs / 2 * 0.999
        sos_lp = signal.butter(2, min(f_lp, nyq * 0.98), "low", fs=fs, output="sos")
        b_hp, a_hp = signal.butter(1, max(f_hp, 0.05), "high", fs=fs)
        cpv = 2 ** c.bit_width / ADC_FS_V
        data = np.zeros((n, n_ch), np.int32)
        for k, (_, e, ref) in enumerate(c.channels):
            el = e - self.layout.offset
            if el in self.dead:
                data[:, k] = 0
                continue
            white = self.rng.normal(0, e_n * np.sqrt(fs / 2), n)
            flicker = signal.lfilter([1], [1, -0.995], self.rng.normal(0, e_n * np.sqrt(fs / 2) * 0.05, n))
            v = white + flicker
            if el in self.noisy:
                v *= 5
            if not shorted and not test_route:
                if self.medium == "pbs":
                    v += self.rng.normal(0, 3e-6 * np.sqrt(fs / 2 / 5000), n) + 4e-6 * np.sin(2 * np.pi * 60 * t)
                elif self.medium == "dry":
                    v += 2e-3 * np.sin(2 * np.pi * 60 * t) + self.rng.normal(0, 200e-6, n)
            if test_route:
                v = v + vtest
            v = signal.lfilter(b_hp, a_hp, signal.sosfilt(sos_lp, v))
            out = v * G * self.gain_mm[el] * cpv
            out[0::2] += self.pp_off[el]
            data[:, k] = np.clip(np.round(out), -2 ** (c.bit_width - 1), 2 ** (c.bit_width - 1) - 1)
        data = data[keep]
        return Capture(data, seq, ts, t[keep], fs, np.full(len(seq), n_ch), events, seconds)

    def impedance(self, electrode_ids):
        batch = 16
        ids = list(electrode_ids)
        for i in range(0, len(ids), batch):
            chunk = ids[i:i + batch]
            if self._imp_fail_once and i == 32:
                self._imp_fail_once = False
                for e in chunk:
                    yield e, float("nan"), float("nan"), False, "kQueryFailed (sim)"
                continue
            for e in chunk:
                el = e - self.layout.offset
                if el in self.shorts:
                    m, p = 2.2e3 * (1 + self.rng.normal(0, 0.02)), -8 + self.rng.normal(0, 1)
                elif el in self.opens or self.medium == "dry":
                    m, p = np.exp(self.rng.normal(np.log(60e6), 0.3)), -86 + self.rng.normal(0, 1)
                else:
                    m, p = self.z_mag[el] * (1 + self.rng.normal(0, 0.03)), self.z_ph[el] + self.rng.normal(0, 1)
                yield e, float(m), float(p), True, ""

    def self_test(self):
        return {"ok": True, "message": "", "tests": [{"name": "spi_readback", "passed": True, "report": "sim", "data": []},
                                                     {"name": "deserializer", "passed": True, "report": "sim", "data": []}]}

    def settings_schema(self):
        base = [{"name": "led_brightness", "kind": "kInt", "description": "", "value": 3}]
        if self.regs.available:
            base += [{"name": "nyx1_reg_write", "kind": "kInt", "description": "(addr<<16)|value", "value": 0},
                     {"name": "nyx1_reg_read_addr", "kind": "kInt", "description": "", "value": 0},
                     {"name": "nyx1_reg_read_value", "kind": "kInt", "description": "", "value": 0}]
        return base

    def close(self):
        self.stop()
