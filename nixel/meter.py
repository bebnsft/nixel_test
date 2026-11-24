"""Power readings from the KWS-2303C inline USB-C meter (between SciFi 2 and the Nixel board).

The KWS-2303C has no PC/Bluetooth output, so the real backend is `manual`: the script tells you when
to read, you type what the screen shows. Readings are taken several times per point and averaged.
Its accuracy is ±(1% + 5 counts): the 1% gain error mostly cancels in A-B-A deltas, the count term
doesn't, so the display resolution sets the detection limit (see `detection_limit_ma`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Reading:
    v: float
    i_ma: float
    i_std_ma: float
    n: int
    t0: float
    t1: float

    @property
    def p_mw(self):
        return self.v * self.i_ma


class ManualMeter:
    name = "manual (KWS-2303C)"

    def __init__(self, mcfg: dict):
        self.n = mcfg.get("readings_per_point", 3)
        self.gap = mcfg.get("seconds_between_readings", 5)
        self.res_ma = mcfg.get("current_resolution_ma", 1.0)
        self.counts = mcfg.get("accuracy_counts", 5)

    def read(self, label: str) -> Reading:
        print(f"\n  >>> METER [{label}]  Check the curve page is flat, then enter {self.n} readings "
              f"({self.gap}s apart) as 'volts amps', e.g. '5.02 0.0153'. 'r' = restart this point.")
        vals, t0 = [], time.time()
        while len(vals) < self.n:
            s = input(f"      reading {len(vals) + 1}/{self.n}: ").strip().lower()
            if s == "r":
                vals = []
                continue
            try:
                v, a = (float(x) for x in s.replace(",", " ").split()[:2])
                if not (3.5 < v < 30 and 0 <= a < 12):
                    raise ValueError
                vals.append((v, a * 1000))
            except ValueError:
                print("      ?? expected 'volts amps' within the meter's range")
        arr = np.array(vals)
        return Reading(float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 1].std(ddof=1)) if len(arr) > 1 else 0.0,
                       len(arr), t0, time.time())

    def detection_limit_ma(self, scatter_ma: float = 0.0) -> float:
        """Smallest A-B-A delta worth believing: quantization + baseline scatter, 2-sigma."""
        q = self.res_ma / np.sqrt(12)
        sig = np.sqrt(q ** 2 + scatter_ma ** 2) / np.sqrt(self.n)
        return float(2 * np.sqrt(1.5) * sig)          # delta of B vs mean of two A's


class SimMeter(ManualMeter):
    """Reads the simulated board current, quantized like the real display."""
    name = "simulated KWS-2303C"

    def __init__(self, mcfg: dict, rig):
        super().__init__(mcfg)
        self.rig = rig

    def read(self, label: str) -> Reading:
        rng = self.rig.rng
        vals = []
        for _ in range(self.n):
            i = self.rig.board_current_ma() + rng.normal(0, 0.15) + self.rig.drift_ma()
            v = 5.05 - 0.02 * i / 100
            vals.append((round(v, 2), round(i / self.res_ma) * self.res_ma))
        arr = np.array(vals)
        return Reading(float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 1].std(ddof=1)), self.n, 0, 0)


def make_meter(mcfg: dict, rig, sim: bool):
    return SimMeter(mcfg, rig) if sim else ManualMeter(mcfg)
