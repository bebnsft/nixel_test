"""Electrode geometry of the NYX1-512 (datasheet "Electrode Input Arrangement").

Per panel: 128 electrodes on a 6-column x 22-row grid. The bottom two rows hold R1/R2 (row 0) and
T1/T2 (row 1) in the middle two columns. Each nixel = one even/odd electrode pair. Local electrodes
0-7 (nixels 0-3) are the LFP nixels. Panels sit side by side: 24 columns x 22 rows in total.

Global electrode id = id_offset + panel*128 + local. Check this against the SciFi's numbering in the
probe step and set layout.id_offset / layout.panel_order in config.yaml if it differs.
"""
from __future__ import annotations

import numpy as np

N_PANELS, PER_PANEL, COLS, ROWS = 4, 128, 6, 22


def local_to_rc(local: int) -> tuple[int, int]:
    if local < 8:
        row = local // 4
        c = local % 4
        return row, (c if c < 2 else c + 2)
    k = local - 8
    return 2 + k // COLS, k % COLS


def special_positions() -> dict[str, tuple[int, int]]:
    return {"R1": (0, 2), "R2": (0, 3), "T1": (1, 2), "T2": (1, 3)}


class Layout:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.offset = cfg.get("id_offset", 0)
        self.panel_order = cfg.get("panel_order", [0, 1, 2, 3])

    def electrode_id(self, panel: int, local: int) -> int:
        return self.offset + panel * PER_PANEL + local

    def split(self, eid: int) -> tuple[int, int]:
        k = eid - self.offset
        return k // PER_PANEL, k % PER_PANEL

    def all_ids(self) -> list[int]:
        return [self.electrode_id(p, l) for p in range(N_PANELS) for l in range(PER_PANEL)]

    def panel_ids(self, panel: int) -> list[int]:
        return [self.electrode_id(panel, l) for l in range(PER_PANEL)]

    def nixel_of(self, eid: int) -> int:
        p, l = self.split(eid)
        return p * 64 + l // 2

    def rc_of(self, eid: int) -> tuple[int, int, int]:
        """(panel, row, col) of an electrode on its panel's grid."""
        p, l = self.split(eid)
        return (p, *local_to_rc(l))

    def is_lfp(self, eid: int) -> bool:
        return self.split(eid)[1] < 8

    def pairs(self) -> list[tuple[int, int]]:
        """(even, odd) electrode ids per nixel, in nixel order."""
        return [(self.electrode_id(p, 2 * n), self.electrode_id(p, 2 * n + 1)) for p in range(N_PANELS) for n in range(64)]

    def grid(self, values: dict[int, float]) -> np.ndarray:
        """ROWS x (4*COLS) array (row 0 at the bottom) with NaN where there is no electrode."""
        g = np.full((ROWS, N_PANELS * COLS), np.nan)
        for eid, v in values.items():
            p, l = self.split(eid)
            if 0 <= p < N_PANELS:
                r, c = local_to_rc(l)
                g[r, self.panel_order.index(p) * COLS + c] = v
        return g
