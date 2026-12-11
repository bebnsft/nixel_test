"""NYX1-512 register map and command helpers (datasheet v1.5).

Pure data + encoders, no I/O. Everything register-level in the suite goes through here so a
datasheet revision only needs edits in one file.
"""
from __future__ import annotations

# ---------------------------------------------------------------- SPI command words
OP_NOP, OP_SOFT_RST, OP_SOFT_CMD, OP_READ, OP_WRITE = 0x00, 0x01, 0x02, 0x40, 0xC0


def word(op: int, addr: int = 0, data: int = 0) -> int:
    return ((op & 0xFF) << 24) | ((addr & 0xFF) << 16) | (data & 0xFFFF)


def wr(addr: int, data: int) -> int:
    return word(OP_WRITE, addr, data)


def rd(addr: int) -> int:
    return word(OP_READ, addr)


# Start sequences, verbatim from the datasheet ("Initiate Start Sequence").
START_NORMAL = [0x00000000, 0xC0000010, 0x02000F00, 0xC036000F, 0xC05D00FF, 0, 0, 0]
START_FIXED_PATTERN = [0x00000000, 0xC0000010, 0xC03AF924, 0x02000F00, 0xC05D00FF, 0, 0, 0]   # outputs 0x2301
START_INCREMENTING = [0x00000000, 0xC0000010, 0xC03AF249, 0x02000F00, 0xC05D00FF, 0, 0, 0]
FIXED_PATTERN_VALUE = 0x2301          # spi_scan_data default

# ---------------------------------------------------------------- register addresses
BGVREF, IREFDAC = 0x00, 0x01
VDAC = {i: 0x02 + i for i in range(11)}            # d_vdac0..10 -> 0x02..0x0C
IDAC = {i: 0x0D + i for i in range(12)}            # d_idac0..11 -> 0x0D..0x18
TEST, RAMP, ELTEST, ELREF, ELBUS, ELIMP = 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E
S_SW_LFP, S_SW_SPIKE, S_LNA_LFP, S_LNA_SPIKE = 0x1F, 0x20, 0x21, 0x22
PD = list(range(0x23, 0x33))                       # 16 regs, 1 = power down
S_CMP, N_START_ADC, N_STOP_ADC, ADC_RST = 0x33, 0x34, 0x35, 0x36
SEL_PANEL, SEL_TEST, ENABLE_OE_SER, MODE_SELECT_HS = 0x37, 0x38, 0x39, 0x3A
SCAN_WINDOW = [0x3C, 0x3D, 0x3E, 0x3F]
SPI_SCAN_DATA, ENABLE_ADC_TIMING = 0x44, 0x45
LINE_TIME = [0x59, 0x5A, 0x5B, 0x5C]
SCRATCH = list(range(0x60, 0x66))                  # "can be used for SPI R/W testing"
ALL_REGS = list(range(0x00, 0x66))

VTEST, VREF_TEST, VIMP = VDAC[7], VDAC[8], VDAC[6]
DAC_UV_PER_CODE = 540.0
DAC_CODE_MIN, DAC_CODE_MAX = 371, 3703             # output buffer clips outside 0.2–2.0 V

DEFAULTS = {BGVREF: 0x0000, IREFDAC: 0x0840,
            **{VDAC[i]: 0x0908 for i in range(11)}, VDAC[4]: 0x073A, VDAC[6]: 0x0172, VDAC[7]: 0x0172, VDAC[8]: 0x0172,
            **{IDAC[i]: v for i, v in zip(range(12), [0x10, 0x10, 0x10, 0x20, 0x20, 0x20] + [0x50] * 6)},
            TEST: 0x0000, RAMP: 0x0006, ELTEST: 0x0000, ELREF: 0xCCCC, ELBUS: 0x0000, ELIMP: 0x0000,
            S_SW_LFP: 0x1080, S_SW_SPIKE: 0x1080, S_LNA_LFP: 0x0010, S_LNA_SPIKE: 0x0010,
            **{a: 0xFFFF for a in PD}, S_CMP: 0xAAAA, N_START_ADC: 0x00FA, N_STOP_ADC: 0x1324, ADC_RST: 0x0000,
            SEL_PANEL: 0x0011, SEL_TEST: 0x7000, ENABLE_OE_SER: 0x0FFF, MODE_SELECT_HS: 0xF000,
            SPI_SCAN_DATA: 0x2301, ENABLE_ADC_TIMING: 0x00FF}

# ---------------------------------------------------------------- field encoders
# LNA input switch codes. NOTE: ela<0>/ela<1> codes are swapped between the + and - sides.
SPE = {"highz": 0b00000, "sub": 0b00001, "ela1": 0b00010, "ela0": 0b00100, "elr_glb": 0b01000, "elt_glb1": 0b10000}
SNE = {"highz": 0b00000, "sub": 0b00001, "ela0": 0b00010, "ela1": 0b00100, "elr_glb": 0b01000, "elt_glb0": 0b10000}
ELSRC = {"highz": 0b0000, "internal": 0b0011, "external": 0b1100}     # d_eltest / d_elref per panel

GAIN_CAP_VV = [6.8e-12 / (34e-15 * (k + 1)) for k in range(16)]      # 200, 100, 66.7 ... 12.5 V/V
HP_CODES = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80]           # one-hot, high -> low corner
LP_CODES = [0x0, 0x1, 0x3, 0x7, 0xF]                                  # thermometer, high -> low corner
ADC_MODES = {0: (10, 32000, 40e6), 1: (12, 16000, 80e6), 2: (12, 32000, 160e6), 3: (14, 8000, 160e6), 4: (16, 2000, 160e6)}


def s_sw(spe: str, sne: str, simp: int = 0) -> int:
    return (SPE[spe] << 11) | (SNE[sne] << 6) | (simp & 0x3F)


def s_lna(lp: int, hp: int, gain_cap: int) -> int:
    assert lp in LP_CODES and (hp in HP_CODES or hp == 0) and 0 <= gain_cap <= 15
    return (lp << 12) | (hp << 4) | gain_cap


def decode_s_lna(v: int) -> dict:
    return {"lp": (v >> 12) & 0xF, "hp": (v >> 4) & 0xFF, "gain_cap": v & 0xF, "gain_vv": GAIN_CAP_VV[v & 0xF]}


def per_panel(code4: int) -> int:
    return sum((code4 & 0xF) << (4 * p) for p in range(4))


# Datasheet v1.5 p.36 "validated gain/bandwidth configurations": (HP Hz, LP Hz, lp, hp, gain_cap, effective V/V).
# The firmware picks lp/hp/gain_cap from the requested (HP, LP) pair alone and ignores the Synapse gain field
# (confirmed on firmware 3164583911, 2026-12-10), so the corner pair IS the gain setting. Nominal gain = GAIN_CAP_VV[gc].
VALIDATED_PAIRS = [
    (457, 13489, 0x0, 0x01, 0, 138), (154, 13489, 0x0, 0x04, 0, 179), (92, 13489, 0x0, 0x10, 0, 200),
    (57, 13489, 0x0, 0x80, 0, 200), (57, 4365, 0x1, 0x80, 0, 201), (66, 13489, 0x0, 0x40, 0, 198),
    (29, 25700, 0x0, 0x40, 1, 102), (33, 25700, 0x0, 0x80, 1, 102), (33, 13489, 0x1, 0x80, 1, 102),
    (4, 25700, 0xF, 0x80, 1, 102), (19, 20400, 0xF, 0x80, 2, 67), (12, 20400, 0xF, 0x80, 4, 40),
    (7, 20400, 0xF, 0x80, 7, 23), (4, 20400, 0xF, 0x80, 15, 13),
]


def pair_gain(low_hz: float, high_hz: float) -> float | None:
    """Nominal gain (V/V) the firmware applies for a corner pair, or None if the pair isn't in the table."""
    for lo, hi, _lp, _hp, gc, _eff in VALIDATED_PAIRS:
        if abs(lo - low_hz) < 0.5 and abs(hi - high_hz) < 0.5:
            return round(GAIN_CAP_VV[gc], 2)
    return None


def nearest_gain_cap(gain_vv: float) -> int:
    return min(range(16), key=lambda k: abs(GAIN_CAP_VV[k] - gain_vv))


# ---------------------------------------------------------------- composite operations
def chip_off_writes(current: dict | None = None) -> list[tuple[int, int, str]]:
    """Ordered (addr, value, label) to power everything down while the host keeps clocking.
    `current` = register snapshot (for keep-value fields); falls back to datasheet defaults."""
    cur = {**DEFAULTS, **(current or {})}
    out = [(ENABLE_OE_SER, 0x0000, "serializers"),
           (ENABLE_ADC_TIMING, 0x0000, "adc timing"),
           (ADC_RST, 0x0000, "adc reset"),
           *[(a, 0xFFFF, "nixels") for a in PD],
           (RAMP, cur[RAMP] | 0x0010, "ramp"),
           (TEST, 0x0000, "test mux"), (ELTEST, 0x0000, "test mux"), (ELBUS, 0x0000, "test mux"), (ELIMP, 0x0000, "test mux"),
           (SEL_TEST, cur[SEL_TEST] & ~0x7000 & 0xFFFF, "digtest outs"),
           *[(IDAC[i], (cur[IDAC[i]] & 0x7F) | 0x80, "idacs") for i in range(12)],
           *[(VDAC[i], (cur[VDAC[i]] & 0x0FFF) | 0x1000, "vdacs") for i in range(11)],
           (IREFDAC, cur[IREFDAC] | 0x8000, "iref"),
           (BGVREF, (cur[BGVREF] & ~0x0010 | 0x0008) & 0xFFFF, "bandgap")]
    return out


# Ladder: restore blocks from a snapshot in this order (dependencies first).
LADDER = [("bandgap+iref", [BGVREF, IREFDAC]),
          ("dacs", [*VDAC.values(), *IDAC.values()]),
          ("ramp", [RAMP]),
          ("nixels", [S_SW_LFP, S_SW_SPIKE, S_LNA_LFP, S_LNA_SPIKE, *PD]),
          ("adc", [ENABLE_ADC_TIMING, ADC_RST]),
          ("serializers", [ENABLE_OE_SER])]


def internal_short_writes(mode: str = "sub") -> list[tuple[int, int]]:
    """Both LNA inputs of every nixel tied to the same node, so the differential input is zero."""
    if mode == "sub":
        v = s_sw("sub", "sub")
    elif mode == "same_electrode":
        v = s_sw("ela1", "ela1")
    else:
        raise ValueError(mode)
    return [(S_SW_LFP, v), (S_SW_SPIKE, v)]


def test_signal_routing_writes(base_code: int = 0x0908) -> list[tuple[int, int]]:
    """Route vDAC7 (vtest) / vDAC8 (vref_test) onto every panel's test bus and into every LNA:
    differential input = vtest - vref_test, stepped by rewriting vDAC7."""
    return [(VTEST, base_code), (VREF_TEST, base_code),
            (ELTEST, per_panel(ELSRC["internal"])),
            (S_SW_LFP, s_sw("elt_glb1", "elt_glb0")), (S_SW_SPIKE, s_sw("elt_glb1", "elt_glb0"))]
