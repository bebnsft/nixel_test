"""Everything we can get out of the SciFi firmware self-test (Nixel512Peripheral), per nixel / electrode.

The self-test is the only way to reach some on-chip conditions without register access:
  Register Default Test                           pass/fail (SPI control path)
  Deserializer Sync Test                          shift setting per panel (high-speed data path timing)
  ADC Calibration Test                            ADC LSB per nixel, µV
  On Chip Inputs Grounded Noise Measurement Test  amplifier noise per nixel, µVrms (LNA inputs -> substrate)
  Ref Electrode Grounded PBS Noise ...            per electrode, µVrms. Our arrays are always DRY, so this is
                                                  floating-input pickup/leakage, not electrode noise in saline
  Sine Wave Measurement Test                      on-chip sine amplitude per nixel, µVrms -> relative gain

Assumptions: per-nixel data are in nixel order (panel*64 + nixel), per-electrode data in electrode-id order.
The firmware picks gain/bandwidth for each test and does not report them; values are rounded to 1 µV.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from .report import heatmap, md_table

T_REG, T_DESER, T_ADC = "Register Default Test", "Deserializer Sync Test", "ADC Calibration Test"
T_GND, T_PBS, T_SINE = ("On Chip Inputs Grounded Noise Measurement Test",
                        "Ref Electrode Grounded PBS Noise Measurement Test", "Sine Wave Measurement Test")
PER_NIXEL = {T_ADC: "adc_lsb_uv", T_GND: "gnd_noise_uvrms", T_SINE: "sine_uvrms"}


def _tests(st: dict) -> dict:
    return {t.get("name"): t for t in (st or {}).get("tests", [])}


def _robust_z(v: np.ndarray) -> np.ndarray:
    med = np.nanmedian(v)
    mad = np.nanmedian(np.abs(v - med))
    return (v - med) / (1.4826 * mad if mad > 0 else max(abs(med) * 0.01, 1e-9))


def load_reference(ref_path) -> dict | None:
    if not ref_path:
        return None
    p = Path(ref_path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parents[1] / p
    return json.loads(p.read_text()) if p.exists() else None


def nixel_rows(st: dict, layout, ref: dict | None = None, sine_tol: float = 0.2) -> list[dict]:
    """One row per nixel with every per-nixel / per-electrode self-test value (NaN where missing)."""
    t, tr = _tests(st), _tests(ref) if ref else {}
    pairs = layout.pairs()
    rows = [{"nixel": n, "panel": n // 64, "electrode_even": e0, "electrode_odd": e1, "is_lfp": layout.is_lfp(e0)}
            for n, (e0, e1) in enumerate(pairs)]

    def arr(tests, name, n):
        d = (tests.get(name) or {}).get("data") or []
        return np.asarray(d, float) if len(d) == n else None

    for name, col in PER_NIXEL.items():
        v, r = arr(t, name, len(rows)), arr(tr, name, len(rows))
        for i, row in enumerate(rows):
            row[col] = float(v[i]) if v is not None else np.nan
            if r is not None and v is not None:
                row[f"{col}_vs_ref"] = float(v[i] / r[i]) if r[i] else np.nan
    sine = np.array([r["sine_uvrms"] for r in rows])
    rel = sine / np.nanmedian(sine) if np.isfinite(sine).any() else sine
    for row, g in zip(rows, rel):
        row["sine_rel_gain"] = float(g)
        row["sine_gain_flag"] = ("" if not np.isfinite(g) else "no signal" if g < 0.1 else
                                 "low" if g < 1 - sine_tol else "high" if g > 1 + sine_tol else "")
    pbs = arr(t, T_PBS, 2 * len(rows))
    by_id = {}
    if pbs is not None:
        ids = layout.all_ids()
        by_id = dict(zip(ids, pbs))
    for row in rows:
        row["pbs_even_uvrms"] = float(by_id.get(row["electrode_even"], np.nan))
        row["pbs_odd_uvrms"] = float(by_id.get(row["electrode_odd"], np.nan))
    for col in ("adc_lsb_uv", "gnd_noise_uvrms"):
        z = _robust_z(np.array([r[col] for r in rows]))
        for row, zz in zip(rows, z):
            row[f"{col}_z"] = float(zz)
    return rows


def deserializer_shifts(st: dict) -> dict:
    rep = (_tests(st).get(T_DESER) or {}).get("report") or ""
    return {int(p): s for p, s in re.findall(r"panel (\d+) with shift setting (0x[0-9A-Fa-f]+)", rep)}


def write(out: Path, st: dict, layout, ref: dict | None = None, z_limit: float = 4.0, sine_tol: float = 0.2,
          ref_ratio: float = 2.0) -> tuple[list[str], dict]:
    """Write self_test_nixels.csv, maps and self_test.md into `out`. Returns (summary lines for logs, key numbers)."""
    tests = _tests(st)
    if not tests:
        return ["self-test: no results to report"], {}
    rows = nixel_rows(st, layout, ref, sine_tol)
    with open(out / "self_test_nixels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def per_electrode(col):
        d = {}
        for r in rows:
            d[r["electrode_even"]] = d[r["electrode_odd"]] = r[col]
        return d

    have = {c: np.isfinite([r[c] for r in rows]).any() for c in ("adc_lsb_uv", "gnd_noise_uvrms", "sine_uvrms", "pbs_even_uvrms")}
    flags = {
        "adc": [r for r in rows if abs(r["adc_lsb_uv_z"]) > z_limit],
        # values are whole µV (mostly 5-6), so z alone flags 7 µV: also require >= 1.5x the median
        "gnd": [r for r in rows if r["gnd_noise_uvrms_z"] > z_limit
                and r["gnd_noise_uvrms"] >= 1.5 * np.nanmedian([x["gnd_noise_uvrms"] for x in rows])],
        "sine": [r for r in rows if r["sine_gain_flag"]],
    }
    if have["adc_lsb_uv"]:
        heatmap(layout, per_electrode("adc_lsb_uv"), out / "self_test_adc_lsb_map.png", "Self-test: ADC LSB per nixel", "µV",
                flags=[r["electrode_even"] for r in flags["adc"]])
    if have["gnd_noise_uvrms"]:
        heatmap(layout, per_electrode("gnd_noise_uvrms"), out / "self_test_amp_noise_map.png",
                "Self-test: amplifier noise (inputs grounded on-chip)", "µVrms", flags=[r["electrode_even"] for r in flags["gnd"]])
    if have["sine_uvrms"]:
        heatmap(layout, per_electrode("sine_rel_gain"), out / "self_test_sine_gain_map.png",
                "Self-test: relative gain (on-chip sine / median)", "x median", vmin=1 - 2 * sine_tol, vmax=1 + 2 * sine_tol,
                flags=[r["electrode_even"] for r in flags["sine"]])
    if have["pbs_even_uvrms"]:
        pe = {}
        for r in rows:
            pe[r["electrode_even"]], pe[r["electrode_odd"]] = r["pbs_even_uvrms"], r["pbs_odd_uvrms"]
        heatmap(layout, pe, out / "self_test_floating_pickup_map.png",
                "Self-test 'PBS noise' on a DRY array = floating-input pickup", "µVrms (log10)", log10=True)

    def stats(col):
        v = np.array([r[col] for r in rows], float)
        v = v[np.isfinite(v)]
        return {} if not v.size else {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)),
                                       "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())}

    table = []
    for label, col, unit in (("ADC LSB", "adc_lsb_uv", "µV"), ("amplifier noise (grounded)", "gnd_noise_uvrms", "µVrms"),
                             ("sine amplitude", "sine_uvrms", "µVrms"), ("relative gain (sine)", "sine_rel_gain", "x"),
                             ("floating pickup, even electrodes", "pbs_even_uvrms", "µVrms"),
                             ("floating pickup, odd electrodes", "pbs_odd_uvrms", "µVrms")):
        s = stats(col)
        if s:
            table.append({"quantity": label, "unit": unit, **{k: round(v, 3) for k, v in s.items()}})

    ref_rows, ref_drift = [], []
    if ref:
        for col in PER_NIXEL.values():
            k = f"{col}_vs_ref"
            v = np.array([r.get(k, np.nan) for r in rows], float)
            if np.isfinite(v).any():
                off = [r for r in rows if np.isfinite(r.get(k, np.nan)) and not (1 / ref_ratio <= r[k] <= ref_ratio)]
                ref_rows.append({"quantity": col, "median ratio": round(float(np.nanmedian(v)), 3),
                                 "p5": round(float(np.nanpercentile(v, 5)), 3), "p95": round(float(np.nanpercentile(v, 95)), 3),
                                 f"nixels off >{ref_ratio:g}x": len(off)})
                ref_drift += [{"nixel": r["nixel"], "quantity": col, "ratio": round(r[k], 2)} for r in off]

    shifts = deserializer_shifts(st)
    status = [{"test": n, "passed": t.get("passed"), "report": (t.get("report") or "").replace("\n", " ")[:160]}
              for n, t in tests.items()]
    md = ["# SciFi self-test, per nixel", "",
          "From the firmware self-test (run before configure on a freshly booted SciFi). The firmware chooses gain and "
          "bandwidth for each test and doesn't report them; values are rounded to 1 µV. The array is **dry**, so the "
          "'PBS noise' test measures floating-input pickup.", "",
          md_table(status, ["test", "passed", "report"]), "",
          f"Deserializer shift per panel: {shifts or 'not reported'}", "",
          "## Per-nixel statistics", "", md_table(table, list(table[0]) if table else []), "",
          f"## Flags (robust z > {z_limit:g}; relative gain outside ±{sine_tol:.0%})", "",
          f"- ADC LSB outliers: {len(flags['adc'])} {[r['nixel'] for r in flags['adc']][:40]}",
          f"- amplifier-noise outliers (also >= 1.5x median): {len(flags['gnd'])} "
          f"{[(r['nixel'], r['gnd_noise_uvrms']) for r in flags['gnd']][:40]}",
          f"- relative gain outside ±{sine_tol:.0%}: {len(flags['sine'])} "
          f"{[(r['nixel'], round(r['sine_rel_gain'], 2), r['sine_gain_flag']) for r in flags['sine']][:40]}", ""]
    if ref_rows:
        md += ["## Against the reference self-test", "", md_table(ref_rows, list(ref_rows[0])), "",
               md_table(ref_drift[:40], ["nixel", "quantity", "ratio"]) if ref_drift else "No nixel off by more than "
               f"{ref_ratio:g}x.", ""]
    md += ["Data: `self_test_nixels.csv` · maps: `self_test_*_map.png` · raw: `self_test.json`"]
    (out / "self_test.md").write_text("\n".join(md) + "\n")

    key = {"adc_lsb_median_uv": stats("adc_lsb_uv").get("median"), "amp_noise_median_uvrms": stats("gnd_noise_uvrms").get("median"),
           "sine_gain_outliers": len(flags["sine"]), "sine_no_signal": sum(r["sine_gain_flag"] == "no signal" for r in flags["sine"]), "amp_noise_outliers": len(flags["gnd"]), "adc_outliers": len(flags["adc"]),
           "ref_drift_nixels": len({d["nixel"] for d in ref_drift}), "deserializer_shifts": shifts}
    if key["adc_lsb_median_uv"] is None and key["amp_noise_median_uvrms"] is None:
        return ["      per nixel: self-test returned no per-nixel data (e.g. simulator)  -> self_test.md"], key
    log = [f"      per nixel: ADC LSB median {key['adc_lsb_median_uv']} µV ({key['adc_outliers']} outliers) · amp noise median "
           f"{key['amp_noise_median_uvrms']} µVrms ({key['amp_noise_outliers']} outliers) · relative gain outside ±{sine_tol:.0%}: "
           f"{key['sine_gain_outliers']} ({key['sine_no_signal']} with no signal)" + (f" · nixels off >{ref_ratio:g}x vs reference: {key['ref_drift_nixels']}" if ref else "")
           + "  -> self_test.md"]
    return log, key
