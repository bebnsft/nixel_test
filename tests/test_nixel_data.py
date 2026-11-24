"""Tests for nixel_data: schema, recordings (incl. Science-writer compatibility), analyses, store.  Run: pytest -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nixel.layout import Layout
from nixel_data import Recording, Session, load, query, validate
from nixel_data.analysis import impedance, noise, power, throughput


def make_rec(n=32000, ch=8, fs=16000.0, sigma_codes=10.0, lsb_uv=0.5, seed=0, pingpong=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, sigma_codes, (n, ch))
    x[0::2] += pingpong
    return Recording(data=np.round(x).astype(np.int32), fs=fs, electrode_ids=np.arange(ch) * 2, channel_ids=np.arange(ch),
                     reference_ids=np.arange(ch) * 2 + 1, seq=np.arange(1, n + 1, dtype=np.uint64),
                     ts_ns=(np.arange(n) * 1e9 / fs).astype(np.uint64), lsb_uv=lsb_uv, lsb_source="device",
                     meta={"test": "unit"})


# ---------------- schema
def test_schema_rejects_unknown_and_types_columns():
    rows = [{"session_id": "s", "run_id": "r", "test": "noise", "channel": 0, "vrms_full_uv": 1.0}]
    df = validate("noise_channel", rows)
    assert str(df["channel"].dtype) == "Int64" and "vrms_lfp_uv" in df
    with pytest.raises(ValueError):
        validate("noise_channel", [{**rows[0], "vrms_ful_uv": 1.0}])           # typo -> error
    with pytest.raises(ValueError):
        validate("noise_channel", [{"session_id": "s", "run_id": "r", "test": "noise", "channel": 0}])


# ---------------- recordings
def test_recording_roundtrip(tmp_path):
    r = make_rec()
    r.meta["input_condition"] = "internal_short"
    p = r.write(tmp_path / "a.h5")
    r2 = Recording.read(p)
    assert np.array_equal(r.data, r2.data) and r2.fs == r.fs and r2.lsb_uv == r.lsb_uv
    assert np.array_equal(r2.reference_ids, r.reference_ids) and r2.meta["input_condition"] == "internal_short"
    part = Recording.read(p, frames=slice(100, 200))
    assert part.data.shape == (100, 8) and np.array_equal(part.data, r.data[100:200])


def test_reads_file_from_science_writer(tmp_path):
    syn = pytest.importorskip("synapse.cli.streaming")
    from synapse.api.datatype_pb2 import BroadbandFrame
    from synapse.utils.electrode_ids import ElectrodeRowIds

    w = syn.BroadbandFrameWriter(str(tmp_path))
    w.set_attributes(sample_rate_hz=30000.0, broadband_lsb_uv=0.195,
                     electrode_rows=ElectrodeRowIds(ids=[10, 11, 12], channel_ids=[0, 1, 2], types=[0] * 3, source="electrode_map", warnings=[]))
    w.start()
    for i in range(500):
        w.put(BroadbandFrame(timestamp_ns=i * 33333, sequence_number=i + 1, frame_data=[i, -i, 7], sample_rate_hz=30000))
    w.stop()
    r = Recording.read(next(tmp_path.glob("*.h5")))
    assert r.data.shape == (500, 3) and list(r.electrode_ids) == [10, 11, 12] and r.lsb_uv == pytest.approx(0.195)
    assert list(r.data[5]) == [5, -5, 7]


def test_nwb_export(tmp_path):
    pytest.importorskip("pynwb")
    from pynwb import NWBHDF5IO

    from nixel_data.nwb import to_nwb

    r = make_rec(n=2000, ch=4)
    p = to_nwb(r, tmp_path / "x.nwb", layout=Layout())
    with NWBHDF5IO(str(p), "r") as io:
        f = io.read()
        es = f.acquisition["ElectricalSeries"]
        assert es.data.shape == (2000, 4) and es.conversion == pytest.approx(0.5e-6)
        assert list(f.electrodes["reference_id"][:]) == [1, 3, 5, 7]


# ---------------- analyses
def test_noise_recovers_known_rms_and_removes_pingpong():
    r = make_rec(sigma_codes=10.0, lsb_uv=0.5, pingpong=40.0)
    cpv, src = noise.codes_per_v_from(r)
    rows, _ = noise.noise_rows(r, cpv, band_hz=(None, None), bands={"full": (1, None)})
    # white noise 10 codes rms * 0.5 uV = 5 uV over 0..fs/2; band excludes edges (1 Hz .. 0.95 Nyquist)
    v = np.array([x["vrms_full_uv"] for x in rows])
    assert np.allclose(v, 5.0 * np.sqrt(0.95), rtol=0.05)
    assert np.allclose([x["pingpong_codes"] for x in rows], 20.0, atol=0.5)
    assert src == "device"


def test_throughput_counts_gaps():
    seq = np.r_[1:101, 105:201]
    s = throughput.seq_stats(seq, seq * 1000, None, 8, 1e6)
    assert s["missing"] == 4 and s["gap_events"] == 1 and s["loss_frac"] == pytest.approx(4 / 200)
    p = throughput.pattern_check(np.full((50, 4), 0x2301), np.arange(50), "fixed", 16)
    assert p["sample_errors"] == 0 and p["pattern_value"] == 0x2301


def test_impedance_flags_dry_and_wet():
    lay = Layout()
    meas = []
    for e in lay.panel_ids(0):
        mag = 2e3 if e in (10, 11) else (5e7 if e == 20 else 1.5e5)
        meas.append({"electrode_id": e, "magnitude_ohm": mag, "phase_deg": -60.0, "ok": True})
    wet = {s["electrode_id"]: s["flags"] for s in impedance.summarize(meas, lay, "PBS")}
    assert wet[10] == "short (pair)" and wet[20] == "open" and wet[30] == ""
    dry = {s["electrode_id"]: s["flags"] for s in impedance.summarize(meas, lay, "dry")}
    assert dry[20] == "" and dry[30].startswith("leaky")


def test_power_aba_and_rails():
    rd = lambda k, i, p=None, v=None: {"kind": k, "i_ma": i, "i_std_ma": 0.1, "n": 3, "param": p, "value": v}
    d = power.aba_deltas([rd("A", 50), rd("B", 54, "high_cutoff_hz", "1450"), rd("A", 50.4), rd("B", 60, "mode", "32000,12"), rd("A", 50.2)], 0.5)
    assert d[0]["delta_ma"] == pytest.approx(3.8) and d[0]["chip_p_mw"] == pytest.approx(9.5)
    assert d[1]["chip_p_lo_mw"] < d[1]["chip_p_mw"] < d[1]["chip_p_hi_mw"]


# ---------------- store
def test_session_store_roundtrip(tmp_path):
    s = Session.create(tmp_path, {"serial": "X1"}, {}, {"a": 1}, operator="t")
    run = s.new_run("noise")
    rid = run.save_recording(make_rec(n=1000, ch=2), "baseline")
    run.add("noise_channel", [{"channel": 0, "vrms_full_uv": 4.0, "recording_id": rid}, {"channel": 1, "vrms_full_uv": 6.0}])
    run.finish()
    df = load(tmp_path, "noise_channel")
    assert len(df) == 2 and set(df["run_id"]) == {"noise-01"}
    q = query(tmp_path, "SELECT median(vrms_full_uv) AS m FROM noise_channel")
    assert q["m"][0] == pytest.approx(5.0)
    assert len(load(tmp_path, "recordings")) == 1
    assert isinstance(load(tmp_path, "impedance_electrode"), pd.DataFrame)
