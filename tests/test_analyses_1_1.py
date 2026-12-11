"""Tests for the 1.1 analyses and the streaming backend, on synthetic data with known answers.  Run: pytest -q"""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
from scipy import signal

from nixel.layout import Layout
from nixel.rig import Capture
from nixel_data import Recording, validate
from nixel_data.analysis import correlation as co
from nixel_data.analysis import freqresp as fr
from nixel_data.analysis import linearity as lin
from nixel_data.analysis import offsets as off
from nixel_data.analysis import spectrum as sp
from nixel_data.stream import FileSink, Link, NullSink, Streamer

FS = 16000.0


def rec_from(x, fs=FS, eids=None):
    n, ch = x.shape
    eids = np.arange(ch) * 2 if eids is None else np.asarray(eids)
    return Recording(data=np.round(x).astype(np.int32), fs=fs, electrode_ids=eids, channel_ids=np.arange(ch),
                     reference_ids=eids + 1, seq=np.arange(1, n + 1, dtype=np.uint64),
                     ts_ns=(np.arange(n) * 1e9 / fs).astype(np.uint64))


# ---------------- linearity
def test_linearity_fit_finds_compression_and_ignores_clipped():
    x = np.array([100, 300, 1000, 2000, 4000, 6000, 9000.0])       # µV
    y = 0.5 * x - 1e-5 * x ** 2                                      # compresses ~12 % at the top, codes (FS = 4096)
    clipped = [False] * 6 + [True]
    f = lin.fit_channel(x, y, clipped, bits=12)
    assert f["n_levels"] == 6 and -15 < f["compression_pct"] < -5 and f["inl_pct_fs"] > 0.5
    assert lin.fit_channel(x, 0.5 * x, clipped, bits=12)["inl_pct_fs"] < 1e-6


def test_plan_levels_distinct_and_within_dac_range():
    lv = lin.plan_levels([0.01, 0.02, 0.5, 1.3], gain_vv=200, bits=12, adc_fs_v=1.6, base_code=0x908)
    steps = [s for _, s in lv]
    assert len(steps) == len(set(steps)) and min(steps) >= 1 and max(steps) <= 3703 - 0x908


# ---------------- frequency response
def _sq_rec(f_hp=10.0, f_lp=2000.0, half=0.1, seconds=2.0, ch=4, amp=500.0, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    u = amp * (((np.arange(n) / FS) // half) % 2)
    sos = signal.butter(2, f_lp, "low", fs=FS, output="sos")
    b, a = signal.butter(1, f_hp, "high", fs=FS)
    x = np.column_stack([signal.lfilter(b, a, signal.sosfilt(sos, u)) + rng.normal(0, noise, n) for _ in range(ch)])
    return rec_from(x + 50)


def test_step_method_recovers_hp_and_lp():
    r = _sq_rec()
    sr = fr.step_response(r, 0.1)
    assert sr["ok"] and sr["n_edges"] >= 10
    _, f_hp, r2 = fr.hp_from_step(sr, 2000)
    assert np.median(f_hp) == pytest.approx(10, rel=0.05) and np.median(r2) > 0.99
    f, H = fr.h_from_step(sr)
    assert np.median(fr.lp_from_h(f, H, 30)) == pytest.approx(2000, rel=0.08)


def test_noise_method_recovers_lp_corner():
    rng = np.random.default_rng(1)
    sos = signal.butter(2, 1500, "low", fs=8 * FS, output="sos")    # 'analog' filter, then sampled without anti-aliasing
    x = signal.sosfilt(sos, rng.normal(0, 30, (24 * int(FS), 6)), axis=0)[::8]
    fc, n, med = fr.lp_from_noise(rec_from(x), None, 2.0)
    assert np.nanmedian(fc) == pytest.approx(1500, rel=0.08) and med[4] == 2


# ---------------- correlation / crosstalk
def test_common_mode_share_and_crosstalk_coupling():
    rng = np.random.default_rng(2)
    n, ch = 4 * int(FS), 32
    cm = rng.normal(0, 1, n)
    x = rng.normal(0, 3, (n, ch)) + cm[:, None]                       # share = 1 / (9 + 1) = 0.1
    s, rows, R, used = co.correlation(rec_from(x * 20), (1, None), Layout())
    assert s["cm_var_frac"] == pytest.approx(0.1, abs=0.02) and len(rows) == ch
    ref = 400 * np.sign(np.sin(2 * np.pi * 10 * np.arange(n) / FS))
    agg = np.zeros(ch, bool)
    agg[:4] = True
    y = rng.normal(0, 2, (n, ch))
    y[:, agg] += ref[:, None]
    y[:, ~agg] += 1e-3 * ref[:, None]                                 # -60 dB
    res, _ = co.crosstalk(rec_from(y), agg)
    db = np.median([v["coupling_db"] for v in res.values()])
    assert db == pytest.approx(-60, abs=2) and all(v["resolved"] for v in res.values())


# ---------------- offsets
def test_offset_model_splits_constant_and_gain_scaling():
    rng = np.random.default_rng(3)
    const_mv, vin_uv = rng.normal(0, 5, 8), rng.normal(0, 20, 8)
    rows = []
    for g in (25.0, 50.0, 100.0, 200.0):
        mv = const_mv + g * vin_uv * 1e-3
        codes = mv * 1e-3 / 1.6 * 2 ** 12
        r = rec_from(np.tile(codes, (4000, 1)) + rng.normal(0, 2, (4000, 8)))
        rs = off.offset_rows(r, 12, 1.6, 0.0)
        for x in rs:
            x["gain_rb"] = g
        rows += rs
    m = off.offset_model(rows)
    assert np.allclose([x["const_mv_adc"] for x in m], const_mv, atol=0.2)
    assert np.allclose([x["gain_scaling_uv_in"] for x in m], vin_uv, atol=1.0)


# ---------------- spurs
def test_spur_on_one_group_of_channels_is_found_with_prevalence():
    rng = np.random.default_rng(4)
    n, ch = 4 * int(FS), 16
    t = np.arange(n) / FS
    x = rng.normal(0, 5, (n, ch))
    x += 3 * np.sin(2 * np.pi * 1234 * t)[:, None]                    # everywhere, common
    x[:, :4] += 4 * np.sin(2 * np.pi * 2777 * t)[:, None]             # a quarter of the channels
    f, _, _, coh, p = co.cm_spectrum(rec_from(x), 0.5)
    rows = sp.spurs(f, p, coh, FS)
    got = {round(r["freq_hz"]): r for r in rows}
    assert 1234 in got and 2777 in got
    assert got[1234]["prevalence_frac"] > 0.9 and got[1234]["coherent_frac"] > 0.5
    assert got[2777]["prevalence_frac"] == pytest.approx(0.25, abs=0.07)
    assert got[2777]["amp_codes_rms"] == pytest.approx(4 / np.sqrt(2), rel=0.15)
    assert sp.family(180.2, FS) == "mains x3" and sp.family(8000 / 2, FS) == "fs/4"


# ---------------- streaming backend
def _caps(n_blocks=12, fs=2000.0, ch=8, block=0.25, drop=()):
    k = 0
    for b in range(n_blocks):
        n = int(block * fs)
        seq = np.arange(k + 1, k + n + 1)
        keep = ~np.isin(seq, drop)
        yield Capture(np.random.default_rng(b).normal(0, 20, (n, ch)).astype(np.int32)[keep], seq[keep],
                      (seq[keep] * 1e9 / fs).astype(np.int64), time.time() + np.zeros(keep.sum()), fs, np.full(keep.sum(), ch))
        k += n


def test_streamer_uploads_seals_and_verifies_through_outage(tmp_path):
    ch = tuple((i, 2 * i, 2 * i + 1) for i in range(8))
    # Warm up the chunk-writing path (h5py load, first HDF5 write). On a cold CI runner this alone can take
    # longer than the outage window below, so the first upload would miss the outage and never retry.
    warm = Streamer(FileSink(tmp_path / "warm"), "w", 0.5, ch, 2000.0, tmp_path / "warm_spool", workers=1, bits=16).start()
    for c in _caps(n_blocks=2):
        warm.add(c)
    warm.stop_capture()
    warm.drain(20)
    sink = FileSink(tmp_path / "cloud")
    link = Link(mbps=50, latency_ms=5, outage=(0.0, 1.0))
    st = Streamer(sink, "raw/bench=t/date=x/s/stream/a", 0.5, ch, 2000.0, tmp_path / "spool", link=link, workers=2, bits=16,
                  backoff_s=(0.05, 0.2)).start()
    for c in _caps(drop=[777, 778]):
        st.add(c)
        time.sleep(0.02)
    st.stop_capture()
    assert st.drain(20) and st.seal() and st.verify() == len(st.chunks)
    s = st.summary(8 * 16 * 2000 / 1e6, 3.0)
    assert s["missing_frames"] == 2 and s["gap_events"] == 1 and s["chunks_failed"] == 0
    assert any(c["attempts"] > 1 for c in st.chunks)                  # the outage forced retries
    doc = json.loads((tmp_path / "cloud" / "raw/bench=t/date=x/s/stream/a/_SEALED").read_text())
    assert len(doc["chunks"]) == len(st.chunks)
    r = Recording.read(tmp_path / "cloud" / st.chunks[0]["object_key"])
    assert r.data.shape[1] == 8 and r.fs == 2000.0
    assert not list((tmp_path / "spool").glob("chunk_*.h5"))          # spool emptied after acks


def test_null_sink_and_schema_tables():
    st = Streamer(NullSink(), "p", 1.0, ((0, 0, 1),), 100.0, "/tmp/claude-0/spool_null").start()
    for c in _caps(n_blocks=4, fs=100.0, ch=1, block=0.5):
        st.add(c)
    st.stop_capture()
    assert st.drain(5) and st.verify() == 0
    for t, row in [("stream_run", {"scenario": "x", "payload_mbps": 1.0}), ("spur", {"freq_hz": 60.0, "prominence_db": 12.0}),
                   ("triage_step", {"step": 1, "name": "SciFi reachable"})]:
        df = validate(t, [{"session_id": "s", "run_id": "r", "test": "t", **row}])
        assert len(df) == 1
