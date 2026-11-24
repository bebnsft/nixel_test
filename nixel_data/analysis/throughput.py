"""Stream integrity from sequence numbers and device timestamps, plus known-pattern checks."""
from __future__ import annotations

import numpy as np

FIXED_PATTERN_VALUE = 0x2301


def seq_stats(seq, ts_ns, frame_lengths, n_channels, fs, wall_s=None) -> dict:
    s = np.asarray(seq, np.int64)
    n = len(s)
    if n < 2:
        return {"frames": n, "loss_frac": 1.0}
    d = np.diff(s)
    expected = int(s[-1] - s[0] + 1)
    ts = np.asarray(ts_ns, np.int64)
    dt = np.diff(ts) / 1e6
    good = d == 1
    span = (ts[-1] - ts[0]) / 1e9
    fs_meas = (s[-1] - s[0]) / span if span > 0 else np.nan
    fl = np.asarray(frame_lengths) if frame_lengths is not None else np.full(n, n_channels)
    return {"frames": n, "expected": expected, "missing": int(expected - n), "gap_events": int(np.sum(d > 1)),
            "dup_or_reorder": int(np.sum(d <= 0)), "loss_frac": (expected - n) / expected if expected else np.nan,
            "width_mismatch": int(np.sum(fl != n_channels)), "fs_from_ts_hz": float(fs_meas),
            "fs_error_ppm": float((fs_meas / fs - 1) * 1e6) if fs else np.nan,
            "dt_median_ms": float(np.median(dt[good])) if good.any() else np.nan,
            "dt_jitter_us": float(np.std(dt[good]) * 1e3) if good.any() else np.nan,
            "max_stall_ms": float(dt.max()) if len(dt) else np.nan,
            "host_frames_per_s": n / wall_s if wall_s else np.nan}


def pattern_check(data, seq, kind: str, bits: int) -> dict:
    x = np.asarray(data, np.int64)
    if x.size == 0:
        return {"pattern_samples": 0}
    if kind == "fixed":
        vals, counts = np.unique(x, return_counts=True)
        mode = int(vals[counts.argmax()])
        bad = int(np.sum(x != mode))
        return {"pattern_samples": int(x.size), "pattern_value": mode, "sample_errors": bad, "sample_error_rate": bad / x.size}
    seqd = np.diff(np.asarray(seq, np.int64))[:, None]
    mod = 1 << max(bits, 16)
    dv = np.diff(x, axis=0) % mod
    vals, counts = np.unique(dv[(seqd == 1).ravel()], return_counts=True)
    step = int(vals[counts.argmax()]) if vals.size else 1
    bad = int(np.sum(dv != (step * seqd) % mod))
    return {"pattern_samples": int(x.size), "pattern_step": step, "sample_errors": bad, "sample_error_rate": bad / x.size}
