"""Signal analysis for the Nixel tests."""
from __future__ import annotations

import numpy as np
from scipy import signal


def remove_pingpong(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NYX1 dual S/H leaves an alternating offset between consecutive samples. Estimate it per channel
    (half the even/odd mean difference) and subtract. x: (n, ch). Returns (cleaned, offset_codes)."""
    x = x.astype(float)
    a = (x[0::2].mean(0) - x[1::2].mean(0)) / 2
    y = x.copy()
    y[0::2] -= a
    y[1::2] += a
    return y, a


def psd(x: np.ndarray, fs: float, resolution_hz: float = 1.0):
    """Welch PSD along axis 0 (works for (n,) or (n, ch))."""
    nper = int(min(len(x), max(256, fs / resolution_hz)))
    f, p = signal.welch(x, fs=fs, nperseg=nper, window="hann", detrend="linear", axis=0)
    return f, p


def band_rms(f, p, lo, hi, exclude_near_nyquist=0.05, fs=None):
    hi_eff = min(hi, (fs / 2) * (1 - exclude_near_nyquist)) if fs else hi
    m = (f >= lo) & (f <= hi_eff)
    if m.sum() < 2:
        return np.full(p.shape[1:] if p.ndim > 1 else (), np.nan)
    trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy < 2.0 compatibility
    return np.sqrt(trapz(p[m], f[m], axis=0))


def step_heights(x: np.ndarray, edge_idx: list[int], guard: int = 2, win: int = 8) -> np.ndarray:
    """Jump at each edge = median(after) - median(before), robust to AC coupling droop.
    x: (n, ch) -> (n_edges, ch)."""
    out = []
    for k in edge_idx:
        if k - guard - win < 0 or k + guard + win > len(x):
            continue
        out.append(np.median(x[k + guard: k + guard + win], 0) - np.median(x[k - guard - win: k - guard], 0))
    return np.array(out)


def robust_z(v: np.ndarray) -> np.ndarray:
    med = np.nanmedian(v)
    mad = np.nanmedian(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 0 else np.nan)


def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.column_stack([x, np.ones_like(x)])
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    dof = max(len(x) - 2, 1)
    s2 = np.sum((y - yhat) ** 2) / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    return {"slope": coef[0], "intercept": coef[1], "slope_se": np.sqrt(cov[0, 0]), "intercept_se": np.sqrt(cov[1, 1]),
            "r2": 1 - np.sum((y - yhat) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)}
