"""Output helpers: CSV/JSON, plots, markdown summaries."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, GREY, RED = "#2f6db5", "#9aa5b1", "#c0392b"


def write_csv(rows: list[dict], path: Path):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})


def write_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def heatmap(layout, values: dict, path: Path, title: str, cbar: str, log10=False, vmin=None, vmax=None, flags=None):
    vals = {k: (np.log10(v) if log10 and v and v > 0 else (np.nan if log10 else v)) for k, v in values.items()}
    g = layout.grid(vals)
    fin = g[np.isfinite(g)]
    if fin.size and vmin is None and vmax is None:        # robust colour range: outliers saturate instead of washing out the map
        vmin, vmax = np.percentile(fin, [1, 99])
    fig, ax = plt.subplots(figsize=(7.5, 6.3))
    im = ax.imshow(g, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")
    for p in range(1, 4):
        ax.axvline(p * 6 - 0.5, color="white", lw=2)
    for p in range(4):
        for name, (r, c) in {"R1": (0, 2), "R2": (0, 3), "T1": (1, 2), "T2": (1, 3)}.items():
            ax.text(p * 6 + c, r, name, ha="center", va="center", fontsize=5, color="#666")
        ax.text(p * 6 + 2.5, -0.8, f"panel {layout.panel_order[p]}", ha="center", va="top", fontsize=8)
    if flags:
        for eid in flags:
            pnl, l = layout.split(eid)
            from .layout import local_to_rc

            r, c = local_to_rc(l)
            ax.plot(layout.panel_order.index(pnl) * 6 + c, r, "x", color=RED, ms=5, mew=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(("log10 " if log10 else "") + cbar + "  (1–99 % range; outliers saturate)")
    ax.set_ylim(-1.8, 21.5)
    ax.set_title(title + ("   (x = flagged)" if flags else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def delta_plot(rows: list[dict], path: Path, title: str, x="label", y="delta_ma", yerr="delta_err_ma", limit=None, ylab="ΔI (mA)"):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(max(5, 0.45 * len(rows) + 2), 3.6))
    xs = np.arange(len(rows))
    ys = np.array([r[y] for r in rows])
    es = np.array([r.get(yerr, 0) for r in rows])
    colors = [BLUE if r.get("resolved", True) else GREY for r in rows]
    ax.bar(xs, ys, yerr=es, color=colors, capsize=3)
    if limit:
        ax.axhspan(-limit, limit, color="#eee", zorder=0, label=f"± detection limit {limit:.2f} mA")
        ax.legend(fontsize=7, loc="best")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(xs, [r[x] for r in rows], rotation=40, ha="right", fontsize=7)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def series_plot(groups: dict, path: Path, title: str, xlab: str, ylab: str, logx=False, logy=False):
    """groups: name -> (x, median, lo, hi)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for name, (x, med, lo, hi) in groups.items():
        x, med, lo, hi = map(np.asarray, (x, med, lo, hi))
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o-", capsize=3, label=name)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3, which="both")
    if len(groups) > 1:
        ax.legend(fontsize=7)
    ax.set_title(title + "  (median, 5–95 % across channels)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def hist(groups: dict, path: Path, title: str, xlab: str, logx=False):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name, v in groups.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v) & ((v > 0) if logx else True)]
        if v.size:
            bins = np.geomspace(v.min(), v.max(), 40) if logx and v.min() > 0 and v.max() > v.min() else 40
            ax.hist(v, bins=bins, histtype="step", lw=1.4, label=name)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlab)
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def md_table(rows: list[dict], cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = format(v, fmt.get(c, ".3g")) if np.isfinite(v) else "—"
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
