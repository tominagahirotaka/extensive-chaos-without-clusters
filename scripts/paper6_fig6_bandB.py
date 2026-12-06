#!/usr/bin/env python3
"""Paper 6, Fig. 6 (2026-12-05; output renamed from fig7_bandB to the printed number): the long runs in the middle of the band, (eps, eps K) = (0.44, -0.25), tag bandB
(scripts/paper6_life2.py, tmax 1e7; N = 6-16: 16 runs, seeds 8301-8316; N = 20-400: 8 runs, seeds 8201-8208).
None of the runs escapes (analysis/paper6_edge/summary_edge.txt, bandB rows).

(a) Window growth rate lambda_w (stored every sixth window of 1000 time units, column 1 of "hist"), averaged over
    blocks of 1e6 time units, against time, for the run with the smallest seed at N = 6, 20, 100 and 400.
(b) Mean of lambda_w over the first and the second half of each run, averaged over the runs, against N.
Also printed: smallest stored lambda_w and median number of groups / N per N.

  python3 scripts/paper6_fig6_bandB.py -> analysis/paper6_figs/fig6_bandB.{pdf,png}
"""
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper6_life2"
OUT = ROOT / "analysis/paper6_figs"
SHADES = {6: "#a9c8ee", 20: "#6aa2e0", 100: "#2a78d6", 400: "#0b3d82"}  # light to dark with N


def main():
    by = defaultdict(dict)
    for f in sorted(D.glob("bandB_N*_s*.json")):
        r = json.loads(f.read_text())
        by[r["N"]][r["seed"]] = np.array(r["hist"], float)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for n, col in SHADES.items():
        h = by[n][min(by[n])]
        edges = np.arange(0, 1e7 + 1, 1e6)
        idx = np.digitize(h[:, 0], edges) - 1
        mid = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
        val = [h[idx == i, 1].mean() for i in range(len(edges) - 1)]
        ax[0].plot(np.array(mid) / 1e6, val, "o-", color=col, ms=3, lw=1.2, label=f"$N={n}$")
    ax[0].set_xlabel(r"$t$ ($10^6$)", fontsize=9)
    ax[0].set_ylabel(r"$\lambda_w$ (mean over $10^6$)", fontsize=9)
    ax[0].set_title("(a)", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, frameon=False, ncol=2, loc="lower right")
    ax[0].set_ylim(0.095, 0.13)
    ns = sorted(by)
    first = [np.mean([h[: len(h) // 2, 1].mean() for h in by[n].values()]) for n in ns]
    second = [np.mean([h[len(h) // 2:, 1].mean() for h in by[n].values()]) for n in ns]
    ax[1].plot(ns, first, "o", color="#a9c8ee", ms=7, label="first half")
    ax[1].plot(ns, second, "x", color="#0b3d82", ms=5, mew=1.2, label="second half")
    ax[1].set_xscale("log")
    ax[1].set_xlabel(r"$N$", fontsize=9)
    ax[1].set_ylabel(r"mean $\lambda_w$", fontsize=9)
    ax[1].set_title("(b)", fontsize=9, loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_bandB.{ext}", dpi=200)
    for n in ns:
        lam = np.concatenate([h[:, 1] for h in by[n].values()])
        g = np.concatenate([h[:, 2] for h in by[n].values()]) / n
        print(f"N {n:4d}: runs {len(by[n])}, halves {first[ns.index(n)]:.4f} / {second[ns.index(n)]:.4f}, "
              f"min stored lambda_w {lam.min():.4f}, fraction < 0.05 {np.mean(lam < 0.05):.5f}, "
              f"groups/N median {np.median(g):.3f} min {g.min():.3f}")


if __name__ == "__main__":
    main()
