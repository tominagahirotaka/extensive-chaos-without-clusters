#!/usr/bin/env python3
"""Paper 6, Fig. 2 (2026-12-05): where the non-clustered chaotic state occurs and how long it lasts, from the lifetime
map (analysis/paper6_map/summary.json, scripts/paper6_map_summary.py; eps = 0.380-0.480 in steps of 0.005, eps K =
-0.10 to -0.45 in steps of 0.05, 16 runs per point from random initial conditions, tmax 1e6, (beta, gamma) = (0.7, 0.5)).

Color: log10 of the censored exponential estimate of tau where runs became chaotic and some escaped; points where
chaotic runs never escaped show their own 95% lower bound (from the observed time of the chaotic runs) with a dot; points with fewer than half of the runs chaotic
are left white. Points where at least half of the runs became chaotic but every recorded lifetime is 0 (chaos in a
single window of 1000 time units, below the resolution of the escape test) are gray. Markers: the main point (0.44, -0.25) (star) and the contrast point (0.45, -0.40) (circle).

  python3 scripts/paper6_fig2_map.py -> analysis/paper6_figs/fig2_map.{pdf,png}
"""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper6_figs"


def main():
    rows = json.loads((ROOT / "analysis/paper6_map/summary.json").read_text())
    eps = sorted({round(r["eps"], 3) for r in rows}); qs = sorted({round(r["q"], 2) for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for j, n in enumerate((20, 50)):
        M = np.full((len(qs), len(eps)), np.nan); Z = np.full((len(qs), len(eps)), np.nan); bound = []
        for r in rows:
            if r["N"] != n or r["chaotic"] < r["runs"] / 2:
                continue
            i, k = qs.index(round(r["q"], 2)), eps.index(round(r["eps"], 3))
            if r["escaped"] == 0:
                M[i, k] = np.log10(r["lo"]); bound.append((r["eps"], r["q"]))
            elif r["tau"]:
                M[i, k] = np.log10(r["tau"])
            else:
                Z[i, k] = 1.0  # escapes with recorded lifetime 0
        de, dq = eps[1] - eps[0], qs[1] - qs[0]
        im = ax[j].imshow(M, origin="lower", aspect="auto", cmap="Blues", vmin=2, vmax=7,
                          extent=[eps[0] - de / 2, eps[-1] + de / 2, qs[0] - dq / 2, qs[-1] + dq / 2])
        ax[j].imshow(Z, origin="lower", aspect="auto", cmap=ListedColormap(["#b0b0b0"]), vmin=0, vmax=1,
                     extent=[eps[0] - de / 2, eps[-1] + de / 2, qs[0] - dq / 2, qs[-1] + dq / 2])
        if bound:
            b = np.array(bound)
            ax[j].plot(b[:, 0], b[:, 1], ".", color="white", ms=2.5)
        ax[j].plot(0.44, -0.25, "*", color="#eb6834", ms=9, mec="k", mew=0.5)
        ax[j].plot(0.45, -0.40, "o", color="#eb6834", ms=5.5, mec="k", mew=0.5)
        ax[j].set_xlabel(r"$\varepsilon$", fontsize=9)
        ax[j].set_title(f"({'ab'[j]}) $N={n}$", fontsize=9, loc="left")
        ax[j].tick_params(labelsize=8)
    ax[0].set_ylabel(r"$\varepsilon K$", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(r"$\log_{10}\tau$", fontsize=9); cb.ax.tick_params(labelsize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_map.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
