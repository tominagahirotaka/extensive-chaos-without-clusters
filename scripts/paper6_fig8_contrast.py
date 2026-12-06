#!/usr/bin/env python3
"""Paper 6, Fig. 8 (2026-12-05): mean lifetime tau of the chaotic state against N at the contrast point
(eps, eps K) = (0.45, -0.40), from analysis/paper6_life2/summary_rand.json (scripts/paper6_life2_summary.py; random
initial conditions, 100 runs per N, tmax 5e6 for N <= 100 and 1e7 for N >= 120; escapes whose end state returned to
chaos after a displacement are censored, judged on the last ten windows as in paper 6, Sec. II G).
N = 5: no escape in rand_N5, n5long2 and n5many (analysis/paper6_life2/<tag>_N5_s<seed>.json). n5long2 (seeds
8001-8040) repeats the rand runs of the same seeds up to 2e7 (2026-12-05, Astra review: identical windows), so
each seed is counted once with its longest observed time; the 95% lower bound is that total divided by
chi2.ppf(0.975, 2) / 2 = 3.689.
Dashed line: least-squares fit of ln tau against ln N for N >= 60 (the slope is printed).

  python3 scripts/paper6_fig8_contrast.py -> analysis/paper6_figs/fig8_contrast.{pdf,png}
"""
from pathlib import Path
import json

import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper6_life2"
OUT = ROOT / "analysis/paper6_figs"
STYLE = {0: ("#2a78d6", "o", r"$N=4k$"), 1: ("#eb6834", "^", r"$N=4k+1$"),
         2: ("#1f9e74", "s", r"$N=4k+2$"), 3: ("#8a4fbf", "D", r"$N=4k+3$")}


def main():
    rows = [r for r in json.loads((D / "summary_rand.json").read_text()) if r.get("tau")]
    best = {}
    for tag in ("rand", "n5long2", "n5many"):
        for f in sorted(D.glob(f"{tag}_N5_s*.json")):
            r = json.loads(f.read_text())
            assert r["onset"] is not None
            assert r["escape"] is None or r["t_end"] < r["escape"] + (r["nlow"] + r["confirm"]) * r["check"]
            best[r["seed"]] = max(best.get(r["seed"], 0.0), r["t_end"] - r["onset"])
    tot5 = sum(best.values())
    lo5 = 2 * tot5 / chi2.ppf(0.975, 2)
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for k, (col, mk, lab) in STYLE.items():
        rr = [r for r in rows if r["N"] % 4 == k]
        n = np.array([r["N"] for r in rr]); t = np.array([r["tau"] for r in rr])
        lo = np.array([r["tau_lo"] for r in rr]); hi = np.array([r["tau_hi"] for r in rr])
        ax.errorbar(n, t, yerr=[t - lo, hi - t], fmt=mk, color=col, ms=3.5, lw=0.8, label=lab)
    ax.plot(5, lo5, marker="v", color="0.3", ms=6, ls="none", label=r"$N=5$, lower bound")
    big = [r for r in rows if r["N"] >= 60]
    sl, ic = np.polyfit(np.log([r["N"] for r in big]), np.log([r["tau"] for r in big]), 1)
    xx = np.array([60, 300])
    ax.plot(xx, np.exp(ic) * xx ** sl, "--", color="0.2", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$N$", fontsize=9)
    ax.set_ylabel(r"lifetime $\tau$", fontsize=9)
    ax.set_ylim(3e2, 2e9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig8_contrast.{ext}", dpi=200)
    sl33 = np.polyfit(np.log([r["N"] for r in rows if r["N"] >= 33]), np.log([r["tau"] for r in rows if r["N"] >= 33]), 1)[0]
    print(f"N = 5: {len(best)} seeds, total observed {tot5:.4g}, tau > {lo5:.3g}; slope N >= 60: {sl:.3f} ({len(big)} points); "
          f"N >= 33: {sl33:.3f}")


if __name__ == "__main__":
    main()
