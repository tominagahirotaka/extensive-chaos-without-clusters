#!/usr/bin/env python3
"""Paper 6, Fig. 1 (2026-12-05): firing raster and mean activator of the non-clustered chaotic state at
(eps, eps K) = (0.44, -0.25), (beta, gamma) = (0.7, 0.5), N = 100.

Initial condition as scripts/paper6_life2.py (x uniform in [-2.5, 2.5], y uniform in [-2, 2], numpy default_rng(seed),
seed 8201 as the bandB runs); RK4, h = 0.005 (scripts/paper6_lifetime.advance). After a transient of --skip time units
the state is followed for --T time units; a firing is an upward crossing of x = 0 (linear interpolation within the
step). Elements are ordered by their first firing time in the window. Printed: firings per element (range), volleys
(groups of firings separated by gaps > 0.5 time units), volley sizes, number of groups (tol 1e-3, paper6_lifetime.groups)
at the start and end of the window.

  python3 scripts/paper6_fig1_raster.py -> analysis/paper6_figs/fig1_raster.{pdf,png}, analysis/paper6_figs/fig1_raster.json
"""
from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_lifetime import advance, groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper6_figs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--eps", type=float, default=0.44)
    ap.add_argument("--q", type=float, default=-0.25)
    ap.add_argument("--seed", type=int, default=8201)
    ap.add_argument("--skip", type=float, default=2e4)
    ap.add_argument("--T", type=float, default=150.0)
    a = ap.parse_args()
    n, e, h = a.n, a.eps, 0.005
    K = a.q / e
    rng = np.random.default_rng(a.seed)
    z = np.concatenate([rng.uniform(-2.5, 2.5, n), rng.uniform(-2.0, 2.0, n)])
    z = advance(z, n, e, K, h, int(round(a.skip / h)))
    g0 = groups(z, n, 1e-3)
    sub = 10  # record every 10 steps (0.05 time units); crossings interpolated on this grid
    m = int(round(a.T / (h * sub)))
    xs = np.empty((m + 1, n)); xs[0] = z[:n]
    for k in range(m):
        z = advance(z, n, e, K, h, sub)
        xs[k + 1] = z[:n]
    g1 = groups(z, n, 1e-3)
    t = np.arange(m + 1) * h * sub
    fire = []
    for i in range(n):
        j = np.where((xs[:-1, i] < 0) & (xs[1:, i] >= 0))[0]
        fire.append(t[j] + (t[j + 1] - t[j]) * (-xs[j, i]) / (xs[j + 1, i] - xs[j, i]))
    order = np.argsort([f[0] if len(f) else np.inf for f in fire])
    allf = np.sort(np.concatenate(fire))
    cuts = np.where(np.diff(allf) > 0.5)[0]
    sizes = np.diff(np.r_[-1, cuts, len(allf) - 1])
    xbar = xs.mean(axis=1)

    fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for r, i in enumerate(order):
        ax[0].plot(fire[i], np.full(len(fire[i]), r), "|", color="#0b3d82", ms=2.2, mew=0.6)
    ax[0].set_ylabel("element (ordered)", fontsize=8)
    ax[0].set_ylim(-1, n)
    ax[0].set_title("(a)", fontsize=9, loc="left")
    ax[1].plot(t, xbar, color="#2a78d6", lw=0.9)
    ax[1].set_ylabel(r"$\bar x$", fontsize=9)
    ax[1].set_xlabel(r"$t-t_0$", fontsize=9)
    ax[1].set_title("(b)", fontsize=9, loc="left")
    for x_ in ax:
        x_.tick_params(labelsize=7)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_raster.{ext}", dpi=200)
    nf = [len(f) for f in fire]
    info = dict(n=n, eps=e, q=a.q, seed=a.seed, skip=a.skip, T=a.T, firings_per_element=[min(nf), max(nf)],
                mean_firings=float(np.mean(nf)), volleys=int(len(sizes)), volley_sizes=sizes.tolist(),
                groups_start=len(g0), groups_end=len(g1), xbar_range=[float(xbar.min()), float(xbar.max())])
    (OUT / "fig1_raster.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "volley_sizes"}),
          "volley sizes (first 20):", sizes[:20].tolist())


if __name__ == "__main__":
    main()
