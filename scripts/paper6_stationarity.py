#!/usr/bin/env python3
"""Paper 6, 2026-11-29: is the non-clustered chaos statistically stationary while it lasts?

Uses the stored windows of the lifetime runs (analysis/paper6_life2/rand_N<N>_s*.json, scripts/paper6_life2.py:
finite-time exponent lam_w of a shadow orbit and the number of groups per window of 1000 time units; histories longer
than 2000 windows are thinned uniformly). A transient of Type-I in the sense of Tel & Lai (Phys. Rep. 460, 245 (2008))
is non-stationary: the exponent decreases during the transient. Type-II is stationary and ends abruptly.
2026-12-06 (Astra re-review): runs are read with paper6_life2_summary.load, so escapes that are censored in the
lifetime summary (unconfirmed, or the chaos came back after the displacement test) are not used as escapes here.
In C a censored run is used up to onset + observed (the censoring time of the lifetime summary), not up to t_end.

For each N, only escaped runs (onset and escape known, escape confirmed) with lifetime >= 20 windows are used.
Chaotic windows are those with onset <= t <= escape (window end times). Reported:
  A. mean lam_w in the first and the last fifth of each run's lifetime (the last 3 windows before the escape are
     dropped from the last fifth, so that the exit itself is excluded), the paired difference and its standard error;
  B. mean lam_w and number of groups against the time left before the escape (1, 2, 3, 5, 10, 20, 50 windows before),
     to see how abrupt the end is;
  C. mean lam_w over runs still chaotic against the absolute time since the onset (log bins), all runs.
Output: analysis/paper6_stationarity/summary.json, summary.txt, fig_stationarity.{pdf,png}
"""
from pathlib import Path
import glob
import json

import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_life2_summary import load as load_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "analysis/paper6_life2"
OUT = ROOT / "analysis/paper6_stationarity"
NS = [10, 11, 13, 14, 15, 17, 18, 20, 21, 22, 25, 26, 29, 30, 35, 40, 45, 50, 60, 80, 100, 150, 200, 300]
BEFORE = [1, 2, 3, 5, 10, 20, 50]


def load(N):
    runs = []
    for f in sorted(glob.glob(str(SRC / f"rand_N{N}_s*.json"))):
        d = load_run(Path(f))  # escape set to None unless confirmed, as in the lifetime summary (2026-12-06)
        if d.get("onset") is None:
            continue
        h = np.array(d["hist"], float)  # columns t, lam, ngroups
        runs.append(dict(onset=d["onset"], escape=d["escape"], t_end=d["t_end"], observed=d["observed"], h=h))
    return runs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, lines = {}, []
    lines.append("N  nruns  first5th  last5th  diff(last-first) +- se  | lam_w at k windows before escape "
                 + " ".join(f"k={k}" for k in BEFORE) + " | groups at k=1,3,10,50")
    for N in NS:
        runs = load(N)
        if not runs:
            continue
        first, last = [], []
        before = {k: [] for k in BEFORE}
        gbefore = {k: [] for k in BEFORE}
        for r in runs:
            if r["escape"] is None:
                continue
            h = r["h"]
            on, es = r["onset"], r["escape"]
            L = es - on
            dt = np.median(np.diff(h[:, 0])) if len(h) > 1 else 1000.
            if L < 20 * 1000.:
                continue
            m = (h[:, 0] >= on) & (h[:, 0] <= es)
            tt, ll = h[m, 0], h[m, 1]
            f = (tt - on) / L
            a = ll[f <= 0.2]
            b = ll[(f >= 0.8) & (tt <= es - 3 * 1000.)]
            if len(a) >= 2 and len(b) >= 2:
                first.append(a.mean()); last.append(b.mean())
            if dt <= 1000. + 1e-6:  # unthinned history: windows before the escape are exact
                for k in BEFORE:
                    j = np.where(np.isclose(h[:, 0], es - (k - 1) * 1000.))[0]
                    if len(j) and es - (k - 1) * 1000. > on:
                        before[k].append(h[j[0], 1]); gbefore[k].append(h[j[0], 2])
        first, last = np.array(first), np.array(last)
        if len(first) < 5:
            continue
        dif = last - first
        e = dict(nruns=len(first), first=float(first.mean()), last=float(last.mean()), diff=float(dif.mean()),
                 diff_se=float(dif.std(ddof=1) / np.sqrt(len(dif))),
                 before={k: (float(np.mean(v)), len(v)) for k, v in before.items() if v},
                 groups_before={k: float(np.mean(v)) for k, v in gbefore.items() if v})
        res[N] = e
        bs = " ".join(f"{e['before'][k][0]:.3f}" if k in e["before"] else "  -  " for k in BEFORE)
        gs = " ".join(f"{e['groups_before'][k]:.1f}" if k in e["groups_before"] else "-" for k in (1, 3, 10, 50))
        lines.append(f"{N:3d} {e['nruns']:4d}  {e['first']:.4f}  {e['last']:.4f}  {e['diff']:+.4f} +- {e['diff_se']:.4f} | "
                     f"{bs} | {gs}")
    # C: absolute time since onset, runs still chaotic
    edges = np.array([1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7])
    absres = {}
    lines.append("")
    lines.append("C. mean lam_w over still-chaotic runs vs time since onset (bins " +
                 ", ".join(f"{a:.0e}-{b:.0e}" for a, b in zip(edges[:-1], edges[1:])) + "); in brackets: number of runs")
    for N in [10, 20, 30, 40, 50, 60, 100, 200, 300]:
        runs = load(N)
        row = []
        for a, b in zip(edges[:-1], edges[1:]):
            vals, nr = [], 0
            for r in runs:
                h = r["h"]
                if r["escape"] is not None:
                    es = r["escape"] - 3 * 1000.
                else:  # censored: end of the observed chaos, as in the lifetime summary (2026-12-06; was t_end)
                    es = r["onset"] + r["observed"]
                s = h[:, 0] - r["onset"]
                m = (s >= a) & (s < b) & (h[:, 0] <= es)
                if m.any():
                    vals.append(h[m, 1].mean()); nr += 1
            row.append((float(np.mean(vals)) if vals else None, nr))
        absres[N] = row
        lines.append(f"{N:3d} " + " ".join(f"{v:.4f}[{n}]" if v is not None else "   -   " for v, n in row))
    (OUT / "summary.json").write_text(json.dumps(dict(paired=res, abs_time=absres, edges=edges.tolist()), indent=1))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    Ns = sorted(res)
    ax[0].errorbar(Ns, [res[n]["diff"] for n in Ns], yerr=[2 * res[n]["diff_se"] for n in Ns], fmt="o", ms=4)
    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].set_xscale("log"); ax[0].set_xlabel("N")
    ax[0].set_ylabel("mean lam_w: last fifth - first fifth")
    ax[0].set_title("(a) drift within each run (+-2 se)")
    for n in [15, 30, 60, 100, 300]:
        if n in res:
            ks = [k for k in BEFORE if k in res[n]["before"]]
            ax[1].plot(ks, [res[n]["before"][k][0] for k in ks], "o-", ms=3, label=f"N={n}")
    ax[1].set_xscale("log"); ax[1].set_xlabel("windows before escape (1 window = 1000)")
    ax[1].set_ylabel("mean lam_w"); ax[1].set_title("(b) approach to the escape"); ax[1].legend(fontsize=7)
    cen = np.sqrt(edges[:-1] * edges[1:])
    for n in [20, 40, 100, 300]:
        row = absres[n]
        xs = [c for c, (v, k) in zip(cen, row) if v is not None and k >= 5]
        ys = [v for c, (v, k) in zip(cen, row) if v is not None and k >= 5]
        ax[2].plot(xs, ys, "o-", ms=3, label=f"N={n}")
    ax[2].set_xscale("log"); ax[2].set_xlabel("time since onset"); ax[2].set_ylabel("mean lam_w (still chaotic)")
    ax[2].set_title("(c) against absolute time (>= 5 runs)"); ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_stationarity.pdf"); fig.savefig(OUT / "fig_stationarity.png", dpi=130)


if __name__ == "__main__":
    main()
