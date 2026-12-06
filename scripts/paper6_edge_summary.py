#!/usr/bin/env python3
"""Paper 6, 2026-11-30: lifetimes across the band edges at eps K = -0.25, N = 50, and the long runs at (0.44, -0.25).

edge_e<eps>_N50_s<seed>.json (scripts/paper6_life2.py, tmax 1e7, seeds 8401-8416; upper edge eps 0.4500-0.4600, lower
edge 0.4000-0.4050, step 0.0005): per eps, runs, escapes, the censored exponential tau =
sum(observed) / escapes with a 95% chi-square interval (as scripts/paper6_life2_summary.py), and the end states of the
escaped runs. Escapes are taken as recorded by paper6_life2.py (confirmed over 20 windows); the end states were
tested afterwards with scripts/paper6_endrobust.py (2026-12-05, analysis/paper6_edge/robust_edge_e*_N50_n*.json;
none returned to chaos under all three displacements).
Fit on each side, over the points with at least 3 escapes: log tau = a - gamma log|eps - eps*|, eps* scanned on a
grid between the last point without escapes and the first point with escapes (least squares in log tau, weights
k = number of escapes).
edge8_e<eps>_N50_s<seed>.json (2026-12-01, tmax 1e8, seeds 8501-8504, eps 0.4045, 0.4050, 0.4530, 0.4540; later 32 runs at 0.4040-0.4050):
the same per-eps table, listed and plotted separately (open markers); not used in the fits.
bandB_N<n>_s<seed>.json (N = 20 ... 400, seeds 8201-8208, at (0.44, -0.25)): escapes, observed time, mean window
lambda per run (mean of hist[:, 1]) and its mean and standard deviation over seeds.
edgeN8_e<eps>_N<n>_s<seed>.json, edgeN7_e<eps>_N<n>_s<seed>.json (2026-12-05, N = 20 and 100, seeds 8601-8632; lower edge
eps 0.4030, 0.4040, tmax 1e8, 32 runs; upper edge 0.4560, 0.4570, tmax 1e7, 16 runs): the same per-eps table for each N,
plotted with N = 50 in Fig. 7 (2026-12-05, author: "論文6は案Aで進めてください"). The end states of these escapes were
tested with scripts/paper6_endrobust.py (analysis/paper6_edge/robust_edgeN_*.json; RESULTS_NOTES 2026-12-05): the one
run in NON_ROBUST returned to chaos under every perturbation and is counted as not escaped (censored at t_end).

  python3 scripts/paper6_edge_summary.py -> analysis/paper6_edge/summary_edge.{txt,json}, fig_edge_tau.{png,pdf}
                                           (also analysis/paper6_figs/fig7_edge_tau.{png,pdf})
"""
from pathlib import Path
from collections import Counter, defaultdict
import json

import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper6_life2"
OUT = ROOT / "analysis/paper6_edge"


def tau_est(obs, k):
    tot = float(sum(obs))
    lo = 2 * tot / chi2.ppf(0.975, 2 * k + 2)
    if k == 0:
        return None, lo, None
    return tot / k, lo, 2 * tot / chi2.ppf(0.025, 2 * k)


NON_ROBUST = {"edgeN8_e0.4030_N20_s8603"}  # end state 7:6:4:2:1 returns to chaos (endrobust, 2026-12-05)


def load(f):
    r = json.loads(f.read_text())
    if f.stem in NON_ROBUST:
        r["escape"] = None
        r["observed"] = r["t_end"] - r["onset"]
        return r
    if r["escape"] is not None and r["t_end"] < r["escape"] + (r["nlow"] + r["confirm"]) * r["check"] - 1e-6:
        r["escape"] = None  # not confirmed before tmax: censored at t_end, as in paper6_life2_summary.py
        r["observed"] = r["t_end"] - r["onset"]
    return r


def end_label(g):
    return ":".join(map(str, g)) if len(g) <= 6 else f"{len(g)} groups"


def edges(pattern="edge_e*_N50_s*.json"):
    by = defaultdict(list)
    for f in sorted(D.glob(pattern)):
        r = load(f)
        if r["onset"] is None:
            continue  # never chaotic (none expected)
        by[round(r["eps"], 4)].append(r)
    rows = []
    for e in sorted(by):
        rs = by[e]
        k = sum(r["escape"] is not None for r in rs)
        tau, lo, hi = tau_est([r["observed"] for r in rs], k)
        ends = Counter(end_label(r["groups_end"]) for r in rs if r["escape"] is not None)
        rows.append(dict(eps=e, side="upper" if e > 0.43 else "lower", runs=len(rs), escapes=k, tau=tau, lo=lo,
                         hi=hi, ends=dict(ends), lifetimes=sorted(r["lifetime"] for r in rs if r["escape"] is not None)))
    return rows


def fit(rows, side):
    pts = [r for r in rows if r["side"] == side and r["escapes"] >= 3]
    quiet = [r["eps"] for r in rows if r["side"] == side and r["escapes"] == 0]
    loud = [r["eps"] for r in rows if r["side"] == side and r["escapes"] > 0]
    if len(pts) < 3 or not quiet or not loud:
        return dict(side=side, n_points=len(pts), note="too few points")
    if side == "upper":  # escapes for eps > eps*
        a, b = max(quiet), min(loud)
        sgn = 1
    else:  # escapes for eps < eps*
        a, b = max(loud), min(quiet)
        sgn = -1
    e = np.array([r["eps"] for r in pts]); t = np.array([r["tau"] for r in pts]); w = np.array([r["escapes"] for r in pts])
    best = None
    for es in np.linspace(a, b, 2001)[1:-1] if side == "upper" else np.linspace(a, b, 2001)[1:-1]:
        dx = sgn * (e - es)
        if np.any(dx <= 0):
            continue
        X = np.c_[np.ones_like(dx), -np.log(dx)]
        W = np.diag(w)
        coef = np.linalg.solve(X.T @ W @ X, X.T @ W @ np.log(t))
        res = float(np.sum(w * (np.log(t) - X @ coef) ** 2))
        if best is None or res < best[0]:
            best = (res, es, coef)
    if best is None:
        return dict(side=side, n_points=len(pts), note="no admissible eps*")
    res, es, coef = best
    return dict(side=side, n_points=len(pts), bracket=[a, b], eps_star=es, gamma=coef[1], log_a=coef[0], wrss=res)


def bandB():
    by = defaultdict(list)
    for f in sorted(D.glob("bandB_N*_s*.json")):
        r = load(f)
        lam = np.array([h[1] for h in r["hist"]], float)
        by[r["N"]].append(dict(seed=r["seed"], escape=r["escape"], observed=r["observed"], lam=float(lam.mean()),
                               lam_first=float(lam[: len(lam) // 2].mean()), lam_second=float(lam[len(lam) // 2:].mean()),
                               t_end=r["t_end"]))
    rows = []
    for n in sorted(by):
        rs = by[n]
        k = sum(r["escape"] is not None for r in rs)
        tau, lo, hi = tau_est([r["observed"] for r in rs], k)
        lam = np.array([r["lam"] for r in rs])
        rows.append(dict(N=n, runs=len(rs), escapes=k, observed=sum(r["observed"] for r in rs), tau_lo95=lo,
                         lam=float(lam.mean()), lam_sd=float(lam.std(ddof=1)) if len(rs) > 1 else None,
                         lam_first=float(np.mean([r["lam_first"] for r in rs])),
                         lam_second=float(np.mean([r["lam_second"] for r in rs])),
                         all_reached_tmax=all(abs(r["t_end"] - 1e7) < 1 for r in rs)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = edges()
    rows8 = edges("edge8_e*_N50_s*.json")
    fits = [fit(rows, s) for s in ("upper", "lower")]
    rowsN = {n: edges(f"edgeN*_e*_N{n}_s*.json") for n in (20, 100)}
    bb = bandB()
    lines = ["Band edges, eps K = -0.25, N = 50, tmax 1e7 (escapes / runs; censored exponential tau, 95% interval)"]
    for r in rows:
        t = "-" if r["tau"] is None else f"{r['tau']:.3g}"
        h = "-" if r["hi"] is None else f"{r['hi']:.3g}"
        lt = "" if not r["lifetimes"] else f" lifetimes {r['lifetimes'][0]:.3g}..{r['lifetimes'][-1]:.3g}"
        lines.append(f"{r['side']:5s} eps {r['eps']:.4f}: {r['escapes']:2d}/{r['runs']} tau {t} [{r['lo']:.3g}, {h}]"
                     f" ends {r['ends']}{lt}")
    lines.append("Near the edges, tmax 1e8 (escapes / runs; censored exponential tau, 95% interval):")
    for r in rows8:
        t = "-" if r["tau"] is None else f"{r['tau']:.3g}"
        h = "-" if r["hi"] is None else f"{r['hi']:.3g}"
        lt = "" if not r["lifetimes"] else f" lifetimes {r['lifetimes'][0]:.3g}..{r['lifetimes'][-1]:.3g}"
        lines.append(f"{r['side']:5s} eps {r['eps']:.4f}: {r['escapes']:2d}/{r['runs']} tau {t} [{r['lo']:.3g}, {h}]"
                     f" ends {r['ends']}{lt}")
    for n, rr in rowsN.items():
        lines.append(f"N = {n}, seeds 8601-8632 (lower edge tmax 1e8, upper edge 1e7):")
        for r in rr:
            t = "-" if r["tau"] is None else f"{r['tau']:.3g}"
            h = "-" if r["hi"] is None else f"{r['hi']:.3g}"
            lines.append(f"{r['side']:5s} eps {r['eps']:.4f}: {r['escapes']:2d}/{r['runs']} tau {t} [{r['lo']:.3g}, {h}]"
                         f" ends {r['ends']}")
    lines.append("Fits log tau = a - gamma log|eps - eps*| (points with >= 3 escapes):")
    for f in fits:
        lines.append("  " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in f.items()}))
    lines.append("Long runs at (0.44, -0.25), tag bandB, tmax 1e7 (escapes / runs, observed total, tau 95% lower bound,"
                 " mean window lambda over seeds, sd, first / second half):")
    for r in bb:
        lines.append(f"  N {r['N']:4d}: {r['escapes']}/{r['runs']}, observed {r['observed']:.3g}, tau > {r['tau_lo95']:.3g},"
                     f" lambda {r['lam']:.4f} sd {r['lam_sd']:.4f}, halves {r['lam_first']:.4f} / {r['lam_second']:.4f},"
                     f" all to tmax {r['all_reached_tmax']}")
    txt = "\n".join(lines)
    (OUT / "summary_edge.txt").write_text(txt + "\n")
    (OUT / "summary_edge.json").write_text(json.dumps(dict(edges=rows, edges_t1e8=rows8, edges_N20=rowsN[20], edges_N100=rowsN[100], fits=fits, bandB=bb), indent=1, default=float))
    print(txt)

    # N = 20, 50, 100: shade and marker by N (light to dark); filled tmax 1e7, open tmax 1e8; triangles: 95% lower bound
    # where no run escaped (N = 50 only). Points of different N at the same eps are offset by 0.00012 for legibility.
    style = {20: ("#7fb0e6", "s", -1), 50: ("#2a78d6", "o", 0), 100: ("#0b3d82", "D", 1)}
    series = [(50, rows, True), (50, rows8, False), (20, rowsN[20], None), (100, rowsN[100], None)]  # fill None: by side
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for j, side in enumerate(("lower", "upper")):
        for n, rr, fill in series:
            col, mk, off = style[n]
            for r in (r for r in rr if r["side"] == side):
                f = fill if fill is not None else (side == "upper")  # N = 20, 100: tmax 1e8 on the lower edge, 1e7 on the upper
                x = r["eps"] + off * 0.00012
                if r["tau"] is not None:
                    ax[j].errorbar(x, r["tau"], yerr=[[r["tau"] - r["lo"]], [r["hi"] - r["tau"]]], fmt=mk, ms=4,
                                   color=col, ecolor=col, lw=1, mfc=col if f else "white")
                else:
                    ax[j].plot(x, r["lo"], marker="^", ms=5, color="#eb6834", ls="none", mfc="#eb6834" if f else "white")
        ax[j].set_yscale("log")
        ax[j].set_xlabel(r"$\varepsilon$", fontsize=9)
        ax[j].set_title(f"({'ab'[j]}) {side} edge, " + r"$\varepsilon K=-0.25$", fontsize=9, loc="left")
    ax[0].set_ylabel(r"lifetime $\tau$", fontsize=9)
    hs = [plt.Line2D([], [], marker=style[n][1], color=style[n][0], ls="none", ms=4, label=f"$N={n}$") for n in (20, 50, 100)]
    hs += [plt.Line2D([], [], marker="o", color="0.4", ls="none", ms=4, label=r"$t_{\max}=10^7$"),
           plt.Line2D([], [], marker="o", color="0.4", mfc="white", ls="none", ms=4, label=r"$t_{\max}=10^8$"),
           plt.Line2D([], [], marker="^", color="#eb6834", ls="none", ms=5, label="lower bound")]
    ax[1].legend(handles=hs, fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    FIGS = ROOT / "analysis/paper6_figs"  # graphics path of paper6/main.tex (Fig. 7; renamed from fig6_edge_tau 2026-12-05)
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_edge_tau.{ext}", dpi=200)
        fig.savefig(FIGS / f"fig7_edge_tau.{ext}", dpi=200)


if __name__ == "__main__":
    main()
