#!/usr/bin/env python3
"""Paper 6, 2026-11-28: Lyapunov spectra against N (scripts/paper6_lyapspec.py output).

Runs whose largest exponent fell below 0.03 in some 1000-unit block (the chaos ended during the run) are left out.
Panels: (a) lam_i against (i - 1/2)/N for every N (spectra averaged over the seeds); (b) close-up near zero;
(c) number of positive exponents (> 2e-3), Kaplan-Yorke dimension and h_KS (sum of positive exponents) against N.

  python3 scripts/paper6_lyapspec_fig.py -> analysis/paper6_lyapspec/fig_spectra.png/pdf, summary.txt/json
  python3 scripts/paper6_lyapspec_fig.py --tag specB -> fig_spectra_specB.png/pdf, summary_specB.txt/json
"""
import argparse
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper6_lyapspec"


def dky(sp):
    cs = np.cumsum(sp)
    j = np.where(cs >= 0)[0]
    if not len(j):
        return 0.0
    j = j[-1]
    return float(len(sp)) if j + 1 >= len(sp) else j + 1 + cs[j] / abs(sp[j + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="spec")
    a = ap.parse_args()
    suf = "" if a.tag == "spec" else f"_{a.tag}"
    by = defaultdict(list)
    par = None
    for f in sorted(D.glob(f"{a.tag}_N*_s9*.json")):
        d = json.loads(f.read_text())
        par = (d["eps"], d["q"])
        if all(h["lam1_block"] > 0.03 for h in d["hist"]):
            by[d["N"]].append(np.array(d["spectrum"]))
    rows, lines = [], ["N runs lam1 npos(>2e-3) near0(|.|<2e-3) D_KY h_KS h_KS/N D_KY/N sum"]
    fig = plt.figure(figsize=(7.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])
    cmap = plt.get_cmap("viridis")
    Ns = sorted(by)
    for c, N in enumerate(Ns):
        S = np.array(by[N])
        m = S.mean(0)
        i = (np.arange(1, m.size + 1) - 0.5) / N
        col = cmap(c / max(len(Ns) - 1, 1))
        ax1.plot(i, m, "-", color=col, lw=1, label=f"N = {N}")
        ax2.plot(i, m, ".-", color=col, lw=0.6, ms=2)
        per = [dict(npos=int((s > 2e-3).sum()), near0=int((abs(s) < 2e-3).sum()), dky=dky(s), hks=float(s[s > 0].sum()))
               for s in S]
        row = dict(N=N, runs=len(S), lam1=float(m[0]), npos=float(np.mean([p["npos"] for p in per])),
                   near0=float(np.mean([p["near0"] for p in per])), dky=float(np.mean([p["dky"] for p in per])),
                   hks=float(np.mean([p["hks"] for p in per])), sum=float(m.sum()), mean_spectrum=m.tolist())
        rows.append(row)
        lines.append(f"{N:4d} {len(S):3d} {row['lam1']:.4f} {row['npos']:6.1f} {row['near0']:5.1f} {row['dky']:7.2f} "
                     f"{row['hks']:.3f} {row['hks'] / N:.4f} {row['dky'] / N:.4f} {row['sum']:.2f}")
    ax1.set_xlabel("$(i - 1/2)/N$")
    ax1.set_ylabel(r"$\lambda_i$")
    ax1.set_title("(a) spectra, rescaled index", fontsize=8, loc="left")
    ax1.legend(frameon=False, fontsize=6)
    ax2.set_xlim(0, 1.15)
    ax2.set_ylim(-0.05, 0.15)
    ax2.axhline(0, color="0.6", lw=0.5)
    ax2.set_xlabel("$(i - 1/2)/N$")
    ax2.set_title("(b) close-up", fontsize=8, loc="left")
    N = np.array([r["N"] for r in rows])
    ax3.plot(N, [r["npos"] for r in rows], "o-", ms=3.5, label="positive exponents")
    ax3.plot(N, [r["dky"] for r in rows], "s-", ms=3.5, mfc="none", label="Kaplan-Yorke dimension")
    ax3.plot(N, [100 * r["hks"] for r in rows], "^-", ms=3.5, label=r"$100\,h_{KS}$")
    ax3.plot(N, N, color="0.6", lw=0.6, ls="--", label="N")
    ax3.set_xlabel("N")
    ax3.legend(frameon=False, fontsize=7)
    ax3.set_title(rf"(c) against N ($\varepsilon$ = {par[0]}, $\varepsilon K$ = {par[1]})", fontsize=8, loc="left")
    fig.savefig(D / f"fig_spectra{suf}.png", dpi=200)
    fig.savefig(D / f"fig_spectra{suf}.pdf")
    (D / f"summary{suf}.json").write_text(json.dumps(rows))
    (D / f"summary{suf}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
