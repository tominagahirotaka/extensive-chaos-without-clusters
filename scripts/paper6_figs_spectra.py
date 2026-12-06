#!/usr/bin/env python3
"""Paper 6, Figs. 3-5 (2026-12-05), at (eps, eps K) = (0.44, -0.25). Inputs are stored outputs; nothing is integrated.

Fig. 3 (fig3_spectra): mean Lyapunov spectra (seeds 9001-9004, analysis/paper6_lyapspec/summary_specB.json,
        mean_spectrum) against (i - 1/2)/N for N = 10-200: (a) all 2N exponents, (b) the upper half. Dashed lines:
        lambda_01 and lambda_02 of a single element driven by the mean field (analysis/paper6_lambda0/compare_B.json) for
        N = 200.
Fig. 4 (fig4_dims): against N, (a) D_KY/N and the dimension D_M/N of Mori (Eq. (dmori) of paper 6; exponents with
        |lambda| <= 2e-3 counted as zero), and the number of positive exponents divided by N; (b) h_KS/N (sum of
        positive exponents) and lambda_01.
Fig. 5 (fig5_clv): localization Y2 of the covariant Lyapunov vectors (analysis/paper6_clv/clvB_N*_s*.json, Y2_mean,
        averaged over seeds) against j/N for N = 20-200, with the value 1/N of a uniformly spread vector.
Printed: the numbers quoted in Sec. IV.

  python3 scripts/paper6_figs_spectra.py -> analysis/paper6_figs/fig{3_spectra,4_dims,5_clv}.{pdf,png}
"""
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper6_figs"
ZERO = 2e-3


def shades(ns):
    cmap = plt.get_cmap("Blues")
    return {n: cmap(0.35 + 0.65 * k / max(len(ns) - 1, 1)) for k, n in enumerate(ns)}


def mori(sp):
    sp = np.asarray(sp)
    pos, neg = sp[sp > ZERO], sp[sp < -ZERO]
    m0 = int(np.sum(np.abs(sp) <= ZERO))
    return m0 + len(pos) * (1 + pos.mean() / abs(neg.mean())), len(pos), m0


def main():
    S = {r["N"]: r for r in json.loads((ROOT / "analysis/paper6_lyapspec/summary_specB.json").read_text())}
    L = {r["N"]: r for r in json.loads((ROOT / "analysis/paper6_lambda0/compare_B.json").read_text())}
    ns = sorted(S)
    col = shades(ns)
    OUT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for n in ns:
        sp = np.asarray(S[n]["mean_spectrum"]); x = (np.arange(1, len(sp) + 1) - 0.5) / n
        ax[0].plot(x, sp, color=col[n], lw=1.1, label=f"$N={n}$")
        ax[1].plot(x[:n + 2], sp[:n + 2], ".-", color=col[n], lw=0.8, ms=2)
    l1, l2 = L[200]["lam0_1"], L[200]["lam0_2"]
    for a_ in ax:
        a_.axhline(l1, color="#eb6834", ls="--", lw=0.9)
    ax[0].axhline(l2, color="#eb6834", ls="--", lw=0.9)
    ax[1].axhline(0, color="0.6", lw=0.6)
    ax[0].set_xlabel(r"$(i-1/2)/N$", fontsize=9); ax[1].set_xlabel(r"$(i-1/2)/N$", fontsize=9)
    ax[0].set_ylabel(r"$\lambda_i$", fontsize=9)
    ax[1].set_xlim(0, 1.05); ax[1].set_ylim(-0.02, 0.125)
    ax[0].set_title("(a)", fontsize=9, loc="left"); ax[1].set_title("(b)", fontsize=9, loc="left")
    ax[0].legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_spectra.{ext}", dpi=200)

    dky = [S[n]["dky"] / n for n in ns]; hks = [S[n]["hks"] / n for n in ns]; npos = [S[n]["npos"] / n for n in ns]
    dm = [mori(S[n]["mean_spectrum"])[0] / n for n in ns]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(ns, dky, "o-", color="#2a78d6", ms=4, lw=1, label=r"$D_{\rm KY}/N$")
    ax[0].plot(ns, dm, "s-", color="#0b3d82", mfc="white", ms=4, lw=1, label=r"$D_{\rm M}/N$")
    ax[0].plot(ns, npos, "^-", color="#7fb0e6", ms=4, lw=1, label="positive exponents / $N$")
    ax[0].set_ylim(0.75, 1.08)
    ax[1].plot(ns, hks, "o-", color="#2a78d6", ms=4, lw=1, label=r"$h_{\rm KS}/N$")
    ax[1].plot([n for n in ns if n in L], [L[n]["lam0_1"] for n in ns if n in L], "D--", color="#eb6834", ms=3.5,
               lw=0.9, label=r"$\lambda_{0,1}$")
    for a_, t in zip(ax, "ab"):
        a_.set_xscale("log"); a_.set_xlabel(r"$N$", fontsize=9); a_.set_title(f"({t})", fontsize=9, loc="left")
        a_.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_dims.{ext}", dpi=200)

    Y = defaultdict(list)
    for f in sorted((ROOT / "analysis/paper6_clv").glob("clvB_N*_s*.json")):
        r = json.loads(f.read_text())
        Y[r["N"]].append(np.asarray(r["Y2_mean"]))
    nc = sorted(Y); colc = shades(nc)
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for n in nc:
        y = np.mean(Y[n], axis=0); j = np.arange(1, len(y) + 1)
        ax.plot(j / n, y, color=colc[n], lw=1, label=f"$N={n}$")
        ax.plot([0, 1.05], [1 / n, 1 / n], ":", color=colc[n], lw=0.8)
    ax.set_yscale("log"); ax.set_xlim(0, 1.05)
    ax.set_xlabel(r"$j/N$", fontsize=9); ax.set_ylabel(r"$Y_2$", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_clv.{ext}", dpi=200)

    for n in ns:
        dmv, npv, m0 = mori(S[n]["mean_spectrum"])
        print(f"N {n:3d}: lam1 {S[n]['lam1']:.4f} npos {S[n]['npos']:.1f} DKY/N {S[n]['dky'] / n:.3f} DM/N {dmv / n:.3f} "
              f"hKS/N {S[n]['hks'] / n:.4f}" + (f" lam01 {L[n]['lam0_1']:.4f} lam02 {L[n]['lam0_2']:.3f} "
                                                 f"med_upper {L[n]['med_upper']:.4f} n_near1_01 {L[n]['n_near1_01']}"
                                                 if n in L else ""))
    for n in nc:
        y = np.mean(Y[n], axis=0)
        print(f"CLV N {n}: Y2(j=1) {y[0]:.3f}, middle (N/4<j<=3N/4) {y[n // 4:3 * n // 4].mean():.3f}, 1/N {1 / n:.4f}")


if __name__ == "__main__":
    main()
