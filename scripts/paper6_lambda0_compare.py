#!/usr/bin/env python3
"""Paper 6, 2026-11-29: compare the full Lyapunov spectra (analysis/paper6_lyapspec) with the exponents
(lambda0_1, lambda0_2) of a single unit driven by the mean field (analysis/paper6_lambda0), same N, seeds and T.

Runs in which the chaos ended (some 1000-unit block with lam1 <= 0.03) are left out of both sets, as in
scripts/paper6_lyapspec_fig.py. Check of the two codes: the sum of the full spectrum must equal
N (lambda0_1 + lambda0_2) + K (the trace of the full Jacobian differs from the sum of the driven-unit traces by K,
from the self term K/N of the mean field), up to sampling differences between the two trajectories.
Reported per N: lambda0_1, lambda0_2 (mean over runs and units); the number of exponents within 0.005 and 0.01 of
lambda0_1 and of lambda0_2; the median of the upper and of the lower half of the spectrum (i <= N, i > N); the
exponents above the upper bulk (lambda_i - lambda0_1 > 0.01) and below the lower bulk.
Output: analysis/paper6_lambda0/compare.txt, compare.json, fig_lambda0.{pdf,png}
"""
from pathlib import Path
from collections import defaultdict
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "analysis/paper6_lyapspec"
D0 = ROOT / "analysis/paper6_lambda0"


def ok(d):
    return all(h["lam1_block"] > 0.03 for h in d["hist"])


def main():
    # 2026-12-02: options for the point (0.44, -0.25): --spec-tag specB --lam0-tag lam0B --eps 0.44 --q -0.25 --suffix _B
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-tag", default="spec")
    ap.add_argument("--lam0-tag", default="lam0")
    ap.add_argument("--eps", type=float, default=0.45)
    ap.add_argument("--q", type=float, default=-0.4)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    K = a.q / a.eps
    spec, lam0 = defaultdict(list), defaultdict(list)
    for f in sorted(DS.glob(f"{a.spec_tag}_N*_s9*.json")):
        d = json.loads(f.read_text())
        if ok(d):
            spec[d["N"]].append(np.array(d["spectrum"]))
    for f in sorted(D0.glob(f"{a.lam0_tag}_N*_s9*.json")):
        d = json.loads(f.read_text())
        if ok(d):
            lam0[d["N"]].append(np.array(d["lam0"]))
    rows, lines = [], ["N  nspec nlam0  lam0_1   lam0_2  | sum(spec)  N(l01+l02)+K | n(|l-l01|<.005) n(<.01) median(i<=N) "
                       "| n(|l-l02|<.05) median(i>N) | above upper bulk (>l01+.01) below lower bulk (<l02-.1)"]
    for N in sorted(set(spec) & set(lam0)):
        S = np.array(spec[N]); m = S.mean(0)
        l0 = np.array(lam0[N]).mean(0)
        up, lo = m[:N], m[N:]
        r = dict(N=N, nspec=len(S), nlam0=len(lam0[N]), lam0_1=float(l0[0]), lam0_2=float(l0[1]),
                 sum_spec=float(m.sum()), sum_pred=float(N * (l0[0] + l0[1]) + K),
                 n_near1_005=int((abs(m - l0[0]) < 0.005).sum()), n_near1_01=int((abs(m - l0[0]) < 0.01).sum()),
                 med_upper=float(np.median(up)), n_near2_05=int((abs(m - l0[1]) < 0.05).sum()),
                 med_lower=float(np.median(lo)), n_above=int((m > l0[0] + 0.01).sum()),
                 n_below=int((m < l0[1] - 0.1).sum()), top=m[:8].tolist(), mean_spectrum=m.tolist())
        rows.append(r)
        lines.append(f"{N:3d} {r['nspec']:3d} {r['nlam0']:3d}  {r['lam0_1']:.4f} {r['lam0_2']:.4f} | {r['sum_spec']:9.3f} "
                     f"{r['sum_pred']:9.3f} | {r['n_near1_005']:4d} {r['n_near1_01']:4d}  {r['med_upper']:.4f} | "
                     f"{r['n_near2_05']:4d} {r['med_lower']:.4f} | {r['n_above']:3d} {r['n_below']:3d}")
    (D0 / f"compare{a.suffix}.json").write_text(json.dumps(rows))
    (D0 / f"compare{a.suffix}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    cmap = plt.get_cmap("viridis")
    for c, r in enumerate(rows):
        N, m = r["N"], np.array(r["mean_spectrum"])
        i = (np.arange(1, m.size + 1) - 0.5) / N
        col = cmap(c / max(len(rows) - 1, 1))
        ax[0].plot(i, m, "-", color=col, lw=1, label=f"N={N}")
        ax[1].plot(i, m, ".-", color=col, lw=0.6, ms=2)
        ax[2].plot(i, m, ".-", color=col, lw=0.6, ms=2)
    l01 = np.mean([r["lam0_1"] for r in rows]); l02 = np.mean([r["lam0_2"] for r in rows])
    for axi in ax:
        axi.axhline(l01, color="r", lw=0.7, ls="--"); axi.axhline(l02, color="r", lw=0.7, ls=":")
        axi.set_xlabel("(i - 1/2)/N")
    ax[0].set_ylabel("lambda_i"); ax[0].legend(fontsize=6, frameon=False)
    ax[0].set_title("(a) spectra; red: lambda0_1 (--), lambda0_2 (..)", fontsize=8, loc="left")
    ax[1].set_xlim(0, 1.1); ax[1].set_ylim(-0.03, 0.15); ax[1].axhline(0, color="0.6", lw=0.5)
    ax[1].set_title("(b) upper half, close-up", fontsize=8, loc="left")
    ax[2].set_xlim(0.9, 2.0); ax[2].set_ylim(l02 - 0.6, l02 + 0.3)
    ax[2].set_title("(c) lower half, close-up", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(D0 / f"fig_lambda0{a.suffix}.pdf"); fig.savefig(D0 / f"fig_lambda0{a.suffix}.png", dpi=130)


if __name__ == "__main__":
    main()
