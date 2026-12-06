#!/usr/bin/env python3
"""Paper 6, 2026-11-29: lifetime map of the non-clustered chaos over (eps, eps*K), N = 20 and 50
(runs of scripts/paper6_life2.py with tag map_e<eps>_q<eps*K>, 16 random initial conditions per point, tmax 1e6).

Per point and N: runs found, runs that became chaotic (an onset), escapes (same rules as
scripts/paper6_life2_summary.py: load()), the censored exponential tau with 95% interval (a lower bound only if no
run escaped), and the most frequent end states of the escaped runs.
Output: analysis/paper6_map/summary.txt, summary.json, fig_map.{pdf,png}
"""
from pathlib import Path
from collections import Counter, defaultdict
import json
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_life2_summary import load, tau_est, end_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "analysis/paper6_life2"
D = ROOT / "analysis/paper6_map"
PAT = re.compile(r"map_e([0-9.]+)_q(-[0-9.]+)_N(\d+)_s(\d+)")


def r_check(r):
    return 1000.0  # window length of the runs (--check); a lifetime below it means only the first window was chaotic


def main():
    by = defaultdict(list)
    for f in sorted(DL.glob("map_e*_q*_N*_s*.json")):  # sorted: ties in most_common independent of the listing (2026-12-05)
        m = PAT.fullmatch(f.stem)
        by[(int(m[3]), float(m[1]), float(m[2]))].append(load(f))
    rows = []
    for (N, e, q), rs in sorted(by.items()):
        ch = [r for r in rs if r["onset"] is not None]
        obs = [r["observed"] for r in ch]; esc = [r["escape"] is not None for r in ch]
        tau, lo, hi = tau_est(obs, esc) if ch else (None, None, None)
        ends = Counter(end_label(r) for r in ch if r["escape"] is not None).most_common(3)
        nev = Counter(end_label(r) for r in rs if r["onset"] is None).most_common(2)
        rows.append(dict(N=N, eps=e, q=q, runs=len(rs), chaotic=len(ch), escaped=int(sum(esc)), tau=tau, lo=lo, hi=hi,
                         ends=ends, never_chaotic_ends=nev))
    (D / "summary.json").write_text(json.dumps(rows))
    lines = []
    for N in sorted({r["N"] for r in rows}):
        lines.append(f"N = {N}: per point  runs chaotic escaped | tau [95%] (>lo if none escaped) | escaped to | never-chaotic runs ended in")
        for r in [r for r in rows if r["N"] == N]:
            if r["chaotic"] == 0:
                t = "no chaos"
            elif r["tau"] is None:
                t = f"> {r['lo']:.2e}"
            elif r["tau"] < r_check(r):
                t = "< 1e3 (one chaotic window)"
            else:
                t = f"{r['tau']:.2e} [{r['lo']:.1e}, {r['hi']:.1e}]"
            lines.append(f"  eps {r['eps']:.3f} q {r['q']:+.2f}  {r['runs']:2d} {r['chaotic']:2d} {r['escaped']:2d} | {t:28s} | "
                         + ", ".join(f"{k} x{v}" for k, v in r["ends"]) + " | "
                         + ", ".join(f"{k} x{v}" for k, v in r["never_chaotic_ends"]))
    (D / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    Ns = sorted({r["N"] for r in rows})
    eps = sorted({r["eps"] for r in rows}); qs = sorted({r["q"] for r in rows})
    fig, ax = plt.subplots(1, len(Ns) + 1, figsize=(5 * (len(Ns) + 1), 4.2), squeeze=False)
    ax = ax[0]
    grids = {}
    for k, N in enumerate(Ns):
        G = np.full((len(qs), len(eps)), np.nan); F = np.zeros_like(G); C = np.zeros_like(G, dtype=bool)
        for r in rows:
            if r["N"] != N:
                continue
            i, j = qs.index(r["q"]), eps.index(r["eps"])
            F[i, j] = r["chaotic"] / max(r["runs"], 1)
            if r["chaotic"]:
                v = r["tau"] if r["tau"] is not None else r["lo"]
                G[i, j] = np.log10(max(v, 100.0)); C[i, j] = r["tau"] is None  # tau < 1e3: floor at 1e2
        grids[N] = G
        im = ax[k].pcolormesh(np.arange(len(eps) + 1), np.arange(len(qs) + 1), G, cmap="viridis", vmin=2, vmax=7)
        for i in range(len(qs)):
            for j in range(len(eps)):
                if C[i, j]:
                    ax[k].text(j + 0.5, i + 0.5, ">", ha="center", va="center", fontsize=6, color="w")
                elif F[i, j] == 0:
                    ax[k].text(j + 0.5, i + 0.5, "·", ha="center", va="center", fontsize=6, color="0.5")
        fig.colorbar(im, ax=ax[k], label="log10 tau ('>': no escape, lower bound; floor 2)")
        ax[k].set_title(f"(abc'[k]) N={N}: lifetime of the non-clustered chaos".replace("(abc'[k])", f"({'abc'[k]})"), fontsize=8, loc="left")
    if len(Ns) >= 2:
        R = grids[Ns[-1]] - grids[Ns[0]]
        im = ax[-1].pcolormesh(np.arange(len(eps) + 1), np.arange(len(qs) + 1), R, cmap="RdBu_r", vmin=-2, vmax=2)
        fig.colorbar(im, ax=ax[-1], label=f"log10 tau(N={Ns[-1]}) - log10 tau(N={Ns[0]})")
        ax[-1].set_title(f"({'abc'[len(Ns)]}) growth of tau from N={Ns[0]} to {Ns[-1]}", fontsize=8, loc="left")
    for a in ax:
        a.set_xticks(np.arange(len(eps))[::2] + 0.5); a.set_xticklabels([f"{e:.3f}" for e in eps[::2]], rotation=90, fontsize=6)
        a.set_yticks(np.arange(len(qs)) + 0.5); a.set_yticklabels([f"{q:.2f}" for q in qs], fontsize=6)
        a.set_xlabel("eps"); a.set_ylabel("eps*K")
    fig.tight_layout()
    fig.savefig(D / "fig_map.pdf"); fig.savefig(D / "fig_map.png", dpi=130)


if __name__ == "__main__":
    main()
