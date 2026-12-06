#!/usr/bin/env python3
"""Paper 6, 2026-11-28: summary of scripts/paper6_life2.py runs.

rand_*  (random initial conditions): per N, runs, runs never chaotic, chaotic runs, escapes before tmax, censored
        exponential tau = sum(observed) / escapes with a 95% chi-square interval, the same counted only after the
        chaos has lasted 1e4 (tau_late, removes start-up effects), and the end states of escaped runs (group sizes).
n5long_* (N = 5, tmax 1e8): the same.
sub*     (start on a cluster subspace, perturbation 1e-6): per (N, partition), runs that stayed non-chaotic, and the
        group sizes at the end.

  python3 scripts/paper6_life2_summary.py -> analysis/paper6_life2/summary_{rand,sub}.txt/.json, fig_tau_N.png/pdf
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


def tau_est(obs, esc):
    k, tot = int(sum(esc)), float(sum(obs))
    lo = 2 * tot / chi2.ppf(0.975, 2 * k + 2)
    if k == 0:
        return None, lo, None
    return tot / k, lo, 2 * tot / chi2.ppf(0.025, 2 * k)


ROBUST = {}
for _g in sorted(D.glob("robust_rand*.json")):  # robust_rand{,b,c}_N*.json and robust_randd_late.json (2026-12-06)
    ROBUST.update(json.loads(_g.read_text())["runs"])


def verdict(rb):
    """Verdict on a displaced end state (2026-12-05, paper 6 Sec. II G): "chaos" if the mean window lambda over the
    last ten windows exceeds 0.03, "kept" if not and the groups at the end equal those at the start, else "changed".
    The verdict stored by paper6_endrobust.py ("chaos" if any single window exceeds 0.03) also fires on the window
    just after the displacement while the state relaxes back; it is not used."""
    if rb is None:
        return None
    lam = np.asarray(rb["lams"], float)
    if lam.size and lam[-10:].mean() > 0.03:
        return "chaos"
    return "kept" if rb["groups_end"] == rb["groups_start"] else "changed"


def load(f):
    """Read a run; for runs made before the --confirm check, an escape counts only if no stored window after it is
    chaotic; otherwise the run is treated as still chaotic (censored) at t_end. If the end state was tested by
    scripts/paper6_endrobust.py and the chaos came back after a displacement of 1e-10 (verdict() == "chaos", 2026-12-05:
    judged on the last ten windows), the run is censored at the escape time."""
    r = json.loads(f.read_text())
    r["unconfirmed"] = False
    r["artefact"] = False
    rb = ROBUST.get(f.stem)
    if verdict(rb) == "chaos" and r["escape"] is not None:
        r["artefact"] = True
        r["observed"] = r["escape"] - r["onset"]
        r["escape"], r["lifetime"] = None, None
        return r
    if r["escape"] is not None and "confirm" in r and \
            r["t_end"] < r["escape"] + (r["nlow"] + r["confirm"]) * r["check"] - 1e-6:
        # tmax was reached before the confirmation windows were run: not confirmed, censored at t_end
        r["unconfirmed"] = True
        r["escape"], r["lifetime"] = None, None
        r["observed"] = r["t_end"] - r["onset"]
        return r
    if r["escape"] is not None and "confirm" not in r:
        after = [hw for hw in r["hist"] if hw[0] > r["escape"]]
        if any(hw[1] > r["lamthr"] for hw in after):
            r["unconfirmed"] = True
            r["escape"], r["lifetime"] = None, None
            r["observed"] = r["t_end"] - r["onset"]
    return r


def end_label(r):
    g = r["groups_end"]
    return ":".join(map(str, g)) if len(g) <= 6 else f"{len(g)} groups"


def rand_summary(prefix, out):
    by = defaultdict(list)
    for f in sorted(D.glob(f"{prefix}_N*_s*.json")):  # sorted: output independent of the file listing (2026-12-05)
        r = load(f)
        by[r["N"]].append(r)
    rows, lines = [], ["N runs never_chaotic chaotic escaped | tau (95%) | tau_late (after 1e4) | escaped to (top)"]
    for N in sorted(by):
        rr = by[N]
        ch = [r for r in rr if r["onset"] is not None]
        esc = [r["escape"] is not None for r in ch]
        obs = [r["observed"] for r in ch]
        tau, lo, hi = tau_est(obs, esc)
        late = [r for r in ch if r["observed"] > 1e4]
        tl, tll, tlh = tau_est([r["observed"] - 1e4 for r in late], [r["escape"] is not None for r in late])
        ends = Counter(end_label(r) for r in ch if r["escape"] is not None)
        never = Counter(end_label(r) for r in rr if r["onset"] is None)
        row = dict(N=N, runs=len(rr), never_chaotic=len(rr) - len(ch), never_ends=dict(never.most_common()),
                   chaotic=len(ch), escaped=sum(esc), tmax=rr[0]["tmax"], tau=tau, tau_lo=lo, tau_hi=hi,
                   tau_late=tl, tau_late_lo=tll, tau_late_hi=tlh, late_runs=len(late),
                   lifetimes=sorted(r["lifetime"] for r in ch if r["lifetime"] is not None),
                   ends=dict(ends.most_common()), unconfirmed=sum(r["unconfirmed"] for r in rr),
                   false_escapes=sum(len(r.get("false_escapes", [])) for r in rr),
                   artefact=sum(r["artefact"] for r in rr),
                   robust_checked=sum(f"{prefix}_N{N}_s{r['seed']}" in ROBUST for r in rr))
        rows.append(row)
        f = (lambda a, b, c: f"{a:.3g} ({b:.3g}-{c:.3g})" if a else f"> {b:.3g}")
        lines.append(f"{N:3d} {len(rr):4d} {len(rr) - len(ch):4d} {len(ch):4d} {sum(esc):4d} | {f(tau, lo, hi)} | "
                     f"{f(tl, tll, tlh)} | {dict(ends.most_common(4))} | unconf {row['unconfirmed']} false {row['false_escapes']} "
                     f"artefact {row['artefact']}/{row['robust_checked']}")
    (D / f"summary_{out}.json").write_text(json.dumps(rows))
    (D / f"summary_{out}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def sub_summary():
    rob = {}
    for g in sorted(D.glob("robust_sub_N*.json")):
        rob.update(json.loads(g.read_text())["runs"])
    by = defaultdict(list)
    for f in sorted(D.glob("sub*_N*_s*.json")):
        r = load(f)
        part = f.name.split("_N")[0][3:]
        by[(r["N"], part)].append(r)
    rows, lines = [], ["N partition runs stayed_regular | end states of regular runs | end states of chaotic runs | "
                       "robustness of the regular end states (1e-10 displacement, 5e4)"]
    for (N, part) in sorted(by, key=lambda k: (k[0], [-int(x) for x in k[1].split("-")])):
        rr = by[(N, part)]
        reg = [r for r in rr if r["onset"] is None or r["escape"] is not None]
        chaotic = [r for r in rr if r["onset"] is not None and r["escape"] is None]
        e1 = Counter(end_label(r) for r in reg)
        e2 = Counter(end_label(r) for r in chaotic)
        kept = Counter(end_label(r) for r in reg if verdict(rob.get(f"sub{part}_N{N}_s{r['seed']}")) == "kept")
        art = Counter(end_label(r) for r in reg if verdict(rob.get(f"sub{part}_N{N}_s{r['seed']}")) == "chaos")
        rows.append(dict(N=N, part=part, runs=len(rr), regular=len(reg), regular_ends=dict(e1.most_common()),
                         robust_kept=dict(kept.most_common()), artefact=dict(art.most_common()),
                         chaotic_ends=dict(e2.most_common()),
                         regular_direct=sum(r["onset"] is None for r in rr)))
        lines.append(f"{N:3d} {part:12s} {len(rr):3d} {len(reg):3d} (direct {sum(r['onset'] is None for r in rr)}) "
                     f"| {dict(e1.most_common(4))} | {dict(e2.most_common(3))} | kept {dict(kept)} artefact {dict(art)}")
    (D / "summary_sub.json").write_text(json.dumps(rows))
    (D / "summary_sub.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def fig(rows):
    """tau against N, marker by N mod 4 (lifetime from the first chaotic window, all chaotic runs)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    style = {0: ("o", "N = 4k (equal four-cluster state exists)"), 1: ("^", "N = 4k + 1"),
             2: ("s", "N = 4k + 2"), 3: ("D", "N = 4k + 3")}
    for m, (mk, lab) in style.items():
        rr = [r for r in rows if r["tau"] and r["N"] % 4 == m]
        N = np.array([r["N"] for r in rr])
        t = np.array([r["tau"] for r in rr])
        lo = np.array([r["tau_lo"] for r in rr])
        hi = np.array([r["tau_hi"] for r in rr])
        ax.errorbar(N, t, yerr=[t - lo, hi - t], fmt=mk + "-", ms=3.5, lw=0.7, capsize=0, label=lab)
    for r in rows:
        if not r["tau"]:
            ax.plot(r["N"], r["tau_lo"], "v", color="0.3", ms=6)
            ax.annotate(f"N = {r['N']}: no escape, 95% lower bound", (r["N"], r["tau_lo"]), fontsize=6,
                        xytext=(4, -3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel(r"mean lifetime $\tau$ of the chaos")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.set_title(r"random initial conditions, 100 runs per N; $\varepsilon$ = 0.45, $\varepsilon K$ = $-$0.4",
                 fontsize=7, loc="left")
    fig.savefig(D / "fig_tau_N.png", dpi=200)
    fig.savefig(D / "fig_tau_N.pdf")


def main():
    rows = rand_summary("rand", "rand")
    if list(D.glob("n5long_N*.json")):
        rand_summary("n5long", "n5long")
    if list(D.glob("n5long2_N*.json")):
        rand_summary("n5long2", "n5long2")
    if list(D.glob("n5many_N*.json")):
        rand_summary("n5many", "n5many")
    if list(D.glob("sub*_N*.json")):
        sub_summary()
    if rows:
        fig(rows)


if __name__ == "__main__":
    main()
