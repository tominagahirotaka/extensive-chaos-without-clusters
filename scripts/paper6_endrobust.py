#!/usr/bin/env python3
"""Paper 6, 2026-11-28: are the end states of the escaped runs real attractors, or kept only by exact numerical
coincidence of the elements of a cluster?

For every run file given (analysis/paper6_life2/*.json with an escape), the final state is displaced by --noise
(independent normal numbers on every coordinate, default 1e-10), then integrated for --T time units (RK4, h = 0.005,
numba) with a shadow copy (1e-8, renormalised every 10) as in scripts/paper6_life2.py. Per window of 1000: the
growth rate and the number of groups (tol 1e-3). Verdict "kept" if every window has lam <= 0.03 and the group sizes at
the end equal those at the start; "chaos" if some window has lam > 0.03; "changed" otherwise (another regular state).

  python3 scripts/paper6_endrobust.py --out analysis/paper6_life2/robust_rand_N8.json analysis/paper6_life2/rand_N8_s*.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_lifetime import advance, groups  # noqa: E402


def check(r, T, noise, seed):
    n, e = r["N"], r["eps"]
    K = r["q"] / e
    z = np.array(r["final_state"], float)
    g0 = groups(z, n, 1e-3)
    rng = np.random.default_rng(seed)
    z = z + noise * rng.standard_normal(2 * n)
    v = rng.standard_normal(2 * n)
    w = z + 1e-8 * v / np.linalg.norm(v)
    lams, ng = [], []
    for _ in range(int(round(T / 1000))):
        s = 0.0
        for _ in range(100):
            z = advance(z, n, e, K, 0.005, 2000)
            w = advance(w, n, e, K, 0.005, 2000)
            d = np.linalg.norm(w - z)
            s += np.log(d / 1e-8)
            w = z + (w - z) * 1e-8 / d
        lams.append(round(s / 1000, 4))
        ng.append(len(groups(z, n, 1e-3)))
    g1 = groups(z, n, 1e-3)
    if any(x > 0.03 for x in lams):
        verdict = "chaos"
    elif g1 == g0:
        verdict = "kept"
    else:
        verdict = "changed"
    first_chaos = next(((k + 1) * 1000 for k, x in enumerate(lams) if x > 0.03), None)
    return dict(groups_start=g0, groups_end=g1, verdict=verdict, first_chaos=first_chaos, lams=lams, ngroups=ng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--T", type=float, default=5e4)
    ap.add_argument("--noise", type=float, default=1e-10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--regular-too", action="store_true",
                    help="also check runs that were never chaotic (onset None), e.g. the cluster-subspace runs")
    a = ap.parse_args()
    res = {}
    for f in a.files:
        r = json.loads(Path(f).read_text())
        if a.regular_too and r["onset"] is None:
            pass
        elif r.get("escape") is None or "confirm" not in r and r["onset"] is not None and \
                any(hw[1] > r["lamthr"] for hw in r["hist"] if hw[0] > r["escape"]):
            continue
        c = check(r, a.T, a.noise, r["seed"])
        res[Path(f).stem] = c
        print(Path(f).stem, ":".join(map(str, c["groups_start"])), c["verdict"], c["first_chaos"], flush=True)
    Path(a.out).write_text(json.dumps(dict(T=a.T, noise=a.noise, runs=res)))


if __name__ == "__main__":
    main()
