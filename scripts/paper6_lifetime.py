#!/usr/bin/env python3
"""Paper 6, 2026-11-24: lifetime of the non-clustered chaotic state against N (eps = 0.45, eps*K = -0.4, (0.7, 0.5)).

From the final state of a run of analysis/eps_cluster_ensemble/runs_<tag>.json (t = 4e4, or 1.6e5 for p5long045), the
full system is integrated (RK4, h = 0.005, numba) up to --tmax further time units. Every --check time units the
elements are grouped (single linkage, max norm of (x, y) below --tol). The chaos is taken to have ended at the first of
two consecutive checks with at most --maxgroups groups; the run then stops. Recorded: escape time (time after the start
state, None if not reached), groups at the end, and the number of groups at every check (thinned).

  python3 scripts/paper6_lifetime.py --tag p6smallN_N10 --seed 7003 --tmax 1e6
Output: analysis/paper6_lifetime/life_<tag>_s<seed>.json
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
B, G = 0.7, 0.5


@njit(cache=True)
def advance(z, n, e, K, h, nsteps):
    x = z[:n].copy()
    y = z[n:].copy()
    kx = np.empty((4, n))
    ky = np.empty((4, n))
    xt = np.empty(n)
    yt = np.empty(n)
    for _ in range(nsteps):
        for s in range(4):
            if s == 0:
                for i in range(n):
                    xt[i] = x[i]; yt[i] = y[i]
            else:
                c = 0.5 * h if s < 3 else h
                for i in range(n):
                    xt[i] = x[i] + c * kx[s - 1, i]; yt[i] = y[i] + c * ky[s - 1, i]
            m = 0.0
            for i in range(n):
                m += xt[i]
            m /= n
            for i in range(n):
                kx[s, i] = (xt[i] - xt[i] ** 3 / 3 - yt[i]) / e + K * (m - xt[i])
                ky[s, i] = e * (xt[i] + B - G * yt[i])
        for i in range(n):
            x[i] += h / 6 * (kx[0, i] + 2 * kx[1, i] + 2 * kx[2, i] + kx[3, i])
            y[i] += h / 6 * (ky[0, i] + 2 * ky[1, i] + 2 * ky[2, i] + ky[3, i])
    out = np.empty(2 * n)
    out[:n] = x
    out[n:] = y
    return out


def groups(z, n, tol):
    """Group sizes: sort by x, join neighbours within tol in x, then split each run by y within tol (adequate here:
    groups are tight clumps, elements of different groups differ by much more than tol)."""
    o = np.argsort(z[:n])
    xs, ys = z[:n][o], z[n:][o]
    sizes, cur = [], [0]
    for k in range(1, n):
        if xs[k] - xs[k - 1] < tol:
            cur.append(k)
        else:
            sizes += split_y(ys[cur], tol)
            cur = [k]
    sizes += split_y(ys[cur], tol)
    return sorted(sizes, reverse=True)


def split_y(yv, tol):
    yv = np.sort(yv)
    out, c = [], 1
    for k in range(1, len(yv)):
        if yv[k] - yv[k - 1] < tol:
            c += 1
        else:
            out.append(c)
            c = 1
    out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tmax", type=float, default=1e6)
    ap.add_argument("--check", type=float, default=1000.)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--maxgroups", type=int, default=4)
    a = ap.parse_args()
    r = next(x for x in json.loads((ROOT / f"analysis/eps_cluster_ensemble/runs_{a.tag}.json").read_text())
             if x["seed"] == a.seed)
    e, K = float(r["eps"]), float(r["K"])
    z = np.array(r["final_state"], float)
    n = z.size // 2
    h = 0.005
    nst = int(round(a.check / h))
    t, low, esc, hist = 0.0, 0, None, []
    t0 = time.time()
    while t < a.tmax:
        z = advance(z, n, e, K, h, nst)
        t += a.check
        g = groups(z, n, a.tol)
        hist.append(len(g))
        if len(g) <= a.maxgroups:
            low += 1
            if low == 2:
                esc = t - a.check
                break
        else:
            low = 0
    res = dict(tag=a.tag, seed=a.seed, N=n, eps=e, q=e * K, tmax=a.tmax, check=a.check, tol=a.tol,
               maxgroups=a.maxgroups, escape=esc, t_end=t, groups_end=groups(z, n, a.tol),
               ngroups=hist if len(hist) <= 400 else hist[::len(hist) // 400 + 1], wall=time.time() - t0)
    out = ROOT / "analysis/paper6_lifetime"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"life_{a.tag}_s{a.seed}.json").write_text(json.dumps(res))
    print(a.tag, a.seed, n, "escape", esc, "groups_end", res["groups_end"][:6], f"wall {res['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
