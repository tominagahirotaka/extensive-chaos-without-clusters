#!/usr/bin/env python3
"""Paper 6, 2026-11-28: lifetime of the non-clustered chaos from random initial conditions, judged by a running
Lyapunov exponent (eps = 0.45, eps*K = -0.4, (beta, gamma) = (0.7, 0.5) unless given).

Initial condition as scripts/eps_cluster_ensemble.py (x uniform in [-2.5, 2.5], y uniform in [-2, 2], numpy
default_rng(seed)). The full system (RK4, h = 0.005, numba) is integrated together with a shadow copy displaced by
1e-8 and renormalised every 10 time units. For every window of --check time units the mean growth rate lam_w of the
separation and the group sizes (tol 1e-3, max norm in (x, y)) at the window end are stored.

Classification of a window: chaotic if lam_w > --lamthr (0.03). The state is taken to be non-chaotic from the first of
--nlow consecutive non-chaotic windows (default 3). Recorded: onset (end of the first chaotic window, None if none),
escape (start of the first run of nlow non-chaotic windows after the onset, None if not reached before tmax),
lifetime = escape - onset, group sizes at the end, and the per-window history (thinned to <= 2000 entries).
The run stops --confirm windows after the escape (default 20), or at tmax. If a chaotic window appears in between,
the escape is cancelled (kept in false_escapes) and the run goes on. (Runs made before 2026-11-28 10:40 stopped 3
windows after the escape without this check; the summary confirms their escapes from the stored windows.)

  python3 scripts/paper6_life2.py --N 15 --seed 8001 --tmax 1e6 --tag life2
Output: analysis/paper6_life2/<tag>_N<N>_s<seed>.json
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_lifetime import advance, groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eps", type=float, default=0.45)
    ap.add_argument("--q", type=float, default=-0.4, help="eps*K")
    ap.add_argument("--tmax", type=float, default=1e6)
    ap.add_argument("--check", type=float, default=1000.)
    ap.add_argument("--lamthr", type=float, default=0.03)
    ap.add_argument("--nlow", type=int, default=3)
    ap.add_argument("--confirm", type=int, default=20, help="windows run after an escape; chaos returning cancels it")
    ap.add_argument("--tag", default="life2")
    ap.add_argument("--init", default=None, help="optional JSON file with a start state (list of 2N numbers)")
    a = ap.parse_args()
    n, e = a.N, a.eps
    K = a.q / e
    if a.init:
        z = np.array(json.loads(Path(a.init).read_text()), float)
    else:
        rng = np.random.default_rng(a.seed)
        z = np.concatenate([rng.uniform(-2.5, 2.5, n), rng.uniform(-2.0, 2.0, n)])
    h, d0, ren = 0.005, 1e-8, 10.
    v = np.random.default_rng(10 ** 6 + a.seed).standard_normal(2 * n)
    w = z + d0 * v / np.linalg.norm(v)
    nren = int(round(a.check / ren))
    sren = int(round(ren / h))
    t, onset, esc, low, hist, false_esc = 0.0, None, None, 0, [], []
    t0 = time.time()
    stop_at = a.tmax
    while t < stop_at - 1e-9:
        s = 0.0
        for _ in range(nren):
            z = advance(z, n, e, K, h, sren)
            w = advance(w, n, e, K, h, sren)
            d = np.linalg.norm(w - z)
            if d == 0.0:  # shadow collapsed onto the orbit (cannot happen generically); restart it
                v = np.random.default_rng(int(t) + a.seed).standard_normal(2 * n)
                w = z + d0 * v / np.linalg.norm(v)
                continue
            s += np.log(d / d0)
            w = z + (w - z) * d0 / d
        t += a.check
        lam = s / a.check
        g = groups(z, n, 1e-3)
        hist.append([t, round(lam, 4), len(g)])
        if lam > a.lamthr:
            if onset is None:
                onset = t
            low = 0
            if esc is not None:  # chaos came back: the escape was a regular-looking episode; cancel it
                false_esc.append(esc)
                esc, stop_at = None, a.tmax
        elif onset is not None:
            low += 1
            if low == a.nlow and esc is None:
                esc = t - a.nlow * a.check
                stop_at = min(a.tmax, t + a.confirm * a.check)
    res = dict(N=n, seed=a.seed, eps=e, q=a.q, tmax=a.tmax, check=a.check, lamthr=a.lamthr, nlow=a.nlow,
               onset=onset, escape=esc, lifetime=(esc - onset) if esc is not None else None,
               observed=((esc if esc is not None else t) - onset) if onset is not None else None,
               confirm=a.confirm, false_escapes=false_esc, t_end=t, groups_end=groups(z, n, 1e-3), lam_last=hist[-1][1],
               hist=hist if len(hist) <= 2000 else hist[::len(hist) // 2000 + 1], wall=time.time() - t0,
               init=a.init, final_state=z.tolist())
    out = ROOT / "analysis/paper6_life2"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}_N{n}_s{a.seed}.json").write_text(json.dumps(res))
    print(a.tag, n, a.seed, "onset", onset, "escape", esc, "groups_end", res["groups_end"][:6],
          f"wall {res['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
