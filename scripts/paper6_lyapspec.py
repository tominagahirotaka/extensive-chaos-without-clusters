#!/usr/bin/env python3
"""Paper 6, 2026-11-28: Lyapunov spectrum of the non-clustered chaos against N (eps = 0.45, eps*K = -0.4).

Random initial condition (as scripts/eps_cluster_ensemble.py, default_rng(seed)). After --skip time units, the full
system and --k tangent vectors are integrated together (RK4, h = 0.005, numba; the tangent equations use the exact
Jacobian: d vx = ((1 - x^2) vx - vy)/eps + K (mean(vx) - vx), d vy = eps (vx - gamma vy)). Every --qr time units the
vectors are orthonormalised by QR and log|R_ii| accumulated (Benettin / Shimada-Nagashima). The spectrum is averaged
over --T time units. Every 1000 time units the partial spectrum is stored, together with the number of groups
(tol 1e-3) and the largest exponent of that block, so that a run that has left the chaos can be cut.

  python3 scripts/paper6_lyapspec.py --N 20 --seed 9001 --T 2e4
Output: analysis/paper6_lyapspec/<tag>_N<N>_s<seed>.json (tag default spec)
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_lifetime import advance, groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B, G = 0.7, 0.5


@njit(cache=True)
def rhs(x, y, V, n, k, e, K, fx, fy, FV):
    m = 0.0
    for i in range(n):
        m += x[i]
    m /= n
    for i in range(n):
        fx[i] = (x[i] - x[i] ** 3 / 3 - y[i]) / e + K * (m - x[i])
        fy[i] = e * (x[i] + B - G * y[i])
    for j in range(k):
        mv = 0.0
        for i in range(n):
            mv += V[i, j]
        mv /= n
        for i in range(n):
            vx, vy = V[i, j], V[n + i, j]
            FV[i, j] = ((1 - x[i] * x[i]) * vx - vy) / e + K * (mv - vx)
            FV[n + i, j] = e * (vx - G * vy)


@njit(cache=True)
def step_block(x, y, V, n, k, e, K, h, nsteps):
    fx = np.empty((4, n)); fy = np.empty((4, n)); FV = np.empty((4, 2 * n, k))
    xt = np.empty(n); yt = np.empty(n); Vt = np.empty((2 * n, k))
    for _ in range(nsteps):
        for s in range(4):
            if s == 0:
                xt[:] = x; yt[:] = y; Vt[:, :] = V
            else:
                c = 0.5 * h if s < 3 else h
                for i in range(n):
                    xt[i] = x[i] + c * fx[s - 1, i]; yt[i] = y[i] + c * fy[s - 1, i]
                for i in range(2 * n):
                    for j in range(k):
                        Vt[i, j] = V[i, j] + c * FV[s - 1, i, j]
            rhs(xt, yt, Vt, n, k, e, K, fx[s], fy[s], FV[s])
        for i in range(n):
            x[i] += h / 6 * (fx[0, i] + 2 * fx[1, i] + 2 * fx[2, i] + fx[3, i])
            y[i] += h / 6 * (fy[0, i] + 2 * fy[1, i] + 2 * fy[2, i] + fy[3, i])
        for i in range(2 * n):
            for j in range(k):
                V[i, j] += h / 6 * (FV[0, i, j] + 2 * FV[1, i, j] + 2 * FV[2, i, j] + FV[3, i, j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eps", type=float, default=0.45)
    ap.add_argument("--q", type=float, default=-0.4)
    ap.add_argument("--k", type=int, default=0, help="number of exponents (0: all 2N)")
    ap.add_argument("--skip", type=float, default=5000.)
    ap.add_argument("--T", type=float, default=2e4)
    ap.add_argument("--qr", type=float, default=1.0)
    ap.add_argument("--tag", default="spec", help="output name prefix (2026-11-30)")
    a = ap.parse_args()
    n, e = a.N, a.eps
    K = a.q / e
    k = a.k or 2 * n
    h = 0.005
    rng = np.random.default_rng(a.seed)
    z = np.concatenate([rng.uniform(-2.5, 2.5, n), rng.uniform(-2.0, 2.0, n)])
    z = advance(z, n, e, K, h, int(round(a.skip / h)))
    g0 = groups(z, n, 1e-3)
    x, y = z[:n].copy(), z[n:].copy()
    V, _ = np.linalg.qr(np.random.default_rng(a.seed + 1).standard_normal((2 * n, k)))
    V = np.ascontiguousarray(V)
    S = np.zeros(k)
    blk = np.zeros(k)
    nq = int(round(a.qr / h))
    nblk = int(round(1000. / a.qr))
    t, hist = 0.0, []
    t0 = time.time()
    while t < a.T - 1e-9:
        blk[:] = 0
        for _ in range(nblk):
            step_block(x, y, V, n, k, e, K, h, nq)
            Q, R = np.linalg.qr(V)
            d = np.diag(R)
            blk += np.log(np.abs(d))
            V = np.ascontiguousarray(Q * np.sign(d))
        S += blk
        t += 1000.
        zz = np.concatenate([x, y])
        hist.append(dict(t=t, lam1_block=float(blk[0] / 1000.), ngroups=len(groups(zz, n, 1e-3)),
                         spec=(S / t).tolist()))
    res = dict(N=n, seed=a.seed, eps=e, q=a.q, k=k, skip=a.skip, T=a.T, qr=a.qr, groups_start=g0,
               spectrum=(S / t).tolist(), hist=hist, wall=time.time() - t0)
    out = ROOT / "analysis/paper6_lyapspec"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}_N{n}_s{a.seed}.json").write_text(json.dumps(res))
    sp = res["spectrum"]
    print(n, a.seed, "lam1", round(sp[0], 4), "positive", sum(v > 1e-3 for v in sp), "near0", sum(abs(v) < 1e-3 for v in sp),
          f"wall {res['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
