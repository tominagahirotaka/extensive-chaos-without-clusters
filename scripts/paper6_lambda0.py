#!/usr/bin/env python3
"""Paper 6, 2026-11-29: Lyapunov exponents lambda0_1 >= lambda0_2 of a single FHN unit driven by the mean field,
measured along the non-clustered chaos (eps = 0.45, eps*K = -0.4), for comparison with the bulk of the full spectrum
(Takeuchi et al., PRL 107, 124101 (2011): in globally coupled identical units the bulk converges to the exponent of a
single unit forced by the mean field).

Same initial condition, transient (--skip) and integrator as scripts/paper6_lyapspec.py (RK4, h = 0.005). Along the
full trajectory, every unit i carries its own pair of tangent vectors in its 2-d (x_i, y_i) space with the mean field
m(t) treated as an external signal:
    d ux = ((1 - x_i^2) ux - uy)/eps - K ux,   d uy = eps (ux - gamma uy).
Every --qr time units each pair is Gram-Schmidt orthonormalised and the logs are accumulated, so that every unit gives
an estimate of (lambda0_1, lambda0_2) over the same time interval. Also carried: one tangent vector of the full system
(largest exponent lam1, to check that the run stays chaotic). Every 1000 time units the block values are stored.

  python3 scripts/paper6_lambda0.py --N 40 --seed 9001 --T 2e4
Output: analysis/paper6_lambda0/<tag>_N<N>_s<seed>.json (tag lam0 by default; 2026-12-02: tag lam0B for
eps = 0.44, eps*K = -0.25, the point of scripts/paper6_lyapspec.py --tag specB)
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
def rhs(x, y, U, W, n, e, K, fx, fy, FU, FW):
    """x, y: state; U[i, 0:2, 0:2]: per-unit tangent pair (rows ux, uy; columns vector 1, 2); W: full tangent (2n)."""
    m = 0.0
    mw = 0.0
    for i in range(n):
        m += x[i]
        mw += W[i]
    m /= n
    mw /= n
    for i in range(n):
        fx[i] = (x[i] - x[i] ** 3 / 3 - y[i]) / e + K * (m - x[i])
        fy[i] = e * (x[i] + B - G * y[i])
        a = 1 - x[i] * x[i]
        for j in range(2):
            ux, uy = U[i, 0, j], U[i, 1, j]
            FU[i, 0, j] = (a * ux - uy) / e - K * ux
            FU[i, 1, j] = e * (ux - G * uy)
        FW[i] = (a * W[i] - W[n + i]) / e + K * (mw - W[i])
        FW[n + i] = e * (W[i] - G * W[n + i])


@njit(cache=True)
def run_block(x, y, U, W, n, e, K, h, nq, nqr, acc, accw):
    """nqr renormalisation intervals of nq RK4 steps; acc[i, 0:2] += log stretch of unit i, accw += log |W|."""
    fx = np.empty((4, n)); fy = np.empty((4, n)); FU = np.empty((4, n, 2, 2)); FW = np.empty((4, 2 * n))
    xt = np.empty(n); yt = np.empty(n); Ut = np.empty((n, 2, 2)); Wt = np.empty(2 * n)
    for _ in range(nqr):
        for _s in range(nq):
            for s in range(4):
                if s == 0:
                    xt[:] = x; yt[:] = y; Ut[:, :, :] = U; Wt[:] = W
                else:
                    c = 0.5 * h if s < 3 else h
                    for i in range(n):
                        xt[i] = x[i] + c * fx[s - 1, i]; yt[i] = y[i] + c * fy[s - 1, i]
                        for r in range(2):
                            for j in range(2):
                                Ut[i, r, j] = U[i, r, j] + c * FU[s - 1, i, r, j]
                    for i in range(2 * n):
                        Wt[i] = W[i] + c * FW[s - 1, i]
                rhs(xt, yt, Ut, Wt, n, e, K, fx[s], fy[s], FU[s], FW[s])
            for i in range(n):
                x[i] += h / 6 * (fx[0, i] + 2 * fx[1, i] + 2 * fx[2, i] + fx[3, i])
                y[i] += h / 6 * (fy[0, i] + 2 * fy[1, i] + 2 * fy[2, i] + fy[3, i])
                for r in range(2):
                    for j in range(2):
                        U[i, r, j] += h / 6 * (FU[0, i, r, j] + 2 * FU[1, i, r, j] + 2 * FU[2, i, r, j] + FU[3, i, r, j])
            for i in range(2 * n):
                W[i] += h / 6 * (FW[0, i] + 2 * FW[1, i] + 2 * FW[2, i] + FW[3, i])
        # Gram-Schmidt per unit
        for i in range(n):
            a0, a1 = U[i, 0, 0], U[i, 1, 0]
            r11 = np.sqrt(a0 * a0 + a1 * a1)
            q0, q1 = a0 / r11, a1 / r11
            b0, b1 = U[i, 0, 1], U[i, 1, 1]
            p = q0 * b0 + q1 * b1
            b0 -= p * q0; b1 -= p * q1
            r22 = np.sqrt(b0 * b0 + b1 * b1)
            U[i, 0, 0] = q0; U[i, 1, 0] = q1
            U[i, 0, 1] = b0 / r22; U[i, 1, 1] = b1 / r22
            acc[i, 0] += np.log(r11)
            acc[i, 1] += np.log(r22)
        nw = 0.0
        for i in range(2 * n):
            nw += W[i] * W[i]
        nw = np.sqrt(nw)
        for i in range(2 * n):
            W[i] /= nw
        accw[0] += np.log(nw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eps", type=float, default=0.45)
    ap.add_argument("--q", type=float, default=-0.4)
    ap.add_argument("--skip", type=float, default=5000.)
    ap.add_argument("--T", type=float, default=2e4)
    ap.add_argument("--qr", type=float, default=1.0)
    ap.add_argument("--tag", default="lam0")
    a = ap.parse_args()
    n, e = a.N, a.eps
    K = a.q / e
    h = 0.005
    rng = np.random.default_rng(a.seed)
    z = np.concatenate([rng.uniform(-2.5, 2.5, n), rng.uniform(-2.0, 2.0, n)])
    z = advance(z, n, e, K, h, int(round(a.skip / h)))
    g0 = groups(z, n, 1e-3)
    x, y = z[:n].copy(), z[n:].copy()
    r2 = np.random.default_rng(a.seed + 1)
    U = np.zeros((n, 2, 2))
    U[:, 0, 0] = 1.0; U[:, 1, 1] = 1.0
    W = r2.standard_normal(2 * n); W /= np.linalg.norm(W)
    acc_tot = np.zeros((n, 2)); w_tot = 0.0
    nq = int(round(a.qr / h)); nqr = int(round(1000. / a.qr))
    t, hist = 0.0, []
    t0 = time.time()
    while t < a.T - 1e-9:
        acc = np.zeros((n, 2)); accw = np.zeros(1)
        run_block(x, y, U, W, n, e, K, h, nq, nqr, acc, accw)
        acc_tot += acc; w_tot += accw[0]
        t += 1000.
        zz = np.concatenate([x, y])
        hist.append(dict(t=t, lam1_block=float(accw[0] / 1000.), ngroups=len(groups(zz, n, 1e-3)),
                         lam0_block=(acc.mean(axis=0) / 1000.).tolist()))
    per_unit = acc_tot / t
    res = dict(N=n, seed=a.seed, eps=e, q=a.q, skip=a.skip, T=a.T, qr=a.qr, groups_start=g0,
               lam1=w_tot / t, lam0=per_unit.mean(axis=0).tolist(), lam0_unit_sd=per_unit.std(axis=0).tolist(),
               lam0_per_unit=per_unit.tolist(), hist=hist, wall=time.time() - t0)
    out = ROOT / "analysis/paper6_lambda0"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}_N{n}_s{a.seed}.json").write_text(json.dumps(res))
    print(n, a.seed, "lam1", round(res["lam1"], 4), "lam0", [round(v, 4) for v in res["lam0"]],
          "unit sd", [round(v, 4) for v in res["lam0_unit_sd"]], f"wall {res['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
