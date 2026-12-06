#!/usr/bin/env python3
"""Paper 6, 2026-11-29: covariant Lyapunov vectors (CLV) of the non-clustered chaos and their localization
(eps = 0.45, eps*K = -0.4), to see whether the exponents at the upper end of the spectrum are collective
(delocalized) modes in the sense of Takeuchi, Ginelli & Chate, PRL 103, 154103 (2009).

Method: Ginelli et al., PRL 99, 130601 (2007). Initial condition, transient and integrator as
scripts/paper6_lyapspec.py (RK4, h = 0.005, the first k tangent vectors, QR every --qr = 1 time unit).
After --skip and a further --tgs time units for the Gram-Schmidt (GS) vectors to converge, the run is cut into
segments. In each segment the system is integrated forward for --L + --Tb time units, storing every R (k x k) and,
every --dt time units within the first L, the GS basis Q (2N x k). Then a random upper-triangular C is iterated
backward, C_n = R_{n+1}^{-1} C_{n+1} with columns normalised, over Tb (convergence) and over L; at the stored times
the CLVs are V = Q C. The first k CLVs only need the first k GS vectors.

Localization: per-unit weight w_i = (vx_i^2 + vy_i^2) for a CLV normalised to |v| = 1; Y2 = sum_i w_i^2
(1/N for a vector spread evenly over the units, 1 for one unit). Stored per CLV index j: the mean of Y2 over the
samples, its median, the GS exponent of the segment. Segments in which the chaos ended (GS lam1 <= 0.03) are
dropped. Also stored for j = 1..5: the mean of the fraction of the vector in the "uniform" directions
(the x- and y- components summed over units: (sum_i vx_i)^2/N + (sum_i vy_i)^2/N), which is 1 for a vector that
moves all units together.

  python3 scripts/paper6_clv.py --N 40 --seed 9001 --nseg 5
Output: analysis/paper6_clv/clv_N<N>_s<seed>.json
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_lifetime import advance, groups  # noqa: E402
from paper6_lyapspec import step_block  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eps", type=float, default=0.45)
    ap.add_argument("--q", type=float, default=-0.4)
    ap.add_argument("--k", type=int, default=0, help="number of CLVs (0: N + 10, at most 2N)")
    ap.add_argument("--skip", type=float, default=5000.)
    ap.add_argument("--tgs", type=float, default=2000.)
    ap.add_argument("--L", type=float, default=2000.)
    ap.add_argument("--Tb", type=float, default=1000.)
    ap.add_argument("--dt", type=float, default=10.)
    ap.add_argument("--nseg", type=int, default=5)
    ap.add_argument("--qr", type=float, default=1.0)
    ap.add_argument("--tag", default="clv")
    a = ap.parse_args()
    n, e = a.N, a.eps
    K = a.q / e
    k = min(a.k or n + 10, 2 * n)
    h = 0.005
    nq = int(round(a.qr / h))
    rng = np.random.default_rng(a.seed)
    z = np.concatenate([rng.uniform(-2.5, 2.5, n), rng.uniform(-2.0, 2.0, n)])
    z = advance(z, n, e, K, h, int(round(a.skip / h)))
    x, y = z[:n].copy(), z[n:].copy()
    V, _ = np.linalg.qr(np.random.default_rng(a.seed + 1).standard_normal((2 * n, k)))
    V = np.ascontiguousarray(V)

    def qr_step(V):
        Q, R = np.linalg.qr(V)
        s = np.sign(np.diag(R))
        return np.ascontiguousarray(Q * s), R * s[:, None]

    for _ in range(int(round(a.tgs / a.qr))):
        step_block(x, y, V, n, k, e, K, h, nq)
        V, _ = qr_step(V)
    nL, nB = int(round(a.L / a.qr)), int(round(a.Tb / a.qr))
    every = int(round(a.dt / a.qr))
    crng = np.random.default_rng(a.seed + 2)
    Y2s, lams, segs, unif, y2top = [], [], [], [], []
    t0 = time.time()
    for sgi in range(a.nseg):
        Rs = np.empty((nL + nB, k, k))
        Qs = {}
        logs = np.zeros(k)
        for m in range(nL + nB):
            if m < nL and m % every == 0:
                Qs[m] = V.copy()  # GS basis at the start of step m
            step_block(x, y, V, n, k, e, K, h, nq)
            V, R = qr_step(V)
            Rs[m] = R
            logs += np.log(np.abs(np.diag(R)))
        lam = logs / ((nL + nB) * a.qr)
        g = len(groups(np.concatenate([x, y]), n, 1e-3))
        ok = lam[0] > 0.03
        segs.append(dict(seg=sgi, lam1=float(lam[0]), ngroups_end=g, used=bool(ok)))
        if not ok:
            print("segment", sgi, "not chaotic, lam1", lam[0], flush=True)
            continue
        C = np.triu(crng.standard_normal((k, k)))
        C /= np.linalg.norm(C, axis=0)
        y2_seg, u_seg = [], []
        for m in range(nL + nB - 1, -1, -1):
            # C currently at time after step m (index m+1); go back to the start of step m
            C = solve_triangular(Rs[m], C, lower=False)
            C /= np.linalg.norm(C, axis=0)
            if m in Qs:
                W = Qs[m] @ C
                W /= np.linalg.norm(W, axis=0)
                w = W[:n] ** 2 + W[n:] ** 2
                y2_seg.append((w ** 2).sum(axis=0))
                sx = W[:n, :5].sum(axis=0); sy = W[n:, :5].sum(axis=0)
                u_seg.append((sx ** 2 + sy ** 2) / n)
        Y2s.append(np.array(y2_seg)); lams.append(lam); unif.append(np.array(u_seg))
        print("segment", sgi, "lam1", round(lam[0], 4), "Y2 j=1..3", np.round(np.mean(y2_seg, axis=0)[:3], 4),
              f"wall {time.time() - t0:.0f}s", flush=True)
    if not Y2s:
        res = dict(N=n, seed=a.seed, k=k, segments=segs, used=0)
    else:
        Y = np.concatenate(Y2s)
        U = np.concatenate(unif)
        res = dict(N=n, seed=a.seed, eps=e, q=a.q, k=k, skip=a.skip, tgs=a.tgs, L=a.L, Tb=a.Tb, dt=a.dt, qr=a.qr,
                   segments=segs, used=len(Y2s), nsamples=int(Y.shape[0]),
                   lam=np.mean(lams, axis=0).tolist(), Y2_mean=Y.mean(axis=0).tolist(),
                   Y2_median=np.median(Y, axis=0).tolist(), Y2_top5_samples=Y[:, :5].tolist()[::5],
                   uniform_top5=U.mean(axis=0).tolist(), wall=time.time() - t0)
    out = ROOT / "analysis/paper6_clv"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}_N{n}_s{a.seed}.json").write_text(json.dumps(res))
    print("done", n, a.seed, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
