#!/usr/bin/env python3
"""Paper 6, 2026-11-28: start states on a cluster subspace, for testing whether cluster states attract.

The elements are split into groups of the given sizes (--part, e.g. 3,2). Every group starts at one random point
(x uniform in [-2.5, 2.5], y in [-2, 2], default_rng(seed)); members of a group are identical, and the integration
keeps them identical exactly (same arithmetic for every element). After --t1 time units inside the subspace, every
coordinate of every element is displaced by an independent normal number of size --pert. The state is written to
--out as a JSON list of 2N numbers (x then y), for scripts/paper6_life2.py --init.

  python3 scripts/paper6_subspace_init.py --part 3,2 --seed 1 --out init.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper6_lifetime import advance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eps", type=float, default=0.45)
    ap.add_argument("--q", type=float, default=-0.4)
    ap.add_argument("--t1", type=float, default=2e4)
    ap.add_argument("--pert", type=float, default=1e-6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = [int(s) for s in a.part.split(",")]
    n = sum(sizes)
    rng = np.random.default_rng(a.seed)
    gx, gy = rng.uniform(-2.5, 2.5, len(sizes)), rng.uniform(-2.0, 2.0, len(sizes))
    lab = np.repeat(np.arange(len(sizes)), sizes)
    z = np.concatenate([gx[lab], gy[lab]])
    z = advance(z, n, a.eps, a.q / a.eps, 0.005, int(round(a.t1 / 0.005)))
    z = z + a.pert * rng.standard_normal(2 * n)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(z.tolist()))


if __name__ == "__main__":
    main()
