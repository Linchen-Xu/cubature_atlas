"""Centrally symmetric equal-weight cube rules with the J J^T Levenberg-Marquardt (family equal_weights).

N is raised from --start in steps of about 3 % until the solve converges with distinct nodes, then bisected back.
Usage: python code/equal_weights_cube_dual.py --degree 18 --start 1600 --out DIR
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_weights_search3d as base  # noqa: E402
import equal_weights_sym3d as sym  # noqa: E402


class CubeFull(base.CubeProblem):
    def nodes(self, t):
        h = np.sin(t.reshape(-1, 3))
        return np.concatenate([h, -h] + ([np.zeros((1, 3))] if self.centre else []))


def attempt(n, N, log):
    prob = CubeFull(n, N)
    t0 = time.time()
    x, res = sym.solve_dual(prob, prob.start(), 300)
    nd = prob.nodes(x)
    ok = res < 1e-14 and sym.distinct(nd)
    log("cube degree %d N %d residual %.2e %s (%.0fs)" % (n, N, res, "ok" if ok else "no", time.time() - t0))
    return ok, nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)
    N, fail, best = a.start, a.start - 1, None
    while N < 20 * a.start:
        ok, nd = attempt(a.degree, N, log)
        if ok:
            best = (N, nd)
            break
        fail = N
        N += max(1, N // 33)
    if best is None:
        return 1
    for M in range(fail + 1, best[0]):
        ok, nd = attempt(a.degree, M, log)
        if ok:
            best = (M, nd)
            break
    nodes = best[1]
    rec = base.rule_record("cube", a.degree, nodes, "python code/equal_weights_cube_dual.py --degree %d --start %d --out rules/equal_weights/cube" % (a.degree, a.start))
    rec["method"] = "centrally symmetric, equal weights, J J^T Levenberg-Marquardt, deterministic Halton start, N raised until convergence"
    rec["reproduce"]["script"] = "code/equal_weights_cube_dual.py"
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    os.makedirs(a.out, exist_ok=True)
    write_rule(os.path.join(a.out, rec["id"] + ".json"), rec)
    print("wrote", rec["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
