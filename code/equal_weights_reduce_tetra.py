"""Reduce the node count of an equal-weight tetrahedron rule with D2 (or C2) orbits (family equal_weights).

Batches of the orbits with the smallest nearest-neighbour distance are removed, the system is solved again with
equal weights (the new N) from the old nodes by the J J^T Levenberg-Marquardt of equal_weights_sym3d, and the batch
is halved after a failure.  Stops when a single orbit cannot be removed.

Usage: python code/equal_weights_reduce_tetra.py RULE.json OUT_DIR [--group D2] [--batch-frac 0.04]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_weights_sym3d as sym  # noqa: E402
import equal_weights_search3d as base  # noqa: E402


def ratio(nodes):
    d, _ = cKDTree(nodes).query(nodes, k=2)
    return float(d[:, 1].min()) / ((1 / 6.0) / len(nodes)) ** (1 / 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rule")
    ap.add_argument("out")
    ap.add_argument("--group", default="D2")
    ap.add_argument("--batch-frac", type=float, default=0.04)
    ap.add_argument("--max-it", type=int, default=300)
    a = ap.parse_args()
    sym.GROUP = a.group
    g = len(sym.GROUPS[a.group])
    d = json.load(open(a.rule))
    n = d["degree"]
    X = np.array(d["nodes"])[:, :3]
    m = len(X) // g
    xr = X[:m]
    b = np.concatenate([1 - xr.sum(axis=1, keepdims=True), xr], axis=1)
    s = np.sqrt(np.clip(b, 0, None))
    os.makedirs(a.out, exist_ok=True)
    best = X
    batch = max(1, int(a.batch_frac * m))
    while batch >= 1 and m - batch > 0:
        prob = sym.TetraSym(n, m)
        nodes = prob.nodes(s.ravel())
        dist, _ = cKDTree(nodes).query(nodes, k=2)
        score = dist[:, 1].reshape(g, m).min(axis=0)
        drop = np.argsort(score)[:batch]
        s2 = np.delete(s, drop, axis=0)
        p2 = sym.TetraSym(n, len(s2))
        x, res = sym.solve_dual(p2, s2.ravel().copy(), a.max_it)
        nd = p2.nodes(x)
        ok = res < 1e-14 and sym.distinct(nd)
        print("N %d -> %d batch %d residual %.2e %s" % (g * m, p2.N, batch, res, "ok" if ok else "no"), flush=True)
        if ok:
            s, m, best = x.reshape(-1, 4), len(s2), nd
            rec = base.rule_record("tetra", n, best, "python code/equal_weights_reduce_tetra.py " + os.path.basename(a.rule))
            rec["method"] = "orbit removal from a rule of this family (%s orbits), equal weights, J J^T Levenberg-Marquardt" % a.group
            rec["reproduce"]["script"] = "code/equal_weights_reduce_tetra.py"
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
            from rule_io import write_rule
            for old in os.listdir(a.out):
                if old.startswith("CA-T3-%02d-" % n):
                    os.remove(os.path.join(a.out, old))
            write_rule(os.path.join(a.out, rec["id"] + ".json"), rec)
            print("  min ratio %.3f" % ratio(best), flush=True)
        else:
            batch //= 2
    print("final N", len(best))


if __name__ == "__main__":
    main()
