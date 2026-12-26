"""Reduce the node count of centrally symmetric equal-weight cube rules (family equal_weights).

Starting from a stored rule, the orbit pair (+p, -p) with the smallest nearest-neighbour distance is removed and the
moment system is solved again with the remaining nodes (equal weights 8/N, the new N is two smaller), from the old
nodes as start.  Repeats while the solve converges; several candidates (the closest orbits first) are tried per step.

Usage: python code/equal_weights_reduce3d.py cube RULE.json OUT_DIR [--min-ratio 0.1]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_weights_search3d as base  # noqa: E402


def min_ratio(nodes, vol=8.0):
    d, _ = cKDTree(nodes).query(nodes, k=2)
    return float(d[:, 1].min()) / (vol / len(nodes)) ** (1 / 3)


def reps_of(nodes):
    """One representative per pair (+p, -p); the stored nodes are exact negatives of each other."""
    nodes = np.asarray(nodes)
    centre = len(nodes) % 2 == 1
    keep = [p for p in nodes if np.abs(p).max() > 0 and tuple(p) > tuple(-p)]
    return np.array(keep), centre


def orbit_nn(reps, centre):
    full = np.concatenate([reps, -reps] + ([np.zeros((1, 3))] if centre else []))
    tree = cKDTree(full)
    out = []
    for p in reps:
        d, _ = tree.query(p, k=3)
        out.append(d[1] if d[1] > 0 or True else d[2])
    # distance of p to its own mirror counts, the nearest other node of the orbit pair
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["cube"])
    ap.add_argument("rule")
    ap.add_argument("out")
    ap.add_argument("--degree", type=int, default=None)
    ap.add_argument("--min-ratio", type=float, default=0.1)
    ap.add_argument("--candidates", type=int, default=6)
    ap.add_argument("--max-nfev", type=int, default=60)
    a = ap.parse_args()
    d = json.load(open(a.rule))
    n = a.degree or d["degree"]
    reps, centre = reps_of(np.array(d["nodes"])[:, :3])
    t = np.arcsin(np.clip(reps, -1, 1))
    os.makedirs(a.out, exist_ok=True)
    cmd = "python code/equal_weights_reduce3d.py cube %s" % os.path.basename(a.rule)
    best = None
    while True:
        nn = orbit_nn(np.sin(t), centre)
        order = np.argsort(nn)[:a.candidates]
        done = False
        for k in order:
            tt = np.delete(t, k, axis=0)
            prob = base.CubeProblem(n, 2 * len(tt) + (1 if centre else 0))
            if not prob.ex:
                continue
            x, res = base.solve(prob, tt.ravel().copy(), max_nfev=a.max_nfev)
            if res < 1e-14:
                nodes = prob.nodes(x)
                nodes = np.concatenate([nodes, -nodes] + ([np.zeros((1, 3))] if centre else []))
                if np.abs(nodes).max() <= 1:
                    t = x.reshape(-1, 3)
                    best = nodes
                    print("N", prob.N, "min ratio %.3f" % min_ratio(nodes), flush=True)
                    done = True
                    break
        if not done:
            break
    if best is None:
        print("no reduction")
        return 1
    rec = base.rule_record("cube", n, best, cmd)
    rec["method"] = "orbit removal from a rule of this family, equal weights, " + rec["method"]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    path = os.path.join(a.out, rec["id"] + ".json")
    write_rule(path, rec)
    print("wrote", path, "N", len(best), "min ratio %.3f" % min_ratio(best))
    return 0


if __name__ == "__main__":
    sys.exit(main())
