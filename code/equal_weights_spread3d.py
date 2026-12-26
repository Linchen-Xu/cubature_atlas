"""Push nearly coinciding nodes apart inside the null space of the moment equations (cube central, tetrahedron D2/C2).

The repulsion energy E = sum over node pairs closer than dmin of (dmin - d)^2 is minimised along directions that keep the
moments (J s = 0 up to the damping), then the residual is repaired by the Levenberg-Marquardt of the problem.  The rule
keeps its node count; dmin = ratio * (volume / N)^(1/3).

Usage: python code/equal_weights_spread3d.py cube RULE.json OUT_DIR [--ratio 0.1]
       python code/equal_weights_spread3d.py tetra RULE.json OUT_DIR --group D2
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_weights_search3d as base  # noqa: E402
import equal_weights_sym3d as sym  # noqa: E402
import equal_weights_reduce3d as red  # noqa: E402


class CubeFull(base.CubeProblem):
    """Cube problem whose nodes() lists +p, -p and the centre."""

    def nodes(self, t):
        h = np.sin(t.reshape(-1, 3))
        return np.concatenate([h, -h] + ([np.zeros((1, 3))] if self.centre else []))


def blocks_of(prob, x, nb):
    return prob.nodes(x)[:nb * prob.m].reshape(nb, prob.m, 3)


def node_jac(prob, x, nb, ncols_per_orbit, colmap):
    """d node(block, orbit, coord) / d x for every orbit parameter, via finite differences on all orbits at once."""
    h = 1e-7
    base_nodes = blocks_of(prob, x, nb)
    out = []
    for c in range(ncols_per_orbit):
        xc = x.copy()
        xc[c::ncols_per_orbit] += h
        out.append((blocks_of(prob, xc, nb) - base_nodes) / h)
    return out  # list over c of (nb, m, 3)


def repulsion(nodes, dmin):
    tree = cKDTree(nodes)
    pairs = tree.query_pairs(dmin, output_type="ndarray")
    g = np.zeros_like(nodes)
    e = 0.0
    for i, j in pairs:
        v = nodes[i] - nodes[j]
        d = np.linalg.norm(v)
        if d < 1e-12:
            v = np.array([np.sin(i + 1.0), np.cos(j + 2.0), np.sin(i * j + 3.0)])
            v /= np.linalg.norm(v)
            d = 1e-12
        else:
            v = v / d
        e += (dmin - d) ** 2
        g[i] += -2 * (dmin - d) * v
        g[j] += 2 * (dmin - d) * v
    return e, g, len(pairs)


def spread(prob, x, nb, ncols, vol, ratio, repair, rounds=300, log=print):
    from scipy.linalg import cho_factor, cho_solve
    N = prob.N
    dmin = ratio * (vol / N) ** (1 / 3)
    for k in range(rounds):
        nodes = prob.nodes(x)
        d, _ = cKDTree(nodes).query(nodes, k=2)
        mind = float(d[:, 1].min())
        e, g, npairs = repulsion(nodes, dmin)
        log("spread %d: min distance %.3f of dmin, %d close pairs" % (k, mind / dmin, npairs))
        if npairs == 0:
            return x, True
        gb = g[:nb * prob.m].reshape(nb, prob.m, 3)
        nj = node_jac(prob, x, nb, ncols, None)
        gx = np.zeros_like(x)
        for c in range(ncols):
            gx[c::ncols] = np.einsum("bmk,bmk->m", gb, nj[c])
        r, J = prob.resid_jac(x)
        s = -gx
        JJ = J @ J.T
        eps = 1e-10 * np.trace(JJ) / len(JJ)
        y = cho_solve(cho_factor(JJ + eps * np.eye(len(JJ))), J @ s)
        s = s - J.T @ y
        # largest move of a node: a quarter of dmin
        dn = 0.0
        for c in range(ncols):
            dn = max(dn, float(np.abs(s[c::ncols][None, :, None] * nj[c]).max()))
        step = 0.25 * dmin / max(dn, 1e-300)
        xn, res = repair(prob, x + step * s)
        if res > 1e-13:
            log("repair failed, residual %.1e" % res)
            return x, False
        x = xn
    return x, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["cube", "tetra"])
    ap.add_argument("rule")
    ap.add_argument("out")
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--group", default="D2")
    a = ap.parse_args()
    d = json.load(open(a.rule))
    n = d["degree"]
    X = np.array(d["nodes"])[:, :3]
    if a.domain == "cube":
        reps, centre = red.reps_of(X)
        prob = CubeFull(n, len(X))
        x = np.arcsin(np.clip(reps, -1, 1)).ravel()
        nb, ncols, vol = 2, 3, 8.0
        repair = lambda p, x0: base.solve(p, x0, max_nfev=60)
    else:
        sym.GROUP = a.group
        g = len(sym.GROUPS[a.group])
        m = len(X) // g
        xr = X[:m]
        b = np.concatenate([1 - xr.sum(axis=1, keepdims=True), xr], axis=1)
        prob = sym.TetraSym(n, m)
        x = np.sqrt(np.clip(b, 0, None)).ravel()
        nb, ncols, vol = g, 4, 1 / 6.0
        repair = lambda p, x0: sym.solve_dual(p, x0, 100)
    x, ok = spread(prob, x, nb, ncols, vol, a.ratio, repair)
    nodes = prob.nodes(x)
    dd, _ = cKDTree(nodes).query(nodes, k=2)
    print("ok" if ok else "NOT separated", "N", len(nodes), "min ratio %.3f" % (dd[:, 1].min() / (vol / len(nodes)) ** (1 / 3)))
    if ok:
        rec = base.rule_record(a.domain, n, nodes, "python code/equal_weights_spread3d.py %s %s" % (a.domain, os.path.basename(a.rule)))
        rec["method"] = "null-space repulsion of close nodes from a rule of this family, equal weights, " + rec["method"]
        rec["reproduce"]["script"] = "code/equal_weights_spread3d.py"
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
        from rule_io import write_rule
        os.makedirs(a.out, exist_ok=True)
        write_rule(os.path.join(a.out, rec["id"] + ".json"), rec)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
