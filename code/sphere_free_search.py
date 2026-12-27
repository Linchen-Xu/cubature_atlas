"""Node elimination for cubature rules on the sphere S^2 (surface of the unit ball) with central symmetry or without symmetry.

A rule of degree n integrates the spherical harmonics Y_lm, l <= n, exactly: sum_i w_i Y_lm(x_i) = sqrt(4 pi) delta_l0.  With the
central symmetry x -> -x (equal weights) only even l remain and every pair {x, -x} has 3 unknowns (weight, colatitude,
longitude); without symmetry every node has 3 unknowns and all l count.  The number of equations is (n+1)(n+2)/2 resp.
(n+1)^2 (dimension of the polynomials of degree <= n, even ones only), so about (n+1)^2/3 nodes can be expected.

The start is a Womersley design (the symmetric ones are antipodal).  The program removes the pair or node of smallest weight,
re-solves the equations (trust-region least squares with the exact Jacobian of the harmonics) and continues while the rule
stays positive; if the smallest one fails, the next smallest ones are tried.  Deterministic.

    python code/sphere_free_search.py --degree 25 --start ss025.00328 --central --rule-dir DIR
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def lm_pairs(n, central):
    return [(l, m) for l in range(0, n + 1, 2 if central else 1) for m in range(l + 1)]


def angles(X):
    return np.arccos(np.clip(X[:, 2], -1, 1)), np.arctan2(X[:, 1], X[:, 0])


class Rule:
    def __init__(self, degree, central):
        self.n, self.central = degree, central
        self.lm = lm_pairs(degree, central)
        self.neq = (degree + 1) * (degree + 2) // 2 if central else (degree + 1) ** 2
        if central:
            self.neq = sum(2 * l + 1 for l in range(0, degree + 1, 2))

    def rows(self, th, ph, need_grad):
        """Real matrix of (Re, Im) of Y_lm at the points: (neq, P) and, if requested, the derivatives in theta and phi."""
        P = len(th)
        Y = np.empty((self.neq, P))
        Dt = np.empty((self.neq, P)) if need_grad else None
        Dp = np.empty((self.neq, P)) if need_grad else None
        r = 0
        for l, m in self.lm:
            if need_grad:
                out = sph_harm_y(l, m, th, ph, diff_n=1)
                y = sph_harm_y(l, m, th, ph)
                g = np.array([out[1][i] for i in range(P)])
                yt, yp = g[:, 0], g[:, 1]
            else:
                y = sph_harm_y(l, m, th, ph)
            parts = [(y.real, None if not need_grad else (yt.real, yp.real))]
            if m:
                parts.append((y.imag, None if not need_grad else (yt.imag, yp.imag)))
            for val, der in parts:
                Y[r] = val
                if need_grad:
                    Dt[r], Dp[r] = der
                r += 1
        return Y, Dt, Dp

    def split(self, v):
        P = len(v) // 3
        return v[:P], v[P:2 * P], v[2 * P:]

    def fun(self, v):
        w, th, ph = self.split(v)
        Y, _, _ = self.rows(th, ph, False)
        F = Y @ w * (2.0 if self.central else 1.0)
        F[0] -= math.sqrt(4 * math.pi)
        return F

    def jac(self, v):
        w, th, ph = self.split(v)
        Y, Dt, Dp = self.rows(th, ph, True)
        s = 2.0 if self.central else 1.0
        return s * np.hstack([Y, Dt * w, Dp * w])

    def solve(self, v0, max_nfev=60):
        return least_squares(self.fun, v0, jac=self.jac, method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)

    def nodes(self, v):
        w, th, ph = self.split(v)
        X = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)
        if self.central:
            return np.vstack([X, -X]), np.concatenate([w, w])
        return X, w


def read_points(path):
    return np.loadtxt(path)


def fibonacci_points(count):
    i = np.arange(count) + 0.5
    z = 1 - 2 * i / count
    ph = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=1)


def eliminate(degree, X, central, log=print, tries=6, tol=2e-13, checkpoint=None, resume=None):
    rule = Rule(degree, central)
    if central:
        keep = [i for i in range(len(X)) if (X[i, 2] > 1e-12 or (abs(X[i, 2]) <= 1e-12 and (X[i, 1] > 1e-12 or (abs(X[i, 1]) <= 1e-12 and X[i, 0] > 0))))]
        X = X[keep]
    th, ph = angles(X)
    w = np.full(len(X), 4 * math.pi / (len(X) * (2 if central else 1)))
    v = np.concatenate([w, th, ph])
    sol = rule.solve(v)
    v = sol.x
    log("start: %d nodes, residual %.1e, min weight %.2e" % (len(rule.nodes(v)[1]), np.abs(sol.fun).max(), v[:len(v) // 3].min()))
    if resume is not None and Path(resume).exists():
        v = np.load(resume)
        log("resumed from %s: %d nodes" % (resume, len(rule.nodes(v)[1])))
    best = v
    batch = 1 if rule.neq < 500 else 8
    while True:
        P = len(v) // 3
        if 3 * (P - batch) < rule.neq:
            if batch == 1:
                break
            batch = 1
            continue
        w = v[:P]
        order = np.argsort(w)
        done = False
        for k0 in range(0, tries if batch == 1 else 1):
            drop = set(order[k0:k0 + batch]) if batch > 1 else {order[k0]}
            idx = [i for i in range(P) if i not in drop]
            v1 = np.concatenate([v[:P][idx], v[P:2 * P][idx], v[2 * P:][idx]])
            s = rule.solve(v1)
            if np.abs(s.fun).max() < tol and s.x[:len(idx)].min() > 0:
                v = s.x
                best = v
                if checkpoint:
                    np.save(checkpoint, v)
                done = True
                log("removed %d: %d nodes, residual %.1e, min weight %.2e" % (len(drop), len(rule.nodes(v)[1]), np.abs(s.fun).max(), v[:len(idx)].min()))
                if batch > 1:
                    batch = min(batch * 2, 64)
                break
        if not done:
            if batch > 1:
                batch //= 2
                continue
            break
    return rule, best


def write_rule(outdir, degree, X, W, command, central):
    from atlas_symmetry import rule_symmetry_key
    from build_atlas import margin, moment_residual
    from rule_io import dumps_rule
    res = moment_residual("sphere", degree, X, W)
    assert res < 1e-11 and W.min() > 0 and margin("sphere", X) > -1e-12, (res, W.min())
    rule = dict(id="CA-S2-%02d-%d-PI-MPC" % (degree, len(W)), family="minimal_pointcount_for_degree_n_PI", domain="sphere", dimension=3,
                degree=degree, points=len(W), quality="PI", symmetry=rule_symmetry_key(dict(domain="sphere", nodes=X, weights=W)), origin="found",
                author="Claude (AI-assisted)",
                method="Node elimination on the sphere (surface of the ball) from a Womersley design: remove the node (pair) of smallest weight, re-solve the spherical harmonic moment equations by trust-region least squares, repeat while the weights stay positive.",
                reproduce=dict(script="code/sphere_free_search.py", seed=None, command=command), nodes=X.tolist(), weights=W.tolist())
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / (rule["id"] + ".json")
    path.write_text(dumps_rule(rule), encoding="utf8", newline="\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--start", type=Path, help="Womersley point file (rows: x y z)")
    ap.add_argument("--fibonacci", type=int, help="instead of --start: Fibonacci spiral with this many nodes (cold start)")
    ap.add_argument("--central", action="store_true", help="central symmetry: antipodal pairs with equal weights")
    ap.add_argument("--checkpoint", type=Path, help="save the current rule (npy) after each removal; reused on restart")
    ap.add_argument("--rule-dir", type=Path)
    a = ap.parse_args()
    X = fibonacci_points(a.fibonacci) if a.fibonacci else read_points(a.start)
    rule, v = eliminate(a.degree, X, a.central, checkpoint=a.checkpoint, resume=a.checkpoint, log=lambda *s: print(*s, flush=True))
    Xn, Wn = rule.nodes(v)
    print("final: %d nodes" % len(Wn))
    if a.rule_dir:
        write_rule(a.rule_dir, a.degree, Xn, Wn, " ".join(["python"] + sys.argv), a.central)


if __name__ == "__main__":
    main()
