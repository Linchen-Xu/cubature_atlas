"""Equal-weight rules with full symmetry on the cube (octahedral group, 48) and the tetrahedron (T_d, 24).

Every node carries the weight volume / N.  The rule is a union of m generic orbits, so N = 48 m (cube) or 24 m
(tetrahedron).  Only symmetric moments are equations: for the cube the sorted even Legendre triples (a <= b <= c),
symmetrised over the six coordinate permutations; for the tetrahedron the Dubiner functions symmetrised over the
24 barycentric permutations, reduced to an independent subset by a pivoted QR on sample points.
Unknowns are the angle coordinates of one representative per orbit (cube x = sin t, tetrahedron b = s^2/|s|^2).
The start is deterministic: Halton points sorted into the fundamental domain.  m is raised from the counting
bound until the solve converges.

Usage:
    python code/equal_weights_sym3d.py cube --degree 25 --out /tmp/eqw
    python code/equal_weights_sym3d.py tetra --degree 25 --out /tmp/eqw
"""

import argparse
import itertools
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import qr
from scipy.spatial import cKDTree
from scipy.stats import qmc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_weights_search3d as base  # noqa: E402

H = 1e-30
PERMS3 = list(itertools.permutations(range(3)))
PERMS4 = list(itertools.permutations(range(4)))


# ------------------------------------------------------------------ cube

class CubeSym:
    def __init__(self, n, m):
        self.n, self.m = n, m
        self.N = 48 * m
        trip = [(a, b, c) for a in range(0, n + 1, 2) for b in range(a, n + 1 - a, 2) for c in range(b, n + 1 - a - b, 2)]
        self.trip = [t for t in trip if sum(t) > 0]
        self.idx = np.array(self.trip)
        self.nunk = 3 * m

    def start(self):
        pts = qmc.Halton(d=3, scramble=False).random(self.m + 1)[1:]
        pts = -np.sort(-pts, axis=1)
        return np.arcsin(np.clip(pts, 1e-3, 1 - 1e-3)).ravel()

    def psi(self, X):
        """Symmetrised functions at representatives X (m, 3), complex allowed -> (R, m)."""
        L = np.array([base.legendre_all(X[:, d], self.n) for d in range(3)])  # (3, n+1, m)
        out = 0
        a, b, c = self.idx[:, 0], self.idx[:, 1], self.idx[:, 2]
        for p in PERMS3:
            out = out + L[p[0]][a] * L[p[1]][b] * L[p[2]][c]
        return out / 6.0

    def resid_jac(self, t, jac=True):
        T = t.reshape(-1, 3)
        X = np.sin(T)
        r = 48 * self.psi(X).sum(axis=1) / self.N
        if not jac:
            return r
        J = np.zeros((len(r), 3 * self.m))
        for d in range(3):
            Xc = X.astype(complex)
            Xc[:, d] += 1j * H
            J[:, d::3] = 48 * self.psi(Xc).imag / H * np.cos(T[:, d]) / self.N
        return r, J

    def nodes(self, t):
        X = np.abs(np.sin(t.reshape(-1, 3)))
        pts = []
        for p in PERMS3:
            for s in itertools.product([1, -1], repeat=3):
                pts.append(X[:, list(p)] * np.array(s))
        return np.concatenate(pts)


# ------------------------------------------------------------------ tetra

class TetraSym:
    def __init__(self, n, m):
        self.n, self.m = n, m
        self.N = 24 * m
        self.keys = self._independent_keys(n)
        self.nunk = 3 * m

    _cache = {}

    @classmethod
    def _independent_keys(cls, n):
        if n in cls._cache:
            return cls._cache[n]
        allkeys = base.tetra_keys(n)
        dim = sum(1 for i in range(n // 2 + 1) for j in range((n - 2 * i) // 3 + 1) for k in range((n - 2 * i - 3 * j) // 4 + 1)) - 1
        ns = int(1.6 * dim) + 20
        u = qmc.Halton(d=3, scramble=False, seed=0).random(ns + 1)[1:]
        u.sort(axis=1)
        pts = np.stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]], axis=1)
        mat = cls._psi_static(pts, n, allkeys)  # (K, ns)
        nrm = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = np.where(nrm > 1e-9, mat / np.maximum(nrm, 1e-300), 0.0)
        _, _, piv = qr(mat.T, mode="economic", pivoting=True)
        keys = [allkeys[i] for i in sorted(piv[:dim])]
        cls._cache[n] = keys
        return keys

    @staticmethod
    def _psi_static(X, n, keys):
        B = np.concatenate([1 - X.sum(axis=1, keepdims=True), X], axis=1)
        out = 0
        for p in PERMS4:
            out = out + base.tetra_basis(B[:, list(p)][:, 1:], n, keys)
        return out / 24.0

    def psi(self, B):
        out = 0
        for p in PERMS4:
            out = out + base.tetra_basis(B[:, list(p)][:, 1:], self.n, self.keys)
        return out / 24.0

    def start(self):
        u = qmc.Halton(d=3, scramble=False).random(self.m + 1)[1:]
        u.sort(axis=1)
        pts = np.stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]], axis=1)
        b = np.concatenate([1 - pts.sum(axis=1, keepdims=True), pts], axis=1)
        b = -np.sort(-b, axis=1)
        return np.sqrt(np.clip(b, 1e-6, None)).ravel()

    def resid_jac(self, s, jac=True):
        S = s.reshape(-1, 4)
        sq = S * S
        tot = sq.sum(axis=1, keepdims=True)
        B = sq / tot
        r = 24 * self.psi(B).sum(axis=1) / self.N
        if not jac:
            return r
        J = np.zeros((len(r), 4 * self.m))
        for a in range(4):
            Bc = B.astype(complex)
            Bc[:, a] += 1j * H
            d = 24 * self.psi(Bc).imag / H / self.N  # derivative wrt b_a with the other b fixed
            # b_a depends on s_c; b_c' (c' != a) also changes via the common denominator
            for c in range(4):
                db = -sq[:, a] * 2 * S[:, c] / tot[:, 0] ** 2
                if a == c:
                    db = db + 2 * S[:, a] / tot[:, 0]
                J[:, c::4] += d * db[None, :]
        return r, J

    def nodes(self, s):
        B = TetraProblemBary(s)
        pts = [B[:, list(p)][:, 1:] for p in PERMS4]
        return np.concatenate(pts)


def TetraProblemBary(s):
    S = s.reshape(-1, 4)
    sq = S * S
    return sq / sq.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ search

def solve(prob, x0, max_nfev):
    res = least_squares(lambda x: prob.resid_jac(x, False), x0, jac=lambda x: prob.resid_jac(x)[1], method="trf",
                        tr_solver="exact", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    x = res.x
    for _ in range(4):
        r, J = prob.resid_jac(x)
        if np.abs(r).max() < 1e-15:
            break
        x = x - np.linalg.lstsq(J, r, rcond=None)[0]
    return x, float(np.abs(prob.resid_jac(x, False)).max())


def distinct(nodes, tol=1e-7):
    d, _ = cKDTree(nodes).query(nodes, k=2)
    return float(d[:, 1].min()) > tol


def make(domain, n, m):
    return CubeSym(n, m) if domain == "cube" else TetraSym(n, m)


def find_min(domain, n, m_start=None, max_nfev=80, log=print):
    p0 = make(domain, n, 1)
    R = len(p0.trip) if domain == "cube" else len(p0.keys)
    m = m_start or int(math.ceil(R / 3.0))
    log("%s degree %d: %d symmetric equations, counting bound m = %d" % (domain, n, R, int(math.ceil(R / 3.0))))
    fail = m - 1
    best = None

    def attempt(mm):
        prob = make(domain, n, mm)
        t0 = time.time()
        x, res = solve(prob, prob.start(), max_nfev)
        ok = res < 1e-14 and distinct(prob.nodes(x))
        log("%s degree %d m %d N %d residual %.2e %s (%.1fs)" % (domain, n, mm, prob.N, res, "ok" if ok else "no", time.time() - t0))
        return prob, x, ok

    while m < 6 * R:
        prob, x, ok = attempt(m)
        if ok:
            best = (m, prob, x)
            break
        fail = m
        m += max(1, m // 20)
    if best is None:
        return None, None
    for mm in range(fail + 1, best[0]):
        prob, x, ok = attempt(mm)
        if ok:
            best = (mm, prob, x)
            break
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("domain", choices=["cube", "tetra"])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--start", type=int, default=None, help="first number of generic orbits m")
    ap.add_argument("--max-nfev", type=int, default=80)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob, x = find_min(a.domain, a.degree, a.start, a.max_nfev)
    if prob is None:
        print("no rule found")
        return 1
    nodes = prob.nodes(x)
    cmd = "python code/equal_weights_sym3d.py %s --degree %d --out rules/equal_weights/%s" % (a.domain, a.degree, a.domain)
    rec = base.rule_record(a.domain, a.degree, nodes, cmd)
    rec["reproduce"]["script"] = "code/equal_weights_sym3d.py"
    rec["method"] = "full symmetry, equal weights, Levenberg-Marquardt on the symmetric moment equations, deterministic Halton start in the fundamental domain, orbit number raised until convergence"
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, rec["id"] + ".json")
    write_rule(path, rec)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
