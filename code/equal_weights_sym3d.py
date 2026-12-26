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
DUAL = False
PERMS3 = list(itertools.permutations(range(3)))
PERMS4 = list(itertools.permutations(range(4)))
GROUPS = {
    "S4": PERMS4,
    "D2": [(0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)],
    "C2": [(0, 1, 2, 3), (1, 0, 3, 2)],
}


def _closure(gens):
    ident = tuple(range(4))
    grp = {ident}
    frontier = [ident]
    while frontier:
        nxt = []
        for a in frontier:
            for g in gens:
                c = tuple(a[g[i]] for i in range(4))
                if c not in grp:
                    grp.add(c)
                    nxt.append(c)
        frontier = nxt
    return sorted(grp)


GROUPS["C3v"] = _closure([(1, 2, 0, 3), (1, 0, 2, 3)])
GROUPS["D2d"] = _closure([(1, 0, 3, 2), (2, 3, 0, 1), (1, 0, 2, 3)])
GROUPS["A4"] = _closure([(1, 2, 0, 3), (1, 0, 3, 2)])
GROUPS["C3"] = _closure([(1, 2, 0, 3)])
GROUP = "S4"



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
        self.G = GROUPS[GROUP]
        self.g = len(self.G)
        self.N = self.g * m
        self.keys = self._independent_keys(n)
        self.nunk = 3 * m

    _cache = {}

    @classmethod
    def _independent_keys(cls, n):
        if (n, GROUP) in cls._cache:
            return cls._cache[(n, GROUP)]
        allkeys = base.tetra_keys(n)
        if GROUP == "S4":
            dim = sum(1 for i in range(n // 2 + 1) for j in range((n - 2 * i) // 3 + 1) for k in range((n - 2 * i - 3 * j) // 4 + 1)) - 1
        else:
            dim = None
        ns = int(1.6 * (dim if dim else math.comb(n + 3, 3) // len(GROUPS[GROUP]) * 1.3)) + 40
        u = qmc.Halton(d=3, scramble=False, seed=0).random(ns + 1)[1:]
        u.sort(axis=1)
        pts = np.stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]], axis=1)
        mat = cls._psi_static(pts, n, allkeys)  # (K, ns)
        nrm = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = np.where(nrm > 1e-9, mat / np.maximum(nrm, 1e-300), 0.0)
        _, _, piv = qr(mat.T, mode="economic", pivoting=True)
        if dim is None:
            dg = np.abs(np.diag(_))
            dim = int(np.sum(dg > 1e-8 * dg[0]))
        keys = [allkeys[i] for i in sorted(piv[:dim])]
        cls._cache[(n, GROUP)] = keys
        return keys

    @staticmethod
    def _psi_static(X, n, keys):
        B = np.concatenate([1 - X.sum(axis=1, keepdims=True), X], axis=1)
        out = 0
        G = GROUPS[GROUP]
        for p in G:
            out = out + base.tetra_basis(B[:, list(p)][:, 1:], n, keys)
        return out / len(G)

    def psi(self, B):
        out = 0
        for p in self.G:
            out = out + base.tetra_basis(B[:, list(p)][:, 1:], self.n, self.keys)
        return out / self.g

    def start(self):
        u = qmc.Halton(d=3, scramble=False).random(self.m + 1)[1:]
        u.sort(axis=1)
        pts = np.stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]], axis=1)
        b = np.concatenate([1 - pts.sum(axis=1, keepdims=True), pts], axis=1)
        if GROUP == "S4":
            b = -np.sort(-b, axis=1)
        return np.sqrt(np.clip(b, 1e-6, None)).ravel()

    def resid_jac(self, s, jac=True):
        S = s.reshape(-1, 4)
        sq = S * S
        tot = sq.sum(axis=1, keepdims=True)
        B = sq / tot
        r = self.g * self.psi(B).sum(axis=1) / self.N
        if not jac:
            return r
        J = np.zeros((len(r), 4 * self.m))
        for a in range(4):
            Bc = B.astype(complex)
            Bc[:, a] += 1j * H
            d = self.g * self.psi(Bc).imag / H / self.N  # derivative wrt b_a with the other b fixed
            # b_a depends on s_c; b_c' (c' != a) also changes via the common denominator
            for c in range(4):
                db = -sq[:, a] * 2 * S[:, c] / tot[:, 0] ** 2
                if a == c:
                    db = db + 2 * S[:, a] / tot[:, 0]
                J[:, c::4] += d * db[None, :]
        return r, J

    def nodes(self, s):
        B = TetraProblemBary(s)
        pts = [B[:, list(p)][:, 1:] for p in self.G]
        return np.concatenate(pts)


class TetraMix(TetraSym):
    """T_d orbits of all four types: (a,b,c,d) 24 nodes, (a,a,b,c) 12, (a,a,b,b) 6, (a,a,a,b) 4."""

    COLS = [[0, 1, 2, 3], [0, 0, 1, 2], [0, 0, 1, 1], [0, 0, 0, 1]]
    SIZE = [24, 12, 6, 4]

    def __init__(self, n, counts):
        self.n = n
        self.counts = tuple(counts)
        self.keys = self._independent_keys(n)
        self.types = np.concatenate([[t] * c for t, c in enumerate(counts)]).astype(int)
        self.size = np.array(self.SIZE)[self.types]
        self.N = int(self.size.sum())
        self.m = len(self.types)
        rows, cols, k = [], [], 0
        for o, t in enumerate(self.types):
            ncol = max(self.COLS[t]) + 1
            for j in range(4):
                rows.append(4 * o + j)
                cols.append(k + self.COLS[t][j])
            k += ncol
        import scipy.sparse as sp
        self.P = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(4 * self.m, k))
        self.nunk = k

    def start(self):
        u = qmc.Halton(d=3, scramble=False).random(self.m + 1)[1:]
        u.sort(axis=1)
        pts = np.stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]], axis=1)
        b = np.concatenate([1 - pts.sum(axis=1, keepdims=True), pts], axis=1)
        b = -np.sort(-b, axis=1)
        # only the first columns of the sorted vector matter for the tied types: use the sorted values directly
        sfull = np.sqrt(np.clip(b, 1e-6, None))
        x = np.zeros(self.nunk)
        k = 0
        for o, t in enumerate(self.types):
            ncol = max(self.COLS[t]) + 1
            first = [self.COLS[t].index(c) for c in range(ncol)]
            x[k:k + ncol] = sfull[o, first]
            k += ncol
        return x

    def expand(self, x):
        return self.P @ x

    def resid_jac(self, x, jac=True):
        s = self.expand(x)
        S = s.reshape(-1, 4)
        sq = S * S
        tot = sq.sum(axis=1, keepdims=True)
        B = sq / tot
        w = self.size / self.N
        r = (w[None, :] * self.psi(B)).sum(axis=1)
        if not jac:
            return r
        J = np.zeros((len(r), 4 * self.m))
        for a in range(4):
            Bc = B.astype(complex)
            Bc[:, a] += 1j * H
            d = self.psi(Bc).imag / H * w[None, :]
            for c in range(4):
                db = -sq[:, a] * 2 * S[:, c] / tot[:, 0] ** 2
                if a == c:
                    db = db + 2 * S[:, a] / tot[:, 0]
                J[:, c::4] += d * db[None, :]
        return r, np.asarray(self.P.T.dot(J.T)).T

    def nodes(self, x):
        B = TetraProblemBary(self.expand(x))
        pts = []
        for o in range(self.m):
            im = np.array([B[o][list(p)] for p in PERMS4])
            u = np.unique(np.round(im, 10), axis=0)
            pts.append(im[np.unique(np.round(im, 10), axis=0, return_index=True)[1]][:, 1:])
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


def solve_dual(prob, x0, max_it=300, log=None):
    """Levenberg-Marquardt dx = -J^T (J J^T + lam I)^-1 r for the strongly underdetermined symmetric system."""
    from scipy.linalg import cho_factor, cho_solve
    x = x0.copy()
    lam = None
    for it in range(max_it):
        r, J = prob.resid_jac(x)
        res = float(np.abs(r).max())
        if log:
            log("  it %d residual %.3e" % (it, res))
        if res < 1e-15:
            return x, res
        JJ = J @ J.T
        K = len(r)
        if lam is None:
            lam = 1e-3 * np.trace(JJ) / K
        f0 = float(r @ r)
        for _ in range(20):
            try:
                y = cho_solve(cho_factor(JJ + lam * np.eye(K)), r)
            except Exception:
                lam *= 10
                continue
            xn = x - J.T @ y
            rn = prob.resid_jac(xn, False)
            if float(rn @ rn) < f0:
                x = xn
                lam = max(lam / 10, 1e-7 * np.trace(JJ) / K)
                break
            lam *= 4
        else:
            break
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
        x, res = (solve_dual(prob, prob.start(), 300) if DUAL else solve(prob, prob.start(), max_nfev))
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
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--group", default="S4", choices=list(GROUPS), help="tetrahedron subgroup")
    a = ap.parse_args()
    global DUAL, GROUP
    DUAL = a.dual
    GROUP = a.group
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
