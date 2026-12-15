"""[SKL17] oracle sphere + slab sanitization (Eq. 2), on feature vectors.

F_sphere = {(x,y): ||x - mu_y||_2 <= r_y}
F_slab   = {(x,y): |<x - mu_y, mu_y - mu_-y>| <= s_y}      (two-sided, Eq. 2)
Oracle ("fixed") defense: centroids and thresholds come from CLEAN data only, so
poisons cannot move them. Thresholds per class: one common percentile for both
filters, set by bisection so the two together remove 30% of that class's clean
points. mode="per_filter"
puts each filter at the 70th percentile instead, which removes more.
"""
import numpy as np


class SphereSlab:
    def __init__(self, X, y, removed=0.30, mode="union", q=0.70):
        self.mu = {c: X[y == c].mean(0) for c in (1, -1)}
        self.r, self.s, self.q = {}, {}, {}
        for c in (1, -1):
            dsph, dslb = self._dists(X[y == c], c)
            if mode == "per_filter":
                qc = q
            else:
                lo, hi = 1 - removed, 1.0
                for _ in range(60):
                    qc = (lo + hi) / 2
                    kept = np.mean((dsph <= np.quantile(dsph, qc)) & (dslb <= np.quantile(dslb, qc)))
                    lo, hi = (qc, hi) if kept < 1 - removed else (lo, qc)
                qc = hi
            self.r[c], self.s[c], self.q[c] = float(np.quantile(dsph, qc)), float(np.quantile(dslb, qc)), float(qc)

    def _dists(self, X, c):
        return (np.linalg.norm(X - self.mu[c], axis=1),
                np.abs((X - self.mu[c]) @ (self.mu[c] - self.mu[-c])))

    def passes_each(self, X, y):
        y = np.broadcast_to(np.asarray(y), (len(X),))
        sph = np.zeros(len(X), bool); slb = np.zeros(len(X), bool)
        for c in (1, -1):
            m = y == c
            if m.any():
                a, b = self._dists(X[m], c)
                sph[m], slb[m] = a <= self.r[c], b <= self.s[c]
        return sph, slb

    def passes(self, X, y):
        a, b = self.passes_each(X, y)
        return a & b

    def project2d(self, X, c):
        """[SKL17] Fig. 1 coordinates for class c: signed distance along the unit vector
        from mu_c toward mu_-c, and distance orthogonal to it."""
        u = self.mu[-c] - self.mu[c]; u = u / np.linalg.norm(u)
        D = X - self.mu[c]; a = D @ u
        return a, np.linalg.norm(D - np.outer(a, u), axis=1)
