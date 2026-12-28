"""Plate with a circular hole under remote uniaxial stress (Kirsch), plane strain.
O-grid of four blocks on [-L,L]^2 around a hole of radius a; n cells along each block
side and n radial layers, t = s^g."""
import numpy as np
from hier import lame


def kirsch(sig=1e-3, a=0.3, E=1.0, nu=0.3):
    mu, _ = lame(E, nu); kap = 3 - 4 * nu
    def u(X):
        X = np.asarray(X, float); x, y = X[:, 0], X[:, 1]
        r = np.hypot(x, y); th = np.arctan2(y, x); c2, s2 = np.cos(2 * th), np.sin(2 * th)
        ur = sig / (4 * mu) * (r * ((kap - 1) / 2 + c2) + a * a / r * (1 + (1 + kap) * c2) - a ** 4 / r ** 3 * c2)
        ut = sig / (4 * mu) * ((1 - kap) * a * a / r - r - a ** 4 / r ** 3) * s2
        c, s = np.cos(th), np.sin(th)
        return np.stack([ur * c - ut * s, ur * s + ut * c], 1)
    return u


def ogrid2(n, a=0.3, L=1.0, g=1.0, nr=None):
    nr = nr or n
    ids = {}; pts = []; flag = []
    def node(x, f):
        k = tuple(np.round(x * 1e9).astype(np.int64))
        if k not in ids: ids[k] = len(pts); pts.append(x); flag.append(f)
        return ids[k]
    cells = []
    sides = [lambda s: np.array([L, -L + 2 * L * s]), lambda s: np.array([L - 2 * L * s, L]),
             lambda s: np.array([-L, L - 2 * L * s]), lambda s: np.array([-L + 2 * L * s, -L])]
    for side in sides:
        for i in range(n):
            for k in range(nr):
                q = []
                for (di, dk) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = side((i + di) / n); t = ((k + dk) / nr) ** g
                    x = (1 - t) * a * p / np.linalg.norm(p) + t * p
                    f = 1 if k + dk == 0 else (2 if k + dk == nr else 0)
                    q.append(node(x, f))
                P = np.array([pts[j] for j in q])
                ar = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
                cells.append(q if ar > 0 else q[::-1])
    return np.array(pts), np.array(cells), np.array(flag)


def hole_faces(C, flag):
    """(cells, fixed axis, sign) of the quadrilateral edges on the hole"""
    from hier import REF2
    out = ([], [], [])
    for c in range(len(C)):
        f = flag[C[c]] == 1
        if f.sum() == 2:
            for k in range(2):
                for s in (-1, 1):
                    idx = np.flatnonzero(REF2[:, k] == s)
                    if f[idx].all(): out[0].append(c); out[1].append(k); out[2].append(s)
    return out
