"""Elliptical inclusion 4:1 in a square plate, plane strain, remote uniaxial stress at an angle.
Fitted structured mesh: the inclusion is an n x n square grid mapped to the ellipse by the
squircle map; the matrix is a four-block O-grid from the ellipse to the outer square, with
the same nodes on the interface. No closed-form solution: the error is measured against a
nested reference (every coarse cell subdivided s x s in its reference coordinates, all edges
equipped), so coarse spaces are subspaces of the reference space."""
import numpy as np
from hier import *


def squircle(q):
    x, y = q[..., 0], q[..., 1]
    return np.stack([x * np.sqrt(1 - y * y / 2), y * np.sqrt(1 - x * x / 2)], -1)


def mesh_inclusion(n, A=0.4, B=0.1, L=1.0, g=1.6):
    ids = {}; pts = []; mat = []; cells = []; flag = []
    def node(x, f):
        k = tuple(np.round(x * 1e10).astype(np.int64))
        if k not in ids: ids[k] = len(pts); pts.append(x); flag.append(f)
        return ids[k]
    def add(q):
        P = np.array([pts[j] for j in q])
        ar = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        cells.append(q if ar > 0 else q[::-1])
    t = np.linspace(-1, 1, n + 1); sc = np.array([A, B])
    for i in range(n):                                   # inclusion core
        for j in range(n):
            q = []
            for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                u = np.array([t[i + di], t[j + dj]]); bnd = max(abs(u)) > 1 - 1e-12
                q.append(node(squircle(u) * sc, 1 if bnd else 0))
            add(q); mat.append(1)
    sides = [lambda s: np.array([1.0, -1 + 2 * s]), lambda s: np.array([1 - 2 * s, 1.0]),
             lambda s: np.array([-1.0, 1 - 2 * s]), lambda s: np.array([-1 + 2 * s, -1.0])]
    for side in sides:                                   # matrix ring
        for i in range(n):
            for k in range(n):
                q = []
                for di, dk in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    u = side((i + di) / n); s = ((k + dk) / n) ** g
                    x = (1 - s) * squircle(u) * sc + s * u * L
                    q.append(node(x, 1 if k + dk == 0 else (2 if k + dk == n else 0)))
                add(q); mat.append(0)
    return np.array(pts), np.array(cells), np.array(mat), np.array(flag)


def far_field(sig=1e-3, angle=np.deg2rad(30), E=1.0, nu=0.3):
    """plane-strain displacement of a uniform uniaxial stress along the given angle"""
    c, s = np.cos(angle), np.sin(angle); S = sig * np.array([[c * c, c * s], [c * s, s * s]])
    mu, lam = lame(E, nu)
    # plane strain: eps = (S - nu tr(S) I)(1+nu)/E restricted to the plane (sigma_zz = nu tr S)
    eps = (1 + nu) / E * (S - nu * (1 + nu) * np.trace(S) * np.eye(2))
    return lambda X: np.asarray(X) @ eps.T, eps


class Reference:
    def __init__(s, mesh, Ecell, u_dir, dir_nodes_fn, sref=4, nu=0.3):
        s.fine, s.parent = refine_ref(mesh, sref); s.s = sref
        Ef = Ecell[s.parent]
        dn = dir_nodes_fn(s.fine.V)
        g0 = lambda X: np.zeros((len(X), 2, 2))
        s.P = Problem(s.fine, np.ones(s.fine.ne, bool), u_dir, g0, dn, None, E=Ef, nu=nu)
        s.U, _ = s.P.solve(); s.nrm2 = float(s.U @ (s.P.K @ s.U))

    def error(s, Pc, Uc):
        e = s.U - prolong(Pc, Uc, s.fine, s.parent, s.s)
        return np.sqrt(float(e @ (s.P.K @ e)) / s.nrm2)

    def eval(s, c, Q):
        """reference solution at reference points Q of coarse cell c"""
        Q = np.atleast_2d(Q); out = np.zeros((len(Q), 2))
        cell0 = c * s.s * s.s; Uv = s.U.reshape(-1, 2)
        for k, q in enumerate(Q):
            ij = np.minimum(((q + 1) / 2 * s.s).astype(int), s.s - 1)
            fc = cell0 + ij[0] * s.s + ij[1]
            loc = (q + 1) / 2 * s.s - ij; loc = 2 * loc - 1
            N, _ = shapes(2, loc[None, :]); node = s.P.cb[fc]; m = node >= 0
            out[k] = N[0, m] @ Uv[node[m]]
        return out


def gains_from_reference(mesh, ref, h=0.5):
    """g[c,d] = |K| sum_i (u_i,xi_d xi_d)^2 / (3 |J e_d|^2), second derivative along the
    reference direction by central differences of the reference solution at the cell centre"""
    from design import cell_frames
    X, T, hd, vol = cell_frames(mesh)
    g = np.zeros((len(mesh.C), 2))
    for c in range(len(mesh.C)):
        for d in range(2):
            e = np.zeros(2); e[d] = h
            u = ref.eval(c, np.array([-e, np.zeros(2), e]))
            udd = (u[0] - 2 * u[1] + u[2]) / h ** 2
            Je = hd[c, d] / 2
            g[c, d] = vol[c] * (udd ** 2).sum() / (3 * Je ** 2)
    return g
