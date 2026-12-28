"""Hierarchical vertex + edge-mode elasticity on quadrilaterals (2D, plane strain) and
hexahedra (3D), with bilinear/trilinear geometry and any subset of equipped edges.

Space of a cell: Q1 vertex functions plus, for every equipped edge, the quadratic edge
bubble (1-xi_d^2) * prod over the other directions of (1 +- xi)/2. With all edges
equipped the space is serendipity Q8 / H20; with some it is a transition element.
Conformity is automatic: an edge mode lives on the global edge.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla

# ---------------------------------------------------------------- reference
REF2 = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
EDG2 = [(0, 1), (1, 2), (2, 3), (3, 0)]
REF3 = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                 [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
EDG3 = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def refdata(dim):
    REF, EDG = (REF2, EDG2) if dim == 2 else (REF3, EDG3)
    ed = []                       # (direction, signs of the other coordinates)
    for a, b in EDG:
        d = int(np.flatnonzero(REF[a] != REF[b])[0])
        ed.append((d, REF[a].copy()))
    return REF, EDG, ed


def shapes(dim, Q):
    """Q (nq,dim) -> N (nq,nb), dN (nq,nb,dim); nb = 2^dim + #edges."""
    REF, EDG, ed = refdata(dim)
    nq = len(Q); nv = len(REF); nb = nv + len(EDG)
    N = np.zeros((nq, nb)); dN = np.zeros((nq, nb, dim))
    for a in range(nv):
        f = np.ones(nq); g = [np.ones(nq) for _ in range(dim)]
        for k in range(dim):
            fk = (1 + REF[a, k] * Q[:, k]) / 2; dk = REF[a, k] / 2 * np.ones(nq)
            for m in range(dim):
                g[m] = g[m] * (dk if m == k else fk)
            f = f * fk
        N[:, a] = f; dN[:, a, :] = np.stack(g, 1)
    for e, (d, s) in enumerate(ed):
        f = np.ones(nq); g = [np.ones(nq) for _ in range(dim)]
        for k in range(dim):
            if k == d:
                fk = 1 - Q[:, k] ** 2; dk = -2 * Q[:, k]
            else:
                fk = (1 + s[k] * Q[:, k]) / 2; dk = s[k] / 2 * np.ones(nq)
            for m in range(dim):
                g[m] = g[m] * (dk if m == k else fk)
            f = f * fk
        N[:, nv + e] = f; dN[:, nv + e, :] = np.stack(g, 1)
    return N, dN


def rule(dim, n):
    g, w = np.polynomial.legendre.leggauss(n)
    G = np.stack(np.meshgrid(*([g] * dim), indexing='ij'), -1).reshape(-1, dim)
    W = np.prod(np.stack(np.meshgrid(*([w] * dim), indexing='ij'), -1).reshape(-1, dim), 1)
    return G, W


def lame(E=1.0, nu=0.3):
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))


# ---------------------------------------------------------------- mesh topology
class Mesh:
    def __init__(s, V, C):
        s.V = np.asarray(V, float); s.C = np.asarray(C, int); s.dim = s.V.shape[1]
        REF, EDG, ed = refdata(s.dim); s.ed = ed
        keys = {}; ce = np.zeros((len(C), len(EDG)), int)
        for c in range(len(C)):
            for e, (a, b) in enumerate(EDG):
                k = (min(C[c, a], C[c, b]), max(C[c, a], C[c, b]))
                if k not in keys: keys[k] = len(keys)
                ce[c, e] = keys[k]
        s.edges = np.array(sorted(keys, key=keys.get)); s.ce = ce; s.ne = len(keys)

    def edge_dir_len(s):
        """For every cell and local edge: physical length (cells x edges)."""
        REF, EDG, _ = refdata(s.dim)
        P = s.V[s.C]
        return np.stack([np.linalg.norm(P[:, b] - P[:, a], axis=1) for a, b in EDG], 1)


# ---------------------------------------------------------------- solver
class Problem:
    """Elasticity with exact displacement u_fn(X)->(n,dim) and its gradient g_fn(X)->(n,dim,dim)."""

    def __init__(s, mesh, equip, u_fn, g_fn, dirichlet_nodes, neumann_faces=None,
                 E=1.0, nu=0.3, nq=4, f_fn=None):
        s.m = mesh; s.dim = mesh.dim
        Ec = np.broadcast_to(np.asarray(E, float), (len(mesh.C),)).copy()
        s.mu_c, s.lam_c = lame(Ec, nu); s.mu, s.lam = lame(float(Ec.mean()), nu); s.f_fn = f_fn
        s.equip = np.asarray(equip, bool); s.u_fn = u_fn; s.g_fn = g_fn
        dim = s.dim; nv = len(mesh.V)
        s.eid = -np.ones(mesh.ne, int); s.eid[s.equip] = np.arange(s.equip.sum())
        s.nnode = nv + s.equip.sum(); s.ndof = dim * s.nnode
        # cell -> basis -> global node (or -1)
        ce = np.where(s.equip[mesh.ce], nv + s.eid[mesh.ce], -1)
        s.cb = np.concatenate([mesh.C, ce], 1)
        s.Q, s.W = rule(dim, nq)
        s.N, s.dN = shapes(dim, s.Q)
        s.dir_nodes = dirichlet_nodes; s.neu = neumann_faces

    def _geom(s, cells):
        dim = s.dim; nv = 2 ** dim
        P = s.m.V[s.m.C[cells]]                                    # (c,nv,dim)
        J = np.einsum('cad,qak->cqdk', P, s.dN[:, :nv, :])          # dx_d/dxi_k
        dJ = np.linalg.det(J); Ji = np.linalg.inv(J)
        G = np.einsum('qbk,cqkd->cqbd', s.dN, Ji)                   # physical grads
        X = np.einsum('qa,cad->cqd', s.N[:, :nv], P)
        return G, dJ * s.W[None, :], X

    def assemble(s, chunk=4000):
        dim = s.dim; nb = s.N.shape[1]; nc = len(s.m.C)
        rows = []; cols = []; vals = []
        for c0 in range(0, nc, chunk):
            cells = np.arange(c0, min(nc, c0 + chunk))
            G, w, _ = s._geom(cells)
            # B-free elasticity: K_{ai,bj} = mu (Ga.Gb d_ij + Ga_j Gb_i) + lam Ga_i Gb_j
            GG = np.einsum('cqad,cqbd,cq->cab', G, G, w)
            Gij = np.einsum('cqai,cqbj,cq->cabij', G, G, w)
            mu = s.mu_c[cells][:, None, None, None, None]; lam = s.lam_c[cells][:, None, None, None, None]
            K = mu * (GG[..., None, None] * np.eye(dim)[None, None, None]
                      + Gij.transpose(0, 1, 2, 4, 3)) + lam * Gij
            K = K.transpose(0, 1, 3, 2, 4).reshape(len(cells), nb * dim, nb * dim)
            node = s.cb[cells]                                       # (c,nb)
            dof = (node[:, :, None] * dim + np.arange(dim)).reshape(len(cells), -1)
            act = np.repeat(node >= 0, dim, axis=1)
            R = np.broadcast_to(dof[:, :, None], K.shape); Cc = np.broadcast_to(dof[:, None, :], K.shape)
            M = act[:, :, None] & act[:, None, :]
            rows.append(R[M]); cols.append(Cc[M]); vals.append(K[M])
        s.K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(s.ndof, s.ndof))
        return s.K

    def interpolant(s):
        """Nodal values at vertices; edge dof = u(mid) - mean of the endpoints."""
        dim = s.dim; nv = len(s.m.V); U = np.zeros((s.nnode, dim))
        U[:nv] = s.u_fn(s.m.V)
        e = np.flatnonzero(s.equip); a, b = s.m.edges[e, 0], s.m.edges[e, 1]
        mid = 0.5 * (s.m.V[a] + s.m.V[b])
        U[nv + s.eid[e]] = s.u_fn(mid) - 0.5 * (U[a] + U[b])
        return U.ravel()

    def neumann_load(s, nqf=4):
        """Consistent traction sigma(u) n_h on the faces listed in s.neu = (cells, fixed axis, sign, center)."""
        F = np.zeros(s.ndof)
        if s.f_fn is not None:
            dim = s.dim; nc = len(s.m.C)
            for c0 in range(0, nc, 4000):
                cells = np.arange(c0, min(nc, c0 + 4000))
                G, w, X = s._geom(cells)
                fv = s.f_fn(X.reshape(-1, dim)).reshape(len(cells), -1, dim)
                Fe = np.einsum('qb,cqi,cq->cbi', s.N, fv, w)
                node = s.cb[cells]; m = node >= 0
                for i in range(dim):
                    np.add.at(F, node[m] * dim + i, Fe[..., i][m])
        if s.neu is None: return F
        cells, axis, sign, center = s.neu
        dim = s.dim; g, wg = np.polynomial.legendre.leggauss(nqf)
        if dim == 2:
            T = g[:, None]; Wt = wg
        else:
            T = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
            Wt = np.outer(wg, wg).ravel()
        nv = 2 ** dim
        for c, ax, sg in zip(cells, axis, sign):
            others = [k for k in range(dim) if k != ax]
            Q = np.zeros((len(T), dim)); Q[:, others] = T; Q[:, ax] = sg
            N, dN = shapes(dim, Q)
            P = s.m.V[s.m.C[c]]; X = N[:, :nv] @ P
            J = np.einsum('ad,qak->qdk', P, dN[:, :nv, :])
            if dim == 2:
                t = J[:, :, others[0]]; n = np.stack([t[:, 1], -t[:, 0]], 1); dA = np.linalg.norm(n, axis=1)
            else:
                n = np.cross(J[:, :, others[0]], J[:, :, others[1]]); dA = np.linalg.norm(n, axis=1)
            n = n / dA[:, None]
            flip = np.einsum('qd,qd->q', n, X - center) > 0           # solid outward normal points to the hole centre
            n[flip] *= -1
            gr = s.g_fn(X); eps = 0.5 * (gr + gr.transpose(0, 2, 1))
            sig = 2 * s.mu * eps + s.lam * np.trace(eps, axis1=1, axis2=2)[:, None, None] * np.eye(dim)
            tr = np.einsum('qij,qj->qi', sig, n) * (dA * Wt)[:, None]
            for b in range(N.shape[1]):
                gn = s.cb[c, b]
                if gn < 0: continue
                F[gn * dim:(gn + 1) * dim] += N[:, b] @ tr
        return F

    def solve(s):
        if not hasattr(s, 'K'): s.assemble()
        dim = s.dim; UI = s.interpolant()
        fixed = np.zeros(s.nnode, bool); fixed[s.dir_nodes] = True
        e = np.flatnonzero(s.equip)
        fixed[len(s.m.V) + s.eid[e]] = np.isin(s.m.edges[e, 0], s.dir_nodes) & np.isin(s.m.edges[e, 1], s.dir_nodes)
        fd = np.repeat(fixed, dim); free = ~fd
        U = np.zeros(s.ndof); U[fd] = UI[fd]
        F = s.neumann_load()
        A = s.K[free][:, free].tocsc()
        U[free] = spla.spsolve(A, F[free] - s.K[free][:, fd] @ U[fd])
        s.free = free; s.A = A
        return U, UI

    def errors(s, U, chunk=4000):
        """Energy errors per cell, sum sigma:eps over the cell (twice the strain energy)."""
        dim = s.dim; nc = len(s.m.C); out = np.zeros(nc); nrm = np.zeros(nc)
        Uv = U.reshape(-1, dim)
        for c0 in range(0, nc, chunk):
            cells = np.arange(c0, min(nc, c0 + chunk))
            G, w, X = s._geom(cells)
            node = s.cb[cells]; Ue = np.where((node >= 0)[..., None], Uv[np.maximum(node, 0)], 0.0)
            gh = np.einsum('cqbd,cbi->cqid', G, Ue)                    # du_i/dx_d
            ge = s.g_fn(X.reshape(-1, dim)).reshape(gh.shape)
            for gg, tgt in ((ge - gh, out), (ge, nrm)):
                eps = 0.5 * (gg + gg.swapaxes(-1, -2))
                e = 2 * s.mu_c[cells][:, None] * np.einsum('cqij,cqij->cq', eps, eps) + s.lam_c[cells][:, None] * np.trace(eps, axis1=-2, axis2=-1) ** 2
                tgt[cells] = np.einsum('cq,cq->c', e, w)
        return out, nrm

    def cond(s):
        A = s.A
        lmax = spla.eigsh(A, k=1, which='LA', return_eigenvectors=False)[0]
        lmin = spla.eigsh(A, k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
        return lmax / lmin


def fd_grad(u_fn, h=1e-6):
    def g(X):
        X = np.asarray(X, float); dim = X.shape[1]; out = np.zeros((len(X), dim, dim))
        for d in range(dim):
            e = np.zeros(dim); e[d] = h
            out[:, :, d] = (u_fn(X + e) - u_fn(X - e)) / (2 * h)
        return out
    return g


def fd_hess(u_fn, h=1e-4):
    """d2 u_i / dx_a dx_b -> (n,dim,dim,dim)"""
    def H(X):
        X = np.asarray(X, float); dim = X.shape[1]; out = np.zeros((len(X), dim, dim, dim))
        for a in range(dim):
            for b in range(dim):
                ea = np.zeros(dim); ea[a] = h; eb = np.zeros(dim); eb[b] = h
                out[:, :, a, b] = (u_fn(X + ea + eb) - u_fn(X + ea - eb) - u_fn(X - ea + eb) + u_fn(X - ea - eb)) / (4 * h * h)
        return out
    return H


def body_force(u_fn, E=1.0, nu=0.3, h=1e-4):
    """f = -div sigma(u) = -(mu lap u + (lam+mu) grad div u), homogeneous material"""
    mu, lam = lame(E, nu); Hf = fd_hess(u_fn, h)
    def f(X):
        H = Hf(X)                                           # (n,i,a,b)
        lap = np.einsum('niaa->ni', H); gdiv = np.einsum('naab->nb', H)
        return -(mu * lap + (lam + mu) * gdiv)
    return f


def refine_ref(mesh, s):
    """Subdivide every cell s^dim times in its reference coordinates (2D). Returns fine Mesh,
    parent cell and reference offsets of the fine vertices, and a map fine cell -> parent."""
    assert mesh.dim == 2
    V = mesh.V; C = mesh.C; ids = {}; pts = []; cells = []; parent = []
    t = np.linspace(-1, 1, s + 1)
    N, _ = shapes(2, np.stack(np.meshgrid(t, t, indexing='ij'), -1).reshape(-1, 2))
    for c in range(len(C)):
        X = N[:, :4] @ V[C[c]]; X = X.reshape(s + 1, s + 1, 2)
        def nid(i, j):
            k = tuple(np.round(X[i, j] * 1e10).astype(np.int64))
            if k not in ids: ids[k] = len(pts); pts.append(X[i, j])
            return ids[k]
        for i in range(s):
            for j in range(s):
                cells.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]); parent.append(c)
    return Mesh(np.array(pts), np.array(cells)), np.array(parent)


def prolong(Pc, Uc, fine, parent, s):
    """Coarse solution (Problem Pc, vector Uc) as a vector of the all-edges space on the nested fine mesh."""
    dim = 2; Uv = Uc.reshape(-1, dim); nvf = len(fine.V)
    t = np.linspace(-1, 1, s + 1)
    out_v = np.zeros((nvf, dim)); out_e = np.zeros((fine.ne, dim))
    def eval_at(c, Q):
        N, _ = shapes(2, Q); node = Pc.cb[c]; m = node >= 0
        return N[:, m] @ Uv[node[m]]
    fc = 0
    for c in range(len(Pc.m.C)):
        for i in range(s):
            for j in range(s):
                q0 = np.array([t[i], t[j]]); dq = np.array([t[i + 1] - t[i], t[j + 1] - t[j]])
                corners = q0 + (REF2 + 1) / 2 * dq
                vals = eval_at(c, corners); out_v[fine.C[fc]] = vals
                mids = np.array([(corners[a] + corners[b]) / 2 for a, b in EDG2])
                vm = eval_at(c, mids)
                for e, (a, b) in enumerate(EDG2):
                    out_e[fine.ce[fc, e]] = vm[e] - 0.5 * (vals[a] + vals[b])
                fc += 1
    return np.concatenate([out_v, out_e]).ravel()
