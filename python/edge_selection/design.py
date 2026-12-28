"""Edge-selection strategies for transition meshes at a prescribed budget of equipped edges.

zone        : standard local p-refinement, all edges of the cells closest to the
              stress raiser (distance from the hole/cavity centre), transitions at the rim
indicator   : all edges of the cells with the largest estimated quadratic error
              (isotropic, error-driven, no directional information)
obstruction : greedy over (cell, direction) pairs. By the reachability test, the
              quadratic channel along reference direction d is repaired only when all
              2^(dim-1) edges of the cell along d are equipped; its leading error is
              estimated from the directional second derivative of the field. The gain of
              a pair is that error, its cost the number of its edges not yet equipped.
"""
import numpy as np, heapq
from hier import refdata, shapes


def cell_frames(mesh):
    """cell centres, edge directions t_d (unit) and lengths h_d along each reference direction, volumes"""
    dim = mesh.dim; nv = 2 ** dim
    N, dN = shapes(dim, np.zeros((1, dim)))
    P = mesh.V[mesh.C]
    J = np.einsum('cad,ak->cdk', P, dN[0, :nv, :])            # columns: dx/dxi_k
    X = P.mean(1); h = 2 * np.linalg.norm(J, axis=1)            # (c,dim): length along xi_k
    T = J / np.linalg.norm(J, axis=1, keepdims=True)
    vol = np.abs(np.linalg.det(J)) * 2 ** dim
    return X, T, h, vol


def channel_gains(mesh, hess_fn):
    """g[c,d] ~ squared H1 error of the quadratic part of u along direction d on cell c (Q1 interpolation):
    for each component, (u_dd)^2 h_d^2 |K| / 12."""
    X, T, h, vol = cell_frames(mesh)
    Hs = hess_fn(X)                                             # (c,i,a,b)
    udd = np.einsum('cad,ciab,cbd->cid', T, Hs, T)              # second derivative along t_d
    return (udd ** 2).sum(1) * h ** 2 * vol[:, None] / 12.0


def edges_along(mesh):
    """E[c,d] = list of global edge ids of cell c along reference direction d"""
    _, _, ed = refdata(mesh.dim)
    out = [[None] * mesh.dim for _ in range(len(mesh.C))]
    for d in range(mesh.dim):
        loc = [e for e, (dd, s) in enumerate(ed) if dd == d]
        for c in range(len(mesh.C)):
            out[c][d] = mesh.ce[c, loc]
    return out


def select_zone(mesh, budget, center):
    dist = np.linalg.norm(mesh.V[mesh.C].mean(1) - center, axis=1)
    eq = np.zeros(mesh.ne, bool)
    for c in np.argsort(dist):
        new = ~eq[mesh.ce[c]]
        if eq.sum() + new.sum() > budget: break
        eq[mesh.ce[c]] = True
    return eq


def select_indicator(mesh, budget, gains):
    tot = gains.sum(1); eq = np.zeros(mesh.ne, bool)
    for c in np.argsort(-tot):
        new = ~eq[mesh.ce[c]]
        if eq.sum() + new.sum() > budget: break
        eq[mesh.ce[c]] = True
    return eq


def select_obstruction(mesh, budget, gains):
    E = edges_along(mesh); eq = np.zeros(mesh.ne, bool); used = 0
    heap = []; owners = [[] for _ in range(mesh.ne)]
    for c in range(len(mesh.C)):
        for d in range(mesh.dim):
            for e in E[c][d]: owners[e].append((c, d))
    for c in range(len(mesh.C)):
        for d in range(mesh.dim):
            cost = len(E[c][d])
            heapq.heappush(heap, (-gains[c, d] / cost, c, d, cost))
    while heap and used < budget:
        neg, c, d, cost = heapq.heappop(heap)
        cur = int((~eq[E[c][d]]).sum())
        if cur == 0: continue
        if cur != cost:                                          # neighbours made it cheaper: re-queue
            heapq.heappush(heap, (-gains[c, d] / cur, c, d, cur)); continue
        if used + cur > budget: continue
        eq[E[c][d]] = True; used += cur
        for e in E[c][d]:                                        # cheaper neighbours move up the queue
            for (c2, d2) in owners[e]:
                k = int((~eq[E[c2][d2]]).sum())
                if k > 0: heapq.heappush(heap, (-gains[c2, d2] / k, c2, d2, k))
    return eq


def _owners(mesh, E):
    owners = [[] for _ in range(mesh.ne)]
    for c in range(len(mesh.C)):
        for d in range(mesh.dim):
            for e in E[c][d]: owners[e].append((c, d))
    return owners


def closure(seed, eq, E, owners):
    """Edges that must be added to `eq` together with `seed` so that no cell is a
    transition element: every cell direction is either fully equipped or empty."""
    new = set(int(e) for e in seed if not eq[e]); stack = list(new)
    while stack:
        e = stack.pop()
        for (c, d) in owners[e]:
            for f in E[c][d]:
                f = int(f)
                if not eq[f] and f not in new:
                    new.add(f); stack.append(f)
    return new


def select_no_transition(mesh, budget, gains):
    """Same greedy as select_obstruction, but only cells of type Q4, one complete direction,
    or all directions are allowed: equipping a pair forces the closure along mesh chords."""
    E = edges_along(mesh); owners = _owners(mesh, E); eq = np.zeros(mesh.ne, bool); used = 0
    done = np.zeros((len(mesh.C), mesh.dim), bool)
    cand = sorted(((gains[c, d], c, d) for c in range(len(mesh.C)) for d in range(mesh.dim)), reverse=True)
    # evaluate each candidate by gain of all pairs completed by its closure / closure size
    heap = []
    for g, c, d in cand:
        cl = closure(E[c][d], eq, E, owners)
        pairs = {(c2, d2) for f in cl for (c2, d2) in owners[f]}
        G = sum(gains[p] for p in pairs); heapq.heappush(heap, (-G / max(len(cl), 1), c, d, len(cl)))
    while heap and used < budget:
        neg, c, d, k = heapq.heappop(heap)
        if done[c, d]: continue
        cl = closure(E[c][d], eq, E, owners)
        if len(cl) != k:
            pairs = {(c2, d2) for f in cl for (c2, d2) in owners[f] if not done[c2, d2]}
            G = sum(gains[p] for p in pairs); heapq.heappush(heap, (-G / max(len(cl), 1), c, d, len(cl))); continue
        if used + len(cl) > budget: continue
        idx = np.fromiter(cl, int); eq[idx] = True; used += len(cl)
        for f in cl:
            for (c2, d2) in owners[f]:
                if eq[E[c2][d2]].all(): done[c2, d2] = True
    return eq


def transition_cells(mesh, eq):
    """number of cells with a partially equipped direction (genuine transition elements)"""
    E = edges_along(mesh); n = 0
    for c in range(len(mesh.C)):
        if any(0 < eq[E[c][d]].sum() < len(E[c][d]) for d in range(mesh.dim)): n += 1
    return n


def select_marginal_interp(mesh, budget, u_fn, g_fn, free_mask=None):
    """Edge-by-edge greedy on the true local interpolation error: the gain of an edge is the
    reduction of the squared energy interpolation error of the cells around it, given the edges
    already equipped. Captures partial pairs. Needs the field (or its local Taylor polynomial)."""
    from localerr import local_EI2
    from hier import refdata
    _, EDG, _ = refdata(mesh.dim); nc = len(mesh.C); nl = len(EDG)
    eq = np.zeros(mesh.ne, bool) if free_mask is None else ~free_mask.copy()
    cand = np.ones(mesh.ne, bool) if free_mask is None else free_mask.copy()
    cells_of = [[] for _ in range(mesh.ne)]
    for c in range(nc):
        for k in range(nl): cells_of[mesh.ce[c, k]].append((c, k))
    act = eq[mesh.ce]
    base = local_EI2(mesh, u_fn, g_fn, act)
    # gain of each edge given current state: local recomputation of the affected cells
    def gain(e):
        cs = [c for c, k in cells_of[e]]
        a = act[cs].copy()
        for i, (c, k) in enumerate(cells_of[e]): a[i, k] = True
        sub = type(mesh).__new__(type(mesh)); sub.V = mesh.V; sub.C = mesh.C[cs]; sub.dim = mesh.dim
        return base[cs].sum() - local_EI2(sub, u_fn, g_fn, a).sum()
    G = {e: gain(e) for e in np.flatnonzero(cand & ~eq)}
    heap = [(-v, e) for e, v in G.items()]; heapq.heapify(heap); used = 0
    while heap and used < budget:
        v, e = heapq.heappop(heap)
        if eq[e]: continue
        cur = gain(e)
        if abs(cur + v) > 1e-14 * max(1.0, abs(v)):
            heapq.heappush(heap, (-cur, e)); continue
        eq[e] = True; used += 1
        cs = [c for c, k in cells_of[e]]
        for c, k in cells_of[e]: act[c, k] = True
        sub = type(mesh).__new__(type(mesh)); sub.V = mesh.V; sub.C = mesh.C[cs]; sub.dim = mesh.dim
        base[cs] = local_EI2(sub, u_fn, g_fn, act[cs])
    return eq
