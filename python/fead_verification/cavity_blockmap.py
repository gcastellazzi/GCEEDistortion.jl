"""Supplementary Table S2: H20 and H27 with every node on the curved block map of the O-grid, consistent traction, n = 8.

The nodes of a cell are 3x3x3 lattice points of the O-grid with 2n intervals. The twist rotates every node of the cavity
and relaxes the interior ones, mid nodes included, on the graph of the half edges of the element."""
import sys, os, csv, itertools, numpy as np, scipy.sparse as ss, scipy.sparse.linalg as sl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavity_tables as ct
def quadratic_ogrid(n):
    X, C, l = ct.ogrid(2*n); K = C.reshape(6, 2*n, 2*n, 2*n, 8); out = []
    for face in range(6):
        sgn = face % 2; k = K[face]
        for i, j, s in itertools.product(range(n), repeat=3):
            c = []
            for U, V, W in itertools.product((0, 1, 2), repeat=3):
                a, b, w = min((U if sgn else V), 1), min((V if sgn else U), 1), min(W, 1); u, v = (U-a, V-b) if sgn else (U-b, V-a)
                c.append(k[2*i+a, 2*j+b, 2*s+w, 4*u+2*v+W-w])
            out.append(c)
    return X, np.array(out), l
def twist(X, C, lev, top, deg, nd):
    if deg == 0: return X
    steps = [(a, b) for a in range(len(nd)) for b in range(a) if np.abs(nd[a]-nd[b]).sum() == 1]
    e = np.unique(np.sort(np.concatenate([C[:, p] for p in steps]), 1), axis=0); N = len(X); used = np.zeros(N, bool); used[C] = True
    A = ss.coo_matrix((np.ones(len(e)), e.T), (N, N)).tocsr(); A = A+A.T; L = (ss.diags(np.asarray(A.sum(1)).ravel())-A).tocsr()
    d = np.zeros((N, 3)); c = lev == 0; d[c] = X[c]@ct.rot(np.radians(deg)).T-X[c]; I = used & (lev > 0) & (lev < top)
    d[I] = sl.splu(L[I][:, I].tocsc()).solve(-(L[I][:, ~I]@d[~I])); return X+d
def sampled_sj(M, m=5):
    """scaled Jacobian on m^3 points: on a curved cell the minimum need not be at a corner"""
    t = np.linspace(-1, 1, m); J = np.einsum('qda,cai->cqdi', M.D(np.array(list(itertools.product(t, repeat=3)))), M.P)
    return (np.linalg.det(J)/np.prod(np.linalg.norm(J, axis=-1), -1)).min()
if __name__ == '__main__':
    n = 8; X, C27, lev = quadratic_ogrid(n); rows = []
    nd = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)
    for name, keep in (('H20', (nd == 0).sum(1) <= 1), ('H27', np.ones(27, bool))):
        C = C27[:, keep]; ref = {}
        for deg in (0, 45):
            M = ct.IsoMesh(twist(X, C, lev, 2*n, deg, nd[keep])[C], name)
            for p in ('axis', 'edge', 'corner', 'hydro', 'shear'):
                F = ct.load(p); un = ct.solve(F, M); g = ct.grad(F, M.xq); S = lambda v: np.sqrt(v.sum())
                Eh, EI = S(M.energy(g, un)), S(M.energy(g, F[0](M.xn))); ref.setdefault(p, Eh)
                rows.append(dict(space=name, theta=deg, load=p, q_SJ=sampled_sj(M), Eh=Eh, EI=EI, Eh_ratio=Eh/ref[p], th34_EI=S(ct.taylor(F, M, (3, 4)))/EI, th234_EI=S(ct.taylor(F, M, (2, 3, 4)))/EI))
                print({k: (round(float(v), 5) if isinstance(v, float) and v > 1e-2 else v) for k, v in rows[-1].items()}, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cavity_blockmap.csv'), 'w', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
