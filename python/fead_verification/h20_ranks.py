"""Quadratic obstruction rank of trilinear H20 cells.

    python3 h20_ranks.py enumerate   rank of C_20 against the formula r+m on all (A,B,C,D) with entries -1, 0, 1 (up to the sign of A)
    python3 h20_ranks.py cavity      ranks and energy of the quadratic channels on the twisted O-grid"""
import sys, os, csv, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def s(U): return np.stack([U[..., 0]**2, U[..., 1]**2, U[..., 2]**2, U[..., 0]*U[..., 1], U[..., 1]*U[..., 2], U[..., 2]*U[..., 0]], -1)
def b(U, V): return s(U+V)-s(U)-s(V)
def C20(A, B, C, D): return np.stack([s(A), s(B), s(C), b(A, D), b(B, D), b(C, D), s(D)], -2)
def formula(A, B, C, D):
    """r+m for D != 0, m for D = 0 (Proposition on the quadratic rank of H20)"""
    P = np.eye(3)-np.outer(D, D)/(D@D) if D.any() else np.eye(3); lines = []
    for v in (P@A, P@B, P@C):
        if np.linalg.norm(v) > 1e-9 and all(np.linalg.norm(np.cross(v, w)) > 1e-9 for w in lines): lines.append(v)
    return len(lines)+(np.linalg.matrix_rank(np.array([A, B, C, D])) if D.any() else 0)
def enumerate_all():
    V = [np.array(v, float) for v in itertools.product((-1, 0, 1), repeat=3)]; bad = n = 0; seen = {}
    for A in V[13:]:
        T = np.array(list(itertools.product(V, V, V))); R = np.linalg.matrix_rank(C20(np.broadcast_to(A, T[:, 0].shape), T[:, 0], T[:, 1], T[:, 2]))
        for r, (B, C, D) in zip(R, T): bad += formula(A, B, C, D) != r; n += 1; k = (bool(D.any()), int(r)); seen[k] = seen.get(k, 0)+1
    print('cases', n, 'mismatches', bad, '(D != 0, rank): count', dict(sorted(seen.items())))
def cavity():
    import cavity_tables as ct
    rows = []
    for n in (8, 16):
        X, C, l = ct.ogrid(n)
        for deg in (0, 30, 45):
            Y = ct.twist(X, C, l, n, deg); P = Y[C]; S = ct.SG; co = lambda f: np.einsum('a,cai->ci', f, P)/8
            Ji = np.linalg.inv(np.stack([co(S[:, k]) for k in range(3)], -1))
            v = [np.einsum('cij,cj->ci', Ji, co(f)) for f in (S[:, 0]*S[:, 1], S[:, 1]*S[:, 2], S[:, 2]*S[:, 0], S.prod(1))]
            sv = np.linalg.svd(C20(*v), compute_uv=False); q = sv/sv[:, :1]
            rk = (q > 3e-15).sum(1)   # the ratios fall below 1e-15 or above 1e-13: the threshold lies in the gap
            out = dict(n=n, theta=deg, rank5=int((rk == 5).sum()), rank6=int((rk == 6).sum()), other=int(((rk != 5) & (rk != 6)).sum()),
                       largest_zero=float(q[:, 5][rk == 5].max()), smallest_nonzero=float(np.concatenate([q[:, 4], q[:, 5][rk == 6]]).min()), median_s6_s1=float(np.median(q[:, 5])))
            for p in ('axis', 'hydro'):
                F = ct.load(p); e = q2 = q3 = q23 = 0
                for z in range(0, len(C), 3072):
                    M = ct.Mesh(Y, C[z:z+3072], 'H20'); e += M.energy(ct.grad(F, M.xq), F[0](M.xn)).sum(); q2 += ct.taylor(F, M, (2,)).sum(); q3 += ct.taylor(F, M, (3,)).sum(); q23 += ct.taylor(F, M, (2, 3)).sum()
                out[p+'_quadratic'] = q2/e; out[p+'_cubic'] = q3/e; out[p+'_covariance'] = (q23-q2-q3)/e
            rows.append(out); print({k: (float('%.3g' % v) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    with open('h20_ranks_cavity.csv', 'w', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__ == '__main__':
    w = sys.argv[1:] or ['enumerate', 'cavity']
    if 'enumerate' in w: enumerate_all()
    if 'cavity' in w: cavity()
