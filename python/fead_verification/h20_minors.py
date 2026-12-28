"""Proposition 3 in exact arithmetic.

1. Symbolic: with D = 0 the 3x3 minors of the rows s(A), s(B), s(C), and with D = e3 the determinant of the 6x6 matrix made of the
   rows b(A,D), b(B,D), s(D) and s(A), s(B), s(C), factor into the determinants that define m and r.
2. Integer: the rank of C20 for every choice of A, B, C, D in {-1,0,1}^3, by fraction-free elimination on integers, against the
   formula rank = m (D = 0) or r + m (D != 0) with r and m computed on integers as well."""
import itertools, numpy as np, sympy as sp
def s(U): return [U[0]**2, U[1]**2, U[2]**2, U[0]*U[1], U[1]*U[2], U[2]*U[0]]
def b(U, V): return [sp.expand(x-y-z) for x, y, z in zip(s([p+q for p, q in zip(U, V)]), s(U), s(V))]
def symbolic():
    A, B, C = (sp.symbols(f'{k}1:4') for k in 'abc'); d2 = lambda U, V: U[0]*V[1]-U[1]*V[0]
    M = sp.Matrix([b(A, (0, 0, 1)), b(B, (0, 0, 1)), s((0, 0, 1)), s(A), s(B), s(C)])
    det = sp.factor(M.det()); print('D = e3, rows b(A,D) b(B,D) s(D) s(A) s(B) s(C): det =', det)
    # expected: product of the planar determinants of the classes modulo D
    print('  equals +-(A^B)^2 (B^C)(C^A):', sp.simplify(det**2-(d2(A, B)**2*d2(B, C)*d2(C, A))**2) == 0)
    P = sp.Matrix([[u[0]**2, u[1]**2, u[0]*u[1]] for u in (A, B, C)]); print('D = 0, planar minor:', sp.factor(P.det()))
def rank(M):
    """fraction-free (Bareiss) rank of a stack of integer matrices"""
    M = M.astype(np.int64).copy(); k, m, n = M.shape; r = np.zeros(k, int); prev = np.ones(k, np.int64); i = np.arange(k)
    for c in range(n):
        ok = r < m; cand = np.where(np.arange(m)[None] >= r[:, None], M[:, :, c] != 0, False); has = cand.any(1) & ok
        if not has.any(): continue
        j = i[has]; p = cand[has].argmax(1); rr = r[has]; t = M[j, p].copy(); M[j, p] = M[j, rr]; M[j, rr] = t; piv = t[:, c]
        low = np.arange(m)[None] > rr[:, None]
        N = (M[j]*piv[:, None, None]-M[j][:, :, c][:, :, None]*t[:, None, :]); q, rem = np.divmod(N, prev[has][:, None, None]); assert not rem[low].any()
        M[j] = np.where(low[:, :, None], q, M[j]); prev[has] = piv; r[has] += 1
    return r
def integer(chunk=27**3):
    V = np.array(list(itertools.product((-1, 0, 1), repeat=3))); S = lambda U: np.stack([U[..., 0]**2, U[..., 1]**2, U[..., 2]**2, U[..., 0]*U[..., 1], U[..., 1]*U[..., 2], U[..., 2]*U[..., 0]], -1)
    T = np.array(list(itertools.product(range(27), repeat=3))); A, B, C = (V[T[:, k]] for k in range(3)); count = {}; bad = 0
    for D in V:
        Dn = np.broadcast_to(D, A.shape); bb = lambda U: S(U+Dn)-S(U)-S(Dn)
        rk = rank(np.stack([S(A), S(B), S(C), bb(A), bb(B), bb(C), S(Dn)], 1)); r = rank(np.stack([A, B, C, Dn], 1))
        # classes modulo D: cross product with D (or the vector itself when D = 0); lines counted by vanishing cross products
        cl = [np.cross(U, Dn) if D.any() else U for U in (A, B, C)]; nz = [u.any(1) for u in cl]
        par = lambda u, v: ~np.cross(u, v).any(1); m = nz[0].astype(int)+(nz[1] & ~(nz[0] & par(cl[0], cl[1])))+(nz[2] & ~(nz[0] & par(cl[0], cl[2])) & ~(nz[1] & par(cl[1], cl[2])))
        bad += int((rk != (r+m if D.any() else m)).sum())
        for v, c in zip(*np.unique(rk, return_counts=True)): count[bool(D.any()), int(v)] = count.get((bool(D.any()), int(v)), 0)+int(c)
    print('integer cases:', 27**4, ' disagreements:', bad); print('ranks with D = 0:', {k[1]: v for k, v in sorted(count.items()) if not k[0]}); print('ranks with D != 0:', {k[1]: v for k, v in sorted(count.items()) if k[0]})
if __name__ == '__main__': symbolic(); integer()
