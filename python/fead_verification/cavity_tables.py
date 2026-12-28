"""Spherical cavity under remote stress: independent NumPy implementation of the cavity tables of the paper.

H8, H20 and H27 on the same trilinear O-grid cells (mid nodes on the trilinear map), consistent cavity
traction sigma(u).n on the discrete facets, exact displacement on the cube. Import it or run cavity_run.py.
"""
import itertools, numpy as np, sympy as sp, scipy.sparse as ss, scipy.sparse.linalg as sl
a, nu, E, sg = .4, .3, 1., 1e-3
mu = E/2/(1+nu); lam = nu*E/((1+nu)*(1-2*nu))
_x = sp.symbols('x y z'); _X = sp.Matrix(_x); _r = sp.sqrt(sum(i**2 for i in _x))
def field(S):
    """exact solution: displacement, gradient, Hessian as vectorized functions"""
    S = sp.Matrix(S)*sg; e = (1+nu)*S-nu*S.trace()*sp.eye(3); q = (_X.T*S*_X)[0]; k = 1/(2*mu*(7-5*nu))
    U = e*_X+a**3*k*(5*(1-2*nu)*S*_X/_r**3+7.5*q*_X/_r**5-(6-5*nu)/2*S.trace()*_X/_r**3) \
        + a**5*k*(3*S*_X/_r**5-7.5*q*_X/_r**7+1.5*S.trace()*_X/_r**5)
    G = [U[i].diff(v) for i in range(3) for v in _x]; H = [g.diff(v) for g in G for v in _x]
    def f(L):
        F = sp.lambdify(_x, L, 'numpy', cse=True)
        return lambda P: np.stack([np.broadcast_to(np.asarray(c, float), P.shape[:-1]) for c in F(P[..., 0], P[..., 1], P[..., 2])], -1)
    return f(list(U)), f(G), f(H)
LOADS = {'axis': np.diag([0., 0, 1]), 'edge': np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]])/2., 'corner': np.ones((3, 3))/3.,
         'hydro': np.eye(3), 'shear': np.array([[0., 1, 0], [1, 0, 0], [0, 0, 0]])}
_cache = {}
def load(name):
    if name not in _cache: _cache[name] = field(LOADS[name])
    return _cache[name]
def ogrid(n, g=1.):
    t = np.tan(np.pi/4*np.linspace(-1, 1, n+1)); key = {}; pts = []; lev = []; cells = []
    def nid(p, s):
        k = tuple(np.round(p*1e6).astype(int))+(s,)
        if k not in key:
            tt = (s/n)**g; key[k] = len(pts); pts.append((1-tt)*a*p/np.linalg.norm(p)+tt*p); lev.append(s)
        return key[k]
    for ax in range(3):
        for sgn in (-1, 1):
            ids = np.zeros((n+1,)*3, int)
            for i, j in itertools.product(range(n+1), repeat=2):
                p = np.zeros(3); p[ax] = sgn; p[(ax+1) % 3] = t[i]; p[(ax+2) % 3] = t[j]
                for s in range(n+1): ids[i, j, s] = nid(p, s)
            for i, j, s in itertools.product(range(n), repeat=3):
                f = (lambda u, v: (i+u, j+v)) if sgn > 0 else (lambda u, v: (i+v, j+u))
                cells.append([ids[f(u, v)+(s+w,)] for u in (0, 1) for v in (0, 1) for w in (0, 1)])
    return np.array(pts), np.array(cells), np.array(lev)
def rot(th): c, s = np.cos(th), np.sin(th); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
EDG = ((0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7))
def twist(X, C, lev, n, deg):
    """cavity nodes rotated about e1, cube held, interior harmonic on the edge graph"""
    if deg == 0: return X
    ed = np.unique(np.sort(np.concatenate([C[:, e] for e in EDG]), 1), axis=0); N = len(X)
    A = ss.coo_matrix((np.ones(len(ed)), ed.T), (N, N)).tocsr(); A = A+A.T; L = (ss.diags(np.asarray(A.sum(1)).ravel())-A).tocsr()
    d = np.zeros((N, 3)); c = lev == 0; d[c] = X[c]@rot(np.radians(deg)).T-X[c]; I = (lev > 0) & (lev < n)
    d[I] = sl.splu(L[I][:, I].tocsc()).solve(-(L[I][:, ~I]@d[~I])); return X+d
def control(X, lev, n, deg):
    """boundary nodes held, interior nodes rotated about e1 by deg*4t(1-t), t = s (g = 1)"""
    Y = X.copy()
    for s in range(1, n): m = lev == s; Y[m] = X[m]@rot(np.radians(deg)*4*(s/n)*(1-s/n)).T
    return Y
SG = np.array(list(itertools.product((-1, 1), repeat=3)), float)
sup = lambda e: sum(k for k in e if k >= 2)
def space(name):
    if name == 'H8': ex = list(itertools.product((0, 1), repeat=3)); nd = SG
    else:
        ex = list(itertools.product((0, 1, 2), repeat=3)); nd = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)
        if name == 'H20': ex = [e for e in ex if sup(e) <= 2]; nd = nd[(nd == 0).sum(1) <= 1]
    def P(p, d=None):
        o = []
        for e in ex:
            e = list(e); c = 1.
            if d is not None: c = e[d]; e[d] = max(e[d]-1, 0)
            o.append(c*p[:, 0]**e[0]*p[:, 1]**e[1]*p[:, 2]**e[2])
        return np.stack(o, -1)
    Ai = np.linalg.inv(P(nd)); return nd, lambda p: P(p)@Ai, lambda p: np.stack([P(p, d)@Ai for d in range(3)], 1)
def rule(m): g, w = np.polynomial.legendre.leggauss(m); return np.array(list(itertools.product(g, repeat=3))), np.array([i*j*k for i, j, k in itertools.product(w, repeat=3)])
n8, N8, D8 = space('H8')
def dens(g):
    e = (g+np.swapaxes(g, -1, -2))/2; return 2*mu*(e**2).sum((-1, -2))+lam*np.trace(g, axis1=-2, axis2=-1)**2
stress = lambda g: mu*(g+np.swapaxes(g, -1, -2))+lam*np.trace(g, axis1=-2, axis2=-1)[..., None, None]*np.eye(3)
class Mesh:
    """cells P (nc,8,3) with quadrature data and the nodal interpolation of one space"""
    DG = staticmethod(lambda p: D8(p))  # derivatives of the geometry functions
    def __init__(s, X, C, name='H8', m=5):
        s.P = X[C]; s.C = C; s.name = name; s.nd, s.N, s.D = space(name); s.q, s.w = rule(m)
        J = np.einsum('qda,cai->cqdi', D8(s.q), s.P); s.det = np.linalg.det(J); assert s.det.min() > 0
        s.wd = s.det*s.w; s.B = np.einsum('cqid,qda->cqia', np.linalg.inv(J), s.D(s.q))
        s.xq = np.einsum('qa,cai->cqi', N8(s.q), s.P); s.xn = np.einsum('na,cai->cni', N8(s.nd), s.P); s.xc = s.P.mean(1); s.vol = s.wd.sum(1)
    def energy(s, g, un): return (s.wd*dens(g-np.einsum('cqja,cai->cqij', s.B, un))).sum(1)
    def qSJ(s):
        J = np.einsum('qda,cai->cqdi', s.DG(SG), s.P); return (np.linalg.det(J)/np.prod(np.linalg.norm(J, axis=-1), -1)).min(1)
    def qICN(s, m=5):
        t = np.linspace(-1, 1, m); J = np.einsum('qda,cai->cqdi', s.DG(np.array(list(itertools.product(t, repeat=3)))), s.P)
        return (3/np.linalg.norm(J, axis=(-1, -2))/np.linalg.norm(np.linalg.inv(J), axis=(-1, -2))).min(1)
class IsoMesh(Mesh):
    """isoparametric cells: P (nc,nodes,3) holds every node of the space, so the geometry has the order of the element"""
    def __init__(s, P, name, m=5):
        s.P = s.xn = P; s.name = name; s.nd, s.N, s.D = space(name); s.DG = s.D; s.q, s.w = rule(m)
        J = np.einsum('qda,cai->cqdi', s.D(s.q), P); s.det = np.linalg.det(J); assert s.det.min() > 0
        s.wd = s.det*s.w; s.B = np.einsum('cqid,qda->cqia', np.linalg.inv(J), s.D(s.q))
        s.xq = np.einsum('qa,cai->cqi', s.N(s.q), P); s.xc = np.einsum('a,nai->ni', s.N(np.zeros((1, 3)))[0], P); s.vol = s.wd.sum(1)
def grad(F, x): return F[1](x).reshape(*x.shape[:-1], 3, 3)
def mono(y, e): return y[..., 0]**e[0]*y[..., 1]**e[1]*y[..., 2]**e[2]
def gmono(y, e): return np.stack([e[d]*mono(y, [e[k]-(k == d) if e[k] else 0 for k in range(3)]) for d in range(3)], -1)
def exps(deg): return [e for d in deg for e in itertools.product(range(d+1), repeat=3) if sum(e) == d]
def coeffs(F, xc, deg):
    """Taylor coefficients D^e u/e! at xc: exact Hessian, higher orders by central differences of the Hessian"""
    from math import factorial as f
    H = lambda x: F[2](x).reshape(-1, 3, 3, 3); I = np.eye(3); T = {2: H(xc)}
    if deg >= 3: h = 1e-4; T[3] = np.stack([(H(xc+h*I[k])-H(xc-h*I[k]))/(2*h) for k in range(3)], -1)
    if deg >= 4:
        h = 2e-3; T[4] = np.stack([np.stack([(H(xc+h*(I[k]+I[l]))-H(xc+h*(I[k]-I[l]))-H(xc-h*(I[k]-I[l]))+H(xc-h*(I[k]+I[l])))/(4*h*h) for l in range(3)], -1) for k in range(3)], -2)
    out = {}
    for d in T:
        for e in exps((d,)):
            out[e] = T[d][(slice(None), slice(None))+tuple(i for i in range(3) for _ in range(e[i]))]/(f(e[0])*f(e[1])*f(e[2]))
    return out
def taylor(F, M, deg, diagonal=False):
    """per-cell energy of (1-I) applied to the Taylor terms of the degrees in deg; diagonal=True drops the off-diagonal Gram entries"""
    c = coeffs(F, M.xc, max(deg)); y = M.xn-M.xc[:, None]; yq = M.xq-M.xc[:, None]; tot = 0
    for e in exps(deg):
        r = gmono(yq, e)-np.einsum('cqja,ca->cqj', M.B, mono(y, e))
        if not diagonal: tot = tot+c[e][:, None, :, None]*r[:, :, None, :]
        else:
            for i in range(3):
                g = np.zeros(r.shape[:2]+(3, 3)); g[:, :, i, :] = c[e][:, i][:, None, None]*r; tot = tot+(M.wd*dens(g)).sum(1)
    return tot if diagonal else (M.wd*dens(tot)).sum(1)
def _iso(G):
    """isotropic elastic form from the block of int d_i phi_a d_j phi_b; dofs ordered (a,i)"""
    m = G.shape[1]; K = lam*G+mu*np.swapaxes(G, -1, -2)+mu*np.einsum('cabkk->cab', G)[..., None, None]*np.eye(3)
    return K.transpose(0, 1, 3, 2, 4).reshape(-1, 3*m, 3*m)
def solve(F, M):
    """finite element solution: exact values on the cube, consistent traction on the discrete cavity; returns cell nodal values"""
    nc = len(M.P); flat = M.xn.reshape(-1, 3); _, first, con = np.unique(np.round(flat, 9), axis=0, return_index=True, return_inverse=True)
    con = con.reshape(nc, -1); X = flat[first]; N = len(X); na = con.shape[1]; q, w = rule(2 if M.name == 'H8' else 3)
    J = np.einsum('qda,cai->cqdi', M.DG(q), M.P); wd = np.linalg.det(J)*w; B = np.einsum('cqid,qda->cqia', np.linalg.inv(J), M.D(q))
    dof = (3*con[:, :, None]+np.arange(3)).reshape(nc, -1); A = ss.csr_matrix((3*N, 3*N))
    for s in range(0, nc, 1024):
        z = slice(s, s+1024); Ke = _iso(np.einsum('cq,cqia,cqjb->cabij', wd[z], B[z], B[z], optimize=True)); d = dof[z]
        A = A+ss.coo_matrix((Ke.ravel(), (np.repeat(d, 3*na, 1).ravel(), np.tile(d, (1, 3*na)).ravel())), (3*N, 3*N)).tocsr()
    # consistent traction: int_cavity t.v = int sigma:grad v, since div sigma = 0 and v = 0 on the cube
    f = np.bincount(dof.ravel(), np.einsum('cq,cqja,cqij->cai', M.wd, M.B, stress(grad(F, M.xq)), optimize=True).reshape(nc, -1).ravel(), 3*N)
    u = F[0](X).ravel(); bd = np.repeat(np.isclose(np.abs(X).max(1), 1), 3); fr = ~bd; Af = A[fr][:, fr]
    s, info = sl.cg(Af, f[fr]-A[fr][:, bd]@u[bd], x0=u[fr], M=ss.diags(1/Af.diagonal()), rtol=1e-10); assert info == 0
    u[fr] = s; return u.reshape(-1, 3)[con]
def chi_max(M, deg=2):
    """max over cells of the worst relative energy error over the homogeneous vector fields of degree deg"""
    y = M.xn-M.xc[:, None]; yq = M.xq-M.xc[:, None]; best = 0; ex = exps((deg,))
    S = np.stack([gmono(yq, e) for e in ex], -1); R = S-np.stack([np.einsum('cqja,ca->cqj', M.B, mono(y, e)) for e in ex], -1)
    for s in range(0, len(M.P), 2048):
        z = slice(s, s+2048); g = lambda A: _iso(np.einsum('cq,cqia,cqjb->cabij', M.wd[z], A[z], A[z], optimize=True))
        KS = g(S); h = 1/np.sqrt(np.einsum('cii->ci', KS)); KS = KS*h[:, :, None]*h[:, None]; KR = g(R)*h[:, :, None]*h[:, None]
        w, V = np.linalg.eigh(KS); keep = w > 1e-10*w[:, -1:]; T = V*np.where(keep, 1/np.sqrt(np.abs(w)+1e-300), 0)[:, None]
        best = max(best, np.linalg.eigvalsh(np.swapaxes(T, 1, 2)@KR@T)[:, -1].max())
    return np.sqrt(best)
corr = lambda x, y: np.corrcoef(x, y)[0, 1]
