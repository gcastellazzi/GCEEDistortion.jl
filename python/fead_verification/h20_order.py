"""Section 3: the kernel of the obstruction matrix decides the order of convergence of H20 on a mesh.

The vertices of the n x n x n grid of the cube (-1/2,1/2)^3 are displaced by +-(h/2)(a,b,c) with alternating signs, so that
every cell is the map of the article with p = +-(a,b,c) = +-(0.2,0.2,0.1), the cell of Table 3. The obstruction of a quadratic
field is its second derivative along D = (a,b,c). The two fields are mirror images in the plane y = 0, so they have the same
errors on the undistorted grid:
    u_minus = (x + y) sin(x - y),  second derivative along D zero everywhere (D.grad(x - y) = 0)
    u_plus  = (x - y) sin(x + y)
Columns: H1 seminorm of the interpolation error and of the finite element error (Poisson, exact Dirichlet data), the ratios between
levels, and the share of the squared interpolation error carried by the quadratic Taylor terms."""
import sys, os, csv, itertools, numpy as np, scipy.sparse as ss, scipy.sparse.linalg as sl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavity_tables as ct
def sign(s):
    """value, gradient and Hessian of (x + s y) sin(x - s y)"""
    def wv(X): return X[..., 0]+s*X[..., 1], X[..., 0]-s*X[..., 1]
    def f(X): w, v = wv(X); return w*np.sin(v)
    def g(X): w, v = wv(X); S, C = np.sin(v), np.cos(v); return np.stack([S+w*C, s*(S-w*C), 0*w], -1)
    def H(X):
        w, v = wv(X); S, C = np.sin(v), np.cos(v); O = np.zeros(X.shape[:-1]+(3, 3))
        O[..., 0, 0] = 2*C-w*S; O[..., 1, 1] = -2*C-w*S; O[..., 0, 1] = O[..., 1, 0] = s*w*S; return O
    return f, g, H
def mesh(n, p):
    i = np.array(list(itertools.product(range(n+1), repeat=3))); h = 1/n
    X = -.5+h*i+h/2*np.array(p)*((-1.)**i.sum(1))[:, None]; idx = lambda a: a[..., 0]*(n+1)**2+a[..., 1]*(n+1)+a[..., 2]
    c = np.array(list(itertools.product(range(n), repeat=3))); return X, idx(c[:, None]+np.array(list(itertools.product((0, 1), repeat=3))))
def run(n, p, name, s, m=5):
    f, g, H = sign(s); X, C = mesh(n, p); M = ct.Mesh(X, C, name, m); nc = len(C); gq = g(M.xq)
    e = lambda u: (M.wd*((gq-np.einsum('cqia,ca->cqi', M.B, u))**2).sum(-1)).sum()
    EI = e(f(M.xn)); y = M.xq-M.xc[:, None]; yn = M.xn-M.xc[:, None]; h = H(M.xc)
    r = np.einsum('cij,cqj->cqi', h, y)-np.einsum('cqia,ca->cqi', M.B, .5*np.einsum('cni,cij,cnj->cn', yn, h, yn)); quad = (M.wd*(r**2).sum(-1)).sum()
    flat = M.xn.reshape(-1, 3); _, first, con = np.unique(np.round(flat, 9), axis=0, return_index=True, return_inverse=True); con = con.reshape(nc, -1); N = len(first)
    K = np.einsum('cq,cqia,cqib->cab', M.wd, M.B, M.B, optimize=True); na = con.shape[1]
    A = ss.coo_matrix((K.ravel(), (np.repeat(con, na, 1).ravel(), np.tile(con, (1, na)).ravel())), (N, N)).tocsr()
    F = np.bincount(con.ravel(), np.einsum('cq,cq,qa->ca', M.wd, -np.trace(H(M.xq), axis1=-2, axis2=-1), M.N(M.q)).ravel(), N)
    # boundary nodes: those on faces that belong to one cell
    nd = M.nd; faces = {}; 
    for d in range(3):
        for t in (-1, 1):
            loc = np.flatnonzero(nd[:, d] == t); key = np.sort(con[:, loc], 1)
            for row in key: k = tuple(row); faces[k] = faces.get(k, 0)+1
    bd = np.zeros(N, bool); bd[np.unique(np.concatenate([k for k, v in faces.items() if v == 1]))] = True
    u = f(flat[first]); fr = ~bd
    if fr.any(): u[fr], info = sl.cg(A[fr][:, fr], F[fr]-A[fr][:, bd]@u[bd], x0=u[fr], M=ss.diags(1/A.diagonal()[fr]), rtol=1e-11); assert info == 0
    nrm = (M.wd*(gq**2).sum(-1)).sum(); J = M.qSJ().min()
    return dict(space=name, distorted=int(any(p)), field='minus' if s > 0 else 'plus', n=n, q_SJ=J, EI=np.sqrt(EI/nrm), Eh=np.sqrt(e(u[con])/nrm), quad_share=quad/EI)
if __name__ == '__main__':
    rows = []
    for name in ('H8', 'H20', 'H27'):
        for p in ((0, 0, 0), (.2, .2, .1)):
            for s in (1, -1):
                for n in (2, 4, 8, 16, 32)[:5 if name == 'H20' and any(p) else 4]:
                    r = run(n, p, name, s, 4 if n == 32 else 5); prev = rows[-1] if n > 2 else None
                    r['rate_EI'] = np.log2(prev['EI']/r['EI']) if prev else float('nan'); r['rate_Eh'] = np.log2(prev['Eh']/r['Eh']) if prev else float('nan')
                    rows.append(r); print({k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h20_order.csv'), 'w', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
