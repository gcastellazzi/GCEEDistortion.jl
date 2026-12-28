"""Independent quadrature and conforming Poisson experiments in 2D and 3D.

Geometry is multilinear. Shared enriched edges/faces use shared physical nodes.
The oracle uses exact Taylor derivatives and the *untruncated* physical metric;
it is an interpolation indicator, not an a posteriori error bound.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial

import numpy as np
import sympy as sp
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import pearsonr, spearmanr

from .elements import Q4, S8, transition, xi, eta
from .spatial import H8, H20, H27, zeta


@dataclass
class Reference:
    name: str
    nodes: np.ndarray
    functions: tuple
    variables: tuple

    def evaluate(self, points):
        points = np.asarray(points)
        args = points.T
        def evaluate_many(fs):
            return np.column_stack([np.broadcast_to(f(*args), len(points)) for f in fs])
        values = evaluate_many(self.functions[0])
        gradients = np.stack([evaluate_many(fs) for fs in self.functions[1:]], axis=-1)
        return values, gradients


@lru_cache(None)
def reference(name):
    if name.startswith('WT_'):
        from .wall_transition import wall_reference
        return wall_reference(name[3:])
    if name.startswith('T_'):
        space = transition(name[2:])
        variables, nodes = (xi, eta), space.nodes
    elif name in ('Q4', 'S8'):
        space = {'Q4': Q4, 'S8': S8}[name]
        variables, nodes = (xi, eta), space.nodes
    else:
        space = {'H8': H8, 'H20': H20, 'H27': H27}[name]
        variables = (xi, eta, zeta)
        nodes = list(product((-1, 1), repeat=3)) if name == 'H8' else [
            p for p in product((-1, 0, 1), repeat=3)
            if name == 'H27' or sum(v == 0 for v in p) <= 1]
    basis = [sp.sympify(b) for b in space.basis]
    V = sp.Matrix([[b.subs(dict(zip(variables, p))) for b in basis] for p in nodes])
    shapes = list((sp.Matrix([basis]) * V.inv()))
    funcs = [tuple(sp.lambdify(variables, b, 'numpy') for b in shapes)]
    funcs += [tuple(sp.lambdify(variables, sp.diff(b, v), 'numpy') for b in shapes)
              for v in variables]
    return Reference(name, np.array(nodes, dtype=float), tuple(funcs), variables)


@lru_cache(None)
def quadrature(dim, order):
    p, w = np.polynomial.legendre.leggauss(order)
    ids = np.array(list(product(range(order), repeat=dim)))
    return p[ids], np.prod(w[ids], axis=1)


@dataclass
class Mesh:
    points: np.ndarray
    elements: list
    boundary: np.ndarray
    n: int
    dim: int
    kind: str
    amplitude: float
    geometry_bound: float


def structured_mesh(n, kind, amplitude=0., seed=17):
    """Shared midsides; amplitude is a fraction of the Cartesian cell size.

    2D `mixed` enriches every edge of the right half: the left interface cells
    are T5_E. `opposite` equips all horizontal edges; `adjacent` equips even
    horizontal/vertical grid lines. Both sides of every edge agree on its order.
    """
    dim = 3 if kind.startswith('H') else 2
    rng = np.random.default_rng(seed)
    vertices = {}
    for idx in product(range(n+1), repeat=dim):
        p = np.array(idx, dtype=float)/n
        if all(0 < i < n for i in idx):
            p += rng.uniform(-amplitude, amplitude, dim)/n
        vertices[idx] = p
    points, lookup, boundary, elements = [], {}, [], []
    corners = list(product((-1, 1), repeat=dim))
    q1 = reference('H8' if dim == 3 else 'Q4')
    bound = 0.
    for idx in product(range(n), repeat=dim):
        if dim == 3:
            name = kind
        elif kind in ('Q4', 'S8'):
            name = kind
        else:
            i, j = idx
            if kind == 'opposite':
                edges = 'SN'
            elif kind == 'adjacent':
                edges = ('S' if j % 2 == 0 else 'N') + ('W' if i % 2 == 0 else 'E')
            elif kind == 'mixed':
                edges = 'SNEW' if i >= n//2 else ('E' if i == n//2-1 else '')
            else:
                raise ValueError(kind)
            name = 'T_' + edges if edges else 'Q4'
        ref = reference(name)
        # q1 node ordering may differ from itertools corner ordering.
        coords = np.array([vertices[tuple(np.array(idx)+(p.astype(int)+1)//2)]
                           for p in q1.nodes])
        _, dc = q1.evaluate(np.array(corners))
        J = np.einsum('qad,ae->qed', dc, coords)
        local_bound = np.max(np.sum(np.abs(2*n*J-np.eye(dim)), axis=2))
        bound = max(bound, local_bound)
        # Each derivative of a multilinear map is multiaffine. Convexity bounds
        # its infinity norm throughout the cell by the corner maximum.
        if local_bound >= 1:
            raise ValueError('Map failed the global ||2nJ-I||_inf < 1 certificate')
        Nv, _ = q1.evaluate(ref.nodes)
        physical = Nv @ coords
        conn = []
        for local, p in zip(ref.nodes, physical):
            key = tuple(2*np.array(idx) + local.astype(int)+1)
            if key not in lookup:
                lookup[key] = len(points)
                points.append(p)
                boundary.append(any(k in (0, 2*n) for k in key))
            else:
                np.testing.assert_allclose(points[lookup[key]], p, atol=2e-14)
            conn.append(lookup[key])
        elements.append((name, np.array(conn)))
    return Mesh(np.array(points), elements, np.array(boundary), n, dim, kind, amplitude, bound)


@lru_cache(None)
def manufactured(dim, quadratic=False):
    variables = sp.symbols('x y z')[:dim]
    x, y = variables[:2]
    if quadratic:
        u = x*x + sp.Rational(3, 10)*x*y + 2*y*y
        if dim == 3:
            z = variables[2]
            u += 3*z*z + sp.Rational(2, 5)*x*z - sp.Rational(1, 5)*y*z
    else:
        u = sp.sin(3*x)*sp.cosh(y) + x*y*y
        if dim == 3:
            z = variables[2]
            u = sp.sin(3*x)*sp.cosh(y)*sp.exp(z) + x*y*y + y*z*z
    value = sp.lambdify(variables, u, 'numpy')
    grads = [sp.lambdify(variables, sp.diff(u, v), 'numpy') for v in variables]
    force = sp.lambdify(variables, -sum(sp.diff(u, v, 2) for v in variables), 'numpy')
    exponents = [e for degree in (2, 3) for e in product(range(degree+1), repeat=dim)
                 if sum(e) == degree]
    derivatives = [sp.lambdify(variables, sp.diff(u, *[(v,a) for v,a in zip(variables,e)]) /
                              np.prod([factorial(a) for a in e]), 'numpy') for e in exponents]
    def grad(points):
        return np.column_stack([np.broadcast_to(g(*points.T), len(points)) for g in grads])
    return value, grad, force, exponents, derivatives


def monomials(points, exponents):
    values = np.column_stack([np.prod(points**e, axis=1) for e in exponents])
    gradients = np.zeros((len(points), len(exponents), points.shape[1]))
    for a, e in enumerate(exponents):
        for d in range(points.shape[1]):
            if e[d]:
                power = list(e); power[d] -= 1
                gradients[:, a, d] = e[d]*np.prod(points**power, axis=1)
    return values, gradients


def geometry(ref, coords, order):
    q, w = ref.quadrature(order) if hasattr(ref, 'quadrature') else quadrature(coords.shape[1], order)
    N, dN = ref.evaluate(q)
    J = np.einsum('qad,ae->qed', dN, coords)
    det = np.linalg.det(J)
    if det.min() <= 0:
        raise ValueError('Nonpositive Jacobian')
    gradients = np.einsum('qad,qde->qae', dN, np.linalg.inv(J))
    return N, gradients, N @ coords, w*det, det


def local_errors(ref, coords, uh, field, order=7):
    value, grad, _, exponents, derivatives = field
    N, B, xq, weights, det = geometry(ref, coords, order)
    center = ref.evaluate(np.zeros((1, coords.shape[1])))[0][0] @ coords
    nodal = np.asarray(value(*coords.T)) + np.zeros(len(coords))
    exact = grad(xq)
    ri = exact - np.einsum('qad,a->qd', B, nodal)
    rh = exact - np.einsum('qad,a->qd', B, uh)
    _, dm = monomials(xq-center, exponents)
    mn, _ = monomials(coords-center, exponents)
    R = dm - np.einsum('qad,ak->qkd', B, mn)
    G = np.einsum('q,qid,qjd->ij', weights, R, R)
    c = np.array([float(f(*center)) for f in derivatives])
    c2 = c.copy(); c2[[sum(e) == 3 for e in exponents]] = 0
    integrate = lambda r: float(np.einsum('q,qd,qd->', weights, r, r))
    return dict(interpolation2=integrate(ri), fem2=integrate(rh),
                eta2=float(c@G@c), eta_quadratic2=float(c2@G@c2),
                eta_diagonal2=float(np.sum(c*c*np.diag(G))),
                det_min=float(det.min()), gram_min=float(np.linalg.eigvalsh(G).min()))


def solve_poisson(mesh, order=7, quadratic=False):
    """Solve -Delta u=f with nodal exact Dirichlet data, then integrate errors."""
    field = manufactured(mesh.dim, quadratic)
    value, _, force, _, _ = field
    rows, cols, data = [], [], []
    rhs = np.zeros(len(mesh.points))
    for name, conn in mesh.elements:
        N, B, xq, w, _ = geometry(reference(name), mesh.points[conn], order)
        Ke = np.einsum('q,qid,qjd->ij', w, B, B)
        fe = N.T @ (w*(force(*xq.T)+np.zeros(len(w))))
        rows.extend(np.repeat(conn, len(conn))); cols.extend(np.tile(conn, len(conn)))
        data.extend(Ke.ravel()); np.add.at(rhs, conn, fe)
    A = coo_matrix((data, (rows, cols)), shape=(len(rhs), len(rhs))).tocsr()
    uh = value(*mesh.points.T) + np.zeros(len(mesh.points))
    free = np.flatnonzero(~mesh.boundary)
    boundary = np.flatnonzero(mesh.boundary)
    uh[free] = spsolve(A[free][:, free], rhs[free] - A[free][:, boundary] @ uh[boundary])
    local = [local_errors(reference(name), mesh.points[conn], uh[conn], field, order)
             for name, conn in mesh.elements]
    errors = {k: float(np.sqrt(sum(r[k] for r in local)))
              for k in ('interpolation2', 'fem2', 'eta2', 'eta_quadratic2', 'eta_diagonal2')}
    ei, eh, est = errors['interpolation2'], errors['fem2'], errors['eta2']
    a = np.sqrt([r['eta2'] for r in local]); b = np.sqrt([r['interpolation2'] for r in local])
    varying = np.ptp(a) > 1e-13 and np.ptp(b) > 1e-13
    summary = dict(dim=mesh.dim, space=mesh.kind, n=mesh.n, amplitude=mesh.amplitude,
                   elements=len(local), dofs=len(uh), E_I=ei, E_h=eh, eta=est,
                   eta2=errors['eta_quadratic2'], eta_diag=errors['eta_diagonal2'],
                   I_I=est/ei if ei > 1e-13 else None, I_h=est/eh if eh > 1e-13 else None,
                   pearson=float(pearsonr(a,b).statistic) if varying else None,
                   spearman=float(spearmanr(a,b).statistic) if varying else None,
                   det_min=min(r['det_min'] for r in local), geometry_bound=mesh.geometry_bound,
                   gram_min=min(r['gram_min'] for r in local),
                   algebraic_residual=float(np.linalg.norm((A@uh-rhs)[free])))
    return summary, local, uh
