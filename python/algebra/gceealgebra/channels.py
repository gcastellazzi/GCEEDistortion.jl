"""Monomial residuals and the local Gram operator.

Two projections are supported.  `nodal` is the interpolation operator of the
original construction and requires a nodal set; `h1` is the H1-orthogonal
projection, which is defined for any trial space and therefore also for spaces
carrying internal modes.
"""
import sympy as sp

from .elements import xi, eta
from .maps import h

x, y = sp.symbols('x y')
_t = sp.Symbol('_t')

#: physical monomials, by name
MONOMIALS = {
    'x2':  lambda a, b: a**2,
    'xy':  lambda a, b: a * b,
    'y2':  lambda a, b: b**2,
    'x3':  lambda a, b: a**3,
    'x2y': lambda a, b: a**2 * b,
    'xy2': lambda a, b: a * b**2,
    'y3':  lambda a, b: b**3,
}

QUADRATIC = ['x2', 'xy', 'y2']
CUBIC = ['x3', 'x2y', 'xy2', 'y3']


def jacobian(fam):
    J = sp.Matrix([[sp.diff(fam.fx, xi), sp.diff(fam.fx, eta)],
                   [sp.diff(fam.fy, xi), sp.diff(fam.fy, eta)]])
    return J, sp.expand(J.det()), sp.Matrix([[J[1, 1], -J[0, 1]],
                                             [-J[1, 0], J[0, 0]]])


def nodal_interpolant(f, space):
    if not space.has_nodal_interpolant:
        raise ValueError(f"{space.name} has no nodal interpolant; use projection='h1'")
    c = sp.symbols(f'k0:{len(space.basis)}')
    trial = sum(ci * bi for ci, bi in zip(c, space.basis))
    eqs = [sp.Eq(trial.subs({xi: a, eta: b}), sp.expand(f).subs({xi: a, eta: b}))
           for (a, b) in space.nodes]
    sol = sp.solve(eqs, c, dict=True)[0]
    return sp.expand(sum(sol[ci] * bi for ci, bi in zip(c, space.basis)))


def h1_projection(f, space, fam):
    """H1-orthogonal projection of f onto the space, in the physical metric."""
    _, detJ, adj = jacobian(fam)
    c = sp.symbols(f'k0:{len(space.basis)}')
    gf = sp.Matrix([sp.diff(f, xi), sp.diff(f, eta)])
    gb = [sp.Matrix([sp.diff(b, xi), sp.diff(b, eta)]) for b in space.basis]

    def ip(u, v):
        return sp.integrate(sp.integrate(
            sp.expand((u.T * adj * adj.T * v)[0, 0]) / detJ,
            (xi, -1, 1)), (eta, -1, 1))

    n = len(space.basis)
    A = sp.zeros(n, n)
    rhs = sp.zeros(n, 1)
    for i in range(n):
        rhs[i] = ip(gb[i], gf)
        for j in range(i, n):
            A[i, j] = A[j, i] = ip(gb[i], gb[j])
    sol = sp.linsolve((A, rhs), c)
    coeffs = list(sol)[0]
    coeffs = [0 if cc.free_symbols & set(c) else cc for cc in coeffs]
    return sp.expand(sum(cc * bi for cc, bi in zip(coeffs, space.basis)))


def residual(name, space, fam, projection='nodal'):
    f = sp.expand(MONOMIALS[name](fam.fx, fam.fy))
    if projection == 'nodal':
        return sp.expand(f - nodal_interpolant(f, space))
    if projection == 'h1':
        return sp.expand(f - h1_projection(f, space, fam))
    raise ValueError("projection must be 'nodal' or 'h1'")


def gram_entry(mi, mj, space, fam, projection='nodal', order=None):
    """(G_K)_ij in the H1 seminorm.

    `order` truncates the result at that total degree in the distortion
    parameters; None returns the exact value.
    """
    _, detJ, adj = jacobian(fam)
    ri = residual(mi, space, fam, projection)
    rj = residual(mj, space, fam, projection)
    gi = sp.Matrix([sp.diff(ri, xi), sp.diff(ri, eta)])
    gj = sp.Matrix([sp.diff(rj, xi), sp.diff(rj, eta)])
    integrand = sp.expand((gi.T * adj * adj.T * gj)[0, 0]) / detJ
    if order is not None:
        sub = {p: _t * p for p in fam.params}
        integrand = sp.expand(
            sp.series(integrand.subs(sub), _t, 0, order + 1).removeO()).subs(_t, 1)
    return sp.simplify(sp.integrate(sp.integrate(integrand, (xi, -1, 1)),
                                    (eta, -1, 1)))


def gram_matrix(names, space, fam, projection='nodal', order=None):
    n = len(names)
    G = sp.zeros(n, n)
    for i in range(n):
        for j in range(i, n):
            G[i, j] = G[j, i] = gram_entry(names[i], names[j], space, fam,
                                           projection, order)
    return G
