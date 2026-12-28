"""The leading obstruction of a channel.

Equivariance constrains a channel to the invariant ring of the parameter
action, but it does not say *which* invariant appears.  The selector is
elsewhere: expand the pullback of a monomial to first order in the distortion,
and ask which reference monomials the perturbation generates that the element
space does not contain.  The quotient class of the perturbation determines the leading residual.
Its coefficient map determines the leading cancellation locus.
"""
import sympy as sp

from .elements import xi, eta
from .channels import MONOMIALS

_t = sp.Symbol('_t')


def _monomial_basis(exprs):
    mons = set()
    for e in exprs:
        mons |= set(sp.Poly(sp.expand(e), xi, eta).monoms())
    return sorted(mons)


def unabsorbed_modes(space, extra_exprs):
    """Reference monomials appearing in `extra_exprs` but outside the space."""
    basis = [sp.expand(sp.sympify(b)) for b in space.basis]
    mons = _monomial_basis(basis + list(extra_exprs))

    def vec(e):
        p = sp.Poly(sp.expand(e), xi, eta)
        return sp.Matrix([p.coeff_monomial(m) for m in mons])

    A = sp.Matrix.hstack(*[vec(b) for b in basis])
    out = []
    for m in mons:
        em = xi**m[0] * eta**m[1]
        if sp.linsolve((A, vec(em))) == sp.EmptySet:
            out.append(em)
    return out


def quotient_obstruction(expr, basis, variables=(xi, eta)):
    """Canonical coordinates of [expr] modulo span(basis).

    Row reduction eliminates the *whole span*, including coupled edge bubbles.
    Testing individual monomials incorrectly flags a bubble already in the
    trial space. Keys are representatives of a basis of the quotient.
    """
    expr = sp.expand(expr)
    polys = [sp.Poly(sp.expand(sp.sympify(b)), *variables) for b in basis]
    poly = sp.Poly(expr, *variables)
    mons = sorted({m for p in polys + [poly] for m in p.monoms()})
    rows = sp.Matrix([[p.coeff_monomial(m) for m in mons] for p in polys])
    reduced, pivots = rows.rref()
    remainder = sp.Matrix([[poly.coeff_monomial(m) for m in mons]])
    for i, pivot in enumerate(pivots):
        remainder -= remainder[pivot] * reduced[i, :]
    return {sp.prod(v**a for v, a in zip(variables, m)): sp.factor(c)
            for m, c in zip(mons, remainder) if sp.simplify(c) != 0}


def quotient_matrix(expressions, basis, variables=(xi, eta)):
    """Joint coordinates of polynomial classes in one quotient basis.

    Columns correspond to expressions, rows to returned representatives. For
    any reproducing projection and positive energy metric, the full Gram
    matrix factors as C.T * H * C, with H positive definite on these classes.
    Thus ker(C) identifies *field combinations*, not distortion directions.
    Passing homogeneous pullback terms gives the analogous leading block.
    """
    classes = [quotient_obstruction(e, basis, variables) for e in expressions]
    representatives = tuple(sorted(set().union(*(set(c) for c in classes)),
                                   key=sp.default_sort_key))
    C = sp.zeros(len(representatives), len(classes))
    for i, q in enumerate(representatives):
        for j, cls in enumerate(classes):
            C[i, j] = cls.get(q, 0)
    return representatives, C


def leading_obstruction(name, space, fam, order=1):
    """Quotient coordinates of the homogeneous order-`order` pullback.

    The common zero set describes cancellation at this order only. For an
    activated channel, all preceding orders must be absorbed by the space.
    """
    f = sp.expand(MONOMIALS[name](fam.fx, fam.fy))
    scaled = f.subs({p: _t * p for p in fam.params}, simultaneous=True)
    term = sp.expand(scaled).coeff(_t, order)
    return quotient_obstruction(term, space.basis)


def obstruction_hierarchy(name, space, fam, max_order=4):
    """Nonzero quotient classes, from the affine baseline through max_order."""
    out = []
    for k in range(max_order + 1):
        obs = leading_obstruction(name, space, fam, order=k)
        if obs:
            out.append((k, obs))
    return out


def first_obstruction(name, space, fam, max_order=4):
    """The lowest order carrying an obstruction, or None if none is found through max_order."""
    h = obstruction_hierarchy(name, space, fam, max_order)
    return h[0] if h else None
