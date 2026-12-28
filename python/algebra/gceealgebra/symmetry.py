"""Symmetry of the reference square, and equivariance of the Gram operator.

A symmetry is a pair (g, Q): g acts on the reference coordinates and Q is the
orthogonal map it induces on the physical frame.  A map family is *compatible*
with the symmetry when Q . F . g^{-1} belongs to the same family, with
parameters obtained from the original ones by a substitution gamma.

The substitutions below are declared explicitly and then *verified*
symbolically by `check_family_action`, so that nothing rests on a hand
derivation.
"""
import sympy as sp

from .elements import xi, eta
from .channels import MONOMIALS, jacobian

x, y = sp.symbols('x y')


class Symmetry:
    """`ref` substitutes the reference coordinates; `Q` acts on (x, y)."""

    def __init__(self, name, ref, Q):
        self.name = name
        self.ref = ref
        self.Q = sp.Matrix(Q)

    def monomial_matrix(self, names):
        """Matrix M with  m_i(Q x) = sum_j M_ij m_j(x)."""
        xs = self.Q * sp.Matrix([x, y])
        M = sp.zeros(len(names), len(names))
        for i, ni in enumerate(names):
            img = sp.expand(MONOMIALS[ni](xs[0], xs[1]))
            poly = sp.Poly(img, x, y)
            for j, nj in enumerate(names):
                base = sp.Poly(MONOMIALS[nj](x, y), x, y)
                mono = base.monoms()[0]
                M[i, j] = poly.coeff_monomial(mono)
        return M


REFLECT_ETA = Symmetry('reflect_eta', {eta: -eta}, [[1, 0], [0, -1]])
REFLECT_XI = Symmetry('reflect_xi', {xi: -xi}, [[-1, 0], [0, 1]])
SWAP_DIAG = Symmetry('swap_diag', {xi: eta, eta: xi}, [[0, 1], [1, 0]])

GENERATORS = [REFLECT_ETA, REFLECT_XI, SWAP_DIAG]

#: declared action on the distortion parameters, verified below
PARAM_ACTION = {
    ('hourglass', 'reflect_eta'): lambda dx, dy: (-dx, dy),
    ('hourglass', 'reflect_xi'): lambda dx, dy: (dx, -dy),
    ('hourglass', 'swap_diag'): lambda dx, dy: (dy, dx),
    ('curved_S8', 'reflect_eta'): lambda cb, ct: (-ct, -cb),
    ('curved_S8', 'reflect_xi'): lambda cb, ct: (cb, ct),
    ('curved_Q9', 'reflect_eta'): lambda cb, ct: (-ct, -cb),
    ('curved_Q9', 'reflect_xi'): lambda cb, ct: (cb, ct),
    ('tangential', 'reflect_eta'): lambda tb, tt: (tt, tb),
    ('tangential', 'reflect_xi'): lambda tb, tt: (-tb, -tt),
}


def param_substitution(fam, sym):
    key = (fam.name, sym.name)
    if key not in PARAM_ACTION:
        return None
    new = PARAM_ACTION[key](*fam.params)
    return {p: q for p, q in zip(fam.params, new)}


def check_family_action(fam, sym):
    """Verify that Q . F . g^{-1} is the family with substituted parameters."""
    sub = param_substitution(fam, sym)
    if sub is None:
        return None
    F = sp.Matrix([fam.fx, fam.fy]).subs(sym.ref, simultaneous=True)
    F = sym.Q * F
    target = sp.Matrix([fam.fx, fam.fy]).subs(sub, simultaneous=True)
    return sp.simplify(sp.expand(F - target)) == sp.zeros(2, 1)


def space_is_invariant(space, sym):
    """Is the trial space mapped onto itself by the reference substitution?"""
    basis = [sp.sympify(b) for b in space.basis]
    imgs = [sp.expand(b.subs(sym.ref, simultaneous=True)) for b in basis]
    basis = [sp.expand(b) for b in basis]
    mons = sorted({m for b in basis + imgs
                   for m in sp.Poly(b, xi, eta).monoms()})

    def vec(e):
        p = sp.Poly(e, xi, eta)
        return [p.coeff_monomial(m) for m in mons]

    A = sp.Matrix([vec(b) for b in basis]).T
    for im in imgs:
        if sp.linsolve((A, sp.Matrix(vec(im)))) == sp.EmptySet:
            return False
    return True


def check_gram_equivariance(names, space, fam, sym, order=None, projection='nodal'):
    """Test  G(gamma(p)) == M G(p) M^T  for the given symmetry.

    Returns (ok, G, transformed, predicted) so that a failure can be inspected.
    """
    from .channels import gram_matrix
    sub = param_substitution(fam, sym)
    if sub is None:
        return None
    G = gram_matrix(names, space, fam, projection=projection, order=order)
    M = sym.monomial_matrix(names)
    lhs = sp.expand(G.subs(sub, simultaneous=True))
    rhs = sp.expand(M * G * M.T)
    ok = sp.simplify(lhs - rhs) == sp.zeros(len(names), len(names))
    return ok, G, lhs, rhs


def invariant_ring_2(p, q, sym_name):
    """Generators of the invariants of the declared action on a parameter pair.

    Returned as symbolic expressions; a channel that is invariant under the
    action must be a polynomial in these.
    """
    if sym_name == 'swap':
        return [p + q, p * q]
    if sym_name == 'antiswap':          # (p,q) -> (-q,-p)
        return [p - q, p * q]
    if sym_name == 'negate':            # (p,q) -> (-p,-q)
        return [p**2, p * q, q**2]
    raise ValueError(sym_name)
