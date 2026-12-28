"""Selection rules for the off-diagonal entries.

Equivariance is powerless on the diagonal: taking i = j in
G(gamma(p)) = M G(p) M^T gives a factor eps_i^2 = 1, so the entry is merely
invariant and any invariant is allowed.  Off the diagonal the same identity
carries eps_i eps_j, which can be -1, and then the entry is *anti*-invariant.
This constrains admissible terms, but does not force their coefficients
to be nonzero.
"""
import sympy as sp

from .symmetry import GENERATORS, param_substitution


def parity_signature(i, j, names, sym):
    """eps_i * eps_j for a symmetry acting diagonally on the monomials."""
    M = sym.monomial_matrix(names)
    a, b = names.index(i), names.index(j)
    # the reflections act on these monomial sets by a signed diagonal
    if any(M[a, k] != 0 for k in range(len(names)) if k != a):
        return None
    if any(M[b, k] != 0 for k in range(len(names)) if k != b):
        return None
    return sp.simplify(M[a, a] * M[b, b])


def selection_rules(i, j, names, fam):
    """Constraints on G_ij from equivariance, one per compatible symmetry.

    Returns a list of (symmetry name, parameter substitution, sign).  A sign of
    -1 means G_ij is odd under that substitution and must vanish on its fixed
    locus.
    """
    out = []
    for sym in GENERATORS:
        sub = param_substitution(fam, sym)
        if sub is None:
            continue
        eps = parity_signature(i, j, names, sym)
        if eps is None:
            continue
        out.append((sym.name, sub, eps))
    return out


def _degree_basis(params, d):
    from itertools import product
    return [sp.prod([p ** e for p, e in zip(params, exps)])
            for exps in product(range(d + 1), repeat=len(params))
            if sum(exps) == d]


def admissible_space(rules, params, d):
    """Degree-d forms compatible with every selection rule.

    The constraint is on the polynomial, not on its individual monomials: the
    admissible set is the simultaneous eigenspace of the substitutions with the
    prescribed signs, and it is typically spanned by combinations such as
    c_b^2 - c_t^2 rather than by single monomials.
    """
    basis = _degree_basis(params, d)
    if not basis:
        return []
    idx = {sp.expand(b): k for k, b in enumerate(basis)}

    def mat(sub):
        A = sp.zeros(len(basis), len(basis))
        for k, b in enumerate(basis):
            img = sp.expand(b.subs(sub, simultaneous=True))
            P = sp.Poly(img, *params)
            for mono, coeff in zip(P.monoms(), P.coeffs()):
                m = sp.expand(sp.prod([p ** e for p, e in zip(params, mono)]))
                A[idx[m], k] = coeff
        return A

    # intersect the eigenspaces of each rule
    space = sp.eye(len(basis))
    cur = [sp.Matrix([1 if k == i else 0 for k in range(len(basis))])
           for i in range(len(basis))]
    for _, sub, eps in rules:
        A = mat(sub)
        K = (A - eps * sp.eye(len(basis))).nullspace()
        if not K:
            return []
        Kmat = sp.Matrix.hstack(*K)
        Cmat = sp.Matrix.hstack(*cur)
        # intersection of column spaces
        M = sp.Matrix.hstack(Kmat, -Cmat)
        ns = M.nullspace()
        if not ns:
            return []
        cur = [Kmat * v[:Kmat.cols, 0] for v in ns]
        cur = [c for c in cur if any(x != 0 for x in c)]
        if not cur:
            return []
    return [sp.expand(sum(c[k] * basis[k] for k in range(len(basis))))
            for c in cur]


def predicted_leading_degree(i, j, names, fam, max_degree=4, min_degree=0):
    """Lowest total degree that the selection rules permit for G_ij."""
    rules = selection_rules(i, j, names, fam)
    for d in range(min_degree, max_degree + 1):
        forms = admissible_space(rules, fam.params, d)
        if forms:
            return d, rules, forms
    return None, rules, []
