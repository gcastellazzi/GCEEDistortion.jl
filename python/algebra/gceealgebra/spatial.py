"""Three dimensions: hexahedral spaces and the obstruction test.

The trilinear hexahedron carries twelve non-affine parameters. Its six
quadratic channels give 21 independent Gram entries (136 if ten cubic
channels are included).  It costs a first-order expansion
and a rank computation.
"""
import itertools
import sympy as sp

xi, eta, zeta = sp.symbols('xi eta zeta')
h = sp.Symbol('h', positive=True)
VARS = (xi, eta, zeta)


def _L(s, k):
    if k == -1:
        return sp.Rational(1, 2) * s * (s - 1)
    if k == 0:
        return 1 - s ** 2
    return sp.Rational(1, 2) * s * (s + 1)


def _tensor_space(degs):
    return [sp.expand(_L(xi, a) * _L(eta, b) * _L(zeta, c)) for a, b, c in degs]


#: trilinear hexahedron: the eight vertex modes
H8_BASIS = [sp.expand(x) for x in
            (1, xi, eta, zeta, xi*eta, eta*zeta, zeta*xi, xi*eta*zeta)]

#: full triquadratic space, 27 modes
H27_BASIS = [sp.expand(xi**i * eta**j * zeta**k)
             for i in range(3) for j in range(3) for k in range(3)]

#: serendipity H20: the triquadratic modes minus the six face modes and the
#: interior mode, i.e. those with at most one squared factor... precisely, drop
#: the monomials having two or three exponents equal to 2
H20_BASIS = [m for m in H27_BASIS
             if sum(1 for e in sp.Poly(m, *VARS).monoms()[0] if e == 2) <= 1]

MISSING_H20 = [m for m in H27_BASIS if m not in H20_BASIS]


class Space3D:
    def __init__(self, name, basis):
        self.name = name
        self.basis = [sp.expand(sp.sympify(b)) for b in basis]


H8 = Space3D('H8', H8_BASIS)
H20 = Space3D('H20', H20_BASIS)
H27 = Space3D('H27', H27_BASIS)


def hourglass3d(params):
    """Trilinear map with the four non-affine mode families switched on.

    `params` maps a mode name ('xieta','etazeta','zetaxi','xietazeta') to the
    triple of its component amplitudes.
    """
    modes = {'xieta': xi*eta, 'etazeta': eta*zeta,
             'zetaxi': zeta*xi, 'xietazeta': xi*eta*zeta}
    base = [xi, eta, zeta]
    out = []
    for comp in range(3):
        e = base[comp]
        for name, mode in modes.items():
            if name in params:
                e = e + params[name][comp] * mode
        out.append(h / 2 * e)
    return out


MONOMIALS3D = {
    'x2': lambda p: p[0]**2, 'y2': lambda p: p[1]**2, 'z2': lambda p: p[2]**2,
    'xy': lambda p: p[0]*p[1], 'yz': lambda p: p[1]*p[2], 'zx': lambda p: p[2]*p[0],
}


def in_span3d(expr, basis):
    basis = [sp.expand(b) for b in basis]
    expr = sp.expand(expr)
    mons = sorted({m for e in basis + [expr] for m in sp.Poly(e, *VARS).monoms()})

    def vec(e):
        p = sp.Poly(e, *VARS)
        return sp.Matrix([p.coeff_monomial(m) for m in mons])

    A = sp.Matrix.hstack(*[vec(b) for b in basis])
    return sp.linsolve((A, vec(expr))) != sp.EmptySet


def obstruction3d(name, space, fmap, params, order=1):
    """Modes of the order-`order` perturbation that the space cannot absorb."""
    t = sp.Symbol('_t')
    allp = set().union(*(sp.sympify(c).free_symbols
                        for tri in params.values() for c in tri))
    f = sp.expand(MONOMIALS3D[name](fmap))
    scaled = f.subs({p: t * p for p in allp}, simultaneous=True)
    ser = sp.expand(sp.series(scaled, t, 0, order + 1).removeO())
    term = sp.expand(ser.coeff(t, order)) if order else sp.expand(ser.subs(t, 0))
    if term == 0:
        return {}
    p = sp.Poly(term, *VARS)
    out = {}
    for mono in p.monoms():
        m = xi**mono[0] * eta**mono[1] * zeta**mono[2]
        if in_span3d(m, space.basis):
            continue
        c = sp.simplify(p.coeff_monomial(mono))
        if c != 0:
            out[m] = sp.factor(c)
    return out
