"""Parametrised families of isoparametric maps on the reference square.

Each family exposes the map components and the tuple of distortion parameters
it depends on, so that the symmetry machinery can act on the parameters
without knowing how the map was built.
"""
import sympy as sp

from .elements import xi, eta, _L

h = sp.Symbol('h', positive=True)
dx, dy = sp.symbols('delta_x delta_y', real=True)
cb, ct = sp.symbols('c_b c_t', real=True)
tb, tt = sp.symbols('tau_b tau_t', real=True)


class MapFamily:
    def __init__(self, name, fx, fy, params):
        self.name = name
        self.fx = fx
        self.fy = fy
        self.params = tuple(params)

    def __repr__(self):
        return f"MapFamily({self.name}, params={self.params})"


#: bilinear hourglass distortion of the vertices
HOURGLASS = MapFamily(
    'hourglass',
    h / 2 * (xi + dx * xi * eta),
    h / 2 * (eta + dy * xi * eta),
    (dx, dy))

#: normal offsets of the horizontal midside nodes, serendipity shape functions
CURVED_S8 = MapFamily(
    'curved_S8',
    h / 2 * xi,
    h / 2 * (eta + cb * sp.Rational(1, 2) * (1 - xi**2) * (1 - eta)
                 + ct * sp.Rational(1, 2) * (1 - xi**2) * (1 + eta)),
    (cb, ct))

#: the same offsets carried by the tensor-product Q9 shape functions
CURVED_Q9 = MapFamily(
    'curved_Q9',
    h / 2 * xi,
    h / 2 * (eta + cb * _L(xi, 0) * _L(eta, -1) + ct * _L(xi, 0) * _L(eta, 1)),
    (cb, ct))

#: tangential offsets of the horizontal midside nodes
TANGENTIAL = MapFamily(
    'tangential',
    h / 2 * (xi + tb * sp.Rational(1, 2) * (1 - xi**2) * (1 - eta)
                + tt * sp.Rational(1, 2) * (1 - xi**2) * (1 + eta)),
    h / 2 * eta,
    (tb, tt))

FAMILIES = {m.name: m for m in (HOURGLASS, CURVED_S8, CURVED_Q9, TANGENTIAL)}


_N5 = sp.Rational(1, 2) * (1 - xi ** 2) * (1 - eta)
_N7 = sp.Rational(1, 2) * (1 - xi ** 2) * (1 + eta)

#: all three mechanisms active at once, on the serendipity node set
COMBINED = MapFamily(
    'combined',
    h / 2 * (xi + dx * xi * eta + tb * _N5 + tt * _N7),
    h / 2 * (eta + dy * xi * eta + cb * _N5 + ct * _N7),
    (dx, dy, cb, ct, tb, tt))

FAMILIES['combined'] = COMBINED


#: transition element whose single midside node is moved off the midpoint,
#: along its own edge (a tangential offset with no counterpart on the
#: opposite edge), optionally combined with hourglass distortion
TRANSITION_OFFSET = MapFamily(
    'transition_offset',
    h / 2 * (xi + dx * xi * eta + tb * _N5),
    h / 2 * (eta + dy * xi * eta),
    (dx, dy, tb))

FAMILIES['transition_offset'] = TRANSITION_OFFSET
