"""Element spaces and their nodal sets, in reference coordinates."""
import sympy as sp

xi, eta = sp.symbols('xi eta')

CORNERS = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
MIDSIDES = [(0, -1), (1, 0), (0, 1), (-1, 0)]
CENTER = [(0, 0)]


def _L(s, k):
    """Quadratic Lagrange polynomial on the nodes -1, 0, 1."""
    if k == -1:
        return sp.Rational(1, 2) * s * (s - 1)
    if k == 0:
        return 1 - s ** 2
    return sp.Rational(1, 2) * s * (s + 1)


class ElementSpace:
    """A trial space on the reference square.

    `basis` spans the space.  `nodes` is the nodal set when the space admits a
    nodal interpolant, and None otherwise (spaces carrying internal modes).
    """

    def __init__(self, name, basis, nodes=None):
        self.name = name
        self.basis = list(basis)
        self.nodes = list(nodes) if nodes is not None else None

    @property
    def has_nodal_interpolant(self):
        return self.nodes is not None and len(self.nodes) == len(self.basis)

    def __repr__(self):
        return f"ElementSpace({self.name}, dim={len(self.basis)})"


Q4 = ElementSpace('Q4', [1, xi, eta, xi * eta], CORNERS)

S8 = ElementSpace('S8',
                  [1, xi, eta, xi * eta, xi**2, eta**2, xi**2 * eta, xi * eta**2],
                  CORNERS + MIDSIDES)

Q9 = ElementSpace('Q9',
                  [1, xi, eta, xi * eta, xi**2, eta**2, xi**2 * eta,
                   xi * eta**2, xi**2 * eta**2],
                  CORNERS + MIDSIDES + CENTER)

# bilinear space enriched with the Wilson internal modes; no nodal interpolant
Q4B = ElementSpace('Q4B', [1, xi, eta, xi * eta, 1 - xi**2, 1 - eta**2], None)

SPACES = {s.name: s for s in (Q4, S8, Q9, Q4B)}


# ---------------------------------------------------------------- transition
# Elements carrying midside nodes on some edges only, used to connect meshes of
# different refinement.  Their spans are what matters here, so the corner
# corrections of the usual nodal construction are irrelevant: adding the edge
# bubble of an edge to the bilinear span gives the same space.

_EDGE_BUBBLE = {
    'S': sp.Rational(1, 2) * (1 - xi ** 2) * (1 - eta),   # bottom, eta = -1
    'N': sp.Rational(1, 2) * (1 - xi ** 2) * (1 + eta),   # top,    eta = +1
    'E': sp.Rational(1, 2) * (1 - eta ** 2) * (1 + xi),   # right,  xi  = +1
    'W': sp.Rational(1, 2) * (1 - eta ** 2) * (1 - xi),   # left,   xi  = -1
}

_EDGE_NODE = {'S': (0, -1), 'N': (0, 1), 'E': (1, 0), 'W': (-1, 0)}


def transition(edges):
    """Bilinear space with midside nodes on the named edges ('S','N','E','W')."""
    edges = list(edges)
    name = 'T' + str(4 + len(edges)) + '_' + ''.join(edges)
    basis = [1, xi, eta, xi * eta] + [_EDGE_BUBBLE[e] for e in edges]
    nodes = CORNERS + [_EDGE_NODE[e] for e in edges]
    return ElementSpace(name, basis, nodes)


T5_S = transition(['S'])                 # one midside node
T6_SN = transition(['S', 'N'])           # two opposite
T6_SE = transition(['S', 'E'])           # two adjacent
T7_SNE = transition(['S', 'N', 'E'])     # three

TRANSITIONS = {s.name: s for s in (T5_S, T6_SN, T6_SE, T7_SNE)}
SPACES.update(TRANSITIONS)
