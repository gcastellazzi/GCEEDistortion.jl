"""Element design: turn the obstruction analysis around.

The obstruction of a channel is the set of reference modes the trial space
cannot absorb.  Reading that backwards gives a design criterion: an enrichment
removes the channel at leading order exactly when it spans the obstruction.
"""
import sympy as sp

from .elements import ElementSpace, xi, eta
from .obstruction import (leading_obstruction, unabsorbed_modes,
                          first_obstruction, obstruction_hierarchy, quotient_obstruction)


def in_span(expr, basis):
    basis = [sp.expand(sp.sympify(b)) for b in basis]
    expr = sp.expand(sp.sympify(expr))
    mons = sorted({m for e in basis + [expr]
                   for m in sp.Poly(e, xi, eta).monoms()})

    def vec(e):
        p = sp.Poly(e, xi, eta)
        return sp.Matrix([p.coeff_monomial(m) for m in mons])

    A = sp.Matrix.hstack(*[vec(b) for b in basis])
    return sp.linsolve((A, vec(expr))) != sp.EmptySet


def enrich(space, extra, name=None):
    """A new space obtained by adding modes to an existing one."""
    return ElementSpace(name or f"{space.name}+{len(extra)}",
                        list(space.basis) + list(extra), None)


def is_reachable(channel, space, fam, enrichment, order=None, max_order=4):
    """Does the enrichment span the first obstruction of the channel?

    With `order=None` the *first* obstruction is used, scanning from the
    undistorted baseline upwards; this is the one that matters, because a
    channel is removed only if its lowest-order obstruction is absorbed.

    Returns (reachable, order, obstruction_modes, modes_still_missing).
    """
    if order is None:
        fo = first_obstruction(channel, space, fam, max_order)
        if fo is None:
            return (True, None, [], [])
        order, obs = fo
    else:
        obs = leading_obstruction(channel, space, fam, order=order)
    modes = list(obs.keys())
    combined = list(space.basis) + list(enrichment)
    # Preserve parameter-dependent combinations: an enrichment can absorb a
    # coupled mode without containing its separate monomials.
    remainder = quotient_obstruction(sum(m*c for m, c in obs.items()), combined)
    missing = list(remainder)
    return (len(missing) == 0, order, modes, missing)


def required_enrichment(channel, space, fam, order=1):
    """The modes an enrichment must supply to remove the channel."""
    return list(leading_obstruction(channel, space, fam, order=order).keys())


def channel_report(channels, space, fam, order=1):
    """Which channels a space obstructs, and what it would take to fix them."""
    rows = []
    for c in channels:
        obs = leading_obstruction(c, space, fam, order=order)
        rows.append((c, list(obs.keys()), list(obs.values())))
    return rows
