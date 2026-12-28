"""The leading obstruction must predict the cancellation locus of a channel.

For the activated two-parameter cases tested here, rank one gives a square
with a cancellation line and rank two a positive form vanishing at the origin.
These are tests of the leading Taylor term, not of exact finite-distortion
cancellation. Higher-dimensional parameter sets require rank--nullity.
"""
import sympy as sp
from gceealgebra import S8, Q9, Q4, FAMILIES, gram_entry, cb, ct, tb, tt, dx, dy
from gceealgebra.obstruction import leading_obstruction


def independent_forms(obs):
    """Distinct linear forms, up to a scalar factor, among the coefficients."""
    forms = []
    for c in obs.values():
        c = sp.simplify(c)
        if c == 0:
            continue
        pars = c.free_symbols - {sp.Symbol('h', positive=True)}
        if not any(not (sp.simplify(sp.cancel(c / f)).free_symbols & pars)
                   for f in forms):
            forms.append(c)
    return forms


def _locus_of(mono, space, famname):
    fam = FAMILIES[famname]
    obs = leading_obstruction(mono, space, fam, order=1)
    return independent_forms(obs), gram_entry(mono, mono, space, fam, order=2)


def test_single_obstruction_gives_perfect_square():
    for mono, space, famname, root in [
            ('y2', S8, 'curved_S8', cb - ct),
            ('y2', Q9, 'curved_Q9', cb + ct),
            ('xy', S8, 'tangential', tb - tt)]:
        forms, G = _locus_of(mono, space, famname)
        assert len(forms) == 1, f"{mono}/{famname}: attese 1 forma, trovate {len(forms)}"
        # the channel must vanish identically on the predicted locus
        sol = sp.solve(root, list(root.free_symbols)[0], dict=True)[0]
        assert sp.simplify(G.subs(sol)) == 0, f"{mono}/{famname}: il canale non si annulla"


def test_two_obstructions_give_no_locus():
    for mono, space, famname in [
            ('xy', S8, 'curved_S8'),
            ('x2', S8, 'tangential'),
            ('xy', Q4, 'hourglass')]:
        forms, G = _locus_of(mono, space, famname)
        assert len(forms) == 2, f"{mono}/{famname}: attese 2 forme, trovate {len(forms)}"
        # a positive combination of two independent squares has only the
        # trivial real zero
        params = sorted(G.free_symbols - {sp.Symbol('h', positive=True)},
                        key=str)
        quad = sp.Poly(sp.expand(G), *params)
        M = sp.Matrix(len(params), len(params), lambda i, j: sp.Rational(1, 2) *
                      sp.diff(sp.expand(G), params[i], params[j]))
        assert all(e > 0 for e in M.eigenvals()), f"{mono}/{famname}: forma non definita positiva"


def test_q4_x2_sees_only_delta_x():
    """Explains why the aligned quadratic channel carries no transverse term."""
    obs = leading_obstruction('x2', Q4, FAMILIES['hourglass'], order=1)
    forms = independent_forms(obs)
    assert len(forms) == 1
    ratio = sp.simplify(forms[0] / dx)
    assert not (ratio.free_symbols & {dx, dy}), \
        f"atteso proporzionale a delta_x, trovato {forms[0]}"
    G = gram_entry('x2', 'x2', Q4, FAMILIES['hourglass'], order=2)
    assert dy not in G.free_symbols


if __name__ == '__main__':
    import traceback
    ok = fail = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); ok += 1; print(f"  PASS  {name}")
            except Exception as e:
                fail += 1; print(f"  FAIL  {name}\n        {e}")
    print(f"\n{ok} passed, {fail} failed")
