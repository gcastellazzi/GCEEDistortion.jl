"""The equivariance selection rules must predict the sparsity of the Gram
matrix exactly: which off-diagonal entries vanish identically, and which do not.
"""
import sympy as sp
from gceealgebra import Q4, S8, Q9, QUADRATIC, FAMILIES, gram_entry
from gceealgebra.covariance import predicted_leading_degree

SIX = ['xy', 'y2', 'x3', 'x2y', 'xy2', 'y3']


def _sparsity(names, space, famname, order=2):
    fam = FAMILIES[famname]
    pred, act = set(), set()
    for a in range(len(names)):
        for b in range(a, len(names)):
            d, rules, _ = predicted_leading_degree(names[a], names[b], names, fam)
            if d is None:
                # In these families an identity parameter action with odd
                # character proves exact zero, beyond a finite degree search.
                assert any(sign == -1 and all(sub.get(p, p) == p for p in fam.params)
                           for _, sub, sign in rules)
                pred.add((a, b))
            if sp.expand(gram_entry(names[a], names[b], space, fam,
                                    order=order)) == 0:
                act.add((a, b))
    return pred, act


def test_curved_6x6_sparsity_is_predicted():
    for space, famname in [(S8, 'curved_S8'), (Q9, 'curved_Q9')]:
        pred, act = _sparsity(SIX, space, famname)
        assert pred <= act, (f"{famname}: entrate predette nulle ma non nulle: "
                             f"{sorted(pred - act)}")
        # the paper reports 12 nonvanishing entries in the upper triangle
        assert 21 - len(act) == 12, f"{famname}: {21 - len(act)} non nulle, attese 12"


def test_hourglass_offdiagonal_degrees():
    fam = FAMILIES['hourglass']
    for i, j, want in [('x2', 'xy', 2), ('xy', 'y2', 2), ('x2', 'y2', 0)]:
        d, _, _ = predicted_leading_degree(i, j, QUADRATIC, fam)
        G = sp.expand(gram_entry(i, j, Q4, fam, order=2))
        got = min(sum(m) for m in sp.Poly(G, *fam.params).monoms())
        assert d == want and got == 2, f"G[{i},{j}]: permesso {d}, trovato {got}"


def test_equivariance_is_powerless_on_the_diagonal():
    """eps_i^2 = 1, so the rule allows every degree; this is why the diagonal
    needs the obstruction argument instead."""
    fam = FAMILIES['curved_S8']
    for c in ['xy', 'y2']:
        d, _, _ = predicted_leading_degree(c, c, SIX, fam)
        assert d == 0, f"atteso nessun vincolo utile sulla diagonale, trovato {d}"


if __name__ == '__main__':
    ok = fail = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); ok += 1; print(f"  PASS  {name}")
            except Exception as e:
                fail += 1; print(f"  FAIL  {name}\n        {e}")
    print(f"\n{ok} passed, {fail} failed")
