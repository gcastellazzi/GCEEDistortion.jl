"""Closing the covariance gap: do the equivariance selection rules predict the
leading monomial of the off-diagonal entries?"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import Q4, S8, Q9, QUADRATIC, FAMILIES, gram_entry, h
from gceealgebra.covariance import predicted_leading_degree

CASES = [('Q4', Q4, 'hourglass', 2), ('S8', S8, 'curved_S8', 2),
         ('Q9', Q9, 'curved_Q9', 2), ('S8', S8, 'tangential', 2)]

print("=" * 92)
print("entrate fuori diagonale: grado minimo permesso dalle regole di selezione,")
print("contro il termine principale effettivamente calcolato")
print("=" * 92)
agree = total = 0
for nm, space, famname, order in CASES:
    fam = FAMILIES[famname]
    print(f"\n--- {nm}, mappa {famname} ---")
    for a in range(len(QUADRATIC)):
        for b in range(a + 1, len(QUADRATIC)):
            i, j = QUADRATIC[a], QUADRATIC[b]
            d, rules, mons = predicted_leading_degree(i, j, QUADRATIC, fam)
            G = sp.expand(gram_entry(i, j, space, fam, order=order))
            if G == 0:
                actual = None
            else:
                P = sp.Poly(G, *fam.params)
                actual = min(sum(m) for m in P.monoms())
            signs = ",".join(f"{n}:{'+' if e == 1 else '-'}" for n, _, e in rules)
            total += 1
            if actual is not None and d is not None and actual == d:
                agree += 1
                verdict = "OK"
            elif actual is None:
                verdict = "entrata nulla"
            else:
                verdict = f"predetto {d}, trovato {actual}"
            print(f"  G[{i:3s},{j:3s}]  parita' {signs:28s} "
                  f"grado permesso {str(d):4s} effettivo {str(actual):4s}  {verdict}")
            if G != 0:
                print(f"              = {sp.factor(G)}")
print()
print(f"la regola di selezione individua il grado principale in {agree}/{total} entrate non nulle")
