"""Two remaining questions.

(a) Off-diagonal entries: is the covariance the product of the obstruction
    coefficients of the two channels?
(b) Are the cancellation loci ever nonlinear?
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import Q4, S8, Q9, QUADRATIC, FAMILIES, gram_entry, h, dx, dy, cb, ct
from gceealgebra.obstruction import first_obstruction

print("=" * 78)
print("(a) entrate fuori diagonale contro il prodotto dei coefficienti")
print("=" * 78)
FAM = FAMILIES['hourglass']
for i, j in [('x2', 'xy'), ('xy', 'y2'), ('x2', 'y2')]:
    G = sp.factor(sp.expand(gram_entry(i, j, Q4, FAM, order=2)))
    ci = first_obstruction(i, Q4, FAM); cj = first_obstruction(j, Q4, FAM)
    pi = list(ci[1].values()) if ci else []
    pj = list(cj[1].values()) if cj else []
    print(f"\n  G[{i},{j}] = {G}")
    print(f"     coefficienti di ostruzione:  {i}: {pi}   {j}: {pj}")
    prods = sorted({sp.factor(a * b) for a in pi for b in pj}, key=str)
    print(f"     prodotti possibili: {prods}")

print()
print("=" * 78)
print("(b) grado dei coefficienti di ostruzione, ordine per ordine")
print("    (il luogo di cancellazione e' l'annullarsi di questi coefficienti)")
print("=" * 78)
CASES = [('x2', 'Q4', Q4, 'hourglass'), ('x2', 'S8', S8, 'hourglass'),
         ('xy', 'S8', S8, 'hourglass'), ('y2', 'S8', S8, 'curved_S8'),
         ('y2', 'Q9', Q9, 'curved_Q9')]
for mono, nm, space, famname in CASES:
    fam = FAMILIES[famname]
    fo = first_obstruction(mono, space, fam, max_order=4)
    if fo is None:
        print(f"  {mono:3s} su {nm:3s} ({famname}): esatto")
        continue
    k, obs = fo
    degs = {str(m): sp.Poly(c, *fam.params).total_degree() for m, c in obs.items()}
    print(f"  {mono:3s} su {nm:3s} ({famname:11s}): primo ordine k={k}, "
          f"gradi dei coefficienti {list(degs.values())}")
    for m, c in obs.items():
        print(f"        {m}: {c}")
