"""Second experiment: does the leading obstruction predict the observed
cancellation loci?"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import S8, Q9, Q4, FAMILIES, gram_entry
from gceealgebra.obstruction import leading_obstruction

CASES = [
    ('y2',  'S8', S8, 'curved_S8'),
    ('y2',  'Q9', Q9, 'curved_Q9'),
    ('xy',  'S8', S8, 'curved_S8'),
    ('xy',  'Q9', Q9, 'curved_Q9'),
    ('x2',  'S8', S8, 'tangential'),
    ('xy',  'S8', S8, 'tangential'),
    ('x2',  'Q4', Q4, 'hourglass'),
    ('xy',  'Q4', Q4, 'hourglass'),
]

print("=" * 78)
print("modo non assorbito al prim'ordine, e coefficiente che lo moltiplica")
print("=" * 78)
for mono, nm, space, famname in CASES:
    fam = FAMILIES[famname]
    obs = leading_obstruction(mono, space, fam, order=1)
    G = gram_entry(mono, mono, space, fam, order=2)
    if obs:
        desc = ",  ".join(f"{m}: {c}" for m, c in obs.items())
    else:
        desc = "(nessuno al prim'ordine)"
    print(f"\n  canale {mono:4s} su {nm:3s}, mappa {famname}")
    print(f"     ostruzione : {desc}")
    print(f"     canale     : {sp.factor(sp.expand(G))}")
