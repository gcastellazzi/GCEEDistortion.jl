"""First experiment: is the Gram operator equivariant under the symmetries
of the reference square?

If it is, the factorizations observed in the catalogue are consequences of
symmetry rather than coincidences, and the cancellation loci can be predicted
instead of discovered.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import Q4, S8, Q9, QUADRATIC, CUBIC, FAMILIES
from gceealgebra.symmetry import (GENERATORS, check_gram_equivariance,
                                  space_is_invariant, param_substitution)

CASES = [
    ('Q4',  Q4, 'hourglass',  QUADRATIC, 2),
    ('S8',  S8, 'hourglass',  QUADRATIC, 4),
    ('S8',  S8, 'hourglass',  CUBIC,     2),
    ('Q9',  Q9, 'hourglass',  CUBIC,     2),
    ('S8',  S8, 'curved_S8',  QUADRATIC, 2),
    ('Q9',  Q9, 'curved_Q9',  QUADRATIC, 2),
    ('S8',  S8, 'curved_S8',  CUBIC,     2),
    ('Q9',  Q9, 'curved_Q9',  CUBIC,     2),
    ('S8',  S8, 'tangential', QUADRATIC, 2),
    ('S8',  S8, 'tangential', CUBIC,     2),
]

print("=" * 74)
print("invarianza degli spazi di prova sotto le simmetrie del quadrato")
print("=" * 74)
for nm, sp_ in [('Q4', Q4), ('S8', S8), ('Q9', Q9)]:
    flags = [f"{s.name}={'si' if space_is_invariant(sp_, s) else 'NO'}"
             for s in GENERATORS]
    print(f"  {nm:4s} " + "  ".join(flags))

print()
print("=" * 74)
print("equivarianza  G(gamma(p)) == M G(p) M^T")
print("=" * 74)
rows = []
for nm, space, famname, names, order in CASES:
    fam = FAMILIES[famname]
    for sym in GENERATORS:
        if param_substitution(fam, sym) is None:
            continue
        res = check_gram_equivariance(names, space, fam, sym, order=order)
        if res is None:
            continue
        ok = res[0]
        tag = "x".join(names[:1]) + f"..[{len(names)}]"
        rows.append((nm, famname, sym.name, tag, ok))
        print(f"  {nm:4s} {famname:12s} {sym.name:12s} {tag:10s} "
              f"{'EQUIVARIANTE' if ok else '*** FALLISCE ***'}")

nfail = sum(1 for r in rows if not r[4])
print()
print(f"{len(rows) - nfail}/{len(rows)} casi equivarianti, {nfail} falliti")
