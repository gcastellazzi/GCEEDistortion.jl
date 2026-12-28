"""Last open question: can two distortion families interfere, so that a
channel obstructed by each separately is unobstructed by a combination?

The test is structural.  Under the fully combined map, look at each
unabsorbed mode and ask which families feed its coefficient.  A mode fed by
more than one family has a cancellation locus that mixes them.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import S8, QUADRATIC, CUBIC, FAMILIES, gram_entry, dx, dy, cb, ct, tb, tt
from gceealgebra.obstruction import obstruction_hierarchy

FAM = FAMILIES['combined']
GROUPS = {'hourglass': {dx, dy}, 'curvature': {cb, ct}, 'tangential': {tb, tt}}


def families_of(expr):
    fs = expr.free_symbols
    return sorted(g for g, ps in GROUPS.items() if fs & ps)


print("=" * 86)
print("mappa combinata: da quali famiglie e' alimentato ciascun modo non assorbito")
print("=" * 86)
mixed = []
for mono in QUADRATIC + CUBIC:
    hier = obstruction_hierarchy(mono, S8, FAM, max_order=2)
    if not hier:
        print(f"\n  canale {mono}: nessuna ostruzione entro O(2)")
        continue
    k, obs = hier[0]
    print(f"\n  canale {mono:4s} prima ostruzione all'ordine {k}")
    for m, c in obs.items():
        fams = families_of(c)
        mark = "  <== MISTO" if len(fams) > 1 else ""
        print(f"      {str(m):14s} {str(sp.factor(c)):34s} {fams}{mark}")
        if len(fams) > 1:
            mixed.append((mono, m, sp.factor(c), fams))

print()
print("=" * 86)
if not mixed:
    print("nessun modo alimentato da piu' famiglie al prim'ordine di ostruzione")
else:
    print(f"{len(mixed)} modi misti trovati: le famiglie possono interferire")
    for mono, m, c, fams in mixed:
        print(f"  canale {mono}, modo {m}: coefficiente {c}")
        sol = sp.solve(c, dict=True)
        print(f"     luogo di cancellazione: {c} = 0")
