"""The decisive test: the 6x6 curved-side Gram matrix.

Paper 1 states that it has 12 nonvanishing entries "by parity" without saying
which, or why.  The selection rules should name them in advance.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import S8, Q9, FAMILIES, gram_entry
from gceealgebra.covariance import predicted_leading_degree

NAMES = ['xy', 'y2', 'x3', 'x2y', 'xy2', 'y3']

for nm, space, famname in [('S8', S8, 'curved_S8'), ('Q9', Q9, 'curved_Q9')]:
    fam = FAMILIES[famname]
    print("=" * 84)
    print(f"{nm}, mappa {famname}: matrice 6x6 sui canali attivi")
    print("=" * 84)
    pred_zero = set(); act_zero = set()
    rows = []
    for a in range(6):
        for b in range(a, 6):
            i, j = NAMES[a], NAMES[b]
            d, rules, _ = predicted_leading_degree(i, j, NAMES, fam)
            G = sp.expand(gram_entry(i, j, space, fam, order=2))
            if d is None:
                pred_zero.add((a, b))
            if G == 0:
                act_zero.add((a, b))
            rows.append((a, b, i, j, d, G))

    print(f"{'entrata':14s} {'permesso':>9s} {'calcolata':>10s}   esito")
    mismatches = 0
    for a, b, i, j, d, G in rows:
        pz, az = (a, b) in pred_zero, (a, b) in act_zero
        if pz and az:
            outcome = "nulla, predetta nulla"
        elif pz and not az:
            outcome = "*** predetta nulla ma NON lo e' ***"; mismatches += 1
        elif not pz and az:
            outcome = "nulla per altra ragione"
        else:
            outcome = "non nulla, permessa"
        print(f"  G[{i:3s},{j:3s}] {str(d):>9s} {'0' if az else 'non 0':>10s}   {outcome}")

    nz = 36 - len(act_zero) * 2 + sum(1 for (a, b) in act_zero if a == b)
    nonzero_sym = sum(1 for a, b, *_ in rows if (a, b) not in act_zero)
    print(f"\n  entrate non nulle (triangolo superiore): {nonzero_sym} su 21")
    print(f"  predette nulle dalla parita': {len(pred_zero)};  "
          f"effettivamente nulle: {len(act_zero)};  contraddizioni: {mismatches}")
    print()
