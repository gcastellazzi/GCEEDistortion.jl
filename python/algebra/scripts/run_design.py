"""Element design: what a given trial space can and cannot absorb.

Read the obstruction backwards and it becomes a design criterion.  Applied here
to transition elements, which carry midside nodes on some edges only and are
therefore a case where symmetry says almost nothing.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra import Q4, S8, QUADRATIC, CUBIC, FAMILIES
from gceealgebra.elements import TRANSITIONS, T5_S, T6_SN, T6_SE, T7_SNE, xi, eta
from gceealgebra.obstruction import first_obstruction

FAM = FAMILIES['hourglass']
SPACES = [('Q4', Q4), ('T5_S', T5_S), ('T6_SN', T6_SN),
          ('T6_SE', T6_SE), ('T7_SNE', T7_SNE), ('S8', S8)]

print("=" * 96)
print("prima ostruzione per canale, sotto distorsione hourglass")
print("ordine 0 = gia' inesatto sull'elemento indistorto;  k>0 = attivato all'ordine k;")
print("'esatto' = nessuna ostruzione entro l'ordine esplorato")
print("=" * 96)
print(f"{'spazio':9s} {'dim':>4s}  " + "  ".join(f"{c:^22s}" for c in QUADRATIC))
for nm, space in SPACES:
    cells = []
    for c in QUADRATIC:
        fo = first_obstruction(c, space, FAM, max_order=4)
        if fo is None:
            cells.append(f"{'esatto':^22s}")
        else:
            k, obs = fo
            modes = ",".join(str(m) for m in obs)
            cells.append(f"{('O(' + str(k) + ') ' + modes)[:22]:^22s}")
    print(f"{nm:9s} {len(space.basis):4d}  " + "  ".join(cells))

print()
print("=" * 96)
print("quali modi mancano a ciascuno spazio per rimuovere il canale x^2")
print("=" * 96)
for nm, space in SPACES:
    fo = first_obstruction('x2', space, FAM, max_order=4)
    if fo is None:
        print(f"  {nm:9s} nessuna ostruzione")
        continue
    k, obs = fo
    print(f"  {nm:9s} ordine {k}: servono i modi {list(obs.keys())}")
