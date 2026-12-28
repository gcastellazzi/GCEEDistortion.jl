"""Third experiment: the hexahedron.  Which of the seven modes that H20 lacks
relative to H27 actually obstruct, and at which order?"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sympy as sp
from gceealgebra.spatial import (H8, H20, H27, MISSING_H20, hourglass3d,
                                 obstruction3d, MONOMIALS3D)

print("=" * 78)
print("conteggio dei modi")
print("=" * 78)
print(f"  H8  {len(H8.basis):3d} modi")
print(f"  H20 {len(H20.basis):3d} modi")
print(f"  H27 {len(H27.basis):3d} modi")
print(f"  H27 \\ H20 = {len(MISSING_H20)} modi: {MISSING_H20}")

# one distortion family at a time, as the notes recommend
a = sp.symbols('a1:4')          # amplitudes of the xi*eta mode, one per component
params = {'xieta': a}
F = hourglass3d(params)

print()
print("=" * 78)
print("ostruzione al prim'ordine sotto il solo modo xi*eta")
print("=" * 78)
for space in (H8, H20, H27):
    print(f"\n  spazio {space.name}")
    for mono in MONOMIALS3D:
        obs = obstruction3d(mono, space, F, params, order=1)
        if not obs:
            print(f"    {mono:3s}  nessuna ostruzione")
        else:
            desc = ",  ".join(f"{m}: {c}" for m, c in obs.items())
            print(f"    {mono:3s}  {desc}")

print()
print("=" * 78)
print("quali dei sette modi mancanti a H20 compaiono davvero come ostruzione")
print("=" * 78)
seen = set()
for mono in MONOMIALS3D:
    for k in (0, 1, 2):
        for m in obstruction3d(mono, H20, F, params, order=k):
            if m in MISSING_H20:
                seen.add((sp.srepr(m), str(m)))
names = sorted({n for _, n in seen})
print(f"  compaiono: {names if names else '(nessuno con questa sola famiglia)'}")
print(f"  non compaiono: {[str(m) for m in MISSING_H20 if str(m) not in names]}")
