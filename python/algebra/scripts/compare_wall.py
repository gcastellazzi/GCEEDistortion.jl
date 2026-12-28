"""Compare the Julia wall campaign with the Python results used by the tables.

Usage: python compare_wall.py <julia wall_transition_full.csv> <python wall_transition.csv>
"""
import csv
import sys

julia = list(csv.DictReader(open(sys.argv[1])))
python = list(csv.DictReader(open(sys.argv[2])))
key = lambda r, mesh: (r['field'], mesh, int(r['n']), round(float(r['distortion']), 4))
J = {key(r, r['mesh']): r for r in julia}
P = {key(r, r['space'].replace('wall_', '')): r for r in python}
print(len(J), len(P), 'common', len(set(J) & set(P)))
for col in ['E_I', 'E_h', 'relative_error', 'patch_Eh', 'q_SJ', 'q_ICN',
            'worst_transition_quadratic', 'global_amplification', 'patch_amplification', 'fine_penalty']:
    worst, where = 0.0, None
    for k in set(J) & set(P):
        a, b = J[k].get(col, ''), P[k].get(col, '')
        try:
            a, b = float(a), float(b)
        except ValueError:
            continue
        if a != a or b != b or b == 0:
            continue
        d = abs(a / b - 1)
        if d > worst:
            worst, where = d, k
    print(f'{col:30s} max rel diff {worst:.2e} at {where}')
print('Table rows from the Julia run (wall_x, transition):')
for k in sorted(J):
    r = J[k]
    if k[0] == 'wall_x' and k[1] == 'transition' and k[3] in (0.0, 0.5, 0.85, 0.98):
        print(k[2], k[3], *(f"{float(r[c]):.3f}" for c in ['q_SJ', 'q_ICN']), f"{float(r['relative_error']):.4f}",
              *(f"{float(r[c]):.3f}" for c in ['global_amplification', 'patch_amplification', 'fine_penalty']))
