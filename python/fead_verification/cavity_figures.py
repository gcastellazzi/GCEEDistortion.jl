"""Data of the cavity figures: the points of the curves that no table reports.

    python3 cavity_figures.py run       # writes cavity_figures.csv (about 15 minutes)
    python3 cavity_figures.py export D  # merges it with the CSV files of cavity_run.py and writes the .dat files in D

run:    H8 at 5, 15 and 25 degrees, all loads, n = 8; the two-axis grid of twists, axis load, n = 8;
        H20 and H27 at the angles that the table of the three spaces leaves out; corner and shear loads
        of the grading at n = 16.
export: twist_error, twist_error_quadratic, twist_quality, twist_profile8, twist_profile16, twist_grid,
        cavity_error, cavity_quality, cavity_local (.dat, read by pgfplots)."""
import sys, os, csv, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavity_tables as ct
from cavity_run import case, ALL, TWO
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = dict(axis='axis', edge='edge', corner='corner', hydro='hydrostatic', shear='shear')
ANG = tuple(range(0, 50, 5))
def roty(t): c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def twist2(X, C, lev, n, tx, ty):
    """twist with R = Ry(ty) Rx(tx): the interior displacement is linear in the boundary one, so ct.twist is reused"""
    keep = ct.rot; ct.rot = lambda th: roty(np.radians(ty))@keep(np.radians(tx))
    try: return ct.twist(X, C, lev, n, 1. if (tx or ty) else 0)
    finally: ct.rot = keep
def certified(X, C):
    """all 27 Bernstein coefficients of det J (degree two in each variable) are positive on every cell"""
    J = np.einsum('qda,cai->cqdi', ct.D8(np.array(list(itertools.product((-1., 0., 1.), repeat=3)))), X[C])
    b = np.linalg.det(J).reshape(-1, 3, 3, 3); T = np.array([[1, 0, 0], [-.5, 2, -.5], [0, 0, 1]])
    return np.einsum('ai,bj,ck,nijk->nabc', T, T, T, b).min() > 0
def bilinear(P):
    """largest bilinear coefficient of the cell map over the mean size of the linear ones"""
    c = lambda *d: np.linalg.norm(np.einsum('a,nai->ni', np.prod(ct.SG[:, d], 1), P)/8, axis=1)
    return (np.max([c(0, 1), c(0, 2), c(1, 2)], 0)/((c(0)+c(1)+c(2))/3)).max()
def run():
    rows = []
    def emit(what, **r):
        rows.append(dict(what=what, **r)); print(rows[-1], flush=True)
        keys = ['what', 'n', 'g', 'tx', 'ty', 'space', 'load', 'q_SJ', 'q_ICN', 'chi', 'EI_rel', 'Eh_rel']
        with open(os.path.join(HERE, 'cavity_figures.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, keys, extrasaction='ignore', restval=''); w.writeheader(); w.writerows(rows)
    X, C, l = ct.ogrid(8)
    for t in (5, 15, 25):
        Y = ct.twist(X, C, l, 8, t)
        for i, p in enumerate(ALL): emit('twist', n=8, g=1., tx=t, ty=0, **case(Y, C, 'H8', p, (2, 3), chi=i == 0))
    for ty in (0, 15, 30, 45):
        for tx in (0, 15, 30, 45):
            Y = twist2(X, C, l, 8, tx, ty)
            if certified(Y, C): emit('grid', n=8, g=1., tx=tx, ty=ty, **case(Y, C, 'H8', 'axis', (2, 3)))
            else: emit('grid', n=8, g=1., tx=tx, ty=ty, space='H8', load='axis', Eh_rel=float('nan'))
    for g in (1., 1.5, 2., 3.):
        Xg, Cg, lg = ct.ogrid(16, g)
        for p in ('corner', 'shear'): emit('grading', n=16, g=g, tx=0, ty=0, **case(Xg, Cg, 'H8', p, (2, 3)))
    for name in ('H20', 'H27'):
        for t in (5, 10, 15, 20, 25, 35, 40):
            Y = ct.twist(X, C, l, 8, t)
            for p in TWO: emit('orders', n=8, g=1., tx=t, ty=0, **case(Y, C, name, p, (2, 3, 4)))
def read(name): return list(csv.DictReader(open(os.path.join(HERE, name))))
def export(out):
    os.makedirs(out, exist_ok=True)
    def write(name, head, tab):
        with open(os.path.join(out, name), 'w') as f:
            f.write(' '.join(head)+'\n'); f.writelines(' '.join('%.6g' % v for v in r)+'\n' for r in tab)
        print('wrote', name, len(tab), 'rows')
    F, T, G, O = (read(f'cavity_{k}.csv') for k in ('figures', 'twist', 'grading', 'orders8'))
    E = {}; Q = {}
    for r in T:
        if r['n'] == '8': k = float(r['theta']); E['H8', r['load'], k] = float(r['Eh_rel']); Q.setdefault(k, r) if r['load'] == 'axis' else 0
    for r in O: E[r['space'], r['load'], float(r['theta'])] = float(r['Eh_rel'])
    for r in F:
        if r['what'] in ('twist', 'orders'): E[r['space'], r['load'], float(r['tx'])] = float(r['Eh_rel'])
        if r['what'] == 'twist' and r['load'] == 'axis': Q[float(r['tx'])] = r
    X, C, l = ct.ogrid(8); rat = lambda s, p, t: E[s, p, t]/E[s, p, 0.]
    write('twist_error.dat', ['theta']+[NAME[p] for p in ALL], [[t]+[rat('H8', p, t) for p in ALL] for t in ANG])
    write('twist_error_quadratic.dat', ['theta']+[s+NAME[p] for s in ('H20', 'H27') for p in TWO], [[t]+[rat(s, p, t) for s in ('H20', 'H27') for p in TWO] for t in ANG])
    write('twist_quality.dat', ['theta', 'qSJ', 'qICN', 'chimax', 'bilinear'], [[t]+[float(Q[t][k]) for k in ('q_SJ', 'q_ICN', 'chi')]+[bilinear(ct.twist(X, C, l, 8, t)[C])] for t in ANG])
    e = {(r['load'], float(r['g'])): float(r['Eh_rel']) for r in G}; e.update({(r['load'], float(r['g'])): float(r['Eh_rel']) for r in F if r['what'] == 'grading'})
    four = ('axis', 'corner', 'hydro', 'shear'); gs = (1., 1.5, 2., 3.)
    write('cavity_error.dat', ['g']+[NAME[p] for p in four], [[g]+[e[p, g]/e[p, 1.] for p in four] for g in gs])
    write('cavity_quality.dat', ['g', 'qICN', 'qSJ', 'chimax'], [[g]+[float(next(r for r in G if r['load'] == 'axis' and float(r['g']) == g)[k]) for k in ('q_ICN', 'q_SJ', 'chi')] for g in gs])
    grid = {(float(r['tx']), float(r['ty'])): float(r['Eh_rel']) for r in F if r['what'] == 'grid'}; a = (0., 15., 30., 45.)
    write('twist_grid.dat', ['thetax', 'thetay', 'ratio'], [[x, y, grid[x, y]/grid[0., 0.]] for y in a for x in a])
    for n, every in ((8, 3), (16, 12)):
        X, C, l = ct.ogrid(n); Y = ct.twist(X, C, l, n, 45)
        s = X[:, 1]*Y[:, 2]-X[:, 2]*Y[:, 1]; c = X[:, 1]*Y[:, 1]+X[:, 2]*Y[:, 2]; r = np.linalg.norm(X, axis=1)
        o = np.argsort(np.round(r, 9), kind='stable')[::every]; fr = np.where(s**2+c**2 < 1e-28, 0, np.arctan2(s, c)/np.radians(45))
        write(f'twist_profile{n}.dat', ['r', 'fraction'], np.c_[r, fr][o])
    X, C, l = ct.ogrid(8); L = ct.load('axis'); M = ct.Mesh(X, C)
    th, ei = np.sqrt(ct.taylor(L, M, (2, 3))), np.sqrt(M.energy(ct.grad(L, M.xq), L[0](M.xn))); o = np.argsort(th)[::2]
    write('cavity_local.dat', ['oracle', 'EI'], np.c_[th, ei][o])
if __name__ == '__main__':
    if sys.argv[1:2] == ['export']: export(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'figure_data'))
    else: run()
