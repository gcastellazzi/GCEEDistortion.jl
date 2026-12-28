"""Regenerates the cavity tables of the paper with cavity_tables.py and writes one CSV per table.
    python3 cavity_run.py [control twist grading orders8 orders16]
Rows: E_h/|u|, E_I/|u|, indicator/E_I, diagonal/E_I, Pearson correlations, sampled q_SJ, q_ICN, max chi."""
import sys, os, csv, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavity_tables as ct
def case(X, C, name, load, deg, solve=True, chi=False, diag=False, chunk=4096):
    F = ct.load(load); acc = {k: [] for k in ('ei', 'eh', 'th', 'dg', 'nrm', 'sj', 'icn')}; chimax = 0
    un = None
    if solve: M = ct.Mesh(X, C, name); un = ct.solve(F, M); del M
    for s in range(0, len(C), chunk):
        M = ct.Mesh(X, C[s:s+chunk], name); g = ct.grad(F, M.xq)
        acc['ei'].append(M.energy(g, F[0](M.xn))); acc['nrm'].append((M.wd*ct.dens(g)).sum(1)); acc['th'].append(ct.taylor(F, M, deg))
        acc['sj'].append(M.qSJ()); acc['icn'].append(M.qICN())
        if solve: acc['eh'].append(M.energy(g, un[s:s+chunk]))
        if diag: acc['dg'].append(ct.taylor(F, M, deg, True))
        if chi: chimax = max(chimax, ct.chi_max(M, 2 if name == 'H8' else 3))
    A = {k: np.concatenate(v) for k, v in acc.items() if v}; S = lambda k: np.sqrt(A[k].sum()); q = np.sqrt; nan = float('nan')
    return dict(space=name, load=load, cells=len(C), q_SJ=A['sj'].min(), q_ICN=A['icn'].min(), chi=chimax if chi else nan, EI_rel=S('ei')/S('nrm'), Eh=S('eh') if solve else nan,
        Eh_rel=S('eh')/S('nrm') if solve else nan, th_EI=S('th')/S('ei'), diag_EI=S('dg')/S('ei') if diag else nan, rho_th_EI=ct.corr(q(A['th']), q(A['ei'])),
        rho_th_Eh=ct.corr(q(A['th']), q(A['eh'])) if solve else nan, rho_SJ=ct.corr(q(A['ei']), 1-A['sj']), rho_ICN=ct.corr(q(A['ei']), 1-A['icn']))
def emit(table, rows, row):
    rows.append(row); print(table, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    with open(f'cavity_{table}.csv', 'w', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
ALL = ('axis', 'edge', 'corner', 'hydro', 'shear'); TWO = ('axis', 'hydro')
def main(which):
    t0 = time.time()
    if 'control' in which:
        rows = []
        for n, degs in ((8, (0, 4, 8, 10)), (16, (0, 10))):
            X, C, l = ct.ogrid(n)
            for d in degs:
                for i, p in enumerate(TWO): emit('control', rows, dict(n=n, theta=d, **case(ct.control(X, l, n, d), C, 'H8', p, (2, 3), chi=i == 0)))
    if 'twist' in which:
        rows = []
        for n, degs, lds in ((8, (0, 10, 20, 30, 35, 40, 45), ALL), (16, (0, 20, 45), TWO)):
            X, C, l = ct.ogrid(n)
            for d in degs:
                Y = ct.twist(X, C, l, n, d)
                for i, p in enumerate(lds): emit('twist', rows, dict(n=n, theta=d, **case(Y, C, 'H8', p, (2, 3), chi=i == 0, diag=p == 'axis')))
    if 'orders8' in which:
        rows = []; X, C, l = ct.ogrid(8)
        for name in ('H20', 'H27'):
            for d in (0, 30, 45):
                Y = ct.twist(X, C, l, 8, d)
                for i, p in enumerate(ALL): emit('orders8', rows, dict(n=8, theta=d, **case(Y, C, name, p, (2, 3, 4), chi=i == 0)))
    if 'grading' in which:
        rows = []
        for g in (1., 1.5, 2., 3.):
            X, C, l = ct.ogrid(16, g)
            for i, p in enumerate(TWO): emit('grading', rows, dict(n=16, g=g, **case(X, C, 'H8', p, (2, 3), chi=i == 0, diag=True)))
    if 'orders16' in which:
        rows = []; X, C, l = ct.ogrid(16)
        for name in ('H8', 'H20', 'H27'):
            for d in (0, 45):
                Y = ct.twist(X, C, l, 16, d)
                for i, p in enumerate(TWO): emit('orders16', rows, dict(n=16, theta=d, **case(Y, C, name, p, (2, 3) if name == 'H8' else (2, 3, 4), solve=False, chi=i == 0)))
    print('seconds', round(time.time()-t0))
if __name__ == '__main__': main(sys.argv[1:] or ['control', 'twist', 'orders8', 'grading', 'orders16'])
