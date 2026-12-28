"""Local interpolation error of H8 on the twisted O-grid against a shape measure, a field-only control and the Gram indicator.

Control: b_K = |K|^(1/3) |K|^(1/2) |D2u(x_K)|. Columns: Pearson, Spearman and the share of the 1% of cells of largest error found."""
import sys, os, csv, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
import cavity_tables as ct
def row(n, deg, load, chunk=4096):
    X, C, l = ct.ogrid(n); Y = ct.twist(X, C, l, n, deg); F = ct.load(load); e, s, b, t = [], [], [], []
    for z in range(0, len(C), chunk):
        M = ct.Mesh(Y, C[z:z+chunk]); e.append(M.energy(ct.grad(F, M.xq), F[0](M.xn))); t.append(ct.taylor(F, M, (2, 3)))
        s.append(1-M.qSJ()); b.append(M.vol**(1/3)*np.sqrt(M.vol)*np.linalg.norm(F[2](M.xc), axis=1))
    e, t = np.sqrt(np.concatenate(e)), np.sqrt(np.concatenate(t)); s, b = np.concatenate(s), np.concatenate(b); k = len(e)//100; top = set(np.argsort(-e)[:k])
    out = dict(n=n, theta=deg, load=load)
    for nm, v in (('SJ', s), ('field', b), ('gram', t)):
        out[nm+'_pearson'] = ct.corr(v, e); out[nm+'_spearman'] = spearmanr(v, e)[0]; out[nm+'_top1'] = len(top & set(np.argsort(-v)[:k]))/k
    return out
if __name__ == '__main__':
    rows = [row(n, d, p) for n, L in ((8, ('axis', 'edge', 'corner', 'hydro', 'shear')), (16, ('axis', 'hydro'))) for d in (0, 30, 45) for p in L]
    with open('cavity_indicators.csv', 'w', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows: print({k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()})
