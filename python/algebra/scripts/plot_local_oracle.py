"""Supplementary figure: elementwise Gram oracle against interpolation error.

The manuscript reports only the Pearson correlations of the two elementwise
seminorms on the finest hexahedral meshes. This draws the underlying scatter, as
supplementary material, from results/local_<space>_0.12_8.csv.

    python scripts/plot_local_oracle.py
"""
import csv
import pathlib

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BLUE, RED, GREEN = '#1c5c8c', '#a8372c', '#3a7d44'
ROOT = pathlib.Path(__file__).resolve().parent.parent
SPACES = (('H8', BLUE, 'o'), ('H20', RED, 's'), ('H27', GREEN, '^'))

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5), sharex=False, sharey=False)
for ax, (space, colour, marker) in zip(axs, SPACES):
    rows = list(csv.DictReader(open(ROOT / 'results' / f'local_{space}_0.12_8.csv')))
    err = np.sqrt([float(r['interpolation2']) for r in rows])
    ora = np.sqrt([float(r['eta2']) for r in rows])
    rho = np.corrcoef(err, ora)[0, 1]
    lo, hi = min(err.min(), ora.min()) * 0.8, max(err.max(), ora.max()) * 1.25
    ax.plot([lo, hi], [lo, hi], color='0.6', lw=0.7, dashes=(4, 2), zorder=1)
    ax.scatter(err, ora, s=5, color=colour, marker=marker, alpha=0.55,
               linewidths=0, zorder=2)
    ax.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi))
    ax.set_aspect('equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10.0))
        axis.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1)))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'$|u-I_Ku|_{H^1(K)}$')
    ax.set_title(rf'{space},  $\rho={rho:.4f}$', fontsize=9, pad=3)
    ax.tick_params(labelsize=8)
axs[0].set_ylabel(r'$\sqrt{c_K^{\mathsf{T}}G_Kc_K}$')
fig.suptitle('Elementwise oracle against interpolation error, distorted $8^3$ mesh, '
             r'$u_3$', fontsize=9, y=1.03)
fig.tight_layout()
out = ROOT / 'results' / 'local_oracle_scatter.pdf'
fig.savefig(out, bbox_inches='tight')
print('wrote', out)
for space, _, _ in SPACES:
    rows = list(csv.DictReader(open(ROOT / 'results' / f'local_{space}_0.12_8.csv')))
    err = np.sqrt([float(r['interpolation2']) for r in rows])
    ora = np.sqrt([float(r['eta2']) for r in rows])
    print(f'  {space}: {len(rows)} cells, rho = {np.corrcoef(err, ora)[0, 1]:.6f}')
