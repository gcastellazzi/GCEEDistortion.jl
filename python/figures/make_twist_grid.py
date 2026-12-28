"""Panel (d) of the twist figure on its own: the (theta_x, theta_y) grid.

The other three panels are drawn in LaTeX from the .dat tables written by
fead_verification/cavity_figures.py; this one stays a picture because it is an annotated image.
Arguments: the folder of twist_grid.dat and the output folder.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})

DATA, OUT = (sys.argv[1:] + ['.', '.'])[:2] if len(sys.argv) > 2 else (sys.argv[1:] + ['.'])[:1] * 2
angles = [0.0, 15.0, 30.0, 45.0]
M = np.full((4, 4), np.nan)
for tx, ty, ratio in np.loadtxt(os.path.join(DATA, 'twist_grid.dat'), skiprows=1):
    M[angles.index(ty), angles.index(tx)] = ratio
top = np.nanmax(M)

fig, ax = plt.subplots(figsize=(3.3, 2.6))
cmap = matplotlib.colormaps['RdBu_r'].with_extremes(bad='0.88')
im = ax.imshow(np.ma.masked_invalid(M), origin='lower', cmap=cmap, vmin=2 - top, vmax=top)
for i in range(4):
    for j in range(4):
        if np.isfinite(M[i, j]):
            ax.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', fontsize=7,
                    color='white' if abs(M[i, j] - 1) > 0.62 * (top - 1) else '0.1')
        else:
            ax.text(j, i, 'inverted', ha='center', va='center', fontsize=6.5, color='0.35')
ax.set_xticks(range(4), [f'{a:.0f}' for a in angles], fontsize=7.5)
ax.set_yticks(range(4), [f'{a:.0f}' for a in angles], fontsize=7.5)
ax.set_xlabel(r'$\theta_x$ (deg)')
ax.set_ylabel(r'$\theta_y$ (deg)')
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=6.5, width=0.4, length=2)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, 'cavity_twist_grid.pdf'))
print('wrote cavity_twist_grid.pdf')
