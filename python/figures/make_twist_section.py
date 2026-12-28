"""Section x = 0 of the twisted O-grid for three twists and for the same twist left unrelaxed.

Reads data/cavity_twist_section.csv of this repository (written by scripts/export_twist_section.jl)
and writes cavity_twist_section.pdf in the folder given as argument.
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BLUE, RED = '#1c5c8c', '#a8372c'
A = 0.4
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', '')


def rows(name, numeric):
    out = list(csv.DictReader(open(GEN + name)))
    for r in out:
        for k in r:
            if k in numeric:
                r[k] = float(r[k]) if r[k] != '' else float('nan')
    return out


# ---------------------------------------------------------------- the section
seg = rows('cavity_twist_section.csv', {'theta_x', 'y0', 'z0', 'y1', 'z1'})
panels = [(0.0, 'harmonic', r'$\theta_x=0^\circ$'),
          (25.0, 'harmonic', r'$\theta_x=25^\circ$, relaxed'),
          (45.0, 'harmonic', r'$\theta_x=45^\circ$, relaxed'),
          (45.0, 'none', r'$\theta_x=45^\circ$, not relaxed')]
fig, axs = plt.subplots(1, 4, figsize=(6.9, 1.95))
for ax, (tx, relax, title) in zip(axs, panels):
    lines = [[(r['y0'], r['z0']), (r['y1'], r['z1'])]
             for r in seg if r['theta_x'] == tx and r['relax'] == relax]
    ax.add_collection(LineCollection(lines, colors=BLUE, linewidths=0.45))
    t = np.linspace(0, 2 * np.pi, 240)
    ax.plot(A * np.cos(t), A * np.sin(t), color=RED, lw=0.8)
    ax.set_aspect('equal')
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)
    ax.axis('off')
    ax.set_title(title, fontsize=8, pad=2)
fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.03)
fig.savefig(os.path.join(sys.argv[1] if len(sys.argv) > 1 else '.', 'cavity_twist_section.pdf'))
plt.close(fig)
