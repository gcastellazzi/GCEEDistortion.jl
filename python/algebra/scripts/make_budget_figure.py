import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
X0, Wd = 2.0, 1.2
g = lambda x: np.exp(-((x-X0)/Wd)**2)
n, L, H, h, DMAX = 8, 8.0, 1.0, 1.0, 0.40
centres = [((i+0.5)*h, H/2) for i in range(n)]

uni  = np.full(n, 0.2)
opt  = np.array([0,0,0,0,0.39,0.40,0.40,0.40])
wrst = np.array([0.40,0.40,0.40,0.40,0,0,0,0])

def draw(ax, ds, title, val):
    xs = np.linspace(0, L, 400)
    ax.plot(xs, H + 0.35 + 0.5*g(xs), color='tab:red', lw=1.6)
    ax.text(L*0.985, H + 0.95, r"$|u_{yyy}|$", color='tab:red', ha='right', fontsize=8)
    for (xc, yc), d in zip(centres, ds):
        c = np.array([[-1,-1],[1,-1],[1,1],[-1,1]], float)
        pts = np.column_stack([xc + h/2*c[:,0], yc + h/2*(c[:,1] + d*c[:,0]*c[:,1])])
        shade = 0.92 - 0.75*(d/DMAX)
        ax.fill(pts[:,0], pts[:,1], color=(shade, shade, shade), ec='k', lw=0.8)
        if d > 1e-6:
            ax.text(xc, yc, f"{d:.2f}", ha='center', va='center', fontsize=7.5,
                    color='w' if d > 0.25 else 'k')
    ax.set_xlim(-0.2, L+0.2); ax.set_ylim(-0.45, H+1.15)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(f"{title}\n" + r"$\sum_K\Delta\vartheta_K^2 = $" + f"{val:.2e}", fontsize=9)

fig, axs = plt.subplots(3, 1, figsize=(7.6, 6.2))
draw(axs[0], uni,  "uniform",            1.417e-3)
draw(axs[1], opt,  "GCEE-optimal",       7.356e-6)
draw(axs[2], wrst, "worst admissible",   6.301e-3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig_budget.pdf'), bbox_inches='tight')
print("scritto fig_budget.pdf")
