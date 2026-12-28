"""The interference effect and the distorted transition
element, shown as the pointwise error density of the approximated field."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gceealgebra.numerical import reference, geometry
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap

# Approximation of MATLAB's parula from its published anchor colours: a light
# low end, unlike inferno, so the small-error regions stay readable.
_PARULA = [(0.2422,0.1504,0.6603),(0.2810,0.3228,0.9579),(0.2290,0.5100,0.9499),
           (0.1065,0.6108,0.8892),(0.0000,0.6882,0.8077),(0.0366,0.7490,0.7105),
           (0.3176,0.7922,0.5606),(0.6473,0.7883,0.3980),(0.9052,0.7620,0.3036),
           (0.9892,0.8080,0.1947),(0.9763,0.9831,0.0538)]
PARULA = LinearSegmentedColormap.from_list('parula', _PARULA)

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'

# ---------------------------------------------------------------- Q8 geometry
REF8 = [(-1,-1),(1,-1),(1,1),(-1,1),(0,-1),(1,0),(0,1),(-1,0)]

def q8(xi, eta):
    N, dx, de = [], [], []
    for sx, sy in REF8[:4]:
        N.append(0.25*(1+sx*xi)*(1+sy*eta)*(sx*xi+sy*eta-1))
        dx.append(0.25*sx*(1+sy*eta)*(2*sx*xi+sy*eta))
        de.append(0.25*sy*(1+sx*xi)*(sx*xi+2*sy*eta))
    for sx, sy in REF8[4:]:
        if sx == 0:
            N.append(0.5*(1-xi**2)*(1+sy*eta)); dx.append(-xi*(1+sy*eta)); de.append(0.5*sy*(1-xi**2))
        else:
            N.append(0.5*(1-eta**2)*(1+sx*xi)); dx.append(0.5*sx*(1-eta**2)); de.append(-eta*(1+sx*xi))
    return np.array(N), np.array([dx, de])

def nodes_q8(h, dy, taub, taut):
    N5 = lambda x, e: 0.5*(1-x**2)*(1-e)
    N7 = lambda x, e: 0.5*(1-x**2)*(1+e)
    xy = np.zeros((8,2))
    for a,(x,e) in enumerate(REF8):
        xy[a,0] = h/2*(x + taub*N5(x,e) + taut*N7(x,e))
        xy[a,1] = h/2*(e + dy*x*e)
    return xy

u      = lambda x,y: x**2*y
grad_u = lambda x,y: np.array([2*x*y, x**2])

def error_density(xy, ngrid=90):
    """|grad(u - Pi u)|^2 on a grid in the reference element, mapped out."""
    ue = np.array([u(xy[a,0], xy[a,1]) for a in range(xy.shape[0])])
    s = np.linspace(-1, 1, ngrid)
    XI, ET = np.meshgrid(s, s)
    X = np.zeros_like(XI); Y = np.zeros_like(XI); E = np.zeros_like(XI)
    for i in range(ngrid):
        for j in range(ngrid):
            N, dN = q8(XI[i,j], ET[i,j])
            J = dN @ xy
            g = np.linalg.solve(J, dN) @ ue
            x, y = N @ xy[:,0], N @ xy[:,1]
            X[i,j], Y[i,j] = x, y
            d = grad_u(x,y) - g
            E[i,j] = d @ d
    return X, Y, E

def outline(xy, n=60):
    """Curved outline through the Q8 edges."""
    pts = []
    for (a,b,m) in [(0,1,4),(1,2,5),(2,3,6),(3,0,7)]:
        t = np.linspace(-1,1,n)
        for tt in t:
            L = np.array([0.5*tt*(tt-1), 1-tt**2, 0.5*tt*(tt+1)])
            pts.append(L @ xy[[a,m,b],:])
    return np.array(pts)

def integrated_error(xy, name, value, gradient):
    """Physical integral, including detJ; never use a reference-grid mean."""
    coords = xy if name == 'S8' else xy[:5]
    N, B, xq, w, _ = geometry(reference(name), coords, 12)
    nodal = np.array([value(x,y) for x,y in coords])
    r = np.array([gradient(x,y) for x,y in xq])-np.einsum('qad,a->qd', B, nodal)
    return np.einsum('q,qd,qd->', w, r, r)

# ============================== figure 1: interference
cases = [(0.30, 0.00, r"hourglass alone,  $\delta_y=0.3$"),
         (0.00, 0.15, r"tangential alone,  $\tau=0.15$"),
         (0.30, 0.15, r"combined,  $\delta_y=2\tau$")]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5))
dat = [error_density(nodes_q8(1.0, dy, t, t)) for dy, t, _ in cases]
vmax = max(d[2].max() for d in dat)
vmin = vmax * 1e-3          # three decades keeps the low end readable
for ax, (X, Y, E), (dy, t, lab) in zip(axs, dat, cases):
    pc = ax.pcolormesh(X, Y, np.maximum(E, vmin), norm=LogNorm(vmin, vmax),
                       cmap=PARULA, shading='gouraud')
    o = outline(nodes_q8(1.0, dy, t, t))
    ax.plot(o[:,0], o[:,1], color='k', lw=1.0)
    xy = nodes_q8(1.0, dy, t, t)
    ax.plot(xy[:4,0], xy[:4,1], 'o', ms=4, color='w', mec='k', mew=0.7)
    ax.plot(xy[4:,0], xy[4:,1], 's', ms=4, color='tab:red', mec='k', mew=0.5)
    ax.set_aspect('equal'); ax.axis('off')
    ax.margins(0.10)                     # keep the boundary nodes inside the axes
    ax.set_title(lab + f"\n" + r"$\int|\nabla(u-\Pi u)|^2$" +
                 f" = {integrated_error(nodes_q8(1.0,dy,t,t), 'S8', u, grad_u):.3e}", fontsize=9)
fig.colorbar(pc, ax=axs, shrink=0.82, label=r"$|\nabla(u-\Pi u)|^2$")
fig.savefig(os.path.join(OUT, 'fig_interference.pdf'), bbox_inches='tight')
print("scritto fig_interference.pdf")

# ============================== figure 2: distorted transition element
def nodes_t5(h, dy, taub):
    N5 = lambda x, e: 0.5*(1-x**2)*(1-e)
    xy = np.zeros((8,2))
    for a,(x,e) in enumerate(REF8):
        xy[a,0] = h/2*(x + taub*N5(x,e))
        xy[a,1] = h/2*(e + dy*x*e)
    return xy

uu      = lambda x,y: x*y
grad_uu = lambda x,y: np.array([y, x])

def error_density_t5(xy, ngrid=90):
    """T5 nodal interpolation: the same operator as the symbolic channel."""
    s = np.linspace(-1,1,ngrid)
    XI, ET = np.meshgrid(s, s)
    def basis_grad(x, e):
        return np.array([[0,1,0,e,-x*(1-e)],[0,0,1,x,-0.5*(1-x**2)]])
    nodes = REF8[:5]
    V = np.array([[1,x,e,x*e,.5*(1-x*x)*(1-e)] for x,e in nodes])
    c = np.linalg.solve(V, np.array([uu(x,y) for x,y in xy[:5]]))
    X = np.zeros_like(XI); Y = np.zeros_like(XI); E = np.zeros_like(XI)
    for i in range(ngrid):
        for j in range(ngrid):
            N, dN = q8(XI[i,j], ET[i,j]); J = dN @ xy
            gb = np.linalg.solve(J, basis_grad(XI[i,j], ET[i,j])).T
            x, y = N @ xy[:,0], N @ xy[:,1]
            X[i,j], Y[i,j] = x, y
            d = grad_uu(x,y) - gb.T @ c
            E[i,j] = d @ d
    return X, Y, E

dy = 0.4
cases2 = [(0.0, r"node at the midpoint,  $\tau_b=0$"),
          (5*dy/8, r"leading-order optimum,  $\tau_b=0.625\,\delta_y$")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5))
dat2 = [error_density_t5(nodes_t5(1.0, dy, tb)) for tb, _ in cases2]
vmax = max(d[2].max() for d in dat2); vmin = vmax*1e-3
for ax, (X,Y,E), (tb, lab) in zip(axs, dat2, cases2):
    pc = ax.pcolormesh(X, Y, np.maximum(E, vmin), norm=LogNorm(vmin, vmax),
                       cmap=PARULA, shading='gouraud')
    xy = nodes_t5(1.0, dy, tb)
    o = outline(xy); ax.plot(o[:,0], o[:,1], color='k', lw=1.0)
    ax.plot(xy[:4,0], xy[:4,1], 'o', ms=5, color='w', mec='k', mew=0.8)
    ax.plot(xy[4,0], xy[4,1], 's', ms=6, color='tab:red', mec='k', mew=0.6)
    ax.set_aspect('equal'); ax.axis('off')
    ax.margins(0.10)
    ax.set_title(lab + f"\n" + r"$\int |\nabla(u-I_Ku)|^2 =$ " + f"{integrated_error(xy, 'T_S', uu, grad_uu):.3e}", fontsize=9)
fig.colorbar(pc, ax=axs, shrink=0.82, label=r"$|\nabla(u-\Pi u)|^2$")
fig.savefig(os.path.join(OUT, 'fig_transition_offset.pdf'), bbox_inches='tight')
print("scritto fig_transition_offset.pdf")
