"""Pointwise interpolation error drawn as a height field over the element.

Figures fig_interference.pdf and fig_transition_offset.pdf. The height and the color
are |grad(u - I u)| on a linear scale, common to the panels of a figure,
so a flat panel is a small error. The drawing is an orthographic axonometry painted
back to front, with the view and the gauge lines of the critical-mode figures of the
companion paper. The output folder is the first argument.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'pdf.fonttype': 42})

AZIMUTH, ELEVATION = np.radians(16.0), np.radians(34.0)
RED = (0.85, 0.08, 0.08)
BUBBLE_EDGES = {'S': (0, -1), 'E': (1, 0), 'N': (0, 1), 'W': (-1, 0)}
CORNERS = [(-1, -1), (1, -1), (1, 1), (-1, 1)]


def project(x, y, z):
    dx, dy = np.sin(AZIMUTH), -np.cos(AZIMUTH)
    s, c = np.sin(ELEVATION), np.cos(ELEVATION)
    return -dy * x + dx * y, c * z - s * (dx * x + dy * y)


def depth(x, y):
    """Position along the view: the smallest is farthest and is painted first."""
    return np.sin(AZIMUTH) * x - np.cos(AZIMUTH) * y


def space(edges):
    """Nodal basis of the bilinear space with the bubbles of `edges`."""
    def raw(x, e):
        b = [1.0, x, e, x * e]
        d = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (e, x)]
        bubbles = {'S': (.5 * (1 - x * x) * (1 - e), (-x * (1 - e), -.5 * (1 - x * x))),
                   'N': (.5 * (1 - x * x) * (1 + e), (-x * (1 + e), .5 * (1 - x * x))),
                   'E': (.5 * (1 - e * e) * (1 + x), (.5 * (1 - e * e), -e * (1 + x))),
                   'W': (.5 * (1 - e * e) * (1 - x), (-.5 * (1 - e * e), -e * (1 - x)))}
        for k in edges:
            b.append(bubbles[k][0])
            d.append(bubbles[k][1])
        return np.array(b), np.array(d)
    nodes = CORNERS + [BUBBLE_EDGES[k] for k in edges]
    Vi = np.linalg.inv(np.array([raw(*p)[0] for p in nodes]))

    def shapes(x, e):
        b, d = raw(x, e)
        return b @ Vi, d.T @ Vi
    return shapes, nodes


def element_map(dy, tb, tt):
    """Equation (3) with h = 1 and the remaining parameters zero."""
    def F(x, e):
        Nb, Nt = .5 * (1 - x * x) * (1 - e), .5 * (1 - x * x) * (1 + e)
        db, dt = (-x * (1 - e), -.5 * (1 - x * x)), (-x * (1 + e), .5 * (1 - x * x))
        X = .5 * np.array([x + tb * Nb + tt * Nt, e + dy * x * e])
        J = .5 * np.array([[1 + tb * db[0] + tt * dt[0], tb * db[1] + tt * dt[1]],
                           [dy * e, 1 + dy * x]])
        return X, J
    return F


def density(F, edges, u, grad_u, cells=64):
    shapes, nodes = space(edges)
    nodal = np.array([u(*F(*p)[0]) for p in nodes])
    s = np.linspace(-1, 1, cells + 1)
    X, Y, E = np.zeros((3, cells + 1, cells + 1))
    for i, xi in enumerate(s):
        for j, et in enumerate(s):
            P, J = F(xi, et)
            _, dN = shapes(xi, et)
            g = np.linalg.solve(J.T, dN @ nodal)
            d = grad_u(*P) - g
            X[i, j], Y[i, j], E[i, j] = P[0], P[1], np.sqrt(d @ d)
    return X, Y, E


def integrated(F, edges, u, grad_u, order=14):
    shapes, nodes = space(edges)
    nodal = np.array([u(*F(*p)[0]) for p in nodes])
    g, w = np.polynomial.legendre.leggauss(order)
    total = 0.0
    for i, xi in enumerate(g):
        for j, et in enumerate(g):
            P, J = F(xi, et)
            _, dN = shapes(xi, et)
            d = grad_u(*P) - np.linalg.solve(J.T, dN @ nodal)
            total += w[i] * w[j] * np.linalg.det(J) * (d @ d)
    return total


def draw(ax, X, Y, E, F, edges, top, levels, cmap, relief, cells=64, wire=8):
    scale = relief / top
    s = np.linspace(-1, 1, 25)
    sides = [[(t, -1) for t in s], [(1, t) for t in s], [(-t, 1) for t in s], [(-1, -t) for t in s]]
    # The element in its own plane, under everything else.
    plane = np.array([F(*p)[0] for side in sides for p in side])
    bx, by = project(plane[:, 0], plane[:, 1], 0 * plane[:, 0])
    ax.fill(bx, by, facecolor=(*RED, 0.5), edgecolor='k', lw=0.7, zorder=1)

    # Surface patches and gauge lines, all painted back to front.
    SX, SY = project(X, Y, scale * E)
    items = []
    for i in range(cells):
        for j in range(cells):
            idx = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            color = cmap(np.mean([E[a] for a in idx]) / top)
            items.append((depth(X[i:i + 2, j:j + 2].mean(), Y[i:i + 2, j:j + 2].mean()),
                          [(SX[a], SY[a]) for a in idx], color, color, 0.25))
    gauge = (0, 0, 0, 0.55)
    for side in sides:
        pts = np.array([F(*p)[0] for p in side])
        for level in levels:
            lx, ly = project(pts[:, 0], pts[:, 1], scale * level)
            for k in range(len(pts) - 1):
                items.append((depth(*((pts[k] + pts[k + 1]) / 2)),
                              [(lx[k], ly[k]), (lx[k + 1], ly[k + 1])], 'none', gauge, 0.35))
        # The vertical edge at the corner, just behind the surface there.
        c = pts[0]
        zs = np.linspace(0, scale * levels[-1], 13)
        cx, cy = project(c[0] + 0 * zs, c[1] + 0 * zs, zs)
        for k in range(len(zs) - 1):
            items.append((depth(*c) - 1e-9, [(cx[k], cy[k]), (cx[k + 1], cy[k + 1])], 'none', gauge, 0.35))
    for k in range(0, cells + 1, wire):
        for line, seg in ((np.column_stack((SX[k, :], SY[k, :])), np.column_stack((X[k, :], Y[k, :]))),
                          (np.column_stack((SX[:, k], SY[:, k])), np.column_stack((X[:, k], Y[:, k])))):
            for q in range(cells):
                items.append((depth(*((seg[q] + seg[q + 1]) / 2)) + 1e-9,
                              [tuple(line[q]), tuple(line[q + 1])], 'none', (0, 0, 0, 0.3), 0.3))
    items.sort(key=lambda t: t[0])
    ax.add_collection(PolyCollection([t[1] for t in items], facecolors=[t[2] for t in items],
                                     edgecolors=[t[3] for t in items], linewidths=[t[4] for t in items],
                                     zorder=2))

    # Nodes on the plane.
    _, nodes = space(edges)
    pts = np.array([F(*p)[0] for p in nodes])
    px, py = project(pts[:, 0], pts[:, 1], 0 * pts[:, 0])
    ax.plot(px[:4], py[:4], 'o', ms=3.2, mfc='w', mec='k', mew=0.6, zorder=4)
    if len(pts) > 4:
        ax.plot(px[4:], py[4:], 's', ms=3.0, mfc=RED, mec='k', mew=0.5, zorder=4)

    # Level labels at the right-most corner.
    corners = np.array([F(*c)[0] for c in CORNERS])
    right = corners[np.argmax(project(corners[:, 0], corners[:, 1], 0 * corners[:, 0])[0])]
    for level in levels:
        lx, ly = project(right[0], right[1], scale * level)
        ax.text(lx + 0.025, ly, f"{level:g}", fontsize=7.5, va='center', ha='left')
    ax.set_aspect('equal')
    ax.axis('off')
    _, top_y = project(plane[:, 0], plane[:, 1], scale * levels[-1] + 0 * plane[:, 0])
    return (min(bx.min(), SX.min()), max(bx.max(), SX.max()) + 0.14,
            min(by.min(), SY.min()), max(top_y.max(), SY.max()))


def scientific(value):
    mantissa, exponent = f"{value:.3e}".split('e')
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def figure(cases, edges, u, grad_u, filename, size, relief, levels):
    data = [density(element_map(*c[:3]), edges, u, grad_u) for c in cases]
    top = max(max(d[2].max() for d in data), levels[-1])
    cmap = plt.get_cmap('viridis')
    fig, axs = plt.subplots(1, len(cases), figsize=size)
    boxes = []
    for ax, c, (X, Y, E) in zip(axs, cases, data):
        F = element_map(*c[:3])
        boxes.append(draw(ax, X, Y, E, F, edges, top, levels, cmap, relief))
        value = integrated(F, edges, u, grad_u)
        ax.set_title(f"{c[3]}\n" + r"$\int_K|\nabla(u-I_Ku)|^2=$ " + scientific(value), fontsize=8.5, pad=2)
        print(filename, c[3], f"integral {value:.6e}, peak {E.max():.4f}")
    box = (min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))
    for ax in axs:
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.81, bottom=0.2, wspace=0.03)
    cax = fig.add_axes([0.3, 0.115, 0.4, 0.024])
    bar = fig.colorbar(ScalarMappable(Normalize(0, top), cmap), cax=cax, orientation='horizontal')
    bar.set_label(r"$|\nabla(u-I_Ku)|$", fontsize=8.5, labelpad=1)
    bar.ax.tick_params(labelsize=7.5)
    fig.savefig(os.path.join(sys.argv[1] if len(sys.argv) > 1 else '.', filename))
    plt.close(fig)


figure([(0.30, 0.00, 0.00, r"hourglass alone, $\delta_y=0.3$"),
        (0.00, 0.15, 0.15, r"tangential alone, $\tau=0.15$"),
        (0.30, 0.15, 0.15, r"on the locus, $\delta_y=2\tau$")],
       'SENW', lambda x, y: x * x * y, lambda x, y: np.array([2 * x * y, x * x]),
       'fig_interference.pdf', (6.7, 3.35), relief=0.62, levels=(0.1, 0.2))

figure([(0.40, 0.00, 0.00, r"midpoint, $\tau_b=0$"),
        (0.40, 0.25, 0.00, r"leading-order optimum, $\tau_b=\frac{5}{8}\delta_y$")],
       'S', lambda x, y: x * y, lambda x, y: np.array([y, x]),
       'fig_transition_offset.pdf', (5.2, 3.45), relief=0.62, levels=(0.2, 0.4))
