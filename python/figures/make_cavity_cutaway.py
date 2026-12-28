"""Axonometric half-section of the spherical-cavity O-grid.

Writes cavity_cutaway.tex in the folder given as argument: one tikzpicture with three panels (g = 1, 2, 3).
The half y <= 0 is drawn as a solid mesh (its cube faces, its cavity facets and the
faces on the cut plane); the removed half y >= 0 is reduced to the outer profile of
the domain. Pure standard library, so it runs anywhere; the geometry is the map
x(p,s) of the paper, the one of cavity_tables.ogrid.
"""
import math, os, sys

A, L = 0.4, 1.0
N = 8
GRADES = (1.0, 2.0, 3.0)
AZ, EL = math.radians(40.0), math.radians(22.0)
PANEL_W = 4.28           # cm per panel
GAP = 0.30


def point(axis, sign, u, v, s, grade):
    idx = [i for i in range(3) if i != axis]
    p = [0.0, 0.0, 0.0]
    p[axis] = sign
    p[idx[0]] = math.tan(u * math.pi / 4)
    p[idx[1]] = math.tan(v * math.pi / 4)
    nrm = math.sqrt(sum(c * c for c in p))
    t = s ** grade
    return tuple((1 - t) * A * p[k] / nrm + t * L * p[k] for k in range(3))


# orthographic axonometric frame
vx, vy, vz = math.cos(EL) * math.cos(AZ), math.cos(EL) * math.sin(AZ), math.sin(EL)
rx, ry = -vy, vx
rn = math.hypot(rx, ry)
rx, ry, rz = rx / rn, ry / rn, 0.0
ux = vy * rz - vz * ry
uy = vz * rx - vx * rz
uz = vx * ry - vy * rx


def proj(P):
    return (P[0] * rx + P[1] * ry + P[2] * rz, P[0] * ux + P[1] * uy + P[2] * uz)


def depth(P):
    return P[0] * vx + P[1] * vy + P[2] * vz


# light a little above and to the left of the camera
LX, LY, LZ = vx - 0.25 * rx + 0.30 * ux, vy - 0.25 * ry + 0.30 * uy, vz + 0.30 * uz
_ln = math.sqrt(LX * LX + LY * LY + LZ * LZ)
LX, LY, LZ = LX / _ln, LY / _ln, LZ / _ln

BASE = {'cube': (236, 236, 236), 'cut': (229, 236, 247), 'cav': (245, 214, 209)}


def shade(style, q, axis, sign):
    """Lambert factor from the outward normal of the material.

    The section plane is tinted flat, as a cut surface; the cavity is kept
    darker than everything around it, so that it reads as a recess.
    """
    if style == 'cut':
        return 1.0
    if style == 'cube':
        n = [0.0, 0.0, 0.0]
        n[axis] = float(sign)
        lo, hi = 0.56, 0.44
    else:                                   # cavity: the solid faces inward
        c = [sum(p[k] for p in q) / 4.0 for k in range(3)]
        r = math.sqrt(sum(t * t for t in c))
        n = [-c[k] / r for k in range(3)]
        lo, hi = 0.52, 0.30
    d = n[0] * LX + n[1] * LY + n[2] * LZ
    return lo + hi * max(0.0, d)


def rgb(style, f):
    r, g, b = BASE[style]
    return "{rgb,255:red,%d;green,%d;blue,%d}" % (round(r * f), round(g * f), round(b * f))


def kept(axis, sign, u0, u1, v0, v1):
    """Cells of the half y <= 0. y is index 1."""
    if axis == 1:
        return sign < 0
    if axis == 0:          # idx = (1, 2): u drives y
        return u1 <= 1e-12
    return v1 <= 1e-12     # axis == 2, idx = (0, 1): v drives y


def faces(grade, n=N):
    """(style, [4 points]) for every exterior face of the kept half."""
    out = []
    g = [-1.0 + 2.0 * i / n for i in range(n + 1)]
    sl = [i / n for i in range(n + 1)]
    for axis in (0, 1, 2):
        for sign in (-1, 1):
            P = lambda u, v, s: point(axis, sign, u, v, s, grade)
            for i in range(n):
                for j in range(n):
                    u0, u1, v0, v1 = g[i], g[i + 1], g[j], g[j + 1]
                    if not kept(axis, sign, u0, u1, v0, v1):
                        continue
                    # outer cube face (s = 1) and cavity facet (s = 0)
                    for s, st in ((1.0, 'cube'), (0.0, 'cav')):
                        q = [P(u0, v0, s), P(u1, v0, s), P(u1, v1, s), P(u0, v1, s)]
                        out.append((st, q, shade(st, q, axis, sign)))
                    # faces on the cut plane y = 0
                    on_cut = (axis == 0 and abs(u1) < 1e-12) or (axis == 2 and abs(v1) < 1e-12)
                    if not on_cut:
                        continue
                    for k in range(n):
                        s0, s1 = sl[k], sl[k + 1]
                        if axis == 0:
                            q = [P(u1, v0, s0), P(u1, v1, s0), P(u1, v1, s1), P(u1, v0, s1)]
                        else:
                            q = [P(u0, v1, s0), P(u1, v1, s0), P(u1, v1, s1), P(u0, v1, s1)]
                        out.append(('cut', q, shade('cut', q, axis, sign)))
    return out


PROFILE = []            # outer profile of the removed half y >= 0
for sx in (-1, 1):
    for sz in (-1, 1):
        PROFILE.append(((sx * L, 0.0, sz * L), (sx * L, L, sz * L)))
for y in (0.0, L):
    sq = [(-L, y, -L), (L, y, -L), (L, y, L), (-L, y, L)]
    PROFILE += [(sq[k], sq[(k + 1) % 4]) for k in range(4)]

# common scaling over the three panels
allpts = [p for gr in GRADES for f in faces(gr) for p in f[1]]
allpts += [p for e in PROFILE for p in e]
xs = [proj(p)[0] for p in allpts]
ys = [proj(p)[1] for p in allpts]
scale = PANEL_W / (max(xs) - min(xs))
cx, cy = 0.5 * (max(xs) + min(xs)), 0.5 * (max(ys) + min(ys))
H = (max(ys) - min(ys)) * scale


def xy(P, dx):
    a, b = proj(P)
    return (dx + (a - cx) * scale, (b - cy) * scale)


lines = [
    "% Generated by figures/make_cavity_cutaway.py -- do not edit by hand.",
    "\\begin{tikzpicture}[font=\\footnotesize,",
    "  cube/.style={draw=black!52, line width=0.18pt},",
    "  cut/.style={draw=blue!55!black, line width=0.18pt},",
    "  cav/.style={draw=red!55!black, line width=0.18pt},",
    "  prof/.style={draw=black!42, line width=0.35pt, dash pattern=on 2.2pt off 1.4pt}]",
]
for idx, gr in enumerate(GRADES):
    dx = idx * (PANEL_W + GAP)
    fl = faces(gr)
    fl.sort(key=lambda f: sum(depth(p) for p in f[1]) / 4.0)
    lines.append("%% g = %g" % gr)
    for st, q, sh in fl:
        pts = "--".join("(%.3f,%.3f)" % xy(p, dx) for p in q)
        lines.append("\\filldraw[%s,fill=%s] %s--cycle;" % (st, rgb(st, sh), pts))
    for a, b in PROFILE:
        lines.append("\\draw[prof] (%.3f,%.3f)--(%.3f,%.3f);"
                     % (xy(a, dx) + xy(b, dx)))
    lines.append("\\node at (%.3f,%.3f) {$g=%.0f$};" % (dx, -0.60 * H, gr))
lines.append("\\end{tikzpicture}")

dest = os.path.join(sys.argv[1] if len(sys.argv) > 1 else '.',
                    'cavity_cutaway.tex')
with open(dest, 'w') as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote %s (%d faces per panel)" % (os.path.normpath(dest), len(faces(1.0))))
