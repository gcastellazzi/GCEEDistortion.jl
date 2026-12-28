"""Make the midside-node markers of mesh_*.tex readable (folder given as argument).

The mesh exporter writes each equipped-edge marker as a 0.01 x 0.01 square, which
at the figure's scale is about 1.3pt and nearly invisible. This rewrites every such
marker as a square of fixed half-size HALF centred on the same point, with a thin
white outline so that it separates from the blue mesh lines underneath.

Idempotent: it recomputes the centre each time, so re-running it does not keep
growing the markers. Run it again after the mesh files are regenerated.
"""
import os
import re
import sys

HALF = 0.011          # tikz units; at scale 4.6 this is about 2.9pt
FILES = ('mesh_regular.tex', 'mesh_distorted.tex')

PAT = re.compile(
    r'\\(?:fill|filldraw)\[red!75!black[^\]]*\]\s*'
    r'\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)\s*rectangle\s*'
    r'\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)\s*;')


def fix(text):
    def one(m):
        x0, y0, x1, y1 = (float(v) for v in m.groups())
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        return (r'\filldraw[red!75!black,draw=white,line width=0.3pt] '
                '(%.7f,%.7f) rectangle (%.7f,%.7f);'
                % (cx - HALF, cy - HALF, cx + HALF, cy + HALF))
    return PAT.subn(one, text)


for name in FILES:
    path = os.path.join(sys.argv[1] if len(sys.argv) > 1 else '.', name)
    with open(path) as fh:
        text = fh.read()
    out, n = fix(text)
    with open(path, 'w') as fh:
        fh.write(out)
    print('%s: %d markers resized to %.3f' % (name, n, 2 * HALF))
