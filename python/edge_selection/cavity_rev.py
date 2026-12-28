"""O-grid of the spherical cavity in the numbering of hier.py, and the path to the shared modules.

cavity_mesh(n) returns the vertices, the hexahedra in the vertex order of hier.REF3, a flag per vertex (1 on the
cavity, 2 on the cube, 0 inside) and the level of each vertex. The mesh and the twist are those of
../fead_verification/cavity_tables.py; the exact field comes from ../hexalab/fields.py.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ('fead_verification', 'hexalab'):
    sys.path.append(os.path.join(_HERE, '..', _p))
import cavity_tables as ct  # noqa: E402

# ct orders the vertices of a cell as product((-1, 1), repeat=3); hier.REF3 runs counterclockwise on each face
_ORDER = [0, 4, 6, 2, 1, 5, 7, 3]
_INVERSE = np.argsort(_ORDER)
_S = 1e-3
LOADS = {name: _S * ct.LOADS[key] for name, key in
         (('axis', 'axis'), ('edge', 'edge'), ('corner', 'corner'), ('hydrostatic', 'hydro'), ('shear', 'shear'))}


def cavity_mesh(n, grade=1.0):
    X, C, level = ct.ogrid(n, grade)
    return X, C[:, _ORDER], np.where(level == 0, 1, np.where(level == n, 2, 0)), level


def twist(V, H, flag, degrees):
    """cavity vertices rotated about the x axis, cube held, interior relaxed on the edge graph"""
    level = np.where(flag == 1, 0, np.where(flag == 2, 2, 1))
    return ct.twist(V, H[:, _INVERSE], level, 2, degrees)
