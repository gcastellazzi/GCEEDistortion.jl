"""Transition layer against uniform refinement.

A coarse region must be joined to a fine one.  Two ways: put a layer of
transition elements in between, or refine.  The obstruction analysis says the
transition element is deficient in one direction; this measures what that
costs, using the best-approximation error of an exactly quadratic field so
that the comparison is free of any Taylor remainder.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

GP, GW = np.polynomial.legendre.leggauss(8)
XI, ET = np.meshgrid(GP, GP)
W = np.outer(GW, GW).ravel()
XI, ET = XI.ravel(), ET.ravel()


def q1(xi, eta):
    N = 0.25 * np.array([(1-xi)*(1-eta), (1+xi)*(1-eta),
                         (1+xi)*(1+eta), (1-xi)*(1+eta)])
    dN = 0.25 * np.array([[-(1-eta), (1-eta), (1+eta), -(1+eta)],
                          [-(1-xi), -(1+xi), (1+xi),  (1-xi)]])
    return N, dN


def grads(space, xi, eta):
    dx = [0.0, 1.0, 0.0, eta]
    de = [0.0, 0.0, 1.0, xi]
    for e in space:                       # edge bubbles
        if e == 'S':
            dx.append(-xi*(1-eta));      de.append(-0.5*(1-xi**2))
        elif e == 'N':
            dx.append(-xi*(1+eta));      de.append( 0.5*(1-xi**2))
        elif e == 'E':
            dx.append( 0.5*(1-eta**2));  de.append(-eta*(1+xi))
        elif e == 'W':
            dx.append(-0.5*(1-eta**2));  de.append(-eta*(1-xi))
    return np.array([dx, de])


# exact quadratic field, as in the MacNeal test (pure bending)
NU, C = 0.3, 1.0
def field_grad(x, y):
    return np.array([[-C*y, -C*x], [C*x, C*NU*y]])


def best_approx_error2(xn, yn, space):
    nb = 4 + len(space)
    K = np.zeros((nb, nb)); F = np.zeros((nb, 2)); S = np.zeros((2, 2))
    for xi, eta, w in zip(XI, ET, W):
        N, dN = q1(xi, eta)
        J = dN @ np.column_stack([xn, yn]); dJ = np.linalg.det(J)
        x, y = N @ xn, N @ yn
        gb = np.linalg.solve(J, grads(space, xi, eta)).T
        gu = field_grad(x, y)
        K += w*dJ*(gb @ gb.T); F += w*dJ*(gb @ gu.T); S += w*dJ*(gu @ gu.T)
    c = np.linalg.pinv(K) @ F
    return np.trace(S - F.T @ c)


def rect(x0, x1, y0, y1):
    return (np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]))


def patch_transition(L=2.0, H=1.0):
    """Coarse element on the left, two fine ones on the right; the coarse one
    carries a midside node on the shared (east) edge."""
    els = [(rect(0, L/2, 0, H), ['E']),
           (rect(L/2, L, 0, H/2), []),
           (rect(L/2, L, H/2, H), [])]
    return els


def patch_refined(L=2.0, H=1.0):
    """Uniform refinement of the same patch: four plain bilinear elements."""
    return [(rect(0, L/2, 0, H/2), []), (rect(0, L/2, H/2, H), []),
            (rect(L/2, L, 0, H/2), []), (rect(L/2, L, H/2, H), [])]


def patch_coarse(L=2.0, H=1.0):
    return [(rect(0, L/2, 0, H), []), (rect(L/2, L, 0, H), [])]


def total(els):
    return np.sqrt(sum(best_approx_error2(xn, yn, sp_) for (xn, yn), sp_ in els))


def ndof(els):
    """Crude count: 4 corners shared + one per bubble, per element."""
    return sum(len(sp_) for _, sp_ in els)


print("=" * 78)
print("errore di miglior approssimazione su una patch 2x1, campo quadratico esatto")
print("=" * 78)
cases = [("grossolana (2 Q4)", patch_coarse()),
         ("transizione (1 Q4+nodo E, 2 Q4)", patch_transition()),
         ("raffinata (4 Q4)", patch_refined())]
base = None
for name, els in cases:
    e = total(els)
    if base is None:
        base = e
    print(f"  {name:34s} elementi={len(els)}  bolle={ndof(els)}  "
          f"errore={e:.6f}   rapporto={e/base:.3f}")

print()
print("=" * 78)
print("la stessa patch, con il nodo di transizione sul lato opposto (W) o su")
print("entrambi: quello che l'analisi dell'ostruzione prevede essere decisivo")
print("=" * 78)
for tag, sp_ in [("nessuna bolla", []), ("solo E", ['E']), ("solo W", ['W']),
                 ("E e W (opposti)", ['E', 'W']), ("E e S (adiacenti)", ['E', 'S'])]:
    els = [(rect(0, 1.0, 0, 1.0), sp_)]
    print(f"  singolo elemento, {tag:20s} errore={total(els):.6f}")

# ---------------------------------------------------------------------------
# Controlled test: the obstruction analysis says which channels an arrangement
# can repair.  Whether that helps depends on which channels the field excites.
print()
print("=" * 78)
print("prova controllata: si scambia il peso dei canali nel campo")
print("campo  v = (a/2) x^2 + (b/2) y^2,  u = -xy")
print("=" * 78)

def make_field(a, b):
    def fg(x, y):
        return np.array([[-C*y, -C*x], [a*x, b*y]])
    return fg

import builtins
orig = field_grad
for tag, (a, b) in [("x^2 dominante  (a=1.0, b=0.3)", (1.0, 0.3)),
                    ("simmetrico     (a=1.0, b=1.0)", (1.0, 1.0)),
                    ("y^2 dominante  (a=0.3, b=1.0)", (0.3, 1.0))]:
    globals()['field_grad'] = make_field(a, b)
    res = {}
    for name, sp_ in [("nessuna", []), ("S+N (fissa x^2)", ['S', 'N']),
                      ("E+W (fissa y^2)", ['E', 'W']),
                      ("E+S (adiacenti)", ['E', 'S'])]:
        res[name] = total([(rect(0, 1.0, 0, 1.0), sp_)])
    base = res["nessuna"]
    print(f"\n  {tag}")
    for name, e in res.items():
        print(f"    {name:18s} errore={e:.6f}   riduzione={100*(1-e/base):5.1f}%")
globals()['field_grad'] = orig
