"""Where should the distortion go?

A mesh transition imposes a geometric budget: a prescribed amount of
distortion has to be absorbed somewhere.  The usual choices are to load it on
the transition element itself, or to spread it uniformly.  Neither uses what is
known about the solution.

GCEE does.  For straight-sided Q8 under hourglass distortion of amplitude
delta (taken here along y, so delta_x = 0), the closed-form channels give the
geometry-induced part of the squared error as

    dtheta^2(delta) = (u_yy/2)^2 (16/45) h^4 delta^4
                    + (u_xyy/2)^2 (448/1260) h^6 delta^2
                    + (u_yyy/6)^2 (105/420) h^6 delta^2 ,

so the leading cost is weighted by the THIRD derivatives of the field.  An
element where u_xyy and u_yyy are small can absorb distortion cheaply; one
where they are large cannot.  That is the whole criterion.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.optimize import minimize

# ------------------------------------------------- GCEE cost, closed form
def dtheta2(h, d, uyy, uxyy, uyyy):
    """Geometry-induced part of the squared H1 error, Q8, hourglass along y."""
    quad = (uyy / 2) ** 2 * (16 / 45) * h ** 4 * d ** 4
    cub = ((uxyy / 2) ** 2 * (448 / 1260) + (uyyy / 6) ** 2 * (105 / 420)) * h ** 6 * d ** 2
    return quad + cub

# ------------------------------------------------- direct check by quadrature
GP, GW = np.polynomial.legendre.leggauss(8)
XI, ET = np.meshgrid(GP, GP)
W = np.outer(GW, GW).ravel(); XI, ET = XI.ravel(), ET.ravel()
CORN = [(-1,-1),(1,-1),(1,1),(-1,1)]; MIDS = [(0,-1),(1,0),(0,1),(-1,0)]

def q8(xi, eta):
    N, dx, de = [], [], []
    for sx, sy in CORN:
        N.append(0.25*(1+sx*xi)*(1+sy*eta)*(sx*xi+sy*eta-1))
        dx.append(0.25*sx*(1+sy*eta)*(2*sx*xi+sy*eta))
        de.append(0.25*sy*(1+sx*xi)*(sx*xi+2*sy*eta))
    for sx, sy in MIDS:
        if sx == 0:
            N.append(0.5*(1-xi**2)*(1+sy*eta)); dx.append(-xi*(1+sy*eta)); de.append(0.5*sy*(1-xi**2))
        else:
            N.append(0.5*(1-eta**2)*(1+sx*xi)); dx.append(0.5*sx*(1-eta**2)); de.append(-eta*(1+sx*xi))
    return np.array(N), np.array([dx, de])

def element_nodes(xc, h, d):
    xy = np.zeros((8,2))
    for a,(x,e) in enumerate(CORN+MIDS):
        xy[a,0] = xc[0] + h/2*x
        xy[a,1] = xc[1] + h/2*(e + d*x*e)
    return xy

def elem_error2(xy, u, gu):
    ue = np.array([u(xy[a,0], xy[a,1]) for a in range(8)])
    acc = 0.0
    for xi, eta, w in zip(XI, ET, W):
        N, dN = q8(xi, eta); J = dN @ xy
        g = np.linalg.solve(J, dN) @ ue
        x, y = N @ xy[:,0], N @ xy[:,1]
        e = np.array(gu(x,y)) - g
        acc += (e @ e) * np.linalg.det(J) * w
    return acc

# ------------------------------------------------- the field
# A localized feature: the solution is strongly curved near x0 and almost flat
# elsewhere.  The far elements can absorb distortion for almost nothing.
X0, Wd = 2.0, 1.2
g   = lambda x: np.exp(-((x - X0) / Wd) ** 2)
gp_ = lambda x: -2 * (x - X0) / Wd ** 2 * g(x)
u   = lambda x, y: g(x) * y ** 3 / 6
gu  = lambda x, y: (gp_(x) * y ** 3 / 6, g(x) * y ** 2 / 2)
UYY  = lambda x, y: g(x) * y
UXYY = lambda x, y: gp_(x) * y
UYYY = lambda x, y: g(x)

n, L, H = 8, 8.0, 1.0
h = L / n
DMAX = 0.40                      # stay inside the admissible range |delta| < 1
centres = [((i + 0.5) * h, H / 2) for i in range(n)]
BUDGET = 1.6                     # four elements at the bound would exhaust it

coef = [(UYY(*c), UXYY(*c), UYYY(*c)) for c in centres]
cost = lambda ds: sum(dtheta2(h, d, *c) for d, c in zip(ds, coef))

def quad_weight(c):
    """Coefficient of delta^2: what a small distortion costs here."""
    _, uxyy, uyyy = c
    return ((uxyy / 2) ** 2 * (448 / 1260) + (uyyy / 6) ** 2 * (105 / 420)) * h ** 6

print("=" * 90)
print(f"budget {BUDGET} da distribuire su {n} elementi di lato {h}, con |delta| <= {DMAX}")
print("il campo e' curvo attorno a x =", X0, "e quasi piatto altrove")
print("=" * 90)
print(f"{'elem':>5} {'x':>6} {'u_yyy':>9} {'u_xyy':>9} {'peso di delta^2':>17}")
for i, (c, cf) in enumerate(zip(centres, coef)):
    print(f"{i+1:5d} {c[0]:6.2f} {cf[2]:9.4f} {cf[1]:9.4f} {quad_weight(cf):17.5e}")

uniform = np.full(n, BUDGET / n)
cons = ({'type': 'eq', 'fun': lambda d: np.sum(d) - BUDGET},)
best, bx = np.inf, None
for s_ in range(10):
    x0 = np.random.default_rng(s_).dirichlet(np.ones(n)) * BUDGET
    x0 = np.clip(x0, 0, DMAX); x0 *= BUDGET / x0.sum()
    r = minimize(cost, np.clip(x0, 0, DMAX), bounds=[(0, DMAX)] * n,
                 constraints=cons, method='SLSQP',
                 options={'maxiter': 800, 'ftol': 1e-15})
    if r.success and r.fun < best:
        best, bx = r.fun, r.x

# worst admissible: fill the most expensive elements up to the bound
order = np.argsort([-quad_weight(c) for c in coef])
worst = np.zeros(n); rem = BUDGET
for i in order:
    take = min(DMAX, rem); worst[i] = take; rem -= take
    if rem <= 1e-12: break

print()
print(f"{'strategia':<30} {'GCEE':>14} {'vs uniforme':>12}")
for tag, ds in [("uniforme", uniform), ("ottimo GCEE", bx), ("peggiore ammissibile", worst)]:
    print(f"{tag:<30} {cost(ds):14.5e} {cost(ds)/cost(uniform):11.3f}")
print()
print("  delta uniforme: " + "  ".join(f"{v:.2f}" for v in uniform))
print("  delta ottimi  : " + "  ".join(f"{v:.2f}" for v in bx))
print("  delta peggiori: " + "  ".join(f"{v:.2f}" for v in worst))

def true_increment(ds):
    return sum(elem_error2(element_nodes(c, h, d), u, gu)
               - elem_error2(element_nodes(c, h, 0.0), u, gu)
               for c, d in zip(centres, ds))

print()
print("verifica per quadratura diretta (incremento sulla mesh indistorta)")
for tag, ds in [("uniforme", uniform), ("ottimo GCEE", bx), ("peggiore ammissibile", worst)]:
    t = true_increment(ds)
    print(f"  {tag:<28} {t:14.5e}   GCEE/vero = {cost(ds)/t:6.3f}")
