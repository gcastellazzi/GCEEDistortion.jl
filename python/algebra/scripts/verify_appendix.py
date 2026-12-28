"""Check every expression of Supplementary Section S1 against the symbolic engine.

    python scripts/verify_appendix.py
"""
import os
import sys

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, PKG)

import sympy as sp                                                    # noqa: E402
from gceealgebra.elements import SPACES                               # noqa: E402
from gceealgebra.maps import CURVED_S8                                # noqa: E402
from gceealgebra.symmetry import (REFLECT_ETA, REFLECT_XI,            # noqa: E402
                                  check_family_action, check_gram_equivariance,
                                  param_substitution, space_is_invariant)

NAMES = ['xy', 'y2', 'x3', 'x2y', 'xy2', 'y3']
S8 = SPACES['S8']
ok = True

for sym, expected_eps in ((REFLECT_XI, [-1, 1, -1, 1, -1, 1]),
                          (REFLECT_ETA, [-1, 1, 1, -1, 1, -1])):
    print('--', sym.name)
    compatible = check_family_action(CURVED_S8, sym)
    invariant = space_is_invariant(S8, sym)
    gamma = param_substitution(CURVED_S8, sym)
    M = sym.monomial_matrix(NAMES)
    eps = [M[i, i] for i in range(6)]
    equi, G, _, _ = check_gram_equivariance(NAMES, S8, CURVED_S8, sym, order=2)
    offdiag = all(M[i, j] == 0 for i in range(6) for j in range(6) if i != j)
    print('   family compatible      :', compatible)
    print('   Q8 invariant           :', invariant)
    print('   gamma                  :', gamma)
    print('   eps (expected %s): %s' % (expected_eps, eps))
    print('   M diagonal             :', offdiag)
    print('   G(gamma(p)) = M G M^T  :', equi)
    ok &= bool(compatible and invariant and equi and offdiag and eps == expected_eps)
    if sym is REFLECT_XI:
        anti = [(i, j) for i in range(6) for j in range(i, 6) if eps[i] * eps[j] == -1]
        bad = [(NAMES[i], NAMES[j]) for i, j in anti if sp.simplify(G[i, j]) != 0]
        nz = [(i, j) for i in range(6) for j in range(i, 6) if sp.simplify(G[i, j]) != 0]
        print('   anti-invariant entries : %d (paper says 9), nonzero among them: %s'
              % (len(anti), bad or 'none'))
        print('   nonzero entries        : %d (paper says 12)' % len(nz))
        ok &= (len(anti) == 9 and not bad and len(nz) == 12)
        print('\n   Table A.1, the twelve surviving entries:')
        for i, j in nz:
            print('     %-8s %s' % ('%s,%s' % (NAMES[i], NAMES[j]),
                                    sp.factor(sp.expand(sp.simplify(G[i, j])))))

print('\nSection S1 verified:', ok)
sys.exit(0 if ok else 1)
