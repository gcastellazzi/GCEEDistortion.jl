"""Symbolic 12-parameter H20 obstruction and rank witnesses (no quadrature)."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gceealgebra.spatial import H20, H27, VARS, h, hourglass3d, MONOMIALS3D
from gceealgebra.obstruction import quotient_matrix


def analyze():
    vectors=[sp.symbols(prefix+'1:4') for prefix in ('a','b','c','d')]
    params=dict(zip(('xieta','etazeta','zetaxi','xietazeta'),vectors))
    fmap=hourglass3d(params)
    expressions=[f(fmap) for f in MONOMIALS3D.values()]
    reps,C=quotient_matrix(expressions,H20.basis,VARS)
    normalized=C.applyfunc(lambda x:sp.expand(4*x/h**2))
    eps=sp.Symbol('epsilon',positive=True)
    columns=[(eps,0,0),(0,eps,0),(0,0,eps),(eps,eps,eps)]
    witness=dict(zip(sum((list(v) for v in vectors),[]),sum((list(v) for v in columns),[])))
    ranks={}
    for label,remove in [('all_four',()),('three_bilinear',(3,)),('trilinear_only',(0,1,2)),('affine',(0,1,2,3))]:
        sub=witness.copy()
        for i in remove:sub.update({p:0 for p in vectors[i]})
        ranks[label]=normalized.subs(sub).rank()
    _,C27=quotient_matrix(expressions,H27.basis,VARS)
    assert C27.rows==0 and ranks==dict(all_four=6,three_bilinear=3,trilinear_only=1,affine=0)
    # Select the three squares and their products with the xyz family.
    xi,eta,zeta=VARS
    minor_modes=[xi**2*eta**2,eta**2*zeta**2,xi**2*zeta**2,
                 xi**2*eta**2*zeta,xi*eta**2*zeta**2,xi**2*eta*zeta**2]
    minor=normalized[[reps.index(q) for q in minor_modes],:].subs(witness)
    determinant=sp.factor(minor.det())
    assert abs(determinant/eps**12)==2
    # A small rational witness is an admissible perturbation of the cube.
    F=sp.Matrix(fmap).subs(witness).subs({eps:sp.Rational(1,20),h:2})
    derivative=F.jacobian(VARS)-sp.eye(3)
    from itertools import product
    bound=max(sum(abs(v) for v in derivative.subs(dict(zip(VARS,point)))[:,j])
              for point in product((-1,1),repeat=3) for j in range(3))
    assert bound<1
    return dict(channels=list(MONOMIALS3D),quotient_representatives=[str(q) for q in reps],
                C_normalized_by_4_over_h2=[[str(v) for v in normalized.row(i)] for i in range(normalized.rows)],
                rank_witnesses=ranks,witness='A=epsilon e1, B=epsilon e2, C=epsilon e3, D=epsilon (1,1,1)',
                normalized_minor_determinant=str(determinant),
                validity_derivative_one_norm_bound_at_epsilon_1_over_20=str(bound),H27_rank=0)

if __name__=='__main__':
    result=analyze();out=Path(__file__).resolve().parents[1]/'results'/'joint_obstruction.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if not k.startswith('C_normalized')},indent=2))
