import sympy as sp
from gceealgebra.elements import T5_S, xi, eta, Q4, ElementSpace
from gceealgebra.obstruction import quotient_obstruction, leading_obstruction
from gceealgebra.maps import MapFamily, h
from gceealgebra.design import is_reachable
from gceealgebra.covariance import predicted_leading_degree
from gceealgebra import FAMILIES, QUADRATIC
from gceealgebra.spatial import H20, H27, hourglass3d, obstruction3d, zeta


def test_edge_bubble_is_absorbed_as_a_combination():
    bubble = (1-xi**2)*(1-eta)/2
    assert quotient_obstruction(bubble,T5_S.basis) == {}
    assert quotient_obstruction(xi**2-xi**2*eta,T5_S.basis) == {}
    assert quotient_obstruction(xi**2,T5_S.basis) != {}


def test_enrichment_absorbs_coupled_obstruction():
    a=sp.Symbol('a')
    fam=MapFamily('coupled',h*(xi+a*(xi*eta+eta**2)),h*eta,(a,))
    assert is_reachable('x2',Q4,fam,[xi**2*eta+xi*eta**2],order=1)[0]


def test_rank_two_can_cancel_in_three_parameters():
    a,b,c=sp.symbols('a b c')
    B=sp.Matrix([[1,0,-1],[0,1,-1]])
    assert B.rank()==2 and B*sp.Matrix([1,1,1])==sp.zeros(2,1)
    assert sp.expand((a-c)**2+(b-c)**2).subs({a:c,b:c})==0


def test_selection_is_only_a_lower_bound():
    degree,_,_ = predicted_leading_degree('x2','y2',QUADRATIC,FAMILIES['hourglass'])
    assert degree == 0  # actual covariance starts at degree 2


def test_single_trilinear_family_is_genuinely_spatial():
    a=sp.Symbol('a')
    params={'xietazeta':(a,0,0)}
    fmap=hourglass3d(params)
    assert xi**2*eta**2*zeta**2 in obstruction3d('x2',H20,fmap,params,order=2)
    assert not obstruction3d('x2',H27,fmap,params,order=2)
