"""Exact quotient kernels, covariance cancellation and independent metrics."""
import numpy as np
import pytest
import sympy as sp
from gceealgebra.obstruction import quotient_matrix
from gceealgebra.elements import T5_S, Q4, xi, eta
from gceealgebra.spatial import H20, H27, zeta
from gceealgebra.numerical import reference, geometry, monomials
from gceealgebra.quality import jacobian_quality, sampled_quality


def test_joint_transition_kernel_reduces_whole_bubble():
    _, C = quotient_matrix([xi**2, xi**2*eta], T5_S.basis)
    assert C.rank() == 1
    assert C*sp.Matrix([1,-1]) == sp.zeros(C.rows,1)
    assert C[:,0] != sp.zeros(C.rows,1)


def test_parameter_kernel_and_field_kernel_are_different():
    a,b,c=sp.symbols('a b c')
    _, C=quotient_matrix([(a-c)*xi**2+(b-c)*eta**2],Q4.basis)
    B=C.jacobian([a,b,c])
    assert B.rank()==2 and B*sp.ones(3,1)==sp.zeros(2,1)
    assert C.rank()==1  # a single channel, not two field constraints


def test_spatial_joint_quotient_and_exact_cancellation_loci():
    a,b,c=sp.symbols('a b c')
    q=xi*eta*zeta
    x,y,z=[(v+p*q)/2 for v,p in zip((xi,eta,zeta),(a,b,c))]
    fields=[x*x,y*y,z*z,x*y,y*z,z*x]
    reps,C=quotient_matrix(fields,H20.basis,(xi,eta,zeta))
    assert reps==(q*q,) and C==sp.Matrix([[a*a,b*b,c*c,a*b,b*c,c*a]])/4
    assert C.rank()==1
    assert sp.factor((C*sp.Matrix([1,-1,0,0,0,0]))[0])==(a-b)*(a+b)/4
    reps,C27=quotient_matrix(fields,H27.basis,(xi,eta,zeta))
    assert reps==() and C27.shape==(0,6)
    phi=q*q-xi**2-eta**2-zeta**2+2
    energy=sum(sp.diff(phi,v)**2 for v in (xi,eta,zeta))/32
    assert sp.integrate(energy,(xi,-1,1),(eta,-1,1),(zeta,-1,1))==sp.Rational(184,225)


def test_full_metric_rank_one_and_independent_field_error():
    p=np.array([.2,.2,.1]);ref=reference('H20')
    coords=(ref.nodes+np.prod(ref.nodes,axis=1)[:,None]*p)/2
    _,B,x,w,_=geometry(ref,coords,12)
    exps=[(2,0,0),(0,2,0),(0,0,2),(1,1,0),(0,1,1),(1,0,1)]
    nodal,_=monomials(coords,exps);_,dm=monomials(x,exps)
    R=dm-np.einsum('qad,ak->qkd',B,nodal)
    G=np.einsum('q,qid,qjd->ij',w,R,R)
    a,b,c=p;v=np.array([a*a,b*b,c*c,a*b,b*c,c*a])
    np.testing.assert_allclose(G,G[0,0]/a**4*np.outer(v,v),rtol=1e-12,atol=2e-16)
    assert np.linalg.matrix_rank(G,tol=1e-13)==1
    error={}
    for sign in (-1,1):
        grad=np.column_stack((2*x[:,0],sign*2*x[:,1],np.zeros(len(x))))
        values=coords[:,0]**2+sign*coords[:,1]**2
        residual=grad-np.einsum('qad,a->qd',B,values)
        error[sign]=np.einsum('q,qd,qd->',w,residual,residual)
    assert error[-1]<1e-27
    assert error[1]==pytest.approx(4*G[0,0],rel=1e-12)
    assert G[0,0]+G[1,1]==pytest.approx(error[1]/2,rel=1e-12)


def test_quality_known_boxes_and_rigid_scale_invariance():
    J=np.diag([8.,1.,1.]);sj,icn=jacobian_quality(J)
    assert sj==pytest.approx(1.)
    assert icn==pytest.approx(3/np.sqrt(66*(2+1/64)))
    Q=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    np.testing.assert_allclose(jacobian_quality(7*Q@J),[sj,icn],rtol=1e-14)
    with pytest.raises(ValueError):jacobian_quality(np.diag([-1.,1.,1.]))


def test_metrics_identical_across_spaces_on_same_map():
    metrics=[]
    for name in ('H8','H20','H27'):
        ref=reference(name);p=ref.nodes
        coords=(p+np.prod(p,axis=1)[:,None]*np.array([.2,.2,.1]))/2
        metrics.append(sampled_quality(ref,coords,9))
    for m in metrics[1:]:
        np.testing.assert_allclose(list(m.values()),list(metrics[0].values()),atol=5e-15)


def test_generic_spatial_rank_has_an_admissible_witness():
    from scripts.run_joint_obstruction import analyze
    result=analyze()
    assert result['rank_witnesses']==dict(all_four=6,three_bilinear=3,trilinear_only=1,affine=0)
    assert result['validity_derivative_one_norm_bound_at_epsilon_1_over_20']=='1/4'
