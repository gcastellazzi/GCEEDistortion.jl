"""Independent tensor/Voigt checks, patch tests, ranks and PDE convergence."""
import numpy as np
import pytest
from gceealgebra.elasticity import (Isotropic, stiffness, tensor_energy, gram_from_gradients,
                                  solve_elasticity, manufactured_elasticity, local_elastic_errors)
from gceealgebra.numerical import reference, geometry, structured_mesh, monomials


def distorted_coords(name):
    q=reference(name).nodes
    return (q+np.prod(q,axis=1)[:,None]*[.2,.2,.1])/2


@pytest.mark.parametrize('name',['H8','H20','H27'])
def test_stiffness_agrees_with_tensor_energy_and_has_six_rigid_modes(name):
    ref=reference(name);coords=distorted_coords(name);material=Isotropic()
    K,_,_,_=stiffness(ref,coords,material,7)
    _,dN,_,w,_=geometry(ref,coords,7)
    u=np.random.default_rng(4).normal(size=coords.shape)
    grad=np.einsum('qad,ai->qid',dN,u)
    energy,_,_=tensor_energy(grad,w,material)
    assert u.ravel()@K@u.ravel()==pytest.approx(energy,rel=2e-13)
    np.testing.assert_allclose(K,K.T,atol=1e-14)
    eigenvalues=np.linalg.eigvalsh(K)
    assert eigenvalues.min()>-1e-13
    assert np.count_nonzero(eigenvalues<1e-11)==6
    for i in range(3):
        translation=np.tile(np.eye(3)[i],(len(coords),1))
        rotation=np.cross(np.tile(np.eye(3)[i],(len(coords),1)),coords)
        np.testing.assert_allclose(K@translation.ravel(),0,atol=2e-14)
        np.testing.assert_allclose(K@rotation.ravel(),0,atol=2e-14)


@pytest.mark.parametrize('name',['H8','H20','H27'])
@pytest.mark.parametrize('kind',['affine','rigid'])
def test_elastic_patch_with_physical_linear_displacement(name,kind):
    mesh=structured_mesh(2,name,.12)
    summary,_,uh=solve_elasticity(mesh,kind=kind)
    exact=manufactured_elasticity(kind=kind).value(mesh.points)
    np.testing.assert_allclose(uh,exact,rtol=1e-11,atol=2e-16)
    assert summary['E_I']<1e-15 and summary['E_h']<1e-15
    assert summary['relative_algebraic_residual']<2e-12


@pytest.mark.parametrize('nu',[.3,.49])
@pytest.mark.parametrize('name',['H8','H20','H27'])
def test_quadratic_vector_gram_identity_and_h27_exact_solution(name,nu):
    summary,_,_=solve_elasticity(structured_mesh(2,name,.12),Isotropic(1,nu),kind='quadratic')
    if name=='H27':
        assert summary['E_I']<2e-15 and summary['E_h']<2e-14
    else:assert summary['I_I']==pytest.approx(1,rel=2e-12)
    assert summary['relative_algebraic_residual']<2e-12


def test_vector_gram_rank_three_for_single_trilinear_family():
    ref=reference('H20');coords=distorted_coords('H20');mat=Isotropic()
    _,dN,x,w,_=geometry(ref,coords,10)
    exponents=[(2,0,0),(0,2,0),(0,0,2),(1,1,0),(0,1,1),(1,0,1)]
    values,_=monomials(coords,exponents);_,dm=monomials(x,exponents)
    R=dm-np.einsum('qad,ak->qkd',dN,values)
    G=gram_from_gradients(R,w,mat)
    assert np.linalg.matrix_rank(G,tol=1e-12)==3
    assert np.linalg.eigvalsh(G).min()>-1e-14
    coeff=np.random.default_rng(3).normal(size=(6,3))
    energy,_,_=tensor_energy(np.einsum('qad,ai->qid',R,coeff),w,mat)
    assert coeff.ravel()@G@coeff.ravel()==pytest.approx(energy,rel=2e-13)
    coeff=np.zeros((6,3));coeff[0,0]=1;coeff[1,0]=-1
    assert abs(coeff.ravel()@G@coeff.ravel())<1e-17
    assert np.dot(coeff.ravel()**2,np.diag(G))>1e-4


@pytest.mark.parametrize('name',['H8','H20','H27'])
def test_elastic_manufactured_convergence_and_quadrature(name):
    a,_,_=solve_elasticity(structured_mesh(2,name,.12))
    b,_,_=solve_elasticity(structured_mesh(2,name,.12),order=9)
    c,_,_=solve_elasticity(structured_mesh(4,name,.12))
    for key in ['E_I','E_h','eta']:
        assert a[key]==pytest.approx(b[key],rel=3e-7,abs=1e-15)
    assert c['E_I']<a['E_I'] and c['E_h']<a['E_h']
    assert abs(c['I_I']-1)<.15
    assert c['relative_algebraic_residual']<1e-11


def test_manufactured_force_independent_stress_divergence():
    mat=Isotropic();field=manufactured_elasticity(mat)
    points=np.random.default_rng(7).uniform(.2,.8,(5,3));step=1e-5
    def stress(x):
        grad=field.gradient(x);eps=(grad+grad.swapaxes(1,2))/2
        return 2*mat.mu*eps+mat.lam*np.trace(eps,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    divergence=np.zeros((len(points),3))
    for j in range(3):
        shift=np.eye(3)[j]*step
        derivative=(-stress(points+2*shift)+8*stress(points+shift)-8*stress(points-shift)+stress(points-2*shift))/(12*step)
        divergence+=derivative[:,:,j]
    np.testing.assert_allclose(field.force(points),-divergence,rtol=1e-8,atol=1e-11)


def test_fast_controls_match_explicit_48_channel_gram():
    ref=reference('H20');coords=distorted_coords('H20');mat=Isotropic()
    field=manufactured_elasticity(mat,'quadratic')
    result=local_elastic_errors(ref,coords,field.value(coords),field,mat,9)
    _,dN,x,w,_=geometry(ref,coords,9)
    center=ref.evaluate(np.zeros((1,3)))[0][0]@coords
    values,_=monomials(coords-center,field.exponents)
    _,dm=monomials(x-center,field.exponents)
    G=gram_from_gradients(dm-np.einsum('qad,ak->qkd',dN,values),w,mat)
    coeff=field.coefficients(center)[0].ravel()
    full=float(coeff@G@coeff)
    diagonal=float(np.dot(coeff**2,np.diag(G)))
    blocks=sum(coeff[i::3]@G[i::3,i::3]@coeff[i::3] for i in range(3))
    assert result['eta2']==pytest.approx(full,rel=2e-12,abs=1e-23)
    assert result['eta_diagonal2']==pytest.approx(diagonal,rel=2e-12,abs=1e-23)
    assert result['eta_component_blocks2']==pytest.approx(blocks,rel=2e-12,abs=1e-23)
    assert abs(blocks-full)>1e-18
