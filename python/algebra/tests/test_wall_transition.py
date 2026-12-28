"""Trace conformity, straight geometry, exact energy and distortion validity."""
import numpy as np
import pytest
from gceealgebra.wall_transition import wall_reference,wall_mesh,wall_map
from gceealgebra.numerical import reference,geometry
from gceealgebra.elasticity import solve_elasticity,stiffness,Isotropic


@pytest.mark.parametrize('edges',['','S','N','SN'])
def test_nodal_partition_linear_reproduction_and_six_rigid_modes(edges):
    ref=wall_reference(edges)
    np.testing.assert_allclose(ref.evaluate(ref.nodes)[0],np.eye(len(ref.nodes)),atol=1e-15)
    p=np.random.default_rng(17).uniform(-1,1,(39,3));N,D=ref.evaluate(p)
    np.testing.assert_allclose(N.sum(axis=1),1,atol=1e-15)
    np.testing.assert_allclose(D.sum(axis=1),0,atol=1e-15)
    np.testing.assert_allclose(N@ref.nodes,p,atol=1e-15)
    coords=ref.nodes.copy();coords[:,0]+=.2*coords[:,0]*coords[:,1]+.3*coords[:,1]
    K,*_=stiffness(ref,coords,Isotropic(),6)
    ev=np.linalg.eigvalsh(K)
    assert ev.min()>-1e-12
    assert np.count_nonzero(ev<1e-11)==6


@pytest.mark.parametrize('edge,sign',[('S',-1),('N',1)])
def test_coarse_face_matches_both_fine_faces_at_arbitrary_points(edge,sign):
    coarse=wall_reference(edge);fine=wall_reference('')
    rng=np.random.default_rng(42)
    values=rng.normal(size=(len(coarse.nodes),3))
    for lo in (-1,0):
        p=rng.uniform(-1,1,(31,3));p[:,1]=sign
        p[:,0]=(p[:,0]+1)/2+lo
        coarse_trace=coarse.evaluate(p)[0]@values
        fine_nodes=fine.nodes.copy();fine_nodes[:,0]=(fine_nodes[:,0]+1)/2+lo
        fine_nodes[:,1]=sign
        fine_values=coarse.evaluate(fine_nodes)[0]@values
        q=p.copy();q[:,0]=2*(p[:,0]-lo)-1
        np.testing.assert_allclose(fine.evaluate(q)[0]@fine_values,coarse_trace,atol=1e-14)


def test_domain_fixed_and_corner_determinants_certify_straight_extrusion():
    a=wall_mesh(distortion=0);b=wall_mesh(distortion=.98)
    outside=np.any(np.abs(a.logical_points[:,:2]-[.5,1])>=np.array([.5,.5])-1e-12,axis=1)
    # Front/back nodes may slide in their fixed planar surfaces.
    np.testing.assert_allclose(a.points[outside],b.points[outside],atol=1e-14)
    for name,conn in b.elements:
        ref=reference(name);N,D=ref.evaluate(wall_reference('').nodes)
        J=np.einsum('qad,ae->qed',D,b.points[conn])
        assert np.linalg.det(J).min()>0
        # Geometry stays bilinear x affine z, even with transition functions.
        corners=b.points[conn[:8]]
        reconstructed=wall_reference('').evaluate(ref.nodes)[0]@corners
        np.testing.assert_allclose(reconstructed,b.points[conn],atol=1e-14)
    with pytest.raises(ValueError):wall_mesh(distortion=1)


@pytest.mark.parametrize('kind',['affine','rigid','wall_x','wall_y'])
def test_patch_and_quadratic_gram(kind):
    r,_,_=solve_elasticity(wall_mesh(distortion=.85),kind=kind,order=7)
    if kind in ('affine','rigid'):
        assert r['E_I']<1e-15 and r['E_h']<1e-14
    else:
        assert r['I_I']==pytest.approx(1,rel=1e-11)
    assert r['relative_algebraic_residual']<1e-11


def test_quadrature_near_degeneracy():
    mesh=wall_mesh(distortion=.98)
    a,_,_=solve_elasticity(mesh,kind='wall_x',order=10)
    b,_,_=solve_elasticity(mesh,kind='wall_x',order=16)
    assert a['E_h']==pytest.approx(b['E_h'],rel=2e-4)
    assert a['E_I']==pytest.approx(b['E_I'],rel=2e-4)


@pytest.mark.parametrize('delta,rank',[(0,12),(.15,9),(.5,12)])
def test_transition_quadratic_rank_drop_at_affine_cancellation(delta,rank):
    from itertools import product
    from gceealgebra.numerical import monomials
    from gceealgebra.elasticity import gram_from_gradients
    mesh=wall_mesh(distortion=delta)
    for name,conn in mesh.elements:
        logical=mesh.logical_points[conn]
        if np.allclose(logical.min(axis=0),[0,1,0]) and np.allclose(logical.max(axis=0),[.5,1.5,.15]):
            ref=reference(name);coords=mesh.points[conn]
            _,D,x,w,_=geometry(ref,coords,8)
            exps=[e for e in product(range(3),repeat=3) if sum(e)==2]
            center=coords[:8].mean(axis=0)
            mn,_=monomials(coords-center,exps);_,dm=monomials(x-center,exps)
            G=gram_from_gradients(dm-np.einsum('qad,ak->qkd',D,mn),w,Isotropic())
            eigen=np.linalg.eigvalsh(G)
            assert np.count_nonzero(eigen>eigen[-1]*1e-10)==rank
            break
    else:raise AssertionError('Expected transition cell missing')
