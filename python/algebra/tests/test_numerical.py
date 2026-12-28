"""Verification beyond catalogue self-consistency: traces, PDE, and quadrature."""
import numpy as np
import pytest
from gceealgebra.numerical import (reference, structured_mesh, solve_poisson,
                                  local_errors, manufactured)


@pytest.mark.parametrize('name', ['Q4','T_S','T_SN','T_SE','S8','H8','H20','H27'])
def test_nodal_basis_partition_and_linear_completeness(name):
    ref = reference(name)
    N, _ = ref.evaluate(ref.nodes)
    np.testing.assert_allclose(N, np.eye(len(N)), atol=2e-14)
    p = np.random.default_rng(0).uniform(-1, 1, (11, ref.nodes.shape[1]))
    N, B = ref.evaluate(p)
    np.testing.assert_allclose(N.sum(axis=1), 1, atol=2e-14)
    np.testing.assert_allclose(B.sum(axis=1), 0, atol=2e-14)
    np.testing.assert_allclose(N @ ref.nodes, p, atol=2e-14)


@pytest.mark.parametrize('kind', ['mixed','opposite','adjacent','H8','H20','H27'])
def test_shared_face_trace_is_conforming(kind):
    mesh = structured_mesh(2, kind, .12)
    # Compare global basis traces, so arbitrary nodal data are continuous.
    from itertools import product
    indices = list(product(range(2), repeat=mesh.dim))
    for i, idx in enumerate(indices):
        for d in range(mesh.dim):
            if idx[d] != 0:
                continue
            neighbor = list(idx); neighbor[d] += 1
            j = indices.index(tuple(neighbor))
            p = np.random.default_rng(5).uniform(-1,1,(9,mesh.dim)); p[:,d]=1
            q = p.copy(); q[:,d]=-1
            na, ca = mesh.elements[i]; nb, cb = mesh.elements[j]
            a = np.zeros((9,len(mesh.points))); b = a.copy()
            a[:,ca] = reference(na).evaluate(p)[0]
            b[:,cb] = reference(nb).evaluate(q)[0]
            np.testing.assert_allclose(a,b,atol=2e-14)


@pytest.mark.parametrize('kind', ['mixed','opposite','adjacent','H8','H20','H27'])
def test_quadratic_gram_identity_and_positive_metric(kind):
    mesh = structured_mesh(2, kind, .12)
    summary, _, _ = solve_poisson(mesh, quadratic=True)
    assert summary['det_min'] > 0 and summary['geometry_bound'] < 1
    assert summary['gram_min'] > -1e-13
    if summary['E_I'] > 1e-12:
        assert summary['I_I'] == pytest.approx(1, abs=2e-11)
    else:
        assert summary['eta'] < 1e-12
    assert summary['algebraic_residual'] < 1e-11


def test_manufactured_convergence_and_quadrature():
    for kind in ['mixed', 'opposite', 'adjacent', 'H8', 'H20', 'H27']:
        mesh = structured_mesh(2,kind,.12)
        a,_,_ = solve_poisson(mesh,order=7)
        b,_,_ = solve_poisson(mesh,order=9)
        for key in ['E_I','E_h','eta']:
            assert a[key] == pytest.approx(b[key],rel=3e-7,abs=1e-12)
        c,_,_ = solve_poisson(structured_mesh(4,kind,.12))
        assert c['E_I'] < a['E_I'] and c['E_h'] < a['E_h']
        assert abs(c['I_I']-1) < .12


def test_quadratic_poisson_patch():
    # Quadratic H27 data are reproduced exactly, even on a trilinear mesh.
    a,_,_ = solve_poisson(structured_mesh(2,'H27',.12),quadratic=True)
    assert a['E_I'] < 1e-12 and a['E_h'] < 1e-11
