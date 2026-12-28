"""Independent full-metric checks for the corrected manuscript claims."""
import numpy as np
import pytest
from gceealgebra.numerical import reference, geometry


def energy(name, coords, value, gradient, order=12):
    _, B, x, w, _ = geometry(reference(name), coords, order)
    error = gradient(x) - np.einsum('qad,a->qd', B, value(coords))
    return np.einsum('q,qd,qd->', w, error, error)


def test_spatial_fourth_order_coefficient_and_exact_h27():
    for a in [.025,.05,.1]:
        for name in ['H20','H27']:
            p=reference(name).nodes
            coords=p.copy()/2;coords[:,0] += a*np.prod(p,axis=1)/2
            value=lambda x:x[:,0]**2
            gradient=lambda x:np.column_stack((2*x[:,0],np.zeros((len(x),2))))
            G=energy(name,coords,value,gradient)
            if name=='H27':
                assert G < 1e-28
            else:
                assert G/a**4 == pytest.approx(184/225,rel=.002)


def test_transition_offset_formula_is_leading_nodal_not_h1():
    p=reference('T_S').nodes;xi,eta=p.T
    value=lambda x:x[:,0]*x[:,1]
    gradient=lambda x:x[:,::-1]
    def measured(d,t):
        coords=np.column_stack(((xi+t*.5*(1-xi**2)*(1-eta))/2,
                                (eta+d*xi*eta)/2))
        return energy('T_S',coords,value,gradient)
    d=.001;t=5*d/8
    predicted=(13*d*d-10*d*t+8*t*t)/90
    assert measured(d,t)==pytest.approx(predicted,rel=5e-4)
    # At finite amplitude the reduction is ~19%, not the leading 24%.
    ratio=measured(.4,.25)/measured(.4,0)
    assert ratio == pytest.approx(.810287673554, rel=1e-9)
