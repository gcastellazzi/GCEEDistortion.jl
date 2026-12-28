"""Conforming small-strain 3D elasticity and a constitutive vector Gram oracle.

Geometry and basis evaluation are shared with numerical.py. Assembly uses
engineering strains; error verification independently uses symmetric gradient
tensors. All physical boundary displacement DOFs are prescribed nodally.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial
import numpy as np
import sympy as sp
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import pearsonr
from .numerical import reference, geometry, monomials


@dataclass(frozen=True)
class Isotropic:
    young: float = 1.
    poisson: float = .3

    def __post_init__(self):
        if not np.isfinite(self.young) or self.young <= 0:
            raise ValueError('Young modulus must be finite and positive')
        if not np.isfinite(self.poisson) or not -1 < self.poisson < .5:
            raise ValueError('Poisson ratio must lie between -1 and 0.5')

    @property
    def mu(self): return self.young/(2*(1+self.poisson))

    @property
    def lam(self): return self.young*self.poisson/((1+self.poisson)*(1-2*self.poisson))

    @property
    def bulk(self): return self.young/(3*(1-2*self.poisson))

    @property
    def matrix(self):
        # [eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]
        D=np.zeros((6,6));D[:3,:3]=self.lam
        D[np.arange(3),np.arange(3)]+=2*self.mu
        D[np.arange(3,6),np.arange(3,6)]=self.mu
        return D


def strain_displacement(gradients):
    """Map node-major vector coefficients to engineering strain at each point."""
    q,n,d=gradients.shape
    if d!=3:raise ValueError('Three spatial dimensions are required')
    B=np.zeros((q,6,3*n))
    B[:,0,0::3]=gradients[:,:,0];B[:,1,1::3]=gradients[:,:,1];B[:,2,2::3]=gradients[:,:,2]
    B[:,3,0::3]=gradients[:,:,1];B[:,3,1::3]=gradients[:,:,0]
    B[:,4,1::3]=gradients[:,:,2];B[:,4,2::3]=gradients[:,:,1]
    B[:,5,2::3]=gradients[:,:,0];B[:,5,0::3]=gradients[:,:,2]
    return B


def tensor_energy(gradients, weights, material):
    """Squared energy seminorm, without the strain-energy factor 1/2."""
    eps=(gradients+gradients.swapaxes(-1,-2))/2
    trace=np.trace(eps,axis1=-2,axis2=-1)
    dev=eps-trace[:,None,None]*np.eye(3)/3
    shear=float(2*material.mu*np.einsum('q,qij,qij->',weights,dev,dev))
    volume=float(material.bulk*np.dot(weights,trace**2))
    return shear+volume,shear,volume


def gram_from_gradients(residual_gradients, weights, material):
    """Full (3m)x(3m) vector Gram; ordering is (monomial, component)."""
    B=strain_displacement(residual_gradients)
    weighted=np.einsum('st,qtk->qsk',material.matrix,B)*weights[:,None,None]
    flat=B.reshape(-1,B.shape[-1])
    return flat.T@weighted.reshape(flat.shape)


@lru_cache(None)
def field_expressions(kind='smooth'):
    x,y,z=variables=sp.symbols('x y z')
    if kind=='smooth':
        base=sp.sin(3*x)*sp.cosh(y)*sp.exp(z)+x*y**2+y*z**2
        u=sp.Matrix([base,base.subs({x:y,y:z,z:x},simultaneous=True),
                     base.subs({x:z,y:x,z:y},simultaneous=True)])
    elif kind=='wall_y':u=sp.Matrix([y*y,0,0])
    elif kind=='wall_x':u=sp.Matrix([0,x*x,0])
    elif kind=='quadratic':
        u=sp.Matrix([x*x+sp.Rational(3,10)*x*y+2*y*y+z*z,
                     y*y+x*z+sp.Rational(2,5)*x*x,z*z-sp.Rational(1,5)*y*z+x*y])
    elif kind=='affine':u=sp.Matrix([x+2*y-z,-2*x+y+z,x-y+3*z])
    elif kind=='rigid':u=sp.Matrix([-y+2*z+1,x-3*z-2,-2*x+3*y+3])
    else:raise ValueError(kind)
    return variables,u/1000


@dataclass
class ElasticField:
    variables: tuple
    expressions: sp.Matrix
    value: object
    gradient: object
    force: object
    coefficients: object
    exponents: tuple


@lru_cache(None)
def manufactured_elasticity(material=Isotropic(), kind='smooth'):
    variables,u=field_expressions(kind)
    grad=u.jacobian(variables)
    divergence=sp.trace(grad)
    force=sp.Matrix([-material.mu*sum(sp.diff(u[i],v,2) for v in variables)
                     -(material.lam+material.mu)*sp.diff(divergence,variables[i]) for i in range(3)])
    exponents=tuple(e for degree in (2,3) for e in product(range(degree+1),repeat=3) if sum(e)==degree)
    coeff=[sp.diff(u[i],*[(v,a) for v,a in zip(variables,e)])/
           np.prod([factorial(a) for a in e]) for e in exponents for i in range(3)]
    def vectorized(expressions,shape):
        funcs=[sp.lambdify(variables,e,'numpy',cse=True) for e in expressions]
        def evaluate(points):
            points=np.atleast_2d(points)
            vals=np.column_stack([np.broadcast_to(f(*points.T),len(points)) for f in funcs])
            return vals.reshape((len(points),)+shape)
        return evaluate
    return ElasticField(variables,u,vectorized(list(u),(3,)),vectorized(list(grad),(3,3)),
                        vectorized(list(force),(3,)),vectorized(coeff,(len(exponents),3)),exponents)


def stiffness(ref,coords,material,order=7):
    N,dN,x,w,det=geometry(ref,coords,order)
    B=strain_displacement(dN)
    weighted=np.einsum('st,qtk->qsk',material.matrix,B)*w[:,None,None]
    flat=B.reshape(-1,B.shape[-1])
    K=flat.T@weighted.reshape(flat.shape)
    return K,N,x,w


def local_elastic_errors(ref,coords,uh,field,material,order=7):
    _,dN,x,w,det=geometry(ref,coords,order)
    nodal=field.value(coords)
    exact=field.gradient(x)
    interpolate=np.einsum('qad,ai->qid',dN,nodal)
    computed=np.einsum('qad,ai->qid',dN,uh)
    EI,sI,vI=tensor_energy(exact-interpolate,w,material)
    Eh,sh,vh=tensor_energy(exact-computed,w,material)
    center=ref.evaluate(np.zeros((1,3)))[0][0]@coords
    _,dm=monomials(x-center,field.exponents)
    mn,_=monomials(coords-center,field.exponents)
    R=dm-np.einsum('qad,ak->qkd',dN,mn)
    coefficients=field.coefficients(center)[0]
    approx=np.einsum('qad,ai->qid',R,coefficients)
    eta,_,_=tensor_energy(approx,w,material)
    c2=coefficients.copy();c2[[sum(e)==3 for e in field.exponents]]=0
    eta2,_,_=tensor_energy(np.einsum('qad,ai->qid',R,c2),w,material)
    # Controls: drop all covariances, or only cross-displacement blocks.
    diag=material.mu*np.einsum('q,qad,qad->a',w,R,R)[:,None]+(
         material.lam+material.mu)*np.einsum('q,qai,qai->ai',w,R,R)
    eta_diagonal=float(np.sum(diag*coefficients**2))
    eta_blocks=float(material.mu*np.einsum('q,qid,qid->',w,approx,approx)+
                     (material.lam+material.mu)*np.einsum('q,qi,qi->',w,np.diagonal(approx,axis1=1,axis2=2),
                                                                               np.diagonal(approx,axis1=1,axis2=2)))
    return dict(interpolation2=EI,fem2=Eh,eta2=eta,eta_quadratic2=eta2,
                eta_diagonal2=eta_diagonal,eta_component_blocks2=eta_blocks,
                interpolation_deviatoric2=sI,interpolation_volumetric2=vI,
                fem_deviatoric2=sh,fem_volumetric2=vh,det_min=float(det.min()))


def solve_elasticity(mesh,material=Isotropic(),order=7,kind='smooth'):
    if mesh.dim!=3:raise ValueError('Elasticity experiment requires a 3D mesh')
    field=manufactured_elasticity(material,kind)
    rows=[];cols=[];data=[];ndofs=3*len(mesh.points);rhs=np.zeros(ndofs)
    for name,conn in mesh.elements:
        K,N,x,w=stiffness(reference(name),mesh.points[conn],material,order)
        f=(N.T@(w[:,None]*field.force(x))).ravel()
        dofs=(3*conn[:,None]+np.arange(3)).ravel()
        rows.append(np.repeat(dofs,len(dofs)));cols.append(np.tile(dofs,len(dofs)));data.append(K.ravel())
        np.add.at(rhs,dofs,f)
    A=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(ndofs,ndofs)).tocsr()
    del rows,cols,data
    uh=field.value(mesh.points).ravel()
    boundary=np.flatnonzero(np.repeat(mesh.boundary,3));free=np.flatnonzero(~np.repeat(mesh.boundary,3))
    effective=rhs[free]-A[free][:,boundary]@uh[boundary]
    uh[free]=spsolve(A[free][:,free],effective)
    algebraic=float(np.linalg.norm((A@uh-rhs)[free]))
    relative=algebraic/max(float(np.linalg.norm(effective)),1e-30)
    uh=uh.reshape(-1,3)
    local=[local_elastic_errors(reference(name),mesh.points[conn],uh[conn],field,material,order)
           for name,conn in mesh.elements]
    sums={key:sum(row[key] for row in local) for key in local[0] if key.endswith('2')}
    E_I=np.sqrt(sums['interpolation2']);E_h=np.sqrt(sums['fem2']);eta=np.sqrt(sums['eta2'])
    ei=np.sqrt([r['interpolation2'] for r in local]);est=np.sqrt([r['eta2'] for r in local])
    corr=float(pearsonr(ei,est).statistic) if np.ptp(ei)>1e-15 and np.ptp(est)>1e-15 else None
    summary=dict(space=mesh.kind,n=mesh.n,amplitude=mesh.amplitude,young=material.young,poisson=material.poisson,
                 field=kind,elements=len(local),dofs=ndofs,free_dofs=len(free),E_I=float(E_I),E_h=float(E_h),eta=float(eta),
                 eta_quadratic=float(np.sqrt(sums['eta_quadratic2'])),eta_diag=float(np.sqrt(sums['eta_diagonal2'])),
                 eta_blocks=float(np.sqrt(sums['eta_component_blocks2'])),
                 I_I=float(eta/E_I) if E_I>1e-14 else None,I_h=float(eta/E_h) if E_h>1e-14 else None,
                 rho_gram=corr,interpolation_volumetric_fraction=float(sums['interpolation_volumetric2']/sums['interpolation2']) if E_I>1e-14 else None,
                 fem_volumetric_fraction=float(sums['fem_volumetric2']/sums['fem2']) if E_h>1e-14 else None,
                 geometry_bound=float(mesh.geometry_bound),det_min=min(r['det_min'] for r in local),
                 algebraic_residual=algebraic,relative_algebraic_residual=relative)
    return summary,local,uh
