"""Cell-local interpolation error for arbitrary per-cell active edge sets (2D/3D)."""
import numpy as np
from hier import shapes, rule, lame, refdata
def local_EI2(mesh, u_fn, g_fn, active, E=1.0, nu=0.3, nq=5):
    """active: (ncells, nedges_local) bool. Returns squared energy interpolation error per cell."""
    dim=mesh.dim; nv=2**dim; REF,EDG,_=refdata(dim)
    Q,W=rule(dim,nq); N,dN=shapes(dim,Q); mu,lam=lame(E,nu)
    P=mesh.V[mesh.C]
    J=np.einsum('cad,qak->cqdk',P,dN[:,:nv,:]); dJ=np.linalg.det(J); Ji=np.linalg.inv(J)
    G=np.einsum('qbk,cqkd->cqbd',dN,Ji); X=np.einsum('qa,cad->cqd',N[:,:nv],P)
    Uv=u_fn(P.reshape(-1,dim)).reshape(len(P),nv,dim)
    mids=np.stack([(P[:,a]+P[:,b])/2 for a,b in EDG],1)
    Ue=u_fn(mids.reshape(-1,dim)).reshape(len(P),len(EDG),dim)-np.stack([(Uv[:,a]+Uv[:,b])/2 for a,b in EDG],1)
    Ue=Ue*active[...,None]
    Uc=np.concatenate([Uv,Ue],1)
    gh=np.einsum('cqbd,cbi->cqid',G,Uc); ge=g_fn(X.reshape(-1,dim)).reshape(gh.shape)
    d=ge-gh; eps=0.5*(d+d.swapaxes(-1,-2))
    e=2*mu*np.einsum('cqij,cqij->cq',eps,eps)+lam*np.trace(eps,axis1=-2,axis2=-1)**2
    return np.einsum('cq,cq,q->c',e,dJ,W)
