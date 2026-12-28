"""H8 elasticity: assembly, solve with exact Dirichlet data on the whole boundary
(or on a node flag), cell errors, Gram indicator (Taylor degrees 2-3), diagonal
contraction, chi_K and quality. Mirrors GCEEDistortion.jl src/cavity.jl for :H8."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla
from jets import exps_upto
REF=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
def rule(n):
    g,w=np.polynomial.legendre.leggauss(n)
    Q=np.array([(a,b,c) for a in g for b in g for c in g]); W=np.array([x*y*z for x in w for y in w for z in w])
    return Q,W
def shapes(Q):
    N=np.prod(1+Q[:,None,:]*REF[None],axis=2)/8; dN=np.empty((len(Q),8,3))
    for k in range(3):
        t=1+Q[:,None,:]*REF[None]; t[:,:,k]=REF[None,:,k]; dN[:,:,k]=np.prod(t,axis=2)/8
    return N,dN
def Dmat(E=1.0,nu=0.3):
    lam=E*nu/((1+nu)*(1-2*nu)); mu=E/(2*(1+nu)); D=np.zeros((6,6)); D[:3,:3]=lam; D[range(3),range(3)]+=2*mu; D[3:,3:]=np.eye(3)*mu; return D
def geom(P,Q):
    N,dN=shapes(Q); J=np.einsum('qak,naj->nqjk',dN,P); det=np.linalg.det(J); Ji=np.linalg.inv(J)
    dNx=np.einsum('qak,nqkj->nqaj',dN,Ji); X=np.einsum('qa,naj->nqj',N,P); return N,dNx,det,X
def assemble(V,H,E=1.0,nu=0.3):
    Q,W=rule(2); P=V[H]; _,dNx,det,_=geom(P,Q); D=Dmat(E,nu); n=len(H)
    B=np.zeros((n,len(Q),6,24))
    for a in range(8):
        dx,dy,dz=dNx[:,:,a,0],dNx[:,:,a,1],dNx[:,:,a,2]; c=3*a
        B[:,:,0,c]=dx;B[:,:,1,c+1]=dy;B[:,:,2,c+2]=dz
        B[:,:,3,c]=dy;B[:,:,3,c+1]=dx;B[:,:,4,c+1]=dz;B[:,:,4,c+2]=dy;B[:,:,5,c]=dz;B[:,:,5,c+2]=dx
    Ke=np.einsum('nqia,ij,nqjb,nq,q->nab',B,D,B,det,W)
    dofs=(3*H[:,:,None]+np.arange(3)).reshape(n,24)
    I=np.repeat(dofs,24,axis=1).ravel(); Jx=np.tile(dofs,(1,24)).ravel()
    return sp.csr_matrix((Ke.ravel(),(I,Jx)),shape=(3*len(V),)*2)
def boundary_nodes(H):
    F=[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    keys=np.concatenate([np.sort(H[:,f],axis=1) for f in F]); u,c=np.unique(keys,axis=0,return_counts=True)
    return np.unique(u[c==1])
class System:
    def __init__(s,V,H,fixed,E=1.0,nu=0.3):
        s.V,s.H=V,H; K=assemble(V,H,E,nu); nd=K.shape[0]
        fd=np.zeros(nd,bool); fd[(3*fixed[:,None]+np.arange(3)).ravel()]=True
        s.fd=fd; s.free=np.flatnonzero(~fd); s.fix=np.flatnonzero(fd); s.fixed=fixed
        s.Kff=K[s.free][:,s.free].tocsc(); s.Kfd=K[s.free][:,s.fix]; s.lu=spla.splu(s.Kff)
    def solve(s,Unodes):
        ud=Unodes.ravel()[s.fix]; rhs=-(s.Kfd@ud); x=s.lu.solve(rhs)
        for _ in range(4):
            r=rhs-s.Kff@x
            if np.linalg.norm(r)<=1e-12*np.linalg.norm(rhs): break
            x+=s.lu.solve(r)
        res=np.linalg.norm(s.Kff@x-rhs)/max(np.linalg.norm(rhs),1e-300)
        U=Unodes.ravel().copy(); U[s.free]=x; return U.reshape(-1,3),res
def energy(g,mu,lam):
    e=0.5*(g+np.swapaxes(g,-1,-2)); return 2*mu*np.einsum('...ij,...ij',e,e)+lam*np.einsum('...ii',g)**2
def monomials(pts,exps):
    """values (...,m), grads (...,m,3)"""
    E=np.array(exps); v=np.prod(pts[...,None,:]**E,axis=-1); g=np.zeros(pts.shape[:-1]+(len(exps),3))
    for d in range(3):
        Ed=E.copy(); Ed[:,d]=np.maximum(Ed[:,d]-1,0)
        g[...,d]=E[:,d]*np.prod(pts[...,None,:]**Ed,axis=-1)
    return v,g
TAYLOR_H8=[e for e in exps_upto(3) if sum(e) in (2,3)]
def cell_errors(V,H,U,vg_fn,taylor_fn,E=1.0,nu=0.3,order=5,chunk=1500):
    mu=E/(2*(1+nu)); lam=E*nu/((1+nu)*(1-2*nu)); Q,W=rule(order); n=len(H)
    EI,Eh,En,th,thd,vol=[np.zeros(n) for _ in range(6)]
    for s in range(0,n,chunk):
        h=H[s:s+chunk]; P=V[h]; N,dNx,det,X=geom(P,Q); wg=det*W
        un,_=vg_fn(V[h].reshape(-1,3)); un=un.reshape(len(h),8,3)
        _,ge=vg_fn(X.reshape(-1,3)); ge=ge.reshape(len(h),len(Q),3,3)
        gI=ge-np.einsum('nai,nqak->nqik',un,dNx); gh=ge-np.einsum('nai,nqak->nqik',U[h],dNx)
        EI[s:s+chunk]=(energy(gI,mu,lam)*wg).sum(1); Eh[s:s+chunk]=(energy(gh,mu,lam)*wg).sum(1)
        En[s:s+chunk]=(energy(ge,mu,lam)*wg).sum(1); vol[s:s+chunk]=wg.sum(1)
        xK=P.mean(1)                              # = F_K(0) for H8
        coef=taylor_fn(xK)                        # (nc,m,3)
        mn,_=monomials(P-xK[:,None,:],TAYLOR_H8)  # (nc,8,m)
        _,dm=monomials(X-xK[:,None,:],TAYLOR_H8)  # (nc,q,m,3)
        R=dm-np.einsum('nam,nqak->nqmk',mn,dNx)
        gp=np.einsum('nmi,nqmk->nqik',coef,R)
        th[s:s+chunk]=(energy(gp,mu,lam)*wg).sum(1)
        Rs=(R**2).sum(-1)                          # (nc,q,m)
        thd[s:s+chunk]=np.einsum('nmi,nqmi->n',coef**2,(mu*Rs[...,None]+(lam+mu)*R**2)*wg[:,:,None,None])
    return dict(EI=EI,Eh=Eh,En=En,theta=th,diag=thd,vol=vol)
QUAD=[(2,0,0),(1,1,0),(1,0,1),(0,2,0),(0,1,1),(0,0,2)]
def gram_from_gradients(R,wg,D):
    # R: (q,m,3) scalar gradients; returns (3m,3m)
    q,m,_=R.shape; B=np.zeros((q,6,3*m))
    for k in range(m):
        dx,dy,dz=R[:,k,0],R[:,k,1],R[:,k,2]; ix,iy,iz=3*k,3*k+1,3*k+2
        B[:,0,ix]=dx;B[:,1,iy]=dy;B[:,2,iz]=dz;B[:,3,ix]=dy;B[:,3,iy]=dx;B[:,4,iy]=dz;B[:,4,iz]=dy;B[:,5,iz]=dx;B[:,5,ix]=dz
    return np.einsum('qia,ij,qjb,q->ab',B,D,B,wg)
def chi(V,H,E=1.0,nu=0.3,order=3):
    Q,W=rule(order); D=Dmat(E,nu); out=np.zeros(len(H))
    P=V[H]; N,dNx,det,X=geom(P,Q)
    for c in range(len(H)):
        ctr=P[c].mean(0); mn,_=monomials(P[c]-ctr,QUAD); _,dm=monomials(X[c]-ctr,QUAD)
        R=dm-np.einsum('am,qak->qmk',mn,dNx[c]); wg=det[c]*W
        G=gram_from_gradients(R,wg,D); S=gram_from_gradients(dm,wg,D)
        lam=sla.eigh(G,S,eigvals_only=True)[-1]; out[c]=np.sqrt(max(lam,0))
    return out
def quality(V,H,ppa=5):
    t=np.linspace(-1,1,ppa); Q=np.array([(a,b,c) for a in t for b in t for c in t]); _,dN=shapes(Q)
    J=np.einsum('qak,naj->nqjk',dN,V[H]); d=np.linalg.det(J); cols=np.prod(np.linalg.norm(J,axis=2),axis=-1)
    sj=(d/cols).min(1); icn=(3/(np.linalg.norm(J,axis=(2,3))*np.linalg.norm(np.linalg.inv(J),axis=(2,3)))).min(1)
    return sj,icn

def chi_fast(V,H,E=1.0,nu=0.3,order=3,chunk=4000):
    """Vectorized chi_K: max generalized eigenvalue of (G,S) via batched Cholesky."""
    Q,W=rule(order); D=Dmat(E,nu); out=np.zeros(len(H))
    for s in range(0,len(H),chunk):
        P=V[H[s:s+chunk]]; N,dNx,det,X=geom(P,Q); ctr=P.mean(1)
        mn,_=monomials(P-ctr[:,None],QUAD); _,dm=monomials(X-ctr[:,None],QUAD)
        R=dm-np.einsum('nam,nqak->nqmk',mn,dNx); wg=det*W
        def gram(Rg):
            n,q,m,_=Rg.shape; B=np.zeros((n,q,6,3*m))
            for k in range(m):
                dx,dy,dz=Rg[...,k,0],Rg[...,k,1],Rg[...,k,2]; ix,iy,iz=3*k,3*k+1,3*k+2
                B[...,0,ix]=dx;B[...,1,iy]=dy;B[...,2,iz]=dz;B[...,3,ix]=dy;B[...,3,iy]=dx
                B[...,4,iy]=dz;B[...,4,iz]=dy;B[...,5,iz]=dx;B[...,5,ix]=dz
            return np.einsum('nqia,ij,nqjb,nq->nab',B,D,B,wg)
        G=gram(R); S=gram(dm); L=np.linalg.cholesky(S); Li=np.linalg.inv(L)
        M=Li@G@np.swapaxes(Li,1,2); ev=np.linalg.eigvalsh(M)[:,-1]; out[s:s+chunk]=np.sqrt(np.maximum(ev,0))
    return out

def _gram_fast(R,wg,mu,lam):
    T=np.einsum('nqka,nqlb,nq->nklab',R,R,wg)          # (n,m,m,3,3)
    n,m=T.shape[:2]; I=np.eye(3)
    tr=np.einsum('nklaa->nkl',T)
    G=mu*tr[...,None,None]*I + mu*np.swapaxes(T,-1,-2) + lam*T   # [k,l,i,j]
    return G.transpose(0,1,3,2,4).reshape(n,3*m,3*m)
def chi_fast2(V,H,E=1.0,nu=0.3,order=3,chunk=6000):
    mu=E/(2*(1+nu)); lam=E*nu/((1+nu)*(1-2*nu)); Q,W=rule(order); out=np.zeros(len(H))
    for s in range(0,len(H),chunk):
        P=V[H[s:s+chunk]]; N,dNx,det,X=geom(P,Q); ctr=P.mean(1)
        mn,_=monomials(P-ctr[:,None],QUAD); _,dm=monomials(X-ctr[:,None],QUAD)
        R=dm-np.einsum('nam,nqak->nqmk',mn,dNx); wg=det*W
        G=_gram_fast(R,wg,mu,lam); S=_gram_fast(dm,wg,mu,lam)
        Li=np.linalg.inv(np.linalg.cholesky(S)); ev=np.linalg.eigvalsh(Li@G@np.swapaxes(Li,1,2))[:,-1]
        out[s:s+chunk]=np.sqrt(np.maximum(ev,0))
    return out
