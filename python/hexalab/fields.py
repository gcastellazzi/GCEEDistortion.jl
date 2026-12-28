import numpy as np
from jets import Algebra
E0,NU0=1.0,0.3
def lame(E=E0,nu=NU0): mu=E/(2*(1+nu)); lam=E*nu/((1+nu)*(1-2*nu)); return mu,lam
def series_vars(A,X):           # X: (n,3) expansion points
    return [A.var(X[:,d],d) for d in range(3)]
def kelvin_series(A,X,x0,P,E=E0,nu=NU0):
    mu,_=lame(E,nu); c=16*np.pi*mu*(1-nu)
    r=[v-x0[d] for d,v in enumerate(series_vars(A,X))]
    rho2=r[0]*r[0]+r[1]*r[1]+r[2]*r[2]; im1=rho2.pow(-0.5); im3=rho2.pow(-1.5)
    Pr=r[0]*P[0]+r[1]*P[1]+r[2]*P[2]
    return [ (im1*((3-4*nu)*P[i]) + Pr*r[i]*im3)*(1.0/c) for i in range(3)]
def dilat_series(A,X,x0,Amp):
    r=[v-x0[d] for d,v in enumerate(series_vars(A,X))]
    rho2=r[0]*r[0]+r[1]*r[1]+r[2]*r[2]; im3=rho2.pow(-1.5)
    return [r[i]*im3*Amp for i in range(3)]
def cavity_series(A,X,S,a=0.4,E=E0,nu=NU0):
    mu,_=lame(E,nu); x=series_vars(A,X); trS=np.trace(S)
    Sx=[sum(x[j]*S[i,j] for j in range(3)) for i in range(3)]
    xSx=sum(x[i]*Sx[i] for i in range(3)); r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]
    i3,i5,i7=r2.pow(-1.5),r2.pow(-2.5),r2.pow(-3.5); sc=1/(2*mu*(7-5*nu))
    out=[]
    for i in range(3):
        far=(Sx[i]*(1+nu)-x[i]*(nu*trS))*(1/E)
        a3=(Sx[i]*i3*(5*(1-2*nu))+xSx*x[i]*i5*7.5-x[i]*i3*((6-5*nu)/2*trS))*(a**3*sc)
        a5=(Sx[i]*i5*3-xSx*x[i]*i7*7.5+x[i]*i5*(1.5*trS))*(a**5*sc)
        out.append(far+a3+a5)
    return out
def value_grad(series_fn,X,chunk=200000):
    """u (n,3) and grad (n,3,3) [i,k]=du_i/dx_k at points X."""
    A=Algebra(1); n=len(X); U=np.zeros((n,3)); G=np.zeros((n,3,3))
    for s in range(0,n,chunk):
        u=series_fn(A,X[s:s+chunk])
        for i in range(3):
            U[s:s+chunk,i]=u[i].c[:,0]
            for k in range(3):
                e=[0,0,0]; e[k]=1; G[s:s+chunk,i,k]=u[i].c[:,A.idx[tuple(e)]]
    return U,G
def taylor(series_fn,X,exps,D):
    """coef (n,m,3): Taylor coefficient of monomial exps[k] (about X) for u_i."""
    A=Algebra(D); u=series_fn(A,X); idx=[A.idx[e] for e in exps]
    return np.stack([u[i].c[:,idx] for i in range(3)],axis=-1)
