"""Benchmark A (Q8 strip): regenerates the strip tables of the revised Section 5.2.
Independent NumPy implementation; Gauss 8x8 on every cell."""
import numpy as np
from scipy.optimize import minimize_scalar
gp,gw=np.polynomial.legendre.leggauss(8)
XI,ET=[a.ravel() for a in np.meshgrid(gp,gp,indexing='ij')];W=np.outer(gw,gw).ravel()
N=np.array([(-1,-1),(1,-1),(1,1),(-1,1),(0,-1),(1,0),(0,1),(-1,0)],float)
P =lambda x,e:np.stack([1+0*x,x,e,x*e,x*x,e*e,x*x*e,x*e*e],-1)
Px=lambda x,e:np.stack([0*x,1+0*x,0*x,e,2*x,0*x,2*x*e,e*e],-1)
Pe=lambda x,e:np.stack([0*x,0*x,1+0*x,x,0*x,2*e,x*x,2*x*e],-1)
A=np.linalg.inv(P(*N.T));S,Sx,Se=[f(XI,ET)@A for f in(P,Px,Pe)]
def err2(X,c=0.):
    """squared H1 seminorm of the interpolation error of x^2(y-c) on one cell"""
    u=X[:,0]**2*(X[:,1]-c);J=np.stack([Sx@X,Se@X],1);d=np.linalg.det(J)
    g=np.linalg.solve(J,np.stack([Sx@u,Se@u],1)[...,None])[...,0];x=S@X
    ex=np.stack([2*x[:,0]*(x[:,1]-c),x[:,0]**2],1);return (W*d*((ex-g)**2).sum(1)).sum()
def strip(al,tau):
    V=lambda i,j:np.array([i/2,j/2+al*i*j]);out=[]
    for j in range(2):
        for i in range(4):
            v=[V(i,j),V(i+1,j),V(i+1,j+1),V(i,j+1)]
            out.append(np.array(v+[(v[0]+v[1])/2+tau/2*(v[1]-v[0]),(v[1]+v[2])/2,(v[2]+v[3])/2+tau/2*(v[2]-v[3]),(v[3]+v[0])/2]))
    return out
def area(X): x,y=X[:4].T; return .5*abs((x*np.roll(y,-1)-np.roll(x,-1)*y).sum())
E2=lambda al,t,c=0.:sum(err2(X,c) for X in strip(al,t))
mean_dy=lambda al:np.mean([al/(2*np.sqrt(area(X))) for X in strip(al,0)])
def model(al,t,c=0.):  # leading order, h=1/2
    h=.5;s=0
    for Y in(.25,.75): s+=4*(4*h**4/5*(al*Y/2-(Y-c)*t)**2+3*h**6/140*(al-2*t)**2)
    return s
def best(f,lo,hi): 
    o=minimize_scalar(f,bounds=(lo,hi),method='bounded',options=dict(xatol=1e-10));return o.x,o.fun
def affine_cell(X):
    v=X[:4];sg=np.array([1,-1,1,-1.])[:,None];v=v-(v*sg).sum(0)/4*sg
    return np.array(list(v)+[(v[0]+v[1])/2,(v[1]+v[2])/2,(v[2]+v[3])/2,(v[3]+v[0])/2])
def galerkin(al,t):
    key={};cs=strip(al,t);con=[[key.setdefault(tuple(np.round(p,10)),len(key)) for p in X] for X in cs]
    X=np.array(list(key));n=len(X);K=np.zeros((n,n));F=np.zeros(n);ge=[]
    for k,cc in zip(cs,con):
        J=np.stack([Sx@k,Se@k],1);d=np.linalg.det(J);B=np.linalg.solve(J,np.stack([Sx,Se],1));x=S@k
        K[np.ix_(cc,cc)]+=np.einsum('g,gia,gib->ab',W*d,B,B);F[cc]+=S.T@(W*d*(-2*x[:,1]));ge.append((B,d,x))
    u=X[:,0]**2*X[:,1];bd=np.isclose(X[:,0],0)|np.isclose(X[:,0],2)|np.isclose(X[:,1],0)|np.isclose(X[:,1],1+4*al*X[:,0]);f=~bd
    uh=u.copy();uh[f]=np.linalg.solve(K[np.ix_(f,f)],F[f]-K[np.ix_(f,bd)]@u[bd])
    return sum((W*d*((np.stack([2*x[:,0]*x[:,1],x[:,0]**2],1)-np.einsum('gia,a->gi',B,uh[cc]))**2).sum(1)).sum() for (B,d,x),cc in zip(ge,con)),f.sum(),n
if __name__=='__main__':
    print('Table A: u=x^2 y');print('alpha mean_dy tau_pred tau_opt E2(0) E2(pred) E2(opt) | red2 pred/opt | red semi pred/opt | model E2(0) | affine share | Galerkin red2 opt')
    for al in(.04,.03,.02,.01,.005,.0025):
        md=mean_dy(al);e0=E2(al,0);ep=E2(al,md/2);to,eo=best(lambda t:E2(al,t),0,al);g0=galerkin(al,0);g1=galerkin(al,to)
        r=lambda e:100*(1-e/e0);q=lambda e:100*(1-(e/e0)**.5)
        print(f'{al:.4f} {md:.5f} {md/2:.5f} {to:.5f} {e0:.3e} {ep:.3e} {eo:.3e} | {r(ep):.1f} {r(eo):.1f} | {q(ep):.1f} {q(eo):.1f} | {model(al,0):.3e} | {sum(err2(affine_cell(X)) for X in strip(al,0))/e0:.3f} | {100*(1-g1[0]/g0[0]):.2f} free {g0[1]}/{g0[2]}')
    al=.0025;print('Table B: u=x^2(y-c), alpha',al);print('c | model tau/al red | measured tau/al red | change at tau=al/2 model, measured')
    for c in(-1,-.5,0,.25,.5,1):
        tm,em=best(lambda t:model(1,t,c),-1,2);to,eo=best(lambda t:E2(al,t,c),-al,2*al)
        print(c,f'{tm:.3f} {100*(1-em/model(1,0,c)):.1f} | {to/al:.3f} {100*(1-eo/E2(al,0,c)):.1f} | {100*(model(1,.5,c)/model(1,0,c)-1):+.0f} {100*(E2(al,al/2,c)/E2(al,0,c)-1):+.0f}')
