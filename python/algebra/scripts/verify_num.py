import numpy as np, itertools
g,wg=np.polynomial.legendre.leggauss(12)
# ---- 2D shapes on the node sets
C=[(-1,-1),(1,-1),(1,1),(-1,1)]; M={'S':(0,-1),'E':(1,0),'N':(0,1),'W':(-1,0)}
def basis2(edges):
    def N(x,e):
        b=[1,x,e,x*e]; d=[(0,0),(1,0),(0,1),(e,x)]
        B={'S':(.5*(1-x*x)*(1-e),(-x*(1-e),-.5*(1-x*x))),'N':(.5*(1-x*x)*(1+e),(-x*(1+e),.5*(1-x*x))),
           'E':(.5*(1-e*e)*(1+x),(.5*(1-e*e),-e*(1+x))),'W':(.5*(1-e*e)*(1-x),(-.5*(1-e*e),-e*(1-x)))}
        for k in edges: b.append(B[k][0]); d.append(B[k][1])
        return np.array(b),np.array(d,float)
    nodes=C+[M[k] for k in edges]
    V=np.array([N(*p)[0] for p in nodes]); Vi=np.linalg.inv(V)   # N_i = sum Vi[j,i] b_j
    return lambda x,e:(N(x,e)[0]@Vi, N(x,e)[1].T@Vi)
Q8=basis2('SENW')
def ierr2(mapf,space,ufun,gufun,space_nodes):
    # squared H1 seminorm of u-Iu on element with map F(xi,eta)=(x,y); nodes in space_nodes
    ue=np.array([ufun(*mapf(*p)[0]) for p in space_nodes]); a=0.
    for i,xi in enumerate(g):
        for j,et in enumerate(g):
            X,J=mapf(xi,et); N,dN=space(xi,et)
            gI=np.linalg.solve(J.T,dN@ue)
            e=gufun(*X)-gI; a+=wg[i]*wg[j]*np.linalg.det(J)*e@e
    return a
def combined(dy=0,dx=0,tb=0,tt=0,cb=0,ct=0,h=1.):
    def F(x,e):
        N5=.5*(1-x*x)*(1-e);N7=.5*(1-x*x)*(1+e)
        d5=(-x*(1-e),-.5*(1-x*x));d7=(-x*(1+e),.5*(1-x*x))
        X=h/2*np.array([x+dx*x*e+tb*N5+tt*N7,e+dy*x*e+cb*N5+ct*N7])
        J=h/2*np.array([[1+dx*e+tb*d5[0]+tt*d7[0],dx*x+tb*d5[1]+tt*d7[1]],[dy*e+cb*d5[0]+ct*d7[0],1+dy*x+cb*d5[1]+ct*d7[1]]])
        return X,J
    return F
u=lambda x,y:x*x*y; gu=lambda x,y:np.array([2*x*y,x*x])
print('--- Q8 single element, u=x^2y')
nodes8=C+[M[k] for k in 'SENW']
for dy,t in [(.3,0),(0,.15),(.3,.05),(.2,.1),(.3,.15),(.4,.2)]:
    m=ierr2(combined(dy=dy,tb=t,tt=t),Q8,u,gu,nodes8); p=3/140*(dy-2*t)**2; hg=3/140*dy**2
    print(dy,t,'%.3e pred %.3e ratio %s  hourglass-alone/this %.1f'%(m,p,('%.3f'%(m/p) if p>0 else '-'),(hg/m if hg>0 else 0)))
print('--- T5_S offset, u=xy')
T5=basis2('S'); nT=C+[M['S']]
u2=lambda x,y:x*y; gu2=lambda x,y:np.array([y,x])
a=ierr2(combined(dy=.4),T5,u2,gu2,nT); b=ierr2(combined(dy=.4,tb=.25),T5,u2,gu2,nT)
print(a,b,1-b/a,'leading',13*.16/90)
print('best tau scan', min((ierr2(combined(dy=.4,tb=t),T5,u2,gu2,nT),t) for t in np.linspace(0,.5,51)))
# ---- Strip
print('--- strip')
def build(alpha,tau,n=4,m=2,L=2.,H=1.):
    hx,hy=L/n,H/m; V={(i,j):np.array([i*hx,j*hy+alpha*i*j]) for i in range(n+1) for j in range(m+1)}
    els=[]
    for i in range(n):
        for j in range(m):
            c=[V[i,j],V[i+1,j],V[i+1,j+1],V[i,j+1]]
            S=.5*(c[0]+c[1])+tau*(c[1]-c[0])/2; N=.5*(c[3]+c[2])+tau*(c[2]-c[3])/2
            E=.5*(c[1]+c[2]); W=.5*(c[3]+c[0])
            els.append(np.array(c+[S,E,N,W]))
    return els
g6,w6=np.polynomial.legendre.leggauss(6)
def strip(alpha,tau):
    acc=0
    for xe in build(alpha,tau):
        ue=u(xe[:,0],xe[:,1])
        for i,xi in enumerate(g6):
            for j,et in enumerate(g6):
                N,dN=Q8(xi,et); X=N@xe; J=dN@xe  # J[a,b]=dx_b/dxi_a
                gI=np.linalg.solve(J,dN@ue); e=gu(*X)-gI; acc+=w6[i]*w6[j]*abs(np.linalg.det(J))*e@e
    return acc
for al in [.01,.02,.03,.04]:
    base=strip(al,0); vals=[(strip(al,t),t) for t in np.linspace(0,.05,251)]; b=min(vals)
    print(al,'%.6e %.6e tau=%.4f red=%.1f%%'%(base,b[0],b[1],100*(1-b[0]/base)))
# ---- 3D single cell
print('--- 3D')
g3,w3=np.polynomial.legendre.leggauss(10)
def cell(xi,p,h=1.):
    a=np.array(p);q=xi[0]*xi[1]*xi[2]
    X=h/2*(xi+a*q); dq=np.array([xi[1]*xi[2],xi[0]*xi[2],xi[0]*xi[1]])
    J=h/2*(np.eye(3)+np.outer(a,dq)); return X,J
def phi(xi):  # H20 residual of xi^2 eta^2 zeta^2
    x,y,z=xi; return np.array([2*x*(y*y*z*z-1),2*y*(x*x*z*z-1),2*z*(x*x*y*y-1)])
def h20_err(beta,p):
    A=np.array(p); ch=beta[0]*A[0]**2+beta[1]*A[1]**2
    a=0
    for i,j,k in itertools.product(range(10),repeat=3):
        xi=np.array([g3[i],g3[j],g3[k]]); _,J=cell(xi,p)
        gr=np.linalg.solve(J.T,ch/4*phi(xi)); a+=w3[i]*w3[j]*w3[k]*np.linalg.det(J)*gr@gr
    return np.sqrt(a)
pp=(.2,.2,.1)
print('x2',h20_err((1,0),pp),'sum',h20_err((1,1),pp),'diff',h20_err((1,-1),pp))
print('G a=.1',h20_err((1,0),(.1,0,0))**2,'a=.05',h20_err((1,0),(.05,0,0))**2,'pred',184/225*1e-4)
# H8 x^2 on F_a
def h8err(a):
    cor=np.array(list(itertools.product([-1,1],repeat=3)),float)
    Xc=np.array([cell(c,(a,0,0))[0] for c in cor]); ue=Xc[:,0]**2; acc=0
    for i,j,k in itertools.product(range(10),repeat=3):
        xi=np.array([g3[i],g3[j],g3[k]]);X,J=cell(xi,(a,0,0))
        dN=np.array([[c[d]*np.prod([(1+c[e]*xi[e]) for e in range(3) if e!=d]) for c in cor] for d in range(3)])/8
        gI=np.linalg.solve(J.T,dN@ue); e=np.array([2*X[0],0,0])-gI; acc+=w3[i]*w3[j]*w3[k]*np.linalg.det(J)*e@e
    return acc
print('H8 a=.1',h8err(.1))
pts=np.linspace(-1,1,17); sj=9;ic=9
for xi in itertools.product(pts,repeat=3):
    _,J=cell(np.array(xi),pp); sj=min(sj,np.linalg.det(J)/np.prod(np.linalg.norm(J,axis=0))); ic=min(ic,3/(np.linalg.norm(J)*np.linalg.norm(np.linalg.inv(J))))
print('q',sj,ic)
# ---- adjacent placement, undistorted, H1 projection
print('--- patch table')
def h1(edges,a,b):
    sp=basis2(edges); n=4+len(edges); K=np.zeros((n,n)); f=np.zeros(n); E=0
    for i,x in enumerate(g):
        for j,e in enumerate(g):
            _,d=sp(x,e); gv=np.array([a*x,b*e]); K+=wg[i]*wg[j]*d.T@d; f+=wg[i]*wg[j]*d.T@gv; E+=wg[i]*wg[j]*gv@gv
    c=np.linalg.lstsq(K,f,rcond=None)[0]; return np.sqrt(max(E-f@c,0))
for e in ['SN','EW','SE']:
    print(e,[round(100*(1-h1(e,a,b)/h1('',a,b)),1) for a,b in [(1,.3),(1,1),(.3,1)]])
