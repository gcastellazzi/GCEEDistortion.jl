import numpy as np, json, time
from hier import *; from design import *
def hexgrid(n, amp=0.0, seed=7):
    x=np.linspace(0,1,n+1); X,Y,Z=np.meshgrid(x,x,x,indexing='ij'); V=np.stack([X.ravel(),Y.ravel(),Z.ravel()],1)
    vid=lambda i,j,k: (i*(n+1)+j)*(n+1)+k
    C=np.array([[vid(i+a,j+b,k+c) for (a,b,c) in REF3.astype(int).clip(0)*0+((REF3+1)//2).astype(int)] for i in range(n) for j in range(n) for k in range(n)])
    bd=np.any((V<1e-12)|(V>1-1e-12),1)
    rng=np.random.default_rng(seed); V[~bd]+=rng.uniform(-amp/n,amp/n,((~bd).sum(),3))
    return Mesh(V,C),np.flatnonzero(bd)
res=[]
for name,amp in (('regular',0.0),('perturbed',0.3)):
    m,bd=hexgrid(8,amp)
    u=lambda X: np.stack([np.sin(4*X[:,2])*np.exp(-X[:,0]),0*X[:,0],0*X[:,0]],1)   # curves along z
    g=fd_grad(u); f=body_force(u)
    # classify edges by grid direction and lattice indices
    i0=np.rint(m.V[m.edges[:,0]]*8).astype(int) if amp==0 else None
    # use the unperturbed lattice for indices
    x=np.linspace(0,1,9); X,Y,Z=np.meshgrid(x,x,x,indexing='ij'); L=np.stack([X.ravel(),Y.ravel(),Z.ravel()],1)
    A=np.rint(L[m.edges[:,0]]*8).astype(int); B=np.rint(L[m.edges[:,1]]*8).astype(int)
    d=np.argmax(np.abs(B-A),1)
    zed=d==2; i,j=A[:,0],A[:,1]
    sets={'none':np.zeros(m.ne,bool),
          'all z (4 of 4 per cell)':zed,
          '3 of 4 z per cell':zed&~((i%2==0)&(j%2==0)),
          '2 of 4 z per cell':zed&(i%2==1),
          'all x':d==0,'all y':d==1,'all (H20)':np.ones(m.ne,bool)}
    for k,eq in sets.items():
        P=Problem(m,eq,u,g,bd,None,f_fn=f); U,UI=P.solve(); e,nr=P.errors(U); ei,_=P.errors(UI)
        r=dict(mesh=name,set=k,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(np.sqrt(e.sum()/nr.sum())),EI=float(np.sqrt(ei.sum()/nr.sum())))
        res.append(r); print(r,flush=True)
json.dump(res,open('hexz_results.json','w'),indent=1)
