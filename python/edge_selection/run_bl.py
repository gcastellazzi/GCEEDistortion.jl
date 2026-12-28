import numpy as np, json, time
from hier import *; from design import *
def grid(n, amp=0.0, smooth=0, seed=3):
    x=np.linspace(0,1,n+1); X,Y=np.meshgrid(x,x,indexing='ij'); V=np.stack([X.ravel(),Y.ravel()],1)
    C=np.array([[i*(n+1)+j,(i+1)*(n+1)+j,(i+1)*(n+1)+j+1,i*(n+1)+j+1] for i in range(n) for j in range(n)])
    bd=(V[:,0]<1e-12)|(V[:,0]>1-1e-12)|(V[:,1]<1e-12)|(V[:,1]>1-1e-12)
    rng=np.random.default_rng(seed); V[~bd]+=rng.uniform(-amp/n,amp/n,((~bd).sum(),2))
    m=Mesh(V,C)
    for _ in range(smooth):   # one Jacobi Laplacian sweep on the edge graph, interior nodes, relaxed
        S=np.zeros_like(V); k=np.zeros(len(V))
        for a,b in m.edges: S[a]+=V[b]; S[b]+=V[a]; k[a]+=1; k[b]+=1
        W=V.copy(); W[~bd]=0.5*V[~bd]+0.5*S[~bd]/k[~bd,None]; V=W
    # randomized smoothing: re-perturb after smoothing
    m=Mesh(V,C); P=V[C]
    cr=[ (P[:,(k+1)%4,0]-P[:,k,0])*(P[:,(k-1)%4,1]-P[:,k,1])-(P[:,(k+1)%4,1]-P[:,k,1])*(P[:,(k-1)%4,0]-P[:,k,0]) for k in range(4)]
    assert min(c.min() for c in cr)>0, 'inverted'
    return m,np.flatnonzero(bd)
ub=lambda X: np.stack([np.sin(20*X[:,0])*np.exp(-X[:,1]),0*X[:,0]],1)
gb=fd_grad(ub); fb=body_force(ub); Hb=fd_hess(ub)
res=[]
for meshname,amp,sm in (('regular',0.0,0),('perturbed',0.6,1)):
    m,bd=grid(32,amp,sm); gains=channel_gains(m,Hb)
    E=edges_along(m)
    def go(name,eq,frac):
        P=Problem(m,eq,ub,gb,bd,None,f_fn=fb); U,UI=P.solve(); e,nr=P.errors(U); ei,_=P.errors(UI)
        r=dict(mesh=meshname,strategy=name,frac=frac,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(np.sqrt(e.sum()/nr.sum())),EI=float(np.sqrt(ei.sum()/nr.sum())),trans=int(transition_cells(m,eq)))
        res.append(r); print(r,flush=True)
    go('Q4',np.zeros(m.ne,bool),0)
    # all edges along x (SN) and along y (EW): reference direction per cell, majority physical direction
    P_=m.V[m.edges]; dx=np.abs(P_[:,1,0]-P_[:,0,0]); dy=np.abs(P_[:,1,1]-P_[:,0,1])
    go('all-x',dx>dy,float((dx>dy).mean())); go('all-y',dy>dx,float((dy>dx).mean()))
    for f in (0.1,0.2,0.3):
        B=int(round(f*m.ne))
        go('obstruction',select_obstruction(m,B,gains),f)
        go('no-transition',select_no_transition(m,B,gains),f)
        go('indicator',select_indicator(m,B,gains),f)
        go('zone',select_zone(m,B,np.array([0.5,0.0])),f)
    go('Q8',np.ones(m.ne,bool),1)
json.dump(res,open('bl_results.json','w'),indent=1)
