import numpy as np, json
from hier import *; from design import *
def rect(nx,ny,Lx,Ly):
    x=np.linspace(0,Lx,nx+1); y=np.linspace(0,Ly,ny+1); X,Y=np.meshgrid(x,y,indexing='ij'); V=np.stack([X.ravel(),Y.ravel()],1)
    C=np.array([[i*(ny+1)+j,(i+1)*(ny+1)+j,(i+1)*(ny+1)+j+1,i*(ny+1)+j+1] for i in range(nx) for j in range(ny)])
    bd=np.flatnonzero((V[:,0]<1e-12)|(V[:,0]>Lx-1e-12)|(V[:,1]<1e-12)|(V[:,1]>Ly-1e-12))
    return Mesh(V,C),bd
res=[]; sels={}
cases=[('square',32,32,1.0,(0.5,0.5)),('strip',320,32,10.0,(5.0,0.5))]
sq_edges=Mesh(*[np.zeros((0,2)),np.zeros((0,4),int)]) if False else None
B_list={}
m0,_=rect(32,32,1.0,1.0)
budgets=[int(round(f*m0.ne)) for f in (0.05,0.1,0.2)]
for name,nx,ny,Lx,c in cases:
    m,bd=rect(nx,ny,Lx,1.0)
    phi=lambda X,c=c: np.exp(-100*((X[:,0]-c[0])**2+(X[:,1]-c[1])**2))
    u=lambda X,phi=phi: np.stack([phi(X),0*X[:,0]],1)
    gains=channel_gains(m,fd_hess(u)); g=fd_grad(u); f=body_force(u)
    def go(strat,eq,B):
        P=Problem(m,eq,u,g,bd,None,f_fn=f); U,UI=P.solve(); e,nr=P.errors(U)
        touched=np.zeros(len(m.C),bool); touched[np.flatnonzero(eq[m.ce].any(1))]=True
        X=m.V[m.C].mean(1)
        r=dict(case=name,strategy=strat,budget=B,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(np.sqrt(e.sum()/nr.sum())),
               trans=int(transition_cells(m,eq)),cells=int(touched.sum()),
               extent=float(np.max(np.abs(X[touched]-np.array(c)),0).max()) if touched.any() else 0.0)
        res.append(r); print(r,flush=True); sels[f'{name}_{strat}_{B}']=eq
    go('Q4',np.zeros(m.ne,bool),0)
    for B in budgets+([800,1600] if name=='strip' else []):  # the longer budgets of the elongated domain
        go('obstruction',select_obstruction(m,B,gains),B)
        go('no-transition',select_no_transition(m,B,gains),B)
json.dump(res,open('local_results.json','w'),indent=1); np.savez('local_sel.npz',**sels)
