import numpy as np, time
from hier import *
from cavity_rev import cavity_mesh, LOADS, twist
from fields import cavity_series, value_grad
def cav_problem(V,H,flag,equip,S,nq=4):
    m=Mesh(V,H)
    sf=lambda A,X: cavity_series(A,X,S)
    u_fn=lambda X: value_grad(sf,np.asarray(X,float))[0]
    g_fn=lambda X: value_grad(sf,np.asarray(X,float))[1]
    # cavity faces: cells with 4 vertices flagged 1 on a face
    cells=[];ax=[];sg=[]
    for c in range(len(H)):
        f=flag[H[c]]==1
        if f.sum()==4:
            for k in range(3):
                for s in (-1,1):
                    idx=np.flatnonzero(REF3[:,k]==s)
                    if f[idx].all(): cells.append(c);ax.append(k);sg.append(s)
    P=Problem(m,equip(m) if callable(equip) else equip,u_fn,g_fn,np.flatnonzero(flag==2),(cells,ax,sg,np.zeros(3)),nq=nq)
    return P
# patch test: linear field
V,H,flag,ss=cavity_mesh(4); V=twist(V,H,flag,30)
m=Mesh(V,H); A=np.array([[1e-3,2e-4,0],[0,-5e-4,3e-4],[1e-4,0,2e-4]])
u_fn=lambda X: np.asarray(X)@A.T; g_fn=lambda X: np.broadcast_to(A,(len(X),3,3)).copy()
cells=[];ax=[];sg=[]
for c in range(len(H)):
    f=flag[H[c]]==1
    if f.sum()==4:
        for k in range(3):
            for s in (-1,1):
                idx=np.flatnonzero(REF3[:,k]==s)
                if f[idx].all(): cells.append(c);ax.append(k);sg.append(s)
for frac in (0.0,0.5,1.0):
    eq=np.random.default_rng(1).random(m.ne)<frac
    P=Problem(m,eq,u_fn,g_fn,np.flatnonzero(flag==2),(cells,ax,sg,np.zeros(3)))
    U,UI=P.solve(); e,n=P.errors(U); print('patch',frac,np.sqrt(e.sum()/n.sum()))
# H20 comparison n=8 axis theta 0
t=time.time()
V,H,flag,ss=cavity_mesh(8)
for name,eqf in (('H8',lambda m: np.zeros(m.ne,bool)),('H20',lambda m: np.ones(m.ne,bool))):
    P=cav_problem(V,H,flag,eqf,LOADS['axis'])
    U,UI=P.solve(); e,n=P.errors(U); ei,_=P.errors(UI)
    print(name,'dofs',P.free.sum(),'Eh/n',np.sqrt(e.sum()/n.sum()),'EI/n',np.sqrt(ei.sum()/n.sum()),time.time()-t,flush=True)
