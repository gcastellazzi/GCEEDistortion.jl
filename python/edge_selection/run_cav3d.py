import numpy as np, json, time
from hier import *
from design import *
from cavity_rev import cavity_mesh  # sets the path of the shared modules
from fields import cavity_series, value_grad, taylor
from cavity_rev import cavity_mesh, LOADS
exec(open('test_hier.py').read().split('# patch test')[0].split('def cav_problem')[0])
from test_hier import cav_problem
V,H,flag,ss=cavity_mesh(8); m=Mesh(V,H); res=[]
ex=[(2,0,0),(0,2,0),(0,0,2),(1,1,0),(0,1,1),(1,0,1)]
for load in ('axis','hydrostatic'):
    S=LOADS[load]; sf=lambda A,X,S=S: cavity_series(A,X,S)
    def Hf(X):
        c=taylor(sf,np.asarray(X,float),ex,2)            # (n,6,3)
        Hs=np.zeros((len(X),3,3,3))
        for k,e in enumerate(ex):
            idx=[i for i in range(3) for _ in range(e[i])]
            a,b=idx
            if a==b: Hs[:,:,a,a]=2*c[:,k,:]
            else: Hs[:,:,a,b]=c[:,k,:]; Hs[:,:,b,a]=c[:,k,:]
        return Hs
    gains=channel_gains(m,Hf)
    def go(name,eq,frac):
        t=time.time(); P=cav_problem(V,H,flag,eq,S)
        U,UI=P.solve(); e,nr=P.errors(U); ei,_=P.errors(UI)
        r=dict(load=load,strategy=name,frac=frac,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(np.sqrt(e.sum()/nr.sum())),EI=float(np.sqrt(ei.sum()/nr.sum())),time=time.time()-t)
        res.append(r); print(r,flush=True); json.dump(res,open('cav3d_results.json','w'),indent=1)
    go('H8',np.zeros(m.ne,bool),0.0)
    for f in (0.1,0.2,0.4):
        B=int(round(f*m.ne))
        go('zone',select_zone(m,B,np.zeros(3)),f)
        go('indicator',select_indicator(m,B,gains),f)
        go('obstruction',select_obstruction(m,B,gains),f)
    go('H20',np.ones(m.ne,bool),1.0)
