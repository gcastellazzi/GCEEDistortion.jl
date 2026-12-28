import numpy as np, json, time, sys
from hier import *
from plate import *
from design import *
u=kirsch(); g=fd_grad(u); Hf=fd_hess(u)
res=[]
def run(n, fracs, cond=False):
    V,C,flag=ogrid2(n); m=Mesh(V,C); hf=hole_faces(C,flag)
    gains=channel_gains(m,Hf)
    def go(name,eq,frac):
        P=Problem(m,eq,u,g,np.flatnonzero(flag==2),(*hf,np.zeros(2)))
        U,UI=P.solve(); e,nr=P.errors(U); ei,_=P.errors(UI)
        r=dict(n=n,strategy=name,frac=frac,edges=int(eq.sum()),dofs=int(P.free.sum()),
               Eh=float(np.sqrt(e.sum()/nr.sum())),EI=float(np.sqrt(ei.sum()/nr.sum())))
        if cond: r['cond']=float(P.cond())
        res.append(r); print(r,flush=True)
    go('Q4',np.zeros(m.ne,bool),0.0); go('Q8',np.ones(m.ne,bool),1.0)
    for f in fracs:
        B=int(round(f*m.ne))
        go('zone',select_zone(m,B,np.zeros(2)),f)
        go('indicator',select_indicator(m,B,gains),f)
        go('obstruction',select_obstruction(m,B,gains),f)
    json.dump(res,open('plate_results.json','w'),indent=1)
fr=(0.05,0.1,0.2,0.3,0.5,0.7)
run(16,fr,cond=True)
run(32,fr,cond=False)
run(64,(0.1,0.2,0.3,0.5),cond=False)
