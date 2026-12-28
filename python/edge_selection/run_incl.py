import numpy as np, json, time
from incl import *; from design import *
n=16; V,C,mat,flag=mesh_inclusion(n); m=Mesh(V,C)
Ecell=np.where(mat==1,10.0,1.0)
u_dir,eps=far_field()
dn=lambda W: np.flatnonzero(np.max(np.abs(W),1)>1-1e-9)
t=time.time(); ref=Reference(m,Ecell,u_dir,dn,sref=4); print('reference dofs',ref.P.free.sum(),time.time()-t,flush=True)
t=time.time(); gains=gains_from_reference(m,ref); print('gains',time.time()-t,flush=True)
np.save('incl_gains.npy',gains)
g0=lambda X: np.zeros((len(X),2,2))
res=[]
def go(name,eq,frac):
    P=Problem(m,eq,u_dir,g0,dn(V),None,E=Ecell); U,_=P.solve()
    r=dict(strategy=name,frac=frac,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=ref.error(P,U),trans=int(transition_cells(m,eq)))
    res.append(r); print(r,flush=True); json.dump(res,open('incl_results.json','w'),indent=1)
    return eq
go('Q4',np.zeros(m.ne,bool),0); go('Q8',np.ones(m.ne,bool),1)
sel={}
for f in (0.05,0.1,0.2,0.3,0.5):
    B=int(round(f*m.ne))
    sel[('obstruction',f)]=go('obstruction',select_obstruction(m,B,gains),f)
    sel[('no-transition',f)]=go('no-transition',select_no_transition(m,B,gains),f)
    sel[('indicator',f)]=go('indicator',select_indicator(m,B,gains),f)
    sel[('zone',f)]=go('zone',select_zone(m,B,np.zeros(2)),f)
np.savez('incl_sel.npz',**{f'{k[0]}_{k[1]}':v for k,v in sel.items()})
