import numpy as np, json
from incl import *; from design import *
n=16; V,C,mat,flag=mesh_inclusion(n); m=Mesh(V,C); Ecell=np.where(mat==1,10.0,1.0)
u_dir,eps=far_field(); dn=lambda W: np.flatnonzero(np.max(np.abs(W),1)>1-1e-9)
ref=Reference(m,Ecell,u_dir,dn,sref=4); g0=lambda X: np.zeros((len(X),2,2))
iface=V[flag==1]; cen=V[C].mean(1)
dist=np.min(np.linalg.norm(cen[:,None,:]-iface[None],axis=2),1)
def zone_iface(B):
    eq=np.zeros(m.ne,bool)
    for c in np.argsort(dist):
        new=~eq[m.ce[c]]
        if eq.sum()+new.sum()>B: break
        eq[m.ce[c]]=True
    return eq
res=json.load(open('incl_results.json')); res=[r for r in res if r['strategy']!='zone']
for f in (0.05,0.1,0.2,0.3,0.5):
    eq=zone_iface(int(round(f*m.ne)))
    P=Problem(m,eq,u_dir,g0,dn(V),None,E=Ecell); U,_=P.solve()
    r=dict(strategy='zone',frac=f,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(ref.error(P,U)),trans=int(transition_cells(m,eq)))
    res.append(r); print(r,flush=True)
for r in res: r['Eh']=float(r['Eh'])
json.dump(res,open('incl_results.json','w'),indent=1)
