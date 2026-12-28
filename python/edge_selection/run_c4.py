import numpy as np, json
from hier import *; from design import *
out=[]
# locality
exec(open('run_local.py').read().split('res=[]')[0])
L=json.load(open('local_results.json'))
for case,nx,Lx,c in (('square',32,1.0,(0.5,0.5)),('strip',320,10.0,(5.0,0.5))):
    m,bd=rect(nx,32,Lx,1.0); u=lambda X,c=c: np.stack([np.exp(-100*((X[:,0]-c[0])**2+(X[:,1]-c[1])**2)),0*X[:,0]],1)
    gains=channel_gains(m,fd_hess(u)); g=fd_grad(u); f=body_force(u)
    for r in [r for r in L if r['case']==case and r['strategy']=='no-transition']:
        eq=select_obstruction(m,r['edges'],gains); P=Problem(m,eq,u,g,bd,None,f_fn=f); U,_=P.solve(); e,nr=P.errors(U)
        o=dict(test='locality',case=case,budget=r['budget'],notr_edges=r['edges'],notr_dofs=r['dofs'],notr_Eh=r['Eh'],obs_edges=int(eq.sum()),obs_dofs=int(P.free.sum()),obs_Eh=float(np.sqrt(e.sum()/nr.sum())))
        out.append(o); print(o,flush=True)
# boundary layer
exec(open('run_bl.py').read().split('res=[]')[0])
B=json.load(open('bl_results.json'))
for meshname,amp,sm in (('regular',0.0,0),('perturbed',0.6,1)):
    m,bd=grid(32,amp,sm); gains=channel_gains(m,Hb)
    for r in [r for r in B if r['mesh']==meshname and r['strategy']=='no-transition']:
        eq=select_obstruction(m,r['edges'],gains); P=Problem(m,eq,ub,gb,bd,None,f_fn=fb); U,_=P.solve(); e,nr=P.errors(U)
        o=dict(test='bl',case=meshname,frac=r['frac'],notr_edges=r['edges'],notr_dofs=r['dofs'],notr_Eh=r['Eh'],obs_edges=int(eq.sum()),obs_dofs=int(P.free.sum()),obs_Eh=float(np.sqrt(e.sum()/nr.sum())))
        out.append(o); print(o,flush=True)
json.dump(out,open('c4_results.json','w'),indent=1)
