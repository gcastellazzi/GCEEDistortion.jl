import numpy as np, json
exec(open('run_bl.py').read().split('res=[]')[0])
out=[]
for meshname,amp,sm in (('regular',0.0,0),('perturbed',0.6,1)):
    m,bd=grid(32,amp,sm); gains=channel_gains(m,Hb)
    for B in (198,396,627):
        eq=select_obstruction(m,B,gains)
        P=Problem(m,eq,ub,gb,bd,None,f_fn=fb); U,UI=P.solve(); e,nr=P.errors(U)
        r=dict(mesh=meshname,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(np.sqrt(e.sum()/nr.sum())))
        out.append(r); print(r,flush=True)
json.dump(out,open('bl_eq_results.json','w'),indent=1)
