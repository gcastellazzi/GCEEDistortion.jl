import numpy as np, json, itertools, time
from hier import *; from design import *
exec(open('run_bl.py').read().split('ub=lambda')[0])
m,bd=grid(3,0.35,0,seed=5)
fields={'dominant':(1.0,0.15),'balanced':(1.0,1.0)}
res=[]
for name,(a,b) in fields.items():
    u=lambda X,a=a,b=b: np.stack([0.5*a*X[:,0]**2+0.5*b*X[:,1]**2+0.3*X[:,0]**2*X[:,1], 0.2*a*X[:,0]*X[:,1]],1)
    g=fd_grad(u); f=body_force(u); gains=channel_gains(m,fd_hess(u))
    cache={}
    def Eh(eqset):
        key=tuple(sorted(eqset))
        if key not in cache:
            eq=np.zeros(m.ne,bool); eq[list(key)]=True
            P=Problem(m,eq,u,g,bd,None,f_fn=f); U,_=P.solve(); e,nr=P.errors(U); cache[key]=float(np.sqrt(e.sum()/nr.sum()))
        return cache[key]
    E0=Eh(())
    for k in (2,3,4,5):
        t=time.time()
        best=min(itertools.combinations(range(m.ne),k),key=lambda s: Eh(s)); Eb=Eh(best)
        # edge-marginal greedy on the true error
        cur=[]
        for _ in range(k):
            cand=[e for e in range(m.ne) if e not in cur]; e=min(cand,key=lambda e: Eh(cur+[e])); cur.append(e)
        Em=Eh(cur)
        po=np.flatnonzero(select_obstruction(m,k,gains)); Ep=Eh(po)
        pi=np.flatnonzero(select_indicator(m,k,gains)); Ei=Eh(pi)
        r=dict(field=name,budget=k,E0=E0,exhaustive=Eb,marginal=Em,pair_greedy=Ep,pair_edges=int(len(po)),indicator=Ei,ind_edges=int(len(pi)),
               best_set=[int(x) for x in best],time=time.time()-t)
        res.append(r); print({kk:(round(v,5) if isinstance(v,float) else v) for kk,v in r.items() if kk!='best_set'},flush=True)
json.dump(res,open('c2_results.json','w'),indent=1)
