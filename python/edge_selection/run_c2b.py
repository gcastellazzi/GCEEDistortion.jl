import numpy as np, json, itertools, time, heapq
from hier import *; from design import *
exec(open('run_bl.py').read().split('ub=lambda')[0])
m,bd=grid(3,0.35,0,seed=5)
onb=np.isin(m.edges[:,0],bd)&np.isin(m.edges[:,1],bd); inner=np.flatnonzero(~onb)
def pair_greedy_free(m,budget,gains,free_mask):
    """pairs cost only their not-yet-equipped free edges; Dirichlet edges come for free"""
    E=edges_along(m); eq=~free_mask.copy(); used=0; heap=[]
    cost=lambda c,d: int((~eq[E[c][d]]).sum())
    for c in range(len(m.C)):
        for d in range(2):
            k=cost(c,d)
            if k>0: heapq.heappush(heap,(-gains[c,d]/k,c,d,k))
    while heap and used<budget:
        _,c,d,k=heapq.heappop(heap); cur=cost(c,d)
        if cur==0: continue
        if cur!=k: heapq.heappush(heap,(-gains[c,d]/cur,c,d,cur)); continue
        if used+cur>budget: continue
        eq[E[c][d]]=True; used+=cur
        for c2 in range(len(m.C)):
            for d2 in range(2):
                k2=cost(c2,d2)
                if k2>0: heapq.heappush(heap,(-gains[c2,d2]/k2,c2,d2,k2))
    return eq
res=[]
for name,(a,b) in {'dominant':(1.0,0.15),'balanced':(1.0,1.0)}.items():
    u=lambda X,a=a,b=b: np.stack([0.5*a*X[:,0]**2+0.5*b*X[:,1]**2+0.3*X[:,0]**2*X[:,1], 0.2*a*X[:,0]*X[:,1]],1)
    g=fd_grad(u); f=body_force(u); gains=channel_gains(m,fd_hess(u)); cache={}
    def Eh(s):
        key=tuple(sorted(s))
        if key not in cache:
            eq=onb.copy(); eq[list(key)]=True
            P=Problem(m,eq,u,g,bd,None,f_fn=f); U,_=P.solve(); e,nr=P.errors(U); cache[key]=float(np.sqrt(e.sum()/nr.sum()))
        return cache[key]
    for k in (2,3,4,6):
        best=min(itertools.combinations(inner,k),key=Eh); Eb=Eh(best)
        cur=[]
        for _ in range(k):
            e=min([e for e in inner if e not in cur],key=lambda e: Eh(cur+[e])); cur.append(e)
        eqp=pair_greedy_free(m,k,gains,~onb); sp=np.flatnonzero(eqp&~onb); Ep=Eh(sp)
        r=dict(field=name,budget=k,E0=Eh(()),exhaustive=Eb,marginal=Eh(cur),pair_greedy=Ep,pair_used=int(len(sp)))
        res.append(r); print({kk:(round(v,5) if isinstance(v,float) else v) for kk,v in r.items()},flush=True)
json.dump(res,open('c2b_results.json','w'),indent=1)
