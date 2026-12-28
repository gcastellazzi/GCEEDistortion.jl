import numpy as np, json
from hier import *; from design import *; from localerr import local_EI2; from plate import *
exec(open('run_bl.py').read().split('ub=lambda')[0])
_,_,ed=refdata(2)
def exact_scores(m,u,g):
    none=np.zeros((len(m.C),4),bool); e0=local_EI2(m,u,g,none); out=[]
    for d in range(2):
        a=np.zeros((len(m.C),4),bool); a[:,[k for k,(dd,s) in enumerate(ed) if dd==d]]=True
        out.append(np.maximum(e0-local_EI2(m,u,g,a),0.0))
    return np.array(out).T
def sheared(n,s=0.8):
    x=np.linspace(0,1,n+1); X,Y=np.meshgrid(x,x,indexing='ij'); V=np.stack([X.ravel()+s*Y.ravel(),Y.ravel()*0.25],1)
    C=np.array([[i*(n+1)+j,(i+1)*(n+1)+j,(i+1)*(n+1)+j+1,i*(n+1)+j+1] for i in range(n) for j in range(n)])
    m=Mesh(V,C); P=m.V[m.edges]; bd=np.flatnonzero(np.isin(np.arange(len(V)),np.r_[np.arange(0,len(V),n+1),np.arange(n,len(V),n+1),np.arange(n+1),np.arange(len(V)-n-1,len(V))]))
    return m,bd
res=[]
cases=[]
ub=lambda X: np.stack([np.sin(20*X[:,0])*np.exp(-X[:,1]),0*X[:,0]],1)
m,bd=grid(32,0.6,1); cases.append(('boundary layer, perturbed',m,bd,ub,None))
uk=kirsch(); V,C,flag=ogrid2(32); mp=Mesh(V,C); cases.append(('plate, n=32',mp,np.flatnonzero(flag==2),uk,(*hole_faces(C,flag),np.zeros(2))))
ug=lambda X: np.stack([np.exp(-20*((X[:,0]-0.9)**2+4*(X[:,1]-0.12)**2)),np.sin(3*X[:,0]+5*X[:,1])],1)
ms,bds=sheared(32); cases.append(('sheared grid',ms,bds,ug,None))
for name,m,bd,u,neu in cases:
    g=fd_grad(u); f=None if neu is not None else body_force(u)
    S={'heuristic (2)':channel_gains(m,fd_hess(u)),'exact local':exact_scores(m,u,g)}
    for frac in (0.1,0.2,0.3):
        B=int(round(frac*m.ne)); row=dict(case=name,frac=frac)
        sel={}
        for k,sc in S.items():
            eq=select_obstruction(m,B,sc); sel[k]=eq
            P=Problem(m,eq,u,g,bd,neu,f_fn=f); U,_=P.solve(); e,nr=P.errors(U); row[k]=float(np.sqrt(e.sum()/nr.sum()))
        eqz=select_zone(m,B,m.V.mean(0)) ; P=Problem(m,eqz,u,g,bd,neu,f_fn=f); U,_=P.solve(); e,nr=P.errors(U); row['zone']=float(np.sqrt(e.sum()/nr.sum()))
        a,b=sel['heuristic (2)'],sel['exact local']; row['overlap']=float((a&b).sum()/max(a.sum(),1))
        res.append(row); print(row,flush=True)
json.dump(res,open('score_results.json','w'),indent=1)
