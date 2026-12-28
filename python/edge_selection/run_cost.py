import numpy as np, json, time
from hier import *; from plate import *; from design import *
res=[]
def rec(case,strat,frac,P,eq,t_sel,t_solve,U):
    e,nr=P.errors(U)
    r=dict(case=case,strategy=strat,frac=frac,edges=int(eq.sum()),dofs=int(P.free.sum()),nnz=int(P.A.nnz),
           Eh=float(np.sqrt(e.sum()/nr.sum())),t_sel=t_sel,t_solve=t_solve)
    res.append(r); print(r,flush=True)
fr=(0.05,0.1,0.2,0.3,0.5,0.7)
# plate n=32
u=kirsch(); g=fd_grad(u); Hf=fd_hess(u)
V,C,flag=ogrid2(32); m=Mesh(V,C); hf=hole_faces(C,flag); gains=channel_gains(m,Hf)
def goP(name,sel,frac):
    t0=time.perf_counter(); eq=sel(); t1=time.perf_counter()
    P=Problem(m,eq,u,g,np.flatnonzero(flag==2),(*hf,np.zeros(2))); U,_=P.solve(); t2=time.perf_counter()
    rec('plate32',name,frac,P,eq,t1-t0,t2-t1,U)
goP('Q4',lambda:np.zeros(m.ne,bool),0.0); goP('Q8',lambda:np.ones(m.ne,bool),1.0)
for f in fr:
    B=int(round(f*m.ne))
    goP('zone',lambda:select_zone(m,B,np.zeros(2)),f)
    goP('indicator',lambda:select_indicator(m,B,gains),f)
    goP('no-transition',lambda:select_no_transition(m,B,gains),f)
    goP('directional',lambda:select_obstruction(m,B,gains),f)
# bump on the square
from run_local_helpers import rect
m,bd=rect(32,32,1.0,1.0); c=(0.5,0.5)
phi=lambda X: np.exp(-100*((X[:,0]-c[0])**2+(X[:,1]-c[1])**2))
ub=lambda X: np.stack([phi(X),0*X[:,0]],1)
gb=channel_gains(m,fd_hess(ub)); gg=fd_grad(ub); fb=body_force(ub)
def goB(name,sel,frac):
    t0=time.perf_counter(); eq=sel(); t1=time.perf_counter()
    P=Problem(m,eq,ub,gg,bd,None,f_fn=fb); U,_=P.solve(); t2=time.perf_counter()
    rec('bump',name,frac,P,eq,t1-t0,t2-t1,U)
goB('Q4',lambda:np.zeros(m.ne,bool),0.0); goB('Q8',lambda:np.ones(m.ne,bool),1.0)
for f in (0.025,0.05,0.1,0.2,0.3):
    B=int(round(f*m.ne))
    goB('zone',lambda:select_zone(m,B,np.array(c)),f)
    goB('indicator',lambda:select_indicator(m,B,gb),f)
    goB('no-transition',lambda:select_no_transition(m,B,gb),f)
    goB('directional',lambda:select_obstruction(m,B,gb),f)
json.dump(res,open('cost_results.json','w'),indent=1)
