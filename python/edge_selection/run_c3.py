import numpy as np, json, time
from hier import *; from design import *; from plate import *
def recovered_hessian(P, U):
    """ZZ-type recovery on a Q4 solution: cell-centre gradients averaged to the vertices
    (area weights), then the gradient of the bilinear interpolant of the recovered gradient
    at each cell centre. Returns H (cells, i, a, b)."""
    m=P.m; dim=2; Uv=U.reshape(-1,dim)
    N,dN=shapes(2,np.zeros((1,2))); Pc=m.V[m.C]
    J=np.einsum('cad,ak->cdk',Pc,dN[0,:4,:]); Ji=np.linalg.inv(J); dj=np.abs(np.linalg.det(J))
    G=np.einsum('bk,ckd->cbd',dN[0,:4,:],Ji)                  # (c,4,dim)
    gc=np.einsum('cbd,cbi->cid',G,Uv[m.C])                      # cell-centre gradient
    acc=np.zeros((len(m.V),dim,dim)); w=np.zeros(len(m.V))
    for k in range(4):
        np.add.at(acc,m.C[:,k],gc*dj[:,None,None]); np.add.at(w,m.C[:,k],dj)
    gv=acc/w[:,None,None]
    H=np.einsum('cbd,cbia->ciad',G,gv[m.C])                     # d/dx_d of recovered du_i/dx_a
    return 0.5*(H+H.transpose(0,1,3,2))
u=kirsch(); g=fd_grad(u); res=[]
for n in (16,32,64):
    V,C,flag=ogrid2(n); m=Mesh(V,C); hf=hole_faces(C,flag); dn=np.flatnonzero(flag==2)
    t0=time.time(); P0=Problem(m,np.zeros(m.ne,bool),u,g,dn,(*hf,np.zeros(2))); U0,_=P0.solve(); t_q4=time.time()-t0
    t0=time.time(); Hr=recovered_hessian(P0,U0); t_rec=time.time()-t0
    X,T,h,vol=cell_frames(m)
    udd=np.einsum('cad,ciab,cbd->cid',T,Hr,T); gains_r=(udd**2).sum(1)*h**2*vol[:,None]/12
    gains_e=channel_gains(m,fd_hess(u))
    for f in (0.1,0.2,0.5):
        B=int(round(f*m.ne))
        for lab,gn in (('recovered',gains_r),('exact',gains_e)):
            t0=time.time(); eq=select_obstruction(m,B,gn); t_sel=time.time()-t0
            t0=time.time(); P=Problem(m,eq,u,g,dn,(*hf,np.zeros(2))); U,_=P.solve(); t_sol=time.time()-t0
            e,nr=P.errors(U)
            r=dict(n=n,frac=f,hessian=lab,edges=int(eq.sum()),dofs=int(P.free.sum()),Eh=float(np.sqrt(e.sum()/nr.sum())),t_q4=t_q4,t_recovery=t_rec,t_select=t_sel,t_solve=t_sol)
            res.append(r); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
        eqz=select_zone(m,B,np.zeros(2)); P=Problem(m,eqz,u,g,dn,(*hf,np.zeros(2))); U,_=P.solve(); e,nr=P.errors(U)
        res.append(dict(n=n,frac=f,hessian='zone',Eh=float(np.sqrt(e.sum()/nr.sum())),dofs=int(P.free.sum()))); print('zone',n,f,round(float(np.sqrt(e.sum()/nr.sum())),5))
json.dump(res,open('c3_results.json','w'),indent=1)
