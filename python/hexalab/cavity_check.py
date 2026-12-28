"""Validation: rebuild the H8 O-grid of GCEEDistortion (cavity_mesh) at n=8, g=1 and
compare with the paper (q_ICN^min 0.499, max chi 4.99, theta/E_I 0.990-0.995)."""
import sys,os,time,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from h8gram import *; from fields import *
def oblock(axis,sign,u,v,s,a,L,g):
    idx=[i for i in range(3) if i!=axis]; p=np.zeros(3); p[axis]=sign; p[idx[0]]=np.tan(u*np.pi/4); p[idx[1]]=np.tan(v*np.pi/4)
    t=s**g; return (1-t)*a*p/np.linalg.norm(p)+t*L*p
def cavity_mesh(n,a=0.4,L=1.0,g=1.0):
    off=(REF+1)/2; ids={}; pts=[]; flag=[]
    def node(axis,sign,fi,fj,fk):
        s=fk/n; x=oblock(axis,sign,-1+2*fi/n,-1+2*fj/n,s,a,L,g); key=tuple(np.round(x*1e9).astype(np.int64))
        if key not in ids: ids[key]=len(pts); pts.append(x); flag.append(1 if s==0 else (2 if s==1 else 0))
        return ids[key]
    _,dN0=shapes(np.zeros((1,3))); rows=[]
    for axis in range(3):
        for sign in (-1,1):
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        c=[node(axis,sign,i+off[q,0],j+off[q,1],k+off[q,2]) for q in range(8)]
                        X=np.array([pts[q] for q in c]); o=off[:,[1,0,2]] if np.linalg.det(X.T@dN0[0])<0 else off
                        rows.append([node(axis,sign,i+o[q,0],j+o[q,1],k+o[q,2]) for q in range(8)])
    return np.array(pts),np.array(rows),np.array(flag)
V,H,flag=cavity_mesh(8); print('cells',len(H),'nodes',len(V))
sj,icn=quality(V,H); t0=time.time(); ch=chi_fast2(V,H); print('qSJ',sj.min().round(3),'qICN',icn.min().round(3),'max chi',ch.max().round(2),f'{time.time()-t0:.0f}s')
sysm=System(V,H,np.flatnonzero(flag==2))
s=1e-3
def d(v): w=np.array(v,float); w/=np.linalg.norm(w); return np.outer(w,w)
loads={'axis':s*d([0,0,1]),'edge':s*d([1,0,1]),'corner':s*d([1,1,1]),'hydrostatic':s*np.eye(3),'shear':s*np.array([[0,1,0],[1,0,0],[0,0,0.]])}
for nm,S in loads.items():
    sf=lambda A,X,S=S: cavity_series(A,X,S)
    Un,_=value_grad(sf,V); U,res=sysm.solve(Un)
    r=cell_errors(V,H,U,lambda X:value_grad(sf,X),lambda X:taylor(sf,X,TAYLOR_H8,3))
    EI=np.sqrt(r['EI'].sum()); print(f"{nm:12s} Eh={np.sqrt(r['Eh'].sum()):.4e} rel={np.sqrt(r['Eh'].sum()/r['En'].sum()):.4f} th/EI={np.sqrt(r['theta'].sum())/EI:.4f} diag/EI={np.sqrt(r['diag'].sum())/EI:.4f} rho={np.corrcoef(np.sqrt(r['theta']),np.sqrt(r['EI']))[0,1]:.4f} res={res:.1e}")
