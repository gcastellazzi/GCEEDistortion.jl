import numpy as np, json
from hier import *; from design import *; from localerr import local_EI2
from plate import *
from scipy.stats import spearmanr
exec(open('run_bl.py').read().split('ub=lambda')[0])
_,_,ed=refdata(2)
def check(name,m,u):
    g=fd_grad(u); H=fd_hess(u); gains=channel_gains(m,H)
    none=np.zeros((len(m.C),4),bool); e0=local_EI2(m,u,g,none)
    out=[]
    for d in range(2):
        act=np.zeros((len(m.C),4),bool); act[:,[k for k,(dd,s) in enumerate(ed) if dd==d]]=True
        out.append(e0-local_EI2(m,u,g,act))
    act=np.array(out).T                       # actual reduction (c,d)
    mask=gains.ravel()>1e-6*gains.max()
    rho=spearmanr(gains.ravel()[mask],act.ravel()[mask]).correlation
    ratio=act.ravel()[mask]/gains.ravel()[mask]
    # aspect and skew statistics
    X,T,h,vol=cell_frames(m); asp=h.max(1)/h.min(1); skew=np.degrees(np.arccos(np.abs(np.einsum('cd,cd->c',T[:,:,0],T[:,:,1]))))
    # does the ranking choose the right direction per cell?
    agree=(np.argmax(gains,1)==np.argmax(act,1))[gains.max(1)>1e-3*gains.max()].mean()
    r=dict(case=name,spearman=float(rho),ratio_median=float(np.median(ratio)),ratio_p10=float(np.percentile(ratio,10)),ratio_p90=float(np.percentile(ratio,90)),
           dir_agree=float(agree),aspect_max=float(asp.max()),angle_min=float(skew.min()))
    print(r); return r
res=[]
ub=lambda X: np.stack([np.sin(20*X[:,0])*np.exp(-X[:,1]),0*X[:,0]],1)
m,_=grid(32,0.6,1); res.append(check('boundary layer, perturbed',m,ub))
V,C,flag=ogrid2(16,g=1.0); res.append(check('plate, uniform O-grid',Mesh(V,C),kirsch()))
V,C,flag=ogrid2(16,g=3.0); res.append(check('plate, graded O-grid g=3',Mesh(V,C),kirsch()))
# oblique sheared grid
def sheared(n,s=0.8):
    x=np.linspace(0,1,n+1); X,Y=np.meshgrid(x,x,indexing='ij'); V=np.stack([X.ravel()+s*Y.ravel(),Y.ravel()*0.25],1)
    C=np.array([[i*(n+1)+j,(i+1)*(n+1)+j,(i+1)*(n+1)+j+1,i*(n+1)+j+1] for i in range(n) for j in range(n)]); return Mesh(V,C)
ug=lambda X: np.stack([np.exp(-20*((X[:,0]-0.9)**2+4*(X[:,1]-0.12)**2)),np.sin(3*X[:,0]+5*X[:,1])],1)
res.append(check('sheared and stretched grid',sheared(24),ug))
json.dump(res,open('c1_results.json','w'),indent=1)
