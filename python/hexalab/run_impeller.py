"""Impeller campaign (H8): problem_definition.md. Validated pipeline: h8gram.py
reproduces the cavity values of the paper at n=8."""
import sys,os,json,time,numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from h8gram import *; from fields import *; from hexio import read, corner_sj
ROOT=os.environ.get('HEXALAB','hexalab')+'/datasets/2026 - HexOpt - Efficient and Robust Hexahedral Mesh Optimization/'
V0,H=read(ROOT+'impeller.vtk'); V1,H1=read(ROOT+'impellerOpt.vtk'); assert np.array_equal(H,H1)
rad=np.hypot(V0[:,1],V0[:,2]); i=np.argmax(rad); p=V0[i]; er=np.array([0,p[1],p[2]])/rad[i]
SRC={'rim':(p+0.4*er,er),'axis':(np.array([V0[:,0].min()-0.4,0,0]),np.array([0,1.,0]))}
ex=np.array([1.,0,0]); amp=1e-2
def fields_of(x0,e_r):
    e_t=np.cross(ex,e_r)
    return {'axial':lambda A,X: kelvin_series(A,X,x0,amp*ex),'radial':lambda A,X: kelvin_series(A,X,x0,amp*e_r),
            'tangential':lambda A,X: kelvin_series(A,X,x0,amp*e_t),'dilatation':lambda A,X: dilat_series(A,X,x0,amp)}
def spearman(a,b):
    ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); return float(np.corrcoef(ra,rb)[0,1])
def topk(err,ind,frac=0.01):
    k=max(1,int(round(frac*len(err)))); return len(set(np.argsort(-err)[:k])&set(np.argsort(-ind)[:k]))/k
res={}; cells={}
fixed=boundary_nodes(H)
worst=np.argsort(corner_sj(V0,H).min(1))[:200]
for tag,V in (('orig',V0),('opt',V1)):
    t0=time.time(); sjc=corner_sj(V,H).min(1); sjs,icn=quality(V,H); ch=chi_fast2(V,H); S=System(V,H,fixed)
    print(tag,'geometry+factor',f'{time.time()-t0:.0f}s','cornerSJ',sjc.min().round(3),'sampledSJ',sjs.min().round(3),'qICN',icn.min().round(3),'maxchi',ch.max().round(2))
    cells[tag]=dict(sj_corner=sjc,sj=sjs,icn=icn,chi=ch)
    for sn,(x0,e_r) in SRC.items():
        for fn,sf in fields_of(x0,e_r).items():
            Un,_=value_grad(sf,V); U,rr=S.solve(Un)
            r=cell_errors(V,H,U,lambda X:value_grad(sf,X),lambda X:taylor(sf,X,TAYLOR_H8,3))
            EI=np.sqrt(r['EI'].sum()); En=np.sqrt(r['En'].sum())
            dens=r['EI']/r['vol']; thd=r['theta']/r['vol']
            row=dict(EI_rel=EI/En,Eh_rel=np.sqrt(r['Eh'].sum())/En,theta_EI=np.sqrt(r['theta'].sum())/EI,diag_EI=np.sqrt(r['diag'].sum())/EI,
                     rho_theta=float(np.corrcoef(np.sqrt(r['theta']),np.sqrt(r['EI']))[0,1]),
                     worst200=float(r['EI'][worst].sum()/r['EI'].sum()),
                     sp_sj=spearman(dens,1-sjc),sp_icn=spearman(dens,1-icn),sp_chi=spearman(dens,ch),sp_theta=spearman(dens,thd),
                     top_sj=topk(dens,1-sjc),top_icn=topk(dens,1-icn),top_chi=topk(dens,ch),top_theta=topk(dens,thd),residual=rr)
            res[(tag,sn,fn)]=row; cells[tag][(sn,fn)]=dict(EI=r['EI'],Eh=r['Eh'],theta=r['theta'],vol=r['vol'])
            print(f" {sn:4s} {fn:10s} EI {row['EI_rel']:.4f} Eh {row['Eh_rel']:.4f} th/EI {row['theta_EI']:.4f} diag/EI {row['diag_EI']:.4f} rho {row['rho_theta']:.4f} w200 {row['worst200']:.2f} sp(sj,icn,chi,th)=({row['sp_sj']:+.2f},{row['sp_icn']:+.2f},{row['sp_chi']:+.2f},{row['sp_theta']:+.2f}) top1%=({row['top_sj']:.2f},{row['top_icn']:.2f},{row['top_chi']:.2f},{row['top_theta']:.2f}) res {rr:.0e}",flush=True)
json.dump({'|'.join(k):v for k,v in res.items()},open('impeller_results.json','w'),indent=1)
np.savez_compressed('impeller_cells.npz',**{f'{t}_{k}':v for t in cells for k,v in cells[t].items() if isinstance(k,str)},
    **{f'{t}_{k[0]}_{k[1]}_{q}':cells[t][k][q] for t in cells for k in cells[t] if isinstance(k,tuple) for q in cells[t][k]})
# change of local error vs change of quality
dsj=cells['opt']['sj_corner']-cells['orig']['sj_corner']; mv=np.abs(dsj)>1e-3
for sn in SRC:
    for fn in ('axial','radial','tangential','dilatation'):
        a=cells['orig'][(sn,fn)]; b=cells['opt'][(sn,fn)]
        dl=np.log(b['EI']/b['vol'])-np.log(a['EI']/a['vol'])
        print('dSJ-dlog e',sn,fn,round(float(np.corrcoef(dsj[mv],dl[mv])[0,1]),3))
