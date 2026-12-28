"""Extended HexaLab study: the anc101 part meshed by four methods plus the HexOpt
pair. Interpolation level (no FE solve): E_I, Gram indicator, and how well each
cell measure ranks the cells that carry the error. Fields are defined per mesh,
relative to its own bounding box, so rankings are compared within a mesh."""
import sys,os,json,time,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from h8gram import *; from fields import *; from hexio import read, corner_sj; from anc_list import ANC,R
def quality_chunked(V,H,ch=8000):
    a,b=[],[]
    for s in range(0,len(H),ch): x,y=quality(V,H[s:s+ch]); a.append(x); b.append(y)
    return np.concatenate(a),np.concatenate(b)
def spearman(a,b):
    ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); return float(np.corrcoef(ra,rb)[0,1])
def topk(err,ind,frac=0.01):
    k=max(1,int(round(frac*len(err)))); return len(set(np.argsort(-err)[:k])&set(np.argsort(-ind)[:k]))/k
import argparse
ap=argparse.ArgumentParser(); ap.add_argument('--only',nargs='*'); ap.add_argument('--geometry-only',action='store_true'); ap.add_argument('--out',default='anc101_results.json')
args=ap.parse_args()
out={}
for name,f in ANC.items():
    if 'Adaptive' in name: continue          # background grid of the bounding cube, not the part alone
    if args.only and name not in args.only: continue
    t0=time.time(); V,H=read(R+f)
    lo,hi=V.min(0),V.max(0); ext=hi-lo; c=(lo+hi)/2; il=int(np.argmax(ext)); ish=int(np.argmin(ext))
    ell=ext[il]; V=(V-c)/ell                     # dimensionless: longest side 1, centred
    e_l=np.eye(3)[il]; e_s=np.eye(3)[ish]; x0=0.75*e_l
    sjc=corner_sj(V,H).min(1); sjs,icn=quality_chunked(V,H); ch=chi_fast2(V,H)
    flds={'Kelvin long':lambda A,X: kelvin_series(A,X,x0,1e-2*e_l),'Kelvin short':lambda A,X: kelvin_series(A,X,x0,1e-2*e_s),
          'dilatation':lambda A,X: dilat_series(A,X,x0,1e-2)}
    rows={}
    for fn,sf in ({} if args.geometry_only else flds).items():
        r=cell_errors(V,H,np.zeros((len(V),3)),lambda X:value_grad(sf,X),lambda X:taylor(sf,X,TAYLOR_H8,3))
        dens=r['EI']/r['vol']; thd=r['theta']/r['vol']; EI=np.sqrt(r['EI'].sum())
        rows[fn]=dict(EI_rel=float(EI/np.sqrt(r['En'].sum())),theta_EI=float(np.sqrt(r['theta'].sum())/EI),
            diag_EI=float(np.sqrt(r['diag'].sum())/EI),rho_theta=float(np.corrcoef(np.sqrt(r['theta']),np.sqrt(r['EI']))[0,1]),
            sp_sj=spearman(dens,1-sjc),sp_icn=spearman(dens,1-icn),sp_chi=spearman(dens,ch),sp_theta=spearman(dens,thd),
            top_sj=topk(dens,1-sjc),top_icn=topk(dens,1-icn),top_chi=topk(dens,ch),top_theta=topk(dens,thd))
    out[name]=dict(cells=int(len(H)),qSJ_corner_min=float(sjc.min()),qSJ_min=float(sjs.min()),qICN_min=float(icn.min()),
                   chi_max=float(ch.max()),below05=int((sjc<0.5).sum()),fields=rows)
    print(name,len(H),f"{time.time()-t0:.0f}s",json.dumps({k:{q:round(v,4) for q,v in d.items()} for k,d in rows.items()}),flush=True)
json.dump(out,open(args.out,'w'),indent=1)
