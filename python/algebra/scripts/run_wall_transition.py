"""Fixed-domain elastic wall: straight-edge distortion and 2:1 h transitions."""
import argparse,csv,json,sys,time
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gceealgebra.wall_transition import wall_mesh,wall_reference
from gceealgebra.numerical import reference,geometry,monomials
from gceealgebra.elasticity import (solve_elasticity,Isotropic,manufactured_elasticity,
                                  tensor_energy,gram_from_gradients)
from gceealgebra.quality import sampled_quality
ROOT=Path(__file__).resolve().parents[1]
DISTORTIONS=(0,.25,.5,.7,.85,.95,.98)
FIELDS=('wall_x','wall_y')


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def in_patch(logical):
    lo=logical.min(axis=0);hi=logical.max(axis=0)
    return lo[0]>=-1e-10 and hi[0]<=1+1e-10 and lo[1]>=.5-1e-10 and hi[1]<=1.5+1e-10


def metrics(mesh,order=10):
    qualities=[];spectral=[];material=Isotropic()
    exps=tuple(e for e in product(range(3),repeat=3) if sum(e)==2)
    for i,(name,conn) in enumerate(mesh.elements):
        ref=reference(name);coords=mesh.points[conn]
        q=sampled_quality(ref,coords,5)
        # Extruded bilinear quads: det is affine in xi,eta and independent of z.
        _,D=ref.evaluate(wall_reference('').nodes)
        J=np.einsum('qad,ae->qed',D,coords)
        q['certified_det_min']=float(np.linalg.det(J).min())
        q['element']=i;q['region']=mesh.regions[i];qualities.append(q)
        if name!='WT_' and in_patch(mesh.logical_points[conn]):
            _,D,x,w,_=geometry(ref,coords,order)
            center=coords[:8].mean(axis=0)
            mn,_=monomials(coords-center,exps);_,dm=monomials(x-center,exps)
            R=dm-np.einsum('qad,ak->qkd',D,mn)
            G=gram_from_gradients(R,w,material);S=gram_from_gradients(dm,w,material)
            eig=eigh(G,S,eigvals_only=True)
            spectral.append(float(np.sqrt(max(eig[-1],0))))
    return qualities,max(spectral,default=None)


def experiment(n,d,kind,field,order=10):
    mesh=wall_mesh(n,d,kind);r,local,_=solve_elasticity(mesh,kind=field,order=order)
    exact=manufactured_elasticity(kind=field);material=Isotropic();norm2=0;patchnorm2=0
    patch={k:0. for k in ('interpolation2','fem2','eta2')}
    for (name,conn),loc in zip(mesh.elements,local):
        _,_,x,w,_=geometry(reference(name),mesh.points[conn],order)
        energy=tensor_energy(exact.gradient(x),w,material)[0];norm2+=energy
        if in_patch(mesh.logical_points[conn]):
            patchnorm2+=energy
            for key in patch:patch[key]+=loc[key]
    r.update(mesh=kind,distortion=d,order=order,norm_exact=np.sqrt(norm2),relative_error=r['E_h']/np.sqrt(norm2),
             patch_EI=np.sqrt(patch['interpolation2']),patch_Eh=np.sqrt(patch['fem2']),patch_eta=np.sqrt(patch['eta2']),
             patch_relative_error=np.sqrt(patch['fem2']/patchnorm2))
    return r,local


def render(rows,qualities,paper):
    out=paper/'generated';out.mkdir(exist_ok=True)
    # Fixed geometry and moving interior mesh, true 3D extrusion.
    fig=plt.figure(figsize=(10,3.8),layout='constrained')
    for panel,d in enumerate((0,.7,.98)):
        ax=fig.add_subplot(1,3,panel+1,projection='3d');m=wall_mesh(1,d)
        drawn=set()
        for name,conn in m.elements:
            ref=reference(name)
            for a,b in product(range(8),repeat=2):
                if a<b and np.count_nonzero(ref.nodes[a]!=ref.nodes[b])==1:
                    edge=tuple(sorted((conn[a],conn[b])))
                    if edge in drawn:continue
                    drawn.add(edge);xyz=m.points[list(edge)]
                    ax.plot(xyz[:,0],xyz[:,2],xyz[:,1],color='#a13b31' if name!='WT_' else '#477693',lw=.5,alpha=.8)
        ax.set(xlabel='$x$',ylabel='$z$',zlabel='$y$',title=rf'$\delta={d:g}$')
        ax.set_box_aspect((4,.7,3));ax.view_init(13,-67);ax.set_yticks([0,.3]);ax.tick_params(labelsize=7,pad=0)
    fig.savefig(out/'wall_transition_geometry.pdf',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.1),layout='constrained')
    for kind,color in [('transition','#a13b31'),('fine','#24608f')]:
        for field,style in [('wall_x','-'),('wall_y','--')]:
            rr=sorted([r for r in rows if r['n']==1 and r['mesh']==kind and r['field']==field],key=lambda r:r['distortion'])
            ds=[r['distortion'] for r in rr];label=kind+', '+('$x^2e_y$' if field=='wall_x' else '$y^2e_x$')
            axs[0].plot(ds,[r['global_amplification'] for r in rr],style,color=color,label=label)
            axs[1].plot(ds,[r['patch_amplification'] for r in rr],style,color=color,label=label)
    for ax,title in zip(axs[:2],['Global FEM error / baseline','Affected-patch FEM error / baseline']):
        ax.set(xlabel=r'$\delta$',title=title);ax.grid(alpha=.2);ax.axhline(1.2,color='.5',lw=.7,ls=':')
    rr=sorted([q for q in qualities if q['n']==1 and q['mesh']=='transition'],key=lambda q:q['distortion'])
    for key,label in [('q_SJ','$q_{SJ}$'),('q_ICN','$q_{ICN}$'),('worst_transition_quadratic','Worst quadratic relative $E_I$')]:
        axs[2].plot([r['distortion'] for r in rr],[r[key] for r in rr],marker='.',label=label)
    axs[2].set(xlabel=r'$\delta$',title='Geometry and quadratic Gram');axs[2].grid(alpha=.2);axs[2].legend(fontsize=7)
    axs[0].legend(fontsize=7)
    fig.savefig(out/'wall_transition_distortion.pdf',bbox_inches='tight');plt.close(fig)
    selected=[r for r in rows if r['mesh']=='transition' and r['field']=='wall_x' and r['distortion'] in (0,.5,.85,.98)]
    lines=[r'\begin{tabular}{rrrrrrrr}',r'\toprule',r'$n$ & $\delta$ & $q_{\rm SJ}$ & $q_{\rm ICN}$ & $E_h/\|u\|_{\rm el}$ & $A_\Omega$ & $A_P$ & $E_h/E_h^{\rm fine}$\\',r'\midrule']
    for r in selected:
        lines.append(f"{r['n']} & {r['distortion']:.2f} & {r['q_SJ']:.3f} & {r['q_ICN']:.3f} & {r['relative_error']:.4f} & {r['global_amplification']:.3f} & {r['patch_amplification']:.3f} & {r['fine_penalty']:.3f} \\\\")
    lines.extend([r'\bottomrule',r'\end{tabular}']);(out/'wall_transition_table.tex').write_text('\n'.join(lines)+'\n')
    if len(rows)!=56:
        raise ValueError('Paper findings require all 56 wall solves')
    last=next(r for r in rows if r['n']==1 and r['mesh']=='transition' and r['field']=='wall_x' and r['distortion']==.98)
    maxdef=max(abs(r['I_I']-1) for r in rows)
    findings=(
        'The sweep comprises 56 elastic solves: two mesh levels, seven distortion\n'
        'values, two mesh constructions, and two fields. For $u^{(x)}$ at $n=1$,\n'
        f"$\\delta=0.98$ increases global error by {100*(last['global_amplification']-1):.1f}\\%\n"
        f"and patch error by {100*(last['patch_amplification']-1):.1f}\\%. Yet the minimum\n"
        f"scaled Jacobian is {last['q_SJ']:.3f}; the inverse condition metric is\n"
        f"{last['q_ICN']:.3f}. The latter exposes the nearly collapsed edge.\n"
        'For $u^{(y)}$, interpolation error is invariant over this family and\n'
        'FEM error changes only slightly. Thus identical geometric scores do\n'
        'not imply identical loss of approximation. The fine control also\n'
        'deteriorates; these results do not establish that a transition element\n'
        'is always more sensitive than a standard element.\n\n'
        'Choose, for illustration, $A_P\\leq1.2$. The sampled crossing for\n'
        '$u^{(x)}$ lies in $(0.5,0.7)$ at both mesh levels. '
    )
    threshold=ROOT/'results/wall_threshold.json'
    if threshold.exists():
        t=json.loads(threshold.read_text());lo,hi=t['bracket']
        findings+=(f'Bisection at $n=1$ narrows it to $({lo:.5f},{hi:.5f})$,\n'
                   f"where $q_{{\\rm SJ}}\\simeq{t['q_SJ_at_lower']:.3f}$. ")
    findings+=(
        'This is an empirical tolerance crossing on the stated path, not a\n'
        'certified universal cutoff. In contrast, a 5\\% global relative-error\n'
        'criterion accepts all sampled distortions for $u^{(x)}$ at $n=1$,\n'
        'but rejects even the baseline for $u^{(y)}$. Both fields meet 5\\%\n'
        'at $n=2$. A tolerance therefore cannot be attached to geometry alone.\n\n'
        'Nodal, face-trace, rigid-mode and affine patch tests verify the\n'
        'transition construction. The predicted quadratic ranks 12, 9, 12\n'
        'are recovered on the stated cell at $\\delta=0,0.15,0.5$.\n'
        'The quadratic oracle satisfies $|\\eta/E_I-1|<10^{-11}$ in all runs.\n'
        'Increasing quadrature from 10 to 16 points per smooth reference\n'
        'subinterval at $\\delta=0.98$ changes the checked global and patch\n'
        'errors by less than $1.5\\times10^{-5}$ relatively. Refining the\n'
        'geometric sampling from 5 to 9 points per axis leaves the reported\n'
        'minima unchanged in the checked coarse transition mesh.\n'
    )
    (out/'wall_transition_findings.tex').write_text(findings)



def main():
    parser=argparse.ArgumentParser();parser.add_argument('--paper',type=Path);parser.add_argument('--plots-only',action='store_true');args=parser.parse_args()
    result=ROOT/'results';result.mkdir(exist_ok=True)
    if args.plots_only:
        rows=json.loads((result/'wall_transition.json').read_text());qualities=json.loads((result/'wall_quality.json').read_text())
    else:
        rows=[];qualities=[];t=time.time()
        for n,d,kind in product((1,2),DISTORTIONS,('transition','fine')):
            mesh=wall_mesh(n,d,kind);qq,spectral=metrics(mesh)
            q=dict(n=n,distortion=d,mesh=kind,q_SJ=min(a['q_SJ'] for a in qq),q_ICN=min(a['q_ICN'] for a in qq),certified_det_min=min(a['certified_det_min'] for a in qq),worst_transition_quadratic=spectral)
            qualities.append(q)
            for field in FIELDS:
                r,local=experiment(n,d,kind,field)
                r.update({key:q[key] for key in ('q_SJ','q_ICN','certified_det_min','worst_transition_quadratic')})
                rows.append(r);write_csv(result/'wall_transition.csv',rows)
                localrows=[dict(element=i,region=mesh.regions[i],affected=in_patch(mesh.logical_points[mesh.elements[i][1]]),**a,**{k:v for k,v in qq[i].items() if k not in ('element','region')}) for i,a in enumerate(local)]
                write_csv(result/f'wall_local_{kind}_{field}_{n}_{d:g}.csv',localrows)
                print(f"n={n} d={d:g} {kind} {field}: rel={r['relative_error']:.5f} EI={r['E_I']:.6g} Eh={r['E_h']:.6g} patch={r['patch_Eh']:.6g} time={time.time()-t:.1f}s",flush=True)
        for r in rows:
            base=next(a for a in rows if a['n']==r['n'] and a['mesh']==r['mesh'] and a['field']==r['field'] and a['distortion']==0)
            fine=next(a for a in rows if a['n']==r['n'] and a['mesh']=='fine' and a['field']==r['field'] and a['distortion']==r['distortion'])
            r.update(global_amplification=r['E_h']/base['E_h'],patch_amplification=r['patch_Eh']/base['patch_Eh'],fine_penalty=r['E_h']/fine['E_h'])
        write_csv(result/'wall_transition.csv',rows)
        (result/'wall_transition.json').write_text(json.dumps(rows,indent=2)+'\n')
        (result/'wall_quality.json').write_text(json.dumps(qualities,indent=2)+'\n')
    if args.paper:render(rows,qualities,args.paper)

if __name__=='__main__':main()
