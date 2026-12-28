"""Same-map quality controls and exact covariance cancellation."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from gceealgebra.numerical import (reference, geometry, monomials, structured_mesh,
                                  manufactured, local_errors, quadrature)
from gceealgebra.quality import sampled_quality

EXPONENTS = [(2,0,0),(0,2,0),(0,0,2),(1,1,0),(0,1,1),(1,0,1)]
COLORS = {'H8':'#222222', 'H20':'#b33c32', 'H27':'#24608f'}
FIELDS = {'x2':np.array([1,0,0,0,0,0.]),
          'plus':np.array([1,1,0,0,0,0.]),
          'minus':np.array([1,-1,0,0,0,0.])}


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def spatial_map(points, p):
    return (points + np.prod(points, axis=1)[:, None]*np.asarray(p))/2


def cell_errors(name, p, order=10):
    ref = reference(name)
    coords = spatial_map(ref.nodes, p)
    _, B, x, w, _ = geometry(ref, coords, order)
    values, _ = monomials(coords, EXPONENTS)
    _, dm = monomials(x, EXPONENTS)
    R = dm - np.einsum('qad,ak->qkd', B, values)
    G = np.einsum('q,qid,qjd->ij', w, R, R)
    rows = []
    for field, c in FIELDS.items():
        # Independently form the physical analytic gradient and interpolate
        # nodal field values; do not evaluate E_I by contracting G.
        exact = np.column_stack((2*c[0]*x[:,0]+c[3]*x[:,1]+c[5]*x[:,2],
                                 2*c[1]*x[:,1]+c[3]*x[:,0]+c[4]*x[:,2],
                                 2*c[2]*x[:,2]+c[4]*x[:,1]+c[5]*x[:,0]))
        residual = exact - np.einsum('qad,a->qd', B, values@c)
        EI = np.sqrt(np.einsum('q,qd,qd->', w, residual, residual))
        combined = np.einsum('qkd,k->qd', R, c)
        # Evaluate the Gram factor before squaring to retain accuracy near
        # its kernel; direct c@G@c can subtract nearly equal positive entries.
        gram_energy = np.einsum('q,qd,qd->', w, combined, combined)
        np.testing.assert_allclose(gram_energy, c@G@c, rtol=1e-12, atol=1e-14)
        rows.append(dict(space=name, field=field, E_I=float(EI),
                         eta=float(np.sqrt(gram_energy)),
                         eta_diag=float(np.sqrt(np.sum(c*c*np.diag(G))))))
    # Evaluate the exact rank-one factor using the common H20 residual.
    a,b,c = p
    v = np.array([a*a,b*b,c*c,a*b,b*c,c*a])
    q, _ = quadrature(3, order)
    xi,eta,zeta = q.T
    dr = np.column_stack((2*xi*(eta**2*zeta**2-1),
                          2*eta*(xi**2*zeta**2-1),
                          2*zeta*(xi**2*eta**2-1)))/4
    _, dN = ref.evaluate(q)
    J = np.einsum('qad,ae->qed', dN, coords)
    physical = np.einsum('qd,qde->qe', dr, np.linalg.inv(J))
    kappa = float(np.einsum('q,qd,qd->', w, physical, physical))
    defect = float(np.max(np.abs(G-kappa*np.outer(v,v)))) if name=='H20' else None
    return rows, G, defect


def correlation(a,b):
    return float(pearsonr(a,b).statistic) if np.ptp(a)>1e-12 and np.ptp(b)>1e-12 else None


def geometry_figure(destination):
    fig = plt.figure(figsize=(9,3.6), layout='constrained')
    for panel, (p,title) in enumerate([((0,0,0),'(a) Unit cube'),
                                      ((.3,.3,.15),'(b) Distorted cell')]):
        ax = fig.add_subplot(1,3,panel+1, projection='3d')
        for fixed in range(3):
            free = [d for d in range(3) if d!=fixed]
            for sign in (-1,1):
                s,t = np.meshgrid(np.linspace(-1,1,7),np.linspace(-1,1,7))
                pts=np.zeros((s.size,3)); pts[:,fixed]=sign
                pts[:,free[0]]=s.ravel(); pts[:,free[1]]=t.ravel()
                physical=spatial_map(pts,p).reshape(s.shape+(3,))
                ax.plot_surface(*[physical[:,:,d] for d in range(3)],color='#76a7c9',
                                alpha=.17,edgecolor='#37698c',linewidth=.35,shade=False)
        xyz=spatial_map(reference('H8').nodes,p)
        ax.scatter(*xyz.T,color='#20394d',s=9,depthshade=False)
        ax.set(xlim=(-.85,.85),ylim=(-.85,.85),zlim=(-.85,.85),title=title)
        ax.set_box_aspect((1,1,1)); ax.view_init(23,-57)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_xlabel('$x$',labelpad=-7);ax.set_ylabel('$y$',labelpad=-7);ax.set_zlabel('$z$',labelpad=-7)
        ax.tick_params(labelsize=10,pad=-2)
    ax=fig.add_subplot(1,3,3,projection='3d')
    mesh=structured_mesh(4,'H8',.12)
    edges=set(); indices=list(product(range(4),repeat=3)); nodes=reference('H8').nodes
    for idx,(_,conn) in zip(indices,mesh.elements):
        if all(i>=2 for i in idx): continue  # remove one octant for visibility
        for i,j in product(range(8),repeat=2):
            if i<j and np.count_nonzero(nodes[i]!=nodes[j])==1:
                edges.add(tuple(sorted((conn[i],conn[j]))))
    for i,j in sorted(edges):
        ax.plot(*mesh.points[[i,j]].T,color='#37698c',lw=.55,alpha=.8)
    ax.set(xlim=(0,1),ylim=(0,1),zlim=(0,1),title='(c) Distorted mesh')
    ax.set_box_aspect((1,1,1)); ax.view_init(23,47)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
    ax.set_xlabel('$x$',labelpad=-7);ax.set_ylabel('$y$',labelpad=-7);ax.set_zlabel('$z$',labelpad=-7)
    ax.tick_params(labelsize=10,pad=-2)
    fig.savefig(destination/'quality_geometries_3d.pdf',bbox_inches='tight');plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--paper',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.titlesize':11,
                         'axes.labelsize':10,'legend.fontsize':9,'pdf.fonttype':42})
    single=[]; max_defect=0.; max_quad_change=0.; max_sampling_change=0.
    ts=[0.,.025,.05,.1,.15,.2,.25,.3]
    for t in ts:
        p=(t,t,t/2)
        coords=spatial_map(reference('H8').nodes,p)
        quality=sampled_quality(reference('H8'),coords,17)
        fine=sampled_quality(reference('H8'),coords,33)
        max_sampling_change=max(max_sampling_change,*(abs(quality[k]-fine[k]) for k in ('q_SJ','q_ICN')))
        for name in COLORS:
            rows,G,defect=cell_errors(name,p)
            if defect is not None:max_defect=max(max_defect,defect)
            for row in rows:single.append(dict(t=t,**quality,**row))
            if t==.3:
                check,_,_=cell_errors(name,p,14)
                for r,s in zip(rows,check):
                    if s['E_I']>1e-12:max_quad_change=max(max_quad_change,abs(r['E_I']/s['E_I']-1))
    write_csv(args.output/'quality_single_cell.csv',single)
    local=[]; summary=[]
    for amplitude in (0.,.12):
        base=structured_mesh(8,'H8',amplitude)
        qualities=[]
        for _,conn in base.elements:
            coords=base.points[conn]
            metrics=sampled_quality(reference('H8'),coords,9)
            fine=sampled_quality(reference('H8'),coords,17)
            max_sampling_change=max(max_sampling_change,*(abs(metrics[k]-fine[k]) for k in ('q_SJ','q_ICN')))
            qualities.append(metrics)
        for name in COLORS:
            mesh=structured_mesh(8,name,amplitude); field=manufactured(3)
            cellrows=[]
            for i,((refname,conn),metrics) in enumerate(zip(mesh.elements,qualities)):
                coords=mesh.points[conn];ref=reference(refname)
                corners=reference('H8').nodes
                actual=ref.evaluate(corners)[0]@coords
                np.testing.assert_allclose(actual,base.points[base.elements[i][1]],atol=2e-14)
                nodal=field[0](*coords.T)
                err=local_errors(ref,coords,nodal,field,7)
                row=dict(space=name,amplitude=amplitude,cell=i,**metrics,
                         E_I=np.sqrt(err['interpolation2']),eta=np.sqrt(max(0.,err['eta2'])),
                         eta_diag=np.sqrt(err['eta_diagonal2']))
                cellrows.append(row);local.append(row)
            ei=np.array([r['E_I'] for r in cellrows]); est=np.array([r['eta'] for r in cellrows])
            sj=np.array([r['q_SJ'] for r in cellrows]);icn=np.array([r['q_ICN'] for r in cellrows])
            summary.append(dict(space=name,amplitude=amplitude,n=8,q_SJ_min=min(sj),q_ICN_min=min(icn),
                                E_I=np.linalg.norm(ei),eta=np.linalg.norm(est),effectivity=np.linalg.norm(est)/np.linalg.norm(ei),
                                rho_gram=correlation(est,ei),rho_SJ=correlation(1-sj,ei),rho_ICN=correlation(1-icn,ei)))
            print(summary[-1],flush=True)
    write_csv(args.output/'quality_mesh_local.csv',local)
    write_csv(args.output/'quality_mesh_summary.csv',summary)
    validation=dict(single_cell_map='F=(q+(t,t,t/2)*prod(q))/2',single_cell_validity='sum(abs(p)) <= .75 < 1',
                    single_cell_gram_quadrature=10,check_quadrature=14,mesh_quadrature=7,
                    single_cell_quality_grid=17,single_cell_quality_check_grid=33,
                    mesh_quality_grid=9,mesh_quality_check_grid=17,
                    maximum_absolute_sample_minimum_change=max_sampling_change,
                    maximum_relative_quadrature_error_change=max_quad_change,
                    maximum_H20_rank_one_factorization_defect=max_defect,
                    mesh_geometry_bound=base.geometry_bound,seed=17,n=8,
                    metric_note='Sampled minima, not certified global minima; cube target.',
                    oracle_note='Exact Taylor derivatives; interpolation error, not guaranteed FEM error bound.')
    (args.output/'quality_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    if not args.paper:return
    generated=args.paper/'generated';generated.mkdir(exist_ok=True)
    figures=args.paper/'figures';figures.mkdir(exist_ok=True)
    table=[r'\begin{tabular}{llrrrrrr}',r'\toprule',
           r'space & mesh & $E_I$ & $\vartheta_3/E_I$ & $q_{SJ}^{\min}$ & $q_{ICN}^{\min}$ & $\rho_{SJ}$ & $\rho_{ICN}$\\',r'\midrule']
    for r in summary:
        rho=lambda k:'---' if r[k] is None else f'{r[k]:.3f}'
        table.append(f'{r["space"]} & '+('regular' if r['amplitude']==0 else 'distorted')+
                     f' & {r["E_I"]:.3e} & {r["effectivity"]:.4f} & {r["q_SJ_min"]:.4f} & {r["q_ICN_min"]:.4f} & {rho("rho_SJ")} & {rho("rho_ICN")}'+r'\\')
    table += [r'\bottomrule',r'\end{tabular}'];(generated/'quality_mesh_table.tex').write_text('\n'.join(table)+'\n')
    table=[r'\begin{tabular}{llrrr}',r'\toprule',r'space & field & $E_I$ & $\sqrt{c^{\mathsf T}Gc}$ & diagonal only\\',r'\midrule']
    for r in single:
        if r['t']!=.2:continue
        fmt=lambda x:r'$<10^{-13}$' if x<1e-13 else f'{x:.5e}'
        field={'x2':r'$x^2$','plus':r'$x^2+y^2$','minus':r'$x^2-y^2$'}[r['field']]
        table.append(f'{r["space"]} & {field} & '+ ' & '.join(fmt(r[k]) for k in ('E_I','eta','eta_diag'))+r'\\')
    table += [r'\bottomrule',r'\end{tabular}'];(generated/'quality_single_table.tex').write_text('\n'.join(table)+'\n')
    geometry_figure(figures)
    fig,axes=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for key,label,style in [('q_SJ','$q_{SJ}^{\\min}$','o-'),('q_ICN','$q_{ICN}^{\\min}$','s--')]:
        vals=[next(r[key] for r in single if r['t']==t) for t in ts]
        axes[0].plot(ts,vals,style,label=label,ms=4)
    axes[0].set(xlabel='$t$',ylabel='Sampled shape quality',ylim=(.65,1.025))
    axes[0].legend(frameon=False)
    for name in ('H8','H20'):
        for field,style in [('plus','-'),('minus','--')]:
            vals=[next(r['E_I'] for r in single if r['t']==t and r['space']==name and r['field']==field) for t in ts]
            if name=='H20' and field=='minus':continue
            visible=[(t,v) for t,v in zip(ts,vals) if v>1e-13]
            axes[1].semilogy(*zip(*visible),style,color=COLORS[name],marker='o' if field=='plus' else 's',ms=3,
                             label=name+(', $x^2+y^2$' if field=='plus' else ', $x^2-y^2$'))
    axes[1].set(xlabel='$t$',ylabel='$E_I$',ylim=(1e-4,1.3))
    axes[1].text(.02,.03,'H20: $x^2-y^2$ exact; H27: both exact',transform=axes[1].transAxes,fontsize=8)
    axes[1].legend(frameon=False,loc='center right',fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(figures/'quality_single_comparison.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(8,3),layout='constrained')
    for j,(key,label) in enumerate([('q_SJ','$1-q_{SJ}^{\\min}$'),('q_ICN','$1-q_{ICN}^{\\min}$'),('eta','$\\vartheta_{3,K}$')]):
        for name in COLORS:
            rows=[r for r in local if r['space']==name and r['amplitude']>0]
            axes[j].scatter([r[key] if key=='eta' else 1-r[key] for r in rows],
                            [r['E_I'] for r in rows],s=5,alpha=.45,color=COLORS[name],label=name,rasterized=False)
        axes[j].set(xlabel=label,yscale='log',ylabel='$E_{I,K}$' if j==0 else '')
        axes[j].grid(alpha=.2)
        if key=='eta':
            axes[j].set_xscale('log');lims=axes[j].get_ylim();axes[j].plot(lims,lims,'k--',lw=.7)
    axes[0].legend(frameon=False,markerscale=2)
    fig.savefig(figures/'quality_mesh_scatter.pdf',bbox_inches='tight');plt.close(fig)
    print(validation,flush=True)

if __name__=='__main__':main()
