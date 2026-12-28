"""Reproduce the constitutive 3D Gram/PDE experiment and manuscript artifacts."""
import argparse
import csv
import json
import platform
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy
import sympy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gceealgebra.numerical import structured_mesh
from gceealgebra.elasticity import Isotropic, solve_elasticity


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--paper',type=Path)
    parser.add_argument('--plots-only',action='store_true',help='Reuse the completed CSV campaign to regenerate paper artifacts')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.plots_only:
        if not args.paper:parser.error('--plots-only requires --paper')
        with (args.output/'elasticity.csv').open() as f:
            rows=[{k:(v if k in ('space','field') else None if not v else int(v) if k in ('n','elements','dofs','free_dofs') else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
        if len(rows)!=24:raise ValueError('Expected a complete 24-run campaign')
        render_paper(rows,args)
        return
    rows=[]
    for nu,levels in [(.3,(2,4,8)),(.49,(4,))]:
        for kind in ('H8','H20','H27'):
            for amplitude in (0.,.12):
                for n in levels:
                    mesh=structured_mesh(n,kind,amplitude)
                    summary,local,_=solve_elasticity(mesh,Isotropic(1,nu))
                    rows.append(summary)
                    write_csv(args.output/f'elasticity_local_{kind}_{nu:g}_{amplitude:g}_{n}.csv',local)
                    # Checkpoint after each solve to retain progress in long runs.
                    write_csv(args.output/'elasticity.csv',rows)
                    print(f'{kind} nu={nu:g} amplitude={amplitude:g} n={n} E_I={summary["E_I"]:.8g} '
                          f'E_h={summary["E_h"]:.8g} eta/E_I={summary["I_I"]:.6f} '
                          f'eta/E_h={summary["I_h"]:.6f} diag/E_I={summary["eta_diag"]/summary["E_I"]:.6f} '
                          f'blocks/E_I={summary["eta_blocks"]/summary["E_I"]:.6f}',flush=True)
    checks=[]
    for nu in (.3,.49):
        for kind in ('H8','H20','H27'):
            old=next(r for r in rows if r['space']==kind and r['poisson']==nu and r['n']==4 and r['amplitude']>0)
            fine,_,_=solve_elasticity(structured_mesh(4,kind,.12),Isotropic(1,nu),order=9)
            change=max(abs(old[k]/fine[k]-1) for k in ('E_I','E_h','eta'))
            checks.append(dict(space=kind,poisson=nu,n=4,amplitude=.12,max_relative_change=change))
            print('Quadrature check',checks[-1],flush=True)
    write_csv(args.output/'elasticity_quadrature.csv',checks)
    metadata=dict(material='homogeneous isotropic small-strain elasticity',young=1,
                  main_poisson=.3,main_levels=[2,4,8],sensitivity_poisson=.49,sensitivity_levels=[4],
                  boundary='exact nodal displacement on the entire boundary; no tractions',
                  displacement_scale=.001,geometry='shared trilinear vertex maps; enriched nodes sampled on map',
                  amplitude=[0,.12],seed=17,quadrature=7,quadrature_check=9,vector_channels=48,
                  maximum_relative_quadrature_change=max(r['max_relative_change'] for r in checks),
                  maximum_relative_linear_residual=max(r['relative_algebraic_residual'] for r in rows),
                  runs=len(rows),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sympy=sympy.__version__,
                  oracle='Exact quadratic and cubic Taylor coefficients; constitutive energy; all component and monomial covariances.',
                  note='The energy is a(u,u), without the strain-energy factor 1/2. Sampled field is not divergence-free; nu=.49 is a material sensitivity check, not a locking-free claim.')
    (args.output/'elasticity_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2),flush=True)
    render_paper(rows,args)


def render_paper(rows,args):
    if not args.paper:return
    generated=args.paper/'generated';generated.mkdir(exist_ok=True)
    figures=args.paper/'figures';figures.mkdir(exist_ok=True)
    for nu,label in [(.3,'main'),(.49,'sensitivity')]:
        table=[r'\begin{tabular}{llrrrrrr}',r'\toprule',
               r'space & mesh & $n$ & $E_I^{\rm el}$ & $E_h^{\rm el}$ & $\vartheta^{\rm el}_3/E_I^{\rm el}$ & $\vartheta^{\rm el}_3/E_h^{\rm el}$ & diagonal/$E_I^{\rm el}$\\',r'\midrule']
        for r in rows:
            if r['poisson']!=nu:continue
            table.append(f'{r["space"]} & '+('regular' if r['amplitude']==0 else 'distorted')+
                         f' & {r["n"]} & {r["E_I"]:.3e} & {r["E_h"]:.3e} & {r["I_I"]:.4f} & {r["I_h"]:.4f} & {r["eta_diag"]/r["E_I"]:.4f}'+r'\\')
        table += [r'\bottomrule',r'\end{tabular}']
        (generated/f'elasticity_{label}_table.tex').write_text('\n'.join(table)+'\n')
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,'legend.fontsize':8,'pdf.fonttype':42})
    colors={'H8':'#222222','H20':'#b33c32','H27':'#24608f'}
    fig,axs=plt.subplots(1,3,figsize=(8.4,3),layout='constrained')
    for name,color in colors.items():
        subset=[r for r in rows if r['space']==name and r['poisson']==.3 and r['amplitude']>0]
        n=[r['n'] for r in subset]
        axs[0].loglog(n,[r['E_I'] for r in subset],'o-',color=color,label=name,ms=3)
        axs[0].loglog(n,[r['E_h'] for r in subset],'s--',color=color,ms=3)
        axs[1].plot(n,[r['I_I'] for r in subset],'o-',color=color,ms=3)
        axs[2].plot(n,[r['I_h'] for r in subset],'s--',color=color,ms=3)
    axs[0].set(ylabel='Elastic energy error');axs[0].legend(frameon=False)
    axs[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].text(.02,.02,'solid: interpolation\ndashed: FEM',transform=axs[0].transAxes,fontsize=7)
    axs[1].set(ylabel='$\\vartheta^{\\mathrm{el}}_3/E_I^{\\mathrm{el}}$')
    axs[2].set(ylabel='$\\vartheta^{\\mathrm{el}}_3/E_h^{\\mathrm{el}}$')
    for ax in axs[1:]:ax.axhline(1,color='gray',ls=':',lw=.8)
    for ax in axs:ax.set(xlabel='$n$',xticks=[2,4,8],xticklabels=['2','4','8']);ax.grid(alpha=.2)
    fig.savefig(figures/'elasticity_convergence.pdf',bbox_inches='tight');plt.close(fig)
    # All 512 cells of the same distorted n=8 mesh, across the three spaces.
    fig,axs=plt.subplots(1,2,figsize=(7.5,3),layout='constrained')
    for name,color in colors.items():
        with (args.output/f'elasticity_local_{name}_0.3_0.12_8.csv').open() as f:
            local=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        ei=np.sqrt([r['interpolation2'] for r in local]);eta=np.sqrt([r['eta2'] for r in local])
        diag=np.sqrt([r['eta_diagonal2'] for r in local])
        for ax,x in zip(axs,(eta,diag)):ax.scatter(x,ei,s=6,alpha=.5,color=color,label=name)
    for ax,label in zip(axs,('Full constitutive Gram','Diagonal only')):
        ax.set(xscale='log',yscale='log',xlabel=label,ylabel='$E^{\\mathrm{el}}_{I,K}$')
        lo=min(ax.get_xlim()[0],ax.get_ylim()[0]);hi=max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([lo,hi],[lo,hi],'k--',lw=.7);ax.set(xlim=(lo,hi),ylim=(lo,hi));ax.grid(alpha=.2)
    axs[0].legend(frameon=False)
    fig.savefig(figures/'elasticity_covariances.pdf',bbox_inches='tight');plt.close(fig)


if __name__=='__main__':main()
